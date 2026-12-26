package com.sogscanner.app.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.BitmapFactory
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.core.app.NotificationCompat
import com.sogscanner.app.MainActivity
import com.sogscanner.app.data.SceneStore
import com.sogscanner.app.engine.NativeSogEngine
import com.sogscanner.app.engine.ScanMode
import com.sogscanner.app.engine.SphereCropConfig
import com.sogscanner.app.engine.TrainQualityPreset
import com.sogscanner.app.engine.TrainRequestConfig
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

@Immutable
data class TrainingJobState(
    val isRunning: Boolean = false,
    val sceneId: String? = null,
    val sceneName: String = "",
    val stage: String = "idle",
    val iter: Int = 0,
    val totalIters: Int = 1,
    val splatCount: Int = 0,
    val elapsedMs: Long = 0L,
    val stepsPerSec: Float = 0f,
    val previewSeq: Int = 0,
    val completedSceneId: String? = null,
    val errorMessage: String? = null
) {
    val progressFraction: Float
        get() = when (stage) {
            "done" -> 1f
            "packing_sog" -> 0.97f
            "stage_coarse", "stage_fine", "training" ->
                0.24f + (iter.toFloat() / totalIters.coerceAtLeast(1)).coerceIn(0f, 1f) * 0.71f
            "loading_dataset" -> 0.24f
            "init_gpu" -> 0.235f
            "sfm_mvs" -> 0.22f
            "sfm_ba" -> 0.17f + (iter.toFloat() / totalIters.coerceAtLeast(1)).coerceIn(0f, 1f) * 0.04f
            "sfm_reconstruct" -> 0.09f + (iter.toFloat() / totalIters.coerceAtLeast(1)).coerceIn(0f, 1f) * 0.08f
            "sfm_match" -> 0.06f
            "sfm_features" -> 0.03f
            else -> 0f
        }

    val stageLabel: String
        get() = when (stage) {
            "sfm_features" -> "Extracting keypoints…"
            "sfm_match" -> "Matching views…"
            "sfm_reconstruct" -> "Estimating camera poses…"
            "sfm_ba" -> "Refining 3D calibration…"
            "sfm_mvs" -> "Building dense 3D surface…"
            "init_gpu" -> "Initializing GPU…"
            "loading_dataset" -> "Loading frames…"
            "stage_coarse" -> "Reconstructing geometry…"
            "stage_fine" -> "Refining fine details…"
            "training" -> "Training 3D scene…"
            "packing_sog" -> "Packing .sog…"
            "done" -> "Done"
            else -> "Preparing…"
        }
}

class SogTrainingService : Service() {
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val wakeLockGuard = Any()
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val sceneId = intent?.getStringExtra(EXTRA_SCENE_ID) ?: return START_NOT_STICKY
        val fromStartTraining = isLaunchPending.compareAndSet(true, false)
        if (fromStartTraining) {
            isJobActive.set(true)
        } else {
            if (!isJobActive.compareAndSet(false, true)) {
                return START_NOT_STICKY
            }
            cancelRequested.set(false)
            runCatching { NativeSogEngine.prepareTrainingStart() }
        }

        val sceneName = intent.getStringExtra(EXTRA_SCENE_NAME) ?: "New SOG"
        val presetId = intent.getStringExtra(EXTRA_PRESET_ID) ?: TrainQualityPreset.TURBO.id
        val frameCount = intent.getIntExtra(EXTRA_FRAME_COUNT, 0)
        val cropEnabled = intent.getBooleanExtra(EXTRA_CROP_ENABLED, false)
        val cropRadius = intent.getFloatExtra(EXTRA_CROP_RADIUS, 1.5f)
        val anchorX = intent.getFloatExtra(EXTRA_ANCHOR_X, 0f)
        val anchorY = intent.getFloatExtra(EXTRA_ANCHOR_Y, 0f)
        val anchorZ = intent.getFloatExtra(EXTRA_ANCHOR_Z, 0f)
        val cleanEnabled = intent.getBooleanExtra(EXTRA_CLEAN_ENABLED, false)
        val minConf = intent.getFloatExtra(EXTRA_MIN_CONFIDENCE, 0.20f)
        val scanMode = ScanMode.fromId(intent.getStringExtra(EXTRA_SCAN_MODE))

        val preset = TrainQualityPreset.entries.find { it.id == presetId } ?: TrainQualityPreset.TURBO
        val notification = buildNotification("Building $sceneName…", 0, 100)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }

        acquireWakeLock()

        _previewBitmap.value = null
        _jobState.value = TrainingJobState(
            isRunning = true,
            sceneId = sceneId,
            sceneName = sceneName,
            stage = "sfm_features",
            iter = 0,
            totalIters = frameCount.coerceAtLeast(12),
            splatCount = 0,
            elapsedMs = 0L,
            stepsPerSec = 0f,
            previewSeq = 0,
            completedSceneId = null,
            errorMessage = null
        )

        serviceScope.launch {
            try {
                val store = SceneStore.get(applicationContext)
                val dir = store.sceneDir(sceneId)
                val datasetDir = File(dir, "dataset")
                val rawCache = File(dir, "raw.sogcache")
                val outSog = File(dir, "scene.sog")

                // Guard against OS redelivering an already-completed job after process kill
                if (!datasetDir.exists() && outSog.exists()) {
                    store.reload()
                    _jobState.update { cur ->
                        cur.copy(isRunning = false, stage = "done", completedSceneId = sceneId)
                    }
                    return@launch
                }

                if (cancelRequested.get()) {
                    if (!File(dir, "metadata.json").exists()) {
                        runCatching { dir.deleteRecursively() }
                    }
                    _jobState.update { cur ->
                        cur.copy(
                            isRunning = false,
                            stage = "error",
                            errorMessage = "Training cancelled"
                        )
                    }
                    return@launch
                }

                var lastNotifMs = 0L
                val cropConfig = if (cropEnabled) {
                    SphereCropConfig(anchorX, anchorY, anchorZ, cropRadius)
                } else null

                val request = TrainRequestConfig(
                    datasetDir = datasetDir.absolutePath,
                    outputSogPath = outSog.absolutePath,
                    rawCachePath = rawCache.absolutePath,
                    preset = preset,
                    crop = cropConfig,
                    frameCount = frameCount,
                    minConfidence = if (cleanEnabled) minConf else 0f,
                    progressive = true,
                    livePreview = true,
                    runSfm = true,
                    scanMode = scanMode
                )

                var lastPreviewBytes: ByteArray? = null
                val result = NativeSogEngine.runTraining(request) { stage, iter, totalIters, splats, elapsedMs, sps, preview ->
                    // Decode live preview JPEG ONCE off the Main thread (zero UI-thread decode!)
                    if (preview != null) {
                        lastPreviewBytes = preview
                        val bmp = runCatching {
                            BitmapFactory.decodeByteArray(preview, 0, preview.size)?.asImageBitmap()
                        }.getOrNull()
                        if (bmp != null) {
                            _previewBitmap.value = bmp
                        }
                    }

                    var snapshot: TrainingJobState? = null
                    _jobState.update { cur ->
                        cur.copy(
                            stage = stage,
                            iter = iter,
                            totalIters = totalIters.coerceAtLeast(1),
                            splatCount = splats,
                            elapsedMs = elapsedMs,
                            stepsPerSec = if (sps > 0f) sps else cur.stepsPerSec,
                            previewSeq = if (preview != null) cur.previewSeq + 1 else cur.previewSeq
                        ).also { snapshot = it }
                    }

                    val now = System.currentTimeMillis()
                    val snap = snapshot
                    if (snap != null && (now - lastNotifMs > 800L || stage == "packing_sog" || stage == "done")) {
                        lastNotifMs = now
                        val pct = (snap.progressFraction * 100).toInt()
                        updateNotification("${snap.stageLabel}  $pct%", pct, 100)
                    }
                }

                if (result.ok && result.report != null && !cancelRequested.get()) {
                    val thumbFile = File(dir, "thumb.jpg")
                    if (!thumbFile.exists() && lastPreviewBytes != null) {
                        runCatching { thumbFile.writeBytes(lastPreviewBytes!!) }
                    }
                    store.writeMetadata(
                        dir = dir,
                        id = sceneId,
                        name = sceneName,
                        createdAtMs = System.currentTimeMillis(),
                        report = result.report,
                        frameCount = frameCount,
                        anchorCenter = floatArrayOf(anchorX, anchorY, anchorZ),
                        cropEnabled = cropEnabled,
                        cropRadiusMeters = cropRadius,
                        isDemo = false,
                        cleanEnabled = cleanEnabled,
                        minConfidence = minConf,
                        scanMode = scanMode.id
                    )
                    datasetDir.deleteRecursively()
                    store.reload()

                    _jobState.update { cur ->
                        cur.copy(
                            isRunning = false,
                            stage = "done",
                            completedSceneId = sceneId,
                            splatCount = result.report.splatCount,
                            errorMessage = null
                        )
                    }
                    postCompletionNotification(sceneId, sceneName, result.totalMs)
                } else {
                    val isCancelled = result.cancelled || cancelRequested.get()
                    val errText = if (isCancelled) "Training cancelled" else (result.error ?: "Unknown error")
                    if (!File(dir, "metadata.json").exists()) {
                        runCatching { dir.deleteRecursively() }
                    }
                    _jobState.update { cur ->
                        cur.copy(
                            isRunning = false,
                            stage = "error",
                            errorMessage = errText
                        )
                    }
                    if (!isCancelled) {
                        postFailureNotification(sceneId, sceneName, errText)
                    }
                }
            } catch (e: Exception) {
                val errText = e.message ?: "Training failed"
                runCatching {
                    val dir = SceneStore.get(applicationContext).sceneDir(sceneId)
                    if (!File(dir, "metadata.json").exists()) {
                        dir.deleteRecursively()
                    }
                }
                _jobState.update { cur ->
                    cur.copy(
                        isRunning = false,
                        stage = "error",
                        errorMessage = errText
                    )
                }
                if (!cancelRequested.get()) {
                    postFailureNotification(sceneId, sceneName, errText)
                }
            } finally {
                releaseWakeLock()
                stopForeground(STOP_FOREGROUND_REMOVE)
                isJobActive.set(false)
                stopSelf(startId)
            }
        }

        return START_REDELIVER_INTENT
    }

    override fun onDestroy() {
        if (!isLaunchPending.get()) {
            isJobActive.set(false)
        }
        releaseWakeLock()
        serviceScope.cancel()
        super.onDestroy()
    }

    private fun acquireWakeLock() {
        synchronized(wakeLockGuard) {
            try {
                if (wakeLock?.isHeld == true) wakeLock?.release()
            } catch (_: Exception) {
            }
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "SogStudio::TrainingWakeLock").apply {
                acquire(30 * 60 * 1000L)
            }
        }
    }

    private fun releaseWakeLock() {
        synchronized(wakeLockGuard) {
            try {
                if (wakeLock?.isHeld == true) wakeLock?.release()
            } catch (_: Exception) {
            }
            wakeLock = null
        }
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val channel = NotificationChannel(
            CHANNEL_ID,
            "3D SOG Reconstruction",
            NotificationManager.IMPORTANCE_LOW
        )
        val completeChannel = NotificationChannel(
            COMPLETE_CHANNEL_ID,
            "Completed 3D Scenes",
            NotificationManager.IMPORTANCE_HIGH
        )
        nm.createNotificationChannel(channel)
        nm.createNotificationChannel(completeChannel)
    }

    private fun postCompletionNotification(sceneId: String, sceneName: String, totalMs: Long) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            putExtra(EXTRA_OPEN_SCENE_ID, sceneId)
        }
        val notifId = 4042 + (sceneId.hashCode() and 0x7FFF)
        val openIntent = PendingIntent.getActivity(
            this,
            notifId,
            launchIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val secs = (totalMs / 1000L).coerceAtLeast(1L)
        val notif = NotificationCompat.Builder(this, COMPLETE_CHANNEL_ID)
            .setContentTitle("3D scene ready")
            .setContentText("\"$sceneName\" built in ${secs}s — tap to open")
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setContentIntent(openIntent)
            .build()
        runCatching { nm.notify(notifId, notif) }
    }

    private fun postFailureNotification(sceneId: String, sceneName: String, errMsg: String) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val notifId = 5042 + (sceneId.hashCode() and 0x7FFF)
        val openIntent = PendingIntent.getActivity(
            this,
            notifId,
            launchIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val notif = NotificationCompat.Builder(this, COMPLETE_CHANNEL_ID)
            .setContentTitle("Failed to build \"$sceneName\"")
            .setContentText(errMsg)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setAutoCancel(true)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setContentIntent(openIntent)
            .build()
        runCatching { nm.notify(notifId, notif) }
    }

    private fun buildNotification(text: String, progress: Int, max: Int): Notification {
        val launchIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            launchIntent,
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("Sog Spatial Engine")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_camera)
            .setOngoing(true)
            .setProgress(max, progress, progress == 0)
            .setContentIntent(openIntent)
            .build()
    }

    private fun updateNotification(text: String, progress: Int, max: Int) {
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.notify(NOTIFICATION_ID, buildNotification(text, progress, max))
    }

    companion object {
        private const val CHANNEL_ID = "sog_training_channel"
        private const val COMPLETE_CHANNEL_ID = "sog_complete_channel"
        private const val NOTIFICATION_ID = 4041
        const val EXTRA_OPEN_SCENE_ID = "open_scene_id"

        private const val EXTRA_SCENE_ID = "scene_id"
        private const val EXTRA_SCENE_NAME = "scene_name"
        private const val EXTRA_PRESET_ID = "preset_id"
        private const val EXTRA_FRAME_COUNT = "frame_count"
        private const val EXTRA_CROP_ENABLED = "crop_enabled"
        private const val EXTRA_CROP_RADIUS = "crop_radius"
        private const val EXTRA_ANCHOR_X = "anchor_x"
        private const val EXTRA_ANCHOR_Y = "anchor_y"
        private const val EXTRA_ANCHOR_Z = "anchor_z"
        private const val EXTRA_CLEAN_ENABLED = "clean_enabled"
        private const val EXTRA_MIN_CONFIDENCE = "min_confidence"
        private const val EXTRA_SCAN_MODE = "scan_mode"

        private val isJobActive = AtomicBoolean(false)
        private val isLaunchPending = AtomicBoolean(false)
        private val cancelRequested = AtomicBoolean(false)

        private val _jobState = MutableStateFlow(TrainingJobState())
        val jobState: StateFlow<TrainingJobState> = _jobState.asStateFlow()

        private val _previewBitmap = MutableStateFlow<ImageBitmap?>(null)
        val previewBitmap: StateFlow<ImageBitmap?> = _previewBitmap.asStateFlow()

        fun clearCompletedOrError() {
            if (!_jobState.value.isRunning) {
                _previewBitmap.value = null
                _jobState.value = TrainingJobState()
            }
        }

        fun startTraining(
            context: Context,
            sceneId: String,
            sceneName: String,
            preset: TrainQualityPreset,
            frameCount: Int,
            cropEnabled: Boolean,
            cropRadius: Float,
            anchorCenter: FloatArray,
            cleanEnabled: Boolean = false,
            minConfidence: Float = 0.20f,
            scanMode: ScanMode = ScanMode.SPACE
        ): Boolean {
            if (!isJobActive.compareAndSet(false, true)) return false
            cancelRequested.set(false)
            runCatching { NativeSogEngine.prepareTrainingStart() }
            // Synchronously reset state & preview BEFORE TrainingScreen composes so a previous
            // completedSceneId can never immediately redirect back into an old viewer.
            _previewBitmap.value = null
            _jobState.value = TrainingJobState(
                isRunning = true,
                sceneId = sceneId,
                sceneName = sceneName,
                stage = "sfm_features",
                iter = 0,
                totalIters = frameCount.coerceAtLeast(12),
                splatCount = 0,
                elapsedMs = 0L,
                stepsPerSec = 0f,
                previewSeq = 0,
                completedSceneId = null,
                errorMessage = null
            )
            isLaunchPending.set(true)
            val intent = Intent(context, SogTrainingService::class.java).apply {
                putExtra(EXTRA_SCENE_ID, sceneId)
                putExtra(EXTRA_SCENE_NAME, sceneName)
                putExtra(EXTRA_PRESET_ID, preset.id)
                putExtra(EXTRA_FRAME_COUNT, frameCount)
                putExtra(EXTRA_CROP_ENABLED, cropEnabled)
                putExtra(EXTRA_CROP_RADIUS, cropRadius)
                putExtra(EXTRA_ANCHOR_X, anchorCenter.getOrElse(0) { 0f })
                putExtra(EXTRA_ANCHOR_Y, anchorCenter.getOrElse(1) { 0f })
                putExtra(EXTRA_ANCHOR_Z, anchorCenter.getOrElse(2) { 0f })
                putExtra(EXTRA_CLEAN_ENABLED, cleanEnabled)
                putExtra(EXTRA_MIN_CONFIDENCE, minConfidence)
                putExtra(EXTRA_SCAN_MODE, scanMode.id)
            }
            return try {
                context.startForegroundService(intent)
                true
            } catch (_: Throwable) {
                isLaunchPending.set(false)
                isJobActive.set(false)
                _jobState.value = TrainingJobState()
                false
            }
        }

        fun cancelTraining() {
            cancelRequested.set(true)
            NativeSogEngine.cancelTraining()
        }
    }
}
