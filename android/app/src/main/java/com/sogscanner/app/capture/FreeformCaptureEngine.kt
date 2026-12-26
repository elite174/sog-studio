package com.sogscanner.app.capture

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import androidx.camera.core.ImageProxy
import androidx.compose.runtime.Immutable
import com.sogscanner.app.engine.NativeSogEngine
import com.sogscanner.app.engine.ScanMode
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

@Immutable
data class CaptureUiState(
    val isReady: Boolean = false,
    val isRecording: Boolean = false,
    val frameCount: Int = 0,
    val targetFrames: Int = FreeformCaptureEngine.TARGET_KEYFRAMES,
    val movingTooFast: Boolean = false,
    val sharpness: Float = 0f,
    val focusLocked: Boolean = false,
    val imuActive: Boolean = false,
    val angularSpeedRadS: Float = 0f,
    val coveredSectorsMask: Int = 0,
    val visualLinkMatches: Int = -1,
    val trackingQuality: Float = 1f,
    val lowTextureWarning: Boolean = false,
    val loopRevisitDetected: Boolean = false
)

data class CaptureResult(
    val sceneId: String,
    val datasetDir: File,
    val thumbFile: File,
    val frameCount: Int,
    val anchorCenterPlySpace: FloatArray = floatArrayOf(0f, 0f, 0f),
    val suggestedScanMode: ScanMode = ScanMode.SPACE
)

/**
 * Unconstrained free-form CameraX capture engine for on-device Rust SfM + Brush 3DGS.
 *
 * Key design properties:
 * - Zero ARCore / zero circle / zero tracking loss even when flipping the phone 180° upside down
 * - Visual-change (32x24 luma MAD) + Laplacian sharpness gating ensures every frame is crisp and non-redundant
 * - Writes native unrotated sensor frames (100% consistent w x h & focal_px across any roll/flip)
 *   plus an upright rotated `thumb.jpg` for the gallery card
 */
class FreeformCaptureEngine(
    val sceneId: String,
    private val sceneDir: File
) {
    val datasetDir: File = File(sceneDir, "dataset").apply { mkdirs() }
    private val imagesDir: File = File(datasetDir, "images").apply { mkdirs() }
    private val featuresCacheDir: File = File(datasetDir, "features_cache").apply { mkdirs() }
    val thumbFile: File = File(sceneDir, "thumb.jpg")

    private val workerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)

    private val _state = MutableStateFlow(CaptureUiState())
    val state: StateFlow<CaptureUiState> = _state.asStateFlow()

    private val captureLock = Any()

    @Volatile
    private var isRecording = false

    @Volatile
    private var released = false

    @Volatile
    private var focalRatioWidth: Float? = null // focalLengthMm / sensorWidthMm

    @Volatile
    private var imuTracker: ImuTracker? = null

    @Volatile
    private var scanMode: ScanMode = ScanMode.OBJECT

    private data class FrameMetaRecord(
        val file: String,
        val rotationDegrees: Int,
        val downCam: FloatArray,
        val rCamFromImu: FloatArray?,
        val angularSpeed: Float,
        val sharpness: Float,
        val cumMotion: Float
    )

    private val frameMetaMap = ConcurrentHashMap<String, FrameMetaRecord>()

    private val manualTrigger = AtomicBoolean(false)
    private val frameCounter = AtomicInteger(0)
    private val savedCounter = AtomicInteger(0)
    private val activeWorkers = AtomicInteger(0)

    private var lastCaptureTimeMs = 0L
    private var lastSavedThumb: ByteArray? = null
    private var lastSavedForwardImu: FloatArray? = null
    private var cumulativeMotionArc = 0f
    private var coveredSectorsMask = 0
    private val curThumbScratch = ByteArray(THUMB_W * THUMB_H)
    private var savedWidth = 0
    private var savedHeight = 0

    // Adaptive sharpness EMA + 95ms peak-sharpness micro-window candidate slot
    private var emaSharpness = 18f
    private var pendingNv21: ByteArray? = null
    private var pendingW = 0
    private var pendingH = 0
    private var pendingRot = 0
    private var pendingSharpness = 0f
    private var pendingThumb: ByteArray? = null
    private var pendingImuSample: ImuFrameSample? = null
    private var pendingWindowStartMs = 0L

    private val heroThumbLock = Any()
    private var bestHeroThumbSharpness = -1f

    // Live streaming visual-link tracking state updated asynchronously by Rust JNI workers
    private val lastTelemetryIdx = AtomicInteger(-1)
    @Volatile private var lastLinkMatches: Int = -1
    @Volatile private var lastTrackingQuality: Float = 1f
    @Volatile private var lastLowTextureWarning: Boolean = false
    @Volatile private var lastLoopRevisitDetected: Boolean = false
    @Volatile private var lastLoopDetectTimeMs: Long = 0L

    // Pooled NV21 buffers & chroma scratch (zero GC pressure on 30 FPS analysis stream)
    private val nv21Pool = ArrayBlockingQueue<ByteArray>(4)
    private var chromaScratchU = ByteArray(0)
    private var chromaScratchV = ByteArray(0)

    fun setCameraFocalRatio(focalMm: Float, sensorWidthMm: Float) {
        if (focalMm > 0.5f && sensorWidthMm > 0.5f) {
            focalRatioWidth = focalMm / sensorWidthMm
        }
    }

    fun setImuTracker(tracker: ImuTracker?) {
        imuTracker = tracker
    }

    fun setScanMode(mode: ScanMode) {
        scanMode = mode
        val target = if (mode == ScanMode.OBJECT) TARGET_KEYFRAMES_OBJECT else TARGET_KEYFRAMES_SPACE
        emitUiState(_state.value.copy(targetFrames = target))
    }

    fun setCameraReady(ready: Boolean) {
        emitUiState(_state.value.copy(isReady = ready))
    }

    fun setFocusLocked(locked: Boolean) {
        emitUiState(_state.value.copy(focusLocked = locked))
    }

    fun startRecording() {
        synchronized(captureLock) {
            if (released) return
            isRecording = true
        }
        manualTrigger.set(true)
        emitUiState(_state.value.copy(isRecording = true))
    }

    fun pauseRecording() {
        synchronized(captureLock) {
            isRecording = false
            flushOrClearPendingLocked(allowWhenWorkersBusy = false)
        }
        emitUiState(_state.value.copy(isRecording = false, movingTooFast = false))
    }

    private fun emitUiState(next: CaptureUiState) {
        if (_state.value != next) _state.value = next
    }

    /**
     * Called on CameraX ImageAnalysis background executor. Closes `imageProxy` before returning.
     */
    fun processFrame(imageProxy: ImageProxy) {
        try {
            if (released) return
            val w = imageProxy.width
            val h = imageProxy.height
            if (w <= 0 || h <= 0 || imageProxy.planes.size < 3) return

            val yPlane = imageProxy.planes[0]
            val yBuf = yPlane.buffer
            val yRowStride = yPlane.rowStride
            val yPixelStride = yPlane.pixelStride

            val sharpness = computeCenterSharpness(yBuf, w, h, yRowStride, yPixelStride)
            if (sharpness.isFinite() && sharpness > 0f) {
                emaSharpness = emaSharpness * 0.9f + sharpness * 0.1f
            }
            val adaptiveMinSharpness = (emaSharpness * 0.52f).coerceIn(10.0f, 22.0f)

            sampleLumaThumb(yBuf, w, h, yRowStride, yPixelStride, curThumbScratch)

            val prevThumb = lastSavedThumb
            val sceneChange = if (prevThumb != null) {
                computeThumbMad(prevThumb, curThumbScratch)
            } else {
                999f
            }

            val nowMs = System.currentTimeMillis()
            val forced = manualTrigger.getAndSet(false)
            val rotDeg = imageProxy.imageInfo.rotationDegrees
            val imuSample = imuTracker?.snapshotForFrame(rotDeg, imageProxy.imageInfo.timestamp)
            val imuActive = imuSample != null && (imuSample.hasGyro || imuSample.hasAttitude)
            val angularSpeed = imuSample?.angularSpeedRadS ?: 0f
            val gyroBlur = isRecording && !forced && savedCounter.get() > 0 &&
                imuActive && imuSample!!.hasGyro && angularSpeed > 1.15f
            val movingTooFast = gyroBlur ||
                (isRecording && sceneChange > 28f && sharpness < adaptiveMinSharpness)

            if (gyroBlur) {
                var maskSnap = 0
                synchronized(captureLock) {
                    clearPendingLocked()
                    maskSnap = coveredSectorsMask
                }
                emitUiState(
                    _state.value.copy(
                        isReady = true,
                        isRecording = isRecording,
                        frameCount = savedCounter.get(),
                        movingTooFast = true,
                        sharpness = sharpness,
                        imuActive = imuActive,
                        angularSpeedRadS = angularSpeed,
                        coveredSectorsMask = maskSnap,
                        visualLinkMatches = lastLinkMatches,
                        trackingQuality = lastTrackingQuality,
                        lowTextureWarning = lastLowTextureWarning,
                        loopRevisitDetected = lastLoopRevisitDetected && (nowMs - lastLoopDetectTimeMs) < 4500L
                    )
                )
                return
            }

            var maskSnapshot = 0
            synchronized(captureLock) {
                if (released) return
                val savedNow = savedCounter.get()
                val prevFwd = lastSavedForwardImu
                val curFwd = imuSample?.forwardImu
                val imuAngleSinceLastSavedDeg = if (prevFwd != null && curFwd != null) {
                    val dot = (prevFwd[0] * curFwd[0] + prevFwd[1] * curFwd[1] + prevFwd[2] * curFwd[2])
                        .coerceIn(-1f, 1f)
                    Math.toDegrees(acos(dot.toDouble())).toFloat()
                } else {
                    0f
                }

                if (!isRecording || savedNow >= MAX_KEYFRAMES) {
                    clearPendingLocked()
                } else if (activeWorkers.get() < 3) {
                    val isObj = scanMode == ScanMode.OBJECT
                    val adaptiveIntervalMs = if (isObj) {
                        when {
                            savedNow < 36 -> 150L
                            savedNow < 72 -> 210L
                            else -> 300L
                        }
                    } else {
                        when {
                            savedNow < 55 -> 160L
                            savedNow < 110 -> 240L
                            else -> 340L
                        }
                    }
                    val minMad = if (isObj) 6.2f else MIN_SCENE_CHANGE_MAD
                    val minAngleDeg = if (isObj) 6.0f else 7.5f
                    val stillnessSnap = imuActive &&
                        imuSample!!.hasGyro &&
                        angularSpeed <= 0.32f &&
                        (nowMs - lastCaptureTimeMs) >= adaptiveIntervalMs &&
                        (sceneChange >= (minMad - 0.8f) || imuAngleSinceLastSavedDeg >= (minAngleDeg - 0.8f)) &&
                        sharpness >= adaptiveMinSharpness

                    if (forced || savedNow == 0 || stillnessSnap) {
                        clearPendingLocked()
                        val buf = acquireNv21Buffer(w * h * 3 / 2)
                        try {
                            packImageProxyToNv21(imageProxy, buf)
                        } catch (t: Throwable) {
                            nv21Pool.offer(buf)
                            throw t
                        }
                        dispatchPackedNv21Save(
                            buf = buf,
                            w = w,
                            h = h,
                            rotationDegrees = rotDeg,
                            frameSharpness = sharpness,
                            thumbCopy = curThumbScratch.copyOf(),
                            imuSample = imuSample,
                            captureTimeMs = nowMs
                        )
                    } else if (pendingNv21 == null) {
                        if ((nowMs - lastCaptureTimeMs) >= adaptiveIntervalMs &&
                            (sceneChange >= minMad || imuAngleSinceLastSavedDeg >= minAngleDeg) &&
                            sharpness >= adaptiveMinSharpness
                        ) {
                            val buf = acquireNv21Buffer(w * h * 3 / 2)
                            try {
                                packImageProxyToNv21(imageProxy, buf)
                            } catch (t: Throwable) {
                                nv21Pool.offer(buf)
                                throw t
                            }
                            pendingNv21 = buf
                            pendingW = w
                            pendingH = h
                            pendingRot = rotDeg
                            pendingSharpness = sharpness
                            pendingThumb = curThumbScratch.copyOf()
                            pendingImuSample = imuSample
                            pendingWindowStartMs = nowMs

                            if (sharpness >= emaSharpness * 1.22f) {
                                flushPendingLocked(nowMs)
                            }
                        }
                    } else {
                        if (sharpness > pendingSharpness) {
                            val buf = acquireNv21Buffer(w * h * 3 / 2)
                            try {
                                packImageProxyToNv21(imageProxy, buf)
                            } catch (t: Throwable) {
                                nv21Pool.offer(buf)
                                throw t
                            }
                            pendingNv21?.let { nv21Pool.offer(it) }
                            pendingNv21 = buf
                            pendingW = w
                            pendingH = h
                            pendingRot = rotDeg
                            pendingSharpness = sharpness
                            pendingThumb = curThumbScratch.copyOf()
                            pendingImuSample = imuSample
                        }
                        if ((nowMs - pendingWindowStartMs) >= PEAK_WINDOW_MS ||
                            sharpness >= emaSharpness * 1.25f
                        ) {
                            flushPendingLocked(nowMs)
                        }
                    }
                }
                maskSnapshot = coveredSectorsMask
            }

            emitUiState(
                _state.value.copy(
                    isReady = true,
                    isRecording = isRecording,
                    frameCount = savedCounter.get(),
                    movingTooFast = movingTooFast,
                    sharpness = sharpness,
                    imuActive = imuActive,
                    angularSpeedRadS = angularSpeed,
                    coveredSectorsMask = maskSnapshot,
                    visualLinkMatches = lastLinkMatches,
                    trackingQuality = lastTrackingQuality,
                    lowTextureWarning = lastLowTextureWarning,
                    loopRevisitDetected = lastLoopRevisitDetected && (nowMs - lastLoopDetectTimeMs) < 4500L
                )
            )
        } catch (_: Exception) {
        } finally {
            imageProxy.close()
        }
    }

    private fun clearPendingLocked() {
        pendingNv21?.let { nv21Pool.offer(it) }
        pendingNv21 = null
        pendingW = 0
        pendingH = 0
        pendingRot = 0
        pendingSharpness = 0f
        pendingThumb = null
        pendingImuSample = null
        pendingWindowStartMs = 0L
    }

    private fun flushPendingLocked(captureTimeMs: Long, allowWhenStopping: Boolean = false) {
        val buf = pendingNv21 ?: return
        val w = pendingW
        val h = pendingH
        val rot = pendingRot
        val sharp = pendingSharpness
        val thumb = pendingThumb
        val imu = pendingImuSample
        pendingNv21 = null
        pendingW = 0
        pendingH = 0
        pendingRot = 0
        pendingSharpness = 0f
        pendingThumb = null
        pendingImuSample = null
        pendingWindowStartMs = 0L
        dispatchPackedNv21Save(
            buf = buf,
            w = w,
            h = h,
            rotationDegrees = rot,
            frameSharpness = sharp,
            thumbCopy = thumb,
            imuSample = imu,
            captureTimeMs = captureTimeMs,
            allowWhenStopping = allowWhenStopping
        )
    }

    private fun flushOrClearPendingLocked(allowWhenWorkersBusy: Boolean) {
        if (pendingNv21 == null) return
        val canSave = !released &&
            workerScope.isActive &&
            savedCounter.get() < MAX_KEYFRAMES &&
            (allowWhenWorkersBusy || activeWorkers.get() < 3)
        if (canSave) {
            flushPendingLocked(System.currentTimeMillis(), allowWhenStopping = true)
        } else {
            clearPendingLocked()
        }
    }

    private fun dispatchPackedNv21Save(
        buf: ByteArray,
        w: Int,
        h: Int,
        rotationDegrees: Int,
        frameSharpness: Float,
        thumbCopy: ByteArray?,
        imuSample: ImuFrameSample?,
        captureTimeMs: Long = System.currentTimeMillis(),
        allowWhenStopping: Boolean = false
    ) {
        var motionSnap = 0f
        synchronized(captureLock) {
            if (released || !workerScope.isActive || (!allowWhenStopping && !isRecording)) {
                nv21Pool.offer(buf)
                return
            }
            activeWorkers.incrementAndGet()
            lastCaptureTimeMs = captureTimeMs
            val prevTh = lastSavedThumb
            val visualDelta = if (prevTh != null && thumbCopy != null) {
                computeThumbMad(prevTh, thumbCopy)
            } else {
                0f
            }
            var imuDeltaDeg = 0f
            if (thumbCopy != null) {
                lastSavedThumb = thumbCopy
            }
            if (imuSample?.forwardImu != null) {
                val fwd = imuSample.forwardImu
                val prevFwd = lastSavedForwardImu
                if (prevFwd != null) {
                    val dot = (prevFwd[0] * fwd[0] + prevFwd[1] * fwd[1] + prevFwd[2] * fwd[2])
                        .coerceIn(-1f, 1f)
                    imuDeltaDeg = Math.toDegrees(acos(dot.toDouble())).toFloat()
                }
                lastSavedForwardImu = fwd.copyOf()
                val horizLen = hypot(fwd[0], fwd[1])
                if (horizLen > 0.15f) {
                    var az = atan2(fwd[1], fwd[0])
                    if (az < 0f) az += (2.0 * Math.PI).toFloat()
                    val sector = ((az / (2.0 * Math.PI).toFloat()) * 12f).toInt().coerceIn(0, 11)
                    coveredSectorsMask = coveredSectorsMask or (1 shl sector)
                }
            }
            cumulativeMotionArc += (visualDelta + imuDeltaDeg * 0.45f).coerceIn(0f, 36f)
            motionSnap = cumulativeMotionArc
            savedWidth = w
            savedHeight = h
        }
        var handedOff = false
        try {
            val idx = frameCounter.getAndIncrement()
            val fileName = "frame_%04d.jpg".format(idx)
            val imgFile = File(imagesDir, fileName)

            val rotRad = Math.toRadians(rotationDegrees.toDouble())
            val downCam = imuSample?.downCam?.copyOf()
                ?: floatArrayOf(sin(rotRad).toFloat(), cos(rotRad).toFloat(), 0f)
            frameMetaMap[fileName] = FrameMetaRecord(
                file = fileName,
                rotationDegrees = rotationDegrees,
                downCam = downCam,
                rCamFromImu = imuSample?.rCamFromImu?.copyOf(),
                angularSpeed = imuSample?.angularSpeedRadS ?: 0f,
                sharpness = frameSharpness,
                cumMotion = motionSnap
            )

            val job = workerScope.launch {
                try {
                    val yuv = YuvImage(buf, ImageFormat.NV21, w, h, null)
                    BufferedOutputStream(FileOutputStream(imgFile), 64 * 1024).use { bos ->
                        yuv.compressToJpeg(Rect(0, 0, w, h), 92, bos)
                    }
                    // LingBot-Map 2.0 causal streaming ingestion: extract & cache DoG-RootSIFT directly
                    // from raw NV21 Y-plane while filming (zero post-Stop JPEG decode!) + live tracking link!
                    val streamStats = runCatching {
                        NativeSogEngine.ingestStreamingKeyframe(
                            datasetDir = datasetDir.absolutePath,
                            fileName = fileName,
                            nv21Bytes = buf,
                            width = w,
                            height = h
                        )
                    }.getOrNull()
                    if (streamStats != null) {
                        var curMax = lastTelemetryIdx.get()
                        while (idx > curMax) {
                            if (lastTelemetryIdx.compareAndSet(curMax, idx)) {
                                lastLinkMatches = streamStats.linkMatches
                                lastTrackingQuality = streamStats.trackingQuality
                                lastLowTextureWarning = (streamStats.keypointCount < 60) ||
                                    (idx > 0 && streamStats.linkMatches < 14)
                                break
                            }
                            curMax = lastTelemetryIdx.get()
                        }
                        if (streamStats.loopRevisitDetected) {
                            lastLoopRevisitDetected = true
                            lastLoopDetectTimeMs = System.currentTimeMillis()
                        }
                    }
                    if (idx < 12 || !thumbFile.exists()) {
                        synchronized(heroThumbLock) {
                            val replace = !thumbFile.exists() ||
                                (idx == 0 && bestHeroThumbSharpness < 0f) ||
                                (idx < 12 && frameSharpness > bestHeroThumbSharpness * 1.15f)
                            if (replace) {
                                saveUprightThumb(imgFile, thumbFile, rotationDegrees)
                                if (frameSharpness > bestHeroThumbSharpness) {
                                    bestHeroThumbSharpness = frameSharpness
                                }
                            }
                        }
                    }
                    savedCounter.incrementAndGet()
                } catch (_: Exception) {
                    frameMetaMap.remove(fileName)
                }
            }
            handedOff = true
            job.invokeOnCompletion {
                nv21Pool.offer(buf)
                activeWorkers.decrementAndGet()
            }
        } finally {
            if (!handedOff) {
                nv21Pool.offer(buf)
                activeWorkers.decrementAndGet()
            }
        }
    }

    fun finalizeDataset(): CaptureResult {
        synchronized(captureLock) {
            isRecording = false
            flushOrClearPendingLocked(allowWhenWorkersBusy = true)
        }
        val deadline = System.currentTimeMillis() + 5000L
        while (activeWorkers.get() > 0 && System.currentTimeMillis() < deadline) {
            Thread.sleep(20)
        }

        // Uniform temporal thinning if continuous video capture exceeded MAX_FINAL_KEYFRAMES (84):
        // always keep first & last frame, pick sharpest frame in each temporal bucket,
        // delete dropped JPEGs, and atomically two-pass rename surviving frames to frame_0000..0083.
        val sortedExisting = frameMetaMap.values
            .filter { File(imagesDir, it.file).exists() }
            .sortedBy { it.file }

        val maxFinalFrames = if (scanMode == ScanMode.OBJECT) {
            MAX_FINAL_KEYFRAMES_OBJECT
        } else {
            MAX_FINAL_KEYFRAMES_SPACE
        }

        if (sortedExisting.size > maxFinalFrames) {
            val n = sortedExisting.size
            val totalMot = (sortedExisting.last().cumMotion - sortedExisting.first().cumMotion)
                .coerceAtLeast(1f)
            val m0 = sortedExisting.first().cumMotion
            val progs = FloatArray(n) { i ->
                val mFrac = ((sortedExisting[i].cumMotion - m0) / totalMot).coerceIn(0f, 1f)
                val tFrac = i.toFloat() / (n - 1).coerceAtLeast(1).toFloat()
                0.78f * mFrac + 0.22f * tFrac
            }
            val interiorBuckets = maxFinalFrames - 2
            val keepSet = LinkedHashSet<Int>(maxFinalFrames)
            keepSet.add(0)
            for (b in 0 until interiorBuckets) {
                val lo = (b + 0.5f) / (interiorBuckets + 1).toFloat()
                val hi = (b + 1.5f) / (interiorBuckets + 1).toFloat()
                var bestIdx = -1
                var bestSharp = -1f
                for (i in 1 until (n - 1)) {
                    if (i !in keepSet && progs[i] >= lo && progs[i] < hi && sortedExisting[i].sharpness > bestSharp) {
                        bestSharp = sortedExisting[i].sharpness
                        bestIdx = i
                    }
                }
                if (bestIdx < 0) {
                    val mid = 0.5f * (lo + hi)
                    var bestDist = Float.POSITIVE_INFINITY
                    for (i in 1 until (n - 1)) {
                        val d = abs(progs[i] - mid)
                        if (i !in keepSet && d < bestDist) {
                            bestDist = d
                            bestIdx = i
                        }
                    }
                }
                if (bestIdx >= 0) keepSet.add(bestIdx)
            }
            keepSet.add(n - 1)
            val keepIndices = keepSet.sorted()

            val keptRecords = keepIndices.map { sortedExisting[it] }
            val keptFileNames = keptRecords.mapTo(HashSet(keptRecords.size)) { it.file }
            val keptSftNames = keptRecords.mapTo(HashSet(keptRecords.size)) {
                it.file.substringBeforeLast('.') + ".sft"
            }

            imagesDir.listFiles { f -> f.extension.equals("jpg", ignoreCase = true) }
                ?.forEach { f ->
                    if (f.name !in keptFileNames) {
                        f.delete()
                    }
                }
            featuresCacheDir.listFiles { f -> f.extension.equals("sft", ignoreCase = true) }
                ?.forEach { f ->
                    if (f.name !in keptSftNames) {
                        f.delete()
                    }
                }

            val tmpFiles = ArrayList<Triple<File, File?, FrameMetaRecord>>(keptRecords.size)
            for ((newIdx, rec) in keptRecords.withIndex()) {
                val src = File(imagesDir, rec.file)
                val tmp = File(imagesDir, "tmp_keep_%04d.jpg".format(newIdx))
                if (tmp.exists()) tmp.delete()
                if (!src.renameTo(tmp)) {
                    src.copyTo(tmp, overwrite = true)
                    src.delete()
                }
                val srcSft = File(featuresCacheDir, rec.file.substringBeforeLast('.') + ".sft")
                val tmpSft = if (srcSft.exists()) {
                    val tSft = File(featuresCacheDir, "tmp_keep_%04d.sft".format(newIdx))
                    if (tSft.exists()) tSft.delete()
                    if (!srcSft.renameTo(tSft)) {
                        srcSft.copyTo(tSft, overwrite = true)
                        srcSft.delete()
                    }
                    tSft
                } else {
                    null
                }
                tmpFiles.add(Triple(tmp, tmpSft, rec))
            }

            val renamedRecords = ArrayList<FrameMetaRecord>(tmpFiles.size)
            for ((newIdx, triple) in tmpFiles.withIndex()) {
                val (tmp, tmpSft, rec) = triple
                val newName = "frame_%04d.jpg".format(newIdx)
                val dst = File(imagesDir, newName)
                if (dst.exists()) dst.delete()
                if (!tmp.renameTo(dst)) {
                    tmp.copyTo(dst, overwrite = true)
                    tmp.delete()
                }
                if (tmpSft != null && tmpSft.exists()) {
                    val dstSft = File(featuresCacheDir, "frame_%04d.sft".format(newIdx))
                    if (dstSft.exists()) dstSft.delete()
                    if (!tmpSft.renameTo(dstSft)) {
                        tmpSft.copyTo(dstSft, overwrite = true)
                        tmpSft.delete()
                    }
                }
                renamedRecords.add(rec.copy(file = newName))
            }

            frameMetaMap.clear()
            for (rec in renamedRecords) {
                frameMetaMap[rec.file] = rec
            }
            frameCounter.set(renamedRecords.size)
            savedCounter.set(renamedRecords.size)
            lastTelemetryIdx.set(renamedRecords.size - 1)
            emitUiState(_state.value.copy(frameCount = renamedRecords.size))
        }

        // Always write capture_meta.json with sensor orientation, per-frame IMU priors, and optional focal hint.
        val ratio = focalRatioWidth
        val meta = JSONObject().apply {
            if (ratio != null && savedWidth > 0 && savedHeight > 0) {
                val longEdge = maxOf(savedWidth, savedHeight)
                val focalPx = ratio * longEdge
                put("focal_px", focalPx.toDouble())
            }
            if (savedWidth > 0 && savedHeight > 0) {
                put("width", savedWidth)
                put("height", savedHeight)
            }
            put("sensor_orientation", imuTracker?.sensorOrientationDeg ?: 90)
            put("scan_mode", scanMode.id)
            val framesArr = org.json.JSONArray()
            frameMetaMap.values
                .sortedBy { it.file }
                .forEach { rec ->
                    val fObj = JSONObject().apply {
                        put("file", rec.file)
                        put("rotation_degrees", rec.rotationDegrees)
                        put("down_cam", org.json.JSONArray().apply {
                            put(rec.downCam[0].toDouble())
                            put(rec.downCam[1].toDouble())
                            put(rec.downCam[2].toDouble())
                        })
                        rec.rCamFromImu?.let { mat ->
                            put("r_cam_from_imu", org.json.JSONArray().apply {
                                for (v in mat) put(v.toDouble())
                            })
                        }
                        put("angular_speed", rec.angularSpeed.toDouble())
                    }
                    framesArr.put(fObj)
                }
            put("frames", framesArr)
        }
        File(datasetDir, "capture_meta.json").writeText(meta.toString())

        val finalCount = imagesDir.listFiles { f -> f.extension.equals("jpg", ignoreCase = true) }?.size
            ?: savedCounter.get()

        return CaptureResult(
            sceneId = sceneId,
            datasetDir = datasetDir,
            thumbFile = thumbFile,
            frameCount = finalCount,
            anchorCenterPlySpace = floatArrayOf(0f, 0f, 0f),
            suggestedScanMode = scanMode
        )
    }

    suspend fun awaitWorkersIdle(timeoutMs: Long = 2000L) {
        val deadline = System.currentTimeMillis() + timeoutMs
        while (activeWorkers.get() > 0 && System.currentTimeMillis() < deadline) {
            kotlinx.coroutines.delay(20L)
        }
    }

    fun release() {
        synchronized(captureLock) {
            isRecording = false
            released = true
            clearPendingLocked()
        }
        workerScope.cancel()
        nv21Pool.clear()
    }

    private fun acquireNv21Buffer(len: Int): ByteArray {
        val pooled = nv21Pool.poll()
        return if (pooled != null && pooled.size == len) pooled else ByteArray(len)
    }

    private fun packImageProxyToNv21(image: ImageProxy, out: ByteArray) {
        val w = image.width
        val h = image.height
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer
        yBuf.rewind()
        uBuf.rewind()
        vBuf.rewind()

        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        if (yPixelStride == 1 && yRowStride == w) {
            yBuf.get(out, 0, w * h)
        } else if (yPixelStride == 1) {
            for (row in 0 until h) {
                yBuf.position(row * yRowStride)
                yBuf.get(out, row * w, w)
            }
        } else {
            var pos = 0
            for (row in 0 until h) {
                val rowStart = row * yRowStride
                for (col in 0 until w) {
                    out[pos++] = yBuf.get(rowStart + col * yPixelStride)
                }
            }
        }

        val uvH = h / 2
        val uvW = w / 2
        val uRowStride = uPlane.rowStride
        val vRowStride = vPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vPixelStride = vPlane.pixelStride
        val uRem = uBuf.remaining()
        val vRem = vBuf.remaining()

        if (chromaScratchU.size < uRem) chromaScratchU = ByteArray(uRem)
        if (chromaScratchV.size < vRem) chromaScratchV = ByteArray(vRem)
        uBuf.get(chromaScratchU, 0, uRem)
        vBuf.get(chromaScratchV, 0, vRem)

        var pos = w * h
        for (row in 0 until uvH) {
            val uRow = row * uRowStride
            val vRow = row * vRowStride
            for (col in 0 until uvW) {
                out[pos++] = chromaScratchV[vRow + col * vPixelStride]
                out[pos++] = chromaScratchU[uRow + col * uPixelStride]
            }
        }
    }

    companion object {
        const val TARGET_KEYFRAMES_OBJECT = 36
        const val TARGET_KEYFRAMES_SPACE = 56
        const val TARGET_KEYFRAMES = TARGET_KEYFRAMES_OBJECT
        // Support multi-minute full-room / multi-room walkthroughs without ever cutting off early!
        private const val MAX_KEYFRAMES = 600
        private const val MAX_FINAL_KEYFRAMES_OBJECT = 56
        private const val MAX_FINAL_KEYFRAMES_SPACE = 96
        private const val PEAK_WINDOW_MS = 95L
        private const val MIN_SCENE_CHANGE_MAD = 7.5f
        private const val THUMB_W = 32
        private const val THUMB_H = 24

        private fun sampleLumaThumb(
            yBuf: java.nio.ByteBuffer,
            w: Int,
            h: Int,
            rowStride: Int,
            pixelStride: Int,
            out: ByteArray
        ) {
            val stepX = (w / THUMB_W).coerceAtLeast(1)
            val stepY = (h / THUMB_H).coerceAtLeast(1)
            var idx = 0
            for (ty in 0 until THUMB_H) {
                val y = (ty * stepY + stepY / 2).coerceAtMost(h - 1)
                val rowOff = y * rowStride
                for (tx in 0 until THUMB_W) {
                    val x = (tx * stepX + stepX / 2).coerceAtMost(w - 1)
                    out[idx++] = yBuf.get(rowOff + x * pixelStride)
                }
            }
        }

        private fun computeThumbMad(a: ByteArray, b: ByteArray): Float {
            var sum = 0
            for (i in a.indices) {
                sum += abs((a[i].toInt() and 0xFF) - (b[i].toInt() and 0xFF))
            }
            return sum.toFloat() / a.size.toFloat()
        }

        private fun computeCenterSharpness(
            yBuf: java.nio.ByteBuffer,
            w: Int,
            h: Int,
            rowStride: Int,
            pixelStride: Int
        ): Float {
            val x0 = w / 5
            val x1 = (w * 4) / 5
            val y0 = h / 5
            val y1 = (h * 4) / 5
            val step = 6

            var sum = 0.0
            var sumSq = 0.0
            var n = 0
            var y = y0 + step
            while (y < y1 - step) {
                val rowC = y * rowStride
                val rowU = (y - step) * rowStride
                val rowD = (y + step) * rowStride
                var x = x0 + step
                while (x < x1 - step) {
                    val c = yBuf.get(rowC + x * pixelStride).toInt() and 0xFF
                    val l = yBuf.get(rowC + (x - step) * pixelStride).toInt() and 0xFF
                    val r = yBuf.get(rowC + (x + step) * pixelStride).toInt() and 0xFF
                    val u = yBuf.get(rowU + x * pixelStride).toInt() and 0xFF
                    val d = yBuf.get(rowD + x * pixelStride).toInt() and 0xFF
                    val lap = (l + r + u + d - 4 * c).toDouble()
                    sum += lap
                    sumSq += lap * lap
                    n++
                    x += step
                }
                y += step
            }
            if (n <= 1) return 100f
            val mean = sum / n
            return sqrt(((sumSq / n) - mean * mean).coerceAtLeast(0.0)).toFloat()
        }

        private fun saveUprightThumb(srcJpeg: File, dstThumb: File, rotationDegrees: Int) {
            if (rotationDegrees % 360 == 0) {
                srcJpeg.copyTo(dstThumb, overwrite = true)
                return
            }
            val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
            val bmp = BitmapFactory.decodeFile(srcJpeg.absolutePath, opts) ?: run {
                srcJpeg.copyTo(dstThumb, overwrite = true)
                return
            }
            val mat = Matrix().apply { postRotate(rotationDegrees.toFloat()) }
            val rotated = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, mat, true)
            if (rotated !== bmp) bmp.recycle()
            try {
                BufferedOutputStream(FileOutputStream(dstThumb), 32 * 1024).use { bos ->
                    rotated.compress(Bitmap.CompressFormat.JPEG, 88, bos)
                }
            } finally {
                rotated.recycle()
            }
        }
    }
}
