package com.sogscanner.app.ui.screens

import android.annotation.SuppressLint
import android.hardware.camera2.CameraCharacteristics
import android.util.Size
import android.view.MotionEvent
import android.view.ViewGroup
import androidx.activity.compose.BackHandler
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.animation.core.spring
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.scaleIn
import androidx.compose.animation.scaleOut
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Lock
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.VideoLibrary
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.sogscanner.app.capture.CaptureResult
import com.sogscanner.app.capture.FreeformCaptureEngine
import com.sogscanner.app.capture.ImuTracker
import com.sogscanner.app.data.SceneStore
import com.sogscanner.app.engine.ScanMode
import com.sogscanner.app.engine.TrainQualityPreset
import com.sogscanner.app.ui.theme.CarbonControl
import com.sogscanner.app.ui.theme.CarbonElevated
import com.sogscanner.app.ui.theme.CarbonSurface
import com.sogscanner.app.ui.theme.InkPrimary
import com.sogscanner.app.ui.theme.InkSecondary
import com.sogscanner.app.ui.theme.InkTertiary
import com.sogscanner.app.ui.theme.OpticAmber
import com.sogscanner.app.ui.theme.PureBlack
import com.sogscanner.app.ui.theme.ShutterRed
import com.sogscanner.app.ui.theme.SignalGreen
import com.sogscanner.app.ui.theme.TabularNumStyle
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

data class PendingBuildConfig(
    val capture: CaptureResult,
    val sceneName: String,
    val preset: TrainQualityPreset,
    val cropEnabled: Boolean,
    val cropRadiusMeters: Float,
    val cleanEnabled: Boolean = false,
    val minConfidence: Float = 0.20f,
    val scanMode: ScanMode = ScanMode.SPACE
)

@OptIn(ExperimentalCamera2Interop::class)
@SuppressLint("ClickableViewAccessibility")
@Composable
fun ScannerScreen(
    store: SceneStore,
    onClose: () -> Unit,
    onImportPhotos: () -> Unit,
    onImportVideo: () -> Unit,
    onStartTraining: (PendingBuildConfig) -> Boolean
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val haptics = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()

    val sceneId = remember { "scan_${UUID.randomUUID().toString().take(8)}" }
    val imuTracker = remember(context) { ImuTracker(context) }
    val captureEngine = remember(sceneId, imuTracker) {
        FreeformCaptureEngine(sceneId, store.sceneDir(sceneId)).apply {
            setImuTracker(imuTracker)
        }
    }
    val uiState by captureEngine.state.collectAsState()

    // Subtle haptic tick every 5 sharp keyframes captured
    var prevTickBucket by remember { mutableIntStateOf(0) }
    LaunchedEffect(uiState.frameCount) {
        val bucket = uiState.frameCount / 5
        if (bucket > prevTickBucket) {
            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        }
        prevTickBucket = bucket
    }

    var cameraError by remember { mutableStateOf<String?>(null) }
    var finalizedCapture by remember { mutableStateOf<CaptureResult?>(null) }
    var isFinalizing by remember { mutableStateOf(false) }
    var focusTapOffset by remember { mutableStateOf<Offset?>(null) }
    var recordingElapsedSec by remember { mutableIntStateOf(0) }
    var shortStopHint by remember { mutableStateOf(false) }
    var captureMode by remember { mutableStateOf(ScanMode.OBJECT) }

    LaunchedEffect(captureMode) {
        captureEngine.setScanMode(captureMode)
    }

    LaunchedEffect(uiState.isRecording) {
        while (uiState.isRecording) {
            delay(1000L)
            recordingElapsedSec += 1
        }
    }

    LaunchedEffect(uiState.isRecording, uiState.frameCount) {
        if (uiState.isRecording || uiState.frameCount >= 8) {
            shortStopHint = false
        }
    }

    val cameraRef = remember { AtomicReference<Camera?>(null) }
    val providerRef = remember { AtomicReference<ProcessCameraProvider?>(null) }
    val previewViewRef = remember { AtomicReference<PreviewView?>(null) }
    val disposed = remember { AtomicBoolean(false) }
    val trainingSubmitted = remember { AtomicBoolean(false) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }

    // Lazy Vulkan/CubeCL GPU warmup while user films the scene
    LaunchedEffect(Unit) {
        launch(Dispatchers.Default) {
            runCatching { com.sogscanner.app.engine.NativeSogEngine.warmupGpu() }
        }
    }

    fun bindCamera(provider: ProcessCameraProvider, previewView: PreviewView) {
        try {
            provider.unbindAll()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val resSelector = ResolutionSelector.Builder()
                .setResolutionStrategy(
                    ResolutionStrategy(
                        Size(1280, 960),
                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                    )
                )
                .build()

            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(resSelector)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also { ia ->
                    ia.setAnalyzer(analysisExecutor) { proxy ->
                        captureEngine.processFrame(proxy)
                    }
                }

            val camera = provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis
            )
            cameraRef.set(camera)
            captureEngine.setCameraReady(true)

            // Read hardware focal length, physical sensor width & orientation for accurate SfM/IMU fusion
            runCatching {
                val c2 = Camera2CameraInfo.from(camera.cameraInfo)
                val focals = c2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
                val sensor = c2.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                val sensorOrient = c2.getCameraCharacteristic(CameraCharacteristics.SENSOR_ORIENTATION)
                if (sensorOrient != null) {
                    imuTracker.setSensorOrientation(sensorOrient)
                }
                val tsSource = c2.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
                if (tsSource != null) {
                    imuTracker.setCameraTimestampSource(
                        tsSource == CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
                    )
                }
                val fMm = focals?.firstOrNull()
                if (fMm != null && sensor != null && sensor.width > 0f) {
                    captureEngine.setCameraFocalRatio(fMm, sensor.width)
                }
            }
        } catch (e: Exception) {
            cameraError = "Camera unavailable: ${e.message ?: e.javaClass.simpleName}"
        }
    }

    // Pause camera preview & IMU sensors behind the Post-Capture sheet, and restart both on "Add more"!
    LaunchedEffect(finalizedCapture != null) {
        val provider = providerRef.get()
        if (finalizedCapture != null) {
            imuTracker.stop()
            runCatching { provider?.unbindAll() }
        } else {
            if (lifecycleOwner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.RESUMED)) {
                imuTracker.start()
            }
            if (provider != null) {
                previewViewRef.get()?.let { pv -> bindCamera(provider, pv) }
            }
        }
    }

    // Prevent accidental Back gesture from destroying a finished or active capture session!
    BackHandler(enabled = finalizedCapture != null || isFinalizing || uiState.isRecording) {
        when {
            isFinalizing -> Unit
            finalizedCapture != null -> finalizedCapture = null
            uiState.isRecording -> captureEngine.pauseRecording()
        }
    }

    DisposableEffect(lifecycleOwner, imuTracker) {
        if (lifecycleOwner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.RESUMED) &&
            finalizedCapture == null
        ) {
            imuTracker.start()
        }
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            when (event) {
                androidx.lifecycle.Lifecycle.Event.ON_PAUSE -> {
                    captureEngine.pauseRecording()
                    imuTracker.stop()
                }
                androidx.lifecycle.Lifecycle.Event.ON_RESUME -> {
                    if (finalizedCapture == null) {
                        imuTracker.start()
                    }
                }
                else -> {}
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            imuTracker.stop()
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            disposed.set(true)
            runCatching { providerRef.get()?.unbindAll() }
            captureEngine.release()
            analysisExecutor.shutdown()
            val submitted = trainingSubmitted.get()
            val dirToDelete = store.sceneDir(sceneId)
            kotlinx.coroutines.CoroutineScope(Dispatchers.IO).launch {
                captureEngine.awaitWorkersIdle(2500L)
                if (!submitted) {
                    runCatching { com.sogscanner.app.engine.NativeSogEngine.resetStreamingSession() }
                    runCatching { dirToDelete.deleteRecursively() }
                }
            }
        }
    }

    val defaultName = remember(captureMode) {
        val ts = SimpleDateFormat("HH:mm", Locale.US).format(Date())
        when (captureMode) {
            ScanMode.OBJECT -> "Object $ts"
            ScanMode.SPACE -> "Space $ts"
        }
    }

    fun finalizeRecordedVideo() {
        if (isFinalizing) return
        isFinalizing = true
        captureEngine.pauseRecording()
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                captureEngine.finalizeDataset()
            }
            finalizedCapture = res
            isFinalizing = false
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(PureBlack)
    ) {
        if (cameraError != null) {
            Column(
                modifier = Modifier
                    .align(Alignment.Center)
                    .padding(32.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(text = cameraError ?: "", color = InkPrimary, fontSize = 15.sp)
                Spacer(modifier = Modifier.height(20.dp))
                Button(
                    onClick = onClose,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = InkPrimary,
                        contentColor = PureBlack
                    )
                ) {
                    Text("Back", fontWeight = FontWeight.SemiBold)
                }
            }
            return@Box
        }

        // Fullscreen CameraX PreviewView (zero ARCore, works at 15cm close-up & 180° upside down!)
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                PreviewView(ctx).apply {
                    layoutParams = ViewGroup.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT,
                        ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                    implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                    previewViewRef.set(this)

                    val future = ProcessCameraProvider.getInstance(ctx)
                    future.addListener(
                        {
                            runCatching {
                                val provider = future.get()
                                if (disposed.get()) {
                                    runCatching { provider.unbindAll() }
                                    return@addListener
                                }
                                providerRef.set(provider)
                                if (finalizedCapture == null) {
                                    bindCamera(provider, this)
                                }
                            }.onFailure { e ->
                                if (!disposed.get()) {
                                    cameraError = "Camera error: ${e.message}"
                                }
                            }
                        },
                        ContextCompat.getMainExecutor(ctx)
                    )

                    setOnTouchListener { _, ev ->
                        if (ev.action == MotionEvent.ACTION_UP && finalizedCapture == null) {
                            val cam = cameraRef.get()
                            if (cam != null) {
                                val pt = meteringPointFactory.createPoint(ev.x, ev.y)
                                val action = FocusMeteringAction.Builder(
                                    pt,
                                    FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
                                )
                                    .disableAutoCancel()
                                    .build()
                                cam.cameraControl.startFocusAndMetering(action)
                                captureEngine.setFocusLocked(true)
                                focusTapOffset = Offset(ev.x, ev.y)
                            }
                        }
                        true
                    }
                }
            }
        )

        // Subtle tap-to-focus lock reticle
        focusTapOffset?.let { pos ->
            if (uiState.focusLocked && finalizedCapture == null) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    drawCircle(
                        color = OpticAmber.copy(alpha = 0.85f),
                        radius = 30.dp.toPx(),
                        center = pos,
                        style = Stroke(width = 1.6.dp.toPx())
                    )
                    drawCircle(
                        color = OpticAmber,
                        radius = 3.dp.toPx(),
                        center = pos
                    )
                }
            }
        }

        // Precision optical frame corner brackets (rangefinder field guide)
        if (finalizedCapture == null) {
            Canvas(
                modifier = Modifier
                    .fillMaxSize()
                    .statusBarsPadding()
                    .navigationBarsPadding()
                    .padding(horizontal = 26.dp, vertical = 104.dp)
            ) {
                val len = 18.dp.toPx()
                val sw = 1.2.dp.toPx()
                val col = InkPrimary.copy(alpha = 0.22f)
                val w = size.width
                val h = size.height
                // Top-left
                drawLine(col, Offset(0f, 0f), Offset(len, 0f), sw)
                drawLine(col, Offset(0f, 0f), Offset(0f, len), sw)
                // Top-right
                drawLine(col, Offset(w - len, 0f), Offset(w, 0f), sw)
                drawLine(col, Offset(w, 0f), Offset(w, len), sw)
                // Bottom-left
                drawLine(col, Offset(0f, h - len), Offset(0f, h), sw)
                drawLine(col, Offset(0f, h), Offset(len, h), sw)
                // Bottom-right
                drawLine(col, Offset(w - len, h), Offset(w, h), sw)
                drawLine(col, Offset(w, h - len), Offset(w, h), sw)

                // Subtle center target reticle in Object mode to keep hero subject framed
                if (captureMode == ScanMode.OBJECT) {
                    val cx = w * 0.5f
                    val cy = h * 0.5f
                    val ringR = minOf(w, h) * 0.26f
                    drawCircle(
                        color = OpticAmber.copy(alpha = 0.24f),
                        radius = ringR,
                        center = Offset(cx, cy),
                        style = Stroke(width = 1.2.dp.toPx())
                    )
                    drawCircle(
                        color = OpticAmber.copy(alpha = 0.55f),
                        radius = 2.5.dp.toPx(),
                        center = Offset(cx, cy)
                    )
                }
            }
        }

        // Top & bottom atmospheric scrims for viewfinder legibility
        Box(
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .height(110.dp)
                .background(
                    Brush.verticalGradient(listOf(PureBlack.copy(alpha = 0.58f), Color.Transparent))
                )
        )
        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .height(230.dp)
                .background(
                    Brush.verticalGradient(listOf(Color.Transparent, PureBlack.copy(alpha = 0.86f)))
                )
        )

        // Minimal Top Chrome: Close on left, AF/AE lock badge + live frame counter on right
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 18.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            IconButton(
                onClick = onClose,
                modifier = Modifier
                    .size(40.dp)
                    .clip(CircleShape)
                    .background(PureBlack.copy(alpha = 0.45f))
            ) {
                Icon(
                    imageVector = Icons.Rounded.Close,
                    contentDescription = "Close",
                    tint = InkPrimary,
                    modifier = Modifier.size(20.dp)
                )
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                if (uiState.focusLocked) {
                    Surface(
                        onClick = {
                            cameraRef.get()?.cameraControl?.cancelFocusAndMetering()
                            captureEngine.setFocusLocked(false)
                            focusTapOffset = null
                        },
                        color = OpticAmber.copy(alpha = 0.22f),
                        shape = CircleShape
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Lock,
                                contentDescription = "Unlock focus",
                                tint = OpticAmber,
                                modifier = Modifier.size(13.dp)
                            )
                            Text(
                                text = "AF/AE",
                                color = OpticAmber,
                                fontSize = 11.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }

                if (uiState.imuActive) {
                    ImuCoveragePill(
                        coveredSectorsMask = uiState.coveredSectorsMask,
                        angularSpeedRadS = uiState.angularSpeedRadS,
                        movingTooFast = uiState.movingTooFast
                    )
                }

                Surface(
                    color = PureBlack.copy(alpha = 0.52f),
                    shape = CircleShape
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Box(
                            modifier = Modifier
                                .size(7.dp)
                                .clip(CircleShape)
                                .background(
                                    when {
                                        uiState.movingTooFast -> ShutterRed
                                        uiState.isRecording && uiState.lowTextureWarning -> OpticAmber
                                        uiState.isRecording && uiState.loopRevisitDetected -> SignalGreen
                                        uiState.isRecording -> ShutterRed
                                        uiState.isReady -> SignalGreen
                                        else -> OpticAmber
                                    }
                                )
                        )
                        Text(
                            text = when {
                                uiState.isRecording -> String.format(
                                    Locale.US,
                                    "%02d:%02d   %d f",
                                    recordingElapsedSec / 60,
                                    recordingElapsedSec % 60,
                                    uiState.frameCount
                                )
                                uiState.frameCount > 0 -> "${uiState.frameCount} frames"
                                captureMode == ScanMode.OBJECT && uiState.isReady -> "Object 360°"
                                uiState.isReady -> "Space"
                                else -> "Camera…"
                            },
                            style = TabularNumStyle,
                            color = InkPrimary,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium
                        )
                        if (uiState.isRecording && uiState.visualLinkMatches >= 0) {
                            val activeBars = when {
                                uiState.trackingQuality >= 0.70f -> 3
                                uiState.trackingQuality >= 0.35f -> 2
                                uiState.trackingQuality >= 0.12f -> 1
                                else -> 0
                            }
                            val barColor = when {
                                activeBars >= 2 -> SignalGreen
                                activeBars == 1 -> OpticAmber
                                else -> ShutterRed
                            }
                            Row(
                                verticalAlignment = Alignment.Bottom,
                                horizontalArrangement = Arrangement.spacedBy(2.dp)
                            ) {
                                listOf(5.dp, 8.dp, 11.dp).forEachIndexed { bIdx, hDp ->
                                    Box(
                                        modifier = Modifier
                                            .width(2.5.dp)
                                            .height(hDp)
                                            .clip(RoundedCornerShape(1.dp))
                                            .background(
                                                if (bIdx < activeBars) barColor else InkPrimary.copy(alpha = 0.22f)
                                            )
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        if (finalizedCapture == null) {
            Column(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(bottom = 26.dp, start = 24.dp, end = 24.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                val guidanceText = when {
                    !uiState.isReady -> "Starting camera…"
                    uiState.movingTooFast -> "Move a bit more smoothly"
                    uiState.isRecording && uiState.loopRevisitDetected ->
                        "Loop closed — map accuracy boosted"
                    uiState.isRecording && uiState.lowTextureWarning && uiState.frameCount >= 2 ->
                        "Low texture — capture more surface detail"
                    shortStopHint && !uiState.isRecording && uiState.frameCount < 8 ->
                        "Record at least 2–3 seconds of movement"
                    !uiState.isRecording && uiState.frameCount == 0 -> when (captureMode) {
                        ScanMode.OBJECT -> "Keep the subject centered and orbit at 2 heights"
                        ScanMode.SPACE -> "Walk smoothly through the room instead of spinning in place"
                    }
                    !uiState.isRecording -> "Paused — add more frames or tap Done"
                    uiState.frameCount < 16 -> if (captureMode == ScanMode.OBJECT) {
                        "Orbit smoothly around the object"
                    } else {
                        "Walk steadily, capturing overlapping views"
                    }
                    else -> if (captureMode == ScanMode.OBJECT) {
                        "Object: ${uiState.frameCount} frames — add a high-angle pass"
                    } else {
                        "${uiState.frameCount} frames captured along your path"
                    }
                }

                Text(
                    text = guidanceText,
                    style = TabularNumStyle,
                    color = when {
                        uiState.movingTooFast -> ShutterRed
                        uiState.isRecording && uiState.loopRevisitDetected -> SignalGreen
                        uiState.isRecording && uiState.lowTextureWarning && uiState.frameCount >= 2 -> OpticAmber
                        else -> InkPrimary.copy(alpha = 0.92f)
                    },
                    fontSize = 13.5.sp,
                    fontWeight = FontWeight.Medium
                )

                // Clean 2-mode camera selector pill (Object | Space) while idle
                if (!uiState.isRecording && uiState.frameCount == 0) {
                    Spacer(modifier = Modifier.height(12.dp))
                    Surface(
                        color = PureBlack.copy(alpha = 0.54f),
                        shape = CircleShape
                    ) {
                        Row(
                            modifier = Modifier.padding(3.dp),
                            horizontalArrangement = Arrangement.spacedBy(3.dp)
                        ) {
                            ScanMode.entries.forEach { mode ->
                                val selected = captureMode == mode
                                Surface(
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        captureMode = mode
                                    },
                                    color = if (selected) InkPrimary else Color.Transparent,
                                    shape = CircleShape
                                ) {
                                    Text(
                                        text = mode.label,
                                        color = if (selected) PureBlack else InkSecondary,
                                        fontSize = 12.5.sp,
                                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                                        modifier = Modifier.padding(horizontal = 13.dp, vertical = 6.dp)
                                    )
                                }
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(16.dp))

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    // Left: gallery photo & video import shortcuts while idle with 0 frames
                    Box(
                        modifier = Modifier.width(96.dp),
                        contentAlignment = Alignment.CenterStart
                    ) {
                        androidx.compose.animation.AnimatedVisibility(
                            visible = !uiState.isRecording && uiState.frameCount == 0,
                            enter = fadeIn() + scaleIn(),
                            exit = fadeOut() + scaleOut()
                        ) {
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                IconButton(
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        onImportPhotos()
                                    },
                                    modifier = Modifier
                                        .size(42.dp)
                                        .clip(CircleShape)
                                        .background(PureBlack.copy(alpha = 0.52f))
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.PhotoLibrary,
                                        contentDescription = "Import photos from gallery",
                                        tint = OpticAmber,
                                        modifier = Modifier.size(19.dp)
                                    )
                                }
                                IconButton(
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        onImportVideo()
                                    },
                                    modifier = Modifier
                                        .size(42.dp)
                                        .clip(CircleShape)
                                        .background(PureBlack.copy(alpha = 0.52f))
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.VideoLibrary,
                                        contentDescription = "Import video from gallery",
                                        tint = InkPrimary,
                                        modifier = Modifier.size(19.dp)
                                    )
                                }
                            }
                        }
                    }

                    // Center: Concentric 1-tap Shutter
                    FreeformShutterButton(
                        isRecording = uiState.isRecording,
                        enabled = uiState.isReady && !isFinalizing,
                        progress = (uiState.frameCount.toFloat() / uiState.targetFrames.coerceAtLeast(1)).coerceIn(0f, 1f),
                        onToggle = {
                            haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                            if (uiState.isRecording) {
                                if (uiState.frameCount >= 8) {
                                    finalizeRecordedVideo()
                                } else {
                                    captureEngine.pauseRecording()
                                    shortStopHint = true
                                }
                            } else {
                                shortStopHint = false
                                captureEngine.startRecording()
                            }
                        }
                    )

                    // Right: Crisp white "Done" pill when paused with >= 8 frames
                    Box(
                        modifier = Modifier.width(96.dp),
                        contentAlignment = Alignment.CenterEnd
                    ) {
                        androidx.compose.animation.AnimatedVisibility(
                            visible = uiState.frameCount >= 8,
                            enter = fadeIn() + scaleIn(),
                            exit = fadeOut() + scaleOut()
                        ) {
                            Surface(
                                onClick = {
                                    if (isFinalizing) return@Surface
                                    haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                    finalizeRecordedVideo()
                                },
                                shape = CircleShape,
                                color = InkPrimary,
                                modifier = Modifier.height(46.dp)
                            ) {
                                Row(
                                    modifier = Modifier.padding(horizontal = 16.dp),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                                ) {
                                    if (isFinalizing) {
                                        CircularProgressIndicator(
                                            modifier = Modifier.size(16.dp),
                                            color = PureBlack,
                                            strokeWidth = 2.dp
                                        )
                                    } else {
                                        Icon(
                                            imageVector = Icons.Rounded.Check,
                                            contentDescription = "Done",
                                            tint = PureBlack,
                                            modifier = Modifier.size(18.dp)
                                        )
                                        Text(
                                            text = "Done",
                                            color = PureBlack,
                                            fontSize = 13.sp,
                                            fontWeight = FontWeight.SemiBold
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else {
            BuildSceneSheet(
                capture = finalizedCapture!!,
                defaultName = defaultName,
                secondaryActionLabel = "Add more",
                onSecondaryAction = {
                    finalizedCapture = null
                },
                onStartBuild = { cfg ->
                    val started = onStartTraining(cfg)
                    if (started) {
                        trainingSubmitted.set(true)
                    }
                    started
                },
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .fillMaxWidth()
            )
        }
    }
}

/**
 * Shared minimalist Post-Capture / Post-Video-Import Build Sheet.
 * Always reconstructs the full captured space and objects (`cropEnabled = false`);
 * optional post-hoc background crop remains available in the 3D viewer.
 */
@Composable
fun BuildSceneSheet(
    capture: CaptureResult,
    defaultName: String,
    secondaryActionLabel: String,
    onSecondaryAction: () -> Unit,
    onStartBuild: (PendingBuildConfig) -> Boolean,
    modifier: Modifier = Modifier
) {
    val haptics = LocalHapticFeedback.current
    var sceneName by remember(capture.sceneId) { mutableStateOf(defaultName) }
    var selectedScanMode by remember(capture.sceneId) { mutableStateOf(capture.suggestedScanMode) }
    var selectedPreset by remember(capture.sceneId) { mutableStateOf(TrainQualityPreset.TURBO) }
    var cleanEnabled by remember(capture.sceneId) {
        mutableStateOf(capture.suggestedScanMode == ScanMode.OBJECT)
    }
    var submitted by remember(capture.sceneId) { mutableStateOf(false) }

    Surface(
        color = CarbonSurface,
        shape = RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp),
        modifier = modifier.navigationBarsPadding()
    ) {
        Column(modifier = Modifier.padding(horizontal = 22.dp, vertical = 14.dp)) {
            Box(
                modifier = Modifier
                    .align(Alignment.CenterHorizontally)
                    .padding(bottom = 16.dp)
                    .size(width = 36.dp, height = 4.dp)
                    .clip(CircleShape)
                    .background(InkTertiary)
            )

            BasicTextField(
                value = sceneName,
                onValueChange = { sceneName = it },
                singleLine = true,
                cursorBrush = SolidColor(OpticAmber),
                textStyle = TextStyle(
                    color = InkPrimary,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.SemiBold,
                    letterSpacing = (-0.4).sp
                ),
                modifier = Modifier.fillMaxWidth()
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = "${capture.frameCount} sharp frames · 3D Gaussian Splatting (SOG)",
                style = TabularNumStyle,
                color = InkSecondary,
                fontSize = 13.sp
            )

            Spacer(modifier = Modifier.height(16.dp))

            // Scenario Switcher: Object 360° vs Space Walkthrough
            Surface(
                color = CarbonElevated,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    ScanMode.entries.forEach { mode ->
                        val active = selectedScanMode == mode
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                if (selectedScanMode != mode) {
                                    selectedScanMode = mode
                                    cleanEnabled = mode == ScanMode.OBJECT
                                }
                            },
                            color = if (active) CarbonControl else Color.Transparent,
                            shape = RoundedCornerShape(11.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Column(
                                modifier = Modifier.padding(vertical = 9.dp, horizontal = 8.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(
                                    text = mode.label,
                                    color = if (active) InkPrimary else InkSecondary,
                                    fontSize = 13.5.sp,
                                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium
                                )
                                Text(
                                    text = if (mode == ScanMode.OBJECT) "360° Subject" else "Room / Scene",
                                    color = if (active) OpticAmber else InkTertiary,
                                    fontSize = 11.sp
                                )
                            }
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(10.dp))

            // Precision segmented Gaussian quality tier control
            Surface(
                color = CarbonElevated,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(4.dp),
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    TrainQualityPreset.entries.forEach { preset ->
                        val selected = preset == selectedPreset
                        Surface(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                selectedPreset = preset
                            },
                            color = if (selected) CarbonControl else Color.Transparent,
                            shape = RoundedCornerShape(11.dp),
                            modifier = Modifier.weight(1f)
                        ) {
                            Column(
                                modifier = Modifier.padding(vertical = 9.dp),
                                horizontalAlignment = Alignment.CenterHorizontally
                            ) {
                                Text(
                                    text = preset.label,
                                    color = if (selected) InkPrimary else InkSecondary,
                                    fontSize = 13.sp,
                                    fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
                                )
                                Text(
                                    text = preset.estimatedLabel(capture.frameCount),
                                    style = TabularNumStyle,
                                    color = if (selected) OpticAmber else InkTertiary,
                                    fontSize = 11.sp
                                )
                            }
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(14.dp))

            Surface(
                onClick = {
                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                    cleanEnabled = !cleanEnabled
                },
                color = CarbonElevated,
                shape = RoundedCornerShape(14.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 10.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .padding(end = 12.dp)
                    ) {
                        Text(
                            text = if (selectedScanMode == ScanMode.OBJECT) {
                                "Clean background clutter"
                            } else {
                                "High-confidence regions only"
                            },
                            color = InkPrimary,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Medium
                        )
                        Text(
                            text = if (selectedScanMode == ScanMode.OBJECT) {
                                "Keeps a crisp subject and hides distant noise"
                            } else {
                                "Hides sparsely observed edges and floating artifacts"
                            },
                            color = InkSecondary,
                            fontSize = 11.5.sp
                        )
                    }
                    Switch(
                        checked = cleanEnabled,
                        onCheckedChange = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            cleanEnabled = it
                        },
                        colors = SwitchDefaults.colors(
                            checkedThumbColor = PureBlack,
                            checkedTrackColor = OpticAmber,
                            uncheckedThumbColor = InkSecondary,
                            uncheckedTrackColor = CarbonControl
                        )
                    )
                }
            }

            Spacer(modifier = Modifier.height(18.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Button(
                    onClick = onSecondaryAction,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = CarbonElevated,
                        contentColor = InkPrimary
                    ),
                    modifier = Modifier
                        .weight(1f)
                        .height(52.dp)
                ) {
                    Text(secondaryActionLabel, fontWeight = FontWeight.Medium, fontSize = 15.sp)
                }
                Button(
                    onClick = {
                        if (submitted) return@Button
                        submitted = true
                        haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                        val started = onStartBuild(
                            PendingBuildConfig(
                                capture = capture,
                                sceneName = sceneName.trim().ifEmpty { defaultName },
                                preset = selectedPreset,
                                cropEnabled = false,
                                cropRadiusMeters = if (selectedScanMode == ScanMode.OBJECT) 1.5f else 2.5f,
                                cleanEnabled = cleanEnabled,
                                minConfidence = if (selectedScanMode == ScanMode.OBJECT) 0.24f else 0.18f,
                                scanMode = selectedScanMode
                            )
                        )
                        if (!started) {
                            submitted = false
                        }
                    },
                    enabled = !submitted,
                    shape = CircleShape,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = InkPrimary,
                        contentColor = PureBlack
                    ),
                    modifier = Modifier
                        .weight(1.7f)
                        .height(52.dp)
                ) {
                    Text(
                        text = "Build 3D",
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 15.sp
                    )
                }
            }
        }
    }
}

@Composable
private fun FreeformShutterButton(
    isRecording: Boolean,
    enabled: Boolean,
    progress: Float,
    onToggle: () -> Unit
) {
    val innerSize by animateDpAsState(
        targetValue = if (isRecording) 26.dp else 56.dp,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "shutterSize"
    )
    val innerCorner by animateDpAsState(
        targetValue = if (isRecording) 8.dp else 28.dp,
        animationSpec = spring(stiffness = Spring.StiffnessMediumLow),
        label = "shutterCorner"
    )
    val innerColor by animateColorAsState(
        targetValue = if (isRecording) ShutterRed else InkPrimary,
        label = "shutterColor"
    )

    Box(
        modifier = Modifier
            .size(92.dp)
            .clickable(
                enabled = enabled,
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = onToggle
            ),
        contentAlignment = Alignment.Center
    ) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val strokeW = 3.2.dp.toPx()
            val inset = strokeW
            val arcSize = androidx.compose.ui.geometry.Size(
                size.width - inset * 2,
                size.height - inset * 2
            )
            val topLeft = Offset(inset, inset)

            // Subtle base track
            drawArc(
                color = InkPrimary.copy(alpha = 0.22f),
                startAngle = -90f,
                sweepAngle = 360f,
                useCenter = false,
                topLeft = topLeft,
                size = arcSize,
                style = Stroke(width = strokeW, cap = StrokeCap.Round)
            )
            // Warm optical amber frame progress sweep
            if (progress > 0f) {
                drawArc(
                    color = OpticAmber,
                    startAngle = -90f,
                    sweepAngle = 360f * progress,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = Stroke(width = strokeW, cap = StrokeCap.Round)
                )
            }
        }

        Box(
            modifier = Modifier
                .size(68.dp)
                .clip(CircleShape)
                .background(PureBlack.copy(alpha = 0.45f)),
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .size(innerSize)
                    .clip(RoundedCornerShape(innerCorner))
                    .background(if (enabled) innerColor else InkTertiary)
            )
        }
    }
}

@Composable
private fun ImuCoveragePill(
    coveredSectorsMask: Int,
    angularSpeedRadS: Float,
    movingTooFast: Boolean
) {
    val coveredCount = Integer.bitCount(coveredSectorsMask and 0xFFF)
    val steady = angularSpeedRadS <= 0.32f
    val ringAccent = when {
        movingTooFast -> ShutterRed
        coveredCount >= 8 -> SignalGreen
        steady -> OpticAmber
        else -> InkPrimary.copy(alpha = 0.85f)
    }

    Surface(
        color = PureBlack.copy(alpha = 0.52f),
        shape = CircleShape
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Canvas(modifier = Modifier.size(18.dp)) {
                val stroke = 2.dp.toPx()
                val pad = stroke / 2f
                val arcSize = androidx.compose.ui.geometry.Size(
                    size.width - stroke,
                    size.height - stroke
                )
                val tl = Offset(pad, pad)
                val sweep = 22f
                for (s in 0 until 12) {
                    val lit = (coveredSectorsMask and (1 shl s)) != 0
                    drawArc(
                        color = if (lit) ringAccent else InkPrimary.copy(alpha = 0.22f),
                        startAngle = -90f + s * 30f + 4f,
                        sweepAngle = sweep,
                        useCenter = false,
                        topLeft = tl,
                        size = arcSize,
                        style = Stroke(width = stroke, cap = StrokeCap.Round)
                    )
                }
            }
            Text(
                text = "$coveredCount/12",
                style = TabularNumStyle,
                color = if (movingTooFast) ShutterRed else InkPrimary,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }
}
