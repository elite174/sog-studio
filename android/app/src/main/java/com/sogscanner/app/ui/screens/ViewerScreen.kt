package com.sogscanner.app.ui.screens

import android.annotation.SuppressLint
import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.webkit.JavascriptInterface
import android.webkit.WebChromeClient
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.HelpOutline
import androidx.compose.material.icons.rounded.CenterFocusStrong
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.IosShare
import androidx.compose.material.icons.rounded.OpenInFull
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Rotate90DegreesCw
import androidx.compose.material.icons.rounded.ScreenRotation
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.webkit.WebViewAssetLoader
import com.sogscanner.app.data.SceneStore
import com.sogscanner.app.data.SogScene
import com.sogscanner.app.engine.NativeSogEngine
import com.sogscanner.app.engine.SphereCropConfig
import com.sogscanner.app.export.SceneExportSheetHost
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
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import kotlin.math.PI
import kotlin.math.asin

private enum class ViewerRenderMode(val param: String, val label: String) {
    WEBGL("webgl", "WebGL2"),
    HD("webgpu", "WebGPU HD"),
    TURBO("turbo", "Turbo");

    fun next(): ViewerRenderMode = when (this) {
        WEBGL -> HD
        HD -> TURBO
        TURBO -> WEBGL
    }
}

private enum class ViewerNavMode(val jsId: String, val label: String, val hint: String) {
    ORBIT(
        jsId = "orbit",
        label = "Orbit",
        hint = "1 finger: rotate · 2 fingers: zoom & pan · Double-tap: focus on detail"
    ),
    FLY(
        jsId = "fly",
        label = "Free",
        hint = "Left stick: move · ▲/▼: altitude · Right drag: look · Double-tap: fly to point"
    );

    companion object {
        fun fromJs(id: String?): ViewerNavMode = if (id == "fly") FLY else ORBIT
    }
}

@SuppressLint("SetJavaScriptEnabled")
@Composable
fun ViewerScreen(
    initialScene: SogScene,
    store: SceneStore,
    onBack: () -> Unit,
    onShare: (SogScene) -> Unit
) {
    val context = LocalContext.current
    val haptics = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()

    var scene by remember(initialScene.id) { mutableStateOf(initialScene) }
    val reloadNonce = remember { java.util.concurrent.atomic.AtomicInteger(0) }
    var gyroWindowEnabled by remember(initialScene.id) { mutableStateOf(false) }
    var renderMode by remember { mutableStateOf(ViewerRenderMode.WEBGL) }
    var navMode by remember(initialScene.id) {
        mutableStateOf(
            if (initialScene.scanMode == "object") ViewerNavMode.ORBIT else ViewerNavMode.FLY
        )
    }
    var flySpeed by remember { mutableFloatStateOf(1.0f) }
    var viewerError by remember { mutableStateOf<String?>(null) }

    var hudVisible by remember { mutableStateOf(true) }
    var hintEpoch by remember { mutableStateOf(1) }
    var showGestureHint by remember { mutableStateOf(true) }
    var showHelpDialog by remember { mutableStateOf(false) }
    var showRenameDialog by remember { mutableStateOf(false) }

    var showToolsPanel by remember { mutableStateOf(false) }
    var showExportSheet by remember { mutableStateOf(false) }
    var cleanEnabled by remember(scene.id) { mutableStateOf(scene.cleanEnabled) }
    var minConfidence by remember(scene.id) { mutableFloatStateOf(scene.minConfidence.coerceIn(0.08f, 0.75f)) }
    var cropEnabled by remember(scene.id) { mutableStateOf(scene.cropEnabled) }
    var cropRadius by remember(scene.id) { mutableFloatStateOf(scene.cropRadiusMeters.coerceIn(0.35f, 3.5f)) }
    var isRepacking by remember { mutableStateOf(false) }
    var statusToast by remember { mutableStateOf<String?>(null) }
    var statusToastIsError by remember { mutableStateOf(false) }

    val orientationChannel = remember(scene.id) {
        Channel<Triple<Float, Float, Float>>(Channel.CONFLATED)
    }
    val webViewRef = remember { java.util.concurrent.atomic.AtomicReference<WebView?>(null) }

    // Honor Android predictive Back when tools panel or help modal is open
    BackHandler(enabled = showToolsPanel || showHelpDialog) {
        if (showHelpDialog) {
            showHelpDialog = false
        } else if (showToolsPanel) {
            cleanEnabled = scene.cleanEnabled
            minConfidence = scene.minConfidence.coerceIn(0.08f, 0.75f)
            cropEnabled = scene.cropEnabled
            cropRadius = scene.cropRadiusMeters.coerceIn(0.35f, 3.5f)
            showToolsPanel = false
        }
    }

    LaunchedEffect(hudVisible) {
        webViewRef.get()?.evaluateJavascript(
            "window.setHudVisible && window.setHudVisible($hudVisible);",
            null
        )
    }

    LaunchedEffect(showToolsPanel, showHelpDialog, showExportSheet, showRenameDialog) {
        val suppressed = showToolsPanel || showHelpDialog || showExportSheet || showRenameDialog
        webViewRef.get()?.evaluateJavascript(
            "window.setOverlaySuppressed && window.setOverlaySuppressed($suppressed);",
            null
        )
    }

    LaunchedEffect(scene.id) {
        for ((rx, ry, rz) in orientationChannel) {
            val updated = withContext(Dispatchers.IO) {
                store.updateSceneOrientation(scene.id, rx, ry, rz)
            }
            if (updated != null) {
                scene = updated
            }
        }
    }

    LaunchedEffect(hintEpoch) {
        showGestureHint = true
        delay(3400)
        showGestureHint = false
    }

    LaunchedEffect(statusToast) {
        if (statusToast != null) {
            delay(2200)
            statusToast = null
        }
    }

    val assetLoader = remember(context) {
        WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(context))
            .addPathHandler("/sogs/", WebViewAssetLoader.InternalStoragePathHandler(context, store.scenesRoot))
            .build()
    }

    val initialRotForUrl = remember(scene.id) {
        Triple(scene.rotOffsetX, scene.rotOffsetY, scene.rotOffsetZ)
    }
    val initialNavForUrl = remember(scene.id) {
        if (scene.scanMode == "object") "orbit" else "fly"
    }
    val wantThumbForUrl = remember(scene.id) {
        if (!scene.isDemo && scene.thumbFile == null) "1" else "0"
    }
    val viewerUrl = remember(scene.id) {
        val contentUrl = "https://appassets.androidplatform.net/sogs/${scene.id}/scene.sog?v=0"
        "https://appassets.androidplatform.net/assets/viewer/index.html?content=${
            android.net.Uri.encode(contentUrl)
        }&noui=1&mode=webgl&scanMode=${
            android.net.Uri.encode(scene.scanMode)
        }&navMode=$initialNavForUrl&wantThumb=$wantThumbForUrl&rx=${
            initialRotForUrl.first
        }&ry=${initialRotForUrl.second}&rz=${initialRotForUrl.third}"
    }

    val lifecycleOwner = androidx.lifecycle.compose.LocalLifecycleOwner.current
    val currentGyroEnabled by rememberUpdatedState(gyroWindowEnabled)

    val gyroController = remember(context) {
        object {
            private val sm = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
            private val sensor = sm?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
                ?: sm?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
            private var activeListener: SensorEventListener? = null

            fun start() {
                webViewRef.get()?.let { wv ->
                    wv.evaluateJavascript("window.setGyroEnabled && window.setGyroEnabled(true);", null)
                }
                if (activeListener != null || sm == null || sensor == null) return
                val refRot = FloatArray(9)
                val curRot = FloatArray(9)
                var hasRef = false
                var lastDispatchNs = 0L

                val listener = object : SensorEventListener {
                    override fun onSensorChanged(event: SensorEvent) {
                        if (event.timestamp - lastDispatchNs < 15_500_000L) return
                        lastDispatchNs = event.timestamp
                        SensorManager.getRotationMatrixFromVector(curRot, event.values)
                        if (!hasRef) {
                            System.arraycopy(curRot, 0, refRot, 0, 9)
                            hasRef = true
                            return
                        }
                        val dzX = refRot[0] * curRot[2] + refRot[3] * curRot[5] + refRot[6] * curRot[8]
                        val dzY = refRot[1] * curRot[2] + refRot[4] * curRot[5] + refRot[7] * curRot[8]
                        val radToDeg = (180.0 / PI).toFloat()
                        val yawDeg = asin(dzX.coerceIn(-1f, 1f)) * radToDeg * 1.45f
                        val pitchDeg = asin(dzY.coerceIn(-1f, 1f)) * radToDeg * 1.45f
                        val view = webViewRef.get() ?: return
                        view.evaluateJavascript(
                            "window.setGyroParallax && window.setGyroParallax(${
                                String.format(java.util.Locale.US, "%.2f", yawDeg)
                            }, ${
                                String.format(java.util.Locale.US, "%.2f", pitchDeg)
                            });",
                            null
                        )
                    }

                    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
                }
                activeListener = listener
                sm.registerListener(listener, sensor, SensorManager.SENSOR_DELAY_GAME)
            }

            fun stop() {
                val listener = activeListener
                if (listener != null) {
                    activeListener = null
                    sm?.unregisterListener(listener)
                }
                webViewRef.get()?.let { wv ->
                    wv.evaluateJavascript("window.setGyroEnabled && window.setGyroEnabled(false);", null)
                }
            }
        }
    }

    DisposableEffect(gyroWindowEnabled) {
        if (gyroWindowEnabled && lifecycleOwner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.RESUMED)) {
            gyroController.start()
        } else {
            gyroController.stop()
        }
        onDispose {
            gyroController.stop()
        }
    }

    DisposableEffect(lifecycleOwner) {
        val observer = androidx.lifecycle.LifecycleEventObserver { _, event ->
            when (event) {
                androidx.lifecycle.Lifecycle.Event.ON_PAUSE -> {
                    gyroController.stop()
                    webViewRef.get()?.let { wv ->
                        wv.evaluateJavascript("window.releaseViewerInputs && window.releaseViewerInputs();", null)
                        wv.onPause()
                    }
                }
                androidx.lifecycle.Lifecycle.Event.ON_RESUME -> {
                    webViewRef.get()?.onResume()
                    if (currentGyroEnabled) {
                        gyroController.start()
                    }
                }
                else -> {}
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            gyroController.stop()
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    fun switchNavMode(target: ViewerNavMode) {
        if (navMode == target) return
        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        navMode = target
        hintEpoch += 1
        webViewRef.get()?.evaluateJavascript(
            "window.setNavMode && window.setNavMode(${JSONObject.quote(target.jsId)});",
            null
        )
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(PureBlack)
    ) {
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                WebView(ctx).apply {
                    webViewRef.set(this)
                    layoutParams = android.view.ViewGroup.LayoutParams(
                        android.view.ViewGroup.LayoutParams.MATCH_PARENT,
                        android.view.ViewGroup.LayoutParams.MATCH_PARENT
                    )
                    setLayerType(android.view.View.LAYER_TYPE_HARDWARE, null)
                    setBackgroundColor(0xFF000000.toInt())
                    isFocusable = true
                    isFocusableInTouchMode = true
                    overScrollMode = android.view.View.OVER_SCROLL_NEVER
                    setOnTouchListener { v, ev ->
                        if (ev.actionMasked == android.view.MotionEvent.ACTION_DOWN ||
                            ev.actionMasked == android.view.MotionEvent.ACTION_POINTER_DOWN
                        ) {
                            v.parent?.requestDisallowInterceptTouchEvent(true)
                        }
                        false
                    }
                    settings.javaScriptEnabled = true
                    settings.domStorageEnabled = true
                    settings.allowFileAccess = false
                    settings.allowContentAccess = false
                    settings.cacheMode = WebSettings.LOAD_DEFAULT
                    settings.mediaPlaybackRequiresUserGesture = false

                    addJavascriptInterface(
                        object {
                            @JavascriptInterface
                            fun onViewerEvent(event: String, payloadJson: String) {
                                post {
                                    try {
                                        val obj = JSONObject(payloadJson)
                                        when (event) {
                                            "ready" -> {
                                                viewerError = null
                                                when (obj.optString("renderer", "")) {
                                                    "WebGL2" -> renderMode = ViewerRenderMode.WEBGL
                                                    "WebGPU Turbo" -> renderMode = ViewerRenderMode.TURBO
                                                    "WebGPU HD" -> renderMode = ViewerRenderMode.HD
                                                }
                                                val jsNav = obj.optString("navMode", "")
                                                if (jsNav.isNotEmpty()) {
                                                    navMode = ViewerNavMode.fromJs(jsNav)
                                                }
                                                evaluateJavascript(
                                                    "window.setHudVisible && window.setHudVisible($hudVisible);",
                                                    null
                                                )
                                                if (currentGyroEnabled && lifecycleOwner.lifecycle.currentState.isAtLeast(androidx.lifecycle.Lifecycle.State.RESUMED)) {
                                                    evaluateJavascript("window.setGyroEnabled && window.setGyroEnabled(true);", null)
                                                }
                                            }
                                            "navMode" -> {
                                                navMode = ViewerNavMode.fromJs(obj.optString("navMode", obj.optString("mode", "orbit")))
                                            }
                                            "flySpeed" -> {
                                                flySpeed = obj.optDouble("speed", 1.0).toFloat()
                                            }
                                            "tap" -> {
                                                if (!showToolsPanel && !showHelpDialog) {
                                                    hudVisible = !hudVisible
                                                } else {
                                                    showToolsPanel = false
                                                    showHelpDialog = false
                                                }
                                            }
                                            "orientation" -> {
                                                val rx = obj.optDouble("rx", 0.0).toFloat()
                                                val ry = obj.optDouble("ry", 0.0).toFloat()
                                                val rz = obj.optDouble("rz", 0.0).toFloat()
                                                orientationChannel.trySend(Triple(rx, ry, rz))
                                            }
                                            "thumbnail" -> {
                                                val dataUrl = obj.optString("dataUrl", "")
                                                if (dataUrl.isNotBlank() && !scene.isDemo) {
                                                    scope.launch {
                                                        val updated = store.saveThumbnailDataUrl(scene.id, dataUrl)
                                                        if (updated != null) scene = updated
                                                    }
                                                }
                                            }
                                            "error" -> {
                                                viewerError = obj.optString("message", "Failed to open scene")
                                            }
                                        }
                                    } catch (_: Exception) {
                                    }
                                }
                            }
                        },
                        "SogBridge"
                    )

                    webChromeClient = object : WebChromeClient() {
                        override fun onConsoleMessage(msg: android.webkit.ConsoleMessage): Boolean {
                            android.util.Log.d(
                                "SogViewer",
                                "${msg.messageLevel()}: ${msg.message()} (${msg.sourceId()}:${msg.lineNumber()})"
                            )
                            return true
                        }
                    }
                    webViewClient = object : WebViewClient() {
                        override fun shouldInterceptRequest(
                            view: WebView,
                            request: WebResourceRequest
                        ): WebResourceResponse? {
                            val resp = assetLoader.shouldInterceptRequest(request.url) ?: return null
                            val path = request.url.path ?: ""
                            val (mime, cacheHeader) = when {
                                path.endsWith(".js") -> "application/javascript" to "public, max-age=31536000, immutable"
                                path.endsWith(".css") -> "text/css" to "public, max-age=31536000, immutable"
                                path.endsWith(".html") -> "text/html" to "no-cache"
                                path.endsWith(".sog") -> "application/octet-stream" to "no-store"
                                else -> (resp.mimeType ?: "application/octet-stream") to "no-cache"
                            }
                            val headers = mapOf(
                                "Cache-Control" to cacheHeader,
                                "Access-Control-Allow-Origin" to "*"
                            )
                            return WebResourceResponse(mime, resp.encoding ?: "UTF-8", 200, "OK", headers, resp.data)
                        }
                    }
                    tag = viewerUrl
                    loadUrl(viewerUrl)
                }
            },
            update = { webView ->
                if (webView.tag != viewerUrl) {
                    webView.tag = viewerUrl
                    webView.loadUrl(viewerUrl)
                }
            },
            onRelease = { webView ->
                webViewRef.compareAndSet(webView, null)
                webView.stopLoading()
                webView.removeJavascriptInterface("SogBridge")
                webView.onPause()
                webView.loadUrl("about:blank")
                webView.clearHistory()
                webView.removeAllViews()
                webView.destroy()
            }
        )

        // Top HUD bar
        AnimatedVisibility(
            visible = hudVisible,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier.align(Alignment.TopCenter)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(
                        Brush.verticalGradient(
                            listOf(PureBlack.copy(alpha = 0.76f), Color.Transparent)
                        )
                    )
                    .statusBarsPadding()
                    .padding(horizontal = 12.dp, vertical = 8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    IconButton(
                        onClick = onBack,
                        modifier = Modifier
                            .size(48.dp)
                            .padding(3.dp)
                            .clip(CircleShape)
                            .background(CarbonSurface.copy(alpha = 0.82f))
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = "Back to library",
                            tint = InkPrimary,
                            modifier = Modifier.size(20.dp)
                        )
                    }

                    Column(
                        modifier = Modifier
                            .weight(1f)
                            .clip(RoundedCornerShape(12.dp))
                            .clickable(enabled = !scene.isDemo) {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                showRenameDialog = true
                            }
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(5.dp)
                        ) {
                            Text(
                                text = scene.name,
                                color = InkPrimary,
                                fontSize = 15.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                            if (!scene.isDemo) {
                                Icon(
                                    imageVector = Icons.Rounded.Edit,
                                    contentDescription = "Rename scene",
                                    tint = InkSecondary.copy(alpha = 0.75f),
                                    modifier = Modifier.size(13.dp)
                                )
                            }
                        }
                        Text(
                            text = buildString {
                                append(scene.formatBadge)
                                if (scene.splatCount > 0) {
                                    append("  ·  ${scene.formattedSplats}")
                                }
                                append("  ·  ${scene.formattedSize}")
                            },
                            style = TabularNumStyle,
                            color = InkSecondary,
                            fontSize = 11.5.sp,
                            maxLines = 1
                        )
                    }

                    IconButton(
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            showHelpDialog = true
                        },
                        modifier = Modifier
                            .size(48.dp)
                            .padding(3.dp)
                            .clip(CircleShape)
                            .background(CarbonSurface.copy(alpha = 0.82f))
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.HelpOutline,
                            contentDescription = "Camera controls help",
                            tint = InkSecondary,
                            modifier = Modifier.size(20.dp)
                        )
                    }

                    IconButton(
                        onClick = {
                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            showExportSheet = true
                        },
                        modifier = Modifier
                            .size(48.dp)
                            .padding(3.dp)
                            .clip(CircleShape)
                            .background(CarbonSurface.copy(alpha = 0.82f))
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.IosShare,
                            contentDescription = "Save and share",
                            tint = InkPrimary,
                            modifier = Modifier.size(19.dp)
                        )
                    }
                }
            }
        }

        // Mode-aware contextual gesture hint pill (top-center below header so it never overlaps thumbstick!)
        AnimatedVisibility(
            visible = showGestureHint && hudVisible && !showToolsPanel && !showHelpDialog,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 66.dp, start = 20.dp, end = 20.dp)
        ) {
            Surface(
                color = CarbonSurface.copy(alpha = 0.84f),
                shape = CircleShape
            ) {
                Text(
                    text = navMode.hint,
                    color = InkPrimary.copy(alpha = 0.82f),
                    fontSize = 11.5.sp,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                )
            }
        }

        // Status / repack toast
        AnimatedVisibility(
            visible = statusToast != null,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.TopCenter)
                .statusBarsPadding()
                .padding(top = 70.dp)
        ) {
            Surface(
                color = CarbonElevated.copy(alpha = 0.95f),
                shape = CircleShape
            ) {
                Text(
                    text = statusToast ?: "",
                    style = TabularNumStyle,
                    color = if (statusToastIsError) ShutterRed else SignalGreen,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                )
            }
        }

        // Recovery card if WebGPU encounters a driver issue
        viewerError?.let { err ->
            Surface(
                color = CarbonSurface,
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .align(Alignment.Center)
                    .padding(28.dp)
            ) {
                Column(
                    modifier = Modifier.padding(22.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(text = err, color = InkPrimary, fontSize = 14.sp)
                    Spacer(modifier = Modifier.height(14.dp))
                    Button(
                        onClick = {
                            viewerError = null
                            val next = renderMode.next()
                            renderMode = next
                            webViewRef.get()?.evaluateJavascript(
                                "window.switchRenderMode && window.switchRenderMode(${JSONObject.quote(next.param)});",
                                null
                            )
                        },
                        shape = CircleShape,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = InkPrimary,
                            contentColor = PureBlack
                        )
                    ) {
                        Text("Switch to ${renderMode.next().label}", fontWeight = FontWeight.SemiBold)
                    }
                }
            }
        }

        // Bottom Navigation & Tools Dock
        AnimatedVisibility(
            visible = hudVisible,
            enter = fadeIn(),
            exit = fadeOut(),
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 14.dp, vertical = 14.dp)
        ) {
            Column(
                modifier = Modifier.fillMaxWidth(),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                // Unified Scene & Camera Settings Panel
                AnimatedVisibility(
                    visible = showToolsPanel,
                    enter = slideInVertically { it / 2 } + fadeIn(),
                    exit = slideOutVertically { it / 2 } + fadeOut()
                ) {
                    Surface(
                        color = CarbonSurface.copy(alpha = 0.97f),
                        shape = RoundedCornerShape(20.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(bottom = 10.dp)
                    ) {
                        Column(
                            modifier = Modifier
                                .verticalScroll(rememberScrollState())
                                .padding(horizontal = 18.dp, vertical = 16.dp),
                            verticalArrangement = Arrangement.spacedBy(14.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "View & Scene Settings",
                                    color = InkPrimary,
                                    fontSize = 16.sp,
                                    fontWeight = FontWeight.SemiBold
                                )
                                IconButton(
                                    onClick = { showToolsPanel = false },
                                    modifier = Modifier.size(36.dp)
                                ) {
                                    Icon(
                                        imageVector = Icons.Rounded.Close,
                                        contentDescription = "Close panel",
                                        tint = InkSecondary,
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                            }

                            // 1. Quick Camera Views ("Home View" & "Overview")
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                ToolActionChip(
                                    icon = Icons.Rounded.CenterFocusStrong,
                                    label = "Home view",
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        webViewRef.get()?.evaluateJavascript(
                                            "window.resetModelAndCamera && window.resetModelAndCamera(false);",
                                            null
                                        )
                                        showToolsPanel = false
                                    },
                                    modifier = Modifier.weight(1f)
                                )
                                ToolActionChip(
                                    icon = Icons.Rounded.OpenInFull,
                                    label = "Fit scene",
                                    onClick = {
                                        haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                        navMode = ViewerNavMode.ORBIT
                                        webViewRef.get()?.evaluateJavascript(
                                            "window.frameWholeScene && window.frameWholeScene();",
                                            null
                                        )
                                        showToolsPanel = false
                                    },
                                    modifier = Modifier.weight(1f)
                                )
                            }

                            // 2. Model Orientation (X / Y / Z 90° + Reset)
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(
                                    text = "Model alignment",
                                    color = InkSecondary,
                                    fontSize = 12.5.sp,
                                    fontWeight = FontWeight.Medium
                                )
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    ToolSmallButton(
                                        icon = Icons.Rounded.Rotate90DegreesCw,
                                        label = "Pitch",
                                        onClick = {
                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            webViewRef.get()?.evaluateJavascript(
                                                "window.rotateModelAxis && window.rotateModelAxis('x', 90);",
                                                null
                                            )
                                        },
                                        modifier = Modifier.weight(1f)
                                    )
                                    ToolSmallButton(
                                        icon = Icons.Rounded.Rotate90DegreesCw,
                                        label = "Yaw",
                                        onClick = {
                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            webViewRef.get()?.evaluateJavascript(
                                                "window.rotateModelAxis && window.rotateModelAxis('y', 90);",
                                                null
                                            )
                                        },
                                        modifier = Modifier.weight(1f)
                                    )
                                    ToolSmallButton(
                                        icon = Icons.Rounded.ScreenRotation,
                                        label = "Roll",
                                        onClick = {
                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            webViewRef.get()?.evaluateJavascript(
                                                "window.rotateModelAxis && window.rotateModelAxis('z', -90);",
                                                null
                                            )
                                        },
                                        modifier = Modifier.weight(1f)
                                    )
                                    ToolSmallButton(
                                        icon = Icons.Rounded.Refresh,
                                        label = "0°",
                                        onClick = {
                                            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                            webViewRef.get()?.evaluateJavascript(
                                                "window.resetModelAndCamera && window.resetModelAndCamera(true);",
                                                null
                                            )
                                        },
                                        modifier = Modifier.weight(0.75f)
                                    )
                                }
                            }

                            // 3. Movement speed & Renderer quality
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "Camera speed",
                                    color = InkSecondary,
                                    fontSize = 13.sp
                                )
                                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    listOf(0.5f to "0.5×", 1.0f to "1×", 2.0f to "2×").forEach { (spd, lbl) ->
                                        val selected = kotlin.math.abs(flySpeed - spd) < 0.15f
                                        Surface(
                                            onClick = {
                                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                flySpeed = spd
                                                webViewRef.get()?.evaluateJavascript(
                                                    "window.setFlySpeed && window.setFlySpeed($spd);",
                                                    null
                                                )
                                            },
                                            shape = CircleShape,
                                            color = if (selected) OpticAmber else CarbonElevated
                                        ) {
                                            Text(
                                                text = lbl,
                                                style = TabularNumStyle,
                                                color = if (selected) PureBlack else InkPrimary,
                                                fontSize = 12.sp,
                                                fontWeight = FontWeight.SemiBold,
                                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp)
                                            )
                                        }
                                    }
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = "Renderer",
                                    color = InkSecondary,
                                    fontSize = 13.sp
                                )
                                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                                    ViewerRenderMode.entries.forEach { rm ->
                                        val selected = renderMode == rm
                                        Surface(
                                            onClick = {
                                                if (renderMode != rm) {
                                                    haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                                    renderMode = rm
                                                    webViewRef.get()?.evaluateJavascript(
                                                        "window.switchRenderMode && window.switchRenderMode(${JSONObject.quote(rm.param)});",
                                                        null
                                                    )
                                                }
                                            },
                                            shape = CircleShape,
                                            color = if (selected) InkPrimary else CarbonElevated
                                        ) {
                                            Text(
                                                text = rm.label,
                                                color = if (selected) PureBlack else InkPrimary,
                                                fontSize = 11.5.sp,
                                                fontWeight = FontWeight.SemiBold,
                                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 7.dp)
                                            )
                                        }
                                    }
                                }
                            }

                            // 4. Splat Cleaning & Spherical Crop (when raw cache is available)
                            if (scene.hasRawSource) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(1.dp)
                                        .background(Color.White.copy(alpha = 0.08f))
                                )

                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Column(
                                        modifier = Modifier
                                            .weight(1f)
                                            .padding(end = 12.dp)
                                    ) {
                                        Text(
                                            text = "High-confidence regions only",
                                            color = InkPrimary,
                                            fontSize = 14.sp,
                                            fontWeight = FontWeight.Medium
                                        )
                                        Text(
                                            text = "Hide sparsely observed edges and floaters",
                                            color = InkSecondary,
                                            fontSize = 11.5.sp
                                        )
                                    }
                                    Switch(
                                        checked = cleanEnabled,
                                        onCheckedChange = { cleanEnabled = it },
                                        colors = SwitchDefaults.colors(
                                            checkedThumbColor = PureBlack,
                                            checkedTrackColor = OpticAmber,
                                            uncheckedThumbColor = InkSecondary,
                                            uncheckedTrackColor = CarbonElevated
                                        )
                                    )
                                }

                                if (cleanEnabled) {
                                    Text(
                                        text = "${(minConfidence * 100).toInt()}%",
                                        style = TabularNumStyle,
                                        color = OpticAmber,
                                        fontSize = 20.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.align(Alignment.CenterHorizontally)
                                    )
                                    OpticalRulerSlider(
                                        value = minConfidence,
                                        onValueChange = { minConfidence = it },
                                        valueRange = 0.08f..0.75f
                                    )
                                }

                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = "Spherical radius crop",
                                        color = InkPrimary,
                                        fontSize = 14.sp,
                                        fontWeight = FontWeight.Medium
                                    )
                                    Switch(
                                        checked = cropEnabled,
                                        onCheckedChange = { cropEnabled = it },
                                        colors = SwitchDefaults.colors(
                                            checkedThumbColor = PureBlack,
                                            checkedTrackColor = OpticAmber,
                                            uncheckedThumbColor = InkSecondary,
                                            uncheckedTrackColor = CarbonElevated
                                        )
                                    )
                                }

                                if (cropEnabled) {
                                    Text(
                                        text = String.format(java.util.Locale.US, "%.2f m", cropRadius),
                                        style = TabularNumStyle,
                                        color = OpticAmber,
                                        fontSize = 20.sp,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.align(Alignment.CenterHorizontally)
                                    )
                                    OpticalRulerSlider(
                                        value = cropRadius,
                                        onValueChange = { cropRadius = it },
                                        valueRange = 0.35f..3.5f
                                    )
                                }

                                Button(
                                    onClick = {
                                        if (isRepacking) return@Button
                                        isRepacking = true
                                        scope.launch {
                                            val t0 = System.currentTimeMillis()
                                            val anchor = scene.anchorCenter ?: floatArrayOf(0f, 0f, 0f)
                                            val crop = if (cropEnabled) {
                                                SphereCropConfig(anchor[0], anchor[1], anchor[2], cropRadius)
                                            } else null
                                            val targetMinConf = if (cleanEnabled) minConfidence else 0f
                                            val res = withContext(Dispatchers.Default) {
                                                NativeSogEngine.repackWithCrop(
                                                    rawSourcePath = scene.rawSourceFile.absolutePath,
                                                    outputSogPath = scene.sogFile.absolutePath,
                                                    crop = crop,
                                                    minConfidence = targetMinConf
                                                )
                                            }
                                            val dtMs = System.currentTimeMillis() - t0
                                            if (res.ok && res.report != null) {
                                                haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                                                val updatedScene = withContext(Dispatchers.IO) {
                                                    store.writeMetadata(
                                                        dir = scene.sogFile.parentFile!!,
                                                        id = scene.id,
                                                        name = scene.name,
                                                        createdAtMs = scene.createdAtMs,
                                                        report = res.report,
                                                        frameCount = scene.frameCount,
                                                        anchorCenter = anchor,
                                                        cropEnabled = cropEnabled,
                                                        cropRadiusMeters = cropRadius,
                                                        isDemo = scene.isDemo,
                                                        rotOffsetX = scene.rotOffsetX,
                                                        rotOffsetY = scene.rotOffsetY,
                                                        rotOffsetZ = scene.rotOffsetZ,
                                                        cleanEnabled = cleanEnabled,
                                                        minConfidence = minConfidence,
                                                        scanMode = scene.scanMode
                                                    )
                                                    store.reload()
                                                    store.getScene(scene.id)
                                                }
                                                if (updatedScene != null) scene = updatedScene
                                                statusToastIsError = false
                                                statusToast = "Updated in ${dtMs} ms"
                                                val nextVer = reloadNonce.incrementAndGet()
                                                val hotUrl = "https://appassets.androidplatform.net/sogs/${scene.id}/scene.sog?v=$nextVer"
                                                webViewRef.get()?.evaluateJavascript(
                                                    "window.reloadSog && window.reloadSog(${JSONObject.quote(hotUrl)});",
                                                    null
                                                )
                                                showToolsPanel = false
                                            } else {
                                                statusToastIsError = true
                                                statusToast = res.error ?: "Failed to update scene"
                                            }
                                            isRepacking = false
                                        }
                                    },
                                    enabled = !isRepacking,
                                    shape = CircleShape,
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = InkPrimary,
                                        contentColor = PureBlack
                                    ),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(48.dp)
                                ) {
                                    if (isRepacking) {
                                        CircularProgressIndicator(
                                            modifier = Modifier.size(18.dp),
                                            color = PureBlack,
                                            strokeWidth = 2.dp
                                        )
                                    } else {
                                        Text("Apply refinement", fontWeight = FontWeight.SemiBold, fontSize = 14.sp)
                                    }
                                }
                            }
                        }
                    }
                }

                // Primary Bottom Bar: Clear [Orbit | Free] Switcher + Reset + Gyro + Tune (all >=48dp touch targets)
                Surface(
                    color = CarbonSurface.copy(alpha = 0.90f),
                    shape = CircleShape
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 6.dp, vertical = 5.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        // Segmented Camera Mode Switcher
                        Row(
                            modifier = Modifier
                                .clip(CircleShape)
                                .background(CarbonElevated)
                                .padding(3.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            ViewerNavMode.entries.forEach { mode ->
                                val active = navMode == mode
                                Surface(
                                    onClick = { switchNavMode(mode) },
                                    shape = CircleShape,
                                    color = if (active) OpticAmber else Color.Transparent,
                                    modifier = Modifier.height(38.dp)
                                ) {
                                    Box(
                                        contentAlignment = Alignment.Center,
                                        modifier = Modifier.padding(horizontal = 14.dp)
                                    ) {
                                        Text(
                                            text = mode.label,
                                            color = if (active) PureBlack else InkPrimary,
                                            fontSize = 13.sp,
                                            fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium
                                        )
                                    }
                                }
                            }
                        }

                        // Reset camera to home pose
                        IconButton(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                webViewRef.get()?.evaluateJavascript(
                                    "window.resetModelAndCamera && window.resetModelAndCamera(false);",
                                    null
                                )
                                statusToastIsError = false
                                statusToast = "Home view restored"
                            },
                            modifier = Modifier
                                .size(44.dp)
                                .clip(CircleShape)
                                .background(CarbonElevated.copy(alpha = 0.7f))
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.CenterFocusStrong,
                                contentDescription = "Reset camera to home view",
                                tint = InkPrimary,
                                modifier = Modifier.size(19.dp)
                            )
                        }

                        // Gyroscope spatial parallax toggle
                        IconButton(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val next = !gyroWindowEnabled
                                gyroWindowEnabled = next
                                statusToastIsError = false
                                statusToast = if (next) "Gyroscope on" else "Gyroscope off"
                            },
                            modifier = Modifier
                                .size(44.dp)
                                .clip(CircleShape)
                                .background(
                                    if (gyroWindowEnabled) OpticAmber.copy(alpha = 0.22f)
                                    else CarbonElevated.copy(alpha = 0.7f)
                                )
                        ) {
                            Canvas(modifier = Modifier.size(18.dp)) {
                                val tint = if (gyroWindowEnabled) OpticAmber else InkPrimary
                                val r = size.minDimension * 0.44f
                                val c = Offset(size.width * 0.5f, size.height * 0.5f)
                                drawCircle(
                                    color = tint,
                                    radius = r,
                                    center = c,
                                    style = Stroke(width = 1.6.dp.toPx())
                                )
                                drawLine(
                                    color = tint,
                                    start = Offset(c.x - r * 0.72f, c.y),
                                    end = Offset(c.x + r * 0.72f, c.y),
                                    strokeWidth = 1.4.dp.toPx()
                                )
                                drawCircle(
                                    color = tint,
                                    radius = 1.8.dp.toPx(),
                                    center = c
                                )
                            }
                        }

                        // Scene tools (alignment, whole-scene overview, speed, render mode, splat cleaning)
                        val filterActive = scene.cleanEnabled || scene.cropEnabled
                        IconButton(
                            onClick = {
                                haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                val opening = !showToolsPanel
                                if (!opening) {
                                    cleanEnabled = scene.cleanEnabled
                                    minConfidence = scene.minConfidence.coerceIn(0.08f, 0.75f)
                                    cropEnabled = scene.cropEnabled
                                    cropRadius = scene.cropRadiusMeters.coerceIn(0.35f, 3.5f)
                                }
                                showToolsPanel = opening
                            },
                            modifier = Modifier
                                .size(44.dp)
                                .clip(CircleShape)
                                .background(
                                    if (showToolsPanel) InkPrimary else CarbonElevated.copy(alpha = 0.7f)
                                )
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Icon(
                                    imageVector = Icons.Rounded.Tune,
                                    contentDescription = "View and scene settings",
                                    tint = when {
                                        showToolsPanel -> PureBlack
                                        filterActive -> OpticAmber
                                        else -> InkPrimary
                                    },
                                    modifier = Modifier.size(19.dp)
                                )
                                if (filterActive && !showToolsPanel) {
                                    Box(
                                        modifier = Modifier
                                            .align(Alignment.TopEnd)
                                            .padding(top = 1.dp)
                                            .size(6.dp)
                                            .clip(CircleShape)
                                            .background(OpticAmber)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        if (showHelpDialog) {
            AlertDialog(
                onDismissRequest = { showHelpDialog = false },
                containerColor = CarbonElevated,
                title = {
                    Text(
                        text = "3D Camera Controls",
                        color = InkPrimary,
                        fontSize = 18.sp,
                        fontWeight = FontWeight.SemiBold
                    )
                },
                text = {
                    Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                            Text(
                                text = "Free (walk inside the scene)",
                                color = OpticAmber,
                                fontSize = 13.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                text = "• Left stick — move smoothly forward, back, and sideways.\n" +
                                    "• ▲ / ▼ buttons on right — move up or down.\n" +
                                    "• Single-finger drag — look around.\n" +
                                    "• Pinch & two-finger drag — fly through and pan.\n" +
                                    "• Double-tap any point — fly smoothly toward it.",
                                color = InkSecondary,
                                fontSize = 13.sp,
                                lineHeight = 18.sp
                            )
                        }
                        Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                            Text(
                                text = "Orbit (inspect an object from outside)",
                                color = InkPrimary,
                                fontSize = 13.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                            Text(
                                text = "• One finger — orbit around the focus point.\n" +
                                    "• Two fingers — zoom and pan.\n" +
                                    "• Double-tap a detail — refocus pivot onto it.\n" +
                                    "• Single tap — hide or show controls.",
                                color = InkSecondary,
                                fontSize = 13.sp,
                                lineHeight = 18.sp
                            )
                        }
                    }
                },
                confirmButton = {
                    TextButton(onClick = { showHelpDialog = false }) {
                        Text("Got it", color = OpticAmber, fontWeight = FontWeight.SemiBold)
                    }
                }
            )
        }

        if (showRenameDialog) {
            var draftName by remember(scene.name) { mutableStateOf(scene.name) }
            AlertDialog(
                onDismissRequest = { showRenameDialog = false },
                containerColor = CarbonElevated,
                title = {
                    Text(
                        text = "Rename scene",
                        color = InkPrimary,
                        fontWeight = FontWeight.SemiBold
                    )
                },
                text = {
                    OutlinedTextField(
                        value = draftName,
                        onValueChange = { draftName = it.take(64) },
                        singleLine = true,
                        placeholder = { Text("Name", color = InkTertiary) },
                        colors = OutlinedTextFieldDefaults.colors(
                            focusedTextColor = InkPrimary,
                            unfocusedTextColor = InkPrimary,
                            focusedBorderColor = OpticAmber,
                            unfocusedBorderColor = CarbonControl,
                            cursorColor = OpticAmber
                        ),
                        modifier = Modifier.fillMaxWidth()
                    )
                },
                confirmButton = {
                    TextButton(
                        onClick = {
                            val clean = draftName.trim()
                            showRenameDialog = false
                            if (clean.isNotEmpty() && clean != scene.name) {
                                scope.launch {
                                    val updated = store.renameScene(scene.id, clean)
                                    if (updated != null) scene = updated
                                }
                            }
                        }
                    ) {
                        Text("Save", color = OpticAmber, fontWeight = FontWeight.SemiBold)
                    }
                },
                dismissButton = {
                    TextButton(onClick = { showRenameDialog = false }) {
                        Text("Cancel", color = InkSecondary)
                    }
                }
            )
        }

        if (showExportSheet) {
            SceneExportSheetHost(
                scene = scene,
                onShareSog = onShare,
                onFeedback = { msg ->
                    statusToastIsError = false
                    statusToast = msg
                },
                onDismiss = { showExportSheet = false }
            )
        }
    }
}

@Composable
private fun ToolActionChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(12.dp),
        color = CarbonElevated,
        modifier = modifier.height(44.dp)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = OpticAmber,
                modifier = Modifier.size(16.dp)
            )
            Spacer(modifier = Modifier.width(7.dp))
            Text(
                text = label,
                color = InkPrimary,
                fontSize = 12.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun ToolSmallButton(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        onClick = onClick,
        shape = RoundedCornerShape(12.dp),
        color = CarbonElevated,
        modifier = modifier.height(44.dp)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = InkPrimary,
                modifier = Modifier.size(14.dp)
            )
            Spacer(modifier = Modifier.width(4.dp))
            Text(
                text = label,
                color = InkPrimary,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1
            )
        }
    }
}

@Composable
private fun OpticalRulerSlider(
    value: Float,
    onValueChange: (Float) -> Unit,
    valueRange: ClosedFloatingPointRange<Float>
) {
    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(44.dp),
        contentAlignment = Alignment.Center
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(20.dp)
                .padding(horizontal = 10.dp)
        ) {
            val ticks = 32
            val step = size.width / ticks
            for (i in 0..ticks) {
                val x = i * step
                val isMajor = i % 8 == 0
                val h = if (isMajor) size.height else size.height * 0.45f
                drawLine(
                    color = if (isMajor) InkSecondary else InkTertiary.copy(alpha = 0.5f),
                    start = Offset(x, (size.height - h) / 2f),
                    end = Offset(x, (size.height + h) / 2f),
                    strokeWidth = if (isMajor) 2f else 1.2f
                )
            }
        }
        Slider(
            value = value,
            onValueChange = onValueChange,
            valueRange = valueRange,
            colors = SliderDefaults.colors(
                thumbColor = InkPrimary,
                activeTrackColor = OpticAmber,
                inactiveTrackColor = Color.Transparent
            )
        )
    }
}
