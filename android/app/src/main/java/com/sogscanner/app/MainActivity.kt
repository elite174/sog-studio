package com.sogscanner.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.Crossfade
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import com.sogscanner.app.capture.CaptureResult
import com.sogscanner.app.capture.PhotoDatasetImporter
import com.sogscanner.app.capture.VideoFrameExtractor
import com.sogscanner.app.data.SceneStore
import com.sogscanner.app.data.SogScene
import com.sogscanner.app.export.SceneExporter
import com.sogscanner.app.service.SogTrainingService
import com.sogscanner.app.ui.screens.BuildSceneSheet
import com.sogscanner.app.ui.screens.GalleryScreen
import com.sogscanner.app.ui.screens.PendingBuildConfig
import com.sogscanner.app.ui.screens.ScannerScreen
import com.sogscanner.app.ui.screens.TrainingScreen
import com.sogscanner.app.ui.screens.ViewerScreen
import com.sogscanner.app.ui.theme.CarbonElevated
import com.sogscanner.app.ui.theme.CarbonSurface
import com.sogscanner.app.ui.theme.InkPrimary
import com.sogscanner.app.ui.theme.InkSecondary
import com.sogscanner.app.ui.theme.OpticAmber
import com.sogscanner.app.ui.theme.PureBlack
import com.sogscanner.app.ui.theme.SogStudioTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID

private sealed interface AppRoute {
    data object Gallery : AppRoute
    data object Scanner : AppRoute
    data object Training : AppRoute
    data class Viewer(val sceneId: String) : AppRoute
}

class MainActivity : ComponentActivity() {
    private val pendingOpenSceneId = MutableStateFlow<String?>(null)
    private val pendingViewSogUri = MutableStateFlow<Uri?>(null)

    private fun handleIncomingIntent(intent: Intent?) {
        val openScene = intent?.getStringExtra(SogTrainingService.EXTRA_OPEN_SCENE_ID)
        if (!openScene.isNullOrBlank()) {
            pendingOpenSceneId.value = openScene
        }
        if (intent?.action == Intent.ACTION_VIEW && intent.data != null) {
            pendingViewSogUri.value = intent.data
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIncomingIntent(intent)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT)
        )
        handleIncomingIntent(intent)

        val store = SceneStore.get(applicationContext)

        setContent {
            SogStudioTheme {
                val scope = rememberCoroutineScope()
                val scenes by store.scenes.collectAsState()
                val notifOpenSceneId by pendingOpenSceneId.collectAsState()
                val viewSogUri by pendingViewSogUri.collectAsState()
                var route by remember { mutableStateOf<AppRoute>(AppRoute.Gallery) }

                // Video import progress + ready sheet state
                var videoExtracting by remember { mutableStateOf(false) }
                var videoProgress by remember { mutableFloatStateOf(0f) }
                var videoStatusText by remember { mutableStateOf("") }
                var pendingVideoCapture by remember { mutableStateOf<Pair<CaptureResult, String>?>(null) }

                // Proactive notification permission launcher for Android 13+ (never blocks training if denied)
                val notificationPermLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestPermission()
                ) { _ -> }

                LaunchedEffect(Unit) {
                    store.initialize()
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU &&
                        ContextCompat.checkSelfPermission(
                            this@MainActivity,
                            Manifest.permission.POST_NOTIFICATIONS
                        ) != PackageManager.PERMISSION_GRANTED
                    ) {
                        notificationPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                }

                LaunchedEffect(notifOpenSceneId) {
                    val targetId = notifOpenSceneId ?: return@LaunchedEffect
                    pendingOpenSceneId.value = null
                    SogTrainingService.clearCompletedOrError()
                    val found = withContext(Dispatchers.IO) {
                        store.reload()
                        store.getScene(targetId)
                    }
                    if (found != null) {
                        route = AppRoute.Viewer(targetId)
                    }
                }

                fun startPhotoUrisImport(uris: List<Uri>) {
                    if (uris.isEmpty() || videoExtracting) return
                    if (uris.size < 3) {
                        Toast.makeText(
                            this@MainActivity,
                            "Select at least 3 overlapping photos from different angles",
                            Toast.LENGTH_LONG
                        ).show()
                        return
                    }
                    videoExtracting = true
                    videoProgress = 0.1f
                    videoStatusText = "Preparing photos (${uris.size})…"
                    scope.launch {
                        launch(Dispatchers.Default) {
                            runCatching { com.sogscanner.app.engine.NativeSogEngine.warmupGpu() }
                        }
                        val sceneId = "pho_${UUID.randomUUID().toString().take(8)}"
                        val dir = store.sceneDir(sceneId)
                        try {
                            val res = PhotoDatasetImporter.importPhotos(
                                context = this@MainActivity,
                                uris = uris,
                                sceneId = sceneId,
                                sceneDir = dir
                            ) { frac, msg ->
                                videoProgress = frac
                                videoStatusText = msg
                            }
                            val rawName = "Photos (${uris.size}) ${SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date())}"
                            val prevId = pendingVideoCapture?.first?.sceneId
                            pendingVideoCapture = res to rawName
                            if (prevId != null && prevId != res.sceneId) {
                                launch(Dispatchers.IO) {
                                    runCatching { store.sceneDir(prevId).deleteRecursively() }
                                }
                            }
                        } catch (ce: CancellationException) {
                            runCatching { dir.deleteRecursively() }
                            throw ce
                        } catch (e: Exception) {
                            runCatching { dir.deleteRecursively() }
                            Toast.makeText(
                                this@MainActivity,
                                e.message ?: "Failed to process photos",
                                Toast.LENGTH_LONG
                            ).show()
                        } finally {
                            videoExtracting = false
                        }
                    }
                }

                fun startVideoUriImport(uri: Uri) {
                    if (videoExtracting) return
                    videoExtracting = true
                    videoProgress = 0.05f
                    videoStatusText = "Opening video…"
                    scope.launch {
                        launch(Dispatchers.Default) {
                            runCatching { com.sogscanner.app.engine.NativeSogEngine.warmupGpu() }
                        }
                        val sceneId = "vid_${UUID.randomUUID().toString().take(8)}"
                        val dir = store.sceneDir(sceneId)
                        try {
                            val res = VideoFrameExtractor.extractFromVideo(
                                context = this@MainActivity,
                                videoUri = uri,
                                sceneId = sceneId,
                                sceneDir = dir
                            ) { frac, msg ->
                                videoProgress = frac
                                videoStatusText = msg
                            }
                            val rawName = queryDisplayName(uri)
                                ?.substringBeforeLast('.')
                                ?.take(28)
                                ?.ifBlank { null }
                                ?: "Video ${SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date())}"
                            val prevId = pendingVideoCapture?.first?.sceneId
                            pendingVideoCapture = res to rawName
                            if (prevId != null && prevId != res.sceneId) {
                                launch(Dispatchers.IO) {
                                    runCatching { store.sceneDir(prevId).deleteRecursively() }
                                }
                            }
                        } catch (ce: CancellationException) {
                            runCatching { dir.deleteRecursively() }
                            throw ce
                        } catch (e: Exception) {
                            runCatching { dir.deleteRecursively() }
                            Toast.makeText(
                                this@MainActivity,
                                e.message ?: "Failed to process video",
                                Toast.LENGTH_LONG
                            ).show()
                        } finally {
                            videoExtracting = false
                        }
                    }
                }

                suspend fun routeUniversalUri(uri: Uri) {
                    val name = queryDisplayName(uri)
                    val ext = name?.substringAfterLast('.', "")?.lowercase().orEmpty()
                    val mime = runCatching { contentResolver.getType(uri) }.getOrNull()?.lowercase().orEmpty()
                    val isImage = mime.startsWith("image/") ||
                        ext in setOf("jpg", "jpeg", "png", "webp", "heic", "heif", "avif", "bmp")
                    val isVideo = mime.startsWith("video/") ||
                        ext in setOf("mp4", "mov", "mkv", "webm", "3gp", "m4v")

                    if (isImage) {
                        Toast.makeText(
                            this@MainActivity,
                            "For 3D reconstruction, select at least 3 photos (\"From Photos\")",
                            Toast.LENGTH_LONG
                        ).show()
                        return
                    }
                    if (isVideo) {
                        if (SogTrainingService.jobState.value.isRunning) {
                            Toast.makeText(this@MainActivity, "Wait for the current build to finish", Toast.LENGTH_SHORT).show()
                            return
                        }
                        startVideoUriImport(uri)
                        return
                    }
                    val imported = store.importExternalSog(uri, name)
                    if (imported != null) {
                        route = AppRoute.Viewer(imported.id)
                    } else {
                        Toast.makeText(
                            this@MainActivity,
                            "Supported formats: photos, videos, and .sog",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }

                LaunchedEffect(viewSogUri) {
                    val uri = viewSogUri ?: return@LaunchedEffect
                    pendingViewSogUri.value = null
                    routeUniversalUri(uri)
                }

                // Runtime camera + notifications permission launcher
                val permissionLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.RequestMultiplePermissions()
                ) { grants ->
                    if (grants[Manifest.permission.CAMERA] == true) {
                        route = AppRoute.Scanner
                    } else {
                        Toast.makeText(
                            this,
                            "Camera permission is required for 3D scanning",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }

                // Universal file opener (.sog or any photo/video picked from Files)
                val importSogLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.OpenDocument()
                ) { uri: Uri? ->
                    if (uri != null) {
                        scope.launch {
                            routeUniversalUri(uri)
                        }
                    }
                }

                // Fallback standard Android image picker if OEM PhotoPicker rejects PickMultipleVisualMedia
                val fallbackPhotosLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.GetMultipleContents()
                ) { uris: List<Uri> ->
                    startPhotoUrisImport(uris)
                }

                // Primary Photo Picker using dynamic OS max limit (no hardcoded 32 > getPickImagesMaxLimit crash!)
                val importPhotosLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.PickMultipleVisualMedia()
                ) { uris: List<Uri> ->
                    startPhotoUrisImport(uris)
                }

                fun launchPhotoPickerSafely() {
                    val launched = runCatching {
                        importPhotosLauncher.launch(
                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                        )
                    }.isSuccess
                    if (!launched) {
                        runCatching { fallbackPhotosLauncher.launch("image/*") }
                    }
                }

                // Import gallery video -> extract sharp keyframes -> BuildSceneSheet -> SfM + Brush!
                val importVideoLauncher = rememberLauncherForActivityResult(
                    contract = ActivityResultContracts.GetContent()
                ) { uri: Uri? ->
                    if (uri != null) {
                        startVideoUriImport(uri)
                    }
                }

                fun launchTraining(cfg: PendingBuildConfig): Boolean {
                    val started = SogTrainingService.startTraining(
                        context = this,
                        sceneId = cfg.capture.sceneId,
                        sceneName = cfg.sceneName,
                        preset = cfg.preset,
                        frameCount = cfg.capture.frameCount,
                        cropEnabled = cfg.cropEnabled,
                        cropRadius = cfg.cropRadiusMeters,
                        anchorCenter = cfg.capture.anchorCenterPlySpace,
                        cleanEnabled = cfg.cleanEnabled,
                        minConfidence = cfg.minConfidence,
                        scanMode = cfg.scanMode
                    )
                    if (started) {
                        route = AppRoute.Training
                    } else {
                        Toast.makeText(this, "A build is already in progress", Toast.LENGTH_SHORT).show()
                    }
                    return started
                }

                fun openScannerWithPermission() {
                    val hasCamera = ContextCompat.checkSelfPermission(
                        this,
                        Manifest.permission.CAMERA
                    ) == PackageManager.PERMISSION_GRANTED
                    if (hasCamera) {
                        route = AppRoute.Scanner
                    } else {
                        val perms = buildList {
                            add(Manifest.permission.CAMERA)
                            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                                add(Manifest.permission.POST_NOTIFICATIONS)
                            }
                        }.toTypedArray()
                        permissionLauncher.launch(perms)
                    }
                }

                fun shareSogFile(scene: SogScene) {
                    try {
                        startActivity(SceneExporter.createShareSogIntent(this, scene))
                    } catch (e: Exception) {
                        Toast.makeText(this, "Share failed: ${e.message}", Toast.LENGTH_SHORT).show()
                    }
                }

                BackHandler(enabled = route !is AppRoute.Gallery && !videoExtracting && pendingVideoCapture == null) {
                    if (route == AppRoute.Training) {
                        SogTrainingService.clearCompletedOrError()
                    }
                    route = AppRoute.Gallery
                }

                Box(modifier = Modifier.fillMaxSize()) {
                    Crossfade(
                        targetState = route,
                        animationSpec = tween(220),
                        label = "routeTransition"
                    ) { r ->
                        when (r) {
                            AppRoute.Gallery -> {
                                GalleryScreen(
                                    scenes = scenes,
                                    onOpenScene = { scene -> route = AppRoute.Viewer(scene.id) },
                                    onStartScan = { openScannerWithPermission() },
                                    onImportPhotos = { launchPhotoPickerSafely() },
                                    onImportVideo = { importVideoLauncher.launch("video/*") },
                                    onOpenTraining = { route = AppRoute.Training },
                                    onImportSog = { importSogLauncher.launch(arrayOf("*/*")) },
                                    onShareScene = { shareSogFile(it) },
                                    onRenameScene = { scene, newName ->
                                        scope.launch { store.renameScene(scene.id, newName) }
                                    },
                                    onDeleteScene = { scene ->
                                        scope.launch { store.deleteScene(scene.id) }
                                    },
                                    onDeleteScenes = { ids ->
                                        scope.launch { store.deleteScenes(ids) }
                                    }
                                )
                            }

                            AppRoute.Scanner -> {
                                ScannerScreen(
                                    store = store,
                                    onClose = { route = AppRoute.Gallery },
                                    onImportPhotos = {
                                        route = AppRoute.Gallery
                                        launchPhotoPickerSafely()
                                    },
                                    onImportVideo = {
                                        route = AppRoute.Gallery
                                        importVideoLauncher.launch("video/*")
                                    },
                                    onStartTraining = { cfg -> launchTraining(cfg) }
                                )
                            }

                            AppRoute.Training -> {
                                TrainingScreen(
                                    onHideToGallery = {
                                        SogTrainingService.clearCompletedOrError()
                                        route = AppRoute.Gallery
                                    },
                                    onCancel = { SogTrainingService.cancelTraining() },
                                    onOpenCompleted = { completedId ->
                                        SogTrainingService.clearCompletedOrError()
                                        route = AppRoute.Viewer(completedId)
                                    }
                                )
                            }

                            is AppRoute.Viewer -> {
                                val scene = scenes.find { it.id == r.sceneId } ?: store.getScene(r.sceneId)
                                if (scene != null) {
                                    ViewerScreen(
                                        initialScene = scene,
                                        store = store,
                                        onBack = { route = AppRoute.Gallery },
                                        onShare = { shareSogFile(it) }
                                    )
                                } else {
                                    LaunchedEffect(r.sceneId) {
                                        route = AppRoute.Gallery
                                    }
                                }
                            }
                        }
                    }

                    // Innermost BackHandler priority when modal import extraction or build sheet is open
                    BackHandler(enabled = videoExtracting || pendingVideoCapture != null) {
                        if (videoExtracting) {
                            // Ignore Back while extracting video/photo frames
                        } else if (pendingVideoCapture != null) {
                            val (cap, _) = pendingVideoCapture!!
                            pendingVideoCapture = null
                            scope.launch(Dispatchers.IO) {
                                store.sceneDir(cap.sceneId).deleteRecursively()
                            }
                        }
                    }

                    // Overlay: Video frame extraction progress card
                    if (videoExtracting) {
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .background(PureBlack.copy(alpha = 0.78f))
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null
                                ) {},
                            contentAlignment = Alignment.Center
                        ) {
                            Surface(
                                color = CarbonSurface,
                                shape = RoundedCornerShape(24.dp),
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(horizontal = 32.dp)
                            ) {
                                Column(modifier = Modifier.padding(22.dp)) {
                                    Text(
                                        text = "Preparing frames",
                                        color = InkPrimary,
                                        fontSize = 18.sp,
                                        fontWeight = FontWeight.SemiBold
                                    )
                                    Spacer(modifier = Modifier.height(6.dp))
                                    Text(
                                        text = videoStatusText,
                                        color = InkSecondary,
                                        fontSize = 13.sp
                                    )
                                    Spacer(modifier = Modifier.height(16.dp))
                                    LinearProgressIndicator(
                                        progress = { videoProgress.coerceIn(0f, 1f) },
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .height(4.dp)
                                            .clip(CircleShape),
                                        color = OpticAmber,
                                        trackColor = CarbonElevated
                                    )
                                }
                            }
                        }
                    }

                    // Overlay: Post-Video-Import Build Sheet (same sleek UX as CameraX capture!)
                    pendingVideoCapture?.let { (cap, defaultTitle) ->
                        Box(
                            modifier = Modifier
                                .fillMaxSize()
                                .background(PureBlack.copy(alpha = 0.72f))
                                .clickable(
                                    interactionSource = remember { MutableInteractionSource() },
                                    indication = null
                                ) {}
                        ) {
                            BuildSceneSheet(
                                capture = cap,
                                defaultName = defaultTitle,
                                secondaryActionLabel = "Cancel",
                                onSecondaryAction = {
                                    pendingVideoCapture = null
                                    scope.launch(Dispatchers.IO) {
                                        store.sceneDir(cap.sceneId).deleteRecursively()
                                    }
                                },
                                onStartBuild = { cfg ->
                                    val started = launchTraining(cfg)
                                    if (started) {
                                        pendingVideoCapture = null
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
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        return contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getString(0) else null
            }
    }
}
