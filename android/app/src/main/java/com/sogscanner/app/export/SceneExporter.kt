package com.sogscanner.app.export

import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.util.Base64OutputStream
import android.widget.Toast
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Code
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.IosShare
import androidx.compose.material.icons.rounded.Movie
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import com.sogscanner.app.data.SogScene
import com.sogscanner.app.engine.NativeSogEngine
import com.sogscanner.app.engine.SphereCropConfig
import com.sogscanner.app.ui.theme.CarbonControl
import com.sogscanner.app.ui.theme.CarbonElevated
import com.sogscanner.app.ui.theme.CarbonSurface
import com.sogscanner.app.ui.theme.InkPrimary
import com.sogscanner.app.ui.theme.InkSecondary
import com.sogscanner.app.ui.theme.InkTertiary
import com.sogscanner.app.ui.theme.OpticAmber
import com.sogscanner.app.ui.theme.TabularNumStyle
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FilterOutputStream
import java.io.OutputStream

data class ExportResult(
    val uri: Uri?,
    val displayPath: String,
    val message: String
)

enum class ExportAction {
    MP4_GALLERY,
    HTML_BROWSER,
    SOG_DOWNLOAD,
    SOG_SHARE
}

object SceneExporter {
    private const val VIDEO_WIDTH = 544
    private const val VIDEO_HEIGHT = 720
    private const val VIDEO_FPS = 30
    private const val VIDEO_BITRATE = 6_000_000
    private const val ORBIT_FRAMES = 60

    fun sanitizeFileName(name: String): String {
        val cleaned = name.trim()
            .replace(Regex("""[\\/:*?"<>|\u0000-\u001F]+"""), "_")
            .replace(Regex("""\s+"""), " ")
            .trim('.', ' ', '_')
        return cleaned.ifEmpty { "sog_scene" }.take(48)
    }

    private fun sceneCrop(scene: SogScene): SphereCropConfig? {
        val anchor = scene.anchorCenter ?: return null
        return if (scene.cropEnabled && scene.cropRadiusMeters > 0.05f && anchor.size == 3) {
            SphereCropConfig(anchor[0], anchor[1], anchor[2], scene.cropRadiusMeters)
        } else null
    }

    private fun sceneMinConfidence(scene: SogScene): Float =
        if (scene.cleanEnabled) scene.minConfidence else 0f

    /**
     * Renders a 60-frame 360-degree orbit on Vulkan GPU (`544x720`), encodes via hardware
     * `video/avc` MediaCodec + MediaMuxer, and inserts into `Movies/Sog` in Android Photo Gallery.
     */
    suspend fun exportOrbitMp4ToGallery(
        context: Context,
        scene: SogScene,
        onProgress: (done: Int, total: Int) -> Unit
    ): ExportResult = withContext(Dispatchers.IO) {
        if (!scene.hasRawSource || !scene.rawSourceFile.exists()) {
            throw IllegalStateException("Raw 3D cache is unavailable for video rendering")
        }

        val safeName = sanitizeFileName(scene.name)
        val tmpMp4 = File(context.cacheDir, "orbit_${System.currentTimeMillis()}.mp4")
        var codec: MediaCodec? = null
        var muxer: MediaMuxer? = null
        var muxerStarted = false
        var trackIndex = -1

        try {
            val format = MediaFormat.createVideoFormat("video/avc", VIDEO_WIDTH, VIDEO_HEIGHT).apply {
                setInteger(
                    MediaFormat.KEY_COLOR_FORMAT,
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
                )
                setInteger(MediaFormat.KEY_BIT_RATE, VIDEO_BITRATE)
                setInteger(MediaFormat.KEY_FRAME_RATE, VIDEO_FPS)
                setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            }

            val enc = MediaCodec.createEncoderByType("video/avc").apply {
                configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
                start()
            }
            codec = enc
            val mux = MediaMuxer(tmpMp4.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
            muxer = mux
            val bufferInfo = MediaCodec.BufferInfo()

            fun drainEncoder(endOfStream: Boolean) {
                var eosTries = 0
                while (true) {
                    val outIdx = enc.dequeueOutputBuffer(bufferInfo, if (endOfStream) 25_000L else 0L)
                    when {
                        outIdx == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                            if (!endOfStream || ++eosTries > 80) break
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            eosTries = 0
                            if (muxerStarted) throw IllegalStateException("Video format changed twice")
                            trackIndex = mux.addTrack(enc.outputFormat)
                            mux.start()
                            muxerStarted = true
                        }
                        outIdx >= 0 -> {
                            eosTries = 0
                            val outBuf = enc.getOutputBuffer(outIdx)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                                bufferInfo.size = 0
                            }
                            if (bufferInfo.size > 0 && muxerStarted && outBuf != null) {
                                outBuf.position(bufferInfo.offset)
                                outBuf.limit(bufferInfo.offset + bufferInfo.size)
                                mux.writeSampleData(trackIndex, outBuf, bufferInfo)
                            }
                            enc.releaseOutputBuffer(outIdx, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                break
                            }
                        }
                    }
                }
            }

            val yuvPlaneBytes = VIDEO_WIDTH * VIDEO_HEIGHT * 3 / 2
            var encodedFrames = 0L
            val coroutineCtx = currentCoroutineContext()

            val renderRes = NativeSogEngine.renderTurntableFrames(
                rawSourcePath = scene.rawSourceFile.absolutePath,
                crop = sceneCrop(scene),
                minOpacity = 0.02f,
                minConfidence = sceneMinConfidence(scene),
                numFrames = ORBIT_FRAMES,
                width = VIDEO_WIDTH,
                height = VIDEO_HEIGHT
            ) { idx, total, rgba ->
                if (!coroutineCtx.isActive) return@renderTurntableFrames false
                onProgress(idx + 1, total)
                drainEncoder(false)

                var inIdx = enc.dequeueInputBuffer(50_000L)
                var waitTries = 0
                while (inIdx < 0) {
                    if (!coroutineCtx.isActive) return@renderTurntableFrames false
                    if (++waitTries > 120) {
                        throw IllegalStateException("Hardware H.264 video encoder timed out")
                    }
                    drainEncoder(false)
                    inIdx = enc.dequeueInputBuffer(50_000L)
                }

                val inBufCap = enc.getInputBuffer(inIdx)?.capacity() ?: yuvPlaneBytes
                val inputImg = runCatching { enc.getInputImage(inIdx) }.getOrNull()
                val queuedBytes = if (inputImg != null) {
                    try {
                        fillYuvImageFromRgba(rgba, VIDEO_WIDTH, VIDEO_HEIGHT, inputImg)
                        inBufCap.coerceAtLeast(yuvPlaneBytes)
                    } finally {
                        inputImg.close()
                    }
                } else {
                    val inBuf = enc.getInputBuffer(inIdx)
                        ?: throw IllegalStateException("MediaCodec input buffer unavailable")
                    packRgbaToNv12(rgba, VIDEO_WIDTH, VIDEO_HEIGHT, inBuf)
                    yuvPlaneBytes
                }

                val ptsUs = (idx.toLong() * 1_000_000L) / VIDEO_FPS
                enc.queueInputBuffer(inIdx, 0, queuedBytes, ptsUs, 0)
                encodedFrames++
                drainEncoder(false)
                coroutineCtx.isActive
            }
            coroutineCtx.ensureActive()
            renderRes.getOrThrow()

            var eosIdx = enc.dequeueInputBuffer(50_000L)
            var eosWaitTries = 0
            while (eosIdx < 0) {
                coroutineCtx.ensureActive()
                if (++eosWaitTries > 120) {
                    throw IllegalStateException("Hardware H.264 encoder finish timed out")
                }
                drainEncoder(false)
                eosIdx = enc.dequeueInputBuffer(50_000L)
            }
            val eosPts = (encodedFrames * 1_000_000L) / VIDEO_FPS
            enc.queueInputBuffer(eosIdx, 0, 0, eosPts, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
            drainEncoder(true)

            runCatching { enc.stop() }
            runCatching { enc.release() }
            codec = null
            if (muxerStarted) {
                runCatching { muxer?.stop() }
            }
            runCatching { muxer?.release() }
            muxer = null

            val uri = insertMediaFile(
                context = context,
                collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
                } else {
                    MediaStore.Video.Media.EXTERNAL_CONTENT_URI
                },
                displayName = "$safeName.mp4",
                mimeType = "video/mp4",
                relativePath = "${Environment.DIRECTORY_MOVIES}/Sog",
                fallbackDir = File(
                    context.getExternalFilesDir(Environment.DIRECTORY_MOVIES),
                    "Sog"
                )
            ) { out ->
                FileInputStream(tmpMp4).use { it.copyTo(out, 64 * 1024) }
            }

            ExportResult(
                uri = uri,
                displayPath = "Movies/Sog/$safeName.mp4",
                message = "360° video saved to Gallery (Movies/Sog)"
            )
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            if (muxerStarted) runCatching { muxer?.stop() }
            runCatching { muxer?.release() }
            tmpMp4.delete()
        }
    }

    /**
     * Bundles `assets/viewer/index.js` inline + Base64-encoded `scene.sog` into a single offline
     * standalone `.html` saved to `Downloads/Sog/<Name>.html`.
     */
    suspend fun exportStandaloneHtmlToDownloads(
        context: Context,
        scene: SogScene
    ): ExportResult = withContext(Dispatchers.IO) {
        if (!scene.sogFile.exists()) {
            throw IllegalStateException("scene.sog file not found")
        }
        val safeName = sanitizeFileName(scene.name)
        val rawJs = context.assets.open("viewer/index.js").bufferedReader(Charsets.UTF_8).use {
            it.readText()
        }
        val exportMatch = Regex("""export\s*\{\s*(\w+)\s+as\s+createViewer\s*\}\s*;?\s*$""")
            .find(rawJs)
        val inlinedViewerJs = if (exportMatch != null) {
            val sym = exportMatch.groupValues[1]
            rawJs.substring(0, exportMatch.range.first) + "const createViewer = $sym;\n"
        } else {
            rawJs
        }

        val escapedTitle = scene.name
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")

        val uri = insertIntoDownloads(
            context = context,
            displayName = "$safeName.html",
            mimeType = "text/html"
        ) { rawOut ->
            val bos = BufferedOutputStream(rawOut, 64 * 1024)
            val writer = bos.writer(Charsets.UTF_8)
            writer.write(
                """<!doctype html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<title>$escapedTitle · Sog 3D</title>
<style>
html, body { position: fixed; inset: 0; width: 100%; height: 100%; margin: 0; padding: 0; overflow: hidden; background: #000; touch-action: none; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.sse-viewer, canvas { position: fixed; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; background: #000; }
#sog-hud { position: fixed; top: 14px; left: 14px; right: 14px; display: flex; justify-content: space-between; align-items: center; gap: 8px; z-index: 20; pointer-events: none; }
.sog-hud-actions { display: flex; gap: 8px; pointer-events: auto; }
.sog-pill { pointer-events: auto; background: rgba(18,18,22,0.82); color: #f5f5f7; border: 1px solid rgba(255,255,255,0.14); border-radius: 999px; padding: 8px 14px; font-size: 13px; font-weight: 600; backdrop-filter: blur(10px); }
button.sog-pill { cursor: pointer; color: #f5a623; }
#sog-loader { position: fixed; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; background: #000; color: #a1a1aa; font-size: 13px; z-index: 50; transition: opacity 0.25s ease; pointer-events: none; }
#sog-loader.hidden { opacity: 0; }
</style>
</head>
<body>
<div id="sog-hud">
  <div class="sog-pill">$escapedTitle</div>
  <div class="sog-hud-actions">
    <button class="sog-pill" id="sog-mode">${if (scene.scanMode == "object") "Orbit" else "Free"}</button>
    <button class="sog-pill" id="sog-reset">Reset</button>
  </div>
</div>
<div id="sog-loader">Loading 3D scene…</div>
<script type="module">
"""
            )
            writer.write(inlinedViewerJs)
            writer.write("\nconst sogDataUri = \"data:application/octet-stream;base64,")
            writer.flush()

            Base64OutputStream(NoCloseOutputStream(bos), Base64.NO_WRAP).use { b64Out ->
                scene.sogFile.inputStream().use { input ->
                    input.copyTo(b64Out, 64 * 1024)
                }
            }

            writer.write(
                """";
const b64 = sogDataUri.split(',')[1];
const bin = atob(b64);
const bytes = new Uint8Array(bin.length);
for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);

const D2R = Math.PI / 180;
const BASE_Q = { x: 0, y: 0, z: 1, w: 0 };
function qNorm(q) { const l = Math.hypot(q.x, q.y, q.z, q.w) || 1; return { x: q.x/l, y: q.y/l, z: q.z/l, w: q.w/l }; }
function qMul(a, b) {
  return {
    x: a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
    y: a.w*b.y + a.y*b.w + a.z*b.x - a.x*b.z,
    z: a.w*b.z + a.z*b.w + a.x*b.y - a.y*b.x,
    w: a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z
  };
}
function qEuler(ex, ey, ez) {
  const hx = 0.5*ex*D2R, hy = 0.5*ey*D2R, hz = 0.5*ez*D2R;
  const sx = Math.sin(hx), cx = Math.cos(hx), sy = Math.sin(hy), cy = Math.cos(hy), sz = Math.sin(hz), cz = Math.cos(hz);
  return qNorm({
    x: sx*cy*cz - cx*sy*sz,
    y: cx*sy*cz + sx*cy*sz,
    z: cx*cy*sz - sx*sy*cz,
    w: cx*cy*cz + sx*sy*sz
  });
}

const settings = {
  version: 2,
  tonemapping: 'linear',
  highPrecisionRendering: false,
  background: { color: [0, 0, 0] },
  postEffectSettings: {
    sharpness: { enabled: false, amount: 0 },
    bloom: { enabled: false, intensity: 0.1, blurLevel: 2 },
    grading: { enabled: false, brightness: 1, contrast: 1, saturation: 1, tint: [1, 1, 1] },
    vignette: { enabled: false, intensity: 0.5, inner: 0.3, outer: 0.75, curvature: 1 },
    fringing: { enabled: false, intensity: 0.5 }
  },
  animTracks: [],
  cameras: [{ initial: ${
      if (scene.scanMode == "object") {
          "{ position: [0, 0.24, 1.32], target: [0, 0, 0], fov: window.innerWidth > window.innerHeight ? 70 : 58 }"
      } else {
          "{ position: [0, 0.03, 0.08], target: [0, 0, 0], fov: window.innerWidth > window.innerHeight ? 82 : 68 }"
      }
  } }],
  annotations: [],
  startMode: 'default'
};

try {
  Element.prototype.requestPointerLock = function () {
    try { document.dispatchEvent(new Event('pointerlockerror')); } catch (_) {}
    return Promise.resolve();
  };
} catch (_) {}

const viewer = await createViewer({
  container: document.body,
  settings: Promise.resolve(settings),
  contentUrl: 'scene.sog',
  contents: Promise.resolve(new Response(bytes, { status: 200, headers: { 'Content-Type': 'application/octet-stream' } })),
  renderer: 'webgl',
  stochastic: 'off',
  noanim: true,
  nofx: true,
  ui: false,
  lang: 'en'
});

function qRot(q, v) {
  const vx = v[0], vy = v[1], vz = v[2];
  const tx = 2*(q.y*vz - q.z*vy), ty = 2*(q.z*vx - q.x*vz), tz = 2*(q.x*vy - q.y*vx);
  return [
    vx + q.w*tx + (q.y*tz - q.z*ty),
    vy + q.w*ty + (q.z*tx - q.x*tz),
    vz + q.w*tz + (q.x*ty - q.y*tx)
  ];
}

const offsetQ = qEuler(${scene.rotOffsetX}, ${scene.rotOffsetY}, ${scene.rotOffsetZ});
let localCenter = null;
function frameCam() {
  const gs = viewer?.app?.root?.findByName?.('gsplat');
  const comp = gs?.gsplat ?? viewer?.app?.root?.findComponents?.('gsplat')?.[0];
  if (gs) {
    if (!localCenter) {
      const aabb = comp?.customAabb;
      const c = aabb?.center;
      const he = aabb?.halfExtents;
      if (c && Number.isFinite(c.x) && Number.isFinite(c.y) && Number.isFinite(c.z)) {
        localCenter = (he && Math.abs(c.x) <= he.x && Math.abs(c.y) <= he.y && Math.abs(c.z) <= he.z)
          ? [0, 0, 0]
          : [c.x, c.y, c.z];
      }
    }
    const q = qNorm(qMul(offsetQ, BASE_Q));
    const lc = localCenter || [0, 0, 0];
    const rc = qRot(q, lc);
    gs.setLocalRotation(q.x, q.y, q.z, q.w);
    gs.setLocalPosition(-rc[0], -rc[1], -rc[2]);
    if (viewer?.app) viewer.app.renderNextFrame = true;
  }
  viewer.resetCamera();
}

let allowIntentionalPick = false;
const origFire = viewer.events.fire.bind(viewer.events);
viewer.events.fire = (name, a1, a2, a3, a4) => {
  if (name === 'mobileTap' && !allowIntentionalPick) return viewer.events;
  if (name === 'inputEvent' && a1 === 'dblclick' && !allowIntentionalPick) {
    origFire('mobileTap');
    return viewer.events;
  }
  return origFire(name, a1, a2, a3, a4);
};

let navMode = '${if (scene.scanMode == "object") "orbit" else "fly"}';
const modeBtn = document.getElementById('sog-mode');
const activePointers = new Set();
let lastPointerType = ('ontouchstart' in window && !window.matchMedia?.('(pointer: fine)')?.matches) ? 'touch' : 'mouse';
function flushCam() {
  if (!viewer?.app || !viewer?.state) return;
  const prev = viewer.state.inputEnabled;
  viewer.state.inputEnabled = false;
  try { viewer.app.fire('update', 10); } finally { viewer.state.inputEnabled = prev; }
}
function syncTouchLook() {
  if (!viewer?.state) return;
  if (lastPointerType === 'touch') {
    viewer.state.inputMode = 'touch';
    viewer.state.gamingControls = (navMode === 'fly' && activePointers.size < 2);
  } else if (activePointers.size === 0) {
    viewer.state.gamingControls = false;
  }
}
function applyNavMode(m) {
  navMode = m === 'fly' ? 'fly' : 'orbit';
  viewer.state.cameraMode = navMode;
  flushCam();
  modeBtn.textContent = navMode === 'fly' ? 'Free' : 'Orbit';
  syncTouchLook();
}
viewer.events.on('cameraMode:changed', (m) => {
  if (m === 'orbit' || m === 'fly') {
    navMode = m;
    modeBtn.textContent = navMode === 'fly' ? 'Free' : 'Orbit';
    syncTouchLook();
  }
});
modeBtn.addEventListener('click', () => applyNavMode(navMode === 'orbit' ? 'fly' : 'orbit'));

let downX = 0, downY = 0, downT = 0, lastTapT = 0, lastTapX = 0, lastTapY = 0, multiGesture = false;
window.addEventListener('pointerdown', (e) => {
  if (e.pointerType) lastPointerType = e.pointerType;
  if (e.target && e.target.closest && e.target.closest('button')) return;
  activePointers.add(e.pointerId);
  syncTouchLook();
  if (activePointers.size === 1 && e.isPrimary) {
    downX = e.clientX; downY = e.clientY; downT = performance.now(); multiGesture = false;
  } else {
    multiGesture = true;
  }
}, { passive: true });
const onPtrEnd = (e) => {
  activePointers.delete(e.pointerId);
  syncTouchLook();
};
window.addEventListener('pointercancel', (e) => { onPtrEnd(e); multiGesture = true; }, { passive: true });
window.addEventListener('blur', () => { activePointers.clear(); syncTouchLook(); });
window.addEventListener('pointerup', (e) => {
  if (e.target && e.target.closest && e.target.closest('button')) return;
  onPtrEnd(e);
  if (!e.isPrimary || multiGesture || activePointers.size > 0 || !viewer?.state?.loaded) return;
  const dx = e.clientX - downX, dy = e.clientY - downY, now = performance.now();
  if ((now - downT) < 260 && (dx * dx + dy * dy) < 169) {
    const ddx = e.clientX - lastTapX, ddy = e.clientY - lastTapY;
    if (lastTapT > 0 && (now - lastTapT) < 320 && (ddx * ddx + ddy * ddy) < 1600) {
      lastTapT = 0;
      allowIntentionalPick = true;
      try {
        if (navMode === 'fly') {
          viewer.state.inputMode = 'touch';
          viewer.events.fire('mobileTap');
        } else {
          const canvas = viewer.app?.graphicsDevice?.canvas;
          if (canvas) {
            const rect = canvas.getBoundingClientRect();
            const ev = new MouseEvent('dblclick', { clientX: e.clientX, clientY: e.clientY, bubbles: true });
            Object.defineProperty(ev, 'offsetX', { value: e.clientX - rect.left, configurable: true });
            Object.defineProperty(ev, 'offsetY', { value: e.clientY - rect.top, configurable: true });
            viewer.events.fire('inputEvent', 'dblclick', ev);
          }
        }
      } finally {
        allowIntentionalPick = false;
      }
    } else {
      lastTapT = now; lastTapX = e.clientX; lastTapY = e.clientY;
    }
  }
}, { passive: true });

const loaderEl = document.getElementById('sog-loader');
let settled = false;
const onReady = () => {
  if (settled) return;
  settled = true;
  frameCam();
  flushCam();
  applyNavMode(navMode);
  loaderEl.classList.add('hidden');
};
if (viewer.state?.loaded) onReady();
else {
  viewer.events.once('firstFrame', onReady);
  viewer.events.once('loaded:changed', (ok) => { if (ok) onReady(); });
}
document.getElementById('sog-reset').addEventListener('click', () => {
  const cur = navMode;
  viewer.state.cameraMode = 'orbit';
  frameCam();
  flushCam();
  applyNavMode(cur);
});
</script>
</body>
</html>"""
            )
            writer.flush()
            bos.flush()
        }

        ExportResult(
            uri = uri,
            displayPath = "Downloads/Sog/$safeName.html",
            message = "Interactive 3D .html saved to Downloads/Sog"
        )
    }

    suspend fun saveSogToDownloads(
        context: Context,
        scene: SogScene
    ): ExportResult = withContext(Dispatchers.IO) {
        if (!scene.sogFile.exists()) {
            throw IllegalStateException("scene.sog file not found")
        }
        val safeName = sanitizeFileName(scene.name)
        val uri = insertIntoDownloads(
            context = context,
            displayName = "$safeName.sog",
            mimeType = "application/octet-stream"
        ) { out ->
            FileInputStream(scene.sogFile).use { it.copyTo(out, 64 * 1024) }
        }
        ExportResult(
            uri = uri,
            displayPath = "Downloads/Sog/$safeName.sog",
            message = "File .sog saved to Downloads/Sog"
        )
    }

    fun createShareSogIntent(context: Context, scene: SogScene): Intent {
        val uri = FileProvider.getUriForFile(
            context,
            "${context.packageName}.fileprovider",
            scene.sogFile
        )
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "application/octet-stream"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "${sanitizeFileName(scene.name)}.sog")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        return Intent.createChooser(shareIntent, "Share 3D SOG")
    }

    private fun insertIntoDownloads(
        context: Context,
        displayName: String,
        mimeType: String,
        writer: (OutputStream) -> Unit
    ): Uri? {
        val collection = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            MediaStore.Downloads.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        } else {
            MediaStore.Files.getContentUri("external")
        }
        return insertMediaFile(
            context = context,
            collection = collection,
            displayName = displayName,
            mimeType = mimeType,
            relativePath = "${Environment.DIRECTORY_DOWNLOADS}/Sog",
            fallbackDir = File(
                context.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS),
                "Sog"
            ),
            writer = writer
        )
    }

    private fun insertMediaFile(
        context: Context,
        collection: Uri,
        displayName: String,
        mimeType: String,
        relativePath: String,
        fallbackDir: File,
        writer: (OutputStream) -> Unit
    ): Uri? {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val resolver = context.contentResolver
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, displayName)
                put(MediaStore.MediaColumns.MIME_TYPE, mimeType)
                put(MediaStore.MediaColumns.RELATIVE_PATH, relativePath)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(collection, values)
                ?: throw IllegalStateException("Failed to create MediaStore entry")
            try {
                resolver.openOutputStream(uri)?.use { out ->
                    writer(out)
                } ?: throw IllegalStateException("Failed to open output stream")
                values.clear()
                values.put(MediaStore.MediaColumns.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                return uri
            } catch (e: Exception) {
                runCatching { resolver.delete(uri, null, null) }
                throw e
            }
        } else {
            fallbackDir.mkdirs()
            val dst = File(fallbackDir, displayName)
            dst.outputStream().use { out -> writer(out) }
            return Uri.fromFile(dst)
        }
    }

    private fun fillYuvImageFromRgba(
        rgba: ByteArray,
        w: Int,
        h: Int,
        image: android.media.Image
    ) {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRow = yPlane.rowStride
        val yPix = yPlane.pixelStride
        val uRow = uPlane.rowStride
        val uPix = uPlane.pixelStride
        val vRow = vPlane.rowStride
        val vPix = vPlane.pixelStride

        for (y in 0 until h) {
            val rgbaRow = y * w * 4
            val yOutRow = y * yRow
            val isEvenY = (y and 1) == 0
            val uvY = y ushr 1
            val uOutRow = uvY * uRow
            val vOutRow = uvY * vRow

            for (x in 0 until w) {
                val p = rgbaRow + x * 4
                val r = rgba[p].toInt() and 0xFF
                val g = rgba[p + 1].toInt() and 0xFF
                val b = rgba[p + 2].toInt() and 0xFF

                val yVal = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(16, 235)
                yBuf.put(yOutRow + x * yPix, yVal.toByte())

                if (isEvenY && (x and 1) == 0) {
                    val uvX = x ushr 1
                    val uVal = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(16, 240)
                    val vVal = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(16, 240)
                    uBuf.put(uOutRow + uvX * uPix, uVal.toByte())
                    vBuf.put(vOutRow + uvX * vPix, vVal.toByte())
                }
            }
        }
    }

    private fun packRgbaToNv12(
        rgba: ByteArray,
        w: Int,
        h: Int,
        out: java.nio.ByteBuffer
    ) {
        out.clear()
        val uvOffset = w * h
        for (y in 0 until h) {
            val rgbaRow = y * w * 4
            val yOutRow = y * w
            val isEvenY = (y and 1) == 0
            val uvOutRow = uvOffset + (y ushr 1) * w
            for (x in 0 until w) {
                val p = rgbaRow + x * 4
                val r = rgba[p].toInt() and 0xFF
                val g = rgba[p + 1].toInt() and 0xFF
                val b = rgba[p + 2].toInt() and 0xFF
                val yVal = (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).coerceIn(16, 235)
                out.put(yOutRow + x, yVal.toByte())
                if (isEvenY && (x and 1) == 0) {
                    val uVal = (((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128).coerceIn(16, 240)
                    val vVal = (((112 * r - 94 * g - 18 * b + 128) shr 8) + 128).coerceIn(16, 240)
                    out.put(uvOutRow + x, uVal.toByte())
                    out.put(uvOutRow + x + 1, vVal.toByte())
                }
            }
        }
        out.limit(w * h * 3 / 2)
        out.rewind()
    }

    private class NoCloseOutputStream(out: OutputStream) : FilterOutputStream(out) {
        override fun write(b: ByteArray, off: Int, len: Int) {
            out.write(b, off, len)
        }

        override fun close() {
            out.flush()
        }
    }
}

@Composable
fun SceneExportSheetHost(
    scene: SogScene,
    onShareSog: (SogScene) -> Unit,
    onFeedback: (String) -> Unit,
    onDismiss: () -> Unit
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    var busyAction by remember(scene.id) { mutableStateOf<ExportAction?>(null) }
    var progressText by remember(scene.id) { mutableStateOf<String?>(null) }
    var progressFraction by remember(scene.id) { mutableStateOf<Float?>(null) }

    ExportSceneBottomSheet(
        scene = scene,
        busyAction = busyAction,
        progressText = progressText,
        progressFraction = progressFraction,
        onSelectAction = { action ->
            if (action == ExportAction.SOG_SHARE) {
                onDismiss()
                onShareSog(scene)
                return@ExportSceneBottomSheet
            }
            if (busyAction != null) return@ExportSceneBottomSheet
            busyAction = action
            progressFraction = null
            progressText = when (action) {
                ExportAction.MP4_GALLERY -> "Preparing 360° video…"
                ExportAction.HTML_BROWSER -> "Building standalone 3D .html…"
                ExportAction.SOG_DOWNLOAD -> "Saving .sog…"
                ExportAction.SOG_SHARE -> ""
            }
            scope.launch {
                try {
                    val exp = when (action) {
                        ExportAction.MP4_GALLERY -> {
                            SceneExporter.exportOrbitMp4ToGallery(context, scene) { done, total ->
                                progressFraction = done.toFloat() / total.coerceAtLeast(1)
                                progressText = "Rendering 360° video: $done / $total"
                            }
                        }
                        ExportAction.HTML_BROWSER -> SceneExporter.exportStandaloneHtmlToDownloads(context, scene)
                        ExportAction.SOG_DOWNLOAD -> SceneExporter.saveSogToDownloads(context, scene)
                        ExportAction.SOG_SHARE -> error("unreachable")
                    }
                    busyAction = null
                    progressText = null
                    progressFraction = null
                    onFeedback(exp.message)
                    onDismiss()
                } catch (ce: CancellationException) {
                    throw ce
                } catch (err: Exception) {
                    busyAction = null
                    progressText = null
                    progressFraction = null
                    Toast.makeText(
                        context,
                        "Export failed: ${err.message ?: "could not save file"}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        },
        onDismiss = onDismiss
    )
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ExportSceneBottomSheet(
    scene: SogScene,
    busyAction: ExportAction?,
    progressText: String?,
    progressFraction: Float?,
    onSelectAction: (ExportAction) -> Unit,
    onDismiss: () -> Unit
) {
    val sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)
    ModalBottomSheet(
        onDismissRequest = { if (busyAction == null) onDismiss() },
        sheetState = sheetState,
        containerColor = CarbonSurface,
        dragHandle = {
            Box(
                modifier = Modifier
                    .padding(top = 12.dp, bottom = 8.dp)
                    .size(width = 36.dp, height = 4.dp)
                    .clip(CircleShape)
                    .background(InkTertiary)
            )
        }
    ) {
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .navigationBarsPadding()
                .padding(horizontal = 20.dp, vertical = 10.dp)
        ) {
            Text(
                text = "Save & Share",
                color = InkPrimary,
                fontSize = 19.sp,
                fontWeight = FontWeight.SemiBold
            )
            Spacer(modifier = Modifier.height(3.dp))
            Text(
                text = scene.name,
                color = InkSecondary,
                fontSize = 13.sp,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )

            if (busyAction != null && progressText != null) {
                Spacer(modifier = Modifier.height(14.dp))
                Surface(
                    color = CarbonElevated,
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(14.dp)) {
                        Text(
                            text = progressText,
                            style = TabularNumStyle,
                            color = OpticAmber,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Medium
                        )
                        if (progressFraction != null) {
                            Spacer(modifier = Modifier.height(8.dp))
                            LinearProgressIndicator(
                                progress = { progressFraction.coerceIn(0f, 1f) },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(3.dp)
                                    .clip(CircleShape),
                                color = OpticAmber,
                                trackColor = CarbonControl
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))

            ExportOptionRow(
                icon = Icons.Rounded.Movie,
                title = "Save 360° Video to Gallery (.mp4)",
                subtitle = if (scene.hasRawSource) {
                    "Appears directly in your phone Gallery"
                } else {
                    "Unavailable for imported .sog files"
                },
                enabled = scene.hasRawSource && busyAction == null,
                isBusy = busyAction == ExportAction.MP4_GALLERY,
                onClick = { onSelectAction(ExportAction.MP4_GALLERY) }
            )

            Spacer(modifier = Modifier.height(8.dp))

            ExportOptionRow(
                icon = Icons.Rounded.Code,
                title = "Save Interactive 3D (.html)",
                subtitle = "Opens offline in any browser with no app needed",
                enabled = busyAction == null,
                isBusy = busyAction == ExportAction.HTML_BROWSER,
                onClick = { onSelectAction(ExportAction.HTML_BROWSER) }
            )

            Spacer(modifier = Modifier.height(8.dp))

            Surface(
                onClick = { if (busyAction == null) onSelectAction(ExportAction.SOG_SHARE) },
                enabled = busyAction == null,
                shape = RoundedCornerShape(16.dp),
                color = CarbonElevated,
                modifier = Modifier
                    .fillMaxWidth()
                    .alpha(if (busyAction == null) 1f else 0.55f)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 13.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    Icon(
                        imageVector = Icons.Rounded.IosShare,
                        contentDescription = null,
                        tint = InkPrimary,
                        modifier = Modifier.size(21.dp)
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Share / Save .sog",
                            color = InkPrimary,
                            fontSize = 14.5.sp,
                            fontWeight = FontWeight.Medium
                        )
                        Text(
                            text = "Native PlayCanvas SOG v3 Gaussian Splat",
                            color = InkSecondary,
                            fontSize = 12.sp
                        )
                    }
                    Surface(
                        onClick = { if (busyAction == null) onSelectAction(ExportAction.SOG_DOWNLOAD) },
                        enabled = busyAction == null,
                        shape = CircleShape,
                        color = CarbonControl
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(4.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Rounded.Download,
                                contentDescription = "Save to Downloads",
                                tint = OpticAmber,
                                modifier = Modifier.size(14.dp)
                            )
                            Text(
                                text = "Downloads",
                                color = OpticAmber,
                                fontSize = 11.5.sp,
                                fontWeight = FontWeight.SemiBold
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun ExportOptionRow(
    icon: ImageVector,
    title: String,
    subtitle: String,
    enabled: Boolean,
    isBusy: Boolean,
    onClick: () -> Unit
) {
    Surface(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(16.dp),
        color = CarbonElevated,
        modifier = Modifier
            .fillMaxWidth()
            .alpha(if (enabled || isBusy) 1f else 0.45f)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 14.dp, vertical = 13.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (isBusy) {
                CircularProgressIndicator(
                    modifier = Modifier.size(21.dp),
                    color = OpticAmber,
                    strokeWidth = 2.dp
                )
            } else {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = OpticAmber,
                    modifier = Modifier.size(21.dp)
                )
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    color = InkPrimary,
                    fontSize = 14.5.sp,
                    fontWeight = FontWeight.Medium
                )
                Text(
                    text = subtitle,
                    color = InkSecondary,
                    fontSize = 12.sp
                )
            }
        }
    }
}
