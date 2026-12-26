package com.sogscanner.app.data

import android.content.Context
import android.net.Uri
import android.util.Base64
import androidx.compose.runtime.Immutable
import com.sogscanner.app.engine.NativeSogEngine
import com.sogscanner.app.engine.SogEncodeReport
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import java.util.UUID
import java.util.zip.ZipFile

@Immutable
data class SogScene(
    val id: String,
    val name: String,
    val createdAtMs: Long,
    val splatCount: Int,
    val fileSizeBytes: Long,
    val frameCount: Int,
    val shBands: Int,
    val anchorCenter: FloatArray?,
    val cropEnabled: Boolean,
    val cropRadiusMeters: Float,
    val hasRawSource: Boolean,
    val isDemo: Boolean,
    val sogFile: File,
    val scanMode: String = "space",
    val rawSourceFile: File,
    val thumbFile: File?,
    val thumbLastModified: Long = 0L,
    val rotOffsetX: Float = 0f,
    val rotOffsetY: Float = 0f,
    val rotOffsetZ: Float = 0f,
    val cleanEnabled: Boolean = false,
    val minConfidence: Float = 0.20f
) {
    val formatBadge: String
        get() = when {
            isDemo -> "Demo 3D"
            scanMode == "object" -> "Object"
            else -> "Space"
        }

    val compactBadge: String
        get() = when {
            isDemo -> "Demo"
            scanMode == "object" -> "Object"
            else -> "Space"
        }

    val formattedDate: String
        get() {
            if (isDemo || createdAtMs <= 0L) return "Built-in scene"
            val now = Calendar.getInstance()
            val target = Calendar.getInstance().apply { timeInMillis = createdAtMs }
            val timeStr = SimpleDateFormat("HH:mm", Locale.US).format(Date(createdAtMs))
            val sameYear = now.get(Calendar.YEAR) == target.get(Calendar.YEAR)
            val dayDiff = now.get(Calendar.DAY_OF_YEAR) - target.get(Calendar.DAY_OF_YEAR)
            return when {
                sameYear && dayDiff == 0 -> "Today, $timeStr"
                sameYear && dayDiff == 1 -> "Yesterday, $timeStr"
                sameYear -> SimpleDateFormat("MMM d, HH:mm", Locale.US).format(Date(createdAtMs))
                else -> SimpleDateFormat("MMM d, yyyy", Locale.US).format(Date(createdAtMs))
            }
        }

    val formattedSize: String
        get() = when {
            fileSizeBytes >= 1_048_576L -> String.format(Locale.US, "%.1f MB", fileSizeBytes / 1_048_576.0)
            fileSizeBytes >= 1024L -> String.format(Locale.US, "%.0f KB", fileSizeBytes / 1024.0)
            else -> "$fileSizeBytes B"
        }

    val formattedSplats: String
        get() = when {
            splatCount >= 1_000_000 -> String.format(Locale.US, "%.2fM", splatCount / 1_000_000.0)
            splatCount >= 1_000 -> String.format(Locale.US, "%.1fK", splatCount / 1_000.0)
            else -> "$splatCount"
        }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SogScene) return false
        return id == other.id &&
            name == other.name &&
            createdAtMs == other.createdAtMs &&
            splatCount == other.splatCount &&
            fileSizeBytes == other.fileSizeBytes &&
            frameCount == other.frameCount &&
            shBands == other.shBands &&
            cropEnabled == other.cropEnabled &&
            cropRadiusMeters == other.cropRadiusMeters &&
            hasRawSource == other.hasRawSource &&
            isDemo == other.isDemo &&
            thumbLastModified == other.thumbLastModified &&
            rotOffsetX == other.rotOffsetX &&
            rotOffsetY == other.rotOffsetY &&
            rotOffsetZ == other.rotOffsetZ &&
            cleanEnabled == other.cleanEnabled &&
            minConfidence == other.minConfidence &&
            scanMode == other.scanMode &&
            sogFile == other.sogFile &&
            rawSourceFile == other.rawSourceFile &&
            thumbFile == other.thumbFile &&
            (anchorCenter?.contentEquals(other.anchorCenter) ?: (other.anchorCenter == null))
    }

    override fun hashCode(): Int {
        var r = id.hashCode()
        r = 31 * r + name.hashCode()
        r = 31 * r + createdAtMs.hashCode()
        r = 31 * r + splatCount
        r = 31 * r + fileSizeBytes.hashCode()
        r = 31 * r + thumbLastModified.hashCode()
        r = 31 * r + rotOffsetX.hashCode()
        r = 31 * r + rotOffsetY.hashCode()
        r = 31 * r + rotOffsetZ.hashCode()
        r = 31 * r + cleanEnabled.hashCode()
        r = 31 * r + minConfidence.hashCode()
        return r
    }
}

class SceneStore(private val context: Context) {
    val scenesRoot: File = File(context.filesDir, "scenes").apply { mkdirs() }
    private val metaLock = Any()

    private val _scenes = MutableStateFlow<List<SogScene>>(emptyList())
    val scenes: StateFlow<List<SogScene>> = _scenes.asStateFlow()

    fun sceneDir(id: String): File = File(scenesRoot, id).apply { mkdirs() }

    suspend fun initialize() = withContext(Dispatchers.IO) {
        if (!com.sogscanner.app.service.SogTrainingService.jobState.value.isRunning) {
            synchronized(metaLock) {
                val now = System.currentTimeMillis()
                scenesRoot.listFiles()?.forEach { dir ->
                    if (dir.isDirectory && dir.name != "demo_knot") {
                        val metaFile = File(dir, "metadata.json")
                        val sogFile = File(dir, "scene.sog")
                        // Sweep abandoned temp import/capture folders lacking metadata (>5 min old)
                        if (!metaFile.exists() && !sogFile.exists() && (now - dir.lastModified()) > 300_000L) {
                            runCatching { dir.deleteRecursively() }
                        }
                    }
                }
            }
        }
        ensureDemoScene()
        reload()
    }

    private fun ensureDemoScene() {
        val demoDir = File(scenesRoot, "demo_knot")
        val demoSog = File(demoDir, "scene.sog")
        val demoMeta = File(demoDir, "metadata.json")
        val demoCache = File(demoDir, "raw.sogcache")
        if (demoSog.exists() && demoSog.length() > 10_000L && demoMeta.exists() && demoCache.exists()) return

        demoDir.mkdirs()
        val res = NativeSogEngine.createDemoSog(demoSog.absolutePath)
        if (res.ok && res.report != null) {
            writeMetadata(
                dir = demoDir,
                id = "demo_knot",
                name = "Torus Knot",
                createdAtMs = System.currentTimeMillis(),
                report = res.report,
                frameCount = 0,
                anchorCenter = floatArrayOf(0f, 0f, 0f),
                cropEnabled = false,
                cropRadiusMeters = 1.5f,
                isDemo = true,
                scanMode = "object"
            )
        }
    }

    fun reload() {
        synchronized(metaLock) {
            val dirs = scenesRoot.listFiles()?.filter { it.isDirectory } ?: emptyList()
            val loaded = dirs.mapNotNull { dir -> readScene(dir) }
                .sortedByDescending { it.createdAtMs }
            _scenes.value = loaded
        }
    }

    fun getScene(id: String): SogScene? = readScene(File(scenesRoot, id))

    fun readScene(dir: File): SogScene? {
        val sogFile = File(dir, "scene.sog")
        val metaFile = File(dir, "metadata.json")
        if (!sogFile.exists() || sogFile.length() <= 64L || !metaFile.exists()) return null

        return try {
            val obj = JSONObject(metaFile.readText())
            val anchorArr = obj.optJSONArray("anchor_center")
            val anchor = if (anchorArr != null && anchorArr.length() == 3) {
                floatArrayOf(
                    anchorArr.getDouble(0).toFloat(),
                    anchorArr.getDouble(1).toFloat(),
                    anchorArr.getDouble(2).toFloat()
                )
            } else null

            val rawCache = File(dir, "raw.sogcache")
            val rawPly = File(dir, "raw.ply")
            val rawSource = if (rawCache.exists()) rawCache else rawPly
            val thumb = File(dir, "thumb.jpg").takeIf { it.exists() }
            val frameCount = obj.optInt("frame_count", 0)
            val isDemo = obj.optBoolean("is_demo", false)
            val defaultMode = if (isDemo) "object" else "space"
            val rawMode = obj.optString("scan_mode", "")
            val scanMode = when {
                isDemo -> "object"
                rawMode == "object" -> "object"
                rawMode == "space" -> "space"
                else -> defaultMode
            }

            SogScene(
                id = obj.optString("id", dir.name),
                name = obj.optString("name", "Scan"),
                createdAtMs = obj.optLong("created_at_ms", dir.lastModified()),
                splatCount = obj.optInt("splat_count", 0),
                fileSizeBytes = sogFile.length(),
                frameCount = frameCount,
                shBands = obj.optInt("sh_bands", 0),
                anchorCenter = anchor,
                cropEnabled = obj.optBoolean("crop_enabled", false),
                cropRadiusMeters = obj.optDouble("crop_radius_meters", 1.2).toFloat(),
                hasRawSource = rawSource.exists(),
                isDemo = isDemo,
                sogFile = sogFile,
                scanMode = scanMode,
                rawSourceFile = rawSource,
                thumbFile = thumb,
                thumbLastModified = thumb?.lastModified() ?: 0L,
                rotOffsetX = obj.optDouble("rot_offset_x", 0.0).toFloat(),
                rotOffsetY = obj.optDouble("rot_offset_y", 0.0).toFloat(),
                rotOffsetZ = obj.optDouble("rot_offset_z", 0.0).toFloat(),
                cleanEnabled = obj.optBoolean("clean_enabled", false),
                minConfidence = obj.optDouble("min_confidence", 0.20).toFloat()
            )
        } catch (_: Exception) {
            null
        }
    }

    fun writeMetadata(
        dir: File,
        id: String,
        name: String,
        createdAtMs: Long,
        report: SogEncodeReport,
        frameCount: Int,
        anchorCenter: FloatArray?,
        cropEnabled: Boolean,
        cropRadiusMeters: Float,
        isDemo: Boolean = false,
        rotOffsetX: Float = 0f,
        rotOffsetY: Float = 0f,
        rotOffsetZ: Float = 0f,
        cleanEnabled: Boolean = false,
        minConfidence: Float = 0.20f,
        scanMode: String = "space"
    ) {
        val obj = JSONObject().apply {
            put("id", id)
            put("name", name)
            put("created_at_ms", createdAtMs)
            put("splat_count", report.splatCount)
            put("file_size_bytes", report.fileSizeBytes)
            put("frame_count", frameCount)
            put("sh_bands", report.shBands)
            put("crop_enabled", cropEnabled)
            put("crop_radius_meters", cropRadiusMeters.toDouble())
            put("is_demo", isDemo)
            put("rot_offset_x", rotOffsetX.toDouble())
            put("rot_offset_y", rotOffsetY.toDouble())
            put("rot_offset_z", rotOffsetZ.toDouble())
            put("clean_enabled", cleanEnabled)
            put("min_confidence", minConfidence.toDouble())
            put("scan_mode", scanMode)
            if (anchorCenter != null && anchorCenter.size == 3) {
                put("anchor_center", JSONArray().apply {
                    put(anchorCenter[0].toDouble())
                    put(anchorCenter[1].toDouble())
                    put(anchorCenter[2].toDouble())
                })
            }
        }
        synchronized(metaLock) {
            writeMetadataAtomic(dir, obj.toString(2))
        }
    }

    private fun writeMetadataAtomic(dir: File, jsonText: String) {
        dir.mkdirs()
        val target = File(dir, "metadata.json")
        val tmp = File(dir, "metadata.json.tmp")
        tmp.writeText(jsonText)
        if (!tmp.renameTo(target)) {
            target.writeText(jsonText)
            tmp.delete()
        }
    }

    fun updateSceneOrientation(sceneId: String, rx: Float, ry: Float, rz: Float): SogScene? {
        val dir = File(scenesRoot, sceneId)
        val metaFile = File(dir, "metadata.json")
        synchronized(metaLock) {
            if (!metaFile.exists()) return null
            return try {
                val obj = JSONObject(metaFile.readText())
                obj.put("rot_offset_x", rx.toDouble())
                obj.put("rot_offset_y", ry.toDouble())
                obj.put("rot_offset_z", rz.toDouble())
                writeMetadataAtomic(dir, obj.toString(2))
                reload()
                getScene(sceneId)
            } catch (_: Exception) {
                null
            }
        }
    }

    suspend fun importExternalSog(uri: Uri, displayName: String?): SogScene? =
        withContext(Dispatchers.IO) {
            val id = "imp_${UUID.randomUUID().toString().take(8)}"
            val dir = sceneDir(id)
            val targetFile = File(dir, "scene.sog")
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    targetFile.outputStream().use { output -> input.copyTo(output) }
                } ?: run {
                    dir.deleteRecursively()
                    return@withContext null
                }

                // Validate PKZIP archive contains a valid SOG meta.json before accepting
                var parsedCount = 0
                var parsedShBands = 0
                val valid = runCatching {
                    ZipFile(targetFile).use { zip ->
                        val metaEntry = zip.getEntry("meta.json") ?: return@use false
                        val metaJson = zip.getInputStream(metaEntry).bufferedReader().use { it.readText() }
                        val meta = JSONObject(metaJson)
                        parsedCount = meta.optInt("count", 0)
                        parsedShBands = meta.optJSONObject("shN")?.optInt("bands", 0) ?: 0
                        meta.optInt("version", 0) >= 2 && parsedCount > 0
                    }
                }.getOrDefault(false)

                if (!valid) {
                    dir.deleteRecursively()
                    return@withContext null
                }

                val cleanName = (displayName ?: "Imported SOG")
                    .replace(Regex("\\.sog$", RegexOption.IGNORE_CASE), "")
                    .ifBlank { "Imported SOG" }

                val report = SogEncodeReport(
                    splatCount = parsedCount,
                    shBands = parsedShBands,
                    fileSizeBytes = targetFile.length(),
                    width = 0,
                    height = 0
                )
                writeMetadata(
                    dir = dir,
                    id = id,
                    name = cleanName,
                    createdAtMs = System.currentTimeMillis(),
                    report = report,
                    frameCount = 0,
                    anchorCenter = null,
                    cropEnabled = false,
                    cropRadiusMeters = 0f,
                    isDemo = false,
                    scanMode = "space"
                )
                reload()
                getScene(id)
            } catch (_: Exception) {
                runCatching { dir.deleteRecursively() }
                null
            }
        }

    suspend fun renameScene(sceneId: String, newName: String): SogScene? =
        withContext(Dispatchers.IO) {
            val trimmed = newName.trim().take(64)
            if (trimmed.isBlank()) return@withContext getScene(sceneId)
            val dir = File(scenesRoot, sceneId)
            val metaFile = File(dir, "metadata.json")
            synchronized(metaLock) {
                if (!metaFile.exists()) return@withContext null
                try {
                    val obj = JSONObject(metaFile.readText())
                    obj.put("name", trimmed)
                    writeMetadataAtomic(dir, obj.toString(2))
                    reload()
                    getScene(sceneId)
                } catch (_: Exception) {
                    null
                }
            }
        }

    suspend fun saveThumbnailDataUrl(sceneId: String, dataUrl: String): SogScene? =
        withContext(Dispatchers.IO) {
            val commaIdx = dataUrl.indexOf(',')
            if (commaIdx <= 0) return@withContext null
            val b64 = dataUrl.substring(commaIdx + 1)
            val bytes = runCatching { Base64.decode(b64, Base64.DEFAULT) }.getOrNull()
                ?: return@withContext null
            if (bytes.size < 256) return@withContext null
            val dir = File(scenesRoot, sceneId)
            val thumbFile = File(dir, "thumb.jpg")
            val tmpFile = File(dir, "thumb.jpg.tmp")
            return@withContext synchronized(metaLock) {
                if (!dir.isDirectory || !File(dir, "metadata.json").exists()) return@synchronized null
                try {
                    tmpFile.writeBytes(bytes)
                    if (!tmpFile.renameTo(thumbFile)) {
                        thumbFile.writeBytes(bytes)
                        tmpFile.delete()
                    }
                    reload()
                    getScene(sceneId)
                } catch (_: Exception) {
                    runCatching { tmpFile.delete() }
                    null
                }
            }
        }

    suspend fun deleteScene(id: String) = withContext(Dispatchers.IO) {
        synchronized(metaLock) {
            val dir = File(scenesRoot, id)
            if (id != "demo_knot") {
                dir.deleteRecursively()
            }
            reload()
        }
    }

    suspend fun deleteScenes(ids: Collection<String>) = withContext(Dispatchers.IO) {
        synchronized(metaLock) {
            var deletedAny = false
            for (id in ids) {
                if (id == "demo_knot") continue
                val dir = File(scenesRoot, id)
                if (dir.exists()) {
                    dir.deleteRecursively()
                    deletedAny = true
                }
            }
            if (deletedAny) {
                reload()
            }
        }
    }

    companion object {
        @Volatile
        private var instance: SceneStore? = null

        fun get(context: Context): SceneStore {
            return instance ?: synchronized(this) {
                instance ?: SceneStore(context.applicationContext).also { instance = it }
            }
        }
    }
}
