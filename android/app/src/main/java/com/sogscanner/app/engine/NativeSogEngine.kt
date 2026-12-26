package com.sogscanner.app.engine

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToInt

enum class ScanMode(
    val id: String,
    val label: String
) {
    OBJECT(
        id = "object",
        label = "Object"
    ),
    SPACE(
        id = "space",
        label = "Space"
    );

    companion object {
        fun fromId(id: String?): ScanMode =
            entries.find { it.id == id } ?: SPACE
    }
}

enum class TrainQualityPreset(
    val id: String,
    val label: String,
    val totalSteps: Int,
    val maxResolution: Int,
    val maxSplats: Int,
    val shDegree: Int,
    val refineEvery: Int
) {
    TURBO(
        id = "turbo",
        label = "Fast",
        totalSteps = 500,
        maxResolution = 896,
        maxSplats = 110_000,
        shDegree = 1,
        refineEvery = 65
    ),
    BALANCED(
        id = "balanced",
        label = "Sharp",
        totalSteps = 780,
        maxResolution = 1088,
        maxSplats = 185_000,
        shDegree = 1,
        refineEvery = 75
    ),
    STUDIO(
        id = "studio",
        label = "Ultra",
        totalSteps = 1280,
        maxResolution = 1312,
        maxSplats = 290_000,
        shDegree = 1,
        refineEvery = 95
    );

    fun estimatedLabel(frameCount: Int): String {
        val fc = frameCount.coerceIn(3, 96)
        val centerSec = when (this) {
            TURBO -> 6.5 + fc * 0.15
            BALANCED -> 11.0 + fc * 0.21
            STUDIO -> 18.0 + fc * 0.26
        }
        val margin = when (this) {
            TURBO -> 2.0
            BALANCED -> 3.0
            STUDIO -> 4.0
        }
        val lo = (centerSec - margin).roundToInt().coerceAtLeast(6)
        val hi = (centerSec + margin).roundToInt().coerceAtLeast(lo + 4)
        return "~$lo–${hi}s"
    }
}

data class SphereCropConfig(
    val centerX: Float,
    val centerY: Float,
    val centerZ: Float,
    val radiusMeters: Float
)

data class TrainRequestConfig(
    val datasetDir: String,
    val outputSogPath: String,
    val rawCachePath: String,
    val preset: TrainQualityPreset,
    val crop: SphereCropConfig?,
    val frameCount: Int = 20,
    val minOpacity: Float = 0.02f,
    val minConfidence: Float = 0.0f,
    val progressive: Boolean = true,
    val livePreview: Boolean = true,
    val runSfm: Boolean = true,
    val scanMode: ScanMode = ScanMode.SPACE
) {
    fun toJson(): String {
        // Scenario-tailored resolution, splat, and step scaling:
        // - Object 360°: sharper resolution focus + tight refine cadence for hero micro-detail
        // - Space walkthrough: expanded splat & step budget for full room wall/floor coverage
        val isObject = scanMode == ScanMode.OBJECT
        val roomScale = if (!isObject && frameCount >= 36) {
            (1.0 + (frameCount - 32) * 0.0095).coerceIn(1.0, 1.55)
        } else {
            1.0
        }
        val effectiveSteps = if (!isObject && frameCount >= 40) {
            (preset.totalSteps * (1.0 + (frameCount - 36) * 0.0060).coerceIn(1.0, 1.35)).roundToInt()
        } else {
            preset.totalSteps
        }
        val effectiveSplats = (preset.maxSplats * roomScale).roundToInt()
        val effectiveRes = if (isObject) {
            when (preset) {
                TrainQualityPreset.TURBO -> 960
                TrainQualityPreset.BALANCED -> 1152
                TrainQualityPreset.STUDIO -> 1376
            }
        } else {
            preset.maxResolution
        }
        val effectiveRefineEvery = preset.refineEvery

        val obj = JSONObject().apply {
            put("dataset_dir", datasetDir)
            put("output_sog_path", outputSogPath)
            put("raw_cache_path", rawCachePath)
            put("total_train_steps", effectiveSteps)
            put("max_resolution", effectiveRes)
            put("max_splats", effectiveSplats)
            put("sh_degree", preset.shDegree)
            put("refine_every", effectiveRefineEvery)
            put("min_opacity", minOpacity.toDouble())
            put("min_confidence", minConfidence.toDouble())
            put("progressive", progressive)
            put("live_preview", livePreview)
            put("run_sfm", runSfm)
            put("scan_mode", scanMode.id)
            if (crop != null && crop.radiusMeters > 0.05f) {
                put("crop", JSONObject().apply {
                    put("center", JSONArray().apply {
                        put(crop.centerX.toDouble())
                        put(crop.centerY.toDouble())
                        put(crop.centerZ.toDouble())
                    })
                    put("radius", crop.radiusMeters.toDouble())
                })
            }
        }
        return obj.toString()
    }
}

data class SogEncodeReport(
    val splatCount: Int,
    val shBands: Int,
    val fileSizeBytes: Long,
    val width: Int,
    val height: Int,
    val encodeMs: Long = 0L
)

data class EngineResult(
    val ok: Boolean,
    val cancelled: Boolean = false,
    val error: String? = null,
    val report: SogEncodeReport? = null,
    val totalMs: Long = 0L
)

fun interface NativeProgressListener {
    fun onProgress(
        stage: String,
        iter: Int,
        totalIters: Int,
        splatCount: Int,
        elapsedMs: Long,
        stepsPerSec: Float,
        previewJpeg: ByteArray?
    )
}

fun interface TurntableFrameListener {
    fun onFrame(index: Int, total: Int, rgbaBytes: ByteArray): Boolean
}

data class StreamingKeyframeStats(
    val keypointCount: Int = 0,
    val linkMatches: Int = 0,
    val trackingQuality: Float = 1f,
    val loopRevisitDetected: Boolean = false,
    val extractMs: Long = 0L
)

object NativeSogEngine {
    init {
        System.loadLibrary("sog_engine")
    }

    @JvmStatic
    private external fun generateDemoSog(outputPath: String): String

    @JvmStatic
    private external fun trainAndExportSog(
        requestJson: String,
        progressListener: NativeProgressListener?
    ): String

    @JvmStatic
    private external fun repackPlyToSog(
        rawSourcePath: String,
        outputSogPath: String,
        enableCrop: Boolean,
        cx: Float,
        cy: Float,
        cz: Float,
        radius: Float,
        minOpacity: Float,
        minConfidence: Float
    ): String

    @JvmStatic
    private external fun renderTurntableRgbaFrames(
        rawSourcePath: String,
        enableCrop: Boolean,
        cx: Float,
        cy: Float,
        cz: Float,
        radius: Float,
        minOpacity: Float,
        minConfidence: Float,
        numFrames: Int,
        width: Int,
        height: Int,
        listener: TurntableFrameListener
    ): String

    @JvmStatic
    external fun prepareTrainingStart()

    @JvmStatic
    external fun cancelTraining()

    @JvmStatic
    external fun warmupGpu(): Boolean

    @JvmStatic
    private external fun ingestStreamingKeyframeLuma(
        datasetDir: String,
        fileName: String,
        nv21Bytes: ByteArray,
        width: Int,
        height: Int
    ): String

    @JvmStatic
    external fun resetStreamingSession()

    fun ingestStreamingKeyframe(
        datasetDir: String,
        fileName: String,
        nv21Bytes: ByteArray,
        width: Int,
        height: Int
    ): StreamingKeyframeStats? {
        return try {
            val json = ingestStreamingKeyframeLuma(datasetDir, fileName, nv21Bytes, width, height)
            val obj = JSONObject(json)
            if (!obj.optBoolean("ok", false)) return null
            val st = obj.optJSONObject("stats") ?: return null
            StreamingKeyframeStats(
                keypointCount = st.optInt("keypoint_count", 0),
                linkMatches = st.optInt("link_matches", 0),
                trackingQuality = st.optDouble("tracking_quality", 1.0).toFloat(),
                loopRevisitDetected = st.optBoolean("loop_revisit_detected", false),
                extractMs = st.optLong("extract_ms", 0L)
            )
        } catch (_: Throwable) {
            null
        }
    }

    fun createDemoSog(outputPath: String): EngineResult =
        parseResult(generateDemoSog(outputPath))

    fun runTraining(
        config: TrainRequestConfig,
        listener: NativeProgressListener
    ): EngineResult = parseResult(trainAndExportSog(config.toJson(), listener))

    fun repackWithCrop(
        rawSourcePath: String,
        outputSogPath: String,
        crop: SphereCropConfig?,
        minOpacity: Float = 0.02f,
        minConfidence: Float = 0.0f
    ): EngineResult {
        val enabled = crop != null && crop.radiusMeters > 0.05f
        val json = repackPlyToSog(
            rawSourcePath = rawSourcePath,
            outputSogPath = outputSogPath,
            enableCrop = enabled,
            cx = crop?.centerX ?: 0f,
            cy = crop?.centerY ?: 0f,
            cz = crop?.centerZ ?: 0f,
            radius = crop?.radiusMeters ?: 0f,
            minOpacity = minOpacity,
            minConfidence = minConfidence
        )
        return parseResult(json)
    }

    fun renderTurntableFrames(
        rawSourcePath: String,
        crop: SphereCropConfig?,
        minOpacity: Float = 0.02f,
        minConfidence: Float = 0.0f,
        numFrames: Int = 60,
        width: Int = 544,
        height: Int = 720,
        listener: TurntableFrameListener
    ): Result<Unit> {
        val enabled = crop != null && crop.radiusMeters > 0.05f
        val json = renderTurntableRgbaFrames(
            rawSourcePath = rawSourcePath,
            enableCrop = enabled,
            cx = crop?.centerX ?: 0f,
            cy = crop?.centerY ?: 0f,
            cz = crop?.centerZ ?: 0f,
            radius = crop?.radiusMeters ?: 0f,
            minOpacity = minOpacity,
            minConfidence = minConfidence,
            numFrames = numFrames,
            width = width,
            height = height,
            listener = listener
        )
        return try {
            val obj = JSONObject(json)
            if (obj.optBoolean("ok", false)) {
                Result.success(Unit)
            } else {
                val err = if (obj.isNull("error")) "Video render failed" else obj.optString("error", "Video render failed")
                Result.failure(IllegalStateException(err))
            }
        } catch (e: Exception) {
            Result.failure(e)
        }
    }

    private fun parseResult(jsonStr: String): EngineResult {
        return try {
            val obj = JSONObject(jsonStr)
            val ok = obj.optBoolean("ok", false)
            val cancelled = obj.optBoolean("cancelled", false)
            val error = if (obj.isNull("error")) null else obj.optString("error", "").ifEmpty { null }
            val totalMs = obj.optLong("total_ms", 0L)
            val reportObj = obj.optJSONObject("report")
            val report = reportObj?.let {
                SogEncodeReport(
                    splatCount = it.optInt("splat_count", 0),
                    shBands = it.optInt("sh_bands", 0),
                    fileSizeBytes = it.optLong("file_size_bytes", 0L),
                    width = it.optInt("width", 0),
                    height = it.optInt("height", 0),
                    encodeMs = it.optLong("encode_ms", 0L)
                )
            }
            EngineResult(
                ok = ok,
                cancelled = cancelled,
                error = error,
                report = report,
                totalMs = totalMs
            )
        } catch (e: Exception) {
            EngineResult(ok = false, error = "JSON parse error: ${e.message}")
        }
    }
}
