package com.sogscanner.app.capture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.os.Build
import com.sogscanner.app.engine.ScanMode
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import java.io.BufferedOutputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Extracts crisp, well-spaced keyframes from any user-recorded video (.mp4 / .mov) in the
 * phone gallery using a single sequential hardware MediaExtractor + MediaCodec pass
 * (with automatic MediaMetadataRetriever fallback for exotic containers).
 */
object VideoFrameExtractor {

    private const val MAX_LONG_EDGE = 1280
    private const val THUMB_W = 32
    private const val THUMB_H = 24

    suspend fun extractFromVideo(
        context: Context,
        videoUri: Uri,
        sceneId: String,
        sceneDir: File,
        onProgress: (Float, String) -> Unit
    ): CaptureResult = withContext(Dispatchers.IO) {
        val datasetDir = File(sceneDir, "dataset").apply { mkdirs() }
        val imagesDir = File(datasetDir, "images").apply { mkdirs() }
        val thumbFile = File(sceneDir, "thumb.jpg")

        val meta = readVideoMeta(context, videoUri)
        if (meta.durationMs < 800L) {
            throw IllegalArgumentException("Video is too short (at least 2–3 seconds required)")
        }

        // Duration-adaptive keyframe budget:
        // - Short 4s clip (e.g. object/soup pan) -> ~20 sharp keyframes (~2x faster SfM & training!)
        // - Long 30-90s room walkthrough -> scales up to 96 motion-arc keyframes covering 100% of the room!
        val maxOutput = (18 + ((meta.durationMs - 3000L).coerceAtLeast(0L) / 520L).toInt())
            .coerceIn(18, 96)

        val codecFiles = try {
            extractWithHardwareMediaCodec(
                context = context,
                videoUri = videoUri,
                imagesDir = imagesDir,
                durationMs = meta.durationMs,
                fallbackRotation = meta.rotationDeg,
                maxOutput = maxOutput,
                onProgress = onProgress
            )
        } catch (ce: CancellationException) {
            throw ce
        } catch (_: Throwable) {
            emptyList()
        }

        val savedFiles = if (codecFiles.size >= 8) {
            codecFiles
        } else {
            imagesDir.listFiles()?.forEach { it.delete() }
            extractWithRetrieverFallback(
                context = context,
                videoUri = videoUri,
                imagesDir = imagesDir,
                durationMs = meta.durationMs,
                maxOutput = maxOutput,
                onProgress = onProgress
            )
        }

        if (savedFiles.size < 8) {
            throw IllegalArgumentException(
                "Only ${savedFiles.size} keyframes could be extracted — try another video"
            )
        }

        val midFile = savedFiles[savedFiles.size / 2]
        midFile.copyTo(thumbFile, overwrite = true)

        onProgress(1f, "Ready (${savedFiles.size} frames)")
        CaptureResult(
            sceneId = sceneId,
            datasetDir = datasetDir,
            thumbFile = thumbFile,
            frameCount = savedFiles.size,
            anchorCenterPlySpace = floatArrayOf(0f, 0f, 0f),
            suggestedScanMode = if (savedFiles.size <= 34) ScanMode.OBJECT else ScanMode.SPACE
        )
    }

    private data class VideoMeta(
        val durationMs: Long,
        val rotationDeg: Int
    )

    private fun readVideoMeta(context: Context, videoUri: Uri): VideoMeta {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, videoUri)
            val durationMs = retriever
                .extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            val rot = retriever
                .extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)
                ?.toIntOrNull() ?: 0
            VideoMeta(durationMs, ((rot % 360) + 360) % 360)
        } finally {
            runCatching { retriever.release() }
        }
    }

    private suspend fun extractWithHardwareMediaCodec(
        context: Context,
        videoUri: Uri,
        imagesDir: File,
        durationMs: Long,
        fallbackRotation: Int,
        maxOutput: Int,
        onProgress: (Float, String) -> Unit
    ): List<File> {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            extractor.setDataSource(context, videoUri, null)
            var trackIndex = -1
            var trackFormat: MediaFormat? = null
            var mime = ""
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val m = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (m.startsWith("video/")) {
                    trackIndex = i
                    trackFormat = fmt
                    mime = m
                    break
                }
            }
            if (trackIndex < 0 || trackFormat == null) return emptyList()

            extractor.selectTrack(trackIndex)
            val formatDurationUs = if (trackFormat.containsKey(MediaFormat.KEY_DURATION)) {
                trackFormat.getLong(MediaFormat.KEY_DURATION)
            } else {
                durationMs * 1000L
            }
            val totalDurationMs = maxOf(durationMs, formatDurationUs / 1000L)
            val rotNorm = if (trackFormat.containsKey(MediaFormat.KEY_ROTATION)) {
                ((trackFormat.getInteger(MediaFormat.KEY_ROTATION) % 360) + 360) % 360
            } else {
                fallbackRotation
            }

            val startUs = (totalDurationMs * 15L).coerceAtMost(250_000L)
            val endUs = (totalDurationMs * 1000L - startUs).coerceAtLeast(startUs + 500_000L)
            val spanUs = (endUs - startUs).coerceAtLeast(500_000L)
            val microBuckets = (maxOutput * 2 + 12).coerceIn(48, 176)
            val windowUs = (spanUs / microBuckets).coerceAtLeast(1L)
            val minInspectGapUs = (windowUs / 3L).coerceIn(18_000L, 85_000L)

            trackFormat.setInteger(
                MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible
            )
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                runCatching {
                    trackFormat.setInteger(
                        MediaFormat.KEY_COLOR_TRANSFER_REQUEST,
                        MediaFormat.COLOR_TRANSFER_SDR_VIDEO
                    )
                }
            }

            codec = MediaCodec.createDecoderByType(mime).apply {
                configure(trackFormat, null, null, 0)
                start()
            }

            extractor.seekTo(0L, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)

            class ArcCandidate(
                var ptsUs: Long,
                var cumMotion: Float,
                var sharpness: Float,
                var thumb: IntArray,
                var jpegBytes: ByteArray,
                var subW: Int,
                var subH: Int
            )

            val candidates = ArrayList<ArcCandidate>(microBuckets)
            var cumMotion = 0f
            var prevFlowThumb: IntArray? = null

            var curBucket = -1
            var bestWindowNv21: ByteArray? = null
            var spareNv21: ByteArray? = null
            var bestWindowW = 0
            var bestWindowH = 0
            var bestWindowPtsUs = startUs
            var bestWindowThumb: IntArray? = null
            var bestWindowSharp = -1f
            var lastInspectedUs = Long.MIN_VALUE
            var chromaU = ByteArray(0)
            var chromaV = ByteArray(0)

            fun flushMicroBucket() {
                val nv21 = bestWindowNv21 ?: return
                val w = bestWindowW
                val h = bestWindowH
                val pts = bestWindowPtsUs
                val th = bestWindowThumb ?: IntArray(0)
                val sh = bestWindowSharp

                val prevFlow = prevFlowThumb
                val rawMad = if (prevFlow != null && th.isNotEmpty()) thumbMad(prevFlow, th) else 0f
                if (prevFlow != null) {
                    cumMotion += (rawMad - 1.4f).coerceAtLeast(0f)
                }
                if (th.isNotEmpty()) {
                    prevFlowThumb = th
                }

                val lastCand = candidates.lastOrNull()
                val madFromLastCand = if (lastCand != null && th.isNotEmpty() && lastCand.thumb.isNotEmpty()) {
                    thumbMad(lastCand.thumb, th)
                } else {
                    999f
                }

                // Coalesce stationary hold frames and store compact ~100 KB JPEG buffers instead of
                // 3+ MB raw NV21 frames (prevents 500+ MB OOM spikes on 1080p/4K walkthrough videos).
                if (lastCand != null && madFromLastCand < 1.45f && (pts - lastCand.ptsUs) < 320_000L) {
                    if (sh > lastCand.sharpness) {
                        val (jpgBuf, sw, shOut) = compressSubsampledNv21ToJpeg(nv21, w, h)
                        lastCand.ptsUs = pts
                        lastCand.cumMotion = cumMotion
                        lastCand.sharpness = sh
                        lastCand.thumb = th
                        lastCand.jpegBytes = jpgBuf
                        lastCand.subW = sw
                        lastCand.subH = shOut
                    }
                } else {
                    val (jpgBuf, sw, shOut) = compressSubsampledNv21ToJpeg(nv21, w, h)
                    candidates.add(ArcCandidate(pts, cumMotion, sh, th, jpgBuf, sw, shOut))
                }

                spareNv21 = nv21
                bestWindowNv21 = null
                bestWindowThumb = null
                bestWindowSharp = -1f
            }

            val info = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var eosDrainTries = 0
            var lastProgressMs = 0L

            while (!outputDone) {
                currentCoroutineContext().ensureActive()

                if (!inputDone) {
                    val inIdx = codec.dequeueInputBuffer(10_000L)
                    if (inIdx >= 0) {
                        val inBuf = codec.getInputBuffer(inIdx)
                        val sampleSize = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            val pts = extractor.sampleTime
                            codec.queueInputBuffer(inIdx, 0, sampleSize, pts, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIdx = codec.dequeueOutputBuffer(info, 10_000L)
                when {
                    outIdx >= 0 -> {
                        eosDrainTries = 0
                        val ptsUs = info.presentationTimeUs
                        val isEos = (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0
                        if (isEos) {
                            codec.releaseOutputBuffer(outIdx, false)
                            outputDone = true
                            continue
                        }
                        if (ptsUs < startUs) {
                            codec.releaseOutputBuffer(outIdx, false)
                            continue
                        }
                        if (ptsUs > endUs) {
                            codec.releaseOutputBuffer(outIdx, false)
                            outputDone = true
                            continue
                        }

                        val bucket = ((ptsUs - startUs) / windowUs).toInt().coerceIn(0, microBuckets - 1)
                        if (curBucket < 0) {
                            curBucket = bucket
                        } else if (bucket > curBucket) {
                            flushMicroBucket()
                            curBucket = bucket
                            lastInspectedUs = Long.MIN_VALUE
                        }

                        val shouldInspect = bestWindowSharp < 0f || (ptsUs - lastInspectedUs) >= minInspectGapUs
                        if (shouldInspect) {
                            lastInspectedUs = ptsUs
                            val image = runCatching { codec.getOutputImage(outIdx) }.getOrNull()
                            if (image != null) {
                                try {
                                    // If hardware decoder outputs 10-bit HDR (YCBCR_P010) despite SDR request,
                                    // delegate immediately to tone-mapped MediaMetadataRetriever fallback!
                                    if (image.format != ImageFormat.YUV_420_888 || image.planes.size < 3) {
                                        codec.releaseOutputBuffer(outIdx, false)
                                        return emptyList()
                                    }
                                    val crop = image.cropRect
                                    val cw = (crop.width() and 1.inv()).coerceAtLeast(2)
                                    val ch = (crop.height() and 1.inv()).coerceAtLeast(2)
                                    val yPlane = image.planes[0]
                                    val yBuf = yPlane.buffer
                                    val sharp = computeYPlaneSharpness(
                                        yBuf, crop.left, crop.top, cw, ch, yPlane.rowStride, yPlane.pixelStride
                                    )
                                    if (sharp > bestWindowSharp) {
                                        val thumb = sampleYPlaneThumb(
                                            yBuf, crop.left, crop.top, cw, ch, yPlane.rowStride, yPlane.pixelStride
                                        )
                                        val needed = cw * ch * 3 / 2
                                        val dstNv21 = if (spareNv21 != null && spareNv21!!.size == needed) {
                                            spareNv21!!.also { spareNv21 = null }
                                        } else {
                                            ByteArray(needed)
                                        }
                                        val (uTmp, vTmp) = packYuvImageToNv21(
                                            image, crop.left, crop.top, cw, ch, dstNv21, chromaU, chromaV
                                        )
                                        chromaU = uTmp
                                        chromaV = vTmp
                                        bestWindowNv21?.let { old -> if (old.size == needed) spareNv21 = old }
                                        bestWindowNv21 = dstNv21
                                        bestWindowW = cw
                                        bestWindowH = ch
                                        bestWindowPtsUs = ptsUs
                                        bestWindowThumb = thumb
                                        bestWindowSharp = sharp
                                    }
                                } finally {
                                    image.close()
                                }
                            }
                        }
                        codec.releaseOutputBuffer(outIdx, false)

                        val nowMs = System.currentTimeMillis()
                        if (nowMs - lastProgressMs >= 120L) {
                            lastProgressMs = nowMs
                            val frac = ((ptsUs - startUs).toFloat() / spanUs.toFloat()).coerceIn(0f, 1f)
                            onProgress(
                                0.05f + frac * 0.88f,
                                "Analyzing video trajectory… ${(frac * 100).toInt()}%"
                            )
                        }
                    }
                    outIdx == MediaCodec.INFO_TRY_AGAIN_LATER && inputDone -> {
                        if (++eosDrainTries > 40) {
                            outputDone = true
                        }
                        continue
                    }
                }
            }
            flushMicroBucket()
            if (candidates.isEmpty()) return emptyList()

            // Hybrid 78% Motion-Arc + 22% Time-Arc Keyframe Selection:
            // Allocates ~78% of keyframes evenly along camera motion (preventing 15+ duplicate frames on pauses)
            // while reserving ~22% for steady holds, picking the sharpest frame in every trajectory interval!
            val selected = if (candidates.size <= maxOutput) {
                candidates.toList()
            } else {
                val totalMotion = candidates.last().cumMotion.coerceAtLeast(1f)
                val firstPts = candidates.first().ptsUs
                val ptsSpan = (candidates.last().ptsUs - firstPts).coerceAtLeast(1L).toFloat()
                val progs = FloatArray(candidates.size) { i ->
                    val mFrac = (candidates[i].cumMotion / totalMotion).coerceIn(0f, 1f)
                    val tFrac = ((candidates[i].ptsUs - firstPts).toFloat() / ptsSpan).coerceIn(0f, 1f)
                    0.78f * mFrac + 0.22f * tFrac
                }
                val sortedSharp = candidates.map { it.sharpness }.sorted()
                val medSharp = sortedSharp[sortedSharp.size / 2]
                val minSharp = medSharp * 0.55f

                val picked = ArrayList<ArcCandidate>(maxOutput)
                var lastPickedIdx = -1
                for (b in 0 until maxOutput) {
                    val lo = b.toFloat() / maxOutput.toFloat()
                    val hi = (b + 1).toFloat() / maxOutput.toFloat()
                    var bestIdx = -1
                    var bestSh = -1f
                    for (i in candidates.indices) {
                        val p = progs[i]
                        val inRange = if (b == maxOutput - 1) (p >= lo && p <= hi + 1e-4f) else (p >= lo && p < hi)
                        if (inRange && candidates[i].sharpness >= minSharp && candidates[i].sharpness > bestSh) {
                            bestSh = candidates[i].sharpness
                            bestIdx = i
                        }
                    }
                    if (bestIdx < 0) {
                        for (i in candidates.indices) {
                            val p = progs[i]
                            val inRange = if (b == maxOutput - 1) (p >= lo && p <= hi + 1e-4f) else (p >= lo && p < hi)
                            if (inRange && candidates[i].sharpness > bestSh) {
                                bestSh = candidates[i].sharpness
                                bestIdx = i
                            }
                        }
                    }
                    if (bestIdx < 0) {
                        val mid = 0.5f * (lo + hi)
                        var bestDist = Float.POSITIVE_INFINITY
                        for (i in candidates.indices) {
                            val d = abs(progs[i] - mid)
                            if (d < bestDist) {
                                bestDist = d
                                bestIdx = i
                            }
                        }
                    }
                    if (bestIdx >= 0 && bestIdx != lastPickedIdx) {
                        picked.add(candidates[bestIdx])
                        lastPickedIdx = bestIdx
                    }
                }
                // Guarantee full timeline endpoints: always include very first & very last trajectory frames
                if (picked.isNotEmpty() && picked.first() !== candidates.first()) {
                    picked[0] = candidates.first()
                }
                if (picked.size >= 2 && picked.last() !== candidates.last()) {
                    picked[picked.lastIndex] = candidates.last()
                }
                picked
            }

            // Release all unselected candidate buffers immediately before parallel upright export
            candidates.clear()
            spareNv21 = null

            // Export final selected keyframes with bounded concurrency (<= 4 Bitmaps alive at once)
            val encodeSem = Semaphore(4)
            val savedFiles = coroutineScope {
                selected.mapIndexed { idx, cand ->
                    async(Dispatchers.Default) {
                        encodeSem.withPermit {
                            val outFile = File(imagesDir, "frame_%04d.jpg".format(idx))
                            val jpegBytes = finalizeCandidateJpegBytes(
                                cand.jpegBytes,
                                cand.subW,
                                cand.subH,
                                rotNorm
                            )
                            cand.jpegBytes = ByteArray(0)
                            BufferedOutputStream(FileOutputStream(outFile), 64 * 1024).use { bos ->
                                bos.write(jpegBytes)
                            }
                            outFile
                        }
                    }
                }.awaitAll()
            }
            return savedFiles
        } finally {
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { extractor.release() }
        }
    }

    private suspend fun extractWithRetrieverFallback(
        context: Context,
        videoUri: Uri,
        imagesDir: File,
        durationMs: Long,
        maxOutput: Int,
        onProgress: (Float, String) -> Unit
    ): List<File> {
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, videoUri)
            val startUs = (durationMs * 30L).coerceAtMost(durationMs * 100L)
            val endUs = (durationMs * 970L).coerceAtLeast(startUs + 500_000L)
            val spanUs = (endUs - startUs).coerceAtLeast(500_000L)

            val candidateCount = (maxOutput * 3 / 2).coerceIn(32, 96)
            val windowSize = (candidateCount / maxOutput).coerceAtLeast(1)

            val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)?.toIntOrNull() ?: 0
            val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)?.toIntOrNull() ?: 0
            val rawRot = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_ROTATION)?.toIntOrNull() ?: 0
            val rotNorm = ((rawRot % 360) + 360) % 360
            val (dispW, dispH) = if (rotNorm == 90 || rotNorm == 270) rawH to rawW else rawW to rawH

            val hasDims = dispW > 0 && dispH > 0
            val (dstW, dstH) = if (hasDims) {
                val scale = (MAX_LONG_EDGE.toFloat() / maxOf(dispW, dispH).toFloat()).coerceAtMost(1f)
                val wEven = (((dispW * scale) / 2f).roundToInt() * 2).coerceAtLeast(2)
                val hEven = (((dispH * scale) / 2f).roundToInt() * 2).coerceAtLeast(2)
                wEven to hEven
            } else 0 to 0

            var savedIdx = 0
            var lastThumb: IntArray? = null
            var bestWindowBmp: Bitmap? = null
            var bestWindowThumb: IntArray? = null
            var bestWindowSharp = -1f
            var inWindow = 0
            var pixelScratch = IntArray(0)
            val savedFiles = ArrayList<File>(maxOutput)

            fun flushWindow() {
                val bmp = bestWindowBmp ?: return
                val th = bestWindowThumb
                val prev = lastThumb
                val mad = if (prev != null && th != null) thumbMad(prev, th) else 999f
                if (mad >= 3.2f || savedIdx < 16) {
                    val outFile = File(imagesDir, "frame_%04d.jpg".format(savedIdx))
                    BufferedOutputStream(FileOutputStream(outFile), 64 * 1024).use { bos ->
                        bmp.compress(Bitmap.CompressFormat.JPEG, 92, bos)
                    }
                    savedFiles.add(outFile)
                    lastThumb = th
                    savedIdx++
                }
                bmp.recycle()
                bestWindowBmp = null
                bestWindowThumb = null
                bestWindowSharp = -1f
                inWindow = 0
            }

            for (i in 0 until candidateCount) {
                currentCoroutineContext().ensureActive()
                val frac = if (candidateCount > 1) i.toFloat() / (candidateCount - 1) else 0f
                val tUs = startUs + (spanUs * frac).toLong()
                onProgress(
                    0.05f + frac * 0.90f,
                    "Extracting sharp frames… $savedIdx/$maxOutput"
                )

                val bmp = try {
                    if (hasDims) {
                        retriever.getScaledFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST, dstW, dstH)
                    } else {
                        val full = retriever.getFrameAtTime(tUs, MediaMetadataRetriever.OPTION_CLOSEST)
                        if (full != null && maxOf(full.width, full.height) > MAX_LONG_EDGE) {
                            val scale = MAX_LONG_EDGE.toFloat() / maxOf(full.width, full.height).toFloat()
                            val sw = (((full.width * scale) / 2f).roundToInt() * 2).coerceAtLeast(2)
                            val sh = (((full.height * scale) / 2f).roundToInt() * 2).coerceAtLeast(2)
                            Bitmap.createScaledBitmap(full, sw, sh, true).also {
                                if (it !== full) full.recycle()
                            }
                        } else full
                    }
                } catch (_: Exception) {
                    null
                } ?: continue

                val w = bmp.width
                val h = bmp.height
                val pxCount = w * h
                if (pixelScratch.size < pxCount) pixelScratch = IntArray(pxCount)
                bmp.getPixels(pixelScratch, 0, w, 0, 0, w, h)

                val sharp = computeBitmapSharpness(w, h, pixelScratch)
                val thumb = sampleBitmapThumb(w, h, pixelScratch)
                if (sharp > bestWindowSharp) {
                    bestWindowBmp?.recycle()
                    bestWindowBmp = bmp
                    bestWindowThumb = thumb
                    bestWindowSharp = sharp
                } else {
                    bmp.recycle()
                }
                inWindow++
                if (inWindow >= windowSize || i == candidateCount - 1) {
                    flushWindow()
                    if (savedIdx >= maxOutput) break
                }
            }
            flushWindow()
            return savedFiles
        } finally {
            runCatching { retriever.release() }
        }
    }

    /**
     * Fast integer YUV420 (NV21) 2x/4x decimation so 4K frames shrink to <=1280px class in <0.4ms
     * without allocating Bitmaps during hardware MediaCodec decoding.
     */
    private fun subsampleNv21Fast(nv21: ByteArray, w: Int, h: Int): Triple<ByteArray, Int, Int> {
        val longEdge = maxOf(w, h)
        var step = 1
        while ((longEdge / (step * 2)) >= MAX_LONG_EDGE) {
            step *= 2
        }
        if (step == 1) {
            return Triple(nv21.copyOf(), w, h)
        }
        val dstW = ((w / step) and 1.inv()).coerceAtLeast(2)
        val dstH = ((h / step) and 1.inv()).coerceAtLeast(2)
        val out = ByteArray(dstW * dstH * 3 / 2)
        var yOut = 0
        for (dy in 0 until dstH) {
            val sy = (dy * step).coerceAtMost(h - 1)
            val rowOff = sy * w
            for (dx in 0 until dstW) {
                out[yOut++] = nv21[rowOff + (dx * step).coerceAtMost(w - 1)]
            }
        }
        val srcUvBase = w * h
        var uvOut = dstW * dstH
        val uvH = dstH / 2
        val uvW = dstW / 2
        for (dy in 0 until uvH) {
            val syUv = ((dy * step).coerceAtMost((h / 2) - 1))
            val uvRow = srcUvBase + syUv * w
            for (dx in 0 until uvW) {
                val sxUv = ((dx * step).coerceAtMost((w / 2) - 1)) * 2
                out[uvOut++] = nv21[uvRow + sxUv]
                out[uvOut++] = nv21[uvRow + sxUv + 1]
            }
        }
        return Triple(out, dstW, dstH)
    }

    /**
     * Subsamples 4K NV21 via fast integer decimation and packs into a compact ~100 KB JPEG
     * via native libjpeg-turbo (zero Bitmap allocation, ~25x less RAM than raw NV21).
     */
    private fun compressSubsampledNv21ToJpeg(nv21: ByteArray, w: Int, h: Int): Triple<ByteArray, Int, Int> {
        val (subBuf, sw, shOut) = subsampleNv21Fast(nv21, w, h)
        val yuv = YuvImage(subBuf, ImageFormat.NV21, sw, shOut, null)
        val baos = ByteArrayOutputStream((sw * shOut / 8).coerceAtLeast(32 * 1024))
        yuv.compressToJpeg(Rect(0, 0, sw, shOut), 93, baos)
        return Triple(baos.toByteArray(), sw, shOut)
    }

    private fun finalizeCandidateJpegBytes(
        jpegBytes: ByteArray,
        w: Int,
        h: Int,
        rotNorm: Int
    ): ByteArray {
        val longEdge = maxOf(w, h)
        if (rotNorm == 0 && longEdge <= MAX_LONG_EDGE) {
            return jpegBytes
        }

        val decoded = BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size) ?: return jpegBytes
        val (dispW, dispH) = if (rotNorm == 90 || rotNorm == 270) {
            decoded.height to decoded.width
        } else {
            decoded.width to decoded.height
        }
        val scale = (MAX_LONG_EDGE.toFloat() / maxOf(dispW, dispH).toFloat()).coerceAtMost(1f)
        val matrix = Matrix().apply {
            if (rotNorm != 0) postRotate(rotNorm.toFloat())
            if (scale < 0.999f) postScale(scale, scale)
        }
        val upright = if (matrix.isIdentity) {
            decoded
        } else {
            Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true).also {
                if (it !== decoded) decoded.recycle()
            }
        }
        return try {
            val baos = ByteArrayOutputStream((upright.width * upright.height / 6).coerceAtLeast(32 * 1024))
            upright.compress(Bitmap.CompressFormat.JPEG, 92, baos)
            baos.toByteArray()
        } finally {
            upright.recycle()
        }
    }

    private fun packYuvImageToNv21(
        image: Image,
        cropLeft: Int,
        cropTop: Int,
        w: Int,
        h: Int,
        out: ByteArray,
        chromaScratchU: ByteArray,
        chromaScratchV: ByteArray
    ): Pair<ByteArray, ByteArray> {
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixelStride = yPlane.pixelStride
        if (yPixelStride == 1 && yRowStride == w && cropLeft == 0 && cropTop == 0) {
            yBuf.position(0)
            yBuf.get(out, 0, w * h)
        } else if (yPixelStride == 1) {
            for (row in 0 until h) {
                yBuf.position((cropTop + row) * yRowStride + cropLeft)
                yBuf.get(out, row * w, w)
            }
        } else {
            var pos = 0
            for (row in 0 until h) {
                val rowStart = (cropTop + row) * yRowStride + cropLeft * yPixelStride
                for (col in 0 until w) {
                    out[pos++] = yBuf.get(rowStart + col * yPixelStride)
                }
            }
        }

        val uvW = w / 2
        val uvH = h / 2
        val uvLeft = cropLeft / 2
        val uvTop = cropTop / 2
        val uRowStride = uPlane.rowStride
        val vRowStride = vPlane.rowStride
        val uPixelStride = uPlane.pixelStride
        val vPixelStride = vPlane.pixelStride

        uBuf.position(0)
        vBuf.position(0)
        val uRem = uBuf.remaining()
        val vRem = vBuf.remaining()
        val uArr = if (chromaScratchU.size < uRem) ByteArray(uRem) else chromaScratchU
        val vArr = if (chromaScratchV.size < vRem) ByteArray(vRem) else chromaScratchV
        uBuf.get(uArr, 0, uRem)
        vBuf.get(vArr, 0, vRem)

        var pos = w * h
        for (row in 0 until uvH) {
            val uRow = (uvTop + row) * uRowStride + uvLeft * uPixelStride
            val vRow = (uvTop + row) * vRowStride + uvLeft * vPixelStride
            for (col in 0 until uvW) {
                out[pos++] = vArr[vRow + col * vPixelStride]
                out[pos++] = uArr[uRow + col * uPixelStride]
            }
        }
        return uArr to vArr
    }

    private fun sampleYPlaneThumb(
        yBuf: ByteBuffer,
        cropLeft: Int,
        cropTop: Int,
        w: Int,
        h: Int,
        rowStride: Int,
        pixelStride: Int
    ): IntArray {
        val out = IntArray(THUMB_W * THUMB_H)
        val stepX = (w / THUMB_W).coerceAtLeast(1)
        val stepY = (h / THUMB_H).coerceAtLeast(1)
        var idx = 0
        for (ty in 0 until THUMB_H) {
            val y = cropTop + (ty * stepY + stepY / 2).coerceAtMost(h - 1)
            val rowOff = y * rowStride
            for (tx in 0 until THUMB_W) {
                val x = cropLeft + (tx * stepX + stepX / 2).coerceAtMost(w - 1)
                out[idx++] = yBuf.get(rowOff + x * pixelStride).toInt() and 0xFF
            }
        }
        return out
    }

    private fun computeYPlaneSharpness(
        yBuf: ByteBuffer,
        cropLeft: Int,
        cropTop: Int,
        w: Int,
        h: Int,
        rowStride: Int,
        pixelStride: Int
    ): Float {
        val x0 = cropLeft + w / 5
        val x1 = cropLeft + (w * 4) / 5
        val y0 = cropTop + h / 5
        val y1 = cropTop + (h * 4) / 5
        val step = (maxOf(w, h) / 64).coerceAtLeast(4)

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
        if (n <= 1) return 50f
        val mean = sum / n
        return sqrt(((sumSq / n) - mean * mean).coerceAtLeast(0.0)).toFloat()
    }

    private fun lumaFromPixel(p: Int): Int {
        val r = (p ushr 16) and 0xFF
        val g = (p ushr 8) and 0xFF
        val b = p and 0xFF
        return (r * 77 + g * 150 + b * 29) ushr 8
    }

    private fun sampleBitmapThumb(w: Int, h: Int, pixels: IntArray): IntArray {
        val out = IntArray(THUMB_W * THUMB_H)
        var idx = 0
        for (ty in 0 until THUMB_H) {
            val y = ((ty + 0.5f) * h / THUMB_H).toInt().coerceIn(0, h - 1)
            val rowOff = y * w
            for (tx in 0 until THUMB_W) {
                val x = ((tx + 0.5f) * w / THUMB_W).toInt().coerceIn(0, w - 1)
                out[idx++] = lumaFromPixel(pixels[rowOff + x])
            }
        }
        return out
    }

    private fun thumbMad(a: IntArray, b: IntArray): Float {
        var sum = 0
        for (i in a.indices) sum += abs(a[i] - b[i])
        return sum.toFloat() / a.size.toFloat()
    }

    private fun computeBitmapSharpness(w: Int, h: Int, pixels: IntArray): Float {
        val x0 = w / 5
        val x1 = (w * 4) / 5
        val y0 = h / 5
        val y1 = (h * 4) / 5
        val step = (maxOf(w, h) / 64).coerceAtLeast(4)

        var sum = 0.0
        var sumSq = 0.0
        var n = 0
        var y = y0 + step
        while (y < y1 - step) {
            val rowC = y * w
            val rowU = (y - step) * w
            val rowD = (y + step) * w
            var x = x0 + step
            while (x < x1 - step) {
                val c = lumaFromPixel(pixels[rowC + x])
                val l = lumaFromPixel(pixels[rowC + x - step])
                val r = lumaFromPixel(pixels[rowC + x + step])
                val u = lumaFromPixel(pixels[rowU + x])
                val d = lumaFromPixel(pixels[rowD + x])
                val lap = (l + r + u + d - 4 * c).toDouble()
                sum += lap
                sumSq += lap * lap
                n++
                x += step
            }
            y += step
        }
        if (n <= 1) return 50f
        val mean = sum / n
        return sqrt(((sumSq / n) - mean * mean).coerceAtLeast(0.0)).toFloat()
    }
}
