package com.sogscanner.app.capture

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import com.sogscanner.app.engine.ScanMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.roundToInt

/**
 * Imports 1..N gallery photos (JPEG, 10-bit UltraHDR, HEIC/HEIF, WebP, PNG, 50-200MP Xiaomi Leica shots)
 * into an upright, EXIF-calibrated capture dataset.
 *
 * Uses a single stream/FD copy to a seekable local temp file + Android `ImageDecoder` (API 28+)
 * with `BitmapFactory.decodeFile` fallback so pipe ContentResolver URIs and HEIC/UltraHDR never fail.
 */
object PhotoDatasetImporter {
    private const val MAX_PHOTO_EDGE = 1440

    suspend fun importPhotos(
        context: Context,
        uris: List<Uri>,
        sceneId: String,
        sceneDir: File,
        onProgress: (Float, String) -> Unit = { _, _ -> }
    ): CaptureResult = withContext(Dispatchers.IO) {
        if (uris.size < 3) {
            throw IllegalArgumentException("Select at least 3 overlapping photos from different angles")
        }
        val cappedUris = if (uris.size <= 64) {
            uris
        } else {
            List(64) { i -> uris[(i * (uris.size - 1)) / 63] }
        }
        val datasetDir = File(sceneDir, "dataset").apply { mkdirs() }
        val imagesDir = File(datasetDir, "images").apply { mkdirs() }
        val tmpDir = File(sceneDir, "tmp_import").apply { mkdirs() }
        val thumbFile = File(sceneDir, "thumb.jpg")

        onProgress(0.1f, "Preparing photos (${cappedUris.size})…")

        val totalPhotos = cappedUris.size
        val doneCounter = AtomicInteger(0)
        val decodeSem = Semaphore(4)

        val decoded = try {
            coroutineScope {
                cappedUris.mapIndexed { idx, uri ->
                    async(Dispatchers.IO) {
                        decodeSem.withPermit {
                            decodeAndSaveUprightPhoto(context, uri, tmpDir, imagesDir, idx).also {
                                val done = doneCounter.incrementAndGet()
                                val frac = 0.10f + 0.85f * (done.toFloat() / totalPhotos.coerceAtLeast(1))
                                onProgress(frac, "Processing photo $done/$totalPhotos…")
                            }
                        }
                    }
                }.awaitAll().filterNotNull()
            }
        } finally {
            runCatching { tmpDir.deleteRecursively() }
        }

        if (decoded.size < 3) {
            throw IllegalArgumentException("At least 3 readable photos from different angles are required")
        }

        val finalPhotos = ArrayList<DecodedPhotoResult>(decoded.size)
        for ((newIdx, item) in decoded.withIndex()) {
            val expectedName = "frame_%04d.jpg".format(newIdx)
            val expectedFile = File(imagesDir, expectedName)
            if (item.file.absolutePath != expectedFile.absolutePath) {
                if (expectedFile.exists()) expectedFile.delete()
                if (!item.file.renameTo(expectedFile)) {
                    item.file.copyTo(expectedFile, overwrite = true)
                    item.file.delete()
                }
                finalPhotos.add(item.copy(file = expectedFile))
            } else {
                finalPhotos.add(item)
            }
        }

        val hero = finalPhotos[finalPhotos.size / 2]
        hero.file.copyTo(thumbFile, overwrite = true)

        val first = finalPhotos.first()
        val focalValues = finalPhotos.mapNotNull { it.focalPx }.sorted()
        val medFocal = if (focalValues.isNotEmpty()) focalValues[focalValues.size / 2] else null
        val meta = JSONObject().apply {
            put("width", first.w)
            put("height", first.h)
            put("sensor_orientation", 0)
            if (medFocal != null && medFocal > 100.0) {
                put("focal_px", medFocal)
            }
        }
        File(datasetDir, "capture_meta.json").writeText(meta.toString())

        onProgress(1f, "Ready (${finalPhotos.size} photos)")
        CaptureResult(
            sceneId = sceneId,
            datasetDir = datasetDir,
            thumbFile = thumbFile,
            frameCount = finalPhotos.size,
            anchorCenterPlySpace = floatArrayOf(0f, 0f, 0f),
            suggestedScanMode = if (finalPhotos.size <= 32) ScanMode.OBJECT else ScanMode.SPACE
        )
    }

    private fun copyUriOnceToTempFile(context: Context, uri: Uri, tmpFile: File): Boolean {
        // First try openInputStream once
        val copiedStream = runCatching {
            context.contentResolver.openInputStream(uri)?.use { ins ->
                BufferedOutputStream(FileOutputStream(tmpFile), 64 * 1024).use { outs ->
                    ins.copyTo(outs, 64 * 1024)
                }
                true
            } ?: false
        }.getOrDefault(false)
        if (copiedStream && tmpFile.exists() && tmpFile.length() > 32L) {
            return true
        }
        // Fallback: ParcelFileDescriptor (handles certain MIUI / cloud document providers)
        return runCatching {
            context.contentResolver.openFileDescriptor(uri, "r")?.use { pfd ->
                android.os.ParcelFileDescriptor.AutoCloseInputStream(pfd).use { ins ->
                    BufferedOutputStream(FileOutputStream(tmpFile), 64 * 1024).use { outs ->
                        ins.copyTo(outs, 64 * 1024)
                    }
                }
                true
            } ?: false
        }.getOrDefault(false) && tmpFile.exists() && tmpFile.length() > 32L
    }

    private fun decodeAndSaveUprightPhoto(
        context: Context,
        uri: Uri,
        tmpDir: File,
        imagesDir: File,
        idx: Int
    ): DecodedPhotoResult? {
        val tmpSrc = File(tmpDir, "src_%04d.bin".format(idx))
        if (!copyUriOnceToTempFile(context, uri, tmpSrc)) {
            return null
        }

        var exifOrientation = ExifInterface.ORIENTATION_NORMAL
        var focal35mm = 0.0
        runCatching {
            val exif = ExifInterface(tmpSrc.absolutePath)
            exifOrientation = exif.getAttributeInt(
                ExifInterface.TAG_ORIENTATION,
                ExifInterface.ORIENTATION_NORMAL
            )
            focal35mm = exif.getAttributeInt(
                ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
                0
            ).toDouble()
            if (focal35mm <= 0.0) {
                val fMm = exif.getAttributeDouble(ExifInterface.TAG_FOCAL_LENGTH, 0.0)
                // Smartphone main camera sensor ~1/1.3" - 1" (~3.5-4.5x crop, default ~24-26mm equiv if focal present)
                if (fMm in 2.0..14.0) {
                    focal35mm = 25.0
                }
            }
        }

        // Primary path: Android ImageDecoder (API 28+) handles HEIC, HEIF, AVIF, 10-bit UltraHDR JPEG,
        // WebP, PNG, and applies EXIF orientation automatically during hardware/SIMD decode!
        val upright: Bitmap = runCatching {
            val source = ImageDecoder.createSource(tmpSrc)
            ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = false
                runCatching {
                    decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
                }
                val srcW = info.size.width
                val srcH = info.size.height
                val longEdge = maxOf(srcW, srcH)
                if (longEdge > MAX_PHOTO_EDGE && srcW > 0 && srcH > 0) {
                    val s = MAX_PHOTO_EDGE.toFloat() / longEdge.toFloat()
                    val tw = ((srcW * s).roundToInt() / 2 * 2).coerceAtLeast(2)
                    val th = ((srcH * s).roundToInt() / 2 * 2).coerceAtLeast(2)
                    decoder.setTargetSize(tw, th)
                }
            }
        }.getOrNull() ?: decodeViaBitmapFactoryFallback(tmpSrc, exifOrientation) ?: run {
            runCatching { tmpSrc.delete() }
            return null
        }

        runCatching { tmpSrc.delete() }

        val finalW = upright.width
        val finalH = upright.height
        if (finalW < 16 || finalH < 16) {
            upright.recycle()
            return null
        }

        val outFile = File(imagesDir, "raw_photo_%04d.jpg".format(idx))
        try {
            BufferedOutputStream(FileOutputStream(outFile), 64 * 1024).use { bos ->
                upright.compress(Bitmap.CompressFormat.JPEG, 94, bos)
            }
        } finally {
            upright.recycle()
        }

        val longFinal = maxOf(finalW, finalH).toDouble()
        val focalPx = if (focal35mm in 12.0..120.0) {
            (focal35mm / 36.0) * longFinal
        } else {
            null
        }
        return DecodedPhotoResult(outFile, finalW, finalH, focalPx)
    }

    private fun decodeViaBitmapFactoryFallback(
        srcFile: File,
        exifOrientation: Int
    ): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(srcFile.absolutePath, bounds)
        val rawW = bounds.outWidth
        val rawH = bounds.outHeight
        if (rawW <= 0 || rawH <= 0) return null

        var inSample = 1
        val longRaw = maxOf(rawW, rawH)
        while ((longRaw / (inSample * 2)) >= MAX_PHOTO_EDGE) {
            inSample *= 2
        }

        val opts = BitmapFactory.Options().apply {
            inSampleSize = inSample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bmp = BitmapFactory.decodeFile(srcFile.absolutePath, opts) ?: return null

        val matrix = Matrix()
        when (exifOrientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.preScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.preScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.preScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.preScale(-1f, 1f)
            }
        }

        val rot90 = exifOrientation == ExifInterface.ORIENTATION_ROTATE_90 ||
            exifOrientation == ExifInterface.ORIENTATION_ROTATE_270 ||
            exifOrientation == ExifInterface.ORIENTATION_TRANSPOSE ||
            exifOrientation == ExifInterface.ORIENTATION_TRANSVERSE
        val dispW = if (rot90) bmp.height else bmp.width
        val dispH = if (rot90) bmp.width else bmp.height
        val scale = (MAX_PHOTO_EDGE.toFloat() / maxOf(dispW, dispH).toFloat()).coerceAtMost(1f)
        if (scale < 0.999f) {
            matrix.postScale(scale, scale)
        }

        return if (matrix.isIdentity) {
            bmp
        } else {
            Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true).also {
                if (it !== bmp) bmp.recycle()
            }
        }
    }

    private data class DecodedPhotoResult(
        val file: File,
        val w: Int,
        val h: Int,
        val focalPx: Double?
    )
}
