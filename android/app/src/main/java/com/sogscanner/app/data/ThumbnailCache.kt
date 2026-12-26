package com.sogscanner.app.data

import android.graphics.BitmapFactory
import android.util.LruCache
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/**
 * Memory-bounded async thumbnail cache with `inSampleSize` downsampling so Gallery never
 * decodes full-res 1280x720 JPEGs on the Main thread or wastes 3.7 MB RAM per card.
 */
object ThumbnailCache {
    private const val CACHE_BYTES = 24 * 1024 * 1024 // 24 MiB

    private val cache = object : LruCache<String, ImageBitmap>(CACHE_BYTES) {
        override fun sizeOf(key: String, value: ImageBitmap): Int {
            return (value.width * value.height * 4).coerceAtLeast(1024)
        }
    }

    fun getCached(file: File?, lastModified: Long, maxDimPx: Int): ImageBitmap? {
        if (file == null) return null
        return cache.get(cacheKey(file, lastModified, maxDimPx))
    }

    suspend fun load(file: File?, lastModified: Long, maxDimPx: Int): ImageBitmap? {
        if (file == null) return null
        val key = cacheKey(file, lastModified, maxDimPx)
        cache.get(key)?.let { return it }

        return withContext(Dispatchers.IO) {
            cache.get(key)?.let { return@withContext it }
            val decoded = runCatching { decodeSampled(file.absolutePath, maxDimPx) }.getOrNull()
            if (decoded != null) {
                cache.put(key, decoded)
            }
            decoded
        }
    }

    private fun cacheKey(file: File, lastModified: Long, maxDimPx: Int): String =
        "${file.absolutePath}:$lastModified:$maxDimPx"

    private fun decodeSampled(path: String, maxDimPx: Int): ImageBitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        val rawW = bounds.outWidth
        val rawH = bounds.outHeight
        if (rawW <= 0 || rawH <= 0) return null

        var sample = 1
        val longEdge = maxOf(rawW, rawH)
        while (longEdge / (sample * 2) >= maxDimPx) {
            sample *= 2
        }

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
        }
        return BitmapFactory.decodeFile(path, opts)?.asImageBitmap()
    }
}
