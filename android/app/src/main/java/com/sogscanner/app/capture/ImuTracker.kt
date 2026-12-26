package com.sogscanner.app.capture

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

data class ImuFrameSample(
    val hasGyro: Boolean,
    val hasAttitude: Boolean,
    val angularSpeedRadS: Float,
    val downCam: FloatArray,
    val rCamFromImu: FloatArray?,
    val forwardImu: FloatArray?
)

/**
 * Hardware Gyroscope + Game-Rotation-Vector IMU fusion helper.
 *
 * Computes the live right-handed SO(3) camera-to-IMU rotation matrix `R_cam_from_imu`,
 * gravity down vector in unrotated camera sensor space (`down_cam`), optical axis in
 * IMU world (`forward_imu`), and EMA-smoothed instantaneous angular speed (`rad/s`).
 */
class ImuTracker(context: Context) : SensorEventListener {
    private val sensorManager: SensorManager? =
        context.applicationContext.getSystemService(Context.SENSOR_SERVICE) as? SensorManager

    private val lock = Any()
    private val rWorldFromDev = FloatArray(9).apply {
        this[0] = 1f; this[4] = 1f; this[8] = 1f
    }
    // Lock-protected zero-allocation 64-sample IMU history ring (~320-640ms at SENSOR_DELAY_GAME)
    // storing hardware-aligned BOOTTIME & MONOTONIC timestamps free of UI-Looper batching jitter!
    private val ringBootTs = LongArray(IMU_RING_CAP)
    private val ringMonoTs = LongArray(IMU_RING_CAP)
    private val ringMats = Array(IMU_RING_CAP) { FloatArray(9) }
    private var ringHead = 0
    private var ringCount = 0
    private val interpScratch = FloatArray(9)
    private var sensorThread: HandlerThread? = null

    private val rotScratch = FloatArray(9)
    private val gravityDev = FloatArray(3)
    private var rCamFromDev = buildCamFromDev(90)

    @Volatile
    var sensorOrientationDeg: Int = 90
        private set

    @Volatile
    private var cameraTimestampIsRealtime: Boolean? = null

    private var hasAttitude = false
    private var hasGravity = false
    private var hasGyro = false
    private var emaAngularSpeed = 0f
    private var started = false

    fun setSensorOrientation(deg: Int) {
        val norm = ((deg % 360) + 360) % 360
        synchronized(lock) {
            sensorOrientationDeg = norm
            rCamFromDev = buildCamFromDev(norm)
        }
    }

    fun setCameraTimestampSource(isRealtime: Boolean) {
        cameraTimestampIsRealtime = isRealtime
    }

    fun start() {
        val sm = sensorManager ?: return
        val handler: Handler
        synchronized(lock) {
            if (started) return
            started = true
            ringHead = 0
            ringCount = 0
            val ht = HandlerThread("SogImuSensorThread").apply { start() }
            sensorThread = ht
            handler = Handler(ht.looper)
        }
        val rotSensor = sm.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sm.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)
        if (rotSensor != null) {
            sm.registerListener(this, rotSensor, SensorManager.SENSOR_DELAY_GAME, handler)
        } else {
            sm.getDefaultSensor(Sensor.TYPE_GRAVITY)?.let { grav ->
                sm.registerListener(this, grav, SensorManager.SENSOR_DELAY_GAME, handler)
            }
        }
        sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let { gyro ->
            sm.registerListener(this, gyro, SensorManager.SENSOR_DELAY_GAME, handler)
        }
    }

    fun stop() {
        val sm = sensorManager ?: return
        val ht: HandlerThread?
        synchronized(lock) {
            if (!started) return
            started = false
            ringHead = 0
            ringCount = 0
            hasAttitude = false
            hasGravity = false
            hasGyro = false
            ht = sensorThread
            sensorThread = null
        }
        sm.unregisterListener(this)
        ht?.quitSafely()
    }

    fun snapshotForFrame(rotationDegrees: Int, frameTimestampNs: Long = 0L): ImuFrameSample {
        synchronized(lock) {
            if (hasAttitude) {
                val srcWorldFromDev = interpolateWorldFromDevLocked(frameTimestampNs)
                val rCamFromImu = FloatArray(9)
                for (r in 0..2) {
                    val ar0 = rCamFromDev[r * 3]
                    val ar1 = rCamFromDev[r * 3 + 1]
                    val ar2 = rCamFromDev[r * 3 + 2]
                    for (c in 0..2) {
                        rCamFromImu[r * 3 + c] =
                            ar0 * srcWorldFromDev[c * 3] +
                            ar1 * srcWorldFromDev[c * 3 + 1] +
                            ar2 * srcWorldFromDev[c * 3 + 2]
                    }
                }
                // World gravity is (0, 0, -1) since Android world +Z points UP (anti-gravity).
                val downCam = normalizeVec3(
                    -rCamFromImu[2],
                    -rCamFromImu[5],
                    -rCamFromImu[8]
                )
                val forwardImu = normalizeVec3(
                    rCamFromImu[6],
                    rCamFromImu[7],
                    rCamFromImu[8]
                )
                return ImuFrameSample(
                    hasGyro = hasGyro,
                    hasAttitude = true,
                    angularSpeedRadS = emaAngularSpeed,
                    downCam = downCam,
                    rCamFromImu = rCamFromImu,
                    forwardImu = forwardImu
                )
            }

            if (hasGravity) {
                // TYPE_GRAVITY points along +Z_world (anti-gravity) at rest, so down_dev = -gravity_dev.
                val dx = -gravityDev[0]
                val dy = -gravityDev[1]
                val dz = -gravityDev[2]
                val downCam = normalizeVec3(
                    rCamFromDev[0] * dx + rCamFromDev[1] * dy + rCamFromDev[2] * dz,
                    rCamFromDev[3] * dx + rCamFromDev[4] * dy + rCamFromDev[5] * dz,
                    rCamFromDev[6] * dx + rCamFromDev[7] * dy + rCamFromDev[8] * dz
                )
                return ImuFrameSample(
                    hasGyro = hasGyro,
                    hasAttitude = false,
                    angularSpeedRadS = emaAngularSpeed,
                    downCam = downCam,
                    rCamFromImu = null,
                    forwardImu = null
                )
            }

            val rotRad = Math.toRadians(rotationDegrees.toDouble())
            return ImuFrameSample(
                hasGyro = hasGyro,
                hasAttitude = false,
                angularSpeedRadS = emaAngularSpeed,
                downCam = floatArrayOf(sin(rotRad).toFloat(), cos(rotRad).toFloat(), 0f),
                rCamFromImu = null,
                forwardImu = null
            )
        }
    }

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_GAME_ROTATION_VECTOR,
            Sensor.TYPE_ROTATION_VECTOR -> {
                if (event.values.size < 3) return
                val rv = if (event.values.size > 4) event.values.copyOf(4) else event.values
                SensorManager.getRotationMatrixFromVector(rotScratch, rv)
                val bootNow = SystemClock.elapsedRealtimeNanos()
                val monoNow = System.nanoTime()
                val bootMinusMono = bootNow - monoNow
                val evTs = event.timestamp
                // Preserve exact hardware inter-sample timing in both clock domains without Looper jitter
                val eventIsBoot = abs(evTs - bootNow) <= abs(evTs - monoNow)
                val hwBootTs = if (eventIsBoot) evTs else evTs + bootMinusMono
                val hwMonoTs = if (eventIsBoot) evTs - bootMinusMono else evTs
                synchronized(lock) {
                    if (!started) return
                    System.arraycopy(rotScratch, 0, rWorldFromDev, 0, 9)
                    val slot = ringHead
                    ringBootTs[slot] = hwBootTs
                    ringMonoTs[slot] = hwMonoTs
                    System.arraycopy(rotScratch, 0, ringMats[slot], 0, 9)
                    ringHead = (slot + 1) and (IMU_RING_CAP - 1)
                    if (ringCount < IMU_RING_CAP) ringCount += 1
                    hasAttitude = true
                }
            }
            Sensor.TYPE_GRAVITY -> {
                if (event.values.size < 3) return
                val gx = event.values[0]
                val gy = event.values[1]
                val gz = event.values[2]
                val n = sqrt(gx * gx + gy * gy + gz * gz)
                if (n > 1e-3f) {
                    synchronized(lock) {
                        gravityDev[0] = gx / n
                        gravityDev[1] = gy / n
                        gravityDev[2] = gz / n
                        hasGravity = true
                    }
                }
            }
            Sensor.TYPE_GYROSCOPE -> {
                if (event.values.size < 3) return
                val wx = event.values[0]
                val wy = event.values[1]
                val wz = event.values[2]
                val omega = sqrt(wx * wx + wy * wy + wz * wz)
                if (omega.isFinite()) {
                    synchronized(lock) {
                        emaAngularSpeed = if (hasGyro) {
                            0.6f * emaAngularSpeed + 0.4f * omega
                        } else {
                            omega
                        }
                        hasGyro = true
                    }
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    private fun interpolateWorldFromDevLocked(frameTsNs: Long): FloatArray {
        if (frameTsNs <= 0L || ringCount < 2) return rWorldFromDev
        val newestIdx = (ringHead - 1 + IMU_RING_CAP) and (IMU_RING_CAP - 1)
        val tsArr = when (cameraTimestampIsRealtime) {
            true -> ringBootTs
            false -> ringMonoTs
            null -> {
                val dBoot = abs(frameTsNs - ringBootTs[newestIdx])
                val dMono = abs(frameTsNs - ringMonoTs[newestIdx])
                if (dBoot <= dMono) ringBootTs else ringMonoTs
            }
        }
        if (abs(frameTsNs - tsArr[newestIdx]) > 500_000_000L) return rWorldFromDev

        val oldestIdx = (ringHead - ringCount + IMU_RING_CAP) and (IMU_RING_CAP - 1)
        if (frameTsNs >= tsArr[newestIdx]) return ringMats[newestIdx]
        if (frameTsNs <= tsArr[oldestIdx]) return ringMats[oldestIdx]

        // Walk backward from newest sample (typically 1-4 samples back = ~15-45ms camera latency)
        var hiSlot = newestIdx
        repeat(ringCount - 1) {
            val loSlot = (hiSlot - 1 + IMU_RING_CAP) and (IMU_RING_CAP - 1)
            val tLo = tsArr[loSlot]
            val tHi = tsArr[hiSlot]
            if (frameTsNs >= tLo && tHi > tLo) {
                if (tHi - tLo > 250_000_000L) return ringMats[hiSlot]
                val alpha = ((frameTsNs - tLo).toDouble() / (tHi - tLo).toDouble()).toFloat().coerceIn(0f, 1f)
                val m0 = ringMats[loSlot]
                val m1 = ringMats[hiSlot]
                val omt = 1f - alpha
                for (k in 0..8) {
                    interpScratch[k] = omt * m0[k] + alpha * m1[k]
                }
                return if (orthonormalizeSo3InPlace(interpScratch)) interpScratch else ringMats[hiSlot]
            }
            hiSlot = loSlot
        }
        return rWorldFromDev
    }

    companion object {
        private const val IMU_RING_CAP = 64

        private fun orthonormalizeSo3InPlace(m: FloatArray): Boolean {
            // Orthonormalize columns 0 & 1 via Gram-Schmidt and set column 2 = col0 x col1 (exact det = +1)
            var c0x = m[0]; var c0y = m[3]; var c0z = m[6]
            val n0 = sqrt(c0x * c0x + c0y * c0y + c0z * c0z)
            if (n0 < 1e-5f) return false
            c0x /= n0; c0y /= n0; c0z /= n0

            var c1x = m[1]; var c1y = m[4]; var c1z = m[7]
            val dot01 = c0x * c1x + c0y * c1y + c0z * c1z
            c1x -= dot01 * c0x; c1y -= dot01 * c0y; c1z -= dot01 * c0z
            val n1 = sqrt(c1x * c1x + c1y * c1y + c1z * c1z)
            if (n1 < 1e-5f) return false
            c1x /= n1; c1y /= n1; c1z /= n1

            val c2x = c0y * c1z - c0z * c1y
            val c2y = c0z * c1x - c0x * c1z
            val c2z = c0x * c1y - c0y * c1x

            m[0] = c0x; m[1] = c1x; m[2] = c2x
            m[3] = c0y; m[4] = c1y; m[5] = c2y
            m[6] = c0z; m[7] = c1z; m[8] = c2z
            return true
        }
        private fun buildCamFromDev(deg: Int): FloatArray {
            val norm = ((deg % 360) + 360) % 360
            val (c, s) = when (norm) {
                0 -> 1f to 0f
                90 -> 0f to 1f
                180 -> -1f to 0f
                270 -> 0f to -1f
                else -> {
                    val rad = Math.toRadians(norm.toDouble())
                    cos(rad).toFloat() to sin(rad).toFloat()
                }
            }
            return floatArrayOf(
                c, -s, 0f,
                -s, -c, 0f,
                0f, 0f, -1f
            )
        }

        private fun normalizeVec3(x: Float, y: Float, z: Float): FloatArray {
            val n = sqrt(x * x + y * y + z * z)
            return if (n > 1e-5f) {
                floatArrayOf(x / n, y / n, z / n)
            } else {
                floatArrayOf(0f, 1f, 0f)
            }
        }
    }
}
