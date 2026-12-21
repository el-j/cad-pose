package com.cadpose.demo

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/** Pixel rectangle of the sensor's active array (`left`/`top` inclusive, `right`/`bottom` exclusive). */
data class SensorRect(val left: Int, val top: Int, val right: Int, val bottom: Int) {
    val width: Int get() = right - left
    val height: Int get() = bottom - top
    val isEmpty: Boolean get() = width <= 0 || height <= 0
}

/**
 * Camera2 intrinsics and radial distortion in active-array pixels.
 *
 * Kept free of Android types so it can be unit-tested on the JVM.
 */
data class CameraCalibration(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val k1: Float,
    val k2: Float,
    val activeArray: SensorRect,
) {
    /** Rescales the calibration from active-array pixels to an analysis image of [width] x [height]. */
    fun forImage(width: Int, height: Int): CameraCalibration {
        val sx = width / activeArray.width.toFloat()
        val sy = height / activeArray.height.toFloat()
        return copy(
            fx = fx * sx,
            fy = fy * sy,
            cx = (cx - activeArray.left) * sx,
            cy = (cy - activeArray.top) * sy,
        )
    }

    companion object {
        /**
         * Builds a calibration from `LENS_INTRINSIC_CALIBRATION` (`fx, fy, cx, cy, skew`),
         * `LENS_DISTORTION` (`k1, k2, ...`) and the active array, or returns `null` when the values
         * are missing, not finite, skewed, or use distortion terms the tracker cannot model.
         */
        fun fromCharacteristics(
            intrinsic: FloatArray?,
            distortion: FloatArray?,
            activeArray: SensorRect?,
        ): CameraCalibration? {
            if (intrinsic == null || intrinsic.size < 5 || activeArray == null || activeArray.isEmpty) {
                return null
            }
            val invalidDistortion = distortion != null &&
                (
                    distortion.size < 2 ||
                        distortion.any { !it.isFinite() } ||
                        distortion.drop(2).any { abs(it) > 1e-6f }
                    )
            if (intrinsic.take(5).any { !it.isFinite() } ||
                intrinsic[0] <= 0f ||
                intrinsic[1] <= 0f ||
                abs(intrinsic[4]) > 1e-4f ||
                invalidDistortion
            ) {
                return null
            }
            return CameraCalibration(
                fx = intrinsic[0],
                fy = intrinsic[1],
                cx = intrinsic[2],
                cy = intrinsic[3],
                k1 = distortion?.get(0) ?: 0f,
                k2 = distortion?.get(1) ?: 0f,
                activeArray = activeArray,
            )
        }
    }
}

/**
 * Converts device sensor axes (+Y up, +Z toward the user) to camera sensor axes (+X right, +Y down,
 * +Z into the scene), then undoes the camera sensor's mounting rotation.
 */
fun toCameraSensorAxes(values: FloatArray, sensorOrientationDegrees: Int): FloatArray {
    val x = values[0]
    val y = -values[1]
    val z = -values[2]
    val angle = Math.toRadians(-sensorOrientationDegrees.toDouble())
    val c = cos(angle).toFloat()
    val s = sin(angle).toFloat()
    return floatArrayOf(c * x - s * y, s * x + c * y, z)
}
