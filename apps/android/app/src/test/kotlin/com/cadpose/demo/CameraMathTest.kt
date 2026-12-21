package com.cadpose.demo

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CameraMathTest {
    private val active = SensorRect(0, 0, 4000, 3000)
    private val intrinsic = floatArrayOf(3000f, 3100f, 2000f, 1500f, 0f)

    @Test
    fun sensorRectReportsSizeAndEmptiness() {
        assertEquals(4000, active.width)
        assertEquals(3000, active.height)
        assertFalse(active.isEmpty)
        assertTrue(SensorRect(5, 5, 5, 10).isEmpty)
        assertTrue(SensorRect(5, 5, 10, 5).isEmpty)
    }

    @Test
    fun validCalibrationIsAccepted() {
        val calibration = CameraCalibration.fromCharacteristics(intrinsic, floatArrayOf(0.1f, -0.05f), active)
        assertNotNull(calibration)
        assertEquals(3000f, calibration!!.fx, 0f)
        assertEquals(0.1f, calibration.k1, 0f)
        assertEquals(-0.05f, calibration.k2, 0f)
    }

    @Test
    fun missingDistortionMeansNoDistortion() {
        val calibration = CameraCalibration.fromCharacteristics(intrinsic, null, active)
        assertEquals(0f, calibration!!.k1, 0f)
        assertEquals(0f, calibration.k2, 0f)
    }

    @Test
    fun missingOrShortInputsAreRejected() {
        assertNull(CameraCalibration.fromCharacteristics(null, null, active))
        assertNull(CameraCalibration.fromCharacteristics(intrinsic, null, null))
        assertNull(CameraCalibration.fromCharacteristics(floatArrayOf(1f, 2f, 3f, 4f), null, active))
        assertNull(CameraCalibration.fromCharacteristics(intrinsic, null, SensorRect(0, 0, 0, 0)))
    }

    @Test
    fun invalidIntrinsicsAreRejected() {
        assertNull(CameraCalibration.fromCharacteristics(floatArrayOf(0f, 3100f, 2000f, 1500f, 0f), null, active))
        assertNull(CameraCalibration.fromCharacteristics(floatArrayOf(3000f, -1f, 2000f, 1500f, 0f), null, active))
        assertNull(CameraCalibration.fromCharacteristics(floatArrayOf(3000f, 3100f, Float.NaN, 1500f, 0f), null, active))
        assertNull(CameraCalibration.fromCharacteristics(floatArrayOf(3000f, 3100f, 2000f, 1500f, 0.01f), null, active))
    }

    @Test
    fun unsupportedDistortionIsRejected() {
        assertNull(CameraCalibration.fromCharacteristics(intrinsic, floatArrayOf(0.1f), active))
        assertNull(CameraCalibration.fromCharacteristics(intrinsic, floatArrayOf(0.1f, Float.NaN), active))
        assertNull(CameraCalibration.fromCharacteristics(intrinsic, floatArrayOf(0.1f, 0f, 0.01f), active))
        assertNotNull(CameraCalibration.fromCharacteristics(intrinsic, floatArrayOf(0.1f, 0f, 0f, 0f, 0f), active))
    }

    @Test
    fun forImageScalesAndShiftsByTheActiveArray() {
        val offset = SensorRect(100, 50, 4100, 3050)
        val calibration = CameraCalibration.fromCharacteristics(intrinsic, null, offset)!!
        val scaled = calibration.forImage(2000, 1500)
        assertEquals(1500f, scaled.fx, 1e-3f)
        assertEquals(1550f, scaled.fy, 1e-3f)
        assertEquals(950f, scaled.cx, 1e-3f)
        assertEquals(725f, scaled.cy, 1e-3f)
    }

    @Test
    fun sensorAxesFlipYAndZForUnrotatedSensors() {
        assertArrayEquals(floatArrayOf(1f, -2f, -3f), toCameraSensorAxes(floatArrayOf(1f, 2f, 3f), 0), 1e-6f)
    }

    @Test
    fun sensorAxesUndoTheMountingRotation() {
        // Device +Y (up) becomes camera -Y; a 90 degree mount rotates that into the X axis.
        val rotated = toCameraSensorAxes(floatArrayOf(0f, 1f, 0f), 90)
        assertArrayEquals(floatArrayOf(-1f, 0f, 0f), rotated, 1e-6f)
        val half = toCameraSensorAxes(floatArrayOf(1f, 0f, 0f), 180)
        assertArrayEquals(floatArrayOf(-1f, 0f, 0f), half, 1e-6f)
    }
}
