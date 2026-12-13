package com.cadpose.demo

object NativeTracker {
    init {
        System.loadLibrary("cad_pose_android")
    }

    /**
     * JNI result layout:
     * 0 state (1 tracked, -1 not tracked), 1 frame width, 2 frame height,
     * 3 marker detected (0/1), 4 point count, 5 plane count, 6 light,
     * 16 x/y projected cube values at indices 7..22, 23 pose RMSE in px,
     * 24 marker area in px^2, 25 candidate count, 26 ambiguity flag,
     * 27 marker age in seconds, 28 calibrated-intrinsics flag, and 29 tracking
     * failure reason (0 none, 1 bad state, 2 light, 3 features, 4 ambiguity, 5 timeout).
     * Index 30 contains candidate-cube count, followed by up to eight 16-float cubes.
     * Quality values are NaN when unavailable.
     */
    @JvmStatic
    external fun nativeCreate(markerSize: Float): Long

    @JvmStatic
    external fun nativeReset(handle: Long)

    @JvmStatic
    external fun nativePushImu(
        handle: Long,
        timestampNs: Long,
        gx: Float,
        gy: Float,
        gz: Float,
        ax: Float,
        ay: Float,
        az: Float,
    )

    @JvmStatic
    external fun nativeProcessFrame(
        handle: Long,
        y: ByteArray,
        width: Int,
        height: Int,
        timestampNs: Long,
        fx: Float,
        fy: Float,
        cx: Float,
        cy: Float,
        k1: Float,
        k2: Float,
    ): FloatArray

    @JvmStatic
    external fun nativeDestroy(handle: Long)
}
