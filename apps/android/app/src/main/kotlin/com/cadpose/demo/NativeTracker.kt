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
     * and 24 marker area in px^2. Quality values are NaN when unavailable.
     */
    @JvmStatic
    external fun nativeCreate(markerSize: Float): Long

    @JvmStatic
    external fun nativeReset(handle: Long)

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
    ): FloatArray

    @JvmStatic
    external fun nativeDestroy(handle: Long)
}
