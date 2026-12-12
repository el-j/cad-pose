package com.cadpose.demo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class CubeOverlayView(context: Context) : View(context) {
    private var frameWidth = 1
    private var frameHeight = 1
    private var state = -1
    private var markerDetected = false
    private var light = 0f
    private var pointCount = 0
    private var planeCount = 0
    private var poseRmsePx = Float.NaN
    private var markerAreaPx = Float.NaN
    private var rotationDegrees = 0
    private val cube = FloatArray(16)
    private val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 188)
        strokeWidth = 5f
        style = Paint.Style.STROKE
    }
    private val markerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 40f
        style = Paint.Style.FILL
    }

    fun update(result: FloatArray, rotationDegrees: Int) {
        if (result.size < 25) return
        state = result[0].roundToInt()
        frameWidth = max(1, result[1].roundToInt())
        frameHeight = max(1, result[2].roundToInt())
        markerDetected = result[3] > 0.5f
        pointCount = result[4].roundToInt()
        planeCount = result[5].roundToInt()
        light = result[6]
        poseRmsePx = result[23]
        markerAreaPx = result[24]
        this.rotationDegrees = rotationDegrees.mod(360)
        result.copyInto(cube, 0, 7, 23)
        postInvalidateOnAnimation()
    }

    fun clear() {
        state = -1
        markerDetected = false
        poseRmsePx = Float.NaN
        markerAreaPx = Float.NaN
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        drawStatus(canvas)
        if (state != 1) return

        val rotatedWidth = if (rotationDegrees == 90 || rotationDegrees == 270) frameHeight else frameWidth
        val rotatedHeight = if (rotationDegrees == 90 || rotationDegrees == 270) frameWidth else frameHeight
        val scale = max(width.toFloat() / rotatedWidth, height.toFloat() / rotatedHeight)
        val offsetX = (width - rotatedWidth * scale) * 0.5f
        val offsetY = (height - rotatedHeight * scale) * 0.5f
        fun point(index: Int): Pair<Float, Float> {
            val rawX = cube[index * 2]
            val rawY = cube[index * 2 + 1]
            val rotated = when (rotationDegrees) {
                90 -> frameHeight - rawY to rawX
                180 -> frameWidth - rawX to frameHeight - rawY
                270 -> rawY to frameWidth - rawX
                else -> rawX to rawY
            }
            return offsetX + rotated.first * scale to offsetY + rotated.second * scale
        }

        val edges = intArrayOf(
            0, 1, 1, 2, 2, 3, 3, 0,
            4, 5, 5, 6, 6, 7, 7, 4,
            0, 4, 1, 5, 2, 6, 3, 7,
        )
        for (edge in edges.indices step 2) {
            val start = point(edges[edge])
            val end = point(edges[edge + 1])
            canvas.drawLine(start.first, start.second, end.first, end.second, edgePaint)
        }
    }

    private fun drawStatus(canvas: Canvas) {
        markerPaint.color = if (markerDetected) Color.GREEN else Color.WHITE
        val tracked = if (state == 1) "TRACKING" else "SEARCHING"
        val fit = if (poseRmsePx.isFinite()) "  fit=${"%.2f".format(poseRmsePx)}px" else ""
        val area = if (markerAreaPx.isFinite()) "  area=${markerAreaPx.roundToInt()}px²" else ""
        canvas.drawText(
            "$tracked  marker=$markerDetected$fit$area  points=$pointCount  planes=$planeCount  light=${"%.2f".format(light)}",
            28f,
            height - 34f,
            markerPaint,
        )
    }
}
