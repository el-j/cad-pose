package com.cadpose.demo

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.view.MotionEvent
import android.view.View
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import kotlin.math.max
import kotlin.math.roundToInt

enum class DemoScenario(val label: String) {
    SINGLE_MARKER("Single marker"),
    MOVING_MARKER("Moving marker"),
    MULTIPLE_MARKERS("Multiple markers"),
    DIFFERENT_SHAPES("Different shapes"),
    CONTINUITY("Target continuity"),
    MARKER_LOSS("Marker loss timeout"),
}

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
    private var quadCandidateCount = 0
    private var markerAmbiguous = false
    private var markerAgeSeconds = Float.NaN
    private var calibratedIntrinsics = false
    private var failureReason = 0
    private var rotationDegrees = 0
    private var showHelp = true
    private var scenario = DemoScenario.SINGLE_MARKER
    private var topInset = 0
    private var bottomInset = 0
    private val cube = FloatArray(16)
    private var candidateCubes = emptyArray<FloatArray>()
    private var focusHandler: ((Float, Float) -> Unit)? = null
    private val edgePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 188)
        strokeWidth = 5f
        style = Paint.Style.STROKE
    }
    private val candidatePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.YELLOW
        strokeWidth = 4f
        style = Paint.Style.STROKE
    }
    private val markerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 40f
        style = Paint.Style.FILL
    }
    private val helpBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 10, 18, 24)
        style = Paint.Style.FILL
    }
    private val helpTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 188)
        textSize = 38f
        style = Paint.Style.FILL
    }
    private val helpPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 30f
        style = Paint.Style.FILL
    }

    init {
        ViewCompat.setOnApplyWindowInsetsListener(this) { _, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            topInset = systemBars.top
            bottomInset = systemBars.bottom
            invalidate()
            insets
        }
    }

    fun update(result: FloatArray, rotationDegrees: Int) {
        if (result.size < 31) return
        state = result[0].roundToInt()
        frameWidth = max(1, result[1].roundToInt())
        frameHeight = max(1, result[2].roundToInt())
        markerDetected = result[3] > 0.5f
        pointCount = result[4].roundToInt()
        planeCount = result[5].roundToInt()
        light = result[6]
        poseRmsePx = result[23]
        markerAreaPx = result[24]
        quadCandidateCount = result[25].roundToInt()
        markerAmbiguous = result[26] > 0.5f
        markerAgeSeconds = result[27]
        calibratedIntrinsics = result[28] > 0.5f
        failureReason = result[29].roundToInt()
        val candidateCount = result[30].roundToInt().coerceIn(0, 8)
        candidateCubes = Array(candidateCount) { index ->
            FloatArray(16).also { candidate ->
                result.copyInto(candidate, 0, 31 + index * 16, 31 + (index + 1) * 16)
            }
        }
        this.rotationDegrees = rotationDegrees.mod(360)
        result.copyInto(cube, 0, 7, 23)
        postInvalidateOnAnimation()
    }

    fun clear() {
        state = -1
        markerDetected = false
        poseRmsePx = Float.NaN
        markerAreaPx = Float.NaN
        quadCandidateCount = 0
        markerAmbiguous = false
        markerAgeSeconds = Float.NaN
        calibratedIntrinsics = false
        failureReason = 0
        candidateCubes = emptyArray()
        postInvalidateOnAnimation()
    }

    fun setScenario(scenario: DemoScenario) {
        this.scenario = scenario
        showHelp = true
        invalidate()
    }

    fun toggleGuide() {
        showHelp = !showHelp
        invalidate()
    }

    fun showGuide() {
        showHelp = true
        invalidate()
    }

    fun setFocusHandler(handler: (Float, Float) -> Unit) {
        focusHandler = handler
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        if (candidateCubes.isNotEmpty()) {
            candidateCubes.forEachIndexed { index, candidate ->
                drawCube(canvas, candidate, if (markerDetected && index == 0) edgePaint else candidatePaint)
            }
        } else if (state == 1) {
            drawCube(canvas, cube, edgePaint)
        }
        if (showHelp) drawHelp(canvas)
        drawStatus(canvas)
    }

    private fun drawCube(canvas: Canvas, vertices: FloatArray, paint: Paint) {
        val rotatedWidth = if (rotationDegrees == 90 || rotationDegrees == 270) frameHeight else frameWidth
        val rotatedHeight = if (rotationDegrees == 90 || rotationDegrees == 270) frameWidth else frameHeight
        val scale = max(width.toFloat() / rotatedWidth, height.toFloat() / rotatedHeight)
        val offsetX = (width - rotatedWidth * scale) * 0.5f
        val offsetY = (height - rotatedHeight * scale) * 0.5f
        fun point(index: Int): Pair<Float, Float> {
            val rawX = vertices[index * 2]
            val rawY = vertices[index * 2 + 1]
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
            canvas.drawLine(start.first, start.second, end.first, end.second, paint)
        }
    }

    private fun drawStatus(canvas: Canvas) {
        markerPaint.color = if (markerDetected) Color.GREEN else Color.WHITE
        val tracked = when {
            markerAmbiguous -> "AMBIGUOUS MARKERS"
            failureReason == 5 -> "MARKER TIMEOUT"
            failureReason == 2 -> "INSUFFICIENT LIGHT"
            failureReason == 3 -> "INSUFFICIENT FEATURES"
            state != 1 -> "SEARCHING"
            markerDetected -> "TRACKING MARKER"
            else -> "TRACKING VISUAL FALLBACK"
        }
        val fit = if (poseRmsePx.isFinite()) "  fit=${"%.2f".format(poseRmsePx)}px" else ""
        val area = if (markerAreaPx.isFinite()) "  area=${markerAreaPx.roundToInt()}px²" else ""
        val candidates = if (quadCandidateCount > 1) "  candidates=$quadCandidateCount" else ""
        val age = if (markerAgeSeconds.isFinite()) "  age=${"%.2f".format(markerAgeSeconds)}s" else ""
        val camera = if (calibratedIntrinsics) "calibrated" else "estimated"
        canvas.drawText(
            "$tracked  marker=$markerDetected$fit$area$candidates$age  camera=$camera  points=$pointCount  planes=$planeCount  light=${"%.2f".format(light)}",
            28f,
            height - bottomInset - 34f,
            markerPaint,
        )
    }

    private fun drawHelp(canvas: Canvas) {
        val left = 24f
        val top = topInset + 56f * resources.displayMetrics.density
        val right = width - 24f
        val lineHeight = 43f
        val titleY = top + 42f
        val lines = scenarioGuide()
        val bottom = top + 64f + lines.size * lineHeight
        canvas.drawRoundRect(RectF(left, top, right, bottom), 18f, 18f, helpBackgroundPaint)
        canvas.drawText("cad-pose test: ${scenario.label}", left + 18f, titleY, helpTitlePaint)
        lines.forEachIndexed { index, line ->
            canvas.drawText(
                line,
                left + 18f,
                titleY + 45f + index * lineHeight,
                helpPaint,
            )
        }
    }

    private fun scenarioGuide(): List<String> = when (scenario) {
        DemoScenario.SINGLE_MARKER -> listOf(
            "1. Print marker-80mm.svg at exactly 100% actual size.",
            "2. Show the full square and white border in good light.",
            "3. Wait for TRACKING MARKER and a pose-locked cube.",
            "Move left, right, closer, farther, and rotate the camera.",
            "The cube is attached to the marker; this is not room placement.",
            "Tap the camera preview to focus/meter at that point.",
            "Use Reset before changing devices, print scale, or test scene.",
        )
        DemoScenario.MOVING_MARKER -> listOf(
            "1. Open apps/test-scenes/moving-marker.html.",
            "2. Keep the complete dark square visible while it moves.",
            "3. The cube should follow translation and rotation continuously.",
            "A brief fallback may appear after fast motion or occlusion.",
            "After 2 s without marker validation, tracking must time out.",
        )
        DemoScenario.MULTIPLE_MARKERS -> listOf(
            "1. Open apps/test-scenes/two-markers.svg.",
            "2. Show both equal black squares at the same time.",
            "3. Expect AMBIGUOUS MARKERS; no arbitrary cube is allowed.",
            "Cover one square: tracking may lock to the remaining marker.",
            "Identical unencoded squares have no stable identity.",
        )
        DemoScenario.DIFFERENT_SHAPES -> listOf(
            "1. Open apps/test-scenes/different-markers.svg.",
            "2. The anonymous demo may draw candidate cubes on every quad.",
            "3. Shapes are not IDs: dimensions still use the 80 mm default.",
            "External decoders must provide stable IDs and 3D corner layouts.",
            "Use solve_identified_markers for distinct shape-specific poses.",
        )
        DemoScenario.CONTINUITY -> listOf(
            "1. Open apps/test-scenes/continuity-markers.html.",
            "2. Let the cube lock before the second marker is revealed.",
            "3. Keep both moving markers visible for a full cycle.",
            "The cube must remain on the originally selected target.",
            "Press Reset to choose a new initial target.",
        )
        DemoScenario.MARKER_LOSS -> listOf(
            "1. Lock on one marker and verify TRACKING MARKER.",
            "2. Point at a featureless wall or cover the camera.",
            "3. The app should briefly show VISUAL FALLBACK.",
            "After 2 s without validation, expect MARKER TIMEOUT.",
            "Returning to the marker may relock; no native crash is allowed.",
        )
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (event.action == MotionEvent.ACTION_UP) {
            focusHandler?.invoke(event.x, event.y)
            performClick()
            invalidate()
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }
}
