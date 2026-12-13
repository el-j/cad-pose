@file:Suppress("DEPRECATION")

package com.cadpose.demo

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Bundle
import android.util.Size
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.Button
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraControl
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class MainActivity : AppCompatActivity(), SensorEventListener {
    companion object {
        private const val MARKER_SIZE_METERS = 0.08f
        private const val HORIZONTAL_FOV_DEGREES = 60f
        private val ANALYSIS_SIZE = Size(640, 480)
    }

    private lateinit var previewView: PreviewView
    private lateinit var overlayView: CubeOverlayView
    private val cameraExecutor = Executors.newSingleThreadExecutor()
    private val trackerLock = Any()
    private var nativeHandle = 0L
    private var cameraCalibration: CameraCalibration? = null
    private var cameraControl: CameraControl? = null
    private lateinit var sensorManager: SensorManager
    private var lastAccel = floatArrayOf(0f, -9.81f, 0f)
    private var cameraSensorOrientationDegrees = 0

    private val cameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera() else finish()
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = FrameLayout(this)
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        }
        overlayView = CubeOverlayView(this)
        overlayView.setFocusHandler { x, y ->
            val factory = previewView.meteringPointFactory
            val point = factory.createPoint(x, y)
            val action = FocusMeteringAction.Builder(
                point,
                FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE,
            )
                .setAutoCancelDuration(3, TimeUnit.SECONDS)
                .build()
            cameraControl?.startFocusAndMetering(action)
        }
        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))
        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.END
        }
        val scenarioButton = Button(this).apply { text = "Test: Single marker" }
        val guideButton = Button(this).apply { text = "Guide" }
        val resetButton = Button(this).apply { text = "Reset" }
        controls.addView(guideButton)
        controls.addView(resetButton)
        controls.addView(scenarioButton)
        root.addView(
            controls,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                android.view.Gravity.TOP or android.view.Gravity.END,
            ),
        )
        ViewCompat.setOnApplyWindowInsetsListener(controls) { _, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            controls.setPadding(8, bars.top + 8, 8, 0)
            insets
        }
        scenarioButton.setOnClickListener {
            PopupMenu(this, scenarioButton).apply {
                DemoScenario.entries.forEachIndexed { index, scenario ->
                    menu.add(0, index, index, scenario.label)
                }
                setOnMenuItemClickListener { item ->
                    val scenario = DemoScenario.entries[item.itemId]
                    scenarioButton.text = "Test: ${scenario.label}"
                    overlayView.setScenario(scenario)
                    true
                }
                show()
            }
        }
        guideButton.setOnClickListener { overlayView.toggleGuide() }
        resetButton.setOnClickListener {
            synchronized(trackerLock) {
                NativeTracker.nativeReset(nativeHandle)
            }
            overlayView.clear()
            overlayView.showGuide()
        }
        setContentView(root)
        sensorManager = getSystemService(SENSOR_SERVICE) as SensorManager

        nativeHandle = synchronized(trackerLock) {
            NativeTracker.nativeCreate(MARKER_SIZE_METERS)
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            startCamera()
        } else {
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            val provider = providerFuture.get()
            val preview = Preview.Builder().build().also {
                it.surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(
                    ResolutionSelector.Builder()
                        .setResolutionStrategy(
                            ResolutionStrategy(
                                ANALYSIS_SIZE,
                                ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                            ),
                        )
                        .build(),
                )
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                .build()
                .also { useCase ->
                    useCase.setAnalyzer(cameraExecutor) { imageProxy ->
                        try {
                            processFrame(
                                yBuffer = imageProxy.planes[0].buffer,
                                width = imageProxy.width,
                                height = imageProxy.height,
                                rowStride = imageProxy.planes[0].rowStride,
                                pixelStride = imageProxy.planes[0].pixelStride,
                                timestampNs = imageProxy.imageInfo.timestamp,
                                rotationDegrees = imageProxy.imageInfo.rotationDegrees,
                            )
                        } finally {
                            imageProxy.close()
                        }
                    }
                }
            provider.unbindAll()
            val camera = provider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis,
            )
            cameraControl = camera.cameraControl
            val camera2Info = Camera2CameraInfo.from(camera.cameraInfo)
            cameraCalibration = CameraCalibration.fromCharacteristics(
                camera2Info.getCameraCharacteristic(
                    CameraCharacteristics.LENS_INTRINSIC_CALIBRATION,
                ),
                camera2Info.getCameraCharacteristic(CameraCharacteristics.LENS_DISTORTION),
                camera2Info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE),
            )
            cameraSensorOrientationDegrees =
                camera2Info.getCameraCharacteristic(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        }, ContextCompat.getMainExecutor(this))
    }

    private fun processFrame(
        yBuffer: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        pixelStride: Int,
        timestampNs: Long,
        rotationDegrees: Int,
    ) {
        val gray = ByteArray(width * height)
        val source = yBuffer.duplicate()
        for (row in 0 until height) {
            if (pixelStride == 1) {
                source.position(row * rowStride)
                source.get(gray, row * width, width)
            } else {
                for (column in 0 until width) {
                    gray[row * width + column] = source.get(row * rowStride + column * pixelStride)
                }
            }
        }

        val calibrated = cameraCalibration?.forImage(width, height)
        val fallbackFx = width / 2f /
            kotlin.math.tan(Math.toRadians(HORIZONTAL_FOV_DEGREES / 2.0)).toFloat()
        val fx = calibrated?.fx ?: fallbackFx
        val fy = calibrated?.fy ?: fallbackFx
        val cx = calibrated?.cx ?: width / 2f
        val cy = calibrated?.cy ?: height / 2f
        val result = synchronized(trackerLock) {
            NativeTracker.nativeProcessFrame(
                nativeHandle,
                gray,
                width,
                height,
                timestampNs,
                fx,
                fy,
                cx,
                cy,
                calibrated?.k1 ?: 0f,
                calibrated?.k2 ?: 0f,
            )
        }
        result[28] = if (calibrated == null) 0f else 1f
        overlayView.update(result, rotationDegrees)
    }

    override fun onStop() {
        super.onStop()
        sensorManager.unregisterListener(this)
        synchronized(trackerLock) {
            NativeTracker.nativeReset(nativeHandle)
        }
        overlayView.clear()
    }

    override fun onResume() {
        super.onResume()
        sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
        sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
        }
    }

    override fun onDestroy() {
        synchronized(trackerLock) {
            if (nativeHandle != 0L) {
                NativeTracker.nativeDestroy(nativeHandle)
                nativeHandle = 0L
            }
        }

        cameraExecutor.shutdown()
        super.onDestroy()
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    override fun onSensorChanged(event: SensorEvent) {
        when (event.sensor.type) {
            Sensor.TYPE_ACCELEROMETER -> {
                // Device sensors: +Y points up and +Z toward the user. Camera optical axes:
                // +X right, +Y down, +Z into the scene.
                lastAccel = toCameraSensorAxes(event.values)
            }
            Sensor.TYPE_GYROSCOPE -> {
                val gyro = toCameraSensorAxes(event.values)
                synchronized(trackerLock) {
                    NativeTracker.nativePushImu(
                        nativeHandle,
                        event.timestamp,
                        gyro[0],
                        gyro[1],
                        gyro[2],
                        lastAccel[0],
                        lastAccel[1],
                        lastAccel[2],
                    )
                }
            }

        }
    }

    private fun toCameraSensorAxes(values: FloatArray): FloatArray {
        val x = values[0]
        val y = -values[1]
        val z = -values[2]
        val angle = Math.toRadians(-cameraSensorOrientationDegrees.toDouble())
        val cos = kotlin.math.cos(angle).toFloat()
        val sin = kotlin.math.sin(angle).toFloat()
        return floatArrayOf(cos * x - sin * y, sin * x + cos * y, z)
    }
}

private data class CameraCalibration(
    val fx: Float,
    val fy: Float,
    val cx: Float,
    val cy: Float,
    val k1: Float,
    val k2: Float,
    val activeArray: Rect,
) {
    fun forImage(width: Int, height: Int): CameraCalibration {
        val sx = width / activeArray.width().toFloat()
        val sy = height / activeArray.height().toFloat()
        return copy(
            fx = fx * sx,
            fy = fy * sy,
            cx = (cx - activeArray.left) * sx,
            cy = (cy - activeArray.top) * sy,
        )
    }

    companion object {
        fun fromCharacteristics(
            intrinsic: FloatArray?,
            distortion: FloatArray?,
            activeArray: Rect?,
        ): CameraCalibration? {
            if (intrinsic == null || intrinsic.size < 5 || activeArray == null || activeArray.isEmpty) {
                return null
            }
            val invalidDistortion = distortion != null
                && (distortion.size < 2
                    || distortion.any { !it.isFinite() }
                    || distortion.drop(2).any { kotlin.math.abs(it) > 1e-6f })
            if (intrinsic.take(5).any { !it.isFinite() }
                || intrinsic[0] <= 0f
                || intrinsic[1] <= 0f
                || kotlin.math.abs(intrinsic[4]) > 1e-4f
                || invalidDistortion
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
