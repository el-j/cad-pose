package com.cadpose.demo

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.util.Size
import android.widget.FrameLayout
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import java.nio.ByteBuffer
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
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
        root.addView(previewView, FrameLayout.LayoutParams(-1, -1))
        root.addView(overlayView, FrameLayout.LayoutParams(-1, -1))
        setContentView(root)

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
            provider.bindToLifecycle(
                this,
                CameraSelector.DEFAULT_BACK_CAMERA,
                preview,
                analysis,
            )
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

        val fx = width / 2f /
            kotlin.math.tan(Math.toRadians(HORIZONTAL_FOV_DEGREES / 2.0)).toFloat()
        val result = synchronized(trackerLock) {
            NativeTracker.nativeProcessFrame(
                nativeHandle,
                gray,
                width,
                height,
                timestampNs,
                fx,
                fx,
                width / 2f,
                height / 2f,
            )
        }
        overlayView.update(result, rotationDegrees)
    }

    override fun onStop() {
        super.onStop()
        synchronized(trackerLock) {
            NativeTracker.nativeReset(nativeHandle)
        }
        overlayView.clear()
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
}
