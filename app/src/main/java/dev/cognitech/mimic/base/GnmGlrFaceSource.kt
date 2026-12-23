package dev.cognitech.mimic.base

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.tracking.FaceObservation
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * GNM GLR backend behind [FacePerceptionSource] (v0.5 skeleton).
 *
 * Model assets are fetched at build time (fp32 official, SHA-pinned);
 * fp16/int8 assets are weight-only quantized variants produced by
 * harness/glr_quantize.py and selected by [GlrPrecision] for runtime
 * precision switching. GPU delegate only when the user enabled GPU
 * acceleration in settings; CPU otherwise. Landmarks are emitted in
 * input-pixel coordinates normalized to 0..1; blendshapes are empty
 * until expression fitting lands, so emotion apps must negotiate via
 * [capabilities].
 */
class GnmGlrFaceSource(
    private val context: Context,
    private val precision: GlrPrecision,
    private val useGpu: Boolean,
    private val onError: (String) -> Unit,
    /**
     * Optional per-frame timing hook for benchmark mode:
     * (preprocessMs, inferenceMs, totalMs). Null in normal use;
     * does not change backend behaviour.
     */
    private val onFrameTiming: ((Double, Double, Double) -> Unit)? = null,
) : FacePerceptionSource {

    /** Path actually in use, for benchmark labelling. Set in [start]. */
    var delegateLabel: String = if (useGpu) "gpu-requested" else "cpu-xnnpack"
        private set
    override val capabilities = FaceSourceCapabilities(
        sourceId = "gnm-glr-edge-xxs-${precision.name.lowercase()}",
        landmarkCount = 729,
        expressionParamSet = ExpressionParamSet.GNM_EXPRESSION_383,
        hasLandmarkUncertainty = true,
    )

    private var listener: ((FaceObservation) -> Unit)? = null
    private var sequence: Long = 0
    private var interpreter: Interpreter? = null
    private var gpuDelegate: GpuDelegate? = null

    override fun start(listener: (FaceObservation) -> Unit) {
        this.listener = listener
        if (interpreter != null) return
        try {
            val asset = "glr_${precision.name.lowercase()}.tflite"
            val model = loadAsset(asset) ?: loadAsset("glr_fp32.tflite")
                ?: error("GLR model asset missing")
            // E4: XNNPACK delegate on the CPU path (GPU toggle off is
            // the development default); measured on host in
            // results/experiment-matrix/ (pair 3). Phone fps unverified.
            val options = Interpreter.Options().setNumThreads(4).setUseXNNPACK(true)
            if (useGpu && CompatibilityList().isDelegateSupportedOnThisDevice) {
                gpuDelegate = GpuDelegate()
                options.addDelegate(gpuDelegate)
                delegateLabel = "gpu"
            } else if (useGpu) {
                // Requested but unsupported: fell back to CPU XNNPACK.
                delegateLabel = "cpu-xnnpack-gpu-unsupported"
            }
            interpreter = Interpreter(model, options)
        } catch (e: Exception) {
            onError("GLR init failed: ${e.message}")
        }
    }

    private fun loadAsset(name: String): ByteBuffer? = try {
        val fd = context.assets.openFd(name)
        FileInputStream(fd.fileDescriptor).channel.map(
            FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength,
        )
    } catch (e: Exception) {
        null
    }

    /** Submit one upright front-camera frame; runs synchronously. */
    fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long = 0) {
        val itp = interpreter ?: return
        val frameStartNs = SystemClock.elapsedRealtimeNanos()
        val scaled = Bitmap.createScaledBitmap(bitmap, INPUT, INPUT, true)
        val input = ByteBuffer.allocateDirect(INPUT * INPUT * 3)
            .order(ByteOrder.nativeOrder())
        val pixels = IntArray(INPUT * INPUT)
        scaled.getPixels(pixels, 0, INPUT, 0, 0, INPUT, INPUT)
        for (px in pixels) {
            input.put((px shr 16 and 0xFF).toByte())
            input.put((px shr 8 and 0xFF).toByte())
            input.put((px and 0xFF).toByte())
        }
        input.rewind()
        val preprocessDoneNs = SystemClock.elapsedRealtimeNanos()
        val landmarks = Array(1) { Array(729) { FloatArray(2) } }
        val variances = Array(1) { Array(729) { FloatArray(1) } }
        itp.runForMultipleInputsOutputs(
            arrayOf(input),
            mapOf(0 to landmarks, 1 to variances),
        )
        val inferenceDoneNs = SystemClock.elapsedRealtimeNanos()
        onFrameTiming?.invoke(
            (preprocessDoneNs - frameStartNs) / 1e6,
            (inferenceDoneNs - preprocessDoneNs) / 1e6,
            (inferenceDoneNs - frameStartNs) / 1e6,
        )
        val flat = FloatArray(729 * 3)
        val uncertainties = FloatArray(729)
        for (i in 0 until 729) {
            flat[i * 3] = landmarks[0][i][0] / INPUT
            flat[i * 3 + 1] = landmarks[0][i][1] / INPUT
            flat[i * 3 + 2] = 0f // GLR is 2D; variance is not depth.
            uncertainties[i] = variances[0][i][0]
        }
        val captureNs = if (captureTimestampNs > 0) captureTimestampNs
            else timestampMs * 1_000_000
        listener?.invoke(
            FaceObservation(
                timestampMs, flat, emptyMap(), null,
                uncertainties = uncertainties,
                frameWidth = INPUT,
                frameHeight = INPUT,
                timing = SignalTiming(
                    captureStartNs = captureNs,
                    captureEndNs = captureNs,
                    producedAtNs = SystemClock.elapsedRealtimeNanos(),
                    sequence = sequence++,
                    captureClock = ClockDomain.SENSOR_MONOTONIC,
                ),
            ),
        )
    }

    override fun stop() {
        listener = null
    }

    override fun close() {
        interpreter?.close(); interpreter = null
        gpuDelegate?.close(); gpuDelegate = null
    }

    companion object {
        const val INPUT = 448
    }
}
