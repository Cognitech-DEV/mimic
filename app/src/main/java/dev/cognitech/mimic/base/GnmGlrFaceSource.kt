package dev.cognitech.mimic.base

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import dev.cognitech.mimic.core.AccelerationDelegate
import dev.cognitech.mimic.core.DebugLog
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.solver.GlrExpressionSolver
import dev.cognitech.mimic.tracking.FaceObservation
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import org.tensorflow.lite.nnapi.NnApiDelegate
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
 * precision switching. Acceleration delegate (CPU-XNNPACK / GPU /
 * NNAPI-NPU) is user-selected; fallbacks are labelled, never silent. Landmarks are emitted in
 * input-pixel coordinates normalized to 0..1; blendshapes are empty
 * (GLR has none) and expression coefficients (383) are fitted per
 * frame by [GlrExpressionSolver] (warm-started ALS).
 */
class GnmGlrFaceSource(
    private val context: Context,
    private val precision: GlrPrecision,
    private val delegate: AccelerationDelegate = AccelerationDelegate.CPU_XNNPACK,
    private val onError: (String) -> Unit,
    /**
     * Optional per-frame timing hook for benchmark mode:
     * (preprocessMs, inferenceMs, totalMs). Null in normal use;
     * does not change backend behaviour.
     */
    private val onFrameTiming: ((Double, Double, Double) -> Unit)? = null,
) : CameraFrameFaceSource {

    /** Path actually in use, for benchmark labelling. Set in [start]. */
    override var delegateLabel: String = when (delegate) {
        AccelerationDelegate.CPU_XNNPACK -> "cpu-xnnpack"
        AccelerationDelegate.GPU -> "gpu-requested"
        AccelerationDelegate.NNAPI -> "nnapi-requested"
    }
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
    private var solver: GlrExpressionSolver? = null
    private var gpuDelegate: GpuDelegate? = null
    private var nnApiDelegate: NnApiDelegate? = null

    /**
     * Guards interpreter/delegate lifetime: onFrame runs on the camera
     * analyzer thread while close() is called from the UI thread
     * (Benchmark Stop). Closing a TFLite Interpreter mid-inference is
     * a native use-after-free and crashes the process, so inference
     * and close are mutually exclusive and frames after close are
     * dropped.
     */
    private val inferenceLock = Any()
    @Volatile private var closed = false

    override fun start(listener: (FaceObservation) -> Unit) {
        this.listener = listener
        if (interpreter != null) return
        val loadStartMs = SystemClock.elapsedRealtime()
        var loadedAsset: String? = null
        try {
            if (solver == null) {
                solver = runCatching {
                    context.assets.open("gnm_solver.bin").use {
                        GlrExpressionSolver.fromAsset(it)
                    }
                }.onFailure { onError("GNM solver asset missing: ${it.message}") }
                    .getOrNull()
            }
            val asset = "glr_${precision.name.lowercase()}.tflite"
            val model = loadAsset(asset)?.also { loadedAsset = asset }
                ?: loadAsset("glr_fp32.tflite")
                    ?.also { loadedAsset = "glr_fp32.tflite" }
                ?: error("GLR model asset missing")
            // E4: XNNPACK delegate on the CPU path (GPU toggle off is
            // the development default); measured on host in
            // results/experiment-matrix/ (pair 3). Phone fps unverified.
            fun cpuOptions() = Interpreter.Options().setNumThreads(4).setUseXNNPACK(true)
            fun fallback(reason: String) {
                interpreter = Interpreter(model, cpuOptions())
                delegateLabel = "cpu-xnnpack-$reason"
                DebugLog.record(
                    "delegate_fallback",
                    mapOf(
                        "backend" to "GNM_GLR",
                        "requested_delegate" to delegate.name,
                        "actual_delegate" to delegateLabel,
                        "reason" to reason,
                    ),
                )
            }
            // Breadcrumb flushed before native delegate/interpreter
            // creation: a native crash here leaves this as the last
            // log line, naming backend+delegate+precision.
            DebugLog.breadcrumb(
                "glr_interpreter_create",
                mapOf(
                    "backend" to "GNM_GLR",
                    "requested_delegate" to delegate.name,
                    "precision" to precision.name,
                    "model_asset" to loadedAsset,
                ),
            )
            when (delegate) {
                AccelerationDelegate.CPU_XNNPACK ->
                    interpreter = Interpreter(model, cpuOptions())
                AccelerationDelegate.GPU -> try {
                    // No CompatibilityList pre-check: its allowlist
                    // lags new devices (Fold8 judged gpu-unsupported
                    // without ever trying), and absence from the list
                    // does not mean the GPU cannot run the delegate.
                    // Try for real; only an actual init failure falls
                    // back, with the real exception recorded.
                    gpuDelegate = GpuDelegate()
                    interpreter = Interpreter(
                        model, cpuOptions().addDelegate(gpuDelegate),
                    )
                    delegateLabel = "gpu"
                } catch (e: Exception) {
                    runCatching { gpuDelegate?.close() }
                    gpuDelegate = null
                    fallback(
                        "gpu-init-failed: ${e.javaClass.simpleName}: ${e.message}",
                    )
                }
                AccelerationDelegate.NNAPI -> try {
                    // NNAPI routes partitions to the vendor NPU/DSP
                    // driver when present; unsupported ops fall back
                    // inside NNAPI itself. No XNNPACK alongside: one
                    // delegate owns partitioning for a clean comparison.
                    nnApiDelegate = NnApiDelegate()
                    interpreter = Interpreter(
                        model,
                        Interpreter.Options().setNumThreads(4)
                            .addDelegate(nnApiDelegate),
                    )
                    delegateLabel = "nnapi"
                } catch (e: Exception) {
                    runCatching { nnApiDelegate?.close() }
                    nnApiDelegate = null
                    fallback("nnapi-init-failed: ${e.message}")
                }
            }
            DebugLog.record(
                "model_load",
                mapOf(
                    "backend" to "GNM_GLR",
                    "model" to "glr-edge-xxs",
                    "model_asset" to loadedAsset,
                    "precision_requested" to precision.name,
                    "precision_fallback" to
                        (loadedAsset != null &&
                            loadedAsset != "glr_${precision.name.lowercase()}.tflite"),
                    "solver_loaded" to (solver != null),
                    "requested_delegate" to delegate.name,
                    "actual_delegate" to delegateLabel,
                    "success" to true,
                    "duration_ms" to SystemClock.elapsedRealtime() - loadStartMs,
                ),
            )
        } catch (e: Exception) {
            DebugLog.record(
                "model_load",
                mapOf(
                    "backend" to "GNM_GLR",
                    "model" to "glr-edge-xxs",
                    "model_asset" to loadedAsset,
                    "precision_requested" to precision.name,
                    "solver_loaded" to (solver != null),
                    "requested_delegate" to delegate.name,
                    "actual_delegate" to delegateLabel,
                    "success" to false,
                    "error" to e.message,
                    "duration_ms" to SystemClock.elapsedRealtime() - loadStartMs,
                ),
            )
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
    override fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long) {
        synchronized(inferenceLock) {
            if (closed) return
            val itp = interpreter ?: return
            try {
                runFrame(itp, bitmap, timestampMs, captureTimestampNs)
            } catch (e: Exception) {
                onError("GLR inference failed: ${e.message}")
            }
        }
    }

    private fun runFrame(
        itp: Interpreter,
        bitmap: Bitmap,
        timestampMs: Long,
        captureTimestampNs: Long,
    ) {
        val frameStartNs = SystemClock.elapsedRealtimeNanos()
        // Center square crop, matching the harness extraction
        // protocol (phase2_extract.py). Squashing the whole portrait
        // frame to 448x448 distorts face geometry and shifts solver
        // coefficients out of the training distribution (live-bias
        // fix, results/live-bias/).
        val side = minOf(bitmap.width, bitmap.height)
        val cropLeft = (bitmap.width - side) / 2
        val cropTop = (bitmap.height - side) / 2
        val cropped = Bitmap.createBitmap(bitmap, cropLeft, cropTop, side, side)
        val scaled = Bitmap.createScaledBitmap(cropped, INPUT, INPUT, true)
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
        // Fit expression coefficients from ROI-pixel landmarks.
        val expression = solver?.let { s ->
            val px = FloatArray(729 * 2)
            val vars = FloatArray(729)
            for (i in 0 until 729) {
                px[2 * i] = landmarks[0][i][0]
                px[2 * i + 1] = landmarks[0][i][1]
                vars[i] = variances[0][i][0]
            }
            runCatching { s.solve(px, vars).first }.getOrNull()
        }
        val flat = FloatArray(729 * 3)
        val uncertainties = FloatArray(729)
        for (i in 0 until 729) {
            // Landmarks are in center-crop coordinates; map back to
            // full-frame normalized coordinates for the overlay.
            flat[i * 3] = (cropLeft + landmarks[0][i][0] / INPUT * side) /
                bitmap.width
            flat[i * 3 + 1] = (cropTop + landmarks[0][i][1] / INPUT * side) /
                bitmap.height
            flat[i * 3 + 2] = 0f // GLR is 2D; variance is not depth.
            uncertainties[i] = variances[0][i][0]
        }
        val captureNs = if (captureTimestampNs > 0) captureTimestampNs
            else timestampMs * 1_000_000
        listener?.invoke(
            FaceObservation(
                timestampMs, flat, emptyMap(), null,
                uncertainties = uncertainties,
                // Landmarks above are full-frame normalized; report
                // the camera frame size for overlay aspect mapping.
                frameWidth = bitmap.width,
                frameHeight = bitmap.height,
                sourceId = capabilities.sourceId,
                expression = expression,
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
        DebugLog.breadcrumb(
            "glr_close",
            mapOf("backend" to "GNM_GLR", "actual_delegate" to delegateLabel),
        )
        // Waits for any in-flight inference to finish; frames that
        // arrive afterwards see `closed` and are dropped. Idempotent.
        synchronized(inferenceLock) {
            if (closed) return
            closed = true
            listener = null
            try {
                interpreter?.close()
            } catch (e: Exception) {
                onError("GLR close failed: ${e.message}")
            }
            interpreter = null
            try {
                gpuDelegate?.close()
            } catch (e: Exception) {
                onError("GLR delegate close failed: ${e.message}")
            }
            gpuDelegate = null
            try {
                nnApiDelegate?.close()
            } catch (e: Exception) {
                onError("GLR NNAPI delegate close failed: ${e.message}")
            }
            nnApiDelegate = null
        }
    }

    companion object {
        const val INPUT = 448
    }
}
