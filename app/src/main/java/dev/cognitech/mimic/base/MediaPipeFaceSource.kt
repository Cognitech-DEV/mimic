package dev.cognitech.mimic.base

import android.content.Context
import android.graphics.Bitmap
import dev.cognitech.mimic.core.AccelerationDelegate
import dev.cognitech.mimic.tracking.FaceObservation
import dev.cognitech.mimic.tracking.MediaPipeFaceTracker

/**
 * Current face backend behind [FacePerceptionSource]: MediaPipe Face
 * Landmarker (478 landmarks + 52 blendshapes). A GNM GLR backend will
 * implement the same interface; apps see only capabilities + stream.
 */
class MediaPipeFaceSource(
    context: Context,
    private val onError: (String) -> Unit,
    private val delegate: AccelerationDelegate = AccelerationDelegate.CPU_XNNPACK,
    /**
     * Optional per-frame timing hook for benchmark mode:
     * (preprocessMs, inferenceMs, totalMs). MediaPipe reports only
     * submit-to-result latency, so preprocess is 0 and total equals
     * inference. Fires also on no-face frames so fps stays honest.
     */
    private val onFrameTiming: ((Double, Double, Double) -> Unit)? = null,
) : CameraFrameFaceSource {
    override val capabilities = FaceSourceCapabilities(
        sourceId = "mediapipe-face-landmarker",
        landmarkCount = 478,
        expressionParamSet = ExpressionParamSet.MEDIAPIPE_BLENDSHAPE_52,
        hasLandmarkUncertainty = false,
    )

    private var listener: ((FaceObservation) -> Unit)? = null
    private val tracker = MediaPipeFaceTracker(
        context = context,
        onResult = { result ->
            val ms = result.inferenceMs.toDouble()
            onFrameTiming?.invoke(0.0, ms, ms)
            result.observation?.let { listener?.invoke(it) }
        },
        onError = onError,
        useGpu = delegate == AccelerationDelegate.GPU,
    )

    // MediaPipe Tasks exposes CPU/GPU delegates only; an NNAPI
    // request runs CPU and the label says so (benchmark honesty).
    override val delegateLabel: String
        get() = if (delegate == AccelerationDelegate.NNAPI &&
            tracker.delegateLabel == "cpu"
        ) "cpu-nnapi-unsupported-mediapipe" else tracker.delegateLabel

    override fun start(listener: (FaceObservation) -> Unit) {
        this.listener = listener
    }

    /** Camera frames are pushed by the camera layer (CameraX analyzer). */
    override fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long) =
        tracker.onFrame(bitmap, timestampMs, captureTimestampNs)

    override fun stop() {
        listener = null
    }

    override fun close() = tracker.close()
}
