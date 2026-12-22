package dev.cognitech.mimic.base

import android.content.Context
import android.graphics.Bitmap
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
    useGpu: Boolean = false,
) : FacePerceptionSource {
    override val capabilities = FaceSourceCapabilities(
        sourceId = "mediapipe-face-landmarker",
        landmarkCount = 478,
        expressionParamSet = ExpressionParamSet.MEDIAPIPE_BLENDSHAPE_52,
        hasLandmarkUncertainty = false,
    )

    private var listener: ((FaceObservation) -> Unit)? = null
    private val tracker = MediaPipeFaceTracker(
        context = context,
        onResult = { result -> result.observation?.let { listener?.invoke(it) } },
        onError = onError,
        useGpu = useGpu,
    )

    override fun start(listener: (FaceObservation) -> Unit) {
        this.listener = listener
    }

    /** Camera frames are pushed by the camera layer (CameraX analyzer). */
    fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long = 0) =
        tracker.onFrame(bitmap, timestampMs, captureTimestampNs)

    override fun stop() {
        listener = null
    }

    override fun close() = tracker.close()
}
