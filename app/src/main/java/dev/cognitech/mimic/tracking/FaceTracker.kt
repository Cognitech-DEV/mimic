package dev.cognitech.mimic.tracking

import dev.cognitech.mimic.base.SignalTiming

/**
 * Raw per-frame face observation, independent of the tracking backend.
 * The first implementation wraps MediaPipe Face Landmarker; a GNM
 * Prediction GLR implementation may follow (see ROADMAP v0.5.0).
 */
data class FaceObservation(
    val timestampMs: Long,
    /** Normalized 3D landmarks, xyz triplets. MediaPipe emits 478 points. */
    val landmarks: FloatArray,
    /** Blendshape scores by name (MediaPipe emits 52 ARKit-style shapes). */
    val blendshapes: Map<String, Float>,
    /** 4x4 facial transformation matrix, row-major, if available. */
    val transformationMatrix: FloatArray?,
    /** Per-landmark uncertainty (GLR variance); null when not emitted.
     *  Never encoded into landmark coordinates. */
    val uncertainties: FloatArray? = null,
    /** Capture/production timing; see base.SignalTiming. */
    val timing: SignalTiming? = null,
    /** Upright analysis-frame size landmarks are normalized against; 0 = unknown. */
    val frameWidth: Int = 0,
    val frameHeight: Int = 0,
    /** Backend that produced this observation (capabilities.sourceId). */
    val sourceId: String = "",
    /** GNM expression coefficients (383, locked dims 0) fitted by the
     *  GLR solver; null on backends that do not emit them. */
    val expression: FloatArray? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is FaceObservation) return false
        return timestampMs == other.timestampMs &&
            landmarks.contentEquals(other.landmarks) &&
            blendshapes == other.blendshapes
    }

    override fun hashCode(): Int {
        var result = timestampMs.hashCode()
        result = 31 * result + landmarks.contentHashCode()
        result = 31 * result + blendshapes.hashCode()
        return result
    }
}

interface FaceTracker {
    fun start(listener: (FaceObservation) -> Unit)
    fun stop()
    fun close()
}
