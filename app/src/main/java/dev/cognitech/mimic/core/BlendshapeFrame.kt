package dev.cognitech.mimic.core

/**
 * One frame of avatar-driving data: the 68 OpenXR blendshape weights plus
 * head pose. This is the contract between the solver, the renderer, and
 * the export formats (JSON/CSV curves).
 */
data class BlendshapeFrame(
    val timestampMs: Long,
    /** 68 weights in OpenXR blendshape order, nominally in [0, 1]. */
    val weights: FloatArray,
    val headPose: HeadPose,
) {
    init {
        require(weights.size == OPENXR_BLENDSHAPE_COUNT) {
            "expected $OPENXR_BLENDSHAPE_COUNT blendshape weights, got ${weights.size}"
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is BlendshapeFrame) return false
        return timestampMs == other.timestampMs &&
            weights.contentEquals(other.weights) &&
            headPose == other.headPose
    }

    override fun hashCode(): Int {
        var result = timestampMs.hashCode()
        result = 31 * result + weights.contentHashCode()
        result = 31 * result + headPose.hashCode()
        return result
    }

    companion object {
        const val OPENXR_BLENDSHAPE_COUNT = 68

        fun neutral(timestampMs: Long): BlendshapeFrame = BlendshapeFrame(
            timestampMs = timestampMs,
            weights = FloatArray(OPENXR_BLENDSHAPE_COUNT),
            headPose = HeadPose.IDENTITY,
        )
    }
}

/** Head orientation as a unit quaternion (x, y, z, w) plus translation in meters. */
data class HeadPose(
    val qx: Float,
    val qy: Float,
    val qz: Float,
    val qw: Float,
    val tx: Float,
    val ty: Float,
    val tz: Float,
) {
    companion object {
        val IDENTITY = HeadPose(0f, 0f, 0f, 1f, 0f, 0f, 0f)
    }
}
