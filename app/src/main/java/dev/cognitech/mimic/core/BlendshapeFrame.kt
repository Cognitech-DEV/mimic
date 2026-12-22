package dev.cognitech.mimic.core

/**
 * One frame of fitted GNM expression parameters plus head pose. This is
 * the contract between the expression solver and interpretation modules
 * (emotion estimation, session export). Coefficients are in GNM
 * expression space (383 dimensions); dimensions a front camera cannot
 * observe (tongue, iris) are locked to zero by the solver.
 */
data class ExpressionFrame(
    val timestampMs: Long,
    /** GNM expression coefficients, nominally in [-3, 3]. */
    val coefficients: FloatArray,
    val headPose: HeadPose,
) {
    init {
        require(coefficients.size == GNM_EXPRESSION_DIMENSIONS) {
            "expected $GNM_EXPRESSION_DIMENSIONS expression coefficients, " +
                "got ${coefficients.size}"
        }
    }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ExpressionFrame) return false
        return timestampMs == other.timestampMs &&
            coefficients.contentEquals(other.coefficients) &&
            headPose == other.headPose
    }

    override fun hashCode(): Int {
        var result = timestampMs.hashCode()
        result = 31 * result + coefficients.contentHashCode()
        result = 31 * result + headPose.hashCode()
        return result
    }

    companion object {
        const val GNM_EXPRESSION_DIMENSIONS = 383

        fun neutral(timestampMs: Long): ExpressionFrame = ExpressionFrame(
            timestampMs = timestampMs,
            coefficients = FloatArray(GNM_EXPRESSION_DIMENSIONS),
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
