package dev.cognitech.mimic.emotion

/** Coarse emotion categories estimated from facial expression. */
enum class EmotionLabel {
    NEUTRAL, HAPPY, SAD, ANGRY, FEAR, SURPRISE, DISGUST,
}

/**
 * An emotion *estimate* inferred from observable expression. Facial
 * expression does not deterministically reveal a person's internal
 * emotional state; consumers must treat this as a probabilistic signal
 * with the stated confidence, never as ground truth about a person.
 */
data class EmotionEstimate(
    /** Probability per label; values sum to approximately 1. */
    val probabilities: Map<EmotionLabel, Float>,
    /** -1 (negative) .. +1 (positive). */
    val valence: Float,
    /** 0 (calm) .. 1 (activated). */
    val arousal: Float,
    /** 0..1, how much observable signal supports the estimate. */
    val confidence: Float,
) {
    val topLabel: EmotionLabel
        get() = probabilities.maxByOrNull { it.value }?.key ?: EmotionLabel.NEUTRAL
    val topProbability: Float
        get() = probabilities[topLabel] ?: 0f
}

/** Estimates emotion from expression blendshape scores. */
interface EmotionEstimator {
    fun estimate(blendshapes: Map<String, Float>): EmotionEstimate
    fun reset()
}
