package dev.cognitech.mimic

import dev.cognitech.mimic.emotion.EmotionLabel
import dev.cognitech.mimic.emotion.RuleBasedEmotionEstimator
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RuleBasedEmotionEstimatorTest {

    @Test
    fun smileEstimatesHappy() {
        val estimator = RuleBasedEmotionEstimator(smoothing = 1f)
        val estimate = estimator.estimate(
            mapOf("mouthSmileLeft" to 0.9f, "mouthSmileRight" to 0.9f),
        )
        assertEquals(EmotionLabel.HAPPY, estimate.topLabel)
        assertTrue(estimate.valence > 0f)
    }

    @Test
    fun neutralFaceEstimatesNeutral() {
        val estimator = RuleBasedEmotionEstimator(smoothing = 1f)
        val estimate = estimator.estimate(emptyMap())
        assertEquals(EmotionLabel.NEUTRAL, estimate.topLabel)
    }

    @Test
    fun probabilitiesSumToOne() {
        val estimator = RuleBasedEmotionEstimator(smoothing = 1f)
        val estimate = estimator.estimate(mapOf("jawOpen" to 0.8f, "browOuterUpLeft" to 0.7f))
        assertEquals(1f, estimate.probabilities.values.sum(), 0.01f)
    }
}
