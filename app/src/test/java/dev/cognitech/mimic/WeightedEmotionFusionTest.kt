package dev.cognitech.mimic

import dev.cognitech.mimic.emotion.EmotionEstimate
import dev.cognitech.mimic.emotion.EmotionLabel
import dev.cognitech.mimic.emotion.WeightedEmotionFusion
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.tracking.FaceObservation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class WeightedEmotionFusionTest {

    private fun estimate(valence: Float, arousal: Float) = EmotionEstimate(
        probabilities = mapOf(EmotionLabel.NEUTRAL to 1f),
        valence = valence,
        arousal = arousal,
        confidence = 0.8f,
    )

    @Test
    fun valenceIsFaceDominantArousalIsVoiceDominant() {
        val fusion = WeightedEmotionFusion()
        val fused = fusion.fuse(
            face = estimate(valence = 1f, arousal = 0f), faceReliability = 1f,
            voice = estimate(valence = -1f, arousal = 1f), voiceReliability = 1f,
        )!!
        assertTrue(fused.valence > 0f)
        assertTrue(fused.arousal > 0.5f)
    }

    @Test
    fun unreliableVoiceLosesWeight() {
        val fusion = WeightedEmotionFusion()
        val fused = fusion.fuse(
            face = estimate(valence = 0.5f, arousal = 0.2f), faceReliability = 1f,
            voice = estimate(valence = -1f, arousal = 1f), voiceReliability = 0f,
        )!!
        assertEquals(0.5f, fused.valence, 0.01f)
        assertEquals(0.2f, fused.arousal, 0.01f)
    }

    @Test
    fun glrObservationsWithoutBlendshapesYieldNoFaceEmotion() {
        // GLR path: 729 landmarks, empty blendshapes. Feeding zero
        // features to the classifier would give a bias-only estimate;
        // the engine must report no face emotion instead.
        val engine = WindowedEmotionEngine()
        repeat(30) { i ->
            engine.onFace(
                FaceObservation(
                    timestampMs = i * 100L,
                    landmarks = FloatArray(729 * 3),
                    blendshapes = emptyMap(),
                    transformationMatrix = null,
                    sourceId = "gnm-glr-edge-xxs-fp16",
                ),
            )
        }
        assertNull(engine.estimate(3000L))
        engine.clearFace()
        assertNull(engine.estimate(3000L))
    }

    @Test
    fun singleModalityPassesThrough() {
        val fusion = WeightedEmotionFusion()
        val face = estimate(valence = 0.3f, arousal = 0.4f)
        assertEquals(face, fusion.fuse(face, 1f, null, 0f))
        assertNull(fusion.fuse(null, 0f, null, 0f))
    }
}
