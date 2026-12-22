package dev.cognitech.mimic

import dev.cognitech.mimic.base.AudioFeatures
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.base.AudioFrame
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.sin

class AudioFeaturesTest {
    private fun tone(freq: Double, amp: Float = 0.3f) = FloatArray(AudioFeatures.FRAME) {
        (amp * sin(2 * PI * freq * it / AudioFeatures.SAMPLE_RATE)).toFloat()
    }

    @Test
    fun voicedToneFeatures() {
        val frame = AudioFeatures.extract(tone(200.0), 0L, noiseFloorDb = -60f)
        assertTrue(frame.voiced)
        assertEquals(200f, kotlin.math.exp(frame.logF0), 25f)
        assertEquals(12, frame.mfcc.size)
        assertTrue(frame.spectralCentroidHz in 100f..600f)
    }

    @Test
    fun silenceIsUnvoiced() {
        val frame = AudioFeatures.extract(FloatArray(AudioFeatures.FRAME), 0L, -60f)
        assertTrue(!frame.voiced)
    }

    @Test
    fun windowedEngineVoiceOnly() {
        val engine = WindowedEmotionEngine()
        for (i in 0 until 100) {
            engine.onAudio(
                AudioFrame(i * 32L, true, 5.3f, -2f, 3000f, FloatArray(12), 0.9f),
            )
        }
        assertNotNull(engine.estimate(3200L))
    }
}
