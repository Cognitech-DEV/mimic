package dev.cognitech.mimic

import dev.cognitech.mimic.base.AudioFrame
import dev.cognitech.mimic.emotion.Phase2Models
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.tracking.FaceObservation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Live audio gating (live-bias fix): silence / stale speech must not
 * be fused as an emotion; a recent voiced segment must fuse.
 */
class WindowedEmotionEngineTest {
    private fun models(): Phase2Models {
        val file = listOf(
            File("src/main/assets/phase2_models.bin"),
            File("app/src/main/assets/phase2_models.bin"),
        ).first { it.exists() }
        return Phase2Models(file.readBytes())
    }

    private fun faceObs(ts: Long): FaceObservation {
        val shapes = models().blendshapeNames.associateWith { 0.05f }
        return FaceObservation(ts, FloatArray(0), shapes, null)
    }

    private fun audioFrame(ts: Long, voiced: Boolean) = AudioFrame(
        timestampMs = ts,
        voiced = voiced,
        logF0 = if (voiced) 5.0f else 0f,
        logEnergy = if (voiced) -3f else -9f,
        spectralCentroidHz = 1500f,
        mfcc = FloatArray(12) { 0.1f * it },
        quality = 0.8f,
        spectralRolloffHz = 3000f,
        zeroCrossingRate = 0.1f,
    )

    private fun engineWithFace(): WindowedEmotionEngine {
        val engine = WindowedEmotionEngine(phase2 = models())
        for (i in 0 until 45) engine.onFace(faceObs(10_000L + i * 66))
        return engine
    }

    @Test
    fun silenceAudioIsNotFused() {
        val engine = engineWithFace()
        val faceOnly = engine.estimate(13_000L)!!
        assertFalse(engine.lastAudioUsed)
        // 4 s of unvoiced room tone ending now.
        for (i in 0 until 125) {
            engine.onAudio(audioFrame(9_000L + i * 32, voiced = false))
        }
        val est = engine.estimate(13_000L)!!
        assertFalse(engine.lastAudioUsed)
        for ((label, p) in faceOnly.probabilities) {
            assertEquals(p, est.probabilities[label]!!, 1e-6f)
        }
    }

    @Test
    fun staleSpeechIsNotFused() {
        val engine = engineWithFace()
        // Voiced segment ending 5 s before the estimate time.
        for (i in 0 until 78) {
            engine.onAudio(audioFrame(5_500L + i * 32, voiced = true))
        }
        engine.estimate(13_000L)
        assertFalse(engine.lastAudioUsed)
    }

    @Test
    fun recentVoicedSegmentIsFused() {
        val engine = engineWithFace()
        val faceOnly = engine.estimate(13_000L)!!
        for (i in 0 until 78) {
            engine.onAudio(audioFrame(10_500L + i * 32, voiced = i % 2 == 0))
        }
        val est = engine.estimate(13_000L)!!
        assertTrue(engine.lastAudioUsed)
        val moved = faceOnly.probabilities.entries.sumOf {
            kotlin.math.abs(it.value - est.probabilities[it.key]!!).toDouble()
        }
        assertTrue("fused probs should move from face-only", moved > 0.01)
    }
}
