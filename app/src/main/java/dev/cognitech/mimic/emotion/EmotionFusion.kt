package dev.cognitech.mimic.emotion

import kotlin.math.exp
import kotlin.math.ln

/**
 * Dimensional weighted fusion of face and voice emotion estimates.
 *
 * Valence is face-dominant (facial actions encode positivity directly;
 * voice valence cues are weaker timbre/spectral detail). Arousal is
 * voice-dominant (pitch/energy/rate are physically direct activation
 * cues). Weights are modulated by per-modality reliability, so an
 * occluded face or a silent/noisy voice automatically loses weight;
 * with one modality absent the other passes through unchanged.
 */
class WeightedEmotionFusion(
    private val faceValenceWeight: Float = 0.7f,
    private val voiceArousalWeight: Float = 0.65f,
) {
    /**
     * @param face face estimate, or null if no face is tracked
     * @param faceReliability 0..1 (landmark visibility, pose, activation)
     * @param voice voice estimate, or null if no speech in window
     * @param voiceReliability 0..1 (SNR, voiced ratio)
     */
    fun fuse(
        face: EmotionEstimate?,
        faceReliability: Float,
        voice: EmotionEstimate?,
        voiceReliability: Float,
    ): EmotionEstimate? {
        if (face == null && voice == null) return null
        if (voice == null) return face
        if (face == null) return voice

        val fv = faceValenceWeight * faceReliability.coerceIn(0f, 1f)
        val vv = (1f - faceValenceWeight) * voiceReliability.coerceIn(0f, 1f)
        val valence = weighted(face.valence, fv, voice.valence, vv)

        val va = voiceArousalWeight * voiceReliability.coerceIn(0f, 1f)
        val fa = (1f - voiceArousalWeight) * faceReliability.coerceIn(0f, 1f)
        val arousal = weighted(face.arousal, fa, voice.arousal, va)

        // Log-linear pooling of label probabilities.
        val alpha = faceReliability.coerceIn(0f, 1f)
        val beta = voiceReliability.coerceIn(0f, 1f)
        val pooled = EmotionLabel.entries.associateWith { label ->
            val pf = (face.probabilities[label] ?: 0f).coerceAtLeast(1e-6f)
            val pv = (voice.probabilities[label] ?: 0f).coerceAtLeast(1e-6f)
            exp(alpha * ln(pf) + beta * ln(pv))
        }
        val total = pooled.values.sum().coerceAtLeast(1e-6f)
        val probabilities = pooled.mapValues { it.value / total }

        val confidence = maxOf(
            face.confidence * faceReliability.coerceIn(0f, 1f),
            voice.confidence * voiceReliability.coerceIn(0f, 1f),
        ).coerceIn(0f, 1f)

        return EmotionEstimate(
            probabilities = probabilities,
            valence = valence.coerceIn(-1f, 1f),
            arousal = arousal.coerceIn(0f, 1f),
            confidence = confidence,
        )
    }

    private fun weighted(a: Float, wa: Float, b: Float, wb: Float): Float {
        val total = wa + wb
        return if (total <= 1e-6f) (a + b) / 2f else (a * wa + b * wb) / total
    }
}
