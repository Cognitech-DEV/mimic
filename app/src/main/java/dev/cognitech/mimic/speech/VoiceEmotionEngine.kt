package dev.cognitech.mimic.speech

import dev.cognitech.mimic.emotion.EmotionEstimate

/**
 * Voice emotion recognition (SER), not speech-to-text. The engine
 * consumes microphone audio and estimates emotion from prosody and
 * timbre: pitch (F0) level/range/contour, energy, speaking rate and
 * pauses, and voice quality / spectral balance.
 *
 * Theory basis: arousal is carried by physically direct acoustic cues
 * (pitch, energy, rate) and is estimated reliably from voice; valence
 * depends on finer timbre/spectral detail (spectral balance, formant
 * position, intensity variation) and is weaker from voice alone. The
 * fusion layer therefore weights voice higher for arousal and face
 * higher for valence (see docs/engineering-plan.md).
 *
 * Implementations: handcrafted eGeMAPS-style features with a small
 * classifier, or a pretrained representation model (e.g. emotion2vec).
 * Audio is processed on-device and never stored or uploaded. Voice
 * characteristics are used only for per-speaker baseline normalization,
 * never for speaker identification.
 */
interface VoiceEmotionEngine {
    val id: String
    val displayName: String

    /** True if inference runs fully on this device. */
    val isOnDevice: Boolean

    fun start(listener: Listener)
    fun stop()
    fun close()

    interface Listener {
        /**
         * @param estimate emotion estimate for the analysis window
         * @param reliability 0..1 signal quality (SNR, voiced ratio);
         *   the fusion layer scales voice weight by this value
         */
        fun onEstimate(estimate: EmotionEstimate, reliability: Float)
        fun onError(message: String)
    }
}
