package dev.cognitech.mimic.emotion

import dev.cognitech.mimic.base.AudioFrame
import dev.cognitech.mimic.base.TimelineBuffer
import dev.cognitech.mimic.tracking.FaceObservation
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Emotion app on the perception base (v0.4 wiring).
 *
 * Asynchronous dual windows per the window/fusion experiments
 * (docs/engineering-plan.md): face trailing 3 s, audio last 4 s of
 * voiced frames, decision stride 250 ms, late fusion via
 * [WeightedEmotionFusion]. Cold start is progressive: short windows
 * produce estimates immediately, confidence scales with window fill.
 * Face classifier is learned (CREMA-D-only weights, see
 * LearnedEmotionEstimator; GLR backend via solver coefficients +
 * GnmLearnedEstimator); voice remains rule-based arousal-led.
 */
class WindowedEmotionEngine(
    private val faceEstimator: EmotionEstimator = RuleBasedEmotionEstimator(smoothing = 0f),
    private val gnmEstimator: GnmLearnedEstimator? = null,
    private val fusion: WeightedEmotionFusion = WeightedEmotionFusion(),
    private val faceWindowMs: Long = 3000,
    private val audioVoicedWindowMs: Long = 4000,
) {
    private val faceBuf = TimelineBuffer<FaceObservation>(faceWindowMs) { it.timestampMs }
    // Keep 30 s of audio so 4 s of voiced frames can accumulate over pauses.
    private val audioBuf = TimelineBuffer<AudioFrame>(30_000) { it.timestampMs }

    fun onFace(observation: FaceObservation) = faceBuf.add(observation)
    fun onAudio(frame: AudioFrame) = audioBuf.add(frame)

    /** Drop face history (backend switch: never mix topologies). */
    fun clearFace() = faceBuf.clear()

    /** Fused estimate at [nowMs], or null if neither modality has data. */
    fun estimate(nowMs: Long): EmotionEstimate? {
        val faceObs = faceBuf.window(nowMs, faceWindowMs)
        val face = faceEstimate(faceObs)
        val faceReliability = if (faceObs.isEmpty()) 0f
            else (faceObs.size / (faceWindowMs / 1000f * 15f)).coerceIn(0.2f, 1f)

        val voiced = audioBuf.window(nowMs, 30_000).filter { it.voiced }
            .takeLast((audioVoicedWindowMs / 32).toInt())
        val voice = voiceEstimate(voiced)
        val voiceReliability = if (voiced.isEmpty()) 0f
            else (voiced.map { it.quality }.average().toFloat() *
                (voiced.size / (audioVoicedWindowMs / 32f)).coerceIn(0.2f, 1f))
                .coerceIn(0f, 1f)

        return fusion.fuse(face, faceReliability, voice, voiceReliability)
    }

    /** Mean+peak blendshapes over the window (experiment feature set). */
    private fun faceEstimate(obs: List<FaceObservation>): EmotionEstimate? {
        if (obs.isEmpty()) return null
        // GLR emits no blendshapes; its face path is solver-fitted
        // expression coefficients (below). Never feed all-zero
        // blendshape features: that yields a bias-only estimate.
        if (obs.all { it.blendshapes.isEmpty() }) {
            // GNM GLR backend: solver-fitted expression coefficients
            // feed the CREMA-D-trained GNM classifier (mean+|peak|
            // over the window, as trained). Null only if the
            // classifier asset is missing.
            val exprs = obs.mapNotNull { it.expression }
            return if (exprs.isEmpty()) null else gnmEstimator?.estimate(exprs)
        }
        val names = obs.last { it.blendshapes.isNotEmpty() }.blendshapes.keys
        val merged = mutableMapOf<String, Float>()
        for (name in names) {
            val values = obs.map { it.blendshapes[name] ?: 0f }
            merged[name] = values.average().toFloat()
            merged["$name#peak"] = values.maxOrNull() ?: 0f
        }
        return faceEstimator.estimate(merged)
    }

    /**
     * Rule-based voice estimate from window statistics. Arousal-led:
     * F0/energy level+range drive activation; valence is a weak timbre
     * term (spectral centroid). Placeholder for the learned classifier.
     */
    private fun voiceEstimate(voiced: List<AudioFrame>): EmotionEstimate? {
        if (voiced.size < 8) return null
        fun mean(xs: List<Float>) = xs.average().toFloat()
        fun std(xs: List<Float>): Float {
            val m = mean(xs); return sqrt(xs.sumOf { ((it - m) * (it - m)).toDouble() } / xs.size).toFloat()
        }
        val f0 = voiced.filter { it.logF0 > 0f }.map { it.logF0 }
        val energy = voiced.map { it.logEnergy }
        val centroid = voiced.map { it.spectralCentroidHz }
        val arousal = (0.5f +
            0.25f * ((if (f0.isEmpty()) 5f else mean(f0)) - 5f) +
            0.15f * (mean(energy) + 3f) +
            0.3f * std(energy)).coerceIn(0f, 1f)
        val valence = ((mean(centroid) - 2500f) / 4000f).coerceIn(-1f, 1f) * 0.5f
        val scores = mapOf(
            EmotionLabel.NEUTRAL to 1f - arousal,
            EmotionLabel.HAPPY to arousal * (0.5f + valence),
            EmotionLabel.ANGRY to arousal * (0.5f - valence),
            EmotionLabel.FEAR to arousal * 0.6f,
            EmotionLabel.SAD to (1f - arousal) * (0.5f - valence),
            EmotionLabel.SURPRISE to arousal * 0.4f,
            EmotionLabel.DISGUST to 0.1f,
        )
        val max = scores.values.max()
        val exps = scores.mapValues { exp((it.value - max).toDouble()).toFloat() }
        val total = exps.values.sum().coerceAtLeast(1e-6f)
        return EmotionEstimate(
            probabilities = exps.mapValues { it.value / total },
            valence = valence,
            arousal = arousal,
            confidence = (voiced.size / (audioVoicedWindowMs / 32f)).coerceIn(0f, 1f),
        )
    }
}
