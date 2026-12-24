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
 * (docs/engineering-plan.md): face trailing 3 s, decision stride
 * 250 ms, late fusion via [WeightedEmotionFusion]. Cold start is
 * progressive: short windows produce estimates immediately,
 * confidence scales with window fill. Classifiers are the phase-2
 * main config when the asset is present (Phase2Models:
 * GNM/blendshape HGB + audio logreg, CREMA-D only, dual
 * enrolled/population calibration, fusion w=0.5); the phase-1
 * learned / rule-based estimators remain as fallback if the asset
 * is missing.
 *
 * Live audio protocol (live-bias fix, results/live-bias/): the audio
 * estimate uses the trailing [audioSegmentMs] span ending at the
 * last voiced frame, and only when speech is recent and sufficient
 * (see [audioSegment]); otherwise there is no audio estimate and
 * fusion is face-only. Blind trailing-window audio (silence scored
 * as an emotion at fusion weight 0.5) was the main live bias.
 * Face window is trailing 3 s at native frame rate: measured
 * 30 fps peak inflation is +3.5% and accuracy-neutral on acted
 * clips (results/live-bias/), so no thinning.
 */
class WindowedEmotionEngine(
    private val faceEstimator: EmotionEstimator = RuleBasedEmotionEstimator(smoothing = 0f),
    private val gnmEstimator: GnmLearnedEstimator? = null,
    private val phase2: Phase2Models? = null,
    private val calibration: CalibrationProfile = CalibrationProfile(),
    private val fusion: WeightedEmotionFusion = WeightedEmotionFusion(),
    private val faceWindowMs: Long = 3000,
    private val audioSegmentMs: Long = 2500,
) {
    /** Whether the last estimate fused audio (UI modality label). */
    var lastAudioUsed: Boolean = false
        private set

    private val faceBuf = TimelineBuffer<FaceObservation>(faceWindowMs) { it.timestampMs }
    // Keep 30 s of audio; segment selection scans for last voiced.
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

        val segment = audioSegment(nowMs)
        val voiced = segment?.filter { it.voiced } ?: emptyList()
        val voice = if (phase2 != null) {
            segment?.let { AudioWindowFeatures.compute(it) }?.let { feats ->
                Phase2Models.estimate(phase2.audioProbs(feats, calibration))
            }
        } else {
            voiceEstimate(voiced)
        }
        lastAudioUsed = voice != null
        val voiceReliability = if (voiced.isEmpty()) 0f
            else (voiced.map { it.quality }.average().toFloat() *
                (voiced.size / (audioSegmentMs / 32f)).coerceIn(0.2f, 1f))
                .coerceIn(0f, 1f)

        if (phase2 != null && face != null && voice != null) {
            // Reported config: late log-linear fusion w=0.5 frozen.
            val pooled = Phase2Models.LABELS.map { label ->
                val pf = (face.probabilities[label] ?: 0f).coerceAtLeast(1e-6f)
                val pv = (voice.probabilities[label] ?: 0f).coerceAtLeast(1e-6f)
                exp(0.5 * kotlin.math.ln(pf.toDouble()) +
                    0.5 * kotlin.math.ln(pv.toDouble()))
            }.toDoubleArray()
            val total = pooled.sum().coerceAtLeast(1e-12)
            return Phase2Models.estimate(
                DoubleArray(pooled.size) { pooled[it] / total },
                confidenceScale = maxOf(faceReliability, voiceReliability),
            )
        }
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
            if (exprs.isEmpty()) return null
            if (phase2 != null) {
                val feature = DoubleArray(766) { i ->
                    val dim = i % 383
                    if (i < 383) {
                        exprs.sumOf { it[dim].toDouble() } / exprs.size
                    } else {
                        exprs.maxOf { kotlin.math.abs(it[dim].toDouble()) }
                    }
                }
                return Phase2Models.estimate(phase2.gnmProbs(feature, calibration))
            }
            return gnmEstimator?.estimate(exprs)
        }
        if (phase2 != null) {
            val names = phase2.blendshapeNames
            val feature = DoubleArray(104) { i ->
                val name = names[i % 52]
                val values = obs.map { (it.blendshapes[name] ?: 0f).toDouble() }
                if (i < 52) values.average() else values.max()
            }
            return Phase2Models.estimate(
                phase2.blendshapeProbs(feature, calibration),
            )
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
            confidence = (voiced.size / (audioSegmentMs / 32f)).coerceIn(0f, 1f),
        )
    }

    /**
     * Live speech segment: frames in the trailing [audioSegmentMs]
     * span ending at the last voiced frame. Null (no audio estimate)
     * unless speech is recent (last voiced <= [AUDIO_RECENCY_MS] ago),
     * sufficient (>= [AUDIO_MIN_VOICED] voiced frames) and dense
     * enough (voiced ratio >= [AUDIO_MIN_VOICED_RATIO]) — silence and
     * room tone must never be scored as an emotion.
     */
    private fun audioSegment(nowMs: Long): List<AudioFrame>? {
        val recent = audioBuf.window(nowMs, 30_000)
        val lastVoiced = recent.lastOrNull { it.voiced } ?: return null
        if (nowMs - lastVoiced.timestampMs > AUDIO_RECENCY_MS) return null
        val segment = recent.filter {
            it.timestampMs > lastVoiced.timestampMs - audioSegmentMs &&
                it.timestampMs <= lastVoiced.timestampMs
        }
        val voiced = segment.count { it.voiced }
        if (voiced < AUDIO_MIN_VOICED) return null
        if (voiced.toFloat() / segment.size < AUDIO_MIN_VOICED_RATIO) {
            return null
        }
        return segment
    }

    companion object {
        const val AUDIO_RECENCY_MS = 1200L
        const val AUDIO_MIN_VOICED = 20
        const val AUDIO_MIN_VOICED_RATIO = 0.2f
    }
}
