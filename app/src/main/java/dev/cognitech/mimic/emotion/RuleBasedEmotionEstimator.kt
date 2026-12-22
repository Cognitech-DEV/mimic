package dev.cognitech.mimic.emotion

import kotlin.math.exp

/**
 * Transparent baseline estimator: hand-weighted combinations of
 * blendshape scores (FACS-inspired), softmax-normalized, with temporal
 * smoothing. This is a replaceable baseline behind [EmotionEstimator];
 * a learned model can be swapped in without touching consumers.
 */
class RuleBasedEmotionEstimator(
    private val smoothing: Float = 0.35f,
) : EmotionEstimator {

    private var smoothed: MutableMap<EmotionLabel, Float>? = null

    override fun estimate(blendshapes: Map<String, Float>): EmotionEstimate {
        fun s(name: String): Float = blendshapes[name] ?: 0f
        fun pair(left: String, right: String): Float = (s(left) + s(right)) / 2f

        val smile = pair("mouthSmileLeft", "mouthSmileRight")
        val frown = pair("mouthFrownLeft", "mouthFrownRight")
        val browDown = pair("browDownLeft", "browDownRight")
        val browInnerUp = s("browInnerUp")
        val browOuterUp = pair("browOuterUpLeft", "browOuterUpRight")
        val eyeWide = pair("eyeWideLeft", "eyeWideRight")
        val noseSneer = pair("noseSneerLeft", "noseSneerRight")
        val jawOpen = s("jawOpen")
        val mouthPress = pair("mouthPressLeft", "mouthPressRight")
        val cheekSquint = pair("cheekSquintLeft", "cheekSquintRight")

        val raw = mapOf(
            EmotionLabel.HAPPY to 2.2f * smile + 0.8f * cheekSquint - 0.6f * browDown,
            EmotionLabel.SAD to 1.8f * frown + 1.4f * browInnerUp - 0.8f * smile,
            EmotionLabel.ANGRY to 2.0f * browDown + 1.2f * mouthPress + 0.6f * noseSneer,
            EmotionLabel.FEAR to 1.6f * eyeWide + 1.2f * browInnerUp + 0.8f * jawOpen,
            EmotionLabel.SURPRISE to 1.6f * browOuterUp + 1.2f * jawOpen + 0.8f * eyeWide,
            EmotionLabel.DISGUST to 2.2f * noseSneer + 0.8f * browDown,
        )
        val activation = raw.values.maxOrNull() ?: 0f
        val scores = raw.toMutableMap()
        scores[EmotionLabel.NEUTRAL] = 1.1f - activation

        val max = scores.values.maxOrNull() ?: 0f
        val exps = scores.mapValues { exp((it.value - max).toDouble()).toFloat() }
        val total = exps.values.sum().coerceAtLeast(1e-6f)
        val probabilities = exps.mapValues { it.value / total }

        val prev = smoothed
        val result: Map<EmotionLabel, Float> = if (prev == null) {
            probabilities
        } else {
            EmotionLabel.entries.associateWith { label ->
                val p = probabilities[label] ?: 0f
                val old = prev[label] ?: 0f
                old + smoothing * (p - old)
            }
        }
        smoothed = result.toMutableMap()

        val valence = (result[EmotionLabel.HAPPY] ?: 0f) -
            ((result[EmotionLabel.SAD] ?: 0f) + (result[EmotionLabel.ANGRY] ?: 0f) +
                (result[EmotionLabel.FEAR] ?: 0f) + (result[EmotionLabel.DISGUST] ?: 0f))
        val arousal = (1f - (result[EmotionLabel.NEUTRAL] ?: 0f) -
            0.5f * (result[EmotionLabel.SAD] ?: 0f)).coerceIn(0f, 1f)
        val confidence = activation.coerceIn(0f, 1.5f) / 1.5f

        return EmotionEstimate(
            probabilities = result,
            valence = valence.coerceIn(-1f, 1f),
            arousal = arousal,
            confidence = confidence,
        )
    }

    override fun reset() {
        smoothed = null
    }
}
