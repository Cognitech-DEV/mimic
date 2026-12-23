package dev.cognitech.mimic.emotion

import org.json.JSONObject
import kotlin.math.exp

/**
 * Learned face classifier: multinomial logistic regression over
 * blendshape mean+peak window features (104 dims).
 *
 * Weights (assets/emotion_classifier.json) trained ONLY on CREMA-D
 * actors 1011-1015 (ODbL/DbCL; attribution in NOTICE). No RAVDESS
 * (CC BY-NC-SA) data was used, so weights are distributable with
 * this Apache-2.0 app. Multi-corpus research config (val 69.1%)
 * included RAVDESS and is therefore NOT shipped; this CREMA-D-only
 * model is the shipped approximation.
 */
class LearnedEmotionEstimator(json: String) : EmotionEstimator {
    private val labels: List<EmotionLabel>
    private val names: List<String>
    private val mean: DoubleArray
    private val scale: DoubleArray
    private val coef: Array<DoubleArray>
    private val intercept: DoubleArray

    init {
        val o = JSONObject(json)
        labels = (0 until o.getJSONArray("labels").length())
            .map { EmotionLabel.valueOf(o.getJSONArray("labels").getString(it)) }
        names = (0 until o.getJSONArray("featureNames").length())
            .map { o.getJSONArray("featureNames").getString(it) }
        fun arr(key: String) = DoubleArray(o.getJSONArray(key).length()) {
            o.getJSONArray(key).getDouble(it)
        }
        mean = arr("mean"); scale = arr("scale"); intercept = arr("intercept")
        coef = Array(labels.size) { r ->
            DoubleArray(o.getJSONArray("coef").getJSONArray(r).length()) {
                o.getJSONArray("coef").getJSONArray(r).getDouble(it)
            }
        }
    }

    override fun estimate(blendshapes: Map<String, Float>): EmotionEstimate {
        val x = DoubleArray(names.size * 2) { i ->
            val name = names[i % names.size]
            val v = if (i < names.size) blendshapes[name] ?: 0f
                    else blendshapes["$name#peak"] ?: blendshapes[name] ?: 0f
            (v - mean[i]) / scale[i].coerceAtLeast(1e-9)
        }
        val logits = DoubleArray(labels.size) { r ->
            intercept[r] + coef[r].indices.sumOf { coef[r][it] * x[it] }
        }
        val max = logits.max()
        val exps = logits.map { exp(it - max) }
        val total = exps.sum().coerceAtLeast(1e-12)
        val probs = labels.indices.associate { labels[it] to (exps[it] / total).toFloat() }
            .toMutableMap()
        probs.putIfAbsent(EmotionLabel.SURPRISE, 0f) // not in CREMA-D
        val valence = ((probs[EmotionLabel.HAPPY] ?: 0f) -
            ((probs[EmotionLabel.ANGRY] ?: 0f) + (probs[EmotionLabel.SAD] ?: 0f) +
             (probs[EmotionLabel.DISGUST] ?: 0f))).coerceIn(-1f, 1f)
        val arousal = (1f - (probs[EmotionLabel.NEUTRAL] ?: 0f) -
            0.5f * (probs[EmotionLabel.SAD] ?: 0f)).coerceIn(0f, 1f)
        return EmotionEstimate(probs, valence, arousal, probs.values.max())
    }

    override fun reset() {}
}
