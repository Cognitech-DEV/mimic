package dev.cognitech.mimic.emotion

import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.exp

/**
 * Learned face classifier for the GNM GLR backend: multinomial
 * logistic regression over window mean + |peak| of the 350 free
 * expression coefficients fitted by GlrExpressionSolver.
 *
 * Weights (assets/gnm_emotion_classifier.json) trained ONLY on
 * CREMA-D actors 1001-1015 (ODbL/DbCL; attribution in NOTICE) via
 * harness/train_gnm_classifier.py. No RAVDESS (CC BY-NC-SA) data,
 * so weights are distributable with this Apache-2.0 app.
 */
class GnmLearnedEstimator(json: String) {
    private val labels: List<EmotionLabel>
    private val freeIndices: IntArray
    private val mean: DoubleArray
    private val scale: DoubleArray
    private val coef: Array<DoubleArray>
    private val intercept: DoubleArray
    // Feature column -> (free dim position, isPeak); selection baked in.
    private val featureDims: IntArray
    private val featurePeak: BooleanArray

    init {
        val o = JSONObject(json)
        labels = (0 until o.getJSONArray("labels").length())
            .map { EmotionLabel.valueOf(o.getJSONArray("labels").getString(it)) }
        freeIndices = IntArray(o.getJSONArray("freeIndices").length()) {
            o.getJSONArray("freeIndices").getInt(it)
        }
        fun arr(key: String) = DoubleArray(o.getJSONArray(key).length()) {
            o.getJSONArray(key).getDouble(it)
        }
        mean = arr("mean"); scale = arr("scale"); intercept = arr("intercept")
        coef = Array(labels.size) { r ->
            DoubleArray(o.getJSONArray("coef").getJSONArray(r).length()) {
                o.getJSONArray("coef").getJSONArray(r).getDouble(it)
            }
        }
        // selectedFeatures: indices into [mean(350), |peak|(350)] space.
        val sel = o.optJSONArray("selectedFeatures")
        val cols = if (sel != null) IntArray(sel.length()) { sel.getInt(it) }
            else IntArray(mean.size) { it }
        featureDims = IntArray(cols.size) { cols[it] % freeIndices.size }
        featurePeak = BooleanArray(cols.size) { cols[it] >= freeIndices.size }
    }

    /** [window] per-frame 383-dim coefficients, oldest first. */
    fun estimate(window: List<FloatArray>): EmotionEstimate? {
        if (window.isEmpty()) return null
        val x = DoubleArray(mean.size) { i ->
            val dim = freeIndices[featureDims[i]]
            val v = if (featurePeak[i]) {
                window.maxOf { abs(it[dim].toDouble()) }
            } else {
                window.sumOf { it[dim].toDouble() } / window.size
            }
            (v - mean[i]) / scale[i].coerceAtLeast(1e-12)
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
}
