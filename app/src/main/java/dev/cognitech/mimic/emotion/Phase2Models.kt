package dev.cognitech.mimic.emotion

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.exp
import kotlin.math.sqrt

/**
 * Phase-2 pair-1 main config shipped in-app (results/phase2-pair1/):
 * GNM + blendshape HistGradientBoosting face models and audio
 * logistic regression, trained ONLY on CREMA-D actors 1001-1080
 * (ODbL/DbCL; attribution in NOTICE). No RAVDESS data, so weights
 * are distributable with this Apache-2.0 app. Reported fused val
 * (actors 1081-1091, frozen): GNM 76.1%, blendshape 74.3%,
 * audio-only 51.1%, late log-linear fusion w=0.5.
 *
 * Asset `phase2_models.bin` is written by
 * harness/export_phase2_models.py; exported tree traversal was
 * verified bit-exact against sklearn on the validation pool
 * (max probability diff 0.0). Format (little-endian): magic "MIM2",
 * version, blendshape names, then GNM and blendshape HGB sections
 * (selected features, population neutral-calibration defaults,
 * baseline, per-class trees), then the audio section.
 */
class Phase2Models(bytes: ByteArray) {
    val blendshapeNames: List<String>
    private val gnm: HgbSection
    private val blendshape: HgbSection
    private val audio: AudioSection

    init {
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = ByteArray(4).also { buf.get(it) }
        require(String(magic) == "MIM2") { "bad phase2 asset magic" }
        require(buf.int == 1) { "unsupported phase2 asset version" }
        blendshapeNames = List(buf.int) {
            val n = buf.get().toInt()
            String(ByteArray(n).also { b -> buf.get(b) })
        }
        gnm = readHgb(buf)
        blendshape = readHgb(buf)
        val dim = buf.int
        audio = AudioSection(
            dim = dim,
            neutralMean = readF32(buf), neutralStd = readF32(buf),
            glob = readF32(buf), scalerMean = readF32(buf),
            scalerScale = readF32(buf), coef = readF32(buf),
            intercept = readF32(buf),
        )
    }

    private class Node(
        val feature: Int, val threshold: Float, val left: Int,
        val right: Int, val value: Float, val flags: Int,
    )

    private class HgbSection(
        val dim: Int, val selected: IntArray,
        val neutralMean: FloatArray, val neutralStd: FloatArray,
        val glob: FloatArray, val baseline: FloatArray,
        /** [class][iteration] nodes; class order = LABELS. */
        val trees: Array<Array<Array<Node>>>,
    )

    private class AudioSection(
        val dim: Int, val neutralMean: FloatArray,
        val neutralStd: FloatArray, val glob: FloatArray,
        val scalerMean: FloatArray, val scalerScale: FloatArray,
        val coef: FloatArray, val intercept: FloatArray,
    )

    private fun readF32(buf: ByteBuffer): FloatArray =
        FloatArray(buf.int) { buf.float }

    private fun readHgb(buf: ByteBuffer): HgbSection {
        val dim = buf.int
        val selCount = buf.int
        buf.int // neutral-mean length (redundant with array prefix)
        val selected = IntArray(selCount) { buf.short.toInt() }
        val neutralMean = readF32(buf)
        val neutralStd = readF32(buf)
        val glob = readF32(buf)
        val baseline = readF32(buf)
        val iterations = buf.int
        val trees = Array(LABELS.size) {
            Array(iterations) {
                Array(buf.int) {
                    Node(
                        feature = buf.short.toInt(), threshold = buf.float,
                        left = buf.short.toInt(), right = buf.short.toInt(),
                        value = buf.float, flags = buf.get().toInt(),
                    )
                }
            }
        }
        return HgbSection(dim, selected, neutralMean, neutralStd, glob,
            baseline, trees)
    }

    /** Population calibration defaults shipped in the asset. */
    fun defaultCalibration(): CalibrationProfile = CalibrationProfile(
        gnmNeutralMean = gnm.neutralMean.copyOf(),
        gnmNeutralStd = gnm.neutralStd.copyOf(),
        blendshapeNeutralMean = blendshape.neutralMean.copyOf(),
        audioNeutralMean = audio.neutralMean.copyOf(),
        audioNeutralStd = audio.neutralStd.copyOf(),
        enrolled = false,
    )

    private fun hgbProbs(section: HgbSection, selectedInput: DoubleArray): DoubleArray {
        val raw = DoubleArray(LABELS.size) { section.baseline[it].toDouble() }
        for (c in LABELS.indices) {
            for (tree in section.trees[c]) {
                var idx = 0
                while (true) {
                    val node = tree[idx]
                    if (node.flags and 1 != 0) {
                        raw[c] += node.value
                        break
                    }
                    val v = selectedInput[node.feature]
                    idx = if (v.isNaN()) {
                        if (node.flags and 2 != 0) node.left else node.right
                    } else if (v <= node.threshold) node.left else node.right
                }
            }
        }
        val max = raw.max()
        val exps = DoubleArray(raw.size) { exp(raw[it] - max) }
        val total = exps.sum().coerceAtLeast(1e-12)
        return DoubleArray(raw.size) { exps[it] / total }
    }

    /** GNM: [feature] = mean(383) + |peak|(383) expression coefficients. */
    fun gnmProbs(feature: DoubleArray, cal: CalibrationProfile): DoubleArray {
        val x = feature.copyOf()
        val mean = cal.gnmNeutralMean ?: gnm.neutralMean
        for (i in mean.indices) x[i] -= mean[i]
        val std = cal.gnmNeutralStd ?: gnm.neutralStd
        for (i in x.indices) {
            val g = gnm.glob[i].toDouble()
            val denom = sqrt(0.5 * std[i].toDouble() * std[i] + 0.5 * g * g) + 1e-9
            x[i] = x[i] / denom * g
        }
        return hgbProbs(gnm, DoubleArray(gnm.selected.size) { x[gnm.selected[it]] })
    }

    /** Blendshape: [feature] = mean(52) + peak(52), names order as asset. */
    fun blendshapeProbs(feature: DoubleArray, cal: CalibrationProfile): DoubleArray {
        val x = feature.copyOf()
        val mean = cal.blendshapeNeutralMean ?: blendshape.neutralMean
        for (i in mean.indices) x[i] -= mean[i]
        return hgbProbs(
            blendshape,
            DoubleArray(blendshape.selected.size) { x[blendshape.selected[it]] },
        )
    }

    /** Audio: [feature] = 33-dim clip statistics (see AudioWindowFeatures). */
    fun audioProbs(feature: DoubleArray, cal: CalibrationProfile): DoubleArray {
        val mean = cal.audioNeutralMean ?: audio.neutralMean
        val std = cal.audioNeutralStd ?: audio.neutralStd
        val x = DoubleArray(audio.dim) { i ->
            val g = audio.glob[i].toDouble()
            val denom = sqrt(0.5 * std[i].toDouble() * std[i] + 0.5 * g * g) + 1e-9
            (feature[i] - mean[i]) / denom * g
        }
        return audioTransformedProbs(x)
    }

    // Transformed-space entry points (consistency fixture / tests).
    fun gnmSelectedProbs(selectedInput: DoubleArray): DoubleArray =
        hgbProbs(gnm, selectedInput)

    fun blendshapeSelectedProbs(selectedInput: DoubleArray): DoubleArray =
        hgbProbs(blendshape, selectedInput)

    fun audioTransformedProbs(transformed: DoubleArray): DoubleArray {
        val logits = DoubleArray(LABELS.size) { c ->
            var s = audio.intercept[c].toDouble()
            for (i in 0 until audio.dim) {
                val z = (transformed[i] - audio.scalerMean[i]) /
                    audio.scalerScale[i].toDouble().coerceAtLeast(1e-12)
                s += audio.coef[c * audio.dim + i] * z
            }
            s
        }
        val max = logits.max()
        val exps = DoubleArray(logits.size) { exp(logits[it] - max) }
        val total = exps.sum().coerceAtLeast(1e-12)
        return DoubleArray(logits.size) { exps[it] / total }
    }

    companion object {
        /** Asset label order (CREMA-D has no SURPRISE). */
        val LABELS = listOf(
            EmotionLabel.ANGRY, EmotionLabel.DISGUST, EmotionLabel.FEAR,
            EmotionLabel.HAPPY, EmotionLabel.NEUTRAL, EmotionLabel.SAD,
        )

        fun estimate(probs: DoubleArray, confidenceScale: Float = 1f): EmotionEstimate {
            val map = LABELS.indices.associate { LABELS[it] to probs[it].toFloat() }
                .toMutableMap()
            map[EmotionLabel.SURPRISE] = 0f
            val valence = ((map[EmotionLabel.HAPPY] ?: 0f) -
                ((map[EmotionLabel.ANGRY] ?: 0f) + (map[EmotionLabel.SAD] ?: 0f) +
                    (map[EmotionLabel.DISGUST] ?: 0f))).coerceIn(-1f, 1f)
            val arousal = (1f - (map[EmotionLabel.NEUTRAL] ?: 0f) -
                0.5f * (map[EmotionLabel.SAD] ?: 0f)).coerceIn(0f, 1f)
            return EmotionEstimate(
                map, valence, arousal,
                (probs.max().toFloat() * confidenceScale).coerceIn(0f, 1f),
            )
        }
    }
}

/**
 * Per-user neutral calibration (enrollment assumption of the phase-2
 * protocol). Null fields fall back to population defaults in the
 * asset. Stored on-device only; normalization baseline, never
 * identification.
 */
data class CalibrationProfile(
    val gnmNeutralMean: FloatArray? = null,
    val gnmNeutralStd: FloatArray? = null,
    val blendshapeNeutralMean: FloatArray? = null,
    val audioNeutralMean: FloatArray? = null,
    val audioNeutralStd: FloatArray? = null,
    val enrolled: Boolean = false,
) {
    fun encode(): ByteArray {
        val fields = listOf(
            gnmNeutralMean, gnmNeutralStd, blendshapeNeutralMean,
            audioNeutralMean, audioNeutralStd,
        )
        var size = 4 + 1
        for (f in fields) size += 4 + (f?.size ?: 0) * 4
        val buf = ByteBuffer.allocate(size).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("MIMC".toByteArray())
        buf.put(if (enrolled) 1 else 0)
        for (f in fields) {
            buf.putInt(f?.size ?: -1)
            f?.forEach { buf.putFloat(it) }
        }
        return buf.array()
    }

    companion object {
        fun decode(bytes: ByteArray): CalibrationProfile? = runCatching {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4).also { buf.get(it) }
            require(String(magic) == "MIMC")
            val enrolled = buf.get().toInt() != 0
            fun field(): FloatArray? {
                val n = buf.int
                return if (n < 0) null else FloatArray(n) { buf.float }
            }
            CalibrationProfile(field(), field(), field(), field(), field(), enrolled)
        }.getOrNull()
    }
}
