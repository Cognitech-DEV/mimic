package dev.cognitech.mimic.emotion

import dev.cognitech.mimic.base.AudioFrame
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * 33-dim audio segment statistics: log-F0 median/std/ratio, log-RMS,
 * centroid, rolloff and ZCR mean/std/p90-p10, MFCC 1..12 means,
 * MFCC 1..4 stds, duration, voiced ratio, over the live speech
 * segment (WindowedEmotionEngine.audioSegment).
 *
 * This estimator IS the training estimator for the shipped audio
 * model (harness/app_audio_features.py is its exact port; the audio
 * logreg is trained on CREMA-D through it). Live-bias fix
 * 2026-12-24: previously the model was trained on librosa whole-clip
 * features (MFCC scale, duration, voiced-ratio definitions all
 * differ) while live input came from this estimator over a blind
 * trailing window, which collapsed live predictions to FEAR.
 */
object AudioWindowFeatures {
    fun compute(frames: List<AudioFrame>): DoubleArray? {
        if (frames.size < 8) return null
        val voiced = frames.filter { it.voiced }
        val f0 = voiced.filter { it.logF0 > 0f }.map { exp(it.logF0.toDouble()) }
            .ifEmpty { listOf(120.0) }
        val logRms = frames.map { it.logEnergy.toDouble() }
        val cent = frames.map { it.spectralCentroidHz / 1000.0 }
        val roll = frames.map { it.spectralRolloffHz / 1000.0 }
        val zcr = frames.map { it.zeroCrossingRate.toDouble() }

        fun mean(xs: List<Double>) = xs.average()
        fun std(xs: List<Double>): Double {
            val m = mean(xs)
            return sqrt(xs.sumOf { (it - m) * (it - m) } / xs.size)
        }
        fun pct(xs: List<Double>, q: Double): Double {
            val s = xs.sorted()
            val pos = q * (s.size - 1)
            val lo = pos.toInt().coerceIn(0, s.size - 1)
            val hi = (lo + 1).coerceAtMost(s.size - 1)
            return s[lo] + (s[hi] - s[lo]) * (pos - lo)
        }
        fun stats(xs: List<Double>) =
            listOf(mean(xs), std(xs), pct(xs, 0.9) - pct(xs, 0.1))

        val out = mutableListOf<Double>()
        out += ln(pct(f0, 0.5) + 1)
        out += std(f0.map { ln(it + 1) })
        out += pct(f0, 0.9) / maxOf(pct(f0, 0.1), 1.0)
        out += stats(logRms)
        out += stats(cent)
        out += stats(roll)
        out += stats(zcr)
        for (c in 0 until 12) out += mean(frames.map { it.mfcc[c].toDouble() })
        for (c in 0 until 4) out += std(frames.map { it.mfcc[c].toDouble() })
        out += frames.size * 0.032
        out += voiced.size.toDouble() / frames.size
        check(out.size == 33) { "audio feature dim ${out.size} != 33" }
        return out.toDoubleArray()
    }
}
