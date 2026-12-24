package dev.cognitech.mimic.base

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin frame feature extraction for the audio base layer:
 * energy VAD, autocorrelation F0, spectral centroid, MFCC 1..12.
 * Frame 512 samples @16 kHz (32 ms), hop 512. No Android deps so it
 * is unit-testable and reusable by any app on the base.
 */
object AudioFeatures {
    const val SAMPLE_RATE = 16000
    const val FRAME = 512

    fun extract(
        samples: FloatArray,
        timestampMs: Long,
        noiseFloorDb: Float,
        timing: SignalTiming? = null,
    ): AudioFrame {
        val rms = sqrt(samples.sumOf { (it * it).toDouble() } / samples.size).toFloat()
        val db = 20f * log10(rms.coerceAtLeast(1e-6f))
        val voiced = db > noiseFloorDb + 12f && rms > 0.003f
        val mag = magnitudeSpectrum(samples)
        val centroid = spectralCentroid(mag)
        val f0 = if (voiced) autocorrelationF0(samples) else 0f
        return AudioFrame(
            timestampMs = timestampMs,
            voiced = voiced,
            logF0 = if (f0 > 0f) ln(f0) else 0f,
            logEnergy = ln(rms.coerceAtLeast(1e-6f)),
            spectralCentroidHz = centroid,
            spectralRolloffHz = spectralRolloff(mag),
            zeroCrossingRate = zeroCrossingRate(samples),
            mfcc = mfcc(mag),
            quality = ((db - noiseFloorDb) / 30f).coerceIn(0f, 1f),
            timing = timing,
        )
    }

    /** Adaptive noise floor: slow EMA of quiet-frame level. */
    class NoiseFloor {
        var db: Float = -60f
            private set
        fun update(samples: FloatArray) {
            val rms = sqrt(samples.sumOf { (it * it).toDouble() } / samples.size).toFloat()
            val level = 20f * log10(rms.coerceAtLeast(1e-6f))
            // Fall fast toward quiet, rise slowly so speech does not lift it.
            db = if (level < db) db + 0.3f * (level - db) else db + 0.005f * (level - db)
        }
    }

    internal fun magnitudeSpectrum(samples: FloatArray): FloatArray {
        val n = FRAME
        val re = FloatArray(n); val im = FloatArray(n)
        for (i in 0 until minOf(n, samples.size)) {
            val w = 0.5f - 0.5f * cos(2.0 * PI * i / (n - 1)).toFloat() // Hann
            re[i] = samples[i] * w
        }
        fft(re, im)
        return FloatArray(n / 2) { sqrt(re[it] * re[it] + im[it] * im[it]) }
    }

    private fun fft(re: FloatArray, im: FloatArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j or bit
            if (i < j) {
                re[i] = re[j].also { re[j] = re[i] }
                im[i] = im[j].also { im[j] = im[i] }
            }
        }
        var len = 2
        while (len <= n) {
            val ang = -2.0 * PI / len
            val wr = cos(ang).toFloat(); val wi = sin(ang).toFloat()
            for (i in 0 until n step len) {
                var cwr = 1f; var cwi = 0f
                for (k in 0 until len / 2) {
                    val ur = re[i + k]; val ui = im[i + k]
                    val vr = re[i + k + len / 2] * cwr - im[i + k + len / 2] * cwi
                    val vi = re[i + k + len / 2] * cwi + im[i + k + len / 2] * cwr
                    re[i + k] = ur + vr; im[i + k] = ui + vi
                    re[i + k + len / 2] = ur - vr; im[i + k + len / 2] = ui - vi
                    val nwr = cwr * wr - cwi * wi; cwi = cwr * wi + cwi * wr; cwr = nwr
                }
            }
            len = len shl 1
        }
    }

    private fun spectralCentroid(mag: FloatArray): Float {
        var num = 0.0; var den = 0.0
        for (i in mag.indices) {
            val f = i.toDouble() * SAMPLE_RATE / FRAME
            num += f * mag[i]; den += mag[i]
        }
        return if (den > 0) (num / den).toFloat() else 0f
    }

    private fun spectralRolloff(mag: FloatArray): Float {
        val total = mag.sumOf { it.toDouble() }
        if (total <= 0) return 0f
        var acc = 0.0
        for (i in mag.indices) {
            acc += mag[i]
            if (acc >= 0.85 * total) return i.toFloat() * SAMPLE_RATE / FRAME
        }
        return SAMPLE_RATE / 2f
    }

    private fun zeroCrossingRate(samples: FloatArray): Float {
        if (samples.size < 2) return 0f
        var crossings = 0
        for (i in 1 until samples.size) {
            if ((samples[i] >= 0f) != (samples[i - 1] >= 0f)) crossings++
        }
        return crossings.toFloat() / (samples.size - 1)
    }

    /** F0 via normalized autocorrelation, 60..500 Hz. */
    internal fun autocorrelationF0(samples: FloatArray): Float {
        val minLag = SAMPLE_RATE / 500; val maxLag = SAMPLE_RATE / 60
        var bestLag = -1; var best = 0f
        var energy = 0f
        for (s in samples) energy += s * s
        if (energy <= 0f) return 0f
        for (lag in minLag..minOf(maxLag, samples.size - 1)) {
            var corr = 0f
            for (i in 0 until samples.size - lag) corr += samples[i] * samples[i + lag]
            val norm = corr / energy
            if (norm > best) { best = norm; bestLag = lag }
        }
        return if (best > 0.3f && bestLag > 0) SAMPLE_RATE.toFloat() / bestLag else 0f
    }

    private val melFilters: Array<FloatArray> by lazy { buildMelFilters(26) }

    internal fun mfcc(mag: FloatArray): FloatArray {
        val energies = FloatArray(melFilters.size) { f ->
            var e = 0f
            val filter = melFilters[f]
            for (i in mag.indices) e += filter[i] * mag[i] * mag[i]
            ln(e.coerceAtLeast(1e-10f))
        }
        return FloatArray(12) { c ->
            var sum = 0f
            for (f in energies.indices) {
                sum += energies[f] * cos(PI * (c + 1) * (f + 0.5) / energies.size).toFloat()
            }
            sum
        }
    }

    private fun buildMelFilters(count: Int): Array<FloatArray> {
        fun hzToMel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun melToHz(mel: Double) = 700.0 * (Math.pow(10.0, mel / 2595.0) - 1.0)
        val low = hzToMel(80.0); val high = hzToMel(7600.0)
        val points = DoubleArray(count + 2) { melToHz(low + (high - low) * it / (count + 1)) }
        val bins = FRAME / 2
        return Array(count) { f ->
            FloatArray(bins) { i ->
                val hz = i.toDouble() * SAMPLE_RATE / FRAME
                val (l, c, r) = Triple(points[f], points[f + 1], points[f + 2])
                when {
                    hz <= l || hz >= r -> 0f
                    hz <= c -> ((hz - l) / (c - l)).toFloat()
                    else -> ((r - hz) / (r - c)).toFloat()
                }
            }
        }
    }
}
