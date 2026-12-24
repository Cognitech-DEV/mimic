package dev.cognitech.mimic.solver

import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * GLR landmarks -> GNM expression coefficients, ported from
 * harness/glr_expression_solver.py (same math, same ridge).
 *
 * Model: landmark vertices V(c) = T + A c (template + expression
 * basis at the 729 GLR landmark vertices; identity fixed at mean).
 * Observation: 2D GLR landmarks y in 448px ROI coords with per-point
 * variances. Fit: alternating least squares over (a) 2D similarity
 * transform (weak-perspective approximation) and (b) expression
 * coefficients c with ridge prior; tongue/iris/pupil dims locked
 * (350 free of 383). Weights = 1/(variance+1), normalized; they
 * enter the similarity solve and the coefficient right-hand side,
 * while the Gram matrix uses the unweighted precomputed Cholesky
 * (as in the harness solver).
 *
 * Warm start: coefficients and similarity params persist across
 * frames, so [solve] runs fewer ALS iterations after the first
 * frame (harness: warm 3.4 ms/frame host CPU). Call [reset] when
 * the face/backend changes.
 *
 * Asset: assets/gnm_solver.bin (~1.03 MB), generated at build time
 * by harness/make_solver_asset.py from the official SHA-pinned
 * gnm_head.npz + GLR metadata (basis subset, int16-quantized).
 * Gram + Cholesky are computed once at construction.
 *
 * Pure Kotlin, no Android deps; not thread-safe (analyzer thread).
 */
class GlrExpressionSolver private constructor(
    private val freeIndices: IntArray,
    private val template: FloatArray, // 2N interleaved x,y
    private val basis: FloatArray, // A row-major [2N][F]
    private val ridge: Double = 30.0,
) {
    val freeCount: Int get() = freeIndices.size
    private val rows: Int get() = template.size // 2N
    private val chol: Array<DoubleArray> // lower-triangular F x F

    // Warm-start state.
    private var coeffs = DoubleArray(freeIndices.size)
    private var sim = doubleArrayOf(800.0, 0.0, 224.0, 224.0) // a,b,tx,ty
    private var warmed = false

    init {
        val f = freeCount
        // Gram G = A^T A + ridge I (double accumulation).
        val g = Array(f) { DoubleArray(f) }
        for (r in 0 until rows) {
            val off = r * f
            for (i in 0 until f) {
                val ai = basis[off + i].toDouble()
                if (ai == 0.0) continue
                val gi = g[i]
                for (j in i until f) gi[j] += ai * basis[off + j]
            }
        }
        for (i in 0 until f) {
            g[i][i] += ridge
            for (j in 0 until i) g[i][j] = g[j][i]
        }
        // Cholesky.
        chol = Array(f) { DoubleArray(f) }
        for (i in 0 until f) {
            for (j in 0..i) {
                var s = g[i][j]
                for (k in 0 until j) s -= chol[i][k] * chol[j][k]
                chol[i][j] = if (i == j) sqrt(s) else s / chol[j][j]
            }
        }
    }

    fun reset() {
        coeffs = DoubleArray(freeCount)
        sim = doubleArrayOf(800.0, 0.0, 224.0, 224.0)
        warmed = false
    }

    /**
     * Fit one frame. [landmarksPx] interleaved x,y in 448px ROI
     * coords (2N), [variances] per landmark (N). Returns full
     * 383-dim coefficients (locked dims 0) and mean reprojection
     * error in px. [iters] defaults to 4 cold / 2 warm.
     */
    fun solve(
        landmarksPx: FloatArray,
        variances: FloatArray,
        iters: Int = if (warmed) 2 else 4,
    ): Pair<FloatArray, Float> {
        val n = rows / 2
        val f = freeCount
        val w = DoubleArray(n)
        var wMean = 0.0
        for (i in 0 until n) {
            w[i] = 1.0 / (variances[i].toDouble() + 1.0)
            wMean += w[i]
        }
        wMean /= n
        for (i in 0 until n) w[i] /= wMean

        val v = DoubleArray(rows)
        repeat(iters) {
            // V = template + A c
            for (r in 0 until rows) {
                var s = template[r].toDouble()
                val off = r * f
                for (i in 0 until f) s += basis[off + i] * coeffs[i]
                v[r] = s
            }
            solveSimilarity(v, landmarksPx, w)
            val (a, b, tx, ty) = sim
            val scale2 = a * a + b * b
            // resid = R^-1 (y - t) - template, weighted; rhs = A^T (resid*w)
            val rhs = DoubleArray(f)
            for (i in 0 until n) {
                val dx = landmarksPx[2 * i] - tx
                val dy = landmarksPx[2 * i + 1] - ty
                val mx = (a * dx + b * dy) / scale2 - template[2 * i]
                val my = (-b * dx + a * dy) / scale2 - template[2 * i + 1]
                val wx = mx * w[i]
                val wy = my * w[i]
                val offX = (2 * i) * f
                val offY = (2 * i + 1) * f
                for (j in 0 until f) {
                    rhs[j] += basis[offX + j] * wx + basis[offY + j] * wy
                }
            }
            coeffs = cholSolve(rhs)
        }
        warmed = true

        // Reprojection error.
        val (a, b, tx, ty) = sim
        var err = 0.0
        for (i in 0 until n) {
            var vx = template[2 * i].toDouble()
            var vy = template[2 * i + 1].toDouble()
            val offX = (2 * i) * f
            val offY = (2 * i + 1) * f
            for (j in 0 until f) {
                vx += basis[offX + j] * coeffs[j]
                vy += basis[offY + j] * coeffs[j]
            }
            val px = a * vx - b * vy + tx - landmarksPx[2 * i]
            val py = b * vx + a * vy + ty - landmarksPx[2 * i + 1]
            err += sqrt(px * px + py * py)
        }
        val full = FloatArray(383)
        for (i in 0 until f) full[freeIndices[i]] = coeffs[i].toFloat()
        return full to (err / n).toFloat()
    }

    /** Weighted least squares for [a,b,tx,ty]: y ~= [x -y 1 0; y x 0 1] T. */
    private fun solveSimilarity(v: DoubleArray, y: FloatArray, w: DoubleArray) {
        val n = rows / 2
        val m = Array(4) { DoubleArray(4) }
        val rhs = DoubleArray(4)
        for (i in 0 until n) {
            val x = v[2 * i]
            val yy = v[2 * i + 1]
            val wi = w[i]
            // Row X: [x, -yy, 1, 0] -> yx ; Row Y: [yy, x, 0, 1] -> yy_obs
            val rx = doubleArrayOf(x, -yy, 1.0, 0.0)
            val ry = doubleArrayOf(yy, x, 0.0, 1.0)
            for (p in 0 until 4) {
                for (q in 0 until 4) m[p][q] += wi * (rx[p] * rx[q] + ry[p] * ry[q])
                rhs[p] += wi * (rx[p] * y[2 * i] + ry[p] * y[2 * i + 1])
            }
        }
        // Gaussian elimination with partial pivoting.
        val aug = Array(4) { p -> DoubleArray(5) { q -> if (q < 4) m[p][q] else rhs[p] } }
        for (col in 0 until 4) {
            var piv = col
            for (r in col + 1 until 4) {
                if (kotlin.math.abs(aug[r][col]) > kotlin.math.abs(aug[piv][col])) piv = r
            }
            val tmp = aug[col]; aug[col] = aug[piv]; aug[piv] = tmp
            for (r in col + 1 until 4) {
                val factor = aug[r][col] / aug[col][col]
                for (q in col until 5) aug[r][q] -= factor * aug[col][q]
            }
        }
        val t = DoubleArray(4)
        for (r in 3 downTo 0) {
            var s = aug[r][4]
            for (q in r + 1 until 4) s -= aug[r][q] * t[q]
            t[r] = s / aug[r][r]
        }
        sim = t
    }

    private fun cholSolve(rhs: DoubleArray): DoubleArray {
        val f = freeCount
        val z = DoubleArray(f)
        for (i in 0 until f) {
            var s = rhs[i]
            for (k in 0 until i) s -= chol[i][k] * z[k]
            z[i] = s / chol[i][i]
        }
        val c = DoubleArray(f)
        for (i in f - 1 downTo 0) {
            var s = z[i]
            for (k in i + 1 until f) s -= chol[k][i] * c[k]
            c[i] = s / chol[i][i]
        }
        return c
    }

    companion object {
        /** Parse assets/gnm_solver.bin (see harness/make_solver_asset.py). */
        fun fromAsset(input: InputStream): GlrExpressionSolver {
            val bytes = input.readBytes()
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4).also { buf.get(it) }
            require(String(magic) == "MGS1") { "bad solver asset magic" }
            val f = buf.int
            val n = buf.int
            val free = IntArray(f) { buf.short.toInt() }
            val template = FloatArray(2 * n) { buf.float }
            val scale = FloatArray(f) { buf.float }
            val basis = FloatArray(2 * n * f)
            for (r in 0 until 2 * n) {
                val off = r * f
                for (j in 0 until f) basis[off + j] = buf.short * scale[j]
            }
            return GlrExpressionSolver(free, template, basis)
        }
    }
}
