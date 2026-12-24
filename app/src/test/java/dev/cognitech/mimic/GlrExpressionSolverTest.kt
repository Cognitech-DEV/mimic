package dev.cognitech.mimic

import dev.cognitech.mimic.solver.GlrExpressionSolver
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class GlrExpressionSolverTest {
    // Synthetic asset: F=2 free dims (indices 5, 9), N=4 landmarks.
    private val template = floatArrayOf(
        -0.2f, -0.2f, 0.2f, -0.2f, -0.2f, 0.2f, 0.2f, 0.2f,
    )
    // A rows [2N][F]: dim0 moves x of top points, dim1 moves y of bottom.
    private val basis = floatArrayOf(
        0.01f, 0f, 0f, 0f, 0.01f, 0f, 0f, 0f,
        0f, 0f, 0f, 0.01f, 0f, 0f, 0f, 0.01f,
    )

    private fun asset(): ByteArray {
        val f = 2
        val n = 4
        val buf = ByteBuffer.allocate(4 + 8 + 2 * f + 4 * 2 * n + 4 * f + 2 * 2 * n * f)
            .order(ByteOrder.LITTLE_ENDIAN)
        buf.put("MGS1".toByteArray())
        buf.putInt(f); buf.putInt(n)
        buf.putShort(5); buf.putShort(9)
        template.forEach { buf.putFloat(it) }
        val scale = floatArrayOf(0.01f / 32767f, 0.01f / 32767f)
        scale.forEach { buf.putFloat(it) }
        basis.forEachIndexed { i, v -> buf.putShort((v / scale[i % f]).toInt().toShort()) }
        return buf.array()
    }

    @Test
    fun recoversSimilarityAndCoefficients() {
        val solver = GlrExpressionSolver.fromAsset(ByteArrayInputStream(asset()))
        assertEquals(2, solver.freeCount)
        // Ground truth: a=800,b=0,t=(224,224), c=(2, -1) (ridge shrinks).
        val c = doubleArrayOf(2.0, -1.0)
        val y = FloatArray(8)
        for (r in 0 until 8) {
            val v = template[r] + basis[r * 2] * c[0] + basis[r * 2 + 1] * c[1]
            y[r] = (800.0 * v + 224.0).toFloat()
        }
        val (full, reproj) = solver.solve(y, FloatArray(4) { 1f })
        assertEquals(383, full.size)
        assertTrue("reproj=$reproj", reproj < 20f)
        assertTrue("dim5=${full[5]}", full[5] > 0f)
        assertTrue("dim9=${full[9]}", full[9] < 0f)
        // Locked dims stay zero.
        assertEquals(0f, full[0])
        assertEquals(0f, full[382])
        // Warm start: second solve of same frame stays consistent.
        val (full2, reproj2) = solver.solve(y, FloatArray(4) { 1f })
        assertTrue(abs(full2[5] - full[5]) < abs(full[5]) * 0.5f + 1e-6f)
        assertTrue(reproj2 < 20f)
    }
}
