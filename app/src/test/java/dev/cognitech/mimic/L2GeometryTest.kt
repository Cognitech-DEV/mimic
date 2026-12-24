package dev.cognitech.mimic

import dev.cognitech.mimic.base.ClockOffsetEstimator
import dev.cognitech.mimic.l2.SignalHeader
import dev.cognitech.mimic.l2.canonicalize
import dev.cognitech.mimic.l2.contours
import dev.cognitech.mimic.l2.delaunay
import dev.cognitech.mimic.l2.convexHull
import dev.cognitech.mimic.l2.faceBoundary
import dev.cognitech.mimic.l2.gaze
import dev.cognitech.mimic.l2.headPose
import dev.cognitech.mimic.l2.strain
import dev.cognitech.mimic.l2.symmetry
import dev.cognitech.mimic.l2.voronoi
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class L2GeometryTest {
    private val header = SignalHeader(null, 1f, "test")

    /** Grid of points in image space. */
    private fun grid(n: Int = 10): FloatArray {
        val out = FloatArray(n * n * 3)
        var k = 0
        for (y in 0 until n) for (x in 0 until n) {
            out[k++] = 0.2f + 0.6f * x / (n - 1)
            out[k++] = 0.2f + 0.6f * y / (n - 1)
            out[k++] = 0f
        }
        return out
    }

    @Test
    fun canonicalIsCenteredUnitRmsAndInvertible() {
        val lm = grid()
        val c = canonicalize(lm, header)
        var mx = 0f; var my = 0f; var rms = 0f
        for (i in 0 until c.count) {
            mx += c.xy[i * 2]; my += c.xy[i * 2 + 1]
            rms += c.xy[i * 2] * c.xy[i * 2] + c.xy[i * 2 + 1] * c.xy[i * 2 + 1]
        }
        assertEquals(0f, mx / c.count, 1e-5f)
        assertEquals(0f, my / c.count, 1e-5f)
        assertEquals(1f, kotlin.math.sqrt(rms / c.count), 1e-5f)
        val x = c.transform.toImageX(c.xy[0], c.xy[1])
        val y = c.transform.toImageY(c.xy[0], c.xy[1])
        assertEquals(lm[0], x, 1e-5f)
        assertEquals(lm[1], y, 1e-5f)
    }

    @Test
    fun voronoiCellsStayInsideFaceBoundary() {
        val c = canonicalize(grid(), header)
        val v = voronoi(c)
        val b = faceBoundary(c)
        val minX = (0 until b.size / 2).minOf { b[it * 2] } - 1e-4f
        val maxX = (0 until b.size / 2).maxOf { b[it * 2] } + 1e-4f
        val minY = (0 until b.size / 2).minOf { b[it * 2 + 1] } - 1e-4f
        val maxY = (0 until b.size / 2).maxOf { b[it * 2 + 1] } + 1e-4f
        var nonEmpty = 0
        for (cell in v.cells) {
            if (cell.isNotEmpty()) nonEmpty++
            for (i in 0 until cell.size / 2) {
                assertTrue(cell[i * 2] in minX..maxX)
                assertTrue(cell[i * 2 + 1] in minY..maxY)
            }
        }
        assertTrue("most cells non-empty", nonEmpty > c.count / 2)
    }

    @Test
    fun glr729BoundaryIsHullNotMediaPipeFaceOval() {
        // 729 points on a circle: face-oval indices would produce a
        // 36-point polygon through arbitrary GLR points; the boundary
        // must be the convex hull instead.
        val lm = FloatArray(729 * 3)
        for (i in 0 until 729) {
            val a = 2.0 * Math.PI * i / 729
            lm[i * 3] = 0.5f + 0.4f * kotlin.math.cos(a).toFloat()
            lm[i * 3 + 1] = 0.5f + 0.4f * kotlin.math.sin(a).toFloat()
        }
        val c = canonicalize(lm, header)
        val b = faceBoundary(c)
        assertEquals(convexHull(c.xy).size * 2, b.size)
        assertTrue(b.size > 36 * 2)
    }

    @Test
    fun glrGazeUsesEyeballRingCentroids() {
        val lm = FloatArray(729 * 3) { 0.5f }
        for (i in 291 until 299) { lm[i * 3] = 0.4f; lm[i * 3 + 1] = 0.45f }
        for (i in 647 until 655) { lm[i * 3] = 0.6f; lm[i * 3 + 1] = 0.45f }
        val g = gaze(emptyMap(), lm, header)
        assertNotNull(g.irisXy)
        assertEquals(0.4f, g.irisXy!![0], 1e-6f)
        assertEquals(0.6f, g.irisXy!![2], 1e-6f)
        assertEquals(0f, g.yawRad, 1e-6f)
    }

    @Test
    fun delaunayAndStrainZeroOnTemplate() {
        val c = canonicalize(grid(6), header)
        val tris = delaunay(c.xy)
        assertTrue(tris.isNotEmpty())
        val s = strain(c, c.xy.copyOf(), tris)
        assertTrue(s.strain.all { it < 1e-6f })
    }

    @Test
    fun contoursAndSymmetry() {
        val c = canonicalize(grid(), header)
        val rings = contours(c, levels = 4)
        assertTrue(rings.isNotEmpty())
        assertTrue(rings.all { it.size >= 6 })
        val sym = symmetry(c)
        assertTrue("grid is symmetric", sym.all { it < 0.05f })
    }

    @Test
    fun gazeAndHeadPose() {
        val g = gaze(mapOf("eyeLookOutLeft" to 1f, "eyeLookInRight" to 1f), FloatArray(0), header)
        assertTrue(g.yawRad > 0f)
        val identity = floatArrayOf(
            1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f,
        )
        val pose = headPose(identity, header)
        assertNotNull(pose)
        assertEquals(0f, abs(pose!!.yawRad) + abs(pose.pitchRad) + abs(pose.rollRad), 1e-6f)
    }

    @Test
    fun clockOffsetEstimatorRecoversOffset() {
        val est = ClockOffsetEstimator()
        for (i in 0 until 50) est.observe(i * 33_000_000L, i * 33_000_000L + 5_000_000L + (i % 3) * 100_000L)
        val (offset, uncertainty) = est.estimate()!!
        assertTrue(abs(offset - 5_100_000L) <= 200_000L)
        assertTrue(uncertainty <= 200_000L)
    }
}
