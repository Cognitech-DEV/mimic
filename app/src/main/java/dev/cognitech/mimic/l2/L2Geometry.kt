package dev.cognitech.mimic.l2

import dev.cognitech.mimic.base.SignalTiming
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.sqrt

/**
 * L2 derived signals (design: docs/engineering-design-l2-sync.md).
 * Pure Kotlin, Android-free, unit-tested. Landmarks are xyz triplets
 * normalized to image space; L2 geometry works in canonical space
 * (centroid at origin, unit RMS radius, eye-line levelled when iris
 * indices are known) so head pose/scale do not shear derived fields.
 * Outputs carry the L1 capture timing, never re-stamped.
 */
data class SignalHeader(val timing: SignalTiming?, val confidence: Float, val sourceId: String)

/** Similarity transform image <-> canonical: p_c = (R * p - c) / s. */
class CanonicalTransform(
    val cx: Float, val cy: Float, val scale: Float,
    val cos: Float, val sin: Float,
    /** Frame width/height; normalized x is scaled by this so canonical
     *  geometry is isotropic (x and y normalized by different lengths
     *  otherwise shear every derived field). */
    val aspect: Float = 1f,
) {
    fun toCanonicalX(x: Float, y: Float): Float =
        (((x - cx) * aspect) * cos + (y - cy) * sin) / scale
    fun toCanonicalY(x: Float, y: Float): Float =
        (-((x - cx) * aspect) * sin + (y - cy) * cos) / scale
    fun toImageX(x: Float, y: Float): Float =
        cx + scale * (x * cos - y * sin) / aspect
    fun toImageY(x: Float, y: Float): Float = cy + scale * (x * sin + y * cos)
}

class CanonicalLandmarks(
    /** xy pairs in canonical space, same order as input. */
    val xy: FloatArray,
    val transform: CanonicalTransform,
    val header: SignalHeader,
) {
    val count: Int get() = xy.size / 2
}

/**
 * Canonicalize [landmarks] (xyz triplets). [leftEyeIdx]/[rightEyeIdx]
 * level the eye line when >= 0 (MediaPipe iris centers 468/473).
 * Writes into [out] when sized correctly to avoid per-frame allocation.
 */
fun canonicalize(
    landmarks: FloatArray,
    header: SignalHeader,
    leftEyeIdx: Int = -1,
    rightEyeIdx: Int = -1,
    out: FloatArray? = null,
    aspect: Float = 1f,
): CanonicalLandmarks {
    val n = landmarks.size / 3
    require(n > 0) { "no landmarks" }
    var cx = 0f; var cy = 0f
    for (i in 0 until n) { cx += landmarks[i * 3]; cy += landmarks[i * 3 + 1] }
    cx /= n; cy /= n
    var rms = 0f
    for (i in 0 until n) {
        val dx = (landmarks[i * 3] - cx) * aspect; val dy = landmarks[i * 3 + 1] - cy
        rms += dx * dx + dy * dy
    }
    val scale = sqrt(rms / n).coerceAtLeast(1e-6f)
    var cos = 1f; var sin = 0f
    if (leftEyeIdx in 0 until n && rightEyeIdx in 0 until n) {
        val dx = (landmarks[rightEyeIdx * 3] - landmarks[leftEyeIdx * 3]) * aspect
        val dy = landmarks[rightEyeIdx * 3 + 1] - landmarks[leftEyeIdx * 3 + 1]
        val len = sqrt(dx * dx + dy * dy)
        if (len > 1e-6f) { cos = dx / len; sin = dy / len }
    }
    val t = CanonicalTransform(cx, cy, scale, cos, sin, aspect)
    val xy = if (out != null && out.size == n * 2) out else FloatArray(n * 2)
    for (i in 0 until n) {
        xy[i * 2] = t.toCanonicalX(landmarks[i * 3], landmarks[i * 3 + 1])
        xy[i * 2 + 1] = t.toCanonicalY(landmarks[i * 3], landmarks[i * 3 + 1])
    }
    return CanonicalLandmarks(xy, t, header)
}

/** Convex hull (monotone chain) of canonical points; indices CCW. */
fun convexHull(xy: FloatArray): IntArray {
    val n = xy.size / 2
    if (n < 3) return IntArray(n) { it }
    val idx = (0 until n).sortedWith(compareBy({ xy[it * 2] }, { xy[it * 2 + 1] }))
    fun cross(o: Int, a: Int, b: Int): Float =
        (xy[a * 2] - xy[o * 2]) * (xy[b * 2 + 1] - xy[o * 2 + 1]) -
            (xy[a * 2 + 1] - xy[o * 2 + 1]) * (xy[b * 2] - xy[o * 2])
    val hull = ArrayList<Int>(n)
    for (i in idx) {
        while (hull.size >= 2 && cross(hull[hull.size - 2], hull[hull.size - 1], i) <= 0f) {
            hull.removeAt(hull.size - 1)
        }
        hull.add(i)
    }
    val lower = hull.size
    for (k in idx.size - 2 downTo 0) {
        val i = idx[k]
        while (hull.size > lower && cross(hull[hull.size - 2], hull[hull.size - 1], i) <= 0f) {
            hull.removeAt(hull.size - 1)
        }
        hull.add(i)
    }
    hull.removeAt(hull.size - 1)
    return hull.toIntArray()
}

/** MediaPipe face-oval contour: 36 ordered landmark indices. */
val FACE_OVAL_INDICES = intArrayOf(
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

/**
 * Face-boundary polygon in canonical space (xy pairs). Uses the real
 * face-oval contour only for the MediaPipe 478 topology — GLR's 729
 * points have different indices, so applying face-oval indices there
 * would cut through the face; GLR falls back to the convex hull.
 */
fun faceBoundary(c: CanonicalLandmarks, useFaceOval: Boolean = c.count == 478): FloatArray {
    if (useFaceOval && c.count >= 468) {
        val out = FloatArray(FACE_OVAL_INDICES.size * 2)
        for (i in FACE_OVAL_INDICES.indices) {
            val idx = FACE_OVAL_INDICES[i]
            out[i * 2] = c.xy[idx * 2]; out[i * 2 + 1] = c.xy[idx * 2 + 1]
        }
        return out
    }
    val hull = convexHull(c.xy)
    val out = FloatArray(hull.size * 2)
    for (i in hull.indices) { out[i * 2] = c.xy[hull[i] * 2]; out[i * 2 + 1] = c.xy[hull[i] * 2 + 1] }
    return out
}

private fun clipHalfPlane(poly: FloatArray, mx: Float, my: Float, dx: Float, dy: Float): FloatArray {
    // Keep points with (p - m) . d <= 0 (closer to own seed than neighbour).
    val m = poly.size / 2
    if (m == 0) return poly
    val out = ArrayList<Float>(poly.size + 4)
    for (i in 0 until m) {
        val ax = poly[i * 2]; val ay = poly[i * 2 + 1]
        val bx = poly[((i + 1) % m) * 2]; val by = poly[((i + 1) % m) * 2 + 1]
        val da = (ax - mx) * dx + (ay - my) * dy
        val db = (bx - mx) * dx + (by - my) * dy
        if (da <= 0f) { out.add(ax); out.add(ay) }
        if ((da < 0f) != (db < 0f)) {
            val t = da / (da - db)
            out.add(ax + (bx - ax) * t); out.add(ay + (by - ay) * t)
        }
    }
    return out.toFloatArray()
}

class VoronoiFrame(
    val header: SignalHeader,
    /** One clipped cell polygon (canonical xy) per landmark; may be empty. */
    val cells: Array<FloatArray>,
    val boundary: FloatArray,
    val transform: CanonicalTransform,
)

/**
 * Voronoi cells clipped to the face boundary (Kiji requirement).
 * Each cell starts as the boundary polygon and is clipped by the
 * perpendicular bisectors of its [neighbours] nearest seeds — exact
 * for interior cells whose true neighbours are in that set, which
 * holds for dense face landmarks at neighbours=16; boundary cells
 * are exact by construction (never leave the face outline).
 */
fun voronoi(
    c: CanonicalLandmarks,
    neighbours: Int = 16,
    useFaceOval: Boolean = c.count == 478,
): VoronoiFrame {
    val n = c.count
    val boundary = faceBoundary(c, useFaceOval)
    val cells = Array(n) { FloatArray(0) }
    val dist = FloatArray(n)
    val order = IntArray(n)
    for (i in 0 until n) {
        val xi = c.xy[i * 2]; val yi = c.xy[i * 2 + 1]
        for (j in 0 until n) {
            val dx = c.xy[j * 2] - xi; val dy = c.xy[j * 2 + 1] - yi
            dist[j] = dx * dx + dy * dy; order[j] = j
        }
        // Partial selection of nearest neighbours (no full sort).
        val k = minOf(neighbours + 1, n)
        for (a in 0 until k) {
            var best = a
            for (b in a + 1 until n) if (dist[order[b]] < dist[order[best]]) best = b
            val tmp = order[a]; order[a] = order[best]; order[best] = tmp
        }
        var poly = boundary
        for (a in 1 until k) {
            val j = order[a]
            val dx = c.xy[j * 2] - xi; val dy = c.xy[j * 2 + 1] - yi
            if (dx * dx + dy * dy < 1e-12f) continue
            poly = clipHalfPlane(poly, (xi + c.xy[j * 2]) / 2f, (yi + c.xy[j * 2 + 1]) / 2f, dx, dy)
            if (poly.isEmpty()) break
        }
        cells[i] = poly
    }
    return VoronoiFrame(c.header, cells, boundary, c.transform)
}

/**
 * Delaunay triangulation (Bowyer–Watson) over canonical points.
 * Topology is computed once (neutral/first frame) and reused so
 * strain keeps stable triangle identity across frames.
 */
fun delaunay(xy: FloatArray): IntArray {
    val n = xy.size / 2
    if (n < 3) return IntArray(0)
    // Super-triangle indices n, n+1, n+2 appended virtually.
    val px = FloatArray(n + 3); val py = FloatArray(n + 3)
    for (i in 0 until n) { px[i] = xy[i * 2]; py[i] = xy[i * 2 + 1] }
    px[n] = -10f; py[n] = -10f; px[n + 1] = 10f; py[n + 1] = -10f; px[n + 2] = 0f; py[n + 2] = 10f
    var tris = mutableListOf(intArrayOf(n, n + 1, n + 2))
    fun circumContains(t: IntArray, p: Int): Boolean {
        val ax = px[t[0]]; val ay = py[t[0]]; val bx = px[t[1]]; val by = py[t[1]]
        val cx = px[t[2]]; val cy = py[t[2]]
        val d = 2f * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if (abs(d) < 1e-12f) return false
        val a2 = ax * ax + ay * ay; val b2 = bx * bx + by * by; val c2 = cx * cx + cy * cy
        val ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
        val uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
        val dx = px[p] - ux; val dy = py[p] - uy
        val rx = ax - ux; val ry = ay - uy
        return dx * dx + dy * dy < rx * rx + ry * ry
    }
    for (p in 0 until n) {
        val bad = tris.filter { circumContains(it, p) }
        if (bad.isEmpty()) continue
        // Boundary edges of the polygonal hole.
        val edgeCount = HashMap<Long, Int>()
        val edges = ArrayList<IntArray>()
        for (t in bad) for (e in 0 until 3) {
            val a = t[e]; val b = t[(e + 1) % 3]
            val key = minOf(a, b).toLong() shl 32 or maxOf(a, b).toLong()
            edgeCount[key] = (edgeCount[key] ?: 0) + 1
            edges.add(intArrayOf(a, b))
        }
        tris.removeAll(bad.toSet())
        for (e in edges) {
            val key = minOf(e[0], e[1]).toLong() shl 32 or maxOf(e[0], e[1]).toLong()
            if (edgeCount[key] == 1) tris.add(intArrayOf(e[0], e[1], p))
        }
    }
    val out = ArrayList<Int>()
    for (t in tris) if (t.all { it < n }) { out.add(t[0]); out.add(t[1]); out.add(t[2]) }
    return out.toIntArray()
}

class StrainFrame(
    val header: SignalHeader,
    val triangles: IntArray,
    /** Per-triangle strain magnitude vs template (0 = template shape). */
    val strain: FloatArray,
    val transform: CanonicalTransform,
)

/** Per-triangle deformation magnitude vs [template] canonical xy. */
fun strain(c: CanonicalLandmarks, template: FloatArray, triangles: IntArray): StrainFrame {
    val m = triangles.size / 3
    val out = FloatArray(m)
    fun edge(xy: FloatArray, a: Int, b: Int): Float {
        val dx = xy[a * 2] - xy[b * 2]; val dy = xy[a * 2 + 1] - xy[b * 2 + 1]
        return sqrt(dx * dx + dy * dy)
    }
    for (t in 0 until m) {
        val a = triangles[t * 3]; val b = triangles[t * 3 + 1]; val d = triangles[t * 3 + 2]
        var s = 0f
        for ((u, v) in arrayOf(a to b, b to d, d to a)) {
            val rest = edge(template, u, v)
            if (rest > 1e-9f) s += abs(edge(c.xy, u, v) / rest - 1f)
        }
        out[t] = s / 3f
    }
    return StrainFrame(c.header, triangles, out, c.transform)
}

/**
 * Contour rings: convex hulls of landmark subsets binned by canonical
 * radius — iso-radius contours of the landmark field, outermost =
 * face boundary. (Iso-depth contours need fitted mesh depth;
 * capability-flagged future work per design.)
 */
fun contours(c: CanonicalLandmarks, levels: Int = 5): List<FloatArray> {
    val n = c.count
    val radii = FloatArray(n) { sqrt(c.xy[it * 2] * c.xy[it * 2] + c.xy[it * 2 + 1] * c.xy[it * 2 + 1]) }
    val maxR = radii.maxOrNull() ?: 0f
    if (maxR <= 0f) return emptyList()
    val rings = ArrayList<FloatArray>(levels)
    for (level in levels downTo 1) {
        val threshold = maxR * level / levels
        val subset = (0 until n).filter { radii[it] <= threshold }
        if (subset.size < 3) continue
        val sub = FloatArray(subset.size * 2)
        subset.forEachIndexed { i, idx -> sub[i * 2] = c.xy[idx * 2]; sub[i * 2 + 1] = c.xy[idx * 2 + 1] }
        val hull = convexHull(sub)
        val ring = FloatArray(hull.size * 2)
        hull.forEachIndexed { i, idx -> ring[i * 2] = sub[idx * 2]; ring[i * 2 + 1] = sub[idx * 2 + 1] }
        rings.add(ring)
    }
    return rings
}

/**
 * Symmetry field: per-landmark mirror asymmetry in canonical space.
 * Mirror partner = nearest landmark to (-x, y); asymmetry = distance
 * between the point and its partner's mirror image.
 */
fun symmetry(c: CanonicalLandmarks): FloatArray {
    val n = c.count
    val out = FloatArray(n)
    for (i in 0 until n) {
        val mx = -c.xy[i * 2]; val my = c.xy[i * 2 + 1]
        var best = Float.MAX_VALUE
        for (j in 0 until n) {
            val dx = c.xy[j * 2] - mx; val dy = c.xy[j * 2 + 1] - my
            val d = dx * dx + dy * dy
            if (d < best) best = d
        }
        out[i] = sqrt(best)
    }
    return out
}

data class HeadPose(val yawRad: Float, val pitchRad: Float, val rollRad: Float, val header: SignalHeader)

/** Yaw/pitch/roll from a row-major 4x4 facial transformation matrix. */
fun headPose(matrix: FloatArray, header: SignalHeader): HeadPose? {
    if (matrix.size < 16) return null
    val pitch = atan2(-matrix[9], sqrt(matrix[10] * matrix[10] + matrix[8] * matrix[8]))
    val yaw = atan2(matrix[8], matrix[10])
    val roll = atan2(matrix[1], matrix[5])
    return HeadPose(yaw, pitch, roll, header)
}

data class GazeEstimate(
    val yawRad: Float, val pitchRad: Float,
    /** Iris centers in image-normalized xy (left, right); null if absent. */
    val irisXy: FloatArray?,
    val header: SignalHeader,
)

/**
 * Gaze from MediaPipe eyeLook blendshapes (backend-independent
 * semantics; kappa offset is a calibration service concern, default 0).
 */
fun gaze(blendshapes: Map<String, Float>, landmarks: FloatArray, header: SignalHeader): GazeEstimate {
    fun s(name: String) = blendshapes[name] ?: 0f
    val yaw = ((s("eyeLookOutLeft") - s("eyeLookInLeft")) +
        (s("eyeLookInRight") - s("eyeLookOutRight"))) / 2f * 0.6f
    val pitch = ((s("eyeLookDownLeft") + s("eyeLookDownRight")) -
        (s("eyeLookUpLeft") + s("eyeLookUpRight"))) / 2f * 0.5f
    val count = landmarks.size / 3
    val iris = when {
        count == 478 -> floatArrayOf(
            landmarks[468 * 3], landmarks[468 * 3 + 1],
            landmarks[473 * 3], landmarks[473 * 3 + 1],
        )
        // GLR 729: eyeball/iris-ring points 291-298 and 647-654
        // (metadata vertex groups); centroid only — gaze direction
        // from the ring is unvalidated, so yaw/pitch stay 0 above
        // (no eyeLook blendshapes on this backend).
        count == 729 -> {
            fun centroid(first: Int): Pair<Float, Float> {
                var x = 0f; var y = 0f
                for (i in first until first + 8) {
                    x += landmarks[i * 3]; y += landmarks[i * 3 + 1]
                }
                return x / 8f to y / 8f
            }
            val (lx, ly) = centroid(291)
            val (rx, ry) = centroid(647)
            floatArrayOf(lx, ly, rx, ry)
        }
        else -> null
    }
    return GazeEstimate(yaw, pitch, iris, header)
}
