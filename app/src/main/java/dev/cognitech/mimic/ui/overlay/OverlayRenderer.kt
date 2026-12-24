package dev.cognitech.mimic.ui.overlay

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import dev.cognitech.mimic.l2.CanonicalLandmarks
import dev.cognitech.mimic.l2.SignalHeader
import dev.cognitech.mimic.l2.canonicalize
import dev.cognitech.mimic.l2.contours
import dev.cognitech.mimic.l2.delaunay
import dev.cognitech.mimic.l2.gaze
import dev.cognitech.mimic.l2.strain
import dev.cognitech.mimic.l2.symmetry
import dev.cognitech.mimic.l2.voronoi
import dev.cognitech.mimic.tracking.FaceObservation
import kotlin.math.min

/** Overlay modes (Figma dropdown, Kiji: all six, dropdown selection). */
enum class OverlayMode(val label: String) {
    LANDMARKS("Landmarks"),
    CONTOURS("Contours"),
    VORONOI("Voronoi"),
    STRAIN("Strain"),
    SYMMETRY("Symmetry"),
    GAZE("Gaze"),
}

val Indigo = Color(0xFF23206E)
val Vermillion = Color(0xFFC8392B)

/**
 * Renders exactly one overlay mode; L2 derivation is lazy — only the
 * selected mode is computed for a frame (design §1 cost budget).
 * Strain topology/template are cached from the first frame seen.
 */
@Composable
fun FaceOverlay(
    observation: FaceObservation,
    mode: OverlayMode,
    modifier: Modifier = Modifier,
) {
    val cache = remember { StrainCache() }
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        // FILL_CENTER: preview scales the frame to cover the canvas and
        // center-crops the overflow. Landmarks are normalized to the
        // upright analysis frame, so apply the same scale+offset —
        // plain x*w/y*h stretches whenever aspects differ (the bug
        // that squashed Voronoi and dropped gaze points below the eyes).
        val fw = if (observation.frameWidth > 0) observation.frameWidth.toFloat() else 480f
        val fh = if (observation.frameHeight > 0) observation.frameHeight.toFloat() else 640f
        val scale = maxOf(w / fw, h / fh)
        val offX = (w - fw * scale) / 2f
        val offY = (h - fh * scale) / 2f
        fun img(x: Float, y: Float) = Offset(offX + x * fw * scale, offY + y * fh * scale)
        when (mode) {
            OverlayMode.LANDMARKS -> {
                val flat = observation.landmarks
                var i = 0
                while (i < flat.size) {
                    drawCircle(Color(0xFF7FD4FF), 2.2f, img(flat[i], flat[i + 1]))
                    i += 3
                }
            }
            OverlayMode.GAZE -> {
                val header = SignalHeader(observation.timing, 1f, "ui")
                val g = gaze(observation.blendshapes, observation.landmarks, header)
                val iris = g.irisXy
                if (iris != null) {
                    for (e in 0..1) {
                        val c = img(iris[e * 2], iris[e * 2 + 1])
                        drawCircle(Color.White, 10f, c, style = Stroke(2f))
                        drawCircle(Vermillion, 3.5f, c)
                        drawLine(
                            Vermillion, c,
                            Offset(c.x + g.yawRad * fw * scale * 0.25f, c.y + g.pitchRad * fh * scale * 0.25f),
                            strokeWidth = 3f,
                        )
                    }
                }
            }
            else -> {
                val header = SignalHeader(observation.timing, 1f, "ui")
                // Iris indices 468/473 and the face-oval contour are
                // MediaPipe-478 topology only; GLR 729 has different
                // indices (canonicalize without eye levelling, Voronoi
                // boundary = convex hull fallback).
                val isMediaPipe = observation.landmarks.size == 478 * 3
                val iris = if (isMediaPipe) 468 to 473 else -1 to -1
                val c: CanonicalLandmarks =
                    canonicalize(observation.landmarks, header, iris.first, iris.second, aspect = fw / fh)
                fun can(x: Float, y: Float): Offset {
                    val ix = c.transform.toImageX(x, y)
                    val iy = c.transform.toImageY(x, y)
                    return img(ix, iy)
                }
                fun polygon(poly: FloatArray, color: Color, width: Float = 1.6f) {
                    if (poly.size < 6) return
                    val path = Path()
                    val p0 = can(poly[0], poly[1])
                    path.moveTo(p0.x, p0.y)
                    for (i in 1 until poly.size / 2) {
                        val p = can(poly[i * 2], poly[i * 2 + 1])
                        path.lineTo(p.x, p.y)
                    }
                    path.close()
                    drawPath(path, color, style = Stroke(width))
                }
                when (mode) {
                    OverlayMode.CONTOURS -> {
                        contours(c).forEachIndexed { i, ring ->
                            polygon(ring, if (i % 2 == 0) Vermillion else Color(0xFF7FD4FF), 2f)
                        }
                    }
                    OverlayMode.VORONOI -> {
                        val v = voronoi(c, useFaceOval = isMediaPipe)
                        for (cell in v.cells) polygon(cell, Color(0xFF7FD4FF), 1.2f)
                        polygon(v.boundary, Vermillion, 2.5f)
                    }
                    OverlayMode.STRAIN -> {
                        if (cache.template == null || cache.template!!.size != c.xy.size) {
                            cache.template = c.xy.copyOf()
                            cache.triangles = delaunay(c.xy)
                        }
                        val s = strain(c, cache.template!!, cache.triangles!!)
                        val tris = s.triangles
                        for (t in 0 until tris.size / 3) {
                            val heat = min(1f, s.strain[t] * 4f)
                            val color = Color(
                                red = 0.3f + 0.7f * heat,
                                green = 0.6f * (1f - heat),
                                blue = 1f - heat,
                                alpha = 0.85f,
                            )
                            val path = Path()
                            for (e in 0..2) {
                                val idx = tris[t * 3 + e]
                                val p = can(c.xy[idx * 2], c.xy[idx * 2 + 1])
                                if (e == 0) path.moveTo(p.x, p.y) else path.lineTo(p.x, p.y)
                            }
                            path.close()
                            drawPath(path, color, style = Stroke(1.4f))
                        }
                    }
                    OverlayMode.SYMMETRY -> {
                        val sym = symmetry(c)
                        // Canonical midline.
                        drawLine(
                            Color.White.copy(alpha = 0.6f),
                            can(0f, -1.6f), can(0f, 1.6f), strokeWidth = 1.5f,
                        )
                        for (i in 0 until c.count) {
                            val a = min(1f, sym[i] * 6f)
                            val color = if (a > 0.45f) Vermillion else Color(0xFF7FD4FF)
                            drawCircle(color, 2.2f + 2.5f * a, can(c.xy[i * 2], c.xy[i * 2 + 1]))
                        }
                    }
                    else -> Unit
                }
            }
        }
    }
}

private class StrainCache {
    var template: FloatArray? = null
    var triangles: IntArray? = null
}
