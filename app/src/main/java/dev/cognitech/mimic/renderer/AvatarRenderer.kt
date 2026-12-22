package dev.cognitech.mimic.renderer

import dev.cognitech.mimic.core.BlendshapeFrame

/**
 * Renders the GNM head mesh deformed by blendshape deltas.
 * The concrete backend (Filament vs OpenGL ES) is decided by the v0.2.0
 * device benchmarks; this interface is the seam.
 */
interface AvatarRenderer {
    fun onSurfaceCreated(width: Int, height: Int)
    fun onSurfaceResized(width: Int, height: Int)
    fun render(frame: BlendshapeFrame)
    fun release()
}
