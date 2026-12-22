package dev.cognitech.mimic.renderer

import dev.cognitech.mimic.core.BlendshapeFrame

/**
 * Removed from scope: Mimic does not render an avatar. GNM is used as a
 * perception and expression-representation layer. This file remains only
 * because the snapshot publishing path cannot delete files; do not use.
 */
interface AvatarRenderer {
    fun onSurfaceCreated(width: Int, height: Int)
    fun onSurfaceResized(width: Int, height: Int)
    fun render(frame: BlendshapeFrame)
    fun release()
}
