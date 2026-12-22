package dev.cognitech.mimic.solver

import dev.cognitech.mimic.core.BlendshapeFrame
import dev.cognitech.mimic.tracking.FaceObservation

/**
 * Retargets a raw face observation to GNM/OpenXR blendshape space.
 * Implementations own neutral-expression calibration and per-shape gains;
 * the solver itself is pure and synchronous so it can be unit-tested
 * against recorded observations.
 */
interface ExpressionSolver {
    /** Capture the user's neutral expression as the zero point. */
    fun calibrateNeutral(observation: FaceObservation)

    fun solve(observation: FaceObservation): BlendshapeFrame
}
