package dev.cognitech.mimic.core

import android.content.Context

enum class GlrPrecision { FP32, FP16, INT8 }

enum class FaceBackend(val label: String, val landmarkCount: Int) {
    MEDIAPIPE("MediaPipe", 478),
    GNM_GLR("GNM GLR", 729),
}

/**
 * User settings. GPU acceleration defaults OFF: development and CI run
 * the CPU path; on a real device the user can enable it, which selects
 * GPU delegates for MediaPipe and the GLR interpreter. Precision and
 * backend switches exist for on-device benchmarking (results/).
 */
class Settings(context: Context) {
    private val prefs = context.getSharedPreferences("mimic", Context.MODE_PRIVATE)

    var gpuAcceleration: Boolean
        get() = prefs.getBoolean("gpu_acceleration", false)
        set(value) = prefs.edit().putBoolean("gpu_acceleration", value).apply()

    var faceBackend: FaceBackend
        get() = FaceBackend.entries.getOrElse(prefs.getInt("face_backend", 0)) { FaceBackend.MEDIAPIPE }
        set(value) = prefs.edit().putInt("face_backend", value.ordinal).apply()

    var glrPrecision: GlrPrecision
        get() = GlrPrecision.entries.getOrElse(prefs.getInt("glr_precision", 1)) { GlrPrecision.FP16 }
        set(value) = prefs.edit().putInt("glr_precision", value.ordinal).apply()
}
