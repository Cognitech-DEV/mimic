package dev.cognitech.mimic.core

import android.content.Context

enum class GlrPrecision { FP32, FP16, INT8 }

/**
 * Heterogeneous acceleration path. CPU-XNNPACK is the development
 * default; GPU and NNAPI (vendor NPU/DSP via the NNAPI driver, when
 * the device partitions ops onto it) are opt-in on device and
 * benchmark-compared. NNAPI applies to the GLR TFLite interpreter;
 * MediaPipe exposes CPU/GPU only and falls back with a label.
 */
enum class AccelerationDelegate(val label: String) {
    CPU_XNNPACK("CPU-XNNPACK"),
    GPU("GPU"),
    NNAPI("NNAPI (NPU)"),
}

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

    // All getters are corruption-safe: a type-mismatched or damaged
    // preference falls back to the default instead of crashing
    // startup (ClassCastException from getInt/getBoolean).
    var gpuAcceleration: Boolean
        get() = runCatching { prefs.getBoolean("gpu_acceleration", false) }
            .getOrDefault(false)
        set(value) = prefs.edit().putBoolean("gpu_acceleration", value).apply()

    var accelerationDelegate: AccelerationDelegate
        get() {
            val stored = runCatching { prefs.getInt("acceleration_delegate", -1) }
                .getOrDefault(-1)
            if (stored >= 0) {
                return AccelerationDelegate.entries.getOrElse(stored) {
                    AccelerationDelegate.CPU_XNNPACK
                }
            }
            // Migrate the earlier GPU toggle.
            return if (gpuAcceleration) AccelerationDelegate.GPU
            else AccelerationDelegate.CPU_XNNPACK
        }
        set(value) = prefs.edit()
            .putInt("acceleration_delegate", value.ordinal)
            .putBoolean("gpu_acceleration", value == AccelerationDelegate.GPU)
            .apply()

    var faceBackend: FaceBackend
        get() = FaceBackend.entries.getOrElse(
            runCatching { prefs.getInt("face_backend", 0) }.getOrDefault(0),
        ) { FaceBackend.MEDIAPIPE }
        set(value) = prefs.edit().putInt("face_backend", value.ordinal).apply()

    var glrPrecision: GlrPrecision
        get() = GlrPrecision.entries.getOrElse(
            runCatching { prefs.getInt("glr_precision", 1) }.getOrDefault(1),
        ) { GlrPrecision.FP16 }
        set(value) = prefs.edit().putInt("glr_precision", value.ordinal).apply()
}
