package dev.cognitech.mimic

import android.content.Context
import dev.cognitech.mimic.core.AccelerationDelegate
import dev.cognitech.mimic.core.DebugLog
import dev.cognitech.mimic.core.FaceBackend
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.core.Settings
import dev.cognitech.mimic.emotion.CalibrationProfile
import java.io.File

/** What startup should do given the previous launch's fate. Pure. */
enum class StartupDecision { NORMAL, SAFE_RESET_CONFIG, SAFE_QUARANTINE_STATE }

/**
 * Pure crash-loop decision: a launch that never reached the stable
 * mark (process died during startup / early native init) escalates.
 * First unstable launch resets the persisted backend/delegate config
 * (the usual loop: GNM GLR + GPU delegate native-crashes on every
 * launch because Live restarts it immediately). A second consecutive
 * unstable launch additionally quarantines state files. Pure.
 */
fun startupDecision(previousInProgress: Boolean, unstableCount: Int): StartupDecision =
    when {
        !previousInProgress -> StartupDecision.NORMAL
        unstableCount + 1 >= 2 -> StartupDecision.SAFE_QUARANTINE_STATE
        else -> StartupDecision.SAFE_RESET_CONFIG
    }

/**
 * Startup robustness (Kiji, 2026-12-24: crash, then the app would not
 * open at all). The app must never be unopenable because of its own
 * persisted state:
 *
 * - A startup-in-progress marker is committed before any risky init
 *   (backend/delegate native creation happens in Live composition)
 *   and cleared once the process survives [STABLE_AFTER_MS]. If the
 *   marker is still set at the next launch, the previous launch died
 *   early: reset persisted backend/delegate to MediaPipe + CPU, and
 *   on a second consecutive failure quarantine calibration/debug-log
 *   state files (renamed aside, never deleted) and fall back to
 *   defaults.
 * - calibration.bin is validated (size bounds + decode + finite
 *   values) on every launch; a corrupt/half-written file is
 *   quarantined by rename instead of feeding startup.
 * - Every action is logged (startup_safe_mode / state_quarantined
 *   bypass the collection gate) and surfaced via [safeModeNotice].
 */
object StartupGuard {
    const val STABLE_AFTER_MS = 10_000L
    private const val PREFS = "mimic_startup"
    private const val KEY_IN_PROGRESS = "startup_in_progress"
    private const val KEY_UNSTABLE_COUNT = "unstable_count"
    private const val KEY_NOTICE = "safe_mode_notice"

    /** Human-readable notice when safe mode acted this launch. */
    @Volatile
    var safeModeNotice: String? = null
        private set

    /**
     * Run before setContent: validate state, break crash loops, then
     * arm the in-progress marker for this launch. Never throws.
     */
    fun check(context: Context) {
        runCatching {
            val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            val previousInProgress = prefs.getBoolean(KEY_IN_PROGRESS, false)
            val unstableCount = prefs.getInt(KEY_UNSTABLE_COUNT, 0)
            val settings = Settings(context)
            val decision = startupDecision(previousInProgress, unstableCount)
            when (decision) {
                StartupDecision.NORMAL -> {
                    prefs.edit().putInt(KEY_UNSTABLE_COUNT, 0).apply()
                }
                StartupDecision.SAFE_RESET_CONFIG,
                StartupDecision.SAFE_QUARANTINE_STATE -> {
                    val fromBackend = runCatching { settings.faceBackend }.getOrNull()
                    val fromDelegate =
                        runCatching { settings.accelerationDelegate }.getOrNull()
                    settings.faceBackend = FaceBackend.MEDIAPIPE
                    settings.accelerationDelegate = AccelerationDelegate.CPU_XNNPACK
                    settings.glrPrecision = GlrPrecision.FP16
                    val quarantined = mutableListOf<String>()
                    if (decision == StartupDecision.SAFE_QUARANTINE_STATE) {
                        quarantineFile(File(context.filesDir, "calibration.bin"))
                            ?.let { quarantined += it }
                        DebugLog.quarantineLogFile(context)
                            ?.let { quarantined += it }
                    }
                    val notice = "Recovered from a startup crash: backend/delegate " +
                        "reset to MediaPipe + CPU" +
                        if (quarantined.isNotEmpty()) {
                            "; state files quarantined (${quarantined.joinToString()})"
                        } else {
                            ""
                        } +
                        ". Export the debug log to share the crash record."
                    safeModeNotice = notice
                    prefs.edit()
                        .putInt(KEY_UNSTABLE_COUNT, unstableCount + 1)
                        .putString(KEY_NOTICE, notice)
                        .commit()
                    DebugLog.recordBypassGate(
                        "startup_safe_mode",
                        mapOf(
                            "decision" to decision.name,
                            "unstable_count" to unstableCount + 1,
                            "from_backend" to fromBackend?.name,
                            "from_delegate" to fromDelegate?.name,
                            "to_backend" to FaceBackend.MEDIAPIPE.name,
                            "to_delegate" to AccelerationDelegate.CPU_XNNPACK.name,
                            "quarantined_files" to quarantined,
                        ),
                    )
                }
            }
            validateCalibrationFile(context)
            // Arm the marker synchronously: if native init kills the
            // process in the next seconds, the next launch sees it.
            prefs.edit()
                .putBoolean(KEY_IN_PROGRESS, true)
                .putString("last_backend", runCatching { settings.faceBackend.name }.getOrNull())
                .putString(
                    "last_delegate",
                    runCatching { settings.accelerationDelegate.name }.getOrNull(),
                )
                .commit()
        }
    }

    /** Process survived the risky window: clear the marker. */
    fun markStable(context: Context) {
        runCatching {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
                .putBoolean(KEY_IN_PROGRESS, false)
                .putInt(KEY_UNSTABLE_COUNT, 0)
                .apply()
        }
    }

    /**
     * Validate calibration.bin; quarantine (rename aside) when it is
     * oversized, undecodable, or carries non-finite values, so a
     * half-written enrollment can never break startup. Returns the
     * quarantine file name when acted.
     */
    fun validateCalibrationFile(context: Context): String? {
        val file = File(context.filesDir, "calibration.bin")
        if (!file.exists()) return null
        val valid = runCatching {
            file.length() in 5..(1024 * 1024) &&
                CalibrationProfile.decode(file.readBytes()) != null
        }.getOrDefault(false)
        if (valid) return null
        val quarantined = quarantineFile(file)
        DebugLog.recordBypassGate(
            "state_quarantined",
            mapOf(
                "file" to "calibration.bin",
                "quarantined_as" to quarantined,
                "reason" to "corrupt_or_half_written",
                "file_bytes" to runCatching { file.length() }.getOrNull(),
            ),
        )
        return quarantined
    }

    /** Rename [file] aside with a timestamp suffix; never deletes. */
    fun quarantineFile(file: File): String? {
        if (!file.exists()) return null
        val target = File(
            file.parentFile,
            "${file.name}.quarantine-${System.currentTimeMillis()}",
        )
        return if (runCatching { file.renameTo(target) }.getOrDefault(false)) {
            target.name
        } else {
            null
        }
    }
}
