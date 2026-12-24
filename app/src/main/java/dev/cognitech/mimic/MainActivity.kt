package dev.cognitech.mimic

import android.os.Bundle
import android.os.Handler
import android.os.Looper
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import dev.cognitech.mimic.core.DebugLog
import dev.cognitech.mimic.ui.MimicApp

class MainActivity : ComponentActivity() {
    private val stableHandler = Handler(Looper.getMainLooper())
    private val markStable = Runnable { StartupGuard.markStable(this) }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Crash capture first, before any risky init: an uncaught
        // exception from here on persists a crash record.
        DebugLog.installCrashHandler(this)
        // Break crash loops / quarantine corrupt state before the UI
        // restarts the persisted backend+delegate (Live composition
        // creates native delegates immediately).
        StartupGuard.check(this)
        // Records app_start once per app session (build identity,
        // calibration status, previous-session closure,
        // previous_crash summary).
        DebugLog.init(this, restored = savedInstanceState != null)
        // Surviving the risky startup window clears the guard marker.
        stableHandler.postDelayed(markStable, StartupGuard.STABLE_AFTER_MS)
        setContent { MimicApp() }
    }

    override fun onDestroy() {
        stableHandler.removeCallbacks(markStable)
        // Only a real finish ends the app session; rotation /
        // configuration recreation keeps the same session_id. A
        // process kill leaves no app_end, which the next app_start
        // reports as previous_session_closed=false. A user finish
        // also clears the startup-guard marker (not a crash).
        if (isFinishing) {
            StartupGuard.markStable(this)
            DebugLog.appEnd("activity_finish")
        }
        super.onDestroy()
    }
}
