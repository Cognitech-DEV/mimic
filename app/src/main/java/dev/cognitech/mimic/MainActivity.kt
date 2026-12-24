package dev.cognitech.mimic

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import dev.cognitech.mimic.core.DebugLog
import dev.cognitech.mimic.ui.MimicApp

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // Records app_start once per app session (build identity,
        // calibration status, previous-session closure).
        DebugLog.init(this, restored = savedInstanceState != null)
        setContent { MimicApp() }
    }

    override fun onDestroy() {
        // Only a real finish ends the app session; rotation /
        // configuration recreation keeps the same session_id. A
        // process kill leaves no app_end, which the next app_start
        // reports as previous_session_closed=false.
        if (isFinishing) DebugLog.appEnd("activity_finish")
        super.onDestroy()
    }
}
