package dev.cognitech.mimic.ui

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.zIndex
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import dev.cognitech.mimic.base.CameraFrameFaceSource
import dev.cognitech.mimic.base.GnmGlrFaceSource
import dev.cognitech.mimic.base.MediaPipeFaceSource
import dev.cognitech.mimic.base.MicAudioSource
import dev.cognitech.mimic.camera.CameraPreview
import dev.cognitech.mimic.core.BenchmarkGate
import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.BenchmarkSnapshot
import dev.cognitech.mimic.core.BenchmarkVerdict
import dev.cognitech.mimic.core.FaceBackend
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.core.Settings
import dev.cognitech.mimic.core.formatBenchmarkLogLine
import dev.cognitech.mimic.emotion.EmotionEstimate
import dev.cognitech.mimic.emotion.EmotionLabel
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.tracking.FaceObservation
import dev.cognitech.mimic.tracking.MediaPipeFaceTracker
import dev.cognitech.mimic.ui.overlay.FaceOverlay
import dev.cognitech.mimic.ui.overlay.Indigo
import dev.cognitech.mimic.ui.overlay.OverlayMode
import dev.cognitech.mimic.ui.overlay.Vermillion

private enum class Tab(val label: String) {
    LIVE("Live"), BENCHMARK("Benchmark"), CALIBRATE("Calibrate"), SETTINGS("Settings"),
}

@Composable
fun MimicApp() {
    MaterialTheme(
        colorScheme = lightColorScheme(
            primary = Indigo, secondary = Vermillion,
            background = Color(0xFFF7F7FA), surface = Color.White,
        ),
    ) {
        Surface(modifier = Modifier.fillMaxSize()) {
            val context = LocalContext.current
            var hasPermission by remember {
                mutableStateOf(
                    ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
                        PackageManager.PERMISSION_GRANTED,
                )
            }
            val permissionLauncher = rememberLauncherForActivityResult(
                ActivityResultContracts.RequestMultiplePermissions(),
            ) { grants -> hasPermission = grants[Manifest.permission.CAMERA] == true }
            LaunchedEffect(Unit) {
                if (!hasPermission) {
                    permissionLauncher.launch(
                        arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO),
                    )
                }
            }
            if (!hasPermission) {
                Column(
                    modifier = Modifier.fillMaxSize().padding(24.dp),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text("Mimic", style = MaterialTheme.typography.headlineLarge, color = Indigo)
                    Text(
                        "Camera and microphone power on-device perception. " +
                            "Frames and audio are processed entirely on this device " +
                            "and never stored or uploaded.",
                    )
                    Spacer(Modifier.height(16.dp))
                    Button(onClick = {
                        permissionLauncher.launch(
                            arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO),
                        )
                    }) { Text("Grant camera permission") }
                }
                return@Surface
            }
            var tab by remember { mutableStateOf(Tab.LIVE) }
            Scaffold(
                bottomBar = {
                    NavigationBar {
                        Tab.entries.forEach { t ->
                            NavigationBarItem(
                                selected = tab == t,
                                onClick = { tab = t },
                                icon = { Text(t.label.take(1), color = if (tab == t) Vermillion else Indigo) },
                                label = { Text(t.label) },
                            )
                        }
                    }
                },
            ) { padding ->
                Box(Modifier.fillMaxSize().padding(padding)) {
                    when (tab) {
                        Tab.LIVE -> LiveScreen()
                        Tab.BENCHMARK -> BenchmarkScreen()
                        Tab.CALIBRATE -> CalibrateScreen()
                        Tab.SETTINGS -> SettingsScreen()
                    }
                }
            }
        }
    }
}

/** Build the face source for [backend]; switching backend rebuilds it. */
private fun createFaceSource(
    context: Context,
    backend: FaceBackend,
    useGpu: Boolean,
    onError: (String) -> Unit,
    onFrameTiming: ((Double, Double, Double) -> Unit)? = null,
): CameraFrameFaceSource = when (backend) {
    FaceBackend.MEDIAPIPE -> MediaPipeFaceSource(
        context = context, onError = onError, useGpu = useGpu,
        onFrameTiming = onFrameTiming,
    )
    FaceBackend.GNM_GLR -> GnmGlrFaceSource(
        context = context, precision = GlrPrecision.FP16, useGpu = useGpu,
        onError = onError, onFrameTiming = onFrameTiming,
    )
}

/** Backend dropdown (MediaPipe 478 / GNM GLR 729), shared by screens. */
@Composable
private fun BackendSelector(
    backend: FaceBackend,
    enabled: Boolean = true,
    onSelect: (FaceBackend) -> Unit,
) {
    var open by remember { mutableStateOf(false) }
    Box {
        TextButton(
            onClick = { open = true },
            enabled = enabled,
            modifier = Modifier.background(Color.White.copy(alpha = 0.92f)),
        ) { Text("Backend: ${backend.label}  v", color = Indigo) }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            FaceBackend.entries.forEach { b ->
                DropdownMenuItem(
                    text = {
                        Text(
                            (if (b == backend) "✓ " else "  ") +
                                "${b.label} · ${b.landmarkCount} landmarks",
                            color = if (b == backend) Vermillion else Indigo,
                        )
                    },
                    onClick = { open = false; if (b != backend) onSelect(b) },
                )
            }
        }
    }
}

@Composable
private fun LiveScreen() {
    val context = LocalContext.current
    val settings = remember { Settings(context) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    val gpuEnabled = remember { settings.gpuAcceleration }
    var latest by remember { mutableStateOf<FaceObservation?>(null) }
    var emotion by remember { mutableStateOf<EmotionEstimate?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var overlay by remember { mutableStateOf(OverlayMode.LANDMARKS) }
    var menuOpen by remember { mutableStateOf(false) }
    val engine = remember {
        val json = runCatching {
            context.assets.open("emotion_classifier.json").bufferedReader().readText()
        }.getOrNull()
        val gnmJson = runCatching {
            context.assets.open("gnm_emotion_classifier.json")
                .bufferedReader().readText()
        }.getOrNull()
        WindowedEmotionEngine(
            faceEstimator = if (json != null) {
                dev.cognitech.mimic.emotion.LearnedEmotionEstimator(json)
            } else {
                dev.cognitech.mimic.emotion.RuleBasedEmotionEstimator(smoothing = 0f)
            },
            gnmEstimator = gnmJson?.let {
                dev.cognitech.mimic.emotion.GnmLearnedEstimator(it)
            },
        )
    }
    // Rebuilt on backend switch; old source is closed by the
    // DisposableEffect below (GLR close waits out in-flight inference).
    val source = remember(backend, gpuEnabled) {
        createFaceSource(context, backend, gpuEnabled, onError = { error = it })
    }
    DisposableEffect(source) {
        latest = null; emotion = null; error = null; engine.clearFace()
        source.start { obs ->
            latest = obs
            engine.onFace(obs)
            emotion = engine.estimate(obs.timestampMs)
        }
        onDispose { source.stop(); source.close() }
    }
    val mic = remember { MicAudioSource() }
    DisposableEffect(Unit) {
        val granted = ContextCompat.checkSelfPermission(
            context, Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) mic.start { frame -> engine.onAudio(frame) }
        onDispose { mic.close() }
    }
    Column(Modifier.fillMaxSize()) {
        // Fixed 55% video area, clipped: PreviewView's surface can draw
        // beyond its layout bounds, which put the panel text over video.
        Box(
            Modifier.fillMaxWidth().fillMaxHeight(0.55f)
                .clipToBounds().background(Color.Black),
        ) {
            CameraPreview(Modifier.fillMaxSize()) { bitmap, ts, captureNs ->
                source.onFrame(bitmap, ts, captureNs)
            }
            latest?.let { FaceOverlay(it, overlay, Modifier.fillMaxSize()) }
            Box(Modifier.align(Alignment.TopStart).padding(10.dp)) {
                BackendSelector(backend) { b ->
                    backend = b; settings.faceBackend = b
                }
            }
            Box(Modifier.align(Alignment.TopEnd).padding(10.dp)) {
                TextButton(
                    onClick = { menuOpen = true },
                    modifier = Modifier.background(Color.White.copy(alpha = 0.92f)),
                ) { Text("Overlay: ${overlay.label}  v", color = Indigo) }
                DropdownMenu(expanded = menuOpen, onDismissRequest = { menuOpen = false }) {
                    OverlayMode.entries.forEach { mode ->
                        DropdownMenuItem(
                            text = {
                                Text(
                                    (if (mode == overlay) "✓ " else "  ") + mode.label,
                                    color = if (mode == overlay) Vermillion else Indigo,
                                )
                            },
                            onClick = { overlay = mode; menuOpen = false },
                        )
                    }
                }
            }
            error?.let {
                Text(
                    "error: $it", color = Color(0xFFFF8A80),
                    modifier = Modifier.align(Alignment.BottomStart).padding(10.dp),
                )
            }
        }
        // Opaque panel below the video; never overlays the preview.
        Column(
            Modifier.fillMaxWidth().weight(1f).zIndex(1f)
                .background(Color.White)
                .padding(horizontal = 16.dp, vertical = 10.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            val pointCount = latest?.let { it.landmarks.size / 3 }
            Text(
                "Backend: ${backend.label} · " +
                    (pointCount?.let { "$it landmarks" }
                        ?: "${backend.landmarkCount} landmarks expected"),
                style = MaterialTheme.typography.bodySmall,
                color = Indigo.copy(alpha = 0.75f),
            )
            if (backend == FaceBackend.GNM_GLR) {
                Text(
                    "GNM GLR: 729 landmarks + uncertainty, expression " +
                        "coefficients fitted on-device (ALS solver).",
                    style = MaterialTheme.typography.bodySmall,
                    color = Indigo.copy(alpha = 0.75f),
                )
            }
            Spacer(Modifier.height(6.dp))
            val est = emotion
            if (est == null) {
                Text(
                    if (backend == FaceBackend.GNM_GLR) {
                        "Looking for a face…"
                    } else {
                        "Looking for a face…"
                    },
                    color = Indigo,
                )
            } else {
                EmotionLabel.entries.forEach { label ->
                    val p = est.probabilities[label] ?: 0f
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(label.name.lowercase(), Modifier.width(76.dp), color = Indigo)
                        LinearProgressIndicator(
                            progress = { p },
                            modifier = Modifier.weight(1f).height(8.dp),
                            color = if (label == est.topLabel) Vermillion else Indigo,
                            trackColor = Indigo.copy(alpha = 0.12f),
                        )
                        Text(" %.2f".format(p), color = Indigo)
                    }
                    Spacer(Modifier.height(4.dp))
                }
                Spacer(Modifier.height(6.dp))
                Text(
                    "valence %.2f   arousal %.2f   confidence %.2f".format(
                        est.valence, est.arousal, est.confidence,
                    ),
                    color = Indigo,
                )
                Text(
                    "face / audio / fused — probabilistic estimate, not a diagnosis",
                    style = MaterialTheme.typography.bodySmall,
                    color = Indigo.copy(alpha = 0.65f),
                )
            }
        }
    }
}

@Composable
private fun BenchmarkScreen() {
    val context = LocalContext.current
    val settings = remember { Settings(context) }
    var gpuEnabled by remember { mutableStateOf(settings.gpuAcceleration) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    var running by remember { mutableStateOf(false) }
    var snapshot by remember { mutableStateOf<BenchmarkSnapshot?>(null) }
    var config by remember { mutableStateOf("") }
    var error by remember { mutableStateOf<String?>(null) }
    var delegateStatus by remember { mutableStateOf("not started") }
    var lastLogMs by remember { mutableLongStateOf(0L) }
    fun configLabel(delegate: String): String = when (backend) {
        FaceBackend.MEDIAPIPE -> "mediapipe-478-$delegate"
        FaceBackend.GNM_GLR -> "glr-fp16-$delegate"
    }
    val session = remember(running, gpuEnabled, backend) { BenchmarkSession() }
    val source = remember(running, gpuEnabled, backend) {
        if (!running) {
            null
        } else {
            var ref: CameraFrameFaceSource? = null
            createFaceSource(
                context = context,
                backend = backend,
                useGpu = gpuEnabled,
                onError = { error = it },
                onFrameTiming = { pre, infer, total ->
                    val now = android.os.SystemClock.elapsedRealtime()
                    session.record(now, pre, infer, total)
                    val snap = session.snapshot(now)
                    snapshot = snap
                    config = configLabel(ref?.delegateLabel ?: "unknown")
                    delegateStatus = ref?.delegateLabel ?: "unknown"
                    if (now - lastLogMs >= 5_000L) {
                        lastLogMs = now
                        Log.i("MimicBenchmark", formatBenchmarkLogLine(config, snap))
                    }
                },
            ).also { src -> ref = src; src.start { }; delegateStatus = src.delegateLabel }
        }
    }
    DisposableEffect(source) {
        onDispose {
            source?.let { src ->
                // Stop path: never let summary/logging/close crash the
                // UI. Empty or single-sample sessions snapshot safely
                // (BenchmarkStats), and close() waits out in-flight
                // inference on the analyzer thread.
                try {
                    val snap = session.snapshot(android.os.SystemClock.elapsedRealtime())
                    if (snap.frames > 0) {
                        Log.i(
                            "MimicBenchmark",
                            "FINAL " + formatBenchmarkLogLine(configLabel(src.delegateLabel), snap),
                        )
                    }
                } catch (e: Exception) {
                    Log.w("MimicBenchmark", "final snapshot failed", e)
                }
                src.close()
            }
        }
    }
    Column(Modifier.fillMaxSize()) {
        Box(Modifier.fillMaxWidth().weight(1f).background(Color.Black)) {
            if (running) {
                CameraPreview(Modifier.fillMaxSize()) { bitmap, ts, captureNs ->
                    source?.onFrame(bitmap, ts, captureNs)
                }
            } else {
                Text(
                    "${backend.label} benchmark (${backend.landmarkCount} landmarks)\n" +
                        "MediaPipe is the default main path; GNM GLR is the research path.",
                    color = Color.White,
                    modifier = Modifier.align(Alignment.Center).padding(24.dp),
                )
            }
        }
        Column(
            Modifier.fillMaxWidth().weight(1.2f).padding(16.dp)
                .verticalScroll(rememberScrollState()),
        ) {
            Text("Benchmark", style = MaterialTheme.typography.headlineSmall, color = Indigo)
            Row(verticalAlignment = Alignment.CenterVertically) {
                BackendSelector(backend, enabled = !running) { b ->
                    backend = b; settings.faceBackend = b
                    snapshot = null; error = null; delegateStatus = "not started"
                }
                if (running) Text("  stop session to switch backend")
            }
            Text(
                when (backend) {
                    FaceBackend.MEDIAPIPE ->
                        "MediaPipe Face Landmarker · 478 landmarks + 52 blendshapes · CPU / GPU delegate"
                    FaceBackend.GNM_GLR ->
                        "GNM GLR · 729 landmarks · Precision: fp16 · XNNPACK CPU / GPU delegate"
                },
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("GPU acceleration (enable on device)", Modifier.weight(1f))
                Switch(checked = gpuEnabled, onCheckedChange = {
                    gpuEnabled = it; settings.gpuAcceleration = it
                })
            }
            Text(
                "Records benchmark session data (fps / latency / thermal " +
                    "throttling) — not video. Camera frames are never stored.",
            )
            // Actual delegate in use, so the toggle's effect is verifiable:
            // "gpu" = GPU delegate active; "cpu*" = CPU path, suffix
            // gives the fallback reason when GPU was requested.
            Text(
                "Delegate: " + when {
                    delegateStatus == "gpu" -> "GPU delegate active"
                    delegateStatus == "cpu" -> "CPU (GPU off)"
                    delegateStatus == "cpu-xnnpack" -> "CPU-XNNPACK (GPU off)"
                    delegateStatus.startsWith("cpu-xnnpack-") ->
                        "CPU-XNNPACK fallback — " +
                            delegateStatus.removePrefix("cpu-xnnpack-")
                    delegateStatus.startsWith("cpu-") ->
                        "CPU fallback — " + delegateStatus.removePrefix("cpu-")
                    else -> delegateStatus
                },
                color = if (delegateStatus == "gpu") Color(0xFF1B7A43) else Indigo,
            )
            // Keep the final snapshot visible after Stop so the
            // sustained fps / verdict can be read; cleared on start.
            Button(onClick = { if (!running) snapshot = null; running = !running }) {
                Text(if (running) "Stop session" else "Record session")
            }
            Spacer(Modifier.height(10.dp))
            val snap = snapshot
            if (running && (snap == null || snap.frames == 0)) {
                Text("warming up ($config)…")
            } else if (snap != null && snap.frames > 0) {
                Text("$config  t=${snap.elapsedMs / 1000}s  frames=${snap.frames}", color = Indigo)
                Text(
                    "sustained %.1f fps (gate ≥%.0f)  overall %.1f fps".format(
                        snap.sustainedFps, BenchmarkGate.SUSTAINED_FPS_GATE, snap.overallFps,
                    ),
                )
                Text("total mean %.1f ms  p95 %.1f ms".format(snap.totalLatency.meanMs, snap.totalLatency.p95Ms))
                Text(
                    "infer mean %.1f ms  p95 %.1f ms  pre mean %.1f ms".format(
                        snap.inferenceLatency.meanMs, snap.inferenceLatency.p95Ms,
                        snap.preprocessLatency.meanMs,
                    ),
                )
                Text("10s buckets fps: " + snap.buckets.joinToString(" ") { "%.1f".format(it.fps) })
                Text(
                    "throttle ratio " +
                        (snap.throttleRatio?.let { "%.2f".format(it) } ?: "n/a") +
                        "  verdict ${snap.verdict}",
                    color = when (snap.verdict) {
                        BenchmarkVerdict.PASS -> Color(0xFF1B7A43)
                        BenchmarkVerdict.FAIL -> Vermillion
                        else -> Indigo
                    },
                )
            }
            error?.let { Text("error: $it", color = Vermillion) }
        }
    }
}

@Composable
private fun CalibrateScreen() {
    val context = LocalContext.current
    var faceSeen by remember { mutableStateOf(false) }
    var startedAt by remember { mutableLongStateOf(0L) }
    var targetSec by remember { mutableStateOf(10) }
    var progress by remember { mutableStateOf(0f) }
    val tracker = remember {
        MediaPipeFaceTracker(
            context = context,
            onResult = { result ->
                faceSeen = result.observation != null
                if (startedAt > 0L && faceSeen) {
                    progress = ((android.os.SystemClock.uptimeMillis() - startedAt) /
                        (targetSec * 1000f)).coerceIn(0f, 1f)
                }
            },
            onError = { },
            useGpu = false,
        )
    }
    DisposableEffect(Unit) { onDispose { tracker.close() } }
    Column(Modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxWidth().fillMaxHeight(0.55f)
                .clipToBounds().background(Color.Black),
        ) {
            CameraPreview(Modifier.fillMaxSize()) { bitmap, ts, captureNs ->
                tracker.onFrame(bitmap, ts, captureNs)
            }
            Text(
                if (faceSeen) "Face found — hold a neutral expression" else "Center your face",
                color = Color.White,
                modifier = Modifier.align(Alignment.BottomCenter).padding(12.dp),
            )
        }
        Column(Modifier.fillMaxWidth().weight(1f).padding(16.dp)) {
            Text("Calibrate", style = MaterialTheme.typography.headlineSmall, color = Indigo)
            Text(
                "Neutral enrollment builds your personal baseline on-device. " +
                    "It is used for normalization only, never identification.",
            )
            Spacer(Modifier.height(12.dp))
            Text("Convergence")
            LinearProgressIndicator(
                progress = { progress },
                modifier = Modifier.fillMaxWidth().height(10.dp),
                color = Vermillion, trackColor = Indigo.copy(alpha = 0.12f),
            )
            Spacer(Modifier.height(12.dp))
            Row {
                Button(onClick = {
                    targetSec = 10; progress = 0f
                    startedAt = android.os.SystemClock.uptimeMillis()
                }) { Text("Quick 10s") }
                Spacer(Modifier.width(12.dp))
                Button(onClick = {
                    targetSec = 60; progress = 0f
                    startedAt = android.os.SystemClock.uptimeMillis()
                }) { Text("Full 60s") }
            }
            if (progress >= 1f) {
                Spacer(Modifier.height(10.dp))
                Text("Enrollment window complete.", color = Color(0xFF1B7A43))
            }
        }
    }
}

@Composable
private fun SettingsScreen() {
    val context = LocalContext.current
    val settings = remember { Settings(context) }
    var gpu by remember { mutableStateOf(settings.gpuAcceleration) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    Column(
        Modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
    ) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall, color = Indigo)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Face backend", Modifier.weight(1f))
            BackendSelector(backend) { b -> backend = b; settings.faceBackend = b }
        }
        Text(
            "MediaPipe (478 landmarks + blendshapes) is the default main " +
                "path. GNM GLR (729 landmarks + solver-fitted expression) is the research path.",
            style = MaterialTheme.typography.bodySmall,
        )
        Spacer(Modifier.height(8.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("GPU acceleration", Modifier.weight(1f))
            Switch(checked = gpu, onCheckedChange = {
                gpu = it; settings.gpuAcceleration = it
            })
        }
        Spacer(Modifier.height(16.dp))
        Text("Privacy", style = MaterialTheme.typography.titleMedium, color = Indigo)
        Text(
            "All perception runs on-device. No account, no telemetry, " +
                "no network calls. Camera frames and audio are never stored or uploaded. " +
                "Emotion output is a probabilistic estimate, not a diagnosis.",
        )
        Spacer(Modifier.height(16.dp))
        Text("About", style = MaterialTheme.typography.titleMedium, color = Indigo)
        Text(
            "Mimic by Cognitech — open source, Apache License 2.0.\n" +
                "Face perception: MediaPipe Face Landmarker (Apache 2.0, Google). " +
                "Research backend: GNM Prediction GLR (Apache 2.0, Google).",
        )
    }
}
