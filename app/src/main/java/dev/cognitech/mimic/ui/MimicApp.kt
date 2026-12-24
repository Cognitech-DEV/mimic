package dev.cognitech.mimic.ui

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.PowerManager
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
import kotlinx.coroutines.delay
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.zIndex
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import dev.cognitech.mimic.base.CameraFrameFaceSource
import dev.cognitech.mimic.base.GnmGlrFaceSource
import dev.cognitech.mimic.base.MediaPipeFaceSource
import dev.cognitech.mimic.base.MicAudioSource
import dev.cognitech.mimic.camera.CameraPreview
import dev.cognitech.mimic.core.AccelerationDelegate
import dev.cognitech.mimic.core.BenchmarkGate
import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.BenchmarkSnapshot
import dev.cognitech.mimic.core.BenchmarkVerdict
import dev.cognitech.mimic.StartupGuard
import dev.cognitech.mimic.core.DebugLog
import dev.cognitech.mimic.core.FaceBackend
import dev.cognitech.mimic.core.LiveSessionCollector
import dev.cognitech.mimic.core.benchmarkEventFields
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.core.Settings
import dev.cognitech.mimic.core.formatBenchmarkLogLine
import dev.cognitech.mimic.emotion.EmotionEstimate
import dev.cognitech.mimic.emotion.EmotionLabel
import dev.cognitech.mimic.emotion.AudioWindowFeatures
import dev.cognitech.mimic.emotion.CalibrationProfile
import dev.cognitech.mimic.emotion.Phase2Models
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.tracking.FaceObservation
import dev.cognitech.mimic.ui.overlay.FaceOverlay
import dev.cognitech.mimic.ui.overlay.Indigo
import dev.cognitech.mimic.ui.overlay.OverlayMode
import dev.cognitech.mimic.ui.overlay.Vermillion
import java.util.UUID

private enum class Tab(val label: String) {
    LIVE("Live"), BENCHMARK("Benchmark"), CALIBRATE("Calibrate"), SETTINGS("Settings"),
}

/**
 * Debug-log collection gate (Kiji, 2026-12-24): nothing is recorded
 * until Start collecting; operate freely across tabs (state is in
 * DebugLog, both Settings and Benchmark show the same segment),
 * then Stop & export downloads only this segment as one JSONL file.
 */
@Composable
private fun CollectDebugLogButton() {
    val context = LocalContext.current
    var status by remember { mutableStateOf<String?>(null) }
    var state by remember { mutableStateOf(DebugLog.collectionState()) }
    var nowMs by remember { mutableLongStateOf(System.currentTimeMillis()) }
    LaunchedEffect(Unit) {
        while (true) {
            state = DebugLog.collectionState()
            nowMs = System.currentTimeMillis()
            delay(500)
        }
    }
    Column {
        if (state.collecting) {
            val elapsedSec = ((nowMs - (state.startedAtMs ?: nowMs)) / 1000)
                .coerceAtLeast(0)
            Text(
                "● Collecting debug log — ${elapsedSec}s, " +
                    "${state.eventCount} events",
                color = Vermillion,
                style = MaterialTheme.typography.bodyMedium,
            )
            Spacer(Modifier.height(4.dp))
            Button(onClick = {
                runCatching {
                    val file = DebugLog.stopCollectionAndExport(context)
                        ?: error("not collecting")
                    val uri = FileProvider.getUriForFile(
                        context, "${context.packageName}.fileprovider", file,
                    )
                    val intent = Intent(Intent.ACTION_SEND).apply {
                        type = "*/*"
                        putExtra(Intent.EXTRA_STREAM, uri)
                        putExtra(Intent.EXTRA_SUBJECT, file.name)
                        addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    }
                    context.startActivity(
                        Intent.createChooser(intent, "Export debug log"),
                    )
                    status = "exported ${file.name} (${file.length()} bytes)"
                }.onFailure { status = "export failed: ${it.message}" }
                state = DebugLog.collectionState()
            }) { Text("Stop & export debug log") }
        } else {
            Button(onClick = {
                DebugLog.startCollection(context)
                state = DebugLog.collectionState()
                status = "collecting — operate, then Stop & export"
            }) { Text("Start collecting debug log") }
        }
        Text(
            "Nothing is recorded until you start. Stop exports only " +
                "this segment: benchmark/Live/calibration lifecycle, " +
                "sync quality, device/app info. No images, no audio, " +
                "no landmarks, no identity information.",
            style = MaterialTheme.typography.bodySmall,
        )
        status?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
    }
}

private var lastRejectedCalibrationKey: String? = null

/**
 * Load the enrollment profile, logging `calibration_rejected` once
 * per distinct stale/corrupt file (old MIMC format, truncation) so
 * a silent population-baseline fallback is visible in the log.
 * Only format metadata is logged, never baseline values.
 */
private fun loadCalibrationProfile(context: Context, source: String): CalibrationProfile {
    val file = java.io.File(context.filesDir, "calibration.bin")
    if (!file.exists()) return CalibrationProfile()
    val bytes = runCatching { file.readBytes() }.getOrNull()
    val profile = bytes?.let { CalibrationProfile.decode(it) }
    if (profile != null) return profile
    // Quarantine corrupt/half-written enrollment by rename so it
    // can never break startup or be re-read every launch; the
    // population baseline is used until re-enrollment.
    val quarantined = StartupGuard.quarantineFile(file)
    val key = "${file.length()}-${file.lastModified()}"
    if (key != lastRejectedCalibrationKey) {
        lastRejectedCalibrationKey = key
        val magic = bytes?.take(4)?.map { it.toInt().toChar() }
            ?.joinToString("")?.takeIf { m -> m.all { it.isLetterOrDigit() } }
        DebugLog.record(
            "calibration_rejected",
            mapOf(
                "source" to source,
                "detected_format" to magic,
                "expected_format" to CalibrationProfile.FORMAT_VERSION,
                "file_bytes" to file.length(),
                "file_modified_ms" to file.lastModified(),
                "reason" to "unsupported_format_or_corrupt",
                "quarantined_as" to quarantined,
            ),
        )
    }
    return CalibrationProfile()
}

private fun logBackendSwitch(screen: String, from: FaceBackend, to: FaceBackend) {
    DebugLog.record(
        "backend_switch",
        mapOf("screen" to screen, "from_backend" to from.name, "to_backend" to to.name),
    )
}

private fun logDelegateChange(
    screen: String,
    from: AccelerationDelegate,
    to: AccelerationDelegate,
) {
    DebugLog.record(
        "delegate_change",
        mapOf(
            "screen" to screen,
            "from_delegate" to from.name,
            "to_delegate" to to.name,
        ),
    )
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
            // app_start is recorded by MainActivity via
            // DebugLog.init; this is a no-op safety init only.
            LaunchedEffect(Unit) { DebugLog.init(context) }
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
    delegate: AccelerationDelegate,
    onError: (String) -> Unit,
    onFrameTiming: ((Double, Double, Double) -> Unit)? = null,
): CameraFrameFaceSource = when (backend) {
    FaceBackend.MEDIAPIPE -> MediaPipeFaceSource(
        context = context, onError = onError, delegate = delegate,
        onFrameTiming = onFrameTiming,
    )
    FaceBackend.GNM_GLR -> GnmGlrFaceSource(
        context = context, precision = GlrPrecision.FP16, delegate = delegate,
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

/** Acceleration delegate dropdown: CPU-XNNPACK / GPU / NNAPI (NPU). */
@Composable
private fun DelegateSelector(
    delegate: AccelerationDelegate,
    enabled: Boolean = true,
    onSelect: (AccelerationDelegate) -> Unit,
) {
    var open by remember { mutableStateOf(false) }
    Box {
        TextButton(
            onClick = { open = true },
            enabled = enabled,
            modifier = Modifier.background(Color.White.copy(alpha = 0.92f)),
        ) { Text("Delegate: ${delegate.label}  v", color = Indigo) }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }) {
            AccelerationDelegate.entries.forEach { d ->
                DropdownMenuItem(
                    text = {
                        Text(
                            (if (d == delegate) "✓ " else "  ") + d.label,
                            color = if (d == delegate) Vermillion else Indigo,
                        )
                    },
                    onClick = { open = false; if (d != delegate) onSelect(d) },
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
    val delegate = remember { settings.accelerationDelegate }
    var latest by remember { mutableStateOf<FaceObservation?>(null) }
    var emotion by remember { mutableStateOf<EmotionEstimate?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var overlay by remember { mutableStateOf(OverlayMode.LANDMARKS) }
    var menuOpen by remember { mutableStateOf(false) }
    val calibration = remember { loadCalibrationProfile(context, "live") }
    val engine = remember {
        val json = runCatching {
            context.assets.open("emotion_classifier.json").bufferedReader().readText()
        }.getOrNull()
        val gnmJson = runCatching {
            context.assets.open("gnm_emotion_classifier.json")
                .bufferedReader().readText()
        }.getOrNull()
        val phase2Bytes = runCatching {
            context.assets.open("phase2_models.bin").readBytes()
        }.getOrNull()
        val phase2 = phase2Bytes?.let {
            runCatching { Phase2Models(it) }.getOrNull()
        }
        DebugLog.record(
            "model_load",
            mapOf(
                "backend" to "emotion",
                "model" to "phase2_models",
                "model_asset" to "phase2_models.bin",
                "model_bytes" to phase2Bytes?.size,
                "blendshape_classifier_present" to (json != null),
                "gnm_classifier_present" to (gnmJson != null),
                "calibration_enrolled" to calibration.enrolled,
                "success" to (phase2 != null),
            ),
        )
        WindowedEmotionEngine(
            phase2 = phase2,
            calibration = calibration,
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
    val source = remember(backend, delegate) {
        createFaceSource(context, backend, delegate, onError = { error = it })
    }
    // Debug-log Live summary: aggregates only, flushed on backend
    // switch / leaving the tab. No frames or landmarks are kept.
    val collector = remember(backend, delegate) {
        LiveSessionCollector(System.currentTimeMillis())
    }
    val liveSessionId = remember(backend, delegate) { UUID.randomUUID().toString() }
    val liveStartedAtMs = remember(backend, delegate) { System.currentTimeMillis() }
    val currentOverlay by rememberUpdatedState(overlay)
    DisposableEffect(source) {
        latest = null; emotion = null; error = null; engine.clearFace()
        DebugLog.record(
            "live_session_start",
            mapOf(
                "live_session_id" to liveSessionId,
                "backend" to backend.name,
                "requested_delegate" to delegate.name,
                "actual_delegate" to source.delegateLabel,
                "overlay_mode" to currentOverlay.name,
                "calibration_enrolled" to calibration.enrolled,
                "calibration_format" to CalibrationProfile.FORMAT_VERSION,
            ),
        )
        source.start { obs ->
            latest = obs
            engine.onFace(obs)
            val est = engine.estimate(obs.timestampMs)
            emotion = est
            collector.recordFrame(
                atMs = obs.timestampMs,
                backend = backend.name,
                delegate = source.delegateLabel,
                overlayMode = currentOverlay.name,
                hasFace = obs.landmarks.isNotEmpty(),
                landmarks = obs.landmarks.size / 3,
                timing = obs.timing,
            )
            est?.let {
                collector.recordEmotion(
                    probabilities = it.probabilities.mapKeys { (label, _) -> label.name },
                    topLabel = it.topLabel.name,
                    valence = it.valence,
                    arousal = it.arousal,
                    confidence = it.confidence,
                )
            }
        }
        onDispose {
            source.stop(); source.close()
            val endedAtMs = System.currentTimeMillis()
            val summary = collector.summaryFields(endedAtMs) ?: mapOf(
                "started_at_ms" to liveStartedAtMs,
                "duration_ms" to (endedAtMs - liveStartedAtMs).coerceAtLeast(0),
                "backends" to listOf(backend.name),
                "delegates" to listOf(source.delegateLabel),
                "overlay_modes" to listOf(currentOverlay.name),
                "frames" to 0,
                "face_frames" to 0,
            )
            DebugLog.record(
                "live_session_end",
                summary + mapOf(
                    "live_session_id" to liveSessionId,
                    "backend" to backend.name,
                    "requested_delegate" to delegate.name,
                    "actual_delegate" to source.delegateLabel,
                    "overlay_mode_final" to currentOverlay.name,
                    "calibration_enrolled" to calibration.enrolled,
                    "ended_reason" to "source_disposed",
                ),
            )
        }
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
                    logBackendSwitch("live", backend, b)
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
                            onClick = {
                                if (mode != overlay) {
                                    DebugLog.record(
                                        "overlay_change",
                                        mapOf(
                                            "live_session_id" to liveSessionId,
                                            "backend" to backend.name,
                                            "from_overlay" to overlay.name,
                                            "to_overlay" to mode.name,
                                        ),
                                    )
                                }
                                overlay = mode; menuOpen = false
                            },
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
                        if (label == EmotionLabel.SURPRISE) {
                            // CREMA-D has no SURPRISE class; the shipped
                            // model is 6-class. Show n/a, not a 0.00 bar
                            // that reads as a measured zero.
                            Text(
                                "n/a — not in 6-class model",
                                style = MaterialTheme.typography.bodySmall,
                                color = Indigo.copy(alpha = 0.65f),
                            )
                        } else {
                            LinearProgressIndicator(
                                progress = { p },
                                modifier = Modifier.weight(1f).height(8.dp),
                                color = if (label == est.topLabel) Vermillion else Indigo,
                                trackColor = Indigo.copy(alpha = 0.12f),
                            )
                            Text(" %.2f".format(p), color = Indigo)
                        }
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
                    (if (engine.lastAudioUsed) {
                        "face + audio fused"
                    } else {
                        "face only (no recent speech)"
                    }) + " · " + if (calibration.enrolled) {
                        "enrolled baseline"
                    } else {
                        "population baseline — enroll in Calibrate " +
                            "for personal baseline"
                    } + " · probabilistic estimate, not a diagnosis",
                    style = MaterialTheme.typography.bodySmall,
                    color = Indigo.copy(alpha = 0.65f),
                )
            }
        }
    }
}

/** Why the actual delegate differs from the request, if it does. */
private fun fallbackReason(
    requested: AccelerationDelegate,
    actualLabel: String,
): String? = when {
    requested == AccelerationDelegate.GPU && actualLabel != "gpu" ->
        actualLabel.removePrefix("cpu-xnnpack-").removePrefix("cpu-")
    requested == AccelerationDelegate.NNAPI && actualLabel != "nnapi" ->
        actualLabel.removePrefix("cpu-xnnpack-").removePrefix("cpu-")
    else -> null
}

@Composable
private fun BenchmarkScreen() {
    val context = LocalContext.current
    val settings = remember { Settings(context) }
    var delegate by remember { mutableStateOf(settings.accelerationDelegate) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    var running by remember { mutableStateOf(false) }
    var snapshot by remember { mutableStateOf<BenchmarkSnapshot?>(null) }
    var config by remember { mutableStateOf("") }
    var error by remember { mutableStateOf<String?>(null) }
    var delegateStatus by remember { mutableStateOf("not started") }
    var benchmarkId by remember { mutableStateOf<String?>(null) }
    var benchmarkStartedAtMs by remember { mutableLongStateOf(0L) }
    var lastLogMs by remember { mutableLongStateOf(0L) }
    // Thermal-status series for the debug log (elapsedMs -> status).
    val thermalSamples = remember(running, delegate, backend) {
        mutableListOf<Pair<Long, Int>>()
    }
    fun configLabel(delegate: String): String = when (backend) {
        FaceBackend.MEDIAPIPE -> "mediapipe-478-$delegate"
        FaceBackend.GNM_GLR -> "glr-fp16-$delegate"
    }
    val session = remember(running, delegate, backend) { BenchmarkSession() }
    val source = remember(running, delegate, backend) {
        if (!running) {
            null
        } else {
            var ref: CameraFrameFaceSource? = null
            createFaceSource(
                context = context,
                backend = backend,
                delegate = delegate,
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
                        val pm = context.getSystemService(Context.POWER_SERVICE)
                            as? PowerManager
                        if (pm != null &&
                            android.os.Build.VERSION.SDK_INT >= 29
                        ) {
                            thermalSamples += snap.elapsedMs to
                                pm.currentThermalStatus
                        }
                    }
                },
            ).also { src -> ref = src; src.start { }; delegateStatus = src.delegateLabel }
        }
    }
    LaunchedEffect(source) {
        source?.let { src ->
            DebugLog.record(
                "benchmark_start",
                mapOf(
                    "benchmark_session_id" to benchmarkId,
                    "backend" to backend.name,
                    "requested_delegate" to delegate.name,
                    "actual_delegate" to src.delegateLabel,
                    "precision" to if (backend == FaceBackend.GNM_GLR) {
                        GlrPrecision.FP16.name
                    } else {
                        "n/a"
                    },
                ),
            )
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
                    // benchmark_end is recorded even for an empty
                    // session so start/end always pair up.
                    DebugLog.record(
                        "benchmark_end",
                        benchmarkEventFields(
                            backend = backend.name,
                            requestedDelegate = delegate.name,
                            actualDelegate = src.delegateLabel,
                            precision = if (backend == FaceBackend.GNM_GLR) {
                                GlrPrecision.FP16.name
                            } else {
                                "n/a"
                            },
                            snapshot = snap,
                            thermalSamples = thermalSamples.toList(),
                        ) + mapOf(
                            "benchmark_session_id" to benchmarkId,
                            "started_at_ms" to benchmarkStartedAtMs,
                            "wall_duration_ms" to
                                (System.currentTimeMillis() - benchmarkStartedAtMs)
                                    .coerceAtLeast(0),
                            "success" to (snap.frames > 0),
                            "fallback_reason" to fallbackReason(
                                delegate, src.delegateLabel,
                            ),
                            "ended_reason" to "source_disposed",
                        ),
                    )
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
                    logBackendSwitch("benchmark", backend, b)
                    backend = b; settings.faceBackend = b
                    snapshot = null; error = null; delegateStatus = "not started"
                }
                if (running) Text("  stop session to switch backend")
            }
            Text(
                when (backend) {
                    FaceBackend.MEDIAPIPE ->
                        "MediaPipe Face Landmarker · 478 landmarks + 52 blendshapes · CPU / GPU (NNAPI unsupported, falls back)"
                    FaceBackend.GNM_GLR ->
                        "GNM GLR · 729 landmarks · Precision: fp16 · CPU-XNNPACK / GPU / NNAPI (NPU) delegate"
                },
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                DelegateSelector(delegate, enabled = !running) { d ->
                    logDelegateChange("benchmark", delegate, d)
                    delegate = d; settings.accelerationDelegate = d
                    snapshot = null; error = null; delegateStatus = "not started"
                }
                if (running) Text("  stop session to switch delegate")
            }
            Text(
                "Three-way comparison: run each delegate >=3 min. " +
                    "NNAPI routes to the vendor NPU/DSP when the driver " +
                    "partitions ops onto it; the status line shows the " +
                    "actual path and any fallback reason.",
                style = MaterialTheme.typography.bodySmall,
            )
            Text(
                "Records benchmark session data (fps / latency / thermal " +
                    "throttling) — not video. Camera frames are never stored.",
            )
            // Actual delegate in use, so the toggle's effect is verifiable:
            // "gpu" = GPU delegate active; "cpu*" = CPU path, suffix
            // gives the fallback reason when GPU was requested.
            Text(
                "Delegate: " + when {
                    delegateStatus == "nnapi" ->
                        "NNAPI delegate active (NPU/DSP if driver partitions)"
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
                color = if (delegateStatus == "gpu" || delegateStatus == "nnapi")
                        Color(0xFF1B7A43) else Indigo,
            )
            // Keep the final snapshot visible after Stop so the
            // sustained fps / verdict can be read; cleared on start.
            Button(onClick = {
                if (!running) {
                    snapshot = null
                    benchmarkId = UUID.randomUUID().toString()
                    benchmarkStartedAtMs = System.currentTimeMillis()
                }
                running = !running
            }) {
                Text(if (running) "Stop session" else "Record session")
            }
            Spacer(Modifier.height(8.dp))
            CollectDebugLogButton()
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
    val settings = remember { Settings(context) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    var faceSeen by remember { mutableStateOf(false) }
    var startedAt by remember { mutableLongStateOf(0L) }
    var targetSec by remember { mutableStateOf(10) }
    var progress by remember { mutableStateOf(0f) }
    var status by remember { mutableStateOf<String?>(null) }
    var calibrationId by remember { mutableStateOf<String?>(null) }
    var calibrationStartedWallMs by remember { mutableLongStateOf(0L) }
    val currentStartedAt by rememberUpdatedState(startedAt)
    val currentBackend by rememberUpdatedState(backend)
    val currentCalibrationId by rememberUpdatedState(calibrationId)
    val currentCalibrationStartedWallMs by
        rememberUpdatedState(calibrationStartedWallMs)
    val currentTargetSec by rememberUpdatedState(targetSec)
    // Neutral enrollment samples (per-frame), split into 1 s
    // subwindows at save time for clip-level mean/std.
    val faceSamples = remember(backend) {
        mutableListOf<Pair<Long, DoubleArray>>()
    }
    val audioSamples = remember {
        mutableListOf<dev.cognitech.mimic.base.AudioFrame>()
    }
    val phase2 = remember {
        runCatching {
            Phase2Models(context.assets.open("phase2_models.bin").readBytes())
        }.getOrNull()
    }
    val source = remember(backend) {
        createFaceSource(context, backend, AccelerationDelegate.CPU_XNNPACK,
            onError = { status = "error: $it" })
    }
    DisposableEffect(source) {
        source.start { obs ->
            faceSeen = obs.landmarks.isNotEmpty()
            if (startedAt > 0L && faceSeen) {
                val now = android.os.SystemClock.uptimeMillis()
                progress = ((now - startedAt) / (targetSec * 1000f))
                    .coerceIn(0f, 1f)
                val sample = when {
                    obs.expression != null ->
                        DoubleArray(383) { obs.expression[it].toDouble() }
                    obs.blendshapes.isNotEmpty() && phase2 != null ->
                        DoubleArray(52) {
                            (obs.blendshapes[phase2.blendshapeNames[it]] ?: 0f)
                                .toDouble()
                        }
                    else -> null
                }
                if (sample != null) {
                    synchronized(faceSamples) { faceSamples += now to sample }
                }
            }
        }
        onDispose { source.stop(); source.close() }
    }
    val mic = remember { MicAudioSource() }
    DisposableEffect(Unit) {
        val granted = ContextCompat.checkSelfPermission(
            context, Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED
        if (granted) mic.start { frame ->
            if (startedAt > 0L) synchronized(audioSamples) { audioSamples += frame }
        }
        onDispose {
            mic.close()
            if (currentStartedAt > 0L) {
                DebugLog.record(
                    "calibration_end",
                    mapOf(
                        "calibration_id" to currentCalibrationId,
                        "backend" to currentBackend.name,
                        "target_sec" to currentTargetSec,
                        "duration_ms" to
                            (System.currentTimeMillis() -
                                currentCalibrationStartedWallMs).coerceAtLeast(0),
                        "success" to false,
                        "enrollment_version" to CalibrationProfile.FORMAT_VERSION,
                        "failure_reason" to "abandoned_screen_left",
                    ),
                )
            }
        }
    }
    fun startCalibration(sec: Int) {
        targetSec = sec; progress = 0f
        synchronized(faceSamples) { faceSamples.clear() }
        synchronized(audioSamples) { audioSamples.clear() }
        calibrationId = UUID.randomUUID().toString()
        calibrationStartedWallMs = System.currentTimeMillis()
        startedAt = android.os.SystemClock.uptimeMillis()
        val existingFile = java.io.File(context.filesDir, "calibration.bin")
        DebugLog.record(
            "calibration_start",
            mapOf(
                "calibration_id" to calibrationId,
                "backend" to backend.name,
                "target_sec" to sec,
                "enrollment_version" to CalibrationProfile.FORMAT_VERSION,
                "existing_calibration_present" to existingFile.exists(),
                "existing_calibration_modified_ms" to
                    if (existingFile.exists()) existingFile.lastModified() else null,
            ),
        )
    }
    fun finishEnrollment() {
        val models = phase2
        if (models == null) {
            status = "phase2 model asset missing"
            DebugLog.record(
                "calibration_end",
                mapOf(
                    "calibration_id" to calibrationId,
                    "backend" to backend.name,
                    "target_sec" to targetSec,
                    "duration_ms" to
                        (System.currentTimeMillis() - calibrationStartedWallMs)
                            .coerceAtLeast(0),
                    "success" to false,
                    "enrollment_version" to CalibrationProfile.FORMAT_VERSION,
                    "failure_reason" to "phase2_model_missing",
                ),
            )
            startedAt = 0L
            return
        }
        val existing = loadCalibrationProfile(context, "calibrate")
        // 1 s subwindow clip-level features -> neutral mean/std.
        fun subwindowFeatures(
            samples: List<Pair<Long, DoubleArray>>, peakAbs: Boolean,
        ): List<DoubleArray> {
            if (samples.isEmpty()) return emptyList()
            val t0 = samples.first().first
            return samples.groupBy { (it.first - t0) / 1000 }.values
                .filter { it.size >= 3 }
                .map { group ->
                    val dim = group.first().second.size
                    DoubleArray(dim * 2) { i ->
                        val d = i % dim
                        if (i < dim) {
                            group.sumOf { it.second[d] } / group.size
                        } else if (peakAbs) {
                            group.maxOf { kotlin.math.abs(it.second[d]) }
                        } else {
                            group.maxOf { it.second[d] }
                        }
                    }
                }
        }
        fun meanOf(rows: List<DoubleArray>, dim: Int): FloatArray =
            FloatArray(dim) { d ->
                (rows.sumOf { it[d] } / rows.size).toFloat()
            }
        fun stdOf(rows: List<DoubleArray>, dim: Int): FloatArray =
            FloatArray(dim) { d ->
                val m = rows.sumOf { it[d] } / rows.size
                kotlin.math.sqrt(
                    rows.sumOf { (it[d] - m) * (it[d] - m) } / rows.size,
                ).toFloat()
            }
        var profile = existing.copy(enrolled = true)
        val faceRows = synchronized(faceSamples) {
            subwindowFeatures(faceSamples.toList(), backend == FaceBackend.GNM_GLR)
        }
        if (faceRows.isNotEmpty()) {
            profile = if (backend == FaceBackend.GNM_GLR) {
                profile.copy(
                    gnmNeutralMean = meanOf(faceRows, 383),
                    gnmNeutralStd = stdOf(faceRows, 766),
                )
            } else {
                profile.copy(blendshapeNeutralMean = meanOf(faceRows, 52))
            }
        }
        val audioRows = synchronized(audioSamples) {
            val frames = audioSamples.toList()
            if (frames.isEmpty()) {
                emptyList()
            } else {
                // 2.5 s chunks = live segment length; chunks without
                // enough speech are skipped so the neutral baseline
                // is speech, not silence (live-bias fix: 1 s chunks
                // made duration/voiced-ratio stats mismatch live).
                val t0 = frames.first().timestampMs
                frames.groupBy { (it.timestampMs - t0) / 2500 }.values
                    .filter { chunk ->
                        chunk.size >= 40 &&
                            chunk.count { it.voiced }.toFloat() /
                            chunk.size >= 0.2f
                    }
                    .mapNotNull { AudioWindowFeatures.compute(it) }
            }
        }
        if (audioRows.isNotEmpty()) {
            profile = profile.copy(
                audioNeutralMean = meanOf(audioRows, 33),
                audioNeutralStd = stdOf(audioRows, 33),
            )
        }
        DebugLog.breadcrumb(
            "calibration_save",
            mapOf("backend" to backend.name),
        )
        val saveResult = runCatching {
            // Atomic save: tmp file + rename, so a crash mid-write
            // can never leave a half-written calibration.bin.
            val tmp = java.io.File(context.filesDir, "calibration.bin.tmp")
            tmp.writeBytes(profile.encode())
            val target = java.io.File(context.filesDir, "calibration.bin")
            if (!tmp.renameTo(target)) {
                target.writeBytes(profile.encode())
                tmp.delete()
            }
            status = "Saved neutral calibration " +
                "(${faceRows.size} face subwindows + ${audioRows.size} " +
                "audio segments, ${backend.label})." +
                if (audioRows.isEmpty()) {
                    " No speech detected: audio baseline not saved — " +
                        "speak neutrally and re-enroll."
                } else {
                    ""
                }
        }
        saveResult.onFailure { status = "save failed: ${it.message}" }
        DebugLog.record(
            "calibration_end",
            mapOf(
                "calibration_id" to calibrationId,
                "backend" to backend.name,
                "target_sec" to targetSec,
                "duration_ms" to
                    (System.currentTimeMillis() - calibrationStartedWallMs)
                        .coerceAtLeast(0),
                "success" to saveResult.isSuccess,
                "enrollment_version" to CalibrationProfile.FORMAT_VERSION,
                "face_subwindows" to faceRows.size,
                "audio_segments" to audioRows.size,
                "face_saved" to faceRows.isNotEmpty(),
                "audio_saved" to audioRows.isNotEmpty(),
                "failure_reason" to saveResult.exceptionOrNull()?.message,
            ),
        )
        startedAt = 0L
    }
    Column(Modifier.fillMaxSize()) {
        Box(
            Modifier.fillMaxWidth().fillMaxHeight(0.55f)
                .clipToBounds().background(Color.Black),
        ) {
            CameraPreview(Modifier.fillMaxSize()) { bitmap, ts, captureNs ->
                source.onFrame(bitmap, ts, captureNs)
            }
            Box(Modifier.align(Alignment.TopStart).padding(10.dp)) {
                BackendSelector(backend) { b ->
                    if (startedAt > 0L) {
                        DebugLog.record(
                            "calibration_end",
                            mapOf(
                                "calibration_id" to calibrationId,
                                "backend" to backend.name,
                                "target_sec" to targetSec,
                                "duration_ms" to
                                    (System.currentTimeMillis() -
                                        calibrationStartedWallMs).coerceAtLeast(0),
                                "success" to false,
                                "enrollment_version" to
                                    CalibrationProfile.FORMAT_VERSION,
                                "failure_reason" to "abandoned_backend_switch",
                            ),
                        )
                        startedAt = 0L; progress = 0f
                    }
                    logBackendSwitch("calibrate", backend, b)
                    backend = b; settings.faceBackend = b
                }
            }
            Text(
                if (faceSeen) {
                    "Face found — hold a neutral expression, speak neutrally"
                } else {
                    "Center your face"
                },
                color = Color.White,
                modifier = Modifier.align(Alignment.BottomCenter).padding(12.dp),
            )
        }
        Column(Modifier.fillMaxWidth().weight(1f).padding(16.dp)) {
            Text("Calibrate", style = MaterialTheme.typography.headlineSmall, color = Indigo)
            Text(
                "Neutral enrollment builds your personal baseline on-device " +
                    "(face + voice). It is used for normalization only, " +
                    "never identification. Enroll once per backend.",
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
                Button(onClick = { startCalibration(10) }) {
                    Text("Quick 10s")
                }
                Spacer(Modifier.width(12.dp))
                Button(onClick = { startCalibration(60) }) {
                    Text("Full 60s")
                }
            }
            if (progress >= 1f && startedAt > 0L) {
                Spacer(Modifier.height(10.dp))
                Button(onClick = { finishEnrollment() }) {
                    Text("Save calibration")
                }
            }
            status?.let {
                Spacer(Modifier.height(10.dp))
                Text(it, color = Indigo)
            }
        }
    }
}

@Composable
private fun SettingsScreen() {
    val context = LocalContext.current
    val settings = remember { Settings(context) }
    var delegate by remember { mutableStateOf(settings.accelerationDelegate) }
    var backend by remember { mutableStateOf(settings.faceBackend) }
    Column(
        Modifier.fillMaxSize().padding(16.dp).verticalScroll(rememberScrollState()),
    ) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall, color = Indigo)
        StartupGuard.safeModeNotice?.let { notice ->
            Text(notice, color = Vermillion, style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.height(8.dp))
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Face backend", Modifier.weight(1f))
            BackendSelector(backend) { b ->
                logBackendSwitch("settings", backend, b)
                backend = b; settings.faceBackend = b
            }
        }
        Text(
            "MediaPipe (478 landmarks + blendshapes) is the default main " +
                "path. GNM GLR (729 landmarks + solver-fitted expression) is the research path.",
            style = MaterialTheme.typography.bodySmall,
        )
        Spacer(Modifier.height(8.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Acceleration delegate", Modifier.weight(1f))
            DelegateSelector(delegate) { d ->
                logDelegateChange("settings", delegate, d)
                delegate = d; settings.accelerationDelegate = d
            }
        }
        Text(
            "CPU-XNNPACK is the default. GPU / NNAPI (vendor NPU via " +
                "NNAPI driver, GLR backend) are opt-in on device; " +
                "compare all three on the Benchmark tab.",
            style = MaterialTheme.typography.bodySmall,
        )
        Spacer(Modifier.height(16.dp))
        Text("Debug log", style = MaterialTheme.typography.titleMedium, color = Indigo)
        Text(
            "Real-device data collection for development: benchmark " +
                "sessions (delegate, fps/latency/thermal series), Live " +
                "session summaries, timestamp sync quality, device/app " +
                "info — structured JSONL, exported as one file only " +
                "when you stop a collection. No images, no audio, no " +
                "landmarks, no identity information.",
            style = MaterialTheme.typography.bodySmall,
        )
        Spacer(Modifier.height(8.dp))
        CollectDebugLogButton()
        Spacer(Modifier.height(8.dp))
        var cleared by remember { mutableStateOf(false) }
        TextButton(onClick = { cleared = DebugLog.clear() }) {
            Text(if (cleared) "Debug log cleared" else "Clear debug log", color = Vermillion)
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
