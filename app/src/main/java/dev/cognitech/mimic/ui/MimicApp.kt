package dev.cognitech.mimic.ui

import android.Manifest
import android.util.Log
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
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
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import dev.cognitech.mimic.base.GnmGlrFaceSource
import dev.cognitech.mimic.camera.CameraPreview
import dev.cognitech.mimic.core.BenchmarkGate
import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.BenchmarkSnapshot
import dev.cognitech.mimic.core.BenchmarkVerdict
import dev.cognitech.mimic.core.GlrPrecision
import dev.cognitech.mimic.core.formatBenchmarkLogLine
import dev.cognitech.mimic.emotion.EmotionEstimate
import dev.cognitech.mimic.base.MicAudioSource
import dev.cognitech.mimic.core.Settings
import dev.cognitech.mimic.emotion.WindowedEmotionEngine
import dev.cognitech.mimic.tracking.MediaPipeFaceTracker
import dev.cognitech.mimic.tracking.TrackingResult

@Composable
fun MimicApp() {
    MaterialTheme {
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
                if (!hasPermission) permissionLauncher.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO))
            }

            if (hasPermission) {
                TrackingScreen()
            } else {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(24.dp),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    Text("Mimic", style = MaterialTheme.typography.headlineLarge)
                    Text(
                        "Camera and microphone permissions power on-device perception. " +
                            "Frames and audio are processed entirely on this device " +
                            "and never stored or uploaded.",
                        style = MaterialTheme.typography.bodyMedium,
                    )
                    Button(onClick = { permissionLauncher.launch(arrayOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO)) }) {
                        Text("Grant camera permission")
                    }
                }
            }
        }
    }
}

@Composable
private fun TrackingScreen() {
    val context = LocalContext.current
    var latest by remember { mutableStateOf<TrackingResult?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var resultCount by remember { mutableLongStateOf(0L) }
    var windowStartMs by remember { mutableLongStateOf(0L) }
    var fps by remember { mutableStateOf(0f) }
    var avgInferenceMs by remember { mutableStateOf(0f) }
    var emotion by remember { mutableStateOf<EmotionEstimate?>(null) }
    val emotionEngine = remember { WindowedEmotionEngine() }
    val settings = remember { Settings(context) }
    var gpuEnabled by remember { mutableStateOf(settings.gpuAcceleration) }
    // GLR benchmark mode (research path; MediaPipe stays the default
    // main path). Toggling it or the GPU switch starts a fresh
    // session for that path: fp16 + CPU XNNPACK, or fp16 + GPU.
    var benchmarkEnabled by remember { mutableStateOf(false) }
    var benchmarkSnapshot by remember { mutableStateOf<BenchmarkSnapshot?>(null) }
    var benchmarkConfig by remember { mutableStateOf("") }
    val benchmarkSession = remember(benchmarkEnabled, gpuEnabled) { BenchmarkSession() }
    var lastBenchmarkLogMs by remember { mutableLongStateOf(0L) }
    val glrSource = remember(benchmarkEnabled, gpuEnabled) {
        if (!benchmarkEnabled) {
            null
        } else {
            var sourceRef: GnmGlrFaceSource? = null
            GnmGlrFaceSource(
                context = context,
                precision = GlrPrecision.FP16,
                useGpu = gpuEnabled,
                onError = { message -> error = message },
                onFrameTiming = { preprocessMs, inferenceMs, totalMs ->
                    val now = android.os.SystemClock.elapsedRealtime()
                    benchmarkSession.record(now, preprocessMs, inferenceMs, totalMs)
                    val snapshot = benchmarkSession.snapshot(now)
                    benchmarkSnapshot = snapshot
                    benchmarkConfig =
                        "glr-fp16-${sourceRef?.delegateLabel ?: "unknown"}"
                    if (now - lastBenchmarkLogMs >= 5_000L) {
                        lastBenchmarkLogMs = now
                        Log.i(
                            "MimicBenchmark",
                            formatBenchmarkLogLine(benchmarkConfig, snapshot),
                        )
                    }
                },
            ).also { source ->
                sourceRef = source
                source.start { observation ->
                    latest = TrackingResult(observation, 0L, 448, 448)
                }
            }
        }
    }
    DisposableEffect(glrSource) {
        onDispose {
            glrSource?.let { source ->
                val snapshot = benchmarkSession.snapshot(
                    android.os.SystemClock.elapsedRealtime(),
                )
                if (snapshot.frames > 0) {
                    Log.i(
                        "MimicBenchmark",
                        "FINAL " + formatBenchmarkLogLine(
                            "glr-fp16-${source.delegateLabel}",
                            snapshot,
                        ),
                    )
                }
                source.close()
            }
        }
    }

    val tracker = remember(gpuEnabled) {
        MediaPipeFaceTracker(
            context = context,
            onResult = { result ->
                latest = result
                result.observation?.let { obs ->
                    emotionEngine.onFace(obs)
                    emotion = emotionEngine.estimate(obs.timestampMs)
                }
                val now = android.os.SystemClock.uptimeMillis()
                if (windowStartMs == 0L) windowStartMs = now
                resultCount++
                avgInferenceMs = if (avgInferenceMs == 0f) {
                    result.inferenceMs.toFloat()
                } else {
                    avgInferenceMs * 0.9f + result.inferenceMs * 0.1f
                }
                val elapsed = now - windowStartMs
                if (elapsed >= 1000L) {
                    fps = resultCount * 1000f / elapsed
                    resultCount = 0L
                    windowStartMs = now
                }
            },
            onError = { message -> error = message },
            useGpu = gpuEnabled,
        )
    }
    // Voice base stream: starts only if RECORD_AUDIO is already granted;
    // emotion degrades to face-only otherwise.
    val mic = remember { MicAudioSource() }
    DisposableEffect(Unit) {
        val granted = androidx.core.content.ContextCompat.checkSelfPermission(
            context, Manifest.permission.RECORD_AUDIO,
        ) == android.content.pm.PackageManager.PERMISSION_GRANTED
        if (granted) mic.start { frame -> emotionEngine.onAudio(frame) }
        onDispose { mic.close() }
    }

    DisposableEffect(tracker) {
        onDispose { tracker.close() }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        CameraPreview(
            modifier = Modifier.fillMaxSize(),
            onFrame = { bitmap, timestampMs, captureNs ->
                    if (benchmarkEnabled) {
                        glrSource?.onFrame(bitmap, timestampMs, captureNs)
                    } else {
                        tracker.onFrame(bitmap, timestampMs, captureNs)
                    }
                },
        )

        // Landmark overlay. Coordinates are normalized in the analysis
        // bitmap; preview uses FILL_CENTER, so alignment is approximate
        // until the v0.3 split-view layout lands.
        val observation = latest?.observation
        if (observation != null) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val flat = observation.landmarks
                var i = 0
                while (i < flat.size) {
                    drawCircle(
                        color = Color(0xFF00E5FF),
                        radius = 2.5f,
                        center = Offset(flat[i] * size.width, flat[i + 1] * size.height),
                    )
                    i += 3
                }
            }
        }

        Column(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(12.dp)
                .background(Color.Black.copy(alpha = 0.55f))
                .padding(10.dp),
        ) {
            val blendshapes = observation?.blendshapes.orEmpty()
            fun score(name: String): String =
                blendshapes[name]?.let { "%.2f".format(it) } ?: "--"
            Text("fps %.1f  inference %.0f ms".format(fps, avgInferenceMs), color = Color.White)
            Text(
                "landmarks ${observation?.let { it.landmarks.size / 3 } ?: 0}  " +
                    "blendshapes ${blendshapes.size}",
                color = Color.White,
            )
            Text(
                "jawOpen ${score("jawOpen")}  smile ${score("mouthSmileLeft")}/${score("mouthSmileRight")}",
                color = Color.White,
            )
            Text(
                "blink ${score("eyeBlinkLeft")}/${score("eyeBlinkRight")}  " +
                    "brow ${score("browInnerUp")}",
                color = Color.White,
            )
            emotion?.let { estimate ->
                Text(
                    "emotion ${estimate.topLabel} %.2f  valence %.2f  arousal %.2f".format(
                        estimate.topProbability,
                        estimate.valence,
                        estimate.arousal,
                    ),
                    color = Color(0xFFB9F6CA),
                )
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("GPU acceleration", color = Color.White)
                Switch(
                    checked = gpuEnabled,
                    onCheckedChange = {
                        gpuEnabled = it
                        settings.gpuAcceleration = it
                    },
                )
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("GLR benchmark (fp16)", color = Color.White)
                Switch(
                    checked = benchmarkEnabled,
                    onCheckedChange = {
                        benchmarkEnabled = it
                        benchmarkSnapshot = null
                        lastBenchmarkLogMs = 0L
                    },
                )
            }
            if (benchmarkEnabled) {
                val snapshot = benchmarkSnapshot
                if (snapshot == null || snapshot.frames == 0) {
                    Text(
                        "benchmark warming up ($benchmarkConfig)…",
                        color = Color(0xFFFFF59D),
                    )
                } else {
                    Text(
                        "$benchmarkConfig  t=${snapshot.elapsedMs / 1000}s" +
                            "  frames=${snapshot.frames}",
                        color = Color(0xFFFFF59D),
                    )
                    Text(
                        "sustained %.1f fps (gate ≥%.0f)  overall %.1f fps".format(
                            snapshot.sustainedFps,
                            BenchmarkGate.SUSTAINED_FPS_GATE,
                            snapshot.overallFps,
                        ),
                        color = Color.White,
                    )
                    Text(
                        "total mean %.1f ms p95 %.1f ms".format(
                            snapshot.totalLatency.meanMs,
                            snapshot.totalLatency.p95Ms,
                        ),
                        color = Color.White,
                    )
                    Text(
                        "infer mean %.1f ms p95 %.1f ms  pre mean %.1f ms".format(
                            snapshot.inferenceLatency.meanMs,
                            snapshot.inferenceLatency.p95Ms,
                            snapshot.preprocessLatency.meanMs,
                        ),
                        color = Color.White,
                    )
                    Text(
                        "10s buckets fps: " +
                            snapshot.buckets.joinToString(" ") { "%.1f".format(it.fps) },
                        color = Color.White,
                    )
                    Text(
                        "throttle ratio " +
                            (snapshot.throttleRatio?.let { "%.2f".format(it) } ?: "n/a") +
                            "  verdict ${snapshot.verdict}",
                        color = when (snapshot.verdict) {
                            BenchmarkVerdict.PASS -> Color(0xFFB9F6CA)
                            BenchmarkVerdict.FAIL -> Color(0xFFFF8A80)
                            else -> Color(0xFFFFF59D)
                        },
                    )
                }
            }
            error?.let { Text("error: $it", color = Color(0xFFFF8A80)) }
        }
    }
}
