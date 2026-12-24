package dev.cognitech.mimic.core

import android.content.Context
import android.os.Build
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.base.syncHealth
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * On-device debug log for real-device data collection (Kiji,
 * 2026-12-24): structured JSONL events the user exports as a single
 * file and sends back for analysis.
 *
 * Privacy contract: events contain measurements and aggregates only
 * (fps/latency/thermal series, backend/delegate labels, emotion
 * probability aggregates, sync quality, device model). Camera frames,
 * audio, landmarks, and identity information are never recorded.
 * Nothing leaves the device until the user taps Export and picks a
 * destination in the share sheet.
 *
 * Storage: append-only file in app-private storage, size-capped;
 * export writes header + events to one shareable file in cache.
 */
object DebugLog {
    private const val FILE_NAME = "mimic-debug-log.jsonl"
    private const val MAX_BYTES = 2L * 1024 * 1024
    private const val MAX_MEMORY_LINES = 2000

    private val memoryLines = ArrayDeque<String>()
    private var logFile: File? = null

    @Synchronized
    fun init(context: Context) {
        if (logFile == null) {
            logFile = File(context.filesDir, FILE_NAME)
        }
    }

    /** Append one event. Field values: String/Number/Boolean/List/Map/null. */
    @Synchronized
    fun record(type: String, fields: Map<String, Any?> = emptyMap()) {
        val line = encodeJsonLine(type, System.currentTimeMillis(), fields)
        memoryLines.addLast(line)
        while (memoryLines.size > MAX_MEMORY_LINES) memoryLines.removeFirst()
        val file = logFile ?: return
        runCatching {
            if (file.exists() && file.length() > MAX_BYTES) {
                // Rotate: keep the newest half of the in-memory lines.
                val keep = memoryLines.drop(memoryLines.size / 2)
                file.writeText(keep.joinToString("\n", postfix = "\n"))
            } else {
                file.appendText(line + "\n")
            }
        }
    }

    @Synchronized
    fun lineCount(): Int = memoryLines.size

    @Synchronized
    fun clear() {
        memoryLines.clear()
        runCatching { logFile?.delete() }
    }

    /**
     * Write the single export file: an `export_header` line (device,
     * app version, privacy note) followed by every stored event
     * (file contents if present, else in-memory lines).
     */
    @Synchronized
    fun exportFile(context: Context): File {
        init(context)
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val out = File(dir, "mimic-debug-$stamp.jsonl")
        val stored = logFile?.takeIf { it.exists() && it.length() > 0 }
            ?.readLines()?.filter { it.isNotBlank() }
            ?: memoryLines.toList()
        out.bufferedWriter().use { writer ->
            writer.write(
                encodeJsonLine(
                    "export_header",
                    System.currentTimeMillis(),
                    deviceAndAppFields(context) + mapOf(
                        "event_count" to stored.size,
                        "privacy" to "measurements and aggregates only; " +
                            "no camera frames, no audio, no landmarks, " +
                            "no identity information",
                    ),
                ),
            )
            writer.newLine()
            stored.forEach { writer.write(it); writer.newLine() }
        }
        return out
    }

    private fun deviceAndAppFields(context: Context): Map<String, Any?> {
        val pkg = runCatching {
            context.packageManager.getPackageInfo(context.packageName, 0)
        }.getOrNull()
        return linkedMapOf(
            "device_manufacturer" to Build.MANUFACTURER,
            "device_model" to Build.MODEL,
            "device_product" to Build.PRODUCT,
            "soc_model" to if (Build.VERSION.SDK_INT >= 31) Build.SOC_MODEL else null,
            "hardware" to Build.HARDWARE,
            "board" to Build.BOARD,
            "android_release" to Build.VERSION.RELEASE,
            "android_sdk" to Build.VERSION.SDK_INT,
            "supported_abis" to Build.SUPPORTED_ABIS.toList(),
            "app_version_name" to pkg?.versionName,
            "app_version_code" to pkg?.let {
                if (Build.VERSION.SDK_INT >= 28) it.longVersionCode else @Suppress("DEPRECATION") it.versionCode.toLong()
            },
        )
    }
}

/** One JSONL line: {"type":...,"ts_ms":...,"iso":..., ...fields}. Pure. */
fun encodeJsonLine(type: String, tsMs: Long, fields: Map<String, Any?>): String {
    val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSXXX", Locale.US)
        .format(Date(tsMs))
    val all = linkedMapOf<String, Any?>("type" to type, "ts_ms" to tsMs, "iso" to iso)
    all.putAll(fields)
    return encodeJsonValue(all)
}

/** Minimal JSON encoder for the value shapes DebugLog records. Pure. */
fun encodeJsonValue(value: Any?): String = when (value) {
    null -> "null"
    is Boolean -> value.toString()
    is Int, is Long, is Short, is Byte -> value.toString()
    is Double -> if (value.isFinite()) trimNumber(value) else "null"
    is Float -> if (value.isFinite()) trimNumber(value.toDouble()) else "null"
    is String -> encodeJsonString(value)
    is Enum<*> -> encodeJsonString(value.name)
    is Map<*, *> -> value.entries.joinToString(",", "{", "}") { (k, v) ->
        encodeJsonString(k.toString()) + ":" + encodeJsonValue(v)
    }
    is Iterable<*> -> value.joinToString(",", "[", "]") { encodeJsonValue(it) }
    is Array<*> -> value.joinToString(",", "[", "]") { encodeJsonValue(it) }
    else -> encodeJsonString(value.toString())
}

private fun trimNumber(value: Double): String =
    if (value == value.toLong().toDouble() && kotlin.math.abs(value) < 1e15) {
        value.toLong().toString()
    } else {
        "%.6f".format(Locale.US, value).trimEnd('0').trimEnd('.')
    }

private fun encodeJsonString(s: String): String = buildString {
    append('"')
    for (c in s) {
        when (c) {
            '"' -> append("\\\"")
            '\\' -> append("\\\\")
            '\n' -> append("\\n")
            '\r' -> append("\\r")
            '\t' -> append("\\t")
            else -> if (c < ' ') append("\\u%04x".format(c.code)) else append(c)
        }
    }
    append('"')
}

/** Latency summary as log fields. Pure. */
fun latencyFields(prefix: String, summary: LatencySummary): Map<String, Any?> =
    linkedMapOf(
        "${prefix}_count" to summary.count,
        "${prefix}_mean_ms" to summary.meanMs,
        "${prefix}_p50_ms" to summary.p50Ms,
        "${prefix}_p95_ms" to summary.p95Ms,
        "${prefix}_max_ms" to summary.maxMs,
    )

/**
 * Fields for a `benchmark_session` event: config (backend, requested
 * vs actual delegate, precision), fps/latency summaries, the 10 s
 * bucket fps series (thermal time series), thermal-status samples
 * (elapsed_s to PowerManager thermal status), and verdict. Pure.
 */
fun benchmarkEventFields(
    backend: String,
    requestedDelegate: String,
    actualDelegate: String,
    precision: String,
    snapshot: BenchmarkSnapshot,
    thermalSamples: List<Pair<Long, Int>>,
): Map<String, Any?> = linkedMapOf<String, Any?>(
    "backend" to backend,
    "requested_delegate" to requestedDelegate,
    "actual_delegate" to actualDelegate,
    "precision" to precision,
    "elapsed_ms" to snapshot.elapsedMs,
    "frames" to snapshot.frames,
    "warmup_frames" to snapshot.warmupFramesSeen,
    "overall_fps" to snapshot.overallFps,
    "sustained_fps" to snapshot.sustainedFps,
    "sustained_gate_fps" to BenchmarkGate.SUSTAINED_FPS_GATE,
    "throttle_ratio" to snapshot.throttleRatio,
    "verdict" to snapshot.verdict.name,
    "buckets" to snapshot.buckets.map { bucket ->
        linkedMapOf<String, Any?>(
            "start_s" to bucket.startSec,
            "frames" to bucket.frames,
            "fps" to bucket.fps,
            "mean_latency_ms" to bucket.meanLatencyMs,
        )
    },
    "thermal_samples" to thermalSamples.map { (elapsedMs, status) ->
        linkedMapOf<String, Any?>("elapsed_ms" to elapsedMs, "thermal_status" to status)
    },
) + latencyFields("total_latency", snapshot.totalLatency) +
    latencyFields("inference_latency", snapshot.inferenceLatency) +
    latencyFields("preprocess_latency", snapshot.preprocessLatency)

/**
 * Aggregates one Live session into a `live_session` event: backend,
 * overlay modes used, frame counts and fps, emotion probability
 * distribution (mean per label + top-label counts), mean
 * valence/arousal/confidence, and timestamp sync quality from the
 * observations' SignalTiming. No frames, audio, or landmarks kept.
 */
class LiveSessionCollector(private val startedAtMs: Long) {
    private var frames = 0
    private var faceFrames = 0
    private var firstFrameMs: Long? = null
    private var lastFrameMs: Long? = null
    private val overlayModes = linkedSetOf<String>()
    private val backends = linkedSetOf<String>()
    private val delegates = linkedSetOf<String>()
    private var emotionSamples = 0
    private val probSums = mutableMapOf<String, Double>()
    private val topCounts = mutableMapOf<String, Int>()
    private var valenceSum = 0.0
    private var arousalSum = 0.0
    private var confidenceSum = 0.0
    private val timings = ArrayDeque<SignalTiming>()
    private var landmarkCount = 0

    @Synchronized
    fun recordFrame(
        atMs: Long,
        backend: String,
        delegate: String,
        overlayMode: String,
        hasFace: Boolean,
        landmarks: Int,
        timing: SignalTiming?,
    ) {
        frames++
        if (hasFace) faceFrames++
        if (firstFrameMs == null) firstFrameMs = atMs
        lastFrameMs = atMs
        backends += backend
        delegates += delegate
        overlayModes += overlayMode
        if (landmarks > 0) landmarkCount = landmarks
        if (timing != null) {
            timings.addLast(timing)
            while (timings.size > 600) timings.removeFirst()
        }
    }

    @Synchronized
    fun recordEmotion(
        probabilities: Map<String, Float>,
        topLabel: String,
        valence: Float,
        arousal: Float,
        confidence: Float,
    ) {
        emotionSamples++
        probabilities.forEach { (label, p) ->
            probSums[label] = (probSums[label] ?: 0.0) + p
        }
        topCounts[topLabel] = (topCounts[topLabel] ?: 0) + 1
        valenceSum += valence
        arousalSum += arousal
        confidenceSum += confidence
    }

    @Synchronized
    fun hasData(): Boolean = frames > 0

    /** Event fields, or null when nothing was recorded. */
    @Synchronized
    fun summaryFields(endedAtMs: Long): Map<String, Any?>? {
        if (frames == 0) return null
        val spanMs = ((lastFrameMs ?: endedAtMs) - (firstFrameMs ?: startedAtMs))
            .coerceAtLeast(1)
        val health = if (timings.isNotEmpty()) syncHealth(timings.toList()) else null
        return linkedMapOf(
            "started_at_ms" to startedAtMs,
            "duration_ms" to (endedAtMs - startedAtMs).coerceAtLeast(0),
            "backends" to backends.toList(),
            "delegates" to delegates.toList(),
            "overlay_modes" to overlayModes.toList(),
            "frames" to frames,
            "face_frames" to faceFrames,
            "landmark_count" to landmarkCount,
            "mean_fps" to frames * 1000.0 / spanMs,
            "emotion_samples" to emotionSamples,
            "emotion_mean_probabilities" to if (emotionSamples > 0) {
                probSums.mapValues { (_, sum) -> sum / emotionSamples }
            } else {
                emptyMap<String, Double>()
            },
            "emotion_top_counts" to topCounts.toMap(),
            "mean_valence" to if (emotionSamples > 0) valenceSum / emotionSamples else null,
            "mean_arousal" to if (emotionSamples > 0) arousalSum / emotionSamples else null,
            "mean_confidence" to if (emotionSamples > 0) confidenceSum / emotionSamples else null,
            "sync" to health?.let {
                linkedMapOf<String, Any?>(
                    "sample_count" to it.sampleCount,
                    "median_interval_ms" to it.medianIntervalNs / 1e6,
                    "jitter_ms" to it.jitterNs / 1e6,
                    "dropped_estimate" to it.droppedEstimate,
                    "mean_latency_ms" to it.meanLatencyNs?.div(1e6),
                    "capture_clock" to timings.lastOrNull()?.captureClock?.name,
                    "produced_clock" to timings.lastOrNull()?.producedClock?.name,
                )
            },
        )
    }
}
