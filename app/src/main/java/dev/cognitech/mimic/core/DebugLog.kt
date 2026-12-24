package dev.cognitech.mimic.core

import android.content.Context
import android.os.Build
import dev.cognitech.mimic.BuildConfig
import java.util.UUID
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.base.syncHealth
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * On-device debug log for real-device data collection (Kiji,
 * 2026-12-24): structured JSONL events the user exports as a single
 * file and sends back for analysis.
 *
 * Lifecycle schema v2 (Kiji, 2026-12-24): every event carries a
 * monotonically increasing `seq`, the process `session_id`, and the
 * build identity (`build_id` = git commit + build time, version
 * name/code), so an exported file — or any fragment of it — answers
 * which build produced it. Start/end pairs bracket every session:
 * app_start/app_end, calibration_start/calibration_end,
 * live_session_start/live_session_end,
 * benchmark_start/benchmark_end, plus backend_switch,
 * delegate_change, delegate_fallback, model_load, overlay_change,
 * calibration_rejected, log_cleared and the export_header written
 * at export time (coverage range + event/type counts). A missing
 * app_end before the next app_start means the previous process was
 * killed; app_start reports that as previous_session_closed=false.
 *
 * Collection gate (Kiji, 2026-12-24): nothing is recorded until
 * the user taps Start collecting (Settings or Benchmark); Stop &
 * export ends the segment and exports only that segment (seq
 * range). `collection_start` carries the device/build/calibration
 * snapshot so a segment is self-contained even though app_start
 * before it was not recorded. An unmatched collection_start found
 * at init (process killed mid-collection) resumes collecting.
 *
 * Crash capture (Kiji, 2026-12-24): an UncaughtExceptionHandler
 * persists a `crash` event (thread, exception, capped stack trace,
 * build identity, last lifecycle events) to a dedicated crash file
 * with fsync, bypassing the collection gate — a crash the user
 * cannot explain must still leave a record. The next launch imports
 * it into the log, and app_start / collection_start / export_header
 * carry a previous_crash_* summary. Native crashes (SIGSEGV in a
 * delegate/interpreter) cannot be caught by any Java handler; for
 * those, `breadcrumb` events are flushed to disk (fsync) immediately
 * before risky native operations, so the last breadcrumb in the
 * exported log names the operation that died.
 *
 * Privacy contract: events contain measurements and aggregates only
 * (fps/latency/thermal series, backend/delegate labels, emotion
 * probability aggregates, sync quality, device model). Camera frames,
 * audio, landmarks, calibration baseline values, and identity
 * information are never recorded. Nothing leaves the device until
 * the user taps Export and picks a destination in the share sheet.
 *
 * Storage: append-only file in app-private storage, size-capped;
 * export writes header + events to one shareable file in cache.
 */
object DebugLog {
    const val SCHEMA_VERSION = 2
    private const val FILE_NAME = "mimic-debug-log.jsonl"
    private const val CRASH_FILE_NAME = "mimic-last-crash.jsonl"
    private const val MAX_BYTES = 2L * 1024 * 1024
    private const val MAX_LOG_FILE_BYTES = 8L * 1024 * 1024
    private const val MAX_RECENT_EVENTS = 24
    private val BYPASS_GATE_TYPES = setOf(
        "export_header", "log_cleared", "crash", "breadcrumb",
        "startup_safe_mode", "state_quarantined",
    )
    private const val MAX_MEMORY_LINES = 2000
    private val RESERVED_KEYS = setOf(
        "type", "seq", "session_id", "ts_ms", "iso", "schema_version",
        "build_id", "build_git_commit", "build_time_ms",
        "app_version_name", "app_version_code",
    )

    private val memoryLines = ArrayDeque<String>()
    private var logFile: File? = null
    private var nextSeq = 1L
    private var sessionId: String = UUID.randomUUID().toString()
    private var appStartedAtMs: Long? = null
    private var appEnded = true
    private var collecting = false
    private var collectionId: String? = null
    private var collectionStartedAtMs: Long? = null
    private var collectionStartSeq: Long? = null
    private var crashFile: File? = null
    private var previousCrashLine: String? = null
    private var crashHandlerInstalled = false
    private var initialized = false

    // Last lifecycle events (type + time + key labels), kept in
    // memory even outside a collection segment so a crash record
    // can name what the app was doing. Never persisted unless a
    // crash happens.
    private val recentLock = Any()
    private val recentEvents = ArrayDeque<Map<String, Any?>>()

    /** Snapshot for the Start/Stop UI (both tabs poll this). */
    data class CollectionState(
        val collecting: Boolean,
        val collectionId: String?,
        val startedAtMs: Long?,
        val startSeq: Long?,
        val eventCount: Long,
    )

    @Synchronized
    fun collectionState(): CollectionState = CollectionState(
        collecting = collecting,
        collectionId = collectionId,
        startedAtMs = collectionStartedAtMs,
        startSeq = collectionStartSeq,
        eventCount = if (collecting && collectionStartSeq != null) {
            (nextSeq - collectionStartSeq!!).coerceAtLeast(0)
        } else 0L,
    )

    @Synchronized
    fun isCollecting(): Boolean = collecting

    /** Begin a collection segment; no-op if already collecting. */
    @Synchronized
    fun startCollection(context: Context): CollectionState {
        init(context)
        if (collecting) return collectionState()
        collecting = true
        collectionId = UUID.randomUUID().toString()
        collectionStartedAtMs = System.currentTimeMillis()
        collectionStartSeq = nextSeq
        record(
            "collection_start",
            deviceAndAppFields(context) + calibrationStatusFields(context) +
                previousCrashFields() + mapOf(
                "collection_id" to collectionId,
            ),
        )
        return collectionState()
    }

    /**
     * End the segment and export only it (collection_start..
     * collection_end by seq). Returns null when not collecting.
     */
    @Synchronized
    fun stopCollectionAndExport(context: Context): File? {
        if (!collecting) return null
        val startSeq = collectionStartSeq ?: nextSeq
        val started = collectionStartedAtMs ?: System.currentTimeMillis()
        record(
            "collection_end",
            mapOf(
                "collection_id" to collectionId,
                "duration_ms" to (System.currentTimeMillis() - started)
                    .coerceAtLeast(0),
                "segment_event_count" to (nextSeq - startSeq),
            ),
        )
        collecting = false
        val stored = storedLines()
        val segment = mergeCrashSafetyEvents(
            stored.filter { (parseJsonLongField(it, "seq") ?: 0L) >= startSeq },
            stored,
        )
        collectionId = null
        collectionStartedAtMs = null
        collectionStartSeq = null
        return writeExport(context, segment, startSeq)
    }

    private fun storedLines(): List<String> =
        logFile?.takeIf { it.exists() && it.length() > 0 }
            ?.readLines()?.filter { it.isNotBlank() }
            ?: memoryLines.toList()

    /**
     * First call per app session records `app_start` (build identity,
     * device, calibration-file status, previous-session closure).
     * Repeat calls while the session is live are no-ops, so safety
     * init from UI/export paths never duplicates the event.
     */
    @Synchronized
    fun init(context: Context, restored: Boolean = false) {
        if (!initialized) {
            initialized = true
            logFile = File(context.filesDir, FILE_NAME)
            crashFile = File(context.filesDir, CRASH_FILE_NAME)
            installCrashHandler(context)
            // An oversized log means corruption/external tampering
            // (rotation caps at 2 MB): quarantine instead of reading
            // it into memory at startup.
            if ((logFile!!.length()) > MAX_LOG_FILE_BYTES) {
                quarantineLogFile(context)
            }
            // Reload stored lines so seq/coverage survive process
            // death; keep any pre-init in-memory lines not on disk.
            // Half-written/corrupt lines (crash mid-append) are
            // dropped and the file rewritten clean, so damaged state
            // can never break startup.
            val rawStored = runCatching {
                logFile!!.takeIf { it.exists() }?.readLines()
                    ?.filter { it.isNotBlank() } ?: emptyList()
            }.getOrDefault(emptyList())
            val stored = rawStored.filter { isValidLogLine(it) }
            if (stored.size != rawStored.size) {
                runCatching {
                    logFile!!.writeText(
                        stored.joinToString("\n", postfix = if (stored.isEmpty()) "" else "\n"),
                    )
                }
            }
            val storedSeqs = stored.mapNotNull { parseJsonLongField(it, "seq") }.toSet()
            val preInit = memoryLines.filter {
                parseJsonLongField(it, "seq") !in storedSeqs
            }
            memoryLines.clear()
            (stored + preInit).takeLast(MAX_MEMORY_LINES)
                .forEach { memoryLines.addLast(it) }
            nextSeq = maxOf(
                nextSeq,
                (memoryLines.mapNotNull { parseJsonLongField(it, "seq") }
                    .maxOrNull() ?: 0L) + 1,
            )
            // Resume an unmatched collection (killed mid-segment).
            val lastStart = memoryLines.indexOfLast {
                parseJsonStringField(it, "type") == "collection_start"
            }
            val lastEnd = memoryLines.indexOfLast {
                parseJsonStringField(it, "type") == "collection_end"
            }
            if (lastStart > lastEnd) {
                val line = memoryLines[lastStart]
                collecting = true
                collectionId = parseJsonStringField(line, "collection_id")
                collectionStartedAtMs = parseJsonLongField(line, "ts_ms")
                collectionStartSeq = parseJsonLongField(line, "seq")
            }
            importPreviousCrash()
        }
        if (appStartedAtMs != null && !appEnded) return
        if (appEnded && appStartedAtMs != null) {
            // New app session in the same process (activity finished
            // and relaunched): fresh session_id, seq keeps rising.
            sessionId = UUID.randomUUID().toString()
        }
        val previous = previousSessionState(memoryLines.toList())
        appStartedAtMs = System.currentTimeMillis()
        appEnded = false
        record(
            "app_start",
            deviceAndAppFields(context) + calibrationStatusFields(context) +
                previousCrashFields() + mapOf(
                "restored" to restored,
                "previous_session_id" to previous.first,
                "previous_session_closed" to previous.second,
            ),
        )
    }

    /** Record `app_end` once per app session (activity finishing). */
    @Synchronized
    fun appEnd(reason: String) {
        val started = appStartedAtMs ?: return
        if (appEnded) return
        appEnded = true
        record(
            "app_end",
            mapOf(
                "reason" to reason,
                "duration_ms" to (System.currentTimeMillis() - started)
                    .coerceAtLeast(0),
            ),
        )
    }

    /**
     * Append one event; returns the encoded line. Field values:
     * String/Number/Boolean/List/Map/null. Reserved identity keys
     * (seq/session/build/...) are stamped here and cannot be
     * overridden by callers.
     */
    @Synchronized
    fun record(type: String, fields: Map<String, Any?> = emptyMap()): String {
        rememberRecent(type, fields)
        // Collection gate: outside a segment nothing is recorded,
        // except export/clear bookkeeping and crash-safety events
        // (crash/breadcrumb/startup_safe_mode/state_quarantined),
        // which must land even when the user was not collecting.
        if (!collecting && type !in BYPASS_GATE_TYPES) {
            return ""
        }
        val safe = fields.filterKeys { it !in RESERVED_KEYS }
        val line = encodeJsonLine(
            type = type,
            tsMs = System.currentTimeMillis(),
            fields = safe,
            seq = nextSeq++,
            sessionId = sessionId,
        )
        memoryLines.addLast(line)
        while (memoryLines.size > MAX_MEMORY_LINES) memoryLines.removeFirst()
        val file = logFile
        if (file != null) {
            runCatching {
                if (file.exists() && file.length() > MAX_BYTES) {
                    // Rotate: keep the newest half of the in-memory
                    // lines (seq/session stamps ride along).
                    val keep = memoryLines.drop(memoryLines.size / 2)
                    file.writeText(keep.joinToString("\n", postfix = "\n"))
                } else if (type == "breadcrumb" || type == "crash") {
                    // Fsync: a native crash in the operation this
                    // breadcrumb precedes must not lose it.
                    FileOutputStream(file, true).use { out ->
                        out.write((line + "\n").toByteArray())
                        out.fd.sync()
                    }
                } else {
                    file.appendText(line + "\n")
                }
            }
        }
        return line
    }

    /** Record bypassing the collection gate (crash-safety events). */
    fun recordBypassGate(type: String, fields: Map<String, Any?> = emptyMap()): String =
        record(type, fields)

    /**
     * Flush a breadcrumb to disk immediately before a risky native
     * operation (delegate/interpreter creation or close, model
     * load). Native crashes cannot be caught; the last breadcrumb
     * in the log then names the operation that died.
     */
    fun breadcrumb(operation: String, fields: Map<String, Any?> = emptyMap()): String =
        record("breadcrumb", mapOf("operation" to operation) + fields)

    private fun rememberRecent(type: String, fields: Map<String, Any?>) {
        val summary = linkedMapOf<String, Any?>(
            "type" to type,
            "ts_ms" to System.currentTimeMillis(),
        )
        for (key in listOf(
            "operation", "backend", "screen", "requested_delegate",
            "actual_delegate", "from_backend", "to_backend",
            "from_delegate", "to_delegate", "overlay_mode", "reason",
        )) {
            fields[key]?.let { summary[key] = it }
        }
        synchronized(recentLock) {
            recentEvents.addLast(summary)
            while (recentEvents.size > MAX_RECENT_EVENTS) recentEvents.removeFirst()
        }
    }

    private fun recentEventSnapshot(): List<Map<String, Any?>> =
        synchronized(recentLock) { recentEvents.toList() }

    /**
     * Install the uncaught-exception handler once. It writes the
     * crash record to a dedicated file with fsync and no DebugLog
     * lock (the crashing thread may hold it), then delegates to the
     * previous handler so the process still dies normally. The next
     * launch imports the record into the log (see importPreviousCrash).
     */
    @Synchronized
    fun installCrashHandler(context: Context) {
        if (crashFile == null) crashFile = File(context.filesDir, CRASH_FILE_NAME)
        if (logFile == null) logFile = File(context.filesDir, FILE_NAME)
        previousCrashLine = runCatching {
            crashFile!!.takeIf { it.exists() }?.readLines()
                ?.lastOrNull { it.isNotBlank() && isValidLogLine(it) }
        }.getOrNull()
        if (crashHandlerInstalled) return
        crashHandlerInstalled = true
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            runCatching { persistCrash(thread, throwable) }
            if (previous != null) {
                previous.uncaughtException(thread, throwable)
            } else {
                android.os.Process.killProcess(android.os.Process.myPid())
            }
        }
    }

    private fun persistCrash(thread: Thread, throwable: Throwable) {
        val file = crashFile ?: return
        val line = encodeJsonLine(
            type = "crash",
            tsMs = System.currentTimeMillis(),
            fields = crashEventFields(
                threadName = thread.name,
                threadId = thread.id,
                throwable = throwable,
                recentEvents = recentEventSnapshot(),
                collecting = collecting,
                collectionId = collectionId,
            ),
            seq = 0L,
            sessionId = sessionId,
        )
        FileOutputStream(file).use { out ->
            out.write((line + "\n").toByteArray())
            out.fd.sync()
        }
    }

    /**
     * Import the persisted crash record into the log with a real
     * seq (deduped by crash_id), so exports contain it even when
     * the crash happened outside a collection segment.
     */
    @Synchronized
    private fun importPreviousCrash() {
        val crashLine = previousCrashLine ?: return
        val crashId = parseJsonStringField(crashLine, "crash_id") ?: return
        if (memoryLines.any { parseJsonStringField(it, "crash_id") == crashId }) return
        val imported = crashLine.replaceFirst(
            Regex("\"seq\":0"), "\"seq\":${nextSeq++}",
        )
        memoryLines.addLast(imported)
        while (memoryLines.size > MAX_MEMORY_LINES) memoryLines.removeFirst()
        runCatching {
            logFile?.let { file ->
                FileOutputStream(file, true).use { out ->
                    out.write((imported + "\n").toByteArray())
                    out.fd.sync()
                }
            }
        }
    }

    /** Flat previous_crash_* summary for app_start/collection/export. */
    @Synchronized
    fun previousCrashFields(): Map<String, Any?> {
        val line = previousCrashLine ?: return mapOf("previous_crash_present" to false)
        return linkedMapOf(
            "previous_crash_present" to true,
            "previous_crash_id" to parseJsonStringField(line, "crash_id"),
            "previous_crash_ts_ms" to parseJsonLongField(line, "ts_ms"),
            "previous_crash_thread" to parseJsonStringField(line, "thread_name"),
            "previous_crash_exception" to parseJsonStringField(line, "exception_class"),
            "previous_crash_message" to parseJsonStringField(line, "exception_message"),
            "previous_crash_build_id" to parseJsonStringField(line, "build_id"),
        )
    }

    /**
     * Quarantine the log file by rename (never delete) and start
     * fresh. Used by StartupGuard escalation and oversize detection.
     * Returns the quarantine file name, or null when nothing acted.
     */
    @Synchronized
    fun quarantineLogFile(context: Context): String? {
        val file = logFile ?: File(context.filesDir, FILE_NAME).also { logFile = it }
        if (!file.exists() || file.length() == 0L) return null
        val target = File(
            file.parentFile,
            "$FILE_NAME.quarantine-${System.currentTimeMillis()}",
        )
        if (!runCatching { file.renameTo(target) }.getOrDefault(false)) return null
        memoryLines.clear()
        recordBypassGate(
            "state_quarantined",
            mapOf(
                "file" to FILE_NAME,
                "quarantined_as" to target.name,
                "reason" to "startup_escalation_or_oversize",
            ),
        )
        return target.name
    }

    @Synchronized
    fun lineCount(): Int = memoryLines.size

    /** Clear stored events; the clear itself is logged (seq rises). */
    @Synchronized
    fun clear(): Boolean {
        if (collecting) return false
        val coverage = logCoverage(memoryLines.toList())
        memoryLines.clear()
        runCatching { logFile?.delete() }
        runCatching { crashFile?.delete() }
        previousCrashLine = null
        record(
            "log_cleared",
            mapOf(
                "cleared_event_count" to coverage["event_count"],
                "cleared_first_ts_ms" to coverage["first_ts_ms"],
                "cleared_last_ts_ms" to coverage["last_ts_ms"],
            ),
        )
        return true
    }

    /**
     * Write the single export file. The first line is the
     * `export_header` event itself (also appended to the stored
     * log): device/build identity plus coverage of everything that
     * follows — event count, first/last seq and timestamps, session
     * ids, per-type counts — then every stored event in seq order.
     */
    @Synchronized
    fun exportFile(context: Context): File {
        init(context)
        // Export the latest collection segment when one exists;
        // otherwise everything stored (pre-gate logs).
        val stored = storedLines()
        val lastStartSeq = stored.lastOrNull {
            parseJsonStringField(it, "type") == "collection_start"
        }?.let { parseJsonLongField(it, "seq") }
        val segment = if (lastStartSeq != null) {
            stored.filter { (parseJsonLongField(it, "seq") ?: 0L) >= lastStartSeq }
        } else stored
        return writeExport(context, mergeCrashSafetyEvents(segment, stored), lastStartSeq)
    }

    private fun writeExport(
        context: Context,
        segment: List<String>,
        segmentStartSeq: Long?,
    ): File {
        val dir = File(context.cacheDir, "exports").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
        val out = File(dir, "mimic-debug-$stamp.jsonl")
        val coverage = logCoverage(segment)
        val header = record(
            "export_header",
            deviceAndAppFields(context) + calibrationStatusFields(context) +
                previousCrashFields() + coverage + mapOf(
                    "export_file_name" to out.name,
                    "segment_start_seq" to segmentStartSeq,
                    "event_count_including_export" to segment.size + 1,
                    "privacy" to "measurements and aggregates only; " +
                        "no camera frames, no audio, no landmarks, " +
                        "no calibration values, no identity information",
                ),
        )
        out.bufferedWriter().use { writer ->
            writer.write(header)
            writer.newLine()
            segment.forEach { writer.write(it); writer.newLine() }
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
            "package_name" to context.packageName,
            "app_version_name" to (pkg?.versionName ?: BuildConfig.VERSION_NAME),
            "app_version_code" to (pkg?.let {
                if (Build.VERSION.SDK_INT >= 28) it.longVersionCode
                else @Suppress("DEPRECATION") it.versionCode.toLong()
            } ?: BuildConfig.VERSION_CODE.toLong()),
            "build_id" to BuildConfig.BUILD_ID,
            "build_git_commit" to BuildConfig.BUILD_GIT_COMMIT,
            "build_time_ms" to BuildConfig.BUILD_TIME_MS,
            "build_type" to BuildConfig.BUILD_TYPE,
        )
    }

    /**
     * Calibration-file status from magic + enrolled byte + mtime
     * only — never baseline values. Answers "is there an enrollment,
     * which format, and when was it saved" at app_start/export.
     */
    private fun calibrationStatusFields(context: Context): Map<String, Any?> {
        val file = File(context.filesDir, "calibration.bin")
        if (!file.exists()) {
            return linkedMapOf(
                "calibration_present" to false,
                "calibration_enrolled" to false,
                "calibration_format" to null,
                "calibration_file_modified_ms" to null,
            )
        }
        val head = runCatching {
            file.inputStream().use { input ->
                val buf = ByteArray(5)
                var read = 0
                while (read < buf.size) {
                    val n = input.read(buf, read, buf.size - read)
                    if (n < 0) break
                    read += n
                }
                buf.copyOf(read)
            }
        }.getOrDefault(ByteArray(0))
        val magic = head.take(4).map { it.toInt().toChar() }
            .joinToString("").takeIf { m -> m.all { it.isLetterOrDigit() } }
        return linkedMapOf(
            "calibration_present" to true,
            "calibration_enrolled" to (head.getOrNull(4)?.toInt() != 0 &&
                head.size >= 5),
            "calibration_format" to magic,
            "calibration_file_bytes" to file.length(),
            "calibration_file_modified_ms" to file.lastModified(),
        )
    }
}

/**
 * One JSONL line with lifecycle identity stamps: type, seq,
 * session_id, ts_ms, iso, schema/build identity, then fields. Pure.
 */
fun encodeJsonLine(
    type: String,
    tsMs: Long,
    fields: Map<String, Any?>,
    seq: Long = 0L,
    sessionId: String = "unknown",
): String {
    val iso = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss.SSSXXX", Locale.US)
        .format(Date(tsMs))
    val all = linkedMapOf<String, Any?>(
        "type" to type,
        "seq" to seq,
        "session_id" to sessionId,
        "ts_ms" to tsMs,
        "iso" to iso,
        "schema_version" to DebugLog.SCHEMA_VERSION,
        "build_id" to BuildConfig.BUILD_ID,
        "build_git_commit" to BuildConfig.BUILD_GIT_COMMIT,
        "build_time_ms" to BuildConfig.BUILD_TIME_MS,
        "app_version_name" to BuildConfig.VERSION_NAME,
        "app_version_code" to BuildConfig.VERSION_CODE,
    )
    all.putAll(fields)
    return encodeJsonValue(all)
}

/** Extract a top-level integer field from an encoded line. Pure. */
fun parseJsonLongField(line: String, key: String): Long? =
    Regex("\"" + Regex.escape(key) + "\":(-?\\d+)")
        .find(line)?.groupValues?.get(1)?.toLongOrNull()

/** Extract a top-level string field from an encoded line. Pure. */
fun parseJsonStringField(line: String, key: String): String? =
    Regex("\"" + Regex.escape(key) + "\":\"((?:[^\"\\\\]|\\\\.)*)\"")
        .find(line)?.groupValues?.get(1)

/**
 * Coverage summary over stored lines: counts, seq/time range,
 * session ids, per-type counts. Pure; used by export + clear.
 */
fun logCoverage(lines: List<String>): Map<String, Any?> {
    val seqs = lines.mapNotNull { parseJsonLongField(it, "seq") }
    val times = lines.mapNotNull { parseJsonLongField(it, "ts_ms") }
    val sessions = lines.mapNotNull { parseJsonStringField(it, "session_id") }
        .distinct()
    val typeCounts = lines.mapNotNull { parseJsonStringField(it, "type") }
        .groupingBy { it }.eachCount()
    return linkedMapOf(
        "event_count" to lines.size,
        "first_seq" to seqs.minOrNull(),
        "last_seq" to seqs.maxOrNull(),
        "first_ts_ms" to times.minOrNull(),
        "last_ts_ms" to times.maxOrNull(),
        "session_ids" to sessions,
        "type_counts" to typeCounts,
    )
}

/**
 * (previous session_id, closed?) from stored lines: the last
 * app_start's session and whether an app_end followed it. Pure.
 */
fun previousSessionState(lines: List<String>): Pair<String?, Boolean?> {
    val startIdx = lines.indexOfLast {
        parseJsonStringField(it, "type") == "app_start"
    }
    if (startIdx < 0) return null to null
    val prevSession = parseJsonStringField(lines[startIdx], "session_id")
    val closed = lines.drop(startIdx + 1).any {
        parseJsonStringField(it, "type") == "app_end" &&
            parseJsonStringField(it, "session_id") == prevSession
    }
    return prevSession to closed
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

/** A stored line is usable only if it is a complete stamped event. Pure. */
fun isValidLogLine(line: String): Boolean =
    line.startsWith("{") && line.endsWith("}") &&
        parseJsonStringField(line, "type") != null &&
        parseJsonLongField(line, "seq") != null

/**
 * Merge crash-safety events (crash/breadcrumb/startup_safe_mode/
 * state_quarantined) from the full stored log into an export
 * segment, deduped by seq and ordered by seq, so a crash outside
 * the collection segment still reaches the exported file. Pure.
 */
fun mergeCrashSafetyEvents(
    segment: List<String>,
    stored: List<String>,
): List<String> {
    val safetyTypes = setOf(
        "crash", "breadcrumb", "startup_safe_mode", "state_quarantined",
    )
    val bySeq = linkedMapOf<Long, String>()
    for (line in segment) parseJsonLongField(line, "seq")?.let { bySeq[it] = line }
    for (line in stored) {
        if (parseJsonStringField(line, "type") in safetyTypes) {
            parseJsonLongField(line, "seq")?.let { bySeq.putIfAbsent(it, line) }
        }
    }
    return bySeq.entries.sortedBy { it.key }.map { it.value }
}

/**
 * Fields for a `crash` event: thread, exception class/message,
 * capped stack trace with cause chain, collection state, and the
 * last lifecycle events before the crash. Pure.
 */
fun crashEventFields(
    threadName: String,
    threadId: Long,
    throwable: Throwable,
    recentEvents: List<Map<String, Any?>>,
    collecting: Boolean,
    collectionId: String?,
    crashId: String = UUID.randomUUID().toString(),
): Map<String, Any?> {
    val trace = buildString {
        var current: Throwable? = throwable
        var depth = 0
        while (current != null && depth < 5) {
            if (depth > 0) append("Caused by: ")
            append(current.javaClass.name)
            current.message?.let { append(": ").append(it) }
            append('\n')
            for (frame in current.stackTrace.take(40)) {
                append("  at ").append(frame.toString()).append('\n')
            }
            current = current.cause
            depth++
        }
    }.take(12_000)
    return linkedMapOf(
        "crash_id" to crashId,
        "thread_name" to threadName,
        "thread_id" to threadId,
        "exception_class" to throwable.javaClass.name,
        "exception_message" to throwable.message,
        "stack_trace" to trace,
        "collecting" to collecting,
        "collection_id" to collectionId,
        "recent_events" to recentEvents,
        "native_crash_note" to "Java/Kotlin uncaught exception; native " +
            "crashes (SIGSEGV) cannot be caught and are narrowed by " +
            "the last breadcrumb event instead",
    )
}
