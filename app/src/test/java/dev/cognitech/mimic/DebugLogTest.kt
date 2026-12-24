package dev.cognitech.mimic

import dev.cognitech.mimic.base.ClockDomain
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.LiveSessionCollector
import dev.cognitech.mimic.core.benchmarkEventFields
import dev.cognitech.mimic.core.encodeJsonLine
import dev.cognitech.mimic.core.encodeJsonValue
import dev.cognitech.mimic.core.logCoverage
import dev.cognitech.mimic.core.parseJsonLongField
import dev.cognitech.mimic.core.parseJsonStringField
import dev.cognitech.mimic.core.crashEventFields
import dev.cognitech.mimic.core.isValidLogLine
import dev.cognitech.mimic.core.mergeCrashSafetyEvents
import dev.cognitech.mimic.core.previousSessionState
import dev.cognitech.mimic.emotion.CalibrationProfile
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DebugLogTest {
    @Test
    fun jsonEncodingEscapesAndNests() {
        assertEquals("\"a\\\"b\\\\c\\nd\"", encodeJsonValue("a\"b\\c\nd"))
        assertEquals("null", encodeJsonValue(null))
        assertEquals("null", encodeJsonValue(Double.NaN))
        assertEquals("3", encodeJsonValue(3.0))
        assertEquals("0.25", encodeJsonValue(0.25))
        assertEquals(
            "{\"a\":[1,\"x\",true,null]}",
            encodeJsonValue(mapOf("a" to listOf(1, "x", true, null))),
        )
        val line = encodeJsonLine(
            "benchmark_end", 1_700_000_000_000L,
            mapOf("frames" to 10), seq = 7L, sessionId = "sess-1",
        )
        assertTrue(line.startsWith("{\"type\":\"benchmark_end\",\"seq\":7,"))
        assertTrue(line.contains("\"session_id\":\"sess-1\""))
        assertTrue(line.contains("\"build_id\":"))
        assertTrue(line.contains("\"app_version_code\":"))
        assertTrue(line.contains("\"frames\":10"))
        assertTrue(!line.contains("\n"))
    }

    @Test
    fun benchmarkEventFieldsCarrySeries() {
        val session = BenchmarkSession(warmupFrames = 0)
        for (i in 0 until 100) {
            session.record(atMs = i * 100L, preprocessMs = 1.0, inferenceMs = 90.0, totalMs = 100.0)
        }
        val fields = benchmarkEventFields(
            backend = "GNM_GLR",
            requestedDelegate = "NNAPI",
            actualDelegate = "nnapi",
            precision = "FP16",
            snapshot = session.snapshot(nowMs = 10_000L),
            thermalSamples = listOf(0L to 0, 5_000L to 1),
        )
        assertEquals("nnapi", fields["actual_delegate"])
        assertEquals(100, fields["frames"])
        @Suppress("UNCHECKED_CAST")
        val buckets = fields["buckets"] as List<Map<String, Any?>>
        assertTrue(buckets.isNotEmpty())
        assertEquals(10.0, buckets.first()["fps"] as Double, 0.01)
        @Suppress("UNCHECKED_CAST")
        val thermal = fields["thermal_samples"] as List<Map<String, Any?>>
        assertEquals(1, thermal[1]["thermal_status"])
    }

    @Test
    fun liveCollectorAggregatesWithoutRawData() {
        val collector = LiveSessionCollector(startedAtMs = 1_000L)
        assertNull(collector.summaryFields(2_000L))
        for (i in 0 until 30) {
            collector.recordFrame(
                atMs = 1_000L + i * 33L,
                backend = "MEDIAPIPE",
                delegate = "cpu",
                overlayMode = if (i < 15) "LANDMARKS" else "VORONOI",
                hasFace = true,
                landmarks = 478,
                timing = SignalTiming(
                    captureStartNs = i * 33_000_000L,
                    captureEndNs = i * 33_000_000L + 5_000_000L,
                    producedAtNs = i * 33_000_000L + 20_000_000L,
                    sequence = i.toLong(),
                    captureClock = ClockDomain.ELAPSED_REALTIME,
                ),
            )
            collector.recordEmotion(
                probabilities = mapOf("HAPPY" to 0.8f, "NEUTRAL" to 0.2f),
                topLabel = "HAPPY",
                valence = 0.6f,
                arousal = 0.5f,
                confidence = 0.9f,
            )
        }
        val fields = collector.summaryFields(endedAtMs = 3_000L)!!
        assertEquals(30, fields["frames"])
        assertEquals(478, fields["landmark_count"])
        assertEquals(listOf("LANDMARKS", "VORONOI"), fields["overlay_modes"])
        @Suppress("UNCHECKED_CAST")
        val meanProbs = fields["emotion_mean_probabilities"] as Map<String, Double>
        assertEquals(0.8, meanProbs["HAPPY"]!!, 0.001)
        @Suppress("UNCHECKED_CAST")
        val sync = fields["sync"] as Map<String, Any?>
        assertEquals(30, sync["sample_count"])
        assertEquals(0L, sync["dropped_estimate"])
        assertEquals(15.0, sync["mean_latency_ms"] as Double, 0.01)
    }

    @Test
    fun lifecycleCoverageAndPreviousSession() {
        // A full lifecycle: app, calibration, live, benchmark,
        // export — every line stamped seq/session/build.
        val types = listOf(
            "app_start", "calibration_start", "calibration_end",
            "live_session_start", "overlay_change", "live_session_end",
            "benchmark_start", "benchmark_end", "app_end",
        )
        val lines = types.mapIndexed { i, type ->
            encodeJsonLine(
                type, 1_700_000_000_000L + i * 1_000L,
                mapOf("backend" to "GNM_GLR"),
                seq = (i + 1).toLong(), sessionId = "sess-1",
            )
        }
        // seq strictly monotonic, one session, build on every line.
        val seqs = lines.map { parseJsonLongField(it, "seq")!! }
        assertEquals(seqs.sorted(), seqs)
        assertEquals(seqs.distinct().size, seqs.size)
        assertTrue(lines.all { parseJsonStringField(it, "session_id") == "sess-1" })
        assertTrue(lines.all { parseJsonStringField(it, "build_id") != null })
        val coverage = logCoverage(lines)
        assertEquals(types.size, coverage["event_count"])
        assertEquals(1L, coverage["first_seq"])
        assertEquals(types.size.toLong(), coverage["last_seq"])
        assertEquals(listOf("sess-1"), coverage["session_ids"])
        @Suppress("UNCHECKED_CAST")
        val typeCounts = coverage["type_counts"] as Map<String, Int>
        assertEquals(1, typeCounts["calibration_end"])
        // Closed previous session vs killed process (no app_end).
        assertEquals("sess-1" to true, previousSessionState(lines))
        assertEquals(
            "sess-1" to false,
            previousSessionState(lines.dropLast(1)),
        )
        assertEquals(null to null, previousSessionState(emptyList()))
    }

    @Test
    fun crashFieldsAndExportMerge() {
        val fields = crashEventFields(
            threadName = "main",
            threadId = 2L,
            throwable = IllegalStateException(
                "boom", RuntimeException("cause"),
            ),
            recentEvents = listOf(
                mapOf("type" to "breadcrumb", "operation" to "glr_interpreter_create"),
            ),
            collecting = false,
            collectionId = null,
            crashId = "crash-1",
        )
        assertEquals("crash-1", fields["crash_id"])
        assertEquals("main", fields["thread_name"])
        assertTrue((fields["stack_trace"] as String).contains("Caused by"))
        assertTrue((fields["stack_trace"] as String).length <= 12_000)
        // Crash outside the segment still merges into the export.
        val segment = listOf(
            encodeJsonLine("collection_start", 1_000L, emptyMap(), seq = 5L, sessionId = "s"),
            encodeJsonLine("collection_end", 2_000L, emptyMap(), seq = 6L, sessionId = "s"),
        )
        val stored = listOf(
            encodeJsonLine("breadcrumb", 500L, emptyMap(), seq = 3L, sessionId = "s"),
            encodeJsonLine("crash", 600L, fields, seq = 4L, sessionId = "s"),
        ) + segment
        val merged = mergeCrashSafetyEvents(segment, stored)
        assertEquals(
            listOf(3L, 4L, 5L, 6L),
            merged.map { parseJsonLongField(it, "seq") },
        )
        // Half-written lines are invalid and dropped at startup.
        assertTrue(isValidLogLine(segment.first()))
        assertTrue(!isValidLogLine("{\"type\":\"crash\",\"seq\":9"))
        assertTrue(!isValidLogLine("not json"))
    }

    @Test
    fun startupDecisionEscalatesAndCalibrationDecodeIsBounded() {
        assertEquals(StartupDecision.NORMAL, startupDecision(false, 0))
        assertEquals(StartupDecision.NORMAL, startupDecision(false, 3))
        assertEquals(
            StartupDecision.SAFE_RESET_CONFIG, startupDecision(true, 0),
        )
        assertEquals(
            StartupDecision.SAFE_QUARANTINE_STATE, startupDecision(true, 1),
        )
        // Corrupt calibration lengths / values never decode.
        assertNull(CalibrationProfile.decode(ByteArray(0)))
        assertNull(CalibrationProfile.decode("MIMD".toByteArray()))
        val huge = java.nio.ByteBuffer.allocate(9)
            .order(java.nio.ByteOrder.LITTLE_ENDIAN)
            .put("MIMD".toByteArray()).put(1).putInt(Int.MAX_VALUE).array()
        assertNull(CalibrationProfile.decode(huge))
        val nan = CalibrationProfile(
            blendshapeNeutralMean = floatArrayOf(Float.NaN), enrolled = true,
        ).encode()
        assertNull(CalibrationProfile.decode(nan))
        val good = CalibrationProfile(
            blendshapeNeutralMean = floatArrayOf(0.1f), enrolled = true,
        ).encode()
        assertTrue(CalibrationProfile.decode(good)!!.enrolled)
    }
}
