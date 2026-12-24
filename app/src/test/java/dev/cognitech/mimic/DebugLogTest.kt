package dev.cognitech.mimic

import dev.cognitech.mimic.base.ClockDomain
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.LiveSessionCollector
import dev.cognitech.mimic.core.benchmarkEventFields
import dev.cognitech.mimic.core.encodeJsonLine
import dev.cognitech.mimic.core.encodeJsonValue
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
        val line = encodeJsonLine("benchmark_session", 1_700_000_000_000L, mapOf("frames" to 10))
        assertTrue(line.startsWith("{\"type\":\"benchmark_session\",\"ts_ms\":1700000000000,"))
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
}
