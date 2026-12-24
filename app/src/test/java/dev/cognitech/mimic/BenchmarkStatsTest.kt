package dev.cognitech.mimic

import dev.cognitech.mimic.core.BenchmarkSession
import dev.cognitech.mimic.core.BenchmarkVerdict
import dev.cognitech.mimic.core.formatBenchmarkLogLine
import dev.cognitech.mimic.core.percentileNearestRank
import dev.cognitech.mimic.core.summarizeLatencies
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BenchmarkStatsTest {
    @Test
    fun percentileNearestRank() {
        val sorted = (1..100).map { it.toDouble() }
        assertEquals(50.0, percentileNearestRank(sorted, 50.0), 0.0)
        assertEquals(95.0, percentileNearestRank(sorted, 95.0), 0.0)
        assertEquals(100.0, percentileNearestRank(sorted, 100.0), 0.0)
        assertEquals(1.0, percentileNearestRank(sorted, 0.0), 0.0)
    }

    @Test
    fun summarizeEmptyAndBasic() {
        assertEquals(0, summarizeLatencies(emptyList()).count)
        val summary = summarizeLatencies(listOf(10.0, 20.0, 30.0, 40.0))
        assertEquals(4, summary.count)
        assertEquals(25.0, summary.meanMs, 1e-9)
        assertEquals(20.0, summary.p50Ms, 0.0)
        assertEquals(40.0, summary.p95Ms, 0.0)
        assertEquals(40.0, summary.maxMs, 0.0)
        assertEquals(10.0, summary.minMs, 0.0)
    }

    @Test
    fun warmupFramesExcluded() {
        val session = BenchmarkSession(warmupFrames = 3)
        repeat(3) { session.record(it * 1000L, 1.0, 999.0, 1000.0) }
        val warming = session.snapshot(3000)
        assertEquals(BenchmarkVerdict.WARMING_UP, warming.verdict)
        assertEquals(0, warming.frames)
        session.record(3000, 5.0, 45.0, 50.0)
        val snapshot = session.snapshot(4000)
        assertEquals(1, snapshot.frames)
        assertEquals(50.0, snapshot.totalLatency.meanMs, 0.0)
        assertEquals(3, snapshot.warmupFramesSeen)
    }

    /** Feed [fps] frames/sec for [seconds] starting at t=0 (no warmup). */
    private fun feed(session: BenchmarkSession, fps: Int, seconds: Int, startMs: Long = 0) {
        val stepMs = 1000L / fps
        for (i in 0 until fps * seconds) {
            session.record(startMs + i * stepMs, 5.0, 40.0, 45.0)
        }
    }

    @Test
    fun sustainedPassAtTwentyFps() {
        val session = BenchmarkSession(warmupFrames = 0)
        feed(session, fps = 20, seconds = 90)
        val snapshot = session.snapshot(90_000)
        assertEquals(BenchmarkVerdict.PASS, snapshot.verdict)
        assertTrue(snapshot.sustainedFps >= 19.0)
        assertEquals(9, snapshot.buckets.size)
        assertEquals(1.0, snapshot.throttleRatio!!, 0.05)
    }

    @Test
    fun sustainedFailWhenThrottledBelowGate() {
        val session = BenchmarkSession(warmupFrames = 0)
        feed(session, fps = 20, seconds = 30)
        feed(session, fps = 5, seconds = 60, startMs = 30_000)
        val snapshot = session.snapshot(90_000)
        // Overall fps still looks fine; sustained must not.
        assertTrue(snapshot.overallFps >= 10.0)
        assertTrue(snapshot.sustainedFps < 10.0)
        assertEquals(BenchmarkVerdict.FAIL, snapshot.verdict)
        assertTrue(snapshot.throttleRatio!! < 0.5)
    }

    @Test
    fun verdictRunningBeforeSixtySeconds() {
        val session = BenchmarkSession(warmupFrames = 0)
        feed(session, fps = 20, seconds = 30)
        assertEquals(BenchmarkVerdict.RUNNING, session.snapshot(30_000).verdict)
        assertNull(BenchmarkSession(warmupFrames = 0).snapshot(0).throttleRatio)
    }

    @Test
    fun stopWithNoFramesIsSafe() {
        // Stop pressed before any frame (or during warmup only):
        // snapshot + log line must not throw or divide by zero.
        val empty = BenchmarkSession(warmupFrames = 0).snapshot(5_000)
        assertEquals(0, empty.frames)
        assertEquals(BenchmarkVerdict.WARMING_UP, empty.verdict)
        assertTrue(formatBenchmarkLogLine("glr-fp16-cpu-xnnpack", empty).contains("frames=0"))
        val warmupOnly = BenchmarkSession(warmupFrames = 10)
        repeat(3) { warmupOnly.record(it * 50L, 1.0, 2.0, 3.0) }
        assertEquals(0, warmupOnly.snapshot(1_000).frames)
    }

    @Test
    fun stopWithSingleSampleIsSafe() {
        val session = BenchmarkSession(warmupFrames = 0)
        session.record(1_000, 1.0, 2.0, 3.0)
        val snap = session.snapshot(1_000)
        assertEquals(1, snap.frames)
        assertEquals(3.0, snap.totalLatency.p95Ms, 0.0)
        assertNull(snap.throttleRatio)
        assertTrue(formatBenchmarkLogLine("glr-fp16-gpu", snap).contains("frames=1"))
    }

    @Test
    fun logLineCarriesConfigAndBuckets() {
        val session = BenchmarkSession(warmupFrames = 0)
        feed(session, fps = 20, seconds = 25)
        val line = formatBenchmarkLogLine("glr-fp16-cpu-xnnpack", session.snapshot(25_000))
        assertTrue(line.startsWith("config=glr-fp16-cpu-xnnpack,"))
        assertTrue(line.contains("verdict=RUNNING"))
        assertTrue(line.contains("buckets_fps="))
        assertEquals(3, line.substringAfter("buckets_fps=").split(";").size)
    }
}
