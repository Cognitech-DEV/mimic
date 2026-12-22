package dev.cognitech.mimic

import dev.cognitech.mimic.base.AlignmentPolicy
import dev.cognitech.mimic.base.ClockDomain
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.base.alignAt
import dev.cognitech.mimic.base.alignmentReport
import dev.cognitech.mimic.base.syncHealth
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SignalTimingTest {
    private fun timing(midMs: Long, seq: Long, latencyMs: Long = 10) = SignalTiming(
        captureStartNs = midMs * 1_000_000 - 16_000_000,
        captureEndNs = midMs * 1_000_000 + 16_000_000,
        producedAtNs = (midMs + 16 + latencyMs) * 1_000_000,
        sequence = seq,
        captureClock = ClockDomain.ELAPSED_REALTIME,
    )

    @Test
    fun latencyOnlyWithinSameClockDomain() {
        assertEquals(10_000_000L, timing(100, 0).latencyNs)
        val cross = timing(100, 0).copy(captureClock = ClockDomain.SENSOR_MONOTONIC)
        assertNull(cross.latencyNs)
    }

    @Test
    fun nearestAlignmentReportsMeasuredSkew() {
        val samples = listOf(timing(0, 0), timing(33, 1), timing(66, 2))
        val aligned = alignAt(samples, 40_000_000, 20_000_000) { it.captureMidNs }
        assertEquals(1L, aligned!!.value.sequence)
        assertEquals(-7_000_000L, aligned.skewNs)
        // Outside tolerance: no sample, not a silently wrong one.
        assertNull(alignAt(samples, 40_000_000, 5_000_000) { it.captureMidNs })
    }

    @Test
    fun holdLastNeverUsesFutureSample() {
        val samples = listOf(timing(0, 0), timing(33, 1), timing(66, 2))
        val aligned = alignAt(
            samples, 40_000_000, 100_000_000, AlignmentPolicy.HOLD_LAST,
        ) { it.captureMidNs }
        assertEquals(1L, aligned!!.value.sequence)
    }

    @Test
    fun syntheticCrossStreamOffsetIsDetected() {
        // Face stream on a 33 ms grid; audio stream offset by +40 ms.
        val face = (0..9).map { timing(it * 33L, it.toLong()) }
        val audio = (0..9).map { timing(40 + it * 32L, it.toLong()) }
        val requested = 200_000_000L
        val report = alignmentReport(
            requested,
            toleranceNs = 20_000_000,
            skewsNs = mapOf(
                "face" to alignAt(face, requested, 100_000_000) { it.captureMidNs }?.skewNs,
                "audio" to alignAt(audio, requested, 100_000_000) { it.captureMidNs }?.skewNs,
            ),
        )
        assertTrue(report.maxAbsSkewNs!! > 0)
        assertFalse(report.withinTolerance && report.maxAbsSkewNs == 0L)
    }

    @Test
    fun syncHealthCountsDroppedAndJitter() {
        val timings = listOf(timing(0, 0), timing(33, 1), timing(99, 3), timing(132, 4))
        val health = syncHealth(timings)
        assertEquals(4, health.sampleCount)
        assertEquals(1L, health.droppedEstimate)
        assertEquals(10_000_000L, health.meanLatencyNs)
        assertTrue(health.jitterNs > 0)
    }
}
