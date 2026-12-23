package dev.cognitech.mimic.base

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Timing and synchronization model for L1/L2 signals
 * (decision 2026-12-23, docs/api-layers.md).
 *
 * Every signal carries when it was *captured* (an interval, not an
 * instant: camera exposure, audio frame span), when the result was
 * *produced*, and a per-stream sequence number. Capture time is never
 * replaced by arrival time. Clock domains are explicit: latency is
 * only defined when capture and production share a domain, and
 * cross-stream alignment must report its measured skew instead of
 * assuming timestamps are comparable.
 */
enum class ClockDomain {
    /** SystemClock.elapsedRealtimeNanos() domain. */
    ELAPSED_REALTIME,

    /** Camera sensor timestamp domain (ImageInfo.timestamp). */
    SENSOR_MONOTONIC,

    /** AudioRecord TIMEBASE_MONOTONIC domain. */
    AUDIO_MONOTONIC,
}

data class SignalTiming(
    val captureStartNs: Long,
    val captureEndNs: Long,
    val producedAtNs: Long,
    /** Per-stream sequence number; gaps indicate dropped samples. */
    val sequence: Long,
    val captureClock: ClockDomain,
    val producedClock: ClockDomain = ClockDomain.ELAPSED_REALTIME,
) {
    init {
        require(captureEndNs >= captureStartNs) { "capture interval inverted" }
    }

    val captureMidNs: Long get() = captureStartNs + (captureEndNs - captureStartNs) / 2
    val captureDurationNs: Long get() = captureEndNs - captureStartNs

    /** Production latency, or null when clock domains differ. */
    val latencyNs: Long?
        get() = if (captureClock == producedClock) producedAtNs - captureEndNs else null
}

/** How an aligned query picks a sample from a stream. */
enum class AlignmentPolicy {
    /** Sample whose capture midpoint is closest to the requested time. */
    NEAREST,

    /** Latest sample captured at or before the requested time. */
    HOLD_LAST,
}

data class AlignedValue<T>(
    val value: T,
    /** Sample capture midpoint minus requested time; signed. */
    val skewNs: Long,
)

/**
 * Pick the sample aligned to [requestedNs] under [policy], or null if
 * the stream is empty or the best sample is outside [toleranceNs].
 * The returned skew is the measured alignment error; callers must
 * degrade confidence when it is large, never assume zero.
 */
fun <T> alignAt(
    samples: List<T>,
    requestedNs: Long,
    toleranceNs: Long,
    policy: AlignmentPolicy = AlignmentPolicy.NEAREST,
    captureMidNs: (T) -> Long,
): AlignedValue<T>? {
    val best = when (policy) {
        AlignmentPolicy.NEAREST -> samples.minByOrNull { abs(captureMidNs(it) - requestedNs) }
        AlignmentPolicy.HOLD_LAST -> samples.filter { captureMidNs(it) <= requestedNs }
            .maxByOrNull { captureMidNs(it) }
    } ?: return null
    val skew = captureMidNs(best) - requestedNs
    return if (abs(skew) <= toleranceNs) AlignedValue(best, skew) else null
}

/**
 * Synchronization result for a multi-stream query or fusion step:
 * per-stream measured skew, worst skew, and whether all streams were
 * inside tolerance. This report is part of the output contract of
 * any L2 signal that combines inputs.
 */
data class AlignmentReport(
    val requestedNs: Long,
    val toleranceNs: Long,
    /** Stream name -> signed skew ns; null when no sample in tolerance. */
    val skewsNs: Map<String, Long?>,
) {
    val maxAbsSkewNs: Long? get() = skewsNs.values.filterNotNull().maxOfOrNull { abs(it) }
    val withinTolerance: Boolean
        get() = skewsNs.values.all { it != null && abs(it) <= toleranceNs }
}

fun alignmentReport(
    requestedNs: Long,
    toleranceNs: Long,
    skewsNs: Map<String, Long?>,
): AlignmentReport = AlignmentReport(requestedNs, toleranceNs, skewsNs)

/** Aggregate timing health of one stream over a window of samples. */
data class SyncHealth(
    val sampleCount: Int,
    val medianIntervalNs: Long,
    /** Standard deviation of inter-sample intervals. */
    val jitterNs: Long,
    /** Samples missing by sequence number within the window. */
    val droppedEstimate: Long,
    /** Mean production latency; null if any sample lacks a same-domain latency. */
    val meanLatencyNs: Long?,
)

fun syncHealth(timings: List<SignalTiming>): SyncHealth {
    if (timings.isEmpty()) return SyncHealth(0, 0, 0, 0, null)
    val sorted = timings.sortedBy { it.sequence }
    val intervals = sorted.zipWithNext { a, b -> b.captureMidNs - a.captureMidNs }
    val median = if (intervals.isEmpty()) 0L else intervals.sorted()[intervals.size / 2]
    val jitter = if (intervals.size < 2) {
        0L
    } else {
        val mean = intervals.average()
        sqrt(intervals.sumOf { (it - mean) * (it - mean) } / intervals.size).toLong()
    }
    val dropped = sorted.zipWithNext { a, b -> (b.sequence - a.sequence - 1).coerceAtLeast(0) }.sum()
    val latencies = sorted.map { it.latencyNs }
    val meanLatency = if (latencies.all { it != null }) {
        latencies.filterNotNull().average().toLong()
    } else {
        null
    }
    return SyncHealth(sorted.size, median, jitter, dropped, meanLatency)
}

/**
 * Estimates the offset between a stream clock and ELAPSED_REALTIME
 * from paired observations (stream capture mid, elapsed arrival).
 * Offset = median(elapsed - stream); uncertainty = MAD. Measured,
 * never assumed zero; queueing bias is part of the uncertainty.
 */
class ClockOffsetEstimator(private val capacity: Int = 120) {
    private val deltas = ArrayDeque<Long>()

    @Synchronized
    fun observe(streamMidNs: Long, elapsedNs: Long) {
        deltas.addLast(elapsedNs - streamMidNs)
        while (deltas.size > capacity) deltas.removeFirst()
    }

    /** (offsetNs, uncertaintyNs) or null before any observation. */
    @Synchronized
    fun estimate(): Pair<Long, Long>? {
        if (deltas.isEmpty()) return null
        val sorted = deltas.sorted()
        val median = sorted[sorted.size / 2]
        val mad = sorted.map { abs(it - median) }.sorted()[sorted.size / 2]
        return median to mad
    }
}
