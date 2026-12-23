package dev.cognitech.mimic.core

import kotlin.math.ceil

/**
 * Pure (Android-free) statistics for the on-device GLR benchmark mode.
 *
 * The benchmark gate (AGENTS.md): GNM GLR stays a candidate second
 * backend only if it sustains >= [SUSTAINED_FPS_GATE] fps on a
 * mid-range phone; otherwise keyframe-only or dropped. "Sustained"
 * here means fps over the trailing [SUSTAINED_WINDOW_MS] window after
 * at least [MIN_SUSTAINED_ELAPSED_MS] of running, so thermal
 * throttling shows up in the number instead of being averaged away
 * by a fast cold start. Per-bucket fps forms the thermal time series.
 */
object BenchmarkGate {
    const val SUSTAINED_FPS_GATE = 10.0
    const val SUSTAINED_WINDOW_MS = 30_000L
    const val MIN_SUSTAINED_ELAPSED_MS = 60_000L
    const val BUCKET_MS = 10_000L
    const val WARMUP_FRAMES = 10
}

data class LatencySummary(
    val count: Int,
    val meanMs: Double,
    val p50Ms: Double,
    val p95Ms: Double,
    val maxMs: Double,
    val minMs: Double,
) {
    companion object {
        val EMPTY = LatencySummary(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    }
}

/** Nearest-rank percentile; [sorted] must be ascending and non-empty. */
fun percentileNearestRank(sorted: List<Double>, percentile: Double): Double {
    require(sorted.isNotEmpty()) { "percentile of empty list" }
    require(percentile in 0.0..100.0) { "percentile out of range: $percentile" }
    val rank = ceil(percentile / 100.0 * sorted.size).toInt().coerceIn(1, sorted.size)
    return sorted[rank - 1]
}

fun summarizeLatencies(latenciesMs: List<Double>): LatencySummary {
    if (latenciesMs.isEmpty()) return LatencySummary.EMPTY
    val sorted = latenciesMs.sorted()
    return LatencySummary(
        count = sorted.size,
        meanMs = sorted.average(),
        p50Ms = percentileNearestRank(sorted, 50.0),
        p95Ms = percentileNearestRank(sorted, 95.0),
        maxMs = sorted.last(),
        minMs = sorted.first(),
    )
}

enum class BenchmarkVerdict { WARMING_UP, RUNNING, PASS, FAIL }

data class BenchmarkBucket(
    /** Bucket start, seconds since session start (post-warmup). */
    val startSec: Long,
    val frames: Int,
    val fps: Double,
    val meanLatencyMs: Double,
)

data class BenchmarkSnapshot(
    val elapsedMs: Long,
    val frames: Int,
    val warmupFramesSeen: Int,
    val overallFps: Double,
    /** fps over the trailing sustained window (whole run if shorter). */
    val sustainedFps: Double,
    val totalLatency: LatencySummary,
    val inferenceLatency: LatencySummary,
    val preprocessLatency: LatencySummary,
    /** Thermal time series: one bucket per [BenchmarkGate.BUCKET_MS]. */
    val buckets: List<BenchmarkBucket>,
    /**
     * Latest full bucket fps / first full bucket fps; <1 means the
     * device slowed down (thermal throttling). Null until two full
     * buckets exist.
     */
    val throttleRatio: Double?,
    val verdict: BenchmarkVerdict,
)

/**
 * Collects per-frame timings for one benchmark run. Timestamps are
 * elapsed milliseconds on any monotonic clock, supplied by the caller
 * so this stays Android-free and unit-testable. The first
 * [warmupFrames] frames (delegate/graph warmup) are counted but
 * excluded from every statistic.
 */
class BenchmarkSession(private val warmupFrames: Int = BenchmarkGate.WARMUP_FRAMES) {
    private data class Sample(
        val atMs: Long,
        val preprocessMs: Double,
        val inferenceMs: Double,
        val totalMs: Double,
    )

    private val samples = mutableListOf<Sample>()
    private var seen = 0
    private var startMs: Long? = null

    @Synchronized
    fun record(atMs: Long, preprocessMs: Double, inferenceMs: Double, totalMs: Double) {
        seen++
        if (seen <= warmupFrames) return
        if (startMs == null) startMs = atMs
        samples += Sample(atMs, preprocessMs, inferenceMs, totalMs)
    }

    @Synchronized
    fun snapshot(nowMs: Long): BenchmarkSnapshot {
        val start = startMs
        if (start == null || samples.isEmpty()) {
            return BenchmarkSnapshot(
                elapsedMs = 0, frames = 0, warmupFramesSeen = seen,
                overallFps = 0.0, sustainedFps = 0.0,
                totalLatency = LatencySummary.EMPTY,
                inferenceLatency = LatencySummary.EMPTY,
                preprocessLatency = LatencySummary.EMPTY,
                buckets = emptyList(), throttleRatio = null,
                verdict = BenchmarkVerdict.WARMING_UP,
            )
        }
        val elapsedMs = (nowMs - start).coerceAtLeast(1)
        val windowStart = nowMs - BenchmarkGate.SUSTAINED_WINDOW_MS
        val windowFrames = samples.count { it.atMs > windowStart }
        val windowMs = minOf(elapsedMs, BenchmarkGate.SUSTAINED_WINDOW_MS)
        val buckets = buildBuckets(start, nowMs)
        val fullBuckets = buckets.filter {
            (it.startSec * 1000 + BenchmarkGate.BUCKET_MS) <= elapsedMs
        }
        val throttleRatio = if (fullBuckets.size >= 2 && fullBuckets.first().fps > 0) {
            fullBuckets.last().fps / fullBuckets.first().fps
        } else {
            null
        }
        val sustainedFps = windowFrames * 1000.0 / windowMs
        val verdict = when {
            elapsedMs < BenchmarkGate.MIN_SUSTAINED_ELAPSED_MS -> BenchmarkVerdict.RUNNING
            sustainedFps >= BenchmarkGate.SUSTAINED_FPS_GATE -> BenchmarkVerdict.PASS
            else -> BenchmarkVerdict.FAIL
        }
        return BenchmarkSnapshot(
            elapsedMs = elapsedMs,
            frames = samples.size,
            warmupFramesSeen = minOf(seen, warmupFrames),
            overallFps = samples.size * 1000.0 / elapsedMs,
            sustainedFps = sustainedFps,
            totalLatency = summarizeLatencies(samples.map { it.totalMs }),
            inferenceLatency = summarizeLatencies(samples.map { it.inferenceMs }),
            preprocessLatency = summarizeLatencies(samples.map { it.preprocessMs }),
            buckets = buckets,
            throttleRatio = throttleRatio,
            verdict = verdict,
        )
    }

    private fun buildBuckets(startMs: Long, nowMs: Long): List<BenchmarkBucket> {
        val byBucket = samples.groupBy { (it.atMs - startMs) / BenchmarkGate.BUCKET_MS }
        // -1: at an exact bucket boundary the next bucket has no data yet.
        val lastBucket = ((nowMs - startMs - 1) / BenchmarkGate.BUCKET_MS).coerceAtLeast(0)
        return (0..lastBucket).map { index ->
            val bucketSamples = byBucket[index].orEmpty()
            val bucketStartMs = startMs + index * BenchmarkGate.BUCKET_MS
            val coveredMs = minOf(BenchmarkGate.BUCKET_MS, nowMs - bucketStartMs)
                .coerceAtLeast(1)
            BenchmarkBucket(
                startSec = index * BenchmarkGate.BUCKET_MS / 1000,
                frames = bucketSamples.size,
                fps = bucketSamples.size * 1000.0 / coveredMs,
                meanLatencyMs = if (bucketSamples.isEmpty()) {
                    0.0
                } else {
                    bucketSamples.map { it.totalMs }.average()
                },
            )
        }
    }
}

/**
 * One CSV-shaped log line (logcat tag MimicBenchmark). [configLabel]
 * names the path under test, e.g. "glr-fp16-cpu-xnnpack" or
 * "glr-fp16-gpu". Bucket fps are appended as `buckets_fps=a;b;c`
 * so the thermal series survives copy-paste from logcat.
 */
fun formatBenchmarkLogLine(configLabel: String, snapshot: BenchmarkSnapshot): String {
    fun fmt(value: Double): String = "%.2f".format(value)
    val buckets = snapshot.buckets.joinToString(";") { fmt(it.fps) }
    return listOf(
        "config=$configLabel",
        "elapsed_s=${snapshot.elapsedMs / 1000}",
        "frames=${snapshot.frames}",
        "overall_fps=${fmt(snapshot.overallFps)}",
        "sustained_fps=${fmt(snapshot.sustainedFps)}",
        "total_ms_mean=${fmt(snapshot.totalLatency.meanMs)}",
        "total_ms_p95=${fmt(snapshot.totalLatency.p95Ms)}",
        "infer_ms_mean=${fmt(snapshot.inferenceLatency.meanMs)}",
        "infer_ms_p95=${fmt(snapshot.inferenceLatency.p95Ms)}",
        "pre_ms_mean=${fmt(snapshot.preprocessLatency.meanMs)}",
        "throttle_ratio=${snapshot.throttleRatio?.let { fmt(it) } ?: "na"}",
        "verdict=${snapshot.verdict}",
        "buckets_fps=$buckets",
    ).joinToString(",")
}
