package dev.cognitech.mimic.base

import android.graphics.Bitmap
import dev.cognitech.mimic.tracking.FaceObservation

/**
 * Perception base layer (architecture decision, 2026-12-23).
 *
 * Two application-independent measurement streams feed every app:
 * camera -> face perception, microphone -> audio perception. Apps
 * (emotion recognition, lip reading, future modules) consume these
 * interfaces only; they must not depend on a concrete backend.
 * MediaPipe Face Landmarker is the current face backend; GNM
 * Prediction GLR is the candidate second backend (ROADMAP v0.5) and
 * must plug in behind [FacePerceptionSource] without app changes.
 * Windowing, calibration and fusion are app-layer policy, not base.
 */

enum class ExpressionParamSet { MEDIAPIPE_BLENDSHAPE_52, GNM_EXPRESSION_383 }

data class FaceSourceCapabilities(
    val sourceId: String,
    val landmarkCount: Int,
    val expressionParamSet: ExpressionParamSet,
    /** True if per-landmark uncertainty is emitted (GNM GLR). */
    val hasLandmarkUncertainty: Boolean,
)

interface FacePerceptionSource {
    val capabilities: FaceSourceCapabilities

    /** Delegate actually in use after [start] (for UI/benchmark labels). */
    val delegateLabel: String get() = "unknown"

    fun start(listener: (FaceObservation) -> Unit)
    fun stop()
    fun close()
}

/** Face source fed upright camera frames by the camera layer. */
interface CameraFrameFaceSource : FacePerceptionSource {
    fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long = 0)
}

/** One audio analysis frame (hop ~32 ms at 16 kHz). */
data class AudioFrame(
    val timestampMs: Long,
    val voiced: Boolean,
    /** log F0 (Hz), valid when voiced. */
    val logF0: Float,
    /** log RMS energy. */
    val logEnergy: Float,
    val spectralCentroidHz: Float,
    /** MFCC 1..12. */
    val mfcc: FloatArray,
    /** 0..1 signal quality (SNR estimate). */
    val quality: Float,
    /** Spectral rolloff (85%) Hz; 0 when unavailable. */
    val spectralRolloffHz: Float = 0f,
    /** Zero-crossing rate 0..1. */
    val zeroCrossingRate: Float = 0f,
    /** Capture/production timing; see SignalTiming. */
    val timing: SignalTiming? = null,
) {
    override fun equals(other: Any?): Boolean =
        other is AudioFrame && timestampMs == other.timestampMs &&
            voiced == other.voiced && mfcc.contentEquals(other.mfcc)
    override fun hashCode(): Int = 31 * timestampMs.hashCode() + mfcc.contentHashCode()
}

interface AudioPerceptionSource {
    val sourceId: String
    /** Frame stream; VAD state is carried per frame ([AudioFrame.voiced]). */
    fun start(listener: (AudioFrame) -> Unit)
    fun stop()
    fun close()
}

/**
 * Timestamped ring buffer with sliding-window queries. Apps keep one
 * per stream and query trailing windows at their own decision stride;
 * window length is app policy (emotion: face 3 s / audio 4 s voiced).
 */
class TimelineBuffer<T>(private val capacityMs: Long, private val timeOf: (T) -> Long) {
    private val items = ArrayDeque<T>()

    @Synchronized
    fun add(item: T) {
        items.addLast(item)
        val cutoff = timeOf(item) - capacityMs
        while (items.isNotEmpty() && timeOf(items.first()) < cutoff) items.removeFirst()
    }

    /** Items in (endMs - windowMs, endMs], oldest first. */
    @Synchronized
    fun window(endMs: Long, windowMs: Long): List<T> =
        items.filter { timeOf(it) in (endMs - windowMs + 1)..endMs }

    @Synchronized
    fun clear() = items.clear()
}

/**
 * ns-keyed timeline buffer (design §3): window membership by capture
 * time, alignAt queries, hard sample cap. The ms [TimelineBuffer]
 * remains for app windows; new L2/sync code uses this.
 */
class TimelineBufferNs<T>(
    private val capacityNs: Long,
    private val maxSamples: Int = 4096,
    private val captureMidNs: (T) -> Long,
) {
    private val items = ArrayDeque<T>()

    @Synchronized
    fun add(item: T) {
        items.addLast(item)
        val cutoff = captureMidNs(item) - capacityNs
        while (items.isNotEmpty() &&
            (captureMidNs(items.first()) < cutoff || items.size > maxSamples)
        ) {
            items.removeFirst()
        }
    }

    /** Items with capture mid in (endNs - windowNs, endNs], oldest first. */
    @Synchronized
    fun windowByCapture(endNs: Long, windowNs: Long): List<T> =
        items.filter { captureMidNs(it) in (endNs - windowNs + 1)..endNs }

    @Synchronized
    fun alignAt(
        requestedNs: Long,
        toleranceNs: Long,
        policy: AlignmentPolicy = AlignmentPolicy.NEAREST,
    ): AlignedValue<T>? = alignAt(items.toList(), requestedNs, toleranceNs, policy, captureMidNs)

    @Synchronized
    fun snapshot(): List<T> = items.toList()

    @Synchronized
    fun clear() = items.clear()
}
