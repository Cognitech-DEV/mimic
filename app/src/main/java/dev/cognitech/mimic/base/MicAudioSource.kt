package dev.cognitech.mimic.base

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaRecorder
import android.os.SystemClock
import kotlin.concurrent.thread

/**
 * Microphone implementation of [AudioPerceptionSource]: 16 kHz mono,
 * 512-sample frames, on-device feature extraction. Raw audio is never
 * stored or uploaded; only [AudioFrame] measurements leave this class.
 * Requires RECORD_AUDIO permission (checked by the UI layer).
 */
class MicAudioSource : AudioPerceptionSource {
    override val sourceId = "mic-16k"
    @Volatile private var running = false
    private var worker: Thread? = null

    @SuppressLint("MissingPermission")
    override fun start(listener: (AudioFrame) -> Unit) {
        if (running) return
        running = true
        worker = thread(name = "mimic-mic") {
            val minBuf = AudioRecord.getMinBufferSize(
                AudioFeatures.SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
            )
            val record = AudioRecord(
                MediaRecorder.AudioSource.MIC,
                AudioFeatures.SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_FLOAT,
                maxOf(minBuf, AudioFeatures.FRAME * 4 * 4),
            )
            if (record.state != AudioRecord.STATE_INITIALIZED) {
                record.release(); running = false; return@thread
            }
            val noise = AudioFeatures.NoiseFloor()
            val buf = FloatArray(AudioFeatures.FRAME)
            var sequence = 0L
            var totalFrames = 0L
            val audioTs = AudioTimestamp()
            record.startRecording()
            while (running) {
                var read = 0
                while (read < buf.size && running) {
                    val n = record.read(buf, read, buf.size - read, AudioRecord.READ_BLOCKING)
                    if (n <= 0) break
                    read += n
                }
                if (read < buf.size) break
                totalFrames += read
                noise.update(buf)
                // Map the frame end onto the monotonic clock via the
                // hardware timestamp when available; the frame covers
                // the preceding 32 ms, it is not an instant at read time.
                val frameNs = AudioFeatures.FRAME * 1_000_000_000L / AudioFeatures.SAMPLE_RATE
                val endNs = if (record.getTimestamp(audioTs, AudioTimestamp.TIMEBASE_MONOTONIC)
                        == AudioRecord.SUCCESS
                ) {
                    audioTs.nanoTime +
                        (totalFrames - audioTs.framePosition) * 1_000_000_000L /
                        AudioFeatures.SAMPLE_RATE
                } else {
                    SystemClock.elapsedRealtimeNanos()
                }
                val timing = SignalTiming(
                    captureStartNs = endNs - frameNs,
                    captureEndNs = endNs,
                    producedAtNs = SystemClock.elapsedRealtimeNanos(),
                    sequence = sequence++,
                    captureClock = ClockDomain.AUDIO_MONOTONIC,
                )
                listener(
                    AudioFeatures.extract(
                        buf, SystemClock.uptimeMillis(), noise.db, timing,
                    ),
                )
            }
            record.stop(); record.release()
        }
    }

    override fun stop() {
        running = false
        worker?.join(500)
        worker = null
    }

    override fun close() = stop()
}
