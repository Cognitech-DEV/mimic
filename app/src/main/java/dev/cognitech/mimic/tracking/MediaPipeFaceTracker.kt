package dev.cognitech.mimic.tracking

import android.content.Context
import android.graphics.Bitmap
import android.os.SystemClock
import com.google.mediapipe.framework.image.BitmapImageBuilder
import dev.cognitech.mimic.base.ClockDomain
import dev.cognitech.mimic.base.SignalTiming
import dev.cognitech.mimic.core.DebugLog
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarker
import com.google.mediapipe.tasks.vision.facelandmarker.FaceLandmarkerResult

/** Result delivered to the UI/solver: observation plus measured timings. */
data class TrackingResult(
    val observation: FaceObservation?,
    /** Wall time from frame submission to result callback. */
    val inferenceMs: Long,
    val inputWidth: Int,
    val inputHeight: Int,
)

/**
 * MediaPipe Face Landmarker in LIVE_STREAM mode: 478 landmarks and 52
 * blendshape scores per frame. GPU delegate first, CPU fallback if GPU
 * initialization fails. Frames are processed on-device and never stored.
 */
class MediaPipeFaceTracker(
    context: Context,
    private val onResult: (TrackingResult) -> Unit,
    private val onError: (String) -> Unit,
    /** GPU delegate only when the user enabled GPU acceleration. */
    useGpu: Boolean = false,
) {
    private var landmarker: FaceLandmarker? = null
    private var submitTimeMs: Long = 0L
    private var sequence: Long = 0
    /** timestampMs -> sensor capture timestamp ns, for result timing. */
    private val pendingCaptureNs = mutableMapOf<Long, Long>()
    private var inputWidth: Int = 0
    private var inputHeight: Int = 0

    /** Delegate actually in use: "gpu", "cpu", or a CPU fallback label. */
    var delegateLabel: String = "cpu"
        private set

    init {
        DebugLog.breadcrumb(
            "mediapipe_landmarker_create",
            mapOf(
                "backend" to "MEDIAPIPE",
                "requested_delegate" to if (useGpu) "GPU" else "CPU",
            ),
        )
        val loadStartMs = SystemClock.elapsedRealtime()
        landmarker = if (useGpu) {
            createLandmarker(context, Delegate.GPU)?.also { delegateLabel = "gpu" }
                ?: createLandmarker(context, Delegate.CPU)
                    ?.also { delegateLabel = "cpu-mediapipe-gpu-init-failed" }
        } else {
            createLandmarker(context, Delegate.CPU)
        }
        if (useGpu && delegateLabel != "gpu") {
            DebugLog.record(
                "delegate_fallback",
                mapOf(
                    "backend" to "MEDIAPIPE",
                    "requested_delegate" to "GPU",
                    "actual_delegate" to delegateLabel,
                    "reason" to "mediapipe-gpu-init-failed",
                ),
            )
        }
        DebugLog.record(
            "model_load",
            mapOf(
                "backend" to "MEDIAPIPE",
                "model" to "face-landmarker",
                "model_asset" to MODEL_ASSET,
                "requested_delegate" to if (useGpu) "GPU" else "CPU",
                "actual_delegate" to delegateLabel,
                "success" to (landmarker != null),
                "duration_ms" to SystemClock.elapsedRealtime() - loadStartMs,
            ),
        )
        if (landmarker == null) {
            onError("Face Landmarker failed to initialize (GPU and CPU).")
        }
    }

    private fun createLandmarker(context: Context, delegate: Delegate): FaceLandmarker? {
        return try {
            val baseOptions = BaseOptions.builder()
                .setModelAssetPath(MODEL_ASSET)
                .setDelegate(delegate)
                .build()
            val options = FaceLandmarker.FaceLandmarkerOptions.builder()
                .setBaseOptions(baseOptions)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumFaces(1)
                .setOutputFaceBlendshapes(true)
                .setResultListener { result, _ -> handleResult(result) }
                .setErrorListener { error -> onError(error.message ?: "tracking error") }
                .build()
            FaceLandmarker.createFromOptions(context, options)
        } catch (e: Exception) {
            null
        }
    }

    /** Submit one upright, mirrored front-camera frame. Drops are handled by LIVE_STREAM. */
    fun onFrame(bitmap: Bitmap, timestampMs: Long, captureTimestampNs: Long = 0) {
        val lm = landmarker ?: return
        submitTimeMs = SystemClock.uptimeMillis()
        if (captureTimestampNs > 0) {
            synchronized(pendingCaptureNs) {
                pendingCaptureNs[timestampMs] = captureTimestampNs
                if (pendingCaptureNs.size > 64) {
                    pendingCaptureNs.remove(pendingCaptureNs.keys.first())
                }
            }
        }
        inputWidth = bitmap.width
        inputHeight = bitmap.height
        val mpImage = BitmapImageBuilder(bitmap).build()
        lm.detectAsync(mpImage, timestampMs)
    }

    private fun handleResult(result: FaceLandmarkerResult) {
        val inferenceMs = SystemClock.uptimeMillis() - submitTimeMs
        val faces = result.faceLandmarks()
        if (faces.isEmpty()) {
            onResult(TrackingResult(null, inferenceMs, inputWidth, inputHeight))
            return
        }
        val landmarks = faces[0]
        val flat = FloatArray(landmarks.size * 3)
        landmarks.forEachIndexed { i, lm ->
            flat[i * 3] = lm.x()
            flat[i * 3 + 1] = lm.y()
            flat[i * 3 + 2] = lm.z()
        }
        val blendshapes = mutableMapOf<String, Float>()
        result.faceBlendshapes().ifPresent { classifications ->
            if (classifications.isNotEmpty()) {
                classifications[0].forEach { category ->
                    blendshapes[category.categoryName()] = category.score()
                }
            }
        }
        onResult(
            TrackingResult(
                observation = FaceObservation(
                    timestampMs = result.timestampMs(),
                    landmarks = flat,
                    blendshapes = blendshapes,
                    transformationMatrix = null,
                    frameWidth = inputWidth,
                    frameHeight = inputHeight,
                    sourceId = "mediapipe-face-landmarker",
                    timing = synchronized(pendingCaptureNs) {
                        pendingCaptureNs.remove(result.timestampMs())
                    }?.let { captureNs ->
                        SignalTiming(
                            captureStartNs = captureNs,
                            captureEndNs = captureNs,
                            producedAtNs = SystemClock.elapsedRealtimeNanos(),
                            sequence = sequence++,
                            captureClock = ClockDomain.SENSOR_MONOTONIC,
                        )
                    },
                ),
                inferenceMs = inferenceMs,
                inputWidth = inputWidth,
                inputHeight = inputHeight,
            ),
        )
    }

    fun close() {
        DebugLog.breadcrumb("mediapipe_close", mapOf("backend" to "MEDIAPIPE"))
        landmarker?.close()
        landmarker = null
    }

    companion object {
        const val MODEL_ASSET = "face_landmarker.task"
    }
}
