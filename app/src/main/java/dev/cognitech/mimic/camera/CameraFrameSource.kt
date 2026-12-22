package dev.cognitech.mimic.camera

/**
 * Front-camera frame source (CameraX ImageAnalysis, latest-frame
 * backpressure). Frames are handed to the tracker and never stored.
 */
interface CameraFrameSource {
    fun start()
    fun stop()
}
