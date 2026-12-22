package dev.cognitech.mimic.speech

/**
 * Speech recognition module interface. Implementations may use the
 * platform recognizer or a bundled on-device model; the choice is made
 * per build/flavor, consumers only see transcripts. Audio must be
 * processed on-device unless the user explicitly opts into a cloud
 * engine, and that choice must be disclosed in the UI.
 */
interface SpeechEngine {
    val id: String
    val displayName: String

    /** True if recognition runs fully on this device. */
    val isOnDevice: Boolean

    fun start(languageTag: String, listener: Listener)
    fun stop()
    fun close()

    interface Listener {
        fun onPartialTranscript(text: String)
        fun onFinalTranscript(text: String)
        fun onError(message: String)
    }
}
