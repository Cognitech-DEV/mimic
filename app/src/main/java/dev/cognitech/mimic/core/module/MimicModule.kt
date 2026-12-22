package dev.cognitech.mimic.core.module

/**
 * A Mimic capability module. The app is a set of on-device perception
 * modules (face tracking, emotion estimation, voice emotion recognition, ...)
 * coordinated through [ModuleEvent]s. New capabilities are
 * added by implementing this interface and registering in the app graph;
 * modules must not depend on each other's implementations.
 */
interface MimicModule {
    /** Stable identifier, e.g. "face-tracking", "emotion", "speech". */
    val id: String
    val displayName: String
    fun start()
    fun stop()
}

/** Events modules publish for other modules and the UI to consume. */
sealed interface ModuleEvent {
    val timestampMs: Long

    data class ExpressionUpdated(
        override val timestampMs: Long,
        /** MediaPipe/ARKit-style blendshape scores, 0..1. */
        val blendshapes: Map<String, Float>,
    ) : ModuleEvent

    data class EmotionUpdated(
        override val timestampMs: Long,
        val estimate: dev.cognitech.mimic.emotion.EmotionEstimate,
    ) : ModuleEvent

    data class VoiceEmotionUpdated(
        override val timestampMs: Long,
        val estimate: dev.cognitech.mimic.emotion.EmotionEstimate,
        /** 0..1 signal quality; fusion scales voice weight by this. */
        val reliability: Float,
    ) : ModuleEvent
}

/** Minimal synchronous event bus; listeners are invoked on the publisher thread. */
class ModuleEventBus {
    private val listeners = mutableListOf<(ModuleEvent) -> Unit>()

    fun subscribe(listener: (ModuleEvent) -> Unit) {
        synchronized(listeners) { listeners.add(listener) }
    }

    fun publish(event: ModuleEvent) {
        val snapshot = synchronized(listeners) { listeners.toList() }
        snapshot.forEach { it(event) }
    }
}
