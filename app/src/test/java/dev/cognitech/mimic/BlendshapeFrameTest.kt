package dev.cognitech.mimic

import dev.cognitech.mimic.core.BlendshapeFrame
import org.junit.Assert.assertEquals
import org.junit.Test

class BlendshapeFrameTest {
    @Test
    fun neutralFrameHas68ZeroWeights() {
        val frame = BlendshapeFrame.neutral(timestampMs = 42L)
        assertEquals(68, frame.weights.size)
        assertEquals(0f, frame.weights.sum())
        assertEquals(42L, frame.timestampMs)
    }

    @Test(expected = IllegalArgumentException::class)
    fun wrongWeightCountIsRejected() {
        BlendshapeFrame(
            timestampMs = 0L,
            weights = FloatArray(52),
            headPose = dev.cognitech.mimic.core.HeadPose.IDENTITY,
        )
    }
}
