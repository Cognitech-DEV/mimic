package dev.cognitech.mimic

import dev.cognitech.mimic.core.ExpressionFrame
import dev.cognitech.mimic.core.HeadPose
import org.junit.Assert.assertEquals
import org.junit.Test

class ExpressionFrameTest {

    @Test
    fun neutralFrameHasZeroCoefficients() {
        val frame = ExpressionFrame.neutral(timestampMs = 42L)
        assertEquals(42L, frame.timestampMs)
        assertEquals(ExpressionFrame.GNM_EXPRESSION_DIMENSIONS, frame.coefficients.size)
        assertEquals(0f, frame.coefficients.sum())
    }

    @Test(expected = IllegalArgumentException::class)
    fun wrongCoefficientCountRejected() {
        ExpressionFrame(
            timestampMs = 0L,
            coefficients = FloatArray(52),
            headPose = HeadPose.IDENTITY,
        )
    }
}
