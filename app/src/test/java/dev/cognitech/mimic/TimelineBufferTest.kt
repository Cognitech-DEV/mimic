package dev.cognitech.mimic

import dev.cognitech.mimic.base.TimelineBuffer
import org.junit.Assert.assertEquals
import org.junit.Test

class TimelineBufferTest {
    @Test
    fun trailingWindowAndEviction() {
        val buf = TimelineBuffer<Long>(capacityMs = 3000) { it }
        for (t in 0L..5000L step 500) buf.add(t)
        assertEquals(listOf(3000L, 3500L, 4000L, 4500L, 5000L), buf.window(5000, 2500))
        assertEquals(listOf(5000L), buf.window(5000, 500))
    }
}
