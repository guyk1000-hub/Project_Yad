package yad.core

import java.io.File
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ContactCheckTest {
    /** Each channel a sine of the given amplitude (RMS = amplitude / √2). */
    private fun window(amplitudes: DoubleArray, spikeAt: Int? = null, spike: Double = 0.0) = EmgWindow(FloatArray(800) { i ->
        val ch = i / 100
        val t = i % 100
        if (ch == spikeAt && t == 50) spike.toFloat() else (amplitudes[ch] * sin(t * 0.7 + ch)).toFloat()
    })

    @Test
    fun `muscle on several channels is good contact`() {
        assertTrue(ContactCheck.isGood(window(doubleArrayOf(400.0, 300.0, 500.0, 350.0, 60.0, 50.0, 40.0, 45.0))))
        assertTrue(ContactCheck.isGood(window(DoubleArray(8) { 1500.0 })), "strong but even")
    }

    @Test
    fun `one channel far above the others is bad contact (Guy's POINT, channel 8)`() {
        val w = window(DoubleArray(8) { if (it == 7) 4200.0 else 340.0 })
        assertEquals(setOf(7), ContactCheck.badChannels(w))
        assertEquals("channel 8", ContactCheck.describe(ContactCheck.badChannels(w)))
    }

    @Test
    fun `a spike is bad contact, small channels far above a quiet rest are not`() {
        assertEquals(setOf(6), ContactCheck.badChannels(window(DoubleArray(8) { 50.0 }, spikeAt = 6, spike = 52_000.0)))
        assertTrue(ContactCheck.isGood(window(DoubleArray(8) { if (it == 2) 300.0 else 5.0 })), "below the µV floor")
    }

    @Test
    fun `live warning needs lasting bad contact`() {
        val bad = window(DoubleArray(8) { if (it == 7) 4200.0 else 340.0 })
        val good = window(DoubleArray(8) { 100.0 })
        val live = ContactCheck.Live()
        assertTrue(live.add(bad).isEmpty())
        assertTrue(live.add(good).isEmpty())
        assertTrue(live.add(bad).isEmpty())
        assertEquals(setOf(7), live.add(bad))
        repeat(3) { live.add(good) }
        assertTrue(live.add(good).isEmpty(), "clears once contact is back")
        assertEquals("channels 7 and 8", ContactCheck.describe(setOf(7, 6)))
    }

    @Test
    fun `rarely fires on the bundled recordings`() {
        val dir = File(System.getProperty("yad.models.dir"))
        var flagged = 0
        var total = 0
        for (f in dir.listFiles { x -> x.name.startsWith("replay_") }!!) {
            val r = ReplayRecording.parse(f.readBytes())
            flagged += r.windows.count { !ContactCheck.isGood(it) }
            total += r.size
        }
        assertTrue(total > 1000)
        assertTrue(flagged * 200 <= total, "$flagged of $total windows flagged")
    }
}
