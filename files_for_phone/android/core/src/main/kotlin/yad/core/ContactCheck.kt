package yad.core

import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Electrode contact, per window of filtered EMG. A channel counts as bad contact when it is far above
 * the others (RMS ≥ [RATIO] × the median channel and ≥ [MIN_RMS_UV]) or spikes beyond [SPIKE_UV].
 * Muscle raises several channels together; a loose electrode or a moving band raises one alone.
 *
 * Thresholds: Guy's 22 Nov POINT takes had channel 8 at ~3000 µV vs ~240 on the others, with spikes
 * up to 52,000 µV (REPORT_NOTES E-fingers). In the bundled recordings the rule flags 1 of 1305
 * windows (ContactCheckTest).
 */
object ContactCheck {
    const val RATIO = 8.0
    const val MIN_RMS_UV = 500.0
    const val SPIKE_UV = 20_000.0

    /** Bad channels of [w], numbered from 0 (empty = good contact). */
    fun badChannels(w: EmgWindow): Set<Int> {
        val rms = DoubleArray(w.channels)
        val peak = DoubleArray(w.channels)
        for (ch in 0 until w.channels) {
            var s = 0.0
            for (t in 0 until w.length) {
                val x = w[ch, t].toDouble()
                s += x * x
                if (abs(x) > peak[ch]) peak[ch] = abs(x)
            }
            rms[ch] = sqrt(s / w.length)
        }
        val sorted = rms.sorted()
        val median = if (sorted.size % 2 == 1) sorted[sorted.size / 2] else (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2
        return (0 until w.channels).filter { ch ->
            peak[ch] >= SPIKE_UV || (rms[ch] >= MIN_RMS_UV && rms[ch] >= RATIO * median)
        }.toSet()
    }

    fun isGood(w: EmgWindow) = badChannels(w).isEmpty()

    /**
     * Live contact over the last [windows] windows: a channel is reported once it was bad in at least
     * [needed] of them, so a single bump doesn't raise a warning.
     */
    class Live(val windows: Int = 5, val needed: Int = 3) {
        private val recent = ArrayDeque<Set<Int>>()

        /** Adds a window; returns the channels with lasting bad contact (numbered from 0). */
        fun add(w: EmgWindow): Set<Int> {
            recent.addLast(badChannels(w))
            if (recent.size > windows) recent.removeFirst()
            return recent.flatten().groupingBy { it }.eachCount().filterValues { it >= needed }.keys
        }

        fun clear() = recent.clear()
    }

    /** "channel 8" / "channels 7 and 8", numbered from 1 as on the armband. */
    fun describe(channels: Set<Int>): String {
        val n = channels.sorted().map { it + 1 }
        return when (n.size) {
            0 -> "no channel"
            1 -> "channel ${n[0]}"
            else -> "channels ${n.dropLast(1).joinToString(", ")} and ${n.last()}"
        }
    }
}
