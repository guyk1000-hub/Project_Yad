package yad.core

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * A short guided session: hold each gesture for [PHASE_SECONDS] while the live pipeline runs.
 * With [takes] > 1 (a recording to train on) the gestures repeat, with a short rest between takes.
 * Records the raw (unfiltered) samples with the gesture being held, plus what the phone decided
 * for each window, so the same data can be run through the Pi's Python code on a PC
 * (files_for_phone/tools/analyze_check.py). Pure Kotlin, so the file format is tested on the PC.
 */
class GuidedCheck(
    val model: String,
    val rmsOver: String,
    val classes: IntArray,
    val sampleRate: Int = 500,
    val phaseSeconds: Int = PHASE_SECONDS,
    val takes: Int = 1,
    /** The gestures to hold, in order (REST first). */
    val gestures: List<Gesture> = GESTURES,
) {
    data class Phase(val label: Int, val title: String, val seconds: Int)

    val phases: List<Phase> = listOf(Phase(-1, "Get ready: relax your arm", READY_SECONDS)) +
        (1..takes).flatMap { t ->
            val tag = if (takes > 1) " (take $t/$takes)" else ""
            (if (t > 1) listOf(Phase(-1, "Relax your arm", BREAK_SECONDS)) else emptyList()) +
                gestures.map { Phase(it.id, it.name + tag, phaseSeconds) }
        }

    private val labels = ByteArrayOutputStream()
    private val samples = ByteArrayOutputStream()
    private val windows = ByteArrayOutputStream()
    var sampleCount = 0
        private set

    /** Ignore the first second of each gesture (moving into it). */
    val settleSamples = sampleRate

    /** Index of the first sample of each phase. */
    private val phaseStart = IntArray(phases.size) { -1 }

    /** Per phase: samples from the phase start to the first right decision (the reaction time). */
    private val firstRight = HashMap<Int, Int>()

    // Per gesture id: windows scored / correct, and what the wrong answers were.
    private val scored = HashMap<Int, Int>()
    private val correct = HashMap<Int, Int>()
    private val wrong = HashMap<Int, HashMap<Int, Int>>()

    /** Raw samples recorded so far, in µV, with the gesture label of each (-1 = getting ready). */
    private val rawSamples = ArrayList<DoubleArray>()
    private val rawLabels = ArrayList<Int>()
    val raw: List<DoubleArray> get() = rawSamples
    val rawLabelsList: List<Int> get() = rawLabels

    fun addSample(uv: DoubleArray, phaseIndex: Int) {
        rawSamples.add(uv)
        rawLabels.add(phases[phaseIndex].label)
        if (phaseStart[phaseIndex] < 0) phaseStart[phaseIndex] = sampleCount
        labels.write(phases[phaseIndex].label)
        val b = ByteBuffer.allocate(8 * 8).order(ByteOrder.LITTLE_ENDIAN)
        uv.forEach { b.putDouble(it) }
        samples.write(b.array())
        sampleCount++
    }

    /**
     * One completed window, ending at the last sample added. Scored only if the whole window lies
     * inside one gesture phase and starts at least [settleSamples] (1 s) after the phase began.
     */
    fun addWindow(phaseIndex: Int, predictedClass: Int, probs: DoubleArray, windowLength: Int) {
        val end = sampleCount - 1
        val label = phases[phaseIndex].label
        val b = ByteBuffer.allocate(4 + 1 + 1 + 8 * probs.size).order(ByteOrder.LITTLE_ENDIAN)
        b.putInt(end); b.put(label.toByte()); b.put(predictedClass.toByte())
        probs.forEach { b.putDouble(it) }
        windows.write(b.array())
        val start = end - windowLength + 1
        if (label < 0 || start < phaseStart[phaseIndex] + settleSamples) return
        scored[label] = (scored[label] ?: 0) + 1
        if (predictedClass == label) correct[label] = (correct[label] ?: 0) + 1
        else wrong.getOrPut(label) { HashMap() }.merge(predictedClass, 1, Int::plus)
    }

    /**
     * A decision the pipeline made (what would go to the hand), at the last sample added. Records
     * how long after the cue the first right decision came, per gesture phase.
     */
    fun addDecision(phaseIndex: Int, decidedClass: Int) {
        val label = phases[phaseIndex].label
        if (label < 0 || decidedClass != label || phaseIndex in firstRight) return
        firstRight[phaseIndex] = sampleCount - 1 - phaseStart[phaseIndex]
    }

    /** Reaction time in ms per gesture phase that got a right decision, in phase order. */
    fun reactionMs(): List<Pair<Gesture, Int>> = firstRight.keys.sorted().mapNotNull { i ->
        Gesture.fromId(phases[i].label)?.let { it to firstRight.getValue(i) * 1000 / sampleRate }
    }

    /** A gesture's result in a check: % of windows right (null = none scored), the most common wrong answer, reaction time. */
    data class GestureScore(val gesture: Gesture, val percent: Int?, val mostlyAs: Gesture?, val reactionMs: Int?)

    /** Per gesture, in the order they were asked; the reaction time is the first take's. */
    fun scores(): List<GestureScore> {
        val reaction = reactionMs().groupBy({ it.first }, { it.second })
        return gestures.map { g ->
            val n = scored[g.id] ?: 0
            GestureScore(
                g,
                if (n == 0) null else 100 * (correct[g.id] ?: 0) / n,
                wrong[g.id]?.maxByOrNull { it.value }?.key?.let { Gesture.fromId(it) },
                if (g == Gesture.REST) null else reaction[g]?.firstOrNull(),
            )
        }
    }

    /** One line per gesture: accuracy and the most common wrong answer. */
    fun results(): List<String> = gestures.map { g ->
        val n = scored[g.id] ?: 0
        val ok = correct[g.id] ?: 0
        val confusion = wrong[g.id]?.maxByOrNull { it.value }?.let { (cls, k) ->
            "  (else mostly ${Gesture.fromId(cls)?.name ?: cls} ×$k)"
        } ?: ""
        if (n == 0) "${g.name.padEnd(6)} no windows" else "%-6s %3d%%  (%d/%d)%s".format(g.name, 100 * ok / n, ok, n, confusion)
    } + reactionSummary()

    /** Share of scored windows that were right, over all gestures (null before any). */
    fun overallPercent(): Int? {
        val n = scored.values.sum()
        return if (n == 0) null else correct.values.sum() * 100 / n
    }

    /** Median reaction time over the moving gestures, or null if none was decided. */
    fun medianReactionMs(): Int? {
        val r = reactionMs().filter { it.first != Gesture.REST }.map { it.second }.sorted()
        if (r.isEmpty()) return null
        return if (r.size % 2 == 1) r[r.size / 2] else (r[r.size / 2 - 1] + r[r.size / 2]) / 2
    }

    /** "Reaction: CLOSE 820 ms, OPEN 900 ms, … · median 860 ms" (moving gestures; REST starts the check). */
    fun reactionSummary(): List<String> {
        val r = reactionMs().filter { it.first != Gesture.REST }
        if (r.isEmpty()) return listOf("Reaction: no right decisions yet")
        val sorted = r.map { it.second }.sorted()
        val median = if (sorted.size % 2 == 1) sorted[sorted.size / 2] else (sorted[sorted.size / 2 - 1] + sorted[sorted.size / 2]) / 2
        val missed = gestures.count { it != Gesture.REST } - r.size
        return listOf("Reaction (cue → first right decision): " + r.joinToString(", ") { "${it.first.name} ${it.second} ms" } +
            " · median $median ms" + if (missed > 0) " · $missed gestures never decided" else "")
    }

    /** File: b"YADC", int32 version, int32 header length, header JSON, then samples and windows. */
    fun toBytes(): ByteArray {
        val header = """{"model":"$model","scalar_rms_over":"$rmsOver","sampling_rate":$sampleRate,""" +
            """"window_length":100,"phase_seconds":$phaseSeconds,"ready_seconds":$READY_SECONDS,"takes":$takes,""" +
            """"settle_samples":$settleSamples,"classes":[${classes.joinToString(",")}]}"""
        val h = header.toByteArray(Charsets.UTF_8)
        val out = ByteArrayOutputStream()
        val head = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        head.put("YADC".toByteArray(Charsets.US_ASCII)); head.putInt(1); head.putInt(h.size)
        out.write(head.array()); out.write(h)
        val n = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN)
        out.write(n.putInt(sampleCount).array())
        out.write(labels.toByteArray())
        out.write(samples.toByteArray())
        val w = windows.toByteArray()
        val perWindow = 4 + 1 + 1 + 8 * classes.size
        out.write(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(w.size / perWindow).array())
        out.write(w)
        return out.toByteArray()
    }

    companion object {
        val GESTURES = GestureSet.BASIC.gestures
        const val PHASE_SECONDS = 6
        const val READY_SECONDS = 3
        const val BREAK_SECONDS = 5

        /** Raw samples and their labels from a file written by [toBytes] (a check, calibration or recording). */
        fun readSamples(bytes: ByteArray): Pair<List<DoubleArray>, List<Int>> {
            val b = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            require(bytes.size >= 16 && String(bytes, 0, 4, Charsets.US_ASCII) == "YADC") { "not a Yad recording" }
            b.position(4)
            require(b.int == 1) { "unsupported recording version" }
            val headerLen = b.int
            val header = String(bytes, 12, headerLen, Charsets.UTF_8)
            require("\"sampling_rate\":500," in header) { "only 500 samples/s recordings are supported" }
            b.position(12 + headerLen)
            val n = b.int
            require(n >= 0 && b.remaining() >= n + 64L * n) { "truncated recording" }
            val labels = List(n) { b.get().toInt() }
            val raw = List(n) { DoubleArray(8) { b.double } }
            return raw to labels
        }
    }
}
