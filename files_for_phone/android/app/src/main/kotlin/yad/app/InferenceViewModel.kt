package yad.app

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.update
import yad.app.ui.label
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withTimeoutOrNull
import kotlinx.coroutines.yield
import yad.app.armband.ArmbandReceiver
import yad.app.hand.Haifa3dBleHand
import yad.app.hand.HandControllerV2Hand
import yad.app.hand.HandDriver
import yad.app.hand.HandState
import yad.app.hand.SimulatedHand
import yad.app.ml.Engine
import yad.app.ml.TfliteFeatureExtractor
import yad.core.ChannelLevels
import yad.core.ContactCheck
import yad.core.CommandGate
import yad.core.DecisionPolicy
import yad.core.EmgWindow
import yad.core.Calibration
import yad.core.FilterChain
import yad.core.MlpTrainer
import yad.core.TrainingSet
import yad.core.GuidedCheck
import yad.core.Gesture
import yad.core.GroupAverageDecisionPolicy
import yad.core.AgreeDecisionPolicy
import yad.core.GroupScorer
import yad.core.HandCommand
import yad.core.HandModel
import yad.core.GestureSet
import yad.core.ProportionalWrist
import yad.core.Haifa3dProtocol
import yad.core.HandPreset
import yad.core.HandPresets
import yad.core.PresetAction
import yad.core.MlpHead
import yad.core.ReplayRecording
import yad.core.ScalarFeatures
import yad.core.Windower
import java.nio.MappedByteBuffer
import java.time.LocalTime
import java.time.format.DateTimeFormatter
import java.util.concurrent.Executors

enum class Source { REPLAY, ARMBAND }

/** Light / dark look of the app; SYSTEM follows the phone. */
enum class ThemeMode { SYSTEM, LIGHT, DARK }

/** GROUPS: the Pi's rule (average N windows, one decision per group). FAST: decide after every window (AgreeDecisionPolicy). */
enum class DecisionMode { GROUPS, FAST }

data class RecordingInfo(val fileName: String, val seconds: Int)

data class LogEntry(val time: String, val source: String, val what: String, val outcome: String)

data class UiState(
    val models: List<String> = emptyList(),
    val model: String? = null,
    val status: String = "Loading…",
    val source: Source = Source.REPLAY,
    val running: Boolean = false,
    val realTime: Boolean = true,
    val stopped: Boolean = false,
    val threshold: Double = PI_THRESHOLD,
    val groupSize: Int = PI_GROUP_SIZE,
    val decisionMode: DecisionMode = DecisionMode.GROUPS,
    val fastWindows: Int = 3,
    val fastHopMs: Int = WINDOW_MS,
    val switchGuard: Boolean = true,
    val sendOnlyOnChange: Boolean = false,
    val decided: Gesture? = null,
    val confidence: Double = 0.0,
    val windowGesture: Gesture? = null,
    val trueGesture: Gesture? = null,
    val windows: Int = 0,
    val windowCorrect: Int = 0,
    val scoring: GroupScorer.Totals = GroupScorer.Totals(),
    val steadyAccuracy: Double = 0.0,
    val cnnMs: Double = 0.0,
    val headMs: Double = 0.0,
    // armband
    val armband: ArmbandReceiver.Status = ArmbandReceiver.Status(),
    val acceptBroadcast: Boolean = false,
    val lagMs: Int = 0,
    val liveLevels: DoubleArray? = null,
    /** Per-channel RMS over the last few windows (µV), for the live bars. */
    val quickLevels: DoubleArray? = null,
    /** Channels (from 0) with lasting bad electrode contact right now (ContactCheck.Live). */
    val badContact: Set<Int> = emptySet(),
    val restReference: DoubleArray? = null,
    // hand
    val handModel: HandModel = HandModel.HAIFA3D_V1,
    val handSpeed: Int = HandModel.CONTROLLER_V2.defaultSpeed,
    val fingerPositions: List<Int> = List(HandModel.CONTROLLER_V2.fingers.size) { 0 },
    val presets: List<HandPreset> = HandPresets.DEFAULTS,
    val presetMessage: String? = null,
    // old hand (Haifa3D v1) extras
    val v1Battery: Int? = null,
    val v1Presets: List<String?> = List(Haifa3dProtocol.PRESETS) { null },
    val v1Config: Map<Int, Int?> = emptyMap(),
    val v1Movements: List<Haifa3dProtocol.Movement> = emptyList(),
    val v1Message: String? = null,
    val realHand: Boolean = false,
    val handState: String = "simulated",
    val simulatedPosition: HandCommand? = null,
    val log: List<LogEntry> = emptyList(),
    // checks
    val benchmark: List<String> = emptyList(),
    val benchmarkRunning: Boolean = false,
    val selfTest: String? = null,
    val selfTestPassed: Boolean? = null,
    val captureMessage: String? = null,
    // guided check
    val checkPrompt: String? = null,
    val checkStep: String? = null,
    val checkResults: List<String> = emptyList(),
    val checkStatus: String? = null,
    val trainingStatus: String? = null,
    /** After training: how many windows were left out for bad electrode contact ("" = none). */
    val contactNote: String = "",
    val recordings: List<RecordingInfo> = emptyList(),
    val newModelLabel: String = "",
    val recordGestures: GestureSet = GestureSet.BASIC,
    /** A recording is done and waits for a name before it's trained. */
    val askName: Boolean = false,
    /** About the model in use: gestures and what it was built from, for Home. */
    val modelInfo: String? = null,
    val person: String? = null,
    val people: List<String> = emptyList(),
    /** false = the easy user view; true = the engineering screens. */
    val engineering: Boolean = false,
    /** Model per person (display name), for the person picker. */
    val peopleModels: Map<String, String?> = emptyMap(),
    // the running guided check / recording, for the full-screen prompt
    val checkGesture: Gesture? = null,
    val checkSecondsLeft: Int = 0,
    val checkTitle: String = "",
    val checkProgress: Float = 0f,
    val checkIsRecording: Boolean = false,
    val checkScore: Int? = null,
    val checkReactionMs: Int? = null,
    val proportionalWrist: Boolean = false,
    val wristSensitivity: Double = 1.0,
    val wristEffortPct: Int? = null,
    /** Simulated wrist, in ms of turning: negative = left. Shows what the old hand's wrist would do. */
    val simWristMs: Int = 0,
    // user view
    val themeMode: ThemeMode = ThemeMode.SYSTEM,
    /** Beep and vibrate at each new gesture while recording or checking. */
    val cues: Boolean = true,
    /** The how-to guide was shown once (it opens by itself on the first launch). */
    val guideSeen: Boolean = true,
    /** The person was picked by the user (now or on an earlier launch), not just the default at start-up. */
    val personChosen: Boolean = false,
    /** The last check, per gesture. */
    val checkScores: List<GuidedCheck.GestureScore> = emptyList(),
    /** The gesture after the current phase of a running check / recording, if any. */
    val checkNext: Gesture? = null,
    /** The phone is learning a model (keeps the screen-off service running). */
    val training: Boolean = false,
    /** Length of the current phase, for the countdown ring. */
    val checkPhaseSeconds: Int = 1,
) {
    val decisionEveryMs: Int get() = if (decisionMode == DecisionMode.FAST) fastHopMs else groupSize * WINDOW_MS

    /** Live signal level vs the user's recorded rest level: the units check for hardware session A. */
    val levelVerdict: String?
        get() {
            val live = liveLevels ?: return null
            val ref = restReference ?: return null
            val ratios = live.indices.map { live[it] / ref[it] }.sorted()
            val median = (ratios[3] + ratios[4]) / 2
            return when {
                median in 0.33..3.0 -> "✓ same scale as the recording (×%.2f)".format(median)
                median in 0.1..10.0 -> "⚠ ×%.2f the recorded rest level: check contact/placement, and rest the arm".format(median)
                else -> "✗ ×%.2g the recorded level: probably a units problem — tell me".format(median)
            }
        }
}

const val WINDOW_MS = 200            // 100 samples at 500 Hz
const val SAMPLE_RATE = 500
const val PI_THRESHOLD = 0.7

fun displayName(name: String): String = yad.core.ModelNames.display(name)

const val PI_GROUP_SIZE = 6
private const val LOG_SIZE = 40
private const val PREF_HAND = "hand_model"
const val SIM_WRIST_MS = 3000
private const val PREF_PRESETS = "hand_presets"
private const val PREF_PERSON = "person"
private const val PREF_THEME = "theme"
private const val PREF_CUES = "cues"
private const val PREF_GUIDE = "guide_seen"
private const val TIMING_WINDOW = 50

/**
 * Runs the pipeline from either a bundled recording (REPLAY) or the live armband (ARMBAND) into
 * the simulated or real hand. All model work runs on one background thread; hand commands go
 * through their own queue so a slow BLE write never stalls the signal path.
 */
class InferenceViewModel(app: Application) : AndroidViewModel(app) {
    private val catalog = ModelCatalog(app)
    private val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private val simulatedHand = SimulatedHand()
    /** One driver per hand model; the user picks which one is used (remembered across launches). */
    private val drivers: Map<HandModel, HandDriver> = mapOf(
        HandModel.HAIFA3D_V1 to Haifa3dBleHand(app),
        HandModel.CONTROLLER_V2 to HandControllerV2Hand(app),
    )
    private val prefs = app.getSharedPreferences("yad", android.content.Context.MODE_PRIVATE)
    private val realHand: HandDriver get() = drivers.getValue(_state.value.handModel)
    private val oldHand get() = drivers.getValue(HandModel.HAIFA3D_V1) as Haifa3dBleHand
    private val receiver = ArmbandReceiver(app)
    private val gate = CommandGate()

    private val _state = MutableStateFlow(UiState())
    val state: StateFlow<UiState> = _state

    /** Classifier commands, newest kept if the hand falls behind. */
    private val handQueue = Channel<HandCommand>(capacity = 4, onBufferOverflow = BufferOverflow.DROP_OLDEST)

    /** Proportional wrist steps (old hand), newest kept: (left, 50 ms units, effort in % of typical). */
    private val wristQueue = Channel<Triple<Boolean, Int, Int>>(capacity = 2, onBufferOverflow = BufferOverflow.DROP_OLDEST)

    /** Worker thread: effort tracking for the proportional wrist; rebuilt when the model changes. */
    private var wrist: ProportionalWrist? = null
    private val recentEffort = ArrayDeque<Double>()

    // Owned by the worker thread.
    private var modelBuffer: MappedByteBuffer? = null
    private var extractor: TfliteFeatureExtractor? = null
    private var golden: GoldenCheck? = null
    private var head: MlpHead? = null
    private var replay: ReplayRecording? = null
    private var policy: DecisionPolicy = GroupAverageDecisionPolicy(PI_GROUP_SIZE, PI_THRESHOLD)
    private var policyKey: List<Any> = emptyList()
    private var scorer = GroupScorer(PI_GROUP_SIZE)

    /** Worker thread: the class id decided by the last window, if any (for the guided check's reaction time). */
    private var lastDecision: Int? = null
    private val filters = FilterChain.pi()
    private var windower = Windower()
    private val levels = ChannelLevels()
    private val quickLevels = ChannelLevels(windows = 3)
    private val contact = ContactCheck.Live()
    private var cursor = 0
    private val cnnTimes = ArrayDeque<Double>()
    private val headTimes = ArrayDeque<Double>()
    private var loop: Job? = null

    init {
        viewModelScope.launch(worker) {
            try {
                modelBuffer = TfliteFeatureExtractor.mapAsset(app)
                extractor = TfliteFeatureExtractor(modelBuffer!!)
                val names = catalog.names
                _state.update { it.copy(models = names, people = catalog.people, peopleModels = peopleModels()) }
                if ("tomer" in names) {
                    golden = GoldenCheck(app)
                    val check = golden!!.run(extractor!!, catalog.head("tomer"))
                    _state.update { it.copy(selfTest = "On-device check ${if (check.passed) "PASSED" else "FAILED"}: ${check.summary}", selfTestPassed = check.passed) }
                }
                // The person from the last launch, else the default model (the user view then asks who it is).
                val saved = prefs.getString(PREF_PERSON, null)?.takeIf { it in catalog.people }
                val first = catalog.latestFor("tomer") ?: if ("tomer" in names) "tomer" else names.firstOrNull()
                when {
                    saved != null -> openPerson(saved)
                    first == null -> _state.update { it.copy(status = "No models bundled", personChosen = false) }
                    else -> loadModel(first).also { _state.update { it.copy(personChosen = false) } }
                }
            } catch (e: Exception) {
                _state.update { it.copy(status = "Failed to load: ${e.message}", personChosen = false) }
            }
        }
        keepRunningWithScreenOff(app)
        viewModelScope.launch { simulatedHand.position.collect { p -> _state.update { it.copy(simulatedPosition = p) } } }
        viewModelScope.launch { receiver.status.collect { st -> _state.update { it.copy(armband = st) } } }
        _state.update {
            it.copy(
                themeMode = prefs.getString(PREF_THEME, null)?.let { n -> ThemeMode.entries.firstOrNull { m -> m.name == n } } ?: ThemeMode.SYSTEM,
                cues = prefs.getBoolean(PREF_CUES, true),
                guideSeen = prefs.getBoolean(PREF_GUIDE, false),
                // Remembered person: the user view waits for them to load instead of asking again.
                personChosen = prefs.getString(PREF_PERSON, null) != null,
            )
        }
        val savedModel = prefs.getString(PREF_HAND, null)?.let { n -> HandModel.entries.firstOrNull { it.name == n } }
        if (savedModel != null) _state.update { it.copy(handModel = savedModel) }
        viewModelScope.launch { oldHand.battery.collect { b -> _state.update { it.copy(v1Battery = b) } } }
        prefs.getString(PREF_PRESETS, null)?.let { text ->
            runCatching { HandPresets.fromJson(text) }.onSuccess { p -> _state.update { it.copy(presets = p) } }
        }
        for ((model, driver) in drivers) viewModelScope.launch {
            driver.state.collect { st ->
                val text = when (st) {
                    HandState.Disconnected -> "disconnected"
                    is HandState.Connecting -> st.step + "…"
                    HandState.Ready -> "connected"
                    is HandState.Failed -> "failed: ${st.reason}"
                }
                _state.update { if (it.realHand && it.handModel == model) it.copy(handState = text) else it }
                // The hand starts at its own default speed: send ours once it's connected.
                if (st == HandState.Ready && model.speedRange != null && _state.value.handModel == model) {
                    viewModelScope.launch(Dispatchers.Default) { sendSpeed(_state.value.handSpeed) }
                }
            }
        }
        viewModelScope.launch(Dispatchers.Default) {
            for (cmd in handQueue) {
                // Re-check at send time: STOP may have been pressed after the decision was queued.
                if (gate.stopped) log("classifier", cmd, "blocked by STOP") else deliver(cmd, "classifier")
            }
        }
        viewModelScope.launch(Dispatchers.Default) {
            for ((left, units, pct) in wristQueue) {
                val what = "wrist ${if (left) "left" else "right"} ${units * Haifa3dProtocol.MS_PER_TIME_UNIT} ms (effort $pct%)"
                if (gate.stopped) { log("classifier", what, "blocked by STOP"); continue }
                if (!_state.value.realHand) simulateWrist(if (left) -units * Haifa3dProtocol.MS_PER_TIME_UNIT else units * Haifa3dProtocol.MS_PER_TIME_UNIT)
                onOldHand("classifier", what) { it.execute(ProportionalWrist.step(left, units)) }
            }
        }
    }

    /**
     * The foreground service (RunService) runs while the armband is live or the phone is learning,
     * so both go on with the screen off. It stops a few seconds after neither is true, so the short
     * pause between a recording and its training doesn't flap it.
     */
    private fun keepRunningWithScreenOff(app: Application) {
        RunService.Session.toggleStop = { toggleStop() }
        var stopLater: Job? = null
        var running = false
        viewModelScope.launch {
            _state.map { s ->
                val want = (s.running && s.source == Source.ARMBAND) || s.training || s.askName
                val text = when {
                    s.training -> "Learning your gestures…"
                    s.stopped -> "Gestures don't move the hand. Tap RESUME to go on."
                    s.checkPrompt != null -> if (s.checkIsRecording) "Recording" else "Check"
                    else -> listOfNotNull(s.person?.replaceFirstChar { it.uppercase() }, s.decided?.label ?: "waiting for a gesture").joinToString(" · ")
                }
                Triple(want, text, s.stopped)
            }.distinctUntilChanged().collect { (want, text, stopped) ->
                if (want) {
                    stopLater?.cancel(); stopLater = null
                    if (!running) running = RunService.start(app)
                    RunService.update(app, text, stopped)
                } else if (running && stopLater == null) {
                    stopLater = launch {
                        delay(3_000)
                        RunService.stop(app)
                        running = false
                        stopLater = null
                    }
                }
            }
        }
    }

    // ---- model & source ------------------------------------------------------------------

    fun selectModel(name: String) {
        stopRun()
        viewModelScope.launch(worker) { loadModel(name) }
    }

    private fun loadModel(name: String) {
        val h = catalog.head(name)
        val r = catalog.replay(name)
        head = h
        replay = r
        wrist = null                      // the effort reference belongs to the user and features of this model
        resetSignalPath()
        val person = catalog.userOf(name)
        refreshRecordings(person)
        val lin = runCatching { catalog.lineage(name) }.getOrNull()
        val info = "${h.classes.size} gestures · built from " + when {
            lin == null -> "unknown recordings"
            lin.pcData && lin.recordings.isEmpty() -> "the original PC recording"
            else -> "${lin.recordings.size} recording${if (lin.recordings.size == 1) "" else "s"}" + if (lin.pcData) " + the PC recording" else ""
        }
        _state.update {
            it.copy(
                model = name, person = person, people = catalog.people, peopleModels = peopleModels(), modelInfo = info,
                restReference = r?.let { rec -> ChannelLevels.restReference(rec) },
                status = "$name: features RMS over ${h.rmsOver.jsonName}" + (r?.let { rec -> "; replay ${rec.size} windows (${rec.size * WINDOW_MS / 1000} s)" } ?: "; no recording to replay"),
            )
        }
    }

    /** Switches to [person]: their newest model, or none yet (a new person records first). */
    fun selectPerson(person: String) {
        stopRun()
        prefs.edit().putString(PREF_PERSON, person).apply()
        _state.update { it.copy(personChosen = true) }
        viewModelScope.launch(worker) { openPerson(person) }
    }

    /** Worker thread. */
    private fun openPerson(person: String) {
        val model = catalog.modelFor(person)
        if (model != null) loadModel(model) else {
            head = null; replay = null; wrist = null
            resetSignalPath()
            refreshRecordings(person)
            _state.update { it.copy(model = null, modelInfo = null, person = person, people = catalog.people, peopleModels = peopleModels(), restReference = null, status = "$person: no model yet") }
        }
    }

    fun setThemeMode(m: ThemeMode) {
        prefs.edit().putString(PREF_THEME, m.name).apply()
        _state.update { it.copy(themeMode = m) }
    }

    fun setCues(on: Boolean) {
        prefs.edit().putBoolean(PREF_CUES, on).apply()
        _state.update { it.copy(cues = on) }
    }

    fun setGuideSeen() {
        prefs.edit().putBoolean(PREF_GUIDE, true).apply()
        _state.update { it.copy(guideSeen = true) }
    }

    private fun peopleModels(): Map<String, String?> = catalog.people.associateWith { p -> catalog.modelFor(p)?.let { displayName(it) } }

    /** Adds a person; returns an error message, or null when added (and selected). */
    fun addPerson(name: String): String? {
        val added = catalog.addPerson(name) ?: return "Use letters or digits, and a name that isn't taken."
        selectPerson(added)
        return null
    }

    fun selectSource(source: Source) {
        stopRun()
        _state.update { it.copy(source = source) }
        viewModelScope.launch(worker) { resetSignalPath() }
    }

    fun requestEegMode() = receiver.requestEegMode()

    fun diagnosticsText(): String = receiver.diagnosticsText()

    /** Saves the next 5 s of raw armband packets to Downloads, for offline analysis of the packet format. */
    fun captureRawPackets() {
        receiver.captureRaw(5) { bytes, count ->
            val msg = saveToDownloads("yad_raw_packets_${timestamp()}.bin", bytes)
            _state.update { it.copy(captureMessage = "$count packets: $msg") }
        }
        _state.update { it.copy(captureMessage = "recording 5 s of raw packets…") }
    }

    private fun timestamp(): String =
        java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"))

    /** Writes a file to the phone's Downloads folder (no storage permission needed on Android 10+). */
    private fun saveToDownloads(name: String, bytes: ByteArray): String = try {
        val app = getApplication<Application>()
        val values = android.content.ContentValues().apply {
            put(android.provider.MediaStore.Downloads.DISPLAY_NAME, name)
            put(android.provider.MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
            put(android.provider.MediaStore.Downloads.RELATIVE_PATH, android.os.Environment.DIRECTORY_DOWNLOADS)
        }
        val uri = app.contentResolver.insert(android.provider.MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: error("couldn't create the file")
        app.contentResolver.openOutputStream(uri)!!.use { it.write(bytes) }
        "saved to Downloads/$name (${bytes.size / 1024} KB)"
    } catch (e: Exception) {
        "couldn't save $name: ${e.message}"
    }

    fun setAcceptBroadcast(on: Boolean) {
        val wasRunning = _state.value.running && _state.value.source == Source.ARMBAND
        _state.update { it.copy(acceptBroadcast = on) }
        if (wasRunning) { stopRun(); start() }
    }

    /** Worker thread only. */
    private fun resetSignalPath() {
        cursor = 0
        filters.reset()
        // Fast mode can cut live windows more often than one per 200 ms (they then overlap).
        val s0 = _state.value
        val hop = if (s0.decisionMode == DecisionMode.FAST && s0.source == Source.ARMBAND) s0.fastHopMs * SAMPLE_RATE / 1000 else 100
        windower = Windower(hop = hop)
        levels.clear()
        quickLevels.clear()
        contact.clear()
        rebuildPolicy(_state.value)
        cnnTimes.clear(); headTimes.clear()
        _state.update {
            it.copy(
                decided = null, confidence = 0.0, windowGesture = null, trueGesture = null,
                windows = 0, windowCorrect = 0, scoring = GroupScorer.Totals(), steadyAccuracy = 0.0,
                liveLevels = null, quickLevels = null, badContact = emptySet(), lagMs = 0,
            )
        }
    }

    // ---- running -------------------------------------------------------------------------

    fun start() {
        if (loop?.isActive == true) return
        _state.update { it.copy(running = true) }
        loop = when (_state.value.source) {
            Source.REPLAY -> viewModelScope.launch(worker) { replayLoop() }
            Source.ARMBAND -> {
                receiver.start(viewModelScope, _state.value.acceptBroadcast)
                viewModelScope.launch(worker) { liveLoop() }
            }
        }
    }

    fun stopRun() {
        loop?.cancel()
        receiver.stop()
        _state.update { it.copy(running = false) }
    }

    private suspend fun replayLoop() {
        while (kotlinx.coroutines.currentCoroutineContext().isActive) {
            val r = replay ?: return
            val begin = System.nanoTime()
            val i = cursor
            cursor = (cursor + 1) % r.size
            handleWindow(r.windows[i], Gesture.fromId(r.labels[i]))
            if (_state.value.realTime) delay((WINDOW_MS - (System.nanoTime() - begin) / 1_000_000).coerceAtLeast(0)) else yield()
        }
    }

    private suspend fun liveLoop() {
        resetSignalPath()
        // Drain anything left from an earlier run.
        while (receiver.samples.tryReceive().isSuccess) receiver.backlog.decrementAndGet()
        receiver.backlog.set(0)
        while (kotlinx.coroutines.currentCoroutineContext().isActive) {
            val sample = withTimeoutOrNull(500) { receiver.samples.receive() } ?: continue
            val backlog = receiver.backlog.decrementAndGet()
            val c = check
            val phase = c?.let { phaseAt(it, it.sampleCount) }
            if (c != null && phase != null) c.addSample(sample.copyOf(), phase)   // raw, before filtering
            val window = windower.push(filters.process(sample)) ?: continue
            levels.add(window)
            quickLevels.add(window)
            val bad = contact.add(window)
            val probs = handleWindow(window, null)
            if (c != null && phase != null && probs != null) {
                val h = head!!
                c.addWindow(phase, h.classes[probs.indices.maxBy { probs[it] }], probs, window.length)
                lastDecision?.let { c.addDecision(phase, it) }
            }
            _state.update { it.copy(lagMs = backlog * 1000 / SAMPLE_RATE, liveLevels = levels.mean(), quickLevels = quickLevels.mean(), badContact = bad) }
            if (c != null) updateCheck(c)
        }
    }

    /** Worker thread: the user's typical LEFT/RIGHT magnitude from their cached recording features. */
    private fun effortReference(): Double? {
        val h = head ?: return null
        val user = _state.value.person ?: return null
        val sets = catalog.recordings(user).mapNotNull { f ->
            val cache = java.io.File(f.path.removeSuffix(".bin") + ".feat")
            if (!cache.exists()) return@mapNotNull null
            runCatching { TrainingSet.parse(cache.readBytes()) }.getOrNull()?.takeIf { it.second == h.rmsOver }?.first
        }
        return ProportionalWrist.reference(sets)
    }

    fun setProportionalWrist(on: Boolean) = _state.update { it.copy(proportionalWrist = on) }

    /** The simulated wrist stops at ±3 s of turning, like a wrist at the end of its travel. */
    private fun simulateWrist(deltaMs: Int) = _state.update { it.copy(simWristMs = (it.simWristMs + deltaMs).coerceIn(-SIM_WRIST_MS, SIM_WRIST_MS)) }
    fun resetSimulatedWrist() = _state.update { it.copy(simWristMs = 0) }
    fun setWristSensitivity(v: Double) = _state.update { it.copy(wristSensitivity = v) }

    private fun policyKeyOf(s: UiState): List<Any> =
        listOf(s.decisionMode, s.groupSize, s.threshold, s.fastWindows, s.switchGuard, head?.classes?.toList() ?: emptyList<Int>())

    /** Worker thread. */
    private fun rebuildPolicy(s: UiState) {
        policy = when (s.decisionMode) {
            DecisionMode.GROUPS -> GroupAverageDecisionPolicy(s.groupSize, s.threshold)
            DecisionMode.FAST -> AgreeDecisionPolicy(
                s.fastWindows, s.threshold, s.switchGuard,
                restIndex = head?.classes?.indexOf(Gesture.REST.id)?.takeIf { it >= 0 },
            )
        }
        policyKey = policyKeyOf(s)
        scorer = GroupScorer(if (s.decisionMode == DecisionMode.FAST) 1 else s.groupSize)
        lastDecision = null
    }

    /** Worker thread: one filtered window through CNN, head, policy; then score and maybe command the hand. */
    private fun handleWindow(window: EmgWindow, label: Gesture?): DoubleArray? {
        val h = head ?: return null
        val fx = extractor ?: return null
        val s = _state.value
        if (policyKeyOf(s) != policyKey) rebuildPolicy(s)
        // Fast mode decides every window: repeating the same command each time would flood the hand.
        gate.sendOnlyOnChange = s.sendOnlyOnChange || s.decisionMode == DecisionMode.FAST

        val t0 = System.nanoTime()
        val cnn = fx.extract(window)
        val t1 = System.nanoTime()
        val input = ScalarFeatures.headInput(cnn, window, h.rmsOver)
        val probs = h.predictProba(input)
        recentEffort.addLast(input.last().toDouble())          // "mag": how strongly the muscles fire
        if (recentEffort.size > 3) recentEffort.removeFirst()
        val t2 = System.nanoTime()
        cnnTimes.addTiming((t1 - t0) / 1e6)
        headTimes.addTiming((t2 - t1) / 1e6)

        val windowGesture = Gesture.fromId(h.classes[probs.indices.maxBy { probs[it] }])
        val decision = policy.offer(probs)
        val decidedGesture = decision?.let { Gesture.fromId(h.classes[it.classIndex]) }
        lastDecision = decision?.let { h.classes[it.classIndex] }
        if (label != null) scorer.add(label.id, decidedGesture?.id)
        val proportional = s.proportionalWrist && s.handModel == HandModel.HAIFA3D_V1 &&
            (decidedGesture == Gesture.LEFT || decidedGesture == Gesture.RIGHT)
        if (proportional) {
            // Every decision is a step (not only changes): the wrist keeps turning while the gesture holds.
            val w = wrist ?: ProportionalWrist(effortReference()).also { wrist = it }
            val ratio = w.ratio(recentEffort.average())
            val units = w.timeUnits(ratio, s.decisionEveryMs, s.wristSensitivity)
            val pct = (ratio * 100).toInt()
            _state.update { it.copy(wristEffortPct = pct) }
            if (gate.stopped) log("classifier", "wrist", "blocked by STOP")
            else wristQueue.trySend(Triple(decidedGesture == Gesture.LEFT, units, pct))
        } else if (decidedGesture != null) {
            val cmd = gate.fromClassifier(decidedGesture)
            when {
                cmd != null -> handQueue.trySend(cmd)
                gate.stopped && decidedGesture.command != null -> log("classifier", decidedGesture.command!!, "blocked by STOP")
            }
        }
        _state.update {
            it.copy(
                decided = decidedGesture ?: it.decided,
                confidence = decision?.confidence ?: it.confidence,
                windowGesture = windowGesture, trueGesture = label,
                windows = it.windows + 1,
                windowCorrect = it.windowCorrect + if (label != null && windowGesture == label) 1 else 0,
                scoring = scorer.totals, steadyAccuracy = scorer.steadyAccuracy,
                cnnMs = cnnTimes.average(), headMs = headTimes.average(),
            )
        }
        return probs
    }

    // ---- guided check --------------------------------------------------------------------

    /** Worker thread only. */
    private var check: GuidedCheck? = null

    /** Phase index for the n-th sample of the check, or null once the check is over. Timed by samples, not the clock. */
    private fun phaseAt(c: GuidedCheck, n: Int): Int? {
        var start = 0
        for ((i, p) in c.phases.withIndex()) {
            val end = start + p.seconds * SAMPLE_RATE
            if (n < end) return i
            start = end
        }
        return null
    }

    /** Worker thread only: number of takes while the running GuidedCheck is a recording to train on, else 0. */
    private var recordingTakes = 0

    fun startCheck() = startGuided(takes = 0)

    /**
     * Records [takes] × 10 s of each gesture into the user's phone recordings, then trains the
     * user's model from zero on all of them (Calibration.RECORDING_*). 1 take = a quick calibration.
     */
    /** What the running recording is for. Worker thread only. */
    private var recordingParent: String? = null      // null = a new model; else the model being calibrated

    /** Engineering view: Record = a new model; Quick calibration = calibrate the model in use. */
    fun startRecording(takes: Int) = if (takes > 1) startNewModelRecording() else _state.value.model?.let { startCalibration(it) } ?: startNewModelRecording()

    /** A full recording that starts a new model, with the chosen gesture set. */
    fun startNewModelRecording() {
        viewModelScope.launch(worker) { recordingParent = null }
        startGuided(Calibration.RECORDING_TAKES)
    }

    /** A 1-round recording that calibrates [model]: same gestures, built on its recordings. */
    fun startCalibration(model: String) {
        viewModelScope.launch(worker) { recordingParent = model }
        startGuided(1)
    }

    private fun startGuided(takes: Int) {
        val s = _state.value
        if (s.source != Source.ARMBAND || !s.running) {
            _state.update { it.copy(checkStatus = "Start the armband first (Signal: Armband, then Start armband).") }
            return
        }
        viewModelScope.launch(worker) {
            val h = head
            if (h == null && takes == 0) {
                _state.update { it.copy(checkStatus = "Record first: there's no model to check yet.") }
                return@launch
            }
            recordingTakes = takes
            // A new model records the chosen gesture set; a calibration and a check, the gestures of their model.
            val parent = recordingParent
            val gestureModel = when {
                takes == 0 -> h
                parent != null -> catalog.head(parent)
                else -> null
            }
            val gestures = if (gestureModel == null) s.recordGestures.gestures
                else listOf(Gesture.REST) + gestureModel.classes.toList().mapNotNull { Gesture.fromId(it) }.filter { it != Gesture.REST }
            check = GuidedCheck(s.model ?: s.person ?: "?", (h?.rmsOver ?: yad.core.RmsOver.TIME).jsonName,
                // "classes" describes the per-window probabilities, which come from the loaded model (if any).
                h?.classes ?: gestures.map { it.id }.toIntArray(),
                phaseSeconds = if (takes > 0) Calibration.PHASE_SECONDS else GuidedCheck.PHASE_SECONDS,
                takes = maxOf(takes, 1), gestures = gestures)
            _state.update { it.copy(checkResults = emptyList(), checkScores = emptyList(), checkScore = null, checkReactionMs = null,
            checkStatus = null, trainingStatus = null, contactNote = "") }
        }
    }

    /** Worker thread: show the current phase; when the last phase ends, save the file and show results. */
    private fun updateCheck(c: GuidedCheck) {
        val n = c.sampleCount
        val phase = phaseAt(c, n)
        if (phase != null) {
            var start = 0
            for (i in 0 until phase) start += c.phases[i].seconds * SAMPLE_RATE
            val left = (start + c.phases[phase].seconds * SAMPLE_RATE - n + SAMPLE_RATE - 1) / SAMPLE_RATE
            val p = c.phases[phase]
            val title = if (p.label < 0) p.title else "Hold ${p.title}"
            val next = c.phases.drop(phase + 1).firstOrNull { it.label >= 0 }?.let { Gesture.fromId(it.label) }
            _state.update {
                it.copy(checkPrompt = "$title   ($left s)", checkStep = "${phase + 1}/${c.phases.size}", checkNext = next, checkPhaseSeconds = p.seconds,
                    checkGesture = Gesture.fromId(p.label), checkSecondsLeft = left, checkTitle = p.title,
                    checkProgress = (phase + 1f) / c.phases.size, checkIsRecording = recordingTakes > 0)
            }
            return
        }
        check = null
        if (recordingTakes > 0) {
            val user = _state.value.person ?: catalog.userOf(c.model)
            val bytes = c.toBytes()
            val fileName = "rec_${user}_${timestamp()}.bin"
            val file = catalog.saveRecording(user, fileName, bytes)
            val saved = saveToDownloads(fileName, bytes)
            _state.update { it.copy(checkPrompt = null, checkStep = null, checkStatus = saved,
                trainingStatus = "Recording done. The armband pauses while the phone learns, then reconnects by itself.") }
            refreshRecordings(user)
            // Training needs this thread (the CNN): pause the armband, and reconnect when training is over.
            stopRun()
            reconnectAfterTraining = true
            val parent = recordingParent
            val lineage = if (parent == null) yad.core.ModelLineage(user, listOf(file.name))
                else catalog.lineage(parent).extendedWith(file.name, parent)
            requestTraining(PendingTraining(lineage, newRecording = file))
            return
        }
        val results = c.results()
        val saved = saveToDownloads("yad_check_${c.model}_${timestamp()}.bin", c.toBytes())
        _state.update {
            it.copy(checkPrompt = null, checkStep = null, checkResults = results, checkStatus = saved,
                checkScore = c.overallPercent(), checkReactionMs = c.medianReactionMs(), checkScores = c.scores())
        }
    }

    fun setNewModelLabel(label: String) = _state.update { it.copy(newModelLabel = label) }
    fun setRecordGestures(set: GestureSet) = _state.update { it.copy(recordGestures = set) }
    fun setEngineering(on: Boolean) = _state.update { it.copy(engineering = on) }

    /** Ends a running guided check or recording without saving it. */
    fun cancelGuided() {
        viewModelScope.launch(worker) {
            check = null
            _state.update { it.copy(checkPrompt = null, checkStep = null, checkStatus = "Cancelled.") }
        }
    }

    /** A model waiting to be trained: its lineage, and the recording just made (if any). */
    private data class PendingTraining(val lineage: yad.core.ModelLineage, val newRecording: java.io.File? = null)

    private var pending: PendingTraining? = null

    /** A recording paused the armband for training: start it again afterwards (trained or not). */
    @Volatile
    private var reconnectAfterTraining = false

    private fun reconnectIfPaused() {
        if (!reconnectAfterTraining) return
        reconnectAfterTraining = false
        if (_state.value.source == Source.ARMBAND) start()
    }

    /** Trains now if the new model has a name; otherwise asks for one first. */
    private fun requestTraining(p: PendingTraining) {
        pending = p
        if (_state.value.newModelLabel.isBlank()) _state.update { it.copy(askName = true, trainingStatus = "Name the new model to train it.") }
        else viewModelScope.launch(worker) { trainPending() }
    }

    /** The answer to "what shall I call the new model?". */
    fun nameAndTrain(label: String) {
        if (label.isBlank()) return
        _state.update { it.copy(newModelLabel = label, askName = false) }
        viewModelScope.launch(worker) { trainPending() }
    }

    /** Not training now: the recording stays in the person's folder (engineering view → Retrain/Import to use it). */
    fun skipTraining() {
        pending = null
        _state.update { it.copy(askName = false, trainingStatus = "Not trained. The recording is kept.") }
        reconnectIfPaused()
    }

    /** Retrains the model in use from its own lineage, as a new model (no armband needed). */
    fun retrain() {
        val model = _state.value.model ?: return
        stopRun()
        requestTraining(PendingTraining(catalog.lineage(model).copy(parent = model)))
    }

    private fun trainingStatus(msg: String) = _state.update { it.copy(trainingStatus = msg) }

    /** Worker thread. */
    private fun trainPending() {
        val p = pending ?: return
        pending = null
        trainLineage(p.lineage, p.newRecording)
        _state.update { it.copy(newModelLabel = "") }     // the next model gets its own name
        reconnectIfPaused()
    }

    /**
     * Worker thread: trains a model from zero on exactly [lineage] — one person's recordings (and
     * their PC recording for a bundled model's lineage) — saves it as "<person>-<label>@<time>" with
     * its lineage, and selects it. Nothing from other people or other lineages is used.
     */
    private fun trainLineage(lineage: yad.core.ModelLineage, newRecording: java.io.File?) {
        val fx = extractor ?: return
        val user = lineage.person
        _state.update { it.copy(training = true) }
        try {
            check(user == _state.value.person) { "this recording belongs to $user, not ${_state.value.person}" }
            val parent = lineage.parent
            // Features follow the lineage's parent; a new model follows the person's bundled model, else RMS over time.
            val rmsOver = parent?.let { catalog.head(it).rmsOver }
                ?: (if (catalog.hasBundledModel(user)) catalog.head(user).rmsOver else yad.core.RmsOver.TIME)
            val files = catalog.lineageFiles(lineage)
            val allSets = files.mapIndexed { k, f ->
                recordingFeatures(f, rmsOver, fx) { pct -> trainingStatus("Computing features, recording ${k + 1}/${files.size}: $pct%") }
            }
            // Windows with bad electrode contact are left out: the model would learn the artefact (E-fingers).
            val sets = files.zip(allSets) { f, set -> set.select(goodContact(f, set.size)) }
            val contactNote = contactSummary(allSets, sets)
            _state.update { it.copy(contactNote = contactNote.trim()) }
            val pc = if (lineage.pcData) catalog.pcTrainingData(user)?.takeIf { it.second == rmsOver }?.first else null
            check(sets.isNotEmpty() || pc != null) { "nothing to train on" }
            // An honest number: the parent model on the new recording, which it has never seen.
            val before = if (parent != null && newRecording != null)
                "${displayName(parent)} scored ${accuracyPercent(catalog.head(parent), sets.last())}% on this calibration. " else ""
            val phoneData = sets.reduceOrNull { a, b -> a + b }
            val data = when {
                pc == null -> phoneData!!
                phoneData == null -> pc
                else -> pc + phoneData.weighted(Calibration.newWeight(pc.size, phoneData.size))
            }
            val t0 = System.nanoTime()
            val result = MlpTrainer(maxIterations = Calibration.ITERATIONS).train(data) { iter, _ ->
                if (iter % 5 == 0) trainingStatus("Training on ${data.size} windows: ${iter * 100 / Calibration.ITERATIONS}%")
                true
            }
            val secs = (System.nanoTime() - t0) / 1_000_000_000
            val name = yad.core.ModelNames.phoneTrained(user, _state.value.newModelLabel, timestamp())
            val from = (if (pc != null) listOf("the PC recording") else emptyList()) + files.map { it.name }
            val note = "trained on the phone from zero on ${from.size} recordings of $user (${files.joinToString { it.name }})" +
                (if (pc != null) " + the PC recording" else "") + (parent?.let { ", calibrating $it" } ?: "") +
                ", ${data.size} windows, ${result.iterations} iterations"
            val names = Gesture.entries.associate { it.id to it.name.lowercase() }
            val json = result.toHeadJson(name, rmsOver, names, note)
            catalog.saveCalibrated(name, json)
            catalog.saveLineage(name, lineage)
            saveToDownloads("yad_model_$name.json", json.toByteArray(Charsets.UTF_8))
            _state.update { it.copy(models = catalog.names) }
            loadModel(name)    // also refreshes the person list
            trainingStatus("✓ Saved ${displayName(name)}: ${from.size} recordings, ${data.size} windows, trained in $secs s. " +
                contactNote + before + "Run a check to see how well it works.")
        } catch (e: Exception) {
            trainingStatus("Training failed: ${e.message}")
        } finally {
            _state.update { it.copy(training = false) }
        }
    }

    /**
     * Worker thread: which of a recording's training windows (same order as [recordingFeatures]) had
     * good electrode contact. Recomputed from the raw samples (filters only, no CNN), so recordings
     * and feature caches made before the contact check are covered too.
     */
    private fun goodContact(f: java.io.File, expected: Int): BooleanArray {
        val (raw, labels) = GuidedCheck.readSamples(f.readBytes())
        val windows = Calibration.windows(raw, labels, hop = Calibration.RECORDING_HOP)
        check(windows.size == expected) { "${f.name}: ${windows.size} windows but $expected cached features" }
        return BooleanArray(windows.size) { ContactCheck.isGood(windows[it].first) }
    }

    /**
     * "Left out 34 windows with bad contact (POINT 30%). " or ""; throws if a gesture has no good
     * window left, since the model would then not know it at all.
     */
    private fun contactSummary(all: List<TrainingSet>, kept: List<TrainingSet>): String {
        fun counts(sets: List<TrainingSet>) = sets.flatMap { it.labels.toList() }.groupingBy { it }.eachCount()
        val before = counts(all)
        val after = counts(kept)
        val empty = before.keys.filter { (after[it] ?: 0) == 0 }.mapNotNull { Gesture.fromId(it)?.name }
        check(empty.isEmpty()) { "no window of ${empty.joinToString()} had good electrode contact. Tighten the armband and record again." }
        val dropped = before.values.sum() - after.values.sum()
        if (dropped == 0) return ""
        val heavy = before.filter { (g, n) -> (n - (after[g] ?: 0)) * 10 >= n }     // lost ≥ 10%
            .map { (g, n) -> "${Gesture.fromId(g)?.name ?: g} ${(n - (after[g] ?: 0)) * 100 / n}%" }
        return "Left out $dropped windows with bad electrode contact" + (if (heavy.isEmpty()) "" else " (${heavy.joinToString()})") +
            (if (heavy.isEmpty()) ". " else ": tighten the armband next time. ")
    }

    /** Worker thread: a recording's training windows as head inputs, cached in a .feat file next to it. */
    private fun recordingFeatures(f: java.io.File, rmsOver: yad.core.RmsOver, fx: TfliteFeatureExtractor, progress: (Int) -> Unit): TrainingSet {
        val cache = java.io.File(f.path.removeSuffix(".bin") + ".feat")
        if (cache.exists()) {
            val (set, rms) = TrainingSet.parse(cache.readBytes())
            if (rms == rmsOver) return set
        }
        val (raw, labels) = GuidedCheck.readSamples(f.readBytes())
        val windows = Calibration.windows(raw, labels, hop = Calibration.RECORDING_HOP)
        require(windows.isNotEmpty()) { "${f.name} has no gesture windows" }
        val features = windows.mapIndexed { i, (w, _) ->
            if (i % 20 == 0) progress(i * 100 / windows.size)
            ScalarFeatures.headInput(fx.extract(w), w, rmsOver)
        }
        val set = TrainingSet(features, windows.map { it.second }.toIntArray())
        cache.writeBytes(set.toBytes(rmsOver))
        return set
    }

    private fun accuracyPercent(h: MlpHead, set: TrainingSet): Int {
        val correct = set.features.indices.count { i ->
            val p = h.predictProba(set.features[i])
            h.classes[p.indices.maxBy { p[it] }] == set.labels[i]
        }
        return correct * 100 / set.size
    }

    /** Copies recordings the user picked (e.g. yad_calib_* / rec_* from Downloads) into the current user's recordings, then retrains. */
    fun importRecordings(uris: List<android.net.Uri>) {
        if (uris.isEmpty()) return
        val user = _state.value.person ?: return
        stopRun()
        viewModelScope.launch(worker) {
            val resolver = getApplication<Application>().contentResolver
            val notes = mutableListOf<String>()
            val imported = mutableListOf<String>()
            var added = 0
            for (uri in uris) {
                val name = resolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)
                    ?.use { if (it.moveToFirst()) it.getString(0) else null } ?: "rec_${user}_${timestamp()}.bin"
                try {
                    val bytes = resolver.openInputStream(uri)!!.use { it.readBytes() }
                    GuidedCheck.readSamples(bytes)     // a Yad recording at 500 samples/s, or this throws
                    if (catalog.recordings(user).any { it.name == name }) notes += "$name: already imported"
                    else { imported += catalog.saveRecording(user, name, bytes).name; added++ }
                } catch (e: Exception) {
                    notes += "$name: ${e.message}"
                }
            }
            refreshRecordings(user)
            trainingStatus("Imported $added for $user. " + notes.joinToString("; "))
            if (imported.isNotEmpty()) requestTraining(PendingTraining(yad.core.ModelLineage(user, imported)))
        }
    }

    fun deleteRecording(fileName: String) {
        val user = _state.value.person ?: return
        viewModelScope.launch(worker) {
            catalog.recordings(user).firstOrNull { it.name == fileName }?.let { catalog.deleteRecording(it) }
            refreshRecordings(user)
            trainingStatus("Deleted $fileName. Tap Retrain to update the model without it.")
        }
    }

    private fun refreshRecordings(user: String) {
        val list = catalog.recordings(user).map { f -> RecordingInfo(f.name, (f.length() / 65 / SAMPLE_RATE).toInt()) }
        _state.update { it.copy(recordings = list) }
    }

    /** Deletes a phone-made version and goes back to the newest remaining one for that user. */
    fun deleteModel(name: String) {
        if (!catalog.isPhoneMade(name)) return
        stopRun()
        viewModelScope.launch(worker) {
            val user = catalog.userOf(name)
            catalog.delete(name)
            _state.update { it.copy(models = catalog.names) }
            catalog.modelFor(user)?.let { loadModel(it) } ?: openPerson(user)
        }
    }

    // ---- hand ----------------------------------------------------------------------------

    /**
     * STOP: classifier commands are blocked immediately; manual buttons keep working. A hand with
     * its own stop command (the new hand) is also told to stop moving.
     */
    fun toggleStop() {
        if (gate.stopped) gate.resume() else gate.stop()
        _state.update { it.copy(stopped = gate.stopped) }
        if (gate.stopped && _state.value.handModel.supports(HandCommand.STOP)) {
            viewModelScope.launch(Dispatchers.Default) { deliver(HandCommand.STOP, "STOP button") }
        }
    }

    /** Switches which hand the app drives. Disconnects the current real hand first. */
    fun selectHandModel(model: HandModel) {
        if (model == _state.value.handModel) return
        val wasReal = _state.value.realHand
        if (wasReal) realHand.disconnect()
        prefs.edit().putString(PREF_HAND, model.name).apply()
        _state.update { it.copy(handModel = model, handSpeed = model.defaultSpeed, realHand = false, handState = "simulated") }
    }

    /** One finger to a position (0 = open, 100 = closed), for hands that can move single fingers. */
    fun setFingerPosition(finger: Int, percent: Int) {
        _state.update { s -> s.copy(fingerPositions = s.fingerPositions.toMutableList().also { if (finger - 1 in it.indices) it[finger - 1] = percent }) }
        viewModelScope.launch(Dispatchers.Default) { moveFinger(finger, percent, "manual") }
    }

    private suspend fun moveFinger(finger: Int, percent: Int, source: String) {
        gate.handMovedOtherwise()
        val model = _state.value.handModel
        val what = "${model.fingers.getOrElse(finger - 1) { "finger $finger" }} → $percent%"
        if (finger !in 1..model.fingers.size) return log(source, what, "not supported by the ${model.title.lowercase()}")
        if (!_state.value.realHand) return log(source, what, "simulated")
        try {
            realHand.setFingerPosition(finger, percent)
            log(source, what, "sent to hand")
        } catch (e: Exception) {
            log(source, what, "NOT sent: ${e.message}")
        }
    }

    /** Runs a preset's actions in order. Like manual buttons, presets work even when STOP is on. */
    fun runPreset(preset: HandPreset) {
        viewModelScope.launch(Dispatchers.Default) {
            val fingers = _state.value.handModel.fingers.size
            for (a in preset.actions) when (a) {
                is PresetAction.Command -> deliver(a.command, "preset")
                is PresetAction.AllFingers -> for (f in 1..fingers) moveFinger(f, a.percent, "preset")
                is PresetAction.Finger -> moveFinger(a.finger, a.percent, "preset")
            }
        }
    }

    fun savePresets(presets: List<HandPreset>, message: String = "Presets saved") {
        prefs.edit().putString(PREF_PRESETS, HandPresets.toJson(presets)).apply()
        _state.update { it.copy(presets = presets, presetMessage = message) }
    }

    fun resetPresets() = savePresets(HandPresets.DEFAULTS, "Default presets restored")

    fun exportPresets() {
        val msg = saveToDownloads("yad_presets_${timestamp()}.json", HandPresets.toJson(_state.value.presets).toByteArray(Charsets.UTF_8))
        _state.update { it.copy(presetMessage = msg) }
    }

    fun importPresets(uri: android.net.Uri?) {
        uri ?: return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val text = getApplication<Application>().contentResolver.openInputStream(uri)!!.use { it.readBytes().toString(Charsets.UTF_8) }
                savePresets(HandPresets.fromJson(text), "Presets imported")
            } catch (e: Exception) {
                _state.update { it.copy(presetMessage = "Import failed: ${e.message}") }
            }
        }
    }

    // ---- old hand (Haifa3D v1): everything its own app offers ---------------------------

    private fun v1Message(msg: String) = _state.update { it.copy(v1Message = msg) }

    /** Runs [what] on the real old hand, or logs it as simulated; reports failures. */
    private suspend fun onOldHand(source: String, what: String, block: suspend (Haifa3dBleHand) -> Unit) {
        gate.handMovedOtherwise()     // presets, actions, wrist steps: the next classifier command is sent even if it repeats
        if (!_state.value.realHand) return log(source, what, "simulated")
        try {
            block(oldHand)
            log(source, what, "sent to hand")
        } catch (e: Exception) {
            log(source, what, "NOT sent: ${e.message}")
        }
    }

    /** Reads from the real old hand; needs it connected. */
    private fun readOldHand(block: suspend (Haifa3dBleHand) -> Unit) {
        if (!_state.value.realHand) return v1Message("Turn on Real hand first: these are read from the hand.")
        viewModelScope.launch(Dispatchers.Default) {
            try { block(oldHand) } catch (e: Exception) { v1Message("Couldn't read: ${e.message}") }
        }
    }

    // Live control, as the Haifa3D app does it: while a button is held, a 50 ms step every 40 ms.
    private val held = java.util.concurrent.ConcurrentHashMap<Haifa3dProtocol.Motor, Boolean>()
    private var liveJob: Job? = null

    fun v1Hold(motor: Haifa3dProtocol.Motor, closing: Boolean) {
        held[motor] = closing
        gate.handMovedOtherwise()
        if (liveJob?.isActive == true) return
        val what = "live ${motor.title} ${if (motor == Haifa3dProtocol.Motor.TURN) (if (closing) "left" else "right") else (if (closing) "close" else "open")}"
        liveJob = viewModelScope.launch(Dispatchers.Default) {
            if (!_state.value.realHand) { log("manual", what, "simulated"); return@launch }
            log("manual", what, "held")
            while (held.isNotEmpty()) {
                try { oldHand.execute(Haifa3dProtocol.liveStep(HashMap(held))) } catch (e: Exception) { log("manual", what, "NOT sent: ${e.message}"); break }
                delay(40)
            }
        }
    }

    fun v1Release(motor: Haifa3dProtocol.Motor) { held.remove(motor) }

    fun v1SetMovements(list: List<Haifa3dProtocol.Movement>) = _state.update { it.copy(v1Movements = list) }

    fun v1RunMovements() {
        val m = _state.value.v1Movements
        if (m.isEmpty()) return v1Message("Add a movement first.")
        viewModelScope.launch(Dispatchers.Default) { onOldHand("manual", "action (${m.size} movements)") { it.execute(Haifa3dProtocol.action(m)) } }
    }

    fun v1TriggerPreset(n: Int) {
        viewModelScope.launch(Dispatchers.Default) { onOldHand("manual", "preset #$n") { it.triggerPreset(n) } }
    }

    fun v1ReadPresets() = readOldHand { h ->
        val out = (0 until Haifa3dProtocol.PRESETS).map { n ->
            val bytes = h.readPreset(n)
            val moves = bytes?.let { Haifa3dProtocol.decodeAction(it) }
            when {
                bytes == null -> "(couldn't read)"
                moves == null -> "(empty)"
                else -> moves.joinToString(" → ") { it.describe() }
            }
        }
        _state.update { it.copy(v1Presets = out, v1Message = "Read ${out.size} presets from the hand.") }
    }

    /** Puts preset [n] from the hand into the action builder, to run or change it. */
    fun v1LoadPreset(n: Int) = readOldHand { h ->
        val moves = h.readPreset(n)?.let { Haifa3dProtocol.decodeAction(it) }
        if (moves == null) v1Message("Preset #$n is empty or unreadable.")
        else _state.update { it.copy(v1Movements = moves, v1Message = "Preset #$n loaded into the action builder.") }
    }

    /** Stores the action builder's movements as preset [n] on the hand. */
    fun v1SavePreset(n: Int) {
        val m = _state.value.v1Movements
        if (m.isEmpty()) return v1Message("Add a movement first.")
        readOldHand { h ->
            h.writePreset(n, Haifa3dProtocol.action(m))
            _state.update { s -> s.copy(v1Presets = s.v1Presets.toMutableList().also { it[n] = m.joinToString(" → ") { x -> x.describe() } },
                v1Message = "Saved as preset #$n on the hand.") }
        }
    }

    fun v1ReadConfig() = readOldHand { h ->
        val values = Haifa3dProtocol.CONFIG.associate { it.id to runCatching { h.readConfig(it.id) }.getOrNull() }
        _state.update { it.copy(v1Config = values, v1Message = "Configuration read from the hand.") }
    }

    fun v1WriteConfig(id: Int, value: Int) {
        if (value !in 0..255) return v1Message("Values are 0..255.")
        readOldHand { h ->
            h.writeConfig(id, value)
            val back = h.readConfig(id)
            _state.update { it.copy(v1Config = it.v1Config + (id to back), v1Message = "Set ${Haifa3dProtocol.CONFIG.first { c -> c.id == id }.short} = $back") }
        }
    }

    /** [which] 0 = presets, 1 = configuration, back to factory defaults. */
    fun v1Reset(which: Int) = readOldHand { h ->
        h.reset(which)
        v1Message(if (which == 0) "Presets reset to factory defaults." else "Configuration reset to factory defaults.")
    }

    fun v1ReadBattery() = readOldHand { h -> h.readBattery() }

    /** For hands with a speed: remembered, and sent to the real hand when connected. */
    fun setHandSpeed(value: Int) {
        _state.update { it.copy(handSpeed = value) }
        viewModelScope.launch(Dispatchers.Default) { sendSpeed(value) }
    }

    private suspend fun sendSpeed(value: Int) {
        val s = _state.value
        if (!s.realHand || s.handModel.speedRange == null) return
        try {
            realHand.setSpeed(value)
        } catch (e: Exception) {
            _state.update { it.copy(handState = "${it.handState} (speed not sent: ${e.message})") }
        }
    }

    fun manual(command: HandCommand) {
        viewModelScope.launch(Dispatchers.Default) { deliver(gate.manual(command), "manual") }
    }

    /** Call only after BLUETOOTH_CONNECT / BLUETOOTH_SCAN / BLUETOOTH_ADVERTISE are granted. */
    fun setRealHand(on: Boolean) {
        _state.update { it.copy(realHand = on, handState = if (on) "connecting…" else "simulated") }
        viewModelScope.launch(Dispatchers.Default) { if (on) realHand.connect() else realHand.disconnect() }
    }

    private suspend fun deliver(cmd: HandCommand, source: String) {
        if (source != "classifier") gate.handMovedOtherwise()
        val model = _state.value.handModel
        if (!model.supports(cmd)) {
            log(source, cmd, "not supported by the ${model.title.lowercase()}")
            return
        }
        if (!_state.value.realHand) {
            when (cmd) {   // the old hand's fixed wrist action turns for 1 s
                HandCommand.LEFT -> simulateWrist(-1000)
                HandCommand.RIGHT -> simulateWrist(1000)
                else -> {}
            }
            simulatedHand.send(cmd)
            log(source, cmd, "simulated")
            return
        }
        try {
            realHand.send(cmd)
            log(source, cmd, "sent to hand")
        } catch (e: Exception) {
            log(source, cmd, "NOT sent: ${e.message}")
        }
    }

    private fun log(source: String, cmd: HandCommand, outcome: String) = log(source, cmd.title, outcome)

    private fun log(source: String, what: String, outcome: String) =
        _state.update { it.copy(log = (listOf(LogEntry(now(), source, what, outcome)) + it.log).take(LOG_SIZE)) }

    // ---- settings ------------------------------------------------------------------------

    fun setThreshold(v: Double) = _state.update { it.copy(threshold = v) }
    fun setGroupSize(n: Int) = _state.update { it.copy(groupSize = n) }

    fun setDecisionMode(m: DecisionMode) = restartLiveAfter { it.copy(decisionMode = m) }
    fun setFastWindows(n: Int) = _state.update { it.copy(fastWindows = n) }
    fun setSwitchGuard(on: Boolean) = _state.update { it.copy(switchGuard = on) }
    fun setFastHop(ms: Int) = restartLiveAfter { it.copy(fastHopMs = ms) }

    /** Changes that alter how live windows are cut need a fresh start of the armband run. */
    private fun restartLiveAfter(change: (UiState) -> UiState) {
        val wasLive = _state.value.running && _state.value.source == Source.ARMBAND
        if (wasLive) stopRun()
        _state.update(change)
        if (wasLive) start() else viewModelScope.launch(worker) { resetSignalPath() }
    }
    fun setSendOnlyOnChange(on: Boolean) = _state.update { it.copy(sendOnlyOnChange = on) }
    fun setRealTime(on: Boolean) = _state.update { it.copy(realTime = on) }
    fun piPreset() = restartLiveAfter { it.copy(threshold = PI_THRESHOLD, groupSize = PI_GROUP_SIZE, sendOnlyOnChange = false, decisionMode = DecisionMode.GROUPS) }

    // ---- benchmark -----------------------------------------------------------------------

    /** Times the CNN on this phone for each engine, and checks each engine's accuracy on the golden windows. */
    fun benchmark() {
        stopRun()
        _state.update { it.copy(benchmark = emptyList(), benchmarkRunning = true) }
        viewModelScope.launch(worker) {
            val buf = modelBuffer
            val g = golden
            if (buf == null || g == null) {
                _state.update { it.copy(benchmark = listOf("needs the tomer model bundled"), benchmarkRunning = false) }
                return@launch
            }
            val tomer = catalog.head("tomer")
            for (engine in Engine.BENCHMARK) {
                val line = try {
                    TfliteFeatureExtractor(buf, engine).use { fx ->
                        repeat(5) { fx.extract(g.windows[it % g.windows.size]) }   // warm-up
                        val n = 40
                        val t0 = System.nanoTime()
                        repeat(n) { fx.extract(g.windows[it % g.windows.size]) }
                        val ms = (System.nanoTime() - t0) / 1e6 / n
                        val check = g.run(fx, tomer)
                        "%-30s %6.1f ms  %s err %.0e".format(engine.label, ms, if (check.passed) "✓" else "✗", check.featureError)
                    }
                } catch (t: Throwable) {
                    "%-30s not available (%s)".format(engine.label, t.message?.take(60) ?: t.javaClass.simpleName)
                }
                _state.update { it.copy(benchmark = it.benchmark + line) }
            }
            _state.update { it.copy(benchmark = it.benchmark + "budget: $WINDOW_MS ms per window", benchmarkRunning = false) }
        }
    }

    override fun onCleared() {
        RunService.Session.toggleStop = null
        RunService.stop(getApplication())
        loop?.cancel()
        receiver.stop()
        drivers.values.forEach { it.disconnect() }
        extractor?.close()
        worker.close()
    }

    private fun ArrayDeque<Double>.addTiming(ms: Double) {
        addLast(ms)
        if (size > TIMING_WINDOW) removeFirst()
    }

    private companion object {
        val FMT: DateTimeFormatter = DateTimeFormatter.ofPattern("HH:mm:ss.SSS")
        fun now(): String = LocalTime.now().format(FMT)
    }
}
