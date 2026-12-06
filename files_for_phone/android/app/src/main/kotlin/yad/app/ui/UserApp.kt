@file:OptIn(ExperimentalLayoutApi::class, ExperimentalMaterial3Api::class)

package yad.app.ui

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.VibrationEffect
import android.os.VibratorManager
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.animateColorAsState
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.KeyboardArrowRight
import androidx.compose.material.icons.rounded.Add
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Home
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.KeyboardArrowDown
import androidx.compose.material.icons.rounded.KeyboardArrowUp
import androidx.compose.material.icons.rounded.Settings
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.ListItem
import androidx.compose.material3.ListItemDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.app.NotificationManagerCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.core.view.WindowCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.launch
import yad.app.DecisionMode
import yad.app.InferenceViewModel
import yad.app.Source
import yad.app.ThemeMode
import yad.app.UiState
import yad.app.displayName
import yad.core.ContactCheck
import yad.core.Gesture
import yad.core.GestureSet
import yad.core.HandCommand
import yad.core.HandModel
import kotlin.math.roundToInt

/*
 * The user view: for anyone, not only the developers. One idea per screen, plain words, big touch
 * targets, and only the buttons needed right now. Everything else is in the engineering view
 * (Settings → Developers), which is unchanged.
 *
 * Flow: guide (first launch) → who is using it (remembered) → four tabs:
 *   Home     – get ready (armband, gestures, hand), then a live card with STOP;
 *   Train    – calibrate (daily), check, or record a new model; results with a score per gesture;
 *   Hand     – pick and connect a hand, try its moves; the full panel behind "More controls";
 *   Settings – look, response, recording cues, help, developers.
 */

/** The user view, or the engineering screens when switched on in Settings. */
@Composable
fun AppRoot(vm: InferenceViewModel) {
    val s by vm.state.collectAsStateWithLifecycle()
    YadTheme(s.themeMode) {
        SystemBarIcons()
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
            if (s.engineering) InferenceScreen(vm) else UserApp(s, vm)
        }
        if (s.askName) NameDialog(vm)
    }
}

/** Dark status-bar icons on the light theme, light ones on the dark theme (the app draws behind the bars). */
@Composable
private fun SystemBarIcons() {
    val view = LocalView.current
    val bg = MaterialTheme.colorScheme.background
    val light = 0.2126f * bg.red + 0.7152f * bg.green + 0.0722f * bg.blue > 0.5f
    if (!view.isInEditMode) SideEffect {
        val window = (view.context as? Activity)?.window ?: return@SideEffect
        WindowCompat.getInsetsController(window, view).apply {
            isAppearanceLightStatusBars = light
            isAppearanceLightNavigationBars = light
        }
    }
}

private enum class Tab(val title: String) { HOME("Home"), TRAIN("Train"), HAND("Hand"), SETTINGS("Settings") }

@Composable
private fun UserApp(s: UiState, vm: InferenceViewModel) {
    var tab by rememberSaveable { mutableStateOf(Tab.HOME) }
    var changingPerson by rememberSaveable { mutableStateOf(false) }
    var guide by rememberSaveable { mutableStateOf(false) }
    var sheet by remember { mutableStateOf<StartKind?>(null) }

    when {
        guide || !s.guideSeen -> {
            BackHandler(enabled = s.guideSeen) { guide = false }
            GuideScreen(onDone = { vm.setGuideSeen(); guide = false })
        }
        s.personChosen && s.person == null -> Loading()
        changingPerson || !s.personChosen || s.person == null -> {
            BackHandler(enabled = s.personChosen && s.person != null) { changingPerson = false }
            WelcomeScreen(s, vm, onPicked = { changingPerson = false; tab = Tab.HOME }, onGuide = { guide = true })
        }
        else -> {
            BackHandler(enabled = tab != Tab.HOME) { tab = Tab.HOME }
            Scaffold(
                containerColor = MaterialTheme.colorScheme.background,
                topBar = {
                    TopAppBar(
                        title = { Text(if (tab == Tab.HOME) "Hi, ${s.person!!.cap()}" else tab.title, fontWeight = FontWeight.Bold) },
                        actions = {
                            IconButton(onClick = { guide = true }) { Icon(Icons.Rounded.Info, "How to use Yad") }
                            if (tab == Tab.HOME) IconButton(onClick = { changingPerson = true }) { Avatar(s.person!!, 34) }
                        },
                        colors = TopAppBarDefaults.topAppBarColors(containerColor = MaterialTheme.colorScheme.background),
                    )
                },
                bottomBar = {
                    NavigationBar(containerColor = MaterialTheme.colorScheme.surfaceContainer) {
                        Tab.entries.forEach { t ->
                            val icon = when (t) { Tab.HOME -> Icons.Rounded.Home; Tab.TRAIN -> RecordIcon; Tab.HAND -> HandIcon; Tab.SETTINGS -> Icons.Rounded.Settings }
                            NavigationBarItem(selected = tab == t, onClick = { tab = t }, icon = { Icon(icon, null) }, label = { Text(t.title) })
                        }
                    }
                },
            ) { padding ->
                Column(
                    Modifier.padding(padding).fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(16.dp),
                ) {
                    when (tab) {
                        Tab.HOME -> HomeTab(s, vm, onStart = { tab = Tab.TRAIN; sheet = it }, onHand = { tab = Tab.HAND })
                        Tab.TRAIN -> TrainTab(s, vm, onStart = { sheet = it })
                        Tab.HAND -> HandTab(s, vm)
                        Tab.SETTINGS -> SettingsTab(s, vm, onPerson = { changingPerson = true }, onGuide = { guide = true })
                    }
                    Spacer(Modifier.height(8.dp))
                }
            }
        }
    }
    sheet?.let { kind -> StartSheet(kind, s, vm, onClose = { sheet = null }) }
    if (s.checkPrompt != null) GuidedOverlay(s, vm)
}

private fun String.cap() = replaceFirstChar { it.uppercase() }

@Composable
private fun Loading() = Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }

// ---- shared pieces ---------------------------------------------------------------------------

@Composable
private fun Avatar(name: String, sizeDp: Int = 44) {
    Box(Modifier.size(sizeDp.dp).background(MaterialTheme.colorScheme.primary, CircleShape), contentAlignment = Alignment.Center) {
        Text(name.take(1).uppercase(), color = MaterialTheme.colorScheme.onPrimary, fontWeight = FontWeight.Bold, fontSize = (sizeDp * 0.45).sp)
    }
}

/** A rounded card on the page background. */
@Composable
private fun Panel(color: Color = MaterialTheme.colorScheme.surfaceContainerLow, content: @Composable ColumnScope.() -> Unit) {
    Card(Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.large, colors = CardDefaults.cardColors(containerColor = color)) {
        Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp), content = content)
    }
}

@Composable
private fun SectionTitle(text: String) =
    Text(text, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary, fontWeight = FontWeight.Bold,
        modifier = Modifier.padding(start = 4.dp, top = 4.dp))

@Composable
private fun Divider() = HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))

/** An icon in a soft circle, coloured by state. */
@Composable
private fun StateIcon(icon: ImageVector, done: Boolean, busy: Boolean) {
    val bg = when { done -> status.goodSoft; busy -> status.waitSoft; else -> MaterialTheme.colorScheme.surfaceContainerHighest }
    val fg = when { done -> status.good; busy -> status.wait; else -> MaterialTheme.colorScheme.onSurfaceVariant }
    Box(Modifier.size(44.dp).background(bg, CircleShape), contentAlignment = Alignment.Center) {
        if (busy) CircularProgressIndicator(Modifier.size(44.dp), color = fg, strokeWidth = 2.dp)
        Icon(if (done) Icons.Rounded.Check else icon, null, tint = fg)
    }
}

/** One line of the get-ready list: what it is, how it's doing, and the one action that helps. */
@Composable
private fun ReadyRow(icon: ImageVector, title: String, text: String, done: Boolean, busy: Boolean = false, action: @Composable () -> Unit = {}) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
        StateIcon(icon, done, busy)
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        action()
    }
}

/** A banner for something that needs attention now. */
@Composable
private fun Banner(text: String, title: String? = null, color: Color = status.stopSoft, fg: Color = status.stop, action: @Composable () -> Unit = {}) {
    Card(Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.medium, colors = CardDefaults.cardColors(containerColor = color)) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            Icon(Icons.Rounded.Warning, null, tint = fg)
            Column(Modifier.weight(1f)) {
                title?.let { Text(it, fontWeight = FontWeight.Bold, color = fg) }
                Text(text, style = MaterialTheme.typography.bodyMedium)
            }
            action()
        }
    }
}

/**
 * When notifications are off, Android hides Yad's "running" notification (and its STOP button)
 * while the screen is off. Says so, with a button to the app's notification settings. Checked again
 * each time the app comes back to the front.
 */
@Composable
private fun NotificationsOffBanner() {
    val context = LocalContext.current
    var enabled by remember { mutableStateOf(NotificationManagerCompat.from(context).areNotificationsEnabled()) }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    DisposableEffect(lifecycle) {
        val observer = LifecycleEventObserver { _, e ->
            if (e == Lifecycle.Event.ON_RESUME) enabled = NotificationManagerCompat.from(context).areNotificationsEnabled()
        }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer) }
    }
    if (enabled) return
    Banner(
        title = "Notifications are off",
        text = "Yad keeps working with the screen off, but you can't see it or tap STOP from the notification.",
        color = status.waitSoft, fg = status.wait,
    ) {
        TextButton(onClick = {
            context.startActivity(android.content.Intent(android.provider.Settings.ACTION_APP_NOTIFICATION_SETTINGS)
                .putExtra(android.provider.Settings.EXTRA_APP_PACKAGE, context.packageName))
        }) { Text("Turn on") }
    }
}

/** Shown while an electrode has lasting bad contact (ContactCheck). */
@Composable
private fun ContactWarning(s: UiState, recording: Boolean) {
    if (s.badContact.isEmpty()) return
    Banner(
        title = "${ContactCheck.describe(s.badContact).cap()} lost contact",
        text = "Tighten the armband so every electrode touches the skin." + if (recording) " These moments are left out of training." else "",
    )
}

/** Live level of each armband channel (log scale); red where the contact is bad. */
@Composable
private fun ChannelBars(s: UiState) {
    val levels = s.quickLevels ?: return
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(Modifier.fillMaxWidth().height(40.dp), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.Bottom) {
            levels.forEachIndexed { ch, uv ->
                // 1 µV .. 10,000 µV on a log scale; a relaxed arm is ~5 µV, a gesture ~20–300 µV.
                val share by animateFloatAsState((kotlin.math.log10(uv.coerceAtLeast(1.0)) / 4).toFloat().coerceIn(0.05f, 1f), label = "bar")
                Box(Modifier.weight(1f).fillMaxHeight(), contentAlignment = Alignment.BottomCenter) {
                    Box(Modifier.fillMaxWidth().fillMaxHeight(share).clip(RoundedCornerShape(4.dp))
                        .background(if (ch in s.badContact) status.stop else MaterialTheme.colorScheme.primary))
                }
            }
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            levels.indices.forEach { ch ->
                Text("${ch + 1}", Modifier.weight(1f), textAlign = TextAlign.Center, style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

/** The model is a bundled one made from the PC recording, not on this phone. */
private fun isOriginalModel(name: String?) = name != null && '@' !in name

private fun connectArmband(s: UiState, vm: InferenceViewModel) {
    if (s.source != Source.ARMBAND) vm.selectSource(Source.ARMBAND)
    vm.start()
}

/**
 * Connect, asking once for the notification permission first: Yad keeps running with the screen
 * off, and its notification (with STOP) shows that. It connects either way.
 */
@Composable
private fun rememberConnect(s: UiState, vm: InferenceViewModel): () -> Unit {
    val context = LocalContext.current
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { connectArmband(s, vm) }
    return {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.POST_NOTIFICATIONS) == PackageManager.PERMISSION_GRANTED) connectArmband(s, vm)
        else launcher.launch(Manifest.permission.POST_NOTIFICATIONS)
    }
}

private val UiState.armbandLive get() = source == Source.ARMBAND && running
private val UiState.receiving get() = armbandLive && armband.samplesPerSecond > 400
private val UiState.handReady get() = realHand && handState == "connected"
private val HandModel.shortTitle get() = if (this == HandModel.CONTROLLER_V2) "New hand" else "Old hand"

// ---- welcome & people ------------------------------------------------------------------------

@Composable
private fun WelcomeScreen(s: UiState, vm: InferenceViewModel, onPicked: () -> Unit, onGuide: () -> Unit) {
    var adding by remember { mutableStateOf(false) }
    val cs = MaterialTheme.colorScheme
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        // Header: a soft gradient with the hand.
        Column(
            Modifier.fillMaxWidth().background(Brush.verticalGradient(listOf(cs.primaryContainer, cs.background)))
                .safeDrawingPadding().padding(horizontal = 24.dp, vertical = 32.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Box(Modifier.size(88.dp).background(cs.primary, CircleShape), contentAlignment = Alignment.Center) {
                HandPicture(Gesture.OPEN, size = 64.dp, color = cs.onPrimary, background = cs.primary)
            }
            Text("Yad", style = MaterialTheme.typography.displaySmall, fontWeight = FontWeight.Bold)
            Text("Move a prosthetic hand with your own muscles. The armband feels them, this phone learns your gestures, and the hand follows.",
                style = MaterialTheme.typography.bodyLarge, color = cs.onSurfaceVariant)
        }
        Column(Modifier.padding(horizontal = 24.dp).navigationBarsPadding(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Text("Who is using Yad?", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            s.people.forEach { p ->
                Card(
                    Modifier.fillMaxWidth().clickable { vm.selectPerson(p); onPicked() }, shape = MaterialTheme.shapes.medium,
                    colors = CardDefaults.cardColors(containerColor = if (p == s.person && s.personChosen) cs.primaryContainer else cs.surfaceContainerLow),
                ) {
                    ListItem(
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                        leadingContent = { Avatar(p) },
                        headlineContent = { Text(p.cap(), fontWeight = FontWeight.SemiBold) },
                        supportingContent = { Text(if (s.peopleModels[p] != null) "Ready to go" else "New: needs a 3-minute recording") },
                        trailingContent = { Icon(Icons.AutoMirrored.Rounded.KeyboardArrowRight, null) },
                    )
                }
            }
            OutlinedButton(onClick = { adding = true }, Modifier.fillMaxWidth().height(56.dp)) {
                Icon(Icons.Rounded.Add, null); Spacer(Modifier.width(8.dp)); Text("Add a person", fontSize = 16.sp)
            }
            TextButton(onClick = onGuide, Modifier.align(Alignment.CenterHorizontally)) { Text("How does it work?") }
            Spacer(Modifier.height(16.dp))
        }
    }
    if (adding) AddPersonDialog(vm, onDone = { adding = false; onPicked() }, onCancel = { adding = false })
}

@Composable
private fun AddPersonDialog(vm: InferenceViewModel, onDone: () -> Unit, onCancel: () -> Unit) {
    var name by remember { mutableStateOf("") }
    var error by remember { mutableStateOf<String?>(null) }
    AlertDialog(
        onDismissRequest = onCancel,
        title = { Text("Add a person") },
        text = {
            OutlinedTextField(value = name, onValueChange = { name = it; error = null }, label = { Text("Name") }, singleLine = true,
                isError = error != null, supportingText = { Text(error ?: "Next, they record their gestures once: about 3 minutes.") })
        },
        confirmButton = { TextButton(onClick = { error = vm.addPerson(name); if (error == null) onDone() }, enabled = name.isNotBlank()) { Text("Add") } },
        dismissButton = { TextButton(onClick = onCancel) { Text("Cancel") } },
    )
}

// ---- guide -----------------------------------------------------------------------------------

private class GuidePage(val title: String, val text: String, val picture: @Composable () -> Unit)

@Composable
private fun GuideScreen(onDone: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val stop = status.stop
    val pages = listOf(
        GuidePage("Welcome to Yad", "Yad lets you move a prosthetic hand with the muscles of your forearm. Here's how, in four short steps.") {
            HandPicture(Gesture.OPEN, size = 150.dp)
        },
        GuidePage("1 · Put on the armband", "Wear it on the thick part of your forearm, snug, so every electrode touches the skin. Use the same spot each time. " +
            "Switch it on and connect this phone to its WiFi network (MindRove…).") { ArmbandPicture(size = 170.dp) },
        GuidePage("2 · Teach the phone", "The first time, record your gestures: about 3 minutes. Each day, a 1-minute calibration keeps it accurate. " +
            "Hold each gesture while the screen counts down.") {
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) { listOf(Gesture.CLOSE, Gesture.OPEN, Gesture.RIGHT).forEach { HandPicture(it, size = 64.dp) } }
        },
        GuidePage("3 · Move the hand", "Connect the hand in the Hand tab. Make a gesture and hold it: the hand follows in about a second. " +
            "Relax, and nothing moves. You can switch the screen off: Yad keeps working.") { HandPicture(Gesture.CLOSE, size = 150.dp) },
        GuidePage("4 · STOP is always there", "The big STOP button on Home stops gestures from moving the hand, at once. The buttons in the Hand tab still work. " +
            "Switch the hand off when you're done.") {
            Box(Modifier.size(150.dp).background(stop, CircleShape), contentAlignment = Alignment.Center) {
                Text("STOP", color = Color.White, fontWeight = FontWeight.Black, fontSize = 34.sp)
            }
        },
    )
    val pager = rememberPagerState { pages.size }
    val scope = rememberCoroutineScope()
    val last = pager.currentPage == pages.lastIndex
    Column(Modifier.fillMaxSize().background(Brush.verticalGradient(listOf(cs.primaryContainer.copy(alpha = 0.7f), cs.background)))
        .safeDrawingPadding().padding(24.dp)) {
        Row(Modifier.fillMaxWidth().height(48.dp), horizontalArrangement = Arrangement.End) {
            if (!last) TextButton(onClick = onDone) { Text("Skip") }
        }
        HorizontalPager(pager, Modifier.weight(1f)) { i ->
            val p = pages[i]
            Column(Modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
                Box(Modifier.size(220.dp).background(cs.primaryContainer, CircleShape), contentAlignment = Alignment.Center) { p.picture() }
                Spacer(Modifier.height(32.dp))
                Text(p.title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center)
                Spacer(Modifier.height(12.dp))
                Text(p.text, style = MaterialTheme.typography.bodyLarge, textAlign = TextAlign.Center, color = cs.onSurfaceVariant)
            }
        }
        Row(Modifier.fillMaxWidth().padding(vertical = 16.dp), horizontalArrangement = Arrangement.Center) {
            repeat(pages.size) { i ->
                val w by animateFloatAsState(if (i == pager.currentPage) 24f else 8f, label = "dot")
                Box(Modifier.padding(4.dp).height(8.dp).width(w.dp).background(if (i == pager.currentPage) cs.primary else cs.outlineVariant, CircleShape))
            }
        }
        Button(onClick = { if (last) onDone() else scope.launch { pager.animateScrollToPage(pager.currentPage + 1) } }, Modifier.fillMaxWidth().height(56.dp)) {
            Text(if (last) "Let's start" else "Next", fontSize = 16.sp)
        }
    }
}

// ---- home ------------------------------------------------------------------------------------

@Composable
private fun HomeTab(s: UiState, vm: InferenceViewModel, onStart: (StartKind) -> Unit, onHand: () -> Unit) {
    val ready = s.receiving && s.model != null
    var choosingModel by remember { mutableStateOf(false) }
    val connect = rememberConnect(s, vm)

    if (s.armbandLive) ContactWarning(s, recording = false)
    if (s.armbandLive) NotificationsOffBanner()
    if (ready) LiveCard(s, vm)

    Panel {
        if (!ready) {
            val done = listOf(s.receiving, s.model != null).count { it }
            Text("Get ready", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            Text("$done of 2 done. The hand is optional: without it, you'll see what it would do.",
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        ReadyRow(
            WifiIcon, "Armband",
            when {
                s.receiving -> "Connected"
                s.armbandLive -> "Looking for it… Is it on, and is the phone on its WiFi?"
                else -> "Put it on, switch it on, join its WiFi"
            },
            done = s.receiving, busy = s.armbandLive && !s.receiving,
        ) {
            if (!s.armbandLive) Button(onClick = connect) { Text("Connect") }
            else if (!s.receiving) TextButton(onClick = vm::stopRun) { Text("Cancel") }
        }
        if (s.receiving) ChannelBars(s)
        Divider()
        val original = isOriginalModel(s.model)
        ReadyRow(
            HandIcon, "Your gestures",
            when {
                s.model == null -> "Not learned yet: record them once (3 min)"
                original -> "Original PC model. A new recording on this phone works much better."
                else -> displayName(s.model)
            },
            done = s.model != null && !original,
        ) {
            if (s.model == null || original) Button(onClick = { onStart(StartKind.NEW_MODEL) }) { Text("Record") }
            else if (personModels(s).size > 1) TextButton(onClick = { choosingModel = true }) { Text("Change") }
        }
        Divider()
        ReadyRow(
            BluetoothIcon, s.handModel.shortTitle,
            when {
                s.handReady -> "Connected"
                s.realHand -> if (s.handModel == HandModel.CONTROLLER_V2) "Waiting… switch the hand on now" else "Connecting…"
                else -> "Optional · not connected"
            },
            done = s.handReady, busy = s.realHand && !s.handReady,
        ) {
            if (s.realHand) TextButton(onClick = onHand) { Text("Open") } else HandConnectButton(s, vm, compact = true)
        }
    }
    if (ready && !isOriginalModel(s.model)) {
        TextButton(onClick = { onStart(StartKind.CALIBRATE) }, Modifier.fillMaxWidth()) { Text("Armband just put on? Calibrate (1 min) for best results") }
    }
    if (choosingModel) ModelSheet(s, vm, onDone = { choosingModel = false })
}

/** What the hand is doing now: the decided gesture, how sure, and STOP. */
@Composable
private fun LiveCard(s: UiState, vm: InferenceViewModel) {
    val cs = MaterialTheme.colorScheme
    val bg by animateColorAsState(if (s.stopped) status.stopSoft else cs.primaryContainer, label = "live")
    Panel(color = bg) {
        Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(if (s.stopped) "Stopped" else if (s.realHand) "The hand follows you" else "Showing what the hand would do",
                style = MaterialTheme.typography.labelLarge, color = cs.onPrimaryContainer)
            ConfidenceRing(s.decided, s.confidence, 200)
            AnimatedContent(s.decided, transitionSpec = { fadeIn() togetherWith fadeOut() }, label = "gesture") { g ->
                Text(g?.label ?: "Make a gesture", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
            }
            Text(if (s.decided == null) "Hold it for about a second" else "${(s.confidence * 100).roundToInt()}% sure",
                style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
            if (!s.realHand && s.handModel == HandModel.HAIFA3D_V1 && s.simWristMs != 0) WristBar(s, vm)
            StopButton(s.stopped, vm::toggleStop)
            if (s.stopped) Text("Gestures don't move the hand. The Hand tab's buttons still work.",
                style = MaterialTheme.typography.bodySmall, textAlign = TextAlign.Center)
        }
    }
}

/** The gesture's picture in a ring that fills with confidence. */
@Composable
private fun ConfidenceRing(g: Gesture?, confidence: Double, sizeDp: Int) {
    val cs = MaterialTheme.colorScheme
    val p by animateFloatAsState(if (g == null) 0f else confidence.toFloat(), label = "ring")
    Box(Modifier.size(sizeDp.dp), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val w = 10.dp.toPx()
            val r = Size(size.width - w, size.height - w)
            drawArc(cs.surfaceContainerLowest.copy(alpha = 0.6f), 0f, 360f, false, Offset(w / 2, w / 2), r, style = Stroke(w))
            drawArc(cs.primary, -90f, 360f * p, false, Offset(w / 2, w / 2), r, style = Stroke(w, cap = StrokeCap.Round))
        }
        Box(Modifier.size((sizeDp * 0.78).dp).background(cs.surfaceContainerLowest, CircleShape), contentAlignment = Alignment.Center) {
            HandPicture(g, size = (sizeDp * 0.56).dp, color = cs.primary, background = cs.surfaceContainerLowest)
        }
    }
}

@Composable
private fun StopButton(stopped: Boolean, onToggle: () -> Unit) {
    Button(
        onClick = onToggle, modifier = Modifier.fillMaxWidth().height(72.dp), shape = CircleShape,
        colors = ButtonDefaults.buttonColors(containerColor = if (stopped) status.good else status.stop, contentColor = Color.White),
    ) { Text(if (stopped) "RESUME" else "STOP", fontSize = 26.sp, fontWeight = FontWeight.Black, letterSpacing = 2.sp) }
}

/** Old hand without a real hand: where the wrist would be (±3 s of turning). */
@Composable
private fun WristBar(s: UiState, vm: InferenceViewModel) {
    val share = s.simWristMs.toFloat() / yad.app.SIM_WRIST_MS
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Wrist: " + when { share < 0 -> "turned left"; share > 0 -> "turned right"; else -> "straight" } +
                (if (s.proportionalWrist) s.wristEffortPct?.let { " · effort $it%" } ?: "" else ""),
                style = MaterialTheme.typography.bodySmall, modifier = Modifier.weight(1f))
            TextButton(onClick = vm::resetSimulatedWrist) { Text("Straighten") }
        }
        Row(Modifier.fillMaxWidth().height(10.dp).clip(CircleShape).background(MaterialTheme.colorScheme.surfaceContainerLowest)) {
            Box(Modifier.weight(1f).fillMaxHeight(), contentAlignment = Alignment.CenterEnd) {
                if (share < 0) Box(Modifier.fillMaxWidth(-share).fillMaxHeight().background(MaterialTheme.colorScheme.primary))
            }
            Box(Modifier.weight(1f).fillMaxHeight(), contentAlignment = Alignment.CenterStart) {
                if (share > 0) Box(Modifier.fillMaxWidth(share).fillMaxHeight().background(MaterialTheme.colorScheme.primary))
            }
        }
    }
}

/** Asks for Bluetooth permission when needed, then connects or disconnects the real hand. */
@Composable
private fun HandConnectButton(s: UiState, vm: InferenceViewModel, compact: Boolean = false) {
    val context = LocalContext.current
    val perms = arrayOf(Manifest.permission.BLUETOOTH_CONNECT, Manifest.permission.BLUETOOTH_SCAN, Manifest.permission.BLUETOOTH_ADVERTISE)
    var denied by remember { mutableStateOf(false) }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { r ->
        denied = !r.values.all { it }
        if (!denied) vm.setRealHand(true)
    }
    Column(horizontalAlignment = Alignment.End) {
        if (s.realHand) OutlinedButton(onClick = { vm.setRealHand(false) }) { Text("Disconnect") }
        else {
            val connect = {
                if (perms.all { ContextCompat.checkSelfPermission(context, it) == PackageManager.PERMISSION_GRANTED }) vm.setRealHand(true) else launcher.launch(perms)
            }
            if (compact) FilledTonalButton(onClick = connect) { Text("Connect") } else Button(onClick = connect) { Text("Connect") }
        }
        if (denied) Text("Allow Bluetooth to connect the hand.", color = status.stop, style = MaterialTheme.typography.bodySmall)
    }
}

// ---- train -----------------------------------------------------------------------------------

/** What a Train action starts. */
private enum class StartKind { CALIBRATE, CHECK, NEW_MODEL }

@Composable
private fun TrainTab(s: UiState, vm: InferenceViewModel, onStart: (StartKind) -> Unit) {
    var choosingModel by remember { mutableStateOf(false) }
    val cs = MaterialTheme.colorScheme
    val connect = rememberConnect(s, vm)
    if (!s.armbandLive) Banner("Connect the armband first.", color = status.waitSoft, fg = status.wait) {
        Button(onClick = connect) { Text("Connect") }
    }
    TrainingProgress(s)
    if (s.checkScores.isNotEmpty() && s.checkScore != null) CheckResult(s, onCalibrate = { onStart(StartKind.CALIBRATE) })

    // The model in use.
    Panel {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            Box(Modifier.size(48.dp).background(cs.primaryContainer, CircleShape), contentAlignment = Alignment.Center) {
                Icon(HandIcon, null, tint = cs.onPrimaryContainer)
            }
            Column(Modifier.weight(1f)) {
                Text("Model in use", style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
                Text(s.model?.let { displayName(it) } ?: "None yet", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
                s.modelInfo?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant) }
            }
            if (personModels(s).size > 1) TextButton(onClick = { choosingModel = true }) { Text("Change") }
        }
    }

    val phoneModel = s.model != null && !isOriginalModel(s.model)
    SectionTitle("Every day")
    ActionRow(RecordIcon, "Quick calibration", "1 min · keeps it accurate after you put the armband on",
        enabled = phoneModel, highlight = phoneModel) { onStart(StartKind.CALIBRATE) }
    ActionRow(Icons.Rounded.CheckCircle, "Check how well it works", "35 s · a score and the reaction time",
        enabled = s.model != null) { onStart(StartKind.CHECK) }
    SectionTitle("Start fresh")
    ActionRow(Icons.Rounded.Add, if (s.model == null) "Record your gestures" else "New model", "3 min · three rounds of each gesture",
        enabled = true, highlight = !phoneModel) { onStart(StartKind.NEW_MODEL) }
    if (choosingModel) ModelSheet(s, vm, onDone = { choosingModel = false })
}

@Composable
private fun ActionRow(icon: ImageVector, title: String, text: String, enabled: Boolean, highlight: Boolean = false, onClick: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val faded = cs.onSurface.copy(alpha = 0.4f)
    Card(
        Modifier.fillMaxWidth().clickable(enabled = enabled, onClick = onClick), shape = MaterialTheme.shapes.medium,
        colors = CardDefaults.cardColors(containerColor = if (highlight) cs.primaryContainer else cs.surfaceContainerLow),
    ) {
        ListItem(
            modifier = Modifier.padding(vertical = 4.dp),
            colors = ListItemDefaults.colors(containerColor = Color.Transparent),
            leadingContent = {
                Box(Modifier.size(44.dp).background(if (highlight) cs.primary else cs.surfaceContainerHighest, CircleShape), contentAlignment = Alignment.Center) {
                    Icon(icon, null, tint = if (highlight) cs.onPrimary else if (enabled) cs.onSurfaceVariant else faded)
                }
            },
            headlineContent = { Text(title, fontWeight = FontWeight.SemiBold, color = if (enabled) Color.Unspecified else faded) },
            supportingContent = { Text(text, color = if (enabled) cs.onSurfaceVariant else faded) },
            trailingContent = { if (enabled) Icon(Icons.AutoMirrored.Rounded.KeyboardArrowRight, null) },
        )
    }
}

/**
 * Before a recording or check: what will happen, the gestures to hold, the name of the new model
 * (required), and for a calibration which model it builds on. Start needs the armband.
 */
@Composable
private fun StartSheet(kind: StartKind, s: UiState, vm: InferenceViewModel, onClose: () -> Unit) {
    var name by rememberSaveable { mutableStateOf(s.newModelLabel) }
    var target by rememberSaveable { mutableStateOf(s.model?.takeIf { !isOriginalModel(it) }) }
    var fingers by rememberSaveable { mutableStateOf(s.recordGestures == GestureSet.FINGERS) }
    var choosing by remember { mutableStateOf(false) }
    val cs = MaterialTheme.colorScheme
    val gestures = when (kind) {
        StartKind.NEW_MODEL -> (if (fingers) GestureSet.FINGERS else GestureSet.BASIC).gestures
        else -> s.modelGestures
    }
    ModalBottomSheet(onDismissRequest = onClose, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true)) {
        Column(Modifier.padding(horizontal = 24.dp).padding(bottom = 24.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Text(when (kind) { StartKind.CALIBRATE -> "Quick calibration"; StartKind.CHECK -> "Check"; StartKind.NEW_MODEL -> "New model" },
                style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
            Text(when (kind) {
                StartKind.CALIBRATE -> "Hold each gesture for 10 seconds, once: about a minute. Then the phone learns for a few minutes."
                StartKind.CHECK -> "Hold each gesture for 6 seconds. You'll see how often it was recognised and how quickly."
                StartKind.NEW_MODEL -> "Hold each gesture for 10 seconds, three rounds with short breaks: about 3 minutes. Then the phone learns for a few minutes."
            }, color = cs.onSurfaceVariant)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                gestures.forEach { g ->
                    Column(Modifier.width(64.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        Box(Modifier.size(56.dp).background(cs.primaryContainer, CircleShape), contentAlignment = Alignment.Center) { HandPicture(g, size = 42.dp) }
                        Text(g.label, style = MaterialTheme.typography.labelSmall, textAlign = TextAlign.Center)
                    }
                }
            }
            if (kind == StartKind.NEW_MODEL) Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Finger gestures", fontWeight = FontWeight.SemiBold)
                    Text("Adds point and peace sign. Needs a snug armband.", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                }
                Switch(checked = fingers, onCheckedChange = { fingers = it })
            }
            if (kind == StartKind.CALIBRATE) Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("Builds on", style = MaterialTheme.typography.labelMedium, color = cs.onSurfaceVariant)
                    Text(target?.let { displayName(it) } ?: "Choose a model", fontWeight = FontWeight.SemiBold)
                }
                TextButton(onClick = { choosing = true }) { Text("Change") }
            }
            if (kind != StartKind.CHECK) OutlinedTextField(
                value = name, onValueChange = { name = it }, singleLine = true, modifier = Modifier.fillMaxWidth(),
                label = { Text("Name for the new model") }, placeholder = { Text("e.g. morning, after gym") },
                supportingText = { Text("Your other models stay as they are.") },
            )
            if (!s.armbandLive) Text("Connect the armband first (Home).", color = status.stop)
            Button(
                onClick = {
                    when (kind) {
                        StartKind.CALIBRATE -> { vm.setNewModelLabel(name); target?.let { vm.startCalibration(it) } }
                        StartKind.CHECK -> vm.startCheck()
                        StartKind.NEW_MODEL -> {
                            vm.setNewModelLabel(name)
                            vm.setRecordGestures(if (fingers) GestureSet.FINGERS else GestureSet.BASIC)
                            vm.startNewModelRecording()
                        }
                    }
                    onClose()
                },
                enabled = s.armbandLive && (kind == StartKind.CHECK || name.isNotBlank()) && (kind != StartKind.CALIBRATE || target != null),
                modifier = Modifier.fillMaxWidth().height(56.dp),
            ) { Text("Start", fontSize = 16.sp) }
        }
    }
    if (choosing) ModelSheet(s, vm, onDone = { choosing = false }, title = "Which model to calibrate?", selected = target,
        onPick = { target = it }, allowDelete = false, onlyPhoneMade = true)
}

/** The gestures of the model in use (modelInfo starts with "<n> gestures"). */
private val UiState.modelGestures: List<Gesture>
    get() = if (modelInfo?.startsWith("7 ") == true) GestureSet.FINGERS.gestures else GestureSet.BASIC.gestures

@Composable
private fun TrainingProgress(s: UiState) {
    val text = s.trainingStatus ?: return
    val pct = Regex("(\\d+)%").find(text)?.groupValues?.get(1)?.toIntOrNull()
    val done = text.startsWith("✓")
    val failed = text.startsWith("Training failed")
    val paused = text.startsWith("Recording done") || text.startsWith("Name")
    val other = !done && !failed && !paused && !text.startsWith("Computing") && !text.startsWith("Training on")
    if (other) {    // e.g. "Not trained. The recording is kept."
        Panel { Text(text, style = MaterialTheme.typography.bodyMedium) }
        return
    }
    Panel(color = when { done -> status.goodSoft; failed -> status.stopSoft; else -> MaterialTheme.colorScheme.secondaryContainer }) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            when {
                done -> Icon(Icons.Rounded.CheckCircle, null, tint = status.good)
                failed -> Icon(Icons.Rounded.Warning, null, tint = status.stop)
                else -> CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 3.dp)
            }
            Text(when { done -> "Learned your gestures"; failed -> "Couldn't learn the gestures"; else -> "Learning your gestures…" },
                style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
        }
        if (!done && !failed && !paused && pct != null) {
            LinearProgressIndicator(progress = { pct / 100f }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape))
        }
        Text(
            when {
                done -> "Saved as a new model, now in use. Once the armband is back (Home), run a check."
                failed -> text.removePrefix("Training failed: ").cap()
                paused -> "The armband pauses while the phone learns, then reconnects by itself."
                else -> "This takes a few minutes. Keep the app open."
            },
            style = MaterialTheme.typography.bodyMedium,
        )
        if (done && s.contactNote.isNotEmpty()) Text("⚠ ${s.contactNote}", style = MaterialTheme.typography.bodySmall, color = status.wait)
    }
}

/** The check's result: a big score, then a bar per gesture. */
@Composable
private fun CheckResult(s: UiState, onCalibrate: () -> Unit) {
    val score = s.checkScore ?: return
    val cs = MaterialTheme.colorScheme
    val (title, color, soft) = when {
        score >= 90 -> Triple("Great", status.good, status.goodSoft)
        score >= 75 -> Triple("Good", status.wait, status.waitSoft)
        else -> Triple("Needs work", status.stop, status.stopSoft)
    }
    Panel {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
            Box(Modifier.size(84.dp), contentAlignment = Alignment.Center) {
                CircularProgressIndicator(progress = { score / 100f }, modifier = Modifier.fillMaxSize(), color = color, trackColor = soft,
                    strokeWidth = 8.dp, strokeCap = StrokeCap.Round)
                Text("$score%", style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold)
            }
            Column(Modifier.weight(1f)) {
                Text(title, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold, color = color)
                s.checkReactionMs?.let { Text("Reacts in about ${"%.1f".format(it / 1000.0)} s", style = MaterialTheme.typography.bodyMedium) }
                Text(when {
                    score >= 90 -> "You're ready to go."
                    score >= 75 -> "A quick calibration can make it better."
                    else -> "Calibrate, or record again with the armband snug in the same spot."
                }, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
            }
        }
        s.checkScores.forEach { g ->
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                HandPicture(g.gesture, size = 28.dp, color = cs.primary, background = cs.surfaceContainerLow)
                Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                    Row {
                        Text(g.gesture.label, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
                        Text(g.percent?.let { "$it%" } ?: "—", style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                    }
                    val p = (g.percent ?: 0) / 100f
                    LinearProgressIndicator(progress = { p }, modifier = Modifier.fillMaxWidth().height(6.dp).clip(CircleShape),
                        color = if (p >= 0.9f) status.good else if (p >= 0.75f) status.wait else status.stop, trackColor = cs.surfaceContainerHighest)
                    val mostly = g.mostlyAs
                    if ((g.percent ?: 100) < 75 && mostly != null) Text("often seen as ${mostly.label.lowercase()}",
                        style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant)
                }
            }
        }
        if (score < 90 && !isOriginalModel(s.model)) FilledTonalButton(onClick = onCalibrate, Modifier.fillMaxWidth()) { Text("Calibrate now") }
    }
}

/** Full screen while recording or checking: what to do now, big and readable from a distance. */
@Composable
private fun GuidedOverlay(s: UiState, vm: InferenceViewModel) {
    val cs = MaterialTheme.colorScheme
    val g = s.checkGesture
    Cues(s)
    BackHandler { vm.cancelGuided() }
    val bg by animateColorAsState(if (g == null) cs.surfaceContainer else cs.primaryContainer, label = "overlay")
    Surface(Modifier.fillMaxSize(), color = bg) {
        Column(Modifier.fillMaxSize().safeDrawingPadding().padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            val round = Regex("take (\\d+)/(\\d+)").find(s.checkTitle)?.destructured?.let { (a, b) -> " · round $a of $b" } ?: ""
            Text((if (s.checkIsRecording) "Recording" else "Check") + round, style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Spacer(Modifier.height(12.dp))
            LinearProgressIndicator(progress = { s.checkProgress }, modifier = Modifier.fillMaxWidth().height(8.dp).clip(CircleShape),
                trackColor = cs.surfaceContainerLowest.copy(alpha = 0.6f))
            Spacer(Modifier.weight(1f))
            CountdownRing(g, s.checkSecondsLeft, s.checkPhaseSeconds)
            Spacer(Modifier.height(28.dp))
            Text(g?.prompt ?: s.checkTitle, style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold, textAlign = TextAlign.Center)
            Spacer(Modifier.height(8.dp))
            Text(if (g == null) "Relax your arm" else "Hold it until the count reaches 0", style = MaterialTheme.typography.bodyLarge, color = cs.onSurfaceVariant)
            s.checkNext?.takeIf { it != g }?.let { next ->
                Spacer(Modifier.height(20.dp))
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text("Next:", style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant)
                    HandPicture(next, size = 28.dp, color = cs.onSurfaceVariant, background = bg)
                    Text(next.label, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.SemiBold)
                }
            }
            Spacer(Modifier.height(20.dp))
            ContactWarning(s, recording = s.checkIsRecording)
            Spacer(Modifier.weight(1f))
            OutlinedButton(onClick = vm::cancelGuided, Modifier.fillMaxWidth().height(52.dp)) { Text(if (s.checkIsRecording) "Stop recording" else "Stop check") }
        }
    }
}

/** The gesture in a ring that empties as the seconds count down. */
@Composable
private fun CountdownRing(g: Gesture?, secondsLeft: Int, phaseSeconds: Int) {
    val cs = MaterialTheme.colorScheme
    val p by animateFloatAsState(secondsLeft.toFloat() / phaseSeconds.coerceAtLeast(1), label = "countdown")
    Box(Modifier.size(260.dp), contentAlignment = Alignment.Center) {
        Canvas(Modifier.fillMaxSize()) {
            val w = 12.dp.toPx()
            val r = Size(size.width - w, size.height - w)
            drawArc(cs.surfaceContainerLowest.copy(alpha = 0.5f), 0f, 360f, false, Offset(w / 2, w / 2), r, style = Stroke(w))
            drawArc(cs.primary, -90f, 360f * p, false, Offset(w / 2, w / 2), r, style = Stroke(w, cap = StrokeCap.Round))
        }
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            HandPicture(g, size = 140.dp, color = cs.primary, background = if (g == null) cs.surfaceContainer else cs.primaryContainer)
            Text("$secondsLeft", fontSize = 44.sp, fontWeight = FontWeight.Bold, color = cs.primary)
        }
    }
}

/** A beep and a short vibration at each new phase (Settings → Sounds and vibration). */
@Composable
private fun Cues(s: UiState) {
    val context = LocalContext.current
    val tone = remember { runCatching { ToneGenerator(AudioManager.STREAM_MUSIC, 70) }.getOrNull() }
    DisposableEffect(Unit) { onDispose { tone?.release() } }
    LaunchedEffect(s.checkStep) {
        if (!s.cues || s.checkStep == null) return@LaunchedEffect
        val moving = s.checkGesture != null
        tone?.startTone(if (moving) ToneGenerator.TONE_PROP_BEEP else ToneGenerator.TONE_PROP_ACK, 150)
        runCatching {
            context.getSystemService(VibratorManager::class.java)?.defaultVibrator
                ?.vibrate(VibrationEffect.createOneShot(if (moving) 120L else 60L, VibrationEffect.DEFAULT_AMPLITUDE))
        }
    }
}

/** After a recording without a name: the new model needs one before it's trained. */
@Composable
private fun NameDialog(vm: InferenceViewModel) {
    var name by remember { mutableStateOf("") }
    AlertDialog(
        onDismissRequest = {},
        title = { Text("Name the new model") },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("The recording is saved. What shall the new model be called?")
                OutlinedTextField(value = name, onValueChange = { name = it }, singleLine = true, label = { Text("Name") },
                    placeholder = { Text("e.g. morning, after gym") })
            }
        },
        confirmButton = { TextButton(onClick = { vm.nameAndTrain(name) }, enabled = name.isNotBlank()) { Text("Save & learn") } },
        dismissButton = { TextButton(onClick = vm::skipTraining) { Text("Not now") } },
    )
}

/** [s.person]'s models, newest first (phone-made ones carry their date). */
private fun personModels(s: UiState): List<String> =
    s.models.filter { yad.core.ModelNames.userOf(it) == s.person }.sortedByDescending { it.substringAfter('@', "") }

/** Pick which of the person's models to use; phone-made ones can be deleted. */
@Composable
private fun ModelSheet(
    s: UiState, vm: InferenceViewModel, onDone: () -> Unit,
    title: String = "${s.person?.cap()}'s models",
    selected: String? = s.model,
    onPick: (String) -> Unit = { vm.selectModel(it) },
    allowDelete: Boolean = true,
    onlyPhoneMade: Boolean = false,
) {
    var deleting by remember { mutableStateOf<String?>(null) }
    val cs = MaterialTheme.colorScheme
    ModalBottomSheet(onDismissRequest = onDone) {
        Column(Modifier.padding(horizontal = 16.dp).padding(bottom = 24.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(title, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.Bold, modifier = Modifier.padding(start = 8.dp, bottom = 8.dp))
            personModels(s).filter { !onlyPhoneMade || !isOriginalModel(it) }.forEach { m ->
                val chosen = m == selected
                Card(
                    Modifier.fillMaxWidth().clickable { onPick(m); onDone() }, shape = MaterialTheme.shapes.medium,
                    colors = CardDefaults.cardColors(containerColor = if (chosen) cs.primaryContainer else cs.surfaceContainerLow),
                ) {
                    ListItem(
                        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
                        leadingContent = { Icon(if (chosen) Icons.Rounded.CheckCircle else HandIcon, null, tint = if (chosen) cs.primary else cs.onSurfaceVariant) },
                        headlineContent = { Text(displayName(m), fontWeight = FontWeight.SemiBold) },
                        supportingContent = { Text(when { m == s.model -> "In use"; isOriginalModel(m) -> "Original model (PC recording)"; else -> "Made on this phone" }) },
                        trailingContent = {
                            if (allowDelete && !isOriginalModel(m)) IconButton(onClick = { deleting = m }) { Icon(Icons.Rounded.Delete, "Delete", tint = status.stop) }
                        },
                    )
                }
            }
        }
    }
    deleting?.let { m ->
        AlertDialog(
            onDismissRequest = { deleting = null },
            title = { Text("Delete ${displayName(m)}?") },
            text = { Text("The recordings stay, so you can train again any time.") },
            confirmButton = { TextButton(onClick = { vm.deleteModel(m); deleting = null }) { Text("Delete", color = status.stop) } },
            dismissButton = { TextButton(onClick = { deleting = null }) { Text("Cancel") } },
        )
    }
}

// ---- hand ------------------------------------------------------------------------------------

@Composable
private fun HandTab(s: UiState, vm: InferenceViewModel) {
    var more by rememberSaveable { mutableStateOf(false) }
    val cs = MaterialTheme.colorScheme
    // Which hand.
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        HandModel.entries.forEach { m ->
            val chosen = s.handModel == m
            Card(
                Modifier.weight(1f).clickable { vm.selectHandModel(m) }, shape = MaterialTheme.shapes.medium,
                colors = CardDefaults.cardColors(containerColor = if (chosen) cs.primaryContainer else cs.surfaceContainerLow),
                border = if (chosen) BorderStroke(2.dp, cs.primary) else null,
            ) {
                Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Icon(HandIcon, null, tint = if (chosen) cs.primary else cs.onSurfaceVariant)
                    Text(m.shortTitle, fontWeight = FontWeight.Bold)
                    Text(if (m == HandModel.CONTROLLER_V2) "4 fingers · on USB power" else "Wrist + 4 fingers",
                        style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
                }
            }
        }
    }
    // Connection.
    Panel {
        ReadyRow(
            BluetoothIcon, if (s.handReady) "Connected" else if (s.realHand) "Connecting…" else "Not connected",
            when {
                s.handReady -> "Gestures and the buttons below move the hand."
                s.realHand && s.handModel == HandModel.CONTROLLER_V2 -> "Switch the hand on now (or restart it): it finds the phone by itself."
                s.realHand -> s.handState.cap()
                else -> "Without a hand, the app shows what it would do."
            },
            done = s.handReady, busy = s.realHand && !s.handReady,
        ) { HandConnectButton(s, vm) }
    }
    // The moves this hand can do.
    SectionTitle("Move it")
    val moves = listOf(Gesture.OPEN, Gesture.CLOSE, Gesture.POINT, Gesture.PEACE, Gesture.LEFT, Gesture.RIGHT)
        .filter { g -> g.command?.let { s.handModel.supports(it) } == true }
    moves.chunked(3).forEach { row ->
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            row.forEach { g ->
                Card(Modifier.weight(1f).clickable { vm.manual(g.command!!) }, shape = MaterialTheme.shapes.medium,
                    colors = CardDefaults.cardColors(containerColor = cs.surfaceContainerLow)) {
                    Column(Modifier.fillMaxWidth().padding(vertical = 14.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        HandPicture(g, size = 52.dp, color = cs.primary, background = cs.surfaceContainerLow)
                        Spacer(Modifier.height(6.dp))
                        Text(g.label, style = MaterialTheme.typography.labelLarge)
                    }
                }
            }
            repeat(3 - row.size) { Spacer(Modifier.weight(1f)) }
        }
    }
    if (s.handModel.supports(HandCommand.STOP)) OutlinedButton(onClick = { vm.manual(HandCommand.STOP) }, Modifier.fillMaxWidth(),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = status.stop)) { Text("Stop the motors") }
    if (!s.realHand) Text("Simulated hand: ${simulatedPose(s)}", style = MaterialTheme.typography.bodyMedium, color = cs.onSurfaceVariant,
        modifier = Modifier.padding(start = 4.dp))
    if (!s.realHand && s.handModel == HandModel.HAIFA3D_V1 && s.simWristMs != 0) WristBar(s, vm)

    TextButton(onClick = { more = !more }, Modifier.fillMaxWidth()) {
        Text(if (more) "Fewer controls" else "More controls: presets, single fingers, settings")
        Icon(if (more) Icons.Rounded.KeyboardArrowUp else Icons.Rounded.KeyboardArrowDown, null)
    }
    AnimatedVisibility(more) {
        Column { if (s.handModel == HandModel.CONTROLLER_V2) NewHandPanel(s, vm) else OldHandPanel(s, vm) }
    }
}

private fun simulatedPose(s: UiState) = when (s.simulatedPosition) {
    HandCommand.OPEN -> "open"
    HandCommand.CLOSE -> "closed"
    HandCommand.POINT -> "pointing"
    HandCommand.PEACE -> "peace sign"
    else -> "not moved yet"
}

// ---- settings --------------------------------------------------------------------------------

@Composable
private fun SettingsTab(s: UiState, vm: InferenceViewModel, onPerson: () -> Unit, onGuide: () -> Unit) {
    val context = LocalContext.current
    val cs = MaterialTheme.colorScheme
    val version = remember { runCatching { context.packageManager.getPackageInfo(context.packageName, 0).versionName }.getOrNull() ?: "" }

    SettingsGroup("You") {
        SettingsItem(s.person?.cap() ?: "", "Switch to another person", leading = { Avatar(s.person ?: "?", 40) }, onClick = onPerson)
    }
    SettingsGroup("Look") {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Theme", fontWeight = FontWeight.SemiBold)
            Segmented(listOf("Like the phone" to ThemeMode.SYSTEM, "Light" to ThemeMode.LIGHT, "Dark" to ThemeMode.DARK), s.themeMode, vm::setThemeMode)
        }
    }
    SettingsGroup("Gestures") {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text("Response", fontWeight = FontWeight.SemiBold)
            Segmented(listOf("Steady" to DecisionMode.GROUPS, "Fast" to DecisionMode.FAST), s.decisionMode) { m ->
                if (m == DecisionMode.FAST) { vm.setFastWindows(3); vm.setFastHop(200) } else vm.setGroupSize(4)
                vm.setDecisionMode(m)
            }
            Text(if (s.decisionMode == DecisionMode.FAST) "Reacts as soon as it's sure: quicker." else "Waits a moment longer before moving: calmer.",
                style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
            Spacer(Modifier.height(8.dp))
            Row { Text("How sure before moving", fontWeight = FontWeight.SemiBold, modifier = Modifier.weight(1f)); Text("${(s.threshold * 100).roundToInt()}%") }
            Slider(value = s.threshold.toFloat(), onValueChange = { vm.setThreshold((it * 100).roundToInt() / 100.0) }, valueRange = 0.5f..0.95f, steps = 8)
            Text("Higher: fewer mistakes, but weak gestures may be missed.", style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
        }
        if (s.handModel == HandModel.HAIFA3D_V1) {
            Divider()
            SettingsSwitch("Wrist follows effort", "Turn harder, and the wrist turns faster (old hand).", s.proportionalWrist, vm::setProportionalWrist)
        }
    }
    SettingsGroup("Recording") {
        SettingsSwitch("Sounds and vibration", "A beep and a buzz at each new gesture, so you needn't watch the screen.", s.cues, vm::setCues)
    }
    SettingsGroup("Help") {
        SettingsItem("How to use Yad", "The short guide from the first start", onClick = onGuide)
        Divider()
        SettingsItem("About", "Yad $version · Guy Katabi and Tomer Ohayon")
    }
    SettingsGroup("Developers") {
        SettingsItem("Engineering view", "Recordings, models, armband details and measurements", onClick = { vm.setEngineering(true) })
    }
}

@Composable
private fun SettingsGroup(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        SectionTitle(title)
        Card(Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.medium, colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow)) {
            Column(content = content)
        }
    }
}

@Composable
private fun SettingsItem(title: String, text: String, leading: (@Composable () -> Unit)? = null, onClick: (() -> Unit)? = null) {
    ListItem(
        modifier = if (onClick != null) Modifier.clickable(onClick = onClick) else Modifier,
        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
        leadingContent = leading,
        headlineContent = { Text(title, fontWeight = FontWeight.SemiBold) },
        supportingContent = { Text(text) },
        trailingContent = if (onClick != null) ({ Icon(Icons.AutoMirrored.Rounded.KeyboardArrowRight, null) }) else null,
    )
}

@Composable
private fun SettingsSwitch(title: String, text: String, checked: Boolean, onChange: (Boolean) -> Unit) {
    ListItem(
        modifier = Modifier.clickable { onChange(!checked) },
        colors = ListItemDefaults.colors(containerColor = Color.Transparent),
        headlineContent = { Text(title, fontWeight = FontWeight.SemiBold) },
        supportingContent = { Text(text) },
        trailingContent = { Switch(checked = checked, onCheckedChange = onChange) },
    )
}

@Composable
private fun <T> Segmented(options: List<Pair<String, T>>, selected: T, onSelect: (T) -> Unit) {
    SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        options.forEachIndexed { i, (label, value) ->
            SegmentedButton(selected = value == selected, onClick = { onSelect(value) }, shape = SegmentedButtonDefaults.itemShape(i, options.size)) {
                Text(label, maxLines = 1)
            }
        }
    }
}
