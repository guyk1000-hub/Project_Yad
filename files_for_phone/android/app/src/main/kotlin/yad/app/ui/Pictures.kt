package yad.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.size
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.rotate
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import yad.core.Gesture

/** Friendly gesture names for the user view. */
val Gesture.label: String
    get() = when (this) {
        Gesture.REST -> "Relax"
        Gesture.CLOSE -> "Fist"
        Gesture.OPEN -> "Open hand"
        Gesture.RIGHT -> "Wrist right"
        Gesture.LEFT -> "Wrist left"
        Gesture.POINT -> "Point"
        Gesture.PEACE -> "Peace sign"
    }

/**
 * A drawn hand showing [gesture] (null = relaxed), the same on every phone (emoji differ between
 * makers). Back of a right hand: thumb on the left, then index, middle, ring, pinky. Drawn in a
 * 100 × 100 box scaled to the size.
 */
@Composable
fun HandPicture(gesture: Gesture?, modifier: Modifier = Modifier, size: Dp = 96.dp, color: Color = MaterialTheme.colorScheme.onPrimaryContainer,
                background: Color = MaterialTheme.colorScheme.primaryContainer) {
    Canvas(modifier.size(size)) {
        val k = this.size.minDimension / 100f
        val turn = when (gesture) { Gesture.RIGHT -> 26f; Gesture.LEFT -> -26f; else -> 0f }
        if (turn != 0f) turnArrow(k, color, right = turn > 0)
        rotate(turn, pivot = Offset(50 * k, 84 * k)) { hand(k, gesture, color, background) }
    }
}

private enum class F { UP, CURLED, RELAXED }

private fun DrawScope.hand(k: Float, g: Gesture?, color: Color, bg: Color) {
    val fingers = when (g) {
        Gesture.CLOSE -> List(4) { F.CURLED }
        Gesture.OPEN, Gesture.LEFT, Gesture.RIGHT -> List(4) { F.UP }
        Gesture.POINT -> listOf(F.UP, F.CURLED, F.CURLED, F.CURLED)
        Gesture.PEACE -> listOf(F.UP, F.UP, F.CURLED, F.CURLED)
        Gesture.REST, null -> List(4) { F.RELAXED }
    }
    val thumbTucked = g == Gesture.CLOSE || g == Gesture.POINT || g == Gesture.PEACE
    // Forearm and palm.
    drawRoundRect(color, Offset(37 * k, 76 * k), Size(26 * k, 24 * k), CornerRadius(4 * k))
    drawRoundRect(color, Offset(29 * k, 46 * k), Size(42 * k, 38 * k), CornerRadius(12 * k))
    // Fingers: index, middle, ring, pinky.
    val xs = listOf(35f, 45f, 55f, 65f)
    val tops = listOf(17f, 12f, 16f, 23f)
    val relaxed = listOf(27f, 24f, 27f, 32f)
    for (i in 0 until 4) {
        val top = when (fingers[i]) { F.UP -> tops[i]; F.RELAXED -> relaxed[i]; F.CURLED -> 44f }
        drawLine(color, Offset(xs[i] * k, 50 * k), Offset(xs[i] * k, top * k), 9 * k, StrokeCap.Round)
    }
    // Thumb: out to the side, or across the palm (with a gap in the background colour so it reads).
    if (thumbTucked) {
        drawLine(bg, Offset(31 * k, 72 * k), Offset(55 * k, 62 * k), 14 * k, StrokeCap.Round)
        drawLine(color, Offset(31 * k, 72 * k), Offset(55 * k, 62 * k), 9 * k, StrokeCap.Round)
    } else {
        val tip = if (g == Gesture.REST || g == null) Offset(20 * k, 58 * k) else Offset(14 * k, 50 * k)
        drawLine(color, Offset(32 * k, 74 * k), tip, 9 * k, StrokeCap.Round)
    }
    // Knuckle line on a fist, so it doesn't read as a block.
    if (g == Gesture.CLOSE) drawLine(bg, Offset(32 * k, 52 * k), Offset(68 * k, 52 * k), 1.6f * k, StrokeCap.Round)
}

/** A curved arrow above the hand for the wrist gestures. */
private fun DrawScope.turnArrow(k: Float, color: Color, right: Boolean) {
    val c = color.copy(alpha = 0.55f)
    val stroke = Stroke(5 * k, cap = StrokeCap.Round, join = StrokeJoin.Round)
    withTransform({ if (!right) scale(-1f, 1f, pivot = Offset(50 * k, 50 * k)) }) {
        drawArc(c, startAngle = 205f, sweepAngle = 110f, useCenter = false, topLeft = Offset(14 * k, 2 * k), size = Size(72 * k, 72 * k), style = stroke)
        val head = Path().apply {
            moveTo(79 * k, 9 * k); lineTo(84 * k, 22 * k); lineTo(70 * k, 21 * k)
        }
        drawPath(head, c, style = stroke)
    }
}

/** The armband on a forearm, for the guide: a band with its electrodes, snug on the arm. */
@Composable
fun ArmbandPicture(modifier: Modifier = Modifier, size: Dp = 160.dp) {
    val arm = MaterialTheme.colorScheme.onPrimaryContainer.copy(alpha = 0.25f)
    val band = MaterialTheme.colorScheme.primary
    val dot = MaterialTheme.colorScheme.primaryContainer
    Canvas(modifier.size(size)) {
        val k = this.size.minDimension / 100f
        // Forearm, wider at the elbow (bottom).
        val p = Path().apply {
            moveTo(38 * k, 0f); lineTo(62 * k, 0f); lineTo(70 * k, 100 * k); lineTo(30 * k, 100 * k); close()
        }
        drawPath(p, arm)
        drawRoundRect(band, Offset(28 * k, 52 * k), Size(44 * k, 18 * k), CornerRadius(6 * k))
        for (i in 0 until 4) drawCircle(dot, 3 * k, Offset((36 + i * 9.5f) * k, 61 * k))
        // "Snug" marks either side.
        for (side in listOf(-1f, 1f)) {
            val x = 50 * k + side * 30 * k
            drawLine(band, Offset(x, 56 * k), Offset(x + side * 8 * k, 61 * k), 2.5f * k, StrokeCap.Round)
            drawLine(band, Offset(x + side * 8 * k, 61 * k), Offset(x, 66 * k), 2.5f * k, StrokeCap.Round)
        }
    }
}

/** Material Symbols paths (Apache 2.0) for what the built-in icon set lacks. */
private fun icon(name: String, path: String) = ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f)
    .addPath(addPathNodes(path), fill = SolidColor(Color.Black)).build()

val BluetoothIcon = icon("Bluetooth",
    "M17.71,7.71L12,2h-1v7.59L6.41,5 5,6.41 10.59,12 5,17.59 6.41,19 11,14.41V22h1l5.71,-5.71 -4.3,-4.29 4.3,-4.29zM13,5.83l1.88,1.88L13,9.59V5.83zM14.88,16.29L13,18.17v-3.76l1.88,1.88z")

val WifiIcon = icon("Wifi",
    "M1,9l2,2c4.97,-4.97 13.03,-4.97 18,0l2,-2C16.93,2.93 7.08,2.93 1,9zM9,17l3,3 3,-3c-1.65,-1.66 -4.34,-1.66 -6,0zM5,13l2,2c2.76,-2.76 7.24,-2.76 10,0l2,-2C15.14,9.14 8.87,9.14 5,13z")

/** A record dot in a ring: the Train tab. */
val RecordIcon = icon("Record",
    "M12,2C6.48,2 2,6.48 2,12s4.48,10 10,10 10,-4.48 10,-10S17.52,2 12,2zM12,20c-4.42,0 -8,-3.58 -8,-8s3.58,-8 8,-8 8,3.58 8,8 -3.58,8 -8,8zM12,7c-2.76,0 -5,2.24 -5,5s2.24,5 5,5 5,-2.24 5,-5 -2.24,-5 -5,-5z")

/** A hand outline (palm and four fingers, thumb out): the Hand tab and the model card. */
val HandIcon = ImageVector.Builder("Hand", 24.dp, 24.dp, 24f, 24f).apply {
    val black = SolidColor(Color.Black)
    addPath(addPathNodes("M7,11.5h10v5.5a4,4 0 0 1 -4,4h-2a4,4 0 0 1 -4,-4z"), fill = black)
    for ((x, top) in listOf(8f to 5f, 10.7f to 3.5f, 13.4f to 4.5f, 16f to 6.5f)) {
        addPath(addPathNodes("M$x,12V$top"), stroke = black, strokeLineWidth = 2.2f, strokeLineCap = StrokeCap.Round)
    }
    addPath(addPathNodes("M7.5,16L4.5,12.5"), stroke = black, strokeLineWidth = 2.2f, strokeLineCap = StrokeCap.Round)
}.build()
