package yad.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.IBinder
import android.os.PowerManager

/**
 * Keeps Yad working with the screen off or another app in front: a foreground service with a
 * notification ("Yad is running · Fist"), and a partial wake lock so the CPU keeps running the
 * pipeline. The work itself stays in InferenceViewModel; this only keeps the process at foreground
 * priority, so Android doesn't freeze or kill it.
 *
 * Runs while the armband is live or the phone is learning (InferenceViewModel.wantsService). The
 * notification's button toggles STOP / RESUME through [Session].
 */
class RunService : Service() {
    private var wakeLock: PowerManager.WakeLock? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_TOGGLE_STOP) {
            Session.toggleStop?.invoke()
            return START_NOT_STICKY
        }
        startForeground(ID, notification(this, Session.text, Session.stopped), ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE)
        if (wakeLock == null) {
            wakeLock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "yad:run").apply {
                setReferenceCounted(false)
                acquire(MAX_HOLD_MS)
            }
        }
        return START_NOT_STICKY       // if the process dies, the session is gone too: don't restart empty
    }

    override fun onDestroy() {
        wakeLock?.release()
        wakeLock = null
        super.onDestroy()
    }

    /** What the notification shows and does; set by the ViewModel. */
    object Session {
        @Volatile var text: String = "Running"
        @Volatile var stopped: Boolean = false
        @Volatile var toggleStop: (() -> Unit)? = null
    }

    companion object {
        private const val CHANNEL = "running"
        private const val ID = 1
        private const val ACTION_TOGGLE_STOP = "yad.TOGGLE_STOP"
        private const val MAX_HOLD_MS = 4 * 60 * 60 * 1000L     // a safety limit on the wake lock

        /** Starts the service; false if Android doesn't allow it now (e.g. started from the background). */
        fun start(context: Context): Boolean = try {
            channel(context)
            context.startForegroundService(Intent(context, RunService::class.java))
            true
        } catch (_: Exception) {
            false
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, RunService::class.java))
        }

        /** Updates the notification text while the service runs. */
        fun update(context: Context, text: String, stopped: Boolean) {
            Session.text = text
            Session.stopped = stopped
            runCatching { context.getSystemService(NotificationManager::class.java).notify(ID, notification(context, text, stopped)) }
        }

        private fun channel(context: Context) {
            val nm = context.getSystemService(NotificationManager::class.java)
            if (nm.getNotificationChannel(CHANNEL) == null) {
                nm.createNotificationChannel(NotificationChannel(CHANNEL, "While Yad is running", NotificationManager.IMPORTANCE_LOW).apply {
                    description = "Shows that Yad is reading the armband, with a STOP button"
                    setShowBadge(false)
                })
            }
        }

        private fun notification(context: Context, text: String, stopped: Boolean): Notification {
            val open = PendingIntent.getActivity(context, 0, Intent(context, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP), PendingIntent.FLAG_IMMUTABLE)
            val toggle = PendingIntent.getService(context, 1, Intent(context, RunService::class.java).setAction(ACTION_TOGGLE_STOP),
                PendingIntent.FLAG_IMMUTABLE)
            return Notification.Builder(context, CHANNEL)
                .setSmallIcon(R.drawable.ic_notification)
                .setContentTitle(if (stopped) "Yad · stopped" else "Yad is running")
                .setContentText(text)
                .setContentIntent(open)
                .setOngoing(true)
                .setOnlyAlertOnce(true)
                .setCategory(Notification.CATEGORY_SERVICE)
                .addAction(Notification.Action.Builder(null, if (stopped) "RESUME" else "STOP", toggle).build())
                .build()
        }
    }
}
