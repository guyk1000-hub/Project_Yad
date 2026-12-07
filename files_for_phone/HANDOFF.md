# Handoff — Project Yad phone app (state on 2026-11-24, 0.10.1)

Read this first, then `REPORT_NOTES.md` (all results and the decisions log). `DESIGN.md` and
`FINDINGS.md` are background from the first weeks.

## 0. Closing the project (agreed 2026-12-06)

The users are wrapping up. Three phases, in order; anything else becomes "future work" in the report.

1. **Freeze + verify on hardware** (done 6 Dec, tag `v1.0` = 0.10.1; hands not re-tested): `VERIFY_1.0.md` is the session script. Only fixes for
   what fails there. Then the user pushes and tags `v1.0`.
2. **Polish the user view only** (done 6 Dec: 0.11.0 UI, 0.12.0 screen off, new icon; verified on the phone): style, Home, guided flows with gesture pictures/cues, remember
   the last person, update-vs-new model after a calibration, keep running with the screen off
   (foreground service). The engineering view stays as it is.
3. **Report** (in progress, 7 Dec): a **separate Project B report** in Hebrew that continues report A
   ("MyoHand", Technion ECE, CRML lab, supervisor Koby Kohai; the users' PDF is in
   `tools/out/checks/report_final.pdf`). It recaps A so it stands alone, follows A's 8.2 future
   directions, and has a chapter correcting A's claims (98% random split, "5 months", 8 windows/0.6).
   Generator: `reports/project_B/build_report.py` + `make_figures.py` (python-docx, matplotlib; a venv in
   /tmp). The .docx and the authors' IDs (`authors_local.txt`) are git-ignored (public repo).
   Yellow [לאישור]/[תמונה] marks = for the users to confirm or add.



EMG gesture control of a prosthetic hand. A **MindRove armband** (8 channels, 500 Hz, over its own
WiFi) streams to an **Android app on a Samsung Galaxy S23 FE**, which recognises the gesture and
drives the hand over Bluetooth LE. The app has replaced an earlier Raspberry Pi 5 version, which is
no longer part of the project (`files_for_pi/`, `training_data/` are kept only as reference).

- Owners: **Guy Katabi** and **Tomer Ohayon** (both use the app; Tomer is the main test user).
- Repo: github.com/guyk1000-hub/Project_Yad, branch **`phone-app`** (all phone work). `main` is
  the old Pi state (last commit Apr 2026); the user wants it **left as it is** (no merge).
- All phone code is in `files_for_phone/`. 0.10.0 (`75cdfc2`) is pushed; 0.10.1 is committed locally, not yet pushed.

## 2. Rules from the users (all still in force)

| Rule | Detail |
|---|---|
| Never push without explicit OK | Every time. The tool permission denies `git push` anyway: the user pushes (`git push origin phone-app`). |
| Git identity | Commit as **Guy Katabi <guyk1000@gmail.com>** (the repo's local config). Never an amazon.com identity. |
| Phone only | Verification happens **on the phone** (guided check, on-screen numbers). No PC analysis of sessions; the user allowed one exception when asked (Guy's finger session). Unit tests in the build are fine. |
| Keep the CNN | The frozen NaviFlame CNN is the project's concept. No feature-based replacement. Latency is improved in the decision rule. |
| Hands as they are | Neither hand's firmware/config is ours to change. The new hand's private repo is **read-only** reference. |
| Never mix people | A model is built only from that person's data. |
| Lineages | A new full recording starts a new model from that recording alone; a calibration builds on a **chosen** model (its recordings + the calibration, same gestures). No model builds on one with a different gesture set. |
| Names required | Every new model gets a name; if empty, ask after recording. |
| Two views | The **user view** (default, for anyone) and the **engineering view** (everything, one tap away). |
| Report notes | Keep `REPORT_NOTES.md` updated after each feature/experiment (for the final report). |
| Hardware time | Give step-by-step instructions that end with what to read off the phone. |

## 3. Current app: 0.12.0 (`~/ProjectYad-0.12.0.apk`); v1.0 = 0.10.1 (verified)

Build: `cd files_for_phone/android && ./gradlew :core:test :app:assembleDebug`
(JAVA_HOME = `~/.local/share/mise/installs/java/corretto-21.0.13.0.11`). Copy the APK to
`~/ProjectYad-<version>.apk` for the user. No emulator here (no KVM): screens are never seen by
us; ask the user for screenshots.

### Pipeline (unchanged since the Pi, verified bit-exact against it)
Armband UDP (WUA2 packets, own decoder) → filters (4.5 Hz HP, 50 Hz notch, 100 Hz LP) →
200 ms windows → **NaviFlame CNN** (TFLite, frozen, 1024 features; engine: 4 threads, no
XNNPACK, ~95 ms) + 2 scalars (asym, mag) → per-person **MLP head** (32→16, tanh) → decision rule →
hand command.

### Decision rules (Sensitivity / Settings)
- **Groups** ("Steady"): average N windows, one decision per group. The users ran with N = 4.
- **Fast**: decide after every window when the last N agree (each ≥ threshold); optional 100 ms
  overlapping windows; a switch guard (one more window to go straight between two moving
  gestures); commands only on change. `core/Decision.kt` `AgreeDecisionPolicy`.
  User feedback: "seems to work so far". The guided check shows the **reaction time**.
  Any non-classifier move (button, preset, live control, wrist step) resets the "on change" memory
  (`CommandGate.handMovedOtherwise`), so the next gesture is always sent.

### Contact check (0.10.1, `core/ContactCheck.kt`)
A channel has bad contact in a window if its RMS is ≥ 8× the median channel and ≥ 500 µV, or it
spikes beyond ±20,000 µV. Live: warning on the guided prompt and red bars on Home step 1 (bad in 3
of the last 5 windows). Training drops bad windows, recomputed from the raw file (the `.feat`
caches stay complete), and fails if a gesture has none left.

### Training (all on the phone, from zero)
- Recording: guided prompts; saved in `files/recordings/<person>/rec_<person>_<time>.bin` + a copy
  in Downloads. Windows: 200 ms every 100 ms, inside one gesture, skipping the first 1 s after each cue.
- Features are cached per recording (`.feat`), bad-contact windows dropped, then the MLP is trained
  (L-BFGS, 300 it). After a recording the armband pauses for training and reconnects by itself.
- **Lineages** (`core/ModelLineage.kt`, `models/<name>.lineage.json`): exactly which recordings a
  model uses. A bundled PC model's lineage = that person's PC recording (`train_<person>.bin`,
  bundled, weighted as in M5). Older phone models: lineage read from their note.
- Names: `<person>-<label>@yyyyMMdd_HHmmss` (`core/ModelNames.kt`); never overwritten.
- Gesture sets: BASIC (REST, CLOSE, OPEN, RIGHT, LEFT) or FINGERS (+ POINT, PEACE).

### People
Bundled people (`tomer`, `guy`, with their PC models) + anyone added on the phone (a folder in
`files/recordings/`). Bundled variants (`tomer_long`, `tomer_250`) only in the engineering view.

### Hands (picked in the app, remembered)
| | Old hand (Haifa3D v1) | New hand (Hand-Controller-System v2) |
|---|---|---|
| Link | phone = BLE central, writes "direct execute" `e0198000…` | **hand = central**; phone = "manager" peripheral advertising `0000abcd…`, notify `0000dcba…` |
| Driver | `app/hand/Haifa3dBleHand.kt` | `app/hand/HandControllerV2Hand.kt` |
| Encoding | `core/Hand.kt` `Haifa3dProtocol` (actions = movements; golden test vs `protocol.py`) | `HandControllerV2Protocol` (`[cmd, arg, value]`, enum from `defines.h`) |
| Panel | `ui/OldHandPanel.kt`: open/close, wrist L/R, POINT/PEACE, hold-to-move live control, action builder, 12 presets on the hand, config values + resets, battery, wrist follows effort | `ui/NewHandPanel.kt`: open/close, POINT/PEACE, stop, close a bit, calibrate, speed, a slider per finger, 8 presets (JSON import/export), placeholders for what the hand ignores |
| Limits | — | no wrist, no thumb; pinky off in its config; **boots only on USB power** (hangs on battery); found by the hand, never in scans: turn the hand on after "waiting for the hand" |

- POINT/PEACE are **absolute poses** (same result from open or closed). Old hand: assumes
  Finger 1 = index (**not verified**).
- **Wrist follows effort** (old hand only, `core/ProportionalWrist.kt`): while LEFT/RIGHT holds,
  a wrist step per decision; length = effort / the person's typical LEFT/RIGHT magnitude (median
  over their recordings, else a live median): typical → half speed, ≥1.5× → continuous, <0.65× →
  minimum; sensitivity ×0.5–2.
- The user view shows a **simulated hand** (pose + wrist bar, "Straighten" resets) when no
  hand is connected.

### User view (0.11.0: `ui/UserApp.kt`, `ui/YadTheme.kt`, `ui/Pictures.kt`)
Guide on first start (5 pages, also Settings → Help) → person (remembered, `prefs "person"`) → tabs:
**Home** (get-ready list with channel bars, then live card + STOP), **Train** (model in use; quick
calibration / check / new model, each via a sheet asking the name first; result with a bar per
gesture), **Hand** (picker, connect, move tiles, "More controls" = the full panels), **Settings**
(theme, Steady/Fast, how sure, wrist follows effort, sounds and vibration, help, engineering view).
Screen off (0.12.0): `RunService` foreground service + wake lock + notification with STOP, while the
armband is live or training (`InferenceViewModel.keepRunningWithScreenOff`). Calibrations keep making
new models (the users' choice).
Teal palette light/dark (`YadTheme`), status colours via `status.good/wait/stop`, drawn gesture
pictures (`HandPicture`), app icon `res/drawable/ic_launcher_foreground.xml`. Screens were built
without seeing them (no emulator; the Paparazzi screenshot plugin was blocked by the tool
permissions): check them from the users' screenshots.

## 4. What is verified on hardware vs not

| Verified | Not yet verified |
|---|---|
| Armband → phone, 500 S/s; phone = Pi computation | 0.10.0 lineages / calibrate-a-chosen-model / name dialog (the users were about to use it) |
| 0.10.1 contact check (warning, windows left out), auto-reconnect; Guy 5 gestures 88 → 91 → 94%; M6 table (6 Dec) | 0.10.1 Fast-mode gate fix; 0.11.0 user view: installed, "looks great" (details not yet reviewed) |
| Training from zero on the phone (Tomer **100%** right after recording) | The new hand driven by **our** app (only their manager APK was seen moving it) |
| Short calibration keeps Tomer accurate a week later (user: "worked perfect") | Old-hand panel extras (presets, config, live control, wrist follows effort) |
| Fast mode "seems to work so far" | Old hand: Finger 1 = index for POINT/PEACE |
| User view in daily use (people, models list, deleting models) | Reaction-time numbers for Groups vs Fast (table in REPORT_NOTES M6 to fill) |
| Guy 7 gestures: **32% / 58%**, caused by electrode contact (ch 7–8) during POINT/PEACE | |

## 5. Where things stand (24 Nov)

- Guy: all his phone models were deleted (recordings kept). Plan in progress: a new **5-gesture**
  full recording (+ calibration), then a new **7-gesture** recording, armband snug (ch 7–8 contact).
  With 0.10.0 these are separate lineages. 0.10.1 puts **Record a new model** first while `guy`
  (the bundled PC model) is the only one. Watch the contact warning while recording.
- Tomer: working models from 15 Nov and later.

## 6. Open items / proposals waiting for the user

1. **Contact check**: built in 0.10.1, to verify on hardware (Guy's 7-gesture recording). Open:
   slow drift (PEACE ch 7) isn't caught; the thresholds may need tuning from what the phone shows.
2. **Wrist-follows-effort questions** (asked, unanswered): speed vs angle; an explicit gentle/strong
   calibration; a dead zone; separate left/right baselines.
3. **Other open questions:** calibrations create new models — update instead / clean old ones?;
   open newest vs last-used model; user-chosen gesture → action mapping (e.g. PEACE → a preset);
   remember last person; work with the screen off (foreground service); Hebrew UI.
4. Fill the **M6 table** (Groups 4 vs Fast 3 @200 vs Fast 3 @100: accuracy + median reaction).
5. Confirm old hand Finger 1 = index.
6. Ideas from earlier (not requested now): data augmentation for armband shift; "that was wrong"
   correction logging; auto-reconnect; vibration/sound cues during recording.

## 7. Files and environment

- **Session files** from the phone (recordings, checks, model JSONs) are in
  `files_for_phone/tools/out/checks/` (git-ignored: personal data). Chat attachments do **not**
  arrive as files: the user copies files to `/home/guyka/` (next to the APKs) or into that folder.
  (`find -xdev /` misses `/home/guyka`: search there directly.)
- **New hand's private repo** (Haifa3D/Hand-Controller-System, from a zip): `~/ext/haifa3d/private/`.
  Public Haifa3D repos (old hand protocol, `Protocol.md`): `~/ext/haifa3d/haifa3d-hand-app`,
  `hand-electronic-design`. Never modify; never copy into this repo.
- PC tools (`files_for_phone/tools/`, venv `.venv`, Python 3.10.11, TF 2.12, numpy 1.23.5):
  `_env.py` must be imported before numpy (this Xeon breaks OpenBLAS). `analyze_check.py`,
  `bench.py`, exporters. Not in git: `models/feature_extractor.tflite` (`export_cnn.py`),
  `models/train_*.bin` (`export_train_features.py`) — both are needed for the APK build.
- Android SDK `~/Android/Sdk`; Gradle wrapper in `files_for_phone/android`.
- Known risks: the armband WiFi uses MindRove's default password; both hands accept BLE commands
  from any device; the new hand's manager protocol has no authentication of its own.
