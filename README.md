<p align="center">
  <img src="reports/project_B/figures/icon.png" width="110" alt="Yad icon">
</p>

<h1 align="center">Project Yad · MyoHand</h1>

<p align="center">
  Move a prosthetic hand with your own forearm muscles.<br>
  An EMG armband reads them, a model learns your gestures, and a 3D-printed Haifa3D hand follows.
</p>

<p align="center">
  Technion – Faculty of Electrical &amp; Computer Engineering · Control Robotics and Machine Learning Lab<br>
  Guy Katabi · Tomer Ohayon · supervised by Koby Kohai
</p>

---

## Two projects, one system

| | **Project A** – the first system | **Project B** – everything on a phone |
|---|---|---|
| Processor | Raspberry Pi 5, with a screen and keyboard | An Android phone (Galaxy S23 FE) |
| Code | [`files_for_pi/`](files_for_pi), [`training_data/`](training_data) (Python) | [`files_for_phone/`](files_for_phone) (Kotlin app + Python tools) |
| Training | On a PC | On the phone: a 3-minute recording, then 1-minute calibrations |
| Accuracy on new data | 46–74% on a later day (98% on a random split) | **88–100%** after recording or calibration |
| Reaction time | 1–2 s | 1.4 s (Fast) / 1.6 s (Steady) |
| Hands | Haifa3D v1 | Haifa3D v1 and the new controller v2 |
| Who can use it | The developers | Anyone: guided app, light/dark, works with the screen off |
| Report | Project A report (MyoHand) | [`reports/project_B/`](reports/project_B) (Hebrew; continues report A) |

Project B continues Project A: same armband, same pretrained network, same idea. It moves
the whole system to a phone, measures accuracy honestly on data the model has never seen,
and adds on-phone training, faster decisions, an electrode-contact check and an app for everyday use.

## How it works

<p align="center"><img src="reports/project_B/figures/fig_system.png" width="760" alt="System diagram"></p>

1. **MindRove armband**: 8 EMG channels at 500 Hz, streamed over its own WiFi.
2. **Filters**: 4.5 Hz high-pass, 50 Hz notch, 100 Hz low-pass.
3. **Windows**: 200 ms (100 samples).
4. **NaviFlame CNN** (pretrained by MindRove, frozen): 1024 features per window, plus two scalars (signal magnitude and asymmetry).
5. **Personal MLP head** (32-16, tanh), trained per person on their own recordings.
6. **Decision rule**: *Steady* (average a group of windows) or *Fast* (decide as soon as 3 windows agree).
7. **Hand**: commands over Bluetooth Low Energy. STOP blocks gestures at once; manual buttons always work.

## Results (Project B)

<p align="center"><img src="reports/project_B/figures/fig_accuracy.png" width="760" alt="Accuracy over the project"></p>

- The phone computes exactly what the Pi did: CNN ≤ 1.1·10⁻⁶ relative error, 0 changed predictions.
- Models from Project A dropped to 46–74% on a later day. A short calibration on the phone brings them back to 88–100%.
- A new user (not a developer) reached **100%** right after their first recording, with no PC involved.
- Full numbers, every experiment and the decisions log are in [`files_for_phone/REPORT_NOTES.md`](files_for_phone/REPORT_NOTES.md).

## Repository layout

```text
Project_Yad/
├── files_for_phone/          Project B
│   ├── android/              the app (Kotlin): core/ = pipeline, tested on a PC; app/ = Android
│   ├── models/               exported models (heads as JSON; the CNN .tflite is built locally)
│   ├── tools/                Python: exporters, golden vectors, offline bench
│   ├── HANDOFF.md            current state, rules, how to build
│   └── REPORT_NOTES.md       all results and decisions
├── reports/project_B/        the Project B report: generator + figures
├── files_for_pi/             Project A: the Raspberry Pi system
├── training_data/            Project A: recording and training scripts, gesture photos
└── assets/                   photos, Pi config
```

## Getting started

### Project B: the phone app

```bash
cd files_for_phone/android
./gradlew :core:test :app:assembleDebug      # JDK 17/21 and the Android SDK
# -> app/build/outputs/apk/debug/app-debug.apk
```

The CNN model isn't committed (19 MB). Create it once with `files_for_phone/tools/export_cnn.py`.
See [`files_for_phone/android/README.md`](files_for_phone/android/README.md) and
[`files_for_phone/tools/README.md`](files_for_phone/tools/README.md).

On the phone: join the armband's WiFi, open **Yad**, pick a person, record your gestures (3 min),
then connect the hand. The in-app guide walks through it.

### Project A: the Raspberry Pi system

```bash
python3 -m venv venvPI && source venvPI/bin/activate
pip install -r requirements.txt
python files_for_pi/main_pi.py               # needs assets/config.json
```

See [`files_for_pi/README.md`](files_for_pi/README.md).

## Branches and versions

- **`phone-app`**: Project B and everything since (this branch).
- **`main`**: the Project A state (April 2026), kept as it was.
- Tag **`v1.0`**: the phone app as verified on hardware (6 Dec 2026).

## Safety and privacy

This drives a real hand, so a misclassification can move it. STOP and manual control are always
available, and gestures act only above a confidence threshold. EMG recordings are personal biometric data:
they stay on the phone and aren't uploaded. Known open points: the armband uses MindRove's default WiFi
password, and both hands accept Bluetooth commands from any device.

## Acknowledgements

- [Haifa3D](https://www.haifa3d.com): the 3D-printed hands and their protocols.
- [MindRove](https://mindrove.com) and [NaviFlame](https://github.com/MindRove/NaviFlame): the armband, SDK and pretrained network.
- L. Olier and R. Savion, *"Driving a robotic arm with a hand-motion sensing system"*: the earlier Technion project that started this line of work.

Authors: Guy Katabi ([@guyk1000-hub](https://github.com/guyk1000-hub)) · Tomer Ohayon ([@tomerohayon77](https://github.com/tomerohayon77))
