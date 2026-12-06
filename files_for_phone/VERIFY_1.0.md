# Verification session for v1.0 (Phase 1)

App: **0.10.1** (`~/ProjectYad-0.10.1.apk`). Freeze: no new features until this is done; only
fixes for what fails here. Fill the "Result" column from the phone, then send this file (or a photo of
it) plus the files from Downloads (`rec_*`, `yad_check_*`, `yad_model_*`) copied to `/home/guyka/`.

About 60 min with both hands. Parts are independent: skip what isn't at hand and mark it "not done".

## A. Guy, new 5-gesture model (15 min)

| # | Do | Read off the phone | Result |
|---|---|---|---|
| A1 | Install 0.10.1. Welcome → Guy. | Home step 2 says "Using your original model…" with **Record a new model** | |
| A2 | Armband snug, switch on, phone on its WiFi, Home → Connect. Rest the arm. | Step 1 green; 8 bars, all blue | |
| A3 | Lift one electrode off the skin for ~3 s. | Its bar turns red + "Channel N lost contact" within ~1 s; clears when put back | |
| A4 | Train → leave the name empty → New model, finger switch **off** → follow the prompts (~3 min). | Any contact warning during recording? (which gesture) | |
| A5 | When it ends. | Name dialog appears → type `dec5` → Save & train | |
| A6 | Wait for training. | "Learned your gestures"; any "⚠ Left out N windows…" (N, gestures) | |
| A7 | Without tapping anything. | Armband reconnected by itself (step 1 green)? | |
| A8 | Train → Check (35 s). | **%** and **reaction time** | |
| A9 | Train → Quick calibration, Calibrate: `dec5` → name `dec5cal` → Check. | Calibration's "scored X% on this calibration" (engineering view: training status) and the check **%** | |

## B. Reaction-time table, M6 (10 min, same person, armband not moved)

Engineering view → Sensitivity. Before each row set the mode, then Train → Check (user view) or the
guided check (engineering view).

| Mode | Windows | Hop | Accuracy % | Median reaction (ms) |
|---|---|---|---|---|
| Groups | 4 | 200 ms | | |
| Fast | 3 | 200 ms | | |
| Fast | 3 | 100 ms | | |

With Fast @ 100 ms also read "delay behind live" in the armband section (should stay < 500 ms): ______

## C. Fast-mode fix (2 min, no hand needed)

| # | Do | Expect | Result |
|---|---|---|---|
| C1 | Settings → Fast. Make a fist until the live card shows CLOSE. | simulated hand: closed | |
| C2 | Hand tab → OPEN button. | simulated hand: open | |
| C3 | Fist again. | simulated hand: **closed** again (0.10.0 stayed open) | |

## D. Old hand (Haifa3D v1) (15 min)

| # | Do | Read | Result |
|---|---|---|---|
| D1 | Hand tab → Old hand → Connect hand. | "connected", battery % | |
| D2 | POINT button. | Which finger stays up? (**index** expected; else tell me which) | |
| D3 | PEACE button. | Index + middle up? | |
| D4 | Read presets; trigger one. | Presets listed; the hand runs it | |
| D5 | Hold-to-move one finger (live control). | Moves while held, stops on release | |
| D6 | Settings → Wrist follows effort on. LEFT gesture gently, then hard. | Turns slow vs fast; Home shows effort % | |
| D7 | Gestures with the armband: fist / open / left / right. | Hand follows; STOP blocks; RESUME | |

## E. New hand (controller v2) (10 min, hand on **USB power**)

| # | Do | Read | Result |
|---|---|---|---|
| E1 | Hand tab → New hand → Connect hand → then power the hand on. | "connected" | |
| E2 | OPEN / CLOSE / STOP buttons. | Moves; STOP stops mid-way | |
| E3 | POINT / PEACE. | Pose right? | |
| E4 | A finger slider to 50%. | That finger half-way | |
| E5 | Gestures with the armband: fist / open. | Hand follows | |

## F. Optional: Guy 7 gestures (10 min)

Train → New model, finger switch **on**, armband snug, name `dec7` → Check.
Read: contact warnings during POINT/PEACE, "Left out N windows (…)", check **%** per gesture.

## G. For the report

- Third user's 100%: right after recording, or a later day? ______
- Tomer: newest model still in use? last check %: ______
