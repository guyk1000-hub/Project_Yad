"""Figures for the Project B report. All numbers are from files_for_phone/REPORT_NOTES.md.

Run: python make_figures.py <out_dir>   (needs matplotlib)
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
TEAL, MINT, GREY, AMBER, RED = "#006A60", "#9EF2E4", "#8A9693", "#C98A00", "#C62828"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="white", ec=TEAL, bold=False, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, label=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.2))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=8, color="#333")


# 1. System block diagram (Project B)
fig, ax = plt.subplots(figsize=(9.5, 4.2))
ax.set_xlim(0, 10); ax.set_ylim(0, 4.6); ax.axis("off")
box(ax, 0.1, 1.7, 1.7, 1.1, "MindRove armband\n8 ch EMG, 500 Hz", fc=MINT, bold=True)
ax.add_patch(FancyBboxPatch((2.3, 0.25), 5.2, 4.1, boxstyle="round,pad=0.02,rounding_size=0.12", fc="#F2F8F6", ec=TEAL, lw=1.6))
ax.text(4.9, 4.05, "Android phone (Galaxy S23 FE) - the whole processor", ha="center", fontsize=9.5, fontweight="bold", color=TEAL)
steps = ["Filters\nHP 4.5 / notch 50 / LP 100 Hz", "Windows\n200 ms (100 samples)", "NaviFlame CNN (frozen)\n1024 features + asym, mag",
         "Personal MLP head\n32-16 tanh", "Decision rule\nSteady / Fast"]
for i, t in enumerate(steps):
    y = 3.35 - i * 0.72
    box(ax, 2.6, y, 2.6, 0.56, t, fs=8)
    if i: arrow(ax, 3.9, y + 0.72, 3.9, y + 0.56)
box(ax, 5.5, 2.95, 1.8, 0.95, "Training on the phone\nrecord, calibrate,\nL-BFGS, lineages", fc="white", ec=GREY, fs=8)
box(ax, 5.5, 1.75, 1.8, 0.95, "App: user view, STOP,\nguided check,\ncontact check", fc="white", ec=GREY, fs=8)
arrow(ax, 5.5, 3.2, 5.2, 1.75)
arrow(ax, 1.8, 2.25, 2.6, 3.6)
ax.text(1.05, 3.15, "WiFi / UDP", fontsize=8, color="#333")
box(ax, 8.1, 1.55, 1.8, 0.95, "Old hand\nHaifa3D v1\n(wrist + 4 fingers)", fc=MINT, fs=8)
box(ax, 8.1, 0.3, 1.8, 0.95, "New hand\ncontroller v2\n(4 fingers)", fc=MINT, fs=8)
arrow(ax, 5.2, 0.85, 8.1, 1.9)
arrow(ax, 5.2, 0.7, 8.1, 0.75)
ax.text(7.75, 1.25, "BLE", fontsize=8, color="#333")
save(fig, "fig_system")

# 2. Validation: random split vs honest
fig, ax = plt.subplots(figsize=(6.4, 3.0))
labels = ["Random split\n(Project A)", "Held-out take,\nsame session", "Other session"]
lo = [98, 64, 46]; hi = [99.7, 90, 48]
ax.bar(range(3), hi, color=[GREY, TEAL, RED], width=0.55, alpha=0.35)
ax.bar(range(3), lo, color=[GREY, TEAL, RED], width=0.55)
for i in range(3): ax.text(i, hi[i] + 2, f"{lo[i]}-{hi[i]:g}%", ha="center", fontsize=9)
ax.set_xticks(range(3), labels); ax.set_ylim(0, 110); ax.set_ylabel("Accuracy (%)")
ax.set_title("Model 'tomer': same model, three ways to validate", fontsize=10)
save(fig, "fig_validation")

# 3. Accuracy over the project (guided checks on the phone)
fig, ax = plt.subplots(figsize=(8.2, 3.4))
items = [("Tomer\nPC model\n14 Nov", 74, GREY), ("Tomer\n+ calibration\n15 Nov", 94, TEAL), ("Tomer\nphone model\n15 Nov", 100, TEAL),
         ("Guy\nPC model\n14 Nov", 46, GREY), ("Guy 7 gest.\nbad contact\n22 Nov", 58, RED),
         ("Guy\nnew model\n6 Dec", 88, TEAL), ("Guy\n+ calib. 1", 91, TEAL), ("Guy\n+ calib. 2", 94, TEAL), ("3rd user\nnew model\nDec", 100, TEAL)]
for i, (l, v, c) in enumerate(items):
    ax.bar(i, v, color=c, width=0.62); ax.text(i, v + 2, f"{v}%", ha="center", fontsize=9)
ax.set_xticks(range(len(items)), [l for l, _, _ in items], fontsize=7.5); ax.set_ylim(0, 112); ax.set_ylabel("Guided-check accuracy (%)")
ax.axvline(2.5, color="#ccc", lw=1); ax.axvline(7.5, color="#ccc", lw=1)
save(fig, "fig_accuracy")

# 4. Drift within a session (E-calib2 / E-phone)
fig, ax = plt.subplots(figsize=(6.4, 3.0))
checks = ["17:18", "18:02", "18:05", "18:41"]
series = {"Old PC recording only": [55, 49, 52, None], "Calibration 17:12 only": [98, 68, 74, None],
          "Calib. 17:12 + 17:49": [99, 91, 98, None], "Phone model (rec. 18:36)": [76, 85, 89, 100]}
cols = [GREY, AMBER, TEAL, "#1B7F3B"]
for (n, v), c in zip(series.items(), cols):
    xs = [i for i, y in enumerate(v) if y is not None]; ys = [y for y in v if y is not None]
    ax.plot(xs, ys, "o-", color=c, label=n, lw=1.8)
ax.set_xticks(range(4), checks); ax.set_ylim(40, 105); ax.set_ylabel("Accuracy (%)"); ax.set_xlabel("Guided check (Tomer, 15 Nov)")
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
save(fig, "fig_drift")

# 5. Latency: bench + phone
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.1), gridspec_kw={"width_ratios": [1.5, 1]})
rules = ["Groups of 6\n(Pi, ≥0.7)", "4 agree\n200 ms", "3 agree\n100 ms, ≥0.9", "Sliding avg 2\n50 ms"]
lat = [1.8, 1.4, 1.0, 0.7]; wrong = [0, 0, 2.1, 11.1]
a1.bar(range(4), lat, color=TEAL, width=0.55)
for i in range(4): a1.text(i, lat[i] + 0.05, f"{lat[i]} s", ha="center", fontsize=8.5)
a1b = a1.twinx(); a1b.plot(range(4), wrong, "o--", color=RED); a1b.set_ylabel("Wrong moves / min", color=RED); a1b.spines["top"].set_visible(False)
a1.set_xticks(range(4), rules, fontsize=7.5); a1.set_ylabel("Median latency (s)"); a1.set_title("Offline bench (Tomer, CNN)", fontsize=9.5)
modes = ["Steady\n(groups of 4)", "Fast\n(3 agree, 200 ms)"]
a2.bar([0, 1], [1.6, 1.4], color=[GREY, TEAL], width=0.5)
for i, (l, acc) in enumerate([(1.6, 90), (1.4, 88)]): a2.text(i, l + 0.05, f"{l} s · {acc}%", ha="center", fontsize=8.5)
a2.set_xticks([0, 1], modes, fontsize=8); a2.set_ylim(0, 2.0); a2.set_ylabel("Median reaction (s)"); a2.set_title("On the phone (Guy, 6 Dec)", fontsize=9.5)
save(fig, "fig_latency")

# 6. Fingers: within-recording accuracy, 5 vs 7 gestures
fig, ax = plt.subplots(figsize=(5.6, 2.8))
x = [0, 1, 2]; w = 0.35
ax.bar([i - w / 2 for i in x], [99, 90, 89], w, color=TEAL, label="5 gestures")
ax.bar([i + w / 2 for i in x], [64, 55, 52], w, color=RED, label="7 gestures (+POINT, PEACE)")
ax.set_xticks(x, ["take 1 held out", "take 2", "take 3"]); ax.set_ylim(0, 105); ax.set_ylabel("Accuracy (%)")
ax.legend(fontsize=8, frameon=False); ax.set_title("Guy, 22 Nov: the band lost contact in the finger gestures", fontsize=9.5)
save(fig, "fig_fingers")
print("ok")

# ---- figures added for draft 2 ---------------------------------------------------------------
import struct
import numpy as np
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]

# 7. The gestures (the authors' own photos from training_data/gestures_tomer)
# g6.PNG is a thumbs-up, not our PEACE (index + middle finger): no photo of PEACE yet.
names = ["REST", "CLOSE (fist)", "OPEN", "RIGHT (wrist)", "LEFT (wrist)", "POINT"]
files = ["g0.png", "g1.png", "g2.png", "g3.png", "g4.png", "g5.PNG"]
fig, axs = plt.subplots(1, 6, figsize=(11, 2.8))
for ax, n, f in zip(axs, names, files):
    img = plt.imread(REPO / "training_data/gestures_tomer" / f)
    h, w = img.shape[:2]; s = min(h, w)                      # centre square crop
    ax.imshow(img[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]); ax.axis("off")
    ax.set_title(n, fontsize=9, color=TEAL if n != "POINT" else AMBER)
save(fig, "fig_gestures")

# 8. The armband on the arm (photo from assets/)
img = plt.imread(REPO / "assets/ARB_position.jpg")
fig, ax = plt.subplots(figsize=(3.6, 3.8)); ax.imshow(img); ax.axis("off"); save(fig, "fig_armband")

# 9. Real filtered EMG, one window per gesture (Project A's recording 'tomer', bundled in the app)
b = (REPO / "files_for_phone/models/replay_tomer.bin").read_bytes()
n, ch, ln = struct.unpack_from("<iii", b, 8)
labels = np.frombuffer(b, "<i4", n, 20)
wins = np.frombuffer(b, "<f4", n * ch * ln, 20 + 4 * n).reshape(n, ch, ln)
fig, axs = plt.subplots(1, 5, figsize=(11, 3.2), sharey=True)
for g, ax in enumerate(axs):
    idx = np.where(labels == g)[0]; w = wins[idx[len(idx) // 2]]
    for c in range(8):
        ax.plot(np.arange(ln) * 2, w[c] / 60 + c, color=TEAL if c % 2 == 0 else "#4A635F", lw=0.8)
    ax.set_title(names[g], fontsize=9); ax.set_xlabel("ms"); ax.set_yticks(range(8), [f"ch {c+1}" for c in range(8)])
axs[0].set_ylabel("channel (scaled)")
save(fig, "fig_emg")

# 10. Groups vs Fast on one gesture change (illustration with a simple probability trace)
t = np.arange(0, 3.0, 0.2)
p_close = np.clip((t - 0.6) / 0.6, 0, 1) * 0.92 + 0.04
fig, ax = plt.subplots(figsize=(8.2, 2.7))
ax.step(t, p_close, where="post", color=TEAL, lw=2, label="P(CLOSE) per 200 ms window")
ax.axhline(0.7, color=GREY, ls="--", lw=1); ax.text(2.85, 0.72, "threshold", fontsize=8, color=GREY, ha="right")
ax.axvline(0.4, color="#333", lw=1); ax.text(0.42, 1.02, "cue: make a fist", fontsize=8)
for k in range(0, 16, 4): ax.axvspan(k * 0.2, k * 0.2 + 0.8, color=GREY, alpha=0.06 if (k // 4) % 2 else 0.14)
ax.annotate("Steady: decides at the end\nof the group (avg ≥ 0.7)", (2.4, 0.95), (2.35, 0.25), fontsize=8, arrowprops=dict(arrowstyle="->"))
ax.annotate("Fast: 3 windows\nin a row ≥ 0.7", (1.8, 0.95), (1.3, 0.3), fontsize=8, arrowprops=dict(arrowstyle="->", color=RED), color=RED)
ax.set_xlabel("time (s)"); ax.set_ylabel("probability"); ax.set_ylim(0, 1.12); ax.legend(fontsize=8, frameon=False, loc="lower right")
save(fig, "fig_rules")

# 11. Contact check: per-channel RMS in one of Guy's POINT windows (levels from REPORT_NOTES E-fingers)
rms = [240, 230, 250, 245, 235, 240, 250, 3000]
fig, ax = plt.subplots(figsize=(6.2, 2.9))
ax.bar(range(1, 9), rms, color=[TEAL] * 7 + [RED]); ax.set_yscale("log"); ax.set_ylim(20, 10000)
med = 242.5
ax.axhline(8 * med, color=AMBER, ls="--", lw=1.2); ax.text(0.6, 8 * med * 1.12, "8 × median channel", fontsize=8, color=AMBER)
ax.axhline(500, color=GREY, ls=":", lw=1.2); ax.text(0.6, 530, "500 µV floor", fontsize=8, color=GREY)
ax.set_xticks(range(1, 9), [f"ch {c}" for c in range(1, 9)]); ax.set_ylabel("RMS (µV, log)")
ax.set_title("A loose electrode: one channel far above the others", fontsize=9.5)
save(fig, "fig_contact")

# 12. Model lineages
fig, ax = plt.subplots(figsize=(8.6, 2.9)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
box(ax, 0.1, 2.0, 1.9, 0.8, "Full recording\n3 rounds, 3 min", fc=MINT, fs=8)
box(ax, 2.6, 2.0, 1.9, 0.8, "Model 'morning'\n= recording 1", fs=8)
box(ax, 2.6, 0.5, 1.9, 0.8, "Calibration\n1 round, 1 min", fc=MINT, fs=8)
box(ax, 5.1, 2.0, 2.1, 0.8, "Model 'morning2'\n= recording 1 + calib.", fs=8)
box(ax, 5.1, 0.5, 2.1, 0.8, "Calibration 2", fc=MINT, fs=8)
box(ax, 7.8, 2.0, 2.1, 0.8, "Model 'morning3'\n= rec. 1 + calib. 1 + 2", fs=8)
arrow(ax, 2.0, 2.4, 2.6, 2.4); arrow(ax, 4.5, 2.4, 5.1, 2.4); arrow(ax, 4.5, 0.9, 5.1, 2.2)
arrow(ax, 7.2, 2.4, 7.8, 2.4); arrow(ax, 7.2, 0.9, 7.8, 2.2)
ax.text(5, 0.05, "One person, one gesture set per lineage. Older models stay; each new one gets a name.", ha="center", fontsize=8, color="#333")
save(fig, "fig_lineage")

# 13. The user view: flow
fig, ax = plt.subplots(figsize=(9.2, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.6); ax.axis("off")
box(ax, 0.1, 0.9, 1.5, 0.8, "Guide\n(first start)", fc=MINT, fs=8)
box(ax, 2.0, 0.9, 1.5, 0.8, "Who is using\nthe hand?", fc=MINT, fs=8)
for i, (t_, d) in enumerate([("Home", "get ready, live\ngesture, STOP"), ("Train", "calibrate, check,\nnew model"),
                              ("Hand", "connect,\nmove tiles"), ("Settings", "theme, response,\nhelp")]):
    box(ax, 4.0 + i * 1.5, 0.75, 1.35, 1.1, f"{t_}\n{d}", fs=7.5)
arrow(ax, 1.6, 1.3, 2.0, 1.3); arrow(ax, 3.5, 1.3, 4.0, 1.3)
ax.text(7.0, 2.1, "four tabs (bottom navigation)", ha="center", fontsize=8.5, color=TEAL)
save(fig, "fig_userflow")

# 14. Porting check (golden vectors)
fig, ax = plt.subplots(figsize=(8.6, 2.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 2.4); ax.axis("off")
box(ax, 0.1, 0.8, 2.2, 0.9, "Pi's own Python code\n(filters, CNN, MLP, rule)", fs=8)
box(ax, 3.0, 0.8, 1.9, 0.9, "Golden vectors\ninput → output", fc=MINT, fs=8)
box(ax, 5.6, 0.8, 2.0, 0.9, "Kotlin unit tests\nmust reproduce them", fs=8)
box(ax, 8.2, 0.8, 1.7, 0.9, "Planted bugs\nmust fail the tests", fc="#FFE8C2", ec=AMBER, fs=8)
arrow(ax, 2.3, 1.25, 3.0, 1.25); arrow(ax, 4.9, 1.25, 5.6, 1.25); arrow(ax, 7.6, 1.25, 8.2, 1.25)
save(fig, "fig_golden")

# 15. E-calib2 as a heat map
rows = ["Old PC recording only", "Old + calib 17:12", "Calib 17:12 only", "Old + calib 17:49", "Calib 17:49 only",
        "Calib 17:12 + 17:49", "Old + both calibs"]
vals = np.array([[55, 49, 52], [94, 61, 55], [98, 68, 74], [78, 88, 95], [80, 92, 99], [99, 91, 98], [97, 89, 93]])
fig, ax = plt.subplots(figsize=(6.2, 3.3))
im = ax.imshow(vals, cmap="RdYlGn", vmin=40, vmax=100, aspect="auto")
for i in range(vals.shape[0]):
    for j in range(3): ax.text(j, i, f"{vals[i, j]}%", ha="center", va="center", fontsize=8.5, fontweight="bold" if i == 5 else "normal")
ax.set_xticks(range(3), ["check 17:18", "check 18:02", "check 18:05"]); ax.set_yticks(range(len(rows)), rows, fontsize=8)
ax.set_title("Tomer, 15 Nov: what to train on (accuracy per check)", fontsize=9.5)
ax.spines[:].set_visible(False)
save(fig, "fig_calib2")

# 16. Haifa3D's own app (motivation): public repo haifa3d-hand-app/doc
try:
    img = plt.imread(Path.home() / "ext/haifa3d/haifa3d-hand-app/doc/screenshot_livecontrol.png")
    fig, ax = plt.subplots(figsize=(2.6, 4.4)); ax.imshow(img); ax.axis("off"); save(fig, "fig_haifa_app")
except FileNotFoundError:
    pass
print("ok2")
