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
