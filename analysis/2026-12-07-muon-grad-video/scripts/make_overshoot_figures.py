"""Figures of REPORT_OVERSHOOT.md from the CSVs in data/ and the job logs.

    <venv with matplotlib>/bin/python make_overshoot_figures.py --logs <repo>/logs [--data <dir>] [--fig <dir>]

Writes figures/overshoot_{onset,slopes,runs}.png. Colours and style as make_figures.py: the
first three slots of the reference categorical palette in their fixed order (blue, orange, aqua);
every series is named in a legend. Every plotted number is in the CSVs or the logs.
"""
import argparse
import csv
import glob
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True)
ap.add_argument("--data", default=str(HERE / "data"))
ap.add_argument("--fig", default=str(HERE / "figures"))
args = ap.parse_args()
DATA, FIG = Path(args.data), Path(args.fig)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "legend.frameon": False, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
})
MARK = dict(marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, linestyle="none")


def steps_csv(path):
    out = {}
    if Path(path).exists():
        for r in csv.DictReader(open(path)):
            if r["group"] == "all":
                out[int(r["step"])] = r
    return out


def series(rows, key, lo, hi):
    xs, ys = [], []
    for s in range(lo, hi + 1):
        if s in rows and rows[s].get(key) not in ("", "nan", None):
            xs.append(s)
            ys.append(float(rows[s][key]))
    return xs, ys


def zero(ax):
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)


# ------------------------------------------------------------------ onset of the flip (baseline run)
base = steps_csv(DATA / "gradstat_steps.csv")
if base:
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 7.6), sharex=True)
    lo, hi = 20, 140
    ax = axes[0]
    ax.plot(*series(base, "cos_l1", lo, hi), color=BLUE, label="with the gradient 1 step earlier")
    ax.plot(*series(base, "cos_l2", lo, hi), color=ORANGE, label="2 steps earlier")
    zero(ax)
    ax.set_ylim(-1, 1)
    ax.set_title("Cosine of the synced gradient with earlier gradients")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36))
    ax = axes[1]
    ax.plot(*series(base, "cos_gm", lo, hi), color=BLUE)
    zero(ax)
    ax.set_ylim(-1, 1)
    ax.set_title("Cosine of the synced gradient with the momentum before the step")
    ax = axes[2]
    ax.plot(*series(base, "mm_over_gg", lo, hi), color=BLUE)
    ax.axhline(0.0256, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(hi, 0.0256, "unrelated gradients: 0.026 ", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set_yscale("log")
    ax.set_yticks([0.03, 0.1, 0.3])
    ax.set_yticklabels(["0.03", "0.1", "0.3"])
    ax.minorticks_off()
    ax.set_title("Momentum energy / gradient energy")
    ax.set_xlabel("training step (the learning rate rises linearly: 1.2e-5 at step 20, 8.4e-5 at step 140)")
    for ax in axes:
        ax.axvline(57, color=INK2, linewidth=1, linestyle=(0, (2, 3)))
    axes[0].text(58, 0.2, "step 57: first negative cosine", color=INK2, fontsize=9, va="center")
    fig.tight_layout()
    fig.savefig(FIG / "overshoot_onset.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ slopes before / after, by band
acc = defaultdict(lambda: defaultdict(float))
for path in glob.glob(str(DATA / "progress" / "progress_w*_p*.csv")):
    for r in csv.DictReader(open(path)):
        k = float(r["lr"]) * float(r["scale"])
        a = acc[(int(r["window"]), r["group"])]
        for q in ("left", "xleft", "right"):
            a[q] += k * float(r[q]) / 40 * 1e4
if acc:
    bands = ("top 1%", "1-10%", "10-50%", "50-100%")
    windows = sorted({w for w, _ in acc})
    fig, axes = plt.subplots(1, len(bands), figsize=(11.5, 4.2))
    for ax, b in zip(axes, bands):
        x = range(len(windows))
        before = [acc[(w, b)]["xleft"] for w in windows]
        after = [acc[(w, b)]["right"] for w in windows]
        ax.bar([i - 0.2 for i in x], before, width=0.36, color=BLUE, label="slope before the step (update from one datacenter, scored on the other)")
        ax.bar([i + 0.2 for i in x], after, width=0.36, color=ORANGE, label="slope after the step (next step's fresh batch)")
        zero(ax)
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{w:,}" for w in windows])
        ax.set_title(b.replace("-", "–"))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("1e-4 loss per step (own scale per panel)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.04, 1.0), ncol=1, fontsize=9.5)
    fig.supxlabel("band of the momentum's singular directions (panel) and first step of the 40-step window (bars)", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(FIG / "overshoot_slopes.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ the three runs from step 1,000
P = "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1"
RUNS = (
    ("ctl", "control", BLUE, f"{P}-gradstat-gdp2-max1300-from1000-ctl-*.log"),
    ("damp", "step × 0.25 along the top 1% of directions", ORANGE, f"{P}-spec-damp0.01x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("half", "Muon's whole step × 0.5", AQUA, f"{P}-gradstat-gdp2-max1300-from1000-muonx0.5-*.log"),
)


def read_log(pattern):
    loss, val = {}, {}
    for path in glob.glob(str(Path(args.logs) / pattern)):
        for line in open(path, errors="replace"):
            m = re.search(r"iteration +(\d+)/.*lm loss: ([0-9.E+-]+) \|", line)
            if m:
                loss[int(m[1])] = float(m[2])
            m = re.search(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)", line)
            if m:
                val[int(m[1])] = float(m[2])
    return loss, val


logs = {tag: read_log(pat) for tag, _, _, pat in RUNS}
stats = {tag: steps_csv(DATA / "from1000" / tag / "gradstat_steps.csv") for tag, _, _, _ in RUNS}
if all(logs[t][0] for t in logs) and all(stats.values()):
    fig, axes = plt.subplots(4, 1, figsize=(8.6, 10.4), sharex=True)
    ctl_loss, ctl_val = logs["ctl"]
    ax = axes[0]
    for tag, label, color, _ in RUNS[1:]:
        loss, val = logs[tag]
        xs = [s for s in range(1001, 1301) if s in loss and s in ctl_loss]
        ax.plot(xs, [loss[s] - ctl_loss[s] for s in xs], color=color, label=label)
        vx = [s for s in sorted(val) if s in ctl_val]
        ax.plot(vx, [val[s] - ctl_val[s] for s in vx], color=color, **MARK)
    zero(ax)
    ax.set_title("Loss minus the control's (lines: training loss on the same batch; dots: validation loss)")
    ax.set_ylim(-0.042, 0.006)
    ax.legend(loc="upper right", ncol=2)
    for ax, key, title in ((axes[1], "g_norm", "Norm of the synced gradient of the Muon matrices"),
                           (axes[2], "cos_l1", "Cosine of the synced gradient with the previous step's"),
                           (axes[3], "cos_ab", "Cosine of the two datacenters' gradients of the same step")):
        for tag, label, color, _ in RUNS:
            ax.plot(*series(stats[tag], key, 1001, 1300), color=color, label=label)
        ax.set_title(title)
    axes[1].set_ylim(bottom=0)
    axes[1].legend(loc="lower right", fontsize=9)
    zero(axes[2])
    axes[2].set_ylim(-1, 0.2)
    axes[3].set_ylim(0, 1)
    axes[3].set_xlabel("training step (all runs start from the baseline's checkpoint of step 1,000)")
    fig.tight_layout()
    fig.savefig(FIG / "overshoot_runs.png", dpi=160)
    plt.close(fig)
print("written:", ", ".join(sorted(p.name for p in FIG.glob("overshoot_*.png"))))
