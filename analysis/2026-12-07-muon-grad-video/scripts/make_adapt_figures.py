"""Figures of REPORT_PINGPONG.md from the CSVs in data/ and the job logs.

    <venv with matplotlib>/bin/python make_adapt_figures.py --logs <repo>/logs [--data <dir>] [--fig <dir>]

Writes figures/pingpong_{rank,runs,headstart,after,factors,scratch,early}.png (a figure is skipped while its data
is missing). Style as make_overshoot_figures.py. Colours: the reference categorical palette in its
fixed order, one slot per run and the same slot in every figure (control blue, top 1% orange,
half step aqua, top 10% yellow, top 25% magenta, online control green, lengthen-only control
violet, quarter step red); ordered rank bins use
one blue ramp from light to dark. Every series is named in a legend or at its line end. Every
plotted number is in the CSVs or the logs.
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

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                                                          "#6a4ce2", "#ec4647")
RAMP = ("#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e")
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
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
P = "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1"


def zero(ax):
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)


def read_log(*patterns):
    steps, val = {}, {}
    for pattern in patterns:
        for path in sorted(glob.glob(str(Path(args.logs) / pattern))):
            for line in open(path, errors="replace"):
                m = re.search(r"iteration +(\d+)/.*lm loss: ([0-9.E+-]+).*grad norm: ([0-9.]+)", line)
                if m:
                    steps[int(m[1])] = (float(m[2]), float(m[3]))
                m = re.search(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)", line)
                if m:
                    val[int(m[1])] = float(m[2])
    return steps, val


def block_means(xs, ys, width):
    out_x, out_y = [], []
    for i in range(0, len(xs) - width + 1, width):
        out_x.append(sum(xs[i:i + width]) / width)
        out_y.append(sum(ys[i:i + width]) / width)
    return out_x, out_y


def adapt_steps(tag):
    path = DATA / "adapt" / tag / "adapt_steps.csv"
    out = defaultdict(dict)
    if path.exists():
        for r in csv.DictReader(open(path)):
            out[int(r["bin"])][int(r["step"])] = r
    return out


def end_labels(ax, items):
    """Names at the line ends (y, x, text), pushed apart vertically where two ends are close."""
    lo, hi = ax.get_ylim()
    x_lo, x_hi = ax.get_xlim()
    gap = 0.045 * (hi - lo)
    placed = []
    for y, x, text in sorted(items):
        for py, px in placed:
            if abs(x - px) < 0.15 * (x_hi - x_lo) and y - py < gap:
                y = py + gap
        placed.append((y, x))
        ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)


# ------------------------------------------------------------------ slope after / before per rank bin
rank_path = DATA / "rank" / "rank_summary.csv"
if rank_path.exists():
    rows = [r for r in csv.DictReader(open(rank_path)) if r["matrices"] == "all matrices"]
    by_window = defaultdict(dict)
    for r in rows:
        by_window[int(r["window"])][r["bin"]] = r
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for (window, label), color in zip(((60, "step 60"), (450, "step 450"), (1000, "step 1,000"), (1900, "step 1,900")),
                                      (BLUE, ORANGE, AQUA, YELLOW)):
        if window not in by_window:
            continue
        xs = list(range(len(BINS)))
        axes[0].plot(xs, [float(by_window[window][b]["after / before"]) for b in BINS], color=color, marker="o", markersize=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        axes[1].plot(xs, [float(by_window[window][b]["directions uphill after the step"]) for b in BINS], color=color, marker="o", markersize=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
    zero(axes[0])
    axes[0].axhline(-1, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    axes[0].annotate("dashed, -1: the step lands as far beyond\nthe optimum as it started before it;\n0: it lands on the optimum",
                     (0.0, 0.57), fontsize=8.5, color=INK2, va="top")
    axes[0].set_ylim(-1.12, 0.62)
    axes[0].set_title("Slope of the loss after the step / before it")
    axes[1].axhline(0.5, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Share of directions uphill after the step")
    for ax in axes:
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels(BINS, rotation=30, ha="right")
        ax.set_xlabel("rank of the direction in Muon's momentum (largest first)")
    axes[1].legend(loc="lower left", title="baseline run, 12 steps from")
    fig.tight_layout()
    fig.savefig(FIG / "pingpong_rank.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ runs from step 1,000
RUNS = (
    ("top 1% x 0.25", ORANGE, (f"{P}-spec-damp0.01x0.25-gradstat-gdp2-max1300-from1000-*.log",)),
    ("whole step x 0.5", AQUA, (f"{P}-gradstat-gdp2-max1300-from1000-muonx0.5-*.log", f"{P}-gradstat-gdp2-max2000-from1000-muonx0.5-*.log")),
    ("top 10% x 0.25", YELLOW, (f"{P}-spec-damp0.1x0.25-gradstat-gdp2-max1300-from1000-*.log",)),
    ("top 25% x 0.25", MAGENTA, (f"{P}-spec-damp0.25x0.25-gradstat-gdp2-max1300-from1000-*.log", f"{P}-spec-damp0.25x0.25-gradstat-gdp2-max2000-from1000-*.log")),
    ("online control", GREEN, (f"{P}-spec-adapt0.05x0.1-gradstat-gdp2-max*-from1000-*.log",)),
    ("whole step x 0.25", RED, (f"{P}-gradstat-gdp2-max1300-from1000-muonx0.25-*.log",)),
)
base, base_val = read_log(f"{P}-gradstat-gdp2-max2000-[0-9]*.log", f"{P}-gradstat-gdp2-max2400-[0-9]*.log")
# the control restarted from step 1,000 reproduces the baseline; it has the validations at 1,100-1,300
base_val.update(read_log(f"{P}-gradstat-gdp2-max1300-from1000-ctl-*.log")[1])
logs = [(label, color, read_log(*patterns)) for label, color, patterns in RUNS]
if base and any(steps for _, _, (steps, _) in logs):
    last = max(max(steps) for _, _, (steps, _) in logs if steps)
    last = min(last, max(base))
    width = 10 if last <= 1300 else 20
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.4), sharex=True)
    ends = []
    for label, color, (steps, _) in logs:
        xs = [s for s in range(1001, last + 1) if s in steps and s in base]
        if not xs:
            continue
        x, y = block_means(xs, [steps[s][0] - base[s][0] for s in xs], width)
        axes[0].plot(x, y, color=color)
        ends.append((y[-1], x[-1], label))
        x, y = block_means(xs, [steps[s][1] for s in xs], width)
        axes[1].plot(x, y, color=color, label=label)
    xs = [s for s in range(1001, last + 1) if s in base]
    x, y = block_means(xs, [base[s][1] for s in xs], width)
    axes[1].plot(x, y, color=BLUE, label="unchanged Muon (control)")
    zero(axes[0])
    axes[0].set_title(f"Training loss minus the control's on the same batches ({width}-step means)")
    axes[0].set_xlim(1000, last + 0.21 * (last - 1000))
    end_labels(axes[0], ends)
    axes[1].set_title(f"Gradient norm ({width}-step means)")
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("step (all runs restart from the same step-1,000 checkpoint)")
    axes[1].legend(loc="lower center", fontsize=9, ncol=4)
    fig.tight_layout()
    fig.savefig(FIG / "pingpong_runs.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ the lead in baseline steps
head_path = DATA / "to2000" / "headstart.csv"          # written by headstart.py
if head_path.exists():
    head = defaultdict(list)
    for r in csv.DictReader(open(head_path)):
        if r["head_start_steps"]:
            head[r["run"]].append(((int(r["first_step"]) + int(r["last_step"])) / 2, float(r["head_start_steps"])))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for label, color, _ in logs:
        pts = head.get(label, [])
        if pts:
            ax.plot([x for x, _ in pts], [y for _, y in pts], color=color, marker="o", markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1, label=label)
    ax.set_ylim(0, None)
    ax.set_xlim(1000, None)
    ax.set_xlabel("step (middle of a 50- or 100-step range)")
    ax.set_title("Head start: how many steps later the baseline's training loss\nreaches the level the run has now")
    ax.legend(loc="lower right", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "pingpong_headstart.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ per rank at step 1,900: do the shortened runs still reverse?
AFTER = (("unchanged Muon (baseline)", BLUE, DATA / "rank"), ("whole step x 0.5", AQUA, DATA / "to2000" / "half"),
         ("top 25% x 0.25", MAGENTA, DATA / "to2000" / "damp25"), ("online control", GREEN, DATA / "to2000" / "adapt"))
if all((d / "rank_summary.csv").exists() for _, _, d in AFTER):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3))
    xs = list(range(len(BINS)))
    for label, color, d in AFTER:
        rows = {r["bin"]: r for r in csv.DictReader(open(d / "rank_summary.csv"))
                if r["matrices"] == "all matrices" and r["window"] == "1900"}
        axes[0].plot(xs, [float(rows[b]["after / before"]) for b in BINS], color=color, marker="o", markersize=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.2, label=label)
        axes[1].plot(xs, [float(rows[b]["before (cross-fit)"]) for b in BINS], color=color, marker="o", markersize=6,
                     markeredgecolor=SURFACE, markeredgewidth=1.2)
    zero(axes[0])
    axes[0].axhline(-1, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    axes[0].set_ylim(-1.12, 0.3)
    axes[0].set_title("Slope after the step / before it, steps 1,900-1,911")
    axes[1].set_yscale("log")
    axes[1].set_title("Slope before the step (1e-4 loss per full step)")
    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(BINS, rotation=30, ha="right")
        ax.set_xlabel("rank of the direction in Muon's momentum (largest first)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "pingpong_after.png", dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ the controller's step factors
for tags, name, title in ((("to2400", "to2000", "from1000"), "pingpong_factors.png", "on from step 1,000"),
                          (("scratch",), "pingpong_scratch.png", "on from step 0")):
    data = next((d for d in map(adapt_steps, tags) if d), None)   # the longest log that exists
    if not data:
        continue
    steps = sorted(data[0])
    width = 5 if len(steps) <= 400 else 10 if len(steps) <= 700 else 20
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.4), sharex=True)
    ends1 = []
    labels0 = []
    for b, color in enumerate(RAMP):
        x, y = block_means(steps, [float(data[b][s]["factor"]) for s in steps], width)
        axes[0].plot(x, y, color=color)
        labels0.append((y[-1], x[-1], BINS[b]))
        num, den = [float(data[b][s]["after"]) for s in steps], [float(data[b][s]["abs_after"]) for s in steps]
        xr, n_ = block_means(steps, num, 2 * width)
        _, d_ = block_means(steps, den, 2 * width)
        yr = [a / d if d else float("nan") for a, d in zip(n_, d_)]
        axes[1].plot(xr, yr, color=color)
        ends1.append((yr[-1], xr[-1], BINS[b]))
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.08, 1.15)
    axes[0].set_yticks([0.1, 0.2, 0.5, 1.0])
    axes[0].set_yticklabels(["0.1", "0.2", "0.5", "1"])
    axes[0].set_title(f"Step factor per rank bin (online control {title}; mean over all matrices)")
    span = steps[-1] - steps[0]
    axes[0].set_xlim(steps[0], steps[-1] + 0.14 * span)
    groups = []                                    # lines that end within 4% of each other share a label
    for y, x_end, text in sorted(labels0):
        if groups and y / groups[-1][3] < 1.04:
            groups[-1][2].append(text)
            groups[-1][3] = y
        else:
            groups.append([y, x_end, [text], y])
    y_text = 0.0
    for y, x_end, names, _ in groups:
        text = names[0]
        if len(names) > 1:
            upper = names[-1].replace("to ", "").split("-")[-1]
            text = {"rank 1": f"top {upper}", "to 1%": f"to {upper}"}.get(names[0], f"{names[0].split('-')[0]}-{upper}")
        y_text = max(y, y_text * 1.12)             # labels at least 12% apart on the log axis
        axes[0].annotate(text, (x_end, y_text), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK2)
    zero(axes[1])
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].set_title("Net slope after the step / sum of absolute slopes (below 0: the step went too far)")
    axes[1].set_xlim(steps[0], steps[-1] + 0.14 * span)
    axes[1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)

# ------------------------------------------------------------------ control from step 0 against the baseline
EARLY = (
    ("online control from step 0 (factors 0.1 to 1)", GREEN, (f"{P}-spec-adapt0.05x0.1-gradstat-gdp2-max1000-[0-9]*.log",)),
    ("lengthen only (factors 1 to 2)", VIOLET, (f"{P}-spec-adapt0.05x1to2-gradstat-gdp2-max400-[0-9]*.log",)),
)
early = [(label, color, read_log(*patterns)) for label, color, patterns in EARLY]
if base and any(steps for _, _, (steps, _) in early):
    last = max(max(steps) for _, _, (steps, _) in early if steps)
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7.4), sharex=True)
    ends = []
    for label, color, (steps, _) in early:
        xs = [s for s in range(1, last + 1) if s in steps and s in base]
        if not xs:
            continue
        x, y = block_means(xs, [steps[s][0] - base[s][0] for s in xs], 10)
        axes[0].plot(x, y, color=color)
        ends.append((y[-1], x[-1], label.split(" (")[0]))
        x, y = block_means(xs, [steps[s][1] for s in xs], 10)
        axes[1].plot(x, y, color=color, label=label)
    xs = [s for s in range(1, last + 1) if s in base]
    x, y = block_means(xs, [base[s][1] for s in xs], 10)
    axes[1].plot(x, y, color=BLUE, label="unchanged Muon (baseline)")
    zero(axes[0])
    axes[0].axvline(57, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
    axes[0].annotate("step 57: the largest directions\nstart to reverse", (57, 0), xytext=(6, 28), textcoords="offset points",
                     fontsize=8.5, color=INK2, va="bottom")
    axes[0].set_title("Training loss minus the baseline's on the same batches (10-step means)")
    axes[0].set_xlim(0, last + 0.2 * last)
    end_labels(axes[0], ends)
    axes[1].set_title("Gradient norm (10-step means)")
    axes[1].set_ylim(0, None)
    axes[1].set_xlabel("step (learning rate warms up linearly until step 500)")
    axes[1].legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "pingpong_early.png", dpi=160)
    plt.close(fig)
