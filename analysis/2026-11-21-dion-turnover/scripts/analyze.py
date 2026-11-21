"""0.8B Dion subspace-turnover runs (WORKLOG §13): tabulate losses and subspace diagnostics, plot.

    python scripts/analyze.py        # needs matplotlib + numpy; reads local files only (no W&B)

Inputs: per run <RUN_ROOT>/<run>/logs/{train_time.jsonl, dion_diag.jsonl} and the Slurm log
logs/*-<job>.log (validation, MTP loss, step time); the October runs (A Muon, B Dion r=1, C Dion
r=1/4 x2, G Dion r=1/4) from ../2026-10-30-spectral-weighting/data/{runs,summary}.csv.
Writes data/{runs,diag,summary}.csv and figures/{loss_vs_muon,loss_gap,diagnostics,diag_by_module}.png.
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
OLD = REPO / "analysis/2026-10-30-spectral-weighting/data"
RUN_ROOT = Path("/capstor/scratch/cscs/yqin/mbcscs/runs")
BASE = "train-q35-0.8b-gbs512to2560-sl4096-dion-zero1-r0.25-"
# label, run-name middle, Slurm job, colour (reference palette, categorical slots 1-4 in order)
RUNS = [
    ("C′ Dion r=1/4 ×2", "x2-gdp2-max500-diag", 5415381, "#2a78d6"),
    ("random 1/2", "x2-rand0.5-gdp2-max500-diag", 5415387, "#eb6834"),
    ("drain 0.5", "x2-drain0.5-gdp2-max500-diag", 5415382, "#1baf7a"),
    ("drain 1.0", "x2-drain1.0-gdp2-max500-diag", 5415386, "#eda100"),
]
OLD_RUNS = {"A Muon (Newton-Schulz)": "A Muon", "B Dion r=1": "B Dion r=1",
            "C Dion r=1/4 x2": "C Dion r=1/4 ×2 (Oct.)", "G Dion r=1/4": "G Dion r=1/4"}
STEPS = (25, 50, 100, 200, 300, 400, 500)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "legend.frameon": False, "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                     "lines.linewidth": 2})
(HERE / "data").mkdir(exist_ok=True)
(HERE / "figures").mkdir(exist_ok=True)

ITER_RE = re.compile(r"iteration +(\d+)/ +\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?"
                     r"lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+)")
VAL_RE = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def mean10(series: dict, step: int) -> float:
    vals = [series[s] for s in range(step - 9, step + 1) if s in series]
    return sum(vals) / len(vals) if vals else float("nan")


# ---------------------------------------------------------------- new runs
runs, diag_rows, summary = {}, [], []
for label, mid, job, _ in RUNS:
    rdir = RUN_ROOT / (BASE + mid) / "logs"
    lm, wait = {}, {}
    for line in open(rdir / "train_time.jsonl"):
        rec = json.loads(line)
        lm[rec["iter"]] = rec["lm_loss"]
        wait[rec["iter"]] = rec.get("data_wait_max_s", 0.0)
    log = next((REPO / "logs").glob(f"*-{job}.log"))
    mtp, ms, val = {}, {}, {}
    for line in open(log, errors="replace"):
        if m := ITER_RE.search(line):
            s = int(m.group(1))
            ms[s], mtp[s] = float(m.group(2)), float(m.group(4))
        elif (m := VAL_RE.search(line)) and "set" not in line:
            val[int(m.group(1))] = float(m.group(2))
    runs[label] = {"lm": lm, "mtp": mtp}
    diags = [json.loads(line) for line in open(rdir / "dion_diag.jsonl")]
    for d in diags:
        for key in d:
            if key.startswith("dion/overlap_1/"):
                shape = key.split("/")[-1]
                diag_rows.append({"run": label, "step": d["iter"], "shape": shape,
                                  **{k: d.get(f"dion/{k}/{shape}", "") for k in
                                     ("overlap_1", "overlap_k", "served", "top_r")}})
    last = diags[-1]
    summary.append({"run": label, "job": job, "val250": val.get(250), "val500": val.get(500),
                    **{f"lm{s}": mean10(lm, s) for s in STEPS}, "mtp500": mean10(mtp, 500),
                    "step_s": st.median(v for s, v in ms.items() if s >= 20) / 1000,
                    "max_data_wait_s": max(wait.values()),
                    **{f"{k}500": last.get(f"dion/{k}/all") for k in ("overlap_1", "overlap_k", "served", "top_r")}})

# ---------------------------------------------------------------- October runs
old_lm, old_mtp = {}, {}
for row in csv.DictReader(open(OLD / "runs.csv")):
    if row["run"] in OLD_RUNS:
        name = OLD_RUNS[row["run"]]
        old_lm.setdefault(name, {})[int(row["step"])] = float(row["lm_loss"])
        if row["mtp_1_loss"]:
            old_mtp.setdefault(name, {})[int(row["step"])] = float(row["mtp_1_loss"])
for row in csv.DictReader(open(OLD / "summary.csv")):
    if row["run"] in OLD_RUNS:
        name = OLD_RUNS[row["run"]]
        summary.append({"run": name, "job": "", "val250": float(row["val250"]), "val500": float(row["val500"]),
                        **{f"lm{s}": mean10(old_lm[name], s) for s in STEPS},
                        "mtp500": mean10(old_mtp.get(name, {}), 500), "step_s": float(row["step_s"]),
                        "max_data_wait_s": "", "overlap_1500": "", "overlap_k500": "", "served500": "", "top_r500": ""})
muon = old_lm["A Muon"]

# ---------------------------------------------------------------- tables
with open(HERE / "data/runs.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "step", "lm_loss", "mtp_1_loss"])
    for label, r in runs.items():
        for s in sorted(r["lm"]):
            w.writerow([label, s, r["lm"][s], r["mtp"].get(s, "")])
with open(HERE / "data/diag.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(diag_rows[0]))
    w.writeheader()
    w.writerows(diag_rows)
with open(HERE / "data/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
for row in summary:
    print(f"{row['run']:24s} val250 {row['val250']:.3f} val500 {row['val500']:.4f} "
          + " ".join(f"lm{s} {row[f'lm{s}']:.3f}" for s in STEPS) + f" mtp500 {row['mtp500']:.3f} step {row['step_s']:.2f}s")

# ---------------------------------------------------------------- figures
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.axhline(0, color=INK2, linewidth=1)
ax.text(497, 0.012, "A Muon", color=INK2, ha="right", va="bottom", fontsize=9)
ends = []
for label, _, _, colour in RUNS:
    xs = list(range(10, 501))
    gap = [mean10(runs[label]["lm"], s) - mean10(muon, s) for s in xs]
    ax.plot(xs, gap, color=colour, label=label)
    ends.append([gap[-1], gap[-1], label])
ends.sort()  # end labels: keep >= 0.07 apart (data units), in the order of the lines
for i in range(1, len(ends)):
    ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.07)
for value, y, label in ends:
    ax.annotate(f"{label}  {value:+.2f}", (500, value), xytext=(503, y), textcoords="data",
                color=INK, fontsize=9, va="center", annotation_clip=False)
ax.set_ylim(-0.6, 1.2)
ax.set_xlim(10, 500)
ax.set_xlabel("step")
ax.set_ylabel("train LM loss − Muon (10-step mean)")
ax.set_title("Forcing subspace turnover does not close Dion's gap to Muon")
ax.legend(loc="upper left", fontsize=9)
fig.subplots_adjust(right=0.78)
fig.savefig(HERE / "figures/loss_vs_muon.png", dpi=150)

fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), sharex=True)
panels = [("overlap_1", "overlap with the previous step"), ("overlap_k", "overlap with 25 steps earlier"),
          ("served", "share of the buffer the step sees"), ("top_r", "best possible rank-r share")]
for ax, (key, title) in zip(axes.flat, panels):
    for label, _, _, colour in RUNS:
        pts = [(r["step"], float(r[key])) for r in diag_rows if r["run"] == label and r["shape"] == "all" and r[key] != ""]
        ax.plot(*zip(*pts), color=colour, label=label, marker="o", markersize=4)
    ax.set_title(title)
    ax.set_ylim(0, 1)
for ax in axes[1]:
    ax.set_xlabel("step")
axes[0][0].legend(loc="lower left", fontsize=9)
fig.suptitle("Dion r=1/4 subspace diagnostics (means over matrices)", fontweight="bold")
fig.tight_layout()
fig.savefig(HERE / "figures/diagnostics.png", dpi=150)
# gap to the Daint baseline C′ (the October C, same seed and data, as a reproducibility check)
cprime = runs[RUNS[0][0]]["lm"]
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.axhline(0, color=INK2, linewidth=1)
ax.text(300, -0.025, "C′ Dion r=1/4 ×2 (zero line)", color=INK2, ha="center", va="top", fontsize=9)
xs = list(range(10, 501))
series = [(label, runs[label]["lm"], colour, "-") for label, _, _, colour in RUNS[1:]]
series.append(("C (October, Clariden)", old_lm["C Dion r=1/4 ×2 (Oct.)"], RUNS[0][3], ":"))
ends = []
for label, lm, colour, style in series:
    gap = [mean10(lm, s) - mean10(cprime, s) for s in xs]
    ax.plot(xs, gap, color=colour, linestyle=style, label=label)
    ends.append([gap[-1], gap[-1], label])
ends.sort()
for i in range(1, len(ends)):
    ends[i][1] = max(ends[i][1], ends[i - 1][1] + 0.05)
for value, y, label in ends:
    ax.annotate(f"{label}  {value:+.3f}", (500, value), xytext=(503, y), textcoords="data",
                color=INK, fontsize=9, va="center", annotation_clip=False)
ax.set_xlim(10, 500)
ax.set_ylim(-0.2, 1.0)
ax.set_xlabel("step")
ax.set_ylabel("train LM loss − C′ (10-step mean)")
ax.set_title("Turnover variants against the same-rank baseline C′")
ax.legend(loc="upper left", fontsize=9)
fig.subplots_adjust(right=0.75)
fig.savefig(HERE / "figures/loss_gap.png", dpi=150)

# C′ per module (shape -> module for Qwen3.5-0.8B: hidden 1024, FFN 3584, GDN 16x128 heads,
# attention 8x256 q heads + gate, 2x256 kv heads; the MTP layer's matrices share these shapes)
MODULES = [("7168x1024", "MLP fc1"), ("1024x3584", "MLP fc2"), ("8224x1024", "GDN in_proj"),
           ("5120x1024", "attention QKV+gate"), ("1024x2048", "out projections")]
MCOL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharex=True)
for ax, (key, title) in zip(axes, [("overlap_1", "overlap with the previous step"),
                                   ("overlap_k", "overlap with 25 steps earlier"),
                                   ("top_r", "best possible rank-r share")]):
    for (shape, name), colour in zip(MODULES, MCOL):
        pts = [(r["step"], float(r[key])) for r in diag_rows
               if r["run"] == RUNS[0][0] and r["shape"] == shape and r[key] != ""]
        ax.plot(*zip(*pts), color=colour, marker="o", markersize=4, label=f"{name} ({shape})")
    ax.set_title(f"C′: {title}")
    ax.set_ylim(0, 1)
    ax.set_xlabel("step")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(HERE / "figures/diag_by_module.png", dpi=150)
print("wrote", HERE / "data", HERE / "figures")
