"""Figures of the gradient-as-video measurement (WORKLOG section 15) from the CSVs in data/.

    <venv with matplotlib>/bin/python make_figures.py [--data <dir>] [--fig <dir>]
    # e.g. $MBCSCS_IOPS/venv-plots/bin/python (the login node's python has no matplotlib)

Reads data/gradstat_steps.csv (gradstat_summary.py), data/codec_summary.csv (codec_summary.py
--kinds) and data/similarity/similarity_w*.csv (trace_similarity.py) and writes
figures/{similarity_over_training,similarity_by_kind,bits_saved,codec_tradeoff,bands}.png.
A figure whose input is missing is skipped.

Colours: the first four slots of the reference categorical palette in their fixed order (blue,
orange, aqua, yellow) for unordered series; ordered series (lags, step sizes) use one hue, light
to dark (steps 250, 400, 550, 700 of the blue ramp). No Node.js on this system to rerun the
palette validator, so the documented slots are used unchanged, and every series is named in a
legend or a direct label. Every plotted number is in the CSVs.
"""
import argparse
import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data"))
ap.add_argument("--fig", default=str(HERE / "figures"))
args = ap.parse_args()
DATA, FIG = Path(args.data), Path(args.fig)
FIG.mkdir(exist_ok=True, parents=True)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # blue 250, 400, 550, 700
INK, INK2, GRID, AXIS, SURFACE, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#efefef"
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
MARK = dict(marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5)
TRACE_WINDOWS = ((60, 107), (450, 497), (1000, 1047), (1900, 1947))

KIND_LABEL = {
    "self_attention.linear_qkv": "attention Q,K,V (6)",
    "self_attention.linear_proj": "attention output (6)",
    "self_attention.in_proj": "Gated DeltaNet input (18)",
    "self_attention.out_proj": "Gated DeltaNet output (18)",
    "mlp.linear_fc1": "MLP first layer (24)",
    "mlp.linear_fc2": "MLP second layer (24)",
    "eh_proj": "MTP input projection (1)",
    "mtp_model_layer.self_attention.linear_qkv": "MTP attention Q,K,V (1)",
    "mtp_model_layer.self_attention.linear_proj": "MTP attention output (1)",
    "mtp_model_layer.mlp.linear_fc1": "MTP MLP first layer (1)",
    "mtp_model_layer.mlp.linear_fc2": "MTP MLP second layer (1)",
}


def read(path):
    path = Path(path)
    return list(csv.DictReader(open(path))) if path.exists() else []


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def step_axis(ax, last):
    ax.set_xscale("log")
    ax.set_xlim(1.8, last * 1.03)
    ticks = [t for t in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if t <= last]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.minorticks_off()


def mark_windows(ax, last, label=False):
    for a, b in TRACE_WINDOWS:
        if a <= last:
            ax.axvspan(a, b, color=MUTED, zorder=0, linewidth=0)
    if label:
        y0, y1 = ax.get_ylim()
        ax.text(TRACE_WINDOWS[0][0], y0 + 0.03 * (y1 - y0), "grey bands: steps recorded in full", color=INK2, fontsize=8.5,
                ha="left", va="bottom")


steps_rows = read(DATA / "gradstat_steps.csv")
by_group = defaultdict(list)
for r in steps_rows:
    by_group[r["group"]].append(r)
for rows in by_group.values():
    rows.sort(key=lambda r: int(r["step"]))


def series(group, key, first=2):
    rows = [r for r in by_group[group] if int(r["step"]) >= first]
    return np.array([int(r["step"]) for r in rows]), np.array([num(r[key]) for r in rows])


# ------------------------------------------------- 1. similarity across datacenters and across steps
if steps_rows:
    last = int(by_group["all"][-1]["step"])
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8.6, 6.6), sharex=True, gridspec_kw=dict(hspace=0.28))
    x, y = series("all", "cos_ab")
    a0.plot(x, y, color=BLUE, linewidth=1.6)
    a0.set_ylim(0, 1)
    a0.set_ylabel("cosine")
    a0.set_title("The two datacenters' gradients in the same step")
    mark_windows(a0, last, label=True)
    for lag, color in zip((1, 2, 4, 8), RAMP[::-1]):  # the nearest step darkest
        x, y = series("all", f"cos_l{lag}", first=lag + 1)
        a1.plot(x, y, color=color, linewidth=1.4, label=f"{lag} step{'s' if lag > 1 else ''} earlier")
    a1.axhline(0, color=AXIS, linewidth=1)
    a1.set_ylim(-1, 1)
    a1.set_ylabel("cosine")
    a1.set_xlabel("training step (log scale)")
    a1.set_title("The synced gradient against the synced gradient of earlier steps")
    a1.legend(loc="lower left", fontsize=9, handlelength=1.6)
    mark_windows(a1, last)
    step_axis(a1, last)
    save(fig, "similarity_over_training.png")

# ------------------------------------------------- 2. the same by kind of matrix, late in the run
if steps_rows:
    last = int(by_group["all"][-1]["step"])
    lo = min(1001, max(2, last // 2 + 1))
    kinds = [k for k in KIND_LABEL if k in by_group]

    def mean(group, key):
        v = [num(r[key]) for r in by_group[group] if int(r["step"]) >= lo]
        return float(np.mean(v))

    fig, ax = plt.subplots(figsize=(8.6, 0.42 * (len(kinds) + 1) + 1.5))
    rows = ["all"] + kinds
    labels = ["all 101 matrices"] + [KIND_LABEL[k] for k in kinds]
    for key, color, label in (("cos_ab", BLUE, "other datacenter, same step"),
                              ("cos_l2", AQUA, "synced gradient, 2 steps earlier"),
                              ("cos_l1", ORANGE, "synced gradient, 1 step earlier")):
        ax.plot([mean(g, key) for g in rows], range(len(rows)), color=color, linestyle="none", label=label, **MARK)
    ax.axvline(0, color=AXIS, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel(f"cosine, mean over steps {lo:,}-{last:,}")
    ax.set_title("Similarity by kind of matrix (number of matrices in brackets)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=9, handletextpad=0.3, columnspacing=1.4)
    ax.grid(axis="y", visible=False)
    save(fig, "similarity_by_kind.png")

# ------------------------------------------------- 3. bits an ideal coder saves
if steps_rows:
    last = int(by_group["all"][-1]["step"])
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8.6, 6.8), sharex=True, gridspec_kw=dict(hspace=0.3))
    for key, color, label in (("bits_ceiling", INK2, "ceiling: everything the two datacenters share"),
                              ("bits_other_dc", BLUE, "the other datacenter's gradient of this step"),
                              ("bits_l1", ORANGE, "the previous step's synced gradient"),
                              ("bits_momentum", AQUA, "the momentum")):
        x, y = series("all", key)
        a0.plot(x, y, color=color, linewidth=1.4, label=label, linestyle="--" if key == "bits_ceiling" else "-")
    a0.set_ylim(0, None)
    a0.set_ylabel("bits per value")
    a0.set_title("Saved by predicting the values from ...")
    a0.legend(loc="upper left", fontsize=9, handlelength=1.8)
    mark_windows(a0, last)
    for key, color, label in (("gain_rc_own", INK2, "this step's own row and column energies (sent along)"),
                              ("gain_rc_prev", BLUE, "the previous step's row and column energies"),
                              ("gain_elem_ema", ORANGE, "a running mean of each element's earlier squares"),
                              ("gain_rc_other", AQUA, "the other datacenter's row and column energies")):
        x, y = series("all", key)
        a1.plot(x, y, color=color, linewidth=1.4, label=label, linestyle="--" if key == "gain_rc_own" else "-")
    a1.set_ylim(0, None)
    a1.set_ylabel("bits per value")
    a1.set_xlabel("training step (log scale)")
    a1.set_title("Saved by knowing how large each value will be, from ...")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=9, handlelength=1.8, columnspacing=1.4)
    mark_windows(a1, last)
    step_axis(a1, last)
    save(fig, "bits_saved.png")

# ------------------------------------------------- 4. coding bench: bits against the error of Muon's update
codec = [r for r in read(DATA / "codec_summary.csv") if r["group"] == "all"]
if codec:
    windows = sorted({int(r["window"]) for r in codec})
    table = {(int(r["window"]), r["coder"]): r for r in codec}
    # (label, color, linestyle, marker, coders along the curve, coarse to fine)
    families = [
        ("entropy coder, sizes predicted from the previous step", BLUE, "-", "o",
         ["q4+ctx-rc", "q2+ctx-rc", "q1+ctx-rc", "q0.5+ctx-rc"]),
        ("the same with error feedback", ORANGE, "-", "o",
         ["q4+ctx-rc+ef", "q2+ctx-rc+ef", "q1+ctx-rc+ef", "q0.5+ctx-rc+ef"]),
        ("momentum's singular basis, shaped error, error feedback", AQUA, "-", "o",
         ["q4+ctx-rc+t-svd+shape-sv+ef", "q2+ctx-rc+t-svd+shape-sv+ef", "q1+ctx-rc+t-svd+shape-sv+ef"]),
        ("fixed 2, 3, 4 bits on row x column scaled values, error feedback", YELLOW, "-", "o",
         ["fix2rc+ef", "fix3rc+ef", "fix4rc+ef"]),
        ("low rank (1/16, 1/4 of full) with error feedback", INK, ":", "s", ["rank0.0625+ef", "rank0.25+ef"]),
    ]
    ncol = 2 if len(windows) > 1 else 1
    nrow = math.ceil(len(windows) / ncol)
    for metric, ylabel, fname in (("err_O", "error of Muon's update (relative rms)", "codec_tradeoff.png"),
                                  ("err_M", "error of the momentum (relative rms)", "codec_tradeoff_momentum.png")):
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow), sharex=True, sharey=True, squeeze=False,
                                 gridspec_kw=dict(hspace=0.24, wspace=0.08))
        for ax, w in zip(axes.flat, windows):
            if (w, "half") in table:
                ref = num(table[(w, "half")][metric])
                ax.axhline(ref, color=INK2, linewidth=1.2, linestyle="--", label="yardstick: half of the batch dropped")
            for label, color, ls, marker, names in families:
                pts = [(num(table[(w, n)]["bits"]), num(table[(w, n)][metric])) for n in names if (w, n) in table]
                if pts:
                    ax.plot(*zip(*pts), color=color, linestyle=ls, label=label, **dict(MARK, markersize=6, marker=marker))
            ax.set_title(f"steps {w + 8:,}-{w + 47:,}")
            ax.set_xlim(0, 5)
            ax.set_ylim(0, 1.45)
        for ax in axes[-1]:
            ax.set_xlabel("bits per value sent (today: 16)")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        for ax in axes.flat[len(windows):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.06 if nrow > 1 else -0.02), ncol=1, fontsize=9,
                   handlelength=2.4)
        save(fig, fname)

# ------------------------------------------------- 5. where the similarity sits: singular directions of the momentum
sim_files = sorted(glob.glob(str(DATA / "similarity" / "similarity_w*.csv")))
if sim_files:
    bands = ["top 1%", "1-10%", "10-50%", "50-100%"]
    per_window = {}
    for path in sim_files:
        rows = [r for r in csv.DictReader(open(path)) if r["kind"] == "all" and r["left_band"] == r["right_band"]]
        if rows:
            per_window[int(rows[0]["window"])] = {r["left_band"]: r for r in rows}
    windows = sorted(per_window)
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.7), gridspec_kw=dict(wspace=0.3))
    xs = np.arange(len(bands))
    # Left: the synced gradient's own spectrum (mean over the 101 matrices, by number of matrices per kind).
    count = {k: int(v.rsplit("(", 1)[1].rstrip(")")) for k, v in KIND_LABEL.items()}
    shares = None
    for w, color in zip(windows, RAMP):
        rows = [r for r in read(DATA / "similarity" / f"spectra_w{w}.csv") if r["tensor"] == "g" and r["kind"] in count]
        if not rows:
            continue
        cols = [c for c in rows[0] if c.startswith("energy_top_")]
        shares = [float(c[len("energy_top_"):]) for c in cols]
        tot = sum(count[r["kind"]] for r in rows)
        ys = [sum(count[r["kind"]] * num(r[c]) for r in rows) / tot for c in cols]
        axes[0].plot(range(len(cols)), ys, color=color, **MARK)
    if shares:
        axes[0].set_xticks(range(len(shares)))
        axes[0].set_xticklabels([f"{100 * f:g}%" for f in shares])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Energy in the gradient's own\nlargest singular directions")
    axes[0].set_xlabel("share of the directions, largest first")
    for ax, key, title, ylim in ((axes[1], "cos_ab", "Cosine with the other\ndatacenter's gradient", (0, 1)),
                                 (axes[2], "cos_l1", "Cosine with the previous\nstep's synced gradient", (-1, 1))):
        for w, color in zip(windows, RAMP):
            ys = [num(per_window[w][b][key]) if b in per_window[w] else float("nan") for b in bands]
            ax.plot(xs, ys, color=color, label=f"steps {w:,}-{w + 47:,}", **MARK)
        ax.set_xticks(xs)
        ax.set_xticklabels(bands)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("band of the momentum's directions")
        if ylim[0] < 0:
            ax.axhline(0, color=AXIS, linewidth=1)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=len(windows), fontsize=9)
    save(fig, "bands.png")
