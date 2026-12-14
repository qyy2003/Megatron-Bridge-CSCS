"""Figures of the Dion traffic-coding study (WORKLOG §14, §14b) from the CSVs in data/.

    <venv with matplotlib>/bin/python make_figures.py     # e.g. $MBCSCS_IOPS/venv-plots (not on the login node's python)

Reads data/{runs,diag_runs,drift,layer_rate_full,loss_curves}.csv (collect_runs.py, summarize.py)
and writes figures/{loss_vs_error,bits_vs_error,drift,loss_traces,coder_in_loop}.png.

In loss_traces the four rounding levels are an ordered scale and use one hue, light to dark
(steps 250, 400, 550, 700 of the reference blue ramp).

Colours: the first three slots of the reference categorical palette, in their fixed order (blue,
orange, aqua), which are documented as validated for colour-vision deficiency on a white surface;
no Node.js on this system to rerun the validator. Every series is also named in a legend or a
direct label, and every plotted number is in the CSVs.
"""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
DATA, FIG = HERE / "data", HERE / "figures"
FIG.mkdir(exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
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


def read(name):
    path = DATA / name
    return list(csv.DictReader(open(path))) if path.exists() else []


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# ---------------------------------------------------------------- 1. loss against the rounding error
runs = read("runs.csv")
if runs:
    base = next(r for r in runs if r["run"].startswith("C′"))
    plain = [r for r in runs if r["steps_between_averagings"] == "100" and "seed" not in r["run"]]   # rounding only
    both = sorted((r for r in plain if r["delta_p"] == r["delta_r"]), key=lambda r: num(r["delta_p"]))
    p_only = [r for r in plain if num(r["delta_p"]) > num(r["delta_r"])]
    r_only = [r for r in plain if num(r["delta_r"]) > num(r["delta_p"])]
    reruns = [r for r in runs if r["run"].startswith("trace") or "seed" in r["run"]]   # no rounding, no rule
    band = max((abs(num(r["val_500_minus_c_prime"])) for r in reruns), default=0.004)
    levels = sorted({num(r["rms_error_p"]) for r in both} | {max(num(r["rms_error_p"]), num(r["rms_error_r"])) for r in p_only + r_only})
    pos = {lv: i for i, lv in enumerate(levels)}          # ordered levels, equally spaced
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.axhspan(-band, band, color=MUTED, zorder=0)
    xs = [pos[num(r["rms_error_p"])] for r in both]
    ys = [num(r["val_500_minus_c_prime"]) for r in both]
    ax.plot(xs, ys, color=BLUE, label="both factors rounded", **MARK)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", color=INK, fontsize=9)
    for rows, color, label, dodge in ((p_only, ORANGE, "only B Q at this level, Bᵀ P at 7.2%", -0.22),
                                      (r_only, AQUA, "only Bᵀ P at this level, B Q at 7.2%", 0.22)):
        for r in rows:
            x = pos[max(num(r["rms_error_p"]), num(r["rms_error_r"]))] + dodge
            y = num(r["val_500_minus_c_prime"])
            ax.plot([x], [y], color=color, linestyle="none", label=label, **MARK)
            left = dodge < 0   # label on the outer side, clear of the line's own labels
            ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points", xytext=(-9 if left else 9, 0),
                        ha="right" if left else "left", va="center", color=INK, fontsize=9)
    ax.text(0.99, -band, f"runs without rounding differ by up to {band:.3f}  ", color=INK2, fontsize=8.5,
            ha="right", va="top", transform=ax.get_yaxis_transform())
    ax.set_xlabel("rounding error of every column of each datacenter's factor (rms, % of the column)")
    ax.set_ylabel("validation loss at step 500, minus the unrounded run")
    ax.set_title("Loss against the rounding error of the factors sent between datacenters", pad=12)
    ax.set_xlim(-0.5, len(levels) - 0.25)
    ax.set_xticks(range(len(levels)), ["none" if lv == 0 else f"{100 * lv:.1f}%" for lv in levels])
    top = max(ys + [num(r["val_500_minus_c_prime"]) for r in p_only + r_only])
    ax.set_ylim(min(-0.012, min(ys) - 0.01), top + 0.012)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(FIG / "loss_vs_error.png", dpi=160)
    plt.close(fig)

# ---------------------------------------------------------------- 2. bits against the error
rate = read("layer_rate_full.csv")
if rate:
    # segment of the trace, title, diagnostic steps of the coder run that fall into (or next to) the segment
    panels = [("steps 40+", "Steps 40–89", 50, 75), ("steps 251+ (after the averaging)", "Steps 251–274, momenta just averaged", 275, 275),
              ("steps 450+", "Steps 450–499, 200+ steps since the averaging", 450, 499)]
    TESTED = 100 * 0.25 / 12 ** 0.5 / 2 ** 0.5     # steps of 1/4 of each own column's rms, two datacenters that agree
    coder = [r for r in read("diag_runs.csv") if r["run"] == "coder: P 7.2%, R 7.2%"]
    series = [("direct (no prediction)", BLUE, "no prediction"), ("last frame", ORANGE, "from the last step"),
              ("last frame + key frame", AQUA, "last step + key frame")]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, (seg, title, lo, hi) in zip(axes, panels):
        for coding, color, label in series:
            pts = sorted((100 * num(r["rms_error_of_summed_factors"]), num(r["bits_per_value"])) for r in rate
                         if r["segment"] == seg and r["coding"] == coding)
            pts = [p for p in pts if p[0] >= 0.1]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, label=label)
        ax.axvline(TESTED, color=AXIS, linewidth=1)
        if ax is axes[0]:
            ax.text(TESTED * 0.92, 13.4, "largest error tested without\na loss change: 5.1% of the sum\n(7.2% of each own factor)",
                    color=INK2, fontsize=8.5, va="top", ha="right")
        got = [num(r["bits"]) for r in coder if lo <= int(r["step"]) <= hi and r.get("bits")]
        if got:
            y = sum(got) / len(got)
            ax.plot([TESTED], [y], color=INK, linestyle="none", **MARK)
            ax.annotate(f"measured in training: {y:.1f}", (TESTED, y), textcoords="offset points", xytext=(9, 5),
                        color=INK, fontsize=9)
        ax.plot([0.23], [16], color=INK2, linestyle="none", **MARK)
        ax.annotate("today: bf16", (0.23, 16), textcoords="offset points", xytext=(8, -3), color=INK, fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 40)
        ax.set_ylim(0, 17)
        ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("error of the summed factors (rms, %)")
    axes[0].set_ylabel("bits per value sent (both factors)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[:3], labels[:3], loc="upper right", bbox_to_anchor=(0.995, 1.0), ncol=3, labelcolor=INK,
               title="each datacenter's factor is predicted", title_fontsize=9, alignment="right")
    fig.suptitle("Bits needed per value against the coding error (entropy-coded uniform steps)", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "bits_vs_error.png", dpi=160)
    plt.close(fig)

# ---------------------------------------------------------------- 3. drift
diag, drift = read("diag_runs.csv"), read("drift.csv")
if diag and drift:
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
    for name, color, label in (("trace run (bf16)", BLUE, "momenta averaged every 250 steps"),
                               ("δ 1/16", ORANGE, "averaged every 100 steps"),
                               ("consensus (fp32 sums)", AQUA, "consensus rule, averaged every 250 steps")):
        pts = sorted((int(r["step"]), num(r.get("cancel_p"))) for r in diag if r["run"] == name and r.get("cancel_p"))
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=color, label=label, **MARK)
    a.set_title("All 101 Dion matrices, measured every 25 steps", fontsize=10)
    a.set_xlabel("training step")
    a.set_ylabel("Σ ‖Bᵢ Q‖ / ‖Σ Bᵢ Q‖   (1 = the datacenters agree)")
    a.set_ylim(0.9, 4.75)          # headroom: the legends sit above the data
    a.set_yticks([1, 1.5, 2, 2.5, 3, 3.5])
    a.legend(loc="upper left", labelcolor=INK)
    first = True
    for w in sorted({int(r["window_first"]) for r in drift}):
        rows = sorted((r for r in drift if int(r["window_first"]) == w), key=lambda r: int(r["step"]))
        cut = next((i for i, r in enumerate(rows) if r["averaged"] == "1"), None)
        parts = [rows] if cut is None else [rows[:cut], rows[cut:]]
        for part in parts:
            x = [int(r["step"]) for r in part]
            b.plot(x, [num(r["cancel_p"]) for r in part], color=BLUE, label="as run" if first else None)
            b.plot(x, [num(r["cons_cancel_p"]) for r in part], color=AQUA,
                   label="with the consensus rule (replayed)" if first else None)
            first = False
    b.set_title("8 traced matrices, every step of the three trace windows", fontsize=10)
    b.set_xlabel("training step")
    b.set_xlim(0, 510)
    b.legend(loc="upper left", labelcolor=INK)
    fig.suptitle("Each datacenter's factor grows away from its share of the sum until the momenta are averaged",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "drift.png", dpi=160)
    plt.close(fig)
# ---------------------------------------------------------------- 4. training-loss traces
curves = read("loss_curves.csv")
if curves:
    names = [k for k in curves[0] if k != "step"]
    loss = {k: [num(r[k]) for r in curves] for k in names}
    steps = [int(r["step"]) for r in curves]
    base = next(k for k in names if k.startswith("C′"))

    def gap(name, width=25):
        """Trailing mean over ``width`` steps of the run's loss minus the baseline's (same data order)."""
        d = [a - b for a, b in zip(loss[name], loss[base])]
        return [sum(d[max(0, i - width + 1): i + 1]) / (i + 1 - max(0, i - width + 1)) for i in range(len(d))]

    ramp = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
    grey = "#9c9c9c"
    panels = [
        ("Both factors rounded", [("δ 1/16", ramp[0], "1.8%"), ("δ 1/4", ramp[1], "7.2%"), ("δ 1/2", ramp[2], "14%"),
                                  ("δ 1", ramp[3], "29%")]),
        ("One factor rounded coarsely", [("δ 1", grey, "both at 29%"), ("P: δ 1, R: δ 1/4", BLUE, "only P at 29%"),
                                         ("P: δ 1/4, R: δ 1", ORANGE, "only R at 29%")]),
        ("Drift: buffers averaged every 250 steps", [("trace run (bf16)", BLUE, "no rule"),
                                                     ("consensus (fp32 sums)", ORANGE, "drift fix"),
                                                     ("consensus + δ 1/4 (fp32 sums)", AQUA, "drift fix + 7.2% rounding")]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2))
    ax = axes[0][0]
    ax.plot(steps, loss[base], color=BLUE, label="baseline, no rounding")
    if "δ 1" in loss:
        ax.plot(steps, loss["δ 1"], color=ORANGE, label="both factors rounded at 29% (the worst run)")
    ax.set_title("Training loss itself: all runs lie this close together", fontsize=10)
    ax.set_xlabel("training step")
    ax.set_ylabel("training loss")
    ax.legend(loc="upper right", labelcolor=INK)
    for ax, (title, series) in zip([axes[0][1], axes[1][0], axes[1][1]], panels):
        ax.axhline(0, color=AXIS, linewidth=1)
        ends = []
        for name, color, label in series:
            if name not in loss:
                continue
            g = gap(name)
            ax.plot(steps[24:], g[24:], color=color, label=label)
            ends.append((g[-1], label))
        # end labels: values closer than 0.008 share one label (stacked labels would collide)
        groups = []
        for y, _ in sorted(ends):
            if groups and y - groups[-1][-1] < 0.008:
                groups[-1].append(y)
            else:
                groups.append([y])
        for grp in groups:
            text = f"{grp[0]:+.3f}" if len(grp) == 1 else f"{grp[0]:+.3f} to {grp[-1]:+.3f}"
            ax.annotate(text, (500, sum(grp) / len(grp)), textcoords="offset points", xytext=(6, 0), va="center",
                        color=INK, fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("training step")
        ax.set_ylabel("training loss minus the baseline (25-step mean)")
        ax.set_xlim(0, 590)
        ax.set_xticks([0, 100, 200, 300, 400, 500])
        ax.set_ylim(-0.09, 0.15)
        ax.legend(loc="upper left", labelcolor=INK, ncol=2 if len(series) > 3 else 1)
    fig.suptitle("Training loss of every run against the unrounded baseline (same seed and data order)", x=0.01,
                 ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "loss_traces.png", dpi=160)
    plt.close(fig)
# ---------------------------------------------------------------- 5. the coder inside the training loop
# colour = rounding error of B Q (each own factor), dashed = Bᵀ P rounded more coarsely (14%); every line is
# also labelled at its end
SEED = "C′ with model seed 4321"
CODER = [("coder: P 7.2%, R 7.2%", BLUE, "-", "both at 7.2%"), ("coder: P 7.2%, R 14%", BLUE, (0, (4, 2)), "7.2%, Bᵀ P 14%"),
         ("coder: P 10%, R 10%", ORANGE, "-", "both at 10%"), ("coder: P 10%, R 14%", ORANGE, (0, (4, 2)), "10%, Bᵀ P 14%")]
if diag and curves and CODER[0][0] in loss:
    grey = "#9c9c9c"

    def end_labels(ax, ends, fmt, min_gap):
        """Labels at the line ends, pushed apart so that they do not overlap."""
        placed = []
        for y, text in sorted(ends):
            pos = y if not placed or y - placed[-1] >= min_gap else placed[-1] + min_gap
            placed.append(pos)
            ax.annotate(fmt.format(y=y, text=text), (500, y), xytext=(512, pos), textcoords="data", va="center",
                        color=INK, fontsize=8.5)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.6))
    ends = []
    for name, color, style, label in CODER:
        pts = sorted((int(r["step"]), num(r["bits"])) for r in diag if r["run"] == name and r.get("bits"))
        if not pts:
            continue
        a.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linestyle=style, label=label)
        ends.append((pts[-1][1], label))
    end_labels(a, ends, "{y:.2f}  {text}", 0.2)
    a.set_title("Bits per value sent, measured in the run (16 today)", fontsize=10)
    a.set_xlabel("training step")
    a.set_ylabel("bits per value (both factors, all 101 matrices)")
    a.set_xlim(0, 690)
    a.set_xticks([0, 100, 200, 300, 400, 500])
    a.set_ylim(0, 4.6)
    a.axhline(4.05, color=AXIS, linewidth=1)
    a.text(8, 4.12, "rounding at 7.2% without prediction (unit test): 4.05", color=INK2, fontsize=8.5, va="bottom")
    a.legend(loc="lower left", labelcolor=INK, title="rounding error of each own factor", title_fontsize=9, ncol=2)
    b.axhline(0, color=AXIS, linewidth=1)
    ends = []
    for name, color, style, label in [(SEED, grey, "-", "no coder, other model seed")] + CODER:
        if name not in loss:
            continue
        g = gap(name)
        b.plot(steps[24:], g[24:], color=color, linestyle=style, label=label)
        ends.append((g[-1], "other seed" if name == SEED else label))
    end_labels(b, ends, "{y:+.3f}  {text}", 0.012)
    b.set_title("Training loss minus the baseline (25-step mean)", fontsize=10)
    b.set_xlabel("training step")
    b.set_ylabel("training loss minus the baseline")
    b.set_xlim(0, 700)
    b.set_xticks([0, 100, 200, 300, 400, 500])
    b.set_ylim(-0.09, 0.15)
    b.legend(loc="upper left", labelcolor=INK, ncol=2)
    fig.suptitle("The coder inside training: prediction from the last step, rounding, drift rule", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "coder_in_loop.png", dpi=160)
    plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("*.png")))
