#!/usr/bin/env python3
"""Brief H-Q1 part 1.1: per-bin lag-1 and basis drift at the end of the LR decay (H2 = job 5771666, PERBIN 2440-2486).

    python3 h2_perbin.py [<run dir>] [--out <csv>]

Reads <run>/logs/perbin/perbin_r*.csv (train/perbin.py). For every (matrix, part, instance, bin) and step t with the
row of step t-1 present, on the basis of step t-1 (U_{t-1}, V_{t-1}, diagonal projections s_i = u_i^T G v_i):
  ss_{t-1}   = sum s_i(G_{t-1})^2          (column ss of step t-1)
  prev_ss_t  = sum s_i(G_t)^2              (column prev_ss of step t; G_t = next batch, theta_{t-1} -> theta_t)
  prev_dx_t  = sum (s_i(G_t) - s_i(G_{t-1}))^2
  C_t        = (ss_{t-1} + prev_ss_t - prev_dx_t) / 2 = sum s_i(G_{t-1}) s_i(G_t)
Sums over matrices and steps, per bin and per group:
  cos1   = sum C / sqrt(sum ss_{t-1} * sum prev_ss_t)                       (raw lag-1 cosine of the projections)
  cos1s  = sum C / sqrt(sum (ss_{t-1} - nn_{t-1}) * sum (prev_ss_t - prev_nn_t))   (signal: noise power removed from
           both norms; the cross term has no noise bias because B_{t-1}, B_t are independent; ss_{t-1} is measured on
           its own basis, so its noise is selected upward in the deep bins and cos1s is then a lower bound in size)
  ov1, ov5 = mean overlap of the bin's U and V with the same bin 1 / 5 steps earlier ((ov_u + ov_v) / 2k), rand =
           random k-dim subspaces (k (k/m + k/n) / 2 per k); ov1c / ov5c cumulative to the bin's upper edge.
Groups: top5 = bins 0-3 (rank 1 .. 2-5%), bulk = bins 4-7 (5-100%), all = every bin (the diagonal of the whole
spectral basis: not the whole-gradient cosine, which steps.csv does not carry). Halves: 2441-2463, 2464-2486.
"""
import collections
import csv
import glob
import math
import os
import sys

RUN = ("/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gradstat-"
       "gdp2-max3000-hfast8-decay-from2000")
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
GROUPS = {"top5": range(0, 4), "bulk": range(4, 8), "all": range(0, 8)}


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def main():
    argv = sys.argv[1:]
    out = None
    if "--out" in argv:
        i = argv.index("--out")
        out = argv[i + 1]
        del argv[i:i + 2]
    run = argv[0] if argv else RUN
    rows = {}  # (step, name, part, inst, bin) -> row
    for p in sorted(glob.glob(os.path.join(run, "logs", "perbin", "perbin_r*.csv"))):
        for r in csv.DictReader(open(p)):
            rows[int(r["step"]), r["name"], r["part"], r["inst"], int(r["bin"])] = r
    steps = sorted({k[0] for k in rows})
    lo, hi = steps[0], steps[-1]
    mid = (lo + 1 + hi) // 2
    periods = {"all": (lo + 1, hi), "first": (lo + 1, mid), "second": (mid + 1, hi)}
    acc = collections.defaultdict(lambda: collections.defaultdict(float))  # (period, bin) -> sums
    for (t, name, part, inst, b), r in rows.items():
        keys = [per for per, (a, z) in periods.items() if a <= t <= z]
        if not keys:
            continue
        q = rows.get((t - 1, name, part, inst, b))
        vals = {}
        ps, px, pn = f(r["prev_ss"]), f(r["prev_dx"]), f(r["prev_nn"])
        if q is not None and None not in (ps, px, pn):
            ss0, nn0 = float(q["ss"]), float(q["nn"])
            vals.update(C=(ss0 + ps - px) / 2, A=ss0, B=ps, An=nn0, Bn=pn, n1=1)
        k, m, n = float(r["k"]), float(r["rows"]), float(r["cols"])
        for L in (1, 5):
            if f(r[f"ov{L}u"]) is not None:
                vals[f"k{L}"] = k
                vals[f"r{L}"] = k * (k / m + k / n) / 2
                for x in ("u", "v", "uc", "vc"):
                    vals[f"ov{L}{x}"] = float(r[f"ov{L}{x}"])
        for per in keys:
            for c, v in vals.items():
                acc[per, b][c] += v

    def metr(per, bins):
        a = collections.defaultdict(float)
        for b in bins:
            for c, v in acc[per, b].items():
                a[c] += v
        g = lambda num, den: num / den if den > 0 else float("nan")
        return {
            "cos1": g(a["C"], math.sqrt(a["A"] * a["B"])),
            "cos1s": g(a["C"], math.sqrt(max(a["A"] - a["An"], 0) * max(a["B"] - a["Bn"], 0))),
            "snr_prev": g(a["B"] - a["Bn"], a["Bn"]),
            "ov1": g(a["ov1u"] + a["ov1v"], 2 * a["k1"]), "ov1c": g(a["ov1uc"] + a["ov1vc"], 2 * a["k1"]),
            "ov5": g(a["ov5u"] + a["ov5v"], 2 * a["k5"]), "ov5c": g(a["ov5uc"] + a["ov5vc"], 2 * a["k5"]),
            "rand1": g(a["r1"], a["k1"]), "rand5": g(a["r5"], a["k5"]), "pairs": a["n1"],
        }

    cols = ["cos1", "cos1s", "snr_prev", "ov1", "ov1c", "ov5", "ov5c", "rand1", "rand5"]
    table = []
    for per in ("all", "first", "second"):
        for label, bins in [(BINS[b], [b]) for b in range(8)] + [(g, list(r)) for g, r in GROUPS.items()]:
            m = metr(per, bins)
            table.append(dict(period=f"{per} {periods[per][0]}-{periods[per][1]}", bin=label, **m))
    print(f"run {run}\nsteps in files {lo}-{hi} ({len(steps)}); lag-1 pairs from {lo + 1}")
    print("| period | bin | " + " | ".join(cols) + " |")
    print("|---|---|" + "---|" * len(cols))
    for row in table:
        print(f"| {row['period']} | {row['bin']} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + " |")
    if out:
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, ["period", "bin"] + cols + ["pairs"])
            w.writeheader()
            for row in table:
                w.writerow({c: row[c] for c in ["period", "bin"] + cols + ["pairs"]})


main()
