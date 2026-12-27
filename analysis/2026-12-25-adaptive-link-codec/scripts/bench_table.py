#!/usr/bin/env python3
"""Bench table of the Adam-part candidates (brief A1): one row per candidate, sorted by bits per value.

    python3.11 analysis/2026-12-25-adaptive-link-codec/scripts/bench_table.py --run-dir <run dir> [--kind K] [--target 1.5]

Reads <run dir>/logs/xdc_codec/xdc_adam_bench_r*.csv and xdc_adam_stats_r*.csv (XDC_ADAM_BENCH=1; module xdc_adam,
bench mode): sums over the ranks of both datacenters and over the bench steps, per candidate:
  bits/value   own-message bits (entropy of the symbols + 16 bits per used table symbol + side information) / values
  fixed        the fixed-length count / values where the scheme has one
  e_A          sqrt(sum eA2 / sum A2): message against the own gradient
  e_U/d_noise  sqrt(sum eU1_2 / sum dn2): one-step update error of the decoded average (both datacenters coded)
               against the update noise of one datacenter's own exact gradient
  e_U          sqrt(sum eU1_2 / sum U1_2)
and the per-step spread of bits/value and e_U/d_noise (min - max over the bench steps). --kind restricts to one tensor
kind (default: all coded kinds summed). Then the row statistics and, for E and V, alpha at --target bits per value
(linear in ln alpha between the two bracketing candidates; extrapolated from the two nearest ones if not bracketed).
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

NAN = float("nan")


def rows_of(run_dir, name):
    out = []
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", f"{name}_r*.csv"))):
        with open(path, newline="") as f:
            out += list(csv.DictReader(f))
    return out


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--kind", default="")
    ap.add_argument("--target", type=float, default=1.5)
    a = ap.parse_args()
    rows = [r for r in rows_of(a.run_dir, "xdc_adam_bench") if not a.kind or r["kind"] == a.kind]
    keys = ("values", "bits", "bits_fixed", "eA2", "A2", "eU1_2", "U1_2", "dn2")
    tot = defaultdict(lambda: dict.fromkeys(keys, 0.0))
    per = defaultdict(lambda: defaultdict(lambda: dict.fromkeys(keys, 0.0)))
    order = []
    for r in rows:
        c = r["cand"]
        if c not in tot:
            order.append(c)
        for k in keys:
            tot[c][k] += f(r[k])
            per[c][int(r["step"])][k] += f(r[k])
    steps = sorted({int(r["step"]) for r in rows})
    kinds = sorted({r["kind"] for r in rows})
    print(f"bench steps {steps}, kinds {kinds}, {len(rows)} rows, values per step and datacenter "
          f"{tot[order[0]]['values'] / max(len(steps), 1) / 2 if order else 0:.0f}\n")
    print("| candidate | bits/value | fixed length | e_A / \\|A\\| | e_U / d_noise | e_U / \\|u\\| | bits/value per step | e_U / d_noise per step |")
    print("|---|---|---|---|---|---|---|---|")
    res = {}
    for c in sorted(order, key=lambda c: tot[c]["bits"] / tot[c]["values"]):
        t = tot[c]
        bits = t["bits"] / t["values"]
        fixed = t["bits_fixed"] / t["values"]
        eud = math.sqrt(t["eU1_2"] / t["dn2"]) if t["dn2"] > 0 else NAN
        bs = [p["bits"] / p["values"] for _, p in sorted(per[c].items())]
        es = [math.sqrt(p["eU1_2"] / p["dn2"]) if p["dn2"] > 0 else NAN for _, p in sorted(per[c].items())]
        res[c] = (bits, eud)
        print(f"| {c} | {bits:.3f} | {'–' if fixed != fixed else f'{fixed:.3f}'} | {math.sqrt(t['eA2'] / t['A2']):.4f} | {eud:.3f} | "
              f"{math.sqrt(t['eU1_2'] / t['U1_2']):.4f} | {min(bs):.3f} – {max(bs):.3f} | {min(es):.3f} – {max(es):.3f} |")
    t0 = tot[order[0]] if order else None
    if t0:
        print(f"\nd_noise / |u| = {math.sqrt(t0['dn2'] / t0['U1_2']):.4f} (update noise of one datacenter's own gradient, relative "
              "to the exact update)")
    st = [r for r in rows_of(a.run_dir, "xdc_adam_stats") if not a.kind or r["kind"] == a.kind]
    if st:
        print("\n| step | rows | rows with own gradient 0 | rows with average gradient 0 | energy in top 1% / 5% / 25% of rows | "
              "noise share \\|A - B\\|^2 / (\\|A\\|^2 + \\|B\\|^2) |")
        print("|---|---|---|---|---|---|")
        for s in sorted({int(r["step"]) for r in st}) + ["all"]:
            sel = [r for r in st if s == "all" or int(r["step"]) == s]
            g = {k: sum(f(r[k]) for r in sel) for k in ("rows", "zeroA", "zeroG", "top1", "top5", "top25", "A2", "B2", "dAB2")}
            print(f"| {s} | {g['rows']:.0f} | {g['zeroA'] / g['rows']:.4f} | {g['zeroG'] / g['rows']:.4f} | "
                  f"{g['top1'] / g['A2']:.3f} / {g['top5'] / g['A2']:.3f} / {g['top25'] / g['A2']:.3f} | "
                  f"{g['dAB2'] / (g['A2'] + g['B2']):.4f} |")
    print()
    for fam in ("E", "Et", "V"):
        pts = []
        for c, (bits, eud) in res.items():
            if c.startswith(fam) and c[len(fam):].replace(".", "").isdigit():
                pts.append((float(c[len(fam):]), bits, eud))
        pts.sort()
        hit = None
        for (a0, b0, e0), (a1, b1, e1) in zip(pts, pts[1:]):
            if (b0 - a.target) * (b1 - a.target) <= 0 and b0 != b1:
                w = (b0 - a.target) / (b0 - b1)
                hit = (math.exp(math.log(a0) + w * (math.log(a1) - math.log(a0))), e0 + w * (e1 - e0), a0, a1)
        if hit:
            print(f"{fam}: {a.target} bits/value at alpha = {hit[0]:.3f} (between {hit[2]:g} and {hit[3]:g}, linear in ln alpha); "
                  f"e_U / d_noise there about {hit[1]:.3f}")
        elif len(pts) >= 2:  # not bracketed: extrapolate in ln alpha from the two candidates nearest in rate
            (a0, b0, e0), (a1, b1, e1) = sorted(sorted(pts, key=lambda p: abs(p[1] - a.target))[:2])
            al = math.exp(math.log(a0) + (b0 - a.target) / (b0 - b1) * (math.log(a1) - math.log(a0))) if b0 != b1 else NAN
            print(f"{fam}: {a.target} bits/value is not bracketed by the candidates {[(p[0], round(p[1], 3)) for p in pts]}; "
                  f"extrapolated in ln alpha from {a0:g} and {a1:g}: alpha = {al:.3f}")


if __name__ == "__main__":
    main()
