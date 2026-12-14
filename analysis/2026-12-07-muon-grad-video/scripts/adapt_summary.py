"""Summary of the online per-rank log of MUON_SPECTRAL=adapt (standard library only).

    python3 adapt_summary.py <run>/logs/spectral_adapt --out data/adapt/<tag> [--ranges 1001:1020,...]

Input: adapt_r<rank>.csv of every rank (SpectralStepAdapter, patch set muon-spectral), one line
per step, matrix shape group (rows, cols, part: index of the separately orthogonalized part of an
attention matrix, -1 = whole matrix) and rank bin of the momentum's singular directions, with sums over the group's
matrices and the bin's directions of

    after      slope of the loss along the previous step's directions, from this step's gradient
               (negative = the previous step went beyond the optimum of that direction)
    abs_after  the same with absolute values per direction
    before_in  slope along this step's directions from this step's own gradient (in-sample:
               the directions partly fit the batch's noise, so this is biased upward)
    uphill     number of directions with after < 0
    sum_c      the step factors of the directions

Both mock datacenters hold every matrix, so each matrix appears twice; the ratios below do not
change. Slopes are per unit of Muon's update (not multiplied by the learning rate).

Output: adapt_steps.csv (per step and bin, all matrices), adapt_groups.csv (per step range,
shape group and bin) and adapt_summary.txt (tables per step range).
"""
import argparse
import csv
import glob
import os
from collections import defaultdict

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
SUMS = ("matrices", "dirs", "after", "abs_after", "before_in", "uphill", "sum_c")


def ratio(a, b):
    return a / b if b else float("nan")


def derived(v):
    return {"factor": ratio(v["sum_c"], v["dirs"]), "r": ratio(v["after"], v["abs_after"]),
            "uphill": ratio(v["uphill"], v["dirs"]), "after_over_before_in": ratio(v["after"], v["before_in"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ranges", default="")
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.log_dir, "adapt_r*.csv")))
    if not files:
        raise SystemExit(f"no adapt_r*.csv in {args.log_dir}")
    per_step = defaultdict(lambda: defaultdict(float))        # (step, bin) -> sums
    per_group = defaultdict(lambda: defaultdict(float))       # (step, group, bin) -> sums
    min_c = defaultdict(lambda: float("inf"))
    for path in files:
        for row in csv.DictReader(open(path)):
            step, b = int(row["step"]), int(row["bin"])
            group = (int(row["rows"]), int(row["cols"]), int(row["part"]))
            for name in SUMS:
                per_step[step, b][name] += float(row[name])
                per_group[step, group, b][name] += float(row[name])
            if row["min_c"] != "inf":
                min_c[step, b] = min(min_c[step, b], float(row["min_c"]))
    steps = sorted({s for s, _ in per_step})
    groups = sorted({g for _, g, _ in per_group})
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "adapt_steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "bin", "name", "dirs", "after", "abs_after", "before_in", "factor", "min_factor", "r",
                    "uphill", "after_over_before_in"])
        for s in steps:
            for b in range(len(BINS)):
                v = per_step[s, b]
                d = derived(v)
                w.writerow([s, b, BINS[b], int(v["dirs"]), f"{v['after']:.6e}", f"{v['abs_after']:.6e}",
                            f"{v['before_in']:.6e}", f"{d['factor']:.4f}", f"{min_c[s, b]:.4f}", f"{d['r']:.4f}",
                            f"{d['uphill']:.4f}", f"{d['after_over_before_in']:.4f}"])
    if args.ranges:
        ranges = [tuple(int(x) for x in r.split(":")) for r in args.ranges.split(",")]
    else:
        lo, hi = steps[0], steps[-1]
        cuts = [lo, lo + 9, lo + 19, lo + 49, lo + 99, lo + 199, hi]
        ranges = [(a + (1 if i else 0), b) for i, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])) if b > a and b <= hi]
    lines = [f"{len(files)} rank files, steps {steps[0]}-{steps[-1]}, {len(groups)} shape groups: "
             + ", ".join(f"{m}x{n}" + ("" if p < 0 else f" part {p}") for m, n, p in groups), ""]
    with open(os.path.join(args.out, "adapt_groups.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["first", "last", "rows", "cols", "part", "bin", "name", "dirs_per_step", "factor", "r", "uphill",
                    "after_over_before_in", "after_per_step", "before_in_per_step"])
        for lo, hi in ranges:
            sel = [s for s in steps if lo <= s <= hi]
            if not sel:
                continue
            lines.append(f"steps {lo}-{hi}: all matrices")
            lines.append(f"  {'bin':8s} {'factor':>7s} {'at end':>7s} {'r':>7s} {'uphill':>7s} {'after':>11s} {'before(in)':>11s} {'aft/bef(in)':>11s}")
            for b in range(len(BINS)):
                tot = defaultdict(float)
                for s in sel:
                    for name in SUMS:
                        tot[name] += per_step[s, b][name]
                d = derived(tot)
                end = derived(per_step[sel[-1], b])["factor"]
                lines.append(f"  {BINS[b]:8s} {d['factor']:7.3f} {end:7.3f} {d['r']:+7.3f} {d['uphill']:7.3f} "
                             f"{tot['after'] / len(sel):+11.4e} {tot['before_in'] / len(sel):+11.4e} {d['after_over_before_in']:+11.4f}")
            lines.append("")
            for g in groups:
                for b in range(len(BINS)):
                    tot = defaultdict(float)
                    for s in sel:
                        for name in SUMS:
                            tot[name] += per_group[s, g, b][name]
                    d = derived(tot)
                    w.writerow([lo, hi, g[0], g[1], g[2], b, BINS[b], f"{tot['dirs'] / len(sel):.1f}", f"{d['factor']:.4f}",
                                f"{d['r']:.4f}", f"{d['uphill']:.4f}", f"{d['after_over_before_in']:.4f}",
                                f"{tot['after'] / len(sel):.6e}", f"{tot['before_in'] / len(sel):.6e}"])
    # factors at the last step per shape group
    last = steps[-1]
    lines.append(f"step {last}: mean step factor per shape group and bin")
    lines.append(f"  {'group':14s} " + " ".join(f"{name:>8s}" for name in BINS))
    for g in groups:
        label = f"{g[0]}x{g[1]}" + ("" if g[2] < 0 else f" p{g[2]}")
        lines.append(f"  {label:14s} " + " ".join(f"{derived(per_group[last, g, b])['factor']:8.3f}" for b in range(len(BINS))))
    text = "\n".join(lines) + "\n"
    open(os.path.join(args.out, "adapt_summary.txt"), "w").write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
