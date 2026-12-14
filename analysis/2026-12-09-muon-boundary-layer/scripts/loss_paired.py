"""Paired training-loss differences of boundary-layer Muon against the Muon baseline (stdlib only).

    python3.11 -I loss_paired.py --log LABEL:JOBLOG [--log ...] --base LABEL --ref LABEL:BASE_LABEL ... \
        [--out ../data]

Reads the per-step lines of Megatron's job log ("iteration N/ M | ... | learning rate: X | ... | lm loss: Y |")
and the validation lines. For every run other than the base: d_s = loss_run(s) - loss_base(s) (same data and seed,
so batch noise cancels to first order). Per block of B steps (B = 50 and 100; steps 1..B, B+1..2B, ...):
mean, s.e. = sd / sqrt(n), and s.e.(AR1) = s.e. * sqrt((1 + r1) / (1 - r1)) with r1 the block's lag-1
autocorrelation of d (clipped to [0, 0.95]): the per-step differences are correlated because the two models'
states differ smoothly, so the naive s.e. is too small. --ref A:B adds the pair (A - B) as a noise reference
(5566130 vs 5553596: same algorithm and data, different runs).

For 100-step blocks also "steps ahead" = mean d / (OLS slope of the second run's loss over the block): a fixed
time lead shows as a shrinking loss gap where the curve flattens. Median step time per run is printed.

Writes <out>/loss_steps.csv (step, lr, loss per run), <out>/loss_blocks<B>.csv, and prints markdown tables.
"""
import argparse
import csv
import math
import os
import re

IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+) \|.*?learning rate: ([0-9.E+-]+) \|"
                r".*?lm loss: ([0-9.E+-]+) \|")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def read_log(path):
    loss, lr, val, ms = {}, {}, {}, {}
    with open(path, errors="replace") as fh:
        for line in fh:
            m = IT.search(line)
            if m:
                s = int(m.group(1))
                loss[s], lr[s], ms[s] = float(m.group(4)), float(m.group(3)), float(m.group(2))
                continue
            m = VAL.search(line)
            if m:
                val[int(m.group(1))] = float(m.group(2))
    return loss, lr, val, ms


def block_stats(d):
    n = len(d)
    mu = sum(d) / n
    var = sum((x - mu) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    num = sum((d[i] - mu) * (d[i + 1] - mu) for i in range(n - 1))
    den = sum((x - mu) ** 2 for x in d)
    r1 = num / den if den > 0 else 0.0
    rc = min(max(r1, 0.0), 0.95)
    return mu, se, se * math.sqrt((1 + rc) / (1 - rc)), r1, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", action="append", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--max-step", type=int, default=1000)
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    runs = {}
    for spec in a.log:
        lab, path = spec.split(":", 1)
        runs[lab] = read_log(path)
    labels = list(runs)
    steps = sorted(s for s in runs[a.base][0] if s <= a.max_step)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "loss_steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "lr"] + labels)
        for s in steps:
            w.writerow([s, "%.6e" % runs[a.base][1][s]] + ["%.6f" % runs[l][0].get(s, float("nan")) for l in labels])
    pairs = [(l, a.base) for l in labels if l != a.base] + [tuple(r.split(":")) for r in a.ref]
    print("## Validation\n\n| run | " + " | ".join(str(s) for s in sorted(runs[a.base][2])) + " |")
    print("|---|" + "---:|" * len(runs[a.base][2]))
    for l in labels:
        print("| %s | " % l + " | ".join("%.4f" % runs[l][2].get(s, float("nan")) for s in sorted(runs[a.base][2]) if s <= a.max_step) + " |")
    print("\nMedian elapsed time per iteration, steps 11-%d (ms): " % a.max_step + ", ".join(
        "%s %.0f" % (l, sorted(v for k, v in runs[l][3].items() if 10 < k <= a.max_step)[
            len([k for k in runs[l][3] if 10 < k <= a.max_step]) // 2]) for l in labels))
    for x, y in pairs:
        first = next((s for s in steps if runs[x][0][s] != runs[y][0][s]), None)
        print("\n%s - %s: first step with a different loss: %s" % (x, y, first))
    W = 25
    print("\n## Milestones of the %d-step centred moving mean of d (steps)\n" % W)
    print("| pair | first < -0.005 | first < -0.01 | peak (step, d) | last < -0.01 | last < -0.005 | last < -0.002 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for x, y in pairs:
        d = {s: runs[x][0][s] - runs[y][0][s] for s in steps}
        mm = {s: sum(d[t] for t in range(s - W // 2, s + W // 2 + 1)) / W
              for s in steps if s - W // 2 >= 1 and s + W // 2 <= a.max_step}
        ks = sorted(mm)
        pk = min(ks, key=lambda s: mm[s])
        first = lambda th: next((s for s in ks if mm[s] < th), None)
        last = lambda th: next((s for s in reversed(ks) if mm[s] < th), None)
        print("| %s-%s | %s | %s | %d, %+.4f | %s | %s | %s |" % (x, y, first(-0.005), first(-0.01), pk, mm[pk],
                                                             last(-0.01), last(-0.005), last(-0.002)))
    for B in (50, 100):
        rows = []
        for x, y in pairs:
            for b0 in range(1, a.max_step + 1, B):
                d = [runs[x][0][s] - runs[y][0][s] for s in range(b0, b0 + B) if s in runs[x][0] and s in runs[y][0]]
                mu, se, se_ar, r1, n = block_stats(d)
                ss = [s for s in range(b0, b0 + B) if s in runs[y][0]]
                sm = sum(ss) / len(ss)
                lm = sum(runs[y][0][s] for s in ss) / len(ss)
                slope = sum((s - sm) * (runs[y][0][s] - lm) for s in ss) / sum((s - sm) ** 2 for s in ss)
                rows.append((x + "-" + y, b0, b0 + B - 1, runs[a.base][1][b0 + B - 1], mu, se, se_ar, r1, n, slope))
        with open(os.path.join(a.out, "loss_blocks%d.csv" % B), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pair", "first", "last", "lr_last", "mean_diff", "se", "se_ar1", "r1", "n",
                        "slope_ref_per_step", "steps_ahead"])
            for r in rows:
                w.writerow([r[0], r[1], r[2], "%.3e" % r[3]] + ["%.5f" % v for v in r[4:8]] + [r[8], "%.5f" % r[9],
                           "%.1f" % (r[4] / r[9]) if r[9] < 0 else ""])
        names = [x + "-" + y for x, y in pairs]
        print("\n## Training loss, paired difference per %d-step block: mean ± s.e.(AR1) (naive s.e. in the CSV)%s\n" % (
            B, "; (n) = steps ahead = mean / OLS slope of the second run's loss in the block" if B == 100 else ""))
        print("| steps | lr at end | " + " | ".join(names) + " |")
        print("|---|---:|" + "---:|" * len(names))
        for b0 in range(1, a.max_step + 1, B):
            cells = []
            for nm in names:
                r = next(r for r in rows if r[0] == nm and r[1] == b0)
                cells.append("%+.4f ± %.4f" % (r[4], r[6]) + (" (%.1f)" % (r[4] / r[9]) if B == 100 and r[9] < 0 else ""))
            print("| %d–%d | %.1e | " % (b0, b0 + B - 1, runs[a.base][1][b0 + B - 1]) + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
