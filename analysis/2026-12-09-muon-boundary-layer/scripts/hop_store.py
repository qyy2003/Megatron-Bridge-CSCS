"""Hop store and start slopes per bin, BL vs Muon (stdlib; reads the outputs of controller.py and loss_paired.py).

    python3.11 -I hop_store.py --steps ../data/ctrl_steps_bins.csv --lr ../data/loss_steps.csv --base muon

Hop store (three-part split, analysis/2026-12-09-three-part-split §1): a direction that hops symmetrically with
step length d sits h d^2 / 8 above its line minimum, = lr |a| / 4 in the monitor's units (a = end slope times
Muon's Newton-Schulz factor o, step d = lr o). Under BL the step is f lr o, so the store is f lr |a| / 4; the log
has only per-bin sums, so S_BL is approximated as lr * (sum_c / dirs) * abs_after / 4 (f independent of |a|).
Printed per 100-step block (mean over steps): S per bin group (rank 1..2%, the rest) and the start-slope ratio
|b|/dir = before_in / dirs (in-sample slope along Muon's update before the step) BL / Muon for the top bins.
"""
import argparse
import csv
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", required=True)
    ap.add_argument("--lr", required=True)
    ap.add_argument("--base", required=True)
    a = ap.parse_args()
    lr = {}
    with open(a.lr) as fh:
        for row in csv.DictReader(fh):
            lr[int(row["step"])] = float(row["lr"])
    S = defaultdict(float)  # (run, block, group) -> store summed over steps
    B = defaultdict(float)  # (run, block, bin) -> before_in, dirs
    D = defaultdict(float)
    runs = []
    with open(a.steps) as fh:
        for row in csv.DictReader(fh):
            run, s, b = row["run"], int(row["step"]), int(row["bin"])
            if run not in runs:
                runs.append(run)
            dirs = float(row["dirs"])
            f = float(row["sum_c"]) / dirs if dirs else 1.0
            # line s scores the step taken at s - 1 (lr of that step)
            st = lr.get(s - 1, 0.0) * f * float(row["abs_after"]) / 4
            blk = (s - 1) // 100 * 100 + 1
            S[(run, blk, "top3" if b < 3 else "rest")] += st / 100
            B[(run, blk, b)] += float(row["before_in"])
            D[(run, blk, b)] += dirs
    blocks = sorted({k[1] for k in S})
    print("| steps | " + " | ".join("S top 3 bins %s" % r for r in runs) + " | " + " | ".join("S rest %s" % r for r in runs)
          + " | " + " | ".join("before/dir %s/%s rank1, to1%%, 1-2%%" % (r, a.base) for r in runs if r != a.base) + " |")
    print("|---|" + "---:|" * (2 * len(runs) + len(runs) - 1))
    for blk in blocks:
        cells = ["%.4f" % S[(r, blk, "top3")] for r in runs] + ["%.4f" % S[(r, blk, "rest")] for r in runs]
        for r in runs:
            if r == a.base:
                continue
            cells.append(", ".join("%.2f" % ((B[(r, blk, b)] / D[(r, blk, b)]) / (B[(a.base, blk, b)] / D[(a.base, blk, b)]))
                                   for b in range(3)))
        print("| %d–%d | " % (blk, blk + 99) + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
