"""Paired train-loss gap of the in-loop codec runs against the reference run (same batches).

    python3 scripts/inloop_gap.py OUT_CSV REF_LOG LABEL=LOG[,LOG...] [LABEL=LOG ...]

Parses `iteration N/ ... lm loss: X` from the job logs (later logs override earlier ones for the
same step), pairs each step with the reference and prints mean gap per 50-step block with the
standard error of the block mean (per-step differences treated as independent, which they are not
quite: the gap is a slowly varying offset plus per-step noise; see the lag-1 autocorrelation).
Writes per-step rows (label, step, loss, ref, gap) to OUT_CSV. Standard library only.
"""

import csv
import math
import re
import sys

PAT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+)")


def parse(paths):
    out = {}
    for p in paths:
        with open(p, errors="replace") as f:
            for line in f:
                m = PAT.search(line)
                if m:
                    out[int(m.group(1))] = float(m.group(2))
    return out


def stats(x):
    n = len(x)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = sum(x) / n
    var = sum((v - mu) ** 2 for v in x) / max(n - 1, 1)
    ac = (sum((x[i] - mu) * (x[i + 1] - mu) for i in range(n - 1)) / (n - 1) / var) if n > 2 and var > 0 else float("nan")
    return mu, math.sqrt(var / n), ac


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    ref = parse([sys.argv[2]])
    rows = []
    for spec in sys.argv[3:]:
        lab, paths = spec.split("=", 1)
        run = parse(paths.split(","))
        steps = sorted(s for s in run if s in ref and s > 500)
        gaps = {s: run[s] - ref[s] for s in steps}
        rows += [dict(label=lab, step=s, loss=run[s], ref=ref[s], gap=gaps[s]) for s in steps]
        print(f"## {lab}: steps {steps[0]}-{steps[-1]} ({len(steps)})")
        print("| steps | n | mean gap | s.e. | lag-1 ac |")
        print("|---|---:|---:|---:|---:|")
        for b0 in range(501, 1001, 50):
            x = [gaps[s] for s in steps if b0 <= s < b0 + 50]
            if x:
                mu, se, ac = stats(x)
                print(f"| {b0}-{b0 + 49} | {len(x)} | {mu:+.4f} | {se:.4f} | {ac:+.2f} |")
        for b0 in range(501, 1001, 100):
            x = [gaps[s] for s in steps if b0 <= s < b0 + 100]
            if x:
                mu, se, _ = stats(x)
                print(f"| {b0}-{b0 + 99} (100) | {len(x)} | {mu:+.4f} | {se:.4f} | |")
        print()
    with open(sys.argv[1], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["label", "step", "loss", "ref", "gap"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
