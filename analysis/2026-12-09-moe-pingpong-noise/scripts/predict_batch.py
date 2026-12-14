"""Predict the 35B routed experts' ping-pong front at k x GBS 512 from their B_simple and the 0.8B batch dial.

Mapping (README "Results: 0.8B batch dial", all matrices, blocks from step 301 on, to skip the early spread):
B_simple / GBS -> uphill share of the top four rank bins (rank 1, to 1%, 1-2%, 2-5%). Piecewise linear in
log(B_simple / GBS), clamped at both ends. Each expert matrix (stage 0 only, `--max-layer`) is mapped with its
own B_simple / (512 k) and the uphill shares are averaged over matrices (the front metric weighs every
matrix's directions alike); `pooled` maps the ratio-of-sums B_simple instead. Front = deepest bin down to
which every bin has uphill >= 0.9. `--growth f` multiplies B_simple (it grows as the loss falls faster).

    python3 predict_batch.py experts_from1000.csv [experts_from1500.csv ...] --max-layer 20
"""

import argparse
import csv

import numpy as np

# (B_simple / GBS, uphill rank 1, to 1%, 1-2%, 2-5%): 0.8B GBS 512 / 64 / 16, steps 301-1,000
DIAL = [
    (0.07, 1.00, 1.00, 1.00, 1.00),  # GBS 512, 501-600
    (0.13, 1.00, 1.00, 1.00, 1.00),  # GBS 512, 901-1000
    (0.45, 0.965, 0.97, 0.95, 0.905),  # GBS 64, 301-600 (0.44 / 0.46)
    (0.68, 0.98, 0.93, 0.90, 0.83),  # GBS 64, 701-800
    (0.95, 0.99, 0.91, 0.85, 0.79),  # GBS 64, 901-1000
    (1.9, 0.87, 0.78, 0.70, 0.63),  # GBS 16, 501-600
    (2.0, 0.85, 0.69, 0.63, 0.57),  # GBS 16, 701-800
    (3.0, 0.79, 0.63, 0.58, 0.54),  # GBS 16, 901-1000
]
BINS = ("rank 1", "1%", "2%", "5%")


def uphill(x):
    lx = np.log(np.clip(x, DIAL[0][0], DIAL[-1][0]))
    xs = np.log([d[0] for d in DIAL])
    return np.stack([np.interp(lx, xs, [d[1 + j] for d in DIAL]) for j in range(4)], axis=-1)


def front(u):
    name = "none"
    for j, b in enumerate(BINS):
        if u[j] < 0.9:
            break
        name = b
    return name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv", nargs="+")
    p.add_argument("--max-layer", type=int, default=20)
    p.add_argument("--gbs", type=float, default=512)
    p.add_argument("--growth", type=float, default=1.0)
    p.add_argument("--mult", default="1,2,4,8,16,32,64,128")
    args = p.parse_args()
    for fn in args.csv:
        rows = [r for r in csv.DictReader(open(fn)) if int(r["layer"]) <= args.max_layer]
        tr = np.array([float(r["tr_sigma"]) for r in rows])
        g2 = np.array([float(r["g2"]) for r in rows])
        be = np.where(g2 > 0, tr / np.where(g2 > 0, g2, 1), np.inf) * args.growth
        pooled = tr.sum() / g2.sum() * args.growth
        q = np.percentile(be, [10, 25, 50, 75, 90])
        print(f"\n{fn.split('/')[-1]}: {len(rows)} expert matrices (layers <= {args.max_layer}), growth {args.growth:g}; "
              f"pooled B_simple {pooled:.0f}; per-matrix 10/25/50/75/90% " + " / ".join(f"{v:.0f}" for v in q))
        print("| k x GBS | pooled B/GBS | pooled-mapped uphill (front) | matrix-averaged uphill (front) | "
              "share of matrices with B/GBS <= 0.45 |")
        print("|---|---:|---|---|---:|")
        for k in (float(x) for x in args.mult.split(",")):
            gbs = args.gbs * k
            up = uphill(pooled / gbs)
            um = uphill(be / gbs).mean(axis=0)
            fmt = lambda u: " ".join(f"{v:.2f}" for v in u) + f" ({front(u)})"  # noqa: E731
            print(f"| {k:g} ({gbs:.0f}) | {pooled / gbs:.2f} | {fmt(up)} | {fmt(um)} | {np.mean(be / gbs <= 0.45):.2f} |")


if __name__ == "__main__":
    main()
