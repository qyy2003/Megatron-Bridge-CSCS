"""Side by side: two joined runs over the same steps (e.g. 35B-A3B 501-1,000 at constant LR vs decaying LR).
Reads the joined_windows.csv of join_segments.py for both runs and the two job logs (training lm loss).
Standard library only.

    python3.11 compare_lr.py --a "const LR:data/35b-constlr-1000/joined_windows.csv:logs/<5575983 log>" \
        --b "decaying LR:data/35b-1000/joined_windows.csv:logs/<5574242 log>" --blocks 501:1000:100 > <out>.md

Per 100-step block and selection (all / dense / experts): LR at the block's first and last step, mean
training loss, uphill share of the top four bins (rank 1, to 1%, 1-2%, 2-5%) and rank-1 after/before
(in-sample) as the mean over the block's 24-step windows (the windows end every 25 steps, so four per
block). Then the fronts (deepest bin down to which every bin has uphill >= 0.9) per window end.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pingpong_front as pf  # noqa: E402

SELS = ("all", "dense", "experts")
TOP = 4


def load(spec):
    label, path, log = spec.split(":", 2)
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[(r["sel"], int(r["last"]), int(r["bin"]))] = r
    lr, loss = pf.read_joblogs([log])
    return label, rows, lr, loss


def edge(f):
    return pf.edge_str(float(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a", required=True, help="LABEL:JOINED_CSV:JOB_LOG")
    ap.add_argument("--b", required=True, help="LABEL:JOINED_CSV:JOB_LOG")
    ap.add_argument("--blocks", default="501:1000:100")
    a = ap.parse_args()
    runs = [load(a.a), load(a.b)]
    first, last, size = (int(x) for x in a.blocks.split(":"))
    blocks = [(lo, min(lo + size - 1, last)) for lo in range(first, last + 1, size)]
    ends = sorted({k[1] for k in runs[0][1] if first <= k[1] <= last})
    la, lb = runs[0][0], runs[1][0]

    print(f"## {la} vs {lb}: per {size}-step block (mean of the block's 24-step windows)\n")
    print(f"| block | LR {la} | LR {lb} | loss {la} | loss {lb} | Δ loss ({lb} − {la}) |")
    print("|---|---|---|---:|---:|---:|")
    for lo, hi in blocks:
        cells = []
        for _, _, lr, _ in runs:
            cells.append(f"{lr[lo]:.2e} → {lr[hi]:.2e}")
        means = []
        for _, _, _, loss in runs:
            v = [loss[s] for s in range(lo, hi + 1) if s in loss]
            means.append(sum(v) / len(v))
        print(f"| {lo}–{hi} | {cells[0]} | {cells[1]} | {means[0]:.4f} | {means[1]:.4f} | {means[1] - means[0]:+.4f} |")

    for sel in SELS:
        print(f"\n### {sel}\n")
        print(f"| block | uphill top 4, {la} | uphill top 4, {lb} | Δ uphill ({lb} − {la}) | rank-1 after/before, {la} | {lb} |")
        print("|---|---|---|---|---:|---:|")
        for lo, hi in blocks:
            ws = [e for e in ends if lo <= e <= hi]
            ups, abs_ = [], []
            for _, rows, _, _ in runs:
                ups.append([sum(float(rows[(sel, e, b)]["uphill"]) for e in ws) / len(ws) for b in range(TOP)])
                abs_.append(sum(float(rows[(sel, e, 0)]["after_over_before_in"]) for e in ws) / len(ws))
            f = lambda xs: " ".join(f"{x:.2f}" for x in xs)
            d = " ".join(f"{y - x:+.2f}" for x, y in zip(*ups))
            print(f"| {lo}–{hi} | {f(ups[0])} | {f(ups[1])} | {d} | {abs_[0]:+.2f} | {abs_[1]:+.2f} |")

    print("\n## Front ≥ 0.9 per window (deepest bin down to which every bin has uphill ≥ 0.9; 0.1% = rank 1 only)\n")
    print("| window | " + " | ".join(f"{s}, {lab}" for s in SELS for lab in (la, lb)) + " |")
    print("|---|" + "---:|" * (2 * len(SELS)))
    for e in ends:
        cells = [edge(rows[(s, e, 0)]["front_hop"]) for s in SELS for _, rows, _, _ in runs]
        r0 = runs[0][1][("all", e, 0)]
        print(f"| {r0['first']}–{e} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
