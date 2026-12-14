"""Per-block summary of one joined run (join_segments.py's joined_windows.csv), e.g. 35B-A3B steps 1-1,500.
Standard library only.

    python3.11 front_blocks.py --csv data/35b-constlr-1500/joined_windows.csv --blocks 1:1500:100 > <out>.md

Per block and selection (all / dense / experts), over the block's 24-step windows (they end every 25 steps,
so four per 100-step block): the front >= 0.9 of each window (deepest bin down to which every bin has
uphill >= 0.9) and the deepest / shallowest of them, the mean uphill share of the top four bins (rank 1,
to 1%, 1-2%, 2-5% = the top 5 %), the mean rank-1 after/before (in-sample) and the mean training loss.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pingpong_front as pf  # noqa: E402

SELS = ("all", "dense", "experts")
TOP = 4


def fname(f):
    """Front as a bin edge; a front inside the first 1% is rank 1 (pf.edge_str prints it as 0.1%)."""
    return "rank 1" if 0 < f < 0.01 else pf.edge_str(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--blocks", default="1:1500:100")
    a = ap.parse_args()
    rows = {}
    for r in csv.DictReader(open(a.csv)):
        rows[(r["sel"], int(r["last"]), int(r["bin"]))] = r
    first, last, size = (int(x) for x in a.blocks.split(":"))
    blocks = [(lo, min(lo + size - 1, last)) for lo in range(first, last + 1, size)]
    ends = sorted({k[1] for k in rows if first <= k[1] <= last})

    print(f"## Per {size}-step block (windows of 24 steps ending every 25; means over the block's windows)\n")
    print("front ≥ 0.9 = deepest bin down to which every bin has uphill ≥ 0.9 ('none' = not even rank 1); per block the four windows' fronts and, in the summary table, deepest / shallowest.\n")
    print("| block | loss | " + " | ".join(f"front≥0.9 {s} (deepest / shallowest)" for s in SELS)
          + " | uphill top 4, all | rank-1 after/before, all |")
    print("|---|---:|" + "---|" * len(SELS) + "---|---:|")
    for lo, hi in blocks:
        ws = [e for e in ends if lo <= e <= hi]
        loss = sum(float(rows[("all", e, 0)]["lm_loss"]) for e in ws) / len(ws)
        cells = []
        for s in SELS:
            fh = [float(rows[(s, e, 0)]["front_hop"]) for e in ws]
            cells.append(f"{fname(max(fh))} / {fname(min(fh))}")
        up = [sum(float(rows[("all", e, b)]["uphill"]) for e in ws) / len(ws) for b in range(TOP)]
        ab = sum(float(rows[("all", e, 0)]["after_over_before_in"]) for e in ws) / len(ws)
        print(f"| {lo}–{hi} | {loss:.3f} | " + " | ".join(cells) + " | "
              + " ".join(f"{x:.2f}" for x in up) + f" | {ab:+.2f} |")

    for s in SELS:
        print(f"\n### {s}\n")
        print("| block | fronts ≥ 0.9 of the windows | uphill top 4 | rank-1 after/before | front<0 (min) |")
        print("|---|---|---|---:|---:|")
        for lo, hi in blocks:
            ws = [e for e in ends if lo <= e <= hi]
            fr = ", ".join(fname(float(rows[(s, e, 0)]["front_hop"])) for e in ws)
            up = [sum(float(rows[(s, e, b)]["uphill"]) for e in ws) / len(ws) for b in range(TOP)]
            ab = sum(float(rows[(s, e, 0)]["after_over_before_in"]) for e in ws) / len(ws)
            fn = min(float(rows[(s, e, 0)]["front_neg"]) for e in ws)
            print(f"| {lo}–{hi} | {fr} | " + " ".join(f"{x:.2f}" for x in up) + f" | {ab:+.2f} | {pf.edge_str(fn)} |")


if __name__ == "__main__":
    main()
