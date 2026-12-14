"""Per-100-step-block front summary of several runs' front_windows.csv (pingpong_front.py, 20-step windows
tiling the run), side by side per kind of matrix. Standard library only.

    python3.11 front_dial.py --data <dir with LABEL/front_windows.csv> --labels gbs16,gbs64,gbs512 \
        [--blocks 1:1000:100] [--bins 4] > front_dial.md

Per block, label and kind, over the block's windows (centre in the block):
    front    deepest / shallowest front_hop (uphill >= 0.9 in every bin down to it) of the windows
    up       uphill share of the top --bins bins, pooled (sum uphill / sum dirs_after over the windows)
    r        sum after / sum abs_after per bin (top bins)
    a/b      sum after / sum before_in per bin (top bins)
    A, |A|   mean after and mean |after| per scored direction, rank-1 bin (and top-4 pooled in the csv)
CSV with every bin: <data>/front_dial_blocks.csv.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "2026-12-08-pingpong-scaling", "scripts"))
import pingpong_front as pf  # noqa: E402


def fname(f):
    if f <= 0:
        return "none"
    return "rank 1" if f < 0.01 else pf.edge_str(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--blocks", default="1:1000:100")
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--kinds", default="all")
    a = ap.parse_args()
    labels = a.labels.split(",")
    first, last, size = (int(x) for x in a.blocks.split(":"))
    blk = lambda c: (c - first) // size  # noqa: E731
    acc = defaultdict(lambda: defaultdict(float))   # (label, kind, block, bin) -> sums
    fr = defaultdict(list)                          # (label, kind, block) -> fronts of the windows
    loss = defaultdict(list)
    kinds = []
    for lab in labels:
        seen = set()
        for r in csv.DictReader(open(os.path.join(a.data, lab, "front_windows.csv"))):
            c = int(r["centre"])
            if not first <= c <= last or r["dirs_after"] in ("", "0"):
                continue
            k, b, bi = r["kind"], blk(c), int(r["bin"])
            if k not in kinds:
                kinds.append(k)
            s = acc[(lab, k, b, bi)]
            n = float(r["dirs_after"])
            s["n"] += n
            s["up"] += float(r["uphill"]) * n
            for f in ("after", "abs_after", "before_in"):
                s[f] += float(r[f])
            if (lab, k, c) not in seen:
                seen.add((lab, k, c))
                fr[(lab, k, b)].append(float(r["front_hop"]))
                if k == "all" and r["lm_loss"] not in ("", "nan"):
                    loss[(lab, b)].append(float(r["lm_loss"]))
    nb = (last - first) // size + 1
    out = open(os.path.join(a.data, "front_dial_blocks.csv"), "w", newline="")
    w = csv.writer(out)
    w.writerow(["label", "kind", "block_first", "block_last", "bin", "name", "dirs_after", "uphill", "r",
                "after_over_before_in", "mean_after", "mean_abs_after", "mean_before_in", "front_deep", "front_shallow"])
    for lab in labels:
        for k in kinds:
            for b in range(nb):
                f = fr.get((lab, k, b), [])
                for bi in range(len(pf.BINS)):
                    s = acc.get((lab, k, b, bi))
                    if not s or not s["n"]:
                        continue
                    w.writerow([lab, k, first + b * size, first + (b + 1) * size - 1, bi, pf.BINS[bi], int(s["n"]),
                                f"{s['up'] / s['n']:.4f}", f"{pf.ratio(s['after'], s['abs_after']):+.4f}",
                                f"{pf.ratio(s['after'], s['before_in']):+.4f}", f"{s['after'] / s['n']:.4e}",
                                f"{s['abs_after'] / s['n']:.4e}", f"{s['before_in'] / s['n']:.4e}",
                                f"{max(f):.4f}" if f else "", f"{min(f):.4f}" if f else ""])
    out.close()
    sel = kinds if a.kinds == "all-kinds" else a.kinds.split(",")
    top = range(a.bins)
    for k in sel:
        print(f"\n### {k}\n")
        print("| block | " + " | ".join(f"{lab} loss | {lab} front deep/shallow | {lab} uphill top {a.bins} | "
                                        f"{lab} r top {a.bins} | {lab} a/b top {a.bins}" for lab in labels) + " |")
        print("|---" * (1 + 5 * len(labels)) + "|")
        for b in range(nb):
            cells = [f"{first + b * size}–{first + (b + 1) * size - 1}"]
            for lab in labels:
                f = fr.get((lab, k, b), [])
                lo = loss.get((lab, b))
                cells.append(f"{sum(lo) / len(lo):.2f}" if lo else "")
                cells.append(f"{fname(max(f))} / {fname(min(f))}" if f else "")
                ss = [acc.get((lab, k, b, bi)) for bi in top]
                cells.append(" ".join(f"{s['up'] / s['n']:.2f}" if s and s["n"] else "–" for s in ss))
                cells.append(" ".join(f"{pf.ratio(s['after'], s['abs_after']):+.2f}" if s else "–" for s in ss))
                cells.append(" ".join(f"{pf.ratio(s['after'], s['before_in']):+.2f}" if s else "–" for s in ss))
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
