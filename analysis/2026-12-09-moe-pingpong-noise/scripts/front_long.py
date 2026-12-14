"""Front per 100-step block and kind from front_dial.py's front_dial_blocks.csv, compact markdown (stdlib only).

    python3.11 front_long.py <data>/front_dial_blocks.csv [--label joined] > front_long.md

Table 1 (all matrices): front deepest / shallowest of the block's windows, uphill share of every bin.
Table 2 (per kind): front deepest / shallowest · uphill of rank 1 | 10-25% | 25-50% | 50-100%.
"""
import csv
import sys
from collections import defaultdict


def fn(f):
    f = float(f)
    return "none" if f <= 0 else ("rank 1" if f < 0.01 else f"{100 * f:.0f}%")


def main():
    path = sys.argv[1]
    label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else None
    up, fr, kinds, blocks = defaultdict(dict), {}, [], []
    for r in csv.DictReader(open(path)):
        if label and r["label"] != label:
            continue
        k, b = r["kind"], (int(r["block_first"]), int(r["block_last"]))
        if k not in kinds:
            kinds.append(k)
        if b not in blocks:
            blocks.append(b)
        up[(k, b)][int(r["bin"])] = float(r["uphill"])
        fr[(k, b)] = f"{fn(r['front_deep'])} / {fn(r['front_shallow'])}"
    names = ("rank 1", "to 1%", "1–2%", "2–5%", "5–10%", "10–25%", "25–50%", "50–100%")
    print("| block | front | " + " | ".join(names) + " |")
    print("|---" * (2 + len(names)) + "|")
    for b in blocks:
        u = up[("all", b)]
        print(f"| {b[0]}–{b[1]} | {fr[('all', b)]} | " + " | ".join(f"{u[i]:.2f}" for i in range(8)) + " |")
    print()
    ks = [k for k in kinds if k != "all"]
    print("| block | " + " | ".join(ks) + " |")
    print("|---" * (1 + len(ks)) + "|")
    for b in blocks:
        cells = []
        for k in ks:
            u = up.get((k, b), {})
            cells.append(f"{fr[(k, b)]} · " + " ".join(f"{u[i]:.2f}" for i in (0, 5, 6, 7)) if u else "")
        print(f"| {b[0]}–{b[1]} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
