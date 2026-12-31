#!/usr/bin/env python3
"""Brief G0: one markdown table per quantity (blocks as rows, runs as columns) from data/g0_blocks.csv, which
g0_table.py writes. Standard library only.

    python3.11 -B analysis/2026-12-28-review-holes/scripts/g0_compact.py analysis/2026-12-28-review-holes/data/g0_blocks.csv

Columns: ctl = 5566130 for the gap and the uphill shares (its monitor), the control rerun 5733817 for |G|², cos and
the lags; damp = 5708349 for the gap, its rerun 5733819 for |G|², cos and the lags (no monitor in either).
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
blocks = list(dict.fromkeys(r["block"] for r in rows))
get = {(r["block"], r["run"]): r for r in rows}
RUNS = ["ctl", "B", "E", "S", "SB", "damp"]


def cell(block, run, key, spec):
    src = run
    if run == "damp" and key not in ("gap",):
        src = "damp-rerun"
    r = get.get((block, src))
    v = r.get(key, "") if r else ""
    return "–" if v == "" else format(float(v), spec)


def table(title, key, spec, runs=RUNS, note=""):
    print(f"**{title}**{note}\n")
    print("| block | " + " | ".join(runs) + " |")
    print("|---|" + "---|" * len(runs))
    for b in blocks:
        lab = b if not b.startswith("501-") or key == "gap" else "502-" + b.split("-")[1]
        print(f"| {lab} | " + " | ".join(cell(b, r, key, spec) for r in runs) + " |")
    print()


table("Paired gap, run − 5566130 (lm loss, block mean)", "gap", "+.4f")
table("|G|² of the Muon part (mean per step)", "G2", ".5f",
      note=" (ctl: control rerun 5733817, recorder; codec runs: codec CSV; damp: rerun 5733819, recorder)")
table("|G|² run / control", "G2_ratio_ctl", ".3f", runs=RUNS[1:])
table("cos(G_t, M_t−1)", "cosGM", "+.3f")
table("Whole lag-1 cosine", "lag1", "+.3f", runs=["ctl", "damp"], note=" (recorded only in the two reruns)")
table("Whole lag-2 cosine", "lag2", "+.3f", runs=["ctl", "damp"])
for b in ("rank 1", "to 1%", "1-2%", "2-5%"):
    table(f"Uphill share, bin {b}", f"up_{b}", ".3f", runs=RUNS[:5], note=" (monitor; none in the damp runs)" if b == "rank 1" else "")
