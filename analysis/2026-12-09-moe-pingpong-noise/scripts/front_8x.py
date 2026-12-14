"""Ping-pong front of the 35B-A3B 8x-batch test, split dense / routed experts and by pipeline stage.

    python3 front_8x.py OUT_DIR LABEL:LOG_DIR:CENTRE[,CENTRE...] [...]

LOG_DIR holds adapt_r<rank>.csv (MUON_SPECTRAL=adapt, staggered format with dirs_after). Ranks 0-15 are
pipeline stage 0 (layers 0-20), 16-31 stage 1 (layers 21-39 + MTP) (default rank order, PP outermost; both
mock datacenters log every matrix). Experts = shape groups 1024x2048 and 2048x512 (routed + the shared expert,
which is 1 of 257 same-shape matrices per layer and kind); dense = every other group. Window width 24 line
steps centred as in pingpong_front.py ([c-11, c+12]); uphill share, after/before and the fronts come from
pingpong_front.window_stats / fronts. Writes OUT_DIR/front_split.csv and prints a table.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2026-12-08-pingpong-scaling", "scripts"))
import pingpong_front as pf  # noqa: E402

EXPERT = {(1024, 2048, -1), (2048, 512, -1)}
W = 24


def read(log_dir, ranks):
    per = defaultdict(lambda: defaultdict(float))
    files = sorted(glob.glob(os.path.join(log_dir, "adapt_r*.csv")))
    assert len(files) == 32, (log_dir, len(files))
    for path in files:
        if int(os.path.basename(path)[7:10]) not in ranks:
            continue
        for row in csv.DictReader(open(path)):
            g = (int(row["rows"]), int(row["cols"]), int(row["part"]))
            v = per[int(row["step"]), g, int(row["bin"])]
            for name in pf.SUMS:
                v[name] += float(row[name])
    return per


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    rows = []
    for spec in specs:
        label, log_dir, centres = spec.split(":")
        for stage, ranks in (("both", range(32)), ("s0", range(16)), ("s1", range(16, 32))):
            per = read(log_dir, set(ranks))
            steps = sorted({s for s, _, _ in per})
            groups = sorted({g for _, g, _ in per})
            for scope, gs in (("whole", groups), ("dense", [g for g in groups if g not in EXPERT]),
                              ("experts", [g for g in groups if g in EXPERT])):
                if stage != "both" and scope == "whole":
                    continue
                for c in map(int, centres.split(",")):
                    lo, hi = c - W // 2 + 1, c + W // 2
                    st = pf.window_stats(per, steps, gs, lo, hi)
                    fneg, fhop = pf.fronts(st)
                    n = sum(1 for s in steps if lo <= s <= hi)
                    rows.append({"run": label, "stage": stage, "scope": scope, "window": f"{lo}-{hi}", "steps": n,
                                 **{f"up{b}": round(x["uphill"], 4) for b, x in enumerate(st)},
                                 "ab_rank1": round(st[0]["after_over_before_in"], 4),
                                 "ab_to1": round(st[1]["after_over_before_in"], 4),
                                 "front_neg": fneg, "front_hop": fhop})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "front_split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'run':16s} {'st':4s} {'scope':7s} {'window':10s} {'n':>2s}  " + " ".join(f"{b[:6]:>6s}" for b in pf.BINS)
          + "  a/b r1  a/b<1%  f<0   f.9")
    for r in rows:
        print(f"{r['run']:16s} {r['stage']:4s} {r['scope']:7s} {r['window']:10s} {r['steps']:2d}  "
              + " ".join(f"{r[f'up{b}']:6.2f}" for b in range(8))
              + f"  {r['ab_rank1']:+6.2f}  {r['ab_to1']:+6.2f}  {pf.edge_str(r['front_neg']):>4s}  {pf.edge_str(r['front_hop']):>4s}")


if __name__ == "__main__":
    main()
