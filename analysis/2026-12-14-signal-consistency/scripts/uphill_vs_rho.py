"""Uphill share against the per-bin 2/sqrt(r) over all (kind, rank bin) points of the given windows (stdlib).

    python3 scripts/uphill_vs_rho.py data/trace_bins.csv 450-497,1000-1047,1900-1947,2380-2395 > data/uphill_vs_rho.md
"""
import csv
import math
import sys

KINDS = ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_qkv", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
BINS = ("r1", "-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
EDGES = (0, 2, 3, 4, 5, 6, 8, 10, 14, 20, 40, 1e9)
path, wins = sys.argv[1], sys.argv[2].split(",")
pts = []
for r in csv.DictReader(open(path)):
    if r["window"] in wins and r["group"] in KINDS and r["bin"] in BINS and r["rho_hop"] and r["up"]:
        pts.append((float(r["rho_hop"]), float(r["up"]), float(r["ndir"]), r["window"]))
print("windows %s: %d (kind, bin, window) points; uphill = direction-weighted mean\n" % (",".join(wins), len(pts)))
print("| 2/√r | points | directions per step | uphill share (mean, min–max) |")
print("|---|---|---|---|")
for lo, hi in zip(EDGES[:-1], EDGES[1:]):
    sel = [p for p in pts if lo <= p[0] < hi]
    if not sel:
        continue
    w = sum(p[2] for p in sel)
    up = sum(p[1] * p[2] for p in sel) / w
    print("| %s–%s | %d | %.0f | %.2f (%.2f–%.2f) |" % (lo, "∞" if hi > 1e8 else hi, len(sel), w, up,
                                                    min(p[1] for p in sel), max(p[1] for p in sel)))
