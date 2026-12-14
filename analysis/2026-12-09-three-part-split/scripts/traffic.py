#!/usr/bin/env python3
"""Value-weighted class shares: a direction of an m x n matrix (k = min(m, n) directions) costs max(m, n)
values when sent in the shared basis of the previous step (U_T^T G). Reads data/classes50.csv."""
import collections, csv, sys
src = sys.argv[1] if len(sys.argv) > 1 else "data/classes50.csv"
val = collections.defaultdict(lambda: collections.Counter())
dirs = collections.defaultdict(lambda: collections.Counter())
for r in csv.DictReader(open(src)):
    m, n = r["group"].split("/")[0].split("x")
    big = max(int(m), int(n))
    val[r["steps"]][r["class"]] += int(r["dirs"]) * big
    dirs[r["steps"]][r["class"]] += int(r["dirs"])
print("| steps | hop: share of directions | hop: share of values | over | desc | noise | weak |")
print("|---|---:|---:|---:|---:|---:|---:|")
for s in val:
    V = sum(val[s].values()); D = sum(dirs[s].values())
    print(f"| {s} | {dirs[s]['hop'] / D * 100:.0f}% | {val[s]['hop'] / V * 100:.0f}% | {val[s]['over'] / V * 100:.0f}% | "
          f"{val[s]['desc'] / V * 100:.0f}% | {val[s]['noise'] / V * 100:.0f}% | {val[s]['weak'] / V * 100:.0f}% |")
