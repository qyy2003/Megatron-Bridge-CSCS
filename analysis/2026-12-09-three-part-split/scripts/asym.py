#!/usr/bin/env python3
"""Net-descent fraction of the hop per rank bin: (s0 + s1) / (s0 - s1), s0 = rho * before_in (cross-fit start
slope), s1 = after of the next row; block sums over steps_bins.csv. 0 = symmetric hop (no work), 1 = no overshoot."""
import collections, csv, sys
src = sys.argv[1] if len(sys.argv) > 1 else "data/steps_bins.csv"
acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
for r in csv.DictReader(open(src)):
    t = int(r["step"]); blk = (t - 1) // 100
    lr = float(r["lr"])
    s0 = lr * float(r["rho"]) * float(r["before_in"]); s1 = lr * float(r["after_next"])
    a = acc[(blk, r["bin"])]; a[0] += s0; a[1] += s1; a[2] += lr * float(r["before_in"])
bins = ["rank1", "to1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%"]
print("(s0 + s1) / (s0 - s1) per 100 steps: 0 = symmetric hop, > 1 = the step stops short of the line minimum (s1 > 0)\n")
print("| steps | " + " | ".join(bins) + " |"); print("|---|" + "---:|" * len(bins))
for blk in range(10):
    print(f"| {blk * 100 + 1}-{blk * 100 + 100} | " + " | ".join(
        f"{(acc[(blk, b)][0] + acc[(blk, b)][1]) / (acc[(blk, b)][0] - acc[(blk, b)][1]):+.2f}" for b in bins) + " |")
