"""Brief H5: choose ES's alpha for a target rate from the alpha smoke pack, then (h5_submit.sh) launch the 8-node run.
  python3.11 h5_choose.py <target bits/value> [--table]
Reads the codec CSVs (<run dir>/logs/xdc_codec/xdc_r*.csv: columns step, values, bits) of the four smoke runs
ES1.0 / 1.15 / 1.3 / 1.45 (pack 2) and ES1.6 / ES1.9 / ES2.3 / ES3.0 (pack 1) (-hsmoke-from500), bits per value over the coded steps 502-515 (all ranks, all parts),
interpolates ln(alpha) linearly in bits between the two bracketing points (extrapolates from the nearest two outside)
and prints alpha rounded to 2 decimals. Exits 1 if fewer than two smoke runs have complete rows."""
import csv
import glob
import math
import os
import sys

R = "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1"
ALPHAS = (1.0, 1.15, 1.3, 1.45, 1.6, 1.9, 2.3, 3.0)   # first four: second pack (31.12. 23:10), 1.42 bits fell below the first grid
FIRST, LAST = 502, 515


def rate(alpha):
    d = f"{R}-xdcES{alpha}ef-gdp2-max1000-hsmoke-from500/logs/xdc_codec"
    files = sorted(glob.glob(os.path.join(d, "xdc_r*.csv")))
    if not files:
        return None
    b = v = 0.0
    steps = set()
    for f in files:
        for r in csv.DictReader(open(f)):
            s = int(r["step"])
            if FIRST <= s <= LAST:
                b += float(r["bits"])
                v += float(r["values"])
                steps.add(s)
    if steps != set(range(FIRST, LAST + 1)) or v <= 0:
        return None
    return b / v


target = float(sys.argv[1])
pts = [(a, rate(a)) for a in ALPHAS]
if "--table" in sys.argv:
    for a, r in pts:
        print(f"ES:{a}  bits/value {r if r is None else round(r, 4)}", file=sys.stderr)
pts = [(a, r) for a, r in pts if r is not None]
if len(pts) < 2:
    sys.exit("fewer than two complete smoke runs")
pts.sort(key=lambda p: -p[1])          # bits fall with alpha
lo = None
for i in range(len(pts) - 1):
    if pts[i][1] >= target >= pts[i + 1][1]:
        lo = i
        break
if lo is None:
    lo = 0 if target > pts[0][1] else len(pts) - 2
(a1, b1), (a2, b2) = pts[lo], pts[lo + 1]
la = math.log(a1) + (target - b1) * (math.log(a2) - math.log(a1)) / (b2 - b1)
print(f"{math.exp(la):.2f}")
