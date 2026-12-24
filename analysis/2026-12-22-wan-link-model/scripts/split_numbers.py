"""Desk numbers for the dictionary/index ideas, from the snapshot bench's raw CSVs (no GPU)."""
import csv, glob, math, os, sys
from collections import defaultdict
raw = sys.argv[1]
FR = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
BN = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
def cuts(k):
    c = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in FR]
    for i in range(1, len(c)): c[i] = max(c[i], c[i - 1])
    return c
def rd(p):
    out = []
    for f in sorted(glob.glob(os.path.join(raw, p + "_e*_p*.csv"))):
        out += list(csv.DictReader(open(f)))
    return out
bins, two = rd("bins"), rd("two")
info = {}
for r in bins:
    info[(r["eval0"], r["t"], r["pid"], int(r["bin"]))] = (int(r["values"]), float(r["Saa"]), float(r["Sbb"]), float(r["Sab"]), int(r["m"]), int(r["n"]), r["kind"])
for w in ("494", "1004"):
    n_b = defaultdict(float); bu = defaultdict(float); bc = defaultdict(float)
    useful = defaultdict(float); shannon = defaultdict(float); wz = defaultdict(float); sq = defaultdict(float)
    for r in two:
        if r["eval0"] != w or float(r["cf"]) != 1.0 or float(r["ratio"]) != 1.0: continue
        b = int(r["bin"]); n, saa, sbb, sab, m, nn, kind = info[(w, r["t"], r["pid"], b)]
        if n == 0: continue
        eu, tu, ec, tc = (float(r[x]) for x in ("d_ent_u", "d_tab_u", "d_ent_c", "d_tab_c"))
        n_b[b] += n; bu[b] += eu + tu; bc[b] += min(eu + tu, ec + tc) + 1
        s2 = max(sab / n, 0.0); sig2 = saa / n - sab / n
        if sig2 > 0:
            q = s2 / sig2
            useful[b] += n * 0.5 * math.log2(1 + q)                 # I(gradient value; its signal)
            shannon[b] += n * 0.5 * math.log2(2 * (1 + q))           # R(D) at D = half the datacenter's noise
            wz[b] += n * 0.5 * math.log2((1 + q) ** 2 / (1 + 2 * q)) # saving with the receiver's own gradient as side information
        c = cuts(m); a, e = c[b], c[b + 1]
        sq_vals = (e - a) * (2 * m - a - e)                          # part of the bin's L-shape inside the m x m block
        sq[b] += sq_vals
    N = sum(n_b.values())
    print(f"\n== window {w}: datacenter A's message at B's cap, {N/4:,.0f} values per step")
    print("bin        values  bits plain  bits cond  signal-info  Shannon R(D)  WZ saving  square-block share")
    for b in range(8):
        print(f"{BN[b]:9s} {100*n_b[b]/N:6.1f}%  {bu[b]/n_b[b]:9.3f}  {bc[b]/n_b[b]:9.3f}  {useful[b]/n_b[b]:10.3f}  {shannon[b]/n_b[b]:11.3f}  {wz[b]/n_b[b]:9.3f}  {sq[b]/n_b[b]:8.3f}")
    tot = lambda d, bs: sum(d[b] for b in bs) / N
    for name, bs in (("all", range(8)), ("head = top 1% (bins 0-1)", (0, 1)), ("head = top 5% (bins 0-3)", range(4)), ("bulk (bins 4-7)", range(4, 8))):
        print(f"{name:28s} values {100*sum(n_b[b] for b in bs)/N:5.1f}%  plain {tot(bu, bs):.3f}  cond {tot(bc, bs):.3f}  signal-info {tot(useful, bs):.3f}  Shannon {tot(shannon, bs):.3f}  WZ saving {tot(wz, bs):.3f}  bits in square block (plain) {sum(bu[b]*sq[b]/n_b[b] for b in bs)/N:.3f}")
# shapes
parts = {}
for r in bins:
    if r["eval0"] == "1004" and r["t"] == "1004": parts[r["pid"]] = (int(r["m"]), int(r["n"]), r["kind"])
tot_mn = sum(m * n for m, n, _ in parts.values()); tot_mm = sum(m * m for m, n, _ in parts.values())
print(f"\n== shapes: {len(parts)} parts, {tot_mn:,} values; square block m x m holds {100*tot_mm/tot_mn:.1f}% of the values; symmetric half {100*tot_mm/tot_mn/2:.1f}%")
bk = defaultdict(lambda: [0, 0, 0, set()])
for m, n, k in parts.values():
    kk = k.split("#")[0] if "#" not in k else k
    bk[kk][0] += m * n; bk[kk][1] += m * m; bk[kk][2] += 1; bk[kk][3].add((m, n))
for k, (mn, mm, cnt, shp) in sorted(bk.items(), key=lambda x: -x[1][0]):
    print(f"  {k:28s} {cnt:3d} parts {sorted(shp)!s:30s} {100*mn/tot_mn:5.1f}% of values, square share {100*mm/mn:5.1f}%")
