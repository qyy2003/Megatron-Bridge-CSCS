#!/usr/bin/env python3
"""README 9.1 step 520: per-step |G|^2, S = <a,b>, N = |d|^2 of the matrices matching a regex, in the norm-only run
5604231 (old) and the lag run 5633937 (new). Login node, numpy:
  python3 scripts/step520_norms_check.py 'decoder\.layers\.0\..*in_proj' > data/9b/step520_layer0_in.txt
"""
import glob, re, sys
import numpy as np
from collections import defaultdict
def load(path, pat):
    acc = defaultdict(float)
    for f in sorted(glob.glob(path + "/norms_r*_s*.npz")):
        d = np.load(f); inst = int(d["instance"]); fl = [str(x) for x in d["fields"]]
        ia, ig = fl.index("aa"), fl.index("gg")
        gids = [str(g) for g in d["gids"]]
        for t, s in enumerate(d["steps"]):
            for i, g in enumerate(gids):
                if re.search(pat, g):
                    acc[(inst, int(s), "aa")] += d["data"][t, i, ia]
                    if inst == 0: acc[(int(s), "gg")] += d["data"][t, i, ig]
    steps = sorted({k[0] for k in acc if len(k) == 2})
    out = {}
    for s in steps:
        gg = acc[(s, "gg")]; a0 = acc[(0, s, "aa")]; a1 = acc[(1, s, "aa")]
        S = 2 * gg - (a0 + a1) / 2; N = (a0 + a1) / 4 - S / 2
        out[s] = (gg, S, N)
    return out
R = "/capstor/scratch/cscs/yqin/mbcscs/runs/"
pat = sys.argv[1]
old = load(R + "train-q35-9b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max520-gnorms-from500/logs/gradnorms", pat)
new = load(R + "train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gnorms-gdp2-max524-glags-from500/logs/gradnorms", pat)
for s in sorted(set(old) | set(new)):
    o = old.get(s); n = new.get(s)
    f = lambda x: "%.3e/%.3e/%.3e" % x if x else "-"
    rd = abs(o[0] - n[0]) / n[0] if (o and n) else float("nan")
    print(s, "old |G|2/S/N", f(o), " new", f(n), " rel|G|2 diff %.1e" % rd)
