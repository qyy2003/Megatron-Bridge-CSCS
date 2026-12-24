"""Check ADAMSTAT trace windows on real data (torch; run as a 1-GPU Slurm job, e.g. tests/run_dion_tests.sbatch with
TEST=<this file> NPROC=1 and the environment variables below).

TRACE_DIR  trace directory ($MBCSCS_CAP/traces/<run name>)
STAT_DIR   the run's logs/adamstat (adamstat.csv: per step and matrix aa, bb, gg, ...)
SRC        code snapshot whose train/adamstat.py wrote the traces (for read_moments / adam_moments)

Per window (pre moments at `first`, post moments at `last`):
  1. file set: halves i0 / i1 for every step of the window, pre / post moments of every rank (read_moments checks);
  2. halves against the recorder's own sums: |a|^2, |b|^2 per matrix from the bf16 files vs adamstat.csv aa, bb
     (float32 sums of the unrounded halves; bf16 rounding gives ~1e-3), and |(a+b)/2|^2 vs gg (the bf16-reduced G);
  3. replay: m, v from the pre moments over the window with G = (a + b)/2 and the files' clip factor c (skipped steps
     skipped) against the post moments: relative error per matrix (max) and pooled; Adam's step count continuity.
Exit 1 if a check fails (thresholds: file set exact; |a|^2 rel < 1e-2; replay pooled rel < 1e-2, per matrix < 5e-2).
"""
import collections
import csv
import glob
import math
import os
import re
import sys

import torch

SRC = os.environ["SRC"]
sys.path.insert(0, os.path.join(SRC, "train"))
import adamstat as A  # noqa: E402

TD, SD = os.environ["TRACE_DIR"], os.environ["STAT_DIR"]
fails = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        fails.append(name)


stat = collections.defaultdict(dict)
with open(os.path.join(SD, "adamstat.csv")) as f:
    for r in csv.DictReader(f):
        stat[int(r["step"])][r["name"]] = r
pres = sorted(int(re.search(r"mv_s(\d+)_pre", p).group(1)) for p in glob.glob(os.path.join(TD, "mv_s*_pre_r000.pt")))
posts = sorted(int(re.search(r"mv_s(\d+)_post", p).group(1)) for p in glob.glob(os.path.join(TD, "mv_s*_post_r000.pt")))
check("windows: one post per pre", len(pres) == len(posts) and all(a <= b for a, b in zip(pres, posts)), f"pre {pres} post {posts}")
dev = "cuda" if torch.cuda.is_available() else "cpu"
for first, last in zip(pres, posts):
    pre, post = A.read_moments(TD, first, "pre"), A.read_moments(TD, last, "post")
    check(f"[{first}-{last}] moments: {len(pre)} matrices pre, {len(post)} post", len(pre) == len(post) > 0)
    m = {k: x[0].to(dev).float() for k, x in pre.items()}
    v = {k: x[1].to(dev).float() for k, x in pre.items()}
    worst_a, worst_g, steps_ok, ta_prev = 0.0, 0.0, True, None
    for t in range(first, last + 1):
        fa = torch.load(os.path.join(TD, f"g_s{t:06d}_i0_r000.pt"), map_location="cpu")
        pb = glob.glob(os.path.join(TD, f"g_s{t:06d}_i1_r*.pt"))
        if len(pb) != 1:
            check(f"[{first}-{last}] halves b at step {t}", False, str(pb))
            break
        fb = torch.load(pb[0], map_location="cpu")
        if ta_prev is not None and fa["adam_step"] != ta_prev + (0 if fa["skipped"] else 1):
            steps_ok = False
        ta_prev = fa["adam_step"]
        st = stat.get(t, {})
        for name in fa["names"]:
            a, b = fa["own"][name].to(dev).float(), fb["own"][name].to(dev).float()
            G = (a + b) / 2
            r = st.get(name)
            if r is not None:
                for x, col in ((a, "aa"), (b, "bb")):
                    ref = float(r[col])
                    worst_a = max(worst_a, abs(float((x.double() ** 2).sum()) - ref) / max(ref, 1e-300))
                ref = float(r["gg"])
                worst_g = max(worst_g, abs(float((G.double() ** 2).sum()) - ref) / max(ref, 1e-300))
            if not fa["skipped"]:
                m[name], v[name] = A.adam_moments(m[name], v[name], G, fa["clip"], fa["b1"], fa["b2"])
        print(f"  t={t}: lr {fa['lr']:.3e} c {fa['clip']:.4f} adam step {fa['adam_step']:g} skipped {fa['skipped']} "
              f"loss {fa['loss']:.4f}", flush=True)
    check(f"[{first}-{last}] halves vs adamstat.csv: |a|^2, |b|^2 rel < 1e-2; |(a+b)/2|^2 vs gg rel < 1e-2",
          worst_a < 1e-2 and worst_g < 1e-2 and len(stat.get(first, {})) > 0, f"worst |a|^2 {worst_a:.1e}, gg {worst_g:.1e}")
    check(f"[{first}-{last}] Adam step count +1 per step", steps_ok)
    num_m = den_m = num_v = den_v = 0.0
    worst = 0.0
    for name, (Mp, Vp) in post.items():
        Mp, Vp = Mp.to(dev), Vp.to(dev)
        dm, dv = float((m[name] - Mp).double().norm() ** 2), float((v[name] - Vp).double().norm() ** 2)
        nm, nv = float(Mp.double().norm() ** 2), float(Vp.double().norm() ** 2)
        num_m, den_m, num_v, den_v = num_m + dm, den_m + nm, num_v + dv, den_v + nv
        worst = max(worst, math.sqrt(dm / max(nm, 1e-300)), math.sqrt(dv / max(nv, 1e-300)))
    rm, rv = math.sqrt(num_m / den_m), math.sqrt(num_v / den_v)
    check(f"[{first}-{last}] replay of m, v vs post moments: pooled rel < 1e-2, per matrix < 5e-2",
          rm < 1e-2 and rv < 1e-2 and worst < 5e-2, f"m {rm:.2e}, v {rv:.2e}, worst matrix {worst:.2e}")
print("ALL PASSED" if not fails else "FAILED: " + "; ".join(fails), flush=True)
sys.exit(1 if fails else 0)
