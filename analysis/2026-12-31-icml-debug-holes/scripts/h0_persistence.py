"""Brief H0.1: Table 10's persistence caveat. On the half-batch trace windows of 5553596 (npz of
analysis/2026-12-14-signal-consistency, scripts/trace_consistency.py), per rank bin, over the reference steps of a window:

  persist10   = mean_{k=9..12} X_k / S_0                         (the table's "persistent share", as published)
  persist10n  = mean_{k=9..12} X_k / sqrt(S_0 S_k)               (normalized cosine persistence = mean of sl9..sl12)
  growth10    = mean_{k=9..12} sqrt(S_k / S_0)                   (persist10 = persist10n x growth10 when S_k / S_0 is
                                                                  flat over the four lags; printed: their product)
  sl1         = X_1 / sqrt(S_0 S_1)                              (signal lag-1 cosine, as Table 10)

X_k = sum_t c(G_t) c(G_{t+k}), S_k = sum_t [c(G_{t+k})^2 - c(d_{t+k})^2] (unbiased signal energy of G_{t+k} along the
basis-t directions), c(x) = u_i^T x v_i in the basis of N_{t-1}; sums over the bin's directions and the reference steps
(trace_consistency.bin_stats). Login node, numpy (venv-plots):
  venv-plots/bin/python -B h0_persistence.py [<npz dir>] [--csv <out.csv>]
"""
import csv
import math
import os
import sys

import numpy as np

ROOT = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
TC = os.path.join(ROOT, "analysis/2026-12-14-signal-consistency/scripts")
sys.path.insert(0, TC)
import trace_consistency as tc  # noqa: E402

args = [a for a in sys.argv[1:]]
out_csv = ""
if "--csv" in args:
    i = args.index("--csv"); out_csv = args[i + 1]; del args[i:i + 2]
npz_dir = args[0] if args else os.path.join(ROOT, "analysis/2026-12-14-signal-consistency/data/trace")

by_w = tc.load_windows(npz_dir)
KS = range(9, 13)
labels = tc.BIN_LABELS + ("diag", "offdiag", "whole")
rows = []
for first in sorted(by_w):
    zs = by_w[first]
    steps = [int(x) for x in zs[0]["steps"]]
    T = len(steps)
    acc = sum(z["acc"] for z in zs)
    cnt = sum(z["cnt"] for z in zs)
    grams = np.concatenate([z["grams"] for z in zs])
    a_g, c_g = acc.sum(1), cnt.sum(1)                       # group "all": every kind
    pacc, pcnt = tc.pseudo_bins(a_g, grams.sum(0), T)
    qi = {f: i for i, f in enumerate(tc.QF)}
    p0 = tc.KPOS.index(0)
    js = np.arange(1, T)
    for b, (A, C) in enumerate([(a_g, c_g)] * a_g.shape[1] + [(pacc, pcnt)] * pacc.shape[1]):
        bb = b if b < a_g.shape[1] else b - a_g.shape[1]
        if C[js, bb, tc.CF.index("ndir")].sum() == 0:
            continue
        o = {}
        vals, valsn, grow = [], [], []
        for k in KS:
            jk = js[js <= T - 1 - k]
            if not len(jk) or k not in tc.KPOS:
                break
            pk = tc.KPOS.index(k)
            X = A[jk, bb, pk, qi["X"]].sum()
            S0 = A[jk, bb, p0, qi["S"]].sum()
            Sk = A[jk, bb, pk, qi["S"]].sum()
            vals.append(X / S0)
            valsn.append(X / math.sqrt(S0 * Sk) if S0 > 0 and Sk > 0 else float("nan"))
            grow.append(math.sqrt(Sk / S0) if S0 > 0 and Sk > 0 else float("nan"))
        if len(vals) != len(KS):
            continue
        jk = js[js <= T - 2]
        X1 = A[jk, bb, tc.KPOS.index(1), qi["X"]].sum()
        S01 = A[jk, bb, p0, qi["S"]].sum() * A[jk, bb, tc.KPOS.index(1), qi["S"]].sum()
        rows.append({"window": "%d-%d" % (steps[0], steps[-1]), "bin": labels[b],
                     "sl1": X1 / math.sqrt(S01) if S01 > 0 else float("nan"),
                     "persist10": np.mean(vals), "persist10n": np.mean(valsn), "growth10": np.mean(grow),
                     "product": np.mean(valsn) * np.mean(grow)})

cols = ["window", "bin", "sl1", "persist10", "persist10n", "growth10", "product"]
print(" | ".join("%-10s" % c for c in cols))
for r in rows:
    print(" | ".join(("%-10s" % r[c]) if isinstance(r[c], str) else "%10.3f" % r[c] for c in cols))
if out_csv:
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: (r[c] if isinstance(r[c], str) else "%.4f" % r[c]) for c in cols})
