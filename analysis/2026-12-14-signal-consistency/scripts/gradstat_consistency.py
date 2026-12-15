"""Noise/signal ratio and step-to-step consistency of the gradient from the full GRADSTAT statistics.

    python3 gradstat_consistency.py --run LABEL:GBS:<run>/logs/gradstat [--run ...] \
        [--blocks 2-5,6-10,...] [--csv out.csv] [--steps-csv per_step.csv] > tables.md

Login node, numpy only. Input: the per-step, per-matrix statistics of the xdc-gradstat recorder
(stats_r*_s*.npz; instance-0 ranks only, every Muon matrix once). With a, b the two datacenters' own
half-batch gradients and G = (a + b) / 2 the reduced (pre-clip) gradient of step t, the recorder
stores aa = |a|^2, bb = |b|^2, ab = <a, b>, gg = |G|^2, mm = |M|^2, gm = <G, M> (M = momentum before
the step) and gg_lk = <G_t, G_{t-k}> for k = 1, 2, 4, 8.

Estimators per block of steps and kind of matrix (ratios of sums over the kind's matrices and the
block's steps; lag terms only where step t - k was recorded):

    S  = sum <a, b>                       |g|^2 (signal energy; unbiased, independent half-batches)
    N  = sum |a - b|^2 / 4                tr(Sigma) / B (noise energy of G)   [S + N = sum |G|^2 exactly]
    r  = N / S                            = B_simple / B (noise-to-signal ratio)
    noise share = N / (S + N) = r / (1 + r);   cos(G, g) = sqrt(S / (S + N)) = 1 / sqrt(1 + r)
    whole lag-k   wl_k = sum <G_t, G_{t-k}> / sqrt(sum |G_t|^2  sum |G_{t-k}|^2)
    signal lag-k  sl_k = sum <G_t, G_{t-k}> / sqrt(sum <a,b>_t  sum <a,b>_{t-k})
                  estimates <G_{t-k}, g_t> / (|g_{t-k}| |g_t|): the noise of step t is fresh (independent
                  batches), the noise of step t-k is not: it moved the weights and so g_t ("noise-kick
                  response"); sl_k = signal autocorrelation only where that response is negligible.
    momentum      cos(G, M) = sum gm / sqrt(sum gg sum mm); cos(g, M) = sum gm / sqrt(S sum mm)
                  (M_{t-1} does not contain step t's noise, so <G, M> is unbiased for <g, M>)
    river / hill / rest (shares of the signal energy, from sl_1, sl_2):
                  g_t = river (same sign at lags 1, 2) + hill (alternates every step) + rest (decorrelates
                  within a step):  river = (sl_1 + sl_2) / 2, hill = (sl_2 - sl_1) / 2, rest = 1 - sl_2;
                  the same split of |G|^2 from wl_1, wl_2 (then "rest" includes the noise).
Per step (pooled over the kind's matrices) the same quantities go to --steps-csv.
"""
import argparse
import csv
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np

LAGS = (1, 2, 4, 8)
FIELDS = ("aa", "bb", "ab", "gg", "mm", "gm") + tuple("gg_l%d" % k for k in LAGS)
ORDER = ("all", "attn_qkv", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
DEFAULT_BLOCKS = ("2-5,6-10,11-20,21-30,31-40,41-50,51-60,61-70,71-80,81-100,101-150,151-200,201-300,301-400,"
                  "401-500,501-600,601-700,701-800,801-900,901-1000,1001-1100,1101-1200,1201-1300,1301-1400,"
                  "1401-1500,1501-1600,1601-1700,1701-1800,1801-1900,1901-2000,2001-2100,2101-2200,2201-2300,"
                  "2301-2400")


def kind(name):
    if ".mtp." in name or name.startswith("mtp."):
        return "mtp"
    for key, k in (("linear_qkv", "attn_qkv"), ("linear_proj", "attn_proj"), ("in_proj", "gdn_in"),
                   ("out_proj", "gdn_out"), ("linear_fc1", "fc1"), ("linear_fc2", "fc2")):
        if key in name:
            return k
    return None


def load(path):
    """-> steps (sorted), kinds list, array [T, P, F] (float64), names."""
    files = sorted(glob.glob(os.path.join(path, "stats_r*_s*.npz")))
    if not files:
        sys.exit("no stats in %s" % path)
    rec = {}
    for f in files:
        z = np.load(f)
        fl = [str(x) for x in z["fields"]]
        idx = [fl.index(x) for x in FIELDS]
        assert tuple(int(x) for x in z["lags"]) == LAGS, z["lags"]
        names = [str(x) for x in z["names"]]
        for t, st in enumerate(z["steps"]):
            for j, n in enumerate(names):
                key = (int(st), n)
                if key in rec:  # the same matrix on another rank (should not happen: instance 0 only)
                    continue
                rec[key] = z["data"][t, j, idx].astype(np.float64)
    steps = sorted({s for s, _ in rec})
    names = sorted({n for _, n in rec if kind(n)})
    arr = np.full((len(steps), len(names), len(FIELDS)), np.nan)
    si = {s: i for i, s in enumerate(steps)}
    ni = {n: j for j, n in enumerate(names)}
    for (s, n), v in rec.items():
        if n in ni:
            arr[si[s], ni[n]] = v
    return steps, names, arr


def pooled(rows, prev):
    """rows: [steps, matrices, F] of one block and kind; prev: dict k -> ab of step t-k ([steps, matrices]).
    Returns a dict of the estimators (ratio of sums)."""
    F = {f: rows[..., i] for i, f in enumerate(FIELDS)}
    out = {}
    ok = np.isfinite(F["ab"]) & np.isfinite(F["gg"])
    S = F["ab"][ok].sum()
    N = ((F["aa"] + F["bb"] - 2 * F["ab"]) / 4)[ok].sum()
    Q = F["gg"][ok].sum()
    out.update(S=S, N=N, Q=Q, r=N / S if S > 0 else float("nan"), share=N / (S + N),
               cosGg=math.sqrt(S / (S + N)) if S > 0 else float("nan"), closure=(S + N) / Q - 1)
    for k in LAGS:
        x = F["gg_l%d" % k]
        gprev, sprev = prev[k]
        m = np.isfinite(x) & np.isfinite(gprev) & np.isfinite(sprev) & ok
        if m.sum() == 0:
            out["wl%d" % k] = out["sl%d" % k] = float("nan")
            continue
        num = x[m].sum()
        out["wl%d" % k] = num / math.sqrt(F["gg"][m].sum() * gprev[m].sum())
        den = F["ab"][m].sum() * sprev[m].sum()
        out["sl%d" % k] = num / math.sqrt(den) if den > 0 else float("nan")
    m = np.isfinite(F["gm"]) & np.isfinite(F["mm"]) & ok & (F["mm"] > 0)
    if m.sum():
        out["cGM"] = F["gm"][m].sum() / math.sqrt(F["gg"][m].sum() * F["mm"][m].sum())
        out["cgM"] = F["gm"][m].sum() / math.sqrt(F["ab"][m].sum() * F["mm"][m].sum()) if F["ab"][m].sum() > 0 else float("nan")
    else:
        out["cGM"] = out["cgM"] = float("nan")
    s1, s2, w1, w2 = out["sl1"], out["sl2"], out["wl1"], out["wl2"]
    out.update(river=(s1 + s2) / 2, hill=(s2 - s1) / 2, rest=1 - s2,
               riverG=(w1 + w2) / 2, hillG=(w2 - w1) / 2, restG=1 - w2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, help="LABEL:GBS:DIR")
    ap.add_argument("--blocks", default=DEFAULT_BLOCKS)
    ap.add_argument("--csv", default="")
    ap.add_argument("--steps-csv", default="")
    a = ap.parse_args()
    blocks = [tuple(int(x) for x in b.split("-")) for b in a.blocks.split(",")]
    cols = ("r", "share", "cosGg", "wl1", "wl2", "wl4", "wl8", "sl1", "sl2", "sl4", "sl8", "cGM", "cgM",
            "river", "hill", "rest", "riverG", "hillG", "restG", "closure")
    res = []
    per_step = []
    for spec in a.run:
        lab, gbs, path = spec.split(":", 2)
        steps, names, arr = load(path)
        kinds = np.array([kind(n) for n in names])
        si = {s: i for i, s in enumerate(steps)}
        ab = arr[..., FIELDS.index("ab")]
        gg = arr[..., FIELDS.index("gg")]
        # ab and gg of step t - k aligned to step t
        prev = {}
        for k in LAGS:
            pa = np.full_like(ab, np.nan)
            pg = np.full_like(gg, np.nan)
            for s, i in si.items():
                if s - k in si:
                    pa[i] = ab[si[s - k]]
                    pg[i] = gg[si[s - k]]
            prev[k] = (pg, pa)
        print("run %s: GBS %s, steps %d-%d (%d), %d matrices" % (lab, gbs, steps[0], steps[-1], len(steps), len(names)),
              file=sys.stderr)
        for kd in ORDER:
            sel = np.ones(len(names), bool) if kd == "all" else kinds == kd
            if not sel.any():
                continue
            for (b0, b1) in blocks:
                ts = [si[s] for s in range(b0, b1 + 1) if s in si]
                if not ts:
                    continue
                sub = arr[ts][:, sel]
                pv = {k: (prev[k][0][ts][:, sel], prev[k][1][ts][:, sel]) for k in LAGS}
                o = pooled(sub, pv)
                # per-step values within the block (pooled over the kind's matrices): median and s.e. of sl1, wl1
                vals = defaultdict(list)
                for t in ts:
                    po = pooled(arr[[t]][:, sel], {k: (prev[k][0][[t]][:, sel], prev[k][1][[t]][:, sel]) for k in LAGS})
                    for c in ("wl1", "sl1", "r"):
                        vals[c].append(po[c])
                    per_step.append([lab, gbs, kd, steps[t]] + ["%.6g" % po[c] for c in cols])
                for c in ("wl1", "sl1", "r"):
                    v = np.array([x for x in vals[c] if np.isfinite(x)])
                    o[c + "_med"] = float(np.median(v)) if len(v) else float("nan")
                    o[c + "_se"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
                res.append((lab, gbs, kd, b0, b1, len(ts), o))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            extra = ("wl1_med", "wl1_se", "sl1_med", "sl1_se", "r_med", "r_se", "S", "N", "Q")
            w.writerow(["label", "gbs", "kind", "first", "last", "steps"] + list(cols) + list(extra))
            for lab, gbs, kd, b0, b1, n, o in res:
                w.writerow([lab, gbs, kd, b0, b1, n] + ["%.5g" % o[c] for c in cols + extra])
    if a.steps_csv:
        with open(a.steps_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "gbs", "kind", "step"] + list(cols))
            w.writerows(per_step)
    # markdown: whole model per run; per kind for the main run
    f2 = lambda x: "%.2f" % x if np.isfinite(x) else ""  # noqa: E731
    f3 = lambda x: "%.3f" % x if np.isfinite(x) else ""  # noqa: E731
    for spec in a.run:
        lab = spec.split(":")[0]
        print("\n### %s, whole model (all Muon matrices)\n" % lab)
        print("| steps | r = B_simple/B | noise share | cos(G,g) | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 "
              "| cos(G,M) | cos(g,M) | river / hill / rest (signal) | river / hill / rest (|G|²) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for l, gbs, kd, b0, b1, n, o in res:
            if l != lab or kd != "all":
                continue
            print("| %d–%d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                b0, b1, f3(o["r"]), f2(o["share"]), f2(o["cosGg"]),
                " / ".join(f2(o["wl%d" % k]) for k in LAGS), " / ".join(f2(o["sl%d" % k]) for k in LAGS),
                f2(o["cGM"]), f2(o["cgM"]), " / ".join(f2(o[c]) for c in ("river", "hill", "rest")),
                " / ".join(f2(o[c]) for c in ("riverG", "hillG", "restG"))))
    for spec in a.run:
        lab = spec.split(":")[0]
        for col, title in (("r", "noise/signal r"), ("wl1", "whole lag-1 cosine"), ("sl1", "signal lag-1 (response) cosine"),
                           ("sl2", "signal lag-2 cosine"), ("hill", "hill share of the signal"),
                           ("river", "river share of the signal"), ("cgM", "cos(g, M)")):
            print("\n### %s, per kind: %s\n" % (lab, title))
            print("| steps | " + " | ".join(ORDER) + " |")
            print("|---" * (len(ORDER) + 1) + "|")
            byb = defaultdict(dict)
            for l, gbs, kd, b0, b1, n, o in res:
                if l == lab:
                    byb[(b0, b1)][kd] = o
            for (b0, b1) in sorted(byb):
                print("| %d–%d | " % (b0, b1) + " | ".join(
                    (f3 if col == "r" else f2)(byb[(b0, b1)][k][col]) if k in byb[(b0, b1)] else "" for k in ORDER) + " |")


if __name__ == "__main__":
    main()
