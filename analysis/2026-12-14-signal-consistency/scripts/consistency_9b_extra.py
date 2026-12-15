#!/usr/bin/env python3
"""Extra read-outs for README §9 (9B consistency), on top of consistency_9b.py's tables.

  python3 scripts/consistency_9b_extra.py --run from500:<run a>/logs/gradnorms --run from1000:<run b>/logs/gradnorms \
      --pp 2 --event from500:520 > data/9b/extra.md

1. Resume: which steps enter each lag; first vs second half of the 24 steps (model, kinds, stages).
2. A one-step event (--event LABEL:STEP): per-kind signal energy and lag-1 at that step, and the block estimates
   without the step (its own terms and every lag pair that contains it removed).
3. Absolute energies: mean per-step |g|^2 = sum <a,b> (S) and noise tr Sigma/B = sum |d|^2 (N) per cell and run, and
   the growth run2/run1 (S x, N x, r x = N x / S x) with s.e. from the two runs' jackknifes (independent runs).
4. Jackknife group size: s.e. of the model's r, signal lag-1, hill, cos(g,M) for groups of 1, 2, 3, 4, 6 steps.

Uses consistency_9b's reader/terms and layer_profiles' estimators (login node, numpy).
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import consistency_9b as c9  # noqa: E402
from layer_profiles import TI, LAGS, estimate, jackknife  # noqa: E402

QS = ("r", "sl1", "sl2", "hill", "river", "cgM", "wl1")


def f2(x, s=None, d=2):
    if not np.isfinite(x):
        return "–"
    t = ("%.*f" % (d, x)).replace("-", "−")
    if d == 2:
        t = t.replace("0.", ".", 1)
    if s is not None and np.isfinite(s):
        t += "±" + ("%.*f" % (d, s)).replace("0.", ".", 1)
    return t


def cells(run):
    names, st = run["names"], np.array([run["stage"][g] for g in run["names"]])
    ks = np.array([c9.kind(g) for g in names], dtype=object)
    out = [("model", np.ones(len(names), bool))]
    out += [(k, ks == k) for k in c9.KINDS if (ks == k).any()]
    out += [("stage%d" % s, st == s) for s in sorted(set(st.tolist()))]
    lay = [c9.layer_slot(g) for g in names]
    out += [("attn layers", np.array([t == "A" or (l != "mtp" and l is not None and False) for l, _, t in lay]))]
    # pools by mixer type of the layer (attention layer = every 4th, from layer 3), as consistency_9b's table 4
    _, typ = c9.cells(names)
    out = out[:-1]
    out += [("attn layers", np.array([typ.get(l, "") == "A" and l != "mtp" for l, _, _ in lay])),
            ("gdn layers", np.array([typ.get(l, "") == "G" for l, _, _ in lay]))]
    return out


def mask_step(T, steps, s0):
    """zero every term of step s0 and every lag-k pair (s0, s0+k) (stored at row s0+k)."""
    T = T.copy()
    si = {s: i for i, s in enumerate(steps)}
    if s0 in si:
        T[si[s0], :, :TI["Sall"]] = 0.0
    for k in LAGS:
        if s0 + k in si:
            for c in ("X", "G", "P", "A", "B"):
                T[si[s0 + k], :, TI["%s%d" % (c, k)]] = 0.0
    return T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--pp", type=int, default=2)
    ap.add_argument("--group", type=int, default=2)
    ap.add_argument("--event", action="append", default=[], help="LABEL:STEP")
    a = ap.parse_args()
    runs = []
    for spec in a.run:
        lab, p = spec.split(":", 1)
        run = c9.read_run(p, a.pp)
        runs.append((lab, run, c9.terms_of(run)))
    out = sys.stdout

    out.write("# 9B consistency: extra read-outs (scripts/consistency_9b_extra.py)\n\n")
    # 1. lag coverage and halves
    out.write("## 1. Steps per lag and first vs second half\n\n")
    for lab, run, T in runs:
        st = run["steps"]
        cov = []
        for k in LAGS:
            rows = [s for i, s in enumerate(st) if np.any(T[i, :, TI["X%d" % k]] != 0)]
            cov.append("lag %d: pairs (t−%d, t) for t = %d–%d (%d)" % (k, k, rows[0], rows[-1], len(rows)) if rows
                       else "lag %d: none" % k)
        mrows = [s for i, s in enumerate(st) if np.any(T[i, :, TI["MM"]] != 0)]
        out.write("- %s: %s; cos(·,M): steps %d–%d (%d; the first from the checkpoint's momentum)\n" % (
            lab, "; ".join(cov), mrows[0], mrows[-1], len(mrows)))
    out.write("\n| run | cell | half | r | signal lag-1 | lag-2 | hill | cos(g,M) | whole lag-1 |\n|---|---|---|---|---|---|---|---|---|\n")
    for lab, run, T in runs:
        n = len(run["steps"])
        for cl, sel in cells(run):
            for h, idx in (("1st", range(0, n // 2)), ("2nd", range(n // 2, n))):
                idx = list(idx)
                Y = c9.cell_sum(T[idx], sel)
                e, s = jackknife(Y, a.group)
                out.write("| %s | %s | %d–%d | %s | %s | %s | %s | %s | %s |\n" % (
                    lab, cl, run["steps"][idx[0]], run["steps"][idx[-1]], f2(e["r"], s["r"], 3), f2(e["sl1"], s["sl1"]),
                    f2(e["sl2"], s["sl2"]), f2(e["hill"], s["hill"]), f2(e["cgM"], s["cgM"]), f2(e["wl1"], s["wl1"])))

    # 2. events
    for ev in a.event:
        lab, s0 = ev.split(":")
        s0 = int(s0)
        run, T = next((r, t) for l, r, t in runs if l == lab)
        st = run["steps"]
        si = {s: i for i, s in enumerate(st)}
        out.write("\n## 2. Step %d of %s\n\n" % (s0, lab))
        out.write("Per step around it: S = sum <a,b> (|g|^2) relative to the run's median step; signal lag-1 of the pair (t−1, t).\n\n")
        cl = cells(run)
        out.write("| step | " + " | ".join("%s S/med, sl1" % c for c, _ in cl) + " |\n|---|" + "---|" * len(cl) + "\n")
        med = {c: np.median(c9.cell_sum(T, sel)[:, TI["S"]]) for c, sel in cl}
        for s in range(s0 - 2, s0 + 3):
            if s not in si:
                continue
            row = []
            for c, sel in cl:
                Y = c9.cell_sum(T[[si[s]]], sel)[0]
                e = estimate(Y)
                row.append("%.2f, %s" % (Y[TI["S"]] / med[c], f2(float(e["sl1"]))))
            out.write("| %d | %s |\n" % (s, " | ".join(row)))
        # per layer at s0: S/median
        lc, typ = c9.cells(run["names"])
        rat = []
        for ll, t, slot, sel in lc:
            if slot != "all" or ll in ("attn", "gdn", "dec", "model"):
                continue
            Ys = c9.cell_sum(T, sel)[:, TI["S"]]
            rat.append((Ys[si[s0]] / np.median(Ys), ll, t))
        rat.sort(reverse=True)
        out.write("\nLayers by S(%d)/median: %s\n" % (s0, ", ".join("%s%s %.2f" % (ll, t, v) for v, ll, t in rat[:8])))
        out.write("Lowest: %s\n" % ", ".join("%s%s %.2f" % (ll, t, v) for v, ll, t in rat[-4:]))
        Tm = mask_step(T, st, s0)
        out.write("\nBlock %d–%d with and without step %d (its terms and all lag pairs containing it):\n\n" % (st[0], st[-1], s0))
        out.write("| cell | r | signal lag-1 | lag-2 | lag-4 | hill | cos(g,M) | whole lag-1 | last third %d–%d sl1 / hill |\n|---|---|---|---|---|---|---|---|---|\n" % (
            st[2 * len(st) // 3], st[-1]))
        third = list(range(2 * len(st) // 3, len(st)))
        for c, sel in cl:
            for tag, TT in (("with", T), ("without", Tm)):
                e, s = jackknife(c9.cell_sum(TT, sel), a.group)
                e3, s3 = jackknife(c9.cell_sum(TT[third], sel), a.group)
                out.write("| %s %s | %s | %s | %s | %s | %s | %s | %s | %s / %s |\n" % (
                    c, tag, f2(e["r"], s["r"], 3), f2(e["sl1"], s["sl1"]), f2(e["sl2"]), f2(e["sl4"]),
                    f2(e["hill"], s["hill"]), f2(e["cgM"]), f2(e["wl1"]), f2(e3["sl1"], s3["sl1"]), f2(e3["hill"], s3["hill"])))

    # 3. absolute energies
    if len(runs) >= 2:
        (l1, r1, T1), (l2, r2, T2) = runs[0], runs[1]
        out.write("\n## 3. Absolute energies per step: %s → %s\n\n" % (l1, l2))
        out.write("S = mean per step of sum <a,b> (|g|^2), N = of sum |d|^2 (tr Sigma/B); × = %s / %s, s.e. by the delta method from each run's jackknife (groups of %d).\n\n" % (l2, l1, a.group))
        out.write("| cell | S %s | S %s | S× | N %s | N %s | N× | r× |\n|---|---|---|---|---|---|---|---|\n" % (l1, l2, l1, l2))

        def mean_se(Y):
            n = Y.shape[0]
            g = a.group
            G = np.add.reduceat(Y, np.arange(0, n, g), axis=0)
            m = G.shape[0]
            tot = Y.sum()
            loo = (tot - G) / (n - np.array([min(g, n - i) for i in range(0, n, g)]))
            return tot / n, math.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum())

        for (c, sel1), (_, sel2) in zip(cells(r1), cells(r2)):
            row = [c]
            ex = {}
            for q in ("S", "N"):
                m1, s1 = mean_se(c9.cell_sum(T1, sel1)[:, TI[q]])
                m2, s2 = mean_se(c9.cell_sum(T2, sel2)[:, TI[q]])
                x = m2 / m1
                sx = x * math.sqrt((s1 / m1) ** 2 + (s2 / m2) ** 2)
                ex[q] = (x, sx)
                row += ["%.3g" % m1, "%.3g" % m2, "%.2f±%.2f" % (x, sx)]
            e1, _ = jackknife(c9.cell_sum(T1, sel1), a.group)
            e2, _ = jackknife(c9.cell_sum(T2, sel2), a.group)
            rx = e2["r"] / e1["r"]
            srx = rx * math.sqrt((ex["S"][1] / ex["S"][0]) ** 2 + (ex["N"][1] / ex["N"][0]) ** 2)
            row.append("%.2f±%.2f" % (rx, srx))
            out.write("| " + " | ".join(row) + " |\n")

    # 4. jackknife group size
    out.write("\n## 4. Jackknife s.e. against group size (model, whole run)\n\n| run | group | r | signal lag-1 | hill | cos(g,M) |\n|---|---|---|---|---|---|\n")
    for lab, run, T in runs:
        Y = c9.cell_sum(T, np.ones(len(run["names"]), bool))
        for g in (1, 2, 3, 4, 6):
            e, s = jackknife(Y, g)
            out.write("| %s | %d | %.3f±%.4f | %.3f±%.4f | %.3f±%.4f | %.3f±%.4f |\n" % (
                lab, g, e["r"], s["r"], e["sl1"], s["sl1"], e["hill"], s["hill"], e["cgM"], s["cgM"]))


if __name__ == "__main__":
    main()
