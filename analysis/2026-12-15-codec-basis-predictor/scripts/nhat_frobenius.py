"""Part A: how accurate is the codec's estimate of Muon's Nesterov input, in Frobenius norm, over the
whole 0.8B run (login node, numpy only; reads the GRADSTAT statistics of 5553596 and 5564347).

    python3 nhat_frobenius.py --run <5553596 run>/logs/gradstat --run <5564347 run>/logs/gradstat \
        --out analysis/2026-12-15-codec-basis-predictor/data > data/partA_tables.md

Conventions (validated below from the recorded data): M_t = momentum BEFORE step t; c_t = clip factor
of step t (sqrt(gc / gg)); x_t = c_t G_t (G_t = reduced gradient before clipping); mu = 0.95;
    M_{t+1} = lerp(M_t, x_t, 1 - mu) = mu M_t + (1 - mu) x_t,     M_1 = 0,
    N_t     = mu^2 M_t + (1 - mu^2) x_t        (Nesterov input that Newton-Schulz orthogonalizes),
    N_hat(P) = mu^2 M_t + (1 - mu^2) P.
Recorded per step and matrix: gg = |G_t|^2, gc = |x_t|^2, mm = |M_t|^2, gm = <G_t, M_t>,
gg_l1 = <G_t, G_{t-1}>, gg_l2 = <G_t, G_{t-2}>. Every inner product among {M_t, x_t, x_{t-1}, x_{t-2}}
follows exactly from the recursion:
    <M_t, x_{t-1}> = mu c_{t-1} gm_{t-1} + (1 - mu) gc_{t-1}
    <M_t, x_{t-2}> = mu <M_{t-1}, x_{t-2}> + (1 - mu) c_{t-1} c_{t-2} gg_l1_{t-1}
so for every candidate P = b1 x_{t-1} + b2 x_{t-2} the errors are exact quadratic forms of the 4 x 4 Gram
matrix of (M_t, x_t, x_{t-1}, x_{t-2}). prevN: N_{t-1} = mu M_t + (1 - mu) x_{t-1}, so
mu N_{t-1} = N_hat(P) with P = mu / (1 + mu) x_{t-1}: its basis is that of 0.487 x `cur` (reported as mu N_{t-1}).

Candidates: cur = x_{t-1}; t2 = x_{t-2}; zero; neg = -x_{t-1}; prevN (see above);
fit1 = beta x_{t-1}, beta causal per matrix (regress x_{t-1} on x_{t-2}); fit2 = b1 x_{t-1} + b2 x_{t-2}, causal
per matrix (regress x_{t-1} on x_{t-2}, x_{t-3}); is1 / is2 = the same with one beta (pair) fitted IN-SAMPLE
per block (and per kind in the kind tables), pooled over its matrices and steps (minimizes sum |P - x_t|^2).
Tables: ratios of sums over matrices and steps; relative error |N_hat - N| / |N| and cos(N_hat, N).
"""
import argparse
import csv
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                                "2026-12-14-signal-consistency", "scripts"))
from gradstat_consistency import kind  # noqa: E402  (same kind names as the signal-consistency tables)

MU = 0.95
K = 1 - MU * MU
FIELDS = ("gg", "gc", "mm", "gm", "gg_l1", "gg_l2")
BLOCKS = ("2-5,6-10,11-20,31-40,41-50,51-60,61-70,81-100,151-200,301-400,401-500,501-600,701-800,901-1000,"
          "1201-1300,1501-1600,1901-2000,2301-2400")
KIND_BLOCKS = ("401-500", "901-1000", "1901-2000")
KINDS = ("attn_qkv", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
FIXED = ("cur", "t2", "zero", "neg", "prevN", "fit1", "fit2")
CANDS = FIXED + ("is1", "is2", "oracle")


def load(paths):
    """Reader of gradstat_consistency.load, generalized to several runs and to the fields above.
    -> steps (consecutive), names, dict field -> array [T, P] (nan where not recorded)."""
    rec = {}
    for path in paths:
        files = sorted(glob.glob(os.path.join(path, "stats_r*_s*.npz")))
        if not files:
            sys.exit("no stats in %s" % path)
        for f in files:
            z = np.load(f)
            fl = [str(x) for x in z["fields"]]
            idx = [fl.index(x) for x in FIELDS]
            names = [str(x) for x in z["names"]]
            for t, st in enumerate(z["steps"]):
                for j, n in enumerate(names):
                    rec.setdefault((int(st), n), z["data"][t, j, idx].astype(np.float64))
    steps = sorted({s for s, _ in rec})
    names = sorted({n for _, n in rec if kind(n)})
    assert steps == list(range(steps[0], steps[-1] + 1)), "steps not consecutive"
    arr = np.full((len(steps), len(names), len(FIELDS)), np.nan)
    ni = {n: j for j, n in enumerate(names)}
    for (s, n), v in rec.items():
        if n in ni:
            arr[s - steps[0], ni[n]] = v
    return steps, names, {f: arr[..., i] for i, f in enumerate(FIELDS)}


def shift(a, k):
    """a[t - k] aligned to t (nan for the first k steps)."""
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def gram(F, steps):
    """Per (t, matrix): the 4 x 4 Gram matrix of (M_t, x_t, x_{t-1}, x_{t-2}) and the causal fit inputs."""
    gg, gc = F["gg"], F["gc"]
    c = np.sqrt(gc / gg)
    mm, gm = F["mm"].copy(), F["gm"].copy()
    if steps[0] == 1:  # M_1 = 0 (the buffer does not exist before the first step: recorded nan)
        assert np.all(np.isnan(mm[0])), "step 1 has a recorded momentum"
        mm[0], gm[0] = 0.0, 0.0
    xm = c * gm                                    # <x_t, M_t>
    xx1 = c * shift(c, 1) * F["gg_l1"]             # <x_t, x_{t-1}>
    xx2 = c * shift(c, 2) * F["gg_l2"]             # <x_t, x_{t-2}>
    Mx1 = MU * shift(xm, 1) + (1 - MU) * shift(gc, 1)   # <M_t, x_{t-1}>
    Mx2 = MU * shift(Mx1, 1) + (1 - MU) * shift(xx1, 1)  # <M_t, x_{t-2}>
    T, P = gg.shape
    Gm = np.full((T, P, 4, 4), np.nan)
    ent = {(0, 0): mm, (0, 1): xm, (0, 2): Mx1, (0, 3): Mx2, (1, 1): gc, (1, 2): xx1, (1, 3): xx2,
           (2, 2): shift(gc, 1), (2, 3): shift(xx1, 1), (3, 3): shift(gc, 2)}
    for (i, j), v in ent.items():
        Gm[..., i, j] = v
        Gm[..., j, i] = v
    # causal fits per matrix: fit1 regresses x_{t-1} on x_{t-2}; fit2 x_{t-1} on (x_{t-2}, x_{t-3})
    beta1 = shift(xx1, 1) / shift(gc, 2)
    a11, a12, a22 = shift(gc, 2), shift(xx1, 2), shift(gc, 3)
    r1, r2 = shift(xx1, 1), shift(xx2, 1)
    det = a11 * a22 - a12 * a12
    det = np.where(np.abs(det) > 1e-12 * a11 * a22, det, np.nan)
    b21 = (a22 * r1 - a12 * r2) / det
    b22 = (a11 * r2 - a12 * r1) / det
    return Gm, c, beta1, (b21, b22)


def coefs(name, beta1=None, b2=None):
    """Coefficient vector (in M_t, x_t, x_{t-1}, x_{t-2}) of N_hat for a candidate; arrays broadcast."""
    if name == "oracle":
        return (MU * MU, K, 0.0, 0.0)
    if name == "prevN":  # mu N_{t-1} = mu^2 M_t + mu (1 - mu) x_{t-1}
        return (MU * MU, 0.0, MU * (1 - MU), 0.0)
    p = {"cur": (1.0, 0.0), "t2": (0.0, 1.0), "zero": (0.0, 0.0), "neg": (-1.0, 0.0),
         "fit1": (beta1, 0.0), "is1": (beta1, 0.0), "fit2": b2, "is2": b2}[name]
    return (MU * MU, 0.0, K * p[0], K * p[1])


def quad(Gm, a, b):
    """a^T Gm b for coefficient vectors a, b (lists of 4 arrays or scalars broadcastable to [T, P])."""
    out = np.zeros(Gm.shape[:-2])
    for i in range(4):
        for j in range(4):
            if isinstance(a[i], float) and a[i] == 0.0 or isinstance(b[j], float) and b[j] == 0.0:
                continue
            out = out + a[i] * b[j] * Gm[..., i, j]
    return out


def per_cand(Gm, cf):
    """-> dict err2, dot, hat2 arrays [T, P] for coefficient vector cf against N = (mu^2, K, 0, 0)."""
    n = (MU * MU, K, 0.0, 0.0)
    d = tuple(cf[i] - n[i] for i in range(4))
    d = tuple(float(v) if np.isscalar(v) else v for v in d)
    cf = tuple(float(v) if np.isscalar(v) else v for v in cf)
    return dict(err2=quad(Gm, d, d), dot=quad(Gm, cf, n), hat2=quad(Gm, cf, cf))


def blocks_of(spec):
    out = []
    for b in spec.split(","):
        lo, hi = (int(x) for x in b.split("-"))
        out.append((b, lo, hi))
    return out


def insample(Gm, sel):
    """In-sample betas over the selected (t, matrix) entries: one lag and two lags (pooled sums)."""
    s = lambda i, j: float(np.nansum(np.where(sel, Gm[..., i, j], np.nan)))  # noqa: E731
    beta = s(1, 2) / s(2, 2)
    A = np.array([[s(2, 2), s(2, 3)], [s(2, 3), s(3, 3)]])
    r = np.array([s(1, 2), s(1, 3)])
    b1, b2 = np.linalg.solve(A, r)
    return beta, (float(b1), float(b2))


def pooled(Gm, c, sel, fixed, beta_is, b2_is):
    """Ratios of sums over sel for every candidate; also the gradient share and |x| / |M|."""
    n2 = Gm[..., 0, 0] * MU ** 4 + 2 * MU * MU * K * Gm[..., 0, 1] + K * K * Gm[..., 1, 1]
    N2 = float(n2[sel].sum())
    out = {"N2": N2, "steps": None}
    for name in CANDS:
        if name in fixed:
            q = fixed[name]
        elif name == "is1":
            q = per_cand(Gm, coefs("is1", beta1=beta_is))
        elif name == "is2":
            q = per_cand(Gm, coefs("is2", b2=b2_is))
        else:
            q = per_cand(Gm, coefs(name))
        e2, dot, h2 = (float(q[k][sel].sum()) for k in ("err2", "dot", "hat2"))
        out[name] = (math.sqrt(e2 / N2), dot / math.sqrt(h2 * N2))
    out["share_grad"] = K * K * float(Gm[..., 1, 1][sel].sum()) / N2
    out["share_cross"] = 2 * MU * MU * K * float(Gm[..., 0, 1][sel].sum()) / N2
    out["share_mom"] = MU ** 4 * float(Gm[..., 0, 0][sel].sum()) / N2
    out["x_over_M"] = math.sqrt(float(Gm[..., 1, 1][sel].sum()) / float(Gm[..., 0, 0][sel].sum()))
    out["cos_xM"] = float(Gm[..., 0, 1][sel].sum()) / math.sqrt(float(Gm[..., 1, 1][sel].sum()) * float(Gm[..., 0, 0][sel].sum()))
    out["wl1"] = float(Gm[..., 1, 2][sel].sum()) / math.sqrt(float(Gm[..., 1, 1][sel].sum()) * float(Gm[..., 2, 2][sel].sum()))
    out["wl2"] = float(Gm[..., 1, 3][sel].sum()) / math.sqrt(float(Gm[..., 1, 1][sel].sum()) * float(Gm[..., 3, 3][sel].sum()))
    out["c_mean"] = float(c[sel].mean())
    out["beta_is1"], out["b2_is"] = beta_is, b2_is
    return out


def convention_check(F, steps):
    """Predict |M_{t+1}|^2 from step t's records under the assumed convention and alternatives."""
    gg, gc, mm, gm = F["gg"], F["gc"], F["mm"].copy(), F["gm"].copy()
    c = np.sqrt(gc / gg)
    if steps[0] == 1:
        mm[0], gm[0] = 0.0, 0.0
    rows = []
    alts = {
        "assumed: lerp(M, c G, 1-mu), mu=0.95": (MU, 1 - MU, c),
        "no clip factor (c = 1)": (MU, 1 - MU, np.ones_like(c)),
        "mu = 0.9": (0.9, 0.1, c),
        "heavy ball M' = mu M + c G": (MU, 1.0, c),
    }
    nxt = mm[1:]
    for label, (a, b, cc) in alts.items():
        pred = a * a * mm[:-1] + 2 * a * b * cc[:-1] * gm[:-1] + b * b * cc[:-1] ** 2 * gg[:-1]
        ok = np.isfinite(pred) & np.isfinite(nxt) & (nxt > 0)
        rel = np.abs(pred[ok] - nxt[ok]) / nxt[ok]
        pooled_rel = float(np.abs(pred[ok] - nxt[ok]).sum() / nxt[ok].sum())
        rows.append((label, int(ok.sum()), pooled_rel, float(np.median(rel)), float(rel.max())))
    # boundary between the two runs (steps 2000 -> 2001)
    bnd = None
    if 2000 in steps and 2001 in steps:
        i = steps.index(2000)
        pred = MU * MU * mm[i] + 2 * MU * (1 - MU) * c[i] * gm[i] + (1 - MU) ** 2 * gc[i]
        bnd = float(np.nanmax(np.abs(pred - mm[i + 1]) / mm[i + 1]))
    # exact lag checks at steps 2 and 3 (M_2 = (1-mu) x_1, M_3 = (1-mu)(x_2 + mu x_1)):
    lag = None
    if steps[0] == 1:
        g2 = (1 - MU) * c[0] * F["gg_l1"][1]
        g3 = (1 - MU) * (c[1] * F["gg_l1"][2] + MU * c[0] * F["gg_l2"][2])
        lag = (float(np.max(np.abs(g2 - gm[1]) / np.abs(gm[1]).clip(1e-300))),
               float(np.max(np.abs(g3 - gm[2]) / np.abs(gm[2]).clip(1e-300))),
               float(np.abs(g2 - gm[1]).sum() / np.abs(gm[1]).sum()), float(np.abs(g3 - gm[2]).sum() / np.abs(gm[2]).sum()))
    return rows, bnd, lag


def fmt(v, nd=3):
    return "nan" if v != v else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", default=BLOCKS)
    ap.add_argument("--windows", default="104-107,494-497,1002-1005,1004-1007,1904-1907",
                    help="step ranges for the comparison with Part B (unweighted sums)")
    args = ap.parse_args()
    steps, names, F = load(args.run)
    T, P = F["gg"].shape
    print(f"<!-- steps {steps[0]}-{steps[-1]}, {P} matrices -->\n")
    rows, bnd, lag = convention_check(F, steps)
    print("## A.0 Convention check: |M_{t+1}|^2 predicted from step t's records\n")
    print("| convention | (t, matrix) pairs | pooled rel. error | median | max |")
    print("|---|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r[0]} | {r[1]} | {r[2]:.2e} | {r[3]:.2e} | {r[4]:.2e} |")
    if bnd is not None:
        print(f"\nAcross the run boundary (2000 -> 2001, continuation 5564347): max rel. error {bnd:.2e}.")
    if lag is not None:
        print(f"Exact lag check (M_1 = 0): <G_2, M_2> = (1-mu) c_1 gg_l1_2: max rel. error {lag[0]:.2e} (pooled {lag[2]:.2e}); "
              f"<G_3, M_3> = (1-mu)(c_2 gg_l1_3 + mu c_1 gg_l2_3): max {lag[1]:.2e} (pooled {lag[3]:.2e}).")

    Gm, c, beta1, b2 = gram(F, steps)
    fixed = {}
    for name in FIXED:
        fixed[name] = per_cand(Gm, coefs(name, beta1=beta1, b2=b2))
    fixed["oracle"] = per_cand(Gm, coefs("oracle"))
    # common validity mask: every candidate finite (t >= 4 for fit2, all lags recorded)
    valid = np.ones((T, P), bool)
    for q in fixed.values():
        for k in ("err2", "dot", "hat2"):
            valid &= np.isfinite(q[k])
    for i, j in ((1, 2), (1, 3), (2, 3)):
        valid &= np.isfinite(Gm[..., i, j])
    kinds = np.array([kind(n) for n in names])
    st = np.array(steps)

    def block_rows(spec_list, kind_sel=None):
        res = []
        for label, lo, hi in spec_list:
            tsel = (st >= lo) & (st <= hi)
            sel = valid & tsel[:, None]
            if kind_sel is not None:
                sel &= (kinds == kind_sel)[None, :]
            if sel.sum() == 0:
                continue
            bis, b2is = insample(Gm, sel)
            r = pooled(Gm, c, sel, fixed, bis, b2is)
            used = st[sel.any(1)]
            r["range"] = f"{used.min()}-{used.max()}"
            # causal fitted betas: median over the selected (t, matrix)
            r["fit1_med"] = float(np.median(beta1[sel]))
            r["fit2_med"] = (float(np.median(b2[0][sel])), float(np.median(b2[1][sel])))
            res.append((label, r))
        return res

    os.makedirs(args.out, exist_ok=True)
    blk = block_rows(blocks_of(args.blocks))
    hdr = ["block", "steps_used", "N2", "share_mom", "share_cross", "share_grad", "x_over_M", "cos_xM", "wl1", "wl2", "c_mean",
           "beta_is1", "beta_is2_1", "beta_is2_2", "fit1_med", "fit2_med_1", "fit2_med_2"]
    hdr += [f"relerr_{n}" for n in CANDS] + [f"cos_{n}" for n in CANDS]

    def csv_row(label, r):
        return ([label, r["range"], r["N2"], r["share_mom"], r["share_cross"], r["share_grad"], r["x_over_M"], r["cos_xM"], r["wl1"],
                 r["wl2"], r["c_mean"], r["beta_is1"], r["b2_is"][0], r["b2_is"][1], r["fit1_med"], r["fit2_med"][0], r["fit2_med"][1]]
                + [r[n][0] for n in CANDS] + [r[n][1] for n in CANDS])

    def write(path, rows, extra_col=None):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(([extra_col] if extra_col else []) + hdr)
            for row in rows:
                w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])

    write(os.path.join(args.out, "partA_blocks.csv"), [csv_row(lb, r) for lb, r in blk])

    def table(rows, first="block"):
        print(f"| {first} | " + " | ".join(CANDS) + " |")
        print("|---|" + "---:|" * len(CANDS))
        for lb, r in rows:
            print(f"| {lb} | " + " | ".join(f"{r[n][0]:.2f}" for n in CANDS) + " |")

    def ctable(rows, first="block"):
        print(f"| {first} | " + " | ".join(CANDS) + " |")
        print("|---|" + "---:|" * len(CANDS))
        for lb, r in rows:
            print(f"| {lb} | " + " | ".join(f"{r[n][1]:+.2f}" for n in CANDS) + " |")

    print("\n## A.1 Relative error |N_hat - N| / |N| per step block (all 101 matrices)\n")
    print("is1 / is2: beta(s) fitted in-sample per block; fit1 / fit2: causal per matrix; prevN as mu N_{t-1}; oracle = 0 by construction.\n")
    table(blk)
    print("\n## A.2 cos(N_hat, N) per step block\n")
    ctable(blk)
    print("\n## A.3 Composition of |N|^2, |x| / |M|, lag cosines and fitted betas per block\n")
    print("| block | steps | mu^4 M^2 | cross | grad (1-mu^2)^2 x^2 | abs x / abs M | cos(x, M) | lag-1 cos | lag-2 cos | mean c | "
          "beta is1 | is2 (b1, b2) | fit1 median | fit2 median (b1, b2) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|")
    for lb, r in blk:
        print(f"| {lb} | {r['range']} | {r['share_mom']:.3f} | {r['share_cross']:+.3f} | {r['share_grad']:.3f} | {r['x_over_M']:.2f} | "
              f"{r['cos_xM']:+.3f} | {r['wl1']:+.3f} | {r['wl2']:+.3f} | {r['c_mean']:.3f} | {r['beta_is1']:+.3f} | "
              f"{r['b2_is'][0]:+.3f}, {r['b2_is'][1]:+.3f} | {r['fit1_med']:+.3f} | {r['fit2_med'][0]:+.3f}, {r['fit2_med'][1]:+.3f} |")

    kind_rows = []
    for b in KIND_BLOCKS:
        lo, hi = (int(x) for x in b.split("-"))
        rows_b = [("all", r) for _, r in block_rows([(b, lo, hi)])]
        for kd in KINDS:
            rows_b += [(kd, r) for _, r in block_rows([(b, lo, hi)], kd)]
        kind_rows.append((b, rows_b))
    with open(os.path.join(args.out, "partA_kinds.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["block_kind"] + hdr)
        for b, rows_b in kind_rows:
            for kd, r in rows_b:
                w.writerow([f"{b}:{kd}"] + [f"{v:.6g}" if isinstance(v, float) else v for v in csv_row(b, r)])
    for b, rows_b in kind_rows:
        print(f"\n## A.4 Steps {b} per kind: relative error (is1/is2 fitted in-sample per kind)\n")
        table(rows_b, "kind")
        print(f"\nSteps {b} per kind: cos(N_hat, N)\n")
        ctable(rows_b, "kind")
        print(f"\nSteps {b} per kind: composition\n")
        print("| kind | grad share | abs x / abs M | lag-1 cos | lag-2 cos | beta is1 | is2 (b1, b2) |")
        print("|---|---:|---:|---:|---:|---:|---|")
        for kd, r in rows_b:
            print(f"| {kd} | {r['share_grad']:.3f} | {r['x_over_M']:.2f} | {r['wl1']:+.3f} | {r['wl2']:+.3f} | {r['beta_is1']:+.3f} | "
                  f"{r['b2_is'][0]:+.3f}, {r['b2_is'][1]:+.3f} |")

    # per-step file (pooled over all matrices) and the Part B comparison windows (unweighted raw sums)
    with open(os.path.join(args.out, "partA_steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "N2"] + [f"{k}_{n}" for n in FIXED + ("oracle",) for k in ("err2", "dot", "hat2")])
        n2 = Gm[..., 0, 0] * MU ** 4 + 2 * MU * MU * K * Gm[..., 0, 1] + K * K * Gm[..., 1, 1]
        for i, s in enumerate(steps):
            ok = valid[i]
            if not ok.any():
                continue
            row = [s, float(n2[i][ok].sum())]
            for n in FIXED + ("oracle",):
                row += [float(fixed[n][k][i][ok].sum()) for k in ("err2", "dot", "hat2")]
            w.writerow([f"{v:.10g}" if isinstance(v, float) else v for v in row])
    win = []
    for spec in args.windows.split(","):
        lo, hi = (int(x) for x in spec.split("-"))
        tsel = (st >= lo) & (st <= hi)
        sel = valid & tsel[:, None]
        if sel.sum() == 0:
            continue
        r = pooled(Gm, c, sel, fixed, *insample(Gm, sel))
        win.append((spec, r))
    write(os.path.join(args.out, "partA_windows.csv"), [csv_row(lb, dict(r, range=lb, fit1_med=float("nan"), fit2_med=(float("nan"),) * 2))
                                                         for lb, r in win])
    print("\n## A.5 The Part B windows (eval steps; for the comparison with the GPU bench)\n")
    table(win, "steps")
    print()
    ctable(win, "steps")


if __name__ == "__main__":
    main()
