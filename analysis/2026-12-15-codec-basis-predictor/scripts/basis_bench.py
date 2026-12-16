"""Part B: which estimate of Muon's Nesterov input gives the codec the best basis? GPU bench on the existing
traces of 5553596 (needs torch: a job in the container), sibling of xdc_codec_bench.py (imported, unchanged):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> EVALS=494,1004,1904,104 \
        TEST=analysis/2026-12-15-codec-basis-predictor/scripts/basis_bench.py NPROC=4 \
        SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch

Every process first runs the bench's self-test and this file's self-test (exit 1 if either fails), then its
share of the trace (one instance-0 rank and the matching instance-1 rank). SELFTEST_ONLY=1 stops after the
tests; MAX_MATRICES=k takes only the first k matrices of each rank (smoke).

Conventions (as in the bench): M_t = momentum BEFORE step t, c_t = clip factor of step t, x_t = c_t G_t,
G_t = (G_A + G_B) / 2, N_t = mu^2 M_t + (1 - mu^2) x_t, O_t = NS(N_t). Candidates for the codec's basis,
N_hat(P) = mu^2 M_t + (1 - mu^2) P:
  cur    P = c_{t-1} G_{t-1}            bench  P = c_t G_{t-1} (the bench's exact expression; only computed
  t2     P = c_{t-2} G_{t-2}                   where c_t != c_{t-1} somewhere in the window, else = cur)
  zero   P = 0                          neg    P = -c_{t-1} G_{t-1}
  fit1   P = beta x_{t-1}, beta = <x_{t-1}, x_{t-2}> / |x_{t-2}|^2 (causal, per part)
  fit2   P = b1 x_{t-1} + b2 x_{t-2}, (b1, b2) = least squares of x_{t-1} on (x_{t-2}, x_{t-3}) (causal, per part)
  prevN  mu N_{t-1} (= N_hat(mu / (1 + mu) x_{t-1}); its basis is that of N_{t-1})
  oracle N_t (not realisable; the bound)
Per eval step and part, for every candidate:
  1. Frobenius: |N_hat - N|^2, <N_hat, N>, |N_hat|^2 (unweighted sums, as Part A)
  2. basis vs N's own SVD: overlaps |U_r(N_hat)^T U_r(N)|_F^2 and the same for V at r = the bin edges
     (rank 1, 1, 2, 5, 10, 25, 50, 100% of m); diagonal energy sum_{i<r} (u_i^T N v_i)^2 (N_hat's vectors) against
     N's own sum_{i<r} sigma_i^2; rank 1: |u1.u1_hat|, |v1.v1_hat|, sigma1(N_hat) / sigma1(N); 8 x 8 bin-to-bin
     energy matrices E[b, b_hat] = <P_b X, P_hat_{b_hat} X> / |X|^2 (P_b = L-shape projector of bin b of N's
     basis, P_hat of N_hat's) for X = N and X = d = (G_A - G_B) / 2; rows sum to the energy in N's bins,
     columns to that in N_hat's bins, all to 1
  3. update: |NS(N_hat) - O|^2 (zero-rate prediction of the update; pooled with s^2 like e_O)
  4. codec: scheme B of the bench, everything identical but the basis: step per bin alpha * rms(G_X) * gbar / g_b
     with g_b = NS gain per bin measured at step t-1 (white noise-level perturbation in the bins of the
     CANDIDATE's basis of step t-1, around the exact N_{t-1}), capped at sqrt(12) x the rms of the previous
     step's noise (G_A - G_B)_{t-1} / 2 in the bins of the candidate's basis of step t; dither keyed as in
     the bench (scheme "B", alpha, eval0, t, part, datacenter; eval0 of window 1004 keyed as 1002 so that its
     steps 1004, 1005 are the bench's), so every candidate gets the same dither (common random numbers).
     No error feedback (one-step errors, as the bench).
Windows: eval steps e0 .. e0 + 3, warm-up step e0 - 1 (gains), loaded e0 - 4 .. e0 + 3 (G_{t-3} for fit2 at
the warm-up step); momentum replayed from the window edge as in the bench.
"""

import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, HERE)
import xdc_codec_bench as xb  # noqa: E402
from xdc_codec_bench import (MU, NB, SIDE, Basis, coef_bins, diag_coef, dot64, dquant, full_v, make_gen,  # noqa: E402
                             nest, ns, rank_bins, rms, s64, thin_svd)

CANDS = ("cur", "t2", "zero", "neg", "fit1", "fit2", "prevN", "oracle")
ALPHAS = tuple(xb.ALPHAS[3:9])  # 0.354, 0.5, 0.707, 1.0, 1.414, 2.0: the bench's grid values (same dither keys)
DITHER_E0 = {1004: 1002}
CURVE_FIELDS = ["eval0", "t", "kind", "cand", "alpha", "parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2"]
BASIS_FIELDS = (["eval0", "t", "name", "kind", "m", "n", "s2", "cand", "c", "N2", "err2", "dot", "hat2", "O2", "dn2", "epred2",
                 "u1", "v1", "s1r", "beta1", "b21", "b22"]
                + [f"{p}{b}" for p in ("ovU", "ovV", "dim", "diag", "own") for b in range(NB)])
ENERGY_FIELDS = ["eval0", "t", "cand", "X", "parts"] + [f"e{b}{bh}" for b in range(NB) for bh in range(NB)]


def fit_betas(xs, t):
    """Causal fits from shared history: fit1 regresses x_{t-1} on x_{t-2}; fit2 x_{t-1} on (x_{t-2}, x_{t-3})."""
    b1 = dot64(xs[t - 1], xs[t - 2]) / max(s64(xs[t - 2]), 1e-300)
    b2 = xb.lstsq_small([xs[t - 2], xs[t - 3]], xs[t - 1])
    return b1, (float(b2[0]), float(b2[1]))


def nhat(cand, t, data, G, N, xs, betas):
    M, c = data[t][2], data[t][3]
    cp = data[t - 1][3]
    if cand == "cur":
        return nest(M, cp, G[t - 1])
    if cand == "bench":
        return nest(M, c, G[t - 1])
    if cand == "t2":
        return nest(M, data[t - 2][3], G[t - 2])
    if cand == "zero":
        return (MU * MU) * M
    if cand == "neg":
        return nest(M, -cp, G[t - 1])
    if cand == "fit1":
        return nest(M, betas[t][0] * cp, G[t - 1])
    if cand == "fit2":
        b = betas[t][1]
        return nest(M, 1.0, b[0] * xs[t - 1] + b[1] * xs[t - 2])
    if cand == "prevN":
        return MU * N[t - 1]
    if cand == "oracle":
        return N[t]
    raise ValueError(cand)


def bin_sums(P, bmap):
    return torch.bincount(bmap.flatten(), weights=P.flatten().double(), minlength=NB)[:NB]


def energy_matrix(X, own_bs, bs, bmap, nvals):
    """E[b, b_hat] = <P_b X, P_hat_{b_hat} X> (unnormalized), P_b = bin-b L-shape projector of own_bs (N's basis),
    P_hat of bs. Uses <U (C m_b) Vf^T, Uh (Ch m_bh) Vhf^T> = <C m_b, Ru (Ch m_bh) Rv>, Ru = U^T Uh, Rv = Vhf^T Vf."""
    C = own_bs.fwd(X)
    Ch = bs.fwd(X)
    Ru = own_bs.U.T @ bs.U
    Rv = bs.Vf.T @ own_bs.Vf
    E = torch.zeros(NB, NB, dtype=torch.float64)
    for bh in range(NB):
        if nvals[bh] == 0:
            continue
        Y = Ru @ (Ch * (bmap == bh)) @ Rv
        E[:, bh] = bin_sums(C * Y, bmap).cpu()
    del C, Ch, Ru, Rv
    return E


def run_part_basis(data, L, scale2, kind, name, eval0, key_e0, dev, cands, alphas, acc, rows, eacc, energies=True):
    """data[t] = (A, B, M, c) for t in L (wide fp32 on dev), L = [e0 - 4, ..., e0 + 3]."""
    t_start = time.time()
    m, n = data[L[0]][0].shape
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = [int((bmap == b).sum()) for b in range(NB)]
    evals = [eval0 + i for i in range(4)]
    warm = eval0 - 1
    steps = [warm] + evals
    assert L[0] <= warm - 3 and L[-1] >= evals[-1], (L, eval0)
    G, xs, N = {}, {}, {}
    for t in L:
        A, B, M, c = data[t]
        G[t] = (A + B) / 2
        xs[t] = c * G[t]
        N[t] = nest(M, c, G[t])
    betas = {t: fit_betas(xs, t) for t in steps}
    O, ref, own = {}, {}, {}
    for t in steps:
        O[t] = ns(N[t])
    for t in evals:
        A, B, M, c = data[t]
        OA, OB = ns(nest(M, c, A)), ns(nest(M, c, B))
        ref[t] = dict(O2=s64(O[t]), dn2=(s64(OA - O[t]) + s64(OB - O[t])) / 2, G2=s64(G[t]),
                      gn2=(s64(A - G[t]) + s64(B - G[t])) / 2, N2=s64(N[t]))
        del OA, OB
        U, s, V = thin_svd(N[t])
        own[t] = (U, s, V, Basis(U, full_v(V)))
    for cand in cands:
        gains_prev = None
        for t in steps:
            A, B, M, c = data[t]
            k = (1 - MU * MU) * c
            Nh = nhat(cand, t, data, G, N, xs, betas)
            Uh, sh, Vh = thin_svd(Nh)
            bs = Basis(Uh, full_v(Vh))
            if t in evals:
                # ---- 1.-3. Frobenius, basis quality, zero-rate update prediction ----
                U, s, V, own_bs = own[t]
                Ru, Rv = U.T @ Uh, V.T @ Vh
                ovU = [float(Ru[:cut[b + 1], :cut[b + 1]].pow(2).sum()) for b in range(NB)]
                ovV = [float(Rv[:cut[b + 1], :cut[b + 1]].pow(2).sum()) for b in range(NB)]
                dg = diag_coef(N[t].double(), Uh, Vh).pow(2).cumsum(0)
                ow = s.pow(2).cumsum(0)
                diag = [float(dg[cut[b + 1] - 1]) for b in range(NB)]
                owns = [float(ow[cut[b + 1] - 1]) for b in range(NB)]
                epred2 = s64(ns(Nh) - O[t])
                r = ref[t]
                rows.append([eval0, t, name, kind, m, n, scale2, cand, f"{c:.6g}", r["N2"], s64(Nh - N[t]), dot64(Nh, N[t]), s64(Nh),
                             r["O2"], r["dn2"], epred2, abs(float(U[:, 0] @ Uh[:, 0])), abs(float(V[:, 0] @ Vh[:, 0])),
                             float(sh[0] / s[0]), betas[t][0], betas[t][1][0], betas[t][1][1]]
                            + ovU + ovV + [cut[b + 1] for b in range(NB)] + diag + owns)
                if energies:
                    for X, lab in ((N[t], "N"), ((A - B) / 2, "d")):
                        E = energy_matrix(X, own_bs, bs, bmap, nvals) / max(s64(X), 1e-300)
                        a = eacc[(eval0, t, cand, lab)]
                        a[0] += 1
                        for i in range(NB * NB):
                            a[1 + i] += float(E.view(-1)[i])
                # ---- 4. codec: scheme B of the bench with this basis ----
                Cp = bs.fwd((data[t - 1][0] - data[t - 1][1]) / 2)
                capnu = [math.sqrt(s64(Cp[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
                del Cp
                g = [math.sqrt(v) if v == v and v > 0 else 0.0 for v in gains_prev]
                gbar = math.sqrt(sum(nvals[b] * g[b] ** 2 for b in range(NB)) / sum(nvals))
                for alpha in alphas:
                    parts, bits = [], 0.0
                    for dc, X in (("A", A), ("B", B)):
                        gen = make_gen(dev, "B", alpha, key_e0, t, name, dc)
                        base = alpha * rms(X) * gbar
                        st_b = []
                        for b in range(NB):
                            st = base / g[b] if g[b] > 0 else base
                            st = min(st, math.sqrt(12.0) * capnu[b]) if capnu[b] > 0 else st
                            st_b.append(max(st, 1e-30))
                        stepmap = torch.tensor(st_b, device=dev, dtype=X.dtype)[bmap]
                        Ch, bt = dquant(bs.fwd(X), stepmap, gen, bmap, NB + 1, None)
                        parts.append(bs.inv(Ch))
                        bits += (bt + SIDE * NB) / 2
                        del Ch, stepmap
                    Gh = (parts[0] + parts[1]) / 2
                    Oh = ns(nest(M, c, Gh))
                    a = acc[(eval0, t, kind, cand, f"{alpha:.6g}")]
                    for i, v in enumerate((1, m * n, bits, scale2 * s64(Oh - O[t]), scale2 * r["O2"], scale2 * r["dn2"],
                                           s64(Gh - G[t]), r["G2"], r["gn2"])):
                        a[i] += v
                    del parts, Gh, Oh
            if t != evals[-1]:
                # ---- NS gain per bin of this basis, noise-level amplitude, around the exact N_t (as the bench) ----
                Cn = bs.fwd(A - G[t])
                nu_now = [math.sqrt(s64(Cn[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
                del Cn
                gen = make_gen(dev, "sens", key_e0, t, name)
                g2n = []
                for b in range(NB):
                    if nvals[b] == 0:
                        g2n.append(float("nan"))
                        continue
                    Z = torch.randn(m, n, generator=gen, device=dev) * (bmap == b)
                    E = bs.inv(Z)
                    e2 = s64(E)
                    Es = E * (nu_now[b] / math.sqrt(e2 / nvals[b]))
                    dO = ns(N[t] + k * Es) - O[t]
                    g2n.append(s64(dO) / max(s64(Es), 1e-300))
                    del Z, E, Es, dO
                gains_prev = g2n
            del bs, Nh
    return time.time() - t_start


# ------------------------------------------------------------------------------------------
# Self-test of the new code
# ------------------------------------------------------------------------------------------

def synthetic(dev, m, n, L, cfun, seed):
    """Window with a ping-pong (period 2) component, persistent signal and datacenter noise; M by Megatron's lerp."""
    torch.manual_seed(seed)

    def rand_orth(k):
        q, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64, device=dev))
        return q

    sig = torch.tensor([1.0 / (1 + i) ** 1.5 for i in range(m)], dtype=torch.float64, device=dev)
    U0, V0 = rand_orth(m), rand_orth(n)[:, :m]
    M = ((U0 * sig) @ V0.T).float() * 3
    S = torch.randn(m, n, device=dev) * 0.3
    Dd = (U0[:, :6] @ V0[:, :6].T).float()
    data = {}
    for t in L:
        noise = torch.randn(m, n, device=dev)
        Gt = S + (-1) ** t * Dd + 0.2 * torch.randn(m, n, device=dev)
        c = cfun(t)
        data[t] = (Gt + noise, Gt - noise, M, c)
        M = torch.lerp(M, c * Gt, 1 - MU)
    return data


def selftest_basis(dev):
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  [basis] {name}  {detail}", flush=True)
        if not ok:
            fails.append(name)

    m, n = 40, 128
    e0 = 24
    L = list(range(e0 - 4, e0 + 4))
    data = synthetic(dev, m, n, L, lambda t: 0.4 + 0.05 * (t % 3), 3)

    # 1. 'bench' reproduces the bench's scheme B exactly (same dither, gains, caps); c varies here
    accb = defaultdict(lambda: [0.0] * 9)
    xb.run_part(data, L[2:], n, "synthetic", "syn", e0, dev, accb, [], [], alphas=ALPHAS, schemes=("B",), medium_floor=False)
    acc, rows, eacc = defaultdict(lambda: [0.0] * 9), [], defaultdict(lambda: [0.0] * (1 + NB * NB))
    run_part_basis(data, L, n, "synthetic", "syn", e0, e0, dev, CANDS + ("bench",), ALPHAS, acc, rows, eacc)
    worst = 0.0
    for t in range(e0, e0 + 4):
        for al in ALPHAS:
            a, b = acc[(e0, t, "synthetic", "bench", f"{al:.6g}")], accb[(e0, t, "synthetic", "B", f"{al:.6g}")]
            for i in (2, 3, 4, 5, 6):
                worst = max(worst, abs(a[i] - b[i]) / max(abs(b[i]), 1e-30))
    check("'bench' = the bench's scheme B (bits, e_O, O, d_noise, e_G)", worst < 1e-6, f"max rel. difference {worst:.1e}")
    G = {t: (data[t][0] + data[t][1]) / 2 for t in L}
    xs = {t: data[t][3] * G[t] for t in L}
    N = {t: nest(data[t][2], data[t][3], G[t]) for t in L}
    betas = {t: fit_betas(xs, t) for t in L[3:]}
    # with c_t = c_{t-1} the 'cur' input is bit-identical to the bench's expression
    data1 = dict(data)
    data1[e0 - 1] = data[e0 - 1][:3] + (data[e0][3],)
    same = torch.equal(nhat("cur", e0, data1, G, N, xs, betas), nest(data[e0][2], data[e0][3], G[e0 - 1]))
    check("'cur' = bench expression when c_{t-1} = c_t (bit-identical)", same)

    # 2. Frobenius quantities = Part A's closed forms from the recordable scalars (gg, gc, mm, gm, gg_l1, gg_l2)
    try:
        import numpy as np
        import nhat_frobenius as pa
        T = len(L)
        F = {f: np.full((T, 1), np.nan) for f in pa.FIELDS}
        for i, t in enumerate(L):
            A, B, M, c = data[t]
            F["gg"][i, 0], F["gc"][i, 0], F["mm"][i, 0], F["gm"][i, 0] = s64(G[t]), s64(xs[t]), s64(M), dot64(G[t], M)
            if i >= 1:
                F["gg_l1"][i, 0] = dot64(G[t], G[t - 1])
            if i >= 2:
                F["gg_l2"][i, 0] = dot64(G[t], G[t - 2])
        Gm, _, beta1, b2 = pa.gram(F, L)
        worst = 0.0
        for cand in CANDS:
            q = pa.per_cand(Gm, pa.coefs(cand, beta1=beta1, b2=b2))
            for row in rows:
                if row[7] != cand:
                    continue
                i = L.index(row[1])
                for key, col in (("err2", 10), ("dot", 11), ("hat2", 12)):
                    ref = float(q[key][i, 0]) if np.ndim(q[key]) else float(q[key])
                    scale = max(row[9], 1e-30)
                    worst = max(worst, abs(ref - row[col]) / scale)
        check("Frobenius = Part A closed forms (err2, dot, hat2; all candidates)", worst < 1e-4, f"max |diff| / |N|^2 {worst:.1e}")
    except ImportError as e:
        check("Part A module importable", False, str(e))

    # 3. prevN = N_hat(mu / (1 + mu) x_{t-1}); fits recover AR coefficients
    t = e0 + 1
    d = s64(nhat("prevN", t, data, G, N, xs, betas) - nest(data[t][2], MU / (1 + MU) * data[t - 1][3], G[t - 1])) / s64(N[t])
    check("mu N_{t-1} = N_hat(mu/(1+mu) x_{t-1})", math.sqrt(d) < 1e-5, f"{math.sqrt(d):.1e}")
    torch.manual_seed(5)
    z = {0: torch.randn(m, n, device=dev), 1: torch.randn(m, n, device=dev)}
    for i in range(2, 6):
        z[i] = -0.7 * z[i - 1] + 0.2 * z[i - 2]
    b1, (c1, c2) = fit_betas(z, 5)
    check("fit2 recovers AR(2) coefficients", abs(c1 + 0.7) < 1e-4 and abs(c2 - 0.2) < 1e-4, f"{c1:.5f}, {c2:.5f}")
    z2 = {0: torch.randn(m, n, device=dev)}
    for i in range(1, 4):
        z2[i] = -0.8 * z2[i - 1]
    check("fit1 recovers AR(1) coefficient", abs(fit_betas({**z2, -1: z2[0]}, 3)[0] + 0.8) < 1e-5)

    # 4. oracle: overlaps 1, diagonal share = own, rank-1 exact, zero errors; energy matrix of N diagonal
    orows = [r for r in rows if r[7] == "oracle"]
    i0 = BASIS_FIELDS.index("ovU0")
    ok = all(abs(r[i0 + b] / r[i0 + 2 * NB + b] - 1) < 1e-4 and abs(r[i0 + NB + b] / r[i0 + 2 * NB + b] - 1) < 1e-4
             for r in orows for b in range(NB))
    check("oracle: subspace overlaps = 1 in every bin", ok)
    ok = all(abs(r[i0 + 3 * NB + b] / r[i0 + 4 * NB + b] - 1) < 1e-4 for r in orows for b in range(NB))
    check("oracle: diagonal energy = own sigma^2 in every bin", ok)
    ok = all(abs(r[16] - 1) < 1e-5 and abs(r[17] - 1) < 1e-5 and abs(r[18] - 1) < 1e-5 and r[10] < 1e-12 * r[9] and r[15] < 1e-12
             for r in orows)
    check("oracle: rank 1 exact, |N_hat - N| = 0, NS(N_hat) = O", ok)
    Eo = eacc[(e0, e0, "oracle", "N")]
    Em = torch.tensor(Eo[1:]).view(NB, NB) / Eo[0]
    off = float((Em - torch.diag(torch.diagonal(Em))).abs().max())
    check("oracle: energy matrix of N is diagonal", off < 1e-5, f"max off-diagonal {off:.1e}")

    # 5. energy matrices: total 1; rows = energy in N's L-shapes, columns = in N_hat's (bench projectors)
    t = e0 + 2
    A, B, M, c = data[t]
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = [int((bmap == b).sum()) for b in range(NB)]
    U, s, V = thin_svd(N[t])
    own_bs = Basis(U, full_v(V))
    Uh, _, Vh = thin_svd(nhat("t2", t, data, G, N, xs, {**betas, t: fit_betas(xs, t)}))
    bs = Basis(Uh, full_v(Vh))
    X = (A - B) / 2
    E = energy_matrix(X, own_bs, bs, bmap, nvals)
    lp = xb.lproj_parts(X, U.float(), V.float(), cut)
    lph = xb.lproj_parts(X, Uh.float(), Vh.float(), cut)
    X2 = s64(X)
    er = max(abs(float(E[b].sum()) - s64(lp[b])) / X2 for b in range(NB) if lp[b] is not None)
    ec = max(abs(float(E[:, b].sum()) - s64(lph[b])) / X2 for b in range(NB) if lph[b] is not None)
    check("energy matrix: total = |X|^2", abs(float(E.sum()) / X2 - 1) < 1e-5, f"{float(E.sum()) / X2:.6f}")
    check("energy matrix: rows = N's bins, columns = N_hat's bins", er < 1e-5 and ec < 1e-5, f"{er:.1e}, {ec:.1e}")
    Uf2, Vf2 = own_bs.U.clone(), own_bs.Vf.clone()
    Uf2[:, :3] *= -1
    Vf2[:, :3] *= -1
    E2 = energy_matrix(X, Basis(Uf2, Vf2), bs, bmap, nvals)
    check("energy matrix invariant to singular-vector signs", float((E2 - E).abs().max()) / X2 < 1e-5)

    # 6. every candidate exact at fine quantization; coarser step -> fewer bits, larger error
    acc2 = defaultdict(lambda: [0.0] * 9)
    run_part_basis(data, L, n, "synthetic", "syn", e0, e0, dev, CANDS, (1e-4,), acc2, [], defaultdict(lambda: [0.0] * 65),
                   energies=False)
    worst = max(math.sqrt(acc2[(e0, t, "synthetic", cd, "0.0001")][3] / acc2[(e0, t, "synthetic", cd, "0.0001")][5])
                for cd in CANDS for t in range(e0, e0 + 4))
    check("every candidate exact at alpha = 1e-4", worst < 1e-3, f"max e_O/d_noise {worst:.1e}")
    mono = []
    for cd in CANDS:
        bits = [sum(acc[(e0, t, "synthetic", cd, f"{al:.6g}")][2] for t in range(e0, e0 + 4)) for al in ALPHAS]
        eo = [sum(acc[(e0, t, "synthetic", cd, f"{al:.6g}")][3] for t in range(e0, e0 + 4)) for al in ALPHAS]
        mono.append(bits[0] > bits[2] > bits[-1] and eo[0] < eo[2] < eo[-1])  # (capped bins plateau at large alpha)
    check("coarser alpha -> fewer bits, larger error (every candidate)", all(mono), str(mono))
    print("SELFTEST-BASIS " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace
# ------------------------------------------------------------------------------------------

def write_rows(path, fields, rows):
    xb.write_csv(path, fields, rows)


def main():
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC", "1")))
    dev = f"cuda:{proc}" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda"):
        torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    if not xb.selftest(dev):
        sys.exit(1)
    if not selftest_basis(dev):
        sys.exit(1)
    print(f"[p{proc}] self-tests {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    evals0 = [int(x) for x in os.environ["EVALS"].split(",")]
    key_map = dict(DITHER_E0)
    if os.environ.get("DITHER_E0"):
        key_map = {int(a): int(b) for a, b in (kv.split(":") for kv in os.environ["DITHER_E0"].split(","))}
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    for e0 in evals0:
        L = list(range(e0 - 4, e0 + 4))
        key_e0 = key_map.get(e0, e0)
        assert all(t in g_files for t in L), f"missing gradient steps in {L}"
        if L[0] in m_files:
            mstep, forward = L[0], True
        elif L[-1] + 1 in m_files:
            mstep, forward = L[-1] + 1, False
        else:
            raise FileNotFoundError(f"no momentum at {L[0]} or {L[-1] + 1}")
        where, meta = {}, {}
        for (inst, rank), path in g_files[L[0]].items():
            f = torch.load(path, map_location="cpu")
            for i, nme in enumerate(f["names"]):
                where.setdefault(nme, {})[inst] = rank
                if inst == 0:
                    split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                    meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
            del f
        ranks0 = sorted({w[0] for w in where.values()})
        mine = ranks0[proc::nproc]
        acc = defaultdict(lambda: [0.0] * 9)
        eacc = defaultdict(lambda: [0.0] * (1 + NB * NB))
        rows = []
        missing_clip = 0
        for rank0 in mine:
            names = sorted(nme for nme, w in where.items() if w[0] == rank0)
            if max_matrices:
                names = names[:max_matrices]
            rank1 = where[names[0]][1]
            raw = {nme: {} for nme in names}
            for t in L:
                a = torch.load(g_files[t][(0, rank0)], map_location="cpu")["own"]
                b = torch.load(g_files[t][(1, rank1)], map_location="cpu")["own"]
                for nme in names:
                    raw[nme][t] = (a[nme], b[nme])
                del a, b
            mom = torch.load(m_files[mstep][rank0], map_location="cpu")["momentum"]
            print(f"[p{proc}] eval0 {e0} (dither key {key_e0}): rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, "
                  f"momentum at {mstep} ({'forward' if forward else 'backward'})", flush=True)
            for nme in names:
                cs = {}
                for t in L:
                    if (t, nme) not in clip:
                        missing_clip += 1
                    cs[t] = clip.get((t, nme), 1.0)
                gs = {t: [x.to(dev).float() for x in raw[nme][t]] for t in L}
                Mfull = {}
                Mt = mom[nme].to(dev).float()
                if forward:
                    for t in L:
                        Mfull[t] = Mt
                        Mt = torch.lerp(Mt, cs[t] * (gs[t][0] + gs[t][1]) / 2, 1 - MU)
                else:
                    for t in reversed(L):
                        Mt = (Mt - (1 - MU) * cs[t] * (gs[t][0] + gs[t][1]) / 2) / MU
                        Mfull[t] = Mt
                cands = CANDS + (("bench",) if any(cs[t] != cs[t - 1] for t in range(e0 - 1, e0 + 4)) else ())
                qkv = meta.get(nme)
                for pi, (suffix, _) in enumerate(xb.pieces(Mfull[L[0]], qkv)):
                    data = {}
                    for t in L:
                        tr = [xb.pieces(x, qkv)[pi][1] for x in (gs[t][0], gs[t][1], Mfull[t])]
                        if tr[0].shape[0] > tr[0].shape[1]:
                            tr = [x.T for x in tr]
                        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
                    r_, c_ = data[L[0]][0].shape
                    sec = run_part_basis(data, L, max(r_, c_), xb.kind_of(nme) + suffix, nme + suffix, e0, key_e0, dev, cands, ALPHAS,
                                         acc, rows, eacc)
                    print(f"[p{proc}]   {nme + suffix} {r_}x{c_} ({len(cands)} candidates): {sec:.1f} s", flush=True)
                    del data
                del gs, Mfull
                torch.cuda.empty_cache()
            del raw, mom
        if missing_clip:
            print(f"[p{proc}] WARNING: {missing_clip} (step, matrix) clip factors missing, 1.0 used", flush=True)
        write_rows(os.path.join(out_dir, f"curves_e{e0}_p{proc}.csv"), CURVE_FIELDS,
                   [[k[0], k[1], k[2], k[3], k[4]] + v for k, v in sorted(acc.items())])
        write_rows(os.path.join(out_dir, f"basis_e{e0}_p{proc}.csv"), BASIS_FIELDS, rows)
        write_rows(os.path.join(out_dir, f"energy_e{e0}_p{proc}.csv"), ENERGY_FIELDS,
                   [[k[0], k[1], k[2], k[3], int(v[0])] + v[1:] for k, v in sorted(eacc.items())])
        print(f"[p{proc}] eval0 {e0} written ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
