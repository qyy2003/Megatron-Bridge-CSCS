"""Offline bench: how far can Muon's cross-datacenter gradient exchange be compressed, measured by
the error of the resulting Muon UPDATE (not of the gradient)? Needs torch (a job in the container):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> EVALS=494,1002,104 \
        TEST=analysis/2026-12-09-xdc-gradient-codec/scripts/xdc_codec_bench.py NPROC=4 \
        SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch

Every process first runs a synthetic self-test (exits 1 if it fails), then its share of the trace
(one instance-0 rank and the matching instance-1 rank). SELFTEST_ONLY=1 stops after the test;
MAX_MATRICES=k takes only the first k matrices of each rank (smoke).

Muon (Megatron settings of the run: momentum 0.95, Nesterov, quintic Newton-Schulz, 5 steps,
QKV parts orthogonalized separately). Megatron's buffer is an EMA, M' = lerp(M, c g, 1 - mu), and
with Nesterov the orthogonalized input is lerp(c g, M', mu) = mu^2 M + (1 - mu^2) c g: the new
global gradient is 9.75% of N, not 5%. c = the run's clip factor (statistics). M is shared exactly.

Per eval step t and part (oriented wide, m <= n; NS is transpose-equivariant):
  O     = NS(N(G)),  G = (G_A + G_B) / 2
  d_noise from O(G_A), O(G_B):  dn2 = (|O(G_A) - O|^2 + |O(G_B) - O|^2) / 2
  scheme -> G_hat = (G_A_hat + G_B_hat) / 2,  e_O^2 = |NS(N(G_hat)) - O|^2
Pooled over parts with the update scale s^2 = max(m, n) (Muon's spectral scale of the part).

Bins: singular directions of a shared matrix, ranked; bins rank 1, to 1%, 1-2%, 2-5%, 5-10%, 10-25%,
25-50%, 50-100% of m. A coefficient (i, j) of U^T X V (V completed to n x n) belongs to the bin of
min(i, j): the polar factor's first-order response to it is 1 / (sigma_i + sigma_j) (block,
antisymmetric part) or 1 / sigma_i (complement columns j >= m), i.e. it is set by the LARGER
singular value of the pair. So direction i "owns" its L-shape {(i, j >= i)} + {(j >= i, i)}.

Schemes (each datacenter codes its own gradient; G_hat is what both sides agree on):
  E        dithered uniform quantizer (subtractive dither, shared seed), step alpha * rms(x) per part,
           entropy coded (empirical entropy of the symbols + 16 bits per used symbol + side scalars)
  A-P1     x - P quantized as in E, P = beta * previous decoded global gradient (closed loop)
  A-P2     P = beta * M_t (momentum before the step)
  A-P3     P = per bin of the previous step's N (its singular directions), fitted coefficients on:
           off-diagonal L-shape part of G_hat_{t-1}, its diagonal (slopes), and the diagonal of the
           previous update O_hat_{t-1} (ping-pong: slope after = slope before - curvature * step)
  B        coefficients in the shared basis (SVD of mu^2 M_t + (1 - mu^2) c G_{t-1}), step per bin
           alpha * rms(x) * gbar / g_b (g_b = measured NS gain of the bin at the previous step, noise-level
           amplitude), capped at sqrt(12) * noise rms of the bin (previous step's A - B): the
           quantization error of a bin never exceeds the batch noise there
  B-nocap  B without the cap
  AB       residual x - P3 coded as in B
  C16, C4  one-sided rank-r projection onto the shared top-r left subspace, r = m/16, m/4, coefficients
           quantized as in E; one step, no error feedback
  D, D-rel B, but on alternate eval steps (1st, 3rd) the bins classified "hop" are not sent (zero).
           Class from the previous step's slopes along N_{t-2}'s directions: before = u^T G_{t-2} v,
           after = u^T G_{t-1} v; hop if share(after < 0) >= 0.9 (D) / 0.6 (D-rel) and sum(after) < 0
  Z0, ZM, ZP1  zero-rate references: G_hat = 0, beta * M_t, beta * G_{t-1}
Simplifications (stated in the README): bases, gains, caps and hop classes come from the exact
previous-step state (a real codec would use the decoded state); M is the run's momentum (a coded
run has its own, but shared, momentum); the warm-up step t1 - 1 uses the exact G_{t1-2} as history.
"""

import csv
import glob
import math
import os
import re
import sys
import time
import zlib
from collections import defaultdict

import numpy as np
import torch


MU = 0.95
QUINTIC = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
           (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
NB = len(BINS)
ALPHAS = tuple(0.125 * 2 ** (k / 2) for k in range(15))  # 0.125 ... 16
SCHEMES = ("E", "A-P1", "A-P2", "A-P3", "B", "B-nocap", "AB", "C16", "C4", "D", "D-rel")
ZERO_RATE = ("Z0", "ZM", "ZP1")
SIDE = 16  # bits per side scalar
TABLE = 16  # bits per used symbol of a frequency table
EPS_SMALL = 1e-4  # small-perturbation amplitude: |k E| = EPS_SMALL |N|

CURVE_FIELDS = ["eval0", "t", "kind", "scheme", "alpha", "parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2"]
BIN_FIELDS = ["eval0", "t", "name", "kind", "m", "n", "s2", "bin", "dirs", "values", "O2", "dn2", "G2", "GX2", "noise2",
              "g2_small", "g2_noise", "g2_polar", "res2_P1", "res2_P2", "res2_P3", "hop", "hop_rel", "uphill", "sum_after",
              "diag2", "diag_res_persist", "diag_res_pp"]
PART_FIELDS = ["eval0", "t", "name", "kind", "m", "n", "s2", "c", "O2", "dn2", "G2", "gn2", "d_medium2", "d_polar2",
               "beta_P1", "beta_P2", "hop_bins", "hop_rel_bins", "seconds"]


# ------------------------------------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------------------------------------

def s64(x):
    return float(x.pow(2).sum(dtype=torch.float64))


def dot64(a, b):
    return float((a * b).sum(dtype=torch.float64))


def ns(x, steps=5):
    """Quintic Newton-Schulz of emerging_optimizers (Frobenius-normalized input)."""
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    X = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=1e-7)
    for i in range(steps):
        a, b, c = QUINTIC[i % len(QUINTIC)]
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transpose else X


def nest(M, c, G):
    """Nesterov input of Megatron's Muon: lerp(c G, lerp(M, c G, 1 - mu), mu)."""
    return (MU * MU) * M + ((1 - MU * MU) * c) * G


def thin_svd(N):
    """Wide N (m <= n) -> U (m x m), s (m), V (n x m), fp64, s descending. Gram eigh + QR of V."""
    Nd = N.double()
    lam, U = torch.linalg.eigh(Nd @ Nd.T)
    lam, U = lam.flip(0), U.flip(1)
    s = lam.clamp_min(0).sqrt()
    V = (Nd.T @ U) / s.clamp_min(float(s[0]) * 1e-12)
    Q, R = torch.linalg.qr(V)
    V = Q * torch.sign(torch.diagonal(R)).masked_fill(torch.diagonal(R) == 0, 1.0)
    return U, s, V


def full_v(V):
    """Complete V (n x m, orthonormal columns) to an n x n orthonormal matrix, first m columns = V."""
    n, m = V.shape
    Q, R = torch.linalg.qr(V, mode="complete")
    d = torch.sign(torch.diagonal(R)).masked_fill(torch.diagonal(R) == 0, 1.0)
    Q[:, :m] = Q[:, :m] * d
    return Q


def cuts_of(k):
    cut = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in FRACS]
    for i in range(1, len(cut)):
        cut[i] = max(cut[i], cut[i - 1])
    return cut


def rank_bins(k, dev):
    cut = cuts_of(k)
    rb = torch.empty(k, dtype=torch.long, device=dev)
    for b in range(NB):
        rb[cut[b]:cut[b + 1]] = b
    return rb, cut


def coef_bins(m, n, rb):
    i = torch.arange(m, device=rb.device)[:, None]
    j = torch.arange(n, device=rb.device)[None, :]
    return rb[torch.minimum(i, j)]


def entropy_bits(q, bmap=None, nb=1, skip=None):
    """Empirical entropy of integer symbols q (per bin if bmap given) + TABLE bits per used symbol.
    Symbols with bmap == skip are not coded."""
    qi = q.long()
    lo = int(qi.min())
    width = int(qi.max()) - lo + 1
    key = qi - lo if bmap is None else bmap * width + (qi - lo)
    if skip is not None:
        key = key[bmap != skip]
    if key.numel() == 0:
        return 0.0
    nbe = nb if bmap is not None else 1
    if nbe * width <= (1 << 26):
        cnt = torch.bincount(key.flatten(), minlength=nbe * width).view(nbe, width)
    else:
        kb, cnt1 = torch.unique(key.flatten(), return_counts=True)
        rows = (kb // width) if bmap is not None else torch.zeros_like(kb)
        out = 0.0
        for r in rows.unique():
            c = cnt1[rows == r].double()
            out += float(-(c * torch.log2(c / c.sum())).sum()) + TABLE * c.numel()
        return out
    c = cnt.double()
    tot = c.sum(1, keepdim=True).clamp_min(1)
    nz = c > 0
    h = torch.where(nz, -c * torch.log2(torch.where(nz, c, torch.ones_like(c)) / tot), torch.zeros_like(c))
    return float(h.sum()) + TABLE * float(nz.sum())


def dquant(x, step, gen, bmap=None, nb=1, skip=None):
    """Subtractive dithered uniform quantizer. step: scalar or tensor broadcastable to x."""
    u = torch.rand(x.shape, generator=gen, device=x.device, dtype=x.dtype) - 0.5
    q = torch.round(x / step + u)
    xh = (q - u) * step
    if skip is not None:
        xh = torch.where(bmap == skip, torch.zeros_like(xh), xh)
    return xh, entropy_bits(q, bmap, nb, skip)


def make_gen(dev, *key):
    g = torch.Generator(device=dev)
    g.manual_seed(zlib.crc32(repr(key).encode()))
    return g


def rms(x):
    return math.sqrt(s64(x) / x.numel())


class Basis:
    """Shared full basis: U (m x m), Vf (n x n), coefficients C = U^T X Vf."""

    def __init__(self, U, Vf):
        self.U, self.Vf = U.float(), Vf.float()

    def fwd(self, X):
        return self.U.T @ X @ self.Vf

    def inv(self, C):
        return self.U @ C @ self.Vf.T


def lproj_parts(X, U, V, cut):
    """Projections of X onto the L-shapes of the rank bins of the thin basis (U m x m, V n x m):
    Q_r(X) = X - (I - U_r U_r^T) X (I - V_r V_r^T); P_b = Q_hi - Q_lo. Returns list (None = empty bin)."""
    out, prev = [], torch.zeros_like(X)
    for b in range(NB):
        lo, hi = cut[b], cut[b + 1]
        if hi == lo:
            out.append(None)
            continue
        Ur, Vr = U[:, :hi], V[:, :hi]
        A = Ur.T @ X
        Qr = Ur @ A + (X @ Vr) @ Vr.T - Ur @ (A @ Vr) @ Vr.T
        out.append(Qr - prev)
        prev = Qr
    return out


def diag_coef(X, U, V):
    """u_i^T X v_i for every direction."""
    return ((U.T @ X) * V.T).sum(1)


def diag_parts(d, U, V, cut):
    """Rank-1 sums sum_{i in bin} d_i u_i v_i^T per bin."""
    out = []
    for b in range(NB):
        lo, hi = cut[b], cut[b + 1]
        out.append(None if hi == lo else (U[:, lo:hi] * d[lo:hi]) @ V[:, lo:hi].T)
    return out


def lstsq_small(Ys, x):
    """Coefficients of the least-squares fit of x by the matrices Ys (ridge 1e-12 relative)."""
    k = len(Ys)
    A = torch.empty(k, k, dtype=torch.float64)
    r = torch.empty(k, dtype=torch.float64)
    for i in range(k):
        r[i] = dot64(Ys[i], x)
        for j in range(i, k):
            A[i, j] = A[j, i] = dot64(Ys[i], Ys[j])
    A += torch.eye(k, dtype=torch.float64) * (1e-12 * float(torch.diagonal(A).max().clamp_min(1e-300)))
    return torch.linalg.solve(A, r).tolist()


def p3_predict(x, Gp, Op, svd1, cut):
    """Ping-pong-aware predictor: per bin of N_{t-1}'s directions, fitted coefficients on the off-diagonal
    L-shape of G_{t-1}, the diagonal of G_{t-1} and the diagonal of O_{t-1}. Returns (P, n_side_scalars)."""
    U, _, V = svd1
    lp = lproj_parts(Gp, U, V, cut)
    dg = diag_parts(diag_coef(Gp, U, V), U, V, cut)
    do = diag_parts(diag_coef(Op, U, V), U, V, cut)
    P = torch.zeros_like(x)
    nside = 0
    for b in range(NB):
        if lp[b] is None:
            continue
        Ys = [lp[b] - dg[b], dg[b], do[b]]
        coef = lstsq_small(Ys, x)
        nside += 3
        for cf, Y in zip(coef, Ys):
            P += cf * Y
    return P, nside


# ------------------------------------------------------------------------------------------
# Per part: everything for one window
# ------------------------------------------------------------------------------------------

def polar_gain2(s, m, n, bmap_block, k, nvals):
    """First-order gain^2 per bin of the exact polar factor, per unit G error, for iid coefficients."""
    ss = s.double()
    W = 2.0 / (ss[:, None] + ss[None, :]).clamp_min(1e-300) ** 2
    W.fill_diagonal_(0.0)
    out = []
    comp = (n - m) / ss.clamp_min(1e-300) ** 2
    rb_diag = torch.diagonal(bmap_block)
    for b in range(NB):
        if nvals[b] == 0:
            out.append(float("nan"))
            continue
        tot = float(W[bmap_block == b].sum()) + float(comp[rb_diag == b].sum())
        out.append(k * k * tot / nvals[b])
    return out


def run_part(data, L, scale2, kind, name, eval0, dev, acc, bin_rows, part_rows, alphas=ALPHAS, schemes=SCHEMES,
             medium_floor=True):
    """data[t] = (A, B, M, c) for t in L (wide fp32 on dev). L = [t1-2, t1-1 (warm-up), t1 .. t4]."""
    t_start = time.time()
    A0 = data[L[0]][0]
    m, n = A0.shape
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = [int((bmap == b).sum()) for b in range(NB)]
    ndirs = [cut[b + 1] - cut[b] for b in range(NB)]
    warm, evals = L[1], L[2:]
    G, N, O, svdN = {}, {}, {}, {}
    for t in L:
        A, B, M, c = data[t]
        G[t] = (A + B) / 2
        N[t] = nest(M, c, G[t])
        O[t] = ns(N[t])
        U, s, V = thin_svd(N[t])
        svdN[t] = (U.float(), s, V.float())
    basis, gains, capnu, hop = {}, {}, {}, {}
    for t in [warm] + evals:
        A, B, M, c = data[t]
        k = (1 - MU * MU) * c
        Uh, sh, Vh = thin_svd(nest(M, c, G[t - 1]))
        bs = Basis(Uh, full_v(Vh))
        basis[t] = bs
        Cn = bs.fwd(A - G[t])
        nu_now = [math.sqrt(s64(Cn[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
        Cp = bs.fwd((data[t - 1][0] - data[t - 1][1]) / 2)
        capnu[t] = [math.sqrt(s64(Cp[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
        del Cn, Cp
        nrmN = math.sqrt(s64(N[t]))
        g2s, g2n = [], []
        gen = make_gen(dev, "sens", eval0, t, name)
        for b in range(NB):
            if nvals[b] == 0:
                g2s.append(float("nan"))
                g2n.append(float("nan"))
                continue
            Z = torch.randn(m, n, generator=gen, device=dev) * (bmap == b)
            E = bs.inv(Z)
            e2 = s64(E)
            for amp, lst in ((EPS_SMALL * nrmN / (k * math.sqrt(e2)), g2s), (nu_now[b] / math.sqrt(e2 / nvals[b]), g2n)):
                Es = E * amp
                dO = ns(N[t] + k * Es) - O[t]
                lst.append(s64(dO) / max(s64(Es), 1e-300))
            del Z, E
        gains[t] = {"small": g2s, "noise": g2n, "polar": polar_gain2(svdN[t][1], m, n, bmap[:, :m], k, nvals), "nu": nu_now}
        if t in evals:
            U2, _, V2 = svdN[t - 2]
            after = diag_coef(G[t - 1], U2, V2)
            hp, hr, up, sa = [], [], [], []
            for b in range(NB):
                lo, hi = cut[b], cut[b + 1]
                if hi == lo:
                    hp.append(False)
                    hr.append(False)
                    up.append(float("nan"))
                    sa.append(float("nan"))
                    continue
                a = after[lo:hi]
                share = float((a < 0).double().mean())
                tot = float(a.double().sum())
                up.append(share)
                sa.append(tot)
                hp.append(share >= 0.9 and tot < 0)
                hr.append(share >= 0.6 and tot < 0)
            hop[t] = (hp, hr, up, sa)

    # ---- reference quantities and the per-bin tables (eval steps) ----
    ref = {}
    for t in evals:
        A, B, M, c = data[t]
        OA, OB = ns(nest(M, c, A)), ns(nest(M, c, B))
        dn2 = (s64(OA - O[t]) + s64(OB - O[t])) / 2
        gn2 = (s64(A - G[t]) + s64(B - G[t])) / 2
        ref[t] = dict(O2=s64(O[t]), dn2=dn2, G2=s64(G[t]), gn2=gn2)
        d_med = float("nan")
        if medium_floor:
            torch.set_float32_matmul_precision("medium")
            Om = ns(N[t])
            torch.set_float32_matmul_precision("highest")
            d_med = s64(Om - O[t])
        U, s, V = svdN[t]
        d_pol = s64(O[t] - U @ V.T)
        b1 = [dot64(X, G[t - 1]) / s64(G[t - 1]) for X in (A, B)]
        b2 = [dot64(X, M) / s64(M) for X in (A, B)]
        part_rows.append([eval0, t, name, kind, m, n, scale2, f"{c:.6g}", ref[t]["O2"], dn2, ref[t]["G2"], gn2, d_med, d_pol,
                          sum(b1) / 2, sum(b2) / 2, sum(hop[t][0]), sum(hop[t][1]), ""])
        # predictability (open loop: exact previous quantities), per bin of the shared basis
        bs = basis[t]
        res = {"G2": [0.0] * NB, "GX2": [0.0] * NB, "noise2": [0.0] * NB, "P1": [0.0] * NB, "P2": [0.0] * NB, "P3": [0.0] * NB}

        def add(key, X, w=1.0):
            C = bs.fwd(X)
            for b in range(NB):
                if nvals[b]:
                    res[key][b] += w * s64(C[bmap == b])

        add("G2", G[t])
        add("noise2", A - G[t])
        U1, _, V1 = svdN[t - 1]
        dg_rows = [[0.0] * NB, [0.0] * NB, [0.0] * NB]
        dprev = diag_coef(G[t - 1], U1, V1)
        om = diag_coef(O[t - 1], U1, V1)
        for X in (A, B):
            add("GX2", X, 0.5)
            add("P1", X - (dot64(X, G[t - 1]) / s64(G[t - 1])) * G[t - 1], 0.5)
            add("P2", X - (dot64(X, M) / s64(M)) * M, 0.5)
            P3, _ = p3_predict(X, G[t - 1], O[t - 1], svdN[t - 1], cut)
            add("P3", X - P3, 0.5)
            # ping-pong identity on the slopes along the previous step's directions
            dx = diag_coef(X, U1, V1).double()
            for b in range(NB):
                lo, hi = cut[b], cut[b + 1]
                if hi == lo:
                    continue
                y, x1, x2 = dx[lo:hi], dprev[lo:hi].double(), om[lo:hi].double()
                dg_rows[0][b] += 0.5 * float((y * y).sum())
                a1 = float((x1 * y).sum() / (x1 * x1).sum().clamp_min(1e-300))
                dg_rows[1][b] += 0.5 * float(((y - a1 * x1) ** 2).sum())
                Xm = torch.stack([x1, x2], 1)
                sol = torch.linalg.lstsq(Xm.cpu(), y.cpu()[:, None]).solution.to(y.device)[:, 0]
                dg_rows[2][b] += 0.5 * float(((y - Xm @ sol) ** 2).sum())
        hp, hr, up, sa = hop[t]
        for b in range(NB):
            bin_rows.append([eval0, t, name, kind, m, n, scale2, BINS[b], ndirs[b], nvals[b], ref[t]["O2"], dn2,
                             res["G2"][b], res["GX2"][b], res["noise2"][b], gains[t]["small"][b], gains[t]["noise"][b],
                             gains[t]["polar"][b], res["P1"][b], res["P2"][b], res["P3"][b], int(hp[b]), int(hr[b]), up[b], sa[b],
                             dg_rows[0][b], dg_rows[1][b], dg_rows[2][b]])

    def put(t, scheme, alpha, Gh, bits):
        Oh = ns(nest(data[t][2], data[t][3], Gh))
        r = ref[t]
        a = acc[(eval0, t, kind, scheme, f"{alpha:.6g}")]
        for i, v in enumerate((1, m * n, bits, scale2 * s64(Oh - O[t]), scale2 * r["O2"], scale2 * r["dn2"], s64(Gh - G[t]), r["G2"], r["gn2"])):
            a[i] += v
        return Oh

    # ---- zero-rate references ----
    for t in evals:
        A, B, M, c = data[t]
        put(t, "Z0", 0.0, torch.zeros_like(A), 0.0)
        bm = sum(dot64(X, M) for X in (A, B)) / 2 / s64(M)
        put(t, "ZM", 0.0, bm * M, SIDE)
        bp = sum(dot64(X, G[t - 1]) for X in (A, B)) / 2 / s64(G[t - 1])
        put(t, "ZP1", 0.0, bp * G[t - 1], SIDE)

    # ---- schemes, closed loop over [warm] + evals ----
    for scheme in schemes:
        for alpha in alphas:
            Gp, Op = G[L[0]], O[L[0]]
            for idx, t in enumerate([warm] + evals):
                A, B, M, c = data[t]
                off = scheme.startswith("D") and idx in (1, 3)
                parts, bits = [], 0.0
                for dc, X in (("A", A), ("B", B)):
                    gen = make_gen(dev, scheme, alpha, eval0, t, name, dc)
                    if scheme == "E":
                        xh, bt = dquant(X, alpha * rms(X), gen)
                        bt += SIDE
                    elif scheme in ("A-P1", "A-P2", "A-P3"):
                        if scheme == "A-P3":
                            P, nside = p3_predict(X, Gp, Op, svdN[t - 1], cut)
                        else:
                            R = Gp if scheme == "A-P1" else M
                            P, nside = (dot64(X, R) / max(s64(R), 1e-300)) * R, 1
                        rr = X - P
                        rh, bt = dquant(rr, alpha * rms(rr), gen)
                        xh = P + rh
                        bt += SIDE * (1 + nside)
                    elif scheme in ("B", "B-nocap", "AB", "D", "D-rel"):
                        bs = basis[t]
                        gsrc = gains[t - 1] if (t - 1) in gains else gains[t]
                        g = [math.sqrt(v) if v == v and v > 0 else 0.0 for v in gsrc["noise"]]
                        gbar = math.sqrt(sum(nvals[b] * g[b] ** 2 for b in range(NB)) / sum(nvals))
                        if scheme == "AB":
                            P, nside = p3_predict(X, Gp, Op, svdN[t - 1], cut)
                        else:
                            P, nside = None, 0
                        rr = X if P is None else X - P
                        base = alpha * rms(rr) * gbar
                        steps = []
                        for b in range(NB):
                            st = base / g[b] if g[b] > 0 else base
                            if scheme != "B-nocap":
                                st = min(st, math.sqrt(12.0) * capnu[t][b]) if capnu[t][b] > 0 else st
                            steps.append(max(st, 1e-30))
                        stepmap = torch.tensor(steps, device=dev, dtype=X.dtype)[bmap]
                        skip = None
                        bm2 = bmap
                        if off:
                            hp = hop[t][0] if scheme == "D" else hop[t][1]
                            hopmask = torch.tensor(hp, device=dev)[bmap]
                            bm2 = torch.where(hopmask, torch.full_like(bmap, NB), bmap)
                            skip = NB
                        Ch, bt = dquant(bs.fwd(rr), stepmap, gen, bm2, NB + 1, skip)
                        xh = bs.inv(Ch) if P is None else P + bs.inv(Ch)
                        bt += SIDE * (NB + nside)
                    elif scheme in ("C16", "C4"):
                        r = max(1, m // (16 if scheme == "C16" else 4))
                        Ur = basis[t].U[:, :r]
                        Y = Ur.T @ X
                        Yh, bt = dquant(Y, alpha * rms(Y), gen)
                        xh = Ur @ Yh
                        bt += SIDE
                    else:
                        raise ValueError(scheme)
                    parts.append(xh)
                    bits += bt / 2
                Gh = (parts[0] + parts[1]) / 2
                if t in ref:
                    Oh = put(t, scheme, alpha, Gh, bits)
                else:
                    Oh = ns(nest(M, c, Gh))
                Gp, Op = Gh, Oh
    part_rows[-1][-1] = f"{time.time() - t_start:.1f}"
    return time.time() - t_start


# ------------------------------------------------------------------------------------------
# Self-test on a synthetic case
# ------------------------------------------------------------------------------------------

def selftest(dev):
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
        if not ok:
            fails.append(name)

    torch.manual_seed(0)
    m, n = 48, 160

    def rand_orth(k):
        q, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64, device=dev))
        return q

    # 1. thin SVD and full basis
    sig = torch.tensor([1.0 / (1 + i) ** 1.5 for i in range(m)], dtype=torch.float64, device=dev)
    U0, V0 = rand_orth(m), rand_orth(n)[:, :m]
    N0 = (U0 * sig) @ V0.T
    U, s, V = thin_svd(N0.float())
    ref_s = torch.linalg.svdvals(N0)
    check("thin_svd singular values", float((s - ref_s).abs().max() / ref_s[0]) < 1e-5, f"{float((s - ref_s).abs().max() / ref_s[0]):.1e}")
    D = U.T @ N0 @ V
    off = float((D - torch.diag(torch.diagonal(D))).abs().max() / ref_s[0])
    check("thin_svd diagonalizes", off < 1e-5, f"off-diagonal {off:.1e}")
    Vf = full_v(V)
    check("full basis orthonormal", float((Vf.T @ Vf - torch.eye(n, dtype=torch.float64, device=dev)).abs().max()) < 1e-10)
    check("full basis keeps V", float((Vf[:, :m] - V).abs().max()) < 1e-10)
    # 2. nest = Megatron's lerp form; NS transpose-equivariant
    M = torch.randn(m, n, device=dev)
    G = torch.randn(m, n, device=dev)
    c = 0.4
    lerp_form = torch.lerp(c * G, torch.lerp(M, c * G, 1 - MU), MU)
    check("nesterov input = lerp form", float((nest(M, c, G) - lerp_form).abs().max()) < 1e-5)
    check("NS transpose-equivariant", float((ns(N0.float().T) - ns(N0.float()).T).abs().max()) < 1e-5)
    try:
        from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz as eo_ns
        X = torch.randn(64, 256, device=dev)
        ref = eo_ns(X, steps=5, coefficient_type="quintic")
        d = float((ref - ns(X)).norm() / ref.norm())
        check("NS = emerging_optimizers.newton_schulz (quintic, 5)", d < 1e-2, f"relative difference {d:.1e}")
    except Exception as e:  # informative only: the package API may differ
        print(f"INFO  emerging_optimizers.newton_schulz not compared: {type(e).__name__}: {e}", flush=True)
    # 3. L-shape projections = coefficient masks of the full basis
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    X = torch.randn(m, n, device=dev)
    Uf, Vff = U.float(), V.float()
    lp = lproj_parts(X, Uf, Vff, cut)
    bs = Basis(U, Vf)
    C = bs.fwd(X)
    errs = [float((lp[b] - bs.inv(C * (bmap == b))).abs().max()) for b in range(NB) if lp[b] is not None]
    check("L-shape projections = bin masks", max(errs) < 1e-4, f"{max(errs):.1e}")
    tot = sum(p for p in lp if p is not None)
    check("projections sum to X", float((tot - X).abs().max()) < 1e-4)
    check("basis round trip", float((bs.inv(bs.fwd(X)) - X).abs().max()) < 1e-4)
    # 4. quantizer: error variance step^2/12, independent of x; entropy of a fine Gaussian
    x = torch.randn(2_000_000, device=dev)
    gen = make_gen(dev, "q")
    xh, bits = dquant(x, 0.1, gen)
    ev = float((xh - x).var()) / (0.01 / 12)
    check("dither error variance = step^2/12", abs(ev - 1) < 0.01, f"ratio {ev:.4f}")
    hb = (bits - TABLE * 120) / x.numel()
    href = 0.5 * math.log2(2 * math.pi * math.e) - math.log2(0.1)
    check("entropy of a fine Gaussian", abs(hb - href) < 0.02, f"{hb:.4f} vs {href:.4f} bits")
    # 5. polar first-order gain per bin vs finite differences of the exact polar factor
    k = 1.0
    pg = polar_gain2(s, m, n, bmap[:, :m], k, [int((bmap == b).sum()) for b in range(NB)])
    U_, _, Vh_ = torch.linalg.svd(N0, full_matrices=False)
    P0 = U_ @ Vh_
    ratios = []
    for b in range(NB):
        if cut[b + 1] == cut[b]:
            continue
        acc2 = 0.0
        for rep in range(4):
            Z = torch.randn(m, n, dtype=torch.float64, device=dev) * (bmap == b)
            E = U @ Z @ Vf.T
            E = E * (1e-7 / float(E.norm()))
            Ue, _, Ve = torch.linalg.svd(N0 + E, full_matrices=False)
            acc2 += float(((Ue @ Ve) - P0).pow(2).sum()) / float(E.pow(2).sum())
        ratios.append(acc2 / 4 / pg[b])
    check("polar gain formula per bin", all(0.7 < r < 1.4 for r in ratios), " ".join(f"{r:.2f}" for r in ratios))
    # 6. end-to-end on a synthetic window: fine quantization reconstructs exactly
    L = list(range(10, 16))
    Ms = {L[0]: ((U0 * sig) @ V0.T).float() * 3}
    S = torch.randn(m, n, device=dev) * 0.3
    Dd = (U0[:, :6] @ V0[:, :6].T).float()
    data = {}
    for i, t in enumerate(L):
        noise = torch.randn(m, n, device=dev)
        Gt = S + (-1) ** t * Dd + 0.2 * torch.randn(m, n, device=dev)
        A, B = Gt + noise, Gt - noise
        data[t] = (A, B, Ms[t], 0.4)
        Ms[t + 1] = torch.lerp(Ms[t], 0.4 * Gt, 1 - MU)
    acc = defaultdict(lambda: [0.0] * 9)
    bin_rows, part_rows = [], []
    run_part(data, L, n, "synthetic", "syn", 12, dev, acc, bin_rows, part_rows, alphas=(1e-4,))
    for scheme in ("E", "A-P1", "A-P2", "A-P3", "B", "B-nocap", "AB", "D", "D-rel"):
        for t in L[2:]:
            if scheme.startswith("D") and t in (L[2], L[4]):
                continue
            a = acc[(12, t, "synthetic", scheme, "0.0001")]
            eo, eg = math.sqrt(a[3] / a[5]), math.sqrt(a[6] / a[8])
            tol_g = 1e-3 if scheme == "E" or scheme.startswith("A-") else 5e-2  # B-type: coarser steps in insensitive bins
            ok = eo < 1e-3 and eg < tol_g
            if t == L[2] or t == L[3] or not ok:
                check(f"{scheme} t={t} exact at fine quantization", ok, f"e_O/d_noise {eo:.1e}, e_G/g_noise {eg:.1e}")
    for scheme, r in (("C16", max(1, m // 16)), ("C4", m // 4)):
        t = L[3]
        a = acc[(12, t, "synthetic", scheme, "0.0001")]
        Ur = thin_svd(nest(data[t][2], 0.4, (data[t - 1][0] + data[t - 1][1]) / 2))[0].float()[:, :r]
        Gt = (data[t][0] + data[t][1]) / 2
        trunc = s64(Gt - Ur @ (Ur.T @ Gt))
        check(f"{scheme} error = truncation error", abs(a[6] / trunc - 1) < 1e-3, f"{a[6] / trunc:.5f}")
    acc2 = defaultdict(lambda: [0.0] * 9)
    run_part(data, L, n, "synthetic", "syn", 12, dev, acc2, [], [], alphas=(0.25, 1.0, 4.0), schemes=("E", "B-nocap"))
    for scheme in ("E", "B-nocap"):
        rows = [acc2[(12, t, "synthetic", scheme, f"{al:.6g}")] for al in (0.25, 1.0, 4.0) for t in [L[2]]]
        bits = [r[2] / r[1] for r in rows]
        eo = [math.sqrt(r[3] / r[5]) for r in rows]
        check(f"{scheme}: coarser step -> fewer bits, larger error", bits[0] > bits[1] > bits[2] and eo[0] < eo[1] < eo[2],
              "bits " + " ".join(f"{b:.2f}" for b in bits) + ", e_O/d_noise " + " ".join(f"{e:.3f}" for e in eo))
    print("SELFTEST " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace
# ------------------------------------------------------------------------------------------

def kind_of(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short)


def index_files(trace_dir):
    g_files = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt"))):
        step, inst, rank = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r(\d+)", os.path.basename(path)).groups())
        g_files[step][(inst, rank)] = path
    m_files = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(trace_dir, "m_s*_r*.pt"))):
        step, rank = (int(x) for x in re.search(r"m_s(\d+)_r(\d+)", os.path.basename(path)).groups())
        m_files[step][rank] = path
    return g_files, m_files


def load_clip(stats_dir):
    clip = {}
    for path in glob.glob(os.path.join(stats_dir, "stats_r*_s*.npz")):
        z = np.load(path)
        fields = [str(f) for f in z["fields"]]
        gc, gg = z["data"][:, :, fields.index("gc")], z["data"][:, :, fields.index("gg")]
        for i, s in enumerate(z["steps"]):
            for j, nme in enumerate(z["names"]):
                clip[(int(s), str(nme))] = float(np.sqrt(gc[i, j] / gg[i, j])) if gg[i, j] > 0 else 1.0
    return clip


def pieces(x, qkv):
    if not qkv:
        return [("", x)]
    rows, cols = x.shape
    dim = sum(qkv)
    parts = torch.split(x.view(rows // dim, dim, cols), qkv, dim=1)
    return [(f"#{'qkv'[i] if len(parts) == 3 else i}", p.reshape(-1, cols)) for i, p in enumerate(parts)]


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in rows:
            w.writerow([f"{v:.8g}" if isinstance(v, float) else v for v in r])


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
    if not selftest(dev):
        sys.exit(1)
    print(f"[p{proc}] self-test {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    evals0 = [int(x) for x in os.environ["EVALS"].split(",")]
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = index_files(trace_dir)
    clip = load_clip(stats_dir)
    for e0 in evals0:
        L = list(range(e0 - 2, e0 + 4))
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
        bin_rows, part_rows = [], []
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
            print(f"[p{proc}] eval0 {e0}: rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, momentum at {mstep} "
                  f"({'forward' if forward else 'backward'})", flush=True)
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
                qkv = meta.get(nme)
                for pi, (suffix, _) in enumerate(pieces(Mfull[L[0]], qkv)):
                    data = {}
                    for t in L:
                        tr = [pieces(x, qkv)[pi][1] for x in (gs[t][0], gs[t][1], Mfull[t])]
                        if tr[0].shape[0] > tr[0].shape[1]:
                            tr = [x.T for x in tr]
                        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
                    rows, cols = data[L[0]][0].shape
                    sec = run_part(data, L, max(rows, cols), kind_of(nme) + suffix, nme + suffix, e0, dev, acc, bin_rows, part_rows)
                    print(f"[p{proc}]   {nme + suffix} {rows}x{cols}: {sec:.1f} s", flush=True)
                    del data
                del gs, Mfull
                torch.cuda.empty_cache()
            del raw, mom
        if missing_clip:
            print(f"[p{proc}] WARNING: {missing_clip} (step, matrix) clip factors missing, 1.0 used", flush=True)
        curve_rows = [[k[0], k[1], k[2], k[3], k[4]] + v for k, v in sorted(acc.items())]
        write_csv(os.path.join(out_dir, f"curves_e{e0}_p{proc}.csv"), CURVE_FIELDS, curve_rows)
        write_csv(os.path.join(out_dir, f"bins_e{e0}_p{proc}.csv"), BIN_FIELDS, bin_rows)
        write_csv(os.path.join(out_dir, f"parts_e{e0}_p{proc}.csv"), PART_FIELDS, part_rows)
        print(f"[p{proc}] eval0 {e0} written ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
