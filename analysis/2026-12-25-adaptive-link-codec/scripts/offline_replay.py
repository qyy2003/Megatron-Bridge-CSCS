#!/usr/bin/env python3
"""Open-loop replay of link variants on the recorded half-batch gradient traces (login node, numpy only).

The recorded gradients a_t, b_t (the two datacenters' own gradients of one Muon matrix part, consecutive steps of a
trace window of job 5553596) are fed through Muon's momentum recursion under a link variant, and the update O^v_t is
compared with the undisturbed update O_t. OPEN LOOP: the weights, and therefore the gradients, do not respond to
the changed updates.

  M_t = mu M_{t-1} + (1 - mu) Ghat_t,   N_t = mu^2 M_{t-1} + (1 - mu^2) Ghat_t,   O_t = polar factor of N_t
  (mu = 0.95; the clip factor of the run is 1 in the windows used: checked from the GRADSTAT statistics)

Variants (Ghat_t; G = (a + b)/2):
  base        G_t
  lag:d       head_t + bulk_{t-d}
  headlag:d   head_{t-d} + bulk_t
  alllag:d    G_{t-d}
  own:d       a_t - a_{t-d} + G_{t-d}      (first d steps of the window: a_t)
  ownhalf     a_t
head/bulk of step t: in the singular basis of the variant's own causal proxy Nhat_t = mu^2 M^v_{t-1} + (1 - mu^2)
Ghat_{t-1} (first step of the window: M^v alone), head = the L-shaped coefficient set min(i, j) < c_h,
c_h = ceil(5% of min(m, n)); head(X) = P_U X + X P_V - P_U X P_V with the projectors on the top c_h left / right
singular vectors, bulk(X) = X - head(X).

Start of a lag (--startup):
  steady (default)  on the first d steps the part that has not arrived yet is replaced by the same part (head or
                    bulk, in the step's basis) of the variant's own momentum, which leaves that part of the momentum
                    unchanged: the state of a link that has always been late (exact for alllag: O^v_t = O_{t-d}).
  switchon          the missing part is zero on the first d steps (the emulator's and the toy's start).

Orthogonalisation, all three from one eigendecomposition of N^T N (float64): exact polar factor ("polar"), the run's
quintic Newton-Schulz as a map of the singular values ("ns5run": emerging_optimizers' five coefficient triples, after
division by the Frobenius norm), and the classic Muon quintic 3.4445, -4.7750, 2.0315 five times ("ns5kj").

Per part one npz with: Gram matrices over the window's steps of the update error E_t = O^v_t - O_t (three
orthogonalisations) and of the gradient error Ghat_t - G_t, per-rank-bin statistics of E (polar) in the basis of the
undisturbed N at block starts, the batch-noise references O(a_t) - O_t and O(b_t) - O_t (shared exact momentum:
the project's d_noise), head / bulk Gram matrices of the undisturbed run, and sanity checks.

Usage:
  python -B offline_replay.py --selftest
  python -B offline_replay.py --window 450 --sel 0,1,2 --out <dir> [--startup steady|switchon] [--variants ...]
  python -B offline_replay.py --list
"""
import argparse
import glob
import math
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

MU = 0.95
A2 = 1 - MU * MU
FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
BIN_LABELS = ("r1", "-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
NB = len(BIN_LABELS)
QUINTIC_RUN = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
               (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
QUINTIC_KJ = ((3.4445, -4.7750, 2.0315),) * 5
ORTH = ("polar", "ns5run", "ns5kj")
HEAD_FRAC = 0.05
BLOCK = 16                    # steps per block of the per-bin statistics
BLOCK_LAGS = (1, 2, 4)
BLOCK_KS = (2, 4, 8, 16)
FWD = 3                       # forward lags of the fixed-basis head / bulk statistics
TRACE = "/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000"
STATS = "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat"

VARIANTS = [("lag:1", "lag", 1), ("lag:2", "lag", 2), ("lag:3", "lag", 3),
            ("headlag:1", "headlag", 1), ("headlag:2", "headlag", 2),
            ("alllag:1", "alllag", 1), ("alllag:2", "alllag", 2),
            ("own:1", "own", 1), ("own:2", "own", 2), ("own:4", "own", 4), ("own:8", "own", 8),
            ("ownhalf", "ownhalf", 0)]

# (layer, matrix, part): spread over depth and kinds. 20 parts; "mtp" matrices are left out (4% of the values).
SELECTION = [
    ("0", "mlp.linear_fc1", ""), ("8", "mlp.linear_fc1", ""), ("16", "mlp.linear_fc1", ""), ("23", "mlp.linear_fc1", ""),
    ("1", "mlp.linear_fc2", ""), ("9", "mlp.linear_fc2", ""), ("17", "mlp.linear_fc2", ""), ("22", "mlp.linear_fc2", ""),
    ("0", "self_attention.in_proj", ""), ("12", "self_attention.in_proj", ""), ("22", "self_attention.in_proj", ""),
    ("2", "self_attention.out_proj", ""), ("10", "self_attention.out_proj", ""), ("21", "self_attention.out_proj", ""),
    ("3", "self_attention.linear_proj", ""), ("19", "self_attention.linear_proj", ""),
    ("11", "self_attention.linear_qkv", "q"), ("11", "self_attention.linear_qkv", "gate"),
    ("11", "self_attention.linear_qkv", "k"), ("11", "self_attention.linear_qkv", "v"),
    # extension (run if time allows)
    ("4", "mlp.linear_fc1", ""), ("12", "mlp.linear_fc1", ""), ("20", "mlp.linear_fc1", ""),
    ("5", "mlp.linear_fc2", ""), ("13", "mlp.linear_fc2", ""), ("19", "mlp.linear_fc2", ""),
    ("6", "self_attention.in_proj", ""), ("17", "self_attention.in_proj", ""),
    ("6", "self_attention.out_proj", ""), ("16", "self_attention.out_proj", ""),
    ("11", "self_attention.linear_proj", ""), ("23", "self_attention.linear_proj", ""),
    ("3", "self_attention.linear_qkv", "q"), ("3", "self_attention.linear_qkv", "gate"),
    ("3", "self_attention.linear_qkv", "k"), ("3", "self_attention.linear_qkv", "v"),
    ("23", "self_attention.linear_qkv", "q"), ("23", "self_attention.linear_qkv", "gate"),
    ("23", "self_attention.linear_qkv", "k"), ("23", "self_attention.linear_qkv", "v"),
]


def kind_of(name, part):
    for key, k in (("in_proj", "gdn_in"), ("out_proj", "gdn_out"), ("linear_proj", "attn_proj"),
                   ("linear_fc1", "fc1"), ("linear_fc2", "fc2")):
        if key in name:
            return k
    if "linear_qkv" in name:
        return "attn_" + (part or "qkv")
    return "other"


def bin_edges(r):
    out, lo = [], 0
    for hi in [1] + [max(1, math.ceil(f * r)) for f in FRACS]:
        hi = max(hi, lo)
        out.append((lo, hi))
        lo = hi
    return out


# ----------------------------------------------------------------------------- linear algebra

def eig(N):
    """N: m x k float32 (m >= k). -> singular values s (descending, float64) and right singular vectors V (k x k,
    float64) from the eigendecomposition of N^T N formed in float64."""
    N64 = N.astype(np.float64)
    w, V = np.linalg.eigh(N64.T @ N64)
    w, V = w[::-1], V[:, ::-1]
    return np.sqrt(np.clip(w, 0.0, None)), np.ascontiguousarray(V)


def ns_gain(s, coeffs):
    """Quintic Newton-Schulz as a map of the singular values: returns g with NS(N) = U diag(g s) V^T."""
    fro = math.sqrt(float(np.sum(s * s)))
    x = s / fro
    g = np.full_like(s, 1.0 / fro)
    for a, b, c in coeffs:
        x2 = x * x
        f = a + b * x2 + c * x2 * x2
        g = g * f
        x = x * f
    return g


def orth3(N, want=(True, True, True)):
    """N float32 m x k -> [polar, ns5run, ns5kj] (float32 m x k; None where not wanted), s, V (float64).
    O = N (V diag(g) V^T): the k x k factor in float64, the product in float32 (relative error ~ 6e-8 cond(N))."""
    s, V = eig(N)
    valid = s > 1e-9 * s[0]
    out = []
    for i, w in enumerate(want):
        if not w:
            out.append(None)
            continue
        g = (np.where(valid, 1.0 / np.where(valid, s, 1.0), 0.0) if i == 0
             else ns_gain(s, QUINTIC_RUN if i == 1 else QUINTIC_KJ))
        out.append(N @ ((V * g) @ V.T).astype(np.float32))
    return out, s, V


def head_basis(Nhat, ch):
    """Top-ch left / right singular vectors of Nhat (float32 in, float32 out)."""
    s, V = eig(Nhat)
    Vh = np.ascontiguousarray(V[:, :ch]).astype(np.float32)
    Uh = (Nhat @ Vh) / s[:ch].astype(np.float32)
    return Uh, Vh


def head_part(X, Uh, Vh):
    """L-shaped head set min(i, j) < c_h of X in the basis: P_U X + X P_V - P_U X P_V."""
    UtX = Uh.T @ X                    # ch x k
    XV = X @ Vh                       # m x ch
    return Uh @ (UtX - (UtX @ Vh) @ Vh.T) + XV @ Vh.T


def dot64(x, y):
    return float(np.einsum("ij,ij->", x, y, dtype=np.float64))


def gram64(X, Y=None, chunk=1 << 16):
    """X: [T, D] float32 -> X Y^T: float32 products over column chunks of 65,536, accumulated in float64."""
    Y = X if Y is None else Y
    G = np.zeros((X.shape[0], Y.shape[0]))
    for c in range(0, X.shape[1], chunk):
        G += X[:, c:c + chunk] @ Y[:, c:c + chunk].T
    return G


def lbins(Q, colx, edges):
    """Sums per L-shaped rank bin (min(i, j)) of a k x k matrix Q plus per-column extras colx (rows beyond k)."""
    tot = float(Q.sum())
    cum = [0.0]
    cx = np.concatenate([[0.0], np.cumsum(colx)])
    for lo, hi in edges:
        cum.append(tot - float(Q[hi:, hi:].sum()) + float(cx[hi]))
    return np.diff(np.array(cum))


def block_bins(E, U, V, refs, m, k):
    """Per-bin statistics of E (list over steps of float32 m x k) in the basis of the block's first step.

    Returns Q [nref, BLOCK, NB] (|coefficients|^2 of E_s per bin), X [nref, 4, len(BLOCK_LAGS), NB] (products of
    E_s and E_{s+lag}, s = first four steps of the block), C [nref, len(BLOCK_KS), NB] (|sum of the first K|^2)."""
    edges = bin_edges(k)
    Q = np.zeros((len(refs), BLOCK, NB))
    X = np.zeros((len(refs), 4, len(BLOCK_LAGS), NB))
    C = np.zeros((len(refs), len(BLOCK_KS), NB))
    for ri, r in enumerate(refs):
        Ur, Vr = U[r], V[r]
        Y = [E[s].reshape(m, k) @ Vr for s in range(r, r + BLOCK)]          # m x k each
        Cf = [Ur.T @ y for y in Y]                                            # k x k each

        def pair(i, j):
            colx = np.einsum("ij,ij->j", Y[i], Y[j], dtype=np.float64) - np.einsum("ij,ij->j", Cf[i], Cf[j], dtype=np.float64)
            return lbins((Cf[i] * Cf[j]).astype(np.float64), colx, edges)

        for i in range(BLOCK):
            Q[ri, i] = pair(i, i)
        for i in range(4):
            for li, lag in enumerate(BLOCK_LAGS):
                X[ri, i, li] = pair(i, i + lag)
        accY, accC = np.zeros_like(Y[0]), np.zeros_like(Cf[0])
        ki = 0
        for i in range(BLOCK):
            accY += Y[i]
            accC += Cf[i]
            if i + 1 == BLOCK_KS[ki]:
                colx = np.einsum("ij,ij->j", accY, accY, dtype=np.float64) - np.einsum("ij,ij->j", accC, accC, dtype=np.float64)
                C[ri, ki] = lbins((accC * accC).astype(np.float64), colx, edges)
                ki += 1
    return Q, X, C


# ----------------------------------------------------------------------------- replay of one part

def replay_part(a, b, M0, variants, startup="steady", head_frac=HEAD_FRAC, bins=True, log=print, kj=True):
    """a, b: [T, m, k] float32 (m >= k), M0: m x k float32. Returns a dict of arrays.
    State (momentum, Nesterov input) in float32 as in the run; sums in float64."""
    T, m, k = a.shape
    D = m * k
    ch = max(1, math.ceil(head_frac * k))
    out = {"T": T, "m": m, "k": k, "ch": ch}
    f32, f64 = np.float32, np.float64
    mu, mu2, a2c, omu = f32(MU), f32(MU * MU), f32(A2), f32(1 - MU)
    want = (True, True, bool(kj))
    kinds = [x for x in range(len(ORTH)) if want[x]]
    t0 = time.time()

    # ---- undisturbed run
    O = [np.empty((T, D), f32) if want[x] else None for x in range(len(ORTH))]
    EA = [np.empty((T, D), f32) if want[x] else None for x in range(len(ORTH))]
    EB = [np.empty((T, D), f32) if want[x] else None for x in range(len(ORTH))]
    U = np.empty((T, m, k), f32)
    Vs = np.empty((T, k, k), f32)
    S = np.empty((T, k))
    Ha, Hb = np.empty((T, D), f32), np.empty((T, D), f32)       # head parts of a, b in the undisturbed proxy basis
    fwd = np.zeros((T, FWD + 1, 2, 3))                           # [t, lag, head/bulk, (X, Q, S)] fixed basis of t
    gm = np.zeros((T, 4))                                        # <G, M_{t-1}>, |M_{t-1}|^2, |G|^2, |N|^2
    M = M0.copy()
    Gprev = None
    for t in range(T):
        at, bt = a[t], b[t]
        G = f32(0.5) * (at + bt)
        gm[t, :3] = dot64(G, M), dot64(M, M), dot64(G, G)
        # proxy basis of the undisturbed run, head / bulk of a and b
        Nhat = mu2 * M + a2c * Gprev if Gprev is not None else mu2 * M
        Uh, Vh = head_basis(Nhat, ch)
        ha, hb = head_part(at, Uh, Vh), head_part(bt, Uh, Vh)
        Ha[t], Hb[t] = ha.reshape(-1), hb.reshape(-1)
        hG = f32(0.5) * (ha + hb)
        bG = G - hG
        for lag in range(0, FWD + 1):
            if t + lag >= T:
                break
            if lag == 0:
                ha2, hb2, a2, b2 = ha, hb, at, bt
            else:
                a2, b2 = a[t + lag], b[t + lag]
                ha2, hb2 = head_part(a2, Uh, Vh), head_part(b2, Uh, Vh)
            hG2 = f32(0.5) * (ha2 + hb2)
            bG2 = f32(0.5) * (a2 + b2) - hG2
            fwd[t, lag, 0] = dot64(hG, hG2), dot64(hG2, hG2), dot64(ha2, hb2)
            fwd[t, lag, 1] = dot64(bG, bG2), dot64(bG2, bG2), dot64(a2 - ha2, b2 - hb2)
        # update and batch-noise references (shared exact momentum)
        N = mu2 * M + a2c * G
        gm[t, 3] = dot64(N, N)
        o, s, V = orth3(N, want)
        oa, _, _ = orth3(mu2 * M + a2c * at, want)
        ob, _, _ = orth3(mu2 * M + a2c * bt, want)
        for x in kinds:
            O[x][t] = o[x].reshape(-1)
            EA[x][t] = (oa[x] - o[x]).reshape(-1)
            EB[x][t] = (ob[x] - o[x]).reshape(-1)
        S[t], Vs[t] = s, V
        U[t] = N @ (V / np.where(s > 1e-9 * s[0], s, np.inf)).astype(f32)
        M = mu * M + omu * G
        Gprev = G
    out["M_end"] = M
    out["S"] = S
    out["gm"] = gm
    out["fwd"] = fwd
    out["O2"] = np.stack([np.einsum("td,td->t", O[x], O[x], dtype=f64) if want[x] else np.zeros(T)
                          for x in range(len(ORTH))])        # [3, T]
    # head / bulk Gram matrices [a_1..a_T, b_1..b_T]
    X = np.concatenate([Ha, Hb])
    del Ha, Hb
    out["gram_head"] = gram64(X)
    for t in range(T):                                    # bulk = own - head, in place
        X[t] = a[t].reshape(-1) - X[t]
        X[T + t] = b[t].reshape(-1) - X[T + t]
    out["gram_bulk"] = gram64(X)
    for t in range(T):
        X[t] = a[t].reshape(-1)
        X[T + t] = b[t].reshape(-1)
    out["gram_ab"] = gram64(X)
    del X
    refs = list(range(10, T - BLOCK + 1, 11)) if bins else []
    out["refs"] = np.array(refs)

    def finish(name, E, dG=None):
        for x in kinds:
            out[f"gramE/{name}/{ORTH[x]}"] = gram64(E[x])
        if dG is not None:
            out[f"gramDG/{name}"] = gram64(dG)
        if bins and refs:
            Q, Xb, C = block_bins(E[0], U, Vs, refs, m, k)
            out[f"binQ/{name}"], out[f"binX/{name}"], out[f"binC/{name}"] = Q, Xb, C

    finish("noiseA", EA)
    finish("noiseB", EB)
    out["gramE_AB/polar"] = gram64(EA[0], EB[0])
    del EA, EB
    log(f"    base done {time.time() - t0:.0f}s  (cond(N) median {np.median(S[:, 0] / S[:, -1]):.3g}, "
        f"max {np.max(S[:, 0] / S[:, -1]):.3g})")

    # ---- variants
    E = [np.empty((T, D), f32) if want[x] else None for x in range(len(ORTH))]
    dG = np.empty((T, D), f32)
    half = f32(0.5)
    for name, kind, d in variants:
        tv = time.time()
        vch = ch
        if kind == "lagfull":                 # sanity: everything in the head
            kind, vch = "lag", k
        M = M0.copy()
        Ghat_prev = None
        hist = {}
        sumdiff = np.zeros((m, k))
        for t in range(T):
            at, bt = a[t], b[t]
            G = half * (at + bt)
            if kind in ("lag", "headlag"):
                Nhat = mu2 * M + a2c * Ghat_prev if Ghat_prev is not None else mu2 * M
                Uh, Vh = head_basis(Nhat, vch)
                head = head_part(G, Uh, Vh)
                bulk = G - head
                now, late = (head, bulk) if kind == "lag" else (bulk, head)
                hist[t] = late
                if t - d >= 0:
                    late_in = hist[t - d]
                elif startup == "steady":
                    hm = head_part(M, Uh, Vh)
                    late_in = (M - hm) if kind == "lag" else hm
                else:
                    late_in = f32(0.0)
                Ghat = now + late_in
                hist.pop(t - d, None)
            elif kind == "alllag":
                if t - d >= 0:
                    Ghat = half * (a[t - d] + b[t - d])
                else:
                    Ghat = M.copy() if startup == "steady" else np.zeros((m, k), f32)
            elif kind == "own":
                Ghat = at if t - d < 0 else at - a[t - d] + half * (a[t - d] + b[t - d])
            elif kind == "ownhalf":
                Ghat = at
            else:
                raise ValueError(kind)
            o, _, _ = orth3(mu2 * M + a2c * Ghat, want)
            M = mu * M + omu * Ghat
            Ghat_prev = Ghat
            for x in kinds:
                E[x][t] = o[x].reshape(-1) - O[x][t]
            dG[t] = (Ghat - G).reshape(-1)
            if kind == "own":
                sumdiff += Ghat.astype(f64) - G
        if kind == "own":
            # sum of applied gradients = sum of G up to T-d-1 plus the own gradients of the last d steps
            tail = sum((a[t].astype(f64) - half * (a[t] + b[t])) for t in range(T - d, T))
            ref = math.sqrt(sum(dot64(half * (a[t] + b[t]), half * (a[t] + b[t])) for t in range(T - d, T)))
            out[f"check_ownsum/{name}"] = float(np.linalg.norm(sumdiff - tail)) / ref
        finish(name, E, dG)
        log(f"    {name:10s} {time.time() - tv:.0f}s")
    return out


# ----------------------------------------------------------------------------- trace access

def trace_index(first):
    from offline_replay_ptread import load_pt
    where, meta = {}, {}
    for path in sorted(glob.glob(os.path.join(TRACE, f"g_s{first:06d}_i*_r*.pt"))):
        inst, rk = (int(x) for x in re.search(r"_i(\d+)_r(\d+)", os.path.basename(path)).groups())
        f = load_pt(path)
        for i, nme in enumerate(f["names"]):
            where.setdefault(nme, {})[inst] = rk
            if inst == 0:
                meta[nme] = f["qkv_split_shapes"][i] if f["is_qkv"][i] else None
    return where, meta


def piece(x, qkv, part):
    if not qkv:
        return x
    rows, cols = x.shape
    dim = sum(qkv)
    labels = ("q", "gate", "k", "v") if len(qkv) == 4 else ("q", "k", "v")
    i = labels.index(part)
    off = sum(qkv[:i])
    return x.reshape(rows // dim, dim, cols)[:, off:off + qkv[i], :].reshape(-1, cols)


def oriented(x):
    return np.ascontiguousarray(x.T) if x.shape[0] < x.shape[1] else np.ascontiguousarray(x)


def load_clip(names, steps):
    """Clip factor sqrt(gc/gg) of the run per (step, name); 1.0 where the statistics have no entry."""
    clip = {}
    for path in glob.glob(os.path.join(STATS, "stats_r*_s*.npz")):
        s0 = int(re.search(r"_s(\d+)\.npz", path).group(1))
        if s0 > steps[-1] or s0 + 60 < steps[0]:
            continue
        z = np.load(path)
        fields = [str(f) for f in z["fields"]]
        gc, gg = z["data"][:, :, fields.index("gc")], z["data"][:, :, fields.index("gg")]
        zn = [str(n) for n in z["names"]]
        for i, st in enumerate(z["steps"]):
            for n in names:
                if n in zn and int(st) in steps:
                    j = zn.index(n)
                    clip[(int(st), n)] = float(np.sqrt(gc[i, j] / gg[i, j])) if gg[i, j] > 0 else 1.0
    return clip


def load_part(first, name, part, where, meta, log=print):
    from offline_replay_ptread import load_pt
    steps = []
    st = first
    while os.path.exists(os.path.join(TRACE, f"g_s{st:06d}_i0_r{where[name][0]:03d}.pt")):
        steps.append(st)
        st += 1
    clip = load_clip([name], steps)
    cs = np.array([clip.get((s, name), 1.0) for s in steps])
    A, B = [], []
    for s in steps:
        for inst, dst in ((0, A), (1, B)):
            f = load_pt(os.path.join(TRACE, f"g_s{s:06d}_i{inst}_r{where[name][inst]:03d}.pt"))
            dst.append(oriented(piece(f["own"][name].numpy(), meta[name], part)) * np.float32(cs[len(dst)]))
    a, b = np.stack(A), np.stack(B)
    del A, B
    fm = load_pt(os.path.join(TRACE, f"m_s{first:06d}_r{where[name][0]:03d}.pt"))
    M0 = oriented(piece(fm["momentum"][name].numpy(), meta[name], part))
    red = oriented(piece(fm["reduced"][name].numpy(), meta[name], part)) if "reduced" in fm else None
    end = steps[-1] + 1
    pe = os.path.join(TRACE, f"m_s{end:06d}_r{where[name][0]:03d}.pt")
    Mend = None
    if os.path.exists(pe):
        Mend = oriented(piece(load_pt(pe)["momentum"][name].numpy(), meta[name], part))
    return steps, cs, a, b, M0, Mend, red


def find_name(where, layer, matrix):
    for n in where:
        if ".mtp." in n:
            continue
        if re.search(rf"decoder\.layers\.{layer}\.{re.escape(matrix)}\.weight$", n):
            return n
    raise KeyError((layer, matrix))


# ----------------------------------------------------------------------------- self-test

def selftest():
    rs = np.random.default_rng(0)
    ok = True
    m, k, T = 96, 40, 30
    # polar and NS5 from the eigendecomposition against SVD and the explicit iteration
    N = rs.standard_normal((m, k)) * (1.0 / np.arange(1, k + 1))
    (op, onr, onk), s, V = orth3(N.astype(np.float32))
    U_, s_, Vt_ = np.linalg.svd(N, full_matrices=False)
    e1 = float(np.abs(op - U_ @ Vt_).max())
    errs = []
    for coeffs, o in ((QUINTIC_RUN, onr), (QUINTIC_KJ, onk)):
        X = N / np.linalg.norm(N)
        for a_, b_, c_ in coeffs:
            A = X.T @ X
            X = a_ * X + X @ (b_ * A + c_ * (A @ A))
        errs.append(float(np.abs(o - X).max()))
    ok &= e1 < 1e-4 and max(errs) < 1e-4
    print(f"polar vs SVD {e1:.1e}; NS5 as a singular-value map vs the matrix iteration {errs[0]:.1e} / {errs[1]:.1e}")
    # head part against the explicit coefficient mask in a full SVD basis
    Uf, _, Vtf = np.linalg.svd(N, full_matrices=True)
    Xm = rs.standard_normal((m, k))
    ch = 5
    Cf = Uf.T @ Xm @ Vtf.T
    Cm = Cf.copy()
    Cm[ch:, ch:] = 0
    Uh, Vh = head_basis(N.astype(np.float32), ch)
    e2 = float(np.abs(head_part(Xm.astype(np.float32), Uh, Vh) - Uf @ Cm @ Vtf).max())
    ok &= e2 < 1e-4
    print(f"head part vs explicit L-shaped mask {e2:.1e}")
    # L-shaped bin sums against a mask
    edges = bin_edges(k)
    Q = Cf[:k] ** 2
    colx = (Cf[k:] ** 2).sum(0)
    mine = lbins(Q, colx, edges)
    idx = np.minimum.outer(np.arange(m), np.arange(k))
    ref = np.array([float((Cf ** 2)[(idx >= lo) & (idx < hi)].sum()) for lo, hi in edges])
    e3 = float(np.abs(mine - ref).max())
    ok &= e3 < 1e-9
    print(f"bin sums vs mask {e3:.1e}; edges {edges}")
    # replay: a slowly rotating signal plus noise
    g = rs.standard_normal((m, k)) * (1.0 / np.arange(1, k + 1))
    a = np.stack([((-1) ** t) * g + 0.3 * rs.standard_normal((m, k)) for t in range(T)]).astype(np.float32)
    b = np.stack([((-1) ** t) * g + 0.3 * rs.standard_normal((m, k)) for t in range(T)]).astype(np.float32)
    M0 = (0.05 * rs.standard_normal((m, k))).astype(np.float32)
    var = [("lag:0", "lag", 0), ("lagfull:2", "lagfull", 2), ("lag:1", "lag", 1), ("alllag:2", "alllag", 2),
           ("own:1", "own", 1), ("own:4", "own", 4), ("ownhalf", "ownhalf", 0)]
    o = replay_part(a, b, M0, var, log=lambda s: None)
    k_ = o["k"]
    z0 = math.sqrt(float(np.trace(o["gramE/lag:0/polar"])) / (T * k_))
    zf = math.sqrt(float(np.trace(o["gramE/lagfull:2/polar"])) / (T * k_))
    e1_ = math.sqrt(float(np.trace(o["gramE/lag:1/polar"])) / (T * k_))
    ok &= z0 < 1e-4 and zf < 1e-4 and e1_ > 1e-3
    print(f"base through the lag code (d = 0): e_O {z0:.1e}; everything in the head, lag 2: {zf:.1e}; lag:1 {e1_:.3f}")
    print(f"own:d sum identity: {o['check_ownsum/own:1']:.1e}, {o['check_ownsum/own:4']:.1e}")
    ok &= o["check_ownsum/own:1"] < 1e-5 and o["check_ownsum/own:4"] < 1e-5
    # alllag with the steady start: O^v_t = O_{t-2} exactly -> E_t = O_{t-2} - O_t; check through the Gram identity
    # |E_t|^2 = |O_{t-2}|^2 + |O_t|^2 - 2 <O_{t-2}, O_t> with the directly recomputed updates
    M = M0.copy()
    Os = []
    for t in range(T):
        G = np.float32(0.5) * (a[t] + b[t])
        Os.append(orth3(np.float32(MU * MU) * M + np.float32(A2) * G)[0][0])
        M = np.float32(MU) * M + np.float32(1 - MU) * G
    d2 = np.array([float(((Os[t - 2] - Os[t]) ** 2).sum()) for t in range(2, T)])
    e4 = float(np.abs(np.diag(o["gramE/alllag:2/polar"])[2:] - d2).max() / d2.max())
    ok &= e4 < 1e-4
    print(f"alllag:2 with the steady start is O_(t-2) - O_t: {e4:.1e}")
    # block statistics: the per-bin sums add up to the Gram entries
    r0 = int(o["refs"][0])
    e5 = abs(o["binQ/lag:1"][0, 0].sum() - o["gramE/lag:1/polar"][r0, r0]) / o["gramE/lag:1/polar"][r0, r0]
    e6 = abs(o["binX/lag:1"][0, 0, 0].sum() - o["gramE/lag:1/polar"][r0, r0 + 1]) / abs(o["gramE/lag:1/polar"][r0, r0 + 1])
    Gs = o["gramE/lag:1/polar"][r0:r0 + 4, r0:r0 + 4].sum()
    e7 = abs(o["binC/lag:1"][0, 1].sum() - Gs) / Gs
    ok &= max(e5, e6, e7) < 1e-3
    print(f"bin sums add up to the Gram entries: {e5:.1e} {e6:.1e} {e7:.1e}")
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--window", type=int, default=450)
    ap.add_argument("--sel", default="0")
    ap.add_argument("--out", default=".")
    ap.add_argument("--startup", default="steady", choices=["steady", "switchon"])
    ap.add_argument("--variants", default=None, help="comma list of variant names (default: all)")
    ap.add_argument("--checks", action="store_true", help="add the sanity variants lag:0 and lagfull:2")
    ap.add_argument("--head-frac", type=float, default=HEAD_FRAC)
    ap.add_argument("--tag", default="")
    ap.add_argument("--kj", action="store_true", help="also the classic quintic 3.4445, -4.7750, 2.0315")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.list:
        for i, s in enumerate(SELECTION):
            print(i, s, kind_of(s[1], s[2]))
        return
    os.makedirs(a.out, exist_ok=True)
    variants = [v for v in VARIANTS if a.variants is None or v[0] in a.variants.split(",")]
    if a.checks:
        variants = [("lag:0", "lag", 0), ("lagfull:2", "lagfull", 2)] + variants
    where, meta = trace_index(a.window)
    for i in (int(x) for x in a.sel.split(",")):
        layer, matrix, part = SELECTION[i]
        name = find_name(where, layer, matrix)
        t0 = time.time()
        steps, cs, av, bv, M0, Mend, red = load_part(a.window, name, part, where, meta)
        kind = kind_of(matrix, part)
        print(f"[{i}] window {steps[0]}-{steps[-1]} L{layer} {kind} {av.shape[1]}x{av.shape[2]} loaded in "
              f"{time.time() - t0:.0f}s; clip min {cs.min():.4f} max {cs.max():.4f}", flush=True)
        o = replay_part(av, bv, M0, variants, startup=a.startup, head_frac=a.head_frac, kj=a.kj,
                        log=lambda s: print(s, flush=True))
        o["check_momentum"] = (float(np.linalg.norm(o["M_end"] - Mend) / np.linalg.norm(Mend)) if Mend is not None
                               else float("nan"))
        if red is not None:
            G0 = 0.5 * (av[0] + bv[0])
            o["check_reduced"] = float(np.linalg.norm(G0 - red) / np.linalg.norm(red))
        del o["M_end"]
        o.update(layer=layer, matrix=matrix, part=part, kind=kind, name=name, steps=np.array(steps), clip=cs,
                 startup=a.startup, kj=a.kj, variants=np.array([v[0] for v in variants]), head_frac=a.head_frac)
        print(f"    momentum replay vs saved at {steps[-1] + 1}: {o['check_momentum']:.2e}; "
              f"(a+b)/2 vs saved reduced gradient at {steps[0]}: {o.get('check_reduced', float('nan')):.2e}; "
              f"total {time.time() - t0:.0f}s", flush=True)
        np.savez(os.path.join(a.out, f"part_w{a.window}_{i:02d}{a.tag}.npz"), **o)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
