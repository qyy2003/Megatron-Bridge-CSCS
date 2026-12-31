#!/usr/bin/env python3
"""Brief N, N4c: GPU overhead of the SB codec per optimizer step, on the exact Muon matrix shapes each rank of one
datacenter codes in the project's 0.8B, 9B and 35B-A3B runs (data/n4c_shapes.json, written by n4c_shapes.py).

SB (f2_sb.patch, merged into patches/optional/xdc-codec): C = U^T X V_full in the shared basis of the part (wide m x n,
m <= n), one scale per rank bin s_b = mean |C_b| (8 per part), message s_b sign(C), X_hat = U (msg) V_full^T. Here the
message is sent as 1 bit per coefficient (bit-packed, no entropy coding) + 8 fp32 scales per part. The basis
(Basis.build: fp64 Gram eigh, fp64 QR, fp64 geqrf, stored fp32) is rebuilt every K = BASIS_EVERY state updates.

Phases timed per rank and step (torch.cuda.synchronize around each phase, median and min-max over repeats):
  encode = projection C = (U^T X) Q (sign fix d on the first m columns) + the 8 bin scales (float64 sums) + sign bit-packing
  decode = unpack + scales + reconstruction U (msg Q^T)
  basis  = mix N = mu^2 M + (1 - mu^2) g and Basis.build (same algorithm and precision) + compact-WY factors (fp64)
What differs from the reference (encode_sb / Basis.fwd / Basis.inv, per part, torch.ormqr): the transform uses the compact
WY form Q = I - Y T Y^T of the same Householder reflectors as batched GEMMs (T formed once per basis rebuild in fp64,
stored fp32: m^2 extra floats per part); the bin scales are L-shaped fp64 sums + index_add instead of 8 masked sums over an
m x n int64 bin map built every step; signs are 1 bit (C >= 0 -> 1) instead of int32 symbols, so C = 0 exactly decodes to
+s_b instead of 0; everything batched over equal shapes (chunks of <= CHUNK values), no Python loop over parts or
coefficients. Not timed: error-feedback add / residual (elementwise), the isfinite guard, statistics, entropy counting.
Inputs are random fp32 matrices with a decaying spectrum (X = G1 diag(1/k) G2 / sqrt(m)); the basis is built from
N = mu^2 X_hat + (1 - mu^2) X.

Run in the training container on one node (4 GPUs) through tests/run_dion_tests.sbatch (NPROC=4 -> torchrun):
  SNAP=<code snapshot> TEST=analysis/2026-12-30-nsdi-wan-systems/scripts/n4c_sb_bench.py NPROC=4 N4C_MODE=<modes> \\
    [N4C_MODELS=0.8B,9B] sbatch --job-name=... --time=... --no-requeue --exclude=nid006554 tests/run_dion_tests.sbatch
N4C_MODE ('+'-joined): check (local rank 0: fast vs reference SB arithmetic, small + production shapes -> data/n4c_check.txt,
prints 'N4C CHECK PASSED'), tiny (all phases on shrunken shapes of every model -> data/n4c_sb_overhead_tiny.md), bench
(real shapes of N4C_MODELS -> data/n4c/main_*.json, then the merge of every model done so far -> data/n4c_sb_overhead.md
and .json). 'python3 n4c_sb_bench.py merge [tag]' redoes the merge without torch (login node).
Env: N4C_BUDGET_S (per process, default 1320 s), N4C_REPS (5), N4C_BASIS_REPS (3), N4C_REF_REPS (2), N4C_CHUNK (2^28
values per batched call), N4C_BCHUNK (2^26 values per fp64 basis call).
"""
import glob
import json
import math
import os
import statistics
import sys
import time
from collections import Counter
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "data"))
SHAPES = os.path.join(DATA, "n4c_shapes.json")
MODELS = ("0.8B", "9B", "35B-A3B")
KS = (1, 10, 50)
MU = 0.95
torch = None  # imported lazily (the merge runs without torch)

# ---------------------------------------------------------------------------------------------------------------------
# Reference: verbatim from patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch (scheme SB of f2_sb.patch)
# ---------------------------------------------------------------------------------------------------------------------
FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
NB = 8


def cuts_of(k):
    cut = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in FRACS]
    for i in range(1, len(cut)):
        cut[i] = max(cut[i], cut[i - 1])
    return cut


def rank_bins(k, device):
    cut = cuts_of(k)
    rb = torch.empty(k, dtype=torch.long, device=device)
    for b in range(NB):
        rb[cut[b]: cut[b + 1]] = b
    return rb


def coef_bins(m, n, rb):
    i = torch.arange(m, device=rb.device)[:, None]
    j = torch.arange(n, device=rb.device)[None, :]
    return rb[torch.minimum(i, j)]


def bin_counts(m, n):
    cut = cuts_of(m)
    out = []
    for b in range(NB):
        out.append(sum((n - i) + (m - 1 - i) for i in range(cut[b], cut[b + 1])))
    return out


class Basis:
    def __init__(self, U, hh, tau, d):
        self.U, self.hh, self.tau, self.d = U, hh, tau, d

    @staticmethod
    def build(Nb):
        Nd = Nb.double()
        lam, U = torch.linalg.eigh(Nd @ Nd.T)
        lam, U = lam.flip(0), U.flip(1)
        s = lam.clamp_min(0).sqrt()
        V = (Nd.T @ U) / s.clamp_min((s[0] * 1e-12).clamp_min(1e-300))
        Q, R = torch.linalg.qr(V)
        dR = torch.diagonal(R)
        V = Q * torch.sign(dR).masked_fill(dR == 0, 1.0)
        hh, tau = torch.geqrf(V)
        dh = torch.diagonal(hh)
        d = torch.sign(dh).masked_fill(dh == 0, 1.0)
        return Basis(U.float(), hh.float(), tau.float(), d.float())

    def fwd(self, X):
        m = self.U.shape[0]
        C = torch.ormqr(self.hh, self.tau, self.U.T @ X, left=False, transpose=False)
        C[:, :m] *= self.d
        return C

    def inv(self, C):
        m = self.U.shape[0]
        C2 = C.clone()
        C2[:, :m] *= self.d
        return self.U @ torch.ormqr(self.hh, self.tau, C2, left=False, transpose=True)


def encode_sb(X, basis, bmap, nvals):
    C = basis.fwd(X)
    Ca = C.double().abs()
    scale = torch.stack([(torch.where(bmap == b, Ca, 0.0).sum() / max(nb, 1)).float() for b, nb in enumerate(nvals)])
    q = torch.sign(C)
    return basis.inv(q * scale[bmap]), q, scale


# ---------------------------------------------------------------------------------------------------------------------
# Fast batched implementation (B parts of equal wide shape m x n)
# ---------------------------------------------------------------------------------------------------------------------
_CONST = {}


def consts(m, n, dev):
    """Static per-shape tables (built once per shape): rank bin of every index, bin of every coefficient of the leading
    m x m block, coefficients per bin (float64, >= 1 as max(nb, 1))."""
    key = (m, n, str(dev))
    if key not in _CONST:
        rb = rank_bins(m, dev)
        nvals = bin_counts(m, n)
        _CONST[key] = SimpleNamespace(rb=rb, bsq=coef_bins(m, m, rb), nvals=nvals,
                                      nv=torch.tensor([max(c, 1) for c in nvals], dtype=torch.float64, device=dev))
    return _CONST[key]


def wy_from_householder(hh, tau):
    """Compact WY form of geqrf's reflectors (fp32 hh, tau as the codec stores them): Y (B, n, m) unit lower trapezoidal and
    T (B, m, m) upper triangular with H_1 ... H_m = I - Y T Y^T, T^-1 = striu(Y^T Y) + diag(1 / tau) (Puglisi 1992;
    Joffrain et al. 2006), solved in float64, returned fp32. A reflector with tau = 0 (identity) gets a zero column of Y and
    1 on the diagonal of T^-1, so it drops out exactly."""
    m = hh.shape[-1]
    z = tau == 0
    Y = torch.tril(hh, -1)
    Y.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    Y = Y * (~z).unsqueeze(-2)
    Y64 = Y.double()
    Tinv = torch.triu(Y64.transpose(-1, -2) @ Y64, 1)
    Tinv.diagonal(dim1=-2, dim2=-1).copy_(torch.where(z, 1.0, 1.0 / tau.double()))
    eye = torch.eye(m, dtype=torch.float64, device=hh.device).expand_as(Tinv)
    T = torch.linalg.solve_triangular(Tinv, eye, upper=True)
    return Y, T.float()


def build_batched(Nb):
    """Basis.build for (B, m, n): the same float64 operations, batched over the parts; outputs as the codec stores them
    (fp32 U, tau, d) plus the compact WY factors (Y, T) of the fp32 reflectors."""
    Nd = Nb.double()
    lam, U = torch.linalg.eigh(Nd @ Nd.transpose(-1, -2))
    lam, U = lam.flip(-1), U.flip(-1)
    s = lam.clamp_min(0).sqrt()
    floor = (s[..., :1] * 1e-12).clamp_min(1e-300)
    V = (Nd.transpose(-1, -2) @ U) / torch.maximum(s, floor).unsqueeze(-2)
    Q, R = torch.linalg.qr(V)
    dR = torch.diagonal(R, dim1=-2, dim2=-1)
    V = Q * torch.sign(dR).masked_fill(dR == 0, 1.0).unsqueeze(-2)
    hh, tau = torch.geqrf(V)
    dh = torch.diagonal(hh, dim1=-2, dim2=-1)
    d = torch.sign(dh).masked_fill(dh == 0, 1.0)
    hh32, tau32 = hh.float(), tau.float()
    Y, T = wy_from_householder(hh32, tau32)
    return U.float(), Y, T, tau32, d.float(), hh32


def fast_forward(X, U, Y, T, d):
    """C = (U^T X) Q with Q = I - Y T Y^T, then the sign fix d of V's columns on the first m columns (= Basis.fwd)."""
    m = X.shape[-2]
    P = torch.matmul(U.transpose(-1, -2), X)
    W = torch.matmul(torch.matmul(P, Y), T)
    C = P.baddbmm_(W, Y.transpose(-1, -2), alpha=-1.0)
    C[..., :m].mul_(d.unsqueeze(-2))
    return C


def bin_scales(C, sc):
    """s_b = (float64 sum of |C| over bin b) / max(n_b, 1), cast to fp32 (encode_sb's arithmetic, other summation order).
    Coefficient (i, j) is in bin rb[min(i, j)]: per index k the L-shaped sum of row k from column k on and column k below
    the diagonal of the leading m x m block, plus row k of the block right of it; then index_add over the bins."""
    m = C.shape[-2]
    Ca = C.abs()
    S = Ca[..., :m]
    L = torch.triu(S).sum(-1, dtype=torch.float64) + torch.tril(S, -1).sum(-2, dtype=torch.float64)
    if C.shape[-1] > m:
        L = L + Ca[..., m:].sum(-1, dtype=torch.float64)
    bs = torch.zeros(C.shape[0], NB, dtype=torch.float64, device=C.device).index_add_(1, sc.rb, L)
    return (bs / sc.nv).float()


def pack_signs(C):
    """1 bit per coefficient (1: C >= 0, 0: C < 0), 8 per byte, first coefficient in the most significant bit; zero-padded
    to a multiple of 8 per part. Returns (B, ceil(m n / 8)) uint8."""
    b = (C >= 0).reshape(C.shape[0], -1).to(torch.uint8)
    if b.shape[1] % 8:
        b = torch.nn.functional.pad(b, (0, 8 - b.shape[1] % 8))
    b = b.view(b.shape[0], -1, 8)
    out = b[..., 0] << 7
    for k in range(1, 8):
        out |= b[..., k] << (7 - k)
    return out


def unpack_signs(packed, m, n):
    sh = torch.arange(7, -1, -1, dtype=torch.uint8, device=packed.device)
    bits = (packed.unsqueeze(-1) >> sh) & 1
    s = bits.reshape(packed.shape[0], -1)[:, : m * n].to(torch.float32)
    return s.mul_(2.0).sub_(1.0).reshape(packed.shape[0], m, n)


def message(packed, scale, d, sc, m, n):
    """Decoded coefficients s_b sign(C) (sign fix d folded in: exact, d = +-1)."""
    C2 = unpack_signs(packed, m, n)
    if n > m:
        C2[..., m:].mul_(scale[:, sc.rb].unsqueeze(-1))
    C2[..., :m].mul_(scale[:, sc.bsq] * d.unsqueeze(-2))
    return C2


def fast_decode(packed, scale, U, Y, T, d, sc, m, n, out=None):
    """X_hat = U (msg Q^T), Q^T = I - Y T^T Y^T (= Basis.inv of the message)."""
    C2 = message(packed, scale, d, sc, m, n)
    W = torch.matmul(torch.matmul(C2, Y), T.transpose(-1, -2))
    C2.baddbmm_(W, Y.transpose(-1, -2), alpha=-1.0)
    return torch.matmul(U, C2, out=out) if out is not None else torch.matmul(U, C2)


def decaying(B, m, n, gen, dev):
    w = 1.0 / torch.arange(1, m + 1, device=dev, dtype=torch.float32)
    A = torch.randn(B, m, m, generator=gen, device=dev) * w
    return torch.matmul(A, torch.randn(B, m, n, generator=gen, device=dev)).mul_(1.0 / math.sqrt(m))


# ---------------------------------------------------------------------------------------------------------------------
# Correctness check (fast vs reference on small and a few production shapes)
# ---------------------------------------------------------------------------------------------------------------------
def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


def check(dev):
    gen = torch.Generator(device=dev).manual_seed(1234)
    lines, ok = [], True
    for N in (8, 15, 64, 1001):  # pack / unpack round trip incl. padding
        Cs = torch.where(torch.rand(3, 1, N, generator=gen, device=dev) < 0.5, 1.0, -1.0)
        good = torch.equal(unpack_signs(pack_signs(Cs), 1, N), Cs)
        ok &= good
        lines.append(f"pack/unpack round trip, {N} bits x 3: {'bitwise OK' if good else 'FAIL'}")
    lines.append("| m x n | B | basis batched = reference (|U|, Y, tau, d bitwise; signs consistent) | fwd rel err | quantiser "
                 "on ref C: scales / signs / message bitwise | sign flips (fast C) | scale rel err | inv rel err | X_hat rel "
                 "err (ref basis / batched basis) | zeros in C | pass |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    shapes = [(1, 64, 3), (3, 5, 2), (8, 8, 3), (16, 40, 3), (64, 256, 2), (100, 300, 2), (512, 2048, 2), (1024, 3584, 1),
              (2048, 12352, 1), (4096, 12288, 1)]
    for m, n, B in shapes:
        sc = consts(m, n, dev)
        X = decaying(B, m, n, gen, dev)
        Nb = decaying(B, m, n, gen, dev)
        refs = [Basis.build(Nb[i]) for i in range(B)]
        Ub, Yb, Tb, taub, db, hhb = build_batched(Nb)
        Ur = torch.stack([r.U for r in refs])
        hhr = torch.stack([r.hh for r in refs])
        taur = torch.stack([r.tau for r in refs])
        dr = torch.stack([r.d for r in refs])
        Yr, Tr = wy_from_householder(hhr, taur)
        bit = (torch.equal(Ub.abs(), Ur.abs()) and torch.equal(torch.tril(hhb, -1), torch.tril(hhr, -1))
               and torch.equal(taub, taur) and torch.equal(db.abs(), dr.abs()))
        colsign = torch.sign((Ub * Ur).sum(-2))  # column-sign flips of U (eigh) must equal d's (V follows U)
        bdiff = max(float((Ub.abs() - Ur.abs()).abs().max()), float((torch.tril(hhb, -1) - torch.tril(hhr, -1)).abs().max()),
                    float((taub - taur).abs().max()))
        bgood = bdiff <= 1e-5 and torch.equal(colsign, db * dr)
        # reference per part
        bmap = coef_bins(m, n, sc.rb)
        Cref = torch.stack([refs[i].fwd(X[i]) for i in range(B)])
        enc = [encode_sb(X[i], refs[i], bmap, sc.nvals) for i in range(B)]
        Xh_ref = torch.stack([e[0] for e in enc])
        s_ref = torch.stack([e[2] for e in enc])
        msg_ref = torch.stack([e[1] * e[2][bmap] for e in enc])
        nz = Cref != 0
        # quantiser alone on the reference coefficients (must be bitwise)
        s_q = bin_scales(Cref, sc)
        p_q = pack_signs(Cref)
        msg_q = message(p_q, s_q, torch.ones_like(dr), sc, m, n)
        sgood = torch.equal(unpack_signs(p_q, m, n)[nz], torch.sign(Cref)[nz])
        sbit = torch.equal(s_q, s_ref)
        mgood = torch.equal(msg_q[nz], msg_ref[nz]) if sbit else True
        ulp = int((s_q.view(torch.int32) - s_ref.view(torch.int32)).abs().max())
        qbit = sgood and sbit and mgood
        qok = sgood and mgood and (sbit or ulp <= 1)
        # fast transform with the reference basis
        Cf = fast_forward(X, Ur, Yr, Tr, dr)
        e_fwd = rel(Cf, Cref)
        s_f = bin_scales(Cf, sc)
        p_f = pack_signs(Cf)
        flips = int(((Cf >= 0) != (Cref >= 0)).sum())
        frac = flips / Cref.numel()
        e_s = float(((s_f.double() - s_ref.double()).abs() / s_ref.double().clamp_min(1e-300))[s_ref > 0].max())
        Xh_f = fast_decode(p_f, s_f, Ur, Yr, Tr, dr, sc, m, n)
        msg_f = message(p_f, s_f, torch.ones_like(dr), sc, m, n)
        Xh_rf = torch.stack([refs[i].inv(msg_f[i]) for i in range(B)])
        e_inv = rel(Xh_f, Xh_rf)
        e_x = rel(Xh_f, Xh_ref)
        # fast encode -> decode with the batched basis
        Cb = fast_forward(X, Ub, Yb, Tb, db)
        Xh_b = fast_decode(pack_signs(Cb), bin_scales(Cb, sc), Ub, Yb, Tb, db, sc, m, n)
        e_xb = rel(Xh_b, Xh_ref)
        zeros = int((~nz).sum())
        good = (bgood and qok and e_fwd <= 2e-5 and frac <= 1e-4 and e_s <= 1e-5 and e_inv <= 2e-5
                and zeros == 0)
        ok &= good
        lines.append(f"| {m} x {n} | {B} | {'bitwise' if bit else f'max diff {bdiff:.1e}'}"
                     f"{'' if bgood else ' FAIL'} | {e_fwd:.1e} | "
                     f"{'bitwise' if qbit else f'signs {sgood}, message {mgood}, scales max {ulp} ulp'} | "
                     f"{flips} / {Cref.numel()} | {e_s:.1e} | {e_inv:.1e} | {e_x:.1e} / {e_xb:.1e} | {zeros} | "
                     f"{'OK' if good else 'FAIL'} |")
        del X, Nb, refs, Cref, enc, Xh_ref, msg_ref, Cf, Xh_f, Xh_rf, Cb, Xh_b, bmap
        torch.cuda.empty_cache()
    lines.append("Tolerances: basis |U|, Y, tau within 1e-5 and U's column signs = d's; quantiser bitwise (or scales within "
                 "1 ulp: float64 summation order); forward / inverse transform relative error <= 2e-5 (fp32: compact-WY "
                 "GEMMs and cuSOLVER ormqr sum the same products in a different order); sign flips <= 1e-4 of the "
                 "coefficients (only rounding-level coefficients can flip; the X_hat difference is these flips); "
                 "bin scales within 1e-5; no exact zeros in C (1 bit cannot send sign 0).")
    lines.append("N4C CHECK PASSED" if ok else "N4C CHECK FAILED")
    txt = "\n".join(lines)
    with open(os.path.join(DATA, "n4c_check.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt, flush=True)
    return ok


# ---------------------------------------------------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------------------------------------------------
class Group:
    """One batched chunk of equal-shape parts of a rank, resident on the GPU (input, output, basis, message)."""

    def __init__(self, m, n, B, dev, gen, bchunk):
        self.m, self.n, self.B, self.bchunk = m, n, B, bchunk
        self.sc = consts(m, n, dev)
        self.X = decaying(B, m, n, gen, dev)
        self.Xh = torch.zeros_like(self.X)
        self.U = torch.zeros(B, m, m, device=dev)
        self.Y = torch.zeros(B, n, m, device=dev)
        self.T = torch.zeros(B, m, m, device=dev)
        self.tau = torch.zeros(B, m, device=dev)
        self.d = torch.ones(B, m, device=dev)
        self.packed = self.scale = None

    def basis(self):
        per = max(1, self.bchunk // (self.m * self.n))
        mu2 = MU * MU
        for i in range(0, self.B, per):
            j = min(self.B, i + per)
            Nb = mu2 * self.Xh[i:j] + (1 - mu2) * self.X[i:j]
            U, Y, T, tau, d, _ = build_batched(Nb)
            self.U[i:j].copy_(U)
            self.Y[i:j].copy_(Y)
            self.T[i:j].copy_(T)
            self.tau[i:j].copy_(tau)
            self.d[i:j].copy_(d)

    def encode(self):
        C = fast_forward(self.X, self.U, self.Y, self.T, self.d)
        self.scale = bin_scales(C, self.sc)
        self.packed = pack_signs(C)

    def decode(self):
        fast_decode(self.packed, self.scale, self.U, self.Y, self.T, self.d, self.sc, self.m, self.n, out=self.Xh)

    def ref(self, count=None):  # the codec's per-part encode_sb (bin map rebuilt per call as self.bmap())
        for i in range(self.B if count is None else min(count, self.B)):
            encode_sb(self.X[i], Basis(self.U[i], self.Y[i], self.tau[i], self.d[i]),
                      coef_bins(self.m, self.n, self.sc.rb), self.sc.nvals)


def timed(fns):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for f in fns:
        f()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def comp_cost(comp):
    return sum(c * (m ** 3 + 2 * n * m * m) for (m, n), c in comp)


def run_set(comp, dev, cfg, t_end, seed):
    gen = torch.Generator(device=dev).manual_seed(seed)
    torch.cuda.reset_peak_memory_stats(dev)
    t_set = time.perf_counter()
    groups = []
    for (m, n), cnt in comp:
        per = max(1, cfg["chunk"] // (m * n))
        for i in range(0, cnt, per):
            groups.append(Group(m, n, min(per, cnt - i), dev, gen, cfg["bchunk"]))
    res = dict(enc=[], dec=[], basis=[], ref=[], notes=[], chunks=len(groups))
    seen = set()
    for g in groups:  # warm-up of the basis kernels: two parts of every shape
        if (g.m, g.n) not in seen:
            seen.add((g.m, g.n))
            build_batched(g.X[: min(2, g.B)])
    torch.cuda.synchronize()
    reserve = 0.2 * (t_end - time.perf_counter())
    for r in range(cfg["basis_reps"]):
        res["basis"].append(timed([g.basis for g in groups]))
        if time.perf_counter() + res["basis"][-1] > t_end - reserve:
            break
    enc, dec = [g.encode for g in groups], [g.decode for g in groups]
    for _ in range(2):
        timed(enc)
        timed(dec)
    for r in range(cfg["reps"]):
        res["enc"].append(timed(enc))
        res["dec"].append(timed(dec))
        if r >= 2 and time.perf_counter() > t_end:
            break
    if cfg["ref_reps"] > 0:
        seen, nmat = set(), sum(g.B for g in groups)
        w0 = time.perf_counter()
        for g in groups:  # warm-up: one part per shape
            if (g.m, g.n) not in seen:
                seen.add((g.m, g.n))
                g.ref(1)
        torch.cuda.synchronize()
        est = (time.perf_counter() - w0) / max(len(seen), 1) * nmat
        for r in range(cfg["ref_reps"]):
            if time.perf_counter() + (res["ref"][-1] if res["ref"] else est) > t_end:
                res["notes"].append(f"reference loop: {r} of {cfg['ref_reps']} passes (time budget)")
                break
            res["ref"].append(timed([g.ref for g in groups]))
    if len(res["basis"]) < cfg["basis_reps"]:
        res["notes"].append(f"basis: {len(res['basis'])} of {cfg['basis_reps']} passes (time budget)")
    res["peak_gib"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    res["sec"] = time.perf_counter() - t_set
    del groups
    torch.cuda.empty_cache()
    return res


def bench(models, tag, tiny):
    lr = int(os.environ.get("LOCAL_RANK", 0))
    ws = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", 1)))
    dev = torch.device("cuda", lr)
    cfg = dict(reps=int(os.environ.get("N4C_REPS", 5)), basis_reps=int(os.environ.get("N4C_BASIS_REPS", 3)),
               ref_reps=int(os.environ.get("N4C_REF_REPS", 2)), chunk=int(os.environ.get("N4C_CHUNK", 2 ** 28)),
               bchunk=int(os.environ.get("N4C_BCHUNK", 2 ** 26)), budget=float(os.environ.get("N4C_BUDGET_S", 1320)))
    if tiny:
        cfg.update(reps=3, basis_reps=2, ref_reps=1, budget=min(cfg["budget"], 300.0))
    t0 = time.perf_counter()
    t_stop = t0 + cfg["budget"]
    with open(SHAPES) as f:
        shapes = json.load(f)
    tasks = []
    for model in models:
        comps = {}
        for r, parts in shapes[model]["ranks"].items():
            c = Counter()
            for rows, cols, _part, cnt in parts:
                m, n = min(rows, cols), max(rows, cols)
                if tiny:
                    m, cnt = max(1, m // 8), min(cnt, 2)
                    n = max(m, n // 8)
                c[(m, n)] += cnt
            comps.setdefault(tuple(sorted(c.items())), []).append(int(r))
        for key, ranks in comps.items():
            tasks.append(dict(model=model, comp=key, ranks=ranks, cost=comp_cost(key)))
    tasks.sort(key=lambda t: -t["cost"])
    loads, mine = [0.0] * ws, []
    for t in tasks:  # longest-processing-time assignment of the distinct rank compositions to the 4 GPUs
        k = loads.index(min(loads))
        loads[k] += t["cost"]
        if k == lr:
            mine.append(t)
    os.makedirs(os.path.join(DATA, "n4c"), exist_ok=True)
    path = os.path.join(DATA, "n4c", f"{tag}_{'-'.join(models)}_g{lr}.json")
    meta = dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, cuda=torch.version.cuda,
                tf32=torch.backends.cuda.matmul.allow_tf32, cfg=cfg, local_rank=lr, world=ws, tiny=tiny,
                cpus=len(os.sched_getaffinity(0)))
    out = dict(meta=meta, sets=[])
    for i, t in enumerate(mine):
        t_end = time.perf_counter() + (t_stop - time.perf_counter()) / (len(mine) - i)
        res = run_set(t["comp"], dev, cfg, t_end, seed=1000 + 17 * i + lr)
        res.update(model=t["model"], ranks=t["ranks"], comp=[[m, n, c] for (m, n), c in t["comp"]],
                   values=sum(m * n * c for (m, n), c in t["comp"]), parts=sum(c for _, c in t["comp"]),
                   flops_enc=sum(c * (6 * m * m * n + 2 * m ** 3) for (m, n), c in t["comp"]))
        out["sets"].append(res)
        with open(path + ".tmp", "w") as f:
            json.dump(out, f, indent=1)
        os.replace(path + ".tmp", path)
        print(f"[g{lr}] {t['model']} ranks {t['ranks']}: enc {med(res['enc']) * 1e3:.1f} ms, dec "
              f"{med(res['dec']) * 1e3:.1f} ms, basis {med(res['basis']) * 1e3:.0f} ms, ref {med(res['ref']) * 1e3:.0f} ms, "
              f"peak {res['peak_gib']:.1f} GiB, {res['sec']:.0f} s {'; '.join(res['notes'])}", flush=True)
    if not mine:
        with open(path, "w") as f:
            json.dump(out, f)


# ---------------------------------------------------------------------------------------------------------------------
# Merge -> markdown + json (no torch needed)
# ---------------------------------------------------------------------------------------------------------------------
def med(x):
    return statistics.median(x) if x else float("nan")


def spread(x, scale=1e3, fmt="{:.1f}"):
    if not x:
        return "-"
    return f"{fmt.format(med(x) * scale)} ({fmt.format(min(x) * scale)}-{fmt.format(max(x) * scale)}, n={len(x)})"


def merge(tag):
    with open(SHAPES) as f:
        shapes = json.load(f)
    sets, metas = {}, []
    for p in sorted(glob.glob(os.path.join(DATA, "n4c", f"{tag}_*.json"))):
        with open(p) as f:
            d = json.load(f)
        metas.append(d["meta"])
        for s in d["sets"]:
            sets.setdefault(s["model"], []).append(s)
    if not sets:
        print("merge: no results for tag", tag)
        return
    tiny = tag != "main"
    out, t1, t2, t3, t4 = {}, [], [], [], []
    for model in MODELS:
        if model not in sets:
            continue
        sh = shapes[model]
        T = sh["t_step"] * 1e3
        rk = {}
        for s in sets[model]:
            for r in s["ranks"]:
                rk[r] = s
        dc = [int(r) for r in sh["instance0_ranks"]]
        missing = [r for r in dc if r not in rk]
        rows = []
        for r in dc:
            if r not in rk:
                continue
            s = rk[r]
            e, dd, b, rf = med(s["enc"]) * 1e3, med(s["dec"]) * 1e3, med(s["basis"]) * 1e3, med(s["ref"]) * 1e3
            rows.append(dict(rank=r, s=s, enc=e, dec=dd, basis=b, ref=rf,
                             tot={K: e + 2 * dd + b / K for K in KS}))
            t4.append(f"| {model} | {r} | {s['parts']} | {s['values'] / 1e6:.1f} | {spread(s['enc'])} | {spread(s['dec'])} | "
                      f"{spread(s['basis'], fmt='{:.0f}')} | {spread(s['ref'], fmt='{:.0f}')} | {s['peak_gib']:.1f} | "
                      f"{'; '.join(s['notes']) or '-'} |")
        if not rows:
            continue
        mx = lambda k: max(rows, key=lambda x: x[k])
        re, rd, rb = mx("enc"), mx("dec"), mx("basis")
        tot = {K: max(x["tot"][K] for x in rows) for K in KS}
        dcsum = {K: sum(x["tot"][K] for x in rows) for K in KS}
        refmax = max(x["ref"] for x in rows)
        fastmax = max(x["enc"] + x["dec"] for x in rows)
        tf = max(x["s"]["flops_enc"] / (x["enc"] * 1e-3) / 1e12 for x in rows)
        pd = sh["per_dc"]
        note = f" (ranks missing: {missing})" if missing else ""
        t1.append(f"| {model}{note} | {sh['t_step']:.1f} | {len(dc)} | {pd['matrices']} ({pd['parts']}) | "
                  f"{pd['values'] / 1e9:.2f} G ({max(sh['per_rank_values']) / 1e6:.0f} M) | {spread(re['s']['enc'])} | "
                  f"{spread(rd['s']['dec'])} | {spread(rb['s']['basis'], fmt='{:.0f}')} | "
                  + " | ".join(f"{rb['basis'] / K:.1f}" for K in KS) + " | " + " | ".join(f"{tot[K]:.1f}" for K in KS) + " |")
        t2.append(f"| {model} | {100 * re['enc'] / T:.3f} | {100 * rd['dec'] / T:.3f} | "
                  + " | ".join(f"{100 * rb['basis'] / K / T:.3f}" for K in KS) + " | "
                  + " | ".join(f"{100 * tot[K] / T:.3f}" for K in KS) + " |")
        t3.append(f"| {model} | " + " | ".join(f"{dcsum[K] / 1e3:.2f}" for K in KS) + f" | {refmax:.0f} | {fastmax:.1f} | "
                  f"{refmax / fastmax:.1f}x | {tf:.1f} | {max(x['s']['peak_gib'] for x in rows):.1f} |")
        out[model] = dict(t_step_s=sh["t_step"], t_step_source=sh["t_step_source"], shapes_source=sh["source"],
                          per_dc=pd, ranks_missing=missing, max_rank_ms=dict(enc=re["enc"], dec=rd["dec"], basis=rb["basis"]),
                          total_ms={str(K): tot[K] for K in KS}, pct_t_step={str(K): 100 * tot[K] / T for K in KS},
                          dc_gpu_s={str(K): dcsum[K] / 1e3 for K in KS}, ref_encode_sb_ms_max_rank=refmax,
                          per_rank=[dict(rank=x["rank"], enc=x["enc"], dec=x["dec"], basis=x["basis"], ref=x["ref"],
                                         enc_all=x["s"]["enc"], dec_all=x["s"]["dec"], basis_all=x["s"]["basis"],
                                         ref_all=x["s"]["ref"]) for x in rows])
    m0 = metas[0]
    md = [f"# N4c: GPU overhead of the SB codec per optimizer step{' (TINY shapes: pipeline test only)' if tiny else ''}", "",
          f"Written by `scripts/n4c_sb_bench.py` (merge of `data/n4c/{tag}_*.json`). GPU {m0['gpu']}, torch {m0['torch']}, "
          f"CUDA {m0['cuda']}, fp32 matmuls without TF32 (as the codec: fp32 data and basis, fp64 basis build), batched "
          f"calls of <= {m0['cfg']['chunk']} values (fp64 basis calls <= {m0['cfg']['bchunk']}), times summed over the "
          "chunks of a rank (the chunks of one rank run one after the other inside one synchronized phase). Random fp32 "
          "inputs with a decaying spectrum. One process per GPU, 4 GPUs, each rank's matrix set timed on one GPU.", "",
          "Per rank = what one rank must do per step in a real deployment: it codes only the matrices it owns after the "
          "intra-DC reduce-scatter (whole matrices, Muon ZeRO-1); the ranks of a DC work in parallel, so the DC's step "
          "is delayed by its slowest rank: every ms below is the **maximum over the DC's ranks** (median over repeats of "
          "that rank, (min-max, n repeats)). Both DCs hold the same shapes (mirror ranks). Total per step = encode + 2 x "
          "decode (own message for the error-feedback residual + the other DC's message; two DCs) + basis / K, maximum "
          "over ranks of the per-rank sum. Not included: reduce-scatter, WAN transfer, the Adam-side parameters, "
          "elementwise error-feedback updates.", "",
          "## ms per step (max over the DC's ranks)", "",
          "| model | T_step (s) | ranks / DC | matrices (parts) / DC | values / DC (max rank) | encode ms | decode ms | basis "
          "rebuild ms | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"] + t1 + [
          "", "## % of the compute step time T_step", "",
          "| model | encode | decode | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |",
          "|---|---|---|---|---|---|---|---|---|"] + t2 + [
          "", "## Per DC, reference, throughput", "",
          "| model | DC GPU-s / step K=1 | K=10 | K=50 | reference encode_sb loop ms (max rank) | fast encode + decode ms "
          "(max rank) | speed-up | encode TFLOP/s (max) | peak GiB |",
          "|---|---|---|---|---|---|---|---|---|"] + t3 + [
          "", "DC GPU-s = sum over the DC's ranks of encode + 2 decode + basis/K (GPU time, not wall clock). Reference = "
          "the codec's per-part encode_sb (Basis.fwd with torch.ormqr, 8 masked float64 sums over a per-step int64 bin map, "
          "Basis.inv), looped over the rank's parts, same stored basis; it includes encode and one reconstruction.", "",
          "## Per rank", "",
          "| model | rank | parts | values (M) | encode ms | decode ms | basis ms | reference ms | peak GiB | notes |",
          "|---|---|---|---|---|---|---|---|---|---|"] + t4 + [
          "", "T_step sources: " + "; ".join(f"{m}: {shapes[m]['t_step_source']}" for m in MODELS if m in out),
          "", "Shape sources: " + "; ".join(f"{m}: {shapes[m]['source']}" for m in MODELS if m in out)]
    name = "n4c_sb_overhead" + ("" if tag == "main" else f"_{tag}")
    with open(os.path.join(DATA, name + ".md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(DATA, name + ".json"), "w") as f:
        json.dump(dict(meta=metas, models=out), f, indent=1)
    print("\n".join(t1 + t2 + t3), flush=True)
    print("wrote", os.path.join(DATA, name + ".md"), flush=True)


def main():
    global torch
    args = sys.argv[1:]
    if args and args[0] == "merge":
        merge(args[1] if len(args) > 1 else "main")
        return 0
    import torch as _t
    torch = _t
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    modes = os.environ.get("N4C_MODE", "check").split("+")
    lr = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(lr)
    dist = None
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        import datetime
        import torch.distributed as dist
        dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=90))
    rc = 0
    if "check" in modes and lr == 0:
        rc = 0 if check(torch.device("cuda", 0)) else 1
    for mode in ("tiny", "bench"):
        if mode not in modes:
            continue
        models = list(MODELS) if mode == "tiny" else [m for m in os.environ.get("N4C_MODELS", "").split(",") if m]
        bench(models, "tiny" if mode == "tiny" else "main", mode == "tiny")
        if dist is not None:
            dist.barrier()
        if lr == 0:
            merge("tiny" if mode == "tiny" else "main")
    if dist is not None:
        dist.barrier()
        dist.destroy_process_group()
    return rc


if __name__ == "__main__":
    sys.exit(main())
