"""Three bases in detail (zero / cur / t2) and Muon's momentum filter. GPU job in the container:

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> \
        PART1_EVALS=494,1004,104 PART2_WINDOWS=1000,450 \
        TEST=analysis/2026-12-15-codec-basis-predictor/scripts/codec_detail.py NPROC=4 SNAP=<snapshot> \
        sbatch tests/run_dion_tests.sbatch

Every process runs the self-tests first (the 2026-12-09 bench's, basis_bench's and this file's; exit 1 on any
failure), then its share of the trace (one instance-0 rank and the matching instance-1 rank). SELFTEST_ONLY=1
stops after the tests; MAX_MATRICES=k takes the first k matrices of each rank; REPLAY_STEPS=k codes only k steps
of each Part 2 window (smoke). Conventions as basis_bench.py: M_t = momentum BEFORE step t, x_t = c_t G_t,
N_t = mu^2 M_t + (1 - mu^2) x_t, O_t = NS(N_t); candidates N_hat = mu^2 M_t + (1 - mu^2) P with P = 0 (zero),
c_{t-1} G_{t-1} (cur), c_{t-2} G_{t-2} (t2), x_t (oracle, Part 1 only).

Part 1 (one step, inside the codec): basis_bench's scheme B code path (same bases, gains, caps, dither keys, so the
totals must equal job 5640755's), alpha 0.354 and 1.414, plus per rank bin of the candidate's basis: values,
|G_X|^2, noise |G_X - G|^2, step^2, capped share, gain^2, bits, quantization error |G_hat_X - G_X|^2, global error;
per update: e_O, d_noise, <O_hat, O>, |O_hat|^2, <O_hat - O, O>; |O_hat - O|^2 per rank bin of the TRUE N
(L-shapes of N's own basis); attribution: s^2 |O(G + err_b) - O|^2 for the global error restricted to each candidate
bin b, with the linearity residual |sum_b (O(G + err_b) - O) - (O_hat - O)|^2; across candidates (same step, same
dither): |O_hat_1 - O_hat_2|^2 and <O_hat_1 - O, O_hat_2 - O>.

Part 2 (many steps through the filter): open-loop replay of the coded exchange along the recorded gradients of a
48-step trace window (the weights do not react to the coding), from the momentum saved at the window start, with
the IN-LOOP codec module (patch xdc-codec, megatron/core/optimizer/xdc_codec.py, loaded by path and checked by its
sha256): its _Part.encode (scheme B, bf16 message), Basis.build, noise_caps (decoded messages, dither variance
subtracted, EF correction), measure_gains (every 10 coded steps, around the coded N_hat) and the EF residual, with
only the basis input Nb of update_state switched: zero mu^2 M_hat_{t+1}; cur + (1 - mu^2) g_hat_t; t2 + (1 - mu^2)
g_hat_{t-1}. Two exact warm-up steps (t2 needs g_hat_{t-1}); all shared state from decoded data; c = the recorded
clip factor (1 in windows 450 and 1000). Configurations {zero, cur, t2} x {alpha 1.414 + EF, 1.414, 0.354}. Per
coded step: bits, e_G, |eps|, |M_hat - M*|, |N_hat - N*|, shadow e_O (against the exact-momentum update O*), the
in-loop one-step e_O (coded momentum, exact vs decoded gradient), the exact-momentum one-step e_O, d_noise (around
M*), the quantization error of the step (filter gain |N_hat - N*|^2 / |c q|^2), and lag-1 / lag-2 products of the
gradient error E = G_hat - G and of N_hat - N* per rank bin of N*_t's basis; per step the same lag products for
the signal G and for N* (alternating share before and after the filter); at the window end per kind: totals and
|sum_t (O_hat_t - O*_t)|^2 (bias).
"""

import hashlib
import importlib.util
import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, HERE)
import basis_bench as bb  # noqa: E402
import xdc_codec_bench as xb  # noqa: E402
from xdc_codec_bench import (MU, NB, SIDE, TABLE, Basis, dot64, full_v, make_gen, nest, ns, rank_bins, rms,  # noqa: E402
                             s64, thin_svd, coef_bins)

XDC_MODULE = os.environ.get("XDC_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-f5a3e8fb582d/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
XDC_SHA256 = "f52ec80cf91b8476659be94c7a26cbd2c51955a6c7f9e877b60bc961ade9261d"  # = patches/optional/xdc-codec as of 2026-12-15
A35, A14 = xb.ALPHAS[3], xb.ALPHAS[7]
CANDS1 = ("zero", "cur", "t2", "oracle")
ALPHAS1 = (A35, A14)
PAIRS = (("cur", "t2"), ("cur", "zero"), ("t2", "zero"))
CANDS2 = ("zero", "cur", "t2")
MODES2 = (("a1.4ef", A14, True), ("a1.4", A14, False), ("a0.35", A35, False))
CONFIGS2 = tuple((f"{c}:{m}", c, a, ef) for c in CANDS2 for (m, a, ef) in MODES2)
GAIN_EVERY = 10
DITHER_E0 = {1004: 1002}

TOT_SCAL = ["parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2", "OhO", "Oh2", "shrink", "attr_sum", "lin_res"]
BIN_GROUPS = ["vals", "GX2", "noise2", "step2n", "capn", "gain2n", "bits_b", "qerr", "eGb", "attr", "OerrN"]
TOT_FIELDS = TOT_SCAL + [f"{g}{b}" for g in BIN_GROUPS for b in range(NB)]
CROSS_FIELDS = ["d12", "dot12", "e1sq", "e2sq", "O2"]
STEP_SCAL = ["parts", "values", "bits", "eG2", "G2", "eps2", "A2", "dM2", "M2", "dN2", "N2", "eO2", "O2", "dn2",
             "eO1", "O1_2", "eO1x", "dn1", "q2", "E2", "lagsteps"]
LAG_GROUPS = ["t2L", "x1", "s1", "x2", "s2"]  # |X_t|^2, <X_t, X_{t-1}>, |X_{t-1}|^2, <X_t, X_{t-2}>, |X_{t-2}|^2 per N-bin
STEP_FIELDS = STEP_SCAL + [f"{X}{g}{b}" for X in ("E", "dN") for g in LAG_GROUPS for b in range(NB)]
SIG_FIELDS = ["parts", "G2", "N2", "lagsteps"] + [f"{X}{g}{b}" for X in ("G", "N") for g in LAG_GROUPS for b in range(NB)]
KIND_FIELDS = ["parts", "steps", "values", "bits", "eG2", "G2", "eps2", "A2", "dM2", "M2", "dN2", "N2", "eO2", "O2", "dn2",
               "eO1", "O1_2", "eO1x", "dn1", "q2", "S2", "Sn"]
SS_FROM = 20  # coded steps before the filter's steady state (mu^40 = 0.13)


# ------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------

def load_xc():
    with open(XDC_MODULE, "rb") as fh:
        sha = hashlib.sha256(fh.read()).hexdigest()
    spec = importlib.util.spec_from_file_location("xdc_codec_inloop", XDC_MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, sha


def binsum(P, bmap):
    return bb.bin_sums(P, bmap)


def entropy_per_bin(q, bmap):
    """Per-bin terms of the bench's entropy_bits(q, bmap, nb): entropy of the symbols + TABLE per used symbol."""
    qi = q.long()
    lo = int(qi.min())
    width = int(qi.max()) - lo + 1
    key = (bmap * width + (qi - lo)).flatten()
    if NB * width <= (1 << 26):
        cnt = torch.bincount(key, minlength=NB * width).view(NB, width).double()
        tot = cnt.sum(1, keepdim=True).clamp_min(1)
        nz = cnt > 0
        h = torch.where(nz, -cnt * torch.log2(torch.where(nz, cnt, torch.ones_like(cnt)) / tot), torch.zeros_like(cnt))
        return (h.sum(1) + TABLE * nz.sum(1)).tolist()
    out = [0.0] * NB
    kb, c1 = torch.unique(key, return_counts=True)
    rows = kb // width
    for r in rows.unique().tolist():
        c = c1[rows == r].double()
        out[r] = float(-(c * torch.log2(c / c.sum())).sum()) + TABLE * c.numel()
    return out


def dquant_q(x, step, gen):
    """xb.dquant's quantizer (same random stream), returning the symbols too."""
    u = torch.rand(x.shape, generator=gen, device=x.device, dtype=x.dtype) - 0.5
    q = torch.round(x / step + u)
    return (q - u) * step, q


# ------------------------------------------------------------------------------------------
# Part 1: one step inside the codec
# ------------------------------------------------------------------------------------------

def run_part_inside(data, L, scale2, kind, name, eval0, key_e0, dev, cands, alphas, tot, cross):
    """basis_bench.run_part_basis's scheme B (step-major, same random streams) with per-bin bookkeeping."""
    t_start = time.time()
    m, n = data[L[0]][0].shape
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = [int((bmap == b).sum()) for b in range(NB)]
    evals = [eval0 + i for i in range(4)]
    steps = [eval0 - 1] + evals
    G, xs, N = {}, {}, {}
    for t in L:
        A, B, M, c = data[t]
        G[t] = (A + B) / 2
        xs[t] = c * G[t]
        N[t] = nest(M, c, G[t])
    O, ref, own = {}, {}, {}
    for t in steps:
        O[t] = ns(N[t])
    for t in evals:
        A, B, M, c = data[t]
        OA, OB = ns(nest(M, c, A)), ns(nest(M, c, B))
        ref[t] = dict(O2=s64(O[t]), dn2=(s64(OA - O[t]) + s64(OB - O[t])) / 2, G2=s64(G[t]), gn2=(s64(A - G[t]) + s64(B - G[t])) / 2)
        del OA, OB
        U, s, V = thin_svd(N[t])
        own[t] = Basis(U, full_v(V))
    gains_prev = {}
    for t in steps:
        A, B, M, c = data[t]
        k = (1 - MU * MU) * c
        Oh_keep = {}
        for cand in cands:
            Nh = bb.nhat(cand, t, data, G, N, xs, {})
            Uh, _, Vh = thin_svd(Nh)
            bs = Basis(Uh, full_v(Vh))
            if t in evals:
                r = ref[t]
                Cp = bs.fwd((data[t - 1][0] - data[t - 1][1]) / 2)
                capnu = [math.sqrt(s64(Cp[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
                del Cp
                g = [math.sqrt(v) if v == v and v > 0 else 0.0 for v in gains_prev[cand]]
                gbar = math.sqrt(sum(nvals[b] * g[b] ** 2 for b in range(NB)) / sum(nvals))
                CA, CB = bs.fwd(A), bs.fwd(B)
                CN = (CA - CB) / 2
                gx2 = ((binsum(CA * CA, bmap) + binsum(CB * CB, bmap)) / 2).tolist()
                nz2 = binsum(CN * CN, bmap).tolist()
                for alpha in alphas:
                    a = tot[(eval0, t, kind, cand, f"{alpha:.6g}")]
                    parts, errs, bits = [], [], 0.0
                    for dc, X, CX in (("A", A, CA), ("B", B, CB)):
                        gen = make_gen(dev, "B", alpha, key_e0, t, name, dc)
                        base = alpha * rms(X) * gbar
                        st_b, capped = [], []
                        for b in range(NB):
                            st = base / g[b] if g[b] > 0 else base
                            cp = capnu[b] > 0 and math.sqrt(12.0) * capnu[b] < st
                            st = min(st, math.sqrt(12.0) * capnu[b]) if capnu[b] > 0 else st
                            st_b.append(max(st, 1e-30))
                            capped.append(1.0 if cp else 0.0)
                        stepmap = torch.tensor(st_b, device=dev, dtype=X.dtype)[bmap]
                        Ch, q = dquant_q(CX, stepmap, gen)
                        bt = xb.entropy_bits(q, bmap, NB + 1)
                        bpb = entropy_per_bin(q, bmap)
                        bits += (bt + SIDE * NB) / 2
                        for b in range(NB):
                            a[TOT_FIELDS.index(f"step2n{b}")] += nvals[b] * st_b[b] ** 2 / 2
                            a[TOT_FIELDS.index(f"capn{b}")] += nvals[b] * capped[b] / 2
                            a[TOT_FIELDS.index(f"bits_b{b}")] += bpb[b] / 2
                        errs.append(Ch - CX)
                        parts.append(bs.inv(Ch))
                        del Ch, q, stepmap
                    Gh = (parts[0] + parts[1]) / 2
                    Oh = ns(nest(M, c, Gh))
                    dO = Oh - O[t]
                    for i, v in enumerate((1, m * n, bits, scale2 * s64(dO), scale2 * r["O2"], scale2 * r["dn2"], s64(Gh - G[t]), r["G2"],
                                           r["gn2"], scale2 * dot64(Oh, O[t]), scale2 * s64(Oh), scale2 * dot64(dO, O[t]))):
                        a[i] += v
                    EC = (errs[0] + errs[1]) / 2
                    qe = ((binsum(errs[0] * errs[0], bmap) + binsum(errs[1] * errs[1], bmap)) / 2).tolist()
                    eg = binsum(EC * EC, bmap).tolist()
                    Cd = own[t].fwd(dO)
                    oe = binsum(Cd * Cd, bmap).tolist()
                    del Cd
                    lin = torch.zeros_like(dO)
                    att = [0.0] * NB
                    for b in range(NB):
                        if nvals[b] == 0:
                            continue
                        Ob = ns(nest(M, c, G[t] + bs.inv(EC * (bmap == b)))) - O[t]
                        att[b] = scale2 * s64(Ob)
                        lin += Ob
                        del Ob
                    a[TOT_SCAL.index("attr_sum")] += sum(att)
                    a[TOT_SCAL.index("lin_res")] += scale2 * s64(lin - dO)
                    for b in range(NB):
                        for grp, v in (("vals", nvals[b]), ("GX2", gx2[b]), ("noise2", nz2[b]), ("gain2n", nvals[b] * g[b] ** 2),
                                       ("qerr", qe[b]), ("eGb", eg[b]), ("attr", att[b]), ("OerrN", scale2 * oe[b])):
                            a[TOT_FIELDS.index(f"{grp}{b}")] += v
                    Oh_keep[(cand, alpha)] = Oh
                    del parts, errs, Gh, EC, lin, dO
                del CA, CB, CN
            if t != evals[-1]:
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
                    dOg = ns(N[t] + k * Es) - O[t]
                    g2n.append(s64(dOg) / max(s64(Es), 1e-300))
                    del Z, E, Es, dOg
                gains_prev[cand] = g2n
            del bs, Nh
        if t in evals:
            for c1, c2 in PAIRS:
                for alpha in alphas:
                    if (c1, alpha) in Oh_keep and (c2, alpha) in Oh_keep:
                        O1, O2_ = Oh_keep[(c1, alpha)], Oh_keep[(c2, alpha)]
                        a = cross[(eval0, t, kind, f"{c1}-{c2}", f"{alpha:.6g}")]
                        for i, v in enumerate((scale2 * s64(O1 - O2_), scale2 * dot64(O1 - O[t], O2_ - O[t]), scale2 * s64(O1 - O[t]),
                                               scale2 * s64(O2_ - O[t]), scale2 * ref[t]["O2"])):
                            a[i] += v
        del Oh_keep
    return time.time() - t_start


# ------------------------------------------------------------------------------------------
# Part 2: replay through the momentum filter with the in-loop codec module
# ------------------------------------------------------------------------------------------

class _State:
    def __init__(self, xc, m, n, kind, pidx, M0, ef, dev):
        self.p = xc._Part(pidx, (m, n), kind, "B", dev)
        self.Mh = M0.clone()
        self.eps = [torch.zeros(m, n, device=dev), torch.zeros(m, n, device=dev)] if ef else None
        self.gprev = None  # g_hat of the previous step (t2's basis input)
        self.prev_st2 = None
        self.n_coded = 0
        self.Eh, self.dNh = [], []  # last two E and dN
        self.S = torch.zeros(m, n, device=dev)  # running sum of O_hat - O*
        self.SE = torch.zeros(m, n, dtype=torch.float64, device=dev)  # running sum of E (EF telescoping check)


def update_state_cand(xc, p, Nb, D, dvar, Nprev, k, gen, measure):
    """_Part.update_state of the in-loop module with the basis input Nb given (the module uses
    Nb = mu^2 M_next + (1 - mu^2) g and Nprev = lerp(g, M_next, mu))."""
    p.basis.copy_(xc.Basis.build(Nb))
    bmap = p.bmap()
    cap, nu2 = xc.noise_caps(D.contiguous(), p.basis, bmap, p.nvals, dvar)
    p.cap.copy_(cap)
    p.nu2.copy_(nu2)
    if measure:
        gains, gbar = xc.measure_gains(Nprev, k, p.basis, bmap, p.nvals, nu2, gen)
        p.gains.copy_(gains)
        p.gbar.copy_(gbar)


def lag_terms(Ct, C1, C2, bmap):
    """Per bin: |X_t|^2, <X_t, X_{t-1}>, |X_{t-1}|^2, <X_t, X_{t-2}>, |X_{t-2}|^2 (coefficients in one basis);
    a 5 x NB list of floats (one host sync)."""
    return torch.stack([binsum(Ct * Ct, bmap), binsum(Ct * C1, bmap), binsum(C1 * C1, bmap), binsum(Ct * C2, bmap),
                        binsum(C2 * C2, bmap)]).tolist()


def replay_part(xc, seq, cs, M0, steps, scale2, kind, name, pidx, w0, dev, configs, acc_step, acc_sig, acc_kind, bf16=True):
    """seq[t] = (A, B) wide fp32 (dev) for t in steps; M0 = momentum before steps[0]; steps[0:2] exact warm-up."""
    t_start = time.time()
    m, n = seq[steps[0]][0].shape
    bmap = xc.coef_bins(m, n, xc.rank_bins(m, dev))
    st = {lab: _State(xc, m, n, kind, pidx, M0, ef, dev) for lab, _, _, ef in configs}
    Mst = M0.clone()
    Gh_hist, Nh_hist = [], []  # exact G and N* of the last two steps
    kacc = {(lab, ph): [0.0] * len(KIND_FIELDS) for lab, _, _, _ in configs for ph in ("all", "ss")}
    for i, t in enumerate(steps):
        A, B = seq[t]
        c = cs[t]
        G = (A + B) / 2
        cG = c * G
        Mst_next = torch.lerp(Mst, cG, 1 - MU)
        Nst = torch.lerp(cG, Mst_next, MU)
        exact = i < 2
        ic = i - 2  # coded step index
        if not exact:
            Ost = ns(Nst)
            O2 = s64(Ost)
            dn2 = 0.0
            for X in (A, B):
                cX = c * X
                dn2 += s64(ns(torch.lerp(cX, torch.lerp(Mst, cX, 1 - MU), MU)) - Ost) / 2
            lag_ok = ic >= 2
            ss = ic >= SS_FROM
            if lag_ok:
                ownb = xc.Basis.build(Nst)
                sig = acc_sig[(w0, t, ic)]
                sig[0] += 1
                sig[1] += s64(G)
                sig[2] += s64(Nst)
                sig[3] += 1
                for X, cur, hist in (("G", G, Gh_hist), ("N", Nst, Nh_hist)):
                    terms = lag_terms(ownb.fwd(cur), ownb.fwd(hist[-1]), ownb.fwd(hist[-2]), bmap)
                    for gi, grp in enumerate(LAG_GROUPS):
                        for b in range(NB):
                            sig[SIG_FIELDS.index(f"{X}{grp}{b}")] += float(terms[gi][b])
        for lab, cand, alpha, ef in configs:
            s = st[lab]
            p = s.p
            if exact:
                AhA, AhB, XA, XB = A, B, A, B
                Ghat = G
                stA = stB = None
            else:
                XA = A + s.eps[0] if ef else A
                XB = B + s.eps[1] if ef else B
                AhA = p.encode(XA, "B", alpha, xc.make_gen(dev, "xdc", t, name, pidx, 0))
                bitsA, stA = p.bits("B"), p.steps.clone()
                AhB = p.encode(XB, "B", alpha, xc.make_gen(dev, "xdc", t, name, pidx, 1))
                bitsB, stB = p.bits("B"), p.steps.clone()
                if bf16:
                    AhA, AhB = AhA.bfloat16().float(), AhB.bfloat16().float()
                if ef:
                    s.eps[0] = XA - AhA
                    s.eps[1] = XB - AhB
                Ghat = (AhA + AhB) / 2
                if bf16:
                    Ghat = Ghat.bfloat16().float()
            ghat = c * Ghat
            Mh_next = torch.lerp(s.Mh, ghat, 1 - MU)
            Nh = torch.lerp(ghat, Mh_next, MU)
            if not exact:
                Oh = ns(Nh)
                O1 = ns(torch.lerp(cG, torch.lerp(s.Mh, cG, 1 - MU), MU))
                O1x = ns(torch.lerp(ghat, torch.lerp(Mst, ghat, 1 - MU), MU))
                dn1 = 0.0  # the in-loop d_noise: around O1 (coded momentum)
                for X in (A, B):
                    cX = c * X
                    dn1 += s64(ns(torch.lerp(cX, torch.lerp(s.Mh, cX, 1 - MU), MU)) - O1) / 2
                E = Ghat - G
                qv = ((AhA - XA) + (AhB - XB)) / 2
                dN = Nh - Nst
                a = acc_step[(w0, t, ic, lab)]
                vals = dict(parts=1, values=m * n, bits=(bitsA + bitsB) / 2, eG2=s64(E), G2=s64(G),
                            eps2=(s64(s.eps[0]) + s64(s.eps[1])) if ef else 0.0, A2=s64(A) + s64(B), dM2=s64(s.Mh - Mst),
                            M2=s64(Mst), dN2=s64(dN), N2=s64(Nst), eO2=scale2 * s64(Oh - Ost), O2=scale2 * O2, dn2=scale2 * dn2,
                            eO1=scale2 * s64(Oh - O1), O1_2=scale2 * s64(O1), eO1x=scale2 * s64(O1x - Ost), dn1=scale2 * dn1,
                            q2=c * c * s64(qv), E2=s64(E), lagsteps=1.0 if lag_ok else 0.0)
                for key, v in vals.items():
                    a[STEP_SCAL.index(key)] += v
                for phase in ("all", "ss") if ss else ("all",):
                    ka = kacc[(lab, phase)]
                    for key in KIND_FIELDS[2:20]:
                        ka[KIND_FIELDS.index(key)] += vals[key]
                    ka[1] += 1
                if lag_ok:
                    for X, cur, hist in (("E", E, s.Eh), ("dN", dN, s.dNh)):
                        terms = lag_terms(ownb.fwd(cur), ownb.fwd(hist[-1]), ownb.fwd(hist[-2]), bmap)
                        for gi, grp in enumerate(LAG_GROUPS):
                            for b in range(NB):
                                a[STEP_FIELDS.index(f"{X}{grp}{b}")] += float(terms[gi][b])
                s.Eh = (s.Eh + [E])[-2:]
                s.dNh = (s.dNh + [dN])[-2:]
                s.S += Oh - Ost
                s.SE += E.double()
                del Oh, O1, O1x, qv
            # ---- shared state for the next exchange (the module's after_step / update_state) ----
            if exact:
                dvar = torch.zeros(NB, dtype=torch.float64, device=dev)
            else:
                st2 = stA.double() ** 2 + stB.double() ** 2
                dvar = st2 / 48.0
                if ef:
                    if s.prev_st2 is not None:
                        dvar = dvar + s.prev_st2 / 48.0
                    s.prev_st2 = st2.clone()
            measure = exact or (s.n_coded % GAIN_EVERY == 0)
            if cand == "zero":
                Nb = (MU * MU) * Mh_next
            elif cand == "t2" and s.gprev is not None:
                Nb = (MU * MU) * Mh_next + (1 - MU * MU) * s.gprev
            else:  # cur (and t2 after the first warm-up step, where g_hat_{t-1} does not exist; rebuilt after the second)
                Nb = (MU * MU) * Mh_next + (1 - MU * MU) * ghat
            update_state_cand(xc, p, Nb, AhA - Ghat, dvar, Nh, (1 - MU * MU) * c, xc.make_gen(dev, "gain", t, name, pidx), measure)
            s.Mh = Mh_next
            s.gprev = ghat
            if not exact:
                s.n_coded += 1
        Mst = Mst_next
        Gh_hist = (Gh_hist + [G])[-2:]
        Nh_hist = (Nh_hist + [Nst])[-2:]
    for lab, _, _, _ in configs:
        kacc[(lab, "all")][KIND_FIELDS.index("S2")] += scale2 * s64(st[lab].S)
        kacc[(lab, "all")][KIND_FIELDS.index("Sn")] += st[lab].n_coded
        for phase in ("all", "ss"):
            ka = kacc[(lab, phase)]
            if ka[1] == 0:
                continue
            ka[0] += 1
            tgt = acc_kind[(w0, lab, phase, kind)]
            for j, v in enumerate(ka):
                tgt[j] += v
    return time.time() - t_start, st


# ------------------------------------------------------------------------------------------
# Self-tests
# ------------------------------------------------------------------------------------------

def selftest_detail(dev):
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  [detail] {name}  {detail}", flush=True)
        if not ok:
            fails.append(name)

    # ---- Part 1 ----
    m, n, e0 = 40, 128, 24
    L = list(range(e0 - 4, e0 + 4))
    data = bb.synthetic(dev, m, n, L, lambda t: 0.4 + 0.05 * (t % 3), 3)
    accb, rows, eacc = defaultdict(lambda: [0.0] * 9), [], defaultdict(lambda: [0.0] * (1 + NB * NB))
    bb.run_part_basis(data, L, n, "synthetic", "syn", e0, e0, dev, CANDS1, ALPHAS1, accb, rows, eacc, energies=False)
    tot, cross = defaultdict(lambda: [0.0] * len(TOT_FIELDS)), defaultdict(lambda: [0.0] * len(CROSS_FIELDS))
    run_part_inside(data, L, n, "synthetic", "syn", e0, e0, dev, CANDS1, ALPHAS1, tot, cross)
    worst = 0.0
    for key, a in tot.items():
        b = accb[key]
        for i in range(9):
            worst = max(worst, abs(a[i] - b[i]) / max(abs(b[i]), 1e-30))
    check("Part 1 totals = basis_bench.run_part_basis (bits, e_O, O, d_noise, e_G, G)", worst == 0.0 and len(tot) == len(CANDS1) * 2 * 4,
          f"max rel. difference {worst:.1e}, {len(tot)} keys")
    wb, wq, wg, wo, wl = 0.0, 0.0, 0.0, 0.0, 0.0
    for key, a in tot.items():
        F = dict(zip(TOT_FIELDS, a))
        wb = max(wb, abs(sum(F[f"bits_b{b}"] for b in range(NB)) + SIDE * NB - F["bits"]) / F["bits"])
        wg = max(wg, abs(sum(F[f"eGb{b}"] for b in range(NB)) - F["eG2"]) / F["eG2"])
        wo = max(wo, abs(sum(F[f"OerrN{b}"] for b in range(NB)) - F["eO2"]) / F["eO2"])
    check("Part 1 per-bin bits add up to the total", wb < 1e-9, f"{wb:.1e}")
    check("Part 1 per-bin global error adds up to e_G^2", wg < 1e-4, f"{wg:.1e}")
    check("Part 1 update error per N-bin adds up to e_O^2", wo < 1e-4, f"{wo:.1e}")
    A, B = data[e0][0], data[e0][1]
    gx = sum(dict(zip(TOT_FIELDS, tot[(e0, e0, "synthetic", "cur", f"{A35:.6g}")]))[f"GX2{b}"] for b in range(NB))
    check("Part 1 per-bin |G_X|^2 adds up", abs(gx / ((s64(A) + s64(B)) / 2) - 1) < 1e-4, f"{gx / ((s64(A) + s64(B)) / 2):.6f}")
    # linear regime: the bin attributions superpose to the whole update error
    tot2, cross2 = defaultdict(lambda: [0.0] * len(TOT_FIELDS)), defaultdict(lambda: [0.0] * len(CROSS_FIELDS))
    run_part_inside(data, L, n, "synthetic", "syn", e0, e0, dev, ("cur",), (1e-3,), tot2, cross2)
    for key, a in tot2.items():
        F = dict(zip(TOT_FIELDS, a))
        wl = max(wl, F["lin_res"] / F["eO2"])
    check("Part 1 attribution superposes at small alpha (|sum_b dO_b - dO|^2 / |dO|^2)", wl < 1e-3, f"{wl:.1e}")
    a = cross[(e0, e0, "synthetic", "cur-t2", f"{A35:.6g}")]
    check("Part 1 cross terms consistent (|e1 - e2|^2 = |e1|^2 + |e2|^2 - 2<e1, e2>)",
          abs(a[0] - (a[2] + a[3] - 2 * a[1])) / a[0] < 1e-4 if a[0] > 0 else False)
    q = torch.randint(-5, 6, (m, n), device=dev).float()
    rb, _ = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    check("entropy per bin sums to the bench's entropy_bits", abs(sum(entropy_per_bin(q, bmap)) - xb.entropy_bits(q, bmap, NB + 1)) < 1e-6)

    # ---- Part 2 ----
    try:
        xc, sha = load_xc()
    except Exception as e:  # noqa: BLE001
        check("in-loop module loads", False, f"{type(e).__name__}: {e}")
        print("SELFTEST-DETAIL FAILED", flush=True)
        return False
    check("in-loop module = patch xdc-codec (sha256)", sha == XDC_SHA256, sha[:16])
    T = list(range(100, 140))
    syn = bb.synthetic(dev, m, n, T, lambda t: 1.0, 7)
    seq = {t: (syn[t][0], syn[t][1]) for t in T}
    cs = {t: 1.0 for t in T}
    M0 = syn[T[0]][2]
    # (a) update_state_cand('cur') = the module's own update_state
    p1, p2, p3 = (xc._Part(0, (m, n), "syn", "B", dev) for _ in range(3))
    Mn, g = syn[T[1]][2], (syn[T[0]][0] + syn[T[0]][1]) / 2
    D = (syn[T[0]][0] - syn[T[0]][1]) / 2
    dv = torch.full((NB,), 1e-4, dtype=torch.float64, device=dev)
    p1.update_state(Mn, g, D, dv, 0.0975, MU, True, xc.make_gen(dev, "gain", 1, "x", 0), True)
    p3.update_state(Mn, g, D, dv, 0.0975, MU, True, xc.make_gen(dev, "gain", 1, "x", 0), True)
    update_state_cand(xc, p2, (MU * MU) * Mn + (1 - MU * MU) * g, D, dv, torch.lerp(g, Mn, MU), 0.0975, xc.make_gen(dev, "gain", 1, "x", 0), True)

    def sdiff(pa, pb):
        tens = [(a_, getattr(pa, a_), getattr(pb, a_)) for a_ in ("cap", "nu2", "gains", "gbar")]
        tens += [(f"basis.{a_}", getattr(pa.basis, a_), getattr(pb.basis, a_)) for a_ in ("U", "hh", "tau", "d")]
        rel = {a_: float((x.double() - y.double()).abs().max() / x.double().abs().max().clamp_min(1e-300)) for a_, x, y in tens}
        return rel, all(torch.equal(x, y) for _, x, y in tens)
    rel12, bit12 = sdiff(p1, p2)
    rel13, bit13 = sdiff(p1, p3)
    print(f"INFO  [detail] module update_state run twice: bitwise {bit13}, max rel. diff {max(rel13.values()):.1e}", flush=True)
    check("update_state_cand('cur') = module update_state (to fp32 rounding)", max(rel12.values()) < 1e-5,
          f"bitwise {bit12}; " + " ".join(f"{k_}={v:.1e}" for k_, v in rel12.items()))
    # (b) fine quantization reproduces the exact run; (c) EF telescopes
    fine = tuple((f"{c}:{mm}", c, 1e-4, ef) for c in CANDS2 for mm, ef in (("ef", True), ("noef", False)))
    acc_s, acc_g, acc_k = (defaultdict(lambda: [0.0] * len(STEP_FIELDS)), defaultdict(lambda: [0.0] * len(SIG_FIELDS)),
                           defaultdict(lambda: [0.0] * len(KIND_FIELDS)))
    replay_part(xc, seq, cs, M0, T, n, "syn", "syn", 0, 0, dev, fine, acc_s, acc_g, acc_k, bf16=False)
    worst = max(math.sqrt(a[STEP_SCAL.index("eO2")] / a[STEP_SCAL.index("O2")]) for a in acc_s.values())
    check("replay exact at alpha = 1e-4 (shadow e_O / |O|, every config and step)", worst < 1e-3, f"{worst:.1e}")
    # (c) EF telescopes: sum_t E_t = -(eps_A + eps_B) / 2 after the last coded step (bf16 rounding off)
    _, sts = replay_part(xc, seq, cs, M0, T[:12], n, "syn", "syn", 0, 0, dev, (("cur:ef", "cur", 1.0, True),),
                         defaultdict(lambda: [0.0] * len(STEP_FIELDS)), defaultdict(lambda: [0.0] * len(SIG_FIELDS)),
                         defaultdict(lambda: [0.0] * len(KIND_FIELDS)), bf16=False)
    s = sts["cur:ef"]
    resid = ((s.eps[0] + s.eps[1]) / 2).double()
    rel = math.sqrt(s64(s.SE + resid) / max(s64(resid), 1e-300))
    check("EF telescoping: sum_t E_t = -(eps_A + eps_B)/2", rel < 1e-3 and s.n_coded == 10, f"rel. {rel:.1e}, {s.n_coded} coded steps")
    # (d) filter gain on dithered (white) errors against the theory 0.030 / 0.012
    gains = {}
    for lab, ef in (("noef", False), ("ef", True)):
        acc_s3 = defaultdict(lambda: [0.0] * len(STEP_FIELDS))
        replay_part(xc, seq, cs, M0, T, n, "syn", "syn", 0, 0, dev, ((f"cur:{lab}", "cur", 1.0, ef),), acc_s3,
                    defaultdict(lambda: [0.0] * len(SIG_FIELDS)), defaultdict(lambda: [0.0] * len(KIND_FIELDS)), bf16=False)
        dN2 = sum(a[STEP_SCAL.index("dN2")] for (w, t, ic, lb), a in acc_s3.items() if ic >= 20)
        q2 = sum(a[STEP_SCAL.index("q2")] for (w, t, ic, lb), a in acc_s3.items() if ic >= 20)
        gains[lab] = dN2 / q2
    check("filter gain without EF ~ 0.030 (white errors)", 0.020 < gains["noef"] < 0.040, f"{gains['noef']:.4f}")
    check("filter gain with EF ~ 0.012", 0.007 < gains["ef"] < 0.017, f"{gains['ef']:.4f}")
    # (e) lag terms of an alternating sequence: lag-1 = -1, lag-2 = +1 in every bin
    X0 = torch.randn(m, n, device=dev)
    tl = lag_terms(X0, -X0, X0, bmap)
    ok = all(abs(float(tl[1][b] / tl[0][b]) + 1) < 1e-6 and abs(float(tl[3][b] / tl[0][b]) - 1) < 1e-6 for b in range(NB) if float(tl[0][b]) > 0)
    check("lag terms of an alternating sequence: -1 / +1", ok)
    # (f) every Part 2 config runs at the real alphas, and alpha 0.354 costs more bits than 1.414
    acc_s4 = defaultdict(lambda: [0.0] * len(STEP_FIELDS))
    replay_part(xc, seq, cs, M0, T[:10], n, "syn", "syn", 0, 0, dev, CONFIGS2, acc_s4, defaultdict(lambda: [0.0] * len(SIG_FIELDS)),
                defaultdict(lambda: [0.0] * len(KIND_FIELDS)))
    bits = {lab: sum(a[STEP_SCAL.index("bits")] for (w, t, ic, lb), a in acc_s4.items() if lb == lab) for lab, *_ in CONFIGS2}
    check("every Part 2 configuration runs; alpha 0.354 > 1.414 in bits", all(bits[f"{c}:a0.35"] > bits[f"{c}:a1.4"] > 0 for c in CANDS2),
          " ".join(f"{k_}={v:.0f}" for k_, v in bits.items()))
    print("SELFTEST-DETAIL " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace
# ------------------------------------------------------------------------------------------

def rank_layout(g_files, first):
    where, meta = {}, {}
    for (inst, rank), path in g_files[first].items():
        f = torch.load(path, map_location="cpu")
        for i, nme in enumerate(f["names"]):
            where.setdefault(nme, {})[inst] = rank
            if inst == 0:
                split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
        del f
    return where, meta


def load_raw(g_files, steps, rank0, rank1, names):
    raw = {nme: {} for nme in names}
    for t in steps:
        a = torch.load(g_files[t][(0, rank0)], map_location="cpu")["own"]
        b = torch.load(g_files[t][(1, rank1)], map_location="cpu")["own"]
        for nme in names:
            raw[nme][t] = (a[nme], b[nme])
        del a, b
    return raw


def wide_parts(xs, qkv):
    """List over parts of the tensors xs, each oriented wide (as the bench)."""
    out = []
    for pi in range(len(xb.pieces(xs[0], qkv))):
        tr = [xb.pieces(x, qkv)[pi][1] for x in xs]
        if tr[0].shape[0] > tr[0].shape[1]:
            tr = [x.T for x in tr]
        out.append([x.contiguous() for x in tr])
    return out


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
    if not xb.selftest(dev) or not bb.selftest_basis(dev) or not selftest_detail(dev):
        sys.exit(1)
    print(f"[p{proc}] self-tests {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    part1 = [int(x) for x in os.environ.get("PART1_EVALS", "494,1004,104").split(",") if x]
    part2 = [int(x) for x in os.environ.get("PART2_WINDOWS", "1000,450").split(",") if x]
    order = os.environ.get("ORDER", "2:1000,1:494,1:1004,2:450,1:104,2:60").split(",")
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    replay_steps = int(os.environ.get("REPLAY_STEPS", "46"))
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    xc, sha = load_xc()
    assert sha == XDC_SHA256
    jobs = [(int(o.split(":")[0]), int(o.split(":")[1])) for o in order]
    jobs = [j for j in jobs if (j[0] == 1 and j[1] in part1) or (j[0] == 2 and j[1] in part2)]
    jobs += [(1, w) for w in part1 if (1, w) not in jobs] + [(2, w) for w in part2 if (2, w) not in jobs]
    for part, w in jobs:
        if part == 1:
            L = list(range(w - 4, w + 4))
            key_e0 = DITHER_E0.get(w, w)
            mstep, forward = (L[0], True) if L[0] in m_files else (L[-1] + 1, False)
        else:
            L = list(range(w, w + 2 + replay_steps))
            mstep, forward = w, True
        assert all(t in g_files for t in L), f"missing gradient steps in {L}"
        assert mstep in m_files, f"no momentum at {mstep}"
        where, meta = rank_layout(g_files, L[0])
        ranks0 = sorted({x[0] for x in where.values()})
        tot = defaultdict(lambda: [0.0] * len(TOT_FIELDS))
        cross = defaultdict(lambda: [0.0] * len(CROSS_FIELDS))
        acc_s = defaultdict(lambda: [0.0] * len(STEP_FIELDS))
        acc_g = defaultdict(lambda: [0.0] * len(SIG_FIELDS))
        acc_k = defaultdict(lambda: [0.0] * len(KIND_FIELDS))
        for rank0 in ranks0[proc::nproc]:
            names = sorted(nme for nme, x in where.items() if x[0] == rank0)
            if max_matrices:
                names = names[:max_matrices]
            raw = load_raw(g_files, L, rank0, where[names[0]][1], names)
            mom = torch.load(m_files[mstep][rank0], map_location="cpu")["momentum"]
            print(f"[p{proc}] part {part} window {w}: rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, momentum at {mstep}", flush=True)
            for nme in names:
                cs = {t: clip.get((t, nme), 1.0) for t in L}
                gs = {t: [x.to(dev).float() for x in raw[nme][t]] for t in L}
                qkv = meta.get(nme)
                if part == 1:
                    Mfull, Mt = {}, mom[nme].to(dev).float()
                    if forward:
                        for t in L:
                            Mfull[t] = Mt
                            Mt = torch.lerp(Mt, cs[t] * (gs[t][0] + gs[t][1]) / 2, 1 - MU)
                    else:
                        for t in reversed(L):
                            Mt = (Mt - (1 - MU) * cs[t] * (gs[t][0] + gs[t][1]) / 2) / MU
                            Mfull[t] = Mt
                    per_t = {t: wide_parts([gs[t][0], gs[t][1], Mfull[t]], qkv) for t in L}
                    for pi in range(len(per_t[L[0]])):
                        data = {t: tuple(per_t[t][pi]) + (cs[t],) for t in L}
                        r_, c_ = data[L[0]][0].shape
                        sec = run_part_inside(data, L, max(r_, c_), xb.kind_of(nme) + xb.pieces(gs[L[0]][0], qkv)[pi][0], nme + xb.pieces(gs[L[0]][0], qkv)[pi][0],
                                              w, key_e0, dev, CANDS1, ALPHAS1, tot, cross)
                        print(f"[p{proc}]   P1 {nme}#{pi} {r_}x{c_}: {sec:.1f} s", flush=True)
                    del per_t, Mfull
                else:
                    M0 = mom[nme].to(dev).float()
                    per_t = {t: wide_parts([gs[t][0], gs[t][1]], qkv) for t in L}
                    M0p = wide_parts([gs[L[0]][0], M0], qkv)
                    for pi in range(len(per_t[L[0]])):
                        seq = {t: tuple(per_t[t][pi]) for t in L}
                        r_, c_ = seq[L[0]][0].shape
                        suffix = xb.pieces(gs[L[0]][0], qkv)[pi][0]
                        sec, _ = replay_part(xc, seq, cs, M0p[pi][1], L, max(r_, c_), xb.kind_of(nme) + suffix, nme, pi, w, dev,
                                          CONFIGS2, acc_s, acc_g, acc_k)
                        print(f"[p{proc}]   P2 {nme}#{pi} {r_}x{c_}: {sec:.1f} s", flush=True)
                    del per_t, M0p
                del gs
                torch.cuda.empty_cache()
            del raw, mom
        if part == 1:
            xb.write_csv(os.path.join(out_dir, f"inside_tot_e{w}_p{proc}.csv"), ["eval0", "t", "kind", "cand", "alpha"] + TOT_FIELDS,
                         [list(k) + v for k, v in sorted(tot.items())])
            xb.write_csv(os.path.join(out_dir, f"inside_cross_e{w}_p{proc}.csv"), ["eval0", "t", "kind", "pair", "alpha"] + CROSS_FIELDS,
                         [list(k) + v for k, v in sorted(cross.items())])
        else:
            xb.write_csv(os.path.join(out_dir, f"replay_steps_w{w}_p{proc}.csv"), ["w0", "t", "ic", "config"] + STEP_FIELDS,
                         [list(k) + v for k, v in sorted(acc_s.items())])
            xb.write_csv(os.path.join(out_dir, f"replay_signal_w{w}_p{proc}.csv"), ["w0", "t", "ic"] + SIG_FIELDS,
                         [list(k) + v for k, v in sorted(acc_g.items())])
            xb.write_csv(os.path.join(out_dir, f"replay_kinds_w{w}_p{proc}.csv"), ["w0", "config", "phase", "kind"] + KIND_FIELDS,
                         [list(k) + v for k, v in sorted(acc_k.items())])
        print(f"[p{proc}] part {part} window {w} written ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
