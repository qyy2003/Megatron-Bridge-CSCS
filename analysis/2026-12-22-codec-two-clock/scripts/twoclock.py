"""Two clocks for codec B: does B need its basis, and can the bulk run on a slower clock? GPU job in the container:

    TRACE_DIR=... STATS_DIR=... OUT=<dir> WINDOWS=1000,450 NPROC=8 CONFIG_SET=<a|t1|t5|x1|x5|all> \
        TEST=analysis/2026-12-22-codec-two-clock/scripts/twoclock.py SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch

Replay as capscale.py (2026-12-15 folder; imported with codec_detail): the in-loop module xdc_codec.py loaded by path
(sha256 checked) and driven from outside, all shared state from decoded data, two exact warm-up steps, `cur` basis,
open loop along the recorded gradients, bf16 messages, windows 1000 and 450, all 122 parts, 46 replayed steps (coded
steps ic 0..43). All new schemes live here; the patch is not touched. Everything coded "as B" keeps the module's dither
key make_gen(dev, "xdc", t, name, pidx, d), d = datacenter 0 / 1. Configurations (label; per datacenter d gradient
A_d, EF residual r_d, H = coefficients whose rank bin is in the head, alpha = 1.414):
- R0: scheme B + EF = capscale.replay_cap at k = 1, "ef" (same arithmetic);
- A1 `E:a<alpha>`: uniform entrywise quantizer (scheme E) + EF, alpha 0.707 ... 2.83; no basis, caps, gains;
- A2 `A2:m<mult>`: head (bins 0, 1) coded as B, the remainder R = inv(C ~H) entrywise with one dithered step
  sR = mult sqrt(12 mean_{b>=2, value-weighted} nu2_b) (key "xdc-rem"), decoded remainder projected back:
  C_hat = where(H, C_head_hat, fwd(R_hat)); EF;
- T `T:k<k>:h<1|5>:<burst|hold>`: two clocks. Non-send steps send the head only and add the bulk inv(C ~H) to an
  accumulator acc_d in entry space; every k-th coded step ((ic + 1) % k == 0) sends Y = X + acc_d as B (head steps
  from rms X, bulk steps from rms Y). burst applies each message when it arrives; hold applies the decoded bulk sum
  / k in the send step and the k - 1 steps after it. Bulk noise caps from the D of the last send step (accumulated
  quantity), times k / n_Dsend;
- Tx `Tx:...`: as T, but the bulk is sent unquantized on send steps (head bits only): the cost of the slow clock alone.
Config sets (env CONFIG_SET): a = R0 + A1 x 5 + A2 x 3; t1 / t5 = R0 + T(k in 2, 4, 8; h = 1% / 5%; burst, hold);
x1 / x5 = R0 + Tx likewise; all = all 33 (smoke). Outputs twoclock_{steps,kinds}_<set>_w<w>_p<sub>.csv with capscale's
fields (eG2 / E2 of the APPLIED gradient, q2 of the coded input) + acc2, send, bits_rem and per rank bin: bits, cap
share (coded bins only), and in the basis of the TRUE N of the step |fwd(N_hat - N*)|^2, |fwd(G_hat - G)|^2, |N*|^2, |G|^2.
Process layout and device mapping as capscale; CSVs rewritten after every matrix.
"""

import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-15-codec-basis-predictor", "scripts"))
import capscale  # noqa: E402
import codec_detail as cd  # noqa: E402
from codec_detail import MU, NB, bb, ns, s64, xb  # noqa: E402

A14 = capscale.A14
ALPHAS_E = tuple(xb.ALPHAS[5:10])  # 0.707, 1, 1.414, 2, 2.83
A2_MULTS = (("A2:m0.707", xb.ALPHAS[5]), ("A2:m1", xb.ALPHAS[6]), ("A2:m1.414", xb.ALPHAS[7]))
HB = {1: 1, 5: 3}  # h = 1%: bins 0, 1 ("rank 1", "to 1%"); h = 5%: bins 0..3
KS = (2, 4, 8)
MODES = ("burst", "hold")
SS_FROM = cd.SS_FROM


def tlabel(fam, k, h, mode):
    return f"{fam}:k{k}:h{h}:{mode}"


# configuration = (label, family, alpha or multiplier, k, head bin hb (head = bins <= hb) or None, mode or None)
R0 = ("R0", "R0", A14, 1, None, None)
CFG_A1 = tuple((f"E:a{a:.3g}", "E", a, 1, None, None) for a in ALPHAS_E)
CFG_A2 = tuple((lab, "A2", mlt, 1, 1, None) for lab, mlt in A2_MULTS)


def cfg_t(fam, h, ks=KS):
    return tuple((tlabel(fam, k, h, md), fam, A14, k, HB[h], md) for k in ks for md in MODES)


SETS = {"a": (R0,) + CFG_A1 + CFG_A2, "t1": (R0,) + cfg_t("T", 1), "t5": (R0,) + cfg_t("T", 5), "x1": (R0,) + cfg_t("Tx", 1),
        "x5": (R0,) + cfg_t("Tx", 5)}
SETS["all"] = (R0,) + CFG_A1 + CFG_A2 + cfg_t("T", 1) + cfg_t("T", 5) + cfg_t("Tx", 1) + cfg_t("Tx", 5)
assert len(SETS["all"]) == 33 and len({c[0] for c in SETS["all"]}) == 33

STEP_SCAL = list(capscale.STEP_SCAL)
STEP_EXTRA = ["acc2", "send", "bits_rem"]
BIN_GROUPS = ("bitsb", "capc", "capv", "nbin", "vals", "eNb", "eGb", "N2b", "G2b")
STEP_FIELDS = STEP_SCAL + STEP_EXTRA + [f"{g}{b}" for g in BIN_GROUPS for b in range(NB)]
KIND_FIELDS = ["parts", "steps", "values", "bits", "eG2", "G2", "eps2", "A2", "dN2", "eO2", "O2", "dn2", "eO1", "O1_2", "dn1", "q2",
               "acc2", "S2", "Sn"]
KIND_SUM = KIND_FIELDS[2:17]  # summed over coded steps: values ... acc2
FIDX = {f: i for i, f in enumerate(STEP_FIELDS)}
KIDX = {f: i for i, f in enumerate(KIND_FIELDS)}


# ------------------------------------------------------------------------------------------
# encoders (one datacenter, one step)
# ------------------------------------------------------------------------------------------

def _rnd(x, bf16):
    return x.bfloat16().float() if bf16 else x


def _rms(xc, X):
    """rms as encode_b computes it."""
    return xc.s64(X).div(X.numel()).sqrt().float()


def _qint(q):
    """The symbols as _Part.encode keeps them (int32, non-finite -> 0)."""
    return torch.nan_to_num(q, nan=0.0, posinf=0.0, neginf=0.0).to(torch.int32)


def _capvec(stp, cap):
    return ((stp == cap) & (cap > 0)).double()


def binsum_det(P, bmasks):
    """Per-bin sums with a fixed summation order. cd.binsum is torch.bincount with weights, which is not deterministic
    on CUDA: two bitwise equal inputs gave different last digits (smoke 5688864, self-test 2)."""
    Pd = P.double()
    return torch.stack([Pd[bm].sum() for bm in bmasks])


def enc_r0(xc, p, X, gen, bmap, ones, bf16, keep):
    """Scheme B through the module (_Part.encode / bits), as capscale.replay_cap."""
    Ah = _rnd(p.encode(X, "B", A14, gen), bf16)
    bits = p.bits("B")
    stp = p.steps.clone()
    capv = _capvec(p.steps, p.cap)
    ent = cd.entropy_per_bin(p.q, bmap)
    o = dict(Ah=Ah, inp=X, bits=bits, bb=[e + xc.SIDE for e in ent], rem=0.0, st=stp, cap=capv, coded=ones)
    if keep:
        o["q"] = p.q.clone()
    return o


def enc_e(xc, p, X, alpha, gen, zeros, bf16):
    """Scheme E (uniform, entrywise) through the module."""
    Ah = _rnd(p.encode(X, "E", alpha, gen), bf16)
    bits = p.bits("E")
    return dict(Ah=Ah, inp=X, bits=bits, bb=[0.0] * NB, rem=bits, st=None, cap=zeros, coded=zeros)


def enc_a2(xc, p, X, mult, gen, gen_rem, bmap, nv, hd, bf16, keep):
    """Peel: head (bins 0, 1) as B, remainder entrywise with one dithered step, decoder projection."""
    H, nHf, hbm = hd["H"], hd["nHf"], hd["hbm"]
    C = p.basis.fwd(X)
    stp = xc.b_steps(A14, _rms(xc, X), p.gains, p.gbar, p.cap)
    Ch, qh = xc.quantize(C, stp[bmap], gen)
    R = p.basis.inv(C * nHf)
    nvr = nv * (~hbm).double()
    sR = (mult * torch.sqrt((12.0 * p.nu2 * nvr).sum() / nvr.sum())).float().reshape(1).clamp_min(1e-30)
    Rh, qR = xc.quantize(R, sR, gen_rem)
    raw = p.basis.inv(torch.where(H, Ch, p.basis.fwd(Rh)))
    Ah = _rnd(torch.where(torch.isfinite(raw), raw, X), bf16)
    qhi, qRi = _qint(qh), _qint(qR)
    ent = cd.entropy_per_bin(qhi, bmap)
    rem = xc.entropy_bits(qRi) + xc.SIDE
    bbins = [ent[b] + xc.SIDE if b <= 1 else 0.0 for b in range(NB)]
    o = dict(Ah=Ah, inp=X, bits=bbins[0] + bbins[1] + rem, bb=bbins, rem=rem, st=stp, sR=sR, cap=_capvec(stp, p.cap), coded=hbm.double())
    if keep:
        o.update(q=qhi, qR=qRi, Ch=Ch)
    return o


def enc_t(xc, p, X, acc, send, fam, mode, gen, bmap, hd, hb, ones, bf16, keep):
    """Two clocks. Non-send: head of X as B, bulk to the accumulator. Send: Y = X + acc as B (Tx: bulk unquantized)."""
    H, Hf, nHf, hbm = hd["H"], hd["Hf"], hd["nHf"], hd["hbm"]
    stX = xc.b_steps(A14, _rms(xc, X), p.gains, p.gbar, p.cap)
    if not send:
        C = p.basis.fwd(X)
        Ch, q = xc.quantize(C, stX[bmap], gen)
        bulk = p.basis.inv(C * nHf)
        inp = X - bulk
        raw = p.basis.inv(Ch * Hf)
        Ah = _rnd(torch.where(torch.isfinite(raw), raw, inp), bf16)
        qi = _qint(q)
        ent = cd.entropy_per_bin(qi, bmap)
        bbins = [ent[b] + xc.SIDE if b <= hb else 0.0 for b in range(NB)]
        o = dict(Ah=Ah, inp=inp, bulk=bulk, head=Ah, bulkm=None, bits=sum(bbins), bb=bbins, st=stX, cap=_capvec(stX, p.cap),
                 coded=hbm.double())
    else:
        if acc is None:  # nothing accumulated (k = 1): Y = X, bitwise R0
            Y, stp = X, stX
        else:
            Y = X + acc
            stp = torch.where(hbm, stX, xc.b_steps(A14, _rms(xc, Y), p.gains, p.gbar, p.cap))
        Cy = p.basis.fwd(Y)
        Ch, q = xc.quantize(Cy, stp[bmap], gen)
        Chat = torch.where(H, Ch, Cy) if fam == "Tx" else Ch
        if mode == "hold":
            rh, rb = p.basis.inv(Chat * Hf), p.basis.inv(Chat * nHf)
            head = _rnd(torch.where(torch.isfinite(rh), rh, torch.zeros_like(rh)), bf16)
            bulkm = _rnd(torch.where(torch.isfinite(rb), rb, torch.zeros_like(rb)), bf16)
            Ah = head + bulkm
        else:
            raw = p.basis.inv(Chat)
            Ah = _rnd(torch.where(torch.isfinite(raw), raw, Y), bf16)
            head = bulkm = None
        qi = _qint(q)
        ent = cd.entropy_per_bin(qi, bmap)
        if fam == "T":
            bits = xc.entropy_bits(qi, bmap, NB) + xc.SIDE * NB  # = _Part.bits("B")
            bbins = [e + xc.SIDE for e in ent]
            coded = ones
        else:
            bbins = [ent[b] + xc.SIDE if b <= hb else 0.0 for b in range(NB)]
            bits = sum(bbins)
            coded = hbm.double()
        o = dict(Ah=Ah, inp=Y, head=head, bulkm=bulkm, bits=bits, bb=bbins, st=stp, cap=_capvec(stp, p.cap), coded=coded)
    o["rem"] = 0.0
    if keep:
        o.update(q=qi, Ch=Ch)
    return o


def decode_msg(xc, kind, basis, bmap, q, st, key, dev, mode="burst", hmask=None, qR=None, sR=None, bf16=True):
    """Rebuild a message ONLY from what is transmitted (symbols q, side-info steps st per bin; A2: remainder symbols qR
    and step sR) and what both datacenters share (basis, bin map, head mask, send flag via kind, dither seed
    key = (t, name, pidx, d)). kind: 'B' (R0, T on a send step), 'head' (T on a non-send step), 'A2'.
    Returns the message; T hold on a send step: (head, bulk)."""
    u = torch.rand(q.shape, generator=xc.make_gen(dev, "xdc", *key), device=dev, dtype=torch.float32) - 0.5
    Ch = (q.float() - u) * st[bmap]
    if kind == "A2":
        uR = torch.rand(qR.shape, generator=xc.make_gen(dev, "xdc-rem", *key), device=dev, dtype=torch.float32) - 0.5
        Rh = (qR.float() - uR) * sR
        return _rnd(basis.inv(torch.where(hmask, Ch, basis.fwd(Rh))), bf16)
    if kind == "head":
        return _rnd(basis.inv(Ch * hmask.float()), bf16)
    if mode == "hold":
        return _rnd(basis.inv(Ch * hmask.float()), bf16), _rnd(basis.inv(Ch * (~hmask).float()), bf16)
    return _rnd(basis.inv(Ch), bf16)


# ------------------------------------------------------------------------------------------
# shared state
# ------------------------------------------------------------------------------------------

class _TState(cd._State):
    def __init__(self, xc, m, n, kind, pidx, M0, dev, track=False):
        super().__init__(xc, m, n, kind, pidx, M0, True, dev)
        self.SE = None  # not used here
        self.acc = [None, None]  # bulk accumulated since the last send (entry space), per datacenter
        self.D_send, self.n_Dsend, self.dvar_send, self.prev_send_st2 = None, 1, None, None
        self.Hb, self.left = None, 0  # hold: decoded bulk sum of the last send, steps it is still applied
        self.track = track
        if track:  # telescoping sums (self-test)
            z = lambda: torch.zeros(m, n, dtype=torch.float64, device=dev)  # noqa: E731
            self.SAh, self.SA, self.SG, self.SM = [z(), z()], [z(), z()], z(), z()


def update_two(xc, p, Nb, D, dvar, D_send, dvar_send, fac, hbm, Nprev, k, gen, measure):
    """update_state_cand with two noise estimates: head bins from D (dvar), bulk bins from D_send (dvar_send) on the
    new basis times fac = k / n_Dsend. D_send None: the bulk estimate comes from D too (send / exact step; dvar then
    carries the send's dither variance in the bulk bins)."""
    p.basis.copy_(xc.Basis.build(Nb))
    bmap = p.bmap()
    _, nu2_t = xc.noise_caps(D.contiguous(), p.basis, bmap, p.nvals, dvar)
    if D_send is None:
        nu2_b = nu2_t
    else:
        _, nu2_b = xc.noise_caps(D_send.contiguous(), p.basis, bmap, p.nvals, dvar_send)
    nu2 = torch.where(hbm, nu2_t, nu2_b * fac)
    p.cap.copy_((12.0 * nu2).sqrt().float())
    p.nu2.copy_(nu2)
    if measure:
        gains, gbar = xc.measure_gains(Nprev, k, p.basis, bmap, p.nvals, nu2, gen)
        p.gains.copy_(gains)
        p.gbar.copy_(gbar)


# ------------------------------------------------------------------------------------------
# replay
# ------------------------------------------------------------------------------------------

def replay_two(xc, seq, cs, M0, steps, scale2, kind, name, pidx, w0, dev, configs, acc_step, acc_kind, bf16=True, probe=None, track=False):
    """capscale.replay_cap's loop for the configurations above. probe(cf, key, ic, send, p, outs, hd, bmap) is called
    after every coded step's encoding, before the state update (self-test). Returns (seconds, states)."""
    t_start = time.time()
    m, n = seq[steps[0]][0].shape
    st = {cf[0]: _TState(xc, m, n, kind, pidx, M0, dev, track) for cf in configs}
    p0 = st[configs[0][0]].p
    nvals = p0.nvals
    nv = torch.tensor(nvals, dtype=torch.float64, device=dev)
    valid = (nv > 0).double()
    bmap = p0.bmap()
    bmasks = [bmap == b for b in range(NB)]
    ones = torch.ones(NB, dtype=torch.float64, device=dev)
    zeros = torch.zeros(NB, dtype=torch.float64, device=dev)
    heads = {}
    for hb in sorted({cf[4] for cf in configs if cf[4] is not None}):
        H = bmap <= hb
        heads[hb] = dict(H=H, Hf=H.float(), nHf=(~H).float(), hbm=torch.arange(NB, device=dev) <= hb)
    rem_ok = sum(nvals[2:]) > 0  # A2 needs coefficients in bins >= 2, else plain B
    keep = probe is not None
    Mst = M0.clone()
    kacc = {(cf[0], ph): [0.0] * len(KIND_FIELDS) for cf in configs for ph in ("all", "ss")}
    for i, t in enumerate(steps):
        A, B = seq[t]
        c = cs[t]
        G = (A + B) / 2
        cG = c * G
        Mst_next = torch.lerp(Mst, cG, 1 - MU)
        Nst = torch.lerp(cG, Mst_next, MU)
        exact = i < 2
        ic = i - 2
        if not exact:
            Ost = ns(Nst)
            O2 = s64(Ost)
            dn2 = 0.0
            for X in (A, B):
                cX = c * X
                dn2 += s64(ns(torch.lerp(cX, torch.lerp(Mst, cX, 1 - MU), MU)) - Ost) / 2
            ss = ic >= SS_FROM
            Bst = xc.Basis.build(Nst)  # basis of the TRUE N of the step (per-bin errors), shared by all configurations
            Cn, Cg = Bst.fwd(Nst), Bst.fwd(G)
            sig = torch.stack([binsum_det(Cn * Cn, bmasks), binsum_det(Cg * Cg, bmasks)]).tolist()
            del Cn, Cg
        for cf in configs:
            lab, fam, alpha, k, hb, mode = cf
            s = st[lab]
            p = s.p
            hd = heads.get(hb)
            send = True
            if exact:
                AhA, AhB = A, B
                Ghat = Gm = G
            else:
                send = fam not in ("T", "Tx") or (ic + 1) % k == 0
                Xs = (A + s.eps[0], B + s.eps[1])
                gens = [xc.make_gen(dev, "xdc", t, name, pidx, d) for d in (0, 1)]
                if fam == "R0" or (fam == "A2" and not rem_ok):
                    outs = [enc_r0(xc, p, Xs[d], gens[d], bmap, ones, bf16, keep) for d in (0, 1)]
                elif fam == "E":
                    outs = [enc_e(xc, p, Xs[d], alpha, gens[d], zeros, bf16) for d in (0, 1)]
                elif fam == "A2":
                    outs = [enc_a2(xc, p, Xs[d], alpha, gens[d], xc.make_gen(dev, "xdc-rem", t, name, pidx, d), bmap, nv, hd, bf16, keep)
                            for d in (0, 1)]
                else:
                    outs = [enc_t(xc, p, Xs[d], s.acc[d], send, fam, mode, gens[d], bmap, hd, hb, ones, bf16, keep) for d in (0, 1)]
                for d in (0, 1):
                    s.eps[d] = outs[d]["inp"] - outs[d]["Ah"]
                    if fam in ("T", "Tx"):
                        s.acc[d] = None if send else (outs[d]["bulk"] if s.acc[d] is None else s.acc[d] + outs[d]["bulk"])
                AhA, AhB = outs[0]["Ah"], outs[1]["Ah"]
                Gm = (AhA + AhB) / 2
                if bf16:
                    Gm = Gm.bfloat16().float()
                if mode == "hold":
                    hm = (outs[0]["head"] + outs[1]["head"]) / 2
                    if send:
                        s.Hb = (outs[0]["bulkm"] + outs[1]["bulkm"]) / 2
                        s.left = k
                    Ghat = hm + s.Hb / k if s.left > 0 else hm
                    if bf16:
                        Ghat = Ghat.bfloat16().float()
                    s.left = max(s.left - 1, 0)
                else:
                    Ghat = Gm
            ghat = c * Ghat
            Mh_next = torch.lerp(s.Mh, ghat, 1 - MU)
            Nh = torch.lerp(ghat, Mh_next, MU)
            if not exact:
                Oh = ns(Nh)
                O1 = ns(torch.lerp(cG, torch.lerp(s.Mh, cG, 1 - MU), MU))
                dn1 = 0.0
                for X in (A, B):
                    cX = c * X
                    dn1 += s64(ns(torch.lerp(cX, torch.lerp(s.Mh, cX, 1 - MU), MU)) - O1) / 2
                E = Ghat - G
                qv = ((AhA - outs[0]["inp"]) + (AhB - outs[1]["inp"])) / 2
                dN = Nh - Nst
                acc2 = sum(s64(x) for x in s.acc if x is not None)
                a = acc_step[(w0, t, ic, lab)]
                vals = dict(parts=1, values=m * n, bits=(outs[0]["bits"] + outs[1]["bits"]) / 2, eG2=s64(E), G2=s64(G),
                            eps2=s64(s.eps[0]) + s64(s.eps[1]), A2=s64(A) + s64(B), dM2=s64(s.Mh - Mst), M2=s64(Mst), dN2=s64(dN),
                            N2=s64(Nst), eO2=scale2 * s64(Oh - Ost), O2=scale2 * O2, dn2=scale2 * dn2, eO1=scale2 * s64(Oh - O1),
                            O1_2=scale2 * s64(O1), dn1=scale2 * dn1, q2=c * c * s64(qv), E2=s64(E), acc2=acc2,
                            send=1.0 if send else 0.0, bits_rem=(outs[0]["rem"] + outs[1]["rem"]) / 2)
                for key, v in vals.items():
                    a[FIDX[key]] += v
                cm = outs[0]["coded"]
                capm = outs[0]["cap"] + outs[1]["cap"]
                CdN, CdG = Bst.fwd(dN), Bst.fwd(E)
                rows = torch.stack([capm / 2 * valid * cm, nv * capm / 2 * cm, valid * cm, nv * cm, binsum_det(CdN * CdN, bmasks),
                                    binsum_det(CdG * CdG, bmasks)]).tolist()
                for b in range(NB):
                    a[FIDX[f"bitsb{b}"]] += (outs[0]["bb"][b] + outs[1]["bb"][b]) / 2
                    for gi, grp in enumerate(("capc", "capv", "nbin", "vals", "eNb", "eGb")):
                        a[FIDX[f"{grp}{b}"]] += rows[gi][b]
                    a[FIDX[f"N2b{b}"]] += sig[0][b]
                    a[FIDX[f"G2b{b}"]] += sig[1][b]
                for phase in ("all", "ss") if ss else ("all",):
                    ka = kacc[(lab, phase)]
                    for key in KIND_SUM:
                        ka[KIDX[key]] += vals[key]
                    ka[1] += 1
                s.S += Oh - Ost
                if track:
                    for d, Xd in enumerate((A, B)):
                        s.SAh[d] += outs[d]["Ah"].double()
                        s.SA[d] += Xd.double()
                    s.SG += Ghat.double()
                    s.SM += ((AhA + AhB) / 2).double()
                if probe is not None:
                    probe(cf, (t, name, pidx), ic, send, p, outs, hd, bmap)
                del Oh, O1, qv, dN, CdN, CdG
            # ---- shared state for the next exchange (decoded data only) ----
            if fam != "E":
                measure = exact or (s.n_coded % cd.GAIN_EVERY == 0)
                Nb = (MU * MU) * Mh_next + (1 - MU * MU) * ghat
                gen_g = xc.make_gen(dev, "gain", t, name, pidx)
                if fam in ("T", "Tx"):
                    hbm = hd["hbm"]
                    D = AhA - Gm  # = R0's AhA - Ghat in burst mode
                    if exact:
                        s.D_send, s.n_Dsend, s.dvar_send = D, 1, zeros
                        update_two(xc, p, Nb, D, zeros, None, None, k / s.n_Dsend, hbm, Nh, (1 - MU * MU) * c, gen_g, measure)
                    else:
                        st2 = outs[0]["st"].double() ** 2 + outs[1]["st"].double() ** 2
                        dvar = st2 / 48.0
                        if s.prev_st2 is not None:
                            dvar = dvar + s.prev_st2 / 48.0
                        s.prev_st2 = st2.clone()
                        if send:
                            st2s = st2 if fam == "T" else torch.where(hbm, st2, zeros)  # Tx: bulk sent unquantized
                            dvs = st2s / 48.0
                            if s.prev_send_st2 is not None:
                                dvs = dvs + s.prev_send_st2 / 48.0
                            s.prev_send_st2 = st2s.clone()
                            s.D_send, s.n_Dsend, s.dvar_send = D, k, dvs
                            update_two(xc, p, Nb, D, torch.where(hbm, dvar, dvs), None, None, k / s.n_Dsend, hbm, Nh, (1 - MU * MU) * c,
                                       gen_g, measure)
                        else:
                            update_two(xc, p, Nb, D, dvar, s.D_send, s.dvar_send, k / s.n_Dsend, hbm, Nh, (1 - MU * MU) * c, gen_g,
                                       measure)
                else:  # R0, A2: capscale's update (cd.update_state_cand)
                    if exact:
                        dvar = torch.zeros(NB, dtype=torch.float64, device=dev)
                    else:
                        st2 = outs[0]["st"].double() ** 2 + outs[1]["st"].double() ** 2
                        if fam == "A2" and rem_ok:
                            st2 = torch.where(hd["hbm"], st2, outs[0]["sR"].double() ** 2 + outs[1]["sR"].double() ** 2)
                        dvar = st2 / 48.0
                        if s.prev_st2 is not None:
                            dvar = dvar + s.prev_st2 / 48.0
                        s.prev_st2 = st2.clone()
                    cd.update_state_cand(xc, p, Nb, AhA - Ghat, dvar, Nh, (1 - MU * MU) * c, gen_g, measure)
            s.Mh = Mh_next
            if not exact:
                s.n_coded += 1
        Mst = Mst_next
    for cf in configs:
        lab = cf[0]
        kacc[(lab, "all")][KIDX["S2"]] += scale2 * s64(st[lab].S)
        kacc[(lab, "all")][KIDX["Sn"]] += st[lab].n_coded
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
# Self-test
# ------------------------------------------------------------------------------------------

def selftest_twoclock(dev):
    fails = []

    def check(nm, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  [twoclock] {nm}  {detail}", flush=True)
        if not ok:
            fails.append(nm)

    xc, sha = cd.load_xc()
    check("in-loop module = patch xdc-codec (sha256)", sha == cd.XDC_SHA256, sha[:16])

    def window(m, n, nsteps, seed):
        T = list(range(100, 100 + nsteps))
        syn = bb.synthetic(dev, m, n, T, lambda t: 1.0, seed)
        return T, {t: (syn[t][0], syn[t][1]) for t in T}, {t: 1.0 for t in T}, syn[T[0]][2], n

    W1 = window(40, 128, 40, 7)  # capscale's self-test window (bins 1, 2 empty)
    W2 = window(160, 256, 16, 11)  # every bin populated

    def run(configs, W=W1, nsteps=None, bf16=True, probe=None, track=False):
        T, seq, cs, M0, n = W
        acc_s, acc_k = defaultdict(lambda: [0.0] * len(STEP_FIELDS)), defaultdict(lambda: [0.0] * len(KIND_FIELDS))
        _, sts = replay_two(xc, seq, cs, M0, T[:nsteps] if nsteps else T, n, "syn", "syn", 0, 0, dev, configs, acc_s, acc_k, bf16=bf16,
                            probe=probe, track=track)
        return acc_s, acc_k, sts

    def pool(acc, lab, fld):
        return sum(v[FIDX[fld]] for (w, t, ic, lb), v in acc.items() if lb == lab)

    # (1) R0 through this replay = capscale.replay_cap(k = 1, "ef"), bitwise, every step and every field in common
    acc_c = defaultdict(lambda: [0.0] * len(capscale.STEP_FIELDS))
    acc_ck = defaultdict(lambda: [0.0] * len(capscale.KIND_FIELDS))
    T1, seq1, cs1, M01, n1 = W1
    capscale.replay_cap(xc, seq1, cs1, M01, T1, n1, "syn", "syn", 0, 0, dev, ((capscale.REG_LABEL, A14, 1.0, "ef"),), acc_c, acc_ck)
    acc_s, acc_k, _ = run((R0,))
    common = [f for f in capscale.STEP_FIELDS if f in FIDX]
    kcommon = [f for f in capscale.KIND_FIELDS if f in KIDX]
    same, nval = len(acc_s) == len(acc_c) == len(T1) - 2, 0
    for (w, t, ic, lb), v in acc_s.items():
        ref = acc_c[(w, t, ic, capscale.REG_LABEL)]
        for f in common:
            nval += 1
            same &= v[FIDX[f]] == ref[capscale.STEP_FIELDS.index(f)]
    for (w, lb, ph, kd), v in acc_k.items():
        ref = acc_ck[(w, capscale.REG_LABEL, ph, kd)]
        for f in kcommon:
            nval += 1
            same &= v[KIDX[f]] == ref[capscale.KIND_FIELDS.index(f)]
    check("R0 = capscale.replay_cap(k 1, ef) bitwise (all steps, step and kind fields in common)",
          same and nval == 38 * len(common) + 2 * len(kcommon), f"{nval} values")

    # (2) T(k = 1, h 1% / 5%, burst) = R0 bitwise through the two-clock code path, all fields, two windows
    cfg1 = tuple((tlabel("T", 1, h, "burst"), "T", A14, 1, HB[h], "burst") for h in (1, 5))
    for wn, W in (("40x128", W1), ("160x256", W2)):
        acc_s, acc_k, _ = run((R0,) + cfg1, W=W)
        ok, nval, bad = True, 0, {}
        for (w, t, ic, lb), v in acc_s.items():
            if lb == "R0":
                continue
            ref = acc_s[(w, t, ic, "R0")]
            nval += len(v)
            ok &= v == ref
            for f, x, y in zip(STEP_FIELDS, v, ref):
                if x != y:
                    bad[f] = max(bad.get(f, 0.0), abs(x - y) / max(abs(y), 1e-300))
        for (w, lb, ph, kd), v in acc_k.items():
            if lb != "R0":
                ref = acc_k[(w, "R0", ph, kd)]
                nval += len(v)
                ok &= v == ref
                for f, x, y in zip(KIND_FIELDS, v, ref):
                    if x != y:
                        bad["kind:" + f] = max(bad.get("kind:" + f, 0.0), abs(x - y) / max(abs(y), 1e-300))
        if bad:
            print("      differing fields (max rel.): " + " ".join(f"{f}={r:.1e}" for f, r in sorted(bad.items())), flush=True)
        nexp = 2 * ((len(W[0]) - 2) * len(STEP_FIELDS) + (2 if len(W[0]) - 2 > SS_FROM else 1) * len(KIND_FIELDS))
        check(f"T(k 1, burst, h 1% and 5%) = R0 bitwise, window {wn} (all step and kind fields)", ok and nval == nexp, f"{nval} values")

    # (3)-(6): every configuration with telescoping sums, the decoder and the bulk-leak probes
    dec = dict(n=0, bad=0, sums=0, sums_bad=0)
    leak = defaultdict(float)

    def probe(cf, key, ic, send, p, outs, hd, bmap):
        lab, fam, alpha, k, hb, mode = cf
        if fam in ("R0", "A2", "T"):
            kinds = "B" if (fam == "R0" or (fam == "T" and send)) else ("head" if fam == "T" else "A2")
            hold = fam == "T" and send and mode == "hold"
            got, want = [], []
            for d in (0, 1):
                o = outs[d]
                q = o["q"] if kinds == "B" else torch.where(hd["H"], o["q"], torch.zeros_like(o["q"]))  # only transmitted symbols
                r = decode_msg(xc, kinds, p.basis, bmap, q, o["st"], key + (d,), dev, mode="hold" if hold else "burst",
                               hmask=None if hd is None else hd["H"], qR=o.get("qR"), sR=o.get("sR"))
                got.append(r if isinstance(r, tuple) else (r,))
                want.append((o["head"], o["bulkm"]) if hold else (o["Ah"],))
                dec["n"] += 1
                dec["bad"] += not all(torch.equal(x, y) for x, y in zip(got[d], want[d]))
            for j in range(len(want[0])):  # sum at A (own + decoded B) = sum at B (decoded A + own)
                dec["sums"] += 1
                dec["sums_bad"] += not torch.equal(want[0][j] + got[1][j], got[0][j] + want[1][j])
        for d in (0, 1):
            o = outs[d]
            a2 = max(s64(o["Ah"]), 1e-300)
            if fam in ("T", "Tx") and not send:
                leak[("T non-send", lab)] = max(leak[("T non-send", lab)], s64(p.basis.fwd(o["Ah"]) * hd["nHf"]) / a2)
            if fam == "A2" and "Ch" in o:  # (not in the plain-B fallback of a part without bins >= 2)
                head = p.basis.inv(o["Ch"] * hd["Hf"])
                leak[("A2", lab)] = max(leak[("A2", lab)], s64(p.basis.fwd(o["Ah"] - head) * hd["Hf"]) / a2)

    acc_s, acc_k, sts = run(SETS["all"], probe=probe, track=True)
    # (3) telescoping per datacenter: sum_t Ah_d = sum_t A_d - r_d - acc_d
    worst, wlab = 0.0, ""
    for cf in SETS["all"]:
        s = sts[cf[0]]
        for d in (0, 1):
            rhs = s.SA[d] - s.eps[d].double() - (s.acc[d].double() if s.acc[d] is not None else 0.0)
            rel = math.sqrt(s64(s.SAh[d] - rhs) / max(s64(s.SA[d]), 1e-300))
            if rel > worst:
                worst, wlab = rel, cf[0]
    check("telescoping per datacenter, all 33 configurations (sum Ah = sum A - r - acc)", worst < 1e-3, f"worst rel. {worst:.1e} ({wlab})")
    hold_cfgs = tuple(cf for cf in SETS["all"] if cf[5] == "hold")
    _, _, sts_h = run(hold_cfgs, bf16=False, track=True)
    worst = 0.0
    for cf in hold_cfgs:
        s = sts_h[cf[0]]
        pend = s.Hb.double() * (s.left / cf[3]) if (s.Hb is not None and s.left > 0) else 0.0
        worst = max(worst, math.sqrt(s64(s.SG + pend - s.SM) / max(s64(s.SM), 1e-300)))
    check("hold: sum applied + pending held part = sum of mean messages (bf16 off)", worst < 1e-3, f"worst rel. {worst:.1e}")
    # (4) decoder from transmitted / shared data only
    check("decode_msg = encoder message bitwise (R0, A2, T burst, T hold head + bulk) and sum at A = sum at B",
          dec["n"] > 0 and dec["bad"] == 0 and dec["sums"] > 0 and dec["sums_bad"] == 0,
          f"{dec['n']} messages, {dec['bad']} differ; {dec['sums']} sums, {dec['sums_bad']} differ")
    # (5) no bulk in non-send messages; A2's projection leaves the head alone
    lt = max([v for (g, lb), v in leak.items() if g == "T non-send"] or [float("nan")])
    la = max([v for (g, lb), v in leak.items() if g == "A2"] or [float("nan")])
    check("T non-send: |fwd(Ah) ~H|^2 / |Ah|^2 < 1e-4; A2: |fwd(Ah - inv(Ch H)) H|^2 / |Ah|^2 < 1e-4", lt < 1e-4 and la < 1e-4,
          f"T {lt:.1e}, A2 {la:.1e}")
    # (6) sanity
    bpv = {cf[0]: pool(acc_s, cf[0], "bits") / pool(acc_s, cf[0], "values") for cf in SETS["all"]}
    ok, txt = True, []
    for h in (1, 5):  # T only: Tx sends head bits only, so its bits do not depend on k
        for md in MODES:
            v = [bpv[tlabel("T", k, h, md)] for k in KS]
            ok &= v[0] > v[1] > v[2]
            txt.append(f"h{h}{md[0]} " + "/".join(f"{x:.3f}" for x in v))
    check("bits/value of T fall with k (fixed h, mode; k 2/4/8)", ok, "; ".join(txt))
    v = [bpv[cf[0]] for cf in CFG_A1]
    check("A1 bits/value fall with alpha", all(x > y for x, y in zip(v, v[1:])), "/".join(f"{x:.3f}" for x in v))
    labs = {lb for (w, t, ic, lb) in acc_s}
    klabs = {lb for (w, lb, ph, kd) in acc_k}
    check("all 33 configurations run (and k = 1 above)", labs == klabs == {c[0] for c in SETS["all"]}, f"{len(labs)} configurations; "
          f"R0 {bpv['R0']:.3f} bits/value, A2:m1 {bpv['A2:m1']:.3f}")
    print("SELFTEST-TWOCLOCK " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace
# ------------------------------------------------------------------------------------------

def write_out(out_dir, cset, w, sub, acc_s, acc_k):
    xb.write_csv(os.path.join(out_dir, f"twoclock_steps_{cset}_w{w}_p{sub}.csv"), ["w0", "t", "ic", "config"] + STEP_FIELDS,
                 [list(k) + v for k, v in sorted(acc_s.items())])
    xb.write_csv(os.path.join(out_dir, f"twoclock_kinds_{cset}_w{w}_p{sub}.csv"), ["w0", "config", "phase", "kind"] + KIND_FIELDS,
                 [list(k) + v for k, v in sorted(acc_k.items())])


def main():
    cset = os.environ.get("CONFIG_SET", "all")
    labels = [x for x in os.environ.get("CONFIG_LABELS", "").split(",") if x]
    if labels:  # any subset of the 33 configurations under a free set name (debug-partition jobs of <= 30 min)
        by_label = {c[0]: c for c in SETS["all"]}
        if not cset.isalnum() or any(x not in by_label for x in labels):
            sys.exit(f"CONFIG_LABELS={labels!r}: unknown label, or CONFIG_SET={cset!r} is not alphanumeric")
        configs = tuple(by_label[x] for x in labels)
    elif cset not in SETS:
        sys.exit(f"CONFIG_SET={cset!r} not in {sorted(SETS)}")
    else:
        configs = SETS[cset]
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC", "1")))
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nwin = max(len([x for x in os.environ.get("WINDOWS", "1000,450").split(",") if x]), 1)
    g0 = max(nproc // nwin, 1)
    dev = f"cuda:{(proc % g0 + 2 * (proc // g0)) % ngpu}" if ngpu else "cpu"  # capscale's mapping (heavy + light slice per GPU)
    if ngpu:
        torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    if proc < max(ngpu, 1):  # the tests once per GPU
        if not cd.selftest_detail(dev) or not selftest_twoclock(dev):
            sys.exit(1)
        print(f"[p{proc}] self-tests {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    windows = [int(x) for x in os.environ.get("WINDOWS", "1000,450").split(",") if x]
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    replay_steps = int(os.environ.get("REPLAY_STEPS", "46"))
    g = max(nproc // len(windows), 1)
    if proc >= g * len(windows):
        print(f"[p{proc}] idle", flush=True)
        return
    w, sub = windows[proc // g], proc % g
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    xc, sha = cd.load_xc()
    assert sha == cd.XDC_SHA256
    L = list(range(w, w + 2 + replay_steps))
    assert all(t in g_files for t in L), f"missing gradient steps in {L}"
    assert w in m_files, f"no momentum at {w}"
    where, meta = cd.rank_layout(g_files, L[0])
    ranks0 = sorted({x[0] for x in where.values()})
    acc_s = defaultdict(lambda: [0.0] * len(STEP_FIELDS))
    acc_k = defaultdict(lambda: [0.0] * len(KIND_FIELDS))
    print(f"[p{proc}] CONFIG_SET={cset}: {len(configs)} configurations: {' '.join(c[0] for c in configs)}", flush=True)
    for rank0 in ranks0[sub::g]:
        names = sorted(nme for nme, x in where.items() if x[0] == rank0)
        if max_matrices:
            names = names[:max_matrices]
        raw = cd.load_raw(g_files, L, rank0, where[names[0]][1], names)
        mom = torch.load(m_files[w][rank0], map_location="cpu")["momentum"]
        print(f"[p{proc}] window {w} on {dev}: rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, load {time.time() - t0:.0f} s", flush=True)
        for nme in names:
            cs = {t: clip.get((t, nme), 1.0) for t in L}
            gs = {t: [x.to(dev).float() for x in raw[nme][t]] for t in L}
            qkv = meta.get(nme)
            M0 = mom[nme].to(dev).float()
            per_t = {t: cd.wide_parts([gs[t][0], gs[t][1]], qkv) for t in L}
            M0p = cd.wide_parts([gs[L[0]][0], M0], qkv)
            for pi in range(len(per_t[L[0]])):
                seq = {t: tuple(per_t[t][pi]) for t in L}
                r_, c_ = seq[L[0]][0].shape
                suffix = xb.pieces(gs[L[0]][0], qkv)[pi][0]
                sec, _ = replay_two(xc, seq, cs, M0p[pi][1], L, max(r_, c_), xb.kind_of(nme) + suffix, nme, pi, w, dev, configs, acc_s, acc_k)
                print(f"[p{proc}]   {nme}#{pi} {r_}x{c_}: {sec:.1f} s", flush=True)
            del per_t, M0p, gs
            torch.cuda.empty_cache()
            write_out(out_dir, cset, w, sub, acc_s, acc_k)
        del raw, mom
    write_out(out_dir, cset, w, sub, acc_s, acc_k)
    print(f"[p{proc}] window {w} written, DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
