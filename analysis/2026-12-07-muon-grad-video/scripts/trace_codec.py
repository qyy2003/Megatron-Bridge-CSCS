"""Coding bench: replay a trace window of Muon's cross-datacenter gradients through coders.

Needs torch (a job in the container, 4 GPUs = 4 processes, each takes a share of the matrices):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=analysis/.../data/codec \
        WINDOW=1000 TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_codec.py NPROC=4 \
        sbatch --job-name=mbcscs-gradcodec tests/run_dion_tests.sbatch

What is coded. In every step each datacenter i sends its own gradient x_i of every matrix; both
sides then use the mean of the decoded gradients, so their momenta stay identical (the sender uses
its own decoded gradient too). The bench replays the window for every coder: decoded mean,
momentum M' = mu M + (1 - mu) c g (c = the run's clip factor), and Muon's update, the
Newton-Schulz orthogonalization of mu M' + (1 - mu) c g (Q, K, V blocks separately).

Coders (name = parts joined by "+"):
  q<delta>      dithered uniform quantizer with step delta x rms(own gradient) (subtractive dither with a
                shared seed: the error is uniform, independent of x, variance step^2 / 12),
                then an entropy coder. Bits = empirical conditional entropy of the symbols given
                a context, plus 16 bits per used cell of the frequency tables, plus the side
                scalars. A range coder reaches this to within a fraction of a percent
                (CHECK_CODER=1 writes and decodes real bit streams for 200,000 symbols of one
                matrix per process and reports their length against the entropy).
  context of the entropy coder (all computed from what the receiver holds):
    ctx-none    one table per matrix
    ctx-rc      predicted variance = row x column energy profile of the previous step's decoded
                gradients (mixed with 5% of the flat profile)
    ctx-ema     per element, running mean (0.9) of the earlier decoded squares
    ctx-blk     previous step's decoded energy in 16 x 16 blocks of the matrix
    ctx-other   row x column profile of the receiver's own gradient of this step
    ctx-own     row x column profile of x itself, sent as side information ((m + n) x 16 bits)
  prediction of the values (the residual is coded; the step still refers to rms(x)):
    pred-mom    alpha x decoded momentum before the step (alpha by least squares, 32 bits)
    pred-last   beta x decoded mean of the previous step
    pred-other  lambda x the receiver's own gradient of this step. The sender does not know it:
                this is the rate of an ideal distributed (Wyner-Ziv) coder, a bound.
  transform (orthogonal, applied to the residual before quantization):
    t-svd       singular basis of the momentum (U^T x V), refreshed every 8 steps, from the
                reference momentum
    t-dct       2-D DCT over the row and column index (control: index order has no meaning)
  ef            error feedback: the sender adds its previous coding error before coding
  fixed-length and classic baselines (each also with +ef):
    sign        1 bit: sign(x) x mean|x|
    fix<b>      b-bit uniform quantizer with the Gaussian-optimal step, scale = rms(x)
    fix<b>rc    the same after dividing by the own row x column scale (sent: (m + n) x 16 bits)
    top<p>      the p largest entries (by share) in bf16, positions entropy-coded
    rank<f>     rank-(f x min(m, n)) approximation (randomized, 2 power iterations), factors in bf16

  half        yardstick, not a coder: both sides use datacenter 0's gradient alone, as if the other
              half of the batch had not been computed (the error is the sampling noise of the step)
  noise shaping (CODER_SET=3): the quantizer's step differs per value, with the same mean square
  as q<delta>, so the decoded gradient has the same mean squared error, spread differently:
    shape-rc    step ~ sqrt(row energy x column energy) of the coded matrix itself (profiles sent,
                (m + n) x 16 bits, mixed with 5% flat): the error is relative to the local scale
    shape-sv    with t-svd: step of coefficient (i, j) ~ s_i + s_j, the momentum's singular
                values (5% flat floor). To first order the orthogonalization divides an error in
                the (i, j) coefficient of its input by s_i + s_j, so this spreads the error of
                Muon's update evenly (the momentum stands in for the Nesterov input)
  top<r> (CODER_SET=4): the r largest singular directions of the coded matrix itself are sent
              as bf16 factors (r x (m + n) x 16 bits; randomized, 3 power iterations) and the
              quantizer codes the remainder, with the same step as q<delta> (delta x rms(x))
CODER_SET=2 runs a second list instead (the yardstick and combinations: t-svd at more step sizes
and with ef or pred-last, pred-last with ef); TAG=<suffix> is appended to the output file name so
that both passes can share a directory.

Output: <OUT>/codec_w<first>_p<process>.csv, one row per matrix and coder, with sums over the
scored steps (the first SKIP steps of the window are not scored):
    bits         total bits (both datacenters), values = number of values sent
    eg_num/den   |decoded mean - mean|^2 and |mean|^2
    em_num/den   |decoded momentum - momentum|^2 and |momentum|^2 after each scored step
    eo_num/den   |update(decoded) - update|^2 and |update|^2 at the steps where the update is
                 evaluated (every UPDATE_EVERY-th scored step)
    xx           |x|^2 summed over both datacenters (for errors relative to one gradient)
    ex           |decoded x - x'|^2, x' = what the sender coded (x, or x + carried error)
codec_summary.py pools the rows.
"""

import csv
import glob
import math
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import torch

MIX = 0.05
EMA_BETA = 0.9
SYM = 48  # symbols are clamped to [-SYM, SYM]; larger ones pay an escape code
NCTX = 48  # contexts: predicted std / step in half-octaves from 2^-12 to 2^12
BLOCK = 16
QUINTIC = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
           (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
FIX_STEP = {2: 0.996, 3: 0.586, 4: 0.335}  # Lloyd-Max uniform quantizers for a unit Gaussian


# ------------------------------------------------------------------------------------------
# Building blocks
# ------------------------------------------------------------------------------------------

def sum64(x):
    return float(x.sum(dtype=torch.float64))


def mixed(profile, mix=MIX):
    return (1.0 - mix) * profile / profile.mean().clamp_min(1e-30) + mix


def newton_schulz(x, steps=5):
    """The quintic iteration of emerging_optimizers.newton_schulz, in fp32."""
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


def muon_update(nesterov_input, qkv_split):
    """Orthogonalized update (without the shape scale, the same for both sides)."""
    if not qkv_split:
        return newton_schulz(nesterov_input)
    rows, cols = nesterov_input.shape
    dim = sum(qkv_split)
    groups = rows // dim
    parts = torch.split(nesterov_input.view(groups, dim, cols), qkv_split, dim=1)
    outs = [newton_schulz(p.reshape(-1, cols)).view(groups, -1, cols) for p in parts]
    return torch.cat(outs, dim=1).view(rows, cols)


_dct_cache = {}


def dct_matrix(n, dev):
    """Orthonormal DCT-II matrix [n, n]."""
    if (n, dev) not in _dct_cache:
        k = torch.arange(n, device=dev, dtype=torch.float64)[:, None]
        j = torch.arange(n, device=dev, dtype=torch.float64)[None, :]
        c = torch.cos(math.pi * (2 * j + 1) * k / (2 * n)) * math.sqrt(2.0 / n)
        c[0] = math.sqrt(1.0 / n)
        _dct_cache[(n, dev)] = c.float()
    return _dct_cache[(n, dev)]


def entropy_bits(sym, ctx, nctx):
    """Bits to code the integer symbols given integer contexts (both [m, n], long).

    Conditional empirical entropy with one frequency table per context, 16 bits per used cell
    of the tables, and an Elias-gamma escape for symbols beyond +-SYM.
    """
    width = 2 * SYM + 1
    clipped = sym.clamp(-SYM, SYM) + SYM
    index = clipped if ctx is None else ctx * width + clipped
    hist = torch.bincount(index.reshape(-1), minlength=(1 if ctx is None else nctx) * width)
    hist = hist.view(-1, width).double()
    n_c = hist.sum(1)
    h = (n_c * torch.log2(n_c.clamp_min(1))).sum() - (hist * torch.log2(hist.clamp_min(1))).sum()
    table = 16.0 * float((hist > 0).sum())
    over = (sym.abs() - SYM).clamp_min(0)
    escape = (over > 0)
    esc_bits = float((2 * torch.floor(torch.log2(over[escape].double() + 1)) + 1).sum()) if bool(escape.any()) else 0.0
    return float(h) + table + esc_bits


def context_index(var_pred, step):
    """Context = predicted std in units of the step, in half-octaves. var_pred [m, n] (> 0)."""
    log_step = torch.log2(step) if torch.is_tensor(step) else math.log2(step)  # a step per value: shaped noise
    c = torch.round(torch.log2(var_pred.clamp_min(1e-30)) - 2 * log_step) + NCTX // 2
    return c.clamp_(0, NCTX - 1).long()


def rc_profile(sq):
    """Row and column energy profiles (mean 1) of a matrix of squares."""
    r = sq.sum(1, dtype=torch.float64)
    c = sq.sum(0, dtype=torch.float64)
    return (r / r.mean().clamp_min(1e-300)).float(), (c / c.mean().clamp_min(1e-300)).float()


def range_code_check(sym, ctx, nctx, limit=200000):
    """Write a real bit stream for up to `limit` symbols with an adaptive-free static range
    coder (one frequency table per context), decode it, and return (bits written, entropy bound
    without the tables, decoded correctly)."""
    width = 2 * SYM + 1
    s = (sym.reshape(-1)[:limit].clamp(-SYM, SYM) + SYM).tolist()
    c = [0] * len(s) if ctx is None else ctx.reshape(-1)[:limit].tolist()
    freq = defaultdict(lambda: [0] * width)
    for si, ci in zip(s, c):
        freq[ci][si] += 1
    cum = {}
    for ci, f in freq.items():
        acc, out = 0, [0]
        for v in f:
            acc += v
            out.append(acc)
        cum[ci] = out
    ent = 0.0
    for ci, f in freq.items():
        tot = sum(f)
        ent += sum(-v * math.log2(v / tot) for v in f if v)
    # 32-bit arithmetic coder (Witten, Neal, Cleary) with exact integer frequencies.
    TOP, HALF, QUARTER = (1 << 32) - 1, 1 << 31, 1 << 30
    low, high, pending, bits = 0, TOP, 0, []

    def emit(bit):
        nonlocal pending
        bits.append(bit)
        bits.extend([1 - bit] * pending)
        pending = 0

    for si, ci in zip(s, c):
        cu = cum[ci]
        tot = cu[-1]
        span = high - low + 1
        high = low + span * cu[si + 1] // tot - 1
        low = low + span * cu[si] // tot
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low, high = low * 2, high * 2 + 1
    pending += 1
    emit(0 if low < QUARTER else 1)
    # Decode.
    stream = bits + [0] * 64
    pos, value = 32, 0
    for b in stream[:32]:
        value = value * 2 + b
    low, high, ok = 0, TOP, True
    for si, ci in zip(s, c):
        cu = cum[ci]
        tot = cu[-1]
        span = high - low + 1
        target = ((value - low + 1) * tot - 1) // span
        lo_i, hi_i = 0, width
        while hi_i - lo_i > 1:
            mid = (lo_i + hi_i) // 2
            if cu[mid] <= target:
                lo_i = mid
            else:
                hi_i = mid
        if lo_i != si:
            ok = False
            break
        high = low + span * cu[lo_i + 1] // tot - 1
        low = low + span * cu[lo_i] // tot
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                value -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                low -= QUARTER
                high -= QUARTER
                value -= QUARTER
            else:
                break
            low, high = low * 2, high * 2 + 1
            value = value * 2 + stream[pos]
            pos += 1
    return len(bits), ent, ok


# ------------------------------------------------------------------------------------------
# Coders
# ------------------------------------------------------------------------------------------

def coder_list():
    """[(name, dict)] of every coder of the bench."""
    out = []
    for d in (0.5, 1.0, 2.0):
        for ctx in ("none", "rc", "ema", "blk", "other", "own"):
            out.append((f"q{d:g}+ctx-{ctx}", dict(kind="q", delta=d, ctx=ctx)))
        for pred in ("mom", "last", "other"):
            out.append((f"q{d:g}+ctx-rc+pred-{pred}", dict(kind="q", delta=d, ctx="rc", pred=pred)))
    for tr in ("svd", "dct"):  # two full rotations per coded matrix: at one step size only
        for ctx in ("none", "rc"):
            out.append((f"q1+ctx-{ctx}+t-{tr}", dict(kind="q", delta=1.0, ctx=ctx, transform=tr)))
    for d in (0.5, 1.0, 2.0, 4.0):
        out.append((f"q{d:g}+ctx-rc+ef", dict(kind="q", delta=d, ctx="rc", ef=True)))
        out.append((f"q{d:g}+ctx-ema+ef", dict(kind="q", delta=d, ctx="ema", ef=True)))
    out.append(("q4+ctx-rc", dict(kind="q", delta=4.0, ctx="rc")))
    out.append(("q4+ctx-ema", dict(kind="q", delta=4.0, ctx="ema")))
    for ef in (False, True):
        tag = "+ef" if ef else ""
        out.append((f"sign{tag}", dict(kind="sign", ef=ef)))
        for b in (2, 3, 4):
            out.append((f"fix{b}{tag}", dict(kind="fix", bits=b, ef=ef)))
            out.append((f"fix{b}rc{tag}", dict(kind="fix", bits=b, rc=True, ef=ef)))
        for p in (0.01, 0.1):
            out.append((f"top{p:g}{tag}", dict(kind="top", share=p, ef=ef)))
        for f in (1 / 16, 1 / 4):
            out.append((f"rank{f:g}{tag}", dict(kind="rank", frac=f, ef=ef)))
    if os.environ.get("CODER_SET", "1") == "2":
        # Second pass: a yardstick and combinations of the parts that paid in the first pass.
        out = [("half", dict(kind="half"))]
        for d in (1.0, 2.0, 4.0):
            if d != 1.0:
                out.append((f"q{d:g}+ctx-rc+t-svd", dict(kind="q", delta=d, ctx="rc", transform="svd")))
            out.append((f"q{d:g}+ctx-rc+t-svd+ef", dict(kind="q", delta=d, ctx="rc", transform="svd", ef=True)))
        for d in (1.0, 2.0):
            out.append((f"q{d:g}+ctx-rc+pred-last+t-svd", dict(kind="q", delta=d, ctx="rc", pred="last", transform="svd")))
            out.append((f"q{d:g}+ctx-rc+pred-last+ef", dict(kind="q", delta=d, ctx="rc", pred="last", ef=True)))
        out.append(("q4+ctx-rc+pred-last", dict(kind="q", delta=4.0, ctx="rc", pred="last")))
    if os.environ.get("CODER_SET", "1") == "3":
        # Third pass: the same mean squared error as q<delta>, but spread like the signal.
        out = []
        for d in (1.0, 2.0, 4.0):
            for ef in (False, True):
                tag = "+ef" if ef else ""
                out.append((f"q{d:g}+shape-rc{tag}", dict(kind="q", delta=d, ctx="none", shape="rc", ef=ef)))
                out.append((f"q{d:g}+ctx-rc+t-svd+shape-sv{tag}",
                            dict(kind="q", delta=d, ctx="rc", transform="svd", shape="sv", ef=ef)))
    if os.environ.get("CODER_SET", "1") == "4":
        # Fourth pass: the largest singular directions of the matrix itself sent as factors.
        out = []
        for d in (0.5, 1.0, 2.0):
            for ef in (False, True):
                out.append((f"q{d:g}+ctx-rc+top1" + ("+ef" if ef else ""), dict(kind="q", delta=d, ctx="rc", lowrank=1, ef=ef)))
        out.append(("q1+ctx-rc+top4", dict(kind="q", delta=1.0, ctx="rc", lowrank=4)))
        out.append(("q1+ctx-rc+top4+ef", dict(kind="q", delta=1.0, ctx="rc", lowrank=4, ef=True)))
    only = os.environ.get("CODERS", "")
    if only:
        keep = set(only.split(","))
        out = [c for c in out if c[0] in keep]
    return out


class CoderState:
    def __init__(self, cfg, momentum):
        self.cfg = cfg
        self.M = momentum.clone()  # the decoder's momentum
        self.e = [None, None]  # carried coding errors (error feedback)
        self.prev = None  # decoded mean of the previous step
        self.rho = self.gamma = None  # profile of the previous step's decoded coded-domain signal
        self.w = None  # running mean of its normalized squares
        self.blk = None  # its block energies
        self.acc = defaultdict(float)


def encode(cfg, st, x, other, basis, dither, t, ref_rms):
    """Code one datacenter's matrix x. -> (decoded x, bits, squares of the coded-domain signal).

    ref_rms is the rms of the datacenter's gradient itself. With error feedback x also holds the
    carried error; the quantizer's step must not follow it (a step of delta x rms(x + error)
    with an error of step / sqrt(12) grows without bound for delta >= sqrt(12)).
    """
    m, n = x.shape
    numel = m * n
    kind = cfg["kind"]
    rms = math.sqrt(sum64(x * x) / numel) + 1e-30
    if kind == "sign":
        scale = float(x.abs().mean())
        return torch.sign(x) * scale, numel + 32.0, None
    if kind == "fix":
        bits = cfg["bits"]
        side = 32.0
        z = x
        if cfg.get("rc"):
            r, c = rc_profile(x * x)
            scale = (r.clamp_min(1e-8)[:, None] * c.clamp_min(1e-8)[None, :]).sqrt()
            z = x / scale
            side += 16.0 * (m + n)
            zr = math.sqrt(sum64(z * z) / numel) + 1e-30
        else:
            zr = rms
        step = FIX_STEP[bits] * zr
        half = 2 ** (bits - 1)
        k = torch.floor(z / step).clamp_(-half, half - 1)
        zh = (k + 0.5) * step
        return (zh * scale if cfg.get("rc") else zh), bits * numel + side, None
    if kind == "top":
        keep = max(1, int(round(cfg["share"] * numel)))
        thresh = torch.kthvalue(x.abs().reshape(-1), numel - keep + 1).values
        mask = x.abs() >= thresh
        kept = float(mask.sum())
        p = kept / numel
        position = numel * (-(p * math.log2(p) + (1 - p) * math.log2(1 - p))) if 0 < p < 1 else 0.0
        return (x * mask).to(torch.bfloat16).float(), position + 16.0 * kept, None
    if kind == "rank":
        r = max(1, int(round(cfg["frac"] * min(m, n))))
        # Randomized rank-r approximation with 2 power iterations (an exact SVD of every
        # gradient would dominate the bench; PowerSGD-style methods do no better).
        u, s, v = torch.svd_lowrank(x, q=r, niter=2)
        left = (u * s).to(torch.bfloat16).float()
        right = v.T.to(torch.bfloat16).float()
        return left @ right, 16.0 * r * (m + n), None

    # Quantizer + entropy coder.
    side = 32.0  # rms(x)
    pred = cfg.get("pred")
    p = None
    if pred == "mom":
        p = st.M
    elif pred == "last":
        p = st.prev
    elif pred == "other":
        p = other
    low = cfg.get("lowrank")
    if low:  # the matrix's own largest directions, sent as bf16 factors; the remainder is coded
        lu, ls, lv = torch.svd_lowrank(x, q=low + 4, niter=3)
        p = (lu[:, :low] * ls[:low]).to(torch.bfloat16).float() @ lv[:, :low].T.to(torch.bfloat16).float()
        resid = x - p
        side += 16.0 * low * (m + n)
    elif p is not None:
        coeff = sum64(x * p) / max(sum64(p * p), 1e-300)
        p = coeff * p
        resid = x - p
        side += 32.0
    else:
        resid = x
    tr = cfg.get("transform")
    if tr == "svd":
        u, v = basis[:2]
        y = u.T @ resid @ v
    elif tr == "dct":
        cm, cn = dct_matrix(m, x.device), dct_matrix(n, x.device)
        y = cm @ resid @ cn.T
    else:
        y = resid
    step = cfg["delta"] * ref_rms
    y2 = y * y
    shape = cfg.get("shape")
    if shape == "rc":  # step per value ~ sqrt(row energy x column energy) of the signal itself, mean square 1
        r, c = rc_profile(y2)
        step = step * (mixed(r)[:, None] * mixed(c)[None, :]).sqrt()
        side += 16.0 * (m + n)
    elif shape == "sv":  # step per coefficient ~ s_i + s_j of the momentum (see the module docstring)
        step = step * basis[2]
    k = torch.round(y / step + dither)
    v0 = sum64(y2) / numel + 1e-300
    side += 32.0  # mean square of the coded signal, the scale of the contexts
    ctx_kind = cfg["ctx"]
    ctx = None
    if ctx_kind == "rc" and st.rho is not None:
        var = v0 * mixed(st.rho)[:, None] * mixed(st.gamma)[None, :]
        ctx = context_index(var, step)
    elif ctx_kind == "ema" and st.w is not None:
        ctx = context_index(v0 * mixed(st.w), step)
    elif ctx_kind == "blk" and st.blk is not None:
        up = torch.nn.functional.interpolate(st.blk[None, None], size=(m, n), mode="nearest")[0, 0]
        ctx = context_index(v0 * mixed(up), step)
    elif ctx_kind == "other":
        r, c = rc_profile(other * other)
        ctx = context_index(v0 * mixed(r)[:, None] * mixed(c)[None, :], step)
    elif ctx_kind == "own":
        r, c = rc_profile(y2)
        ctx = context_index(v0 * r.clamp_min(1e-4)[:, None] * c.clamp_min(1e-4)[None, :], step)
        side += 16.0 * (m + n)
    k_long = k.long()
    bits = entropy_bits(k_long, ctx, NCTX) + side
    if st.cfg.get("_check") and t == st.cfg.get("_check_step") and not st.acc.get("checked"):
        written, bound, ok = range_code_check(k_long, ctx, NCTX)
        st.acc["checked"] = 1.0
        st.acc["rc_written"], st.acc["rc_bound"], st.acc["rc_ok"] = float(written), bound, float(ok)
    yh = (k - dither) * step
    if tr == "svd":
        rh = u @ yh @ v.T
    elif tr == "dct":
        rh = cm.T @ yh @ cn
    else:
        rh = yh
    xh = rh if p is None else p + rh
    return xh, bits, yh * yh


# ------------------------------------------------------------------------------------------
# Trace I/O
# ------------------------------------------------------------------------------------------

def kind_of(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short)


def index_files(trace_dir):
    g_files = defaultdict(dict)  # step -> {(instance, rank): path}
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


def main():
    trace_dir = os.environ["TRACE_DIR"]
    stats_dir = os.environ["STATS_DIR"]
    out_dir = os.environ.get("OUT", ".")
    mu = float(os.environ.get("MOMENTUM", "0.95"))
    skip = int(os.environ.get("SKIP", "8"))
    update_every = int(os.environ.get("UPDATE_EVERY", "8"))
    refresh = int(os.environ.get("BASIS_EVERY", "8"))
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("NPROC", os.environ.get("LOCAL_WORLD_SIZE", "1")))
    dev = f"cuda:{proc}" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = index_files(trace_dir)
    clip = load_clip(stats_dir)
    first = int(os.environ["WINDOW"])
    end = first
    while end in g_files:
        end += 1
    steps = list(range(first, end))
    T = len(steps)
    assert T >= 2 and first in m_files, f"no trace window starting at {first} in {trace_dir}"
    skip = min(skip, T // 2)

    # Which file holds which matrix (the same matrices lie on rank r of instance 0 and on one
    # rank of instance 1).
    where = {}  # name -> {instance: rank}
    meta = {}
    for (inst, rank), path in g_files[first].items():
        f = torch.load(path, map_location="cpu")
        for i, nme in enumerate(f["names"]):
            where.setdefault(nme, {})[inst] = rank
            if inst == 0:
                split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
        del f
    ranks0 = sorted({w[0] for w in where.values()})
    mine = ranks0[proc::nproc]
    coders = coder_list()
    print(f"[p{proc}] window {first}-{end - 1} ({T} steps, first {skip} not scored), instance-0 ranks {mine}, "
          f"{len(coders)} coders, device {dev}", flush=True)
    out_path = os.path.join(out_dir, f"codec_w{first}_p{proc}{os.environ.get('TAG', '')}.csv")
    fields = ["window", "name", "kind", "rows", "cols", "coder", "steps", "values", "bits", "eg_num", "eg_den",
              "em_num", "em_den", "eo_num", "eo_den", "xx", "ex", "rc_written", "rc_bound", "rc_ok"]
    fh = open(out_path, "w", newline="")
    writer = csv.writer(fh)
    writer.writerow(fields)
    for rank0 in mine:
        names = sorted(nme for nme, w in where.items() if w[0] == rank0)
        if max_matrices:
            names = names[:max_matrices]
        if not names:
            continue
        rank1 = where[names[0]][1]
        t0 = time.time()
        # The window of this rank's matrices, both instances: {name: [T, 2, m, n] bf16} on the CPU.
        data = {nme: [] for nme in names}
        for s in steps:
            a = torch.load(g_files[s][(0, rank0)], map_location="cpu")["own"]
            b = torch.load(g_files[s][(1, rank1)], map_location="cpu")["own"]
            for nme in names:
                data[nme].append(torch.stack([a[nme], b[nme]]))
            del a, b
        mom0 = torch.load(m_files[first][rank0], map_location="cpu")["momentum"]
        print(f"[p{proc}] rank {rank0}: {len(names)} matrices loaded in {time.time() - t0:.0f} s", flush=True)
        for nme in names:
            t1 = time.time()
            X = torch.stack(data.pop(nme)).to(dev).float()  # [T, 2, m, n]
            m, n = X.shape[-2:]
            Mref = mom0[nme].to(dev).float()
            qkv = meta.get(nme)
            # Real bit streams (slow, pure Python): for the first matrix of every process only.
            check = os.environ.get("CHECK_CODER") == "1" and nme == names[0] and rank0 == mine[0]
            states = [CoderState(dict(cfg, _check_step=skip, _check=check), Mref) for _, cfg in coders]
            basis = None
            gen = torch.Generator(device=dev)
            for ti, s in enumerate(steps):
                c = clip.get((s, nme), 1.0)
                g = X[ti].mean(0)
                if any(cfg.get("transform") == "svd" for _, cfg in coders) and ti % refresh == 0:
                    u, sv, vh = torch.linalg.svd(Mref, full_matrices=True)
                    sr, sc = torch.zeros(m, device=dev), torch.zeros(n, device=dev)
                    sr[: sv.numel()] = sv
                    sc[: sv.numel()] = sv
                    basis = (u, vh.T.contiguous(), mixed((sr[:, None] + sc[None, :]) ** 2).sqrt())
                    del u, vh, sv, sr, sc
                Mref.lerp_(c * g, 1 - mu)
                scored = ti >= skip
                do_update = scored and (ti - skip) % update_every == update_every - 1
                if do_update:
                    Oref = muon_update(torch.lerp(c * g, Mref, mu), qkv)
                    oo = sum64(Oref * Oref)
                gg, mm = sum64(g * g), sum64(Mref * Mref)
                xx = sum64(X[ti] * X[ti])
                rms_x = [math.sqrt(sum64(X[ti, i] * X[ti, i]) / (m * n)) + 1e-30 for i in range(2)]
                dithers = []
                for i in range(2):
                    gen.manual_seed(1000003 * s + i)
                    dithers.append(torch.rand(m, n, generator=gen, device=dev) - 0.5)
                for st in states:
                    cfg = st.cfg
                    total, bits, ex, sq = None, 0.0, 0.0, None
                    for i in range(2):
                        x = X[ti, i]
                        if cfg.get("ef") and st.e[i] is not None:
                            x = x + st.e[i]
                        if cfg["kind"] == "half":  # yardstick: both sides use datacenter 0's gradient alone
                            xh, b, y2 = X[ti, 0], (16.0 * m * n if i == 0 else 0.0), None
                        else:
                            xh, b, y2 = encode(cfg, st, x, X[ti, 1 - i], basis, dithers[i], ti, rms_x[i])
                        err = x - xh
                        if cfg.get("ef"):
                            st.e[i] = err
                        ex += sum64(err * err)
                        bits += b
                        total = xh if total is None else total + xh
                        if y2 is not None:
                            sq = y2 if sq is None else sq + y2
                    gh = total / 2
                    if sq is not None:  # contexts for the next step, from decoded values only
                        sq = sq / 2
                        st.rho, st.gamma = rc_profile(sq)
                        norm = sq / sq.mean().clamp_min(1e-30)
                        st.w = norm if st.w is None else st.w.mul_(EMA_BETA).add_(norm, alpha=1 - EMA_BETA)
                        if cfg.get("ctx") == "blk":
                            st.blk = torch.nn.functional.avg_pool2d(norm[None, None], BLOCK, ceil_mode=True)[0, 0]
                    st.prev = gh
                    st.M.lerp_(c * gh, 1 - mu)
                    if scored:
                        a = st.acc
                        a["steps"] += 1
                        a["values"] += 2 * m * n
                        a["bits"] += bits
                        a["eg_num"] += sum64((gh - g) ** 2)
                        a["eg_den"] += gg
                        a["em_num"] += sum64((st.M - Mref) ** 2)
                        a["em_den"] += mm
                        a["xx"] += xx
                        a["ex"] += ex
                        if do_update:
                            O = muon_update(torch.lerp(c * gh, st.M, mu), qkv)
                            a["eo_num"] += sum64((O - Oref) ** 2)
                            a["eo_den"] += oo
            for (cname, _), st in zip(coders, states):
                a = st.acc
                writer.writerow([first, nme, kind_of(nme), m, n, cname] + [f"{a.get(k, float('nan')):.8g}" for k in fields[6:]])
            fh.flush()
            print(f"[p{proc}] {nme} {m}x{n}: {time.time() - t1:.0f} s", flush=True)
            del X, states, Mref
            torch.cuda.empty_cache()
    fh.close()
    print(f"[p{proc}] DONE {out_path}", flush=True)


if __name__ == "__main__":
    main()
