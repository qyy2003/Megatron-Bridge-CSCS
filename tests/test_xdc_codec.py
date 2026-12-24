"""Unit tests of the patch set xdc-codec (emulated compressed cross-datacenter exchange of Muon gradients).

One node, two GPUs, one process per "datacenter":

    SNAP=<snapshot with muon-zero1,muon-spectral,xdc-codec> TEST=tests/test_xdc_codec.py NPROC=2 \
        sbatch --job-name=mbcscs-xdccodec-unit --no-requeue tests/run_dion_tests.sbatch

1. Building blocks: bins, basis (orthonormal, equal to the bench's Basis), dither variance, entropy
   and Newton-Schulz equal to the bench's, QKV split / merge, codec at a very fine rate = exact.
2. Real Muon (TensorParallelMuon): what the codec assumes (group["momentum"], opt.nesterov,
   state "momentum_buffer", M' = lerp(M, g, 1 - mu), orthogonalize input = lerp(g, M', mu)).
3. The glue end to end (fake bucket group, real Muon, both schemes, with and without error
   feedback, both datacenters over NCCL):
   decoded sums and momenta bitwise identical on both, the diagnostic exact sum = the all-reduce of
   the exact gradients, warm-up step exact, very fine rate = exact up to bf16, logs written, no
   mismatch flags.
4. Bits per value against the bench script on the same tensors (trace of run 5553596, steps
   492-497, window 494; one real matrix per process): E and B with the bench's (exact) state within
   5%; B with the in-loop state from decoded data reported (warning above 10%).
5. Timing per part (1024 x 3584, 1024 x 8224).
6. Two clocks (configure(..., clock="k:h:mode"), B + EF): (a) k = 1 burst (h 1 and 5) = plain B + EF
   bitwise (decoded sums, momenta, weights, every CSV column but the timings); clock off = the previous
   module (snapshot p-f5a3e8fb582d, loaded by path) bitwise, new columns acc2 = 0, send = 1; (b) 2:1:burst,
   4:1:hold, 2:5:hold, 8:1:burst: decoded sums, momenta and bases bitwise equal on both datacenters at every
   step, telescoping sum of pure messages = sum A - eps - acc, hold: sum of views + pending held bulk = sum
   of pure messages; (d) CSV bits = an independent count (send steps all bins, other steps head bins only),
   send column, acc2 = 0 exactly on send steps.
7. Two clocks against the replay (analysis/2026-12-22-codec-two-clock/scripts/twoclock.py, imported with
   this module as its xc): encode_two_clock = enc_t and two_clock_state = update_two bitwise on random
   spectral matrices (send / non-send, burst / hold, h 1 / 5; since 2026-12-24 also h 2 / 10 / 25 / 50); send
   without accumulator = _Part.encode (B).
8. Brief B, stage 1 (2026-12-24, analysis/2026-12-24-band-noise-baselines): (a) every new option off = the
   two-clock module (snapshot p-819623a7f9c5, sha256 3e62dabc..., loaded by path) bitwise for B1.4+EF, B0.35,
   E0.71 and the clocks 2:1:hold, 2:5:burst, 4:5:hold (decoded sums, momenta, weights at every step, every CSV
   column but the timings); (b) scheme N's encode_n on 2048 x 8192 per group T, U, M, L, W: injected energy
   = lambda |A|^2 within 1%, noise exactly 0 outside the group (and fwd(A_hat - A) outside the group at the
   fp32 rounding level), zero mean, lambda = 0 -> A_hat = A bitwise; (c) N in the glue: lambda = 0 = exact
   exchange bitwise (decoded sum = exact sum at every step, e_G = 0); T/U/M/L/W at 0.05 and T at 0.2:
   decoded sums, momenta, bases identical on both datacenters, injected lambda (eA2 / A2) within 25% of lambda
   (tiny matrices; the 1% test is (b)), bits 0;
   (d) clock heads 2, 10, 25, 50: parse_clock, and 2:2:hold, 4:10:hold, 4:25:burst, 8:50:hold in the glue with
   section 6's checks; (e) configure refuses N with EF, N with a clock, unknown groups, lambda < 0, a group
   with B.
9. Brief B, stage 2 (baselines S, K, R): (a) pure functions on synthetic parts: S = mean|X| sign(X), bits = an
   independent entropy count (+ the closed form h(p) for a part with a known sign share); K keeps exactly the k
   largest entries, as signed powers of two bracketing them, natural rounding unbiased (mean over 400 draws),
   bits = independent joint-symbol count and = N h(k/N) + k H(sign, exponent | kept) (chain rule); R = P P^T X up
   to the bf16 factors, converges to the top-r SVD projection under repeated steps on a fixed X, bits 16 r (m + n);
   (b) in the glue with error feedback (S, K:0.05, K:0.15, R:0.07): residual eps_t = A + eps_(t-1) - A_hat as
   sent, summed message errors = -(last residual), decoded sums and momenta identical on both datacenters, CSV
   bits = an independent count every step; configure refuses K / R fractions outside (0, 1].
10. Brief B, B3 (accounting): (a) bin_entropies: ent + TABLE used = entropy_per_bin, conditional <= marginal, 0
   when the symbols are a function of the dither bucket; (b) the arithmetic coder decodes its stream back to the
   symbols (per-bin contexts) and its size is the entropy term + < 0.1 % + 64 bits; (c) in the glue (B1.4 + EF,
   bins every 2 and coder every 3 coded steps; two clocks 2:5:hold with bins every step): per (step, kind) the bins
   CSV's bits summed over the bins = the main CSV's bits, head-only steps mark bins 0-3 sent only, shares finite,
   coder rows with stream >= entropy; (d) bins / coder / lean on: decoded sums, momenta, weights bitwise as without
   them, main CSV identical but the columns lean sets to nan; lean frees the shadow and the bias sums.

Prints "CHECK PASS/FAIL ..." lines and "ALL PASSED" (exit 0) or "FAILED: ..." (exit 1).
"""

import importlib.util
import csv
import math
import os
import sys
import time
import zlib
from collections import defaultdict
from types import SimpleNamespace

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "analysis/2026-12-09-xdc-gradient-codec/scripts/xdc_codec_bench.py")
TRACE = "/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000"
STATS = "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat"
OUT = os.path.join(ROOT, "logs", f"xdc-codec-unit-{os.environ.get('SLURM_JOB_ID', 'local')}")
# the module before the two clocks (patch sha256 39a76457...; snapshot of 5598743 / 5604116)
OLD_MODULE = os.environ.get("XDC_OLD_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-f5a3e8fb582d/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
OLD_SHA256 = "f52ec80cf91b8476659be94c7a26cbd2c51955a6c7f9e877b60bc961ade9261d"
TWOCLOCK = os.path.join(ROOT, "analysis/2026-12-22-codec-two-clock/scripts")
# the two-clock module (patch sha256 9fab887a...; snapshot of 5690936), reference for "new options off" (section 8)
PREV_MODULE = os.environ.get("XDC_PREV_MODULE", "/capstor/scratch/cscs/yqin/mbcscs/code-xdcclock/mb-c0e164ed2a_mlm-a0f793dfa4_p-819623a7f9c5/"
                             "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")
PREV_SHA256 = "3e62dabcd09e05c9cb5f096c76e0e6dac62421da4336d0189635a4624107be2b"

dist.init_process_group("nccl")
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
DEV = torch.device("cuda", torch.cuda.current_device())
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

from megatron.core.optimizer import xdc_codec as X  # noqa: E402

spec = importlib.util.spec_from_file_location("xdc_codec_bench", BENCH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

FAILS = []


def check(name, ok, detail=""):
    print(f"[r{RANK}] CHECK {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    return float((a - b).double().norm() / b.double().norm().clamp_min(1e-300))


def spectral_matrix(m, n, seed, decay=3.0):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(m, m, generator=g, device=DEV))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator=g, device=DEV))
    s = torch.logspace(0, -decay, m, device=DEV)
    return (U * s) @ V.T + 1e-4 * torch.randn(m, n, generator=g, device=DEV)


# ------------------------------------------------------------------------------------------------
# 1. Building blocks
# ------------------------------------------------------------------------------------------------


def test_blocks():
    for m, n in ((37, 90), (64, 64), (100, 300)):
        rb = X.rank_bins(m, DEV)
        cnt = torch.bincount(X.coef_bins(m, n, rb).flatten(), minlength=X.NB).tolist()
        check(f"bin counts {m}x{n}", cnt == X.bin_counts(m, n) and X.cuts_of(m) == bench.cuts_of(m), str(cnt))
    m, n = 96, 240
    N = spectral_matrix(m, n, 1)
    B = X.Basis.build(N)
    Xr = torch.randn(m, n, device=DEV)
    C = B.fwd(Xr)
    check("basis round trip", rel(B.inv(C), Xr) < 1e-5, f"{rel(B.inv(C), Xr):.1e}")
    check("basis U orthonormal", rel(B.U.T @ B.U, torch.eye(m, device=DEV)) < 1e-5)
    Uh, sh, Vh = bench.thin_svd(N)
    bb = bench.Basis(Uh, bench.full_v(Vh))
    d = rel(C, bb.fwd(Xr))
    check("basis = bench Basis(U, full_v(V))", d < 1e-4, f"coefficients differ by {d:.1e}")
    Cn = B.fwd(N)
    diag_share = float(torch.diagonal(Cn[:, :m]).double().pow(2).sum() / Cn.double().pow(2).sum())
    check("basis diagonalizes its matrix", diag_share > 1 - 1e-6, f"diagonal share {diag_share:.8f}")
    x = torch.randn(1_000_000, device=DEV)
    xh, _ = X.quantize(x, torch.tensor(0.3, device=DEV), X.make_gen(DEV, "dither"))
    ratio = float((xh - x).double().pow(2).mean() / (0.09 / 12))
    check("dither error variance = step^2/12", abs(ratio - 1) < 0.01, f"ratio {ratio:.4f}")
    q = torch.round(torch.randn(200, 300, device=DEV) * 3)
    bm = X.coef_bins(200, 300, X.rank_bins(200, DEV))
    e1, e2 = X.entropy_bits(q), bench.entropy_bits(q)
    e3, e4 = X.entropy_bits(q, bm, X.NB), bench.entropy_bits(q, bm, X.NB + 1)
    check("entropy = bench", abs(e1 - e2) < 1e-6 * e2 and abs(e3 - e4) < 1e-6 * e4, f"{e1:.1f}/{e2:.1f}, {e3:.1f}/{e4:.1f}")
    check("NS = bench", torch.equal(X.ns(N), bench.ns(N)))
    try:
        from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz as eo_ns

        Y = torch.randn(64, 256, device=DEV)
        d = rel(X.ns(Y), eo_ns(Y, steps=5, coefficient_type="quintic"))
        check("NS = emerging_optimizers.newton_schulz", d < 1e-2, f"{d:.1e}")
    except Exception as e:  # informative only
        print(f"[r{RANK}] INFO emerging_optimizers.newton_schulz not compared: {e}", flush=True)
    x = torch.randn(160, 64, device=DEV)
    qkv = [32, 32, 8, 8]
    parts = X.split_parts(x, qkv)
    ref = [p for _, p in bench.pieces(x, qkv)]
    ok = all(torch.equal(a, b) for a, b in zip(parts, ref)) and torch.equal(X.merge_parts(parts, qkv, x.shape), x)
    check("QKV split = bench pieces, merge = inverse", ok, str([tuple(p.shape) for p in parts]))
    # very fine rate = exact
    A = spectral_matrix(m, n, 2, decay=2.0)
    bmap = X.coef_bins(m, n, X.rank_bins(m, DEV))
    ones = torch.ones(X.NB, device=DEV)
    Ah, _, _ = X.encode_b(A, B, bmap, ones, torch.ones(1, device=DEV), torch.zeros(X.NB, device=DEV), 1e-4, X.make_gen(DEV, 1))
    Ae, _, _ = X.encode_e(A, 1e-4, X.make_gen(DEV, 2))
    check("B at alpha 1e-4 exact", rel(Ah, A) < 1e-3, f"{rel(Ah, A):.1e}")
    check("E at alpha 1e-4 exact", rel(Ae, A) < 1e-3, f"{rel(Ae, A):.1e}")


# ------------------------------------------------------------------------------------------------
# 2. Real Muon
# ------------------------------------------------------------------------------------------------


def make_muon(params, qkv_param=None, qkv=None):
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    kw = dict(lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.0)
    if qkv_param is not None:
        kw.update(split_qkv=True, is_qkv_fn=lambda p: p is qkv_param, qkv_split_shapes=qkv)
    return TensorParallelMuon(params, **kw)


def test_muon():
    p = torch.nn.Parameter(torch.randn(64, 160, device=DEV))
    opt = make_muon([p])
    seen = []
    orig = opt.orthogonalize

    def spy(param, grad, **kw):
        seen.append(grad.clone())
        return orig(param, grad, **kw)

    opt.orthogonalize = spy
    g1, g2 = torch.randn(64, 160, device=DEV), torch.randn(64, 160, device=DEV)
    p.grad = g1
    opt.step()
    st = opt.state[p]
    check("Muon state has momentum_buffer", "momentum_buffer" in st, str(list(st.keys())))
    M1 = st["momentum_buffer"].clone()
    p.grad = g2
    opt.step()
    M2 = st["momentum_buffer"]
    check("Muon momentum = lerp(M, g, 1 - mu)", torch.equal(M2, torch.lerp(M1, g2, 0.05)), f"{rel(M2, torch.lerp(M1, g2, 0.05)):.1e}")
    check("Muon NS input = lerp(g, M', mu)", rel(seen[1], torch.lerp(g2, M2, 0.95)) < 1e-6, f"{rel(seen[1], torch.lerp(g2, M2, 0.95)):.1e}")
    grp = opt.param_groups[0]
    check("codec reads group['momentum'] and opt.nesterov", grp.get("momentum") == 0.95 and getattr(opt, "nesterov", None) is True,
          f"group keys {sorted(k for k in grp if k != 'params')}")
    check("Muon leaves p.grad unchanged", torch.equal(p.grad, g2))


# ------------------------------------------------------------------------------------------------
# 3. The glue end to end
# ------------------------------------------------------------------------------------------------

SHAPES = {
    "module.decoder.layers.0.mlp.linear_fc1.weight": (96, 256),
    "module.decoder.layers.0.mlp.linear_fc2.weight": (256, 96),
    "module.decoder.layers.1.self_attention.linear_qkv.weight": (160, 64),
}
QKV = [32, 32, 8, 8]
INTRA = None


def fake_model():
    names = list(SHAPES)
    total = sum(r * c for r, c in SHAPES.values()) + 40  # padding at the end of the shard
    grad_data = torch.zeros(total, dtype=torch.bfloat16, device=DEV)
    models, mains, off = [], [], 8  # first 8 values: not a Muon parameter
    for name in names:
        r, c = SHAPES[name]
        mp = torch.nn.Parameter(torch.zeros(r, c, dtype=torch.bfloat16, device=DEV))
        mp.main_grad = grad_data[off : off + r * c].view(r, c)
        off += r * c
        models.append(mp)
        torch.manual_seed(7)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
    muon = make_muon(mains, mains[2], QKV)
    child = SimpleNamespace(optimizer=muon, float16_groups=[models], fp32_from_float16_groups=[mains])
    chunk = SimpleNamespace(
        named_parameters=lambda: list(zip(names, models)),
        ddp_config=SimpleNamespace(num_distributed_optimizer_instances=2),
    )
    opt = SimpleNamespace(chained_optimizers=[child], model_chunks=[chunk], distributed_optimizer_instance_id=RANK)
    bucket = SimpleNamespace(grad_data=grad_data, params_list=models)
    group = SimpleNamespace(
        buckets=[bucket],
        cached_grad_buffer_shard_list=[None],
        intra_distributed_optimizer_instance_size=1,
        intra_distributed_optimizer_instance_rank=0,
        inter_distributed_optimizer_instance_group=dist.group.WORLD,
        intra_distributed_optimizer_instance_group=INTRA,
    )
    return names, models, mains, muon, opt, group, grad_data


def same_on_both(x):
    xs = [torch.empty_like(x) for _ in range(WORLD)]
    dist.all_gather(xs, x.contiguous())
    return all(torch.equal(xs[0], y) for y in xs[1:])


def gradient(name, t, shape):
    """Shared signal (low rank + spectrum) plus this datacenter's own noise."""
    r, c = shape
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    U = torch.randn(r, 4, generator=g, device=DEV)
    V = torch.randn(4, c, generator=g, device=DEV)
    sig = U @ V / 4 + 0.3 * torch.randn(r, c, generator=g, device=DEV)
    g.manual_seed(seed + 1000 * (RANK + 1))
    return sig + 0.5 * torch.randn(r, c, generator=g, device=DEV)


def run_glue(spec_s, alpha, steps, tag, ef=False, clock=None, mod=None, record=None, group=None, extra=None):
    """clock: two clocks 'k:h:mode' (B + EF); mod: the codec module (default: the snapshot's); record: a list that
    gets (decoded sum, momenta, weights) after every step and the CSV rows at the end."""
    M = X if mod is None else mod
    out = os.path.join(OUT, tag)
    kw = {}
    if clock is not None:
        kw["clock"] = clock
    if group is not None:  # scheme N
        kw["group"] = group
    kw.update(extra or {})  # B3 options
    M.configure(spec_s, alpha, out, diag_every=2, gain_every=3, ef=ef, **kw)
    ck = X.parse_clock(clock)
    if ck is not None:
        M._codec.debug = {}
    names, models, mains, muon, opt, group, grad_data = fake_model()
    ok_sum = ok_mom = ok_exact = ok_warm = ok_resid = ok_basis = ok_dsend = True
    dec_exact = True  # decoded sum = exact sum at every step (scheme N at lambda 0)
    cum = None  # error feedback: sum over coded steps of (sent - own), units of A
    tel = {}  # two clocks, per matrix, float64 sums over coded steps: pure messages, A, views as applied, views before bf16
    exp_bits = defaultdict(float)  # two clocks: (step, kind) -> bits counted here (send: all bins, else head bins)
    full_bits = defaultdict(float)  # (step, kind) -> bits of all bins
    base_bits = defaultdict(float)  # baselines S / K / R: (step, kind) -> bits counted here
    for t in range(steps):
        M.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        exact = grad_data.clone()
        dist.all_reduce(exact)
        entries = M._codec.entries
        old = [e.resid.to(DEV).clone() for e in entries] if ef and ck is None and entries is not None else None  # lean: host
        M.on_grad_sync(group, dist.ReduceOp.SUM)
        # the diagnostic exact sum of this step (lean frees the own / exact copies at the end of before_step)
        exact_now = next(iter(M._codec.recs.values())).exact.clone() if t >= 1 else None
        if ck is not None and entries is not None:  # coded step (t >= 1): n_coded = t - 1
            for e in entries:
                d = M._codec.debug[e.name]
                ok_dsend &= d["send"] == (t % ck[0] == 0)
                s = tel.setdefault(e.name, [torch.zeros(e.shape, dtype=torch.float64, device=DEV) for _ in range(4)])
                s[0] += d["msg"].double()
                s[1] += d["A"].double()
                s[2] += (e.slice(e.rec.view).float() * 2).double()
                s[3] += d["view"].double()
        if old is not None:  # eps_t = A + eps_{t-1} - A_hat as sent (bitwise as the codec computes it)
            if cum is None:
                cum = [torch.zeros(e.shape, device=DEV) for e in entries]
            for e, o, c in zip(entries, old, cum):
                A = e.slice(e.rec.own).float() * 2
                sent = e.slice(e.rec.view).float() * 2
                ok_resid &= torch.equal(e.resid.to(DEV), (A + o) - sent)
                c += sent - A
        dist.all_reduce(grad_data)
        clip = 0.8 if t == 4 else 1.0
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float() * clip
        M.before_step(opt)
        if ck is not None and t >= 1 and not (extra or {}).get("lean"):  # bits counted independently (lean frees the symbols)
            hb = X.CLOCK_HEAD_BINS[ck[1]]
            for e in M._codec.entries:
                for p in e.parts:
                    bm = p.bmap()
                    allb = X.entropy_bits(p.q, bm, X.NB) + X.SIDE * X.NB
                    H = bm <= hb
                    head = X.entropy_bits(p.q[H], bm[H], X.NB) + X.SIDE * (hb + 1)
                    exp_bits[(100 + t, p.kind)] += allb if t % ck[0] == 0 else head
                    full_bits[(100 + t, p.kind)] += allb
        if spec_s in ("S", "K", "R") and t >= 1:
            for e in M._codec.entries:
                for p in e.parts:
                    base_bits[(100 + t, p.kind)] += 16.0 * p.r * (p.m + p.n) if spec_s == "R" else indep_bits(p.q) + X.SIDE
        muon.step()
        M.after_step(opt)
        ok_sum &= same_on_both(grad_data)
        ok_mom &= all(same_on_both(muon.state[p]["momentum_buffer"]) for p in mains)
        if ck is not None:
            bases = [x for e in M._codec.entries for p in e.parts for x in (p.basis.U, p.basis.hh)]
            ok_basis &= same_on_both(X.int_checksum(bases, DEV))
        if record is not None:
            record.append((grad_data.clone(), [muon.state[p]["momentum_buffer"].clone() for p in mains],
                           [p.detach().clone() for p in mains]))
        dec_exact &= torch.equal(grad_data, exact)
        if t == 0:
            ok_warm &= torch.equal(grad_data, exact)
        else:
            ok_exact &= torch.equal(exact_now, exact)
    M.finish()
    if ck is not None:
        k, h, mode = ck
        cdc = M._codec
        tmax = hmax = vmax = 0.0
        for e in cdc.entries:
            s = tel[e.name]
            tmax = max(tmax, rel(s[1] - e.resid.to(DEV).double() - e.acc.double(), s[0]))
            if mode == "hold":
                pend = e.hold.double() * (cdc.hold_left / k)
                hmax = max(hmax, rel(s[3] + pend, s[0]))
                vmax = max(vmax, rel(s[2] + pend, s[0]))
        check(f"{tag}: send step iff (n_coded + 1) % k == 0", ok_dsend)
        check(f"{tag}: telescoping, sum of pure messages = sum A - eps - acc", tmax < 1e-3, f"max rel diff {tmax:.1e}")
        check(f"{tag}: bases bitwise identical on both datacenters (every step)", ok_basis)
        if mode == "hold":
            check(f"{tag}: hold, sum of views (fp32, before the bf16 buffer) + pending held bulk = sum of pure messages",
                  hmax < 1e-5, f"max rel diff {hmax:.1e}, hold_left {cdc.hold_left}")
            # the views go through the bf16 gradient buffer every step (relative rounding ~2^-9 per value and step)
            check(f"{tag}: hold, sum of applied views (bf16) + pending held bulk = sum of pure messages", vmax < 1e-2,
                  f"max rel diff {vmax:.1e}")
    if ef and ck is None:
        check(f"{tag}: residual update eps_t = A + eps_(t-1) - A_hat (as sent)", ok_resid and cum is not None)
        # telescoping: the coded steps' errors add up to minus the last residual (not sqrt(T) x)
        tel = max(rel(c, -e.resid.to(DEV)) for c, e in zip(cum, X._codec.entries))
        check(f"{tag}: summed message errors = -(last residual)", tel < 1e-4, f"max rel diff {tel:.1e}")
    check(f"{tag}: decoded sums bitwise identical on both datacenters", ok_sum)
    check(f"{tag}: momenta bitwise identical on both datacenters", ok_mom)
    check(f"{tag}: warm-up step exchanged exactly", ok_warm)
    check(f"{tag}: diagnostic exact sum = all-reduce of the exact gradients", ok_exact)
    path = os.path.join(out, f"xdc_r{RANK:03d}.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    check(f"{tag}: log written", len(rows) > 0 and {int(r["step"]) for r in rows} == set(range(101, 100 + steps)),
          f"{len(rows)} rows, steps {sorted({int(r['step']) for r in rows})}")
    if ck is not None:
        k = ck[0]
        sends = [(int(r["step"]) - 100) % k == 0 for r in rows]
        ok_col = all(float(r["send"]) == (1.0 if s else 0.0) for r, s in zip(rows, sends))
        check(f"{tag}: CSV send column", ok_col and any(sends) and (k == 1 or not all(sends)),
              f"{sum(sends)} send rows of {len(rows)}")
        ok_acc = all((float(r["acc2"]) == 0.0) == s for r, s in zip(rows, sends))
        check(f"{tag}: CSV acc2 = 0 exactly on send steps", ok_acc)
        if not (extra or {}).get("lean"):  # lean: its bits = non-lean's, checked by the CSV comparison
            berr = max(abs(float(r["bits"]) - exp_bits[(int(r["step"]), r["kind"])]) / exp_bits[(int(r["step"]), r["kind"])]
                       for r in rows)
            check(f"{tag}: CSV bits = own count (send steps: all bins; else head bins only)", berr < 1e-9, f"max rel diff {berr:.1e}")
            fewer = all(float(r["bits"]) < full_bits[(int(r["step"]), r["kind"])] for r, s in zip(rows, sends) if not s)
            check(f"{tag}: non-send steps count fewer bits than all bins", fewer)
    if spec_s in ("S", "K", "R") and rows:
        berr = max(abs(float(r["bits"]) - base_bits[(int(r["step"]), r["kind"])]) / base_bits[(int(r["step"]), r["kind"])]
                   for r in rows)
        check(f"{tag}: CSV bits = independent count every step", berr < 1e-9, f"max rel diff {berr:.1e}")
    if record is not None:
        record.append(rows)
    tot = defaultdict(float)
    for r in rows:
        for k in ("values", "bits", "eA2", "A2", "eG2", "G2", "eO2", "O2", "eps2", "acc2"):
            tot[k] += float(r.get(k, 0.0))
    flags = [float(r[k]) for r in rows for k in ("mom_mismatch", "basis_mismatch") if r[k] not in ("", "nan")]
    check(f"{tag}: no momentum / basis mismatch flags", all(f == 0 for f in flags) and len(flags) > 0, f"{len(flags)} flags")
    res = dict(
        bits=tot["bits"] / max(tot["values"], 1),
        eA=math.sqrt(tot["eA2"] / tot["A2"]) if tot["A2"] else float("nan"),
        eG=math.sqrt(tot["eG2"] / tot["G2"]) if tot["G2"] else float("nan"),
        eO=math.sqrt(tot["eO2"] / tot["O2"]) if tot["O2"] else float("nan"),
        eps=math.sqrt(tot["eps2"] / tot["A2"]) if tot["A2"] else float("nan"),
        acc=math.sqrt(tot["acc2"] / tot["A2"]) if tot["A2"] else float("nan"),
        lam=tot["eA2"] / tot["A2"] if tot["A2"] else float("nan"),
        dec_exact=1.0 if dec_exact else 0.0,
    )
    print(f"[r{RANK}] {tag}: " + ", ".join(f"{k} {v:.4f}" for k, v in res.items()), flush=True)
    return res


def test_glue():
    for s, a in (("B", 0.35), ("E", 0.71)):
        res = run_glue(s, a, 8, f"{s}{a}")
        check(f"{s}{a}: plausible rate and errors", 0.5 < res["bits"] < 8 and 0.01 < res["eG"] < 2 and res["eO"] == res["eO"],
              str(res))
    for s in ("B", "E"):
        res = run_glue(s, 1e-4, 4, f"{s}fine")
        check(f"{s} at alpha 1e-4: message exact", res["eA"] < 1e-3, f"e_A {res['eA']:.1e}")
        check(f"{s} at alpha 1e-4: decoded sum exact up to bf16", res["eG"] < 2e-2, f"e_G {res['eG']:.1e}")
        check(f"{s} at alpha 1e-4: update = shadow update", res["eO"] < 5e-2, f"e_O {res['eO']:.1e}")
        check(f"{s} without error feedback: no residual logged", res["eps"] == 0, f"eps {res['eps']}")
    # error feedback
    for s in ("B", "E"):
        res = run_glue(s, 1e-4, 4, f"{s}fine-ef", ef=True)
        # the message also carries the previous step's bf16 rounding residual
        check(f"{s} EF at alpha 1e-4: message = own gradient up to bf16", res["eA"] < 5e-3, f"e_A {res['eA']:.1e}")
        check(f"{s} EF at alpha 1e-4: residual at the bf16 level", 0 < res["eps"] < 5e-3, f"|eps|/|A| {res['eps']:.1e}")
        check(f"{s} EF at alpha 1e-4: decoded sum exact up to bf16", res["eG"] < 2e-2, f"e_G {res['eG']:.1e}")
        check(f"{s} EF at alpha 1e-4: update = shadow update", res["eO"] < 5e-2, f"e_O {res['eO']:.1e}")
    no_ef = run_glue("B", 1.4, 8, "B1.4")
    ef = run_glue("B", 1.4, 8, "B1.4ef", ef=True)
    check("B1.4ef: plausible rate and residual", 0.3 < ef["bits"] < 8 and 0.01 < ef["eps"] < 2, str(ef))
    # the dither correction of the caps keeps the rate of the capped B near the rate without EF
    check("B1.4ef: rate within 0.3 bits of B1.4 without EF", abs(ef["bits"] - no_ef["bits"]) < 0.3,
          f"{ef['bits']:.3f} vs {no_ef['bits']:.3f} bits/value")


# ------------------------------------------------------------------------------------------------
# 6. Two clocks in the glue
# ------------------------------------------------------------------------------------------------


def same_run(ra, rb):
    """Two run_glue records (without the rows): decoded sums, momenta and weights bitwise equal at every step."""
    return len(ra) == len(rb) and len(ra) > 0 and all(
        torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
        and all(torch.equal(x, y) for x, y in zip(a[2], b[2])) for a, b in zip(ra, rb))


def same_rows(ra, rb, fields):
    skip = ("sec_hook", "sec_opt")  # timings
    return len(ra) == len(rb) and len(ra) > 0 and all(r[c] == q[c] for r, q in zip(ra, rb) for c in fields if c not in skip)


def load_old_module():
    import hashlib

    if not os.path.exists(OLD_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(OLD_MODULE, "rb").read()).hexdigest()
    if sha != OLD_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_old", OLD_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_clock():
    # clock off = the module before the two clocks, bitwise (both code paths: B + EF, B, E)
    old, info = load_old_module()
    check("previous module loaded (clock-off comparison)", old is not None, f"{OLD_MODULE}: {info}")
    ref = None
    for s, a, ef in (("B", 1.4, True), ("B", 0.35, False), ("E", 0.71, False)):
        tag = f"{s}{a}{'ef' if ef else ''}"
        rn = []
        run_glue(s, a, 8, f"off-{tag}", ef=ef, record=rn)
        rows_n = rn.pop()
        if s == "B" and ef:
            ref = (rn, rows_n)
        ok_new = all(float(r["acc2"]) == 0.0 and float(r["send"]) == 1.0 for r in rows_n) and len(rows_n) > 0
        check(f"clock off {tag}: new columns acc2 = 0, send = 1", ok_new)
        if old is None:
            continue
        ro = []
        run_glue(s, a, 8, f"old-{tag}", ef=ef, mod=old, record=ro)
        rows_o = ro.pop()
        check(f"clock off {tag}: decoded sums, momenta, weights bitwise = previous module", same_run(rn, ro))
        check(f"clock off {tag}: CSV columns of the previous module identical (but timings)",
              same_rows(rows_n, rows_o, old.LOG_FIELDS) and tuple(X.LOG_FIELDS[:len(old.LOG_FIELDS)]) == tuple(old.LOG_FIELDS),
              f"{len(rows_n)} rows")
    # (a) k = 1 burst = B + EF bitwise
    for clock in ("1:1:burst", "1:5:burst"):
        rc = []
        run_glue("B", 1.4, 8, f"ck-{clock.replace(':', '')}", ef=True, clock=clock, record=rc)
        rows_c = rc.pop()
        check(f"clock {clock}: decoded sums, momenta, weights bitwise = B1.4 + EF", same_run(rc, ref[0]))
        check(f"clock {clock}: logged bits = B1.4 + EF", [r["bits"] for r in rows_c] == [r["bits"] for r in ref[1]] and len(rows_c) > 0)
        check(f"clock {clock}: every CSV column = B1.4 + EF (but timings)", same_rows(rows_c, ref[1], X.LOG_FIELDS))
    # (b), (d) slower clocks: 11 steps = 10 coded, so k = 8 sends once and hold ends with a pending held bulk
    for clock in ("2:1:burst", "4:1:hold", "2:5:hold", "8:1:burst"):
        res = run_glue("B", 1.4, 11, f"ck-{clock.replace(':', '')}", ef=True, clock=clock)
        # k = 8: one send in 10 coded steps, the other steps code the head only (rank 0 / ranks 0-4 here)
        check(f"clock {clock}: plausible rate and errors", 0.005 < res["bits"] < 8 and 0.01 < res["eG"] < 3 and res["eO"] == res["eO"],
              str(res))


# ------------------------------------------------------------------------------------------------
# 7. Two clocks against the replay (twoclock.py)
# ------------------------------------------------------------------------------------------------


def test_twoclock_replay():
    import warnings

    if TWOCLOCK not in sys.path:
        sys.path.insert(0, TWOCLOCK)
    import twoclock as tc  # noqa: E402  (it puts the 2026-12-15 scripts on sys.path and imports codec_detail)

    cd = tc.cd
    A14 = tc.A14
    NB = X.NB
    prev = torch.are_deterministic_algorithms_enabled()
    # noise_caps sums per bin with index_add_ (float64 atomics): deterministic mode so that nu^2 of two calls on the
    # same inputs is bitwise equal (the in-loop codec only needs the float32 caps / steps)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for (m, n), seed in (((256, 512), 11), ((200, 448), 12)):
                for h in (1, 2, 5, 10, 25, 50):
                    hb = X.CLOCK_HEAD_BINS[h]
                    tag = f"{m}x{n} h{h}"
                    pm = X._Part(0, (m, n), "t", "B", DEV)
                    pr = X._Part(0, (m, n), "t", "B", DEV)
                    bmap = pm.bmap()
                    H = bmap <= hb
                    hbm = torch.arange(NB, device=DEV) <= hb
                    hd = dict(H=H, Hf=H.float(), nHf=(~H).float(), hbm=hbm)
                    ones = torch.ones(NB, dtype=torch.float64, device=DEV)
                    Nb = spectral_matrix(m, n, seed)
                    Np = spectral_matrix(m, n, seed + 1)
                    D = 0.05 * spectral_matrix(m, n, seed + 2, decay=1.0)
                    Ds = 0.1 * spectral_matrix(m, n, seed + 3, decay=1.0)
                    lvl = float(X.s64(D)) / (m * n)
                    dvar = torch.linspace(0.2, 1.5, NB, dtype=torch.float64, device=DEV) * lvl
                    dvs = torch.linspace(1.5, 0.2, NB, dtype=torch.float64, device=DEV) * 4 * lvl
                    zeros = torch.zeros(NB, dtype=torch.float64, device=DEV)
                    # warm-up (D_send None, no dither, fac = k), non-send (bulk from D_send, fac 1 and 4), send
                    cases = (("warm-up", zeros, None, None, 4.0, True), ("non-send", dvar, Ds, dvs, 1.0, True),
                             ("non-send fac 4", dvar, Ds, dvs, 4.0, False),
                             ("send", torch.where(hbm, dvar, dvs), None, None, 1.0, False),
                             ("non-send last", dvar, Ds, dvs, 1.0, True))
                    for ci, (lab, dv, dS, dvS, fac, meas) in enumerate(cases):
                        tc.update_two(X, pr, Nb, D, dv, dS, dvS, fac, hbm, Np, 0.0975, X.make_gen(DEV, "gain", seed, h, ci), meas)
                        X.two_clock_state(pm, Nb, D, dv, dS, dvS, fac, hbm, Np, 0.0975, X.make_gen(DEV, "gain", seed, h, ci), meas)
                        ok = all(torch.equal(getattr(pm, a), getattr(pr, a)) for a in ("cap", "nu2", "gains", "gbar"))
                        ok &= all(torch.equal(getattr(pm.basis, a), getattr(pr.basis, a)) for a in ("U", "hh", "tau", "d"))
                        check(f"state = update_two ({tag}, {lab}): cap, nu2, gains, gbar, basis bitwise", ok and float(pm.cap.max()) > 0,
                              f"cap {pm.cap.tolist()[:4]} gains {pm.gains.tolist()[:4]}")
                    if not float(pm.gains.max()) > 0:
                        check(f"state ({tag}): gains measured", False)
                    Xm = spectral_matrix(m, n, seed + 4, decay=2.0) + 0.02 * torch.randn(m, n, device=DEV)
                    acc = 0.5 * spectral_matrix(m, n, seed + 5, decay=1.5)
                    for mode in ("burst", "hold"):
                        for send, ac in ((False, None), (True, None), (True, acc)):
                            lab = f"{tag} {mode} {'send' if send else 'non-send'}{' +acc' if ac is not None else ''}"
                            key = (300, "t", 0, RANK)
                            r = tc.enc_t(X, pr, Xm, ac, send, "T", mode, X.make_gen(DEV, "xdc", *key), bmap, hd, hb, ones, True, True)
                            o = X.encode_two_clock(Xm, pm.basis, bmap, pm.gains, pm.gbar, pm.cap, A14, X.make_gen(DEV, "xdc", *key),
                                                   hb, send, ac, mode, torch.bfloat16)
                            qi = tc._qint(o["q"])
                            ok = torch.equal(o["msg"], r["Ah"]) and torch.equal(o["inp"], r["inp"]) and torch.equal(o["st"], r["st"])
                            ok_q = torch.equal(qi, r["q"])
                            if not send:
                                ok &= torch.equal(o["bulk"], r["bulk"]) and torch.equal(o["msg"], r["head"])
                            elif mode == "hold":
                                ok &= torch.equal(o["head"], r["head"]) and torch.equal(o["bulkm"], r["bulkm"])
                            bits = X.two_clock_bits(qi, bmap, hb, send)
                            per_bin = X.entropy_per_bin(qi, bmap) == cd.entropy_per_bin(qi, bmap)
                            # through _Part (what _Codec calls)
                            o2 = pm.encode_clock(Xm, Xm, A14, X.make_gen(DEV, "xdc", *key), hb, send, ac, mode, torch.bfloat16)
                            ok_part = torch.equal(o2["msg"], r["Ah"]) and pm.bits_clock(hb, send) == r["bits"]
                            ok_part &= torch.equal(pm.steps, r["st"]) and torch.equal(pm.q, r["q"])
                            check(f"encode = enc_t ({lab}): message, inp, steps{', bulk' if not send else ''}"
                                  f"{', head, bulkm' if send and mode == 'hold' else ''} bitwise", ok)
                            check(f"encode = enc_t ({lab}): symbols, bits, per-bin entropy", ok_q and bits == r["bits"] and per_bin,
                                  f"bits {bits:.1f} / {r['bits']:.1f}")
                            check(f"_Part.encode_clock / bits_clock = enc_t ({lab})", ok_part)
                            if send and ac is None and mode == "burst":  # k = 1: scheme B
                                Ah = pm.encode(Xm, "B", A14, X.make_gen(DEV, "xdc", *key))
                                okb = torch.equal(Ah.bfloat16().float(), o["msg"]) and torch.equal(pm.steps, o["st"])
                                okb &= torch.equal(pm.q, qi) and pm.bits("B") == bits
                                check(f"send without accumulator = _Part.encode B ({tag})", okb)
    finally:
        torch.use_deterministic_algorithms(prev)


# ------------------------------------------------------------------------------------------------
# 8. Brief B, stage 1: new options off = the two-clock module; scheme N; clock heads 2, 10, 25, 50
# ------------------------------------------------------------------------------------------------


def load_prev_module():
    import hashlib

    if not os.path.exists(PREV_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(PREV_MODULE, "rb").read()).hexdigest()
    if sha != PREV_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_p = importlib.util.spec_from_file_location("xdc_codec_prev", PREV_MODULE)
    mod = importlib.util.module_from_spec(spec_p)
    spec_p.loader.exec_module(mod)
    return mod, sha[:16]


def test_brief_b_off():
    """(a) every new option off = the two-clock module, bitwise."""
    prev, info = load_prev_module()
    check("two-clock module loaded (new options off comparison)", prev is not None, f"{PREV_MODULE}: {info}")
    if prev is None:
        return
    check("LOG_FIELDS unchanged", tuple(X.LOG_FIELDS) == tuple(prev.LOG_FIELDS))
    for s, a, ef, clock, steps in (("B", 1.4, True, None, 8), ("B", 0.35, False, None, 8), ("E", 0.71, False, None, 8),
                                   ("B", 1.4, True, "2:1:hold", 11), ("B", 1.4, True, "2:5:burst", 11),
                                   ("B", 1.4, True, "4:5:hold", 11)):
        tag = f"{s}{a}{'ef' if ef else ''}{'-ck' + clock.replace(':', '') if clock else ''}"
        rn, rp = [], []
        run_glue(s, a, steps, f"bb-new-{tag}", ef=ef, clock=clock, record=rn)
        run_glue(s, a, steps, f"bb-prev-{tag}", ef=ef, clock=clock, mod=prev, record=rp)
        rows_n, rows_p = rn.pop(), rp.pop()
        check(f"new options off, {tag}: decoded sums, momenta, weights bitwise = two-clock module (every step)",
              same_run(rn, rp), f"{len(rn)} steps")
        check(f"new options off, {tag}: every CSV column = two-clock module (but timings)",
              same_rows(rows_n, rows_p, prev.LOG_FIELDS), f"{len(rows_n)} rows")


def test_noise_pure():
    """(b) encode_n on a 2048 x 8192 part: energy, support, mean; lambda = 0."""
    m, n, lam = 2048, 8192, 0.05
    A = spectral_matrix(m, n, 21, decay=2.0) + 0.05 * torch.randn(m, n, device=DEV, generator=torch.Generator(device=DEV).manual_seed(22))
    Nb = spectral_matrix(m, n, 23, decay=2.5)
    A2 = float(X.s64(A))
    for G, (lo, hi) in X.NOISE_GROUPS.items():
        p = X._Part(0, (m, n), "t", "N", DEV, group=G)
        p.basis.copy_(X.Basis.build(Nb))
        bm = p.bmap()
        gm = (bm >= lo) & (bm <= hi)
        key = (500, "t", 0, RANK)
        Ah, Z = X.encode_n(A, p.basis, gm.float(), p.n_g, lam, X.make_gen(DEV, "xdc", *key))
        Ah2 = p.encode(A, "N", lam, X.make_gen(DEV, "xdc", *key))
        z2 = float(X.s64(Z))
        e2 = float(p.err[0])
        out_z = float(Z[~gm].abs().max()) if bool((~gm).any()) else 0.0
        C = p.basis.fwd(Ah - A)
        leak = float(X.s64(C[~gm])) / max(float(X.s64(C[gm])), 1e-300) if bool((~gm).any()) else 0.0
        sd = math.sqrt(lam * A2 / p.n_g)  # rms of one coefficient's noise
        zmean = float(Z[gm].double().sum()) / (sd * math.sqrt(p.n_g))
        tag = f"N:{G} (bins {lo}-{hi}, {p.n_g} coefficients)"
        check(f"encode_n {tag}: |Z|^2 = lambda |A|^2 within 1%", abs(z2 / (lam * A2) - 1) < 0.01, f"ratio {z2 / (lam * A2):.4f}")
        check(f"encode_n {tag}: injected energy |A_hat - A|^2 (_Part.encode, err[0]) = lambda |A|^2 within 1%",
              abs(e2 / (lam * A2) - 1) < 0.01 and torch.equal(Ah, Ah2), f"ratio {e2 / (lam * A2):.4f}")
        check(f"encode_n {tag}: noise exactly 0 outside the group; fwd(A_hat - A) outside / inside < 1e-9",
              out_z == 0.0 and leak < 1e-9 and int(gm.sum()) == p.n_g, f"max |Z| outside {out_z}, leak {leak:.1e}")
        check(f"encode_n {tag}: zero mean (|sum Z| < 5 sd sqrt(n_G))", abs(zmean) < 5, f"sum / (sd sqrt n) {zmean:.2f}")
        check(f"encode_n {tag}: bits 0, steps untouched", p.bits("N") == 0.0 and float(p.steps.abs().max()) == 0.0)
        A0, _ = X.encode_n(A, p.basis, gm.float(), p.n_g, 0.0, X.make_gen(DEV, "xdc", *key))
        check(f"encode_n {tag}: lambda 0 -> A_hat = A bitwise", torch.equal(A0, A))
        del p, bm, gm, Ah, Ah2, Z, C, A0
    torch.cuda.empty_cache()


def test_noise_glue():
    """(c) scheme N in the glue."""
    for G in ("W", "T"):
        res = run_glue("N", 0.0, 6, f"N{G}0", group=G)
        # e_O: the shadow momentum takes the exact sum times the clip factor recomputed in float64 (step 104 clips by 0.8),
        # so it can differ from the run's momentum in the last bit even with an exact exchange
        check(f"N:{G}:0 = exact exchange: decoded sum = exact sum bitwise at every step, e_G = 0, e_O < 1e-5, bits 0",
              res["dec_exact"] == 1.0 and res["eG"] == 0.0 and res["eO"] < 1e-5 and res["bits"] == 0.0, str(res))
    for G, lam in (("T", 0.05), ("U", 0.05), ("M", 0.05), ("L", 0.05), ("W", 0.05), ("T", 0.2)):
        res = run_glue("N", lam, 8, f"N{G}{lam}", group=G)
        # tiny matrices (96 x 256 ...): a group may hold a few hundred coefficients, so the per-run ratio scatters by ~10%
        check(f"N:{G}:{lam}: injected lambda (sum eA2 / sum A2) within 25% of lambda, bits 0, no residual",
              abs(res["lam"] / lam - 1) < 0.25 and res["bits"] == 0.0 and res["eps"] == 0.0 and res["dec_exact"] == 0.0,
              str(res))


def test_clock_heads():
    """(d) clock heads 2, 10, 25, 50; (e) configure refusals."""
    ok = all(X.parse_clock(f"3:{h}:hold") == (3, h, "hold") for h in (1, 2, 5, 10, 25, 50))
    ok &= [X.CLOCK_HEAD_BINS[h] for h in (1, 2, 5, 10, 25, 50)] == [1, 2, 3, 4, 5, 6]
    try:
        X.parse_clock("2:3:hold")
        ok = False
    except ValueError:
        pass
    check("parse_clock: h 1, 2, 5, 10, 25, 50 -> last head bin 1, 2, 3, 4, 5, 6; h 3 refused", ok)
    for clock in ("2:2:hold", "4:10:hold", "4:25:burst", "8:50:hold"):
        res = run_glue("B", 1.4, 11, f"ck-{clock.replace(':', '')}", ef=True, clock=clock)
        check(f"clock {clock}: plausible rate and errors", 0.005 < res["bits"] < 8 and 0.01 < res["eG"] < 3 and res["eO"] == res["eO"],
              str(res))
    for kw, what in ((dict(scheme="N", alpha=0.05, group="T", ef=True), "N with error feedback"),
                     (dict(scheme="N", alpha=0.05, group="T", clock="2:5:hold"), "N with a clock"),
                     (dict(scheme="N", alpha=0.05, group="X"), "N with group X"),
                     (dict(scheme="N", alpha=0.05), "N without a group"),
                     (dict(scheme="N", alpha=-0.1, group="T"), "N with lambda < 0"),
                     (dict(scheme="B", alpha=1.4, group="T"), "a group with scheme B"),
                     (dict(scheme="Q", alpha=1.0), "scheme Q")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


# ------------------------------------------------------------------------------------------------
# 9. Brief B, stage 2: baselines S, K, R
# ------------------------------------------------------------------------------------------------


def indep_bits(q):
    """Empirical entropy of integer symbols + TABLE per used symbol, counted with torch.unique on the CPU in float64
    (independent of X.entropy_bits)."""
    _, c = torch.unique(q.detach().cpu().long().flatten(), return_counts=True)
    c = c.double()
    return float(-(c * torch.log2(c / c.sum())).sum()) + X.TABLE * c.numel()


def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def test_baselines_pure():
    g = torch.Generator(device=DEV).manual_seed(31)
    m, n = 256, 1024
    # S: scaled sign; a part with exactly 25 % negative entries has sign entropy h(0.25) per value
    A = torch.randn(m, n, device=DEV, generator=g)
    Ah, q, sc = X.encode_s(A)
    ok = torch.equal(Ah, torch.sign(A) * (A.double().abs().sum() / A.numel()).float()) and torch.equal(q, torch.sign(A))
    check("S: message = mean|X| sign(X)", ok, f"scale {float(sc):.4f}")
    B = A.abs() + 0.1
    B.view(-1)[: (m * n) // 4] *= -1
    p = X._Part(0, (m, n), "t", "S", DEV)
    Bh = p.encode(B, "S", 1.0, X.make_gen(DEV, "xdc", 1, "t", 0, RANK))
    want = m * n * h2(0.25) + 2 * X.TABLE + X.SIDE
    check("S: bits of a part with 25 % negative signs = N h(0.25) + 2 TABLE + SIDE", abs(p.bits("S") - want) < 1e-6 * want
          and abs(p.bits("S") - (indep_bits(p.q) + X.SIDE)) < 1e-6 * want, f"{p.bits('S'):.1f} vs {want:.1f}")
    check("S: err[0] = |A_hat - A|^2", abs(float(p.err[0]) - float(X.s64(Bh - B))) <= 1e-9 * float(X.s64(B)))
    # K: top-k with natural compression
    for frac in (0.05, 0.15):
        A = torch.randn(m, n, device=DEV, generator=g) * torch.logspace(0, -2, n, device=DEV)
        Ah, qk, emin, k = X.encode_k(A, frac, X.make_gen(DEV, "xdc", 2, "t", 0, RANK))
        nzm = Ah != 0
        thr = A.abs().flatten().kthvalue(m * n - k + 1).values
        okk = int(nzm.sum()) == k and k == round(frac * m * n) and bool((A.abs()[nzm] >= thr).all())
        a, v = A[nzm].abs().double(), Ah[nzm].abs().double()
        e = torch.log2(v)
        okp = bool((e == e.round()).all()) and bool((torch.sign(Ah[nzm]) == torch.sign(A[nzm])).all())
        okp &= bool(((v >= a / 2 * (1 - 1e-6)) & (v <= 2 * a * (1 + 1e-6))).all())
        check(f"K:{frac}: exactly k = {k} entries sent, the largest in magnitude", okk)
        check(f"K:{frac}: sent values are signed powers of two within a factor 2 of the entry", okp)
        # unbiased: mean of 400 independent roundings of the kept values
        acc = torch.zeros(k, dtype=torch.float64, device=DEV)
        idx = nzm.flatten().nonzero().squeeze(1)
        for s in range(400):
            Ahs, _, _, _ = X.encode_k(A, frac, X.make_gen(DEV, "unb", s))
            acc += Ahs.flatten()[idx].double()
        acc /= 400
        bias = float((acc - A.flatten()[idx].double()).norm() / A.flatten()[idx].double().norm())
        # each rounding has relative sd <= ~0.35, so the mean of 400 has ~0.02; a biased rounding would show ~0.1-0.3
        check(f"K:{frac}: natural rounding unbiased (|mean of 400 - X| / |X| over the kept entries < 0.03)", bias < 0.03, f"{bias:.4f}")
        p = X._Part(0, (m, n), "t", "K", DEV)
        p.encode(A, "K", frac, X.make_gen(DEV, "xdc", 2, "t", 0, RANK))
        bits = p.bits("K")
        ib = indep_bits(p.q) + X.SIDE
        # chain rule: H(symbols) = N h(k/N) + k H(sign, exponent | kept); tables and side counted separately
        _, cc = torch.unique(p.q[p.q != 0].cpu(), return_counts=True)
        cc = cc.double()
        hk = float(-(cc * torch.log2(cc / cc.sum())).sum())
        chain = (m * n) * h2(k / (m * n)) + hk + X.TABLE * (cc.numel() + 1) + X.SIDE
        check(f"K:{frac}: bits = independent joint count = positions N h(k/N) + values (chain rule)",
              abs(bits - ib) < 1e-6 * bits and abs(bits - chain) < 1e-6 * bits,
              f"{bits / (m * n):.4f} bits/value (positions {h2(k / (m * n)):.4f}, values {hk / (m * n):.4f})")
    # R: rank r with warm start
    m, n, frac = 128, 384, 0.07
    rr = round(frac * m)  # a clear spectral gap after rank rr, so that the power iteration converges in 30 steps
    Uq, _ = torch.linalg.qr(torch.randn(m, m, device=DEV, generator=g))
    Vq, _ = torch.linalg.qr(torch.randn(n, m, device=DEV, generator=g))
    sv = torch.cat([torch.linspace(1.0, 0.5, rr, device=DEV), 0.05 * torch.logspace(0, -2, m - rr, device=DEV)])
    A = (Uq * sv) @ Vq.T
    p = X._Part(0, (m, n), "t", "R", DEV)
    Ah = p.encode(A, "R", frac, X.make_gen(DEV, "xdc", 3, "t", 0, RANK))
    r = p.r
    Q0 = None
    okr = r == round(frac * m) and p.Qr.shape == (n, r) and p.bits("R") == 16.0 * r * (m + n)
    check("R: r = round(frac m), warm start n x r, bits = 16 r (m + n)", okr, f"r {r}, {p.bits('R') / (m * n):.3f} bits/value")
    for _ in range(30):  # repeated steps on the same X: the warm-started power iteration converges to the top-r subspace
        Q0 = p.Qr.clone()
        Ah = p.encode(A, "R", frac, X.make_gen(DEV, "xdc", 3, "t", 0, RANK))
    P = torch.linalg.qr(A @ Q0).Q
    proj = P @ (P.T @ A)
    U, S, Vh = torch.linalg.svd(A.double(), full_matrices=False)
    best = (U[:, :r] * S[:r]) @ Vh[:r]
    check("R: message = P P^T X up to the bf16 factors", rel(Ah, proj) < 1e-2, f"rel {rel(Ah, proj):.1e}")
    check("R: after 30 warm-started steps on a fixed X = its best rank-r approximation (to bf16)", rel(Ah.double(), best) < 1e-2,
          f"rel {rel(Ah.double(), best):.1e}")
    for kw, what in ((dict(scheme="K", alpha=0.0), "K with frac 0"), (dict(scheme="K", alpha=1.5), "K with frac 1.5"),
                     (dict(scheme="R", alpha=2.0), "R with frac 2")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


def test_baselines_glue():
    for s, a in (("S", 1.0), ("K", 0.05), ("K", 0.15), ("R", 0.07)):
        res = run_glue(s, a, 8, f"{s}{a}ef", ef=True)
        check(f"{s}:{a} + EF: plausible rate and residual", 0.05 < res["bits"] < 20 and 0 < res["eps"] < 3 and res["eO"] == res["eO"],
              str(res))


# ------------------------------------------------------------------------------------------------
# 10. Brief B, B3: accounting additions
# ------------------------------------------------------------------------------------------------


def test_accounting_pure():
    g = torch.Generator(device=DEV).manual_seed(41)
    m, n = 256, 1024
    p = X._Part(0, (m, n), "t", "B", DEV)
    Nb = spectral_matrix(m, n, 42, decay=2.5)
    p.basis.copy_(X.Basis.build(Nb))
    A = spectral_matrix(m, n, 43, decay=2.0) + 0.02 * torch.randn(m, n, device=DEV, generator=g)
    p.encode(A, "B", 1.4, X.make_gen(DEV, "xdc", 7, "t", 0, RANK))
    bm = p.bmap()
    u = torch.rand((m, n), generator=X.make_gen(DEV, "xdc", 7, "t", 0, RANK), device=DEV, dtype=torch.float32) - 0.5
    ent, used, entc, usedc = X.bin_entropies(p.q, bm, u)
    epb = X.entropy_per_bin(p.q, bm)
    ok = all(abs(ent[b] + X.TABLE * used[b] - epb[b]) <= 1e-9 * max(epb[b], 1) for b in range(X.NB))
    check("bin_entropies: ent + TABLE used = entropy_per_bin (every bin)", ok)
    check("bin_entropies: conditional on the dither <= marginal (every bin)", all(entc[b] <= ent[b] + 1e-6 for b in range(X.NB)),
          f"bits/value marginal {sum(ent) / (m * n):.4f}, conditional {sum(entc) / (m * n):.4f}")
    bk = ((u.double() + 0.5) * X.DITHER_BUCKETS).floor().clamp(0, X.DITHER_BUCKETS - 1).long()
    _, _, entd, _ = X.bin_entropies(bk.to(torch.int32) - 3, bm, u)
    check("bin_entropies: symbols = function of the dither bucket -> conditional entropy 0", max(entd) == 0.0, f"{max(entd)}")
    # lean's low-memory count: the same number as entropy_bits (row chunks; dense and unique paths; with and without bins)
    qw = p.q.clone()
    qw[0, 0], qw[1, 1] = 2**25, -(2**25)  # symbol range > 2**26: the unique path
    pairs = ((X.entropy_bits(p.q, bm, X.NB), X.entropy_bits_lowmem(p.q, p.rb, X.NB, rows=7)),
             (X.entropy_bits(p.q), X.entropy_bits_lowmem(p.q, rows=13)),
             (X.entropy_bits(qw, bm, X.NB), X.entropy_bits_lowmem(qw, p.rb, X.NB, rows=50)),
             (X.entropy_bits(qw), X.entropy_bits_lowmem(qw, rows=33)))
    check("entropy_bits_lowmem = entropy_bits exactly (B with bins, E, both on the dense and the unique path)",
          all(a == b for a, b in pairs), str([(round(a, 3), round(b, 3)) for a, b in pairs]))
    check("_Part.bits_lowmem = _Part.bits (B)", p.bits_lowmem("B") == p.bits("B"))
    lw = X.bin_entropies_lowmem(p.q, p.rb, u, rows=9)
    check("bin_entropies_lowmem = bin_entropies exactly (marginal, used, conditional, used pairs)",
          lw == (ent, used, entc, usedc))
    # arithmetic coder on B's symbols with per-bin contexts
    sym, ctx = p.q.long().flatten().tolist(), bm.flatten().tolist()
    tables = X.rc_tables(sym, ctx)
    t0 = time.time()
    bits = X.range_encode(sym, ctx, tables)
    t_enc = time.time() - t0
    back = X.range_decode(bits, ctx, tables)
    over = len(bits) - sum(ent)
    check("arithmetic coder: decode(encode(symbols)) = symbols (per-bin contexts)", back == sym, f"{len(sym)} symbols")
    check("arithmetic coder: stream = entropy term + < 0.1 % + 64 bits", 0 <= over <= 1e-3 * sum(ent) + 64,
          f"stream {len(bits)} bits, entropy {sum(ent):.1f}, over {over:.1f}; encode {t_enc:.2f} s for {len(sym)} symbols")
    ws = [0, 0, 5, -7, 0, 0, 0, 3] * 50
    wt = X.rc_tables(ws, [0] * len(ws))
    check("arithmetic coder: round trip on a small skewed stream", X.range_decode(X.range_encode(ws, [0] * len(ws), wt), [0] * len(ws), wt) == ws)
    for kw, what in ((dict(scheme="E", alpha=0.7, bins_every=2), "bins_every with scheme E"),
                     (dict(scheme="B", alpha=1.4, rc_every=-1), "rc_every < 0")):
        try:
            X.configure(**kw)
            check(f"configure refuses {what}", False)
        except ValueError:
            check(f"configure refuses {what}", True)
    X._codec = None


def read_csv(tag, name):
    path = os.path.join(OUT, tag, f"{name}_r{RANK:03d}.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def test_accounting_glue():
    # (c) bins and coder rows against the main CSV
    for tag, clock, be, re_, steps in (("acc-B1.4ef", None, 2, 3, 9), ("acc-ck25h", "2:5:hold", 1, 2, 9)):
        res = run_glue("B", 1.4, steps, tag, ef=True, clock=clock, extra=dict(bins_every=be, rc_every=re_))
        main = {(int(r["step"]), r["kind"]): float(r["bits"]) for r in read_csv(tag, "xdc")}
        sends = {int(r["step"]): float(r["send"]) for r in read_csv(tag, "xdc")}
        brows = read_csv(tag, "xdc_bins")
        bsum = defaultdict(float)
        okf, ok_sent = True, True
        for r in brows:
            bsum[(int(r["step"]), r["kind"])] += float(r["bits"])
            v = float(r["values"])
            if v > 0:
                okf &= math.isfinite(float(r["nu2n"]) / max(float(r["sig2"]), 1e-300)) and 0 <= float(r["capped"]) <= v
                okf &= float(r["entc"]) <= float(r["ent"]) + 1e-6
            if clock is not None and sends.get(int(r["step"])) == 0.0:
                ok_sent &= float(r["sent"]) == (1.0 if int(r["bin"]) <= 3 else 0.0)
        want_steps = {100 + t for t in range(1, steps) if (t - 1) % be == 0}
        got_steps = {int(r["step"]) for r in brows}
        err = max((abs(bsum[k] - main[k]) / main[k] for k in bsum), default=1.0)
        check(f"{tag}: bins CSV on coded steps n_coded % {be} == 0", got_steps == want_steps, f"{sorted(got_steps)}")
        check(f"{tag}: bins CSV bits summed over the bins = main CSV bits (every step, kind)", err < 1e-9 and len(bsum) > 0,
              f"max rel diff {err:.1e}, {len(bsum)} (step, kind)")
        check(f"{tag}: noise share finite, capped <= values, conditional <= marginal", okf)
        if clock is not None:
            check(f"{tag}: head-only steps: bins 0-3 sent, the rest not", ok_sent)
        rc = read_csv(tag, "xdc_rc")
        okr = len(rc) > 0 and all(float(r["ent_bits"]) <= float(r["rc_bits"]) <= 1.001 * float(r["ent_bits"]) + 64 for r in rc)
        check(f"{tag}: arithmetic coder rows every {re_} coded steps, stream within entropy + 0.1 % + 64 bits", okr,
              "; ".join(f"step {r['step']}: {float(r['rc_bits']):.0f} / {float(r['ent_bits']):.0f} bits, {float(r['sec']):.2f} s" for r in rc[:3]))
    # (d) the accounting does not touch training; lean frees the shadow and the bias sums
    ref, r_b, r_l = [], [], []
    run_glue("B", 1.4, 8, "acc-ref", ef=True, record=ref)
    run_glue("B", 1.4, 8, "acc-on", ef=True, record=r_b, extra=dict(bins_every=1, rc_every=2))
    run_glue("B", 1.4, 8, "acc-lean", ef=True, record=r_l, extra=dict(lean=True))
    rows_ref, rows_b, rows_l = ref.pop(), r_b.pop(), r_l.pop()
    check("bins + coder on: decoded sums, momenta, weights bitwise as without", same_run(ref, r_b))
    check("bins + coder on: main CSV identical (but timings)", same_rows(rows_ref, rows_b, X.LOG_FIELDS))
    check("lean: decoded sums, momenta, weights bitwise as without", same_run(ref, r_l))
    nanc = ("eO2", "O2", "dM2", "M2", "bS2", "b1_2")
    keep = [c for c in X.LOG_FIELDS if c not in nanc]
    ok_nan = all(r[c] == "nan" for r in rows_l for c in nanc if c != "b1_2") and all(r["b1_2"] == "nan" for r in rows_l)
    check("lean: main CSV identical but eO2, O2, dM2, M2, bS2, b1_2 (nan)", same_rows(rows_ref, rows_l, keep) and ok_nan)
    cdc = X._codec
    freed = all(e.mstar is None and all(p.bias_s is None and p.bias_1 is None for p in e.parts) for e in cdc.entries)
    check("lean: no shadow momentum, no bias sums allocated", freed)
    host = all(e.resid.device.type == "cpu" and e.resid.is_pinned() and e.ghat.device.type == "cpu" and e.ghat.is_pinned()
               and all(p.q is None for p in e.parts)
               for e in cdc.entries) and all(r.own is None and r.msg is None and r.exact is None for r in cdc.recs.values())
    check("lean: residual and previous gradient in pinned host memory; symbols, shard copies freed after the step", host,
          f"residual transfers {cdc.t_host:.3f} s")
    # lean with the two clocks (hold): same as non-lean, bitwise
    rc_, rl_ = [], []
    run_glue("B", 1.4, 9, "acc-ck25h-ref", ef=True, clock="2:5:hold", record=rc_)
    run_glue("B", 1.4, 9, "acc-ck25h-lean", ef=True, clock="2:5:hold", record=rl_, extra=dict(lean=True))
    rows_c, rows_l2 = rc_.pop(), rl_.pop()
    check("lean with clock 2:5:hold: decoded sums, momenta, weights bitwise as without", same_run(rc_, rl_))
    check("lean with clock 2:5:hold: main CSV identical but the six lean columns (bits included)", same_rows(rows_c, rows_l2, keep))
    X._codec = None


# ------------------------------------------------------------------------------------------------
# 4. Bits per value against the bench on the same tensors
# ------------------------------------------------------------------------------------------------


def tload(path):
    try:
        return torch.load(path, map_location="cpu", mmap=True)
    except Exception:
        return torch.load(path, map_location="cpu")


def test_bench():
    if not os.path.isdir(TRACE):
        check("trace available", False, TRACE)
        return
    mu = bench.MU
    L, e0 = list(range(492, 498)), 494
    f0 = tload(f"{TRACE}/g_s000492_i0_r000.pt")
    f1 = tload(f"{TRACE}/g_s000492_i1_r004.pt")
    names = list(f0["names"])
    check("trace ranks 0 / 4 hold the same matrices", names == list(f1["names"]))
    qkv = dict(zip(names, f0.get("is_qkv", [False] * len(names))))
    want = "linear_fc2" if RANK == 0 else "out_proj"
    pick = next((nme for nme in names if want in nme and not qkv[nme]), names[RANK])
    clip = bench.load_clip(STATS)
    gs = {}
    for t in L:
        a = tload(f"{TRACE}/g_s{t:06d}_i0_r000.pt")["own"][pick]
        b = tload(f"{TRACE}/g_s{t:06d}_i1_r004.pt")["own"][pick]
        gs[t] = [a.to(DEV).float(), b.to(DEV).float()]
    cs = {t: clip.get((t, pick), 1.0) for t in L}
    Mt = tload(f"{TRACE}/m_s000498_r000.pt")["momentum"][pick].to(DEV).float()
    Mfull = {}
    for t in reversed(L):
        Mt = (Mt - (1 - mu) * cs[t] * (gs[t][0] + gs[t][1]) / 2) / mu
        Mfull[t] = Mt
    data = {}
    for t in L:
        tr = [gs[t][0], gs[t][1], Mfull[t]]
        if tr[0].shape[0] > tr[0].shape[1]:
            tr = [x.T for x in tr]
        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
    m, n = data[L[0]][0].shape
    kind = bench.kind_of(pick)
    acc = defaultdict(lambda: [0.0] * 9)
    t0 = time.time()
    bench.run_part(data, L, max(m, n), kind, pick, e0, DEV, acc, [], [], alphas=(0.35, 0.71), schemes=("B", "E"),
                   medium_floor=False)
    evals = L[2:]

    def bench_rate(scheme, alpha):
        v = [acc[(e0, t, kind, scheme, f"{alpha:.6g}")] for t in evals]
        return sum(x[2] for x in v) / sum(x[1] for x in v), math.sqrt(sum(x[3] for x in v) / sum(x[5] for x in v))

    print(f"[r{RANK}] bench on {pick} ({m}x{n}): {time.time() - t0:.1f} s", flush=True)
    G = {t: (data[t][0] + data[t][1]) / 2 for t in L}
    N = {t: bench.nest(data[t][2], data[t][3], G[t]) for t in L}
    O = {t: X.ns(N[t]) for t in L}
    nvals = X.bin_counts(m, n)
    rb = X.rank_bins(m, DEV)
    bmap = X.coef_bins(m, n, rb)

    def d_noise2(t):
        A, B, M, c = data[t]
        return (X.s64(X.ns(bench.nest(M, c, A)) - O[t]) + X.s64(X.ns(bench.nest(M, c, B)) - O[t])) / 2

    def code_both(p, t, scheme, alpha, tag):
        A, B, M, c = data[t]
        out, bits = [], 0.0
        for dc, Y in (("A", A), ("B", B)):
            Yh = p.encode(Y, scheme, alpha, X.make_gen(DEV, tag, t, dc))
            bits += p.bits(scheme) / 2
            out.append((Yh, p.steps.clone()))
        Gh = (out[0][0] + out[1][0]) / 2
        eO2 = X.s64(X.ns(bench.nest(M, c, Gh)) - O[t])
        return Gh, out, bits, eO2

    # E: no state
    p = X._Part(0, (m, n), kind, "E", DEV)
    bits = vals = 0.0
    for t in evals:
        _, _, b, _ = code_both(p, t, "E", 0.71, "E")
        bits += b
        vals += m * n
    ours, ref = bits / vals, bench_rate("E", 0.71)[0]
    check(f"E 0.71 bits/value = bench ({pick})", abs(ours / ref - 1) < 0.05, f"ours {ours:.4f}, bench {ref:.4f}")

    # B with the bench's state: basis from the exact previous gradient, gains of the previous
    # step from exact data, caps from the exact previous (A - B) / 2
    p = X._Part(0, (m, n), kind, "B", DEV)
    basis = {}
    for t in L[1:]:
        A, B, M, c = data[t]
        basis[t] = X.Basis.build(bench.nest(M, c, G[t - 1]))
    gains = {}
    for t in L[1:-1]:
        A, B, M, c = data[t]
        nu2 = X.bin_mean_squares(basis[t].fwd(A - G[t]), bmap, nvals)
        gains[t] = X.measure_gains(N[t], (1 - mu * mu) * c, basis[t], bmap, nvals, nu2, X.make_gen(DEV, "g", t))
    bits = vals = eO2 = dn2 = 0.0
    for t in evals:
        p.basis.copy_(basis[t])
        g, gbar = gains[t - 1]
        p.gains.copy_(g)
        p.gbar.copy_(gbar)
        capnu2 = X.bin_mean_squares(basis[t].fwd((data[t - 1][0] - data[t - 1][1]) / 2), bmap, nvals)
        p.cap.copy_((12 * capnu2).sqrt().float())
        _, _, b, e = code_both(p, t, "B", 0.35, "Bb")
        bits += b
        vals += m * n
        eO2 += float(e)
        dn2 += float(d_noise2(t))
    ours, (ref, ref_q) = bits / vals, bench_rate("B", 0.35)
    q_ours = math.sqrt(eO2 / dn2)
    check(f"B 0.35 bits/value with the bench's state = bench ({pick})", abs(ours / ref - 1) < 0.05,
          f"ours {ours:.4f}, bench {ref:.4f}; e_O/d_noise ours {q_ours:.3f}, bench {ref_q:.3f}")

    # B with the in-loop state (decoded data only): step 492 exchanged exactly, 493 coded (warm-up of
    # the bench's closed loop), 494-497 evaluated; the run's momenta as in the bench
    for gain_every in (1, 10):
        p = X._Part(0, (m, n), kind, "B", DEV)
        t = L[0]
        A, B, M, c = data[t]
        p.update_state(data[t + 1][2], c * G[t], (A - B) / 2, torch.zeros(X.NB, dtype=torch.float64, device=DEV),
                       (1 - mu * mu) * c, mu, True, X.make_gen(DEV, "gain", t), True)
        bits = vals = eO2 = dn2 = 0.0
        k = 0
        for t in L[1:]:
            A, B, M, c = data[t]
            Gh, out, b, e = code_both(p, t, "B", 0.35, "Bl")
            if t in evals:
                bits += b
                vals += m * n
                eO2 += float(e)
                dn2 += float(d_noise2(t))
            if t + 1 in data:
                dvar = (out[0][1].double() ** 2 + out[1][1].double() ** 2) / 48
                p.update_state(data[t + 1][2], c * Gh, (out[0][0] - out[1][0]) / 2, dvar, (1 - mu * mu) * c, mu, True,
                               X.make_gen(DEV, "gain", t), k % gain_every == 0)
            k += 1
        ours = bits / vals
        q_ours = math.sqrt(eO2 / dn2)
        dev_ = abs(ours / ref - 1)
        print(f"[r{RANK}] {'WARN' if dev_ > 0.10 else 'INFO'} B 0.35 in-loop state (gains every {gain_every}) on {pick}: "
              f"bits/value {ours:.4f} vs bench {ref:.4f} ({100 * (ours / ref - 1):+.1f}%); e_O/d_noise {q_ours:.3f} vs bench "
              f"{ref_q:.3f}", flush=True)


# ------------------------------------------------------------------------------------------------
# 5. Timing
# ------------------------------------------------------------------------------------------------


def timed(fn, reps=3):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def test_timing():
    if RANK != 0:
        return
    for tf32 in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        for m, n in ((1024, 3584), (1024, 8224)):
            N = spectral_matrix(m, n, 3)
            A = spectral_matrix(m, n, 4, decay=2)
            p = X._Part(0, (m, n), "t", "B", DEV)
            nu2 = torch.full((X.NB,), 1e-6, dtype=torch.float64, device=DEV)
            ms = dict(
                basis=timed(lambda: X.Basis.build(N)),
                state=timed(lambda: p.update_state(N, A, A, torch.zeros(X.NB, dtype=torch.float64, device=DEV), 0.1, 0.95,
                                                   True, X.make_gen(DEV, 1), False)),
                gains=timed(lambda: X.measure_gains(N, 0.1, p.basis, p.bmap(), p.nvals, nu2, X.make_gen(DEV, 2)), 1),
                encode_B=timed(lambda: p.encode(A, "B", 0.35, X.make_gen(DEV, 3))),
                bits_B=timed(lambda: p.bits("B")),
                encode_E=timed(lambda: p.encode(A, "E", 0.71, X.make_gen(DEV, 4))),
                ns=timed(lambda: X.ns(N)),
            )
            print(f"[r0] TIMING {m}x{n} tf32={tf32}: " + ", ".join(f"{k} {v:.1f} ms" for k, v in ms.items()), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False


def main():
    global INTRA
    groups = [dist.new_group([r]) for r in range(WORLD)]
    INTRA = groups[RANK]
    assert WORLD == 2, "run with NPROC=2 (two datacenters)"
    t0 = time.time()
    for name, fn in (("blocks", test_blocks), ("muon", test_muon), ("glue", test_glue), ("clock", test_clock),
                     ("twoclock", test_twoclock_replay), ("bb-off", test_brief_b_off), ("noise-pure", test_noise_pure),
                     ("noise-glue", test_noise_glue), ("clock-heads", test_clock_heads),
                     ("baselines-pure", test_baselines_pure), ("baselines-glue", test_baselines_glue),
                     ("accounting-pure", test_accounting_pure), ("accounting-glue", test_accounting_glue),
                     ("bench", test_bench), ("timing", test_timing)):
        t1 = time.time()
        try:
            fn()
        except Exception as e:  # a crash is a failure, keep going with the other tests
            import traceback

            traceback.print_exc()
            check(f"{name} ran without exception", False, repr(e))
        print(f"[r{RANK}] section {name}: {time.time() - t1:.1f} s", flush=True)
    bad = torch.tensor([len(FAILS)], device=DEV)
    dist.all_reduce(bad)
    dist.barrier()
    if RANK == 0:
        print(("ALL PASSED" if int(bad) == 0 else f"FAILED: {int(bad)} checks") + f" ({time.time() - t0:.0f} s)", flush=True)
    if FAILS:
        print(f"[r{RANK}] FAILED: {FAILS}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if int(bad) else 0)


if __name__ == "__main__":
    main()
