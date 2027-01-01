"""Unit tests of megatron/core/optimizer/xdc_adam.py (patch set xdc-codec, 0002-xdc-adam.patch): the emulated
compressed exchange of the Adam-trained part (brief A1, analysis/2026-12-25-adaptive-link-codec).

Two processes = two datacenters (one rank each), as tests/test_xdc_codec.py:

    SNAP=<code snapshot with muon-zero1,muon-spectral,xdc-codec> TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py" \\
        NPROC=2 sbatch --account=d135 --partition=debug --nodes=1 --time=00:10:00 --no-requeue tests/run_xdc_adam_tests.sbatch

(the second test is the Muon codec's own: the new patch must leave it ALL PASSED; that 0002 does not modify xdc_codec.py
is checked here on the patch file. Until brief L2 this compared xdc_codec.py with the L1 snapshot by sha256; since L2
the module changes in 0001, and tests/test_xdc_codec.py section 12 checks that its new options off are bitwise the L1
module).

1. Pure functions: parse_scheme; the row layout of a piece; every scheme decodes within its stated bound (Q: scale / s
   per value, max / g128 / g128h / sig; QS: centroid of the own bin, row sums kept; E, V: step / 2; S: mean|X| sign(X);
   K: kept values within a factor 2, dropped ones not larger than the kept; KR: kept rows in bf16, the others 0) and is
   unbiased where it claims to be (Q max / g128 / g128h, E, V: the mean error and its projection on X over 200 seeds
   within 4 s.e. of 0); bits accounting (Q, QS, S: fixed length = b per value + side; KR: 16 bits x delivered values +
   row mask; entropy counts against an independent count); adam_update / adam_hp against torch.optim.AdamW (and
   TransformerEngine's FusedAdam if it can be imported).
2. The glue with a real Adam on a fake DistributedOptimizer that owns a piece of an "embedding" (not row-aligned), a
   small norm gain (exact) and a large 1-D tensor: for every scheme, with and without error feedback: decoded sums and
   Adam's m, v bitwise identical on both datacenters at every step, warm-up exact, small tensors and everything
   outside the owned pieces untouched, error-feedback residual update and telescoping, the diagnostic exact sum, CSV
   rows / bits / adam_mismatch flags; the mismatch check fires on a perturbed state; a fine quantizer follows the
   shadow; bench mode: the exchange and Adam's state bitwise as without the module, candidates' numbers against the
   coded runs and theory.
3. XDC_ADAM together with XDC_CODEC (B + EF) on a fake model with a Muon bucket and an Adam bucket in one group.
4. Timing of the Adam part (brief L11, 2026-12-26): parse_scheme X, parse_link (lag:d, own:d, own:inf) and refusals;
   X = the exact exchange (decoded sum = the exact all-reduce bitwise every step, Adam's state and weights = the run
   without the module bitwise, 16 bits per value); X lag:1, lag:2, own:1, own:4, own:inf, S + EF lag:1 / own:2, Q:4:g128
   own:1: the views bitwise against the formula built from copies gathered from both ranks (lag: the message of step
   n - d, 0 before; own: A a_n - a_(n-d)/2, B b_hat_(n-d)/2; own:inf: A a_n, B 0, the sum = a_n exactly), the decoded sum
   to bf16 rounding, totals up to what is in flight, small tensors and the rest of the buffer on time, Adam's state
   identical on both, adam_mismatch 0, the second moment from the applied gradient, the sender's CSV columns as without
   the link; Q:4:g128, S + EF, V:1 without a link = the previous module (A1's, sha256 checked) bitwise.

Prints "CHECK PASS/FAIL ..." lines and "ALL PASSED" (exit 0) or "FAILED: ..." (exit 1).
"""

import csv
import hashlib
import math
import os
import sys
import time
import zlib
from types import SimpleNamespace

import torch
import torch.distributed as dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "logs", f"xdc-adam-unit-{os.environ.get('SLURM_JOB_ID', 'local')}")
# xdc_codec.py of the snapshot before this patch (brief L1, src-42a134a4f9ce / p-3f57c5239cc3)
PREV_CODEC = os.environ.get("XDC_PREV_CODEC", "/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-3f57c5239cc3/"
                            "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_codec.py")

dist.init_process_group("nccl")
RANK, WORLD = dist.get_rank(), dist.get_world_size()
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
DEV = torch.device("cuda", torch.cuda.current_device())
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

from megatron.core.optimizer import xdc_adam as XA  # noqa: E402
from megatron.core.optimizer import xdc_codec as X  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"[r{RANK}] CHECK {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def rel(a, b):
    return float((a - b).double().norm() / b.double().norm().clamp_min(1e-300))


def indep_bits(q):
    """Empirical entropy of integer symbols + TABLE per used symbol, counted with torch.unique on the CPU."""
    _, c = torch.unique(q.detach().cpu().long().flatten(), return_counts=True)
    c = c.double()
    return float(-(c * torch.log2(c / c.sum())).sum()) + X.TABLE * c.numel()


def gen_of(seed):
    g = torch.Generator(device=DEV)
    g.manual_seed(seed)
    return g


def synth(rows, ncol, seed):
    """Heavy-tailed rows (log-normal row scales), row 3 exactly zero."""
    g = gen_of(seed)
    Xm = torch.randn(rows, ncol, generator=g, device=DEV) * torch.exp(1.5 * torch.randn(rows, 1, generator=g, device=DEV))
    Xm[3] = 0.0
    return Xm


def full_cnt(rows, ncol):
    return torch.full((rows,), float(ncol), dtype=torch.float64, device=DEV)


def unbiased(name, fn, Xm, seeds=200):
    """fn(gen) -> X_hat. Mean error and its projection on X over the seeds within 4 s.e. of 0."""
    a, b = [], []
    x2 = float(Xm.double().pow(2).sum())
    for s in range(seeds):
        err = (fn(gen_of(1000 + s)) - Xm).double()
        a.append(float(err.mean()))
        b.append(float((err * Xm.double()).sum()) / x2)
    for label, v in (("mean error", a), ("projection on X", b)):
        t = torch.tensor(v, dtype=torch.float64)
        mean, se = float(t.mean()), float(t.std() / math.sqrt(len(v)))
        check(f"{name}: unbiased, {label} within 4 s.e. of 0", abs(mean) <= 4 * se, f"mean {mean:.3e}, s.e. {se:.3e}")


# ------------------------------------------------------------------------------------------------
# 1. Pure functions
# ------------------------------------------------------------------------------------------------


def test_parse():
    ok = XA.parse_scheme("Q:4") == dict(kind="Q", par=4.0, var="max", spec="Q:4")
    ok &= XA.parse_scheme("Q:2:g128h")["var"] == "g128h" and XA.parse_scheme("QS:2")["kind"] == "QS"
    ok &= XA.parse_scheme("S")["kind"] == "S" and XA.parse_scheme("KR:0.15")["par"] == 0.15
    ok &= XA.parse_scheme("V:1.25")["par"] == 1.25 and XA.parse_scheme("") is None and XA.parse_scheme(None) is None
    check("parse_scheme: accepted specs", ok)
    bad = 0
    refused = ("Q", "Q:1", "Q:9", "Q:2.5", "Q:4:foo", "QS:0", "E", "E:0", "E:-1", "S:1", "K:0", "K:1.5", "KR:2", "V:0", "B:1.4",
               "E:1:2", "V:nan")
    for s in refused:
        try:
            XA.parse_scheme(s)
        except ValueError:
            bad += 1
    check("parse_scheme: refusals", bad == len(refused), f"{bad} of {len(refused)}")
    n = 0
    for kw in (dict(scheme=None), dict(scheme="Q:4", bench=True), dict(scheme=None, ef=True, bench=True), dict(scheme="X:1")):
        try:
            XA.configure(**kw)
        except ValueError:
            n += 1
    XA._codec = None
    check("configure: refusals (no scheme and no bench, both, ef without a scheme, unknown scheme)", n == 4, f"{n} of 4")


def test_layout():
    ncol, start, n = 256, 100, 5000
    f, rows, nc = XA.row_layout(start, n, (40, ncol))
    x = torch.randn(n, device=DEV)
    Xm = XA.as_rows(x, f, rows, nc)
    cnt = XA.row_counts(f, n, rows, nc, DEV)
    mask = XA.as_rows(torch.ones(n, device=DEV), f, rows, nc)
    ok = (f, rows, nc) == (100, 20, 256) and torch.equal(XA.real(Xm, f, n), x) and float(cnt.sum()) == n
    ok &= torch.equal(cnt, mask.sum(1).double()) and float(Xm.reshape(-1)[:f].abs().sum()) == 0.0
    check("row layout of a piece: as_rows / real / row_counts", ok, f"layout {(f, rows, nc)}, counts {cnt[0]:.0f} .. {cnt[-1]:.0f}")
    ok = XA.row_layout(7, 300, (300,)) == (0, 1, 300) and XA.row_layout(0, 512, (2, 256)) == (0, 2, 256)
    ok &= XA.row_layout(300, 100, (40, 256)) == (44, 1, 256) and float(XA.row_counts(44, 100, 1, 256, DEV)[0]) == 100.0
    ok &= XA.q_groups(100, 5000, 20, 256) == (5099 // 128 - 0 + 1) and XA.q_groups(0, 512, 2, 256) == 4
    check("row layout: 1-D tensor, aligned piece, piece inside one row, scale groups", ok)
    H = XA.hadamard(32, DEV, torch.float32)
    check("Hadamard 32: symmetric and orthonormal", torch.equal(H, H.T) and rel(H @ H, torch.eye(32, device=DEV)) < 1e-6)


def test_schemes():
    rows, ncol = 64, 256
    Xm = synth(rows, ncol, 11)
    cnt = full_cnt(rows, ncol)
    n = rows * ncol
    lay = (0, rows, ncol)
    tiny = 1e-30
    # ---- Q
    for b in (2, 4, 8):
        s = XA.q_levels(b)
        for var in XA.Q_VARIANTS:
            Xh, q = XA.enc_q(Xm, float(b), gen_of(5), var, cnt)
            name = f"Q:{b}:{var}"
            okq = float(q.abs().max()) <= s and torch.equal(q, q.round())
            if var == "max":
                bound = Xm.abs().amax(1, keepdim=True) / s
                ok = bool(((Xh - Xm).abs() <= bound * (1 + 1e-4) + tiny).all())
            elif var == "g128":
                bound = (Xm.reshape(-1, 128).abs().amax(1, keepdim=True) / s).expand(-1, 128).reshape(rows, ncol)
                ok = bool(((Xh - Xm).abs() <= bound * (1 + 1e-4) + tiny).all())
            elif var == "g128h":
                H = XA.hadamard(32, DEV, torch.float32)
                Y = (Xm.reshape(-1, 32) @ H).reshape(-1, 128)
                E = ((Xh - Xm).reshape(-1, 32) @ H).reshape(-1, 128)
                ok = bool((E.abs() <= Y.abs().amax(1, keepdim=True) / s * (1 + 1e-3) + 1e-6 * Y.abs().amax()).all())
            else:
                c = 3.0 if b <= 3 else 6.0
                sc = c * (Xm.double().pow(2).sum(1, keepdim=True) / ncol).sqrt().float()
                inside = Xm.abs() <= sc
                ok = bool((((Xh - Xm).abs() <= sc / s * (1 + 1e-4) + tiny) | ~inside).all())
                ok &= bool((Xh.abs() <= sc * (1 + 1e-5)).all()) and bool((torch.sign(Xh[~inside]) == torch.sign(Xm[~inside])).all())
                ok &= bool((Xh[~inside].abs() >= (sc.expand_as(Xm)[~inside]) * (1 - 1e-5)).all())
            check(f"{name}: error within scale / s per value, symbols integers in -s..s", ok and okq,
                  f"s {s:.0f}, max |q| {float(q.abs().max()):.0f}, e_A {rel(Xh, Xm):.4f}")
            check(f"{name}: a zero row decodes to zeros", float(Xh[3].abs().max()) == 0.0 or var == "g128h" and float(Xh[3].abs().max()) < 1e-12)
            xh, bits, fixed = XA.encode(dict(kind="Q", par=float(b), var=var), Xm.reshape(-1), lay, cnt, gen_of(5))
            side = X.SIDE * (n // 128 if var.startswith("g128") else rows)
            ok = torch.equal(xh, Xh.reshape(-1)) and fixed == b * n + side and abs(bits - (indep_bits(q) + side)) < 1e-6 * bits
            check(f"{name}: fixed length = b per value + side, entropy count = independent count", ok,
                  f"fixed {fixed / n:.4f}, entropy {bits / n:.4f} bits/value")
            if var != "sig" and b in (2, 4):
                unbiased(name, lambda g, b=b, var=var: XA.enc_q(Xm, float(b), g, var, cnt)[0], Xm)
    # ---- QS
    for b in (2, 3, 4):
        nb = 2**b
        Xh, idx, cent = XA.enc_qs(Xm, float(b), cnt)
        Xh2, idx2, _ = XA.enc_qs(Xm, float(b), cnt)
        mu = Xm.double().mean(1, keepdim=True)
        sig = Xm.double().std(1, keepdim=True, unbiased=False)
        width = 12 * sig / nb
        inside = (Xm.double() - mu).abs() < 6 * sig
        ok = torch.equal(Xh, Xh2) and torch.equal(idx, idx2) and int(idx.min()) >= 0 and int(idx.max()) <= nb - 1
        ok &= torch.equal(Xh, cent.gather(1, idx)) and tuple(cent.shape) == (rows, nb)
        ok &= bool((((Xh.double() - Xm.double()).abs() <= width * (1 + 1e-2) + tiny) | ~inside).all())
        drift = float(((Xh.double() - Xm.double()).sum(1).abs() / Xm.double().abs().sum(1).clamp_min(tiny)).max())
        check(f"QS:{b}: deterministic, centroid of the own bin (error within a bin width), row sums kept up to bf16", ok and drift < 2**-8,
              f"row-sum drift {drift:.1e}, e_A {rel(Xh, Xm):.4f}")
        xh, bits, fixed = XA.encode(dict(kind="QS", par=float(b), var=""), Xm.reshape(-1), lay, cnt, None)
        side = X.SIDE * rows * nb
        ok = torch.equal(xh, Xh.reshape(-1)) and fixed == b * n + side and abs(bits - (indep_bits(idx) + side)) < 1e-6 * bits
        check(f"QS:{b}: fixed length = b per value + 16 bits per centroid, entropy count", ok, f"fixed {fixed / n:.4f}, entropy {bits / n:.4f}")
    # QS on a piece that is not row-aligned: padding must not enter the centroids
    start, npc = 100, 5000
    f, r2, nc = XA.row_layout(start, npc, (40, ncol))
    xp = Xm.reshape(-1)[start : start + npc].contiguous()
    cp = XA.row_counts(f, npc, r2, nc, DEV)
    xh, bits, fixed = XA.encode(dict(kind="QS", par=2.0, var=""), xp, (f, r2, nc), cp, None)
    first = (xh[: nc - f].double() - xp[: nc - f].double()).sum().abs() / xp[: nc - f].double().abs().sum()
    ref = XA.enc_qs(xp[: nc - f].reshape(1, -1), 2.0, torch.tensor([float(nc - f)], dtype=torch.float64, device=DEV))[0].reshape(-1)
    check("QS:2 on a piece cut inside a row: the first (partial) row is coded as a row of its own values",
          torch.equal(xh[: nc - f], ref) and float(first) < 2**-8, f"row-sum drift {float(first):.1e}")
    # ---- E
    for per_row in (True, False):
        for alpha in (1.0, 2.0):
            Xh, q, step = XA.enc_e(Xm, alpha, cnt, gen_of(6), per_row)
            name = f"E:{alpha:g} ({'per row' if per_row else 'per tensor'})"
            ok = bool(((Xh - Xm).abs() <= step / 2 * (1 + 1e-3) + tiny).all()) and (float(Xh[3].abs().max()) == 0.0 or not per_row)
            ratio = float((Xh - Xm).double().pow(2).sum() / Xm.double().pow(2).sum())
            check(f"{name}: error within step / 2" + (", a zero row sends zeros" if per_row else ""), ok, f"eA2/A2 {ratio:.4f} (alpha^2/12 = {alpha**2 / 12:.4f})")
            # error energy = step^2 / 12 per value: mean over the rows of the per-row ratio (per tensor: one ratio)
            e2 = (Xh - Xm).double().pow(2).sum(1)
            if per_row:
                want = step.double().reshape(-1) ** 2 * ncol / 12
                r12 = float((e2[want > 0] / want[want > 0]).mean())
            else:
                r12 = float(e2.sum() / (float(step) ** 2 * n / 12))  # a zero row is dithered like the others
            check(f"{name}: error energy = step^2 / 12 per value within 5%", abs(r12 - 1) < 0.05, f"ratio {r12:.4f}")
            xh, bits, fixed = XA.encode(dict(kind="E", par=alpha, var=""), Xm.reshape(-1), lay, cnt, gen_of(6), None, per_row)
            side = X.SIDE * (rows if per_row else 1)
            ok = torch.equal(xh, Xh.reshape(-1)) and fixed != fixed and abs(bits - (indep_bits(q) + side)) < 1e-6 * bits
            check(f"{name}: bits = entropy + table + 16 per step", ok, f"{bits / n:.4f} bits/value")
        unbiased(f"E:1 ({'per row' if per_row else 'per tensor'})", lambda g, pr=per_row: XA.enc_e(Xm, 1.0, cnt, g, pr)[0], Xm)
    # ---- S
    for per_row in (True, False):
        Xh, q, scale = XA.enc_s(Xm, cnt, per_row)
        ref = (Xm.double().abs().mean(1, keepdim=True) if per_row else Xm.double().abs().mean().reshape(1, 1)).float() * torch.sign(Xm)
        e2 = float((Xm.double() - Xh.double()).pow(2).sum())
        # |X - s sign(X)|^2 = |X|^2 - 2 s sum|X| + s^2 nnz = |X|^2 - s^2 (2 n - nnz) per scale (nnz = non-zero values:
        # an exact 0 is sent as 0; per row the zero row has s = 0, per tensor it counts)
        nnz = (Xm != 0).sum(1, keepdim=True).double()
        per = (2 * cnt[:, None] - nnz) if per_row else (2 * cnt.sum() - nnz.sum())
        want = float(Xm.double().pow(2).sum() - ((scale.double() ** 2) * per).sum())
        check(f"S ({'per row' if per_row else 'per tensor'}): mean|X| sign(X), |X - X_hat|^2 = |X|^2 - sum s^2 (2 n - nnz)",
              rel(Xh, ref) < 1e-6 and abs(e2 / want - 1) < 1e-4, f"e_A {math.sqrt(e2 / float(Xm.double().pow(2).sum())):.4f}")
        xh, bits, fixed = XA.encode(dict(kind="S", par=0.0, var=""), Xm.reshape(-1), lay, cnt, None, None, per_row)
        side = X.SIDE * (rows if per_row else 1)
        check(f"S ({'per row' if per_row else 'per tensor'}): fixed length = 1 per value + side, entropy count",
              fixed == n + side and abs(bits - (indep_bits(q) + side)) < 1e-6 * bits, f"{bits / n:.4f} bits/value")
    # ---- K
    x = Xm.reshape(-1)
    xh, bits, fixed = XA.encode(dict(kind="K", par=0.05, var=""), x, lay, cnt, gen_of(7))
    kept = xh != 0
    k = int(round(0.05 * n))
    mant = torch.frexp(xh[kept].abs())[0]
    ok = int(kept.sum()) == k and bool(((xh[kept] - x[kept]).abs() <= x[kept].abs() * (1 + 1e-6)).all()) and bool((mant == 0.5).all())
    ok &= float(x[~kept].abs().max()) <= float(x[kept].abs().min()) and fixed != fixed
    check("K:0.05: k values kept as signed powers of two within a factor 2, the dropped ones are not larger", ok,
          f"kept {int(kept.sum())} of {n}, {bits / n:.4f} bits/value")
    # ---- KR
    Xh, keep, k = XA.enc_kr(Xm, 0.15)
    norms = Xm.double().pow(2).sum(1)
    ok = k == round(0.15 * rows) and int(keep.sum()) == k and float(norms[keep].min()) >= float(norms[~keep].max())
    ok &= torch.equal(Xh[keep], Xm[keep].bfloat16().float()) and float(Xh[~keep].abs().max()) == 0.0
    xh, bits, fixed = XA.encode(dict(kind="KR", par=0.15, var=""), x, lay, cnt, None)
    ok &= bits == 16.0 * k * ncol + rows and fixed == bits and torch.equal(xh, Xh.reshape(-1))
    check("KR:0.15: the k rows of largest norm in bf16, the others 0; bits = 16 x delivered values + 1 per row", ok,
          f"k {k} of {rows}, {bits / n:.4f} bits/value")
    xh, bits, fixed = XA.encode(dict(kind="KR", par=0.5, var=""), xp, (f, r2, nc), cp, None)
    Xp = XA.as_rows(xp, f, r2, nc)
    keep = XA.enc_kr(Xp, 0.5)[1]
    check("KR:0.5 on a piece cut inside rows: bits = 16 x the piece's values in the kept rows + 1 per row",
          bits == 16.0 * float(cp[keep].sum()) + r2 and int((xh != 0).sum()) <= int(cp[keep].sum()), f"{bits / npc:.4f} bits/value")
    # ---- V
    g = gen_of(8)
    vhat = (torch.rand(n, generator=g, device=DEV) * (Xm.double().pow(2).mean(1, keepdim=True).float().expand(rows, ncol).reshape(-1) + 1e-3))
    vhat[:500] = 0.0  # coordinates never updated: the floor applies
    for alpha in (1.0, 2.0):
        xh, q, live = XA.enc_v(x, alpha, vhat, gen_of(9))
        step = alpha * torch.maximum(vhat.sqrt(), 1e-3 * vhat.double().mean().sqrt().float())
        ok = bool(live.all()) and bool(((xh - x).abs() <= step / 2 * (1 + 1e-3) + 1e-6 * x.abs()).all()) and float(step.min()) > 0
        check(f"V:{alpha:g}: error within alpha sqrt(v_hat_i) / 2 (floored at 1e-3 rms), no step is 0", ok,
              f"e_A {rel(xh, x):.4f}, smallest step {float(step.min()):.2e}")
        xe, bits, fixed = XA.encode(dict(kind="V", par=alpha, var=""), x, lay, cnt, gen_of(9), vhat)
        check(f"V:{alpha:g}: bits = entropy + table, no side information", torch.equal(xe, xh) and abs(bits - indep_bits(q)) < 1e-6 * bits
              and fixed != fixed, f"{bits / n:.4f} bits/value")
    unbiased("V:1", lambda g: XA.enc_v(x, 1.0, vhat, g)[0].reshape(rows, ncol), Xm)
    x0 = x.clone()
    x0[:100] = 0.0  # exact zeros where v_hat = 0: no dither there, they stay 0; elsewhere bitwise the dithered quantizer
    xh0 = XA.enc_v(x0, 1.0, vhat, gen_of(9))[0]
    step = torch.maximum(vhat.sqrt(), 1e-3 * vhat.double().mean().sqrt().float())
    refq = X.quantize(x0, step, gen_of(9))[0]
    check("V: a zero where v_hat = 0 stays 0 (no dither there); where v_hat > 0 bitwise xdc_codec.quantize",
          float(xh0[:100].abs().max()) == 0.0 and torch.equal(xh0[vhat > 0], refq[vhat > 0]) and float(refq[:100].abs().max()) > 0)
    xe, bits, fixed = XA.encode(dict(kind="V", par=1.0, var=""), x, lay, cnt, gen_of(9), torch.zeros_like(vhat))
    check("V with v_hat = 0 everywhere: sent exactly, 16 bits per value", torch.equal(xe, x) and bits == 16.0 * n)
    # ---- R (bench only)
    xr, bits, fixed = XA.encode(dict(kind="R", par=0.1, var=""), x, lay, cnt, gen_of(10))
    r = round(0.1 * ncol)
    check("R:0.1 (bench): rank-r message, bits = 16 r (rows + columns)", bits == 16.0 * r * (rows + ncol)
          and int(torch.linalg.matrix_rank(xr.reshape(rows, ncol).double(), rtol=1e-3)) <= r and rel(xr, x) < 1.0,
          f"r {r}, e_A {rel(xr, x):.4f}")


def fused_adam():
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam

        return FusedAdam
    except Exception as e:  # not installed / not importable here
        print(f"[r{RANK}] TransformerEngine FusedAdam not available ({e!r}): its checks are skipped", flush=True)
        return None


def make_adam(params, fused=False):
    if fused:
        return fused_adam()(params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, adam_w_mode=True)
    return torch.optim.AdamW(params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)


def test_adam_update():
    for fused in (False, True):
        if fused and fused_adam() is None:
            continue
        name = "FusedAdam (TransformerEngine)" if fused else "torch.optim.AdamW"
        g = gen_of(21)
        p = torch.nn.Parameter(torch.randn(4096, generator=g, device=DEV))
        opt = make_adam([p], fused)
        worst, wu, ts = 0.0, 0.0, []
        for t in range(4):
            grad = torch.randn(4096, generator=g, device=DEV) * (1.0 + t)
            st = opt.state.get(p, {})
            m = st["exp_avg"].clone() if "exp_avg" in st else torch.zeros_like(p)
            v = st["exp_avg_sq"].clone() if "exp_avg_sq" in st else torch.zeros_like(p)
            hp = XA.adam_hp(opt, opt.param_groups[0], p)
            ts.append(hp[3])
            u, m1, v1 = XA.adam_update(m, v, grad, hp)
            before = p.detach().clone()
            p.grad = grad
            opt.step()
            worst = max(worst, rel(opt.state[p]["exp_avg"], m1), rel(opt.state[p]["exp_avg_sq"], v1))
            wu = max(wu, rel((before - p.detach()).double(), 1e-3 * u.double()))  # fp32 difference of weights: ~1e-4
        check(f"adam_update / adam_hp = {name}: update (2e-3), exp_avg, exp_avg_sq (1e-5) over 4 steps", worst < 1e-5 and wu < 2e-3
              and ts == [0, 1, 2, 3], f"max rel diff {worst:.1e}, update {wu:.1e}, steps read {ts}, state keys {sorted(opt.state[p].keys())}, "
              f"group keys {sorted(k for k in opt.param_groups[0] if k != 'params')}")


# ------------------------------------------------------------------------------------------------
# 2. The glue
# ------------------------------------------------------------------------------------------------

EMB = "module.embedding.word_embeddings.weight"
ASHAPES = {
    EMB: (300, 256),  # 76,800 values: coded; the fake rank owns [100, 76,763): cut inside its first and last row
    "module.decoder.final_layernorm.weight": (256,),  # exact
    "module.decoder.layers.0.wide_bias.weight": (70000,),  # coded, one row
}
PIECE = {EMB: (100, 300 * 256 - 37)}
INTRA = None


def numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def fake_adam_model(fused=False, pad=8):
    names = list(ASHAPES)
    total = sum(numel(s) for s in ASHAPES.values()) + pad + 40
    grad_data = torch.zeros(total, dtype=torch.bfloat16, device=DEV)
    models, mains, ranges, off = [], [], {}, pad
    owned = torch.zeros(total, dtype=torch.bool, device=DEV)  # values of coded pieces this rank owns
    for name in names:
        shape = ASHAPES[name]
        n = numel(shape)
        mp = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16, device=DEV))
        mp.main_grad = grad_data[off : off + n].view(shape)
        mp.is_managed_by_layer_wise_optimizer = False
        a, b = PIECE.get(name, (0, n))
        ranges[mp] = SimpleNamespace(start=a, end=b)
        if n >= XA.MIN_VALUES:
            owned[off + a : off + b] = True
        off += n
        models.append(mp)
        torch.manual_seed(7)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(b - a, device=DEV)))
    adam = make_adam(mains, fused)
    chunk = SimpleNamespace(
        named_parameters=lambda: list(zip(names, models)),
        ddp_config=SimpleNamespace(num_distributed_optimizer_instances=2),
    )
    opt = SimpleNamespace(
        optimizer=adam, model_float16_groups=[models], shard_fp32_from_float16_groups=[mains], model_fp32_groups=[],
        shard_fp32_groups=[], _get_model_param_range_map=lambda p: {"param": ranges[p]}, model_chunks=[chunk],
        distributed_optimizer_instance_id=RANK, is_stub_optimizer=False,
    )
    bucket = SimpleNamespace(grad_data=grad_data, params_list=models)
    group = SimpleNamespace(
        buckets=[bucket],
        cached_grad_buffer_shard_list=[None],
        intra_distributed_optimizer_instance_size=1,
        intra_distributed_optimizer_instance_rank=0,
        inter_distributed_optimizer_instance_group=dist.group.WORLD,
        intra_distributed_optimizer_instance_group=INTRA,
    )
    return names, models, mains, ranges, adam, opt, group, grad_data, owned


def same_on_both(x):
    xs = [torch.empty_like(x) for _ in range(WORLD)]
    dist.all_gather(xs, x.contiguous())
    return all(torch.equal(xs[0], y) for y in xs[1:])


def agradient(name, t, shape):
    """Shared signal plus this datacenter's own noise; heavy-tailed rows; rows 0-9 of a matrix exactly zero."""
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    g = gen_of(seed)
    rows = shape[0] if len(shape) == 2 else 1
    scale = torch.exp(1.2 * torch.randn(rows, 1, generator=gen_of(zlib.crc32(name.encode()) % (2**31)), device=DEV))
    sig = torch.randn(rows, numel(shape) // rows, generator=g, device=DEV)
    g.manual_seed(seed + 1000 * (RANK + 1))
    out = (0.5 * sig + torch.randn(rows, numel(shape) // rows, generator=g, device=DEV)) * scale * 0.01
    if len(shape) == 2:
        out[:10] = 0.0
    return out.reshape(shape)


def read_csv(tag, name):
    path = os.path.join(OUT, tag, f"{name}_r{RANK:03d}.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def run_adam(spec, steps, tag, ef=False, bench=False, fused=False, module=True, clip_step=3):
    """One run of the glue. module=False: the same training without xdc_adam (reference for bench mode).
    Returns a dict (CSV-derived numbers, final Adam state)."""
    out = os.path.join(OUT, tag)
    if module:
        XA.configure(spec, out, diag_every=2, ef=ef, bench=bench)
    else:
        XA._codec = None
    names, models, mains, ranges, adam, opt, group, grad_data, owned = fake_adam_model(fused)
    coded_mode = module and not bench
    ok_sum = ok_m = ok_v = ok_warm = ok_exact = ok_resid = ok_untouched = ok_small = ok_hook = True
    changed = False
    cum = None
    first = {}
    for t in range(steps):
        XA.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((agradient(name, t, tuple(mp.shape)) / 2).to(torch.bfloat16))
        exact = grad_data.clone()
        dist.all_reduce(exact)
        own = grad_data.clone()
        entries = XA._codec.entries if module else None
        old = [e.resid.clone() if e.resid is not None else None for e in entries] if entries is not None else None
        XA.on_grad_sync(group, dist.ReduceOp.SUM)
        if module and (bench or t == 0):
            ok_hook &= torch.equal(grad_data, own)  # nothing is coded: the hook leaves the buffer alone
        exact_now = None
        if coded_mode and t >= 1:
            exact_now = next(iter(XA._codec.recs.values())).exact.clone()
            ok_untouched &= torch.equal(grad_data[~owned], own[~owned])
            changed |= not torch.equal(grad_data[owned], own[owned])
            if cum is None:
                cum = [torch.zeros(e.n, device=DEV) for e in entries]
            for e, o, c in zip(entries, old, cum):
                A = e.slice(own).float() * 2
                sent = e.slice(grad_data).float() * 2
                if not e.coded:
                    ok_small &= torch.equal(e.slice(grad_data), e.slice(own))
                    continue
                if ef:
                    ok_resid &= torch.equal(e.resid, (A + o) - sent)
                c += sent - A
                if t == 1:
                    first[e.name] = (A.clone(), sent.clone())
        dist.all_reduce(grad_data)
        clip = 0.8 if t == clip_step else 1.0
        for mp, main in zip(models, mains):
            r = ranges[mp]
            main.grad = mp.main_grad.reshape(-1)[r.start : r.end].float() * clip
        XA.before_step(opt)
        adam.step()
        XA.after_step(opt)
        ok_sum &= same_on_both(grad_data)
        ok_m &= all(same_on_both(adam.state[p]["exp_avg"]) for p in mains)
        ok_v &= all(same_on_both(adam.state[p]["exp_avg_sq"]) for p in mains)
        if t == 0 or not coded_mode:
            ok_warm &= torch.equal(grad_data, exact)
        elif exact_now is not None:
            ok_exact &= torch.equal(exact_now, exact)
    res = dict(m=[adam.state[p]["exp_avg"].clone() for p in mains], v=[adam.state[p]["exp_avg_sq"].clone() for p in mains],
               p=[p.detach().clone() for p in mains], first=first, adam=adam, mains=mains)
    if not module:
        return res
    cdc = XA._codec
    XA.finish()
    check(f"{tag}: decoded sums bitwise identical on both datacenters", ok_sum)
    check(f"{tag}: Adam's m and v bitwise identical on both datacenters (every step)", ok_m and ok_v)
    check(f"{tag}: warm-up step exchanged exactly" + (" and every later step too (bench)" if bench else ""), ok_warm and ok_hook)
    if coded_mode:
        check(f"{tag}: coded pieces changed; the small tensor and everything outside the owned pieces untouched",
              changed and ok_untouched and ok_small)
        check(f"{tag}: diagnostic exact sum = all-reduce of the exact gradients", ok_exact)
        if ef:
            check(f"{tag}: residual update eps_t = A + eps_(t-1) - message (as sent)", ok_resid)
            tel = max(rel(c, -e.resid) for c, e in zip(cum, cdc.entries) if e.coded)
            check(f"{tag}: telescoping, summed message errors = -(last residual)", tel < 1e-4, f"max rel diff {tel:.1e}")
    rows = read_csv(tag, "xdc_adam")
    check(f"{tag}: log written", len(rows) > 0 and {int(r["step"]) for r in rows} == set(range(101, 100 + steps)),
          f"{len(rows)} rows, steps {sorted({int(r['step']) for r in rows})}")
    flags = [float(r["adam_mismatch"]) for r in rows if r["adam_mismatch"] not in ("", "nan")]
    check(f"{tag}: adam_mismatch flags all 0", len(flags) > 0 and all(x == 0 for x in flags), f"{len(flags)} flags")
    tot = {}
    for r in rows:
        for k in ("values", "exact", "bits", "bits_fixed", "eA2", "A2", "eG2", "G2", "eU2", "U2", "dV2", "V2", "eps2"):
            tot[k] = tot.get(k, 0.0) + float(r[k])
    small = [r for r in rows if r["kind"] == "decoder.final_layernorm"]
    check(f"{tag}: the small tensor is counted at 16 bits per value", len(small) > 0 and all(
        float(r["bits"]) == 16.0 * float(r["values"]) and float(r["exact"]) == float(r["values"]) for r in small))
    cv = tot["values"] - tot["exact"]

    def sq(a, b):
        return math.sqrt(tot[a] / tot[b]) if tot.get(b, 0) > 0 else float("nan")

    res.update(bits=(tot["bits"] - 16 * tot["exact"]) / cv if cv > 0 else float("nan"),
               fixed=(tot["bits_fixed"] - 16 * tot["exact"]) / cv if cv > 0 else float("nan"),
               eA=sq("eA2", "A2"), eG=sq("eG2", "G2"), eU=sq("eU2", "U2"), dV=sq("dV2", "V2"), eps=sq("eps2", "A2"), rows=rows)
    print(f"[r{RANK}] {tag}: " + ", ".join(f"{k} {res[k]:.4f}" for k in ("bits", "fixed", "eA", "eG", "eU", "dV", "eps")), flush=True)
    return res


def test_glue():
    steps = 8
    res = {}
    for spec in ("Q:4", "Q:4:g128", "Q:4:g128h", "Q:2:sig", "QS:2", "E:1", "S", "K:0.05", "KR:0.15", "V:1"):
        tag = spec.replace(":", "")
        r = res[tag] = run_adam(spec, steps, tag)
        check(f"{tag}: plausible rate and errors", 0.05 < r["bits"] < 20 and 0 < r["eG"] < 3 and 0 < r["eU"] < 10 and r["dV"] == r["dV"]
              and r["eps"] == 0.0, f"bits {r['bits']:.3f}, e_G {r['eG']:.3f}, e_U {r['eU']:.3f}, |dv|/|v| {r['dV']:.3f}")
    for spec in ("S", "K:0.05", "KR:0.15", "E:1.5", "V:1.5", "QS:2", "Q:4"):
        tag = spec.replace(":", "") + "ef"
        r = res[tag] = run_adam(spec, steps, tag, ef=True)
        check(f"{tag}: residual logged", r["eps"] > 0, f"|eps|/|A| {r['eps']:.3f}")
    # fixed-length bits in the CSV: Q:4 = 4 per value + 16 per row (embedding piece: 300 rows; the 1-D tensor: 1 row)
    n_emb = PIECE[EMB][1] - PIECE[EMB][0]
    want = {"embedding.word_embeddings": 4.0 * n_emb + 16 * 300, "wide_bias": 4.0 * 70000 + 16}
    rows = [r for r in res["Q4"]["rows"] if r["kind"] in want]
    ok = len(rows) > 0 and all(float(r["bits_fixed"]) == want[r["kind"]] and float(r["bits"]) <= want[r["kind"]] + 15 * 16 for r in rows)
    check("Q4 in the glue: CSV fixed length = 4 per value + 16 per row; entropy count not above it (+ table)", ok,
          f"{len(rows)} rows, fixed {res['Q4']['fixed']:.4f}, entropy {res['Q4']['bits']:.4f} bits/value")
    # KR in the glue: bits = 16 x delivered + 1 per row, from the first coded step's message
    A, sent = res["KR0.15"]["first"][EMB]
    f, r2, nc = XA.row_layout(PIECE[EMB][0], n_emb, ASHAPES[EMB])
    kept_rows = XA.as_rows(sent, f, r2, nc).abs().sum(1) > 0
    cnt = XA.row_counts(f, n_emb, r2, nc, DEV)
    row = [r for r in res["KR0.15"]["rows"] if r["kind"] == "embedding.word_embeddings" and int(r["step"]) == 101][0]
    check("KR0.15 in the glue: CSV bits = 16 x delivered values + row mask (first coded step)",
          float(row["bits"]) == 16.0 * float(cnt[kept_rows].sum()) + r2 and int(kept_rows.sum()) == round(0.15 * r2),
          f"{int(kept_rows.sum())} of {r2} rows")
    # S in the glue: the message is mean|A| sign(A) per row of the piece (first coded step, no error feedback)
    A, sent = res["S"]["first"][EMB]
    Am = XA.as_rows(A, f, r2, nc)
    ref = XA.real((Am.double().abs().sum(1, keepdim=True) / cnt[:, None]).float() * torch.sign(Am), f, n_emb)
    check("S in the glue: message = per-row mean|A| sign(A) up to the bf16 buffer", rel(sent, ref) < 1e-2, f"rel diff {rel(sent, ref):.1e}")
    # a fine quantizer: the run follows the shadow
    r = run_adam("E:0.001", steps, "Efine")
    check("E at alpha 1e-3: message exact, decoded sum exact up to bf16, update and v follow the shadow",
          r["eA"] < 1e-2 and r["eG"] < 2e-2 and r["eU"] < 5e-2 and r["dV"] < 5e-2,
          f"e_A {r['eA']:.1e}, e_G {r['eG']:.1e}, e_U {r['eU']:.1e}, |dv|/|v| {r['dV']:.1e}")
    # the state check fires on a perturbed state
    cdc, st = XA._codec, r["adam"].state[r["mains"][0]]
    ts = [st["exp_avg"].float(), st["exp_avg_sq"].float()]
    same = cdc._mismatch(X.int_checksum(ts, DEV))
    if RANK == 1:
        st["exp_avg"][5] += 1e-3
    diff = cdc._mismatch(X.int_checksum(ts, DEV))
    check("adam_mismatch: 0 on identical states, 1 after one value of exp_avg changed on one datacenter", same == 0.0 and diff == 1.0,
          f"{same:g} / {diff:g}")
    # TransformerEngine's FusedAdam (the optimizer of the real runs)
    if fused_adam() is not None:
        r = run_adam("V:1", steps, "V1fused", ef=True, fused=True)
        check("V1 + EF with FusedAdam: plausible", 0.05 < r["bits"] < 20 and 0 < r["eU"] < 10, f"bits {r['bits']:.3f}, e_U {r['eU']:.3f}")
    return res


def test_bench(res):
    steps = 6
    ref = run_adam(None, steps, "plain", module=False)
    r = run_adam(None, steps, "bench", bench=True)
    same = all(torch.equal(a, b) for k in ("m", "v", "p") for a, b in zip(ref[k], r[k]))
    check("bench mode: Adam's m, v and the weights after 6 steps bitwise as without the module", same)
    rows = read_csv("bench", "xdc_adam_bench")
    stats = read_csv("bench", "xdc_adam_stats")
    labels = [c[0] for c in XA.bench_candidates()]
    emb = {(int(x["step"]), x["cand"]): x for x in rows if x["kind"] == "embedding.word_embeddings"}
    one = {(int(x["step"]), x["cand"]) for x in rows if x["kind"] == "wide_bias"}
    diag_steps = sorted({int(x["step"]) for x in rows})
    ok = diag_steps == [101, 103, 105] and all((s, c) in emb for s in diag_steps for c in labels)
    ok &= all(((s, c) in one) == (not c.startswith("R")) for s in diag_steps for c in labels) and len(labels) == len(set(labels))
    check("bench CSV: every candidate on every diagnostic step (R only for matrices)", ok, f"steps {diag_steps}, {len(rows)} rows, {len(labels)} candidates")
    n_emb = PIECE[EMB][1] - PIECE[EMB][0]
    e1 = emb[(101, "E1")]
    ratio = float(e1["eA2"]) / float(e1["A2"])
    check("bench E1 (per row): eA2 / A2 = 1/12 within 15%", abs(ratio * 12 - 1) < 0.15, f"{ratio:.4f}")
    q4 = emb[(101, "Q4max")]
    ok = float(q4["bits_fixed"]) == 4.0 * n_emb + 16 * 300 and float(q4["values"]) == n_emb
    q4g = emb[(101, "Q4g128")]
    ok &= float(q4g["bits_fixed"]) == 4.0 * n_emb + 16 * XA.q_groups(100, n_emb, 300, 256)
    check("bench Q4max / Q4g128: fixed length = 4 per value + 16 per row / per group", ok)
    # against the coded runs' first coded step (same state, same gradients, other dither seeds)
    worst = 0.0
    for cand, tag in (("E1", "E1"), ("Q4max", "Q4"), ("S", "S"), ("K0.05", "K0.05"), ("KR0.15", "KR0.15"), ("QS2", "QS2"), ("V1", "V1"),
                      ("Q4g128", "Q4g128"), ("Q4g128h", "Q4g128h"), ("Q2sig", "Q2sig")):
        crow = [x for x in res[tag]["rows"] if x["kind"] == "embedding.word_embeddings" and int(x["step"]) == 101][0]
        b = emb[(101, cand)]
        d_bits = abs(float(b["bits"]) / float(crow["bits"]) - 1)
        d_ea = abs(math.sqrt(float(b["eA2"]) / float(crow["eA2"])) - 1)
        d_eu = abs(math.sqrt(float(b["eU1_2"]) / float(crow["eU1_2"])) - 1)
        d_dn = abs(float(b["dn2"]) / float(crow["dn2"]) - 1)
        worst = max(worst, d_bits, d_ea, d_dn)
        check(f"bench {cand} = the coded run {tag} at its first coded step: bits within 5%, e_A within 10%, d_noise within 1e-3, "
              "one-step update error within 30%", d_bits < 0.05 and d_ea < 0.10 and d_dn < 1e-3 and d_eu < 0.30,
              f"bits {d_bits:.1e}, e_A {d_ea:.1e}, d_noise {d_dn:.1e}, e_U {d_eu:.1e}")
    st = [x for x in stats if x["kind"] == "embedding.word_embeddings"]
    ok = len(st) == 3 and all(float(x["rows"]) == 300 and float(x["zeroA"]) == 10 and float(x["zeroG"]) == 10 for x in st)
    ok &= all(0 < float(x["top1"]) < float(x["top5"]) < float(x["top25"]) < float(x["A2"]) for x in st)
    ok &= all(0.05 < float(x["dAB2"]) / (float(x["A2"]) + float(x["B2"])) < 1.0 for x in st)
    check("bench statistics: rows, exactly-zero rows, energy in the top rows, noise share", ok,
          str([(x["zeroA"], f"{float(x['top5']) / float(x['A2']):.2f}", f"{float(x['dAB2']) / (float(x['A2']) + float(x['B2'])):.2f}") for x in st]))


# ------------------------------------------------------------------------------------------------
# 3. Together with the Muon codec
# ------------------------------------------------------------------------------------------------

MSHAPES = {
    "module.decoder.layers.0.mlp.linear_fc1.weight": (96, 256),
    "module.decoder.layers.0.mlp.linear_fc2.weight": (256, 96),
}


def mgradient(name, t, shape):
    r, c = shape
    seed = zlib.crc32(f"{name}:{t}".encode()) % (2**31)
    g = gen_of(seed)
    U = torch.randn(r, 4, generator=g, device=DEV)
    V = torch.randn(4, c, generator=g, device=DEV)
    sig = U @ V / 4 + 0.3 * torch.randn(r, c, generator=g, device=DEV)
    g.manual_seed(seed + 1000 * (RANK + 1))
    return sig + 0.5 * torch.randn(r, c, generator=g, device=DEV)


def test_together():
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    steps, tag = 8, "together"
    out = os.path.join(OUT, tag)
    X.configure("B", 1.4, out, diag_every=2, gain_every=3, ef=True)
    XA.configure("V:1.5", out, diag_every=2, ef=True)
    names, models, mains, ranges, adam, aopt, agroup, agrad, owned = fake_adam_model()
    mnames = list(MSHAPES)
    mgrad = torch.zeros(sum(r * c for r, c in MSHAPES.values()) + 16, dtype=torch.bfloat16, device=DEV)
    mmodels, mmains, off = [], [], 8
    for name in mnames:
        r, c = MSHAPES[name]
        mp = torch.nn.Parameter(torch.zeros(r, c, dtype=torch.bfloat16, device=DEV))
        mp.main_grad = mgrad[off : off + r * c].view(r, c)
        off += r * c
        mmodels.append(mp)
        torch.manual_seed(7)
        mmains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
    muon = TensorParallelMuon(mmains, lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.0)
    chunk = SimpleNamespace(
        named_parameters=lambda: list(zip(mnames + names, mmodels + models)),
        ddp_config=SimpleNamespace(num_distributed_optimizer_instances=2),
    )
    aopt.model_chunks = [chunk]
    child = SimpleNamespace(optimizer=muon, float16_groups=[mmodels], fp32_from_float16_groups=[mmains])
    mopt = SimpleNamespace(chained_optimizers=[child], model_chunks=[chunk], distributed_optimizer_instance_id=RANK)
    group = SimpleNamespace(
        buckets=[SimpleNamespace(grad_data=mgrad, params_list=mmodels), agroup.buckets[0]],
        cached_grad_buffer_shard_list=[None, None],
        intra_distributed_optimizer_instance_size=1,
        intra_distributed_optimizer_instance_rank=0,
        inter_distributed_optimizer_instance_group=dist.group.WORLD,
        intra_distributed_optimizer_instance_group=INTRA,
    )
    ok_sum = ok_state = ok_warm = True
    ch_m = ch_a = False
    for t in range(steps):
        X.set_step(100 + t)
        XA.set_step(100 + t)
        for name, mp in zip(mnames, mmodels):
            mp.main_grad.copy_((mgradient(name, t, tuple(mp.shape)) / 2).to(torch.bfloat16))
        for name, mp in zip(names, models):
            mp.main_grad.copy_((agradient(name, t, tuple(mp.shape)) / 2).to(torch.bfloat16))
        own_m, own_a = mgrad.clone(), agrad.clone()
        X.on_grad_sync(group, dist.ReduceOp.SUM)
        XA.on_grad_sync(group, dist.ReduceOp.SUM)
        if t == 0:
            ok_warm &= torch.equal(mgrad, own_m) and torch.equal(agrad, own_a)
        else:
            ch_m |= not torch.equal(mgrad, own_m)
            ch_a |= not torch.equal(agrad, own_a)
            ok_warm &= torch.equal(agrad[~owned], own_a[~owned])
        dist.all_reduce(mgrad)
        dist.all_reduce(agrad)
        for mp, main in zip(mmodels, mmains):
            main.grad = mp.main_grad.float()
        for mp, main in zip(models, mains):
            r = ranges[mp]
            main.grad = mp.main_grad.reshape(-1)[r.start : r.end].float()
        X.before_step(mopt)
        muon.step()
        X.after_step(mopt)
        XA.before_step(aopt)
        adam.step()
        XA.after_step(aopt)
        ok_sum &= same_on_both(mgrad) and same_on_both(agrad)
        ok_state &= all(same_on_both(muon.state[p]["momentum_buffer"]) for p in mmains)
        ok_state &= all(same_on_both(adam.state[p][k]) for p in mains for k in ("exp_avg", "exp_avg_sq"))
    ncodec = (len(X._codec.entries), len(X._codec.recs), len(XA._codec.entries), len(XA._codec.recs))
    X.finish()
    XA.finish()
    check("together (B1.4 + EF and V1.5 + EF): both codecs code their own bucket, warm-up exact, other values untouched",
          ch_m and ch_a and ok_warm and ncodec == (2, 1, 3, 1), f"entries / shards {ncodec}")
    check("together: decoded sums, momenta and Adam's m, v bitwise identical on both datacenters", ok_sum and ok_state)
    mrows = list(csv.DictReader(open(os.path.join(out, f"xdc_r{RANK:03d}.csv"))))
    arows = read_csv(tag, "xdc_adam")
    flags = [float(r[k]) for r in mrows for k in ("mom_mismatch", "basis_mismatch") if r[k] not in ("", "nan")]
    flags += [float(r["adam_mismatch"]) for r in arows if r["adam_mismatch"] not in ("", "nan")]
    check("together: both CSVs written, all mismatch flags 0", len(mrows) > 0 and len(arows) > 0 and len(flags) > 0 and all(x == 0 for x in flags),
          f"{len(mrows)} + {len(arows)} rows, {len(flags)} flags")
    X._codec = None
    XA._codec = None


def test_untouched():
    """0002-xdc-adam.patch does not modify xdc_codec.py (brief L2, 2026-12-25: the module itself now changes in 0001, so
    the earlier sha256 identity with the L1 snapshot PREV_CODEC no longer holds); with XDC_ADAM unset the hooks are no-ops."""
    p2 = os.path.join(ROOT, "patches/optional/xdc-codec/megatron-lm/0002-xdc-adam.patch")
    touches = [ln.strip() for ln in open(p2) if ln.startswith("diff --git") and "xdc_codec.py" in ln] if os.path.exists(p2) else None
    check("0002-xdc-adam.patch leaves xdc_codec.py alone", touches == [], f"{p2}: {touches}")
    XA._codec = None
    names, models, mains, ranges, adam, opt, group, grad_data, owned = fake_adam_model()
    for mp in models:
        mp.main_grad.copy_(agradient("x", 0, tuple(mp.shape)).to(torch.bfloat16))
    before = grad_data.clone()
    XA.set_step(1)
    XA.on_grad_sync(group, dist.ReduceOp.SUM)
    XA.before_step(opt)
    XA.after_step(opt)
    XA.finish()
    check("xdc_adam not configured: enabled() False, every hook a no-op",
          not XA.enabled() and torch.equal(grad_data, before) and group.cached_grad_buffer_shard_list == [None])


# ------------------------------------------------------------------------------------------------
# 4. Timing of the Adam part (brief L11)
# ------------------------------------------------------------------------------------------------

# xdc_adam.py before brief L11 (A1's module, in the capstor code snapshot of brief L10, p-d3d51f0ec7df)
PREV_ADAM = os.environ.get("XDC_PREV_ADAM", "/capstor/scratch/cscs/yqin/mbcscs/code-l10/mb-c0e164ed2a_mlm-a0f793dfa4_p-d3d51f0ec7df/"
                           "3rdparty/Megatron-LM/megatron/core/optimizer/xdc_adam.py")
PREV_ADAM_SHA256 = "2bd1fde14399a09a2383720da90730971b1496df131d63653e19bf0d9fdae65a"
LINK_STEPS = 7
CSV_KEEP = [f for f in ("step", "instance", "kind", "parts", "values", "exact", "bits", "bits_fixed", "eA2", "A2", "eG2", "G2",
                        "eU2", "U2", "dV2", "V2", "eps2", "eU1_2", "U1_2", "dn2", "adam_mismatch")]


def gather2(x):
    xs = [torch.empty_like(x) for _ in range(WORLD)]
    dist.all_gather(xs, x.contiguous())
    return xs


def load_prev_adam():
    import importlib.util

    if not os.path.exists(PREV_ADAM):
        return None, "missing"
    sha = hashlib.sha256(open(PREV_ADAM, "rb").read()).hexdigest()
    if sha != PREV_ADAM_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("megatron.core.optimizer.xdc_adam_l10", PREV_ADAM)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def run_alink(mod, spec, steps, tag, ef=False, link=None, wire=0):
    """The glue with module mod (XA or the previous one) and scheme spec: per step the shard before the hook (own), after
    it (views), after the all-reduce (sum), the exact sum, the messages as sent (XA with a link: the module's debug
    record, gathered here as independent copies), Adam's state and weights."""
    out = os.path.join(OUT, tag)
    kw = {"link": link} if link else {}
    if wire:  # brief T2
        kw["wire"] = wire
    mod.configure(spec, out, diag_every=2, ef=ef, **kw)
    cdc = mod._codec
    if wire:  # the connection xdc_codec's wire option would give
        from megatron.core.optimizer import xdc_wire

        cdc.wx = xdc_wire.connect_pair(dist.group.WORLD, "lo")
    if link:
        cdc.debug = {}
    names, models, mains, ranges, adam, opt, group, grad_data, owned = fake_adam_model()
    R = dict(own=[], view=[], sum=[], exact=[], msg=[], state=[], applied=[], owned=owned)
    for t in range(steps):
        mod.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((agradient(name, t, tuple(mp.shape)) / 2).to(torch.bfloat16))
        own = grad_data.clone()
        exact = own.clone()
        dist.all_reduce(exact)
        mod.on_grad_sync(group, dist.ReduceOp.SUM)
        R["own"].append(own)
        R["view"].append(grad_data.clone())
        R["exact"].append(exact)
        dbg = getattr(cdc, "debug", None)  # the previous module has no debug record
        R["msg"].append({k: v.clone() for k, v in dbg.items()} if dbg else {})
        if dbg:
            dbg.clear()
        dist.all_reduce(grad_data)
        R["sum"].append(grad_data.clone())
        clip = 0.8 if t == 3 else 1.0
        for mp, main in zip(models, mains):
            r = ranges[mp]
            main.grad = mp.main_grad.reshape(-1)[r.start : r.end].float() * clip
        R["applied"].append([m.grad.clone() for m in mains])
        mod.before_step(opt)
        adam.step()
        mod.after_step(opt)
        R["state"].append([(adam.state[p]["exp_avg"].clone(), adam.state[p]["exp_avg_sq"].clone(), p.detach().clone())
                           for p in mains])
    mod.finish()
    if wire:
        cdc.wx.close()
    R["rows"] = read_csv(tag, "xdc_adam")
    R["cdc"], R["adam"], R["mains"] = cdc, adam, mains
    mod._codec = None
    return R


def same_states(Ra, Rb):
    return len(Ra["state"]) == len(Rb["state"]) and all(
        torch.equal(x, y) for sa, sb in zip(Ra["state"], Rb["state"]) for ta, tb in zip(sa, sb) for x, y in zip(ta, tb))


def test_link_parse():
    ok = XA.parse_scheme("X") == dict(kind="X", par=0.0, var="", spec="X")
    ok &= XA.parse_link("lag:1") == dict(kind="lag", d=1, spec="lag:1") and XA.parse_link("own:4")["d"] == 4
    ok &= XA.parse_link("own:inf") == dict(kind="own", d=None, spec="own:inf") and XA.parse_link("") is None and XA.parse_link(None) is None
    check("parse_scheme X; parse_link lag:d, own:d, own:inf", ok)
    bad = []
    for s in ("lag:0", "own:0", "own:x", "lag", "own:1:2", "pkt:1", "lag:inf", "lag:-1", "per:1", "own:1.5"):
        try:
            XA.parse_link(s)
            bad.append(s)
        except ValueError:
            pass
    for kw in (dict(scheme=None, bench=True, link="lag:1"), dict(scheme="X:1"), dict(scheme="X", link="lag:0")):
        try:
            XA.configure(**kw)
            bad.append(str(kw))
        except ValueError:
            pass
    XA.configure("X", None, link="own:2")
    acc = XA._codec.link == dict(kind="own", d=2, spec="own:2") and XA._cfg.get("link") is not None
    XA.configure("Q:4")
    acc &= XA._codec.link is None and "link" not in XA._cfg
    XA._codec = None
    check("link refusals (malformed; with bench mode; X with a parameter); configure keeps the link only when set",
          not bad and acc, f"{bad}")
    x = torch.randn(1000, device=DEV)
    xh, b, fx = XA.encode(XA.parse_scheme("X"), x, (0, 1, 1000), XA.row_counts(0, 1000, 1, 1000, DEV), gen_of(1))
    check("encode X: the message is the input itself, 16 bits per value", torch.equal(xh, x) and b == fx == 16.0 * 1000)


def link_checks(tag, R, kind, d, steps, P=None):
    """XDC_ADAM_LINK checks on the coded pieces: views bitwise against the formula built from copies gathered here, the
    decoded sum against it to bf16 rounding, totals up to what is in flight, Adam on the applied gradient."""
    entries = [e for e in R["cdc"].entries if e.coded]
    T = steps - 1
    ok_view = ok_small = True
    serr = terr = 0.0
    for e in entries:
        A, msg, S = {}, {}, {}
        for t in range(1, steps):
            A[t] = gather2(e.slice(R["own"][t]).float() * 2)  # both instances' own gradients (units of the mean)
            msg[t] = gather2(R["msg"][t][(e.name, e.start)])  # both messages as sent (buffer dtype)
            S[t] = e.slice(R["sum"][t]).double()
        for t in range(1, steps):
            view = e.slice(R["view"][t])
            late = d is not None and t > d
            if kind == "lag":
                want = msg[t - d][RANK] if late else torch.zeros_like(view)
                G = (msg[t - d][0].double() + msg[t - d][1].double()) if late else torch.zeros_like(S[t])
            elif RANK == 0:
                want = (A[t][0] - 0.5 * A[t - d][0] if late else A[t][0]).to(view.dtype)
            else:
                want = (0.5 * (msg[t - d][1].float() * 2)).to(view.dtype) if late else torch.zeros_like(view)
            if kind == "own":
                G = A[t][0].double() + ((msg[t - d][1].double() - 0.5 * A[t - d][0].double()) if late else 0.0)
            ok_view &= torch.equal(view, want)
            serr = max(serr, rel(S[t], G) if float(G.norm()) > 0 else float(S[t].norm()))
            if kind == "own" and d is None:
                ok_view &= torch.equal(S[t], A[t][0].double())  # never corrected: the sum is A's own gradient exactly
        tot = sum(S[t] for t in range(1, steps))
        if kind == "lag":
            want_tot = sum(msg[t][0].double() + msg[t][1].double() for t in range(1, T - d + 1))
        else:
            want_tot = sum(A[t][0].double() for t in range(1, steps))
            if d is not None:
                want_tot = want_tot + sum(msg[t][1].double() - 0.5 * A[t][0].double() for t in range(1, T - d + 1))
        terr = max(terr, rel(tot, want_tot))
    for e in R["cdc"].entries:  # small tensors exact and on time; everything outside the owned pieces untouched
        if not e.coded:
            ok_small &= all(torch.equal(e.slice(R["view"][t]), e.slice(R["own"][t])) for t in range(steps))
    ok_small &= all(torch.equal(R["view"][t][~R["owned"]], R["own"][t][~R["owned"]]) for t in range(steps))
    what = {"lag": f"the message of step n - {d} (0 before)", "own": "A: a_n - a_(n-d)/2, B: b_hat_(n-d)/2 (a_n / 0 before)"}[kind]
    if kind == "own" and d is None:
        what = "A: a_n, B: 0 (never corrected; the sum is a_n exactly)"
    check(f"{tag}: views bitwise = {what}, from copies gathered from both ranks", ok_view)
    check(f"{tag}: decoded sum = the formula to bf16 rounding; total = the sum up to what is in flight",
          serr < 1e-2 and terr < 1e-2, f"max rel {serr:.1e}, total {terr:.1e}")
    check(f"{tag}: small tensors exact and on time, the buffer outside the owned pieces untouched", ok_small)
    ok_m = all(same_on_both(m) and same_on_both(v) for st in R["state"] for m, v, _ in st)
    flags = [float(r["adam_mismatch"]) for r in R["rows"] if r["adam_mismatch"] not in ("", "nan")]
    check(f"{tag}: Adam's m and v bitwise identical on both datacenters every step, adam_mismatch flags 0",
          ok_m and len(flags) > 0 and all(f == 0 for f in flags))
    verr = 0.0  # the second moment sees the applied gradient
    b2 = R["adam"].param_groups[0]["betas"][1]
    for t in range(1, steps):
        for i, (_, v, _) in enumerate(R["state"][t]):
            g = R["applied"][t][i]
            verr = max(verr, rel(v, R["state"][t - 1][i][1] * b2 + (1 - b2) * g * g))
    check(f"{tag}: Adam's second moment = beta2 v + (1 - beta2) g^2 of the applied gradient", verr < 1e-5, f"max rel {verr:.1e}")
    if P is not None:  # the sender is unchanged: bits and message errors as in the run without the link
        same = len(R["rows"]) == len(P["rows"]) and all(
            r[k] == q[k] for r, q in zip(R["rows"], P["rows"]) for k in ("step", "kind", "bits", "bits_fixed", "eA2", "A2", "eps2"))
        check(f"{tag}: sender unchanged: CSV bits, bits_fixed, eA2, A2, eps2 = the run without the link, every step", same)


def test_link_glue():
    steps = LINK_STEPS
    Xr = run_alink(XA, "X", steps, "l11-X")
    ref = run_adam("X", steps, "l11-nomod", module=False, clip_step=3)
    ok = all(torch.equal(s, x) for s, x in zip(Xr["sum"], Xr["exact"]))
    last = Xr["state"][-1]
    ok &= all(torch.equal(ref["m"][i], last[i][0]) and torch.equal(ref["v"][i], last[i][1]) and torch.equal(ref["p"][i], last[i][2])
              for i in range(len(last)))
    bits = all(float(r["bits"]) == 16.0 * float(r["values"]) for r in Xr["rows"])
    check("X: the decoded sum = the exact all-reduce bitwise every step; Adam's m, v and weights = the run without the "
          "module bitwise; 16 bits per value", ok and bits)
    plain = {}
    for spec, ef in (("X", False), ("S", True), ("Q:4:g128", False)):
        plain[(spec, ef)] = Xr if spec == "X" else run_alink(XA, spec, steps, f"l11-{spec.replace(':', '')}{'ef' if ef else ''}", ef=ef)
    for spec, ef, link in (("X", False, "lag:1"), ("X", False, "lag:2"), ("X", False, "own:1"), ("X", False, "own:4"),
                           ("X", False, "own:inf"), ("S", True, "lag:1"), ("S", True, "own:2"), ("Q:4:g128", False, "own:1")):
        tag = f"{spec}{' + EF' if ef else ''} {link}"
        R = run_alink(XA, spec, steps, f"l11-{spec.replace(':', '')}{'ef' if ef else ''}-{link.replace(':', '')}", ef=ef, link=link)
        lk = XA.parse_link(link)
        link_checks(tag, R, lk["kind"], lk["d"], steps, plain[(spec, ef)])
    prev, info = load_prev_adam()
    check("previous xdc_adam module loaded (A1's, unchanged-paths comparison)", prev is not None, f"{PREV_ADAM}: {info}")
    if prev is not None:
        check("ADAM_FIELDS unchanged", tuple(XA.ADAM_FIELDS) == tuple(prev.ADAM_FIELDS))
        for spec, ef in (("Q:4:g128", False), ("S", True), ("V:1", False)):
            a = plain[(spec, ef)] if (spec, ef) in plain else run_alink(XA, spec, steps, f"l11-new-{spec.replace(':', '')}", ef=ef)
            c = run_alink(prev, spec, steps, f"l11-prev-{spec.replace(':', '')}{'ef' if ef else ''}", ef=ef)
            same = same_states(a, c) and all(torch.equal(x, y) for x, y in zip(a["sum"], c["sum"]))
            same &= len(a["rows"]) == len(c["rows"]) and all(r[k] == q[k] for r, q in zip(a["rows"], c["rows"]) for k in CSV_KEEP)
            check(f"{spec}{' + EF' if ef else ''} without a link: = the previous module bitwise (sums, Adam's m, v and weights "
                  f"every step; every CSV column but timings)", same, f"{len(a['rows'])} rows")


ORIG_ADAM = os.environ.get("XDC_ORIG_ADAM", "/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build/xdc_adam.orig.py")
ORIG_ADAM_SHA256 = "1d7d544b25cbcc5df4cf074be1a4059f1580d3a3eae343ad92d4c9b0716cbfff"  # the module before brief T2


def test_wire_glue():
    """Brief T2 (R4): scheme S with lag:1 as packed bytes over a TCP connection between the two processes. Option off =
    the module before brief T2, bitwise. Wire on: the sum after the all-reduce, Adam's m, v and weights bitwise equal to
    the emulator's run at every step, every CSV column but the timings, and with wire=2 zero elements differing from the
    emulator's all-reduce of the two late messages."""
    import importlib.util

    steps = LINK_STEPS
    orig, info = None, "missing"
    if os.path.exists(ORIG_ADAM):
        info = hashlib.sha256(open(ORIG_ADAM, "rb").read()).hexdigest()
        if info == ORIG_ADAM_SHA256:
            spec_o = importlib.util.spec_from_file_location("megatron.core.optimizer.xdc_adam_t1", ORIG_ADAM)
            orig = importlib.util.module_from_spec(spec_o)
            spec_o.loader.exec_module(orig)
    check("xdc_adam module before brief T2 loaded (wire off comparison)", orig is not None, f"{ORIG_ADAM}: {info[:16]}")
    for ef, link in ((True, "lag:1"), (False, "lag:1"), (True, None)):
        nm = f"S{' + EF' if ef else ''} {link or 'on time'}"
        tg = f"t2-S{'ef' if ef else ''}-{'lag1' if link else 'now'}"
        E = run_alink(XA, "S", steps, tg, ef=ef, link=link)
        if orig is not None:
            O = run_alink(orig, "S", steps, tg + "-orig", ef=ef, link=link)
            same = same_states(E, O) and all(torch.equal(x, y) for x, y in zip(E["sum"], O["sum"]))
            same &= len(E["rows"]) == len(O["rows"]) and all(r[k] == q[k] for r, q in zip(E["rows"], O["rows"]) for k in CSV_KEEP)
            check(f"wire off, {nm}: = the module before brief T2 bitwise (sums, Adam's m, v, weights; CSV but timings)", same)
        coded = sum(numel(s) if n not in PIECE else PIECE[n][1] - PIECE[n][0] for n, s in ASHAPES.items() if numel(s) >= XA.MIN_VALUES)
        for w in (2, 1):
            R = run_alink(XA, "S", steps, f"{tg}-wire{w}", ef=ef, link=link, wire=w)
            check(f"wire {w}, {nm}: the sum after the all-reduce bitwise = the emulator's every step",
                  len(R["sum"]) == steps and all(torch.equal(x, y) for x, y in zip(R["sum"], E["sum"])))
            check(f"wire {w}, {nm}: Adam's m, v and weights bitwise = the emulator's every step", same_states(R, E))
            check(f"wire {w}, {nm}: every CSV column but timings = the emulator's",
                  len(R["rows"]) == len(E["rows"]) and all(r[k] == q[k] for r, q in zip(R["rows"], E["rows"]) for k in CSV_KEEP),
                  f"{len(R['rows'])} rows")
            wr = read_csv(f"{tg}-wire{w}", "xdc_adam_wire")
            ok = len(wr) == steps - 1 and all(int(r["frames"]) == 1 and int(r["values"]) == coded and int(r["bytes"]) > coded // 8
                                              and int(r["mism"]) == (0 if w == 2 else -1) for r in wr)
            check(f"wire {w}, {nm}: wire CSV: a frame per coded step, {coded} values, mism "
                  f"{'0 in every step' if w == 2 else '-1 (not compared)'}", ok,
                  f"{8 * sum(int(r['bytes']) for r in wr) / max(coded * len(wr), 1):.3f} wire bits per value; mism {[r['mism'] for r in wr]}")
            fr = read_csv(f"{tg}-wire{w}", "xdc_adam_frames")
            check(f"wire {w}, {nm}: frame log: {steps - 1} sent, {steps - 2 if link else steps - 1} taken (lag: one step after)",
                  sum(r["dir"] == "tx" for r in fr) == steps - 1 and sum(r["dir"] == "rx" for r in fr) == (steps - 2 if link else steps - 1)
                  and all(int(r["seq"]) == XA.WIRE_SEQ for r in fr))
    for bad in (dict(scheme="S", link="lag:2", wire=1), dict(scheme="Q:4", link="lag:1", wire=1),
                dict(scheme="S", link="lag:1", wire=3), dict(scheme="S", link="own:1", wire=1)):
        try:
            XA.configure(**bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    XA._codec = None


def main():
    global INTRA
    groups = [dist.new_group([r]) for r in range(WORLD)]
    INTRA = groups[RANK]
    assert WORLD == 2, "run with NPROC=2 (two datacenters)"
    t0 = time.time()
    shared = {}

    def glue():
        shared["res"] = test_glue()

    def bench():
        test_bench(shared["res"])

    for name, fn in (("untouched", test_untouched), ("parse", test_parse), ("layout", test_layout), ("schemes", test_schemes),
                     ("adam-update", test_adam_update), ("glue", glue), ("bench", bench), ("together", test_together),
                     ("link-parse", test_link_parse), ("link-glue", test_link_glue), ("wire-glue", test_wire_glue)):
        if os.environ.get("XDC_TEST_ONLY") and name not in os.environ["XDC_TEST_ONLY"].split(","):  # brief T2: named sections
            continue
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
