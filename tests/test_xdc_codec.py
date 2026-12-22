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
   spectral matrices (send / non-send, burst / hold, h 1 / 5); send without accumulator = _Part.encode (B).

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


def run_glue(spec_s, alpha, steps, tag, ef=False, clock=None, mod=None, record=None):
    """clock: two clocks 'k:h:mode' (B + EF); mod: the codec module (default: the snapshot's); record: a list that
    gets (decoded sum, momenta, weights) after every step and the CSV rows at the end."""
    M = X if mod is None else mod
    out = os.path.join(OUT, tag)
    if clock is None:
        M.configure(spec_s, alpha, out, diag_every=2, gain_every=3, ef=ef)
    else:
        M.configure(spec_s, alpha, out, diag_every=2, gain_every=3, ef=ef, clock=clock)
    ck = X.parse_clock(clock)
    if ck is not None:
        M._codec.debug = {}
    names, models, mains, muon, opt, group, grad_data = fake_model()
    ok_sum = ok_mom = ok_exact = ok_warm = ok_resid = ok_basis = ok_dsend = True
    cum = None  # error feedback: sum over coded steps of (sent - own), units of A
    tel = {}  # two clocks, per matrix, float64 sums over coded steps: pure messages, A, views as applied, views before bf16
    exp_bits = defaultdict(float)  # two clocks: (step, kind) -> bits counted here (send: all bins, else head bins)
    full_bits = defaultdict(float)  # (step, kind) -> bits of all bins
    for t in range(steps):
        M.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        exact = grad_data.clone()
        dist.all_reduce(exact)
        entries = M._codec.entries
        old = [e.resid.clone() for e in entries] if ef and ck is None and entries is not None else None
        M.on_grad_sync(group, dist.ReduceOp.SUM)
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
                ok_resid &= torch.equal(e.resid, (A + o) - sent)
                c += sent - A
        dist.all_reduce(grad_data)
        clip = 0.8 if t == 4 else 1.0
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float() * clip
        M.before_step(opt)
        if ck is not None and t >= 1:  # bits of this step's messages, counted independently of the codec
            hb = X.CLOCK_HEAD_BINS[ck[1]]
            for e in M._codec.entries:
                for p in e.parts:
                    bm = p.bmap()
                    allb = X.entropy_bits(p.q, bm, X.NB) + X.SIDE * X.NB
                    H = bm <= hb
                    head = X.entropy_bits(p.q[H], bm[H], X.NB) + X.SIDE * (hb + 1)
                    exp_bits[(100 + t, p.kind)] += allb if t % ck[0] == 0 else head
                    full_bits[(100 + t, p.kind)] += allb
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
        if t == 0:
            ok_warm &= torch.equal(grad_data, exact)
        else:
            rec = next(iter(M._codec.recs.values()))
            ok_exact &= torch.equal(rec.exact, exact)
    M.finish()
    if ck is not None:
        k, h, mode = ck
        cdc = M._codec
        tmax = hmax = vmax = 0.0
        for e in cdc.entries:
            s = tel[e.name]
            tmax = max(tmax, rel(s[1] - e.resid.double() - e.acc.double(), s[0]))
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
        tel = max(rel(c, -e.resid) for c, e in zip(cum, X._codec.entries))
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
        berr = max(abs(float(r["bits"]) - exp_bits[(int(r["step"]), r["kind"])]) / exp_bits[(int(r["step"]), r["kind"])]
                   for r in rows)
        check(f"{tag}: CSV bits = own count (send steps: all bins; else head bins only)", berr < 1e-9, f"max rel diff {berr:.1e}")
        fewer = all(float(r["bits"]) < full_bits[(int(r["step"]), r["kind"])] for r, s in zip(rows, sends) if not s)
        check(f"{tag}: non-send steps count fewer bits than all bins", fewer)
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
                for h in (1, 5):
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
                     ("twoclock", test_twoclock_replay), ("bench", test_bench), ("timing", test_timing)):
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
