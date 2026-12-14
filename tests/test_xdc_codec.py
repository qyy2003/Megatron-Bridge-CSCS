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


def run_glue(spec_s, alpha, steps, tag, ef=False):
    out = os.path.join(OUT, tag)
    X.configure(spec_s, alpha, out, diag_every=2, gain_every=3, ef=ef)
    names, models, mains, muon, opt, group, grad_data = fake_model()
    ok_sum = ok_mom = ok_exact = ok_warm = ok_resid = True
    cum = None  # error feedback: sum over coded steps of (sent - own), units of A
    for t in range(steps):
        X.set_step(100 + t)
        for name, mp in zip(names, models):
            mp.main_grad.copy_((gradient(name, t, mp.shape) / 2).to(torch.bfloat16))
        exact = grad_data.clone()
        dist.all_reduce(exact)
        entries = X._codec.entries
        old = [e.resid.clone() for e in entries] if ef and entries is not None else None
        X.on_grad_sync(group, dist.ReduceOp.SUM)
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
        X.before_step(opt)
        muon.step()
        X.after_step(opt)
        ok_sum &= same_on_both(grad_data)
        ok_mom &= all(same_on_both(muon.state[p]["momentum_buffer"]) for p in mains)
        if t == 0:
            ok_warm &= torch.equal(grad_data, exact)
        else:
            rec = next(iter(X._codec.recs.values()))
            ok_exact &= torch.equal(rec.exact, exact)
    X.finish()
    if ef:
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
    tot = defaultdict(float)
    for r in rows:
        for k in ("values", "bits", "eA2", "A2", "eG2", "G2", "eO2", "O2", "eps2"):
            tot[k] += float(r[k])
    flags = [float(r[k]) for r in rows for k in ("mom_mismatch", "basis_mismatch") if r[k] not in ("", "nan")]
    check(f"{tag}: no momentum / basis mismatch flags", all(f == 0 for f in flags) and len(flags) > 0, f"{len(flags)} flags")
    res = dict(
        bits=tot["bits"] / max(tot["values"], 1),
        eA=math.sqrt(tot["eA2"] / tot["A2"]) if tot["A2"] else float("nan"),
        eG=math.sqrt(tot["eG2"] / tot["G2"]) if tot["G2"] else float("nan"),
        eO=math.sqrt(tot["eO2"] / tot["O2"]) if tot["O2"] else float("nan"),
        eps=math.sqrt(tot["eps2"] / tot["A2"]) if tot["A2"] else float("nan"),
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
    for name, fn in (("blocks", test_blocks), ("muon", test_muon), ("glue", test_glue), ("bench", test_bench),
                     ("timing", test_timing)):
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
