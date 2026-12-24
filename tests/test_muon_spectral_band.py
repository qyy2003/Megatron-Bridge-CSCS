"""Unit tests of mode band of the muon-spectral patch set (launch.sh MUON_SPECTRAL=band:<lo>:<hi>:<a>, 2026-12-24):
damp_band_directions and TensorParallelMuon's spectral_lo (mode damp with a lower edge). 1 GPU:

    SNAP=<snapshot with muon-zero1,muon-spectral> TEST=tests/test_muon_spectral_band.py NPROC=1 sbatch tests/run_dion_tests.sbatch

(a) lo = 0: damp_band_directions(u, g, 0, f, a) == damp_top_directions(u, g, f, a) bitwise (f 0.01 / 0.1 / 0.5 / 1,
    a 0 / 0.25), u = Newton-Schulz of g as in Muon.
(b) The removed part u - band(u) equals (1 - a) x the projection of u on the singular vectors of g of ranks
    ceil(lo k) + 1 .. ceil(hi k), from an independent fp64 SVD (left vectors for wide g, right for tall); the kept
    part has no component in the band for a = 0, and the update outside the band does not change.
(c) a = 1: the update itself, bitwise.
(d) Wide, tall and square matrices; a random and a low-rank + noise g.
(e) TensorParallelMuon: one step with spectral_mode damp, spectral_lo > 0 = the plain Muon step with
    damp_band_directions applied to it (per matrix, no QKV split); spectral_lo = 0 (explicit) = damp bitwise over
    5 steps; invalid settings refused; OptimizerConfig.muon_spectral_lo reaches TensorParallelMuon's spectral_lo.
Prints [PASS]/[FAIL] lines and "ALL PASSED" (exit 0) or "FAILED: ..." (exit 1).
"""
import math
import sys

import torch

from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon, damp_band_directions, damp_top_directions
from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILED.append(name)


torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"


def band_projection(u, g, lo, hi):
    """Projection of u on g's singular directions of ranks ceil(lo k)+1 .. max(1, ceil(hi k)) (fp64 SVD)."""
    gd = g.double()
    k = min(gd.shape)
    r_hi = min(k, max(1, math.ceil(hi * k)))
    r_lo = min(k, max(0, math.ceil(lo * k)))
    U, _, Vh = torch.linalg.svd(gd, full_matrices=False)
    ud = u.double()
    if gd.size(0) < gd.size(1):  # wide: left singular vectors
        B = U[:, r_lo:r_hi]
        return B @ (B.T @ ud), r_lo, r_hi
    B = Vh[r_lo:r_hi].T
    return (ud @ B) @ B.T, r_lo, r_hi


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-300))


for m, n in ((256, 768), (768, 256), (300, 300), (96, 256), (256, 96)):
    k = min(m, n)
    full = torch.randn(m, n, device=dev)
    low = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    for gname, g in (("random", full), ("low-rank+noise", low)):
        tag = f"{m}x{n} {gname}"
        u = newton_schulz(g, steps=5)
        # (a) lo = 0 is damp, bitwise
        ok_a = True
        for f in (0.01, 0.1, 0.5, 1.0):
            for a in (0.0, 0.25):
                ok_a &= torch.equal(damp_band_directions(u, g, 0.0, f, a), damp_top_directions(u, g, f, a))
        check(f"(a) {tag}: band(0, f, a) == damp(f, a) bitwise (f 0.01/0.1/0.5/1, a 0/0.25)", ok_a)
        # (b) removed part = (1 - a) P_band u; nothing changes outside the band
        for lo, hi, a in ((0.5, 1.0, 0.0), (0.1, 1.0, 0.0), (0.01, 0.1, 0.25), (0.1, 0.5, 0.0), (0.25, 0.5, 2.0)):
            out = damp_band_directions(u, g, lo, hi, a)
            P, r_lo, r_hi = band_projection(u, g, lo, hi)
            removed = u.double() - out.double()
            e1 = rel(removed, (1.0 - a) * P) if a != 1.0 else float(removed.norm())
            outside = (out.double() - u.double()) + (1.0 - a) * P  # = 0 if only the band changed by (1 - a) P
            e2 = float(outside.norm() / u.double().norm())
            ok = e1 < 1e-5 and e2 < 1e-5
            detail = f"ranks {r_lo + 1}..{r_hi} of {k}: rel err of removed part {e1:.1e}, change outside the band {e2:.1e}"
            if a == 0.0:
                Pk, _, _ = band_projection(out, g, lo, hi)
                e3 = float(Pk.norm() / out.double().norm())
                ok &= e3 < 1e-5
                detail += f", kept part's band component {e3:.1e}"
            check(f"(b) {tag}: band({lo}, {hi}, {a}) removes exactly (1 - a) x the projection on the band", ok, detail)
        # (c) a = 1: unchanged
        check(f"(c) {tag}: a = 1 returns the update unchanged (bitwise)",
              torch.equal(damp_band_directions(u, g, 0.5, 1.0, 1.0), u) and torch.equal(damp_band_directions(u, g, 0.1, 0.5, 1.0), u))

# an empty band (ceil(lo k) = ceil(hi k)) leaves the update alone
g8 = torch.randn(8, 24, device=dev)
u8 = newton_schulz(g8, steps=5)
check("empty band (k 8, lo 0.51, hi 0.52): the update itself", damp_band_directions(u8, g8, 0.51, 0.52, 0.0) is u8)
# band(0.5, 1, 0) + band(0, 0.5, 0) removes everything the update has (k = 300 square, full rank)
gq = torch.randn(300, 300, device=dev)
uq = newton_schulz(gq, steps=5)
both = damp_band_directions(damp_band_directions(uq, gq, 0.5, 1.0, 0.0), gq, 0.0, 0.5, 0.0)
check("bands (0, 0.5] and (0.5, 1] together remove the whole update", float(both.norm() / uq.norm()) < 1e-5,
      f"(left {float(both.norm() / uq.norm()):.1e})")

# (e) the optimizer
def muon(ps, **kw):
    return TensorParallelMuon(ps, lr=0.01, weight_decay=0.0, split_qkv=False, fp32_matmul_prec="highest", **kw)


def make_params(seed=5):
    torch.manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(96, 256, device=dev)), torch.nn.Parameter(torch.randn(256, 96, device=dev))]


def grads(step, ps):
    g = torch.Generator(device=dev).manual_seed(100 + step)
    return [torch.randn(p.shape, device=dev, generator=g) for p in ps]


# one step from zero momentum: the update direction is NS(N) with N proportional to the gradient
lo, hi, a = 0.5, 1.0, 0.0
ps_ns, ps_band = make_params(), make_params()
w0 = [p.detach().clone() for p in ps_ns]
o_ns = muon(ps_ns)
o_band = muon(ps_band, spectral_mode="damp", spectral_param=hi, spectral_factor=a, spectral_lo=lo)
for o, ps in ((o_ns, ps_ns), (o_band, ps_band)):
    for p, gg in zip(ps, grads(0, ps)):
        p.grad = gg
    o.step()
ok, worst = True, 0.0
for w, pn, pb, gg in zip(w0, ps_ns, ps_band, grads(0, ps_ns)):
    d_ns, d_band = (w - pn.detach()), (w - pb.detach())
    expect = damp_band_directions(d_ns, gg, lo, hi, a)
    e = rel(d_band, expect)
    worst = max(worst, e)
    ok &= e < 1e-4
check("(e) TensorParallelMuon damp + spectral_lo 0.5 (band 0.5:1:0): first step = Muon's step with the band dropped", ok,
      f"(max rel diff {worst:.1e}; 96x256 and 256x96)")
# spectral_lo = 0 explicitly = damp without the argument, bitwise over 5 steps
ps_a, ps_b = make_params(), make_params()
o_a = muon(ps_a, spectral_mode="damp", spectral_param=0.1, spectral_factor=0.0)
o_b = muon(ps_b, spectral_mode="damp", spectral_param=0.1, spectral_factor=0.0, spectral_lo=0.0)
for t in range(5):
    for o, ps in ((o_a, ps_a), (o_b, ps_b)):
        for p, gg in zip(ps, grads(t, ps)):
            p.grad = gg
        o.step()
check("(e) spectral_lo = 0 = damp, weights bitwise after 5 steps", all(torch.equal(x, y) for x, y in zip(ps_a, ps_b)))
# band with lo > 0 differs from damp(hi) (sanity: the argument is used)
ps_c = make_params()
o_c = muon(ps_c, spectral_mode="damp", spectral_param=0.1, spectral_factor=0.0, spectral_lo=0.01)
for t in range(5):
    for p, gg in zip(ps_c, grads(t, ps_c)):
        p.grad = gg
    o_c.step()
check("(e) spectral_lo = 0.01 changes the run against damp:0.1:0", not all(torch.equal(x, y) for x, y in zip(ps_a, ps_c)))
for kw, what in ((dict(spectral_mode="ns", spectral_lo=0.5), "spectral_lo with mode ns"),
                 (dict(spectral_mode="adapt", spectral_param=0.0, spectral_factor=1.0, spectral_lo=0.5), "spectral_lo with mode adapt"),
                 (dict(spectral_mode="damp", spectral_param=0.5, spectral_factor=0.0, spectral_lo=0.5), "lo = hi"),
                 (dict(spectral_mode="damp", spectral_param=1.5, spectral_factor=0.0, spectral_lo=0.5), "hi > 1")):
    try:
        muon(make_params(), **kw)
        check(f"(e) refused: {what}", False)
    except ValueError:
        check(f"(e) refused: {what}", True)
# OptimizerConfig -> TensorParallelMuon kwargs
try:
    from megatron.core.optimizer.emerging_optimizers import _kwargs_from_config
    from megatron.core.optimizer.optimizer_config import OptimizerConfig

    cfg = OptimizerConfig(muon_spectral_mode="damp", muon_spectral_param=1.0, muon_spectral_factor=0.0, muon_spectral_lo=0.5)
    kw = _kwargs_from_config(TensorParallelMuon, "muon", cfg)
    check("(e) OptimizerConfig.muon_spectral_lo -> TensorParallelMuon spectral_lo",
          kw.get("spectral_lo") == 0.5 and kw.get("spectral_mode") == "damp" and kw.get("spectral_param") == 1.0,
          f"(spectral_lo {kw.get('spectral_lo')}, mode {kw.get('spectral_mode')}, param {kw.get('spectral_param')})")
    kw0 = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig())
    check("(e) OptimizerConfig default: spectral_lo 0.0, mode ns", kw0.get("spectral_lo") == 0.0 and kw0.get("spectral_mode") == "ns")
except Exception as e:  # report, do not crash the other checks
    check("(e) OptimizerConfig -> kwargs", False, repr(e))

print("ALL PASSED" if not FAILED else f"FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
