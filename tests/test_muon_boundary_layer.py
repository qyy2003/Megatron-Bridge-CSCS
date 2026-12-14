"""Unit tests of the optional patch set muon-boundary-layer (mode "bl", BoundaryLayerAdapter in
emerging_optimizers.py), 1 GPU. Needs a snapshot with the sets muon-zero1,muon-spectral,muon-boundary-layer:

    SNAP=<snapshot> TEST=tests/test_muon_boundary_layer.py NPROC=1 sbatch tests/run_dion_tests.sbatch

Section (f) of tests/test_muon_spectral.py until 2026-12-10, when mode "bl" moved out of muon-spectral into its own
set (the monitor tests stay there and run without this set). Factors against a direct SVD, deadbeat at k = 1
(kappa = 1 / (1 - mu)), exact secant through TensorParallelMuon with weight decay and QKV parts, bit-identity with
plain Muon at k = 1e30, curvature within 10% and lower loss on a noisy quadratic, state save/load.
"""
import csv
import math
import os
import sys
import tempfile
import time

import torch

from megatron.core.optimizer.emerging_optimizers import BoundaryLayerAdapter, SpectralStepAdapter, TensorParallelMuon
from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILED.append(name)


torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
tmp_st = tempfile.mkdtemp()


def muon_run(**kw):  # = tests/test_muon_spectral.py section (e)
    torch.manual_seed(5)
    ps = [torch.nn.Parameter(torch.randn(96, 64, device=dev)), torch.nn.Parameter(torch.randn(64, 160, device=dev)),
          torch.nn.Parameter(torch.randn(192, 128, device=dev))]
    ps[2].is_qkv = True  # 2 query groups x (64 q + 16 k + 16 v) rows
    opt = TensorParallelMuon(ps, lr=0.01, split_qkv=True, is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
                             qkv_split_shapes=[64, 16, 16], **kw)
    g = torch.Generator(device=dev).manual_seed(6)
    for _ in range(7):
        for p in ps:
            p.grad = torch.randn(p.shape, device=dev, generator=g)
        opt.step()
    return ps, opt


plain_ps, _ = muon_run()

# ---------------------------------------------------------------------------------------------------------------
# (f) mode "bl" (2026-12-09): BoundaryLayerAdapter, f_i = min(1, k kappa sigma_i / (H_b lr o_i)), kappa = 1 / (1 - mu)
NB = len(SpectralStepAdapter.FRACS) + 1


def bl_preset(ad, key, upd, h):
    """Give part ``key`` the curvature h (scalar or per bin) as if estimated: OLS = IV = h."""
    st = ad._part(key, upd, -1)
    st["hnum"][:] = torch.as_tensor(h, dtype=torch.float64, device=upd.device)
    st["hden"][:] = 1.0
    return st


# (f1) the factors against a direct SVD (tall and wide), and no factors before a curvature exists
for m, n in ((96, 64), (64, 96)):
    k = min(m, n)
    gen = torch.Generator(device=dev).manual_seed(11)
    nest = (torch.randn(m, 8, device=dev, generator=gen) @ torch.randn(8, n, device=dev, generator=gen) * 3
            + 0.3 * torch.randn(m, n, device=dev, generator=gen))
    upd = newton_schulz(nest, steps=5)
    out0 = BoundaryLayerAdapter(1.0).update("w", upd, nest, nest, lr=0.05, momentum=0.9)
    check(f"bl {m}x{n}: no curvature yet -> update returned as is", out0 is upd)
    hb = 1e3 * 4.0 ** torch.arange(NB, dtype=torch.float64, device=dev)
    ad = BoundaryLayerAdapter(1.0)
    bl_preset(ad, "w", upd, hb)
    out = ad.update("w", upd, nest, nest, lr=0.05, momentum=0.9)
    U, S, Vh = torch.linalg.svd(nest.double(), full_matrices=False)
    o = ((U.t() @ upd.double()) * Vh).sum(1)  # u_i^T O v_i
    f = (1.0 * 10.0 * S / (hb[SpectralStepAdapter.bin_index(k, dev)] * 0.05 * o)).clamp(max=1.0)
    exp = upd.double() @ (Vh.t() * f) @ Vh if m >= n else (U * f) @ U.t() @ upd.double()
    err = float((out.double() - exp).abs().max() / upd.abs().max())
    check(f"bl {m}x{n}: f_i = min(1, k sigma_i / ((1 - mu) H_b lr o_i)) against a direct SVD (mu 0.9: kappa 10)",
          err < 1e-4 and int((f < 1).sum()) > 0 and int((f == 1).sum()) > 0,
          f"(max rel. diff {err:.1e}; {int((f < 1).sum())} of {k} directions f < 1, min f {float(f.min()):.2e})")


# (f2) kappa: inside the layer the loop is linear; k = 1 is deadbeat (x -> -mu x -> 0), k = 0.5 follows the
# scalar recursion. Noiseless isotropic quadratic (curvature h), exact H preset, every direction inside the layer.
def scalar_ratios(k, mu, steps):
    a, x, mm, out = k / (1 - mu), 1.0, 0.0, []
    for _ in range(steps):
        mm = mu * mm + (1 - mu) * x
        x = x - a * ((1 - mu) * x + mu * mm)
        out.append(abs(x))
    return out


def bl_linear(k, steps, mu=0.95, lr=0.1, h=2.0, m=64, n=128):
    gen = torch.Generator(device=dev).manual_seed(12)
    x = 1e-3 * torch.randn(m, n, device=dev, dtype=torch.float64, generator=gen)  # distance to the optimum
    x0, mom, ad, ratios = float(x.norm()), torch.zeros_like(x), BoundaryLayerAdapter(k), []
    for t in range(steps):
        g = h * x
        mom.lerp_(g, 1 - mu)
        nest = g.lerp(mom, mu)
        upd = newton_schulz(nest.float(), steps=5)
        if t == 0:
            bl_preset(ad, "w", upd, h)
        out = ad.update("w", upd, nest.float(), g.float(), lr=lr, momentum=mu)
        x = x - lr * out.double()
        ratios.append(float(x.norm()) / x0)
    return ratios


r1 = bl_linear(1.0, 2)
check("bl k=1 deadbeat: |x| after step 1 = mu |x0| (overshoot), after step 2 ~ 0",
      abs(r1[0] - 0.95) < 1e-4 and r1[1] < 1e-4, f"(ratios {r1[0]:.6f}, {r1[1]:.2e}; kappa = 1 would give 0.9025 after step 1)")
r5, t5 = bl_linear(0.5, 3), scalar_ratios(0.5, 0.95, 3)
check("bl k=0.5: |x| / |x0| follows the scalar linear recursion with kappa = 1 / (1 - mu)",
      max(abs(a - b) for a, b in zip(r5, t5)) < 1e-4, f"({[round(v, 6) for v in r5]} vs {[round(v, 6) for v in t5]})")


# (f3) the secant through TensorParallelMuon (lr from the group, decoupled weight decay, QKV parts): noiseless
# isotropic quadratic, so OLS = IV = h exactly in every part and bin with an estimate
def bl_muon_quadratic(h=3.0, steps=8, wd=0.1, lr=0.01):
    torch.manual_seed(7)
    ps = [torch.nn.Parameter(torch.randn(s, device=dev)) for s in ((96, 64), (64, 160), (192, 128))]
    ps[2].is_qkv = True
    targets = [p.detach() + 0.05 * torch.randn_like(p) for p in ps]
    opt = TensorParallelMuon(ps, lr=lr, weight_decay=wd, split_qkv=True, is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
                             qkv_split_shapes=[64, 16, 16], spectral_mode="bl", spectral_param=1.0)
    for _ in range(steps):
        for p, w in zip(ps, targets):
            p.grad = h * (p.detach() - w)
        opt.step()
    worst, nbins = 0.0, 0
    for key in opt.spectral_adapter.order:
        num, den = opt.spectral_adapter.parts[key]["hnum"], opt.spectral_adapter.parts[key]["hden"]
        has = den[0] > 0
        for est in (num[0][has] / den[0][has], num[1][has] / den[1][has]):
            worst = max(worst, float((est / h - 1).abs().max()))
        nbins += int(has.sum())
    return worst, nbins, len(opt.spectral_adapter.order)


worst, nbins, nparts = bl_muon_quadratic()
check("bl TensorParallelMuon, noiseless isotropic quadratic, weight decay 0.1, QKV split: OLS = IV = h in every part and bin",
      worst < 1e-3 and nparts == 5 and nbins >= 5 * 6, f"(max rel. error {worst:.1e} over {nbins} bins of {nparts} parts)")

# (f4) k huge: f = 1 everywhere, so training is bit-identical to plain Muon (curvature still estimated and logged)
bl_ps, bl_opt = muon_run(spectral_mode="bl", spectral_param=1e30, spectral_log_dir=os.path.join(tmp_st, "bl"))
bl_opt.spectral_adapter.log_file.close()
check("bl k=1e30, TensorParallelMuon: weights bit-identical to plain Muon after 7 steps",
      all(torch.equal(a, b) for a, b in zip(plain_ps, bl_ps)),
      f"(max diff {max(float((a - b).abs().max()) for a, b in zip(plain_ps, bl_ps)):.1e})")
rows = list(csv.DictReader(open(os.path.join(tmp_st, "bl", "adapt_r000.csv"))))
head = open(os.path.join(tmp_st, "bl", "adapt_r000.csv")).readline().strip()
groups = sorted({(int(r["rows"]), int(r["cols"]), int(r["part"])) for r in rows})
check("bl log: header = adapt columns + f_lt1,hhat,hhat_parts,sec_dirs,dg_p,p_p,dg_z,p_z; 5 parts x 8 bins x 7 steps",
      head == BoundaryLayerAdapter.FIELDS and head.startswith(SpectralStepAdapter.FIELDS) and len(rows) == 5 * 8 * 7
      and groups == [(32, 128, 1), (32, 128, 2), (64, 160, -1), (96, 64, -1), (128, 128, 0)], f"({len(rows)} rows)")
check("bl log: secant from step 3 on, scored directions from step 2 on, f = 1 everywhere with k = 1e30",
      all(int(r["sec_dirs"]) == (int(r["dirs"]) if int(r["step"]) >= 3 else 0) for r in rows)
      and all(int(r["dirs_after"]) == (int(r["dirs"]) if int(r["step"]) >= 2 else 0) for r in rows)
      and all(int(r["f_lt1"]) == 0 and float(r["min_c"]) in (1.0, float("inf")) for r in rows))
try:
    TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], nesterov=False, spectral_mode="bl", spectral_param=1.0)
    check("bl without Nesterov refused", False)
except ValueError:
    check("bl without Nesterov refused", True)


# (f5) noisy isotropic quadratic (curvature h, gradient noise s0 sqrt(h)) at an lr where Muon hops: H within 10% in
# every bin; BL k = 1 lowers the loss and the slope magnitude after the step (chatter amplitude, abs_after).
def bl_toy(k, h, steps=600, lr=0.01, s0=1e-4, mu=0.95, m=64, n=128, seed=3):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = 0.02 * torch.randn(m, n, device=dev, dtype=torch.float64, generator=gen)
    mom = torch.zeros(m, n, device=dev)
    log_dir = tempfile.mkdtemp()
    ad = BoundaryLayerAdapter(k, log_dir=log_dir)
    losses, hs = [], []
    for t in range(steps):
        losses.append(float(0.5 * h * (x * x).sum()))
        g = (h * x + s0 * math.sqrt(h) * torch.randn(m, n, device=dev, dtype=torch.float64, generator=gen)).float()
        mom.lerp_(g, 1 - mu)
        nest = g.lerp(mom, mu)
        out = ad.update("w", newton_schulz(nest, steps=5), nest, g, lr=lr, momentum=mu)
        ad.end_step()
        hs.append(ad.curvature(ad.parts["w"]).cpu())
        x = x - lr * out.double()
    ad.log_file.close()
    rows = [r for r in csv.DictReader(open(os.path.join(log_dir, "adapt_r000.csv"))) if int(r["step"]) > steps - 200]
    tot = lambda col, bins=range(NB): sum(float(r[col]) for r in rows if int(r["bin"]) in bins)
    est = torch.stack(hs[-200:])
    ols = ad.parts["w"]["hnum"][0] / ad.parts["w"]["hden"][0]
    return dict(loss=sum(losses[-200:]) / 200, h=est.nanmean(0) / h, ols=(ols / h).cpu(), abs_after=tot("abs_after"),
                uphill=tot("uphill") / tot("dirs_after"), uphill_top=tot("uphill", range(5)) / tot("dirs_after", range(5)),
                f_lt1=tot("f_lt1") / tot("dirs"))


for h in (1.0, 4.0):
    mu_, bl1 = bl_toy(1e30, h), bl_toy(1.0, h)
    for name, r in (("Muon (k=1e30)", mu_), ("BL k=1", bl1)):
        hv = r["h"][~torch.isnan(r["h"])]
        check(f"bl toy h={h}, {name}: H within 10% of h in every bin (mean of the last 200 steps)",
              hv.numel() == 7 and float((hv - 1).abs().max()) < 0.1, f"(H/h per bin {[round(float(v), 3) for v in r['h']]})")
        print(f"[INFO] bl toy h={h}, {name}: loss {r['loss']:.3e}, abs_after {r['abs_after']:.3e}, uphill {r['uphill']:.3f} "
              f"(top 5 bins {r['uphill_top']:.3f}), share f<1 {r['f_lt1']:.3f}, OLS/h now {[round(float(v), 3) for v in r['ols']]}", flush=True)
    check(f"bl toy h={h}: BL k=1 lowers the loss (< 0.5 x Muon's) and the slope magnitude after the step (< 0.6 x)",
          bl1["loss"] < 0.5 * mu_["loss"] and bl1["abs_after"] < 0.6 * mu_["abs_after"] and bl1["f_lt1"] > 0.5,
          f"(loss {bl1['loss']:.3e} vs {mu_['loss']:.3e}, abs_after {bl1['abs_after']:.3e} vs {mu_['abs_after']:.3e})")
    print(f"[INFO] bl toy h={h}: uphill share Muon {mu_['uphill']:.3f}, BL k=1 {bl1['uphill']:.3f} (the deadbeat step "
          f"overshoots by design: x -> -mu x -> 0)", flush=True)
r05 = bl_toy(0.5, 1.0)
print(f"[INFO] bl toy h=1, BL k=0.5: loss {r05['loss']:.3e}, abs_after {r05['abs_after']:.3e}, uphill {r05['uphill']:.3f}, "
      f"H/h {[round(float(v), 3) for v in r05['h']]}, OLS/h {[round(float(v), 3) for v in r05['ols']]}", flush=True)


# (f6) state: saved every 50 steps with the H sums, loaded by a new adapter
d_bl = tempfile.mkdtemp()
ad_a = BoundaryLayerAdapter(1.0, log_dir=d_bl)
gen = torch.Generator(device=dev).manual_seed(21)
xs = 0.02 * torch.randn(64, 128, device=dev, generator=gen)
mom = torch.zeros_like(xs)
for t in range(50):
    g = xs + 1e-4 * torch.randn(64, 128, device=dev, generator=gen)
    mom.lerp_(g, 0.05)
    nest = g.lerp(mom, 0.95)
    xs = xs - 0.01 * ad_a.update("w", newton_schulz(nest, steps=5), nest, g, lr=0.01, momentum=0.95)
    ad_a.end_step()
ad_a.log_file.close()
ad_b = BoundaryLayerAdapter(1.0, log_dir=d_bl)
ad_b._part("w", xs, -1)
check("bl state: step, H sums saved at step 50 and loaded",
      ad_b.step == 50 and all(torch.equal(ad_b.parts["w"][nm], ad_a.parts["w"][nm]) for nm in ("hnum", "hden"))
      and float(ad_a.parts["w"]["hden"][0].abs().max()) > 0)
ad_b.log_file.close()

# INFO: anisotropic curvature (h = 10 on 7 orthonormal rank-1 directions u_j v_j^T, 1 elsewhere). The momentum's
# directions rotate between steps and the curvature couples them, so a bin's secant also sees displacement outside its
# directions: the estimate is not the bin's curvature (README of analysis/2026-12-09-muon-boundary-layer).
def bl_aniso(k, steps=1000, r=7, hhi=10.0, lr=0.01, s0=1e-3, mu=0.95, m=64, n=128, seed=4):
    gen = torch.Generator(device=dev).manual_seed(seed)
    uj = torch.linalg.qr(torch.randn(m, r, device=dev, dtype=torch.float64, generator=gen))[0]
    vj = torch.linalg.qr(torch.randn(n, r, device=dev, dtype=torch.float64, generator=gen))[0]
    x = 0.02 * torch.randn(m, n, device=dev, dtype=torch.float64, generator=gen)
    mom, ad, losses, hs = torch.zeros(m, n, device=dev), BoundaryLayerAdapter(k), [], []
    for t in range(steps):
        y = ((uj.t() @ x) * vj.t()).sum(1)
        losses.append(float(0.5 * (x * x).sum() + 0.5 * (hhi - 1) * (y * y).sum()))
        noise = s0 * torch.randn(m, n, device=dev, dtype=torch.float64, generator=gen) + (uj * (
            s0 * (math.sqrt(hhi) - 1) * torch.randn(r, device=dev, dtype=torch.float64, generator=gen))) @ vj.t()
        g = (x + (uj * ((hhi - 1) * y)) @ vj.t() + noise).float()
        mom.lerp_(g, 1 - mu)
        nest = g.lerp(mom, mu)
        x = x - lr * ad.update("w", newton_schulz(nest, steps=5), nest, g, lr=lr, momentum=mu).double()
        ad.end_step()
        hs.append(ad.curvature(ad.parts["w"]).cpu())
    return sum(losses[-300:]) / 300, torch.stack(hs[-300:]).nanmean(0)


for name, kk in (("Muon (k=1e30)", 1e30), ("BL k=1", 1.0)):
    loss_a, h_a = bl_aniso(kk)
    print(f"[INFO] bl anisotropic toy, {name}: loss {loss_a:.3e}, H per bin {[round(float(v), 2) for v in h_a]} "
          f"(true: 10 in bins 0, 2-4 if the top 7 are the stiff directions, 1 in bins 5-7)", flush=True)

# time per matrix (TF32 on, as in training) vs Newton-Schulz
torch.backends.cuda.matmul.allow_tf32 = True
TIMED = SpectralStepAdapter(0.05, 0.05, log_dir=os.path.join(tmp_st, "timing"))
TIMED_BL = BoundaryLayerAdapter(1.0, log_dir=os.path.join(tmp_st, "timing_bl"))  # "NS5+bl": scored, secant, new set
# 0.8B: 7168x1024, 1024x3584, 2048x1024; 9B: 24576x4096 (MLP fc1), 4096x12288 (fc2), 12352x4096 (GDN in_proj),
# 4096x4096; 35B-A3B: 1024x2048 / 2048x512 (one expert's fc1 / fc2), 12352x2048. "NS5+adapt" (armed and scored
# every step) for comparison
for m, n in ((7168, 1024), (1024, 3584), (2048, 1024), (24576, 4096), (4096, 12288), (12352, 4096), (4096, 4096),
             (1024, 2048), (2048, 512), (12352, 2048)):
    g = torch.randn(m, n, device=dev)
    for name, fn in (("NS5", lambda x: newton_schulz(x, steps=5)),
                     ("NS5+adapt", lambda x: TIMED.update((x.size(0), x.size(1)), newton_schulz(x, steps=5), x, x)),
                     ("NS5+bl", lambda x: TIMED_BL.update((x.size(0), x.size(1)), newton_schulz(x, steps=5), x, x,
                                                          lr=1e-3, momentum=0.95, decay=1e-4, weight=x))):
        fn(g)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            fn(g)
        torch.cuda.synchronize()
        print(f"[INFO] {m}x{n} {name}: {(time.time() - t0) / 5 * 1e3:.1f} ms", flush=True)
print("ALL PASSED" if not FAILED else f"FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
