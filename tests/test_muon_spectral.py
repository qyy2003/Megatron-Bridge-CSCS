"""Unit tests of the muon-spectral patch set (spectral_update, damp_top_directions and
SpectralStepAdapter in emerging_optimizers.py), 1 GPU.

    SNAP=<snapshot with muon-zero1,muon-spectral> TEST=tests/test_muon_spectral.py NPROC=1 sbatch tests/run_dion_tests.sbatch

The measurement stagger (2026-12-08) is checked against tests/muon_spectral_adapter_v1.py, a copy of the
adapter before it. Mode "bl" (BoundaryLayerAdapter) is in its own set since 2026-12-10, with its tests (the former
section (f)) in tests/test_muon_boundary_layer.py; this file runs on muon-spectral without that set.
Section (g): mode nesthead (MUON_SPECTRAL=nesthead:<frac>, 2026-12-24, analysis/2026-12-22-wan-link-model/
BRIEF_split_tests.md S3): nesterov_head_input and TensorParallelMuon(spectral_nesthead=<frac>).
Section (h): the nesthead look-ahead k (MUON_SPECTRAL=nesthead:<frac>:<k>, 2026-12-27, analysis/2026-12-25-adaptive-
link-codec THEORY_link.md 14 point 3): k = 0 = nesthead of 2026-12-24 bitwise, k = 1 = mode ns bitwise, k = 2 / 3 =
mu^k buf + (1 - mu^k) g in the bulk block of buf's basis and plain Muon's input outside it.
Section (i): nesthead late (MUON_SPECTRAL=nesthead:<frac>:<k>:<d>, 2026-12-27): d = 0 = the module before the change
(tests/muon_spectral_eo_before_late.py) bitwise; d = 1 = N_std in the head block and mu^k M_(n-1) + (1 - mu^k) G_(n-1) in the
bulk block of this step's buf basis, N_std on the first step and after a load_state_dict, momenta = plain Muon bitwise.
Section (j): nesthead late basis (MUON_SPECTRAL=nesthead:<frac>:<k>:1:<basis>, 2026-12-27): basis buf / omitted (d 0 and 1) =
the module before the change (tests/muon_spectral_eo_before_basis.py) bitwise; nest / prev = the late input with the head
spanned by N_std,n / by S_(n-1) = mu^2 M_(n-1) + (1 - mu^2) G_(n-1) (factors kept from step n - 1), against the formula and
bitwise against nesterov_head_late_input with buf replaced; frac 0 = the whole input one step late; load_state_dict clears.
"""
import math
import os
import sys
import tempfile
import time

import torch

from megatron.core.optimizer.emerging_optimizers import SpectralStepAdapter, damp_top_directions, spectral_update
from emerging_optimizers.orthogonalized_optimizers.muon_utils import newton_schulz

FAILED = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def svals(x):
    return torch.linalg.svdvals(x.double())


def cos(a, b):
    return float((a.double() * b.double()).sum() / (a.double().norm() * b.double().norm()))


torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
for m, n in ((512, 256), (256, 512), (300, 300)):
    k = min(m, n)
    full = torch.randn(m, n, device=dev)
    low = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    for gname, g in (("random", full), ("low-rank+noise", low)):
        tag = f"{m}x{n} {gname}"
        sg = svals(g)
        kept = sg > 1e-4 * sg.max()  # directions the update keeps (smaller ones count as numerically zero)
        nk = int(kept.sum())
        pol = spectral_update(g, "polar", 0.0)
        s = svals(pol)[:nk]
        check(f"polar {tag}: the {nk} kept singular values all equal", float(s.max() - s.min()) < 1e-3 * float(s.max()),
              f"(min {float(s.min()):.4f}, max {float(s.max()):.4f})")
        check(f"polar {tag}: Frobenius norm sqrt(k)", abs(float(pol.norm()) - math.sqrt(k)) < 1e-3 * math.sqrt(k))
        ns = newton_schulz(g, steps=5)
        c = cos(pol, ns)
        if gname == "random" and m != n:
            check(f"polar {tag}: same direction as Newton-Schulz (5 quintic steps)", c > 0.95, f"(cos {c:.4f})")
        else:  # NS under-weights directions below ~1e-3 of the largest: no exact match expected
            print(f"[INFO] polar {tag}: cos with Newton-Schulz {c:.4f}", flush=True)
        p1 = spectral_update(g, "power", 1.0)
        c = cos(p1, g)
        check(f"power p=1 {tag}: = normalized gradient", c > 0.9999, f"(cos {c:.6f})")
        ph = spectral_update(g, "power", 0.5)
        sh = svals(ph)
        ratio = sh[:nk] / sg[:nk].sqrt()
        check(f"power p=0.5 {tag}: singular values proportional to sqrt(s)",
              float(ratio.std() / ratio.mean()) < 1e-3, f"(rel. spread {float(ratio.std() / ratio.mean()):.1e})")
        r = math.ceil(0.25 * k)
        top = spectral_update(g, "top", 0.25)
        st = svals(top)
        check(f"top 1/4 {tag}: exactly r={r} equal non-zero singular values, norm sqrt(k)",
              int((st > 1e-3 * st.max()).sum()) == r and float(st[:r].std() / st[:r].mean()) < 1e-3
              and abs(float(top.norm()) - math.sqrt(k)) < 1e-3 * math.sqrt(k),
              f"(non-zero {int((st > 1e-3 * st.max()).sum())}, value {float(st[0]):.3f} = sqrt(k/r) {math.sqrt(k / r):.3f})")
        # top directions = those of the gradient: projection of top onto the top-r subspace of g
        u, _, vh = torch.linalg.svd(g.double(), full_matrices=False)
        proj = u[:, :r] @ (u[:, :r].T @ top.double() @ vh[:r].T) @ vh[:r]
        check(f"top 1/4 {tag}: lies in the gradient's top-r singular subspace",
              float((proj - top.double()).norm() / top.norm()) < 1e-3)
        # damp: Newton-Schulz with the step along the gradient's top directions multiplied by a factor
        rd = math.ceil(0.01 * k)
        damped = damp_top_directions(ns, g, 0.01, 0.25)
        cn = torch.einsum("ik,ij,kj->k", u, ns.double(), vh)  # u_i^T X v_i of every singular direction
        cd = torch.einsum("ik,ij,kj->k", u, damped.double(), vh)
        check(f"damp 1% x0.25 {tag}: top r={rd} directions scaled by 0.25",
              float((cd[:rd] / cn[:rd] - 0.25).abs().max()) < 1e-3, f"(ratios {[round(float(x), 4) for x in (cd[:rd] / cn[:rd])[:3]]})")
        check(f"damp 1% x0.25 {tag}: other directions unchanged",
              float((cd[rd:] - cn[rd:]).abs().max()) < 1e-3 * float(cn.abs().max()),
              f"(max change {float((cd[rd:] - cn[rd:]).abs().max()):.1e})")
        removed = (ns - damped).double()
        proj = u[:, :rd] @ (u[:, :rd].T @ removed @ vh[:rd].T) @ vh[:rd]
        check(f"damp 1% x0.25 {tag}: only the top-r subspace changes",
              float((proj - removed).norm() / removed.norm()) < 1e-3)
        check(f"damp factor 1 {tag}: unchanged", float((damp_top_directions(ns, g, 0.01, 1.0) - ns).abs().max()) < 1e-5)
# adapt: per-rank step factors steered by the slope after each step (SpectralStepAdapter)
for m, n in ((512, 256), (256, 512), (300, 300)):
    tag = f"{m}x{n}"
    k = min(m, n)
    nest = torch.randn(m, n, device=dev) + 3.0 * torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev)
    ns = newton_schulz(nest, steps=5)
    u, sv, vh = torch.linalg.svd(nest.double(), full_matrices=False)
    p_ns = torch.einsum("ik,ij,kj->k", u, ns.double(), vh)  # Newton-Schulz factor per direction
    idx = SpectralStepAdapter.bin_index(k, dev)
    nb = int(idx.max()) + 1
    check(f"adapt {tag}: bins", nb == 8 and int((idx == 0).sum()) == 1 and int((idx <= 1).sum()) == math.ceil(0.01 * k)
          and int((idx <= 4).sum()) == math.ceil(0.10 * k) and bool((idx[1:] >= idx[:-1]).all()))

    # gain 0: measures only. The slopes it sums are <g2, direction i of the previous update>.
    ad = SpectralStepAdapter(0.0, 0.05, beta=0.0)
    out = ad.update("w", ns, nest, torch.randn(m, n, device=dev))
    check(f"adapt gain 0 {tag}: update returned as is", out is ns)
    g2 = torch.randn(m, n, device=dev)
    out = ad.update("w", ns, nest, g2)
    a = p_ns * torch.einsum("ik,ij,kj->k", u, g2.double(), vh)
    want_a = torch.zeros(nb, dtype=torch.float64, device=dev).index_add_(0, idx, a)
    want_d = torch.zeros(nb, dtype=torch.float64, device=dev).index_add_(0, idx, a.abs())
    st = ad.parts["w"]
    check(f"adapt gain 0 {tag}: slopes after the step per bin",
          float((st["num"] - want_a).abs().max()) < 1e-6 * float(want_d.max()) and float((st["den"] - want_d).abs().max()) < 1e-6 * float(want_d.max()),
          f"max err {float((st['num'] - want_a).abs().max()):.2e} of {float(want_d.max()):.2e}")
    check(f"adapt gain 0 {tag}: factors stay 1", out is ns and float(st["logc"].abs().max()) == 0.0)

    # every direction uphill after the step (fresh gradient = -momentum): all factors drop by exp(-gain)
    ad = SpectralStepAdapter(0.5, 0.05, beta=0.0)
    ad.update("w", ns, nest, g2)
    out = ad.update("w", ns, nest, -nest)
    check(f"adapt {tag}: all uphill -> every factor exp(-gain)",
          float((ad.parts["w"]["logc"] + 0.5).abs().max()) < 1e-9 and float((out - math.exp(-0.5) * ns).abs().max()) < 1e-4,
          f"max diff {float((out - math.exp(-0.5) * ns).abs().max()):.2e}")
    out = ad.update("w", ns, nest, nest)  # all still downhill: back up, capped at 1
    check(f"adapt {tag}: all downhill -> factors back to 1", float(ad.parts["w"]["logc"].abs().max()) == 0.0 and out is ns)
    up = SpectralStepAdapter(0.5, 0.05, beta=0.0, ceil=2.0)  # with a ceiling above 1 the step may also grow
    up.update("w", ns, nest, g2)
    out = up.update("w", ns, nest, nest)
    check(f"adapt {tag}: ceiling 2, all downhill -> every factor exp(gain)",
          float((up.parts["w"]["logc"] - 0.5).abs().max()) < 1e-9 and float((out - math.exp(0.5) * ns).abs().max()) < 2e-4)
    out = up.update("w", ns, nest, nest)
    check(f"adapt {tag}: ceiling 2 holds", float((up.parts["w"]["logc"] - math.log(2.0)).abs().max()) < 1e-12
          and float((out - 2.0 * ns).abs().max()) < 3e-4)

    # only the top 10% uphill: only those bins shrink, the update changes only along those directions
    r10 = math.ceil(0.10 * k)
    sign = torch.ones(k, dtype=torch.float64, device=dev)
    sign[:r10] = -1.0
    g_mixed = ((u * (sv * sign)) @ vh).float()
    ad = SpectralStepAdapter(0.5, 0.05, beta=0.0)
    ad.update("w", ns, nest, g2)
    out = ad.update("w", ns, nest, g_mixed)
    c_out = torch.einsum("ik,ij,kj->k", u, out.double(), vh) / p_ns
    check(f"adapt {tag}: top 10% uphill -> those directions x exp(-gain), others unchanged",
          float((c_out[:r10] - math.exp(-0.5)).abs().max()) < 1e-3 and float((c_out[r10:] - 1).abs().max()) < 1e-3,
          f"top {float(c_out[:r10].min()):.4f}..{float(c_out[:r10].max()):.4f}, rest {float(c_out[r10:].min()):.4f}..{float(c_out[r10:].max()):.4f}")
    for _ in range(20):
        out = ad.update("w", ns, nest, g_mixed)
    check(f"adapt {tag}: factors stop at the floor", abs(float(ad.parts["w"]["logc"].min()) - math.log(0.05)) < 1e-12
          and float(ad.parts["w"]["logc"][5:].abs().max()) == 0.0)


# ---------------------------------------------------------------------------------------------
# Measurement stagger (MUON_ADAPT_EVERY = K, config muon_spectral_every; 2026-12-08)
# ---------------------------------------------------------------------------------------------
from muon_spectral_adapter_v1 import SpectralStepAdapter as AdapterV1  # the adapter before the stagger

tmp_st = tempfile.mkdtemp()
NUM = ("after", "abs_after", "before_in", "sum_c", "min_c")
INT = ("matrices", "dirs", "uphill", "dirs_after", "mats_after")


def read_log(path):
    """{(step, rows, cols, part, bin): row dict with numbers} of an adapt_r*.csv."""
    lines = open(path).read().splitlines()
    head = lines[0].split(",")
    out = {}
    for line in lines[1:]:
        r = dict(zip(head, line.split(",")))
        key = tuple(int(r[k]) for k in ("step", "rows", "cols", "part", "bin"))
        out[key] = {k: (float(v) if k in NUM else int(v)) for k, v in r.items() if k in NUM + INT}
    return head, out


SHAPES = ((96, 64), (64, 160), (80, 80), (48, 64), (48, 64))  # the last two: same shape, other part labels
STEPS = 10
gen = torch.Generator(device=dev).manual_seed(1)
INPUTS = []  # per step and part: (nest, grad, Newton-Schulz update of nest)
for t in range(STEPS):
    row = []
    for m, n in SHAPES:
        nest = torch.randn(m, n, device=dev, generator=gen) + 2.0 * (
            torch.randn(m, 4, device=dev, generator=gen) @ torch.randn(4, n, device=dev, generator=gen))
        row.append((nest, torch.randn(m, n, device=dev, generator=gen), newton_schulz(nest, steps=5)))
    INPUTS.append(row)


def run_adapter(ad, labels=None, held=None):
    """Feed INPUTS through an adapter; returns (all outputs identical objects, outputs, held per step)."""
    same, outs, held_log = True, [], []
    for t in range(STEPS):
        for j, (nest, grad, upd) in enumerate(INPUTS[t]):
            out = ad.update(("p", j), upd, nest, grad, label=j if labels is None else labels[j])
            same = same and out is upd
            outs.append(out)
        ad.end_step()
        if hasattr(ad, "held_bytes"):
            held_log.append(([ad.parts[("p", j)]["vecs"] is not None for j in range(len(SHAPES))], ad.held_bytes()))
    if ad.log_file is not None:
        ad.log_file.close()
    return same, outs, held_log


def rel(a, b, scale):
    return abs(a - b) / max(abs(scale), 1e-300)


# (a) K = 1 logs what the adapter before the stagger logged (directions now kept in fp32: the slopes
#     after the step may differ in the 7th digit; everything else is the same computation)
_, _, _ = run_adapter(AdapterV1(0.0, 0.1, log_dir=os.path.join(tmp_st, "v1")))
ad_k1 = SpectralStepAdapter(0.0, 0.1, log_dir=os.path.join(tmp_st, "k1"))
same1, _, held1 = run_adapter(ad_k1)
_, v1 = read_log(os.path.join(tmp_st, "v1", "adapt_r000.csv"))
head1, k1 = read_log(os.path.join(tmp_st, "k1", "adapt_r000.csv"))
check("stagger K=1: log header = old columns + dirs_after,mats_after",
      ",".join(head1) == "step,rows,cols,part,bin,matrices,dirs,after,abs_after,before_in,uphill,sum_c,min_c,dirs_after,mats_after")
worst = {"after": 0.0, "before_in": 0.0, "exact": 0}
up_diff = 0
for key, old in v1.items():
    new = k1.get(key)
    if new is None:
        worst["exact"] += 1
        continue
    worst["exact"] += sum(old[k] != new[k] for k in ("matrices", "dirs", "sum_c", "min_c"))
    up_diff += abs(old["uphill"] - new["uphill"])
    worst["after"] = max(worst["after"], rel(old["after"], new["after"], old["abs_after"]),
                         rel(old["abs_after"], new["abs_after"], old["abs_after"]))
    worst["before_in"] = max(worst["before_in"], rel(old["before_in"], new["before_in"], old["before_in"]))
check("stagger K=1: same lines, matrices, dirs, factors as before", len(v1) == len(k1) == STEPS * len(SHAPES) * 8 and worst["exact"] == 0,
      f"({len(v1)} / {len(k1)} lines, {worst['exact']} differences)")
check("stagger K=1: before_in as before (same fp64 computation)", worst["before_in"] < 1e-12, f"(max rel. diff {worst['before_in']:.1e})")
check("stagger K=1: after, abs_after as before to fp32 directions", worst["after"] < 1e-5 and up_diff <= 1,
      f"(max diff {worst['after']:.1e} of the bin's abs_after; uphill counts differ by {up_diff} in total)")
check("stagger K=1: dirs_after / mats_after = directions / matrices scored (all but step 1)",
      all(r["dirs_after"] == (0 if s == 1 else k1[(s - 1, m, n, p, b)]["dirs"]) and r["mats_after"] == (0 if s == 1 else 1)
          for (s, m, n, p, b), r in k1.items()))
check("stagger K=1 gain 0: every returned update is the input tensor itself", same1)
check("stagger K=1: every part holds its directions (fp32) and update between steps",
      all(all(flags) for flags, _ in held1) and all(st["vecs"].dtype == torch.float32 and st["update"].dtype == torch.float32
                                                    for st in ad_k1.parts.values()))
# K = 1 with a gain: the controller path is the one of before (factors and updates to fp32 directions)
adv1, adk1 = AdapterV1(0.5, 0.05, beta=0.0), SpectralStepAdapter(0.5, 0.05, beta=0.0)
_, outs_v1, _ = run_adapter(adv1)
_, outs_k1, _ = run_adapter(adk1)
dlogc = max(float((adv1.parts[("p", j)]["logc"] - adk1.parts[("p", j)]["logc"]).abs().max()) for j in range(len(SHAPES)))
dout = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(outs_k1, outs_v1))
check("stagger K=1 gain 0.5: same factors and updates as before", dlogc < 1e-6 and dout < 1e-5,
      f"(max |d log c| {dlogc:.1e}, max rel. update diff {dout:.1e}, factors moved: {float(adk1.parts[('p', 0)]['logc'].min()):.3f})")

# (b) K = 3: each part measured once per 3 steps, with the slopes K = 1 gives on those steps
K = 3
ad3 = SpectralStepAdapter(0.0, 0.1, log_dir=os.path.join(tmp_st, "k3"), every=K)
same3, _, held3 = run_adapter(ad3)
head3, k3 = read_log(os.path.join(tmp_st, "k3", "adapt_r000.csv"))
bad = []
armed_count = {}
for s in range(1, STEPS + 1):
    for j, (m, n) in enumerate(SHAPES):
        kdir = min(m, n)
        armed, scored = (s + j) % K == 0, s > 1 and (s - 1 + j) % K == 0
        for b in range(8):
            r, ref = k3.get((s, m, n, j, b)), k1[(s, m, n, j, b)]
            if not (armed or scored):
                if r is not None:
                    bad.append(f"line at step {s} part {j} although neither armed nor scored")
                continue
            if r is None:
                bad.append(f"no line at step {s} part {j}")
                continue
            if armed:
                armed_count[j, s] = 1
                if not (r["matrices"] == 1 and r["dirs"] == ref["dirs"] and r["sum_c"] == ref["sum_c"] and r["min_c"] == ref["min_c"]
                        and r["before_in"] == ref["before_in"]):
                    bad.append(f"armed step {s} part {j} bin {b}: {r} vs K=1 {ref}")
            elif not (r["matrices"] == 0 and r["dirs"] == 0 and r["before_in"] == 0 and r["sum_c"] == 0 and math.isinf(r["min_c"])):
                bad.append(f"not armed step {s} part {j} bin {b}: {r}")
            if scored:
                if not (r["after"] == ref["after"] and r["abs_after"] == ref["abs_after"] and r["uphill"] == ref["uphill"]
                        and r["dirs_after"] == k1[(s - 1, m, n, j, b)]["dirs"] and r["mats_after"] == 1):
                    bad.append(f"scored step {s} part {j} bin {b}: {r} vs K=1 {ref}")
            elif not (r["after"] == 0 and r["abs_after"] == 0 and r["uphill"] == 0 and r["dirs_after"] == 0 and r["mats_after"] == 0):
                bad.append(f"not scored step {s} part {j} bin {b}: {r}")
check(f"stagger K={K}: a part is armed on (step + j) % {K} == 0 and scored the step after, nothing else",
      not bad, f"({len(bad)} problems{': ' + bad[0] if bad else ''})")
once = all(sum(armed_count.get((j, s), 0) for s in range(s0, s0 + K)) == 1
           for j in range(len(SHAPES)) for s0 in range(1, STEPS - K + 2))
check(f"stagger K={K}: every part measured exactly once in every {K} consecutive steps", once)
check(f"stagger K={K} gain 0: every returned update is the input tensor itself", same3)
held_ok, sizes = True, []
for s, (flags, (vb, ub, nheld)) in enumerate(held3, start=1):
    want = [(s + j) % K == 0 for j in range(len(SHAPES))]
    want_v = sum(min(m, n) ** 2 * 4 for (m, n), w in zip(SHAPES, want) if w)
    want_u = sum(m * n * 4 for (m, n), w in zip(SHAPES, want) if w)
    held_ok = held_ok and flags == want and (vb, ub, nheld) == (want_v, want_u, sum(want))
    sizes.append(vb + ub)
check(f"stagger K={K}: only the armed parts hold tensors (freed after scoring); bytes = k^2 x 4 + m x n x 4",
      held_ok, f"(bytes per step {sizes[:4]}..., K=1: {held1[-1][1][0] + held1[-1][1][1]})")
check(f"stagger K={K}: kept directions fp32, kept update in its own dtype",
      all(st["vecs"] is None or (st["vecs"].dtype == torch.float32 and st["update"].dtype == torch.float32) for st in ad3.parts.values()))
adb = SpectralStepAdapter(0.0, 0.1, every=2)
nest, grad, upd = INPUTS[0][0]
ub16 = upd.bfloat16()
outb = adb.update("w", ub16, nest, grad)  # step 1, part 0: (1 + 0) % 2 != 0 -> not armed
adb.end_step()
outb2 = adb.update("w", ub16, nest, grad)  # step 2: armed
check("stagger: a bf16 update is kept as bf16, directions as fp32, returned as is",
      outb is ub16 and outb2 is ub16 and adb.parts["w"]["update"].dtype == torch.bfloat16 and adb.parts["w"]["vecs"].dtype == torch.float32)

# (c) several matrices in one shape group: dirs_after / mats_after count the scored ones
SAME = (0, 1, 2, 2, 2)  # parts 2, 3, 4 share a label; 3 and 4 also share the shape (48 x 64)
adg = SpectralStepAdapter(0.0, 0.1, log_dir=os.path.join(tmp_st, "group"), every=2)
run_adapter(adg, labels=SAME)
_, kg = read_log(os.path.join(tmp_st, "group", "adapt_r000.csv"))
ok = True
for s in range(2, STEPS + 1):
    scored = [j for j in (3, 4) if (s - 1 + j) % 2 == 0]
    armed = [j for j in (3, 4) if (s + j) % 2 == 0]
    for b in range(8):
        r = kg.get((s, 48, 64, 2, b))
        if r is None:
            ok = False
            continue
        ok = ok and r["mats_after"] == len(scored) and r["matrices"] == len(armed)
        ok = ok and r["dirs_after"] == sum(k1[(s - 1, 48, 64, j, b)]["dirs"] for j in scored)
        ok = ok and r["dirs"] == sum(k1[(s, 48, 64, j, b)]["dirs"] for j in armed)
check("stagger K=2: group of two 48x64 matrices: dirs_after / mats_after and dirs / matrices count scored / armed parts", ok)

# (d) refusals
for args, kw, name in (((0.05, 0.1), {"every": 3}, "gain > 0 with K = 3"), ((0.0, 0.1), {"every": 0}, "K = 0"),
                       ((0.0, 0.1), {"every": 2.5}, "K = 2.5")):
    try:
        SpectralStepAdapter(*args, **kw)
        check(f"stagger: {name} refused", False)
    except ValueError:
        check(f"stagger: {name} refused", True)
d_state = os.path.join(tmp_st, "state")
ads = SpectralStepAdapter(0.5, 0.05, beta=0.0, log_dir=d_state)
for _ in range(2):
    ads.update("w", INPUTS[0][0][2], INPUTS[0][0][0], -INPUTS[0][0][0])
    ads.end_step()
ads.save()
ads.log_file.close()
try:
    bad_ad = SpectralStepAdapter(0.0, 0.1, log_dir=d_state, every=3)
    bad_ad.update("w", INPUTS[0][0][2], INPUTS[0][0][0], INPUTS[0][0][1])
    check("stagger: a saved state with factors != 1 is refused with K = 3", False)
except RuntimeError:
    check("stagger: a saved state with factors != 1 is refused with K = 3", True)

# (e) the optimizer: TensorParallelMuon with adapt gain 0, K = 3 (QKV split into parts) trains bit-identically to plain Muon
from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon


def muon_run(**kw):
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
d_opt = os.path.join(tmp_st, "opt")
adapt_ps, adapt_opt = muon_run(spectral_mode="adapt", spectral_param=0.0, spectral_factor=0.1, spectral_log_dir=d_opt, spectral_every=3)
adapt_opt.spectral_adapter.log_file.close()
check("stagger, TensorParallelMuon adapt:0 K=3: weights bit-identical to plain Muon after 7 steps",
      all(torch.equal(a, b) for a, b in zip(plain_ps, adapt_ps)),
      f"(max diff {max(float((a - b).abs().max()) for a, b in zip(plain_ps, adapt_ps)):.1e})")
_, kopt = read_log(os.path.join(d_opt, "adapt_r000.csv"))
groups = sorted({(m, n, p) for (_, m, n, p, _) in kopt})
check("stagger, TensorParallelMuon: 5 parts logged (2 matrices, Q / K / V of the QKV matrix as parts 0 / 1 / 2)",
      groups == [(32, 128, 1), (32, 128, 2), (64, 160, -1), (96, 64, -1), (128, 128, 0)] and len(adapt_opt.spectral_adapter.order) == 5,
      f"{groups}")
try:
    TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], spectral_mode="damp", spectral_every=2)
    check("stagger: muon_spectral_every with a mode other than adapt refused", False)
except ValueError:
    check("stagger: muon_spectral_every with a mode other than adapt refused", True)
try:
    TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], spectral_mode="adapt", spectral_param=0.05,
                       spectral_factor=0.1, spectral_every=2)
    check("stagger: TensorParallelMuon adapt gain 0.05 with K = 2 refused", False)
except ValueError:
    check("stagger: TensorParallelMuon adapt gain 0.05 with K = 2 refused", True)


def toy_loss(gain, floor, steps=1200, lr=0.02, noise=0.01, drift=0.0, log_dir="", stop=None, seed=0, scale=1.0):
    """Muon with Nesterov on a quadratic with a few stiff directions (fixed basis), noisy gradients."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    m, n, mu = 64, 128, 0.95
    a_basis = torch.linalg.qr(torch.randn(m, m, device=dev, generator=gen, dtype=torch.float64))[0]
    b_basis = torch.linalg.qr(torch.randn(n, n, device=dev, generator=gen, dtype=torch.float64))[0]
    h = torch.full((m, n), 0.02, device=dev, dtype=torch.float64)
    h[torch.arange(m), torch.arange(m)] = 200.0 / torch.arange(1, m + 1, device=dev, dtype=torch.float64)
    x = 0.3 * torch.randn(m, n, device=dev, generator=gen, dtype=torch.float64)
    vel = drift * torch.randn(m, n, device=dev, generator=gen, dtype=torch.float64)
    mom = torch.zeros(m, n, device=dev)
    ad = SpectralStepAdapter(gain, floor, log_dir=log_dir) if gain is not None else None
    losses = []
    for t in range(steps if stop is None else stop):
        losses.append(float(0.5 * (h * x * x).sum()))
        g = (a_basis @ (h * x + noise * torch.randn(m, n, device=dev, generator=gen, dtype=torch.float64)) @ b_basis.t()).float()
        mom.lerp_(g, 1 - mu)
        nest = g.lerp(mom, mu)
        upd = newton_schulz(nest, steps=5) * scale
        if ad is not None:
            upd = ad.update("w", upd, nest, g)
            ad.end_step()
        x = x - lr * (a_basis.t() @ upd.double() @ b_basis) - vel
    return sum(losses[-100:]) / 100, ad


plain, _ = toy_loss(None, 1.0)
half, _ = toy_loss(None, 1.0, scale=0.5)
measured, ad0 = toy_loss(0.0, 0.05)
adapted, ad1 = toy_loss(0.05, 0.05)
r0 = ad0.parts["w"]["num"] / ad0.parts["w"]["den"]
check("adapt toy: plain Muon ends hopping (top bins uphill after every step)", float(r0[0]) < -0.9 and float(r0[2]) < -0.9, f"r per bin {[round(float(v), 2) for v in r0]}")
check("adapt toy: gain 0 = plain Muon", abs(measured - plain) < 1e-6 * plain, f"{measured:.6f} vs {plain:.6f}")
check("adapt toy: the controller lowers the loss well below plain and below the half step", adapted < 0.4 * plain and adapted < half,
      f"plain {plain:.4f}, half step {half:.4f}, adapt {adapted:.4f}, factors {[round(float(v), 2) for v in ad1.parts['w']['logc'].exp()]}")
slow_plain, _ = toy_loss(None, 1.0, drift=0.0002)
slow_quarter, _ = toy_loss(None, 1.0, drift=0.0002, scale=0.25)
slow_adapt, ad2 = toy_loss(0.05, 0.05, drift=0.0002)
check("adapt toy, moving optimum: not worse than plain where a quarter step falls behind", slow_adapt < 1.1 * slow_plain and slow_plain < slow_quarter,
      f"plain {slow_plain:.4f}, quarter step {slow_quarter:.4f}, adapt {slow_adapt:.4f}, factors {[round(float(v), 2) for v in ad2.parts['w']['logc'].exp()]}")

# log and state: a run stopped at step 600 and continued from the saved state equals the uninterrupted run
tmp = tempfile.mkdtemp()
full, ad_full = toy_loss(0.05, 0.05, steps=650, log_dir=os.path.join(tmp, "a"))
_, ad_part = toy_loss(0.05, 0.05, stop=600, log_dir=os.path.join(tmp, "b"))
ad_new = SpectralStepAdapter(0.05, 0.05, log_dir=os.path.join(tmp, "b"))
ad_new.update("w", torch.zeros(64, 128, device=dev), torch.randn(64, 128, device=dev), torch.randn(64, 128, device=dev))
check("adapt state: saved at step 600 and loaded", ad_new.step == 600 and float((ad_new.parts["w"]["logc"] - ad_part.parts["w"]["logc"]).abs().max()) < 1e-12
      and float((ad_new.parts["w"]["num"] - ad_part.parts["w"]["num"]).abs().max()) < 1e-12)
ad_part.log_file.close()
ad_new.log_file.close()
lines = open(os.path.join(tmp, "a", "adapt_r000.csv")).read().splitlines()
check("adapt log: header + 8 bins per step", lines[0] == SpectralStepAdapter.FIELDS and len(lines) == 1 + 650 * 8 and lines[-1].startswith("650,64,128,-1,7,1,32,"),
      f"{len(lines)} lines, last {lines[-1][:60]}")
try:
    bad = SpectralStepAdapter(0.05, 0.05, log_dir=os.path.join(tmp, "b"))
    bad.update("w", torch.zeros(32, 128, device=dev), torch.randn(32, 128, device=dev), torch.randn(32, 128, device=dev))
    check("adapt state: other matrix shapes are refused", False)
except RuntimeError:
    check("adapt state: other matrix shapes are refused", True)

z = spectral_update(torch.zeros(64, 32, device=dev), "polar", 0.0)
check("zero gradient -> zero update", float(z.abs().max()) == 0.0)
b = spectral_update(torch.randn(256, 128, device=dev, dtype=torch.bfloat16), "power", 0.5)
check("bf16 input -> bf16 output, finite", b.dtype == torch.bfloat16 and bool(torch.isfinite(b).all()))

# ---------------------------------------------------------------------------------------------
# (g) nesthead (MUON_SPECTRAL=nesthead:<frac>, config muon_spectral_nesthead with mode ns; 2026-12-24): Newton-Schulz
# of N' = buf + (1 - mu)[(g - buf) - P_bulk(g - buf)], P_bulk(X) = (I - U_h U_h^T) X (I - V_h V_h^T), U_h, V_h = the
# top h = ceil(frac min(m, n)) singular directions of the momentum buf (after this step's lerp), per Muon part
# ---------------------------------------------------------------------------------------------
from megatron.core.optimizer.emerging_optimizers import nesterov_head_input


def bulk_check(tag, out, nest, buf, h, g=None, mu=None):
    """out against nest (plain Muon's input) and buf in buf's full singular basis (fp64 SVD): equal to nest except
    in the bulk block (coefficients with both indices >= h), equal to buf there; with g and mu also against the
    brief's formula with the SVD's projectors."""
    m, n = buf.shape
    U, _, Vh = torch.linalg.svd(buf.double(), full_matrices=True)
    co, cn, cb = (U.T @ x.double() @ Vh.T for x in (out, nest, buf))
    bulk = torch.zeros(m, n, dtype=torch.bool, device=buf.device)
    bulk[h:, h:] = True
    scale = float(cn.abs().max())
    outside = float((co - cn)[~bulk].abs().max()) / scale
    inside = float((co - cb)[bulk].abs().max()) / scale
    change = float((co - cn)[bulk].norm() / cn.norm())
    check(f"{tag}: = plain Muon's input outside the bulk block of buf's basis", outside < 1e-6, f"(max rel {outside:.1e})")
    check(f"{tag}: = buf inside the bulk block", inside < 1e-6, f"(max rel {inside:.1e})")
    check(f"{tag}: differs from plain Muon's input in the bulk block", change > 1e-3, f"(|change| / |N| {change:.2e})")
    if g is not None:
        Uh, Vt = U[:, :h], Vh[:h].T
        d = (1 - mu) * (g.double() - buf.double())
        y = d - Uh @ (Uh.T @ d)
        ref = buf.double() + d - (y - (y @ Vt) @ Vt.T)
        err = float((out.double() - ref).abs().max() / ref.abs().max())
        check(f"{tag}: = buf + (1 - mu)[(g - buf) - P_bulk(g - buf)] (SVD projectors)", err < 1e-6, f"(max rel {err:.1e})")


torch.manual_seed(11)
MU = 0.95
for m, n in ((512, 256), (256, 512), (300, 300), (96, 64)):
    k = min(m, n)
    old = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    g = torch.randn(m, n, device=dev)
    buf = old.lerp(g, 1 - MU)  # the momentum after this step's lerp
    nest = g.lerp(buf, MU)  # Muon's Nesterov input, as OrthogonalizedOptimizer.step forms it
    buf0 = buf.clone()
    tag = f"nesthead {m}x{n}"
    check(f"{tag} frac 1: returns the Nesterov input itself", nesterov_head_input(nest, buf, 1.0) is nest)
    check(f"{tag} frac 0: returns the momentum itself (= nesterov=False)", nesterov_head_input(nest, buf, 0.0) is buf)
    for frac in (0.05, 0.3):
        h = math.ceil(frac * k)
        out = nesterov_head_input(nest, buf, frac)
        check(f"{tag} frac {frac}: dtype and shape kept", out.dtype == nest.dtype and out.shape == nest.shape)
        bulk_check(f"{tag} frac {frac} (h={h})", out, nest, buf, h, g, MU)
    check(f"{tag}: momentum not modified", torch.equal(buf, buf0))

QKV_SHAPES = [64, 16, 16]


def nest_run(steps, record=False, **kw):
    """muon_run's three matrices (the 192x128 one fused QKV, 2 groups x (64 q + 16 k + 16 v) rows) and gradients;
    with record also the inputs Newton-Schulz got on the last step (5 parts: 96x64, 64x160, Q, K, V)."""
    torch.manual_seed(5)
    ps = [torch.nn.Parameter(torch.randn(96, 64, device=dev)), torch.nn.Parameter(torch.randn(64, 160, device=dev)),
          torch.nn.Parameter(torch.randn(192, 128, device=dev))]
    ps[2].is_qkv = True
    opt = TensorParallelMuon(ps, lr=0.01, split_qkv=True, is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
                             qkv_split_shapes=QKV_SHAPES, **kw)
    seen = []
    if record:
        fn = opt.scaled_orthogonalize_fn

        def rec(grad, *a, **k):
            seen.append(grad.detach().clone())
            return fn(grad, *a, **k)

        opt.scaled_orthogonalize_fn = rec
    gen = torch.Generator(device=dev).manual_seed(6)
    for _ in range(steps):
        seen.clear()
        for p in ps:
            p.grad = torch.randn(p.shape, device=dev, generator=gen)
        opt.step()
    return ps, opt, seen


def parts_of(p, x):
    """x (a tensor of p's shape) split into Muon's separately orthogonalized parts, as orthogonalize splits it."""
    if not getattr(p, "is_qkv", False):
        return [x]
    groups = x.shape[0] // sum(QKV_SHAPES)
    return [t.reshape(-1, x.shape[-1]) for t in torch.split(x.view(groups, sum(QKV_SHAPES), -1), QKV_SHAPES, dim=1)]


def momenta(opt, ps):
    return [opt.state[p]["momentum_buffer"] for p in ps]


ns_ps, ns_opt, _ = nest_run(7)
one_ps, one_opt, _ = nest_run(7, spectral_nesthead=1.0)
check("nesthead, TensorParallelMuon frac 1: weights bit-identical to mode ns after 7 steps (QKV split)",
      all(torch.equal(a, b) for a, b in zip(ns_ps, one_ps)),
      f"(max diff {max(float((a - b).abs().max()) for a, b in zip(ns_ps, one_ps)):.1e})")
off_ps, off_opt, _ = nest_run(7, nesterov=False)
zero_ps, zero_opt, _ = nest_run(7, spectral_nesthead=0.0)
check("nesthead, TensorParallelMuon frac 0: weights bit-identical to nesterov=False after 7 steps (QKV split)",
      all(torch.equal(a, b) for a, b in zip(off_ps, zero_ps)),
      f"(max diff {max(float((a - b).abs().max()) for a, b in zip(off_ps, zero_ps)):.1e})")
check("nesthead frac 0 / 1: momenta bit-identical to nesterov=False / mode ns",
      all(torch.equal(a, b) for a, b in zip(momenta(off_opt, off_ps), momenta(zero_opt, zero_ps)))
      and all(torch.equal(a, b) for a, b in zip(momenta(ns_opt, ns_ps), momenta(one_opt, one_ps))))
for frac in (0.05, 0.25):
    for steps in (1, 3):
        pl_ps, pl_opt, pl_in = nest_run(steps, record=True)
        nh_ps, nh_opt, nh_in = nest_run(steps, record=True, spectral_nesthead=frac)
        check(f"nesthead {frac}, TensorParallelMuon after {steps} step(s): momenta bit-identical to plain Muon",
              all(torch.equal(a, b) for a, b in zip(momenta(pl_opt, pl_ps), momenta(nh_opt, nh_ps))))
        bufs = [b for p in nh_ps for b in parts_of(p, nh_opt.state[p]["momentum_buffer"])]
        check(f"nesthead {frac} after {steps} step(s): 5 parts went to Newton-Schulz", len(pl_in) == len(nh_in) == len(bufs) == 5,
              f"({len(pl_in)}, {len(nh_in)}, {len(bufs)})")
        for j, (nest_j, out_j, buf_j) in enumerate(zip(pl_in, nh_in, bufs)):
            bulk_check(f"nesthead {frac} TensorParallelMuon step {steps}, part {j} {tuple(buf_j.shape)}", out_j, nest_j, buf_j,
                       math.ceil(frac * min(buf_j.shape)))
        check(f"nesthead {frac} after {steps} step(s): weights differ from plain Muon",
              any(not torch.equal(a, b) for a, b in zip(pl_ps, nh_ps)))
for name, kw in (("with mode damp", dict(spectral_mode="damp", spectral_param=0.1, spectral_nesthead=0.05)),
                 ("with nesterov=False", dict(nesterov=False, spectral_nesthead=0.05)),
                 ("frac 1.5", dict(spectral_nesthead=1.5))):
    try:
        TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], **kw)
        check(f"nesthead: {name} refused", False)
    except ValueError:
        check(f"nesthead: {name} refused", True)
try:
    from megatron.core.optimizer.emerging_optimizers import _kwargs_from_config
    from megatron.core.optimizer.optimizer_config import OptimizerConfig

    kw = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig(muon_spectral_nesthead=0.05))
    kw0 = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig())
    check("nesthead: OptimizerConfig.muon_spectral_nesthead -> TensorParallelMuon spectral_nesthead; default -1 (off), mode ns",
          kw.get("spectral_nesthead") == 0.05 and kw0.get("spectral_nesthead") == -1.0 and kw0.get("spectral_mode") == "ns",
          f"({kw.get('spectral_nesthead')}, {kw0.get('spectral_nesthead')})")
except Exception as e:  # noqa: BLE001
    check("nesthead: OptimizerConfig -> kwargs", False, repr(e))

# ---------------------------------------------------------------------------------------------
# (h) nesthead look-ahead k (MUON_SPECTRAL=nesthead:<frac>:<k>, config muon_spectral_nesthead_k; 2026-12-27): Newton-
# Schulz of N_std + (mu - mu^k) P_bulk(g - buf), i.e. mu^k buf + (1 - mu^k) g in the bulk block of buf's basis and
# plain Muon's input N_std = mu buf + (1 - mu) g outside it; k = 0 is nesthead as before, k = 1 plain Muon
# ---------------------------------------------------------------------------------------------
from megatron.core.optimizer.emerging_optimizers import nesterov_lookahead_coeff


@torch.no_grad()
def nesterov_head_input_v1(nest, buf, frac):
    """nesterov_head_input of 2026-12-24 (muon-spectral sha256 b5d13998...), copied verbatim without its docstring."""
    b = buf.double()
    wide = b.size(0) < b.size(1)
    if wide:
        b = b.t()
    k = b.size(1)  # min(m, n); b is m x k with m >= k
    h = min(k, max(0, math.ceil(frac * k)))
    if h >= k:
        return nest
    if h == 0:
        return buf
    _, vecs = torch.linalg.eigh(b.t() @ b)  # ascending
    v = vecs[:, -h:]  # top h singular vectors on the smaller side, k x h
    u, _ = torch.linalg.qr(b @ v)  # orthonormal basis of the top h on the larger side, m x h
    x = nest.double() - buf.double()
    if wide:
        x = x.t()
    x = x - u @ (u.t() @ x)
    x = x - (x @ v) @ v.t()  # P_bulk(nest - buf)
    if wide:
        x = x.t()
    return (nest.double() - x).to(nest.dtype)


def lookahead_check(tag, out, nest, buf, g, h, mu, k):
    """out in buf's full singular basis (fp64 SVD): = nest (plain Muon's input) outside the bulk block (both indices
    >= h), = mu^k buf + (1 - mu^k) g inside it; and = N_std + (mu - mu^k) P_bulk(g - buf) with the SVD's projectors."""
    m, n = buf.shape
    U, _, Vh = torch.linalg.svd(buf.double(), full_matrices=True)
    look = mu ** k * buf.double() + (1 - mu ** k) * g.double()
    co, cn, cl = (U.T @ x.double() @ Vh.T for x in (out, nest, look))
    bulk = torch.zeros(m, n, dtype=torch.bool, device=buf.device)
    bulk[h:, h:] = True
    scale = float(cn.abs().max())
    outside = float((co - cn)[~bulk].abs().max()) / scale if h > 0 else 0.0
    inside = float((co - cl)[bulk].abs().max()) / scale
    change = float((co - cn)[bulk].norm() / cn.norm())
    check(f"{tag}: = plain Muon's input outside the bulk block of buf's basis", outside < 1e-6, f"(max rel {outside:.1e})")
    check(f"{tag}: = mu^{k} buf + (1 - mu^{k}) g inside the bulk block", inside < 1e-6, f"(max rel {inside:.1e})")
    check(f"{tag}: differs from plain Muon's input in the bulk block", change > 1e-3, f"(|change| / |N| {change:.2e})")
    Uh, Vt = U[:, :h], Vh[:h].T
    d = g.double() - buf.double()
    y = d - Uh @ (Uh.T @ d)
    pb = y - (y @ Vt) @ Vt.T  # P_bulk(g - buf)
    ref = nest.double() + (mu - mu ** k) * pb
    err = float((out.double() - ref).abs().max() / ref.abs().max())
    check(f"{tag}: = N_std + (mu - mu^{k}) P_bulk(g - buf) (SVD projectors)", err < 1e-6, f"(max rel {err:.1e})")


check("nesthead k: coefficient (mu - mu^k) / (1 - mu) at mu 0.95: k 2 -> 0.95, k 3 -> 1.8525, k 1 -> 0",
      abs(nesterov_lookahead_coeff(0.95, 2.0) - 0.95) < 1e-12 and abs(nesterov_lookahead_coeff(0.95, 3.0) - 1.8525) < 1e-12
      and nesterov_lookahead_coeff(0.95, 1.0) == 0.0,
      f"({nesterov_lookahead_coeff(0.95, 2.0)!r}, {nesterov_lookahead_coeff(0.95, 3.0)!r})")
torch.manual_seed(12)
for m, n in ((512, 256), (256, 512), (300, 300), (96, 64)):
    k_ = min(m, n)
    old = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    g = torch.randn(m, n, device=dev)
    buf = old.lerp(g, 1 - MU)  # the momentum after this step's lerp
    nest = g.lerp(buf, MU)  # Muon's Nesterov input, as OrthogonalizedOptimizer.step forms it
    buf0 = buf.clone()
    tag = f"nesthead k {m}x{n}"
    for frac in (0.0, 0.05, 0.3, 1.0):
        v1 = nesterov_head_input_v1(nest, buf, frac)
        same = all(torch.equal(nesterov_head_input(nest, buf, frac, **kw), v1)
                   for kw in ({}, dict(lookahead=0.0), dict(lookahead=0.0, mu=MU)))
        check(f"{tag} frac {frac} k 0: bit-identical to nesterov_head_input of 2026-12-24 (default, k 0, k 0 with mu)", same)
        check(f"{tag} frac {frac} k 1: returns the Nesterov input itself (plain Muon)",
              nesterov_head_input(nest, buf, frac, 1.0, MU) is nest)
    for k in (2.0, 3.0):
        out0 = nesterov_head_input(nest, buf, 0.0, k, MU)  # h = 0: the look-ahead everywhere
        want = MU ** k * buf.double() + (1 - MU ** k) * g.double()
        err0 = float((out0.double() - want).abs().max() / want.abs().max())
        check(f"{tag} frac 0 k {k:g}: = mu^k buf + (1 - mu^k) g everywhere", err0 < 1e-6, f"(max rel {err0:.1e})")
        for frac in (0.05, 0.3):
            h = math.ceil(frac * k_)
            out = nesterov_head_input(nest, buf, frac, k, MU)
            check(f"{tag} frac {frac} k {k:g}: dtype and shape kept", out.dtype == nest.dtype and out.shape == nest.shape)
            lookahead_check(f"{tag} frac {frac} k {k:g} (h={h})", out, nest, buf, g, h, MU, k)
    check(f"{tag}: momentum not modified", torch.equal(buf, buf0))
for name, kw in (("k 2 without mu", dict(lookahead=2.0)), ("k -1", dict(lookahead=-1.0, mu=MU)),
                 ("k nan", dict(lookahead=float("nan"), mu=MU)), ("mu 1", dict(lookahead=2.0, mu=1.0))):
    try:
        nesterov_head_input(nest, buf, 0.05, **kw)
        check(f"nesthead k: nesterov_head_input with {name} refused", False)
    except ValueError:
        check(f"nesthead k: nesterov_head_input with {name} refused", True)


def grads_of(ps):
    """The last step's gradients (decoupled weight decay leaves p.grad as it was), split into Muon's parts."""
    return [x for p in ps for x in parts_of(p, p.grad)]


def bits_equal(xs, ys):
    return len(xs) == len(ys) and all(torch.equal(a, b) for a, b in zip(xs, ys))


for frac in (0.0, 0.05, 0.25):
    base_ps, base_opt, base_in = nest_run(7, record=True, spectral_nesthead=frac)
    k0_ps, k0_opt, k0_in = nest_run(7, record=True, spectral_nesthead=frac, spectral_nesthead_k=0.0)
    check(f"nesthead {frac} k 0, TensorParallelMuon: weights, momenta and Newton-Schulz inputs bit-identical to "
          f"nesthead {frac} without k after 7 steps (QKV split)",
          bits_equal(base_ps, k0_ps) and bits_equal(momenta(base_opt, base_ps), momenta(k0_opt, k0_ps))
          and bits_equal(base_in, k0_in) and len(k0_in) == 5)
ns_in_ps, ns_in_opt, ns_in = nest_run(7, record=True)
for frac in (0.0, 0.05, 0.25):
    k1_ps, k1_opt, k1_in = nest_run(7, record=True, spectral_nesthead=frac, spectral_nesthead_k=1.0)
    check(f"nesthead {frac} k 1, TensorParallelMuon: weights, momenta and Newton-Schulz inputs bit-identical to mode ns "
          f"after 7 steps (QKV split)",
          bits_equal(ns_in_ps, k1_ps) and bits_equal(momenta(ns_in_opt, ns_in_ps), momenta(k1_opt, k1_ps))
          and bits_equal(ns_in, k1_in) and len(k1_in) == 5)
for mu in (0.95, 0.9):
    for k in (2.0, 3.0):
        for frac in (0.05, 0.25):
            for steps in (1, 3):
                pl_ps, pl_opt, pl_in = nest_run(steps, record=True, momentum=mu)
                hb_ps, hb_opt, _ = nest_run(steps, spectral_nesthead=frac, momentum=mu)
                la_ps, la_opt, la_in = nest_run(steps, record=True, spectral_nesthead=frac, spectral_nesthead_k=k, momentum=mu)
                tag = f"nesthead {frac} k {k:g} mu {mu}, TensorParallelMuon after {steps} step(s)"
                check(f"{tag}: momenta bit-identical to plain Muon", bits_equal(momenta(pl_opt, pl_ps), momenta(la_opt, la_ps)))
                bufs = [b for p in la_ps for b in parts_of(p, la_opt.state[p]["momentum_buffer"])]
                gs = grads_of(la_ps)
                lerp_err = max(float((n_.double() - g_.lerp(b_, mu).double()).abs().max()) for n_, g_, b_ in zip(pl_in, gs, bufs))
                check(f"{tag}: plain Muon's Newton-Schulz inputs = g.lerp(buf, mu) with the parts' p.grad and buf",
                      len(pl_in) == len(la_in) == len(bufs) == len(gs) == 5 and lerp_err <= 1e-6, f"(max diff {lerp_err:.1e})")
                for j, (nest_j, out_j, buf_j, g_j) in enumerate(zip(pl_in, la_in, bufs, gs)):
                    lookahead_check(f"{tag}, part {j} {tuple(buf_j.shape)}", out_j, nest_j, buf_j, g_j,
                                    math.ceil(frac * min(buf_j.shape)), mu, k)
                check(f"{tag}: weights differ from plain Muon and from nesthead {frac} (k 0)",
                      any(not torch.equal(a, b) for a, b in zip(pl_ps, la_ps))
                      and any(not torch.equal(a, b) for a, b in zip(hb_ps, la_ps)))
for name, kw in (("k 2 with nesthead off", dict(spectral_nesthead_k=2.0)),
                 ("k -1", dict(spectral_nesthead=0.05, spectral_nesthead_k=-1.0)),
                 ("k 2 with momentum 1", dict(spectral_nesthead=0.05, spectral_nesthead_k=2.0, momentum=1.0)),
                 ("k 2 with mode damp", dict(spectral_mode="damp", spectral_param=0.1, spectral_nesthead=0.05,
                                             spectral_nesthead_k=2.0))):
    try:
        TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], **kw)
        check(f"nesthead k: {name} refused", False)
    except ValueError:
        check(f"nesthead k: {name} refused", True)
try:
    kw = _kwargs_from_config(TensorParallelMuon, "muon",
                             OptimizerConfig(muon_spectral_nesthead=0.05, muon_spectral_nesthead_k=2.0))
    kw0 = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig())
    check("nesthead k: OptimizerConfig.muon_spectral_nesthead_k -> TensorParallelMuon spectral_nesthead_k; default 0",
          kw.get("spectral_nesthead_k") == 2.0 and kw.get("spectral_nesthead") == 0.05 and kw0.get("spectral_nesthead_k") == 0.0,
          f"({kw.get('spectral_nesthead_k')}, {kw0.get('spectral_nesthead_k')})")
except Exception as e:  # noqa: BLE001
    check("nesthead k: OptimizerConfig -> kwargs", False, repr(e))

# ---------------------------------------------------------------------------------------------
# (i) nesthead late (MUON_SPECTRAL=nesthead:<frac>:<k>:<d>, config muon_spectral_nesthead_late; 2026-12-27): d = 1 emulates
# the bulk one step late without a link: Newton-Schulz of N_std,n + P_bulk(L_(n-1) - N_std,n), L_(n-1) = mu^k M_(n-1) +
# (1 - mu^k) G_(n-1), P_bulk in this step's buf basis; the momentum stays on time; the first step (no L yet) gets N_std.
# d = 0 is checked bitwise against tests/muon_spectral_eo_before_late.py (the module before this change).
# ---------------------------------------------------------------------------------------------
import importlib.util
import inspect

from megatron.core.optimizer.emerging_optimizers import nesterov_head_late_input, nesterov_lookahead_full

_spec = importlib.util.spec_from_file_location(
    "megatron.core.optimizer._eo_before_late",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "muon_spectral_eo_before_late.py"))
eo_old = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = eo_old
_spec.loader.exec_module(eo_old)
_old_params = inspect.signature(eo_old.TensorParallelMuon.__init__).parameters
check("nesthead late: the module before the change loads (has spectral_nesthead_k, no spectral_nesthead_late)",
      "spectral_nesthead_k" in _old_params and "spectral_nesthead_late" not in _old_params)


def late_run(steps, cls=None, split=True, reload_after=None, **kw):
    """nest_run's three matrices and gradients (QKV split into 5 parts, or not split: 3 parts), recording every step:
    the inputs Newton-Schulz got, the momenta and the gradients. reload_after = s: load_state_dict(state_dict()) after
    step s (a checkpoint load: the state dict has no L)."""
    cls = cls or TensorParallelMuon
    torch.manual_seed(5)
    ps = [torch.nn.Parameter(torch.randn(96, 64, device=dev)), torch.nn.Parameter(torch.randn(64, 160, device=dev)),
          torch.nn.Parameter(torch.randn(192, 128, device=dev))]
    ps[2].is_qkv = True
    opt = cls(ps, lr=0.01, split_qkv=split, is_qkv_fn=lambda p: getattr(p, "is_qkv", False),
              qkv_split_shapes=QKV_SHAPES, **kw)
    ins, bufs, grads = [], [], []
    fn = opt.scaled_orthogonalize_fn

    def rec(grad, *a, **k):
        ins[-1].append(grad.detach().clone())
        return fn(grad, *a, **k)

    opt.scaled_orthogonalize_fn = rec
    gen = torch.Generator(device=dev).manual_seed(6)
    for s in range(steps):
        ins.append([])
        for p in ps:
            p.grad = torch.randn(p.shape, device=dev, generator=gen)
        opt.step()
        bufs.append([opt.state[p]["momentum_buffer"].clone() for p in ps])
        grads.append([p.grad.clone() for p in ps])
        if reload_after is not None and s + 1 == reload_after:
            opt.load_state_dict(opt.state_dict())
    return ps, opt, ins, bufs, grads


def split_parts(ps, xs, split):
    """Per-parameter tensors xs split into Muon's separately orthogonalized parts (parts_of, or whole if not split)."""
    return [t for p, x in zip(ps, xs) for t in (parts_of(p, x) if split else [x])]


def late_check(tag, out, nest, buf, late, h):
    """out in buf's full singular basis (fp64 SVD): = nest (plain Muon's input) outside the bulk block (both indices >= h),
    = late inside it; and = nest + P_bulk(late - nest) with the SVD's projectors."""
    m, n = buf.shape
    U, _, Vh = torch.linalg.svd(buf.double(), full_matrices=True)
    co, cn, cl = (U.T @ x.double() @ Vh.T for x in (out, nest, late))
    bulk = torch.zeros(m, n, dtype=torch.bool, device=buf.device)
    bulk[h:, h:] = True
    scale = float(cn.abs().max())
    outside = float((co - cn)[~bulk].abs().max()) / scale if h > 0 else 0.0
    inside = float((co - cl)[bulk].abs().max()) / scale
    change = float((co - cn)[bulk].norm() / cn.norm())
    check(f"{tag}: = N_std outside the bulk block of buf's basis", outside < 1e-6, f"(max rel {outside:.1e})")
    check(f"{tag}: = mu^k M_(n-1) + (1 - mu^k) G_(n-1) inside the bulk block", inside < 1e-6, f"(max rel {inside:.1e})")
    check(f"{tag}: differs from N_std in the bulk block", change > 1e-3, f"(|change| / |N| {change:.2e})")
    Uh, Vt = U[:, :h], Vh[:h].T
    d = late.double() - nest.double()
    y = d - Uh @ (Uh.T @ d)
    ref = nest.double() + y - (y @ Vt) @ Vt.T
    err = float((out.double() - ref).abs().max() / ref.abs().max())
    check(f"{tag}: = N_std + P_bulk(L_(n-1) - N_std) (SVD projectors)", err < 1e-6, f"(max rel {err:.1e})")


def look(mu, k, M, G):
    return mu ** k * M.double() + (1 - mu ** k) * G.double()


# functions: nesterov_lookahead_full (L_n) and nesterov_head_late_input
torch.manual_seed(13)
for m, n in ((512, 256), (256, 512), (96, 64)):
    old = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    g = torch.randn(m, n, device=dev)
    buf = old.lerp(g, 1 - MU)
    nest = g.lerp(buf, MU)
    late = torch.randn(m, n, device=dev)
    keep = [x.clone() for x in (nest, buf, late)]
    tag = f"nesthead late {m}x{n}"
    l1 = nesterov_lookahead_full(nest, buf, 1.0, MU)
    check(f"{tag}: L with k 1 = the Nesterov input bitwise, in buf's dtype", torch.equal(l1, nest) and l1.dtype == buf.dtype)
    for k in (2.0, 3.0):
        err = float((nesterov_lookahead_full(nest, buf, k, MU).double() - look(MU, k, buf, g)).abs().max()
                    / look(MU, k, buf, g).abs().max())
        check(f"{tag}: L with k {k:g} = mu^k buf + (1 - mu^k) g", err < 1e-6, f"(max rel {err:.1e})")
    check(f"{tag} frac 1: returns the Nesterov input itself", nesterov_head_late_input(nest, buf, late, 1.0) is nest)
    check(f"{tag} frac 0: returns late (P_bulk = I)", torch.equal(nesterov_head_late_input(nest, buf, late, 0.0), late))
    for frac in (0.05, 0.3):
        out = nesterov_head_late_input(nest, buf, late, frac)
        check(f"{tag} frac {frac}: dtype and shape kept", out.dtype == nest.dtype and out.shape == nest.shape)
        late_check(f"{tag} frac {frac}", out, nest, buf, late, math.ceil(frac * min(m, n)))
    check(f"{tag}: arguments not modified", all(torch.equal(a, b) for a, b in zip(keep, (nest, buf, late))))

# d = 0 (omitted or explicit) = the code before the change, bitwise: weights, momenta, Newton-Schulz inputs of every step
for split in (True, False):
    nparts = 5 if split else 3
    runs = [("mode ns", {})] + [(f"nesthead {frac} k {k:g}", dict(spectral_nesthead=frac, spectral_nesthead_k=k))
                                for frac in (0.05, 0.25) for k in (0.0, 1.0, 2.0)]
    for name, kw in runs:
        o_ps, _, o_in, o_bufs, _ = late_run(5, cls=eo_old.TensorParallelMuon, split=split, **kw)
        for extra in ({}, dict(spectral_nesthead_late=0)):
            n_ps, n_opt, n_in, n_bufs, _ = late_run(5, split=split, **kw, **extra)
            check(f"nesthead late: {name}{' late 0' if extra else ''} (QKV split {split}) bit-identical to the module before "
                  f"the change after 5 steps (weights, momenta and Newton-Schulz inputs of every step)",
                  bits_equal(o_ps, n_ps) and all(bits_equal(a, b) for a, b in zip(o_bufs, n_bufs))
                  and all(bits_equal(a, b) for a, b in zip(o_in, n_in)) and all(len(x) == nparts for x in n_in)
                  and n_opt._nesthead_late_held == {})

# d = 1: the input against the late look-ahead, step by step
STEPS = 4
for split in (True, False):
    for mu in (0.95, 0.9):
        pl_ps, _, pl_in, pl_bufs, pl_grads = late_run(STEPS, split=split, momentum=mu)
        for k in (1.0, 2.0):
            for frac in (0.05, 0.25):
                la_ps, la_opt, la_in, la_bufs, la_grads = late_run(
                    STEPS, split=split, momentum=mu, spectral_nesthead=frac, spectral_nesthead_k=k, spectral_nesthead_late=1)
                tag = f"nesthead late {frac} k {k:g} mu {mu} (QKV split {split})"
                check(f"{tag}: momenta and gradients bit-identical to plain Muon at every step",
                      all(bits_equal(a, b) for a, b in zip(pl_bufs, la_bufs))
                      and all(bits_equal(a, b) for a, b in zip(pl_grads, la_grads)))
                check(f"{tag}: step 1 (no L yet): Newton-Schulz inputs = N_std bitwise",
                      bits_equal(pl_in[0], la_in[0]) and len(la_in[0]) == (5 if split else 3))
                for s in range(1, STEPS):
                    bufs = split_parts(la_ps, la_bufs[s], split)
                    lates = [look(mu, k, M, G) for M, G in zip(split_parts(la_ps, la_bufs[s - 1], split),
                                                              split_parts(la_ps, la_grads[s - 1], split))]
                    for j, (nest_j, out_j, buf_j, late_j) in enumerate(zip(pl_in[s], la_in[s], bufs, lates)):
                        late_check(f"{tag} step {s + 1} part {j} {tuple(buf_j.shape)}", out_j, nest_j, buf_j, late_j,
                                   math.ceil(frac * min(buf_j.shape)))
                    ident = 0.0
                    for M0, G0, M1, G1 in zip(la_bufs[s - 1], la_grads[s - 1], la_bufs[s], la_grads[s]):
                        lhs = look(mu, k, M0, G0)
                        rhs = look(mu, k - 1, M1, G1) - (1 - mu ** k) * (G1.double() - G0.double())
                        ident = max(ident, float((lhs - rhs).abs().max() / lhs.abs().max()))
                    check(f"{tag} step {s + 1}: L_(n-1) = N^(k-1)_n - (1 - mu^k)(G_n - G_(n-1))", ident < 1e-6,
                          f"(max rel {ident:.1e})")
                held = [la_opt._nesthead_late_held.get(p) for p in la_ps]
                ok = all(h_ is not None and h_.device.type == "cpu" and h_.is_pinned() and h_.dtype == b.dtype
                         and h_.shape == b.shape for h_, b in zip(held, la_bufs[-1])) and len(la_opt._nesthead_late_held) == 3
                err = max(float((h_.to(dev).double() - look(mu, k, M, G)).abs().max() / look(mu, k, M, G).abs().max())
                          for h_, M, G in zip(held, la_bufs[-1], la_grads[-1])) if ok else float("inf")
                check(f"{tag}: L held per matrix in pinned host memory in buf's dtype, = mu^k M_n + (1 - mu^k) G_n",
                      ok and err < 1e-6, f"(max rel {err:.1e})")
                if k == 1.0:
                    check(f"{tag}: k 1: L = the last step's N_std bitwise (per part)",
                          bits_equal(split_parts(la_ps, [h_.to(dev) for h_ in held], split), pl_in[-1]))
                nbytes = sum(h_.numel() * h_.element_size() for h_ in held)
                check(f"{tag}: L costs 4 B per Muon value (fp32 buf)",
                      nbytes == 4 * sum(p.numel() for p in la_ps), f"({nbytes} B for {sum(p.numel() for p in la_ps)} values)")
                check(f"{tag}: weights differ from plain Muon", any(not torch.equal(a, b) for a, b in zip(pl_ps, la_ps)))

# a load (checkpoint without L) in the middle: the next step gets N_std, then late again; momenta stay plain Muon's
for split in (True, False):
    pl_ps, _, pl_in, pl_bufs, pl_grads = late_run(5, split=split)
    re_ps, re_opt, re_in, re_bufs, re_grads = late_run(5, split=split, reload_after=3, spectral_nesthead=0.05,
                                                       spectral_nesthead_k=2.0, spectral_nesthead_late=1)
    tag = f"nesthead late 0.05 k 2, load_state_dict after step 3 (QKV split {split})"
    check(f"{tag}: the state dict has no L", all(set(v) == {"momentum_buffer"} for v in re_opt.state_dict()["state"].values()))
    check(f"{tag}: momenta bit-identical to plain Muon", all(bits_equal(a, b) for a, b in zip(pl_bufs, re_bufs)))
    check(f"{tag}: steps 1 and 4 = N_std bitwise, steps 2, 3, 5 not",
          bits_equal(pl_in[0], re_in[0]) and bits_equal(pl_in[3], re_in[3])
          and not any(bits_equal(pl_in[s], re_in[s]) for s in (1, 2, 4)))
    bufs = split_parts(re_ps, re_bufs[4], split)
    lates = [look(0.95, 2.0, M, G) for M, G in zip(split_parts(re_ps, re_bufs[3], split), split_parts(re_ps, re_grads[3], split))]
    for j, (nest_j, out_j, buf_j, late_j) in enumerate(zip(pl_in[4], re_in[4], bufs, lates)):
        late_check(f"{tag} step 5 part {j}", out_j, nest_j, buf_j, late_j, math.ceil(0.05 * min(buf_j.shape)))

for name, kw in (("late 2", dict(spectral_nesthead=0.05, spectral_nesthead_late=2)),
                 ("late 0.5", dict(spectral_nesthead=0.05, spectral_nesthead_late=0.5)),
                 ("late 1 with nesthead off", dict(spectral_nesthead_late=1)),
                 ("late 1 with momentum 1", dict(spectral_nesthead=0.05, spectral_nesthead_late=1, momentum=1.0)),
                 ("late 1 with nesterov=False", dict(spectral_nesthead=0.05, spectral_nesthead_late=1, nesterov=False))):
    try:
        TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], **kw)
        check(f"nesthead late: {name} refused", False)
    except ValueError:
        check(f"nesthead late: {name} refused", True)
try:
    kw = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig(
        muon_spectral_nesthead=0.05, muon_spectral_nesthead_k=2.0, muon_spectral_nesthead_late=1))
    kw0 = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig())
    check("nesthead late: OptimizerConfig.muon_spectral_nesthead_late -> TensorParallelMuon spectral_nesthead_late; default 0",
          kw.get("spectral_nesthead_late") == 1 and kw.get("spectral_nesthead_k") == 2.0
          and kw0.get("spectral_nesthead_late") == 0, f"({kw.get('spectral_nesthead_late')}, {kw0.get('spectral_nesthead_late')})")
except Exception as e:  # noqa: BLE001
    check("nesthead late: OptimizerConfig -> kwargs", False, repr(e))

# ---------------------------------------------------------------------------------------------
# (j) nesthead late basis (MUON_SPECTRAL=nesthead:<frac>:<k>:1:<basis>, config muon_spectral_nesthead_basis; 2026-12-27): the
# head of the late input spanned by the top singular directions of this step's buf (default, as (i)), of this step's N_std
# (nest) or of S_(n-1) = mu^2 M_(n-1) + (1 - mu^2) G_(n-1) (prev, the codec link's rule; factors kept from step n - 1).
# Basis buf (omitted or explicit), d = 0 and d = 1, is checked bitwise against tests/muon_spectral_eo_before_basis.py (the
# module before this change).
# ---------------------------------------------------------------------------------------------
from megatron.core.optimizer.emerging_optimizers import nesterov_head_late_input_in, nesthead_head_factors

_spec_b = importlib.util.spec_from_file_location(
    "megatron.core.optimizer._eo_before_basis",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "muon_spectral_eo_before_basis.py"))
eo_nb = importlib.util.module_from_spec(_spec_b)
sys.modules[_spec_b.name] = eo_nb
_spec_b.loader.exec_module(eo_nb)
_nb_params = inspect.signature(eo_nb.TensorParallelMuon.__init__).parameters
check("nesthead basis: the module before the change loads (has spectral_nesthead_late, no spectral_nesthead_basis)",
      "spectral_nesthead_late" in _nb_params and "spectral_nesthead_basis" not in _nb_params)


def proj_err(u, ref):
    """max |u u^T - ref ref^T| (orthonormal columns, fp64): 0 when both span the same subspace."""
    return float((u @ u.T - ref @ ref.T).abs().max())


# functions: nesthead_head_factors and nesterov_head_late_input_in
torch.manual_seed(17)
for m, n in ((512, 256), (256, 512), (96, 64), (64, 16)):
    old = torch.randn(m, 8, device=dev) @ torch.randn(8, n, device=dev) * 3 + 0.3 * torch.randn(m, n, device=dev)
    g = torch.randn(m, n, device=dev)
    buf = old.lerp(g, 1 - MU)
    nest = g.lerp(buf, MU)
    late = torch.randn(m, n, device=dev)
    src = old + 0.5 * torch.randn(m, n, device=dev)  # another matrix as the head's source
    keep = [x.clone() for x in (nest, buf, late, src)]
    tag = f"nesthead basis {m}x{n}"
    kk = min(m, n)
    check(f"{tag}: factors None for frac 0 and frac 1",
          nesthead_head_factors(src, 0.0) is None and nesthead_head_factors(src, 1.0) is None)
    check(f"{tag} frac 1: input with a given head returns nest itself", nesterov_head_late_input_in(nest, late, 1.0, src) is nest)
    check(f"{tag} frac 0: input with a given head returns late (no head needed)",
          torch.equal(nesterov_head_late_input_in(nest, late, 0.0, None), late))
    for frac in (0.05, 0.3):
        h = math.ceil(frac * kk)
        u, v = nesthead_head_factors(src, frac)
        U, _, Vh = torch.linalg.svd(src.double() if m >= n else src.double().T, full_matrices=False)
        err_u, err_v = proj_err(u, U[:, :h]), proj_err(v, Vh[:h].T)
        eye = torch.eye(h, device=dev, dtype=torch.float64)
        orth = max(float((u.T @ u - eye).abs().max()), float((v.T @ v - eye).abs().max()))
        check(f"{tag} frac {frac}: factors fp64 of shapes ({max(m, n)}, {h}) / ({kk}, {h}), orthonormal, spanning src's top "
              f"{h} singular directions", u.dtype == torch.float64 and v.dtype == torch.float64
              and tuple(u.shape) == (max(m, n), h) and tuple(v.shape) == (kk, h) and orth < 1e-10 and err_u < 1e-8
              and err_v < 1e-8, f"(orth {orth:.1e}, projectors {err_u:.1e} / {err_v:.1e})")
        a = nesterov_head_late_input_in(nest, late, frac, src)
        check(f"{tag} frac {frac}: head = S: bitwise = nesterov_head_late_input with buf replaced by S, nest's dtype",
              torch.equal(a, nesterov_head_late_input(nest, src, late, frac)) and a.dtype == nest.dtype)
        check(f"{tag} frac {frac}: head = S's factors: bitwise = head S",
              torch.equal(nesterov_head_late_input_in(nest, late, frac, (u, v)), a))
        check(f"{tag} frac {frac}: head = nest: bitwise = nesterov_head_late_input with buf replaced by nest",
              torch.equal(nesterov_head_late_input_in(nest, late, frac, nest), nesterov_head_late_input(nest, nest, late, frac)))
        check(f"{tag} frac {frac}: head S differs from head buf",
              not torch.equal(a, nesterov_head_late_input(nest, buf, late, frac)))
        late_check(f"{tag} frac {frac} head S (in S's basis)", a, nest, src, late, h)
        try:
            nesterov_head_late_input_in(nest, late, frac, None)
            check(f"{tag} frac {frac}: no factors although 0 < h < min(m, n) refused", False)
        except RuntimeError:
            check(f"{tag} frac {frac}: no factors although 0 < h < min(m, n) refused", True)
    check(f"{tag}: arguments not modified", all(torch.equal(x, y) for x, y in zip(keep, (nest, buf, late, src))))

# basis buf (omitted or explicit), d = 0 and d = 1 = the code before the change, bitwise: weights, momenta, Newton-Schulz
# inputs of every step (5 steps; one run with a load after step 3)
for split in (True, False):
    nparts = 5 if split else 3
    runs = [("mode ns", {}, {})]
    runs += [(f"nesthead {frac} k {k:g}", dict(spectral_nesthead=frac, spectral_nesthead_k=k), {})
             for frac in (0.05, 0.25) for k in (0.0, 2.0)]
    runs += [(f"nesthead {frac} k {k:g} late 1", dict(spectral_nesthead=frac, spectral_nesthead_k=k, spectral_nesthead_late=1), {})
             for frac in (0.0, 0.05, 0.25) for k in (1.0, 2.0)]
    runs += [("nesthead 0.05 k 2 late 1, load after step 3",
              dict(spectral_nesthead=0.05, spectral_nesthead_k=2.0, spectral_nesthead_late=1), dict(reload_after=3))]
    for name, kw, rk in runs:
        o_ps, _, o_in, o_bufs, _ = late_run(5, cls=eo_nb.TensorParallelMuon, split=split, **kw, **rk)
        for extra in ({}, dict(spectral_nesthead_basis="buf")):
            n_ps, n_opt, n_in, n_bufs, _ = late_run(5, split=split, **kw, **rk, **extra)
            check(f"nesthead basis: {name}{' basis buf' if extra else ''} (QKV split {split}) bit-identical to the module "
                  f"before the change (weights, momenta and Newton-Schulz inputs of every step)",
                  bits_equal(o_ps, n_ps) and all(bits_equal(a, b) for a, b in zip(o_bufs, n_bufs))
                  and all(bits_equal(a, b) for a, b in zip(o_in, n_in)) and all(len(x) == nparts for x in n_in)
                  and n_opt._nesthead_basis_held == {})

# frac 0, k 1, d 1 (MUON_SPECTRAL=nesthead:0:1:1): the whole Nesterov input one step late
for split in (True, False):
    pl_ps, _, pl_in, pl_bufs, _ = late_run(5, split=split)
    z_ps, _, z_in, z_bufs, _ = late_run(5, split=split, spectral_nesthead=0.0, spectral_nesthead_k=1.0, spectral_nesthead_late=1)
    check(f"nesthead late frac 0 k 1 (QKV split {split}): momenta = plain Muon bitwise, step 1 = N_std, step n = plain Muon's "
          f"input of step n - 1 bitwise (the whole input one step late)",
          all(bits_equal(a, b) for a, b in zip(pl_bufs, z_bufs)) and bits_equal(pl_in[0], z_in[0])
          and all(bits_equal(pl_in[s - 1], z_in[s]) for s in range(1, 5))
          and any(not torch.equal(a, b) for a, b in zip(pl_ps, z_ps)))

# basis nest / prev, d = 1: the input step by step against the formula and bitwise against the function with buf replaced
STEPS = 4
for split in (True, False):
    for mu in (0.95, 0.9):
        pl_ps, _, pl_in, pl_bufs, pl_grads = late_run(STEPS, split=split, momentum=mu)
        for k in (1.0, 2.0):
            for frac in (0.05, 0.25):
                _, _, bb_in, _, _ = late_run(STEPS, split=split, momentum=mu, spectral_nesthead=frac,
                                             spectral_nesthead_k=k, spectral_nesthead_late=1)
                for basis in ("nest", "prev"):
                    la_ps, la_opt, la_in, la_bufs, la_grads = late_run(
                        STEPS, split=split, momentum=mu, spectral_nesthead=frac, spectral_nesthead_k=k,
                        spectral_nesthead_late=1, spectral_nesthead_basis=basis)
                    tag = f"nesthead late {frac} k {k:g} mu {mu} basis {basis} (QKV split {split})"
                    check(f"{tag}: momenta and gradients bit-identical to plain Muon at every step",
                          all(bits_equal(a, b) for a, b in zip(pl_bufs, la_bufs))
                          and all(bits_equal(a, b) for a, b in zip(pl_grads, la_grads)))
                    check(f"{tag}: step 1 (no L, no factors yet): Newton-Schulz inputs = N_std bitwise",
                          bits_equal(pl_in[0], la_in[0]) and len(la_in[0]) == (5 if split else 3))
                    for s in range(1, STEPS):
                        bufs0 = split_parts(la_ps, la_bufs[s - 1], split)
                        grads0 = split_parts(la_ps, la_grads[s - 1], split)
                        exact, srcerr = True, 0.0
                        for j, (nest_j, out_j, n0, M0, G0) in enumerate(zip(pl_in[s], la_in[s], pl_in[s - 1], bufs0, grads0)):
                            l_j = nesterov_lookahead_full(n0, M0, k, mu)  # L_(n-1) as held (fp32)
                            h = math.ceil(frac * min(nest_j.shape))
                            if basis == "nest":
                                exact &= torch.equal(out_j, nesterov_head_late_input(nest_j, nest_j, l_j, frac))
                                late_check(f"{tag} step {s + 1} part {j} {tuple(nest_j.shape)} (in N_std,n's basis)", out_j,
                                           nest_j, nest_j, look(mu, k, M0, G0), h)
                            else:
                                s_j = nesterov_lookahead_full(n0, M0, 2.0, mu)  # S_(n-1) as computed at step n - 1
                                srcerr = max(srcerr, float((s_j.double() - look(mu, 2.0, M0, G0)).abs().max()
                                                           / look(mu, 2.0, M0, G0).abs().max()))
                                exact &= torch.equal(out_j, nesterov_head_late_input(nest_j, s_j, l_j, frac))
                                late_check(f"{tag} step {s + 1} part {j} {tuple(nest_j.shape)} (in S_(n-1)'s basis)", out_j,
                                           nest_j, s_j, look(mu, k, M0, G0), h)
                        what = "N_std,n" if basis == "nest" else "S_(n-1)"
                        check(f"{tag} step {s + 1}: every part bitwise = nesterov_head_late_input with buf replaced by {what}",
                              exact)
                        if basis == "prev":
                            check(f"{tag} step {s + 1}: S_(n-1) = mu^2 M_(n-1) + (1 - mu^2) G_(n-1)", srcerr < 1e-6,
                                  f"(max rel {srcerr:.1e})")
                        check(f"{tag} step {s + 1}: differs from basis buf", not bits_equal(bb_in[s], la_in[s]))
                    if basis == "prev":
                        kept = [la_opt._nesthead_basis_held.get(p) for p in la_ps]
                        srcs = [nesterov_lookahead_full(n_, b_, 2.0, mu)
                                for n_, b_ in zip(pl_in[-1], split_parts(la_ps, la_bufs[-1], split))]
                        flat = [f for fs in kept if fs is not None for f in fs]
                        ok = all(fs is not None for fs in kept) and len(flat) == len(srcs) and all(
                            f is not None and all(t.device.type == "cpu" and t.is_pinned() and t.dtype == torch.float64
                                                  for t in f) for f in flat)
                        same = ok and all(torch.equal(f[0].to(dev), r[0]) and torch.equal(f[1].to(dev), r[1])
                                          for f, r in zip(flat, (nesthead_head_factors(x, frac) for x in srcs)))
                        nbytes = sum(t.numel() * t.element_size() for f in flat for t in f) if ok else -1
                        want = sum(8 * math.ceil(frac * min(x.shape)) * (max(x.shape) + min(x.shape)) for x in srcs)
                        check(f"{tag}: factors of the last S_n held per part in pinned host memory, fp64, bitwise = "
                              f"nesthead_head_factors(S_n), 8 h (max + min) B per part", ok and same and nbytes == want,
                              f"({nbytes} B for {sum(p.numel() for p in la_ps)} values)")
                    else:
                        check(f"{tag}: no factors held", la_opt._nesthead_basis_held == {})

# a load (checkpoint without L or factors) in the middle: the next step gets N_std, then late again in the chosen basis
for basis in ("nest", "prev"):
    for split in (True, False):
        pl_ps, _, pl_in, pl_bufs, pl_grads = late_run(5, split=split)
        re_ps, re_opt, re_in, re_bufs, re_grads = late_run(5, split=split, reload_after=3, spectral_nesthead=0.05,
                                                           spectral_nesthead_k=2.0, spectral_nesthead_late=1,
                                                           spectral_nesthead_basis=basis)
        tag = f"nesthead late 0.05 k 2 basis {basis}, load_state_dict after step 3 (QKV split {split})"
        check(f"{tag}: the state dict has neither L nor factors",
              all(set(v) == {"momentum_buffer"} for v in re_opt.state_dict()["state"].values()))
        check(f"{tag}: momenta bit-identical to plain Muon", all(bits_equal(a, b) for a, b in zip(pl_bufs, re_bufs)))
        check(f"{tag}: steps 1 and 4 = N_std bitwise, steps 2, 3, 5 not",
              bits_equal(pl_in[0], re_in[0]) and bits_equal(pl_in[3], re_in[3])
              and not any(bits_equal(pl_in[s], re_in[s]) for s in (1, 2, 4)))
        exact = True
        for nest_j, out_j, n0, b0 in zip(pl_in[4], re_in[4], pl_in[3], split_parts(re_ps, re_bufs[3], split)):
            l_j = nesterov_lookahead_full(n0, b0, 2.0, 0.95)
            head = nest_j if basis == "nest" else nesterov_lookahead_full(n0, b0, 2.0, 0.95)
            exact &= torch.equal(out_j, nesterov_head_late_input(nest_j, head, l_j, 0.05))
        check(f"{tag}: step 5 bitwise = the late input from step 4's L {'and S' if basis == 'prev' else ''}", exact)

torch.manual_seed(21)
for basis in ("nest", "prev"):
    ps = [torch.nn.Parameter(torch.randn(96, 64, device=dev)), torch.nn.Parameter(torch.randn(64, 160, device=dev))]
    opt = TensorParallelMuon(ps, lr=0.01, spectral_nesthead=0.05, spectral_nesthead_k=1.0, spectral_nesthead_late=1,
                             spectral_nesthead_basis=basis)
    for _ in range(2):
        for p in ps:
            p.grad = torch.randn(p.shape, device=dev)
        opt.step()
    filled = len(opt._nesthead_late_held) == 2 and len(opt._nesthead_basis_held) == (2 if basis == "prev" else 0)
    opt.load_state_dict(opt.state_dict())
    check(f"nesthead late basis {basis}: load_state_dict clears the kept L and head factors",
          filled and opt._nesthead_late_held == {} and opt._nesthead_basis_held == {})

for name, kw in (("basis foo", dict(spectral_nesthead=0.05, spectral_nesthead_late=1, spectral_nesthead_basis="foo")),
                 ("basis nest with late 0", dict(spectral_nesthead=0.05, spectral_nesthead_basis="nest")),
                 ("basis prev with late 0", dict(spectral_nesthead=0.05, spectral_nesthead_basis="prev")),
                 ("basis prev with nesthead off", dict(spectral_nesthead_basis="prev"))):
    try:
        TensorParallelMuon([torch.nn.Parameter(torch.randn(8, 8, device=dev))], **kw)
        check(f"nesthead late: {name} refused", False)
    except ValueError:
        check(f"nesthead late: {name} refused", True)
try:
    kw = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig(
        muon_spectral_nesthead=0.05, muon_spectral_nesthead_k=1.0, muon_spectral_nesthead_late=1,
        muon_spectral_nesthead_basis="prev"))
    kw0 = _kwargs_from_config(TensorParallelMuon, "muon", OptimizerConfig())
    check("nesthead basis: OptimizerConfig.muon_spectral_nesthead_basis -> TensorParallelMuon spectral_nesthead_basis; "
          "default buf", kw.get("spectral_nesthead_basis") == "prev" and kw0.get("spectral_nesthead_basis") == "buf",
          f"({kw.get('spectral_nesthead_basis')}, {kw0.get('spectral_nesthead_basis')})")
except Exception as e:  # noqa: BLE001
    check("nesthead basis: OptimizerConfig -> kwargs", False, repr(e))

# time per matrix (TF32 on, as in training) vs Newton-Schulz
torch.backends.cuda.matmul.allow_tf32 = True
TIMED = SpectralStepAdapter(0.05, 0.05, log_dir=os.path.join(tmp, "timing"))
# 0.8B: 7168x1024, 1024x3584, 2048x1024; 9B: 24576x4096 (MLP fc1), 4096x12288 (fc2), 12352x4096 (GDN in_proj),
# 4096x4096; 35B-A3B: 1024x2048 / 2048x512 (one expert's fc1 / fc2), 12352x2048. "NS5+adapt" = armed and scored
# every step (K = 1): the monitor's cost per part and measured step
for m, n in ((7168, 1024), (1024, 3584), (2048, 1024), (24576, 4096), (4096, 12288), (12352, 4096), (4096, 4096),
             (1024, 2048), (2048, 512), (12352, 2048)):
    g = torch.randn(m, n, device=dev)
    for name, fn in (("spectral", lambda x: spectral_update(x, "power", 0.5)), ("NS5", lambda x: newton_schulz(x, steps=5)),
                     ("NS5+damp", lambda x: damp_top_directions(newton_schulz(x, steps=5), x, 0.01, 0.25)),
                     ("nesthead0.05+NS5", lambda x: newton_schulz(nesterov_head_input(x, 0.9 * x, 0.05), steps=5)),
                     ("nesthead0.05k2+NS5", lambda x: newton_schulz(nesterov_head_input(x, 0.9 * x, 0.05, 2.0, 0.95), steps=5)),
                     ("NS5+adapt", lambda x: TIMED.update((x.size(0), x.size(1)), newton_schulz(x, steps=5), x, x))):
        fn(g)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            fn(g)
        torch.cuda.synchronize()
        print(f"[INFO] {m}x{n} {name}: {(time.time() - t0) / 5 * 1e3:.1f} ms", flush=True)
# nesthead late per matrix: L to and from pinned host memory (blocking copies) + the late input + NS5, against NS5 and
# nesthead k 2 + NS5 (the 35B-A3B shapes; 12352x2048 is the largest Muon matrix there)
for m, n in ((7168, 1024), (1024, 2048), (2048, 512), (12352, 2048), (24576, 4096)):
    g = torch.randn(m, n, device=dev)
    b = 0.9 * g + 0.1 * torch.randn(m, n, device=dev)
    held_t = torch.empty(m, n, pin_memory=True)
    held_t.copy_(g)

    def late_path(x):
        late = held_t.to(dev)
        held_t.copy_(nesterov_lookahead_full(x, b, 2.0, 0.95))
        return newton_schulz(nesterov_head_late_input(x, b, late, 0.05), steps=5)

    held_f = []

    def late_nest(x):  # basis nest
        late = held_t.to(dev)
        held_t.copy_(nesterov_lookahead_full(x, b, 2.0, 0.95))
        return newton_schulz(nesterov_head_late_input_in(x, late, 0.05, x), steps=5)

    def late_prev(x):  # basis prev: the kept factors to the device, this step's factors of S_n to pinned host memory
        late = held_t.to(dev)
        f = tuple(t.to(dev) for t in held_f) if held_f else None
        cur = nesterov_lookahead_full(x, b, 2.0, 0.95)
        held_t.copy_(cur)
        nf = nesthead_head_factors(cur, 0.05)
        if not held_f:
            held_f.extend(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, pin_memory=True) for t in nf)
        for kept, t in zip(held_f, nf):
            kept.copy_(t)
        return newton_schulz(nesterov_head_late_input_in(x, late, 0.05, f if f is not None else nf), steps=5)

    for name, fn in (("NS5", lambda x: newton_schulz(x, steps=5)),
                     ("nesthead0.05k2+NS5", lambda x: newton_schulz(nesterov_head_input(x, b, 0.05, 2.0, 0.95), steps=5)),
                     ("nesthead0.05k2late1+NS5", late_path), ("nesthead0.05k2late1nest+NS5", late_nest),
                     ("nesthead0.05k2late1prev+NS5", late_prev)):
        fn(g)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            fn(g)
        torch.cuda.synchronize()
        print(f"[INFO] {m}x{n} {name}: {(time.time() - t0) / 5 * 1e3:.1f} ms", flush=True)
    print(f"[INFO] {m}x{n} basis prev: factors held {sum(t.numel() * t.element_size() for t in held_f)} B "
          f"(L {held_t.numel() * held_t.element_size()} B)", flush=True)
print("ALL PASSED" if not FAILED else f"FAILED: {FAILED}", flush=True)
sys.exit(1 if FAILED else 0)
