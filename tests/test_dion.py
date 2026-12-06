"""Unit tests of megatron/core/optimizer/dion.py (optional patch set "dion"), 4 GPUs of one node.

    srun ... torchrun --nproc_per_node=4 tests/test_dion.py      (tests/run_dion_tests.sbatch)

1. single rank vs an independent fp64 implementation of the paper's algorithm;
2. two optimizer instances (ranks 0+1 and 2+3, each pair an inter-instance group), every rank with
   its own gradients g_i: weights bitwise identical within the pair, equal to single-instance
   Dion on sum_i g_i; momentum averaging (done before checkpoints) changes nothing;
3. bf16 communication: still bitwise identical within the pair, close to the reference;
4. a matrix with zero gradients stays finite; mismatched matrices across instances are refused;
5. time of one optimizer step on a realistic per-rank set of matrices: Dion (r = 1/4, 1/16)
   vs Muon (emerging_optimizers, 5 Newton-Schulz steps);
6. subspace turnover (patch dion/0002): drain and random directions vs the fp64 reference, exact
   across instances; diagnostics leave the update unchanged, agree across instances, stay in
   range (overlap in [0, 1], served <= top-r <= 1, both 1 at full rank);
7. trace and cancellation diagnostics (patch dion/0003): the trace leaves the update unchanged,
   holds what a replay of the matrix needs (replayed in fp64 from the first step's momentum and Q
   and every step's gradient, it reproduces the traced factors), the summed factors are the sum
   of the instances' factors; cancellation ratios are 1 when the instances see the same gradient
   and > 1 otherwise;
8. quantized factors (patch dion/0004): delta = 0 is bitwise the default; the rounding error is
   delta / sqrt(12) of each column's rms (with dither: unbiased, different on the two instances;
   without: multiples of the step); weights stay bitwise identical across instances and move away
   from the unquantized run in proportion to delta;
9. consensus on the exchanged subspaces (patch dion/0005): the weights and the summed momentum
   are those of the default rule, the instances' factors stop drifting apart (cancellation
   ratios of B Q and B^T P stay near 1), also with bf16 and quantized factors;
10. predictive coding (patch dion/0006): without rounding bitwise the default; with rounding the
    instances stay bitwise identical, the prediction leaves less than the factor, the symbols
    need fewer bits than without prediction; also with the consensus rule and across an
    averaging of the momenta.
"""

import glob
import math
import os
import shutil
import sys
import time

import torch
import torch.distributed as dist

from megatron.core.optimizer.dion import (
    Dion,
    dion_scale_factor,
    orthonormalize,
    pop_diagnostics,
    request_diagnostics,
    request_trace,
)

SHAPES = [(256, 512), (512, 128), (300, 200), (256, 512)]
LR, MU, WD = 0.02, 0.95, 0.1
FAILED = []


def check(name, ok, detail=""):
    rank = dist.get_rank()
    flag = torch.tensor([0 if ok else 1], device="cuda")
    dist.all_reduce(flag)
    if rank == 0:
        print(f"[{'PASS' if flag.item() == 0 else 'FAIL'}] {name} {detail}", flush=True)
    if flag.item():
        FAILED.append(name)


def make_params(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(m, n, device="cuda", generator=g) * 0.02 for m, n in SHAPES]


def grads_for(step, instance, seed=100):
    g = torch.Generator(device="cuda").manual_seed(seed + 1000 * step + instance)
    return [torch.randn(m, n, device="cuda", generator=g) for m, n in SHAPES]


def reference(xs0, grad_fn, steps, rank_fraction, mult=8, q_seed=1234, drain=None, random_fraction=0.0):
    """Dion from the paper, fp64, one process; grad_fn(step) = the global gradient. drain and
    random_fraction as in patch dion/0002 (random columns: one generator per run of equal shapes,
    seeded with the run's first position and the step, as Dion._plan groups them)."""
    xs = [x.double().clone() for x in xs0]
    ms = [torch.zeros_like(x) for x in xs]
    qs, ranks = [], []
    for i, x in enumerate(xs):
        k = min(x.shape)
        r = max(1, min(k, math.ceil(math.ceil(rank_fraction * k) / mult) * mult))
        ranks.append(r)
        gen = torch.Generator(device="cuda").manual_seed(q_seed + i)
        q = torch.randn(x.shape[1], r, device="cuda", dtype=torch.float32, generator=gen)
        qs.append((q / q.norm(dim=0, keepdim=True)).double())
    runs = []
    for i in sorted(range(len(xs)), key=lambda i: (xs[i].shape[0], xs[i].shape[1], i)):
        if runs and xs[runs[-1][0]].shape == xs[i].shape:
            runs[-1].append(i)
        else:
            runs.append([i])
    d = (1 - MU) if drain is None else drain
    for t in range(steps):
        gs = grad_fn(t)
        if random_fraction > 0:
            for run in runs:
                r, n = ranks[run[0]], xs[run[0]].shape[1]
                r_rand = max(0, min(r - 1, round(random_fraction * r)))
                if r_rand:
                    gen = torch.Generator(device="cuda").manual_seed(q_seed + 1_000_003 * (t + 1) + run[0])
                    om = torch.randn(len(run), n, r_rand, device="cuda", dtype=torch.float32, generator=gen)
                    om = om / om.norm(dim=1, keepdim=True)
                    for j, i in enumerate(run):
                        qs[i][:, r - r_rand :] = om[j].double()
        for i, x in enumerate(xs):
            b = ms[i] + gs[i].double()
            p, _ = torch.linalg.qr(b @ qs[i])
            r_ = b.t() @ p
            ms[i] = b - d * p @ r_.t()
            qs[i] = r_ / (r_.norm(dim=0, keepdim=True) + 1e-8)
            x.mul_(1 - LR * WD)
            x.add_(p @ qs[i].t(), alpha=-LR * dion_scale_factor(x.shape[0], x.shape[1], "spectral"))
    return xs


def run_dion(xs0, grad_fn, steps, rank_fraction, group, comm_dtype="fp32", average_at=None, **kw):
    xs = [torch.nn.Parameter(x.clone()) for x in xs0]
    opt = Dion(xs, lr=LR, mu=MU, weight_decay=WD, rank_fraction=rank_fraction,
               comm_dtype=comm_dtype, inter_instance_group=group, **kw)
    for t in range(steps):
        for x, g in zip(xs, grad_fn(t)):
            x.grad = g.clone()
        opt.step()
        if average_at is not None and t == average_at:
            opt.average_momentum_across_instances()
    return [x.detach() for x in xs], opt


def bitwise_across(xs, group):
    same = True
    for x in xs:
        buf = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(buf, x.contiguous(), group=group)
        same &= torch.equal(buf[0], buf[1])
    return same


def diag_means(stats):
    """[overlap_1, overlap_k, served, top_r] means over all matrices of pop_diagnostics() sums."""
    tot = [sum(v[i] for v in stats.values()) for i in range(6)]
    n, nk = max(tot[0], 1.0), max(tot[3], 1.0)
    return [tot[1] / n, tot[2] / nk, tot[4] / n, tot[5] / n], tot


def diag_trace(xs0, grad_fn, steps, rank_fraction, group, **kw):
    """Per-step diagnostic means of one run."""
    xs = [torch.nn.Parameter(x.clone()) for x in xs0]
    opt = Dion(xs, lr=LR, mu=MU, weight_decay=WD, rank_fraction=rank_fraction,
               comm_dtype="fp32", inter_instance_group=group, **kw)
    out = []
    request_diagnostics(True)
    for t in range(steps):
        for x, g in zip(xs, grad_fn(t)):
            x.grad = g.clone()
        opt.step()
        out.append(diag_means(pop_diagnostics())[0])
    request_diagnostics(False)
    return out


def run_traced(xs0, grad_fn, steps, rank_fraction, group, directory, peers=(0, 2), comm_dtype="fp32", **kw):
    """run_dion with the trace on: iteration t + 1 names the files, the first step holds M and Q."""
    xs = [torch.nn.Parameter(x.clone()) for x in xs0]
    opt = Dion(xs, lr=LR, mu=MU, weight_decay=WD, rank_fraction=rank_fraction, comm_dtype=comm_dtype,
               inter_instance_group=group, **kw)
    for t in range(steps):
        for x, g in zip(xs, grad_fn(t)):
            x.grad = g.clone()
        request_trace(directory, step=t + 1, buffers=t == 0, peers=peers)
        opt.step()
    request_trace(None)
    return [x.detach() for x in xs], opt


def load_trace(directory, step, rank):
    files = glob.glob(os.path.join(directory, f"step{step:06d}_rank{rank:03d}_opt*.pt"))
    assert len(files) == 1, f"{len(files)} trace files for step {step} rank {rank} in {directory}"
    return torch.load(files[0], map_location="cuda")


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp(min=1e-300))


def _chol_qr2(p):
    for _ in range(2):
        chol, _ = torch.linalg.cholesky_ex(p.mT @ p)
        p = torch.linalg.solve_triangular(chol, p.mT, upper=False).mT
    return p


def max_rel(a_list, b_list):
    return max(float((a.double() - b.double()).norm() / b.double().norm()) for a, b in zip(a_list, b_list))


def main():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    assert world == 4, "run with 4 ranks"
    if rank == 0:
        print(f"[INFO] TORCH_ALLOW_TF32_CUBLAS_OVERRIDE={os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')} "
              f"allow_tf32={torch.backends.cuda.matmul.allow_tf32} "
              f"fp32 matmul precision={torch.get_float32_matmul_precision()}", flush=True)
    # Exactness checks in true fp32 (the container enables TF32 for fp32 GEMMs by default).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
    pair = pairs[rank // 2]
    instance = rank % 2  # position inside the pair = optimizer instance
    steps, frac = 8, 0.25

    # 1. single rank (no instances) vs fp64 reference, global gradient = grads_for(t, 0)
    xs0 = make_params(7)
    ours, _ = run_dion(xs0, lambda t: grads_for(t, 0), steps, frac, group=None)
    ref = reference(xs0, lambda t: grads_for(t, 0), steps, frac)
    err = max_rel(ours, ref)
    check("single instance == fp64 reference", err < 1e-4, f"(max rel. error {err:.2e})")
    ours_full, _ = run_dion(xs0, lambda t: grads_for(t, 0), steps, 1.0, group=None)
    ref_full = reference(xs0, lambda t: grads_for(t, 0), steps, 1.0)
    err = max_rel(ours_full, ref_full)
    check("full rank == fp64 reference", err < 1e-4, f"(max rel. error {err:.2e})")

    # 2. two instances: instance i sees g_i; the global gradient is g_0 + g_1
    def local(t):
        return grads_for(t, instance)

    def global_(t):
        return [a + b for a, b in zip(grads_for(t, 0), grads_for(t, 1))]

    ours2, opt2 = run_dion(xs0, local, steps, frac, group=pair)
    same = True
    for x in ours2:
        buf = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(buf, x.contiguous(), group=pair)
        same &= torch.equal(buf[0], buf[1])
    check("2 instances: weights bitwise identical across instances", same)
    check("2 instances: sync check reports 0", opt2.check_instances_in_sync() == 0.0)
    ref2 = reference(xs0, global_, steps, frac)
    err = max_rel(ours2, ref2)
    check("2 instances == single-instance Dion on the summed gradient", err < 1e-4, f"(max rel. error {err:.2e})")
    ours_avg, _ = run_dion(xs0, local, steps, frac, group=pair, average_at=3)
    err = max_rel(ours_avg, ours2)
    check("momentum averaging across instances is a no-op", err < 1e-5, f"(max rel. diff {err:.2e})")

    # 3. bf16 communication
    ours_bf, _ = run_dion(xs0, local, steps, frac, group=pair, comm_dtype="bf16")
    same = True
    for x in ours_bf:
        buf = [torch.empty_like(x) for _ in range(2)]
        dist.all_gather(buf, x.contiguous(), group=pair)
        same &= torch.equal(buf[0], buf[1])
    check("bf16 comm: weights bitwise identical across instances", same)
    err = max_rel(ours_bf, ref2)
    check("bf16 comm: close to the fp64 reference", err < 3e-2, f"(max rel. error {err:.2e})")

    # orthonormalize: random, rank-deficient (rank r/2) and zero matrices
    g = torch.Generator(device="cuda").manual_seed(5)
    full = torch.randn(6, 300, 40, device="cuda", generator=g)
    low = torch.randn(6, 300, 20, device="cuda", generator=g) @ torch.randn(6, 20, 40, device="cuda", generator=g)
    cases = {"random": full, "rank-deficient": low, "zero": torch.zeros(6, 300, 40, device="cuda")}
    for name, mat in cases.items():
        q = orthonormalize(mat)
        ortho = float((q.mT @ q - torch.eye(40, device="cuda")).abs().max())
        span = float((q @ (q.mT @ mat) - mat).norm() / (mat.norm() + 1e-30))
        check(f"orthonormalize {name}: orthonormal columns spanning P", ortho < 1e-4 and span < 1e-4,
              f"(|QtQ-I| {ortho:.1e}, span residual {span:.1e})")

    # 4. zero gradient for one matrix (an expert without tokens) / mismatched layouts
    def zero_first(t):
        g = local(t)
        g[0].zero_()
        return g

    ours_z, opt_z = run_dion(xs0, zero_first, steps, frac, group=pair)
    finite = all(torch.isfinite(x).all() for x in ours_z) and all(torch.isfinite(q).all() for q in opt_z._q.values())
    check("zero-gradient matrix stays finite", bool(finite))
    bad = [torch.nn.Parameter(torch.randn(64 if instance == 0 else 72, 32, device="cuda"))]
    opt_bad = Dion(bad, lr=LR, inter_instance_group=pair)
    bad[0].grad = torch.randn_like(bad[0])
    try:
        opt_bad.step()
        refused = False
    except RuntimeError:
        refused = True
    check("mismatched matrices across instances are refused", refused)

    # 6. subspace turnover (patch dion/0002)
    ours_d0, _ = run_dion(xs0, local, steps, frac, group=pair, drain=1 - MU)
    check("drain = 1 - mu is bitwise the default", all(torch.equal(a, b) for a, b in zip(ours_d0, ours2)))
    for d in (0.5, 1.0):
        ours_d, _ = run_dion(xs0, local, steps, frac, group=pair, drain=d)
        check(f"drain {d}: weights bitwise identical across instances", bitwise_across(ours_d, pair))
        err = max_rel(ours_d, reference(xs0, global_, steps, frac, drain=d))
        check(f"drain {d}: 2 instances == fp64 reference on the summed gradient", err < 1e-4,
              f"(max rel. error {err:.2e})")
    ours_rnd, _ = run_dion(xs0, local, steps, frac, group=pair, random_fraction=0.5)
    check("random 1/2: weights bitwise identical across instances", bitwise_across(ours_rnd, pair))
    err = max_rel(ours_rnd, reference(xs0, global_, steps, frac, random_fraction=0.5))
    check("random 1/2: 2 instances == fp64 reference on the summed gradient", err < 1e-4,
          f"(max rel. error {err:.2e})")
    diff = max_rel(ours_rnd, ours2)
    check("random 1/2 changes the update", diff > 1e-3, f"(rel. difference to default {diff:.2e})")
    request_diagnostics(True)
    ours_dg, _ = run_dion(xs0, local, steps, frac, group=pair)
    request_diagnostics(False)
    stats = pop_diagnostics()
    check("diagnostics leave the update bitwise unchanged", all(torch.equal(a, b) for a, b in zip(ours_dg, ours2)))
    means, tot = diag_means(stats)
    check("diagnostics: one entry per matrix and step", tot[0] == steps * len(SHAPES) and tot[3] == (steps - 1) * len(SHAPES),
          f"(matrices {tot[0]:.0f}, with overlap_k {tot[3]:.0f})")
    in_range = all(-1e-9 <= v[1] / v[0] <= 1 + 1e-6 and v[4] <= v[5] + 1e-6 and v[5] / v[0] <= 1 + 1e-6
                   for v in stats.values())
    check("diagnostics in range (overlap in [0,1], served <= top-r <= 1)", in_range,
          f"(overlap_1 {means[0]:.3f}, overlap_k {means[1]:.3f}, served {means[2]:.3f}, top-r {means[3]:.3f})")
    vec = torch.tensor(tot, dtype=torch.float64, device="cuda")
    buf = [torch.empty_like(vec) for _ in range(2)]
    dist.all_gather(buf, vec, group=pair)
    check("diagnostics identical across instances", torch.allclose(buf[0], buf[1], rtol=1e-12, atol=0))
    full = diag_trace(xs0, local, 3, 1.0, pair)[-1]
    check("diagnostics at full rank: served = top-r = 1", abs(full[2] - 1) < 1e-5 and abs(full[3] - 1) < 1e-9,
          f"(served {full[2]:.6f}, top-r {full[3]:.6f})")
    if rank == 0:
        print("[INFO] per-step diagnostics, rank 1/4 (overlap_1 / served / top-r), steps 1, 5, 10, 20, 30:", flush=True)
    for name, fn, kw in (("fresh gradients", local, {}),
                         ("constant gradient", lambda t: grads_for(0, instance), {}),
                         ("constant, drain 1.0", lambda t: grads_for(0, instance), {"drain": 1.0}),
                         ("constant, random 1/2", lambda t: grads_for(0, instance), {"random_fraction": 0.5})):
        tr = diag_trace(xs0, fn, 30, frac, pair, **kw)
        if rank == 0:
            print(f"  {name:22s} " + "  ".join(f"{tr[i][0]:.3f}/{tr[i][2]:.3f}/{tr[i][3]:.3f}" for i in (0, 4, 9, 19, 29)), flush=True)

    # 7. trace and cancellation diagnostics (patch dion/0003)
    tdir = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"dion-trace-test-{os.environ.get('SLURM_JOB_ID', 'x')}")
    check("diagnostics: 14 sums per shape", all(len(v) == 14 for v in stats.values()))
    n_all = sum(v[0] for v in stats.values())
    cancel = [sum(v[i] for v in stats.values()) / n_all for i in (6, 7, 8)]
    lowest = min(v[i] / v[0] for v in stats.values() for i in (6, 7, 8))
    check("cancellation ratios >= 1; > 1.2 for the buffers of independent gradients",
          lowest >= 1 - 1e-6 and cancel[2] > 1.2, f"(mean cancel p/r/b {cancel[0]:.3f}/{cancel[1]:.3f}/{cancel[2]:.3f})")
    request_diagnostics(True)
    run_dion(xs0, lambda t: grads_for(t, 0), steps, frac, group=pair)  # both instances: the same gradient
    request_diagnostics(False)
    same_stats = pop_diagnostics()
    worst = max(abs(v[i] / v[0] - 1) for v in same_stats.values() for i in (6, 7, 8))
    check("cancellation ratios = 1 when the instances see the same gradient", worst < 1e-5, f"(max |ratio - 1| {worst:.1e})")

    request_diagnostics(True)  # trace and diagnostics together, as in a training run
    ours_tr, _ = run_traced(xs0, local, steps, frac, pair, os.path.join(tdir, "fp32"))
    request_diagnostics(False)
    pop_diagnostics()
    check("trace (+ diagnostics) leaves the update bitwise unchanged", all(torch.equal(a, b) for a, b in zip(ours_tr, ours2)))
    ours_trb, _ = run_traced(xs0, local, steps, frac, pair, os.path.join(tdir, "bf16"), comm_dtype="bf16")
    check("trace, bf16 comm: update bitwise unchanged", all(torch.equal(a, b) for a, b in zip(ours_trb, ours_bf)))
    run_traced(xs0, local, 2, frac, pair, os.path.join(tdir, "peers"), peers=(0,))
    dist.barrier()
    here = len(glob.glob(os.path.join(tdir, "peers", f"step*_rank{rank:03d}_opt*.pt")))
    check("trace only on the ranks of the requested peer ids", here == (2 if rank < 2 else 0), f"(rank {rank}: {here} files)")

    lead, peer = rank - instance, rank ^ 1  # instance 0 of this pair (holds the sums); the other rank of the pair
    first = load_trace(os.path.join(tdir, "fp32"), 1, rank)
    n_mat = len(first["matrices"])
    keys_ok = (n_mat == 3 and first["meta"]["instance"] == instance and first["meta"]["peer_id"] == lead
               and all({"G", "P_loc", "R_loc", "M", "Q", "lr"} <= set(m) for m in first["matrices"])
               and all(("P_sum" in m and "R_sum" in m) == (instance == 0) for m in first["matrices"])
               and "M" not in load_trace(os.path.join(tdir, "fp32"), 2, rank)["matrices"][0])
    check("trace: one matrix per run, buffers in the first step, sums on instance 0", keys_ok, f"({n_mat} matrices)")
    errs = {"P_loc": 0.0, "R_loc": 0.0, "P_sum": 0.0, "R_sum": 0.0}
    for j in range(n_mat):
        m_j, q_j = first["matrices"][j]["M"].double(), first["matrices"][j]["Q"].double()
        for t in range(1, steps + 1):
            mine, other, head = (load_trace(os.path.join(tdir, "fp32"), t, rk)["matrices"][j] for rk in (rank, peer, lead))
            b = m_j + mine["G"].double()
            errs["P_loc"] = max(errs["P_loc"], rel(b @ q_j, mine["P_loc"]))
            errs["P_sum"] = max(errs["P_sum"], rel(mine["P_loc"] + other["P_loc"], head["P_sum"]))
            errs["R_sum"] = max(errs["R_sum"], rel(mine["R_loc"] + other["R_loc"], head["R_sum"]))
            p_j = orthonormalize(head["P_sum"].float()[None])[0].double()
            errs["R_loc"] = max(errs["R_loc"], rel(b.t() @ p_j, mine["R_loc"]))
            r_j = head["R_sum"].double()
            m_j = b - (1 - MU) / 2 * p_j @ r_j.t()
            q_j = r_j / (r_j.norm(dim=0, keepdim=True) + 1e-8)
    check("trace: fp64 replay from M, Q and the gradients reproduces the factors of all steps",
          max(errs.values()) < 1e-4, "(max rel. error " + ", ".join(f"{k} {v:.1e}" for k, v in errs.items()) + ")")
    bf_mine, bf_other, bf_head = (load_trace(os.path.join(tdir, "bf16"), steps, rk)["matrices"][0] for rk in (rank, peer, lead))
    err = rel(bf_mine["P_loc"] + bf_other["P_loc"], bf_head["P_sum"])
    check("trace, bf16 comm: fp32 local factors, bf16 sums", bf_mine["P_loc"].dtype == torch.float32
          and bf_head["P_sum"].dtype == torch.bfloat16 and bf_head["R_sum"].dtype == torch.bfloat16 and err < 1e-2,
          f"(sum of the fp32 factors vs the received bf16 sum: {err:.1e})")
    dist.barrier()
    if rank == 0:
        shutil.rmtree(tdir)  # this test's own files

    # cancellation over time: a gradient common to the instances plus each instance's own noise
    def shared_plus_own(t):
        return [c + 0.5 * o for c, o in zip(grads_for(t, 7), grads_for(t, instance))]

    xs = [torch.nn.Parameter(x.clone()) for x in xs0]
    opt = Dion(xs, lr=LR, mu=MU, weight_decay=WD, rank_fraction=frac, comm_dtype="bf16", inter_instance_group=pair)
    request_diagnostics(True)
    growth = []
    for t in range(120):
        for x, g in zip(xs, shared_plus_own(t)):
            x.grad = g.clone()
        opt.step()
        st = pop_diagnostics()
        n_st = sum(v[0] for v in st.values())
        growth.append([sum(v[i] for v in st.values()) / n_st for i in (6, 7, 8)])
        if t == 79:
            opt.average_momentum_across_instances()
    request_diagnostics(False)
    if rank == 0:
        print("[INFO] cancel p/r/b, shared gradient + 0.5 x own noise, steps 1, 10, 40, 80 | momenta averaged | 81, 120:",
              flush=True)
        print("  " + "  ".join("/".join(f"{x:.3f}" for x in growth[i]) for i in (0, 9, 39, 79, 80, 119)), flush=True)
    check("averaging the momenta lowers the cancellation ratio of the buffers",
          growth[80][2] < growth[79][2],
          f"(cancel_b step 10 {growth[9][2]:.3f}, 80 {growth[79][2]:.3f}, 81 {growth[80][2]:.3f})")

    # 8. quantized factors (patch dion/0004)
    ours_q0, opt_q = run_dion(xs0, local, steps, frac, group=pair, quant_delta_p=0.0, quant_delta_r=0.0, quant_dither=True)
    check("quantization off is bitwise the default", all(torch.equal(a, b) for a, b in zip(ours_q0, ours2)))
    g = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(3, 400, 24, device="cuda", generator=g) * torch.logspace(-3, 2, 24, device="cuda")
    col_rms = x.square().mean(dim=1, keepdim=True).sqrt()
    for delta in (1 / 16, 1.0):
        opt_q.quant_dither = True
        err = (opt_q._quantize(x, delta, 0, 0) - x) / col_rms
        rms, bias = float(err.square().mean().sqrt()), float(err.mean().abs())
        worst = float((err.square().mean(dim=1).sqrt() / (delta / 12**0.5) - 1).abs().max())
        check(f"quantize delta {delta:g}, dither: error = delta/sqrt(12) of every column's rms, unbiased",
              abs(rms / (delta / 12**0.5) - 1) < 0.02 and worst < 0.15 and bias < 0.02 * delta,
              f"(rms error {rms:.4f} vs {delta / 12**0.5:.4f}, worst column off by {worst:.2f}, mean {bias:.1e})")
        opt_q.quant_dither = False
        plain = opt_q._quantize(x, delta, 0, 0)
        ratio = plain / (delta * col_rms)
        err = float(((plain - x) / col_rms).square().mean().sqrt())
        check(f"quantize delta {delta:g}, no dither: multiples of the step, error <= delta/sqrt(12)",
              float((ratio - ratio.round()).abs().max()) < 1e-3 and err <= 1.02 * delta / 12**0.5,
              f"(rms error {err:.4f})")
    opt_q.quant_dither = True
    mine = opt_q._quantize(x, 0.5, 0, 0)
    buf = [torch.empty_like(mine) for _ in range(2)]
    dist.all_gather(buf, mine.contiguous(), group=pair)
    check("dither differs between the instances", not torch.equal(buf[0], buf[1]))
    moved = []
    for delta, dither in ((1 / 16, True), (1.0, True), (1.0, False)):
        ours_q, _ = run_dion(xs0, local, steps, frac, group=pair, quant_delta_p=delta, quant_delta_r=delta, quant_dither=dither)
        check(f"quantized delta {delta:g}{'' if dither else ', no dither'}: weights bitwise identical across instances",
              bitwise_across(ours_q, pair))
        moved.append(max_rel(ours_q, ours2))
    check("quantization moves the weights in proportion to delta", 1e-6 < moved[0] < moved[1] and moved[0] < 0.1,
          f"(rel. difference to the unquantized run: delta 1/16 {moved[0]:.2e}, delta 1 {moved[1]:.2e}, delta 1 no dither {moved[2]:.2e})")

    # 9. consensus on the exchanged subspaces (patch dion/0005)
    def drift_run(n_steps, grad_fn=None, average_at=None, **kw):
        """Shared gradient + each instance's own noise; returns weights, summed momenta, cancel p/r/b per step.
        ``drift_run.coded``: per step [bits_p, bits_r, rho_p, rho_r] of rounded factors (patch dion/0006)."""
        grad_fn = grad_fn or shared_plus_own
        drift_run.coded = []
        xs = [torch.nn.Parameter(x.clone()) for x in xs0]
        opt = Dion(xs, lr=LR, mu=MU, weight_decay=WD, rank_fraction=frac, inter_instance_group=pair, **kw)
        request_diagnostics(True)
        ratios = []
        for t in range(n_steps):
            for x, g in zip(xs, grad_fn(t)):
                x.grad = g.clone()
            opt.step()
            st = pop_diagnostics()
            n_st = sum(v[0] for v in st.values())
            ratios.append([sum(v[i] for v in st.values()) / n_st for i in (6, 7, 8)])
            n_coded = sum(v[13] for v in st.values())
            drift_run.coded.append([sum(v[i] for v in st.values()) / n_coded for i in (9, 10, 11, 12)] if n_coded else None)
            if average_at is not None and t == average_at:
                opt.average_momentum_across_instances()
        request_diagnostics(False)
        sums = []
        for x in xs:
            m_sum = opt.state[x]["momentum_buffer"].clone()
            dist.all_reduce(m_sum, group=pair)
            sums.append(m_sum)
        return [x.detach() for x in xs], sums, ratios

    w_ref, m_ref, c_ref = drift_run(60, comm_dtype="fp32")
    w_con, m_con, c_con = drift_run(60, comm_dtype="fp32", consensus=1.0)
    check("consensus: weights bitwise identical across instances", bitwise_across(w_con, pair))
    err_w, err_m = max_rel(w_con, w_ref), max_rel(m_con, m_ref)
    check("consensus leaves the weights and the summed momentum unchanged (60 steps)", err_w < 1e-4 and err_m < 1e-4,
          f"(max rel. difference: weights {err_w:.1e}, summed momentum {err_m:.1e})")
    check("consensus keeps the factors of the instances together",
          c_con[59][0] < 1.03 and c_con[59][1] < 1.03 and c_con[59][0] < c_ref[59][0] and c_con[59][2] < c_ref[59][2],
          f"(cancel p/r/b at step 60: default {c_ref[59][0]:.3f}/{c_ref[59][1]:.3f}/{c_ref[59][2]:.3f}, "
          f"consensus {c_con[59][0]:.3f}/{c_con[59][1]:.3f}/{c_con[59][2]:.3f})")
    w_half, _, c_half = drift_run(60, comm_dtype="fp32", consensus=0.5)
    check("consensus 0.5: unchanged weights, ratios between off and full",
          max_rel(w_half, w_ref) < 1e-4 and c_con[59][0] <= c_half[59][0] < c_ref[59][0],
          f"(cancel_p {c_half[59][0]:.3f})")
    w_bf, m_bf, c_bf = drift_run(60, comm_dtype="bf16")
    w_bfc, m_bfc, c_bfc = drift_run(60, comm_dtype="bf16", consensus=1.0)
    err_w, err_m = max_rel(w_bfc, w_bf), max_rel(m_bfc, m_bf)
    check("consensus, bf16 comm: identical across instances, weights and summed momentum as without, to rounding",
          bitwise_across(w_bfc, pair) and err_w < 0.1 and err_m < 0.1 and c_bfc[59][0] < 1.03,
          f"(max rel. difference: weights {err_w:.1e}, summed momentum {err_m:.1e}; cancel_p {c_bf[59][0]:.3f} -> {c_bfc[59][0]:.3f}; "
          f"for scale, bf16 vs fp32 comm without consensus: weights {max_rel(w_bf, w_ref):.1e}, summed momentum {max_rel(m_bf, m_ref):.1e}; "
          f"with consensus: weights {max_rel(w_bfc, w_con):.1e})")
    w_q, _, c_q = drift_run(60, quant_delta_p=0.25, quant_delta_r=0.25, quant_dither=True, consensus=1.0)
    finite = all(torch.isfinite(x).all() for x in w_q)
    check("consensus with quantized factors: finite, identical across instances", bool(finite) and bitwise_across(w_q, pair),
          f"(cancel p/r/b at step 60: {c_q[59][0]:.3f}/{c_q[59][1]:.3f}/{c_q[59][2]:.3f})")

    # gradients of rank 8 < r in fixed subspaces: the buffers stay rank-deficient and Q's columns
    # nearly dependent (attention matrices early in training). The rounding noise of the factors
    # must not be amplified into the momenta (first training smoke of the rule, WORKLOG §14)
    bases = [(u[:, :8].contiguous(), v[:8, :].contiguous()) for u, v in zip(grads_for(0, 7), grads_for(1, 7))]

    def low_rank(t):
        return [u @ (c[:8, :8] + 0.5 * o[:8, :8]) @ v / 8 for (u, v), c, o in zip(bases, grads_for(t, 7), grads_for(t, instance))]

    quant = dict(quant_delta_p=0.25, quant_delta_r=0.25, quant_dither=True)
    w_lq, _, c_lq = drift_run(60, low_rank, **quant)
    w_lc, _, c_lc = drift_run(60, low_rank, consensus=1.0, **quant)
    finite = all(torch.isfinite(x).all() for x in w_lc)
    check("consensus, rank-deficient buffers + rounded factors: no noise amplification",
          bool(finite) and bitwise_across(w_lc, pair) and c_lc[59][2] <= 1.1 * c_lq[59][2] and c_lc[59][0] <= 1.1 * c_lq[59][0],
          f"(cancel p/r/b at step 60: without {c_lq[59][0]:.3f}/{c_lq[59][1]:.3f}/{c_lq[59][2]:.3f}, "
          f"with {c_lc[59][0]:.3f}/{c_lc[59][1]:.3f}/{c_lc[59][2]:.3f})")
    _, _, c_l6 = drift_run(60, low_rank, consensus=1.0, consensus_ridge=1e-6, **quant)
    if rank == 0:
        print(f"[INFO] the same with ridge 1e-6 (the first version of the rule): cancel p/r/b {c_l6[59][0]:.3f}/{c_l6[59][1]:.3f}/{c_l6[59][2]:.3f}", flush=True)

    # 10. predictive coding (patch dion/0006)
    w_p0, _, _ = drift_run(60, comm_dtype="fp32", predict=True)
    check("predict without rounding is bitwise the default", all(torch.equal(a, b) for a, b in zip(w_p0, w_ref)))
    fine = dict(quant_delta_p=1 / 4096, quant_delta_r=1 / 4096, quant_dither=True, comm_dtype="fp32")
    w_pf, _, _ = drift_run(60, predict=True, **fine)
    w_df, _, _ = drift_run(60, **fine)
    check("predict, fine steps: identical across instances, close to the unrounded run",
          bitwise_across(w_pf, pair) and max_rel(w_pf, w_ref) < 5e-2,
          f"(rel. difference to the unrounded run: with prediction {max_rel(w_pf, w_ref):.1e}, without {max_rel(w_df, w_ref):.1e})")
    coarse = dict(quant_delta_p=0.25, quant_delta_r=0.25, quant_dither=True, comm_dtype="fp32")
    w_dc, _, _ = drift_run(60, **coarse)
    direct = drift_run.coded[59]
    w_pc, _, _ = drift_run(60, predict=True, **coarse)
    coded = drift_run.coded[59]
    check("predict, delta 1/4: identical across instances; the prediction leaves less than the factor",
          bitwise_across(w_pc, pair) and coded[2] < 0.9 and coded[3] < 0.9 and abs(direct[2] - 1) < 1e-9,
          f"(share left at step 60: B Q {coded[2]:.3f}, B^T P {coded[3]:.3f})")
    check("predict, delta 1/4: fewer bits than rounding the factor itself",
          coded[0] < direct[0] - 0.05 and coded[1] < direct[1] - 0.05,
          f"(bits per value B Q / B^T P: with prediction {coded[0]:.2f} / {coded[1]:.2f}, without {direct[0]:.2f} / {direct[1]:.2f}; "
          f"rel. difference of the weights to the unrounded run {max_rel(w_pc, w_ref):.2e} / {max_rel(w_dc, w_ref):.2e})")
    w_pcc, _, c_pcc = drift_run(60, predict=True, consensus=1.0, **coarse)
    coded_c = drift_run.coded[59]
    check("predict + consensus, delta 1/4: identical across instances, factors together, prediction works",
          bitwise_across(w_pcc, pair) and all(torch.isfinite(x).all() for x in w_pcc) and c_pcc[59][0] < 1.05
          and coded_c[2] < 0.9 and coded_c[3] < 0.9,
          f"(cancel_p {c_pcc[59][0]:.3f}; share left {coded_c[2]:.3f} / {coded_c[3]:.3f}; bits {coded_c[0]:.2f} / {coded_c[1]:.2f})")
    w_pa, _, _ = drift_run(60, average_at=29, predict=True, consensus=1.0, **coarse)
    after = drift_run.coded[30]
    check("predict across an averaging of the momenta: identical across instances, the mean frame predicts",
          bitwise_across(w_pa, pair) and all(torch.isfinite(x).all() for x in w_pa) and after[2] < 0.9 and after[3] < 0.9,
          f"(share left in the step after the averaging: {after[2]:.3f} / {after[3]:.3f}; one step before: "
          f"{drift_run.coded[29][2]:.3f} / {drift_run.coded[29][3]:.3f})")
    w_pl, _, _ = drift_run(60, low_rank, predict=True, consensus=1.0, **coarse)
    check("predict + consensus on rank-deficient buffers: finite, identical across instances",
          bitwise_across(w_pl, pair) and all(torch.isfinite(x).all() for x in w_pl),
          f"(share left {drift_run.coded[59][2]:.3f} / {drift_run.coded[59][3]:.3f}; bits {drift_run.coded[59][0]:.2f} / {drift_run.coded[59][1]:.2f})")

    # TF32 (the training default in this container): deviation from the fp64 reference
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    ours_tf, _ = run_dion(xs0, local, steps, frac, group=pair)
    err = max_rel(ours_tf, ref2)
    check("TF32: 2 instances close to the fp64 reference", err < 1e-2, f"(max rel. error {err:.2e})")

    # 5. step time on a realistic per-rank set (8 nodes, GLOBAL_DP=2, stage 0: ~640 fc1 + 640 fc2
    #    expert matrices + dense matrices); one rank, no communication
    if rank == 0:
        shapes = [(1024, 2048)] * 640 + [(2048, 512)] * 640 + [(4096, 2048)] * 8 + [(2048, 4096)] * 8
        params = [torch.nn.Parameter(torch.randn(m, n, device="cuda") * 0.02) for m, n in shapes]
        for p in params:
            p.grad = torch.randn_like(p) * 1e-3
        numel = sum(p.numel() for p in params)
        results = []
        # where the time goes (one step, r = 1/4)
        opt = Dion(params, lr=1e-4, rank_fraction=0.25)
        opt.step()
        torch.cuda.synchronize()
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            opt.step()
            torch.cuda.synchronize()
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14), flush=True)
        del opt
        torch.cuda.empty_cache()
        # orthonormalization alone on one shape run: Householder QR vs Cholesky QR (2 passes)
        for k, m, r in ((640, 1024, 256), (640, 2048, 128)):
            pm = torch.randn(k, m, r, device="cuda")
            for name, fn in (("householder", lambda x: torch.linalg.qr(x)[0]), ("cholesky2", _chol_qr2)):
                fn(pm)
                torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(3):
                    q = fn(pm)
                torch.cuda.synchronize()
                ortho = float((q.mT @ q - torch.eye(r, device="cuda")).abs().max())
                results.append(f"QR {name} {k}x{m}x{r}: {(time.time() - t0) / 3 * 1e3:.0f} ms (|QtQ-I| {ortho:.1e})")
        for frac_b in (0.25, 1 / 16):
            opt = Dion(params, lr=1e-4, rank_fraction=frac_b)
            opt.step()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(3):
                opt.step()
            torch.cuda.synchronize()
            dt = (time.time() - t0) / 3
            comm = sum((p.shape[0] + p.shape[1]) * opt.rank_for(p) for p in params)
            results.append(f"Dion r={frac_b:.4g}: {dt * 1e3:.0f} ms/step, factors {comm / numel:.3f} of the matrix values")
            del opt
            torch.cuda.empty_cache()
        try:
            from emerging_optimizers import registry

            muon_cls = registry.get_optimizer_cls("muon")
            opt = muon_cls(params, lr=1e-4)
            opt.step()
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(3):
                opt.step()
            torch.cuda.synchronize()
            results.append(f"Muon (emerging_optimizers, NS5): {(time.time() - t0) / 3 * 1e3:.0f} ms/step")
        except Exception as e:  # noqa: BLE001
            results.append(f"Muon timing skipped: {e!r}")
        print(f"[INFO] {len(params)} matrices, {numel / 1e9:.2f}B values:\n  " + "\n  ".join(results), flush=True)
    dist.barrier()
    if rank == 0:
        print("ALL PASSED" if not FAILED else f"FAILED: {FAILED}", flush=True)
    dist.destroy_process_group()
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
