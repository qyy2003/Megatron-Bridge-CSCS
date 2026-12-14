"""Unit test of patches/megatron-lm/0002-ddp-instances-no-double-grad-sync.patch.

4 processes on one node: data parallel 4 split into 2 distributed-optimizer instances of 2 ranks
(intra-instance size 2, like the 35B-A3B expert buckets with GLOBAL_DP=2), PP=1. Replays the call
sequences of Megatron's 1F1B schedule with overlap_grad_reduce and align_grad_reduce:

  first stage:  last backward with grad sync on (hooks), then finish_grad_sync
  later stage:  last backward under no_sync, then start_grad_sync (the schedule's grad_sync_func),
                then finish_grad_sync (finalize_model_grads)

Checks on every step that each rank's shard of the gradient buffer is s * (mean of the 4 ranks'
local gradients), s = the bucket's gradient scaling factor (1, or 0.25 like the 35B experts), and
that the later stage stays in is_first_batch (the trigger). Then emulates Megatron a0f793d (clears
grad_reduce_dispatched before finish_grad_sync). With n ranks per instance, the double reduction
gives s^2 * (mean of all + (n-1) * mean of the partners' local gradients) / n per shard (partners =
the ranks of the other intra-instance ranks, over all instances), but only if the second call's
scaling (`grad_data *= s`, compute stream) does not overlap the first call's reduce-scatter /
all-reduce (communication stream). a0f793d does not order them, so that formula is checked
  - with s = 1 as it runs (no scaling kernel, nothing to race: the dense-parameter case),
  - with s = 0.25 and a synchronize between the two calls (scaling after the collectives),
  - with s = 0.25 and the communication stream held by a sleep (scaling before the collectives),
and the unordered s = 0.25 run (job 5593888's emulation, a race in this 5 KB buffer) is only
reported. With xdc-gradstat in the snapshot it also checks the recorded own norms (the instance's
mean with the fix, the mixed shard in the ordered emulations).

    SNAP=<snapshot with the patch> TEST=tests/test_ddp_instance_grad_sync.py NPROC=4 \
        sbatch tests/run_dion_tests.sbatch
"""

import dataclasses
import os
import sys

import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.transformer import TransformerConfig

STEPS = 3
failures = []


def check(name, ok, detail=""):
    if dist.get_rank() == 0 or not ok:
        print(f"{'PASS' if ok else 'FAIL'}  r{dist.get_rank()}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(24, 40, bias=False)
        self.b = torch.nn.Linear(40, 8, bias=True)

    def forward(self, x):
        return self.b(torch.tanh(self.a(x)))


def has_norm_hook():
    return "record_pre_inter_instance_sqnorms" in {
        f.name for f in dataclasses.fields(DistributedDataParallelConfig)
    }


def build(scale):
    torch.manual_seed(0)
    module = Toy().cuda()
    torch.manual_seed(0)
    ref = Toy().cuda()  # same weights; the plain local gradients come from here
    cfg = TransformerConfig(num_layers=1, hidden_size=8, num_attention_heads=1)
    kw = dict(
        use_distributed_optimizer=True,
        overlap_grad_reduce=True,
        num_distributed_optimizer_instances=2,
        average_in_collective=True,
    )
    if has_norm_hook():
        kw["record_pre_inter_instance_sqnorms"] = True
    ddp = DistributedDataParallel(cfg, DistributedDataParallelConfig(**kw), module)
    groups = ddp.bucket_groups + ddp.expert_parallel_bucket_groups
    for g in groups:
        for b in g.buckets:
            b.gradient_scaling_factor = scale
    return ddp, ref, groups


def gather(t):
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return out


def local_vectors(ddp, ref, groups, x):
    """This rank's unreduced gradient laid out like each bucket's grad_data (float64)."""
    ref.zero_grad()
    (ref(x) ** 2).mean().backward()
    ref_of = dict(zip([p for _, p in ddp.module.named_parameters()], [p for _, p in ref.named_parameters()]))
    out = []
    for g in groups:
        for b in g.buckets:
            v = torch.zeros(b.grad_data.numel(), dtype=torch.float64, device=b.grad_data.device)
            for p in b.params_list:
                start, end = b.param_to_index[p]
                v[start:end] = ref_of[p].grad.detach().double().flatten()
            out.append(v)
    return out


def info(name, detail):
    print(f"INFO  r{dist.get_rank()}  {name}  {detail}", flush=True)


def run(label, scale, later_stage, emulate_old, order=None):
    """order (emulation only): None = as a0f793d runs, "sync" = synchronize between the two
    start_grad_sync calls, "held" = hold the communication stream so the second call's scaling
    runs before the first call's collectives."""
    ddp, ref, groups = build(scale)
    rank = dist.get_rank()
    # The double-reduction formula is exact when nothing can race: ordered calls, or no scaling.
    exact_old = emulate_old and (order is not None or scale == 1.0)
    check(f"{label}: fix present", hasattr(groups[0], "grad_reduce_dispatched"))
    for step in range(STEPS):
        ddp.zero_grad_buffer()
        torch.manual_seed(1000 * step + rank)
        x = torch.randn(16, 24, device="cuda")
        local = local_vectors(ddp, ref, groups, x)
        if later_stage:
            with ddp.no_sync():
                (ddp(x) ** 2).mean().backward()
            if order == "held":
                torch.cuda.synchronize()
                for stream in {id(g.communication_stream): g.communication_stream for g in groups}.values():
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(200_000_000)  # ~0.1 s: the first collectives wait behind it
            ddp.start_grad_sync()  # grad_sync_func
            if order == "sync":
                torch.cuda.synchronize()
            if emulate_old:
                for g in groups:
                    g.grad_reduce_dispatched = False
            ddp.finish_grad_sync()  # finalize_model_grads
        else:
            (ddp(x) ** 2).mean().backward()
            ddp.finish_grad_sync()
        torch.cuda.synchronize()
        if later_stage and step > 0:
            check(f"{label} step {step}: later stage still in is_first_batch",
                  all(g.is_first_batch for g in groups))
        i = 0
        for g in groups:
            n = g.intra_distributed_optimizer_instance_size
            k = g.intra_distributed_optimizer_instance_rank
            intra = torch.tensor(dist.get_process_group_ranks(g.intra_distributed_optimizer_instance_group),
                                 device="cuda")
            inter = dist.get_process_group_ranks(g.inter_distributed_optimizer_instance_group)
            intra_of = [t.tolist() for t in gather(intra)]
            for idx, b in enumerate(g.buckets):
                every = gather(local[i])
                i += 1
                size = b.grad_data.numel() // n
                sl = slice(k * size, (k + 1) * size)
                got = b.grad_data[sl].double()
                mean_all = torch.stack(every).mean(0)
                correct = scale * mean_all[sl]
                own_mean = scale * torch.stack([every[j] for j in intra_of[rank]]).mean(0)[sl]
                if emulate_old:
                    # second call, ordered after the first: rescaled own shard s^2 * g, partners' stale s^2 * local
                    mixed = [(scale * correct + scale**2 * sum(every[j][sl] for j in intra_of[m] if j != m)) / n
                             for m in inter]
                    want = torch.stack(mixed).mean(0)
                    mine = mixed[inter.index(rank)]
                else:
                    want, mine = correct, own_mean
                err = ((got - want).norm() / want.norm()).item()
                tag = "double reduction (a0f793d emulated)" if emulate_old else "mean of the 4 ranks"
                name = f"{label} step {step} bucket {idx}: shard = {tag}"
                if emulate_old and not exact_old:
                    info(name, f"rel err {err:.1e} (unordered: not checked)")
                else:
                    check(name, err < 1e-5, f"rel err {err:.1e}")
                if emulate_old:
                    off = ((got - correct).norm() / correct.norm()).item()
                    ratio = (got.norm() / correct.norm()).item()
                    ratio_want = (want.norm() / correct.norm()).item()
                    check(f"{label} step {step} bucket {idx}: differs from the correct mean",
                          off > 1e-2,
                          f"rel diff {off:.2f}, |got|/|correct| {ratio:.3f} (formula {ratio_want:.3f})")
                segs = getattr(g, "pre_inter_instance_segments", [None])[idx] if has_norm_hook() else None
                if segs:
                    rec = g.pre_inter_instance_sqnorms[idx].double()
                    exp = torch.stack([(mine[s - k * size:e - k * size] ** 2).sum() for _, s, e, _ in segs])
                    nerr = ((rec - exp).abs().max() / exp.abs().max()).item()
                    what = "mixed shard" if emulate_old else "instance mean"
                    name = f"{label} step {step} bucket {idx}: recorded own norm = {what}"
                    if emulate_old and not exact_old:
                        info(name, f"max rel err {nerr:.1e} (unordered: not checked)")
                    else:
                        check(name, nerr < 1e-4, f"max rel err {nerr:.1e}")


def main():
    dist.init_process_group("nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    assert dist.get_world_size() == 4, "run with 4 processes"
    parallel_state.initialize_model_parallel(1, 1, num_distributed_optimizer_instances=2)
    run("first stage, s=1", 1.0, later_stage=False, emulate_old=False)
    run("later stage, s=1", 1.0, later_stage=True, emulate_old=False)
    run("later stage, s=0.25", 0.25, later_stage=True, emulate_old=False)
    run("later stage, s=1, a0f793d", 1.0, later_stage=True, emulate_old=True)
    run("later stage, s=0.25, a0f793d, sync between calls", 0.25, later_stage=True, emulate_old=True,
        order="sync")
    run("later stage, s=0.25, a0f793d, comm stream held", 0.25, later_stage=True, emulate_old=True,
        order="held")
    run("later stage, s=0.25, a0f793d, unordered", 0.25, later_stage=True, emulate_old=True)
    flags = torch.tensor([len(failures)], device="cuda")
    dist.all_reduce(flags)
    if dist.get_rank() == 0:
        print("ALL PASSED" if flags.item() == 0 else f"FAILED ({flags.item()} checks over the ranks)", flush=True)
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()
    sys.exit(0 if flags.item() == 0 else 1)


if __name__ == "__main__":
    main()
