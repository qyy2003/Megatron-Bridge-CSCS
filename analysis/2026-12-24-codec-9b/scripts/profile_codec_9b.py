"""Brief C: offline memory profile of the codec on the 9B rank with 973 M Muon values (rank 0 of 5594477's layout:
1 x 12352x4096, 8 x 24576x4096, 7 x 4096x4096), no model, 1 GPU, one process (an "instance" of its own: the
inter-instance all-reduces run over a group of one, which changes no buffer size). Lean B:1.4 + EF, a warm-up step and
3 coded steps, bins (per-bin statistics) on the first coded step, gains on the warm-up and the first coded step (as in
training: gain_every 10), diagnostics on the first coded step (diag_every 5); the third coded step is like step 504.

Pass A: peak allocated above the resting level (allocated at the start of the step's exchange, after the gradients are
written) per phase: exchange (on_grad_sync), before_step, Muon step, after_step. Pass B: the same steps with the leaf
sub-phases wrapped (peak counter reset at each call): residual copy in / out, encode, bit count, per-bin statistics,
decode (merge of the parts), basis, caps, gains. Prints one table per coded step (GiB): calls, peak above the call's
entry level, peak above resting, entry level above resting.

    TESTS=analysis/2026-12-24-codec-9b/scripts/profile_codec_9b.py:1 SNAP=<snapshot> sbatch ... run_unit.sbatch
"""
import gc
import os
import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
torch.cuda.set_device(0)
DEV = torch.device("cuda", 0)
torch.backends.cuda.matmul.allow_tf32 = True

from megatron.core.optimizer import xdc_codec as X  # noqa: E402
from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon  # noqa: E402

SHAPES = [("decoder.layers.0.self_attention.in_proj.weight", (12352, 4096))]
SHAPES += [(f"decoder.layers.{i}.mlp.linear_fc1.weight", (24576, 4096)) for i in range(8)]
SHAPES += [(f"decoder.layers.{i}.self_attention.out_proj.weight", (4096, 4096)) for i in range(7)]
G = float(2**30)
STATE = {"step": 0, "rest": 0}
REC = {}


def build():
    total = sum(r * c for _, (r, c) in SHAPES)
    grad_data = torch.zeros(total, dtype=torch.bfloat16, device=DEV)
    models, mains, names, off = [], [], [], 0
    for name, (r, c) in SHAPES:
        mp = torch.nn.Parameter(torch.zeros(r, c, dtype=torch.bfloat16, device=DEV))
        mp.main_grad = grad_data[off : off + r * c].view(r, c)
        off += r * c
        models.append(mp)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
        names.append("module." + name)
    muon = TensorParallelMuon(mains, lr=1e-3, momentum=0.95, nesterov=True, weight_decay=0.0)
    child = SimpleNamespace(optimizer=muon, float16_groups=[models], fp32_from_float16_groups=[mains])
    chunk = SimpleNamespace(named_parameters=lambda: list(zip(names, models)),
                            ddp_config=SimpleNamespace(num_distributed_optimizer_instances=2))
    opt = SimpleNamespace(chained_optimizers=[child], model_chunks=[chunk], distributed_optimizer_instance_id=0)
    bucket = SimpleNamespace(grad_data=grad_data, params_list=models)
    group = SimpleNamespace(buckets=[bucket], cached_grad_buffer_shard_list=[None],
                            intra_distributed_optimizer_instance_size=1, intra_distributed_optimizer_instance_rank=0,
                            inter_distributed_optimizer_instance_group=dist.group.WORLD,
                            intra_distributed_optimizer_instance_group=dist.new_group([0]))
    return models, mains, muon, opt, group, grad_data


def fill(models, t):
    g = torch.Generator(device=DEV).manual_seed(1000 + t)
    for mp in models:
        r, c = mp.shape
        sig = (torch.randn(r, 8, generator=g, device=DEV) @ torch.randn(8, c, generator=g, device=DEV)) / 8
        mp.main_grad.copy_((sig + 0.3 * torch.randn(r, c, generator=g, device=DEV)).to(torch.bfloat16))


def wrap(owner, name, label, static=False):
    fn = getattr(owner, name)

    def w(*a, **k):
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        pk = torch.cuda.max_memory_allocated()
        d = REC.setdefault((STATE["step"], label), [0, 0, 0, 0])
        d[0] += 1
        d[1] = max(d[1], pk - base)
        d[2] = max(d[2], pk - STATE["rest"])
        d[3] = max(d[3], base - STATE["rest"])
        return out

    setattr(owner, name, staticmethod(w) if static else w)
    return fn


def run(tag, wraps):
    REC.clear()
    saved = [(o, n, wrap(o, n, lab, st), st) for o, n, lab, st in wraps]
    X.configure("B", 1.4, None, diag_every=5, gain_every=10, ef=True, bins_every=3, lean=True)
    models, mains, muon, opt, group, grad_data = build()
    for t in range(4):
        X.set_step(100 + t)
        STATE["step"] = 100 + t
        fill(models, t)
        torch.cuda.synchronize()
        STATE["rest"] = torch.cuda.memory_allocated()
        X.on_grad_sync(group, dist.ReduceOp.SUM)
        dist.all_reduce(grad_data)
        for mp, main in zip(models, mains):
            main.grad = mp.main_grad.float()
        X.before_step(opt)
        muon.step()
        X.after_step(opt)
        torch.cuda.synchronize()
        print(f"[{tag}] step {100 + t}: resting {STATE['rest'] / G:.2f} GiB, after the step {torch.cuda.memory_allocated() / G:.2f} GiB",
              flush=True)
    for o, n, fn, st in saved:
        setattr(o, n, staticmethod(fn) if st else fn)
    for t in range(1, 4):
        print(f"[{tag}] coded step {100 + t} (n_coded {t - 1}{', bins, gains, diagnostics' if t == 1 else ''}): "
              "label | calls | peak above entry | peak above resting | entry above resting (GiB)", flush=True)
        for (s, lab), d in REC.items():
            if s == 100 + t:
                print(f"[{tag}]   {lab:28s} | {d[0]:3d} | {d[1] / G:6.2f} | {d[2] / G:6.2f} | {d[3] / G:6.2f}", flush=True)
    X.finish()
    X._codec = None
    del models, mains, muon, opt, group, grad_data
    gc.collect()
    torch.cuda.empty_cache()


C, P = X._Codec, X._Part
run("A", [(C, "on_grad_sync", "exchange (on_grad_sync)", False), (C, "before_step", "before_step", False),
          (TensorParallelMuon, "step", "Muon step", False), (C, "after_step", "after_step", False)])
run("B", [(C, "_resid_in", "residual copy in", False), (P, "encode", "encode (fwd, quantize, inv)", False),
          (X, "merge_parts", "decode (merge parts)", False), (C, "_resid_out", "residual copy out", False),
          (C, "_bin_stats", "per-bin statistics", False), (P, "bits", "bit count", False),
          (P, "bits_lowmem", "bit count (lean, chunked)", False), (C, "_ghat_gpu", "previous gradient copy in", False),
          (X.Basis, "build", "basis (Basis.build)", True), (X, "noise_caps", "caps (noise_caps)", False),
          (X, "measure_gains", "gains (measure_gains)", False)])
print("ALL PASSED", flush=True)
dist.destroy_process_group()
sys.exit(0)
