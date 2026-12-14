"""Unit tests of the norm-only mode of the xdc-gradstat patch set (GRADSTAT=norms).

Checks segment_sqnorms against direct float64 torch norms, that local_param_segments covers every
element of every parameter exactly once over the ranks, the global layer / expert names, the
recorder's files (own and reduced norms, gids, expert flags, tokens per expert) and the routers'
kept token counts; then runs the full-mode tests of tests/test_xdc_gradstat.py, since
before_step now dispatches to both recorders.

    SNAP=<snapshot with muon-zero1,xdc-gradstat> TEST=tests/test_xdc_gradnorms.py NPROC=1 \
        sbatch tests/run_dion_tests.sbatch
"""

import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from megatron.core.distributed.param_and_grad_buffer import local_param_segments, segment_sqnorms
from megatron.core.optimizer import xdc_gradstat as X
from megatron.core.transformer.moe.router import TopKRouter

DEV = "cuda" if torch.cuda.is_available() else "cpu"
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def rel(x, y):
    x, y = float(x), float(y)
    return abs(x - y) / max(abs(y), 1e-300)


def test_segment_sqnorms():
    torch.manual_seed(0)
    data = (3 * torch.randn(200_000, device=DEV)).to(torch.bfloat16)
    segs = [(None, 0, 1000, 0), (None, 1000, 1001, 0), (None, 2500, 199_999, 0)]
    got = segment_sqnorms(data, segs)
    check("sqnorms: float64 result", got.dtype == torch.float64 and got.shape == (3,))
    for k, (_, s, e, _) in enumerate(segs):
        ref = data[s:e].double().pow(2).sum()
        check(f"sqnorms: segment {s}:{e} = torch norm", rel(got[k], ref) < 1e-5, f"rel {rel(got[k], ref):.1e}")
    check("sqnorms: no segments", segment_sqnorms(data, []).numel() == 0)


def fake_bucket(sizes, pad, size):
    params = [torch.nn.Parameter(torch.zeros(n, device=DEV)) for n in sizes]
    index, pos = {}, 0
    for p in params:
        index[p] = (pos, pos + p.numel())
        pos += p.numel() + pad
    total = -(-pos // size) * size
    grad = torch.randn(total, device=DEV).to(torch.bfloat16)
    return SimpleNamespace(params_list=params, param_to_index=index, grad_data=grad)


def test_segments_cover_once():
    torch.manual_seed(1)
    size = 4
    b = fake_bucket([7, 100, 33, 260, 1, 64], pad=3, size=size)
    shard = b.grad_data.numel() // size
    covered = torch.zeros(b.grad_data.numel(), dtype=torch.int64)
    per_param = {p: 0.0 for p in b.params_list}
    inside, offsets = True, True
    for r in range(size):
        segs = local_param_segments(b, r, size)
        sq = segment_sqnorms(b.grad_data, segs)
        for (p, s, e, off), v in zip(segs, sq.tolist()):
            inside &= r * shard <= s < e <= (r + 1) * shard
            offsets &= off == s - b.param_to_index[p][0]
            covered[s:e] += 1
            per_param[p] += v
    check("segments: inside the rank's shard", inside)
    check("segments: offset in the parameter", offsets)
    mask = torch.zeros_like(covered, dtype=torch.bool)
    for s, e in b.param_to_index.values():
        mask[s:e] = True
    check("segments: every element once", bool((covered[mask] == 1).all()) and bool((covered[~mask] == 0).all()))
    worst = max(rel(per_param[p], b.grad_data[s:e].double().pow(2).sum()) for p, (s, e) in b.param_to_index.items())
    check("segments: norms add up over ranks", worst < 1e-5, f"worst rel {worst:.1e}")


class _Mod(torch.nn.Module):
    def __init__(self, **shapes):
        super().__init__()
        for name, shape in shapes.items():
            self.register_parameter(name, torch.nn.Parameter(torch.randn(*shape, device=DEV)))


class _MoE(torch.nn.Module):
    def __init__(self, local, grouped):
        super().__init__()
        self.local_expert_indices = local
        self.router = _Mod(weight=(8, 4))
        self.router.global_tokens_per_expert = torch.zeros(8, device=DEV)
        self.experts = torch.nn.Module()
        if grouped:  # TEGroupedMLP: weight<j>
            self.experts.linear_fc1 = _Mod(**{f"weight{j}": (6, 4) for j in range(len(local))})
        else:  # SequentialMLP: local_experts.<j>
            self.experts.local_experts = torch.nn.ModuleList([_Mod(weight=(6, 4)) for _ in local])
        self.shared_experts = torch.nn.Module()
        self.shared_experts.linear_fc1 = _Mod(weight=(6, 4))


class _Layer(torch.nn.Module):
    def __init__(self, number, local, grouped):
        super().__init__()
        self.layer_number = number
        self.self_attention = torch.nn.Module()
        self.self_attention.linear_qkv = _Mod(weight=(12, 4))
        self.mlp = _MoE(local, grouped)


def toy_chunk():
    chunk = torch.nn.Module()
    chunk.decoder = torch.nn.Module()
    # pipeline stage 1 of a 2-stage model: global layer numbers 23, 24; expert rank 1 of 2
    chunk.decoder.layers = torch.nn.ModuleList([_Layer(23, [4, 5, 6, 7], True), _Layer(24, [4, 5, 6, 7], False)])
    chunk.final_layernorm = _Mod(weight=(4,))
    return chunk


def test_global_names():
    chunk = toy_chunk()
    names = X.global_param_names(chunk)
    by_local = {n: names[p] for n, p in chunk.named_parameters()}
    expect = {
        "decoder.layers.0.self_attention.linear_qkv.weight": "decoder.layers.22.self_attention.linear_qkv.weight",
        "decoder.layers.0.mlp.experts.linear_fc1.weight2": "decoder.layers.22.mlp.experts.linear_fc1.weight.e6",
        "decoder.layers.1.mlp.experts.local_experts.3.weight": "decoder.layers.23.mlp.experts.weight.e7",
        "decoder.layers.1.mlp.shared_experts.linear_fc1.weight": "decoder.layers.23.mlp.shared_experts.linear_fc1.weight",
        "decoder.layers.1.mlp.router.weight": "decoder.layers.23.mlp.router.weight",
        "final_layernorm.weight": "final_layernorm.weight",
    }
    for local, gid in expect.items():
        check(f"names: {local}", by_local.get(local) == gid, f"got {by_local.get(local)}")
    check("names: unique", len(set(names.values())) == len(names))


def test_norm_recorder():
    torch.manual_seed(2)
    chunk = toy_chunk()
    named = dict(chunk.named_parameters())

    def bucket_of(params):
        index, pos = {}, 0
        for p in params:
            index[p] = (pos, pos + p.numel())
            pos += p.numel() + 1
        grad = torch.randn(-(-pos // 2) * 2, device=DEV).to(torch.bfloat16)
        return SimpleNamespace(params_list=params, param_to_index=index, grad_data=grad)

    dense = [p for n, p in named.items() if ".experts." not in n]
    experts = [p for n, p in named.items() if ".experts." in n]
    groups, truth = [], []
    for params in (dense, experts):
        b = bucket_of(params)
        segs = local_param_segments(b, 1, 2)  # this rank = rank 1 of 2 inside the instance
        own = b.grad_data.clone()
        b.grad_data.copy_(((own.float() + torch.randn_like(own.float())) / 2).to(torch.bfloat16))  # "all-reduce"
        groups.append(SimpleNamespace(buckets=[b], pre_inter_instance_segments=[segs],
                                      pre_inter_instance_sqnorms=[segment_sqnorms(own, segs)]))
        for _, s, e, _ in segs:
            truth.append((own[s:e].double().pow(2).sum(), b.grad_data[s:e].double().pow(2).sum()))
    chunk.bucket_groups, chunk.expert_parallel_bucket_groups = [groups[0]], [groups[1]]
    chunk.ddp_config = SimpleNamespace(num_distributed_optimizer_instances=2)
    routers = [m for m in chunk.modules() if hasattr(m, "global_tokens_per_expert")]
    for k, m in enumerate(routers):
        m.last_global_tokens_per_expert = torch.arange(8, device=DEV, dtype=torch.float32) + 100 * k
    opt = SimpleNamespace(model_chunks=[chunk], distributed_optimizer_instance_id=1)
    with tempfile.TemporaryDirectory() as tmp:
        for step in (5, 6):
            X.request(step, norms_dir=tmp)
            X.before_step(opt)
            X.request(None)
        X.flush()
        files = sorted(os.listdir(tmp))
        check("recorder: one file", files == ["norms_r000_s0000005.npz"], str(files))
        d = np.load(os.path.join(tmp, files[0]))
        data = d["data"]
        check("recorder: shape [T, P, 2]", data.shape == (2, len(truth), 2), str(data.shape))
        worst = max(max(rel(data[0, i, 0], a), rel(data[0, i, 1], g)) for i, (a, g) in enumerate(truth))
        check("recorder: own and reduced norms = torch norms", worst < 1e-5, f"worst rel {worst:.1e}")
        check("recorder: steps", list(d["steps"]) == [5, 6])
        check("recorder: instance", int(d["instance"]) == 1 and int(d["num_instances"]) == 2)
        n_exp = sum(1 for g in d["gids"] if ".experts." in g)
        check("recorder: expert flags", int(d["expert"].sum()) == n_exp > 0)
        check("recorder: global ids", "decoder.layers.23.mlp.experts.weight.e7" in set(d["gids"]))
        segs_ok = all(0 <= s < e <= n for s, e, n in d["segs"])
        check("recorder: segments within parameters", segs_ok)
        tok = d["tokens"]
        check("recorder: tokens [T, R, E]", tok.shape == (2, 2, 8) and tok[1, 1, 3] == 103, str(tok.shape))
        check("recorder: router ids", list(d["router_gids"]) == ["decoder.layers.22.mlp.router.weight",
                                                                "decoder.layers.23.mlp.router.weight"])


def test_router_keeps_counts():
    ns = SimpleNamespace(global_tokens_per_expert=torch.tensor([3.0, 0.0, 5.0]), ga_steps=torch.tensor(2.0))
    TopKRouter.reset_global_aux_loss_tracker(ns)
    kept = ns.last_global_tokens_per_expert
    check("router: counts kept", kept.tolist() == [3.0, 0.0, 5.0] and ns.global_tokens_per_expert.sum() == 0)
    ns.global_tokens_per_expert += 1
    TopKRouter.reset_global_aux_loss_tracker(ns)
    check("router: same buffer next step", ns.last_global_tokens_per_expert is kept and kept.tolist() == [1.0] * 3)


if __name__ == "__main__":
    print(f"device {DEV}")
    for test in (test_segment_sqnorms, test_segments_cover_once, test_global_names, test_norm_recorder,
                 test_router_keeps_counts):
        test()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import test_xdc_gradstat as full

    for name in dir(full):
        if name.startswith("test_"):
            getattr(full, name)()
    if full.failures:
        failures.extend(f"full mode: {f}" for f in full.failures)
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)
