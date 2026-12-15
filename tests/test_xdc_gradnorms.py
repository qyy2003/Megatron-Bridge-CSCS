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


def test_dot64_chunks():
    torch.manual_seed(4)
    x = torch.randn(1001, device=DEV).to(torch.bfloat16)
    y = torch.randn(1001)  # host side, as the lag history
    ref = (x.double().cpu() * y.double()).sum()
    for chunk in (7, 1000, 1 << 24):
        got = X._dot64(x, y, chunk=chunk)
        check(f"dot64: chunk {chunk}", got.dtype == torch.float64 and rel(got, ref) < 1e-6, f"rel {rel(got, ref):.1e}")


def test_norm_lags():
    """Cross-step fields of the norm-only mode: |M|^2, <G, M>, <G_t, G_{t-k}> per whole Muon matrix."""
    torch.manual_seed(3)
    X._norm_recorder = None
    chunk = torch.nn.Module()
    shapes = {"w1": (30, 20), "w2": (10, 7), "v": (50,), "w4": (5, 6), "w3": (40, 30)}
    for n, s in shapes.items():
        setattr(chunk, n, torch.nn.Parameter(torch.zeros(*s, device=DEV)))
    P = {n: getattr(chunk, n) for n in shapes}
    index, pos = {}, 0
    for n in shapes:  # w1 0-600, w2 600-670, v 670-720, w4 720-750, w3 750-1950: shard 0 of 2 = [0, 975)
        index[P[n]] = (pos, pos + P[n].numel())
        pos += P[n].numel()
    b = SimpleNamespace(params_list=list(P.values()), param_to_index=index,
                        grad_data=torch.zeros(pos, device=DEV, dtype=torch.bfloat16))
    segs = local_param_segments(b, 0, 2)
    group = SimpleNamespace(buckets=[b], pre_inter_instance_segments=[segs],
                            pre_inter_instance_sqnorms=[segment_sqnorms(b.grad_data, segs)])
    chunk.bucket_groups, chunk.expert_parallel_bucket_groups = [group], []
    chunk.ddp_config = SimpleNamespace(num_distributed_optimizer_instances=2)
    main = {n: P[n].detach().clone().float() for n in ("w1", "w2", "v", "w3")}
    mom = {n: torch.zeros(shapes[n], device=DEV) for n in ("w1", "w3")}  # w2: no momentum_buffer
    state = {main[n]: {"momentum_buffer": mom[n]} for n in mom}
    muon = SimpleNamespace(float16_groups=[[P["w1"], P["w2"], P["v"], P["w3"]]],
                           fp32_from_float16_groups=[[main["w1"], main["w2"], main["v"], main["w3"]]],
                           optimizer=SimpleNamespace(state=state))
    other = SimpleNamespace(optimizer=None)  # e.g. the DistributedOptimizer of the non-Muon params
    opt = SimpleNamespace(model_chunks=[chunk], distributed_optimizer_instance_id=0, chained_optimizers=[muon, other])
    lags = (1, 2, 4, 8)
    steps = [10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22]  # 19 skipped
    G, M, status = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for step in steps:
            b.grad_data.copy_((2 * torch.randn(pos, device=DEV)).to(torch.bfloat16))
            group.pre_inter_instance_sqnorms[0] = segment_sqnorms(b.grad_data, segs)
            for n in mom:
                mom[n].copy_(torch.randn(shapes[n], device=DEV))
            G[step] = b.grad_data.double().cpu()
            M[step] = {n: mom[n].double().cpu().reshape(-1) for n in mom}
            X.request(step, norms_dir=tmp, norm_lags=lags)
            X.before_step(opt)
            X.request(None)
            status[step] = X.norm_lag_status()
        X.flush()
        files = sorted(os.listdir(tmp))
        check("lags: two files (flush after 10 rows)", files == ["norms_r000_s0000010.npz", "norms_r000_s0000021.npz"],
              str(files))
        ds = [np.load(os.path.join(tmp, f)) for f in files]
    d = ds[0]
    fields = [str(f) for f in d["fields"]]
    check("lags: fields", fields == ["aa", "gg", "mm", "gm", "gg_l1", "gg_l2", "gg_l4", "gg_l8"], str(fields))
    check("lags: lags saved", list(d["lags"]) == list(lags))
    data = np.concatenate([x["data"] for x in ds], 0)
    got_steps = [int(s) for x in ds for s in x["steps"]]
    check("lags: steps", got_steps == steps, str(got_steps))
    names = [str(n) for n in d["names"]]
    check("lags: segments", names == ["w1", "w2", "v", "w4", "w3"], str(names))
    check("lags: data shape", data.shape == (len(steps), 5, 8), str(data.shape))
    worst, nan_ok = 0.0, True
    for t, step in enumerate(steps):
        for j, (_, s, e, _) in enumerate(segs):
            n = names[j]
            g = G[step][s:e]
            row = data[t, j]
            worst = max(worst, rel(row[1], (g * g).sum()))
            tracked = n in ("w1", "w2")
            want = {}
            if tracked and n in M[step]:
                want[2] = (M[step][n] ** 2).sum()
                want[3] = (g * M[step][n]).sum()
            if tracked:
                for i, k in enumerate(lags):
                    if step - k in G:
                        want[4 + i] = (g * G[step - k][s:e]).sum()
            for c in range(2, 8):
                if c in want:
                    worst = max(worst, rel(row[c], want[c]))
                elif np.isfinite(row[c]):
                    nan_ok = False
    check("lags: |M|^2, <G, M>, <G_t, G_t-k> = float64 sums", worst < 1e-5, f"worst rel {worst:.1e}")
    check("lags: nan exactly where not available (no momentum, step 19, untracked, partial w3)", nan_ok)
    st = status[22]
    check("lags: status", st == {"step": 22, "tracked": 2, "gm": 1, "l1": 2, "l2": 2, "l4": 2, "l8": 2}, str(st))
    check("lags: status after the gap", status[20]["l1"] == 0 and status[20]["l2"] == 2 and status[21]["l2"] == 0,
          f"{status[20]} {status[21]}")
    check("lags: status before lag 8", status[17]["l8"] == 0 and status[18]["l8"] == 2, f"{status[17]} {status[18]}")
    rec = X._norm_recorder
    check("lags: host history", rec.hist is not None and all(h.device.type == "cpu" for h in rec.hist)
          and len(rec.hist) == 8 and rec.hist[0].numel() == 670 and rec.hist[0].dtype == torch.bfloat16)
    X._norm_recorder = None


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
                 test_dot64_chunks, test_norm_lags,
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
