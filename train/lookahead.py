"""One-step lookahead inside a training run (analysis/2026-12-11-adam-vs-muon-early, README section 9).

At each step S of ``--lookahead`` (pretrain.py) the training run is paused twice:

* start of step S+1: theta_S = the optimizer's fp32 main parameters, gathered whole on every rank
  (the bf16 model weights cannot carry a step of lr ~ 1e-5: it is far below their resolution, so
  every candidate is applied as bf16(theta_S + step), like the optimizer does); the microbatches of
  step S+1 (batch A, the one training uses next) are recorded as training consumes them.
* end of step S+1 (training has made its real step; checkpoint S was saved before): the measurement,
  then the weights are put back to theta_{S+1} and training goes on unchanged.

Measurement (everything on the Muon-matrix set: 2-D weights that are not embedding / output, the
set where Adam and Muon differ; other weights stay at theta_S):

* G_A = training's own reduced gradient of step S+1 (whole batch A, LM + MTP loss, before clipping),
  all-gathered from the ZeRO-1 grad-buffer shards (check: its norm = Bridge's grad norm);
  G_LM(A'), G_LM(B') = LM-loss gradients at theta_S on the evaluation subsets: A' = the first
  ``eval_seqs`` sequences of batch A, B' = the first ``eval_seqs`` of batch S+2 (held out: neither
  theta_S nor the update has seen it; pulled from the training iterator and served back to step S+2).
* candidate unit updates u (the step is theta_S - alpha * lr * u, lr = the LR of step S+1):
  real     the optimizer's real step of S+1 (u = -(theta_{S+1} - theta_S) / lr; Adam's m/sqrt(v) or
           Muon's NS(Nesterov momentum) * sqrt(max), with weight decay, as training made it);
  sign     sign(G_A)                         (Adam's first step, RMS 1);
  ns_g     NS5-quintic(G_A) * sqrt(max(m,n)) (Muon without momentum; QKV split as Muon);
  pow_g    U diag(sigma^0.5) V^T of G_A, scaled per part to ns_g's Frobenius norm;
  ns_m     (Adam run) NS of Adam's Nesterov-like momentum (1-b1) c G_A + b1 m', * sqrt(max);
  sign_m   (Muon run) sign of Muon's Nesterov momentum (1-mu) c G_A + mu M'  (c = clip factor).
* for each candidate and alpha (scope "all"), and per matrix kind (fc2 / attn / gdn, the update on
  that kind only): LM loss on A' and B' and the first-order predictions -alpha lr <G_LM(A'), u>,
  -alpha lr <G_LM(B'), u> (exact for these subsets), so second order = actual - first order.
  "real_all" = theta_{S+1} itself (all parameters, alpha 1).
* checks: base loss on all of batch A vs training's logged loss of step S+1; bf16(theta_{S+1}) =
  model weights; gathered grad norm = Bridge's; the real update vs the update recomputed from the
  gathered optimizer state (Muon: NS(Nesterov) * sqrt(max); Adam: bias-corrected m/(sqrt(v)+eps)).

Output (rank 0): <dir>/lookahead.csv (one row per candidate, scope, alpha) and <dir>/checks.csv.
Needs TP = PP = CP = 1 and one optimizer instance (GLOBAL_DP=1). Torch is imported lazily.
"""
from __future__ import annotations

import collections
import csv
import logging
import math
import os
import time
import traceback

logger = logging.getLogger("mbcscs.lookahead")

# emerging_optimizers "quintic" (Megatron's default muon_coefficient_type), as grad_spectrum.py
NS_QUINTIC = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
              (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
KIND_GROUPS = {"fc2": ("fc2",), "attn": ("attn_qkv", "attn_proj"), "gdn": ("gdn_in", "gdn_out")}
FIELDS = ["run", "ckpt_step", "cand", "scope", "alpha", "lr", "rms_u", "cos_gA", "loss_A", "loss_B",
          "dA", "dB", "fo_A", "fo_B", "so_A", "so_B", "fo_A_total", "eval_seqs"]


def kind_of(name: str) -> str:
    if ".mtp." in name:
        return "mtp"
    for key, k in (("in_proj", "gdn_in"), ("out_proj", "gdn_out"), ("linear_proj", "attn_proj"),
                   ("linear_fc1", "fc1"), ("linear_fc2", "fc2"), ("linear_qkv", "attn_qkv")):
        if key in name:
            return k
    return "other"


def parse_floats(s: str) -> tuple:
    return tuple(float(x) for x in s.split(",") if x.strip())


def ns5(x):
    """Newton-Schulz quintic of a 2-D fp32 matrix (works on the wide orientation)."""
    t = x.size(0) > x.size(1)
    y = x.T if t else x
    y = y / (y.norm() + 1e-7)
    for a, b, c in NS_QUINTIC:
        A = y @ y.T
        y = a * y + (b * A + c * (A @ A)) @ y
    return y.T if t else y


def power_half(x, rel_eps: float = 1e-4):
    """U diag(sigma^0.5) V^T of a 2-D matrix (fp64 eigendecomposition of the smaller Gram)."""
    import torch

    t = x.size(0) > x.size(1)
    y = (x.T if t else x).double()
    lam, U = torch.linalg.eigh(y @ y.T)
    s = lam.clamp(min=0).sqrt()
    w = torch.where(s > rel_eps * s.max(), s.clamp(min=1e-300).pow(-0.5), torch.zeros_like(s))
    z = (U @ (w[:, None] * (U.T @ y))).float()
    return z.T if t else z


def split_parts(x, split):
    """Muon's QKV split: rows grouped per query group, each group [q, gate, k, v] (sizes ``split``)."""
    import torch

    if not split:
        return [x]
    dim, cols = sum(split), x.size(1)
    v = x.reshape(x.size(0) // dim, dim, cols)
    return [p.reshape(-1, cols) for p in torch.split(v, list(split), dim=1)]


def join_parts(parts, split, shape):
    import torch

    if not split:
        return parts[0].reshape(shape)
    cols, g = shape[1], shape[0] // sum(split)
    return torch.cat([p.reshape(g, s, cols) for p, s in zip(parts, split)], dim=1).reshape(shape)


def orth(x, split):
    """Muon's direction of x: NS5 per (QKV) part times sqrt(max(rows, cols)) of the part."""
    return join_parts([ns5(p) * math.sqrt(max(p.shape)) for p in split_parts(x, split)], split, x.shape)


def pow_like_ns(x, split):
    """power:0.5 per part, scaled to the Frobenius norm of the part's orth() update."""
    out = []
    for p in split_parts(x, split):
        q = power_half(p)
        ref = (ns5(p) * math.sqrt(max(p.shape))).norm()
        out.append(q * (ref / (q.norm() + 1e-30)))
    return join_parts(out, split, x.shape)


def selftest(device) -> str:
    """Synthetic checks of ns5 / power_half / the QKV split (rank-local, no collectives)."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(0)
    m, n = 96, 320
    U, _ = torch.linalg.qr(torch.randn(m, m, generator=g, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, m, generator=g, dtype=torch.float64))
    s = torch.logspace(0, -1.5, m, dtype=torch.float64)
    x = (U * s) @ V.T
    xs = x.float().to(device)
    sv_ns = torch.linalg.svdvals(ns5(xs).double())
    sv_pw = torch.linalg.svdvals(power_half(xs).double()).sort(descending=True).values
    pw_err = float(((sv_pw.cpu() - s.sqrt()).abs() / s.sqrt()).max())
    if pw_err > 1e-3:
        raise RuntimeError(f"selftest: power_half singular values off by {pw_err:.2e}")
    split = (8, 8, 4, 4)
    y = torch.randn(2 * sum(split), 16, generator=g).to(device)
    if not torch.equal(join_parts(split_parts(y, split), split, y.shape), y):
        raise RuntimeError("selftest: QKV split round trip failed")
    if not torch.equal(split_parts(y, split)[1], y.view(2, sum(split), 16)[:, 8:16].reshape(-1, 16)):
        raise RuntimeError("selftest: QKV split picks the wrong rows")
    return (f"selftest PASS: power_half rel. error {pw_err:.1e}; ns5 singular values {float(sv_ns.min()):.3f}-"
            f"{float(sv_ns.max()):.3f} for sigma/sigma_max 1-0.03")


class _Tap:
    """Training's data iterator: serves pulled-ahead microbatches first, records when asked."""

    def __init__(self, it, owner: "Lookahead") -> None:
        self.it, self.owner = it, owner

    def __iter__(self):
        return self

    def __next__(self):
        o = self.owner
        if o.pending:
            return o.pending.popleft()
        b = next(self.it)
        if o.recording is not None:
            o.recording.append(b)
        return b


class Lookahead:
    def __init__(self, steps, out_dir: str, raw_forward_step, eval_seqs: int = 128,
                 alphas=(0.5, 1.0, 2.0, 4.0), kind_alphas=(1.0, 4.0), label: str = "") -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe

        self.steps = sorted(set(int(s) for s in steps))
        self.out_dir = out_dir
        self.raw_forward_step = raw_forward_step
        self.eval_seqs = int(eval_seqs)
        self.alphas, self.kind_alphas = tuple(alphas), tuple(kind_alphas)
        self.label = label or os.path.basename(os.path.dirname(os.path.dirname(out_dir.rstrip("/"))))
        self.rank = get_rank_safe()
        self.pending = collections.deque()
        self.recording = None
        self.raw = None          # training's data iterator (seen by the tap)
        self.ready = False
        self.active = None       # step S being measured
        if self.rank == 0:
            os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------ wiring
    def wrap(self, forward_step):
        owner = self

        def tapped_forward_step(state, data_iterator, model, return_schedule_plan: bool = False):
            if data_iterator is not None:
                owner.raw = data_iterator
                data_iterator = _Tap(data_iterator, owner)
            return forward_step(state, data_iterator, model, return_schedule_plan)

        return tapped_forward_step

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(f"[lookahead] {msg}", flush=True)

    def _setup(self, context) -> None:
        import torch
        import torch.distributed as dist
        from megatron.core import parallel_state as ps
        from megatron.core.pipeline_parallel import get_forward_backward_func
        from megatron.core.utils import get_model_config
        from megatron.bridge.training.utils.train_utils import prepare_forward_step_func

        self.state, self.model, self.opt = context.state, context.model, context.optimizer
        cfg = self.state.cfg
        if len(self.model) != 1 or ps.get_pipeline_model_parallel_world_size() != 1 \
                or ps.get_tensor_model_parallel_world_size() != 1 or ps.get_context_parallel_world_size() != 1:
            raise RuntimeError("lookahead needs TP = PP = CP = 1 and one model chunk")
        if getattr(cfg.ddp, "num_distributed_optimizer_instances", 1) != 1:
            raise RuntimeError("lookahead needs one optimizer instance (GLOBAL_DP=1)")
        self.group = ps.get_data_parallel_group(with_context_parallel=True)
        self.dp = dist.get_world_size(group=self.group)
        if self.dp != dist.get_world_size():
            raise RuntimeError("lookahead needs data parallelism only")
        self.fbf = get_forward_backward_func(pp_size=1, vp_size=None)
        self.fs = prepare_forward_step_func(self.raw_forward_step, self.state)
        self.mcfg = get_model_config(self.model[0])
        self.seq = getattr(self.mcfg, "seq_length", cfg.model.seq_length)
        self.mbs = cfg.train.micro_batch_size
        self.n_eval = max(1, self.eval_seqs // (self.mbs * self.dp))
        self.is_adam = "muon" not in str(cfg.optimizer.optimizer).lower()
        self.params = [(n, p) for n, p in self.model[0].named_parameters() if p.requires_grad]
        self.matrix = [(n, p) for n, p in self.params
                       if p.dim() == 2 and not getattr(p, "is_embedding_or_output_parameter", False)]
        self.kind = {p: kind_of(n) for n, p in self.matrix}
        q = self.mcfg.num_attention_heads // self.mcfg.num_query_groups * self.mcfg.kv_channels
        kv = self.mcfg.kv_channels
        qkv = (q, q, kv, kv) if getattr(self.mcfg, "attention_output_gate", False) else (q, kv, kv)
        self.split = {p: (qkv if self.kind[p] in ("attn_qkv",) or (self.kind[p] == "mtp" and "linear_qkv" in n)
                          else None) for n, p in self.matrix}
        self.main = self._main_map()
        owned = torch.tensor([sum(e - s for p in self.main for _, s, e, _ in self.main[p])],
                             dtype=torch.float64, device="cuda")
        dist.all_reduce(owned)
        total = sum(p.numel() for _, p in self.params)
        self.counts = collections.Counter(self.kind.values())
        self._log(f"setup: {len(self.params)} params ({total / 1e6:.1f} M), {len(self.matrix)} matrices "
                  f"({sum(p.numel() for _, p in self.matrix) / 1e6:.1f} M; kinds {dict(self.counts)}), "
                  f"optimizer main elements {owned.item() / 1e6:.1f} M (must equal the param total), "
                  f"QKV split {qkv}, {'adam' if self.is_adam else 'muon'}, eval {self.n_eval} microbatches/rank "
                  f"= {self.n_eval * self.mbs * self.dp} sequences per batch, alphas {self.alphas}, "
                  f"kind alphas {self.kind_alphas}")
        if int(owned.item()) != total:
            raise RuntimeError(f"optimizer main parameters cover {int(owned.item())} of {total} elements")
        self._log(selftest(torch.device("cuda")))
        self.ready = True

    @staticmethod
    def _leaves(opt):
        subs = getattr(opt, "chained_optimizers", None)
        if subs is None:
            yield opt
        else:
            for s in subs:
                yield from Lookahead._leaves(s)

    def _main_map(self):
        """model param -> [(main tensor, start, end, inner torch optimizer)] for the parts this rank owns."""
        out = collections.defaultdict(list)
        for mo in self._leaves(self.opt):
            inner = mo.optimizer
            owned = {id(p) for g in inner.param_groups for p in g["params"]}
            if hasattr(mo, "shard_fp32_from_float16_groups"):        # DistributedOptimizer
                pairs = []
                for mg, sg in zip(mo.model_float16_groups, mo.shard_fp32_from_float16_groups):
                    pairs += list(zip(mg, sg))
                for mg, sg in zip(mo.model_fp32_groups, mo.shard_fp32_groups):
                    pairs += list(zip(mg, sg))
                for mp, sp in pairs:
                    r = mo._get_model_param_range_map(mp)["param"]
                    if sp.numel() and id(sp) in owned:
                        out[mp].append((sp, r.start, r.end, inner))
            elif hasattr(mo, "fp32_from_float16_groups"):            # Float16OptimizerWithFloat16Params
                for mg, sg in zip(mo.float16_groups, mo.fp32_from_float16_groups):
                    for mp, sp in zip(mg, sg):
                        if id(sp) in owned:
                            out[mp].append((sp, 0, mp.numel(), inner))
                for g in mo.fp32_from_fp32_groups:
                    for p in g:
                        if id(p) in owned:
                            out[p].append((p, 0, p.numel(), inner))
            else:                                                    # FP32Optimizer
                for g in inner.param_groups:
                    for p in g["params"]:
                        out[p].append((p, 0, p.numel(), inner))
        return out

    def _full(self, p, key=None):
        """Whole fp32 tensor of p's main parameter (key None) or optimizer state ``key``, on every rank."""
        import torch
        import torch.distributed as dist

        t = torch.zeros(p.numel(), dtype=torch.float32, device="cuda")
        for sp, s, e, inner in self.main.get(p, ()):
            v = sp if key is None else inner.state.get(sp, {}).get(key)
            if v is not None:
                t[s:e] = v.detach().reshape(-1).float()
        dist.all_reduce(t, group=self.group)
        return t.view(p.shape)

    def _allgather_grads(self) -> None:
        import torch.distributed as dist

        for m in self.model:
            for bg in list(m.bucket_groups) + list(getattr(m, "expert_parallel_bucket_groups", [])):
                if not bg.ddp_config.use_distributed_optimizer:
                    continue  # all-reduced: already whole
                size = bg.intra_distributed_optimizer_instance_size
                if size == 1:
                    continue
                rank = bg.intra_distributed_optimizer_instance_rank
                for b in bg.buckets:
                    n = b.grad_data.numel() // size
                    local = b.grad_data[rank * n:(rank + 1) * n].clone()
                    dist.all_gather_into_tensor(b.grad_data, local, group=bg.intra_distributed_optimizer_instance_group)

    # ------------------------------------------------------------------ model passes
    def _set(self, plist, fn) -> None:
        import torch

        with torch.no_grad():
            for p in plist:
                p.data.copy_(fn(p).to(p.dtype))

    def _loss(self, batches) -> float:
        import torch
        import torch.distributed as dist

        for m in self.model:
            m.eval()
        try:
            with torch.no_grad():
                out = self.fbf(forward_step_func=self.fs, data_iterator=iter(batches), model=self.model,
                               num_microbatches=len(batches), seq_length=self.seq, micro_batch_size=self.mbs,
                               decoder_seq_length=self.seq, forward_only=True)
        finally:
            for m in self.model:
                m.train()
        tot = torch.zeros(2, dtype=torch.float64, device="cuda")
        for x in out:
            tot += x["lm loss"].view(-1)[:2].double()
        dist.all_reduce(tot, group=self.group)
        return float(tot[0] / tot[1])

    def _grad_lm(self, batches):
        """LM-loss gradient (MTP weight 0) at the current weights, whole on every rank, bf16."""
        old = self.mcfg.mtp_loss_scaling_factor
        for m in self.model:
            m.zero_grad_buffer()
            m.eval()
        self.mcfg.mtp_loss_scaling_factor = 0.0
        try:
            self.fbf(forward_step_func=self.fs, data_iterator=iter(batches), model=self.model,
                     num_microbatches=len(batches), seq_length=self.seq, micro_batch_size=self.mbs,
                     decoder_seq_length=self.seq, forward_only=False)
        finally:
            self.mcfg.mtp_loss_scaling_factor = old
            for m in self.model:
                m.train()
        self._allgather_grads()
        return {p: p.main_grad.detach().clone() for _, p in self.params}

    # ------------------------------------------------------------------ callbacks
    def on_train_step_start(self, context) -> None:
        S = context.state.train_state.step
        if S not in self.steps:
            return
        t0 = time.time()
        try:
            if not self.ready:
                self._setup(context)
            import torch

            self.theta0 = {p: self._full(p) for _, p in self.params}
            lrs = sorted({float(g["lr"]) for g in self.opt.param_groups})
            self.lr = lrs[-1]
            self.lrs = lrs
            wds = [float(g.get("weight_decay", 0.0)) for g in self.opt.param_groups]
            self.wd = max(wds) if wds else 0.0
            self.recording = []
            self.active = S
            self._log(f"S={S}: theta_S gathered ({time.time() - t0:.1f} s), lr of step {S + 1} = {self.lr:.4e} "
                      f"(groups {lrs}), matrix weight decay {self.wd}, "
                      f"memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
        except Exception:
            logger.error("lookahead S=%d: start failed on rank %d:\n%s", S, self.rank, traceback.format_exc())
            self.active, self.recording = None, None
            self.theta0 = None

    def on_train_step_end(self, context) -> None:
        S = context.state.train_state.step
        if self.active is None or S != self.active:
            return
        import torch

        A, self.recording = self.recording, None
        snapshot = None
        t0 = time.time()
        try:
            if getattr(self.model[0].ddp_config, "overlap_param_gather", False):
                for m in self.model:
                    m.start_param_sync(force_sync=True)
            snapshot = {p: p.data.clone() for _, p in self.params}          # theta_{S+1}, bf16
            snapshot_ok = True
            self._measure(context, S, A, snapshot)
        except Exception:
            snapshot_ok = snapshot is not None
            logger.error("lookahead S=%d: measurement failed on rank %d:\n%s", S, self.rank, traceback.format_exc())
        finally:
            if snapshot is not None:
                self._set([p for _, p in self.params], lambda p: snapshot[p])
            for m in self.model:
                m.train()
                m.zero_grad_buffer()
            self.theta0 = None
            self.active = None
            for k in ("G_A", "G_LA", "G_LB", "delta", "cands"):
                self.__dict__.pop(k, None)
            torch.cuda.empty_cache()
        self._log(f"S={S}: done in {time.time() - t0:.0f} s; weights back to theta_{S + 1} "
                  f"({'restored' if snapshot_ok else 'untouched'}), {len(self.pending)} microbatches pulled ahead")

    # ------------------------------------------------------------------ measurement
    def _measure(self, context, S, A, snapshot) -> None:
        import torch

        tm = time.time()
        allp = [p for _, p in self.params]
        mats = [p for _, p in self.matrix]
        lr, n = self.lr, self.n_eval
        checks = []

        # B' = the next training batch's first n microbatches (served back to step S+2)
        Bp = [next(self.raw) for _ in range(n)]
        self.pending.extend(Bp)
        Ap = A[:n]
        if len(A) < n:
            raise RuntimeError(f"only {len(A)} microbatches recorded")

        # training's reduced gradient of step S+1 (whole batch A) and the grad-norm check
        self._allgather_grads()
        self.G_A = {p: p.main_grad.detach().clone() for p in allp}
        gn = math.sqrt(sum(float(g.float().pow(2).sum()) for g in self.G_A.values()))
        gn_train = float(context.grad_norm) if context.grad_norm is not None else float("nan")
        clip = float(getattr(self.state.cfg.optimizer, "clip_grad", 0.0) or 0.0)
        c = min(1.0, clip / (gn_train + 1e-6)) if clip > 0 else 1.0
        checks += [("grad_norm_train", gn_train), ("grad_norm_gathered", gn), ("clip_factor", c)]

        # theta_{S+1}: exact fp32 delta; bf16 consistency with the synced model weights
        mism = 0
        self.delta = {}
        for p in allp:
            t1 = self._full(p)
            mism += int((t1.to(p.dtype) != snapshot[p]).sum())
            self.delta[p] = t1 - self.theta0[p]
            del t1
        checks.append(("bf16_theta1_mismatch_elements", mism))

        # weights to theta_S; base losses; LM gradients on A', B'
        self._set(allp, lambda p: self.theta0[p])
        base_full = self._loss(A)
        base_A, base_B = self._loss(Ap), self._loss(Bp)
        lt = context.loss_dict.get("lm loss") if context.loss_dict else None
        lt = float(lt) if lt is not None else float("nan")
        checks += [("train_lm_loss_step_S+1", lt), ("base_loss_full_A", base_full), ("base_loss_A'", base_A),
                   ("base_loss_B'", base_B), ("smoke_abs_diff", abs(base_full - lt))]
        self._log(f"S={S}: smoke: loss of theta_{S} on batch {S + 1}: {base_full:.5f} vs training log {lt:.5f} "
                  f"({'PASS' if abs(base_full - lt) < 0.01 else 'CHECK'}); grad norm {gn:.4f} vs {gn_train:.4f}; "
                  f"bf16 mismatches {mism}")
        self.G_LA = self._grad_lm(Ap)
        self.G_LB = self._grad_lm(Bp)
        self._set(allp, lambda p: self.theta0[p])   # the backward passes do not change weights; to be safe

        # candidates (bf16 unit updates on the matrices) + recomputation of the real update
        tc = time.time()
        cands = {"sign": {}, "ns_g": {}, "pow_g": {}}
        cross = "ns_m" if self.is_adam else "sign_m"
        cands[cross] = {}
        o = self.state.cfg.optimizer
        b1, b2, eps = float(o.adam_beta1), float(o.adam_beta2), float(o.adam_eps)
        mu = float(getattr(o, "muon_momentum", 0.95))
        t = S + 1
        rec = collections.defaultdict(lambda: [0.0, 0.0, 0.0])   # kind -> [dot, |rec|^2, |real|^2]
        found = 0
        for p in mats:
            g = self.G_A[p].float()
            sp = self.split[p]
            cands["sign"][p] = torch.sign(g).to(torch.bfloat16)
            cands["ns_g"][p] = orth(g, sp).to(torch.bfloat16)
            cands["pow_g"][p] = pow_like_ns(g, sp).to(torch.bfloat16)
            u_real = -self.delta[p] / lr - self.wd * self.theta0[p]
            if self.is_adam:
                m1, v1 = self._full(p, "exp_avg"), self._full(p, "exp_avg_sq")
                found += int(bool(m1.abs().max() > 0))
                u_rec = (m1 / (1 - b1 ** t)) / ((v1 / (1 - b2 ** t)).sqrt() + eps)
                cands[cross][p] = orth((1 - b1) * c * g + b1 * m1, sp).to(torch.bfloat16)
                del v1
            else:
                m1 = self._full(p, "momentum_buffer")
                if not bool(m1.abs().max() > 0):   # same decision on every rank (gathered tensor)
                    m1 = self._full(p, "exp_avg")
                found += int(bool(m1.abs().max() > 0))
                N = (1 - mu) * c * g + mu * m1
                u_rec = orth(N, sp)
                cands[cross][p] = torch.sign(N).to(torch.bfloat16)
                del N
            for key in (self.kind[p], "all"):
                r = rec[key]
                r[0] += float((u_rec * u_real).sum())
                r[1] += float(u_rec.pow(2).sum())
                r[2] += float(u_real.pow(2).sum())
            del m1, u_rec, u_real, g
        self.cands = cands
        checks.append(("state_found_matrices", found))
        checks.append(("matrices", len(mats)))
        for key, (d, a2, r2) in sorted(rec.items()):
            checks.append((f"real_vs_recomputed_cos_{key}", d / math.sqrt(a2 * r2 + 1e-300)))
            checks.append((f"real_vs_recomputed_norm_ratio_{key}", math.sqrt(r2 / (a2 + 1e-300))))
        self._log(f"S={S}: candidates in {time.time() - tc:.0f} s; real vs recomputed "
                  f"({'Adam m/sqrt(v)' if self.is_adam else 'Muon NS(Nesterov)*sqrt(max)'}): "
                  f"cos {dict((k, round(v, 4)) for k, v in checks if k.startswith('real_vs_recomputed_cos'))}, "
                  f"|real|/|recomputed| {dict((k, round(v, 4)) for k, v in checks if 'norm_ratio' in k)}")

        # inner products per candidate and parameter
        def unit(cand, p):
            return -self.delta[p] / lr if cand == "real" else self.cands[cand][p].float()

        names = ["real"] + list(cands)
        dots = {}
        for cand in names:
            for p in mats:
                u = unit(cand, p)
                dots[cand, p] = (float((self.G_LA[p].float() * u).sum()), float((self.G_LB[p].float() * u).sum()),
                                 float((self.G_A[p].float() * u).sum()), float(u.pow(2).sum()),
                                 float(self.G_A[p].float().pow(2).sum()), u.numel())
                del u
        real_all = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
        for p in allp:
            u = -self.delta[p] / lr
            for i, x in enumerate((float((self.G_LA[p].float() * u).sum()), float((self.G_LB[p].float() * u).sum()),
                                   float((self.G_A[p].float() * u).sum()), float(u.pow(2).sum()),
                                   float(self.G_A[p].float().pow(2).sum()), u.numel())):
                real_all[i] += x
            del u

        rows = []

        def row(cand, scope, alpha, agg, lA, lB):
            dla, dlb, dg, uu, gg, cnt = agg
            fo_a, fo_b, fo_t = -alpha * lr * dla, -alpha * lr * dlb, -alpha * lr * dg
            rows.append({"run": self.label, "ckpt_step": S, "cand": cand, "scope": scope, "alpha": alpha,
                         "lr": lr, "rms_u": math.sqrt(uu / max(cnt, 1)), "cos_gA": dg / math.sqrt(uu * gg + 1e-300),
                         "loss_A": lA, "loss_B": lB, "dA": lA - base_A, "dB": lB - base_B, "fo_A": fo_a,
                         "fo_B": fo_b, "so_A": lA - base_A - fo_a, "so_B": lB - base_B - fo_b, "fo_A_total": fo_t,
                         "eval_seqs": n * self.mbs * self.dp})

        rows.append({"run": self.label, "ckpt_step": S, "cand": "base", "scope": "none", "alpha": 0.0, "lr": lr,
                     "loss_A": base_A, "loss_B": base_B, "dA": 0.0, "dB": 0.0, "eval_seqs": n * self.mbs * self.dp})
        # theta_{S+1} itself (every parameter)
        self._set(allp, lambda p: snapshot[p])
        row("real_all", "all_params", 1.0, real_all, self._loss(Ap), self._loss(Bp))
        self._set(allp, lambda p: self.theta0[p])

        scopes = [("all", mats, self.alphas)] + [
            (k, [p for p in mats if self.kind[p] in kinds], self.kind_alphas) for k, kinds in KIND_GROUPS.items()]
        for scope, plist, alphas in scopes:
            if not plist:
                continue
            for cand in names:
                if scope != "all" and cand == cross:
                    continue
                agg = [0.0, 0.0, 0.0, 0.0, 0.0, 0]
                for p in plist:
                    for i, x in enumerate(dots[cand, p]):
                        agg[i] += x
                for alpha in alphas:
                    self._set(plist, lambda p: self.theta0[p] - (alpha * lr) * unit(cand, p))
                    row(cand, scope, alpha, agg, self._loss(Ap), self._loss(Bp))
                self._set(plist, lambda p: self.theta0[p])

        checks += [("eval_microbatches_per_rank", n), ("seconds", time.time() - tm),
                   ("max_memory_GiB", torch.cuda.max_memory_allocated() / 2**30)]
        if self.rank == 0:
            path = os.path.join(self.out_dir, "lookahead.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                for r in rows:
                    w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
            path = os.path.join(self.out_dir, "checks.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["run", "ckpt_step", "item", "value"])
                for k, v in checks:
                    w.writerow([self.label, S, k, f"{v:.6g}" if isinstance(v, float) else v])
            best = {r["cand"]: r for r in rows if r["scope"] == "all" and r["alpha"] == 1.0}
            self._log(f"S={S}: base A' {base_A:.4f} B' {base_B:.4f}; alpha 1, all matrices, dB (fo, so): " + "; ".join(
                f"{k} {r['dB']:+.4f} ({r['fo_B']:+.4f}, {r['so_B']:+.4f})" for k, r in best.items()))
