"""Per-bin signal, noise, deterministic response and basis persistence of Muon's directions.

analysis/2026-12-14-perbin-snr (why the 0.8B clean-hop front recedes at constant LR while the
whole-model noise scale stays flat). Opt-in: train/pretrain.py --perbin <first>:<count>
(launch.sh PERBIN); nothing changes in training.

Needs Muon with ZeRO-1 and several optimizer instances (launch.sh OPTIMIZER=muon-zero1 GLOBAL_DP=2)
and the gradient copies of the patch set xdc-gradstat (ddp.record_pre_inter_instance_grads, launch.sh
GRADSTAT=1); TP = PP = CP = 1. Each instance computes the gradient of its half of the batch; the
copies hold it ("own", before the all-reduce across instances), the gradient buffer the reduced mean.

At the end of every iteration t in [first, first + count) (the optimizer has stepped theta_{t-1} ->
theta_t with batch B_t), for every Muon matrix (each attention QKV block Q / gate / K / V as Muon
orthogonalizes it separately), in the singular basis U S V^T of the Nesterov momentum
N_t = mu M_t + (1 - mu) g_t (g_t = the clipped gradient the optimizer used; the basis and the rank
bins of the monitor MUON_SPECTRAL=adapt: rank 1, to 1, 2, 5, 10, 25, 50, 100%), per direction i:

* s_i = u_i^T G v_i, G = reduced gradient of step t (pre-clip): signal + full-batch noise;
* n_i = u_i^T (G_own - G) v_i: with N instances E[n_i^2] = (N - 1) sigma_i^2, sigma_i^2 = the
  full-batch noise variance of s_i (N = 2: n_i = (G_a - G_b) / 2); written as n_i^2 / (N - 1);
* re-evaluation: forward + backward of the same microbatches B_t at theta_t (training's loss, the same
  code path and gradient sync as training), G' = its reduced gradient; post_i = u_i^T G' v_i,
  d_i = post_i - s_i (deterministic response to the actual step on the same batch),
  dn_i = u_i^T ((G'_own - G') - (G_own - G)) v_i (the batch noise of d_i, scaled like n_i);
  post_i < 0 = the step went beyond the optimum along i on this batch (two-sided "uphill");
* basis persistence: overlap of each bin's U (and V) at t - L with the same bin at t (L = 1, 5),
  sum_{i in bin at t-L} sum_{j in bin at t} (u_i . u_j)^2, and "cumulative" with all j up to the
  bin's upper edge at t (a direction that moved up in rank still counts);
* next batch: the basis of step t - 1 against this step's gradient (batch B_t at theta_{t-1}):
  prev_up = number of u^T G v < 0 (the two-sided version of the monitor's uphill), prev_ss, prev_nn,
  prev_dx = sum (s_next - s_prev)^2 (= d^2 + 2 sigma^2 in expectation: an other-batch d estimate).

Per rank, sums per (step, matrix part, bin) go to <dir>/perbin_r<rank>.csv (COLS), and rank 0 writes
whole-model checks per step to <dir>/steps.csv (STEP_COLS). Smoke check on the first measured step:
the weights are set back to theta_{t-1} (bf16 copy from the step's start), the same batch is
re-evaluated and must reproduce training's loss and reduced / own gradients; any failed check or
error stops the run on all ranks (so a dependent job never starts on a broken measurement).

The two instances share the work: matrix number j of a rank is measured on instance j % N.
Torch is imported lazily (the pure functions below are tested by tests/test_perbin.py).

Discovery (job 5630448's bug): the training loop's optimizer is Mcore's ChainedOptimizer(
[LayerWiseDistributedOptimizer] + the DistributedOptimizers of the other parameters); the matrices,
the instance id and the Muon state are read from the inner layer-wise optimizer (find_layer_wise), as
xdc-gradstat's hook sees it. Setup stops the run unless it finds > 0 Muon matrices, each measured once,
and (with MUON_SPECTRAL=adapt) exactly the spectral monitor's parts. At exit every process checks that
all steps of the window it trained through were measured; if not, it exits with code 3 (also after a
clean exit by the wall-time signal), so a dependent job never starts on an incomplete measurement.
"""
from __future__ import annotations

import collections
import csv
import logging
import math
import os
import re
import time
import traceback

logger = logging.getLogger("mbcscs.perbin")

FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)  # = SpectralStepAdapter.FRACS (muon-spectral patch)
NB = len(FRACS) + 1
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
LAGS = (1, 5)
QKV_PARTS = {3: ("q", "k", "v"), 4: ("q", "gate", "k", "v")}
COLS = ["step", "name", "kind", "part", "rows", "cols", "inst", "bin", "k",
        "sv", "ss", "nn", "sm", "pp", "dd", "dm", "ds", "dnn", "up_same",
        "prev_up", "prev_ss", "prev_nn", "prev_dx"] + \
       [f"ov{L}{x}" for L in LAGS for x in ("u", "v", "uc", "vc")]
STEP_COLS = ["step", "loss_train", "loss_reeval", "loss_smoke", "grad_norm", "clip", "gg", "nn", "pp", "gp", "dd",
             "diag_ss", "smoke_cos", "smoke_ratio", "smoke_own_cos", "parts", "secs"]
SMOKE_TOL = {"loss": 5e-3, "cos": 0.99, "ratio": 0.02}


# ------------------------------------------------------------------------------ pure functions
def bin_edges(r: int) -> list:
    """[(lo, hi)] of the rank bins of r directions in descending order (SpectralStepAdapter.bin_index)."""
    out, lo = [], 0
    for hi in [1] + [max(1, math.ceil(f * r)) for f in FRACS]:
        hi = max(hi, lo)
        out.append((lo, hi))
        lo = hi
    return out


def bin_index(r: int, device=None):
    import torch

    idx = torch.empty(r, dtype=torch.long, device=device)
    for b, (lo, hi) in enumerate(bin_edges(r)):
        idx[lo:hi] = b
    return idx


def kind_of(name: str, part: int = -1, nparts: int = 1) -> str:
    """Matrix kind from the parameter name; attention QKV blocks get q / gate / k / v; MTP gets 'mtp_'."""
    base = "other"
    for key, k in (("linear_qkv", "attn_qkv"), ("linear_proj", "attn_proj"), ("in_proj", "gdn_in"),
                   ("out_proj", "gdn_out"), ("linear_fc1", "fc1"), ("linear_fc2", "fc2"), ("eh_proj", "eh_proj")):
        if key in name:
            base = k
            break
    if base == "attn_qkv" and nparts in QKV_PARTS and 0 <= part < nparts:
        base = "attn_" + QKV_PARTS[nparts][part]
    if re.search(r"(^|\.)mtp\.", name):
        base = "mtp_" + base
    return base


def split_parts(x, split):
    """Muon's QKV split (emerging_optimizers.TensorParallelMuon.orthogonalize): rows grouped per query
    group, each group [q, (gate,) k, v] with sizes ``split``; [x] without a split."""
    import torch

    if not split:
        return [x]
    dim, cols = sum(split), x.size(1)
    v = x.reshape(x.size(0) // dim, dim, cols)
    return [p.reshape(-1, cols) for p in torch.split(v, list(split), dim=1)]


def basis(x):
    """U (m x r), singular values (r), V (n x r) of a 2-D matrix, r = min(m, n), descending: eigenvectors of
    the smaller Gram matrix in fp64 (as the monitor), the other side x^T u / |x^T u| (or x v / |x v|), so
    u_i^T x v_i = s_i >= 0. Returned in fp32."""
    import torch

    g = x.double()
    wide = g.size(0) <= g.size(1)
    gram = g @ g.t() if wide else g.t() @ g
    _, vecs = torch.linalg.eigh(gram)
    del gram
    vecs = vecs.flip(1)
    w = g.t() @ vecs if wide else g @ vecs
    s = w.norm(dim=0)
    w = w / s.clamp(min=torch.finfo(torch.float64).tiny)
    u, v = (vecs, w) if wide else (w, vecs)
    return u.float(), s.float(), v.float()


def diag_proj(U, X, V):
    """u_i^T X v_i for every column i of U (m x r) and V (n x r), fp32."""
    X = X.to(U.dtype)
    if X.size(0) <= X.size(1):
        return ((U.t() @ X) * V.t()).sum(1)
    return ((X @ V) * U).sum(0)


def bin_sums(x, idx, nb: int = NB):
    import torch

    return torch.zeros(nb, dtype=torch.float64, device=idx.device).index_add_(0, idx, x.double())


def overlap_sums(old, new, idx, edges):
    """Per bin b (of the old basis' directions i): same = sum_i sum_{j in bin b of new} (old_i . new_j)^2,
    cum = sum_i sum_{j < hi_b} (old_i . new_j)^2. Divide by the bin size for the mean overlap."""
    import torch

    P = (old.float().t() @ new.float()).pow_(2)
    C = P.cumsum(1)
    del P
    lo = torch.tensor([a for a, _ in edges], device=idx.device)[idx]
    hi = torch.tensor([b for _, b in edges], device=idx.device)[idx]
    cum = C.gather(1, (hi - 1)[:, None]).squeeze(1)
    below = C.gather(1, (lo - 1).clamp(min=0)[:, None]).squeeze(1)
    same = cum - torch.where(lo > 0, below, torch.zeros_like(below))
    return bin_sums(same, idx), bin_sums(cum, idx)


def part_stats(N, G, G_own, ninst: int):
    """Basis of N and the per-bin sums of step t: k, sv, ss, nn, sm. Returns (sums, U, V, idx, edges, s, n)."""
    import torch

    U, sv, V = basis(N)
    r = sv.numel()
    idx, edges = bin_index(r, N.device), bin_edges(r)
    s = diag_proj(U, G, V)
    n = diag_proj(U, G_own.float() - G.float(), V)
    sums = {"k": bin_sums(torch.ones_like(s), idx), "sv": bin_sums(sv, idx), "ss": bin_sums(s * s, idx),
            "nn": bin_sums(n * n, idx) / (ninst - 1), "sm": bin_sums(s, idx)}
    return sums, U, V, idx, edges, s, n


def post_stats(U, V, idx, s, n, G_new, G_own_new, ninst: int):
    """Per-bin sums of the same-batch re-evaluation: pp, dd, dm, ds, dnn, up_same."""
    post = diag_proj(U, G_new, V)
    d = post - s
    dn = diag_proj(U, G_own_new.float() - G_new.float(), V) - n
    return {"pp": bin_sums(post * post, idx), "dd": bin_sums(d * d, idx), "dm": bin_sums(d, idx),
            "ds": bin_sums(d * s, idx), "dnn": bin_sums(dn * dn, idx) / (ninst - 1),
            "up_same": bin_sums((post < 0).double(), idx)}


def prev_stats(U1, V1, s1, idx, G, G_own, ninst: int):
    """The previous step's basis against this step's gradient: prev_up, prev_ss, prev_nn, prev_dx."""
    U1, V1 = U1.float(), V1.float()
    sn = diag_proj(U1, G, V1)
    nn = diag_proj(U1, G_own.float() - G.float(), V1)
    return {"prev_up": bin_sums((sn < 0).double(), idx), "prev_ss": bin_sums(sn * sn, idx),
            "prev_nn": bin_sums(nn * nn, idx) / (ninst - 1), "prev_dx": bin_sums((sn - s1) ** 2, idx)}


def lag_stats(L, old, U, V, idx, edges):
    """Overlap sums of lag L: ov<L>u, ov<L>v (same bin), ov<L>uc, ov<L>vc (cumulative)."""
    Uo, Vo = old
    su, cu = overlap_sums(Uo, U, idx, edges)
    sv_, cv = overlap_sums(Vo, V, idx, edges)
    return {f"ov{L}u": su, f"ov{L}v": sv_, f"ov{L}uc": cu, f"ov{L}vc": cv}


def find_layer_wise(opt, cls=None):
    """The LayerWiseDistributedOptimizer (layer-wise Muon) inside the training loop's optimizer.

    With muon-zero1 Mcore returns ChainedOptimizer([LayerWiseDistributedOptimizer] + the
    DistributedOptimizers of the non-Muon parameters) (megatron/core/optimizer/__init__.py,
    get_megatron_emerging_optimizer). xdc_gradstat's hook (LayerWiseDistributedOptimizer.
    step_with_ready_grads -> before_step(self)) gets the inner one; its _Recorder needs that object
    (instance id, children with float16_groups). Given the outer chain it finds no matrices and
    instance 0 on every rank (job 5630448). Exactly one must be in the chain."""
    if cls is None:
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer as cls
    found, seen, todo = [], set(), [opt]
    while todo:
        o = todo.pop(0)
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, cls):
            found.append(o)
            continue  # its children are the per-group Muon / Adam wrappers
        todo.extend(getattr(o, "chained_optimizers", None) or [])
    if len(found) != 1:
        raise RuntimeError(f"perbin: expected one {cls.__name__} in the optimizer chain "
                           f"({type(opt).__name__}), found {len(found)} (needs OPTIMIZER=muon-zero1)")
    return found[0]


def selftest(device) -> str:
    """Quick synthetic check of the math on the training device (the full tests: tests/test_perbin.py)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(0)
    m, n, r = 96, 160, 96
    U, _ = torch.linalg.qr(torch.randn(m, r, generator=gen, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(n, r, generator=gen, dtype=torch.float64))
    sig = torch.linspace(10, 0.5, r, dtype=torch.float64)
    N = (U * sig) @ V.t()
    t, ea, eb, dl = (torch.randn(r, generator=gen, dtype=torch.float64) for _ in range(4))
    Ga = (U * (t + ea)) @ V.t()
    Gb = (U * (t + eb)) @ V.t()
    G = (Ga + Gb) / 2
    dev = torch.device(device)
    sums, Ue, Ve, idx, edges, s, nvec = part_stats(N.to(dev).float(), G.to(dev).float(), Ga.to(dev).float(), 2)
    err_s = float((s.double().cpu() - (t + (ea + eb) / 2)).abs().max())
    err_n = float((nvec.double().cpu() - (ea - eb) / 2).abs().max())
    D = (U * dl) @ V.t()
    ps = post_stats(Ue, Ve, idx, s, nvec, (G + D).to(dev).float(), (Ga + D).to(dev).float(), 2)
    err_d = abs(float(ps["dd"].sum().cpu()) - float((dl * dl).sum())) / float((dl * dl).sum())
    same, cum = overlap_sums(Ue, Ue, idx, edges)
    err_o = float((same - sums["k"]).abs().max().cpu()) + float((cum - sums["k"]).abs().max().cpu())
    # Tolerances allow TF32 matmuls (training enables them; job 5632166: s 1.6e-4, n 1.1e-4, d 9.5e-6,
    # overlap 2.0e-3 failed the old 1e-3 limits); a math error is O(1): |s|, |n| ~ 1, overlap sums ~ r.
    err_dnn = float(ps["dnn"].sum()) / float((dl * dl).sum())
    ok = err_s < 1e-2 and err_n < 1e-2 and err_d < 1e-2 and err_o / r < 1e-3 and err_dnn < 1e-4
    msg = (f"selftest s {err_s:.1e} n {err_n:.1e} d {err_d:.1e} overlap {err_o:.1e} (of r = {r}) dnn {err_dnn:.1e} "
           f"(tolerances 1e-2, 1e-2, 1e-2, 1e-3 r, 1e-4: TF32-safe)")
    if not ok:
        raise RuntimeError("perbin " + msg + ": FAILED")
    return msg + ": ok"


# ------------------------------------------------------------------------------ the callback
class PerBinProbe:
    def __init__(self, first: int, count: int, out_dir: str, raw_forward_step, smoke: bool = True) -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe

        if first < 1 or count < 1:
            raise ValueError(f"perbin needs first >= 1 and count >= 1, got {first}:{count}")
        self.first, self.last = int(first), int(first) + int(count) - 1
        self.out_dir, self.raw_forward_step, self.smoke = out_dir, raw_forward_step, bool(smoke)
        self.rank = get_rank_safe()
        self.pending = collections.deque()  # the lookahead tap's interface (nothing is pulled ahead here)
        self.recording = None
        self.ready = False
        self.ring = {}  # part key -> deque of (step, U fp16, V fp16, s)
        self.theta_prev = None
        self.file = None
        self.measured = 0  # steps of the window measured by this process
        self.first_seen = None  # first step this process trained (a resumed run starts later)
        os.makedirs(out_dir, exist_ok=True)
        import atexit

        atexit.register(self._check_complete)

    def missing(self) -> int:
        """Steps of the window this process should have measured but did not."""
        start = max(self.first, self.first_seen if self.first_seen is not None else self.first)
        return max(0, self.last - start + 1) - self.measured

    def _check_complete(self) -> None:
        """At exit: a run that requested the measurement fails unless it is complete (exit code 3)."""
        miss = self.missing()
        if miss > 0:
            print(f"[perbin] rank {self.rank}: INCOMPLETE: measured {self.measured} steps of {self.first}-"
                  f"{self.last}, {miss} missing (first step of this process: {self.first_seen}); exit code 3",
                  flush=True)
            import sys

            sys.stderr.flush()
            os._exit(3)
        elif self.rank == 0:
            print(f"[perbin] complete: measured {self.measured} steps ({self.first}-{self.last})", flush=True)

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(f"[perbin] {msg}", flush=True)

    def wrap(self, forward_step):
        from lookahead import _Tap

        owner = self

        def tapped_forward_step(state, data_iterator, model, return_schedule_plan: bool = False):
            if data_iterator is not None:
                data_iterator = _Tap(data_iterator, owner)
            return forward_step(state, data_iterator, model, return_schedule_plan)

        return tapped_forward_step

    def _agree(self, ok: bool, what: str) -> None:
        import torch
        import torch.distributed as dist

        flag = torch.tensor([0.0 if ok else 1.0], device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            raise RuntimeError(f"perbin: {what} failed (on this rank: {'no' if ok else 'yes'}; see the tracebacks)")

    # ------------------------------------------------------------------ setup
    def _setup(self, context) -> None:
        import torch
        import torch.distributed as dist
        from megatron.core import parallel_state as ps
        from megatron.core.optimizer import xdc_gradstat
        from megatron.core.pipeline_parallel import get_forward_backward_func
        from megatron.core.utils import get_model_config
        from megatron.bridge.training.utils.train_utils import prepare_forward_step_func

        self.state, self.model, self.opt = context.state, context.model, context.optimizer
        cfg = self.state.cfg
        if len(self.model) != 1 or ps.get_pipeline_model_parallel_world_size() != 1 \
                or ps.get_tensor_model_parallel_world_size() != 1 or ps.get_context_parallel_world_size() != 1:
            raise RuntimeError("perbin needs TP = PP = CP = 1 and one model chunk")
        if int(getattr(cfg.ddp, "num_distributed_optimizer_instances", 1)) < 2:
            raise RuntimeError("perbin needs several optimizer instances (GLOBAL_DP >= 2)")
        if not getattr(cfg.ddp, "record_pre_inter_instance_grads", False):
            raise RuntimeError("perbin needs ddp.record_pre_inter_instance_grads (launch.sh GRADSTAT=1)")
        lwo = find_layer_wise(self.opt)
        rec = xdc_gradstat._Recorder(lwo)
        self.ninst, self.inst = int(rec.num_instances), int(rec.instance)
        muon = [e for e in rec.entries if e.momentum() is not None]
        self.entries = []
        for j, e in enumerate(muon):
            if j % self.ninst != self.inst:
                continue
            opt = e.torch_optimizer
            group = next(g for g in opt.param_groups if any(p is e.main_param for p in g["params"]))
            split = e.qkv_split_shapes() if e.is_qkv() else None
            nparts = len(split) if split else 1
            self.entries.append({"e": e, "mu": float(group["momentum"]), "nesterov": bool(getattr(opt, "nesterov", True)),
                                 "split": split, "kinds": [kind_of(e.name, p if split else -1, nparts) for p in range(nparts)]})
        parts_own = sum(len(e.qkv_split_shapes() or [0]) if e.is_qkv() else 1 for e in muon)
        parts = sum(len(x["kinds"]) for x in self.entries)
        # The spectral monitor (muon-spectral patch, TensorParallelMuon.spectral_adapter) registers every
        # part it orthogonalizes on this rank during the step just taken: an independent count.
        adapters = {id(a): a for a in (getattr(e.torch_optimizer, "spectral_adapter", None) for e in muon)
                    if a is not None}
        mon = sum(len(getattr(a, "order", ())) for a in adapters.values())
        counts = torch.tensor([len(muon), len(self.entries), len(rec.entries), parts_own, parts, mon,
                               len(adapters)], dtype=torch.float64, device="cuda")
        dist.all_reduce(counts)
        owned, assigned = int(round(counts[0].item() / self.ninst)), int(round(counts[1].item()))
        parts_own, parts = int(round(counts[3].item() / self.ninst)), int(round(counts[4].item()))
        mon_parts, n_adapters = int(round(counts[5].item() / self.ninst)), int(round(counts[6].item()))
        self.fbf = get_forward_backward_func(pp_size=1, vp_size=None)
        self.fs = prepare_forward_step_func(self.raw_forward_step, self.state)
        mcfg = get_model_config(self.model[0])
        self.seq = getattr(mcfg, "seq_length", cfg.model.seq_length)
        self.mbs = cfg.train.micro_batch_size
        self.clip = float(getattr(cfg.optimizer, "clip_grad", 0.0) or 0.0)
        self.params = [p for p in self.model[0].parameters()]
        kinds = collections.Counter(k for x in self.entries for k in x["kinds"])
        self._log(f"setup: {type(self.opt).__name__} -> {type(lwo).__name__}; {self.ninst} instances; Muon matrices "
                  f"{owned} per instance ({parts_own} parts; spectral monitor {mon_parts} parts per instance from "
                  f"{n_adapters} adapters), measured {assigned} ({parts} parts; must be equal), gradstat entries "
                  f"{counts[2].item():.0f} (all ranks); "
                  f"this rank (instance {self.inst}) measures {len(self.entries)}: {dict(kinds)}; "
                  f"mu {sorted({x['mu'] for x in self.entries})}, clip {self.clip}; "
                  f"steps {self.first}-{self.last} -> {self.out_dir}")
        if owned < 1:
            raise RuntimeError(f"perbin: no Muon matrices found (gradstat entries {counts[2].item():.0f} on all "
                               f"ranks, of them with a Muon momentum buffer {counts[0].item():.0f}); needs the "
                               f"layer-wise Muon optimizer, ddp.record_pre_inter_instance_grads and a step taken")
        if assigned != owned or parts != parts_own:
            raise RuntimeError(f"perbin: measured {assigned} matrices ({parts} parts), but each instance owns "
                               f"{owned} Muon matrices ({parts_own} parts): every matrix must be measured once")
        if getattr(cfg.optimizer, "muon_spectral_mode", "") == "adapt" and not n_adapters:
            raise RuntimeError("perbin: MUON_SPECTRAL=adapt, but no spectral monitor (spectral_adapter) on the "
                               "Muon optimizers of the found matrices: cannot cross-check the matrix count")
        if n_adapters and mon_parts != parts_own:
            raise RuntimeError(f"perbin: found {parts_own} Muon matrix parts per instance, but the spectral monitor "
                               f"orthogonalizes {mon_parts}: matrix discovery misses or adds matrices")
        self._log(selftest(torch.device("cuda")))
        self.file = open(os.path.join(self.out_dir, f"perbin_r{self.rank:03d}.csv"), "a", newline="")
        self.writer = csv.writer(self.file)
        if self.file.tell() == 0:
            self.writer.writerow(COLS)
        if self.rank == 0:
            path = os.path.join(self.out_dir, "steps.csv")
            self.sfile = open(path, "a", newline="")
            self.swriter = csv.writer(self.sfile)
            if self.sfile.tell() == 0:
                self.swriter.writerow(STEP_COLS)
        self.ready = True

    # ------------------------------------------------------------------ model passes
    def _fwdbwd(self, batches) -> float:
        """Forward + backward of ``batches`` at the current weights with training's loss; the gradient sync
        (inside the instance, then across instances: the own copies are refreshed) as in training."""
        import torch
        import torch.distributed as dist

        st = self.state
        keep = {k: getattr(st, k) for k in ("_flops_cross_seqlen_sum", "_flops_cross_seqlen_product_sum",
                                            "_flops_requires_global_reduce") if hasattr(st, k)}
        try:  # the MTP loss log accumulates per step ("loss_values", ...): keep training's own values
            from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper

            tracker = MTPLossLoggingHelper.tracker
            mtp = {k: v.clone() for k, v in tracker.items() if torch.is_tensor(v)}
        except Exception:
            tracker, mtp = None, {}
        for m in self.model:
            m.zero_grad_buffer()
        out = self.fbf(forward_step_func=self.fs, data_iterator=iter(batches), model=self.model,
                       num_microbatches=len(batches), seq_length=self.seq, micro_batch_size=self.mbs,
                       decoder_seq_length=self.seq, forward_only=False)
        for k, v in keep.items():
            setattr(st, k, v)
        for k, v in mtp.items():
            if torch.is_tensor(tracker.get(k)) and tracker[k].shape == v.shape:
                tracker[k].copy_(v)
            else:
                tracker[k] = v
        tot = torch.zeros(2, dtype=torch.float64, device="cuda")
        for x in out:
            if "lm loss" in x:
                tot += x["lm loss"].view(-1)[:2].double()
        dist.all_reduce(tot)
        return float(tot[0] / tot[1]) if tot[1] > 0 else float("nan")

    # ------------------------------------------------------------------ callbacks
    def on_train_step_start(self, context) -> None:
        t = context.state.train_state.step + 1
        if self.first_seen is None:
            self.first_seen = t
        if not (self.first <= t <= self.last):
            return
        self.recording = []
        if self.smoke and t == self.first:
            self.theta_prev = [p.data.clone() for p in context.model[0].parameters()]

    def on_train_step_end(self, context) -> None:
        import torch

        t = context.state.train_state.step + 1
        if not (self.first <= t <= self.last) or self.recording is None:
            return
        A, self.recording = self.recording, None
        t0 = time.time()
        if not self.ready:
            self._setup(context)
        try:
            self._measure(context, t, A, t0)
            self.measured += 1
        finally:
            for m in self.model:
                m.zero_grad_buffer()
            self.theta_prev = None
            torch.cuda.empty_cache()

    def _measure(self, context, t, A, t0) -> None:
        import torch
        import torch.distributed as dist

        ninst = self.ninst
        gn = float(context.grad_norm) if context.grad_norm is not None else float("nan")
        c = min(1.0, self.clip / (gn + 1e-6)) if self.clip > 0 and gn == gn else 1.0
        lt = context.loss_dict.get("lm loss") if context.loss_dict else None
        lt = float(lt) if lt is not None else float("nan")
        glob = torch.zeros(8, dtype=torch.float64, device="cuda")  # gg nn pp gp dd diag_ss parts no_main_grad
        cur, ok = [], True
        # ---- A: basis, signal, noise, next-batch and overlaps (local)
        try:
            with torch.no_grad():
                for x in self.entries:
                    e = x["e"]
                    Gb = e.model_param.main_grad.detach()
                    Go = e.own_grad.detach()
                    M = e.momentum().float()
                    gu = e.main_param.grad
                    if gu is None:  # not expected (freed only by the next step's zero_grad): the clipped G
                        glob[7] += 1
                    gu = gu.float() if gu is not None else Gb.float() * c
                    N = M * x["mu"] + gu * (1 - x["mu"]) if x["nesterov"] else M
                    x["Gb"], x["Go"] = Gb.clone(), Go.clone()
                    glob[0] += Gb.float().pow(2).sum().double()
                    glob[1] += (Go.float() - Gb.float()).pow(2).sum().double() / (ninst - 1)
                    for pi, (Np, Gp, Gop) in enumerate(zip(split_parts(N, x["split"]), split_parts(Gb, x["split"]),
                                                          split_parts(Go, x["split"]))):
                        key = (e.name, pi)
                        sums, U, V, idx, edges, s, n = part_stats(Np, Gp.float(), Gop, ninst)
                        glob[5] += sums["ss"].sum()
                        ring = self.ring.get(key, ())
                        old = {st: (u, v, s1) for st, u, v, s1 in ring}
                        if t - 1 in old:
                            u1, v1, s1 = old[t - 1]
                            sums.update(prev_stats(u1, v1, s1, idx, Gp.float(), Gop, ninst))
                        for L in LAGS:
                            if t - L in old:
                                sums.update(lag_stats(L, old[t - L][:2], U, V, idx, edges))
                        cur.append({"x": x, "pi": pi, "key": key, "shape": tuple(Np.shape), "U": U, "V": V,
                                    "idx": idx, "s": s, "n": n, "sums": sums})
                    del N, M, gu
        except Exception:
            ok = False
            logger.error("perbin step %d: measurement failed on rank %d:\n%s", t, self.rank, traceback.format_exc())
        self._agree(ok, f"step {t} basis / signal / noise")
        # ---- B: smoke on the first step (theta_{t-1}, same batch), then the re-evaluation at theta_t
        smoke = (float("nan"),) * 4
        if self.theta_prev is not None:
            now = [p.data.clone() for p in self.params]
            with torch.no_grad():
                for p, q in zip(self.params, self.theta_prev):
                    p.data.copy_(q)
            try:
                ls = self._fwdbwd(A)
            finally:
                with torch.no_grad():
                    for p, q in zip(self.params, now):
                        p.data.copy_(q)
                del now
            sm = torch.zeros(6, dtype=torch.float64, device="cuda")
            with torch.no_grad():
                for x in self.entries:
                    e = x["e"]
                    a, b = e.model_param.main_grad.float(), x["Gb"].float()
                    ao, bo = e.own_grad.float(), x["Go"].float()
                    sm += torch.stack([(a * b).sum().double(), (a * a).sum().double(), (b * b).sum().double(),
                                       (ao * bo).sum().double(), (ao * ao).sum().double(), (bo * bo).sum().double()])
            dist.all_reduce(sm)
            cos = float(sm[0] / (sm[1] * sm[2]).sqrt())
            ratio = float((sm[1] / sm[2]).sqrt())
            cos_own = float(sm[3] / (sm[4] * sm[5]).sqrt())
            smoke = (ls, cos, ratio, cos_own)
            good = abs(ls - lt) <= SMOKE_TOL["loss"] and cos >= SMOKE_TOL["cos"] and abs(ratio - 1) <= SMOKE_TOL["ratio"] \
                and cos_own >= SMOKE_TOL["cos"]
            self._log(f"step {t}: smoke (theta_{t - 1}, same batch): loss {ls:.5f} vs training {lt:.5f}; reduced "
                      f"gradient cos {cos:.6f} norm ratio {ratio:.5f}; own gradient cos {cos_own:.6f}: "
                      f"{'PASS' if good else 'FAIL'}")
            if not good:
                raise RuntimeError(f"perbin smoke check failed at step {t}: {smoke} (training loss {lt})")
            self.theta_prev = None
        lr_ = self._fwdbwd(A)
        # ---- C: deterministic response, rows, ring (local)
        ok = True
        try:
            with torch.no_grad():
                news = {}
                for x in self.entries:
                    e = x["e"]
                    Gn = e.model_param.main_grad.detach()
                    Gon = e.own_grad.detach()
                    Gb = x.pop("Gb").float()
                    x.pop("Go")
                    Gnf = Gn.float()
                    glob[2] += Gnf.pow(2).sum().double()
                    glob[3] += (Gnf * Gb).sum().double()
                    glob[4] += (Gnf - Gb).pow(2).sum().double()
                    news[e.name] = (split_parts(Gn, x["split"]), split_parts(Gon, x["split"]))
                for p in cur:
                    x, pi = p["x"], p["pi"]
                    Gp, Gop = news[x["e"].name][0][pi], news[x["e"].name][1][pi]
                    p["sums"].update(post_stats(p["U"], p["V"], p["idx"], p["s"], p["n"], Gp.float(), Gop, ninst))
                    self._write(t, p)
                    ring = self.ring.setdefault(p["key"], collections.deque(maxlen=max(LAGS)))
                    ring.append((t, p["U"].half(), p["V"].half(), p["s"]))
                del news
        except Exception:
            ok = False
            logger.error("perbin step %d: re-evaluation stats failed on rank %d:\n%s", t, self.rank,
                         traceback.format_exc())
        self.file.flush()
        self._agree(ok, f"step {t} deterministic response")
        glob[6] = len(cur)
        dist.all_reduce(glob)
        secs = time.time() - t0
        if self.rank == 0:
            gg, nn, pp, gp, dd, dss = (max(float(v), 1e-30) if i in (0, 2) else float(v) for i, v in enumerate(glob[:6]))
            self.swriter.writerow([t, f"{lt:.6f}", f"{lr_:.6f}", f"{smoke[0]:.6f}", f"{gn:.6g}", f"{c:.6g}"] +
                                  [f"{v:.6e}" for v in (gg, nn, pp, gp, dd, dss)] +
                                  [f"{smoke[1]:.6f}", f"{smoke[2]:.6f}", f"{smoke[3]:.6f}", int(glob[6]), f"{secs:.1f}"])
            self.sfile.flush()
            self._log(f"step {t}: loss {lt:.5f} -> {lr_:.5f} on the same batch after the step; Muon gradients "
                      f"|G'|/|G| {math.sqrt(pp / gg):.4f}, cos {gp / math.sqrt(pp * gg):.4f}, |G'-G|/|G| "
                      f"{math.sqrt(dd / gg):.4f}; noise/signal {nn / max(gg - nn, 1e-30):.4f}; diagonal share "
                      f"{dss / gg:.3f}; {int(glob[6])} parts; {int(glob[7])} without main_param.grad; {secs:.1f} s")

    def _write(self, t, p) -> None:
        x, pi = p["x"], p["pi"]
        e = x["e"]
        sums = {k: v.cpu().tolist() for k, v in p["sums"].items()}
        rows, cols = p["shape"]
        for b in range(NB):
            if sums["k"][b] == 0:
                continue
            row = [t, e.name, x["kinds"][pi], pi if x["split"] else -1, rows, cols, self.inst, b, int(sums["k"][b])]
            for c in COLS[9:]:
                v = sums.get(c)
                row.append("" if v is None else (int(v[b]) if c in ("up_same", "prev_up") else f"{v[b]:.6e}"))
            self.writer.writerow(row)
