"""Opt-in recorder of AdamW's gradient statistics at every step (analysis/2026-12-15-adam-consistency).

Question: does the period-2 sign flip of the gradient that Muon shows at 0.8B (whole lag-1 +0.85 at step 48,
-0.80 at step 65; analysis/2026-12-14-signal-consistency) also happen under AdamW? The earlier instruments
(xdc-gradstat, perbin) are Muon-only. This one records the same quantities for the distributed AdamW (ZeRO-1) of
the reference runs, with no change to Megatron: train/pretrain.py --adamstat-dir (launch.sh ADAMSTAT=1).

Parameter set: the 2-D hidden matrices (not embedding / output), the set Muon handles (101 at 0.8B, the selection
of train/lookahead.py). One row per step t and matrix (whole matrices), with its kind, module and layer.

Definitions (step t = iteration t, 1-based; R = data-parallel ranks):
  G_t  the reduced gradient in the gradient buffer at the end of step t: the mean of the ranks' gradients, in the
       buffer's dtype (bf16 unless GRAD_FP32=1), BEFORE clipping (the optimizer clips its own fp32 copy; Bridge's
       grad norm is the norm of this G over all parameters). The same point as xdc-gradstat's g.
  q_r  rank r's own gradient before the data-parallel reduction: copied in each bucket group's start_grad_sync,
       which is wrapped at run time (wrap_bucket_group). G = mean_r q_r (average_in_collective, or 1/R scaling and
       a sum); per-token loss normalisation is refused at setup.
  a, b the means of q_r over the first and over the second half of the ranks ("datacenters" of R/2 ranks each).
  m    Adam's exp_avg BEFORE step t's update (m_{t-1}: it holds no noise of step t), copied at the step start.
  D_t  theta_{t+1} - theta_t of the fp32 main weights: the real update INCLUDING the decoupled weight decay
       -lr wd theta_t (the column gth gives that part: <G, D> = -lr <G, u_adam> - lr wd gth).
Columns (FIELDS; float32 products and float64 sums, like xdc-gradstat's _dot64; its names where the quantity is
the same):
  gg = |G_t|^2;  qq = mean_r |q_r|^2;  qg = mean_r <q_r, G_t>  (identity: qg = gg to rounding);
  aa, bb = |a|^2, |b|^2;  ag, bg = <a, G>, <b, G>;  ab = <a, b> = ag + bg - (aa + bb)/2 (exact when G = (a+b)/2);
  gg_l<k> = <G_t, G_{t-k}> for k = 1, 2, 4, 8 (nan where step t-k was not recorded by this process);
  mm = |m_{t-1}|^2;  gm = <G_t, m_{t-1}>;
  dd = |D_t|^2;  gd = <G_t, D_t> ("before");  gd_prev = <G_t, D_{t-1}> ("after" of the previous update; the
       whole-step ping-pong ratio of step t-1 is gd_prev[t] / gd[t-1]);  gth = <G_t, theta_t>;
  s1sq = sigma_1(G_t)^2 (float64 block power iteration on the smaller Gram matrix);
  ov1 = (u1_t . u1_{t-1}) (v1_t . v1_{t-1}) (sign-free; nan if step t-1 was not recorded).
Estimators (README): N = (qq - gg) / (R - 1) estimates tr(Sigma)/B (the noise in G), |g|^2 = gg - N; with the
halves |g|^2 = ab and tr(Sigma)/B = (aa + bb - 2 ab) / 4; update RMS / lr = sqrt(dd / numel) / lr.

Per step, rank 0 also writes a line to steps.csv (STEP_COLS) with the in-run checks; a failed check stops the run
on all ranks (the decision is taken on all-reduced numbers, so every rank takes it):
  identity      mean_r <q_r, G> = |G|^2 (sum over the matrices and per matrix) and (ag + bg)/2 = gg (halves);
  grad norm     the recorder's |G| over all parameters (each rank's owned shards, all-reduced) = Bridge's;
  update        D_t against Adam's update recomputed from the state after the step (cos and norm ratio; skipped
                while lr = 0, i.e. at step 1 of the warm-up);
  momentum      m_t - b1 m_{t-1} = (1 - b1) c G_t (c = clip factor from Bridge's grad norm): cos and ratio / c.
                This also proves that m was taken before the update and that G is the pre-clip gradient.

Needs TP = PP = CP = 1, one model chunk, one optimizer instance (GLOBAL_DP=1) and Megatron's DistributedOptimizer
(ZeRO-1): G, theta, m, D and the ring of the last 8 gradients are kept and multiplied on each rank's owned shard
only, and the per-matrix sums are all-reduced. q_r needs the whole matrices: the reduced gradient is all-gathered
in the gradient buffer after the step (as train/lookahead.py; the buffer is zeroed at the next step start).
Extra GPU memory per rank at 0.8B on 4 ranks: ~4.7 GB persistent (ring 2.1, theta / m / D 1.6, q 1.0 GB) and
~2 GB more at the step end (halves). Output: <dir>/adamstat.csv (ROW_COLS) and <dir>/steps.csv, appended and
flushed every step. Self-test at first use; at exit every process checks that each step it trained was recorded,
else exit code 3. Torch is imported lazily (the pure parts are tested by tests/test_adamstat.py).

Trace windows (opt-in, AdamStat(..., trace="first:steps[,...]", trace_dir=...); train/pretrain.py
--adamstat-trace / --adamstat-trace-dir, launch.sh ADAMSTAT_TRACE; analysis/2026-12-24-adam-profiles-decay). Off by
default; without them no line of the recorder's existing path changes (every trace action is behind
`self.trace is not None`). In every step t of a window [first, first + steps - 1]:
  g_s<t>_i<h>_r<rank>.pt   h = 0 on data-parallel rank 0 (a), h = 1 on rank R/2 (b): the half's mean gradient of every
                           matrix (the a / b above, whole matrices, bf16 of the float32 half mean, like xdc-gradstat's
                           "own" traces), with the step's lr, wd, Adam step, clip factor c, grad norm and b1/b2/eps;
and at the window edges, on every rank, its owned segments of Adam's first and second moments (float32):
  mv_s<first>_pre_r<rank>.pt    exp_avg / exp_avg_sq BEFORE step `first` (m_{first-1}, v_{first-1});
  mv_s<last>_post_r<rank>.pt    the same AFTER step `last`'s update (the end of the replay).
read_moments() reassembles whole matrices; adam_moments() replays m, v over a window from G = (a + b)/2 and c. Bytes
per traced step at 0.8B (518.1 M matrix elements): 2 x 2 B x 518.1 M = 2.07 GB; per edge 2 x 4 B x 518.1 M = 4.14 GB.
The trace only reads the training tensors (copies to the host); a failed write stops the run like a failed check.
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

logger = logging.getLogger("mbcscs.adamstat")

LAGS = (1, 2, 4, 8)
FIELDS = ("gg", "qq", "qg", "aa", "bb", "ab", "ag", "bg", *[f"gg_l{k}" for k in LAGS],
          "mm", "gm", "dd", "gd", "gd_prev", "gth", "s1sq", "ov1")
ROW_COLS = ["step", "idx", "name", "kind", "module", "layer", "rows", "cols", "lr", "wd", *FIELDS]
# Sums over each rank's owned shard of a matrix (all-reduced); the last four feed the checks.
SHARD = ("gg", *[f"gg_l{k}" for k in LAGS], "mm", "gm", "dd", "gd", "gd_prev", "gth",
         "rec_dot", "rec_rr", "mx_g", "mx_xx")
# Sums over whole matrices: q on every rank, a on rank 0, b on rank R/2, the SVD on the matrix's owner.
FULL = ("qq", "qg", "aa", "ag", "bb", "bg", "s1sq", "ov1", "svd_n")
STEP_COLS = ["step", "lr", "wd", "adam_step", "loss", "grad_norm", "clip", "skipped", "ranks",
             "gg_all", "gg_mat", "qq_mat", "noise_mat", "gl1_mat", "gm_mat", "mm_mat", "gd_mat", "gdp_mat", "dd_mat",
             "gn_rel", "id_rel", "id_rel_max", "half_rel", "upd_cos", "upd_ratio", "m_cos", "m_ratio_c",
             "svd_n", "secs", "max_mem_GiB"]
# Rounding: bf16 buffers reduced in bf16 give ~1e-5 on the identities (O(1) for any bookkeeping error); fp32
# products of the update in fp32 (step 2: lr 6e-7, theta 0.02 -> 0.2% per element) give 1 - cos ~ 1e-5.
TOL = {"id_rel": 2e-3, "id_rel_max": 5e-2, "half_rel": 2e-3, "gn_rel": 1e-3,
       "upd_cos": 1e-3, "upd_ratio": 1e-2, "m_cos": 1e-3, "m_ratio_c": 1e-2}
MODULE_KEYS = (("in_proj", "gdn_in"), ("out_proj", "gdn_out"), ("linear_proj", "attn_proj"),
               ("linear_fc1", "fc1"), ("linear_fc2", "fc2"), ("linear_qkv", "attn_qkv"))
NAN = float("nan")


# ------------------------------------------------------------------------------ pure functions
def module_of(name: str) -> str:
    for key, k in MODULE_KEYS:
        if key in name:
            return k
    return "other"


def kind_of(name: str) -> str:
    """train/lookahead.py's kind: 'mtp' for the MTP block, else the module."""
    return "mtp" if ".mtp." in name or name.startswith("mtp.") else module_of(name)


def layer_of(name: str, n_decoder: int) -> int:
    """Decoder layer index; MTP layer i -> n_decoder + i (it follows the last decoder layer); else -1."""
    m = re.search(r"(?:^|\.)decoder\.layers\.(\d+)\.", name)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:^|\.)mtp\.layers\.(\d+)\.", name)
    return n_decoder + int(m.group(1)) if m else -1


def dot64(x, y, chunk: int = 1 << 24):
    """<x, y> of two flat tensors: float32 products, float64 sum (0-d float64 tensor on x's device)."""
    import torch

    acc = torch.zeros((), dtype=torch.float64, device=x.device)
    for s in range(0, x.numel(), chunk):
        acc += (x[s:s + chunk].float() * y[s:s + chunk].float()).sum(dtype=torch.float64)
    return acc


def halves_ab(aa: float, bb: float, ag: float, bg: float) -> float:
    """<a, b> from |a|^2, |b|^2, <a, G>, <b, G> when G = (a + b)/2: the mean of 2<a,G> - aa and 2<b,G> - bb."""
    return ag + bg - 0.5 * (aa + bb)


TRACE_RE = re.compile(r"^[1-9][0-9]*:[1-9][0-9]*(,[1-9][0-9]*:[1-9][0-9]*)*$")


def parse_windows(spec: str):
    """'first:steps[,first:steps...]' -> sorted [(first, last)] (inclusive); windows must not overlap or touch (each
    needs its own pre / post moments)."""
    if not TRACE_RE.match(spec or ""):
        raise ValueError(f"adamstat trace windows: bad spec {spec!r} (want first:steps[,first:steps...])")
    out = sorted((int(a), int(a) + int(n) - 1) for a, n in (p.split(":") for p in spec.split(",")))
    for (a0, b0), (a1, b1) in zip(out, out[1:]):
        if a1 <= b0 + 1:
            raise ValueError(f"adamstat trace windows overlap or touch: {a0}-{b0} and {a1}-{b1}")
    return out


class TraceWindows:
    """Which steps are traced and where the files go (file names: module docstring)."""

    def __init__(self, spec: str, out_dir: str) -> None:
        self.windows = parse_windows(spec)
        self.dir = out_dir

    def window(self, t: int):
        return next((w for w in self.windows if w[0] <= t <= w[1]), None)

    def is_first(self, t: int) -> bool:
        return any(t == a for a, _ in self.windows)

    def is_last(self, t: int) -> bool:
        return any(t == b for _, b in self.windows)

    def halves_path(self, t: int, half: int, rank: int) -> str:
        return os.path.join(self.dir, f"g_s{t:06d}_i{half}_r{rank:03d}.pt")

    def moments_path(self, t: int, when: str, rank: int) -> str:
        return os.path.join(self.dir, f"mv_s{t:06d}_{when}_r{rank:03d}.pt")


def save_atomic(obj, path: str) -> None:
    """torch.save to path + '.tmp', then rename (a reader never sees a partial file)."""
    import torch

    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_moments(trace_dir: str, step: int, when: str) -> dict:
    """Whole-matrix Adam moments from every rank's mv_s<step>_<when>_r*.pt: {name: (m, v)} float32 [rows, cols].
    A segment without state (None: before Adam's first step) is zero. Raises unless the files are those of ranks
    0 .. R-1 for this step and the segments of each matrix tile it exactly once."""
    import glob

    import torch

    paths = sorted(glob.glob(os.path.join(trace_dir, f"mv_s{step:06d}_{when}_r*.pt")))
    if not paths:
        raise FileNotFoundError(f"no moments mv_s{step:06d}_{when}_r*.pt in {trace_dir}")
    out, cover, ranks, nranks = {}, collections.defaultdict(list), set(), set()
    for p in paths:
        f = torch.load(p, map_location="cpu")
        if f["step"] != step or f["when"] != when:
            raise RuntimeError(f"{p}: holds step {f['step']} ({f['when']}), not {step} ({when})")
        ranks.add(int(f["rank"]))
        nranks.add(int(f["R"]))
        for (name, s, e, rows, cols), m, v in zip(f["segs"], f["exp_avg"], f["exp_avg_sq"]):
            if name not in out:
                out[name] = (torch.zeros(rows * cols), torch.zeros(rows * cols), rows, cols)
            M, V, _, _ = out[name]
            if m is not None:
                M[s:e] = m.reshape(-1)
            if v is not None:
                V[s:e] = v.reshape(-1)
            cover[name].append((s, e))
        del f
    # every rank's file (a matrix held whole by a missing rank would otherwise just be absent)
    if len(nranks) != 1 or ranks != set(range(next(iter(nranks)))):
        raise RuntimeError(f"moments at step {step} ({when}): files of ranks {sorted(ranks)}, written by R = "
                           f"{sorted(nranks)} ranks")
    for name, segs in cover.items():
        segs.sort()
        n = out[name][2] * out[name][3]
        if segs[0][0] != 0 or segs[-1][1] != n or any(a[1] != b[0] for a, b in zip(segs, segs[1:])):
            raise RuntimeError(f"moments of {name} at step {step} ({when}): segments {segs} do not tile 0..{n}")
    return {name: (M.view(r, c), V.view(r, c)) for name, (M, V, r, c) in out.items()}


def adam_moments(m, v, G, c: float, b1: float, b2: float):
    """One step of Adam's moments on the clipped gradient c G (FusedAdam's order): -> (m', v'), float32."""
    g = G.float() * c
    return m.float().mul(b1).add_(g, alpha=1 - b1), v.float().mul(b2).addcmul_(g, g, value=1 - b2)


def adam_direction(m, v, t_adam: float, b1: float, b2: float, eps: float):
    """Adam's update direction before lr and weight decay: m_hat / (sqrt(v_hat) + eps) (as ShardTracker.segment)."""
    return (m.float() / (1 - b1 ** t_adam)) / ((v.float() / (1 - b2 ** t_adam)).sqrt() + eps)


def derived(row: dict, ranks: int) -> dict:
    """Estimators of one row (or of sums over rows): noise N = tr(Sigma)/B, |g|^2, halves' |g|^2 and noise."""
    gg, qq = row["gg"], row["qq"]
    noise = (qq - gg) / (ranks - 1) if ranks > 1 else NAN
    return {"noise": noise, "g2": gg - noise, "g2_half": row.get("ab", NAN),
            "noise_half": (row.get("aa", NAN) + row.get("bb", NAN) - 2 * row.get("ab", NAN)) / 4}


def top_triple(x, start, iters: int = 30, qr_every: int = 3):
    """sigma_1^2, u_1, v_1 of a 2-D matrix: float64 block power iteration on the smaller Gram matrix from the
    fixed start block (p x k, p = min(rows, cols)), then Rayleigh-Ritz. No global RNG, no TF32."""
    import torch

    A = x.double()
    wide = A.size(0) <= A.size(1)
    C = A @ A.T if wide else A.T @ A
    scale = torch.diagonal(C).sum().clamp(min=1e-300)   # = |x|^2: iterate on C / |x|^2 (no under/overflow)
    C = C / scale
    V = start
    for i in range(iters):
        V = C @ V
        if i % qr_every == qr_every - 1:
            V, _ = torch.linalg.qr(V)
    V, _ = torch.linalg.qr(V)
    lam, W = torch.linalg.eigh(V.T @ C @ V)
    s1sq = lam[-1].clamp(min=0.0) * scale
    x1 = V @ W[:, -1]
    y1 = (A.T @ x1) if wide else (A @ x1)
    y1 = y1 / y1.norm().clamp(min=1e-300)
    u, v = (x1, y1) if wide else (y1, x1)
    return s1sq, u, v


def wrap_bucket_group(bg, hook) -> None:
    """Call hook(bg) just before bg's start_grad_sync whenever that call starts a reduction (the original
    returns at once when the first batch's collective was already dispatched). Instance attribute: the
    backward hooks (register_grad_ready) and finish_grad_sync call self.start_grad_sync, so they see it."""
    orig = bg.start_grad_sync

    def start_grad_sync(*args, **kwargs):
        if not (getattr(bg, "is_first_batch", False) and getattr(bg, "grad_reduce_handle", None) is not None):
            hook(bg)
        return orig(*args, **kwargs)

    bg.start_grad_sync = start_grad_sync
    bg._adamstat_orig_start_grad_sync = orig


class ShardTracker:
    """One rank's history for the shard-local sums. Flat over the rank's owned matrix segments (pos .. pos + n):
    the last max(LAGS) reduced gradients (the buffer's dtype: exact copies), theta_t and m_{t-1} (copied at the
    step start), D_{t-1}."""

    def __init__(self, numel: int, grad_dtype, device, lags=LAGS) -> None:
        import torch

        self.lags = tuple(lags)
        self.depth = max(self.lags)
        n = max(int(numel), 1)
        self.ring = torch.zeros(self.depth, n, dtype=grad_dtype, device=device)
        self.ring_step = [None] * self.depth
        self.theta = torch.zeros(n, dtype=torch.float32, device=device)
        self.m = torch.zeros(n, dtype=torch.float32, device=device)
        self.dprev = torch.zeros(n, dtype=torch.float32, device=device)
        self.dprev_step = None
        self.begun = None

    def begin(self, step: int, segs) -> None:
        """segs: (pos, theta_t segment, m_{t-1} segment or None (no Adam state yet: m = 0))."""
        for pos, th, m in segs:
            n = th.numel()
            self.theta[pos:pos + n].copy_(th.reshape(-1))
            if m is None:
                self.m[pos:pos + n].zero_()
            else:
                self.m[pos:pos + n].copy_(m.reshape(-1))
        self.begun = step

    def lag_ok(self, step: int, k: int) -> bool:
        return self.ring_step[(step - k) % self.depth] == step - k

    def prev_ok(self, step: int) -> bool:
        return self.dprev_step == step - 1

    def segment(self, step, pos, g, th1, m1, v1, lr, wd, b1, b2, eps, t_adam):
        """SHARD sums of one owned segment at the end of `step` (th1 = theta_{t+1}; m1, v1 = Adam's state after
        the update; lr, wd of the step); then this step's G and D go into the history."""
        import torch

        if self.begun != step:
            raise RuntimeError(f"adamstat: step {step} ends without its start snapshot (begun {self.begun})")
        g = g.reshape(-1)
        n = g.numel()
        th0, m0, dp = self.theta[pos:pos + n], self.m[pos:pos + n], self.dprev[pos:pos + n]
        D = th1.reshape(-1).float() - th0
        z = torch.zeros((), dtype=torch.float64, device=g.device)
        vals = [dot64(g, g)]
        for k in self.lags:
            vals.append(dot64(g, self.ring[(step - k) % self.depth, pos:pos + n]) if self.lag_ok(step, k) else z)
        vals += [dot64(m0, m0), dot64(g, m0), dot64(D, D), dot64(g, D),
                 dot64(g, dp) if self.prev_ok(step) else z, dot64(g, th0)]
        if m1 is not None and v1 is not None and lr > 0:
            u = (m1.reshape(-1).float() / (1 - b1 ** t_adam)) / (
                (v1.reshape(-1).float() / (1 - b2 ** t_adam)).sqrt() + eps)
            Dr = (u + wd * th0).mul_(-lr)
            vals += [dot64(D, Dr), dot64(Dr, Dr)]
            del u, Dr
        else:
            vals += [z, z]
        if m1 is not None:
            x = m1.reshape(-1).float() - b1 * m0
            vals += [dot64(x, g), dot64(x, x)]
            del x
        else:
            vals += [z, z]
        dp.copy_(D)
        self.ring[step % self.depth, pos:pos + n].copy_(g)
        return torch.stack(vals)

    def commit(self, step: int) -> None:
        self.ring_step[step % self.depth] = step
        self.dprev_step = step


def rows_and_checks(step, mats, S, F, gg_all, lrwd, ranks, lag_ok, prev_ok, halves, grad_norm, clip, b1,
                    skipped, lr_step):
    """Turn the all-reduced sums into CSV rows and the step line with its checks (identical on every rank).
    S: [P][len(SHARD)], F: [P][len(FULL)], lrwd: [P][2] (lists of floats); mats: dicts with idx, name, ...
    Returns (rows, step_row, fails)."""
    si = {k: j for j, k in enumerate(SHARD)}
    fi = {k: j for j, k in enumerate(FULL)}
    rows = []
    for m in mats:
        i = m["idx"]
        s, f = S[i], F[i]
        r = {"step": step, "idx": i, "name": m["name"], "kind": m["kind"], "module": m["module"],
             "layer": m["layer"], "rows": m["rows"], "cols": m["cols"], "lr": lrwd[i][0], "wd": lrwd[i][1]}
        r["gg"] = s[si["gg"]]
        r["qq"] = f[fi["qq"]] / ranks
        r["qg"] = f[fi["qg"]] / ranks
        if halves:
            for k in ("aa", "ag", "bb", "bg"):
                r[k] = f[fi[k]]
            r["ab"] = halves_ab(r["aa"], r["bb"], r["ag"], r["bg"])
        else:
            for k in ("aa", "ag", "bb", "bg", "ab"):
                r[k] = NAN
        for k in LAGS:
            r[f"gg_l{k}"] = s[si[f"gg_l{k}"]] if lag_ok(k) else NAN
        for k in ("mm", "gm", "dd", "gd", "gth"):
            r[k] = s[si[k]]
        r["gd_prev"] = s[si["gd_prev"]] if prev_ok else NAN
        ok_svd = f[fi["svd_n"]] == 1
        r["s1sq"] = f[fi["s1sq"]] if ok_svd else NAN
        r["ov1"] = f[fi["ov1"]] if ok_svd else NAN
        rows.append(r)

    def tot(key):
        return sum(r[key] for r in rows)

    gg, qg, qq = tot("gg"), tot("qg"), tot("qq")
    rec_dot = sum(S[m["idx"]][si["rec_dot"]] for m in mats)
    rec_rr = sum(S[m["idx"]][si["rec_rr"]] for m in mats)
    mx_g = sum(S[m["idx"]][si["mx_g"]] for m in mats)
    mx_xx = sum(S[m["idx"]][si["mx_xx"]] for m in mats)
    dd = tot("dd")
    id_rel = abs(qg - gg) / gg if gg > 0 else NAN
    id_max = max((abs(r["qg"] - r["gg"]) / r["gg"] for r in rows if r["gg"] > 0), default=NAN)
    half_rel = abs(0.5 * (tot("ag") + tot("bg")) - gg) / gg if halves and gg > 0 else NAN
    gn_rel = abs(math.sqrt(gg_all) - grad_norm) / grad_norm if grad_norm and grad_norm > 0 else NAN
    c = min(1.0, clip / (grad_norm + 1e-6)) if clip > 0 and grad_norm is not None else 1.0
    upd = lr_step > 0 and not skipped
    upd_cos = rec_dot / math.sqrt(dd * rec_rr) if upd and dd > 0 and rec_rr > 0 else NAN
    upd_ratio = math.sqrt(dd / rec_rr) if upd and rec_rr > 0 else NAN
    m_cos = mx_g / math.sqrt(mx_xx * gg) if not skipped and mx_xx > 0 and gg > 0 else NAN
    m_ratio_c = math.sqrt(mx_xx) / ((1 - b1) * math.sqrt(gg)) / c if not skipped and gg > 0 else NAN
    fails = []

    def need(name, ok, val):
        if not ok:
            fails.append(f"{name} {val:.3g}")

    need("identity mean_r<q_r,G> vs |G|^2 (rel)", id_rel < TOL["id_rel"], id_rel)
    need("identity per matrix (max rel)", id_max < TOL["id_rel_max"], id_max)
    if halves:
        need("halves (ag+bg)/2 vs |G|^2 (rel)", half_rel < TOL["half_rel"], half_rel)
    if grad_norm is not None and math.isfinite(grad_norm):
        need("|G| all params vs Bridge's grad norm (rel)", gn_rel < TOL["gn_rel"], gn_rel)
    if upd:
        need("real vs recomputed Adam update: 1 - cos", 1 - upd_cos < TOL["upd_cos"], 1 - upd_cos)
        need("real vs recomputed Adam update: |ratio - 1|", abs(upd_ratio - 1) < TOL["upd_ratio"], upd_ratio - 1)
    if not skipped:
        need("m_t - b1 m_{t-1} vs G: 1 - cos", 1 - m_cos < TOL["m_cos"], 1 - m_cos)
        need("|m_t - b1 m_{t-1}| / ((1-b1) c |G|) - 1", abs(m_ratio_c - 1) < TOL["m_ratio_c"], m_ratio_c - 1)
    noise = (qq - gg) / (ranks - 1) if ranks > 1 else NAN
    gl1 = tot("gg_l1") if lag_ok(1) else NAN
    step_row = {"step": step, "gg_mat": gg, "qq_mat": qq, "noise_mat": noise, "gl1_mat": gl1,
                "gm_mat": tot("gm"), "mm_mat": tot("mm"), "gd_mat": tot("gd"),
                "gdp_mat": tot("gd_prev") if prev_ok else NAN, "dd_mat": dd, "gg_all": gg_all, "gn_rel": gn_rel,
                "id_rel": id_rel, "id_rel_max": id_max, "half_rel": half_rel, "upd_cos": upd_cos,
                "upd_ratio": upd_ratio, "m_cos": m_cos, "m_ratio_c": m_ratio_c, "clip": c, "ranks": ranks,
                "svd_n": int(sum(F[m["idx"]][fi["svd_n"]] for m in mats))}
    return rows, step_row, fails


def selftest(device) -> str:
    """Synthetic checks of dot64, the shard tracker, the identities and top_triple (rank-local)."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(7)
    errs = {}
    x = torch.randn(5000, generator=gen).to(torch.bfloat16)
    y = torch.randn(5000, generator=gen).to(torch.bfloat16)
    ref = float((x.double() * y.double()).sum())
    errs["dot64 bf16"] = abs(float(dot64(x.to(device), y.to(device), chunk=777)) - ref) / abs(ref)
    # shard tracker: one 40 x 30 matrix in 3 segments against whole-matrix float64 sums, 3 steps
    n, cuts = 1200, (0, 500, 701, 1200)
    tr = ShardTracker(n, torch.float32, device, lags=(1, 2))
    th = torch.randn(n, generator=gen, dtype=torch.float64) * 0.02
    m = torch.zeros(n, dtype=torch.float64)
    Gs, Ds = [], []
    worst = 0.0
    for t in (1, 2, 3):
        tr.begin(t, [(a, th[a:b].float().to(device), m[a:b].float().to(device) if t > 1 else None)
                     for a, b in zip(cuts, cuts[1:])])
        G = torch.randn(n, generator=gen, dtype=torch.float64).float().double()
        D = (torch.randn(n, generator=gen, dtype=torch.float64) * 1e-3).float().double()
        th1 = (th + D).float().double()
        D = th1 - th.float().double()
        m1 = (0.9 * m + 0.1 * G).float().double()
        out = sum(tr.segment(t, a, G[a:b].float().to(device), th1[a:b].float().to(device),
                             m1[a:b].float().to(device), m1[a:b].pow(2).float().to(device), 0.0, 0.0,
                             0.9, 0.95, 1e-8, t).cpu() for a, b in zip(cuts, cuts[1:]))
        tr.commit(t)
        mf, thf = m.float().double(), th.float().double()
        zero = torch.zeros(n, dtype=torch.float64)
        pairs = [(G, G), (G, Gs[-1] if t > 1 else zero), (G, Gs[-2] if t > 2 else zero), (mf, mf), (G, mf),
                 (D, D), (G, D), (G, Ds[-1] if t > 1 else zero), (G, thf)]   # SHARD order with lags (1, 2)
        for j, (u, w) in enumerate(pairs):   # error relative to |u||w| (a sum near 0 has no relative scale)
            worst = max(worst, abs(float(out[j]) - float(u @ w)) / max(float(u.norm() * w.norm()), 1e-30))
        Gs.append(G)
        Ds.append(D)
        th, m = th1, m1
    errs["tracker"] = worst
    # identities: mean_r <q_r, G> = |G|^2 and halves' <a, b>
    q = torch.randn(4, 3000, generator=gen, dtype=torch.float64)
    G = q.mean(0)
    a, b = q[:2].mean(0), q[2:].mean(0)
    errs["identity"] = abs(float((q @ G).mean() - G @ G)) / float(G @ G)
    ab = halves_ab(float(a @ a), float(b @ b), float(a @ G), float(b @ G))
    errs["halves"] = abs(ab - float(a @ b)) / float(a.norm() * b.norm())
    # top_triple against the exact SVD (gap s2/s1 = 0.8)
    U, _ = torch.linalg.qr(torch.randn(96, 40, generator=gen, dtype=torch.float64))
    V, _ = torch.linalg.qr(torch.randn(256, 40, generator=gen, dtype=torch.float64))
    s = torch.cat([torch.tensor([1.0, 0.8]), torch.linspace(0.7, 0.01, 38, dtype=torch.float64)])
    A = ((U * s) @ V.T).float().to(device)
    start = torch.randn(96, 8, generator=gen, dtype=torch.float64).to(device)
    s1sq, u, v = top_triple(A, start)
    Ad = A.double().cpu()
    sv = torch.linalg.svd(Ad, full_matrices=False)
    errs["svd s1^2"] = abs(float(s1sq) - float(sv.S[0]) ** 2) / float(sv.S[0]) ** 2
    errs["svd u,v"] = 1 - abs(float(u.cpu() @ sv.U[:, 0]) * float(v.cpu() @ sv.Vh[0]))
    lim = {"dot64 bf16": 1e-9, "tracker": 1e-5, "identity": 1e-9, "halves": 1e-9, "svd s1^2": 1e-6,
           "svd u,v": 1e-6}
    bad = {k: v for k, v in errs.items() if not v < lim[k]}
    msg = "; ".join(f"{k} {v:.1e}" for k, v in errs.items())
    if bad:
        raise RuntimeError(f"adamstat selftest FAILED: {msg}")
    return f"selftest PASS: {msg}"


def leaves(opt):
    subs = getattr(opt, "chained_optimizers", None)
    if subs is None:
        yield opt
    else:
        for s in subs:
            yield from leaves(s)


# ------------------------------------------------------------------------------ the recorder
class AdamStat:
    def __init__(self, out_dir: str, svd: bool = True, trace: str = "", trace_dir: str = "") -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe

        self.out_dir, self.svd = out_dir, bool(svd)
        self.trace = None    # trace windows (opt-in): module docstring
        self.trace_files = 0
        if trace:
            if not trace_dir:
                raise ValueError("adamstat: trace windows need a trace directory")
            self.trace = TraceWindows(trace, trace_dir)
            os.makedirs(trace_dir, exist_ok=True)
        self.rank = get_rank_safe()
        self.ready = False
        self.capturing = False
        self.started = 0     # steps this process started
        self.measured = 0    # steps this process recorded
        self.first_seen = None
        self.prev = {}       # step line of the previous recorded step (log line only)
        self.files = None
        os.makedirs(out_dir, exist_ok=True)
        import atexit

        atexit.register(self._check_complete)

    # ------------------------------------------------------------------ bookkeeping
    def missing(self) -> int:
        return max(0, self.started - self.measured)

    def _check_complete(self) -> None:
        """At exit: every step this process trained must have been recorded, else exit code 3."""
        miss = self.missing()
        if miss > 0:
            print(f"[adamstat] rank {self.rank}: INCOMPLETE: recorded {self.measured} of the {self.started} steps "
                  f"this process started (first {self.first_seen}); exit code 3", flush=True)
            import sys

            sys.stderr.flush()
            os._exit(3)
        elif self.rank == 0:
            print(f"[adamstat] complete: recorded {self.measured} steps from step {self.first_seen}", flush=True)
        if self.trace is not None:
            print(f"[adamstat] rank {self.rank}: trace files written {self.trace_files} ({self.trace.dir})", flush=True)

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(f"[adamstat] {msg}", flush=True)

    def _agree(self, ok: bool, what: str) -> None:
        import torch
        import torch.distributed as dist

        flag = torch.tensor([0.0 if ok else 1.0], device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item() > 0:
            raise RuntimeError(f"adamstat: {what} failed (on this rank: {'no' if ok else 'yes'}; see the tracebacks)")

    # ------------------------------------------------------------------ setup
    def _segments(self):
        """model param -> [(fp32 main shard, start, end, inner optimizer, param group)] owned by this rank."""
        out = collections.defaultdict(list)
        for mo in leaves(self.opt):
            if not hasattr(mo, "shard_fp32_from_float16_groups"):
                raise RuntimeError(f"adamstat needs Megatron's DistributedOptimizer, found {type(mo).__name__}")
            inner = mo.optimizer
            group_of = {id(p): g for g in inner.param_groups for p in g["params"]}
            pairs = []
            for mg, sg in zip(mo.model_float16_groups, mo.shard_fp32_from_float16_groups):
                pairs += list(zip(mg, sg))
            for mg, sg in zip(mo.model_fp32_groups, mo.shard_fp32_groups):
                pairs += list(zip(mg, sg))
            for mp, sp in pairs:
                r = mo._get_model_param_range_map(mp)["param"]
                if sp.numel() and id(sp) in group_of:
                    out[mp].append((sp, r.start, r.end, inner, group_of[id(sp)]))
        return out

    def _setup(self, context) -> None:
        import torch
        import torch.distributed as dist
        from megatron.core import parallel_state as ps

        self.model, self.opt, self.state = context.model, context.optimizer, context.state
        cfg = self.state.cfg
        if len(self.model) != 1 or ps.get_pipeline_model_parallel_world_size() != 1 \
                or ps.get_tensor_model_parallel_world_size() != 1 or ps.get_context_parallel_world_size() != 1:
            raise RuntimeError("adamstat needs TP = PP = CP = 1 and one model chunk")
        if getattr(cfg.ddp, "num_distributed_optimizer_instances", 1) != 1:
            raise RuntimeError("adamstat needs one optimizer instance (GLOBAL_DP=1)")
        if "adam" not in str(cfg.optimizer.optimizer).lower():
            raise RuntimeError(f"adamstat needs the Adam optimizer, found {cfg.optimizer.optimizer}")
        if not cfg.ddp.use_distributed_optimizer:
            raise RuntimeError("adamstat needs the distributed optimizer (ZeRO-1)")
        if getattr(cfg.model, "calculate_per_token_loss", False):
            raise RuntimeError("adamstat: per-token loss normalisation breaks G = mean_r q_r")
        if getattr(cfg.ddp, "reuse_grad_buf_for_mxfp8_param_ag", False):
            raise RuntimeError("adamstat: the gradient buffer is reused for the parameter all-gather")
        self.group = ps.get_data_parallel_group(with_context_parallel=True)
        self.R = dist.get_world_size(group=self.group)
        if self.R != dist.get_world_size():
            raise RuntimeError("adamstat needs data parallelism only")
        self.dp_rank = dist.get_rank(group=self.group)
        o = cfg.optimizer
        self.b1, self.b2, self.eps = float(o.adam_beta1), float(o.adam_beta2), float(o.adam_eps)
        self.clip = float(getattr(o, "clip_grad", 0.0) or 0.0)
        params = [(n, p) for n, p in self.model[0].named_parameters() if p.requires_grad]
        mats = [(n, p) for n, p in params
                if p.dim() == 2 and not getattr(p, "is_embedding_or_output_parameter", False)]
        clean = [re.sub(r"^(module\.)+", "", n) for n, _ in mats]
        dec = [int(x) for c in clean for x in re.findall(r"(?:^|\.)decoder\.layers\.(\d+)\.", c)]
        n_dec = max(dec) + 1 if dec else 0
        self.mats = [{"idx": i, "name": c, "kind": kind_of(c), "module": module_of(c), "layer": layer_of(c, n_dec),
                      "rows": p.shape[0], "cols": p.shape[1], "numel": p.numel(), "p": p}
                     for i, (c, (_, p)) in enumerate(zip(clean, mats))]
        segs = self._segments()
        owned = torch.tensor([sum(e - s for p in segs for _, s, e, _, _ in segs[p])], dtype=torch.float64,
                             device="cuda")
        dist.all_reduce(owned)
        total = sum(p.numel() for _, p in params)
        if int(owned.item()) != total:
            raise RuntimeError(f"optimizer main shards cover {int(owned.item())} of {total} elements")
        self.aseg = [(p, s, e) for _, p in params for _, s, e, _, _ in segs.get(p, ())]
        self.msegs, pos = [], 0
        for m in self.mats:
            for sp, s, e, inner, grp in segs.get(m["p"], ()):
                self.msegs.append((m["idx"], m["p"], sp, s, e, inner, grp, pos))
                pos += e - s
        gdt = self.mats[0]["p"].main_grad.dtype
        dev = torch.device("cuda")
        self.tracker = ShardTracker(pos, gdt, dev)
        self.qoff, off = {}, 0
        for m in self.mats:
            self.qoff[m["idx"]] = off
            off += m["numel"]
        self.q = torch.zeros(off, dtype=gdt, device=dev)
        # wrap the bucket groups that hold the matrices
        where = {id(m["p"]): m for m in self.mats}
        self.bg_mats, seen = {}, collections.Counter()
        for bg in list(self.model[0].bucket_groups) + list(getattr(self.model[0], "expert_parallel_bucket_groups", [])):
            lst = []
            for b in bg.buckets:
                for prm in b.params_list:
                    m = where.get(id(prm))
                    if m is not None:
                        lst.append((m["idx"], self.qoff[m["idx"]], m["numel"], prm))
                        seen[m["idx"]] += 1
            if lst:
                self.bg_mats[id(bg)] = lst
                wrap_bucket_group(bg, self._capture)
        if any(seen[m["idx"]] != 1 for m in self.mats):
            raise RuntimeError("adamstat: a matrix is in no or in several bucket groups")
        # halves: first and second half of the data-parallel ranks
        ranks = dist.get_process_group_ranks(self.group)
        self.half = None
        if self.R >= 2 and self.R % 2 == 0:
            h = self.R // 2
            g1, g2 = dist.new_group(ranks[:h]), dist.new_group(ranks[h:])
            self.half = g1 if self.dp_rank < h else g2
        # top singular triple: matrix j on data-parallel rank j % R; fixed random start blocks
        self.svd_mine, self.svd_start, self.svd_prev = [], {}, {}
        if self.svd:
            gen = torch.Generator(device="cpu").manual_seed(20261215)
            for m in self.mats:
                st = torch.randn(min(m["rows"], m["cols"]), 8, generator=gen, dtype=torch.float64)
                if m["idx"] % self.R == self.dp_rank:
                    self.svd_mine.append(m)
                    self.svd_start[m["idx"]] = st.to(dev)
        kinds = collections.Counter(m["kind"] for m in self.mats)
        self._log(f"setup: {len(params)} params ({total / 1e6:.1f} M), {len(self.mats)} matrices "
                  f"({sum(m['numel'] for m in self.mats) / 1e6:.1f} M; kinds {dict(kinds)}; {n_dec} decoder layers), "
                  f"main shards cover {int(owned.item()) / 1e6:.1f} M (= the param total), {self.R} data-parallel ranks, "
                  f"halves {'on' if self.half is not None else 'off'}, {len(self.bg_mats)} bucket groups wrapped, "
                  f"gradient buffer {str(gdt).replace('torch.', '')}, Adam b1 {self.b1} b2 {self.b2} eps {self.eps} "
                  f"clip {self.clip}, svd {'on' if self.svd else 'off'}; owned matrix elements on rank 0 "
                  f"{pos / 1e6:.1f} M; extra memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated now")
        self._log(selftest(dev))
        if self.trace is not None:
            if self.half is None:
                raise RuntimeError("adamstat trace windows need an even number >= 2 of data-parallel ranks (halves)")
            self._log(f"trace windows {self.trace.windows} -> {self.trace.dir}: halves a (rank 0) and b (rank "
                      f"{self.R // 2}) of {len(self.mats)} matrices, bf16, "
                      f"{2 * 2 * sum(m['numel'] for m in self.mats) / 1e9:.2f} GB per step; Adam moments float32 "
                      f"before the first and after the last step of each window, "
                      f"{2 * 4 * sum(m['numel'] for m in self.mats) / 1e9:.2f} GB per edge (all ranks)")
        if self.rank == 0:
            path = os.path.join(self.out_dir, "adamstat.csv")
            new = not os.path.exists(path)
            f1 = open(path, "a", newline="")
            w1 = csv.DictWriter(f1, fieldnames=ROW_COLS, extrasaction="ignore")
            if new:
                w1.writeheader()
            path = os.path.join(self.out_dir, "steps.csv")
            new = not os.path.exists(path)
            f2 = open(path, "a", newline="")
            w2 = csv.DictWriter(f2, fieldnames=STEP_COLS, extrasaction="ignore")
            if new:
                w2.writeheader()
            self.files = (f1, w1, f2, w2)
        self.ready = True

    # ------------------------------------------------------------------ capture of q_r (backward)
    def _capture(self, bg) -> None:
        if not self.capturing:
            return
        import torch

        cur = torch.cuda.current_stream()
        waited = set()
        for b in bg.buckets:   # CUDA-graph replays may still write the gradients (as start_grad_sync waits)
            for prm in b.params_list:
                ev = getattr(prm, "_cudagraph_wgrad_ready_event", None)
                if ev is not None and id(ev) not in waited:
                    cur.wait_event(ev)
                    waited.add(id(ev))
        with torch.no_grad():
            for i, off, n, p in self.bg_mats[id(bg)]:
                self.q[off:off + n].copy_(p.main_grad.detach().reshape(-1))
                self.capt[i] += 1

    # ------------------------------------------------------------------ callbacks
    def on_train_step_start(self, context) -> None:
        t = context.state.train_state.step + 1
        if self.first_seen is None:
            self.first_seen = t
        self.started += 1
        if not self.ready:
            self._setup(context)
        import torch

        t0 = time.time()
        with torch.no_grad():
            segs = []
            self.lrwd = []
            for _, _, sp, _, _, inner, grp, pos in self.msegs:
                segs.append((pos, sp.detach(), inner.state.get(sp, {}).get("exp_avg")))
                self.lrwd.append((float(grp["lr"]), float(grp.get("weight_decay", 0.0))))
            self.tracker.begin(t, segs)
        if self.trace is not None and self.trace.is_first(t):
            ok = True
            try:
                self._write_moments(t, "pre")
            except Exception:
                ok = False
                logger.error("adamstat trace (moments before step %d) failed on rank %d:\n%s", t, self.rank,
                             traceback.format_exc())
            self._agree(ok, f"trace moments before step {t}")
        self.capt = [0] * len(self.mats)
        self.capturing = True
        self.t_start = time.time() - t0

    def on_train_step_end(self, context) -> None:
        if not self.ready or not self.capturing:
            return
        self.capturing = False
        t = context.state.train_state.step + 1
        ok, fails = True, []
        try:
            fails = self._measure(context, t)
        except Exception:
            ok = False
            logger.error("adamstat step %d failed on rank %d:\n%s", t, self.rank, traceback.format_exc())
        self._agree(ok, f"step {t}")
        if fails:
            raise RuntimeError(f"adamstat step {t}: checks FAILED: " + "; ".join(fails))
        self.measured += 1

    # ------------------------------------------------------------------ measurement
    def _allgather_grads(self) -> None:
        import torch.distributed as dist

        for m in self.model:
            for bg in list(m.bucket_groups) + list(getattr(m, "expert_parallel_bucket_groups", [])):
                if not bg.ddp_config.use_distributed_optimizer:
                    continue
                size = bg.intra_distributed_optimizer_instance_size
                if size == 1:
                    continue
                rank = bg.intra_distributed_optimizer_instance_rank
                for b in bg.buckets:
                    n = b.grad_data.numel() // size
                    local = b.grad_data[rank * n:(rank + 1) * n].clone()
                    dist.all_gather_into_tensor(b.grad_data, local, group=bg.intra_distributed_optimizer_instance_group)

    def _adam_step(self, t: int) -> float:
        """Adam's own step count (bias correction) from the first owned segment's state or group, else t."""
        for _, _, sp, _, _, inner, grp, _ in self.msegs[:1]:
            st = inner.state.get(sp, {})
            for v in (st.get("step"), grp.get("step")):
                if v is not None:
                    return float(v)
        return float(t)

    def _write_moments(self, t: int, when: str) -> None:
        """This rank's owned segments of exp_avg / exp_avg_sq (float32 host copies; None where Adam has no state)."""
        segs, ms, vs = [], [], []
        for i, _, sp, s, e, inner, _, _ in self.msegs:
            st = inner.state.get(sp, {})
            m, v = st.get("exp_avg"), st.get("exp_avg_sq")
            mt = self.mats[i]
            segs.append((mt["name"], s, e, mt["rows"], mt["cols"]))
            ms.append(None if m is None else m.detach().reshape(-1).float().cpu())
            vs.append(None if v is None else v.detach().reshape(-1).float().cpu())
        save_atomic({"step": t, "when": when, "rank": self.rank, "dp_rank": self.dp_rank, "R": self.R,
                     "adam_step": self._adam_step(t), "b1": self.b1, "b2": self.b2, "eps": self.eps,
                     "segs": segs, "exp_avg": ms, "exp_avg_sq": vs}, self.trace.moments_path(t, when, self.rank))
        self.trace_files += 1

    def _write_halves(self, t: int, h, context, ta: float, skipped: bool) -> None:
        """Rank 0 (a) or rank R/2 (b): the half's mean gradient h (float32, flat over the matrices) as bf16 matrices,
        with what a replay of Adam's moments needs (clip factor c as in rows_and_checks)."""
        import torch

        half = 0 if self.dp_rank == 0 else 1
        gn = context.grad_norm
        gn = float(gn) if gn is not None else NAN
        c = min(1.0, self.clip / (gn + 1e-6)) if self.clip > 0 and math.isfinite(gn) else 1.0
        own = {}
        for m in self.mats:
            off, n = self.qoff[m["idx"]], m["numel"]
            own[m["name"]] = h[off:off + n].view(m["rows"], m["cols"]).to(torch.bfloat16).cpu()
        loss = context.loss_dict.get("lm loss") if context.loss_dict else None
        save_atomic({"step": t, "half": half, "rank": self.rank, "dp_rank": self.dp_rank, "R": self.R,
                     "names": [m["name"] for m in self.mats], "kinds": [m["kind"] for m in self.mats],
                     "layers": [m["layer"] for m in self.mats], "shapes": [(m["rows"], m["cols"]) for m in self.mats],
                     "lr": max((x[0] for x in self.lrwd), default=NAN), "wd": max((x[1] for x in self.lrwd), default=NAN),
                     "adam_step": ta, "clip": c, "grad_norm": gn, "clip_grad": self.clip, "skipped": bool(skipped),
                     "b1": self.b1, "b2": self.b2, "eps": self.eps, "loss": float(loss) if loss is not None else NAN,
                     "own": own}, self.trace.halves_path(t, half, self.rank))
        self.trace_files += 1

    def _measure(self, context, t: int) -> list:
        import torch
        import torch.distributed as dist

        tm = time.time()
        P = len(self.mats)
        bad = [m["name"] for m in self.mats if self.capt[m["idx"]] != 1]
        if bad:
            raise RuntimeError(f"q_r captured != 1 times for {len(bad)} matrices (first {bad[0]}: "
                               f"{self.capt[self.mats[0]['idx']]})")
        skipped = bool(context.skipped_iter)
        dev = torch.device("cuda")
        S = torch.zeros(P, len(SHARD), dtype=torch.float64, device=dev)
        F = torch.zeros(P, len(FULL), dtype=torch.float64, device=dev)
        lrwd = torch.zeros(P, 2, dtype=torch.float64)   # host; to the GPU for the all-reduce
        gg_all = torch.zeros(1, dtype=torch.float64, device=dev)
        ta = self._adam_step(t)
        with torch.no_grad():
            for p, s, e in self.aseg:
                g = p.main_grad.view(-1)[s:e]
                gg_all += dot64(g, g)
            for (i, p, sp, s, e, inner, grp, pos), (lr, wd) in zip(self.msegs, self.lrwd):
                st = inner.state.get(sp, {})
                S[i] += self.tracker.segment(t, pos, p.main_grad.view(-1)[s:e], sp.detach(), st.get("exp_avg"),
                                             st.get("exp_avg_sq"), lr, wd, self.b1, self.b2, self.eps, ta)
                lrwd[i, 0], lrwd[i, 1] = lr, wd
            lag_ok = {k: self.tracker.lag_ok(t, k) for k in LAGS}
            prev_ok = self.tracker.prev_ok(t)
            self.tracker.commit(t)
            # whole matrices: G gathered in the buffer, q_r of this rank
            self._allgather_grads()
            for m in self.mats:
                i, off, n = m["idx"], self.qoff[m["idx"]], m["numel"]
                q, G = self.q[off:off + n], m["p"].main_grad.view(-1)
                F[i, 0] = dot64(q, q)
                F[i, 1] = dot64(q, G)
            if self.half is not None:
                h = self.q.float()
                dist.all_reduce(h, group=self.half)
                h.mul_(2.0 / self.R)
                if self.dp_rank in (0, self.R // 2):
                    col = 2 if self.dp_rank == 0 else 4
                    for m in self.mats:
                        i, off, n = m["idx"], self.qoff[m["idx"]], m["numel"]
                        hm = h[off:off + n]
                        F[i, col] = dot64(hm, hm)
                        F[i, col + 1] = dot64(hm, m["p"].main_grad.view(-1))
                if self.trace is not None and self.trace.window(t) is not None and self.dp_rank in (0, self.R // 2):
                    self._write_halves(t, h, context, ta, skipped)
                del h
            if self.trace is not None and self.trace.is_last(t):
                self._write_moments(t, "post")
            tsvd = time.time()
            if self.svd_mine:
                try:
                    for m in self.svd_mine:
                        i = m["idx"]
                        s1sq, u, v = top_triple(m["p"].main_grad.view(m["rows"], m["cols"]), self.svd_start[i])
                        prev = self.svd_prev.get(i)
                        ov = (u @ prev[1]) * (v @ prev[2]) if prev is not None and prev[0] == t - 1 \
                            else torch.tensor(NAN, dtype=torch.float64, device=dev)
                        F[i, 6], F[i, 7], F[i, 8] = s1sq, ov, 1.0
                        self.svd_prev[i] = (t, u, v)
                except Exception:
                    logger.error("adamstat: SVD failed on rank %d (switched off; items 1-5 go on):\n%s", self.rank,
                                 traceback.format_exc())
                    self.svd_mine = []
                    F[:, 6:9] = 0.0
            tsvd = time.time() - tsvd
            buf = torch.cat([S.flatten(), F.flatten(), gg_all])
            dist.all_reduce(buf)
            lrwd = lrwd.to(dev)
            dist.all_reduce(lrwd, op=dist.ReduceOp.MAX)
            buf, lrwd = buf.cpu().tolist(), lrwd.cpu().tolist()
        ns, nf = P * len(SHARD), P * len(FULL)
        Sl = [buf[i * len(SHARD):(i + 1) * len(SHARD)] for i in range(P)]
        Fl = [buf[ns + i * len(FULL):ns + (i + 1) * len(FULL)] for i in range(P)]
        gn = context.grad_norm
        gn = float(gn) if gn is not None else None
        lr_step = max((x[0] for x in self.lrwd), default=0.0)
        lr_step = max(lr_step, max(r[0] for r in lrwd))
        rows, srow, fails = rows_and_checks(t, self.mats, Sl, Fl, buf[ns + nf], lrwd, self.R, lambda k: lag_ok[k],
                                            prev_ok, self.half is not None, gn, self.clip, self.b1, skipped, lr_step)
        loss = context.loss_dict.get("lm loss") if context.loss_dict else None
        secs = time.time() - tm + self.t_start
        srow.update({"lr": lr_step, "wd": max(r[1] for r in lrwd), "adam_step": ta,
                     "loss": float(loss) if loss is not None else NAN, "grad_norm": gn if gn is not None else NAN,
                     "skipped": int(skipped), "secs": secs, "max_mem_GiB": torch.cuda.max_memory_allocated() / 2**30})
        if self.rank == 0:
            f1, w1, f2, w2 = self.files
            for r in rows:
                w1.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})
            w2.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in srow.items()})
            f1.flush()
            f2.flush()
            pv = self.prev if self.prev.get("step") == t - 1 else {}
            lag1 = srow["gl1_mat"] / math.sqrt(srow["gg_mat"] * pv["gg_mat"]) if pv else NAN
            cgm = srow["gm_mat"] / math.sqrt(srow["gg_mat"] * srow["mm_mat"]) if srow["mm_mat"] > 0 else NAN
            ab = srow["gdp_mat"] / pv["gd_mat"] if pv and pv["gd_mat"] != 0 else NAN
            self._log(f"t={t} lr {lr_step:.3e} loss {srow['loss']:.4f}: |G|^2 matrices {srow['gg_mat']:.4e} "
                      f"(all {srow['gg_all']:.4e}; |G| {math.sqrt(srow['gg_all']):.4f} vs Bridge "
                      f"{srow['grad_norm']:.4f}, rel {srow['gn_rel']:.1e}); N/|G|^2 "
                      f"{srow['noise_mat'] / srow['gg_mat']:.3f}; whole lag1 cos {lag1:+.3f}; cos(G,m) {cgm:+.3f}; "
                      f"after/before(t-1) {ab:+.3f}; checks: identity {srow['id_rel']:.1e} (max/matrix "
                      f"{srow['id_rel_max']:.1e}), halves {srow['half_rel']:.1e}, update cos {srow['upd_cos']:.6f} "
                      f"ratio {srow['upd_ratio']:.5f}, m cos {srow['m_cos']:.6f} ratio/c {srow['m_ratio_c']:.5f} "
                      f"(c {srow['clip']:.4f}, Adam step {ta:g}): {'FAIL' if fails else 'PASS'}; svd {srow['svd_n']}/"
                      f"{P} ({tsvd:.2f} s on rank 0); {secs:.2f} s, max mem {srow['max_mem_GiB']:.1f} GiB")
        if self.trace is not None and self.trace.window(t) is not None:
            self._log(f"trace t={t}: halves written (window {self.trace.window(t)}); trace files on rank 0 "
                      f"{self.trace_files}; step {secs:.2f} s")
        self.prev = srow
        return fails
