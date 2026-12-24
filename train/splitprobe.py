"""Two ways of moving the bulk of the cross-datacenter gradient exchange out of the critical window:
measurements inside training (WORKLOG section 30, analysis/2026-12-22-wan-link-model, "Other
dictionary / index splits"). Opt-in: train/pretrain.py --splitprobe <first>:<count> (launch.sh
SPLITPROBE); training itself is unchanged.

Subclass of train/perbin.py's PerBinProbe: same requirements (OPTIMIZER=muon-zero1, GLOBAL_DP >= 2,
GRADSTAT=1, TP = PP = CP = 1), same recording of training's microbatches, same re-evaluation path.

At the end of every iteration t of the window (training stepped theta_{t-1} -> theta_t with the
microbatches B_t, K per rank), the weights are set back to theta_{t-1} and:

* control: B_t is re-evaluated. Its reduced and own gradients must reproduce training's (the smoke
  check of perbin, here on every measured step; else the run stops on all ranks).

* way 1, "bulk before" (snapshot): the first k of the K microbatches are re-evaluated, k in KS. The
  instance's own gradient of that partial batch is the snapshot a datacenter could send while it still
  computes. In the basis of the momentum before the step (completed to n x n), in the codec bench's 8
  rank bins, per part: second moments of the full gradient x, the snapshot e_k and the noise; the bits
  of "one message" (x quantized with the final step sqrt(12) x the bin's full-batch noise rms, B's
  cap); and per snapshot step ratio the bits of the dictionary (e_k quantized with ratio x final
  step), the residual of x against its best per-bin multiple of the decoded snapshot, and the bits of
  the index (that residual at the final step). Quantizer and coders as analysis/2026-12-22-wan-link-
  model/scripts/snapshot_bench.py (subtractive dither; plain coder and 8 dither buckets).

* way 2, "bulk after" (optimistic step): at the end of iteration t - 1 every instance X computed the
  update it could take without waiting for the other instances' bulk,
      G_prov = P_head G + P_bulk G_own,   P_bulk Y = (I - U_h U_h^T) Y (I - V_h V_h^T),
  U_h, V_h = the top HEAD share of the singular directions of the momentum before the step, and its
  provisional weights theta_prov = theta + a (O(N(G_prov)) - O(N(G))), O = Newton-Schulz of the
  Nesterov input, a fitted on the step training took (theta_new - theta_old = a O + b theta_old; the
  residual of the fit is logged and checks that O is recomputed as the optimizer computes it).
  Now B_t is re-evaluated with every instance at its own provisional weights (all other parameters at
  theta_{t-1}). dG = that gradient minus the control's is what the first microbatches of a step would
  carry if they ran before the correction arrived; a share f of the batch gives f dG. Logged per part
  and bin: |dG|^2 against signal and noise; per part: the update error |O(N(G + f dG)) - O(N(G))|^2
  for f in FS against d_noise^2; per step: the loss at the provisional weights.

Each instance measures half of the matrices (matrix j of a rank on instance j % N, as perbin); the
provisional weights are computed for all of them. Files in <dir>: snap_r<rank>.csv (way 1),
prov_r<rank>.csv and provpart_r<rank>.csv (way 2), prep_r<rank>.csv (the provisional steps),
steps.csv (rank 0). Summary: analysis/2026-12-22-wan-link-model/scripts/summarize_probe.py.
The pure functions below are tested by tests/test_splitprobe.py (CPU).
"""
from __future__ import annotations

import csv
import math
import os
import time
import traceback
import zlib

from perbin import SMOKE_TOL, PerBinProbe, basis, find_layer_wise, kind_of, logger, split_parts

CUT_FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)  # the codec bench's bins (xdc_codec_bench.cuts_of)
NB = len(CUT_FRACS) + 1
NU = 8        # dither buckets of the conditioned coder
TABLE = 16    # bits per used symbol of a frequency table
QUINTIC = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
           (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
KS = tuple(int(x) for x in os.environ.get("SPLITPROBE_KS", "16,24,28").split(","))
RATIOS = tuple(float(x) for x in os.environ.get("SPLITPROBE_RATIOS", "0.5,1.0").split(","))
FS = tuple(float(x) for x in os.environ.get("SPLITPROBE_FS", "0.05,0.1,0.25,1.0").split(","))
HEAD_BINS = int(os.environ.get("SPLITPROBE_HEAD_BINS", "4"))  # bins 0 .. HEAD_BINS-1 = the head (4: top 5%)

SNAP_COLS = ["step", "name", "kind", "part", "rows", "cols", "inst", "bin", "values", "k", "ratio",
             "Sxx", "Snn", "See", "Sxe", "step_f", "one_ent_u", "one_tab_u", "one_ent_c", "one_tab_c",
             "d_ent_u", "d_tab_u", "d_ent_c", "d_tab_c", "i_ent_u", "i_tab_u", "i_ent_c", "i_tab_c", "res2", "err2", "coef"]
PROV_COLS = ["step", "name", "kind", "part", "rows", "cols", "inst", "bin", "values", "Sgg", "Snn", "Sdd", "Sdg", "Sdo"]
PART_COLS = ["step", "name", "kind", "part", "rows", "cols", "inst", "O2", "dn2"] + [f"eO2_f{f:g}" for f in FS]
PREP_COLS = ["step", "name", "kind", "part", "rows", "cols", "inst", "head", "a", "b", "resid", "dth2", "del2",
             "O2", "dprov2", "dn2"]
STEP_COLS = ["step", "loss_train", "loss_control", "loss_prov"] + [f"loss_k{k}" for k in KS] + \
            ["ctl_cos", "ctl_ratio", "ctl_own_cos", "gg", "nn", "dd", "dg", "prep_del2", "prep_dth2", "prep_dprov2",
             "prep_dn2", "prep_O2", "prep_resid_max", "parts", "prep_parts", "secs"]


# ---------------------------------------------------------------------------------------- pure functions
def cuts_of(k: int) -> list:
    """Edges of the 8 rank bins of k directions (xdc_codec_bench.cuts_of)."""
    cut = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in CUT_FRACS]
    for i in range(1, len(cut)):
        cut[i] = max(cut[i], cut[i - 1])
    return cut


def coef_bins(m: int, n: int, device=None):
    """Bin of coefficient (i, j) of a wide m x n matrix = bin of min(i, j) (xdc_codec_bench.coef_bins)."""
    import torch

    cut = cuts_of(m)
    rb = torch.empty(m, dtype=torch.long, device=device)
    for b in range(NB):
        rb[cut[b]:cut[b + 1]] = b
    i = torch.arange(m, device=device)[:, None]
    j = torch.arange(n, device=device)[None, :]
    return rb[torch.minimum(i, j)], cut


def ns(x, steps: int = 5):
    """Quintic Newton-Schulz of emerging_optimizers, Frobenius-normalized input (xdc_codec_bench.ns)."""
    import torch

    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    X = torch.nn.functional.normalize(x, p=2, dim=(-2, -1), eps=1e-7)
    for i in range(steps):
        a, b, c = QUINTIC[i % len(QUINTIC)]
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if transpose else X


def wide_basis(M):
    """Wide M (m <= n) -> U (m x m), Vf (n x n, first m columns = the right singular vectors), fp32, singular
    values descending (the bench's thin_svd + full_v: Gram eigh in fp64, QR completion)."""
    import torch

    Md = M.double()
    lam, U = torch.linalg.eigh(Md @ Md.T)
    lam, U = lam.flip(0), U.flip(1)
    s = lam.clamp_min(0).sqrt()
    V = (Md.T @ U) / s.clamp_min(max(float(s[0]) * 1e-12, 1e-300))  # a zero matrix gets an arbitrary basis
    Q, R = torch.linalg.qr(V, mode="complete")
    m = V.shape[1]
    d = torch.sign(torch.diagonal(R)).masked_fill(torch.diagonal(R) == 0, 1.0)
    Q[:, :m] = Q[:, :m] * d
    return U.float(), Q.float()


def make_gen(device, *key):
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(zlib.crc32(repr(key).encode()))
    return g


def dq(x, stepmap, gen):
    """Subtractive dithered uniform quantizer: symbols, dither, decoded values."""
    import torch

    u = torch.rand(x.shape, generator=gen, device=x.device, dtype=x.dtype) - 0.5
    q = torch.round(x / stepmap + u)
    return q, u, (q - u) * stepmap


def bin_dot(x, y, bmap):
    import torch

    return torch.bincount(bmap.flatten(), weights=(x.double() * y.double()).flatten(), minlength=NB)[:NB]


def bin_bits(q, bmap, u=None, force_unique: bool = False):
    """Per bin: empirical entropy of the symbols (bits) and the table cost; one table per bin, or per bin
    and dither bucket if u is given (snapshot_bench.bin_bits)."""
    import torch

    qi = q.long()
    lo = int(qi.min())
    width = int(qi.max()) - lo + 1
    if u is None:
        rows, nrows = bmap, NB
    else:
        rows, nrows = bmap * NU + ((u + 0.5) * NU).long().clamp_(0, NU - 1), NB * NU
    key = (rows * width + (qi - lo)).flatten()
    ent = torch.zeros(nrows, dtype=torch.float64, device=q.device)
    tab = torch.zeros(nrows, dtype=torch.float64, device=q.device)
    if nrows * width <= (1 << 26) and not force_unique:
        cnt = torch.bincount(key, minlength=nrows * width).view(nrows, width).double()
        tot = cnt.sum(1, keepdim=True).clamp_min(1)
        nz = cnt > 0
        ent = torch.where(nz, -cnt * torch.log2(torch.where(nz, cnt, torch.ones_like(cnt)) / tot),
                          torch.zeros_like(cnt)).sum(1)
        tab = TABLE * nz.sum(1).double()
    else:
        kb, c1 = torch.unique(key, return_counts=True)
        r, c1 = kb // width, c1.double()
        tot = torch.zeros(nrows, dtype=torch.float64, device=q.device).index_add_(0, r, c1)
        ent.index_add_(0, r, -c1 * torch.log2(c1 / tot[r]))
        tab.index_add_(0, r, torch.full_like(c1, float(TABLE)))
    if u is not None:
        ent, tab = ent.view(NB, NU).sum(1), tab.view(NB, NU).sum(1)
    return ent, tab


def join_parts(parts, split):
    """Inverse of perbin.split_parts."""
    import torch

    if not split:
        return parts[0]
    cols = parts[0].size(1)
    groups = parts[0].size(0) // split[0]
    return torch.cat([p.reshape(groups, s, cols) for p, s in zip(parts, split)], dim=1).reshape(-1, cols)


def bulk_part(X, U, V, h: int):
    """(I - U_h U_h^T) X (I - V_h V_h^T) for the first h columns of U (m x r) and V (n x r): what is left of X
    outside the L-shape of the top h directions. Any orientation."""
    Uh, Vh = U[:, :h].to(X.dtype), V[:, :h].to(X.dtype)
    Y = X - Uh @ (Uh.T @ X)
    return Y - (Y @ Vh) @ Vh.T


def fit_step(dtheta, O, theta_prev):
    """Least squares dtheta = a O + b theta_prev: (a, b, |residual| / |dtheta|), fp64 sums."""
    oo, ot, tt = (float((x.double() * y.double()).sum()) for x, y in ((O, O), (O, theta_prev), (theta_prev, theta_prev)))
    do, dt, dd = (float((dtheta.double() * y.double()).sum()) for y in (O, theta_prev, dtheta))
    det = oo * tt - ot * ot
    if det <= 1e-30 * max(oo * tt, 1e-300):
        a, b = (do / oo if oo > 0 else 0.0), 0.0
    else:
        a, b = (do * tt - dt * ot) / det, (dt * oo - do * ot) / det
    res2 = dd - 2 * a * do - 2 * b * dt + a * a * oo + 2 * a * b * ot + b * b * tt
    return a, b, math.sqrt(max(res2, 0.0) / dd) if dd > 0 else 0.0


def fill_row(ninst: int, inst: int, shape, value, device):
    """Buffer for the exchange of one parameter over all ranks (world all-reduce, sum): row ``inst`` holds this
    rank's value if it is the parameter's owner in its instance (value not None), zeros otherwise. After the
    sum over all ranks, row i is instance i's value on every rank."""
    import torch

    buf = torch.zeros((ninst,) + tuple(shape), dtype=torch.float32, device=device)
    if value is not None:
        buf[inst] = value.float()
    return buf


def snap_rows(x, noise, snaps, bmap, nvals, ratios, key, device):
    """Way 1 on one part. x: the instance's full gradient, noise: the full-batch noise of the same values
    ((x - mean) / sqrt(N - 1) per value, so E noise^2 = the full batch's noise variance), snaps: {k: the
    instance's gradient of its first k microbatches}; all in the same wide basis. Returns
    (base, {(k, ratio): rec}) with base = (Sxx, Snn, step_f, one_ent_u, one_tab_u, one_ent_c, one_tab_c) and
    rec = (See, Sxe, d_ent_u, d_tab_u, d_ent_c, d_tab_c, i_ent_u, i_tab_u, i_ent_c, i_tab_c, res2, err2, coef),
    every item an NB-long fp64 tensor."""
    import torch

    sxx, snn = bin_dot(x, x, bmap), bin_dot(noise, noise, bmap)
    step_f = (math.sqrt(12.0) * (snn / nvals.clamp_min(1)).sqrt()).clamp_min(1e-30)
    smap = step_f.to(x.dtype)[bmap]
    q, u, _ = dq(x, smap, make_gen(device, "split-one", *key))
    base = (sxx, snn, step_f) + bin_bits(q, bmap) + bin_bits(q, bmap, u)
    del q, u
    out = {}
    for k, e in snaps.items():
        see, sxe = bin_dot(e, e, bmap), bin_dot(x, e, bmap)
        for ratio in ratios:
            q, u, eh = dq(e, smap * ratio, make_gen(device, "split-dict", k, ratio, *key))
            dbits = bin_bits(q, bmap) + bin_bits(q, bmap, u)
            sehe, sxeh = bin_dot(eh, eh, bmap), bin_dot(x, eh, bmap)
            coef = torch.where(sehe > 0, sxeh / sehe.clamp_min(1e-300), torch.zeros_like(sehe))
            pred = coef.to(x.dtype)[bmap] * eh
            r = x - pred
            q, u, rh = dq(r, smap, make_gen(device, "split-idx", k, ratio, *key))
            ibits = bin_bits(q, bmap) + bin_bits(q, bmap, u)
            err = pred + rh - x
            out[(k, ratio)] = (see, sxe) + dbits + ibits + (bin_dot(r, r, bmap), bin_dot(err, err, bmap), coef)
            del q, u, eh, pred, r, rh, err
    return base, out


# ---------------------------------------------------------------------------------------- the probe
class SplitProbe(PerBinProbe):
    DEVICE = "cuda"  # tests/test_splitprobe.py runs the measurement on the CPU with a toy model

    def __init__(self, first: int, count: int, out_dir: str, raw_forward_step) -> None:
        super().__init__(first, count, out_dir, raw_forward_step, smoke=True)
        self.prov = None       # {param index: provisional value in the model's dtype}, from the previous step
        self.prov_step = -1    # the step whose microbatches the provisional weights are for
        self.main_prev = None  # {entry name: the optimizer's master copy after the previous measured step}
        self.main_step = -1

    def _log(self, msg: str) -> None:
        if self.rank == 0:
            print(f"[splitprobe] {msg}", flush=True)

    # ------------------------------------------------------------------ setup
    def _setup(self, context) -> None:
        import torch
        import torch.distributed as dist
        from megatron.core.optimizer import xdc_gradstat

        names = [f"perbin_r{self.rank:03d}.csv"] + (["steps.csv"] if self.rank == 0 else [])
        fresh = [n for n in names if not os.path.exists(os.path.join(self.out_dir, n))]
        super()._setup(context)
        self.file.close()  # perbin's own CSVs are not written by this probe: drop the ones its setup just created
        if self.rank == 0:
            self.sfile.close()
        for name in fresh:
            os.remove(os.path.join(self.out_dir, name))
        rec = xdc_gradstat._Recorder(find_layer_wise(self.opt))
        index = {id(p): i for i, p in enumerate(self.params)}
        self.all_entries = []
        for j, e in enumerate([e for e in rec.entries if e.momentum() is not None]):
            opt = e.torch_optimizer
            group = next(g for g in opt.param_groups if any(p is e.main_param for p in g["params"]))
            split = e.qkv_split_shapes() if e.is_qkv() else None
            nparts = len(split) if split else 1
            if id(e.model_param) not in index:
                raise RuntimeError(f"splitprobe: {e.name}: the entry's model parameter is not in model[0].parameters()")
            self.all_entries.append({"e": e, "mu": float(group["momentum"]), "nesterov": bool(getattr(opt, "nesterov", True)),
                                     "split": split, "pidx": index[id(e.model_param)], "measured": j % self.ninst == self.inst,
                                     "kinds": [kind_of(e.name, p if split else -1, nparts) for p in range(nparts)]})
        self.entries = [x for x in self.all_entries if x["measured"]]
        own = torch.zeros(self.ninst, len(self.params), dtype=torch.float64, device="cuda")
        for x in self.all_entries:
            own[self.inst, x["pidx"]] += 1
        dist.all_reduce(own)
        self.muon_idx = [i for i in range(len(self.params)) if float(own[:, i].sum()) > 0]
        bad = [i for i in self.muon_idx if not bool((own[:, i] == 1).all())]
        if bad or not self.muon_idx:
            raise RuntimeError(f"splitprobe: every Muon matrix needs exactly one owner per instance; {len(self.muon_idx)} "
                               f"matrices, {len(bad)} with another count (first: {own[:, bad[0]].tolist() if bad else None})")
        self._open_files()
        self._log(f"setup: {len(self.muon_idx)} Muon matrices (one owner per instance each); this rank owns "
                  f"{len(self.all_entries)}, measures {len(self.entries)}; KS {KS}, RATIOS {RATIOS}, FS {FS}, head = bins "
                  f"0-{HEAD_BINS - 1}; {self.ninst} instances")

    def _open_files(self) -> None:
        self.files = {}
        for key, cols in (("snap", SNAP_COLS), ("prov", PROV_COLS), ("provpart", PART_COLS), ("prep", PREP_COLS)):
            f = open(os.path.join(self.out_dir, f"{key}_r{self.rank:03d}.csv"), "a", newline="")
            w = csv.writer(f)
            if f.tell() == 0:
                w.writerow(cols)
            self.files[key] = (f, w)
        self.file = self.files["snap"][0]
        if self.rank == 0:
            self.sfile = open(os.path.join(self.out_dir, "steps.csv"), "a", newline="")
            self.swriter = csv.writer(self.sfile)
            if self.sfile.tell() == 0:
                self.swriter.writerow(STEP_COLS)

    # ------------------------------------------------------------------ callbacks
    def on_train_step_start(self, context) -> None:
        t = context.state.train_state.step + 1
        if self.first_seen is None:
            self.first_seen = t
        if not (self.first <= t <= self.last):
            return
        self.recording = []
        self.theta_prev = [p.data.clone() for p in context.model[0].parameters()]

    # ------------------------------------------------------------------ measurement
    def _set(self, values) -> None:
        import torch

        with torch.no_grad():
            for p, q in zip(self.params, values):
                p.data.copy_(q)

    def _measure(self, context, t, A, t0) -> None:
        import torch
        import torch.distributed as dist

        ninst, dev = self.ninst, self.DEVICE
        gn = float(context.grad_norm) if context.grad_norm is not None else float("nan")
        c = min(1.0, self.clip / (gn + 1e-6)) if self.clip > 0 and gn == gn else 1.0
        lt = context.loss_dict.get("lm loss") if context.loss_dict else None
        lt = float(lt) if lt is not None else float("nan")
        do_prep = self.main_prev is not None and self.main_step == t - 1
        glob = torch.zeros(16, dtype=torch.float64, device=dev)
        rmax = torch.zeros(1, dtype=torch.float64, device=dev)
        local, ok = {}, True
        # ---- 1. from training's buffers (before any re-evaluation): N per part, the provisional weights
        try:
            with torch.no_grad():
                for x in self.all_entries:
                    e, mu = x["e"], x["mu"]
                    Gb = e.model_param.main_grad.detach().float()
                    Go = e.own_grad.detach().float()
                    Mp = e.momentum().float()
                    gu = e.main_param.grad
                    gu = gu.float() if gu is not None else Gb * c
                    N = Mp * mu + gu * (1 - mu) if x["nesterov"] else Mp
                    kk = ((1 - mu * mu) if x["nesterov"] else (1 - mu)) * c
                    Mpre = (Mp - (1 - mu) * gu) / mu if mu > 0 else Mp
                    x["kk"] = kk
                    if x["measured"]:
                        x["Gb"], x["Go"] = Gb.clone(), Go.clone()
                        x["N"], x["Mpre"] = split_parts(N, x["split"]), split_parts(Mpre, x["split"])
                    if do_prep:
                        now = e.main_param.data.float()
                        prev = self.main_prev[e.name].float()
                        deltas = []
                        for pi, (Np, Gp, Gop, Mq, th1, th0) in enumerate(zip(*(split_parts(v, x["split"]) for v in
                                                                               (N, Gb, Go, Mpre, now, prev)))):
                            U, _, V = basis(Mq)
                            h = cuts_of(U.shape[1])[HEAD_BINS]
                            Oex = ns(Np)
                            Opr = ns(Np + kk * bulk_part(Gop - Gp, U, V, h))
                            One = ns(Np + kk * (Gop - Gp))
                            a, b, resid = fit_step(th1 - th0, Oex, th0)
                            d = a * (Opr - Oex)
                            deltas.append(d)
                            o2 = float(Oex.double().pow(2).sum())
                            vals = [float((th1 - th0).double().pow(2).sum()), float(d.double().pow(2).sum()), o2,
                                    float((Opr - Oex).double().pow(2).sum()), float((One - Oex).double().pow(2).sum())]
                            glob[7:12] += torch.tensor([vals[1], vals[0], vals[3], vals[4], vals[2]], dtype=torch.float64,
                                                       device=dev)
                            glob[13] += 1
                            rmax[0] = max(float(rmax[0]), resid)
                            self.files["prep"][1].writerow(
                                [t, e.name, x["kinds"][pi], pi if x["split"] else -1, Np.shape[0], Np.shape[1], self.inst, h,
                                 f"{a:.6e}", f"{b:.6e}", f"{resid:.6e}"] + [f"{v:.6e}" for v in vals])
                            del U, V, Oex, Opr, One
                        local[x["pidx"]] = (now + join_parts(deltas, x["split"])).to(e.model_param.dtype)
                        del deltas, now, prev
                    del N, Mp, gu, Mpre, Gb, Go
                self.main_prev = {x["e"].name: x["e"].main_param.data.clone() for x in self.all_entries}
                self.main_step = t
        except Exception:
            ok = False
            logger.error("splitprobe step %d: provisional step failed on rank %d:\n%s", t, self.rank, traceback.format_exc())
        self._agree(ok, f"step {t} provisional step")
        nxt = None
        if do_prep:  # every rank of an instance gets its instance's provisional value of every Muon matrix
            nxt = {}
            for i in self.muon_idx:
                p = self.params[i]
                buf = fill_row(ninst, self.inst, p.shape, local.get(i), dev)
                dist.all_reduce(buf)
                nxt[i] = buf[self.inst].to(p.dtype).clone()
                del buf
            local.clear()
        # ---- 2. re-evaluations at theta_{t-1}: control, partial batches, provisional weights
        with_prov = self.prov is not None and self.prov_step == t
        now = [p.data.clone() for p in self.params]
        self._set(self.theta_prev)
        losses = {}
        try:
            losses["c"] = self._fwdbwd(A)
            sm = torch.zeros(6, dtype=torch.float64, device=dev)
            with torch.no_grad():
                for x in self.entries:
                    e = x["e"]
                    x["Gc"], x["Goc"] = e.model_param.main_grad.detach().float().clone(), e.own_grad.detach().float().clone()
                    a, b, ao, bo = x["Gc"], x["Gb"], x["Goc"], x["Go"]
                    sm += torch.stack([(a * b).sum().double(), (a * a).sum().double(), (b * b).sum().double(),
                                       (ao * bo).sum().double(), (ao * ao).sum().double(), (bo * bo).sum().double()])
                    del x["Gb"], x["Go"]
            dist.all_reduce(sm)
            ctl = (float(sm[0] / (sm[1] * sm[2]).sqrt()), float((sm[1] / sm[2]).sqrt()), float(sm[3] / (sm[4] * sm[5]).sqrt()))
            good = abs(losses["c"] - lt) <= SMOKE_TOL["loss"] and ctl[0] >= SMOKE_TOL["cos"] \
                and abs(ctl[1] - 1) <= SMOKE_TOL["ratio"] and ctl[2] >= SMOKE_TOL["cos"]
            if not good:
                raise RuntimeError(f"splitprobe control failed at step {t}: loss {losses['c']} vs training {lt}, reduced "
                                   f"gradient cos {ctl[0]} norm ratio {ctl[1]}, own gradient cos {ctl[2]}")
            for k in KS:
                if not 0 < k < len(A):
                    raise RuntimeError(f"splitprobe: k = {k} needs 0 < k < {len(A)} microbatches per rank")
                losses[k] = self._fwdbwd(A[:k])
                with torch.no_grad():
                    for x in self.entries:
                        x.setdefault("snap", {})[k] = x["e"].own_grad.detach().float().clone()
            if with_prov:
                with torch.no_grad():
                    for i, v in self.prov.items():
                        self.params[i].data.copy_(v)
                losses["p"] = self._fwdbwd(A)
                with torch.no_grad():
                    for x in self.entries:
                        e = x["e"]
                        x["dG"] = e.model_param.main_grad.detach().float() - x["Gc"]
                        x["dGo"] = e.own_grad.detach().float() - x["Goc"]
        finally:
            self._set(now)
            del now
        # ---- 3. statistics (local)
        ok = True
        try:
            with torch.no_grad():
                for x in self.entries:
                    e = x["e"]
                    mats = {"g": x.pop("Gc"), "x": x.pop("Goc")}
                    mats.update({("e", k): v for k, v in x.pop("snap").items()})
                    if with_prov:
                        mats["d"], mats["do"] = x.pop("dG"), x.pop("dGo")
                    parts = {key: split_parts(v, x["split"]) for key, v in mats.items()}
                    del mats
                    Ns, Mq = x.pop("N"), x.pop("Mpre")
                    for pi in range(len(Ns)):
                        P = {key: v[pi] for key, v in parts.items()}
                        rows_, cols_ = P["g"].shape
                        meta = [t, e.name, x["kinds"][pi], pi if x["split"] else -1, rows_, cols_, self.inst]
                        if with_prov:  # the update of this step with a share f of the batch at provisional weights
                            O = ns(Ns[pi])
                            o2 = float(O.double().pow(2).sum())
                            dn2 = float((ns(Ns[pi] + x["kk"] * (P["x"] - P["g"])) - O).double().pow(2).sum())
                            eo = [float((ns(Ns[pi] + x["kk"] * f * P["d"]) - O).double().pow(2).sum()) for f in FS]
                            self.files["provpart"][1].writerow(meta + [f"{v:.6e}" for v in [o2, dn2] + eo])
                            del O
                        tall = rows_ > cols_
                        W = {key: (v.T if tall else v) for key, v in P.items()}
                        U, Vf = wide_basis(Mq[pi].T if tall else Mq[pi])
                        m, n = W["g"].shape
                        bmap, _ = coef_bins(m, n, U.device)
                        nvals = torch.bincount(bmap.flatten(), minlength=NB)[:NB].double()
                        C = {key: U.T @ v @ Vf for key, v in W.items()}
                        del U, Vf, W, P
                        noise = (C["x"] - C["g"]) / math.sqrt(ninst - 1)
                        base, recs = snap_rows(C["x"], noise, {k: C[("e", k)] for k in KS}, bmap, nvals, RATIOS,
                                               (t, e.name, pi), C["x"].device)
                        base = [v.tolist() for v in base]
                        nv = nvals.tolist()
                        for (k, ratio), rec in recs.items():
                            rec = [v.tolist() for v in rec]
                            for b in range(NB):
                                if nv[b] == 0:
                                    continue
                                self.files["snap"][1].writerow(
                                    meta + [b, int(nv[b]), k, f"{ratio:g}", f"{base[0][b]:.6e}", f"{base[1][b]:.6e}",
                                            f"{rec[0][b]:.6e}", f"{rec[1][b]:.6e}"] + [f"{v[b]:.6e}" for v in base[2:]] +
                                    [f"{v[b]:.6e}" for v in rec[2:]])
                        sgg, snn = bin_dot(C["g"], C["g"], bmap), bin_dot(noise, noise, bmap)
                        glob[0] += sgg.sum()
                        glob[1] += snn.sum()
                        if with_prov:
                            sdd, sdg, sdo = bin_dot(C["d"], C["d"], bmap), bin_dot(C["d"], C["g"], bmap), \
                                bin_dot(C["do"], C["do"], bmap)
                            glob[2] += sdd.sum()
                            glob[3] += sdg.sum()
                            cols5 = [v.tolist() for v in (sgg, snn, sdd, sdg, sdo)]
                            for b in range(NB):
                                if nv[b] == 0:
                                    continue
                                self.files["prov"][1].writerow(meta + [b, int(nv[b])] + [f"{v[b]:.6e}" for v in cols5])
                        glob[12] += 1
                        del C, noise, bmap
                    del parts, Ns, Mq
        except Exception:
            ok = False
            logger.error("splitprobe step %d: statistics failed on rank %d:\n%s", t, self.rank, traceback.format_exc())
        for f, _ in self.files.values():
            f.flush()
        self._agree(ok, f"step {t} statistics")
        dist.all_reduce(glob)
        dist.all_reduce(rmax, op=dist.ReduceOp.MAX)
        self.prov, self.prov_step = (nxt, t + 1) if nxt is not None else (None, -1)
        secs = time.time() - t0
        if self.rank == 0:
            g = [float(v) for v in glob]
            self.swriter.writerow([t, f"{lt:.6f}", f"{losses['c']:.6f}", f"{losses.get('p', float('nan')):.6f}"] +
                                  [f"{losses[k]:.6f}" for k in KS] + [f"{v:.6f}" for v in ctl] +
                                  [f"{v:.6e}" for v in g[0:4] + g[7:12]] + [f"{float(rmax[0]):.6e}", int(g[12]), int(g[13]),
                                                                           f"{secs:.1f}"])
            self.sfile.flush()
            msg = f"step {t}: control loss {losses['c']:.5f} (training {lt:.5f}), reduced gradient cos {ctl[0]:.6f}"
            if with_prov:
                msg += (f"; provisional weights: loss {losses['p']:.5f}, |dG|/|G| {math.sqrt(g[2] / max(g[0], 1e-300)):.4f}, "
                        f"|dG|^2 / noise {g[2] / max(g[1], 1e-300):.4f}")
            if do_prep:
                msg += (f"; next provisional step: |O_prov - O|/|O| {math.sqrt(g[9] / max(g[11], 1e-300)):.4f} "
                        f"(one instance alone: {math.sqrt(g[10] / max(g[11], 1e-300)):.4f}), fit residual max {float(rmax[0]):.4f}")
            self._log(msg + f"; {int(g[12])} parts; {secs:.1f} s")
