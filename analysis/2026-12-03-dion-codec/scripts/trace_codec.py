"""Offline study of Dion's cross-instance traffic on a trace (patch dion/0003, WORKLOG §14).

    python trace_codec.py --trace <dir written by DION_TRACE> --out <dir> [--quant-every 5]

Runs in the container on one GPU (analysis/2026-12-03-dion-codec/scripts/run_trace_codec.sbatch).

The trace holds, per window of consecutive iterations, per traced rank and per traced matrix:
the gradient G_i of every step, the local factors P_i = B_i Q and R_i = B_i^T P in fp32 (before
they are rounded to bf16 and summed), the summed factors as received, and in the window's first
step the momentum M_i and Q. The script replays the matrices of both instances in fp64 and asks
how well a receiver could predict each factor before it is sent, and how many bits the rest needs.

What the receiver holds when instance i sends P_i,t (everything of the steps before, and Q_t):
    prev        P_i,t-1 as it is (same columns)
    prev_rot    P_i,t-1 C - ef: the old frame in the new basis, C = argmin |Q_t-1 C - Q_t|, minus
                the known error-feedback term ef = (1-mu)/N P_t-1 (R_t-1^T Q_t)
    prev_full   as prev_rot, plus what R_i,t-1 says about the directions outside span(Q_t-1):
                B_i,t-1 ~ P P^T B + (1 - P P^T) B Q Q^+  ->  B_i,t-1 Q_t
    key         K_i Q_t: a key frame = the momentum of instance i at the window's first step (or
                the average across instances, whenever the run averaged the momenta), carried
                forward with the shared error-feedback terms. What it cannot know is the gradients
                since the key frame, A_i = sum of g_i
    key_prev    key, plus prev_full applied to the unknown part A_i
    prev_ar     prev_full + alpha x (last step's prediction error, in the new basis), alpha fitted
                per matrix and step (an oracle): is the unpredicted part correlated over steps?
    prev_ar1    the same with the alpha fitted in the step before (what a receiver can compute)
    floor       |g_i,t Q_t|^2 / |P_i,t|^2: this step's own gradient, which no receiver can know
and when it sends R_i,t (also P_i,t of this step and P_t):
    prev, prev_rot   as above with D = P_t-1^T P_t
    cur         Q (Q^T Q)^-1 P_i,t^T P_t: B_i on span(Q_t), known from this step's first message
    cur_prev    cur inside span(Q_t), prev_rot outside
    key, key_cur, key_cur_prev   the key frame for the known part, cur / cur_prev for the rest
    floor       |g_i,t^T P_t|^2 / |R_i,t|^2

Local error feedback ("alt_*"): next to the run's own rule M_i = B_i - (1-mu) P R^T / N (the
summed R, the same term on every instance), every matrix is also replayed with
M_i = B_i - (1-mu) P (B_i^T P)^T (each instance's own R). The sum of the momenta is the same, so
P, Q and the weights are unchanged and the recorded gradients stay valid; but the difference
between the instances now decays inside span(P) instead of growing for ever. alt_cancel_*,
alt_prev_full (P) and alt_cur_prev (R) are the cancellation ratios and the best predictors without
a key frame under that rule. gain_* = sqrt(sum_i |x_i|^2) / |sum_i x_i|: the factor by which a
relative coding error of the local factors grows in their sum.

Consensus on the exchanged subspaces ("cons_*"): after the two exchanges every instance knows the
mean of the momenta on span(Q) (from sum_i B_i Q) and on span(P) (from sum_i B_i^T P), and its own
deviation from it there: F_i = B_i Q - (sum)/N and E_i = B_i^T P - (sum)/N. It removes that
deviation from its momentum,

    M_i = B_i - [P E_i^T + (1 - P P^T) F_i Q^+] - (1-mu) P R^T / N,

which costs no traffic and leaves the sum of the momenta, hence the weights, unchanged (the
deviations sum to zero): a key frame for free, on the part of the buffer that was just sent.
cons_cancel_*, cons_gain_*, cons_prev_full (P) and cons_cur_prev (R) are measured under this rule,
replayed from the window's first momenta.

rho = |x - prediction|^2 / |x|^2 (1 = no better than sending the factor itself). Predictions use
the exact earlier factors (open loop): an upper bound on what a closed-loop codec reaches.

Normalization. ``rho_p`` / ``rho_r`` are relative to the instance's own factor. Because the
instances' factors hold a drift that cancels in the sum, the numbers that matter for a coder are
relative to the SUMMED factor, which is all the optimizer uses: ``rs_p`` / ``rs_r`` =
sum_i |x_i - prediction_i|^2 / |sum_i x_i|^2 ("raw" = nothing predicted = gain^2; "cons_*" under
the consensus rule). All coding errors below are relative to the summed factor as well:
N |decoded - x|^2 / |sum_i x_i|^2 (the instances' errors add up in the sum).

Quantization (every --quant-every steps, instance 0), of the factor itself and of residuals, for
the run's rule ("run/...") and under the consensus rule ("cons/..."):
    bf16                what is sent today
    uniform b bits      2^b levels, clip factor fitted; one scale per matrix / column / row, or
                        "rowcol": a row scale times a column scale (entries are heavy-tailed in
                        both directions)
    entropy             uniform step, no clipping; bits = empirical entropy of the symbols (what an
                        ideal entropy coder needs). Step = delta x the rms of the coded tensor's
                        column ("column") or of the whole tensor ("matrix"), or delta x the rms of
                        the SUMMED factor's column / sqrt(N) ("sumcol"): the summed factor then has
                        an error of delta / sqrt(12) of every column, the same relative precision
                        for every direction however well it was predicted. This is the error of
                        the training runs with DION_QUANT = delta / gain (patch dion/0004)
Errors come with the worst and median column (each column is one direction, and Dion's update
weights all directions equally). ``kurt`` = excess kurtosis of the column-normalized
entries (0 for a Gaussian). ``rho_*_cols``: rho of the best predictor without a key frame for the
columns holding the top 10%, the next 40% and the bottom 50% of the columns by energy.

Writes <out>/steps.jsonl (one line per window, step, matrix) and <out>/quant.jsonl.
"""
import argparse
import collections
import glob
import json
import os
import re
import time

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F64 = torch.float64
BITS = (2, 4, 6, 8, 10)
CLIPS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0)
UNIFORM_TARGETS = ("run/P_raw", "run/P_prev", "run/R_raw", "run/R_cur")   # fixed-length codes: these only
DELTAS = tuple(2.0**-k for k in range(-1, 9))   # 2 ... 1/256


def index(directory):
    files = {}
    for f in glob.glob(os.path.join(directory, "step*_rank*_opt*.pt")):
        m = re.search(r"step(\d+)_rank(\d+)_opt(\d+)\.pt$", f)
        files[(int(m[1]), int(m[2]))] = f
    steps = sorted({s for s, _ in files})
    windows = []
    for s in steps:
        if windows and s == windows[-1][-1] + 1:
            windows[-1].append(s)
        else:
            windows.append([s])
    return files, windows, sorted({r for _, r in files})


def orth(p):
    """Orthonormal columns spanning those of p (fp64): Cholesky QR twice, Householder as fallback."""
    x = p
    for _ in range(2):
        chol, info = torch.linalg.cholesky_ex(x.mT @ x)
        if int(info) != 0:
            return torch.linalg.qr(p, mode="reduced")[0]
        x = torch.linalg.solve_triangular(chol, x.mT, upper=False).mT
    return x


def sq(x):
    return float(x.square().sum())


def rho(x, pred):
    return sq(x - pred) / max(sq(x), 1e-300)


def rel(a, b):
    return (sq(a - b) / max(sq(b), 1e-300)) ** 0.5


def col_stats(err, signal):
    """Worst and median over columns of |err_col|^2 / |signal_col|^2."""
    e = err.square().sum(dim=0) / signal.square().sum(dim=0).clamp(min=1e-300)
    return float(e.max()), float(e.median())


def rowcol_scale(x, iters=3):
    """Row scale a (m x 1) and column scale b (1 x r) with x / (a b) of unit rms in rows and columns."""
    a = torch.ones(x.shape[0], 1, dtype=x.dtype, device=x.device)
    b = x.square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-300)
    for _ in range(iters):
        a = (x / b).square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-300)
        b = (x / a).square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-300)
    return a, b


def kurtosis(x):
    z = x / x.square().mean(dim=0, keepdim=True).sqrt().clamp(min=1e-300)
    return float(z.pow(4).mean() - 3.0)


def cols_by_energy(x, pred):
    """rho of the columns holding the top 10% / next 40% / bottom 50% of the columns by energy."""
    e_sig, e_res = x.square().sum(dim=0), (x - pred).square().sum(dim=0)
    order = torch.argsort(e_sig, descending=True)
    r = order.numel()
    cuts = (0, max(1, r // 10), max(2, r // 2), r)
    return [float(e_res[order[a:b]].sum() / e_sig[order[a:b]].sum().clamp(min=1e-300)) for a, b in zip(cuts, cuts[1:])]


def quantize(x, ssum, tag, n_inst):
    """All coding schemes for tensor x of one instance; errors relative to the summed factor ``ssum``:
    n_inst |decoded - x|^2 / |ssum|^2, total and per column."""
    out, total = [], max(sq(ssum), 1e-300) / n_inst
    col_sig = ssum.square().sum(dim=0).clamp(min=1e-300) / n_inst

    def add(scheme, bits, dec):
        e = (dec - x).square().sum(dim=0) / col_sig
        out.append({"target": tag, "scheme": scheme, "bits": round(float(bits), 4),
                    "err": sq(dec - x) / total, "worst_col": float(e.max()), "median_col": float(e.median())})

    add("bf16", 16, x.float().to(torch.bfloat16).double())
    a, bcol = rowcol_scale(x)
    scales = {"matrix": x.square().mean().sqrt().reshape(1, 1),
              "column": x.square().mean(dim=0, keepdim=True).sqrt(),
              "rowcol": a * bcol}
    for group in ("column", "rowcol") if tag in UNIFORM_TARGETS else ():
        s = scales[group].clamp(min=1e-300)
        for bits in BITS:
            levels, best = 2**bits, None
            for clip in CLIPS:
                step = 2 * clip * s / levels
                dec = (torch.floor(x / step) + 0.5).clamp(-levels / 2 + 0.5, levels / 2 - 0.5) * step
                e = sq(dec - x)
                if best is None or e < best[0]:
                    best = (e, dec)
            add(f"uniform/{group}", bits, best[1])
    # "matrix": one step for the whole tensor = the least total error for the bits, but the weak
    # columns are coded coarsely or not at all. "sumcol": the same relative error for every column
    # of the summed factor.
    steps = {"column": scales["column"], "matrix": scales["matrix"],
             "sumcol": ssum.square().mean(dim=0, keepdim=True).sqrt() / n_inst**0.5}
    for group, s in steps.items():
        s = s.clamp(min=1e-300)
        for delta in DELTAS:
            sym = torch.round(x / (delta * s))
            counts = torch.unique(sym, return_counts=True)[1].double()
            p = counts / counts.sum()
            add(f"entropy/{group}/d{delta:g}", float(-(p * p.log2()).sum()), sym * delta * s)
    return out


class Matrix:
    """Replay of one traced matrix on both instances."""

    def __init__(self, recs, meta):
        self.n_inst = meta["num_instances"]
        self.mu = meta["mu"]
        self.drain = meta["drain"] if meta["drain"] is not None else 1.0 - self.mu
        self.eps = meta["epsilon"]
        self.m = [r["M"].to(DEV, F64) for r in recs]
        self.a = [torch.zeros_like(m) for m in self.m]  # gradients since the key frame
        self.q = recs[0]["Q"].to(DEV, F64)
        self.prev = None
        self.key_age = 0
        self.m_alt = [m.clone() for m in self.m]  # replay with the local error feedback
        self.prev_alt = None
        self.m_cons = [m.clone() for m in self.m]  # replay with the consensus on the exchanged subspaces
        self.prev_cons = None

    def step(self, recs, do_quant):
        g = [torch.zeros_like(self.m[0]) if r["G"] is None else r["G"].to(DEV, F64) for r in recs]
        pl = [r["P_loc"].to(DEV, F64) for r in recs]
        rl = [r["R_loc"].to(DEV, F64) for r in recs]
        psum, rsum = recs[0]["P_sum"].to(DEV).double(), recs[0]["R_sum"].to(DEV).double()
        q, n_inst = self.q, self.n_inst
        row = {}
        # replay check; the run averages the momenta before a checkpoint, which the trace does not see
        b = [m + gi for m, gi in zip(self.m, g)]
        err = max(rel(bi @ q, pi) for bi, pi in zip(b, pl))
        row["averaged"] = 0
        if err > 1e-3 and self.prev is not None:
            mean = sum(self.m) / n_inst
            err2 = max(rel((mean + gi) @ q, pi) for gi, pi in zip(g, pl))
            if err2 < err / 10:
                self.m = [mean.clone() for _ in self.m]
                self.a = [torch.zeros_like(mean) for _ in self.m]  # both sides now hold the same buffer
                self.key_age = 0
                b = [m + gi for m, gi in zip(self.m, g)]
                err, row["averaged"] = err2, 1
                # after the averaging every instance holds the mean: the last frames to predict
                # from are the means of the factors (known from the sums), with no memory of the
                # instances' own prediction errors
                for pv in (self.prev, self.prev_alt, self.prev_cons):
                    if pv is not None:
                        for key in ("pl", "rl"):
                            mean_f = sum(pv[key]) / n_inst
                            pv[key] = [mean_f for _ in pv[key]]
                        pv.pop("e_p", None)
                        pv.pop("alpha", None)
                        for key in ("e", "f"):
                            if key in pv:
                                pv[key] = [torch.zeros_like(t) for t in pv[key]]
        p = orth(psum)
        row["replay_err_p"] = err
        row["replay_err_r"] = max(rel(bi.mT @ p, ri) for bi, ri in zip(b, rl))
        row["key_age"] = self.key_age
        # sizes, cancellation, drift, rounding today
        for name, parts in (("p", pl), ("r", rl), ("b", b)):
            row[f"cancel_{name}"] = sum(sq(x) ** 0.5 for x in parts) / max(sq(sum(parts)) ** 0.5, 1e-300)
            row[f"gain_{name}"] = (sum(sq(x) for x in parts) / max(sq(sum(parts)), 1e-300)) ** 0.5
        row["drift_m"] = (sq(self.m[0] - self.m[1]) / max(sq(self.m[0] + self.m[1]), 1e-300)) ** 0.5 if n_inst == 2 else 0.0
        for name, parts, received in (("p", pl, psum), ("r", rl, rsum)):
            exact = sum(parts)
            rounded = sum(x.float().to(torch.bfloat16).double() for x in parts)
            row[f"bf16_err_{name}"] = rel(rounded, exact)        # rounding of the local factors
            row[f"recv_err_{name}"] = rel(received, exact)       # as received (sum rounded again)
            row[f"bf16_err_local_{name}"] = sum(rel(x.float().to(torch.bfloat16).double(), x) for x in parts) / n_inst
        row["served"] = sq(rsum) / max(sq(sum(b)), 1e-300)

        tot_p, tot_r = max(sq(sum(pl)), 1e-300), max(sq(sum(rl)), 1e-300)
        rs_p, rs_r = collections.defaultdict(float), collections.defaultdict(float)

        def note(dct, rs, tot, key, x, pred):
            e = sq(x - pred)
            dct[key] += e / max(sq(x), 1e-300)
            rs[key] += e / tot

        gram_inv = torch.linalg.inv(q.mT @ q)
        qg = q @ gram_inv                                         # Q (Q^T Q)^-1
        rho_p = {k: 0.0 for k in ("key", "floor")}
        rho_r = {k: 0.0 for k in ("key", "floor", "cur", "key_cur")}
        res = {}
        prev = self.prev
        if prev is not None:
            c = torch.linalg.lstsq(prev["q"], q).solution           # Q_t ~ Q_t-1 C
            d = prev["p"].mT @ p                                    # P_t-1^T P_t
            ef_p = self.drain / n_inst * prev["p"] @ (prev["rsum"].mT @ q)
            ef_r = self.drain / n_inst * prev["rsum"] @ d
            for k in ("prev", "prev_rot", "prev_full", "key_prev"):
                rho_p[k] = 0.0
            if "e_p" in prev:
                rho_p["prev_ar"], row["ar_alpha"] = 0.0, 0.0
            if "alpha" in prev:
                rho_p["prev_ar1"] = 0.0
            for k in ("prev", "prev_rot", "cur_prev", "key_cur_prev"):
                rho_r[k] = 0.0

        def outside_q(y):   # (1 - Pi_Q) y, Pi_Q = projector on span(Q_t)
            return y - qg @ (q.mT @ y)

        e_now, alpha_now = [None] * n_inst, [None] * n_inst
        row["kurt_p"], row["kurt_r"] = kurtosis(pl[0]), kurtosis(rl[0])
        for i in range(n_inst):
            x, k_i = pl[i], self.m[i] - self.a[i]
            xk = k_i @ q
            note(rho_p, rs_p, tot_p, "key", x, xk)
            rho_p["floor"] += sq(g[i] @ q) / max(sq(x), 1e-300)
            rs_p["floor"] += sq(g[i] @ q) / tot_p
            rs_p["raw"] += sq(x) / tot_p
            best_p = xk
            if prev is not None:
                pp = prev["p"]
                old = prev["pl"][i] @ c
                note(rho_p, rs_p, tot_p, "prev", x, prev["pl"][i])
                note(rho_p, rs_p, tot_p, "prev_rot", x, old - ef_p)
                full = pp @ (prev["rl"][i].mT @ q) + old - pp @ (pp.mT @ old) - ef_p
                note(rho_p, rs_p, tot_p, "prev_full", x, full)
                e_now[i] = x - full
                if "e_p" in prev:
                    e_old = prev["e_p"][i] @ c
                    alpha = float((e_old * e_now[i]).sum() / e_old.square().sum().clamp(min=1e-300))
                    note(rho_p, rs_p, tot_p, "prev_ar", x, full + alpha * e_old)
                    row["ar_alpha"] += alpha / n_inst
                    alpha_now[i] = alpha
                    if "alpha" in prev:
                        ar1 = full + prev["alpha"][i] * e_old
                        note(rho_p, rs_p, tot_p, "prev_ar1", x, ar1)
                        if i == 0:
                            res["run/P_ar1"] = (x - ar1, sum(pl))
                if i == 0:
                    row["rho_p_cols"] = cols_by_energy(x, full)
                a_q = self.a[i] @ prev["q"] @ c                    # A_i on the old right subspace, new basis
                key_prev = xk + pp @ ((self.a[i].mT @ pp).mT @ q) + a_q - pp @ (pp.mT @ a_q)
                note(rho_p, rs_p, tot_p, "key_prev", x, key_prev)
                best_p = key_prev
                if i == 0:
                    res["run/P_prev"] = (x - full, sum(pl))
                    res["run/P_key"] = (x - best_p, sum(pl))
            if i == 0:
                res["run/P_raw"] = (x, sum(pl))

            y = rl[i]
            yk = k_i.mT @ p
            cur = qg @ (x.mT @ p)
            key_cur = yk + qg @ ((x - xk).mT @ p)
            note(rho_r, rs_r, tot_r, "key", y, yk)
            rho_r["floor"] += sq(g[i].mT @ p) / max(sq(y), 1e-300)
            rs_r["floor"] += sq(g[i].mT @ p) / tot_r
            rs_r["raw"] += sq(y) / tot_r
            note(rho_r, rs_r, tot_r, "cur", y, cur)
            note(rho_r, rs_r, tot_r, "key_cur", y, key_cur)
            best_r, best_r_nokey = key_cur, cur
            if prev is not None:
                old = prev["rl"][i] @ d - ef_r
                note(rho_r, rs_r, tot_r, "prev", y, prev["rl"][i])
                note(rho_r, rs_r, tot_r, "prev_rot", y, old)
                best_r_nokey = cur + outside_q(old)
                note(rho_r, rs_r, tot_r, "cur_prev", y, best_r_nokey)
                if i == 0:
                    row["rho_r_cols"] = cols_by_energy(y, best_r_nokey)
                best_r = key_cur + outside_q((self.a[i].mT @ prev["p"]) @ d)
                note(rho_r, rs_r, tot_r, "key_cur_prev", y, best_r)
                if i == 0:
                    res["run/R_cur"] = (y - best_r_nokey, sum(rl))
                    res["run/R_key"] = (y - best_r, sum(rl))
            if i == 0:
                res["run/R_raw"] = (y, sum(rl))
        row["rho_p"] = {k: v / n_inst for k, v in rho_p.items()}
        row["rho_r"] = {k: v / n_inst for k, v in rho_r.items()}

        # the same step with the local error feedback (module docstring)
        if row["averaged"]:
            mean_alt = sum(self.m_alt) / n_inst
            self.m_alt = [mean_alt.clone() for _ in self.m_alt]
        b_alt = [m + gi for m, gi in zip(self.m_alt, g)]
        pl_alt = [bi @ q for bi in b_alt]
        rl_alt = [bi.mT @ p for bi in b_alt]
        row["alt_sum_err_p"] = rel(sum(pl_alt), sum(pl))
        for name, parts in (("p", pl_alt), ("r", rl_alt), ("b", b_alt)):
            row[f"alt_cancel_{name}"] = sum(sq(x) ** 0.5 for x in parts) / max(sq(sum(parts)) ** 0.5, 1e-300)
            row[f"alt_gain_{name}"] = (sum(sq(x) for x in parts) / max(sq(sum(parts)), 1e-300)) ** 0.5
        if n_inst == 2:
            row["alt_drift_m"] = (sq(self.m_alt[0] - self.m_alt[1]) / max(sq(self.m_alt[0] + self.m_alt[1]), 1e-300)) ** 0.5
        row["rho_p"]["alt_floor"] = sum(sq(g[i] @ q) / max(sq(pl_alt[i]), 1e-300) for i in range(n_inst)) / n_inst
        if self.prev_alt is not None and prev is not None:
            pp, rp, rr = prev["p"], 0.0, 0.0
            for i in range(n_inst):
                old = self.prev_alt["pl"][i] @ c
                full = (1 - self.drain) * pp @ (self.prev_alt["rl"][i].mT @ q) + old - pp @ (pp.mT @ old)
                rp += rho(pl_alt[i], full)
                cur = qg @ (pl_alt[i].mT @ p)
                rr += rho(rl_alt[i], cur + outside_q((1 - self.drain) * self.prev_alt["rl"][i] @ d))
            row["rho_p"]["alt_prev_full"] = rp / n_inst
            row["rho_r"]["alt_cur_prev"] = rr / n_inst
        self.m_alt = [b_alt[i] - self.drain * p @ rl_alt[i].mT for i in range(n_inst)]
        self.prev_alt = {"pl": pl_alt, "rl": rl_alt}

        # the same step with the consensus on the exchanged subspaces (module docstring)
        if row["averaged"]:
            mean_c = sum(self.m_cons) / n_inst
            self.m_cons = [mean_c.clone() for _ in self.m_cons]
        b_c = [m + gi for m, gi in zip(self.m_cons, g)]
        pl_c = [bi @ q for bi in b_c]
        rl_c = [bi.mT @ p for bi in b_c]
        p_mean, r_mean = sum(pl_c) / n_inst, sum(rl_c) / n_inst
        row["cons_sum_err_p"] = rel(sum(pl_c), sum(pl))
        for name, parts in (("p", pl_c), ("r", rl_c), ("b", b_c)):
            row[f"cons_cancel_{name}"] = sum(sq(x) ** 0.5 for x in parts) / max(sq(sum(parts)) ** 0.5, 1e-300)
            row[f"cons_gain_{name}"] = (sum(sq(x) for x in parts) / max(sq(sum(parts)), 1e-300)) ** 0.5
        if n_inst == 2:
            row["cons_drift_m"] = (sq(self.m_cons[0] - self.m_cons[1]) / max(sq(self.m_cons[0] + self.m_cons[1]), 1e-300)) ** 0.5
        row["rho_p"]["cons_floor"] = sum(sq(g[i] @ q) / max(sq(pl_c[i]), 1e-300) for i in range(n_inst)) / n_inst
        if self.prev_cons is not None and prev is not None:
            pp, pc, rp, rr = prev["p"], self.prev_cons, 0.0, 0.0
            for i in range(n_inst):
                # what the receiver knows was taken out of M_i after the previous step, applied to Q_t / P_t
                f_c = pc["f"][i] @ c
                sub_q = pp @ (pc["e"][i].mT @ q) + f_c - pp @ (pp.mT @ f_c) + ef_p
                old = pc["pl"][i] @ c
                full = pp @ (pc["rl"][i].mT @ q) + old - pp @ (pp.mT @ old) - sub_q
                rp += rho(pl_c[i], full)
                rs_p["cons_prev_full"] += sq(pl_c[i] - full) / tot_p
                cur = qg @ (pl_c[i].mT @ p)
                pred_r = cur + outside_q((pc["rl"][i] - pc["e"][i]) @ d - ef_r)
                rr += rho(rl_c[i], pred_r)
                rs_r["cons_cur_prev"] += sq(rl_c[i] - pred_r) / tot_r
                if i == 0:
                    res["cons/P_prev"] = (pl_c[i] - full, sum(pl_c))
                    res["cons/R_cur"] = (rl_c[i] - pred_r, sum(rl_c))
            row["rho_p"]["cons_prev_full"] = rp / n_inst
            row["rho_r"]["cons_cur_prev"] = rr / n_inst
        for i in range(n_inst):
            rs_p["cons_raw"] += sq(pl_c[i]) / tot_p
            rs_r["cons_raw"] += sq(rl_c[i]) / tot_r
        res["cons/P_raw"], res["cons/R_raw"] = (pl_c[0], sum(pl_c)), (rl_c[0], sum(rl_c))
        e_c = [ri - r_mean for ri in rl_c]
        f_c_now = [pi - p_mean for pi in pl_c]
        for i in range(n_inst):
            right = f_c_now[i] @ (gram_inv @ q.mT)                # F_i Q^+
            self.m_cons[i] = b_c[i] - p @ e_c[i].mT - (right - p @ (p.mT @ right)) - self.drain / n_inst * p @ sum(rl_c).mT
        self.prev_cons = {"pl": pl_c, "rl": rl_c, "e": e_c, "f": f_c_now}

        # the step itself (as dion.py: received sums, bf16)
        for i in range(n_inst):
            self.m[i] = b[i] - self.drain / n_inst * p @ rsum.mT
            self.a[i] = self.a[i] + g[i]
        norms = rsum.norm(dim=0, keepdim=True)
        self.prev = {"p": p, "q": q, "pl": pl, "rl": rl, "rsum": rsum}
        if e_now[0] is not None:
            self.prev["e_p"] = e_now
        if alpha_now[0] is not None:
            self.prev["alpha"] = alpha_now
        if "run/P_prev" in res:
            row["kurt_p_res"], row["kurt_r_res"] = kurtosis(res["run/P_prev"][0]), kurtosis(res["run/R_cur"][0])
        row["rs_p"], row["rs_r"] = dict(rs_p), dict(rs_r)
        quant = []
        if do_quant:
            for tag, (x, ssum) in res.items():
                quant += quantize(x, ssum, tag, n_inst)
        self.q = torch.where(norms > self.eps, rsum / (norms + self.eps), q)
        self.key_age += 1
        return row, quant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant-every", type=int, default=5)
    ap.add_argument("--windows", default="", help="comma-separated window numbers (0-based); default all")
    ap.add_argument("--max-steps", type=int, default=0, help="per window (0 = all)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files, windows, ranks = index(args.trace)
    print(f"trace {args.trace}: ranks {ranks}, windows {[(w[0], w[-1]) for w in windows]}, device {DEV}", flush=True)
    pick = [int(x) for x in args.windows.split(",")] if args.windows else range(len(windows))
    torch.set_grad_enabled(False)
    f_steps = open(os.path.join(args.out, "steps.jsonl"), "a")
    f_quant = open(os.path.join(args.out, "quant.jsonl"), "a")
    for w in pick:
        steps = windows[w][: args.max_steps] if args.max_steps else windows[w]
        mats, peers = {}, {}
        t0 = time.time()
        for n_step, step in enumerate(steps):
            data = {r: torch.load(files[(step, r)], map_location="cpu") for r in ranks if (step, r) in files}
            if not peers:
                for r, dct in data.items():
                    peers.setdefault(dct["meta"]["peer_id"], {})[dct["meta"]["instance"]] = r
                print(f"window {w}: steps {steps[0]}-{steps[-1]}, peers {peers}", flush=True)
            for peer, by_inst in sorted(peers.items()):
                order = [by_inst[i] for i in sorted(by_inst)]
                meta = data[order[0]]["meta"]
                for j in range(len(data[order[0]]["matrices"])):
                    recs = [data[r]["matrices"][j] for r in order]
                    if n_step == 0:
                        assert "M" in recs[0], f"window {w} does not start with the buffers (step {step})"
                        mats[(peer, j)] = Matrix(recs, meta)
                    row, quant = mats[(peer, j)].step(recs, args.quant_every > 0 and n_step % args.quant_every == 0)
                    ident = {"window": w, "first": steps[0], "step": step, "peer": peer, "matrix": j,
                             "pos": recs[0]["pos"], "shape": list(recs[0]["shape"]), "r": recs[0]["r"],
                             "lr": recs[0]["lr"], "grad_dtype": str(recs[0]["G"].dtype) if recs[0]["G"] is not None else None}
                    f_steps.write(json.dumps({**ident, **row}) + "\n")
                    for qrow in quant:
                        f_quant.write(json.dumps({**ident, "key_age": row["key_age"], **qrow}) + "\n")
            f_steps.flush()
            f_quant.flush()
            if n_step % 10 == 0:
                print(f"  window {w} step {step}: {time.time() - t0:.0f} s", flush=True)
            del data
    print("done", flush=True)


if __name__ == "__main__":
    main()
