"""Noise/signal ratio and step-to-step consistency of the gradient in Muon's hop directions, from the
half-batch gradient traces (both datacenters' own gradients a, b of every Muon matrix, consecutive steps).

GPU part (torch, a job in the container, one process per GPU = one instance-0 rank of the trace):

    SNAP=<snapshot> SPECS="<trace dir>|<stats dir>|6,20;<trace dir>|<stats dir>|60,450" OUT=<dir> \
        TEST=analysis/2026-12-14-signal-consistency/scripts/trace_consistency.py NPROC=4 \
        sbatch --job-name=mbcscs-sigcons --time=00:30:00 --no-requeue tests/run_dion_tests.sbatch

    python3 trace_consistency.py --summarize <OUT> [--csv-dir <dir>]   # login node, numpy

Per window of T consecutive traced steps and Muon matrix part (QKV split as Muon does it), with
G_s = (a_s + b_s)/2 and d_s = (a_s - b_s)/2 (pure noise, same covariance as G's noise):

1. Whole vector. The float64 Gram matrix of [a_1..a_T, b_1..b_T, M_0] (M_0 = momentum saved before the
   window) -> every <G_s, G_s'>, <a_s, b_s>, |d_s|^2 (all lags up to T-1), and the slow component
   (mean of g over a +-K window). The momentum is replayed (M_t = mu M_{t-1} + (1-mu) c_t G_t,
   N_t = mu M_t + (1-mu) c_t G_t, clip c_t from the gradstat statistics; checked against the momentum
   saved after the window) and <a_t, M_{t-1}>, <b_t, M_{t-1}>, |M_{t-1}|^2 are stored.
2. Hop directions. For every reference step t (t >= window start + 1) the SVD N_{t-1} = U S V^T of the
   Nesterov momentum whose orthogonalisation was the update of step t-1 (Muon's step -eta U V^T,
   the monitor's basis), its rank bins (rank 1, to 1, 2, 5, 10, 25, 50, 100 % = the monitor's / perbin's
   bins), and the coefficients c_i(x) = u_i^T x v_i of x = G_s and d_s for s = t-1 .. t+LMAX.
   N_{t-1} does not contain the noise of steps >= t, so every quantity at s >= t is free of
   selection bias. Per (t, kind, bin, k = s - t) the sums over the bin's directions of
       X = c(G_t) c(G_s)   P = c(d_t) c(G_s) (placebo, mean 0)   Q = c(G_s)^2   D = c(d_s)^2
       S = Q - D (signal, unbiased)   L = c(G_s) (sum: <G_s, U V^T> restricted to the bin)
   and per (t, kind, bin) the counts flip (c(G_t) c(G_{t+1}) < 0), up (c(G_t) < 0: the step of t-1 went
   uphill along u_i v_i^T, the monitor's uphill), before_pos (c(G_{t-1}) > 0) and ndir.

Output per process: <OUT>/tc_w<first>_p<proc>.npz.
"""

import glob
import math
import os
import re
import sys
from collections import defaultdict

MU = 0.95
LMAX = 20
KPOS = list(range(-1, LMAX + 1))  # k = s - t
FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)  # = perbin.FRACS / SpectralStepAdapter.FRACS
NB = len(FRACS) + 1
BIN_LABELS = ("r1", "-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
KINDS = ("attn_qkv", "attn_q", "attn_gate", "attn_k", "attn_v", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
QF = ("X", "P", "Q", "D", "S", "L")
CF = ("flip", "up", "before_pos", "ndir")


def bin_edges(r):
    out, lo = [], 0
    for hi in [1] + [max(1, math.ceil(f * r)) for f in FRACS]:
        hi = max(hi, lo)
        out.append((lo, hi))
        lo = hi
    return out


def kind_of(name, part):
    if ".mtp." in name:
        return "mtp"
    for key, k in (("in_proj", "gdn_in"), ("out_proj", "gdn_out"), ("linear_proj", "attn_proj"),
                   ("linear_fc1", "fc1"), ("linear_fc2", "fc2")):
        if key in name:
            return k
    if "linear_qkv" in name:
        return "attn_" + (part or "qkv")
    return None


# ----------------------------------------------------------------------------- GPU part

def gpu_main():
    import numpy as np
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC", "1")))
    dev = f"cuda:{proc}" if torch.cuda.is_available() else "cpu"
    out_dir = os.environ.get("OUT", ".")
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    os.makedirs(out_dir, exist_ok=True)
    f64 = torch.float64

    def basis(N):
        """N: m x k fp32 (m >= k). -> U (m x k), V (k x k) fp32, s (k) fp64, descending; U columns of
        numerically zero singular values are 0 (their coefficients are then 0 and they are not counted)."""
        N64 = N.to(f64)
        w, V = torch.linalg.eigh(N64.T @ N64)
        w, V = w.flip(0), V.flip(1)
        s = w.clamp(min=0).sqrt()
        valid = s > 1e-6 * s[0]
        U = (N64 @ V) / torch.where(valid, s, torch.ones_like(s))
        U = U * valid
        return U.float(), V.float(), s, valid

    def coeffs(X, U, V):
        """X: [n, m, k] fp32 -> [n, k] fp64, c_i = u_i^T X v_i."""
        return ((X @ V) * U).sum(1, dtype=f64)

    # ---- self-test (fails the job before the real data if wrong)
    if proc == 0:
        torch.manual_seed(0)
        m, k = 300, 64
        U0 = torch.linalg.qr(torch.randn(m, k, device=dev, dtype=f64))[0]
        V0 = torch.linalg.qr(torch.randn(k, k, device=dev, dtype=f64))[0]
        s0 = torch.linspace(10, 1, k, device=dev, dtype=f64)
        N = (U0 * s0) @ V0.T
        c0 = torch.randn(k, device=dev, dtype=f64)
        off = torch.randn(m, k, device=dev, dtype=f64)
        off = off - U0 @ torch.diag(torch.diag(U0.T @ off @ V0)) @ V0.T  # remove the diagonal part
        X = (U0 * c0) @ V0.T + off
        U, V, s, valid = basis(N.float())
        c = coeffs(X.float()[None], U, V)[0]
        err_c = float((c - c0).abs().max())
        err_s = float((s - s0).abs().max())
        e = bin_edges(1024)
        ok = err_c < 1e-3 and err_s < 1e-4 and bool(valid.all())
        ok &= e[0] == (0, 1) and e[1] == (1, 11) and e[-1] == (512, 1024) and len(e) == NB
        # Gram identities: <G,G'> and <d,G'> from the a/b Gram
        a = torch.randn(3, 50, device=dev, dtype=f64)
        b = torch.randn(3, 50, device=dev, dtype=f64)
        Gm = torch.cat([a, b]) @ torch.cat([a, b]).T
        T = 3
        GG = (Gm[:T, :T] + Gm[:T, T:] + Gm[T:, :T] + Gm[T:, T:]) / 4
        ok &= float((GG - ((a + b) / 2) @ ((a + b) / 2).T).abs().max()) < 1e-9
        print(f"SELFTEST {'PASS' if ok else 'FAIL'}: coeff err {err_c:.2e}, singular value err {err_s:.2e}, "
              f"bins(1024) {e}", flush=True)
        if not ok:
            sys.exit(1)

    def load_clip(stats_dir):
        clip = {}
        for path in glob.glob(os.path.join(stats_dir, "stats_r*_s*.npz")):
            z = np.load(path)
            fields = [str(f) for f in z["fields"]]
            gc, gg = z["data"][:, :, fields.index("gc")], z["data"][:, :, fields.index("gg")]
            for i, st in enumerate(z["steps"]):
                for j, nme in enumerate(z["names"]):
                    clip[(int(st), str(nme))] = float(np.sqrt(gc[i, j] / gg[i, j])) if gg[i, j] > 0 else 1.0
        return clip

    def pieces(x, qkv):
        if not qkv:
            return [("", x)]
        rows, cols = x.shape
        dim = sum(qkv)
        parts = torch.split(x.view(rows // dim, dim, cols), list(qkv), dim=1)
        labels = ("q", "gate", "k", "v") if len(parts) == 4 else ("q", "k", "v") if len(parts) == 3 else [str(i) for i in range(len(parts))]
        return [(labels[i], p.reshape(-1, cols)) for i, p in enumerate(parts)]

    def oriented(x):
        return x.T if x.shape[0] < x.shape[1] else x

    for spec_str in os.environ["SPECS"].split(";"):
        trace_dir, stats_dir, firsts = spec_str.split("|")
        g_files = defaultdict(dict)
        for path in glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt")):
            st, inst, rk = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r(\d+)", os.path.basename(path)).groups())
            g_files[st][(inst, rk)] = path
        m_files = defaultdict(dict)
        for path in glob.glob(os.path.join(trace_dir, "m_s*_r*.pt")):
            st, rk = (int(x) for x in re.search(r"m_s(\d+)_r(\d+)", os.path.basename(path)).groups())
            m_files[st][rk] = path
        clip = load_clip(stats_dir)
        for first in (int(x) for x in firsts.split(",")):
            end = first
            while end in g_files:
                end += 1
            steps = list(range(first, end))
            T = len(steps)
            assert T >= 2 and first in m_files, f"no window at {first} in {trace_dir}"
            where, meta = {}, {}
            for (inst, rk), path in g_files[first].items():
                f = torch.load(path, map_location="cpu")
                for i, nme in enumerate(f["names"]):
                    where.setdefault(nme, {})[inst] = rk
                    if inst == 0:
                        split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                        meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
                del f
            ranks0 = sorted({w[0] for w in where.values()})
            mine = ranks0[proc::nproc]
            if proc == 0:
                print(f"window {first}-{end - 1} in {os.path.basename(trace_dir)}: {len(where)} matrices, T {T}, "
                      f"instance-0 ranks {ranks0}, qkv split {next((v for v in meta.values() if v), None)}, "
                      f"clip known for {sum(1 for (st, _) in clip if st in steps)} matrix-steps", flush=True)
            J = T  # reference index j = 1 .. T-1 (t = steps[j]); row 0 unused
            acc = np.zeros((J, len(KINDS), NB, len(KPOS), len(QF)))
            cnt = np.zeros((J, len(KINDS), NB, len(CF)))
            grams, pnames, pkinds, pdims, momd, clips = [], [], [], [], [], []
            for rank0 in mine:
                names = sorted(n for n, w in where.items() if w[0] == rank0)
                if max_matrices:
                    names = names[:max_matrices]
                # all steps of this rank's matrices on the GPU (stored dtype, bf16)
                A = defaultdict(list)
                B = defaultdict(list)
                for st in steps:
                    a_all = torch.load(g_files[st][(0, rank0)], map_location="cpu")["own"]
                    b_all = {}
                    for r1 in sorted({where[n][1] for n in names}):
                        b_all.update(torch.load(g_files[st][(1, r1)], map_location="cpu")["own"])
                    for n in names:
                        A[n].append(a_all[n].to(dev))
                        B[n].append(b_all[n].to(dev))
                    del a_all, b_all
                mom = torch.load(m_files[first][rank0], map_location="cpu")["momentum"]
                M0 = {n: mom[n].to(dev).float() for n in names}
                del mom
                saved_end = None
                if end in m_files and rank0 in m_files[end]:
                    saved_end = torch.load(m_files[end][rank0], map_location="cpu")["momentum"]
                rel_num = rel_den = 0.0
                for n in names:
                    cs = [clip.get((st, n), 1.0) for st in steps]
                    M = M0[n].clone()
                    Ns, Mprev = [], []
                    for i in range(T):
                        g = (A[n][i].float() + B[n][i].float()) / 2
                        Mprev.append(M)
                        M = torch.lerp(M, cs[i] * g, 1 - MU)
                        Ns.append(MU * M + (1 - MU) * cs[i] * g)
                    if saved_end is not None:
                        sv = saved_end[n].to(dev).float()
                        rel_num += float(((M - sv) ** 2).sum(dtype=f64))
                        rel_den += float((sv ** 2).sum(dtype=f64))
                    pa = [pieces(A[n][i], meta.get(n)) for i in range(T)]
                    pb = [pieces(B[n][i], meta.get(n)) for i in range(T)]
                    pn = [pieces(Ns[i], meta.get(n)) for i in range(T)]
                    pm = [pieces(Mprev[i], meta.get(n)) for i in range(T)]
                    for q in range(len(pa[0])):
                        part = pa[0][q][0]
                        kd = kind_of(n, part)
                        ki = KINDS.index(kd)
                        xa = torch.stack([oriented(pa[i][q][1]).float() for i in range(T)])  # [T, m, k]
                        xb = torch.stack([oriented(pb[i][q][1]).float() for i in range(T)])
                        mm_, kk_ = xa.shape[1:]
                        # 1. whole-vector Gram [a_1..a_T, b_1..b_T, M_0] and momentum dots
                        vecs = torch.cat([xa.reshape(T, -1), xb.reshape(T, -1),
                                          oriented(pm[0][q][1]).reshape(1, -1).float()]).to(f64)
                        grams.append((vecs @ vecs.T).cpu().numpy())
                        del vecs
                        md = np.zeros((T, 3))
                        for i in range(T):
                            Mp = oriented(pm[i][q][1]).to(f64)
                            md[i] = (float((xa[i].to(f64) * Mp).sum()), float((xb[i].to(f64) * Mp).sum()),
                                     float((Mp * Mp).sum()))
                        momd.append(md)
                        clips.append(np.array(cs))
                        pnames.append(n)
                        pkinds.append(kd)
                        pdims.append((mm_, kk_))
                        # 2. hop directions
                        onehot = torch.zeros(kk_, NB, dtype=f64, device=dev)
                        for bi, (lo, hi) in enumerate(bin_edges(kk_)):
                            onehot[lo:hi, bi] = 1.0
                        xG = (xa + xb) / 2
                        xD = (xa - xb) / 2
                        for j in range(1, T):
                            U, V, s, valid = basis(oriented(pn[j - 1][q][1]).float())
                            s_lo, s_hi = j - 1, min(j + LMAX, T - 1)
                            cG = coeffs(xG[s_lo:s_hi + 1], U, V)  # rows: s = j-1 .. s_hi
                            cD = coeffs(xD[s_lo:s_hi + 1], U, V)
                            ref, refd = cG[1], cD[1]
                            nrow = s_hi - s_lo + 1
                            vals = torch.stack([ref[None] * cG, refd[None] * cG, cG * cG, cD * cD,
                                                cG * cG - cD * cD, cG], dim=-1)  # [nrow, k, 6]
                            sums = torch.einsum("rkf,kb->brf", vals, onehot).cpu().numpy()  # [NB, nrow, 6]
                            acc[j, ki, :, :nrow, :] += sums
                            vf = valid.to(f64)
                            flags = torch.stack([
                                ((ref * cG[2]) < 0).to(f64) * vf if nrow > 2 else torch.zeros_like(vf),
                                (ref < 0).to(f64) * vf, (cG[0] > 0).to(f64) * vf, vf], dim=-1)
                            cnt[j, ki] += (onehot.T @ flags).cpu().numpy()
                            del U, V, cG, cD, vals
                        del xa, xb, xG, xD
                    del Ns, Mprev, pa, pb, pn, pm
                    A.pop(n)
                    B.pop(n)
                    torch.cuda.empty_cache() if dev.startswith("cuda") else None
                msg = (f"window {first}-{end - 1} rank {rank0}: replayed momentum vs saved at {end}: relative error "
                       f"{math.sqrt(rel_num / rel_den):.2e}" if rel_den else f"window {first}-{end - 1} rank {rank0}: no saved momentum at {end}")
                print(f"[p{proc}] {msg}", flush=True)
                del saved_end
            np.savez(os.path.join(out_dir, f"tc_w{first}_p{proc}.npz"), acc=acc, cnt=cnt, steps=np.array(steps),
                     kinds=np.array(KINDS), bins=np.array(BIN_LABELS), kpos=np.array(KPOS), qf=np.array(QF),
                     cf=np.array(CF), grams=np.array(grams), pnames=np.array(pnames), pkinds=np.array(pkinds),
                     pdims=np.array(pdims), momd=np.array(momd), clips=np.array(clips), replay=np.array([msg]))
            print(f"[p{proc}] window {first} written ({len(grams)} parts)", flush=True)
    print(f"[p{proc}] DONE", flush=True)


# ----------------------------------------------------------------------------- summary (login node, numpy)

def whole_stats(Gm, T, momd=None, lmax=LMAX):
    """Pooled whole-vector statistics from a summed Gram [2T+1, 2T+1] of [a_1..a_T, b_1..b_T, M_0]."""
    import numpy as np
    aa, ab, bb = Gm[:T, :T], Gm[:T, T:2 * T], Gm[T:2 * T, T:2 * T]
    GG = (aa + ab + ab.T + bb) / 4                      # <G_i, G_j>
    DG = (aa + ab - ab.T - bb) / 4                      # <d_i, G_j>
    S = np.diag(ab).copy()                              # <a_i, b_i>
    Dn = (np.diag(aa) + np.diag(bb) - 2 * S) / 4        # |d_i|^2
    Q = np.diag(GG).copy()
    o = {"r": Dn.sum() / S.sum(), "T": T}
    o["share"] = o["r"] / (1 + o["r"])
    o["cosGg"] = 1 / math.sqrt(1 + o["r"]) if o["r"] > -1 else float("nan")
    o["closure"] = (S.sum() + Dn.sum()) / Q.sum() - 1
    for k in range(1, min(lmax, T - 1) + 1):
        i = np.arange(T - k)
        num = GG[i, i + k].sum()
        o["wl%d" % k] = num / math.sqrt(Q[i].sum() * Q[i + k].sum())
        den = S[i].sum() * S[i + k].sum()
        o["sl%d" % k] = num / math.sqrt(den) if den > 0 else float("nan")
        o["pl%d" % k] = DG[i, i + k].sum() / math.sqrt(den) if den > 0 else float("nan")
    for K in (2, 5):
        num = den = 0.0
        for c in range(K, T - K):
            w = np.arange(c - K, c + K + 1)
            blk = GG[np.ix_(w, w)]
            num += (blk.sum() - np.trace(blk) + S[w].sum()) / len(w) ** 2
            den += S[c]
        o["slow%d" % K] = num / den if den > 0 else float("nan")
    if momd is not None:
        gm = (momd[:, 0] + momd[:, 1]) / 2
        o["cGM"] = gm.sum() / math.sqrt(Q.sum() * momd[:, 2].sum())
        o["cgM"] = gm.sum() / math.sqrt(S.sum() * momd[:, 2].sum()) if S.sum() > 0 else float("nan")
    _shares(o)
    return o


def _shares(o):
    s1, s2 = o.get("sl1", float("nan")), o.get("sl2", float("nan"))
    o["river"], o["hill"], o["rest"] = (s1 + s2) / 2, (s2 - s1) / 2, 1 - s2
    for k in range(2, LMAX):
        if all(("sl%d" % x) in o for x in (k - 1, k, k + 1)):
            a, b, c = o["sl%d" % (k - 1)], o["sl%d" % k], o["sl%d" % (k + 1)]
            o["smooth%d" % k] = (a + 2 * b + c) / 4
            o["alt%d" % k] = (-1) ** k * (-a + 2 * b - c) / 4


def bin_stats(acc, cnt, T, j_lo=1, j_hi=None):
    """acc [J, NB, KPOS, QF], cnt [J, NB, CF] summed over the kinds of a group -> list of per-bin dicts."""
    import numpy as np
    j_hi = T - 1 if j_hi is None else j_hi
    p0 = KPOS.index(0)
    qi = {f: i for i, f in enumerate(QF)}
    ci = {f: i for i, f in enumerate(CF)}
    out = []
    for b in range(acc.shape[1]):
        o = {}
        js = np.arange(j_lo, j_hi + 1)
        S0 = acc[js, b, p0, qi["S"]]
        D0 = acc[js, b, p0, qi["D"]]
        Q0 = acc[js, b, p0, qi["Q"]]
        nd = cnt[js, b, ci["ndir"]]
        if nd.sum() == 0:
            out.append(None)
            continue
        o["ndir"] = nd.sum() / len(js)
        o["S"], o["D"] = S0.sum(), D0.sum()
        o["r"] = D0.sum() / S0.sum() if S0.sum() > 0 else float("nan")
        o["rho_hop"] = 2 / math.sqrt(o["r"]) if o["r"] > 0 else float("nan")
        o["up"] = cnt[js, b, ci["up"]].sum() / nd.sum()
        o["before_pos"] = cnt[js, b, ci["before_pos"]].sum() / nd.sum()
        has_counts = cnt[js, b, ci["up"]].sum() + cnt[js, b, ci["before_pos"]].sum() > 0
        jf = js[js <= T - 2]
        o["flip"] = cnt[jf, b, ci["flip"]].sum() / cnt[jf, b, ci["ndir"]].sum() if len(jf) else float("nan")
        pm = KPOS.index(-1)
        o["after_before"] = acc[js, b, pm, qi["X"]].sum() / acc[js, b, pm, qi["Q"]].sum()
        o["cos_after"] = acc[js, b, p0, qi["L"]].sum() / math.sqrt(nd.sum() * Q0.sum())
        o["cos_before"] = acc[js, b, pm, qi["L"]].sum() / math.sqrt(nd.sum() * acc[js, b, pm, qi["Q"]].sum())
        if not has_counts:  # pseudo-bins (diag / off-diagonal): no direction counts, no linear sums
            for c in ("up", "before_pos", "flip", "cos_after", "cos_before", "ndir"):
                o[c] = float("nan")
        for k in range(1, LMAX + 1):
            jk = js[js <= T - 1 - k]
            if not len(jk):
                break
            pk = KPOS.index(k)
            X = acc[jk, b, pk, qi["X"]].sum()
            sden = acc[jk, b, p0, qi["S"]].sum() * acc[jk, b, pk, qi["S"]].sum()
            qden = acc[jk, b, p0, qi["Q"]].sum() * acc[jk, b, pk, qi["Q"]].sum()
            o["wl%d" % k] = X / math.sqrt(qden)
            o["sl%d" % k] = X / math.sqrt(sden) if sden > 0 else float("nan")
            o["pl%d" % k] = acc[jk, b, pk, qi["P"]].sum() / math.sqrt(sden) if sden > 0 else float("nan")
        # persistence: share of the bin's signal energy at t still present with the same sign k steps later, along
        # the same (basis-t) directions, X_k / S_0, averaged over 4 consecutive lags (cancels the alternation);
        # retention: energy of G_{t+k} along the basis-t directions, S_k / S_0 (basis turnover)
        for name, ks in (("persist10", range(9, 13)), ("persist18", range(17, 21))):
            vals = []
            for k in ks:
                jk = js[js <= T - 1 - k]
                if len(jk):
                    vals.append(acc[jk, b, KPOS.index(k), qi["X"]].sum() / acc[jk, b, p0, qi["S"]].sum())
            if len(vals) == len(ks):
                o[name] = sum(vals) / len(vals)
        for k in (2, 10):
            jk = js[js <= T - 1 - k]
            if len(jk):
                o["retain%d" % k] = acc[jk, b, KPOS.index(k), qi["S"]].sum() / acc[jk, b, p0, qi["S"]].sum()
        _shares(o)
        out.append(o)
    return out


def whole_acc(Gm, T):
    """[J, KPOS, QF] of the whole vector, in the layout of the bin sums (L = 0)."""
    import numpy as np
    aa, ab, bb = Gm[:T, :T], Gm[:T, T:2 * T], Gm[T:2 * T, T:2 * T]
    GG = (aa + ab + ab.T + bb) / 4
    DG = (aa + ab - ab.T - bb) / 4
    Sd = np.diag(ab)
    Dn = (np.diag(aa) + np.diag(bb) - 2 * Sd) / 4
    out = np.zeros((T, len(KPOS), len(QF)))
    for j in range(1, T):
        for p, k in enumerate(KPOS):
            s_ = j + k
            if s_ > T - 1:
                break
            out[j, p] = (GG[j, s_], DG[j, s_], GG[s_, s_], Dn[s_], Sd[s_], 0.0)
    return out


def pseudo_bins(a_g, Gm, T):
    """acc [J, 3, KPOS, QF] for 'diag' (sum over all bins), 'offdiag' (whole - diag), 'whole'."""
    import numpy as np
    W = whole_acc(Gm, T)
    diag = a_g.sum(1)
    off = W - diag
    off[..., QF.index("L")] = 0.0
    cnt = np.zeros((a_g.shape[0], 3, len(CF)))
    cnt[..., CF.index("ndir")] = 1.0
    return np.stack([diag, off, W], axis=1), cnt


def load_windows(out_dir):
    import numpy as np
    by_w = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(out_dir, "tc_w*_p*.npz"))):
        by_w[int(re.search(r"tc_w(\d+)_p", f).group(1))].append(np.load(f))
    return by_w


def groups_of(kinds_present):
    g = [("all", list(KINDS))]
    g += [(k, [k]) for k in KINDS if k in kinds_present]
    return g


def summarize(out_dir, csv_dir=""):
    import csv
    import numpy as np
    by_w = load_windows(out_dir)
    if not by_w:
        sys.exit("no tc_w*_p*.npz in %s" % out_dir)
    whole_rows, bin_rows = [], []
    nmax = max(len(v) for v in by_w.values())
    for first in sorted(by_w):
        zs = by_w[first]
        if len(zs) < nmax:
            print("window %d: only %d of %d process files, skipped" % (first, len(zs), nmax), file=sys.stderr)
            continue
        steps = [int(x) for x in zs[0]["steps"]]
        T = len(steps)
        acc = sum(z["acc"] for z in zs)
        cnt = sum(z["cnt"] for z in zs)
        grams = np.concatenate([z["grams"] for z in zs])
        pk = [str(x) for z in zs for x in z["pkinds"]]
        momd = np.concatenate([z["momd"] for z in zs])
        for z in zs:
            print("replay:", str(z["replay"][0]), file=sys.stderr)
        segs = [(1, T - 1, "%d-%d" % (steps[0], steps[-1]))]
        if T >= 40:
            h = T // 2
            segs += [(1, h - 1, "%d-%d" % (steps[0], steps[h - 1])), (h, T - 1, "%d-%d" % (steps[h], steps[-1]))]
        for gname, kinds in groups_of(set(pk)):
            sel = [i for i, k in enumerate(pk) if k in kinds]
            if not sel:
                continue
            ow = whole_stats(grams[sel].sum(0), T, momd[sel].sum(0))
            whole_rows.append((first, "%d-%d" % (steps[0], steps[-1]), gname, ow))
            ki = [KINDS.index(k) for k in kinds]
            a_g, c_g = acc[:, ki].sum(1), cnt[:, ki].sum(1)
            pacc, pcnt = pseudo_bins(a_g, grams[sel].sum(0), T)
            for j_lo, j_hi, lab in segs:
                for b, ob in enumerate(bin_stats(a_g, c_g, T, j_lo, j_hi) + bin_stats(pacc, pcnt, T, j_lo, j_hi)):
                    if ob is not None:
                        # share of the window's signal / noise energy (same reference steps) in this bin's diagonal
                        js = np.arange(j_lo, j_hi + 1)
                        Gm = grams[sel].sum(0)
                        S_all = sum(Gm[j, T + j] for j in js)
                        D_all = sum((Gm[j, j] + Gm[T + j, T + j] - 2 * Gm[j, T + j]) / 4 for j in js)
                        ob["sig_share"] = ob["S"] / S_all
                        ob["noise_share_e"] = ob["D"] / D_all
                        bin_rows.append((first, lab, gname, (BIN_LABELS + ("diag", "offdiag", "whole"))[b], ob))
    cols_w = ["r", "share", "cosGg", "wl1", "wl2", "wl5", "wl10", "wl20", "sl1", "sl2", "sl5", "sl10", "sl20",
              "pl1", "pl2", "pl5", "river", "hill", "rest", "slow2", "slow5", "smooth5", "alt5", "smooth10", "alt10",
              "smooth19", "alt19", "cGM", "cgM", "closure"]
    cols_b = ["ndir", "r", "rho_hop", "sig_share", "noise_share_e", "up", "flip", "before_pos", "after_before",
              "cos_before", "cos_after", "wl1", "wl2", "sl1", "sl2", "sl5", "sl10", "sl20", "pl1", "river", "hill",
              "rest", "smooth5", "alt5", "smooth10", "alt10", "persist10", "persist18", "retain2", "retain10"]
    g = lambda o, c: ("%.4g" % o[c]) if c in o and np.isfinite(o[c]) else ""  # noqa: E731
    if csv_dir:
        os.makedirs(csv_dir, exist_ok=True)
        with open(os.path.join(csv_dir, "trace_whole.csv"), "w") as f:
            w = csv.writer(f)
            lagc = ["wl%d" % k for k in range(1, LMAX + 1)] + ["sl%d" % k for k in range(1, LMAX + 1)] + \
                   ["pl%d" % k for k in range(1, LMAX + 1)]
            w.writerow(["first", "window", "group"] + cols_w + lagc)
            for first, lab, gname, o in whole_rows:
                w.writerow([first, lab, gname] + [g(o, c) for c in cols_w + lagc])
        with open(os.path.join(csv_dir, "trace_bins.csv"), "w") as f:
            w = csv.writer(f)
            lagc = ["sl%d" % k for k in range(1, LMAX + 1)] + ["wl%d" % k for k in range(1, LMAX + 1)]
            w.writerow(["first", "window", "group", "bin"] + cols_b + lagc)
            for first, lab, gname, b, o in bin_rows:
                w.writerow([first, lab, gname, b] + [g(o, c) for c in cols_b + lagc])
    f2 = lambda o, c: ("%.2f" % o[c]) if c in o and np.isfinite(o[c]) else ""  # noqa: E731
    f3 = lambda o, c: ("%.3f" % o[c]) if c in o and np.isfinite(o[c]) else ""  # noqa: E731
    print("### Whole model from the traces (all Muon matrix parts)\n")
    print("| window | r | cos(G,g) | whole lag 1/2/5/10/20 | signal lag 1/2/5/10/20 | placebo 1/2/5 | river/hill/rest "
          "| slow ±2 / ±5 | smooth/alt at lag 5, 10 | cos(G,M) / cos(g,M) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for first, lab, gname, o in whole_rows:
        if gname != "all":
            continue
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lab, f3(o, "r"), f2(o, "cosGg"), " / ".join(f2(o, "wl%d" % k) for k in (1, 2, 5, 10, 20)),
            " / ".join(f2(o, "sl%d" % k) for k in (1, 2, 5, 10, 20)), " / ".join(f2(o, "pl%d" % k) for k in (1, 2, 5)),
            " / ".join(f2(o, c) for c in ("river", "hill", "rest")), f2(o, "slow2") + " / " + f2(o, "slow5"),
            " / ".join(f2(o, c) for c in ("smooth5", "alt5", "smooth10", "alt10")), f2(o, "cGM") + " / " + f2(o, "cgM")))
    print("\n### Pivot tables: windows x rank bins (all kinds)")
    print_pivots(bin_rows, "all")
    print("\n### Hop directions (rank bins of N_{t-1}), all kinds\n")
    print("| window | bin | dirs | r | 2/√r | signal share | uphill | flip | after/before | whole lag 1 | signal lag 1 / 2 "
          "/ 5 / 10 | placebo 1 | river / hill / rest |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for first, lab, gname, b, o in bin_rows:
        if gname != "all":
            continue
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lab, b, ("%.0f" % o["ndir"]) if np.isfinite(o["ndir"]) else "", f3(o, "r"), "%.1f" % o["rho_hop"] if np.isfinite(o["rho_hop"]) else "",
            f3(o, "sig_share"), f2(o, "up"), f2(o, "flip"), f2(o, "after_before"), f2(o, "wl1"),
            " / ".join(f2(o, "sl%d" % k) for k in (1, 2, 5, 10)), f2(o, "pl1"),
            " / ".join(f2(o, c) for c in ("river", "hill", "rest"))))


def print_pivots(bin_rows, group="all"):
    """Windows x bins, one table per quantity (all kinds pooled)."""
    import numpy as np
    labels = BIN_LABELS + ("diag", "offdiag", "whole")
    wins = []
    for first, lab, gname, b, o in bin_rows:
        if gname == group and lab not in wins:
            wins.append(lab)
    by = {(lab, b): o for first, lab, gname, b, o in bin_rows if gname == group}
    for col, title, fmt in (("sig_share", "share of the signal energy |g|^2 in the bin's rank-1 directions", "%.3f"),
                            ("r", "noise/signal r in the bin", "%.3f"),
                            ("rho_hop", "2/sqrt(r): hop-equivalent h*eta/sigma (meaningful where the bin hops)", "%.0f"),
                            ("up", "uphill share (c_i(G_t) < 0 along the step of t-1)", "%.2f"),
                            ("sl1", "signal lag-1 cosine", "%.2f"), ("wl1", "whole lag-1 cosine", "%.2f"),
                            ("sl2", "signal lag-2 cosine", "%.2f"),
                            ("hill", "hill share (sl2 - sl1)/2", "%.2f"), ("river", "river share (sl1 + sl2)/2", "%.2f"),
                            ("persist10", "persistent share: X_k/S_0 averaged over lags 9-12", "%.2f"),
                            ("persist18", "persistent share: X_k/S_0 averaged over lags 17-20", "%.2f"),
                            ("retain2", "retention S_2/S_0: signal energy of G_{t+2} along the basis-t directions", "%.2f"),
                            ("retain10", "retention S_10/S_0", "%.2f")):
        print("\n#### %s (%s)\n" % (title, group))
        print("| window | " + " | ".join(labels) + " |")
        print("|---" * (len(labels) + 1) + "|")
        for w in wins:
            cells = []
            for b in labels:
                o = by.get((w, b))
                v = o.get(col, float("nan")) if o else float("nan")
                cells.append(fmt % v if np.isfinite(v) else "")
            print("| %s | " % w + " | ".join(cells) + " |")


def summary_selftest():
    """Synthetic Gram / bin sums with a known structure: river R, period-2 hill H, decorrelated W, noise."""
    import numpy as np
    rng = np.random.RandomState(0)
    T, n = 30, 4000
    R, H, W, sig = 0.2, 0.7, 0.1, 0.5  # energies of the signal parts; noise variance per half (|xi|^2 = 2 sig)
    r_vec = rng.randn(n) * math.sqrt(R / n)
    h_vec = rng.randn(n) * math.sqrt(H / n)
    a, b = [], []
    for t in range(T):
        g = r_vec + (-1) ** t * h_vec + rng.randn(n) * math.sqrt(W / n)
        a.append(g + rng.randn(n) * math.sqrt(2 * sig / n))
        b.append(g + rng.randn(n) * math.sqrt(2 * sig / n))
    X = np.array(a + b + [r_vec])
    o = whole_stats(X @ X.T, T, momd=None)
    exp_r = sig / (R + H + W)  # |d|^2 = (2 sig + 2 sig)/4 = sig
    ok = abs(o["r"] / exp_r - 1) < 0.05 and abs(o["sl1"] - (R - H) / (R + H + W)) < 0.05
    ok &= abs(o["sl2"] - (R + H) / (R + H + W)) < 0.05 and abs(o["hill"] - H) < 0.05 and abs(o["river"] - R) < 0.05
    ok &= abs(o["pl1"]) < 0.05 and abs(o["slow5"] - (R + H / 121 + W / 11)) < 0.02
    print("summary selftest %s: r %.3f (exp %.3f), sl1 %.3f (exp %.3f), sl2 %.3f, river %.3f hill %.3f rest %.3f, "
          "placebo %.3f, slow5 %.3f" % ("PASS" if ok else "FAIL", o["r"], exp_r, o["sl1"], (R - H) / (R + H + W),
                                        o["sl2"], o["river"], o["hill"], o["rest"], o["pl1"], o["slow5"]))
    return ok


if __name__ == "__main__":
    if "--summary-selftest" in sys.argv:
        sys.exit(0 if summary_selftest() else 1)
    elif "--summarize" in sys.argv:
        i = sys.argv.index("--summarize")
        csv_dir = sys.argv[sys.argv.index("--csv-dir") + 1] if "--csv-dir" in sys.argv else ""
        summarize(sys.argv[i + 1], csv_dir)
    else:
        gpu_main()
