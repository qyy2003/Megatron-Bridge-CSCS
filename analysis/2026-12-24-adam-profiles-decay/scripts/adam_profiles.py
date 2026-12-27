"""D1: per-bin profiles of AdamW (energy, noise share, relative gain, persistence) from ADAMSTAT trace windows,
AdamW beside Muon (analysis/2026-12-24-adam-profiles-decay/README.md, "D1 analysis" and "D1 analysis script").

Usage
  run (torch; one process per GPU; a Slurm job, scripts/adam_profiles.sbatch):
      python -B adam_profiles.py run --trace-dir <dir> --window <first>:<steps> --out <dir> --proc <i> --nproc <N>
          [--src <code snapshot whose train/adamstat.py wrote the traces>] [--lmax 12] [--qkv-split 1024,1024,256,256]
  selftest (torch, seconds; the job runs it first): python -B adam_profiles.py selftest [--src <snapshot>]
  merge (pure Python, any node; after all N processes of the window have finished):
      python3.11 -B adam_profiles.py merge --window <first>:<steps> --out <dir> --nproc <N> [--lags 9,10,11,12]
          [--muon-csv analysis/2026-12-24-benches/data/e3_profiles.csv]
  Output in <dir>: raw_w<first>-<last>_p<i>.csv (one row per step, part and bin), meta_w<first>-<last>_p<i>.json,
  profiles_w<first>-<last>.csv (one row per matrix kind and rank bin, Muon columns where a file has them) and
  profiles_w<first>-<last>.md (the four tables, AdamW beside Muon, checks, per-step data, timing).

Refuses (exit 2, "REFUSED: ...", nothing written) a window whose files are incomplete: halves a (i0) and b (i1) of
every step first .. first+steps-1 (exactly one file each), pre moments at `first` of every rank and post moments at
`last` of every rank (adamstat.read_moments raises on missing ranks or segments; --no-post accepts a sub-window
without post moments and then skips the replay check), a step / half / name set / shape that does not match, or an
Adam step count that does not advance by one per non-skipped step. merge refuses unless every process wrote its
files and the rows cover every (step, part, bin) of the window exactly once.

Definitions (step t of the window, part p; the conventions of the Muon side, README "D1 analysis"):
  a, b       half-batch mean gradients (data-parallel ranks 0-1 and 2-3), bf16 in the trace, fp64 here;
             G = (a + b) / 2, d = (a - b) / 2 (pure noise, same covariance as G's noise); c = clip factor of step t.
  m, v       Adam's moments, replayed in float32 from the pre moments with adamstat.adam_moments(G32, c) (as
             trace_check.py; skipped steps leave them unchanged) and checked against the post moments at the end
             (thresholds of trace_check.py: pooled relative error < 1e-2 for m and v, per matrix < 5e-2).
  parts      the 101 matrices, with QKV (decoder and MTP) split as Muon does it: per query group (q, gate, k, v) =
             --qkv-split rows, labels q, gate, k, v (trace_consistency.py / xdc_codec_bench.py `pieces`). Kinds as
             analysis/2026-12-24-benches/scripts/profiles_kind.py: attn_q, attn_gate, attn_k, attn_v, attn_proj, gdn_in,
             gdn_out, fc1, fc2, mtp (every MTP matrix, eh_proj included); "all" pools them. Each part is oriented
             wide (m <= n; transposed if needed; nothing below depends on the orientation).
  basis      SVD of the first moment m_{t-1} of the part (AdamW's analogue of Muon's N_{t-1}); fp64, as the bench's
             thin_svd: eigh of M M^T -> U (m x m), s; V = M^T U / s, orthonormalised by QR. V is completed to n x n
             only implicitly (the complement's energy per row i is |u_i^T X|^2 - sum_j<m (u_i^T X v_j)^2).
  bins       rank 1, to 1%, 1-2, 2-5, 5-10, 10-25, 25-50, 50-100% of m. Energy, noise and gain use the bench's
             cuts (xdc_codec_bench.cuts_of: round(f m)); persistence uses the trace script's edges
             (trace_consistency.bin_edges: ceil(f m)). They differ by at most one direction at a cut.
  energy     L-shaped bins of the full basis: coefficient (i, j) of U^T X V_full is in the bin of min(i, j)
             (complement columns j >= m: the bin of row i). E_b(X) = sum of the squared coefficients in bin b.
             energy share (pooled over the parts and steps of a kind, as profiles_kind.py) =
             sum (E_b(a) + E_b(b)) / 2 / sum over bins of the same (the bench: GX2 = the mean of both halves).
  noise      noise share = sum E_b(d) / sum (E_b(a) + E_b(b)) / 2 (the bench's noise2 / GX2; G_X - G = +-d).
  gain       perturbation: dG = white Gaussian on bin b's coefficients (square L-shape and complement, nothing
             elsewhere), scaled to |dG|^2 = E_b(d_t) exactly (the bin's noise energy at step t: the bench's
             noise level, amp = nu_b / rms). u(G) = m_hat / (sqrt(v_hat) + eps) after step t from m_{t-1}, v_{t-1}
             and c G (fp64; adamstat.adam_direction's formula, bias correction with the trace's Adam step), the
             perturbation entering both moments as c dG. du_s = u(G + s dG) - u(G) for s = 1 and s = 1/2.
             gain_s = (|du_s| / |u|) / (s |dG| / |G|) per part and step; per kind and bin the median over parts and
             non-skipped steps (as profiles_kind.py: median over (part, eval step)). Linear response: gain_1/2 =
             gain_1 and |du_1 - 2 du_1/2| / |du_1| = 0.
  persist    the estimator of analysis/2026-12-14-signal-consistency §5 on the rank-1 directions u_i v_i^T of the
             basis of step t: c_i(X) = u_i^T X v_i; S_0(t) = sum_i [c_i(G_t)^2 - c_i(d_t)^2],
             X_k(t) = sum_i c_i(G_t) c_i(G_{t+k}) over the bin's directions; per lag k
             sum_{t: t+k <= last} X_k / sum_{same t} S_0 (pooled over parts), persist = mean over --lags (default
             9..12 = persist10); empty unless every lag has a reference step. Reference steps t = first .. last
             (AdamW's m_{first-1} is in the trace; Muon's first reference step was first + 1).
Muon numbers are read, not recomputed: --muon-csv (analysis/2026-12-24-benches/data/e3_profiles.csv, written by
profiles_kind.py): energy, noise share, relative gain from its rows source=bench (the 2026-12-09 bench, job 5578136;
window w = eval steps w .. w+3) when those 4 steps lie inside the AdamW window; persist10 from its rows source=traces
(trace_bins.csv of job 5631716, §5) when the trace window equals first-last. Otherwise the Muon cells stay empty.
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import re
import resource
import statistics
import sys
import time
import zlib

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
NB = len(BINS)
KINDS = ("all", "attn_q", "attn_gate", "attn_k", "attn_v", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
QKV_LABELS = ("q", "gate", "k", "v")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MUON_CSV = os.path.join(REPO, "analysis", "2026-12-24-benches", "data", "e3_profiles.csv")
BENCH_EVALS = 4  # the bench's window w = eval steps w .. w+3 (data/raw/bins_e<w>_p*.csv)
TOL_REPLAY = (1e-2, 5e-2)  # trace_check.py: pooled, per matrix
RAW = ["t", "name", "piece", "kind", "m", "n", "bin", "ndirs", "nvals", "pdirs", "skipped", "c",
       "Ea", "Eb", "Ed", "a2", "b2", "d2", "G2", "u2", "dG2", "du2_1", "du2_h", "lin2", "gain_1", "gain_h", "S0"]


class Refused(Exception):
    pass


# ----------------------------------------------------------------------------- pure helpers (no torch)

def cuts_bench(k):
    """xdc_codec_bench.cuts_of: [0, 1, round(f k) ...], made non-decreasing."""
    cut = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in FRACS]
    for i in range(1, len(cut)):
        cut[i] = max(cut[i], cut[i - 1])
    return cut


def cuts_trace(k):
    """trace_consistency.bin_edges as a cut list: [0, 1, ceil(f k) ...]."""
    cut, lo = [0], 0
    for hi in [1] + [max(1, math.ceil(f * k)) for f in FRACS]:
        hi = max(hi, lo)
        cut.append(hi)
        lo = hi
    return cut


def nvals_of(m, n, cut, b):
    lo, hi = cut[b], cut[b + 1]
    return (m - lo) ** 2 - (m - hi) ** 2 + (hi - lo) * (n - m)


def parse_window(s):
    first, steps = (int(x) for x in s.split(":"))
    if first < 2 or steps < 1:
        raise SystemExit(f"bad window {s}: need first >= 2 (basis m_(first-1) != 0) and steps >= 1")
    return first, steps, first + steps - 1


def part_kind(kind, label):
    if kind == "mtp":
        return "mtp"
    if label:
        return "attn_" + label
    return kind


def piece_specs(name, kind, rows, cols, split):
    """[(label, part kind, m, n)] of a matrix; QKV split per query group as Muon; oriented wide."""
    if "linear_qkv" in name:
        dim = sum(split)
        if rows % dim or len(split) != len(QKV_LABELS):
            raise Refused(f"{name}: {rows} rows cannot be split per group into {split}")
        shapes = [(label, rows // dim * s, cols) for label, s in zip(QKV_LABELS, split)]
    else:
        shapes = [("", rows, cols)]
    return [(label, part_kind(kind, label), min(r, c), max(r, c)) for label, r, c in shapes]


def assign(names, numel, nproc):
    """Greedy balance by size: {name: proc}."""
    load, out = [0] * nproc, {}
    for nme in sorted(names, key=lambda x: (-numel[x], x)):
        p = min(range(nproc), key=lambda i: (load[i], i))
        out[nme] = p
        load[p] += numel[nme]
    return out


def tag(first, last):
    return f"w{first}-{last}"


# ----------------------------------------------------------------------------- torch part

def load_adamstat(src):
    sys.path.insert(0, os.path.join(src, "train"))
    import adamstat  # noqa: E402
    return adamstat


def thin_basis(M):
    """Wide M (m <= n), fp64 -> U (m x m), s (m), V (n x m), s descending (xdc_codec_bench.thin_svd)."""
    import torch

    lam, U = torch.linalg.eigh(M @ M.T)
    lam, U = lam.flip(0), U.flip(1)
    s = lam.clamp_min(0).sqrt()
    if not float(s[0]) > 0:
        raise Refused("first moment m_(t-1) of a part is zero: no basis")
    V = (M.T @ U) / s.clamp_min(float(s[0]) * 1e-12)
    Q, R = torch.linalg.qr(V)
    dg = torch.diagonal(R)
    V = Q * torch.sign(dg).masked_fill(dg == 0, 1.0)
    return U, s, V


def lbin_energy(Y, C, cut):
    """Y = U^T X (m x n), C = Y V (m x m) -> tensor [NB]: energy of X's coefficients in each L-shaped bin
    (square part by min(i, j), complement columns by row)."""
    import torch

    P = C * C
    comp = (Y * Y).sum(1) - P.sum(1)
    T = torch.stack([P[k:, k:].sum() for k in cut])  # T(k) = sum_{i, j >= k}; T(m) = 0
    out = []
    for b in range(NB):
        lo, hi = cut[b], cut[b + 1]
        out.append(T[b] - T[b + 1] + comp[lo:hi].sum())
    return torch.stack(out)


def bin_perturbation(U, V, lo, hi, gen):
    """White Gaussian E (m x n) whose coefficients in the full basis (U, V completed) are iid N(0, 1) on the
    L-shaped bin [lo, hi) (square part with lo <= min(i, j) < hi, complement columns of rows lo .. hi-1) and 0
    elsewhere. The complement part uses W (I - V V^T) for W iid: its coordinates W V_perp are iid."""
    import torch

    m, n = U.shape[0], V.shape[0]
    i = torch.arange(m, device=U.device)
    mn = torch.minimum(i[:, None], i[None, :])
    Z = torch.randn(m, m, generator=gen, device=U.device, dtype=U.dtype) * ((mn >= lo) & (mn < hi))
    E = U @ (Z @ V.T)
    if n > m and hi > lo:
        W = torch.randn(hi - lo, n, generator=gen, device=U.device, dtype=U.dtype)
        W = W - (W @ V) @ V.T
        E = E + U[:, lo:hi] @ W
    return E


def adam_u64(m_prev, v_prev, G, c, b1, b2, ta, eps):
    """u = m_hat / (sqrt(v_hat) + eps) after one step on c G (adamstat.adam_moments + adam_direction, fp64)."""
    g = G * c
    m = m_prev * b1 + g * (1 - b1)
    v = v_prev * b2 + g * g * (1 - b2)
    return (m / (1 - b1 ** ta)) / ((v / (1 - b2 ** ta)).sqrt() + eps)


def seed_of(t, name, label):
    return zlib.crc32(f"{t}|{name}|{label}".encode())


class Piece:
    """State of one part over the window: replayed moments (fp32, oriented), ring of bases for persistence, rows."""

    def __init__(self, name, label, kind, m32, v32, lmax, last):
        self.name, self.label, self.kind = name, label, kind
        self.m32, self.v32 = m32, v32
        self.m, self.n = m32.shape
        self.cutB, self.cutT = cuts_bench(self.m), cuts_trace(self.m)
        self.lmax, self.last = lmax, last
        self.ring = collections.OrderedDict()  # t -> (U, V, cG_t)
        self.rows = {}  # t -> list of NB dicts
        self.emax = 0.0  # max |sum_b E_b(X) - |X|^2| / |X|^2 over steps and X in (a, b, d)

    def step(self, t, a, b, inf, A):
        import torch

        f64 = torch.float64
        a32, b32 = a.float(), b.float()
        G32 = (a32 + b32) / 2
        a64, b64 = a.to(f64), b.to(f64)
        G, d = (a64 + b64) / 2, (a64 - b64) / 2
        U, s, V = thin_basis(self.m32.to(f64))
        Ya, Yb = U.T @ a64, U.T @ b64
        Ca, Cb = Ya @ V, Yb @ V
        Yd, Cd = (Ya - Yb) / 2, (Ca - Cb) / 2
        E = torch.stack([lbin_energy(Ya, Ca, self.cutB), lbin_energy(Yb, Cb, self.cutB), lbin_energy(Yd, Cd, self.cutB)])
        tot = torch.stack([(a64 * a64).sum(), (b64 * b64).sum(), (d * d).sum(), (G * G).sum()])
        # gain
        c, skipped = float(inf["clip"]), bool(inf["skipped"])
        gains = [[math.nan] * 6 for _ in range(NB)]  # u2, dG2, du2_1, du2_h, lin2 (+ spare)
        Ed = E[2].tolist()
        if not skipped:
            mp, vp = self.m32.to(f64), self.v32.to(f64)
            args = (c, inf["b1"], inf["b2"], inf["adam_step"], inf["eps"])
            u = adam_u64(mp, vp, G, *args)
            u2 = (u * u).sum()
            gen = torch.Generator(device=a.device)
            gen.manual_seed(seed_of(t, self.name, self.label))
            for bi in range(NB):
                lo, hi = self.cutB[bi], self.cutB[bi + 1]
                if nvals_of(self.m, self.n, self.cutB, bi) == 0 or not Ed[bi] > 0:
                    continue
                P = bin_perturbation(U, V, lo, hi, gen)
                P = P * (math.sqrt(Ed[bi]) / float(P.norm()))
                du1 = adam_u64(mp, vp, G + P, *args) - u
                duh = adam_u64(mp, vp, G + 0.5 * P, *args) - u
                r = torch.stack([u2, (P * P).sum(), (du1 * du1).sum(), (duh * duh).sum(),
                                 ((du1 - 2 * duh) ** 2).sum()]).tolist()
                gains[bi] = r + [math.nan]
                del P, du1, duh
            del u, mp, vp
        # persistence: rank-1 coefficients in this step's basis, then lagged products with earlier bases
        cG = (torch.diagonal(Ca) + torch.diagonal(Cb)) / 2
        cd = (torch.diagonal(Ca) - torch.diagonal(Cb)) / 2
        s0 = cG * cG - cd * cd
        S0 = torch.stack([s0[self.cutT[bi]:self.cutT[bi + 1]].sum() for bi in range(NB)]).tolist()
        for k in range(1, self.lmax + 1):
            t0 = t - k
            if t0 not in self.ring:
                continue
            U0, V0, cG0 = self.ring[t0]
            ck = ((U0.T @ G) * V0.T).sum(1)
            x = cG0 * ck
            X = torch.stack([x[self.cutT[bi]:self.cutT[bi + 1]].sum() for bi in range(NB)]).tolist()
            for bi in range(NB):
                self.rows[t0][bi][f"X_{k}"] = X[bi]
        if self.lmax > 0 and t < self.last:
            self.ring[t] = (U, V, cG)
            while self.ring and next(iter(self.ring)) < t - self.lmax + 1:
                self.ring.popitem(last=False)
        # rows
        Ea, Eb, Ed = E.tolist()
        a2, b2, d2, G2 = tot.tolist()
        for x, nx in ((Ea, a2), (Eb, b2), (Ed, d2)):
            if nx > 0:
                self.emax = max(self.emax, abs(sum(x) - nx) / nx)
        rows = []
        for bi in range(NB):
            u2, dG2, du1, duh, lin2, _ = gains[bi]
            g1 = math.sqrt(du1 / u2) / math.sqrt(dG2 / G2) if du1 == du1 and u2 > 0 and dG2 > 0 else math.nan
            gh = math.sqrt(duh / u2) / (0.5 * math.sqrt(dG2 / G2)) if duh == duh and u2 > 0 and dG2 > 0 else math.nan
            rows.append({"t": t, "name": self.name, "piece": self.label, "kind": self.kind, "m": self.m, "n": self.n,
                         "bin": bi, "ndirs": self.cutB[bi + 1] - self.cutB[bi],
                         "nvals": nvals_of(self.m, self.n, self.cutB, bi), "pdirs": self.cutT[bi + 1] - self.cutT[bi],
                         "skipped": int(skipped), "c": c, "Ea": Ea[bi], "Eb": Eb[bi], "Ed": Ed[bi], "a2": a2, "b2": b2,
                         "d2": d2, "G2": G2, "u2": u2, "dG2": dG2, "du2_1": du1, "du2_h": duh, "lin2": lin2,
                         "gain_1": g1, "gain_h": gh, "S0": S0[bi]})
        self.rows[t] = rows
        # replay (float32, as trace_check.py)
        if not skipped:
            self.m32, self.v32 = A.adam_moments(self.m32, self.v32, G32, c, inf["b1"], inf["b2"])


def check_files(td, first, last, need_post):
    """{t: (path a, path b)}; raises Refused on a missing or duplicated halves file or missing moments."""
    out, problems = {}, []
    for t in range(first, last + 1):
        pa = sorted(glob.glob(os.path.join(td, f"g_s{t:06d}_i0_r*.pt")))
        pb = sorted(glob.glob(os.path.join(td, f"g_s{t:06d}_i1_r*.pt")))
        if len(pa) != 1 or len(pb) != 1:
            problems.append(f"step {t}: halves a {len(pa)} file(s), b {len(pb)} file(s)")
        else:
            out[t] = (pa[0], pb[0])
    for step, when, needed in ((first, "pre", True), (last, "post", need_post)):
        if needed and not glob.glob(os.path.join(td, f"mv_s{step:06d}_{when}_r*.pt")):
            problems.append(f"no {when} moments mv_s{step:06d}_{when}_r*.pt")
    if problems:
        raise Refused(f"window {first}-{last} in {td}: " + "; ".join(problems))
    return out


def check_halves(files, pre, post, first, last):
    """Metadata of the halves against each other and the moments; per-step info. Raises Refused."""
    names = set(pre)
    shapes = {k: tuple(x[0].shape) for k, x in pre.items()}
    info, prev, consts = {}, None, None
    for t in range(first, last + 1):
        fa, fb = files[t]
        for f, half in ((fa, 0), (fb, 1)):
            if int(f["step"]) != t or int(f["half"]) != half:
                raise Refused(f"halves file of step {t} half {half} holds step {f['step']} half {f['half']}")
            if set(f["names"]) != names or set(f["own"]) != names:
                raise Refused(f"step {t} half {half}: matrix set differs from the moments' ({len(f['names'])} vs "
                              f"{len(names)})")
            for nme, shp in zip(f["names"], f["shapes"]):
                if tuple(shp) != shapes[nme] or tuple(f["own"][nme].shape) != shapes[nme]:
                    raise Refused(f"step {t} half {half}: {nme} shape {shp} vs moments {shapes[nme]}")
        if post is not None and set(post) != names:
            raise Refused("post moments hold another matrix set than the pre moments")
        k = (fa["b1"], fa["b2"], fa["eps"])
        if consts is None:
            consts = k
        if k != consts or (fb["b1"], fb["b2"], fb["eps"]) != consts:
            raise Refused(f"step {t}: b1/b2/eps change inside the window")
        for key in ("clip", "adam_step", "skipped", "lr"):
            if fa[key] != fb[key] and not (fa[key] != fa[key] and fb[key] != fb[key]):
                raise Refused(f"step {t}: halves a and b disagree on {key}: {fa[key]} vs {fb[key]}")
        ta, sk = float(fa["adam_step"]), bool(fa["skipped"])
        if prev is not None and ta != prev + (0 if sk else 1):
            raise Refused(f"step {t}: Adam step {ta} after {prev} (skipped {sk}): the window is not contiguous")
        if not (0 < float(fa["clip"]) <= 1.0):
            raise Refused(f"step {t}: clip factor {fa['clip']}")
        prev = ta
        info[t] = {"clip": float(fa["clip"]), "adam_step": ta, "skipped": sk, "lr": float(fa["lr"]),
                   "wd": float(fa["wd"]), "loss": float(fa["loss"]), "grad_norm": float(fa["grad_norm"]),
                   "b1": float(fa["b1"]), "b2": float(fa["b2"]), "eps": float(fa["eps"])}
    return info, [(n, f) for n, f in zip(files[first][0]["names"], files[first][0]["kinds"])]


def cmd_run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    A = load_adamstat(a.src)
    first, steps, last = parse_window(a.window)
    dev = torch.device(a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    split = [int(x) for x in a.qkv_split.split(",")]
    os.makedirs(a.out, exist_ok=True)
    T0 = time.time()
    try:
        paths = check_files(a.trace_dir, first, last, not a.no_post)
        pre = A.read_moments(a.trace_dir, first, "pre")
        post = None if a.no_post else A.read_moments(a.trace_dir, last, "post")
        files = {t: (torch.load(pa, map_location="cpu", mmap=True), torch.load(pb, map_location="cpu", mmap=True))
                 for t, (pa, pb) in paths.items()}
        info, nk = check_halves(files, pre, post, first, last)
        allp = []
        for nme, knd in nk:
            r, c = pre[nme][0].shape
            allp += [(nme, lab) for lab, _, _, _ in piece_specs(nme, knd, r, c, split)]
    except (Refused, RuntimeError, FileNotFoundError) as e:
        print(f"REFUSED: {e}", flush=True)
        sys.exit(2)
    t_load = time.time() - T0
    numel = {nme: pre[nme][0].numel() for nme, _ in nk}
    owner = assign([x for x, _ in nk], numel, a.nproc)
    mine = [(nme, knd) for nme, knd in nk if owner[nme] == a.proc]
    if a.max_matrices:
        mine = mine[:a.max_matrices]
    print(f"[p{a.proc}] window {first}-{last}: {len(nk)} matrices, {len(allp)} parts; mine {len(mine)} matrices "
          f"({sum(numel[x] for x, _ in mine) / 1e6:.1f} M elements) on {dev}; files checked and opened in "
          f"{t_load:.1f} s", flush=True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    rows, replay, done, emax = [], {}, [], 0.0
    t_io = t_comp = 0.0
    for im, (nme, knd) in enumerate(mine):
        tm = time.time()
        r, c = pre[nme][0].shape
        specs = piece_specs(nme, knd, r, c, split)

        def pieces(x, specs=specs):
            if len(specs) > 1:
                dim = sum(split)
                parts = torch.split(x.view(x.shape[0] // dim, dim, x.shape[1]), split, dim=1)
                xs = [p.reshape(-1, x.shape[1]) for p in parts]
            else:
                xs = [x]
            return [y.T.contiguous() if y.shape[0] > y.shape[1] else y.contiguous() for y in xs]

        ms, vs = pieces(pre[nme][0].to(dev)), pieces(pre[nme][1].to(dev))
        P = [Piece(nme, lab, pk, m32, v32, a.lmax, last) for (lab, pk, _, _), m32, v32 in zip(specs, ms, vs)]
        for t in range(first, last + 1):
            ti = time.time()
            xa = files[t][0]["own"][nme].to(dev)
            xb = files[t][1]["own"][nme].to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            tc = time.time()
            t_io += tc - ti
            for p, ya, yb in zip(P, pieces(xa), pieces(xb)):
                p.step(t, ya, yb, info[t], A)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_comp += time.time() - tc
        dm = nm = dv = nv = 0.0
        if post is not None:
            for p, Mp, Vp in zip(P, pieces(post[nme][0].to(dev)), pieces(post[nme][1].to(dev))):
                dm += float(((p.m32 - Mp).double() ** 2).sum())
                nm += float((Mp.double() ** 2).sum())
                dv += float(((p.v32 - Vp).double() ** 2).sum())
                nv += float((Vp.double() ** 2).sum())
        replay[nme] = [dm, nm, dv, nv]
        for p in P:
            for t in sorted(p.rows):
                rows += p.rows[t]
            done.append([nme, p.label])
            emax = max(emax, p.emax)
        del P, ms, vs
        print(f"[p{a.proc}] {im + 1}/{len(mine)} {nme} {tuple(pre[nme][0].shape)} {len(specs)} part(s): "
              f"{time.time() - tm:.1f} s", flush=True)
    lagcols = [f"X_{k}" for k in range(1, a.lmax + 1)]
    fn = os.path.join(a.out, f"raw_{tag(first, last)}_p{a.proc}.csv")
    with open(fn + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RAW + lagcols, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
    os.replace(fn + ".tmp", fn)
    meta = {"window": [first, steps, last], "proc": a.proc, "nproc": a.nproc, "trace_dir": a.trace_dir, "src": a.src,
            "device": str(dev), "torch": torch.__version__, "lmax": a.lmax, "qkv_split": split,
            "max_matrices": a.max_matrices, "all_parts": allp, "done": done, "replay": replay,
            "post_checked": post is not None, "energy_sum_max_rel": emax,
            "steps": {str(t): v for t, v in info.items()},
            "time": {"total": time.time() - T0, "load": t_load, "io": t_io, "compute": t_comp},
            "gpu_max_mem_GiB": (torch.cuda.max_memory_allocated(dev) / 2 ** 30) if dev.type == "cuda" else None,
            "host_maxrss_GiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}
    with open(os.path.join(a.out, f"meta_{tag(first, last)}_p{a.proc}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[p{a.proc}] done: {len(rows)} rows, {time.time() - T0:.1f} s (load {t_load:.1f}, io {t_io:.1f}, "
          f"compute {t_comp:.1f}); gpu max {meta['gpu_max_mem_GiB']} GiB, host maxrss "
          f"{meta['host_maxrss_GiB']:.1f} GiB; energy sums max rel dev {emax:.2e}", flush=True)


# ----------------------------------------------------------------------------- merge (pure Python)

def fl(x):
    return float(x) if x not in ("", None) else math.nan


def muon_numbers(path, first, last):
    """{(quantity, kind, bin index): value}, plus a description of the sources used."""
    out, src = {}, []
    if not path or not os.path.exists(path):
        return out, [f"no Muon file ({path})"], []
    rel = os.path.relpath(path, REPO)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    bench_w = sorted({r["window"] for r in rows if r["source"] == "bench"
                      and first <= int(r["window"]) and int(r["window"]) + BENCH_EVALS - 1 <= last}, key=int)
    tw = f"{first}-{last}"
    for r in rows:
        if r["bin"] not in BINS:
            continue
        bi = BINS.index(r["bin"])
        if r["source"] == "bench" and bench_w and r["window"] == bench_w[0]:
            for q, col in (("energy", "energy"), ("noise", "noise_share"), ("gain", "rel_gain")):
                out[(q, r["kind"], bi)] = fl(r[col])
        if r["source"] == "traces" and r["window"] == tw:
            out[("persist", r["kind"], bi)] = fl(r["persist10"])
    if bench_w:
        w = int(bench_w[0])
        src.append(f"energy, noise share, relative gain: `{rel}`, rows source=bench window {w} (the 2026-12-09 bench, "
                   f"job 5578136, eval steps {w}-{w + BENCH_EVALS - 1}; columns energy, noise_share, rel_gain)")
    else:
        src.append(f"energy, noise share, relative gain: no bench window of `{rel}` inside {first}-{last}: Muon cells empty")
    if any(k[0] == "persist" for k in out):
        src.append(f"persistence: `{rel}`, rows source=traces window {tw} (trace_bins.csv of job 5631716, "
                   f"analysis/2026-12-14-signal-consistency §5; column persist10 = lags 9-12)")
    else:
        src.append(f"persistence: no trace window {tw} in `{rel}`: Muon cells empty")
    return out, src, ([int(bench_w[0]) + i for i in range(BENCH_EVALS)] if bench_w else [])


def aggregate(rows, kinds, lags, lmax, steps_sel=None):
    """{(kind, bin): {...}} pooled as profiles_kind.py / trace_consistency.py."""
    acc = collections.defaultdict(lambda: collections.defaultdict(float))
    gl = collections.defaultdict(lambda: collections.defaultdict(list))
    parts = collections.defaultdict(set)
    for r in rows:
        if steps_sel is not None and r["t"] not in steps_sel:
            continue
        for k in ("all", r["kind"]):
            if k not in kinds:
                continue
            x = acc[(k, r["bin"])]
            parts[k].add((r["name"], r["piece"]))
            gx = (r["Ea"] + r["Eb"]) / 2
            x["GX2"] += gx
            x["noise2"] += r["Ed"]
            x["nvals"] += r["nvals"]
            if r["gain_1"] == r["gain_1"]:
                gl[(k, r["bin"])]["g1"].append(r["gain_1"])
                gl[(k, r["bin"])]["gh"].append(r["gain_h"])
                gl[(k, r["bin"])]["gr"].append(r["gain_h"] / r["gain_1"])
                x["lin2"] += r["lin2"]
                x["du2_1"] += r["du2_1"]
            for j in range(1, lmax + 1):
                v = r.get(f"X_{j}", math.nan)
                if v == v:
                    x[f"X{j}"] += v
                    x[f"S{j}"] += r["S0"]
    out = {}
    for k in kinds:
        tot = sum(acc[(k, b)]["GX2"] for b in range(NB))
        for b in range(NB):
            x = acc[(k, b)]
            if x["nvals"] == 0:
                continue
            o = {"energy": x["GX2"] / tot if tot > 0 else math.nan,
                 "noise": x["noise2"] / x["GX2"] if x["GX2"] > 0 else math.nan,
                 "gain": statistics.median(gl[(k, b)]["g1"]) if gl[(k, b)]["g1"] else math.nan,
                 "gain_h": statistics.median(gl[(k, b)]["gh"]) if gl[(k, b)]["gh"] else math.nan,
                 "gratio": statistics.median(gl[(k, b)]["gr"]) if gl[(k, b)]["gr"] else math.nan,
                 "ngain": len(gl[(k, b)]["g1"]),
                 "lin": math.sqrt(x["lin2"] / x["du2_1"]) if x["du2_1"] > 0 else math.nan,
                 "parts": len(parts[k])}
            for j in range(1, lmax + 1):
                o[f"p{j}"] = x[f"X{j}"] / x[f"S{j}"] if x[f"S{j}"] != 0 else math.nan
            vals = [o.get(f"p{j}", math.nan) for j in lags]
            o["persist"] = sum(vals) / len(vals) if vals and all(v == v for v in vals) else math.nan
            out[(k, b)] = o
    return out


def cmd_merge(a):
    first, steps, last = parse_window(a.window)
    lags = [int(x) for x in a.lags.split(",")] if a.lags else []
    metas, rows = [], []
    try:
        for p in range(a.nproc):
            fm = os.path.join(a.out, f"meta_{tag(first, last)}_p{p}.json")
            fr = os.path.join(a.out, f"raw_{tag(first, last)}_p{p}.csv")
            if not (os.path.exists(fm) and os.path.exists(fr)):
                raise Refused(f"process {p}: {fm} or {fr} missing")
            with open(fm) as f:
                metas.append(json.load(f))
            with open(fr) as f:
                for r in csv.DictReader(f):
                    rr = {k: (v if k in ("name", "piece", "kind") else fl(v)) for k, v in r.items()}
                    for k in ("t", "m", "n", "bin", "ndirs", "nvals", "pdirs", "skipped"):
                        rr[k] = int(rr[k])
                    rows.append(rr)
        lmax = metas[0]["lmax"]
        allp = [tuple(x) for x in metas[0]["all_parts"]]
        if any([tuple(x) for x in m["all_parts"]] != allp or m["nproc"] != a.nproc or m["window"] != [first, steps, last]
               or m["lmax"] != lmax for m in metas):
            raise Refused("the processes' meta files disagree (parts, nproc, window or lmax)")
        done = [tuple(x) for m in metas for x in m["done"]]
        if sorted(done) != sorted(allp) and not a.allow_partial:
            raise Refused(f"parts done {len(done)} (distinct {len(set(done))}) != parts of the window {len(allp)}")
        seen = collections.Counter((r["t"], r["name"], r["piece"], r["bin"]) for r in rows)
        want = {(t, n, p, b) for t in range(first, last + 1) for n, p in done for b in range(NB)}
        if set(seen) != want or any(v != 1 for v in seen.values()):
            raise Refused(f"rows: {len(seen)} distinct (step, part, bin) of {len(want)} expected, "
                          f"{sum(v > 1 for v in seen.values())} duplicated")
    except Refused as e:
        print(f"REFUSED: {e}", flush=True)
        sys.exit(2)
    kinds = [k for k in KINDS if k == "all" or any(r["kind"] == k for r in rows)]
    other = sorted({r["kind"] for r in rows} - set(KINDS))
    kinds += other
    agg = aggregate(rows, kinds, lags, lmax)
    muon, msrc, bench_steps = muon_numbers(a.muon_csv, first, last) if a.muon_csv else ({}, ["no Muon file given"], [])
    aggb = aggregate(rows, kinds, lags, lmax, set(bench_steps)) if bench_steps else {}
    # checks
    rm_n = sum(m_["replay"][n][0] for m_ in metas for n in m_["replay"])
    rm_d = sum(m_["replay"][n][1] for m_ in metas for n in m_["replay"])
    rv_n = sum(m_["replay"][n][2] for m_ in metas for n in m_["replay"])
    rv_d = sum(m_["replay"][n][3] for m_ in metas for n in m_["replay"])
    post = all(m_["post_checked"] for m_ in metas)
    worst = max((math.sqrt(x[0] / x[1]) if x[1] > 0 else 0.0) for m_ in metas for x in m_["replay"].values())
    worst = max(worst, max((math.sqrt(x[2] / x[3]) if x[3] > 0 else 0.0) for m_ in metas for x in m_["replay"].values()))
    rm = math.sqrt(rm_n / rm_d) if rm_d > 0 else math.nan
    rv = math.sqrt(rv_n / rv_d) if rv_d > 0 else math.nan
    replay_ok = post and rm < TOL_REPLAY[0] and rv < TOL_REPLAY[0] and worst < TOL_REPLAY[1]
    esum = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    for r in rows:
        e = esum[(r["t"], r["name"], r["piece"])]
        e[0] += r["Ea"]
        e[1] += r["Eb"]
        e[2] += r["Ed"]
        e[3], e[4], e[5] = r["a2"], r["b2"], r["d2"]
    edev = max(abs(e[i] / e[i + 3] - 1) for e in esum.values() for i in range(3) if e[i + 3] > 0)
    steps_info = metas[0]["steps"]
    nskip = sum(1 for v in steps_info.values() if v["skipped"])
    tmax = max(m_["time"]["total"] for m_ in metas)
    # CSV
    fn = os.path.join(a.out, f"profiles_{tag(first, last)}.csv")
    cols = ["window", "kind", "bin", "parts", "energy", "noise_share", "rel_gain", "rel_gain_half", "gain_ratio",
            "nonlin", "n_gain", "persist"] + [f"persist_lag{j}" for j in range(1, lmax + 1)] + \
           ["energy_at_bench_steps", "noise_share_at_bench_steps", "rel_gain_at_bench_steps",
            "muon_energy", "muon_noise_share", "muon_rel_gain", "muon_persist10"]
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in kinds:
            for b in range(NB):
                o = agg.get((k, b))
                if o is None:
                    continue
                ob = aggb.get((k, b), {})
                g = lambda x: "" if x is None or x != x else f"{x:.6g}"  # noqa: E731
                w.writerow([f"{first}-{last}", k, BINS[b], o["parts"], g(o["energy"]), g(o["noise"]), g(o["gain"]),
                            g(o["gain_h"]), g(o["gratio"]),
                            g(o["lin"]), o["ngain"], g(o["persist"])] + [g(o.get(f"p{j}")) for j in range(1, lmax + 1)] +
                           [g(ob.get("energy")), g(ob.get("noise")), g(ob.get("gain"))] +
                           [g(muon.get((q, k, b))) for q in ("energy", "noise", "gain", "persist")])
    # markdown
    md = [f"# D1: AdamW per-bin profiles, window {first}-{last} ({steps} steps)\n",
          f"Generated by `scripts/adam_profiles.py merge` from `{os.path.abspath(a.out)}` (trace `{metas[0]['trace_dir']}`, "
          f"{a.nproc} process(es), torch {metas[0]['torch']} on {metas[0]['device']}). Definitions and conventions: the "
          f"script's docstring and the README section \"D1 analysis script\".\n",
          f"- Parts: {len(set(done))} of {len(allp)} ({len({n for n, _ in allp})} matrices, QKV split per group "
          f"{metas[0]['qkv_split']}); reference steps {first}-{last}; skipped steps: {nskip}."
          + (" PARTIAL RUN (--max-matrices)" if sorted(done) != sorted(allp) else ""),
          f"- Replay of m, v from the pre moments vs the post moments at {last}: "
          + (f"pooled m {rm:.2e}, v {rv:.2e}, worst matrix {worst:.2e} -> {'PASS' if replay_ok else 'FAIL'} "
             f"(pooled < {TOL_REPLAY[0]}, per matrix < {TOL_REPLAY[1]})" if post else "not checked (--no-post)"),
          f"- Energy shares sum to 1 per part and step (a, b, d; sum over bins of E_b(X) vs |X|^2 computed directly): "
          f"max |sum - 1| = {edev:.2e}.",
          f"- Persistence lags averaged: {lags if lags else 'none'}; per-lag values for k = 1..{min(lmax, steps - 1)} "
          f"below (a lag k needs t + k <= {last}).",
          "- Muon numbers (read from files, not recomputed): " + "; ".join(msrc) + ".",
          f"- AdamW '@ bench steps' = the same quantities restricted to the bench's eval steps {bench_steps}." if bench_steps else "",
          ""]

    def cell(x, fmt):
        return "" if x is None or x != x else fmt % x

    def table(title, q, fmt, mq=None, bench=True):
        md.append(f"\n### {title}\n")
        md.append("| kind | source | " + " | ".join(BINS) + " |\n|---|---|" + "---:|" * NB)
        for k in kinds:
            if not any((k, b) in agg for b in range(NB)):
                continue
            md.append(f"| {k} | AdamW | " + " | ".join(cell(agg.get((k, b), {}).get(q), fmt) for b in range(NB)) + " |")
            if bench and aggb:
                md.append(f"| {k} | AdamW @ bench steps | " +
                          " | ".join(cell(aggb.get((k, b), {}).get(q), fmt) for b in range(NB)) + " |")
            if mq:
                md.append(f"| {k} | Muon | " + " | ".join(cell(muon.get((mq, k, b)), fmt) for b in range(NB)) + " |")

    table("Energy: share of one half's gradient energy (E_b(a) + E_b(b)) / 2 per L-shaped bin, pooled", "energy", "%.3f",
          "energy")
    table("Noise share E_b(d) / ((E_b(a) + E_b(b)) / 2) per L-shaped bin, pooled", "noise", "%.3f", "noise")
    table("Relative gain (|du| / |u|) / (|dG| / |G|), noise-level white dG in the bin, median over parts and steps",
          "gain", "%.2f", "gain")
    table("Persistence: same-sign signal share X_k / S_0 averaged over lags " + (",".join(map(str, lags)) or "-") +
          " (rank-1 directions of the basis of step t)", "persist", "%.2f", "persist", bench=False)
    md.append("\n### Linearity of the gain: median over parts and steps of gain(s = 1/2) / gain(s = 1), and the "
              "pooled nonlinearity sqrt(sum |du_1 - 2 du_1/2|^2 / sum |du_1|^2)\n")
    md.append("| kind | quantity | " + " | ".join(BINS) + " |\n|---|---|" + "---:|" * NB)
    for k in kinds:
        if not any((k, b) in agg for b in range(NB)):
            continue
        md.append(f"| {k} | gain(1/2) / gain(1) | " + " | ".join(
            cell(agg.get((k, b), {}).get("gratio"), "%.4f") for b in range(NB)) + " |")
        md.append(f"| {k} | nonlinearity | " + " | ".join(cell(agg.get((k, b), {}).get("lin"), "%.1e") for b in range(NB)) + " |")
    md.append(f"\n### Persistence per lag k (X_k / S_0), all kinds pooled and per kind\n")
    md.append("| kind | lag | " + " | ".join(BINS) + " |\n|---|---|" + "---:|" * NB)
    for k in kinds:
        for j in range(1, min(lmax, steps - 1) + 1):
            md.append(f"| {k} | {j} | " + " | ".join(cell(agg.get((k, b), {}).get(f"p{j}"), "%.2f") for b in range(NB)) + " |")
    md.append("\n### Steps\n\n| step | lr | clip c | Adam step | skipped | loss | grad norm |\n|---|---|---|---|---|---|---|")
    for t in range(first, last + 1):
        v = steps_info[str(t)]
        md.append(f"| {t} | {v['lr']:.3e} | {v['clip']:.4f} | {v['adam_step']:g} | {int(v['skipped'])} | {v['loss']:.4f} | "
                  f"{v['grad_norm']:.4f} |")
    md.append("\n### Time and memory per process\n\n| process | matrices | total s | load s | io s | compute s | GPU max GiB | "
              "host maxrss GiB |\n|---|---|---|---|---|---|---|---|")
    for m_ in metas:
        tt = m_["time"]
        gm = m_["gpu_max_mem_GiB"]
        md.append(f"| {m_['proc']} | {len(m_['replay'])} | {tt['total']:.1f} | {tt['load']:.1f} | {tt['io']:.1f} | "
                  f"{tt['compute']:.1f} | {'' if gm is None else f'{gm:.1f}'} | {m_['host_maxrss_GiB']:.1f} |")
    md.append(f"\nWall time of the window (slowest process): {tmax:.1f} s = {tmax / steps:.1f} s per step.")
    with open(os.path.join(a.out, f"profiles_{tag(first, last)}.md"), "w") as f:
        f.write("\n".join(x for x in md if x is not None) + "\n")
    print(f"merge {first}-{last}: {len(rows)} rows, {len(set(done))} parts; replay "
          f"{'PASS' if replay_ok else ('FAIL' if post else 'not checked')} (m {rm:.2e}, v {rv:.2e}, worst {worst:.2e}); "
          f"energy sums max dev {edev:.2e}; wrote {fn} and the .md", flush=True)
    if post and not replay_ok:
        sys.exit(1)

# ----------------------------------------------------------------------------- self-test (torch, seconds)

def cmd_selftest(a):
    """Piece.step on a random 48 x 64 part (a 64 x 48 matrix oriented wide), two steps, against dense fp64
    references built from torch.linalg.svd(full_matrices=True). Exit 1 on any failure."""
    import torch

    A = load_adamstat(a.src)
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    m, n, t0, eps_noise = 48, 64, 5, 1e-3
    fails = []

    def check(dev, what, val, tol):
        ok = val == val and val < tol
        print(f"{'PASS' if ok else 'FAIL'}  [{dev}] {what}: {val:.3e} (< {tol:g})", flush=True)
        if not ok:
            fails.append(what)

    for dev in devs:
        g = torch.Generator().manual_seed(1234)
        rn = lambda *sh: torch.randn(*sh, generator=g, dtype=torch.float64)  # noqa: E731
        M0 = (rn(m, n) * torch.logspace(0, -2, n, dtype=torch.float64)).float().to(dev)
        V0 = (rn(m, n) ** 2 * 0.5 + 0.1).float().to(dev)
        Gs = [rn(m, n), None]
        Gs[1] = 0.7 * Gs[0] + 0.5 * rn(m, n)
        ab = []
        for G in Gs:
            N = rn(m, n) * eps_noise
            ab.append(((G + N).float().to(dev), (G - N).float().to(dev)))
        inf = {"clip": 0.4, "skipped": False, "b1": 0.9, "b2": 0.95, "adam_step": float(t0), "eps": 1e-8}
        P = Piece("selftest", "", "fc1", M0.clone(), V0.clone(), 2, t0 + 1)
        P.step(t0, ab[0][0], ab[0][1], inf, A)
        P.step(t0 + 1, ab[1][0], ab[1][1], dict(inf, adam_step=float(t0 + 1)), A)
        rows = P.rows[t0]
        # dense reference in the full basis of M0
        Uf, S, Vh = torch.linalg.svd(M0.double(), full_matrices=True)
        i = torch.arange(m, device=dev)[:, None]
        j = torch.arange(n, device=dev)[None, :]
        idx = torch.where(j < m, torch.minimum(i, j), i.expand(m, n))

        def dense(X, cut):
            C2 = (Uf.T @ X.double() @ Vh.T) ** 2
            return [float(C2[(idx >= cut[b]) & (idx < cut[b + 1])].sum()) for b in range(NB)]

        a64, b64 = ab[0][0].double(), ab[0][1].double()
        G, d = (a64 + b64) / 2, (a64 - b64) / 2
        Ea, Eb, Ed = dense(a64, P.cutB), dense(b64, P.cutB), dense(d, P.cutB)
        check(dev, "energy sums: max |sum_b E_b(X) - |X|^2| / |X|^2 over a, b, d, two steps", P.emax, 1e-10)
        agg = aggregate(rows, ["all"], [1], 2)
        check(dev, "energy shares of the merge sum to 1", abs(sum(agg[("all", b)]["energy"] for b in range(NB)
                                                              if ("all", b) in agg) - 1), 1e-12)
        tot = sum(Ea)
        check(dev, "E_b(a), E_b(b) vs dense (max abs / total)",
              max(max(abs(r["Ea"] - Ea[r["bin"]]), abs(r["Eb"] - Eb[r["bin"]])) for r in rows) / tot, 1e-8)
        check(dev, "E_b(d) vs dense (max rel over non-empty bins)",
              max(abs(r["Ed"] / Ed[r["bin"]] - 1) for r in rows if r["nvals"]), 1e-6)
        ns = lambda ea, eb, ed: ed / ((ea + eb) / 2)  # noqa: E731
        check(dev, "noise share vs dense (max rel over non-empty bins)",
              max(abs(ns(r["Ea"], r["Eb"], r["Ed"]) / ns(Ea[r["bin"]], Eb[r["bin"]], Ed[r["bin"]]) - 1)
                  for r in rows if r["nvals"]), 1e-6)
        check(dev, "nvals of the bins sum to m n", abs(sum(r["nvals"] for r in rows) - m * n), 0.5)
        # perturbation confined to its bin; gain against the analytic linearisation with the same perturbation
        U, s, V = thin_basis(M0.double())
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed_of(t0, "selftest", ""))
        c, b1, b2, ta, eps = inf["clip"], inf["b1"], inf["b2"], inf["adam_step"], inf["eps"]
        mp, vp = M0.double(), V0.double()
        mh = (mp * b1 + c * G * (1 - b1)) / (1 - b1 ** ta)
        vh = (vp * b2 + (c * G) ** 2 * (1 - b2)) / (1 - b2 ** ta)
        u = mh / (vh.sqrt() + eps)
        leak = glin = 0.0
        for r in rows:
            bi = r["bin"]
            if not r["nvals"]:
                continue
            E = bin_perturbation(U, V, P.cutB[bi], P.cutB[bi + 1], gen)
            e = dense(E, P.cutB)
            leak = max(leak, 1 - e[bi] / sum(e))
            E = E * (math.sqrt(r["Ed"]) / float(E.norm()))
            dmh = c * E * (1 - b1) / (1 - b1 ** ta)
            dvh = 2 * c * c * G * E * (1 - b2) / (1 - b2 ** ta)
            du = dmh / (vh.sqrt() + eps) - mh / (vh.sqrt() + eps) ** 2 * dvh / (2 * vh.sqrt())
            gl = float(du.norm() / u.norm()) / float(E.norm() / G.norm())
            glin = max(glin, abs(r["gain_h"] / gl - 1))
        check(dev, "perturbation energy outside its bin (max share)", leak, 1e-8)
        check(dev, f"gain at s = 1/2 vs analytic linearisation (max rel; noise {eps_noise:g} |G|)", glin, 1e-2)
        check(dev, "gain linear in the size: max |gain_1/2 / gain_1 - 1|",
              max(abs(r["gain_h"] / r["gain_1"] - 1) for r in rows if r["nvals"]), 1e-2)
        check(dev, "gain linear in the size: max |du_1 - 2 du_1/2| / |du_1|",
              max(math.sqrt(r["lin2"] / r["du2_1"]) for r in rows if r["nvals"]), 1e-2)
        # persistence: lag-1 products and S_0 in the rank-1 directions of step t0's basis
        cf = lambda X: ((Uf.T @ X.double()) * Vh[:m]).sum(1)  # noqa: E731
        G1 = (ab[1][0].double() + ab[1][1].double()) / 2
        x1, s0 = cf(G) * cf(G1), cf(G) ** 2 - cf(d) ** 2
        scale = float((cf(G) ** 2).sum())
        dx = max(abs(r["X_1"] - float(x1[P.cutT[r["bin"]]:P.cutT[r["bin"] + 1]].sum())) for r in rows) / scale
        ds = max(abs(r["S0"] - float(s0[P.cutT[r["bin"]]:P.cutT[r["bin"] + 1]].sum())) for r in rows) / scale
        check(dev, "persistence X_1 vs dense (max abs / sum c_i(G)^2)", dx, 1e-7)
        check(dev, "persistence S_0 vs dense (max abs / sum c_i(G)^2)", ds, 1e-7)
        check(dev, "lag-1 persistence of G_1 = 0.7 G_0 + 0.5 W: |sum X_1 / sum S_0 - 0.7|",
              abs(float(x1.sum() / s0.sum()) - 0.7), 0.25)
        mr, vr = A.adam_moments(M0, V0, ((ab[0][0] + ab[0][1]) / 2), c, b1, b2)
        mr, vr = A.adam_moments(mr, vr, ((ab[1][0] + ab[1][1]) / 2), c, b1, b2)
        check(dev, "replayed moments after two steps vs adamstat.adam_moments", float((P.m32 - mr).norm() / mr.norm())
              + float((P.v32 - vr).norm() / vr.norm()), 1e-7)
        # six steps, lmax 3, the third step skipped: every lag against dense bases of the replayed first moment
        L, T = 3, 6
        gs = [rn(m, n)]
        for _ in range(T - 1):
            gs.append(0.7 * gs[-1] + 0.5 * rn(m, n))
        hv = []
        for x in gs:
            N = rn(m, n) * 0.3
            hv.append(((x + N).float().to(dev), (x - N).float().to(dev)))
        Q = Piece("selftest2", "", "fc1", M0.clone(), V0.clone(), L, t0 + T - 1)
        mcur, vcur, tad, ref, ringmax = M0.clone(), V0.clone(), float(t0) - 1, [], 0
        for k in range(T):
            sk = k == 2
            tad += 0 if sk else 1
            Uk, _, Vhk = torch.linalg.svd(mcur.double(), full_matrices=False)
            ref.append((Uk, Vhk, (hv[k][0].double() + hv[k][1].double()) / 2))
            Q.step(t0 + k, hv[k][0], hv[k][1], dict(inf, adam_step=tad, skipped=sk), A)
            ringmax = max(ringmax, len(Q.ring))
            if not sk:
                mcur, vcur = A.adam_moments(mcur, vcur, (hv[k][0] + hv[k][1]) / 2, c, b1, b2)
        cc = lambda U_, Vh_, X: ((U_.T @ X) * Vh_).sum(1)  # noqa: E731
        err, wrong = 0.0, 0
        for k in range(T):
            Uk, Vhk, Gk = ref[k]
            ck = cc(Uk, Vhk, Gk)
            for lag in range(1, L + 1):
                for r in Q.rows[t0 + k]:
                    if (f"X_{lag}" in r) != (k + lag < T):
                        wrong += 1
                    elif k + lag < T:
                        x = ck * cc(Uk, Vhk, ref[k + lag][2])
                        err = max(err, abs(r[f"X_{lag}"] - float(x[Q.cutT[r["bin"]]:Q.cutT[r["bin"] + 1]].sum()))
                                  / float((ck ** 2).sum()))
        check(dev, "6 steps, lmax 3, one skipped: X_k of every lag and reference step vs dense", err, 1e-7)
        check(dev, "6 steps: lag columns present exactly when t + k <= last (count of wrong cells)", float(wrong), 0.5)
        check(dev, "6 steps: ring holds at most lmax bases (max length - lmax)", float(ringmax - L), 0.5)
        check(dev, "6 steps: skipped step has no gain (count of non-nan gains)",
              float(sum(r["gain_1"] == r["gain_1"] for r in Q.rows[t0 + 2])), 0.5)
        check(dev, "6 steps: gains present on a non-skipped step (missing among non-empty bins)",
              float(sum(r["gain_1"] != r["gain_1"] for r in Q.rows[t0 + 3] if r["nvals"])), 0.5)
        check(dev, "6 steps: replayed moments (skipped step leaves them) vs adamstat.adam_moments",
              float((Q.m32 - mcur).norm() / mcur.norm()) + float((Q.v32 - vcur).norm() / vcur.norm()), 1e-7)
        agq = aggregate([r for t in Q.rows for r in Q.rows[t]], ["all"], [1, 2, 3], L)
        print(f"  [{dev}] 6-step AR(0.7) gradient, noise 0.3: pooled persistence lag 1, 2, 3 (25-50% bin) "
              + " ".join(f"{agq[('all', NB - 2)][f'p{j}']:.3f}" for j in (1, 2, 3))
              + "; gain(1/2)/gain(1) at noise 0.3 |G| per bin "
              + " ".join(f"{agq[('all', b)]['gratio']:.3f}" for b in range(NB) if ("all", b) in agq), flush=True)
        print(f"  [{dev}] bins (bench cuts {P.cutB}, trace cuts {P.cutT}): gain_1 "
              + " ".join("-" if not r["nvals"] else f"{r['gain_1']:.4f}" for r in rows), flush=True)
    print("SELFTEST " + ("ALL PASSED" if not fails else f"FAILED: {fails}"), flush=True)
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--trace-dir", required=True)
    r.add_argument("--window", required=True, help="first:steps")
    r.add_argument("--out", required=True)
    r.add_argument("--proc", type=int, default=0)
    r.add_argument("--nproc", type=int, default=1)
    r.add_argument("--src", default=REPO, help="code snapshot whose train/adamstat.py wrote the traces")
    r.add_argument("--lmax", type=int, default=12, help="lags 1..lmax of the persistence products")
    r.add_argument("--qkv-split", default="1024,1024,256,256", help="rows per query group (q, gate, k, v); 0.8B")
    r.add_argument("--device", default="auto")
    r.add_argument("--no-post", action="store_true", help="sub-window without post moments: no replay check")
    r.add_argument("--max-matrices", type=int, default=0, help="test: only the first k matrices of this process")
    g = sub.add_parser("merge")
    g.add_argument("--window", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--nproc", type=int, default=1)
    g.add_argument("--lags", default="9,10,11,12")
    g.add_argument("--muon-csv", default=MUON_CSV)
    g.add_argument("--allow-partial", action="store_true", help="test: accept a --max-matrices run")
    st = sub.add_parser("selftest", help="Piece.step on a random 48 x 64 part against dense references (torch)")
    st.add_argument("--src", default=REPO)
    a = ap.parse_args()
    {"run": cmd_run, "merge": cmd_merge, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
