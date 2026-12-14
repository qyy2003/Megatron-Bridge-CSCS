"""Is the early gradient low-rank? Energy spectrum of the traced Muon gradients, and the step that
sign(G) (Adam at its first step), Muon and power:0.5 take along the gradient's top direction.

GPU part (torch, a job in the container, one process per GPU):

    SNAP=<snapshot> SPECS="<trace dir>|<stats dir>|6,20;<trace dir>|<stats dir>|60" OUT=<dir> \
        TEST=analysis/2026-12-11-adam-vs-muon-early/scripts/grad_spectrum.py NPROC=4 \
        sbatch --job-name=mbcscs-gradspec --time=00:25:00 --no-requeue tests/run_dion_tests.sbatch

    python3 grad_spectrum.py --summarize <OUT>     # login node, standard library only

For every step of the listed trace windows and every Muon matrix (attention QKV split into Q, gate,
K, V as Muon orthogonalizes it), with a, b the two datacenters' own (half-batch) gradients:

    g = (a + b) / 2       the global gradient (what an optimizer without a datacenter split sees)
    d = (a - b) / 2       half-difference: pure noise, with the same covariance as g's noise when
                          the two halves' noises are independent and alike
    S = (a^T b + b^T a)/2 = g^T g - d^T d: unbiased estimate of the signal's Gram matrix; its
                          eigenvalues are the signal's sigma^2 (noise leaves a symmetric +- fringe,
                          its negative eigenvalues measure it)
    N                     Muon's Nesterov momentum (1 - mu) c g + mu M', replayed from the momentum
                          saved at the window's first step with the clip factors c of the statistics

Per spectrum (prefix g, noise, sig, nest) the energy E = sum sigma^2, the share of E in the top
1, 1%, 2%, 5%, 10%, 25% of min(m, n) directions, the effective rank exp(entropy of sigma^2 / E)
and the participation ratio E^2 / sum sigma^4 (signal: positive eigenvalues only); sig_neg = sum of
the negative eigenvalues / trace(S). sp_* is the literal "signal = sigma^2 of the mean minus the
noise along the same direction": sum_{i<=k} (sigma_i^2 - |d v_i|^2) / (|g|^2 - |d|^2) over g's top
directions (in-sample: g's directions also fit g's noise, so this leans high).

Updates, all at RMS 1 (the units in which Adam's first step and Muon's spectrally scaled step have
the same size): sign = sign(g); ns5 = NS5(g) sqrt(max(m, n)) (quintic, 5 steps, as Muon);
polar = exact U V^T sqrt(max(m, n)); pow05 = U diag(s^0.5) V^T rescaled to RMS 1 (MUON_SPECTRAL=
power:0.5 times Muon's scale); ns5N = NS5(N) sqrt(max(m, n)) (Muon's real step). For each update X,
in g's singular basis (u_i, v_i, sigma_i): c1 = u_1^T X v_1 (step along the top direction), c1p =
mean of u_i^T X v_i over the top 1%, d1p / d10p = share of the first-order descent <g, X> =
sum_i sigma_i u_i^T X v_i coming from the top 1% / 10%, cos = <g, X> / (|g| |X|).
Rank-1 reference: for G = sigma u v^T, sign(G) moves |u|_1 |v|_1 along it, Muon gain1 sqrt(max)
(gain1 = NS5's output for a unit singular value); l1u, l1v are |u_1|_1, |v_1|_1 of the measured g.

Output <OUT>/spec_w<first>_p<proc>.csv (one row per matrix part and step), <OUT>/replay_p<proc>.txt
(replayed momentum vs the saved one at the window's end).
"""

import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

FRACS = (0.01, 0.02, 0.05, 0.10, 0.25)
SH = ("s1", "s1p", "s2p", "s5p", "s10p", "s25p")
SPECS_ = ("g", "noise", "sig", "nest")
UPD = ("sign", "ns5", "polar", "pow05", "ns5N")
UCOL = ("rms", "c1", "c1p", "d1p", "d10p", "cos")
# Newton-Schulz coefficients, one (a, b, c) per iteration. The runs use emerging_optimizers' "quintic"
# schedule (Megatron's default muon_coefficient_type; launch.sh does not override it). Job 5606497 ran with
# NS_SIMPLE (Keller Jordan's single tuple, 5 times): f(1) = 0.696 instead of 0.978, and f oscillates in
# 0.68-1.13 where quintic stays at 0.98-1.03 (sigma/|g| >= 0.01). The summarizer corrects the step along g's top direction
# exactly (NS acts on singular values: c1 = f(sqrt(e1)) sqrt(max)); other NS5(g) columns stay "simple".
NS_SIMPLE = ((3.4445, -4.7750, 2.0315),) * 5
NS_QUINTIC = ((4.0848, -6.8946, 2.9270), (3.9505, -6.3029, 2.6377), (3.7418, -5.5913, 2.3037),
              (2.8769, -3.1427, 1.2046), (2.8366, -3.0525, 1.2012))
NS_COEF = NS_QUINTIC
MU = 0.95
FIELDS = (["window", "step", "name", "part", "kind", "m", "k", "clip"]
          + [f"{p}_{q}" for p in SPECS_ for q in ("E",) + SH + ("er", "pr")]
          + ["sig_neg", "sp_s1", "sp_s1p", "sp_s10p"]
          + [f"{u}_{q}" for u in UPD for q in UCOL]
          + ["l1u", "l1v", "gain1"])


def kind_of(name, part):
    if ".mtp." in name:
        return "mtp"
    for key, k in (("in_proj", "gdn_in"), ("out_proj", "gdn_out"), ("linear_proj", "attn_proj"),
                   ("linear_fc1", "fc1"), ("linear_fc2", "fc2")):
        if key in name:
            return k
    if "linear_qkv" in name:
        return "attn_" + (part or "qkv")
    return "other"


def cuts_for(k):
    return [1] + [min(k, max(1, math.ceil(f * k))) for f in FRACS]


def ns5_scalar(s=1.0, coef=NS_COEF):
    for a, b, c in coef:
        s = a * s + b * s ** 3 + c * s ** 5
    return s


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

    def ns5(x):  # x: m x k, m >= k, fp32
        X = x / (x.norm() + 1e-7)
        for a, b, c in NS_COEF:
            A = X.T @ X
            X = a * X + X @ (b * A + c * (A @ A))
        return X

    def spec(lam, k):
        """lam: eigenvalues (sigma^2), descending, fp64 -> E, 6 shares, erank, PR."""
        tot = float(lam.sum())
        cs = torch.cumsum(lam, 0)
        shares = [float(cs[c - 1]) / tot if tot > 0 else float("nan") for c in cuts_for(k)]
        lp = lam.clamp(min=0)
        sp = float(lp.sum())
        p = lp[lp > 0] / sp
        er = math.exp(float(-(p * p.log()).sum())) if sp > 0 else float("nan")
        pr = sp ** 2 / float((lp ** 2).sum()) if sp > 0 else float("nan")
        return [tot] + shares + [er, pr]

    def eig_desc(A, vectors=False):
        if vectors:
            w, V = torch.linalg.eigh(A)
            return w.flip(0), V.flip(1)
        return torch.linalg.eigvalsh(A).flip(0)

    def analyse(a, b, N, clip):
        """a, b, N: fp32 m x k (m >= k) on dev. Returns the metric list after the 8 id columns."""
        m, k = a.shape
        cuts = cuts_for(k)
        g = (a + b) / 2
        d = (a - b) / 2
        A64, B64, g64, d64, N64 = (t.to(f64) for t in (a, b, g, d, N))
        Gg = g64.T @ g64
        Gd = d64.T @ d64
        S = (A64.T @ B64 + B64.T @ A64) / 2
        lam_g, V = eig_desc(Gg, vectors=True)
        lam_d = eig_desc(Gd)
        lam_s = eig_desc(S)
        lam_n = eig_desc(N64.T @ N64)
        row = spec(lam_g, k) + spec(lam_d, k) + spec(lam_s, k) + spec(lam_n, k)
        trS = float(lam_s.sum())
        row.append(float(lam_s.clamp(max=0).sum()) / trS if trS else float("nan"))
        noise_dir = ((Gd @ V) * V).sum(0)  # |d v_i|^2
        proj = torch.cumsum(lam_g - noise_dir, 0)
        den = float(Gg.trace() - Gd.trace())
        row += [float(proj[cuts[0] - 1]) / den, float(proj[cuts[1] - 1]) / den, float(proj[cuts[4] - 1]) / den]
        # updates at RMS 1
        s = lam_g.clamp(min=0).sqrt()
        valid = s > 1e-7 * s[0]
        inv = torch.where(valid, 1.0 / s.clamp(min=1e-300), torch.zeros_like(s))
        polar = g64 @ ((V * inv) @ V.T) * math.sqrt(m)
        w05 = torch.where(valid, s.clamp(min=1e-300).pow(-0.5), torch.zeros_like(s))
        pow05 = g64 @ ((V * w05) @ V.T)
        pow05 = pow05 * (math.sqrt(k) / pow05.norm()) * math.sqrt(m)
        upd = {"sign": torch.sign(g).to(f64), "ns5": ns5(g).to(f64) * math.sqrt(m), "polar": polar,
               "pow05": pow05, "ns5N": ns5(N).to(f64) * math.sqrt(m)}
        gnorm = float(g64.norm())
        for u in UPD:
            X = upd[u]
            W = g64.T @ X
            dv = ((W @ V) * V).sum(0)  # sigma_i u_i^T X v_i
            tot = float(dv.sum())
            c = dv / s.clamp(min=1e-300)
            xn = float(X.norm())
            row += [xn / math.sqrt(m * k), float(c[0]), float(c[:cuts[1]].mean()),
                    float(dv[:cuts[1]].sum()) / tot, float(dv[:cuts[4]].sum()) / tot, tot / (gnorm * xn)]
        u1 = (g64 @ V[:, 0]) / s[0]
        row += [float(u1.abs().sum()), float(V[:, 0].abs().sum()), ns5_scalar()]
        return row

    # ---- self-test on synthetic matrices (fails the job before the real data if wrong)
    if proc == 0:
        torch.manual_seed(0)
        m, k = 300, 100
        u = torch.randn(m, device=dev); u /= u.norm()
        v = torch.randn(k, device=dev); v /= v.norm()
        sig = 30 * torch.outer(u, v)
        na, nb = torch.randn(m, k, device=dev) * 0.1, torch.randn(m, k, device=dev) * 0.1
        r = dict(zip(FIELDS[8:], analyse(sig + na, sig + nb, sig + na, 1.0)))
        ok = r["sig_s1"] > 0.9 and r["g_s1"] > 0.8 and abs(r["sign_rms"] - 1) < 1e-6
        ok &= abs(r["polar_rms"] - 1) < 1e-6 and abs(r["pow05_rms"] - 1) < 1e-6 and 0.6 < r["ns5_rms"] < 1.3
        ok &= abs(r["polar_c1"] - math.sqrt(m)) < 1e-6 * math.sqrt(m) and abs(r["sign_cos"]) <= 1 and abs(r["ns5_cos"]) <= 1
        noise_E = 0.01 * m * k / 2
        ok &= abs(r["noise_E"] / noise_E - 1) < 0.05 and abs(r["sig_E"] / 900 - 1) < 0.05
        r1 = dict(zip(FIELDS[8:], analyse(sig, sig, sig, 1.0)))  # exactly rank 1: sign / NS5 ratio is closed-form
        pred1 = r1["l1u"] * r1["l1v"] / (r1["gain1"] * math.sqrt(m))
        ok &= abs(r1["sign_c1"] / r1["ns5_c1"] / pred1 - 1) < 0.02 and r1["g_s1"] > 0.999
        print(f"SELFTEST {'PASS' if ok else 'FAIL'}: sig_s1 {r['sig_s1']:.3f} g_s1 {r['g_s1']:.3f} "
              f"noise_E {r['noise_E']:.1f}/{noise_E:.1f} sig_E {r['sig_E']:.1f} ns5_rms {r['ns5_rms']:.3f} "
              f"rank-1 ratio {r1['sign_c1'] / r1['ns5_c1']:.3f} pred {pred1:.3f} gain1 {r1['gain1']:.3f}", flush=True)
        if not ok:
            sys.exit(1)
        try:  # which Newton-Schulz coefficients the installed library uses (log only)
            from emerging_optimizers.orthogonalized_optimizers import muon_utils as mu_
            print("emerging_optimizers NS coefficients:",
                  {k_: getattr(mu_, k_) for k_ in dir(mu_) if "COEF" in k_.upper() and not callable(getattr(mu_, k_))}, flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"emerging_optimizers not inspected: {exc}", flush=True)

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

    replay_log = open(os.path.join(out_dir, f"replay_p{proc}.txt"), "w")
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
            assert steps and first in m_files, f"no window at {first} in {trace_dir}"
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
                qkv_ex = next((v for v in meta.values() if v), None)
                print(f"window {first}-{end - 1} in {os.path.basename(trace_dir)}: {len(where)} matrices, "
                      f"instance-0 ranks {ranks0}, qkv split {qkv_ex}, clip known for {sum(1 for (st, _) in clip if st in steps)} matrix-steps", flush=True)
            fh = open(os.path.join(out_dir, f"spec_w{first}_p{proc}.csv"), "w", newline="")
            wr = csv.writer(fh)
            wr.writerow(FIELDS)
            for rank0 in mine:
                names = sorted(n for n, w in where.items() if w[0] == rank0)
                if max_matrices:
                    names = names[:max_matrices]
                mom = torch.load(m_files[first][rank0], map_location="cpu")["momentum"]
                M = {n: mom[n].to(dev).float() for n in names}
                del mom
                for st in steps:
                    a_all = torch.load(g_files[st][(0, rank0)], map_location="cpu")["own"]
                    b_all = {}
                    for r1 in sorted({where[n][1] for n in names}):
                        b_all.update(torch.load(g_files[st][(1, r1)], map_location="cpu")["own"])
                    for n in names:
                        a = a_all[n].to(dev).float()
                        b = b_all[n].to(dev).float()
                        c = clip.get((st, n), 1.0)
                        g = (a + b) / 2
                        Nf = torch.lerp(c * g, torch.lerp(M[n], c * g, 1 - MU), MU)
                        M[n] = torch.lerp(M[n], c * g, 1 - MU)
                        pa, pb, pn = pieces(a, meta.get(n)), pieces(b, meta.get(n)), pieces(Nf, meta.get(n))
                        for (part, xa), (_, xb), (_, xn) in zip(pa, pb, pn):
                            if xa.shape[0] < xa.shape[1]:
                                xa, xb, xn = xa.T, xb.T, xn.T
                            mm, kk = xa.shape
                            vals = analyse(xa.contiguous(), xb.contiguous(), xn.contiguous(), c)
                            wr.writerow([first, st, n, part, kind_of(n, part), mm, kk, f"{c:.6g}"] + [f"{x:.7g}" for x in vals])
                    fh.flush()
                    del a_all, b_all
                # replay check against the momentum saved after the window
                if end in m_files and rank0 in m_files[end]:
                    saved = torch.load(m_files[end][rank0], map_location="cpu")["momentum"]
                    num = sum(float(((M[n] - saved[n].to(dev).float()) ** 2).sum(dtype=f64)) for n in names)
                    den = sum(float((saved[n].float() ** 2).sum(dtype=f64)) for n in names)
                    msg = f"window {first}-{end - 1} rank {rank0}: replayed momentum vs saved at {end}: relative error {math.sqrt(num / den):.2e}"
                    del saved
                else:
                    msg = f"window {first}-{end - 1} rank {rank0}: no saved momentum at {end}"
                print(f"[p{proc}] {msg}", flush=True)
                replay_log.write(msg + "\n")
                replay_log.flush()
                del M
            fh.close()
    replay_log.close()
    print(f"[p{proc}] DONE", flush=True)


# ----------------------------------------------------------------------------- summary (stdlib)

GROUPS = ((6, 10), (20, 23), (60, 107))
FINE = ((60, 71), (72, 83), (84, 95), (96, 107))  # summary.csv only
KINDS = ("gdn_in", "gdn_out", "attn_qkv", "attn_q", "attn_gate", "attn_k", "attn_v", "attn_proj", "fc1", "fc2", "mtp")
QKV = ("attn_qkv", "attn_q", "attn_gate", "attn_k", "attn_v")  # attn_qkv: smoke traces carry no split metadata


def summarize(out_dir):
    g1_simple, g1_q = ns5_scalar(1.0, NS_SIMPLE), ns5_scalar(1.0, NS_QUINTIC)
    rows, rec_err, n_simple = [], [], 0
    for path in sorted(glob.glob(os.path.join(out_dir, "spec_w*_p*.csv"))):
        for r in csv.DictReader(open(path)):
            for key in FIELDS[5:]:
                r[key] = float(r[key])
            r["step"] = int(r["step"])
            sm, s1 = math.sqrt(r["m"]), math.sqrt(max(r["g_s1"], 0.0))
            used = NS_SIMPLE if abs(r["gain1"] - g1_simple) < 1e-3 else NS_QUINTIC
            n_simple += used is NS_SIMPLE
            # NS acts on singular values, so NS5(g)'s step along g's top direction is f(sqrt(e1)) sqrt(max):
            # check that against the recorded column, then take it with the run's quintic coefficients
            rec_err.append(abs(r["ns5_c1"] - ns5_scalar(s1, used) * sm) / abs(r["ns5_c1"]))
            mq = ns5_scalar(s1, NS_QUINTIC) * sm
            r["r_M"] = r["sign_c1"] / mq                      # Adam's first step / Muon, along g's top direction
            r["r_pM"] = r["pow05_c1"] / mq                    # power:0.5 / Muon
            r["r_Ap"] = r["sign_c1"] / r["pow05_c1"]          # Adam / power:0.5
            r["r_M_rec"] = r["sign_c1"] / r["ns5_c1"]         # as recorded (coefficients of the job)
            r["r_rank1"] = r["l1u"] * r["l1v"] / (g1_q * sm)  # Adam/Muon if g were exactly rank 1
            r["r_lin"] = math.sqrt(2 / math.pi * r["g_s1"] * r["k"]) / ns5_scalar(s1, NS_QUINTIC)
            # Muon's real step NS5(N): approximate coefficient correction at N's own top singular value
            t1 = math.sqrt(max(r["nest_s1"], 0.0))
            fix = ns5_scalar(t1, NS_QUINTIC) / ns5_scalar(t1, used)
            r["r_MN"] = r["sign_c1"] / (r["ns5N_c1"] * fix) if r["ns5N_c1"] else float("nan")
            r["noise_frac"] = r["noise_E"] / r["g_E"]
            r["w"] = math.sqrt(r["g_E"] * r["m"] * r["k"])  # <g, X> = w cos(g, X) for X at RMS 1
            rows.append(r)
    if not rows:
        sys.exit(f"no spec_w*_p*.csv in {out_dir}")
    rec_err.sort()
    check = (f"NS5 top-direction reconstruction f(sqrt(e1))*sqrt(max) vs recorded ns5_c1: median rel. error "
             f"{rec_err[len(rec_err) // 2]:.1e}, max {rec_err[-1]:.1e} ({n_simple}/{len(rows)} rows made with NS_SIMPLE, "
             f"gain f(1) {g1_simple:.3f}; quintic f(1) {g1_q:.3f})")

    def mean(sel, key):
        v = [r[key] for r in sel if not math.isnan(r[key])]
        return sum(v) / len(v) if v else float("nan")

    def median(sel, key):
        v = sorted(r[key] for r in sel if not math.isnan(r[key]))
        if not v:
            return float("nan")
        h = len(v) // 2
        return v[h] if len(v) % 2 else (v[h - 1] + v[h]) / 2

    energy = [("noise_frac", "noise"), ("g_s1", "g r1"), ("g_s1p", "g 1%"), ("g_s10p", "g 10%"), ("g_er", "g erank"),
              ("g_pr", "g PR"), ("sig_s1", "sig r1"), ("sig_s1p", "sig 1%"), ("sig_s10p", "sig 10%"),
              ("sig_er", "sig erank"), ("sig_pr", "sig PR"), ("sig_neg", "sig neg")]
    ratios = [("r_M", "A/M"), ("r_pM", "p.5/M"), ("r_Ap", "A/p.5"), ("r_rank1", "r1 pred"), ("r_lin", "lin pred"),
              ("r_M_rec", "A/M simple"), ("r_MN", "A/M(N)~")]
    descent = [("sign_d1p", "A d1%"), ("polar_d1p", "M d1%"), ("pow05_d1p", "p.5 d1%"),
               ("sign_d10p", "A d10%"), ("polar_d10p", "M d10%"), ("pow05_d10p", "p.5 d10%")]
    extra = [("ns5_d1p", "NS5simple d1%"), ("ns5_d10p", "NS5simple d10%"), ("sign_cos", "cos(g,sign)"),
             ("polar_cos", "cos(g,polar)"), ("pow05_cos", "cos(g,pow0.5)"), ("nest_s1p", "N 1%"), ("nest_er", "N erank")]

    def select(lo, hi, kd):
        sel = [r for r in rows if lo <= r["step"] <= hi]
        if kd == "all":
            return sel
        if kd == "all-noQKV":
            return [r for r in sel if r["kind"] not in QKV]
        return [r for r in sel if r["kind"] == kd]

    def vals(sel, cols, agg):
        return [agg(sel, c) for c, _ in cols]

    out_csv = open(os.path.join(out_dir, "summary.csv"), "w", newline="")
    wr = csv.writer(out_csv)
    allc = energy + descent + extra
    wr.writerow(["steps", "kind", "matrix-steps"] + [c for c, _ in allc] + [f"med_{c}" for c, _ in ratios])
    for lo, hi in GROUPS + FINE:
        for kd in ("all", "all-noQKV") + KINDS:
            sel = select(lo, hi, kd)
            if sel:
                wr.writerow([f"{lo}-{hi}", kd, len(sel)] + [f"{x:.4g}" for x in vals(sel, allc, mean)]
                            + [f"{x:.4g}" for x in vals(sel, ratios, median)])
    for st in sorted({r["step"] for r in rows}):
        sel = select(st, st, "all-noQKV")
        wr.writerow([str(st), "all-noQKV", len(sel)] + [f"{x:.4g}" for x in vals(sel, allc, mean)]
                    + [f"{x:.4g}" for x in vals(sel, ratios, median)])
    out_csv.close()

    def table(title, cols, agg, kinds=("all", "all-noQKV") + KINDS):
        md = [f"## {title}", "", "| steps | kind | n | " + " | ".join(h for _, h in cols) + " |",
              "|" + "---|" * (3 + len(cols))]
        for lo, hi in GROUPS:
            for kd in kinds:
                sel = select(lo, hi, kd)
                if sel:
                    md.append(f"| {lo}-{hi} | {kd} | {len(sel)} | " + " | ".join(f"{x:.3g}" for x in vals(sel, cols, agg)) + " |")
        return md + [""]

    md = ["# Gradient spectrum summary", "", check, ""]
    md += table("Energy spectrum by step group and kind (means over matrix parts and steps)", energy, mean)
    md += table("Step along g's top direction at RMS 1 (medians)", ratios, median)
    md += table("Share of the first-order descent <g, X> from the top 1% / 10% of g's directions (means)", descent, mean)
    # first-order loss decrease at equal lr and RMS 1 is sum over matrices of <g, X> = w cos: weight by w
    md += ["## First-order descent sum_i <g_i, X_i> at RMS 1, summed over matrix parts (weight w = |g| sqrt(mn))", "",
           "| steps | kind | n | w share | cos A | cos M | cos p.5 | A/M | p.5/M | p.5/A | A d1% | M d1% | p.5 d1% |",
           "|" + "---|" * 13]
    for lo, hi in GROUPS:
        wall = sum(r["w"] for r in select(lo, hi, "all"))
        for kd in ("all", "all-noQKV") + KINDS:
            sel = select(lo, hi, kd)
            if not sel:
                continue
            w = sum(r["w"] for r in sel)
            dsc = {u: sum(r["w"] * r[f"{u}_cos"] for r in sel) for u in ("sign", "polar", "pow05")}
            top = {u: sum(r["w"] * r[f"{u}_cos"] * r[f"{u}_d1p"] for r in sel) / dsc[u] for u in dsc}
            md.append(f"| {lo}-{hi} | {kd} | {len(sel)} | {w / wall:.3f} | {dsc['sign'] / w:.2f} | {dsc['polar'] / w:.2f} | "
                      f"{dsc['pow05'] / w:.2f} | {dsc['sign'] / dsc['polar']:.2f} | {dsc['pow05'] / dsc['polar']:.2f} | "
                      f"{dsc['pow05'] / dsc['sign']:.2f} | {top['sign']:.2f} | {top['polar']:.2f} | {top['pow05']:.2f} |")
    md.append("")
    step_cols = [("noise_frac", "noise"), ("g_s1", "g r1"), ("g_s10p", "g 10%"), ("sig_s1", "sig r1"),
                 ("sig_s10p", "sig 10%"), ("sig_er", "sig erank")]
    md += ["## Per step, all matrices except attention QKV (means; ratios medians)", "",
           "| step | n | " + " | ".join(h for _, h in step_cols + ratios[:5]) + " |", "|" + "---|" * (2 + len(step_cols) + 5)]
    for st in sorted({r["step"] for r in rows}):
        sel = select(st, st, "all-noQKV")
        md.append(f"| {st} | {len(sel)} | " + " | ".join(f"{x:.3g}" for x in vals(sel, step_cols, mean) + vals(sel, ratios[:5], median)) + " |")
    md += ["", "Columns: noise = |d|^2/|g|^2 (d = (a-b)/2); g / sig r1, 1%, 10% = energy share of the top direction / "
           "top 1% / top 10% of min(m,n) directions of the global gradient g / of the signal (cross-Gram "
           "(a^T b + b^T a)/2, shares of its trace, so > 1 where its negative noise fringe is large; sig neg = negative "
           "eigenvalue mass / trace); erank = exp(entropy of sigma^2 / E); PR = E^2 / sum sigma^4. A/M = sign(g) "
           "(Adam's first steps) / Muon NS5(g)*sqrt(max) along g's top direction, Muon with the run's quintic "
           "coefficients (exact from e1); p.5/M = power:0.5 / Muon; A/p.5 = sign / power:0.5; r1 pred = "
           "|u1|_1 |v1|_1 / (f(1) sqrt(max)) (A/M if g were rank 1); lin pred = sqrt(2/pi e1 min(m,n)) / f(sqrt(e1)) "
           "(sign as a Gaussian linearization); A/M simple = as recorded by the job (NS_SIMPLE); A/M(N)~ = vs Muon's real "
           "NS5(N) step, coefficient correction approximate. d1% / d10% = share of <g, X> from the top 1% / 10% for "
           "A = sign, M = exact polar (= quintic NS5 within 3% where sigma >= 0.01 |g|), p.5 = power:0.5. "
           "all-noQKV drops attention QKV, which is one matrix in steps 6-23 and four parts in 60-107."]
    open(os.path.join(out_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2])
    else:
        gpu_main()
