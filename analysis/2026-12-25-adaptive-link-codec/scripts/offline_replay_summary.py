#!/usr/bin/env python3
"""Tables from the per-part outputs of offline_replay.py (login node, numpy).

    python -B offline_replay_summary.py --in <dir with part_w*.npz> [--in <dir2> ...] --out <data dir> [--tag name]

Pooling: sums over parts (weight s^2 = max(m, n), the project's update scale, for everything about the update O;
raw sums for the gradient-space cosines, as the signal-consistency README) and over the steps after the burn-in.

Definitions (E_t = O^v_t - O_t, Gram matrix Gm[t, t'] = <E_t, E_t'>):
  e_O^2      = sum_t |E_t|^2 / sum_t |O_t|^2
  d_noise^2  = sum_t (|O(a_t) - O_t|^2 + |O(b_t) - O_t|^2) / 2 / sum_t |O_t|^2   (shared exact momentum; project)
  rho_k      = sum_t <E_t, E_{t+k}> / sqrt(sum_t |E_t|^2 sum_t |E_{t+k}|^2)
  rho_>=8    = mean of <E_t, E_t'> over |t - t'| >= 8 / mean |E_t|^2   (the persistent part of the error)
  f_K        = mean over start steps of |sum_{s<K} E_{t+s}|^2 / (K mean_t |E_t|^2)      (the project's f at T = K)
  P_K        = e_O^2 f_K / d_noise^2      (power per step of the K-step sum of the error, in units of d_noise^2)
"""
import argparse
import glob
import math
import os
import sys
from collections import defaultdict

import numpy as np

MU = 0.95
BURN = 10
KS = (2, 4, 8, 16, 32)
BIN_LABELS = ("r1", "-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
VAR_ORDER = ["noiseA", "lag:1", "lag:2", "lag:3", "headlag:1", "headlag:2", "alllag:1", "alllag:2",
             "own:1", "own:2", "own:4", "own:8", "ownhalf"]
# Real training, gap to the reference (B:1.4 + EF on a perfect link, 5598743) over steps 541-600. lag:1, lag:2: README
# section 4.3 (G1, G2); the others: lead's message of 2026-12-26 (screens of briefs L6 / L7), not re-read by me.
REAL_GAP = {"lag:1": 0.004, "lag:2": 0.111, "headlag:1": 0.077, "alllag:1": 0.274, "alllag:2": 0.790,
            "own:1": -0.006, "own:2": -0.004, "own:4": 0.004, "own:8": 0.020, "ownhalf": 0.064}
KIND_GROUPS = [("all", None), ("fc1", ("fc1",)), ("fc2", ("fc2",)), ("gdn_in", ("gdn_in",)), ("gdn_out", ("gdn_out",)),
               ("attn_proj", ("attn_proj",)), ("attn_qkv", ("attn_q", "attn_gate", "attn_k", "attn_v"))]


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ""
    ax = abs(x)
    if ax != 0 and (ax < 10 ** (-nd) or ax >= 1e5):
        return f"{x:.2e}"
    return f"{x:.{nd}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def gram_stats(Gm, burn=BURN):
    """Statistics of a (pooled) Gram matrix of a vector time series after the burn-in."""
    T = Gm.shape[0]
    d = np.diag(Gm)
    idx = np.arange(burn, T)
    o = {"p1": d[idx].mean(), "n": len(idx)}
    for k in (1, 2, 4):
        i = np.arange(burn, T - k)
        o[f"rho{k}"] = Gm[i, i + k].sum() / math.sqrt(d[i].sum() * d[i + k].sum())
    far = [Gm[i, j] for i in range(burn, T) for j in range(i + 8, T)]
    o["rho_far"] = float(np.mean(far)) / o["p1"]          # mean <E_t, E_t'> over |t - t'| >= 8, / mean |E|^2
    cs = np.zeros((T + 1, T + 1))
    cs[1:, 1:] = Gm.cumsum(0).cumsum(1)
    for K in list(KS) + [T - burn]:
        if burn + K > T:
            o[f"f{K}"] = float("nan")
            continue
        starts = np.arange(burn, T - K + 1)
        blk = cs[starts + K, starts + K] - cs[starts, starts + K] - cs[starts + K, starts] + cs[starts, starts]
        o[f"f{K}"] = blk.mean() / (K * o["p1"])
    o["fT"] = o[f"f{T - burn}"]
    o["Teff"] = T - burn
    return o


def nesterov_matrix(T):
    """L[t, s] = impulse response of N to the gradient: h_0 = 1 - mu^2, h_k = (1 - mu) mu^(k+1)."""
    L = np.zeros((T, T))
    for t in range(T):
        for s in range(t + 1):
            L[t, s] = (1 - MU * MU) if s == t else (1 - MU) * MU ** (t - s + 1)
    return L


def load(dirs, sel=None):
    parts = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "part_w*.npz"))):
            if sel is not None and int(os.path.basename(path).split("_")[2][:2]) not in sel:
                continue
            z = np.load(path, allow_pickle=False)
            p = {k: z[k] for k in z.files}
            p["path"] = path
            p["window"] = int(p["steps"][0])
            p["kind"] = str(p["kind"])
            p["label"] = f"L{str(p['layer'])} {p['kind']}"
            p["w"] = float(max(int(p["m"]), int(p["k"])))
            parts.append(p)
    return parts


def pooled(parts, key, weight=True):
    acc = None
    n = 0
    for p in parts:
        if key not in p:
            continue
        x = p[key] * (p["w"] if weight else 1.0)
        acc = x.copy() if acc is None else acc + x
        n += 1
    return acc, n


def variant_rows(parts, orth, variants):
    """Pooled per-variant statistics. Returns dict variant -> stats."""
    O2, _ = pooled(parts, "O2")
    oi = ("polar", "ns5run", "ns5kj").index(orth)
    T = O2.shape[1]
    o2 = O2[oi][BURN:].mean()
    gA, nA = pooled(parts, f"gramE/noiseA/{orth}")
    gB, _ = pooled(parts, f"gramE/noiseB/{orth}")
    dn2 = 0.5 * (np.diag(gA)[BURN:].mean() + np.diag(gB)[BURN:].mean()) / o2
    res = {"_dn2": dn2, "_o2": o2, "_n": nA}
    for v in variants:
        Gm, n = pooled(parts, f"gramE/{v}/{orth}")
        if Gm is None or n != nA:
            continue
        st = gram_stats(Gm)
        st["eO2"] = st["p1"] / o2
        st["rel"] = st["eO2"] / dn2
        res[v] = st
    return res


def grad_rows(parts, variants):
    """Gradient-level and Nesterov-input-level error (linear part of the chain), pooled with the same weights."""
    gab, n0 = pooled(parts, "gram_ab")
    T = gab.shape[0] // 2
    aa, ab, bb = gab[:T, :T], gab[:T, T:], gab[T:, T:]
    d2 = (np.diag(aa) + np.diag(bb) - 2 * np.diag(ab)) / 4          # |d_t|^2, d = (a - b)/2
    g2 = (np.diag(aa) + np.diag(bb) + 2 * np.diag(ab)) / 4
    L = nesterov_matrix(T)
    res = {"_d2": d2[BURN:].mean(), "_g2": g2[BURN:].mean()}
    for v in variants:
        Gm, n = pooled(parts, f"gramDG/{v}")
        if Gm is None or n != n0:
            continue
        sg = gram_stats(Gm)
        sn = gram_stats(L @ Gm @ L.T)
        res[v] = (sg, sn)
    return res


def consistency(parts, key, burn=1):
    """Whole and signal lag-k cosines from a pooled Gram of [x^a_1..x^a_T, x^b_1..x^b_T] (raw sums)."""
    Gm, _ = pooled(parts, key, weight=False)
    T = Gm.shape[0] // 2
    aa, ab, bb = Gm[:T, :T], Gm[:T, T:], Gm[T:, T:]
    GG = (aa + ab + ab.T + bb) / 4
    S = np.diag(ab).copy()
    Dn = (np.diag(aa) + np.diag(bb) - 2 * S) / 4
    Q = np.diag(GG).copy()
    idx = np.arange(burn, T)
    o = {"r": Dn[idx].sum() / S[idx].sum(), "energy": Q[idx].sum(), "signal": S[idx].sum()}
    for k in (1, 2, 3, 4):
        i = np.arange(burn, T - k)
        num = GG[i, i + k].sum()
        o[f"w{k}"] = num / math.sqrt(Q[i].sum() * Q[i + k].sum())
        den = S[i].sum() * S[i + k].sum()
        o[f"s{k}"] = num / math.sqrt(den) if den > 0 else float("nan")
    return o


def fixed_basis(parts, burn=1):
    """Head / bulk lag cosines with the projector of step t applied to steps t .. t+3 (raw sums)."""
    F, _ = pooled(parts, "fwd", weight=False)           # [T, lag, head/bulk, (X, Q, S)]
    T = F.shape[0]
    out = {}
    for pi, pn in enumerate(("head", "bulk")):
        o = {}
        for lag in range(1, F.shape[1]):
            i = np.arange(burn, T - lag)
            X = F[i, lag, pi, 0].sum()
            o[f"w{lag}"] = X / math.sqrt(F[i, 0, pi, 1].sum() * F[i, lag, pi, 1].sum())
            den = F[i, 0, pi, 2].sum() * F[i, lag, pi, 2].sum()
            o[f"s{lag}"] = X / math.sqrt(den) if den > 0 else float("nan")
        out[pn] = o
    return out


def bin_rows(parts, variants):
    """Per rank bin (basis of the undisturbed N at the block start), polar. Returns dict variant -> arrays."""
    res = {}
    QA, nA = pooled(parts, "binQ/noiseA")
    QB, _ = pooled(parts, "binQ/noiseB")
    dn = 0.5 * (QA[:, 0].sum(0) + QB[:, 0].sum(0))                 # [NB] one-step noise at the block start
    dn_blk = 0.5 * (QA.sum((0, 1)) + QB.sum((0, 1))) / QA.shape[1]  # block mean (basis of the block start)
    res["_dn"] = dn
    res["_dn_blk"] = dn_blk
    for v in variants:
        Q, n = pooled(parts, f"binQ/{v}")
        if Q is None or n != nA:
            continue
        X, _ = pooled(parts, f"binX/{v}")
        C, _ = pooled(parts, f"binC/{v}")
        o = {"own": Q[:, 0].sum(0), "blk": Q.sum((0, 1)) / Q.shape[1]}
        for li, lag in enumerate((1, 2, 4)):
            num = X[:, :, li].sum((0, 1))
            den = np.sqrt(Q[:, 0:4].sum((0, 1)) * Q[:, lag:lag + 4].sum((0, 1)))
            o[f"rho{lag}"] = num / den
        for ki, K in enumerate((2, 4, 8, 16)):
            o[f"f{K}"] = C[:, ki].sum(0) / Q[:, :K].sum((0, 1))
            o[f"P{K}"] = C[:, ki].sum(0) / K                          # power per step of the K-sum (sum over refs)
        res[v] = o
    return res


def onestep_table(parts, osdirs, win, md):
    """One-step error Y (exact momentum, the variant's applied gradient) and the codec README's gap model b."""
    A_X, B_Y = 0.0026, 0.0041
    ones = []
    for d in osdirs:
        for path in sorted(glob.glob(os.path.join(d, f"onestep_w{win}_*.npz"))):
            z = np.load(path, allow_pickle=False)
            o = {k: z[k] for k in z.files}
            o["label"] = f"L{str(o['layer'])} {str(o['kind'])}"
            o["w"] = float(max(int(o["m"]), int(o["k"])))
            ones.append(o)
    if not ones:
        return
    labels = [o["label"] for o in ones]
    same = [p for p in parts if p["label"] in labels]
    md.append(f"### One-step error and the codec README's gap model b (window {win}; {len(ones)} parts: {', '.join(labels)})\n")
    md.append("Y = one-step e_O² (exact momentum, the variant's applied gradient), of |O|². X = e_O² f_T with the error "
              "against the variant's own momentum, T = 38 (X is a lower bound where f still rises at T = 38: own:4, "
              f"own:8, ownhalf). Model b of the codec README: gap = {A_X} X + {B_Y} Y, fitted there to the codecs "
              "(exogenous, zero-mean errors; f measured at T = 379–499). Same parts for X and Y.\n")
    worst = 0.0
    for oi, orth in enumerate(("polar", "ns5run")):
        res = variant_rows(same, orth, VAR_ORDER)
        o2 = sum(o["w"] * o["O2"][oi][BURN:].sum() for o in ones)
        dn2 = sum(o["w"] * o["dn2"][oi][BURN:].sum() for o in ones) / o2
        rows = []
        for v in VAR_ORDER[1:]:
            if f"e1/{v}" not in ones[0] or v not in res:
                continue
            Y = sum(o["w"] * o[f"e1/{v}"][oi][BURN:].sum() for o in ones) / o2
            es = sum(o["w"] * o[f"es/{v}"][oi][BURN:].sum() for o in ones) / o2
            worst = max(worst, abs(es / res[v]["eO2"] - 1))
            X = res[v]["eO2"] * res[v]["fT"]
            rows.append([v, fmt(es), fmt(Y), fmt(Y / dn2), fmt(res[v]["fT"], 2), fmt(X), fmt(A_X * X, 4), fmt(B_Y * Y, 4),
                         fmt(A_X * X + B_Y * Y, 4)])
        md.append(f"**{orth}** (d_noise² = {dn2:.3f} of |O|²)\n")
        md.append(table(["variant", "e_O² (own momentum)", "Y = one-step e_O²", "Y / d_noise²", "f38", "X", f"{A_X} X",
                         f"{B_Y} Y", "model b gap"], rows) + "\n")
    md.append(f"Cross-check: e_O² (own momentum) from this script vs offline_replay.py on the same parts: largest relative "
              f"difference {worst:.1e}.\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--onestep", action="append", default=[], help="dir with onestep_w*.npz (offline_replay_onestep.py)")
    ap.add_argument("--boot", type=int, default=400)
    ap.add_argument("--sel", default=None, help="comma list of part indices to keep")
    a = ap.parse_args()
    parts_all = load(a.inp, None if a.sel is None else {int(x) for x in a.sel.split(",")})
    windows = sorted({p["window"] for p in parts_all})
    md = []
    csv_var = ["window,group,orth,variant,n_parts,e_O,d_noise,eO2_over_dn2,rho1,rho2,rho4,f2,f4,f8,f16,f32,fT,Teff,P16,PT,X_eO2fT"]
    csv_part = ["window,part,kind,m,k,orth,variant,e_O,d_noise,eO2_over_dn2,rho1,rho2,f16,fT,P16,PT"]
    csv_bin = ["window,variant,bin,eO2_over_dn2_bin,share_of_eO2,rho1,rho2,f4,f16,P16_over_dn2_bin"]
    rs = np.random.default_rng(0)
    for win in windows:
        parts = [p for p in parts_all if p["window"] == win]
        T = int(parts[0]["T"])
        md.append(f"## Window {win}-{win + T - 1} ({len(parts)} parts, steps {win + BURN}-{win + T - 1} after the burn-in)\n")
        md.append("Parts: " + ", ".join(f"{p['label']} {int(p['m'])}x{int(p['k'])}" for p in parts) + "\n")
        # ---- checks
        ch = defaultdict(list)
        for p in parts:
            ch["momentum replay vs saved momentum after the window (relative)"].append(float(p["check_momentum"]))
            if "check_reduced" in p:
                ch["(a+b)/2 vs the saved reduced gradient (bf16) at the first step (relative)"].append(float(p["check_reduced"]))
            ch["clip factor, min over the window"].append(float(p["clip"].min()))
            ch["cond(N), median over steps"].append(float(np.median(p["S"][:, 0] / p["S"][:, -1])))
            k = int(p["k"])
            for v, lab in (("lag:0", "base through the lag code (lag:0): e_O / |O|"),
                           ("lagfull:2", "lag:2 with everything in the head: e_O / |O|")):
                if f"gramE/{v}/polar" in p:
                    ch[lab].append(math.sqrt(np.trace(p[f"gramE/{v}/polar"]) / p["O2"][0].sum()))
            for d in (1, 2, 4, 8):
                if f"check_ownsum/own:{d}" in p:
                    ch["own:d sum of applied gradients vs sum of G plus the last d own gradients (relative)"].append(
                        float(p[f"check_ownsum/own:{d}"]))
        md.append("### Checks\n")
        md.append(table(["check", "values", "min", "max"],
                        [[k, len(v), f"{min(v):.2e}", f"{max(v):.2e}"] for k, v in ch.items()]) + "\n")

        # ---- main table per orthogonalisation
        for orth in ("polar", "ns5run", "ns5kj"):
            sub = [p for p in parts if f"gramE/noiseA/{orth}" in p]
            if not sub:
                continue
            for gname, kinds in KIND_GROUPS:
                grp = [p for p in sub if kinds is None or p["kind"] in kinds]
                if not grp:
                    continue
                res = variant_rows(grp, orth, VAR_ORDER)
                dn2 = res["_dn2"]
                if gname == "all":
                    md.append(f"### Update error per variant, {orth}, {len(grp)} parts, d_noise = {math.sqrt(dn2):.3f} of |O|\n")
                    rows = []
                    base = res.get("lag:1")
                    for v in VAR_ORDER:
                        if v not in res:
                            continue
                        s = res[v]
                        rows.append([v, fmt(math.sqrt(s["eO2"])), fmt(s["rel"]), fmt(s["rho1"], 2), fmt(s["rho2"], 2),
                                     fmt(s["rho4"], 2), fmt(s["rho_far"], 3), fmt(s["f2"], 2), fmt(s["f4"], 2), fmt(s["f8"], 2), fmt(s["f16"], 2),
                                     fmt(s["f32"], 2), fmt(s["fT"], 2), fmt(s["rel"] * s["f16"]), fmt(s["rel"] * s["fT"]),
                                     fmt(s["eO2"] * s["fT"]),
                                     fmt(s["rel"] * s["f16"] / (base["rel"] * base["f16"]), 2) if base else "",
                                     fmt(s["rel"] * s["fT"] / (base["rel"] * base["fT"]), 2) if base else ""])
                    md.append(table(["variant", "e_O / \\|O\\|", "e_O² / d_noise²", "ρ1", "ρ2", "ρ4", "ρ≥8", "f2", "f4", "f8", "f16",
                                     "f32", f"f{res['lag:1']['Teff'] if base else ''}", "P16", "PT", "X = e_O² fT",
                                     "P16 / lag:1", "PT / lag:1"], rows) + "\n")
                if gname == "all" and orth in ("polar", "ns5run") and "lag:1" in res:
                    rows = []
                    l1 = res["lag:1"]
                    for v in VAR_ORDER[1:]:
                        if v in res and v in REAL_GAP:
                            s = res[v]
                            rows.append([v, f"{REAL_GAP[v]:+.3f}", fmt(REAL_GAP[v] / REAL_GAP["lag:1"], 1), fmt(s["rel"]),
                                         fmt(s["rel"] / l1["rel"], 2), fmt(s["rel"] * s["f16"] / (l1["rel"] * l1["f16"]), 2),
                                         fmt(s["rel"] * s["fT"] / (l1["rel"] * l1["fT"]), 2), fmt(s["eO2"] * s["fT"]),
                                         f"{0.0026 * s['eO2'] * s['fT']:+.4f}"])
                    # power of the K-step sum of the error, per step, in units of d_noise^2
                    prow = []
                    for v in VAR_ORDER:
                        if v in res:
                            s = res[v]
                            prow.append([v, fmt(s["rel"])] + [fmt(s["rel"] * s[f"f{K}"]) for K in (2, 4, 8, 16, 32)] +
                                        [fmt(s["rel"] * s["fT"])] +
                                        [fmt(s["rel"] * s[f"f{K}"] / (l1["rel"] * l1[f"f{K}"]), 2) for K in (2, 4, 8, 16, 32)] +
                                        [fmt(s["rel"] * s["fT"] / (l1["rel"] * l1["fT"]), 2)])
                    md.append(f"### Power of the K-step sum of the error, {orth}: P_K = mean |sum of K errors|² / (K d_noise² |O|²)\n")
                    md.append(table(["variant", "K = 1", "2", "4", "8", "16", "32", "38", "/ lag:1: K = 2", "4", "8", "16", "32",
                                     "38"], prow) + "\n")
                    # own family: real gap against X
                    own = [v for v in ("own:1", "own:2", "own:4", "own:8") if v in res]
                    if len(own) == 4:
                        xs = np.array([res[v]["eO2"] * res[v]["fT"] for v in own])
                        ys = np.array([REAL_GAP[v] for v in own])
                        A = np.vstack([xs, np.ones(4)]).T
                        (sl, ic), *_ = np.linalg.lstsq(A, ys, rcond=None)
                        fit = sl * xs + ic
                        xh = res["ownhalf"]["eO2"] * res["ownhalf"]["fT"]
                        md.append(f"Own family, {orth}: least squares of the real gap on X over own:1, 2, 4, 8: gap = "
                                  f"{ic:+.4f} + {sl:.4f} X; fitted " + ", ".join(f"{f:+.4f}" for f in fit) +
                                  " against real " + ", ".join(f"{y:+.3f}" for y in ys) +
                                  f"; the same line at ownhalf's X = {xh:.2f} gives {ic + sl * xh:+.3f} (real +0.064, rising). "
                                  f"Two parameters, four points.\n")
                    md.append(f"### Real training against the open-loop metrics, {orth}\n")
                    md.append(table(["variant", "real gap 541–600", "real / lag:1", "e_O² / d_noise²", "e_O² / lag:1",
                                     "P16 / lag:1", "PT / lag:1", "X = e_O² fT", "0.0026 X"], rows) + "\n")
                for v in VAR_ORDER:
                    if v in res:
                        s = res[v]
                        csv_var.append(",".join(str(x) for x in [
                            win, gname, orth, v, len(grp), math.sqrt(s["eO2"]), math.sqrt(dn2), s["rel"], s["rho1"],
                            s["rho2"], s["rho4"], s["f2"], s["f4"], s["f8"], s["f16"], s["f32"], s["fT"], s["Teff"],
                            s["rel"] * s["f16"], s["rel"] * s["fT"], s["eO2"] * s["fT"]]))
            # per kind: the key ratios
            if orth in ("polar", "ns5run"):
                rows = []
                for gname, kinds in KIND_GROUPS:
                    grp = [p for p in sub if kinds is None or p["kind"] in kinds]
                    if not grp:
                        continue
                    res = variant_rows(grp, orth, VAR_ORDER)
                    if "lag:1" not in res:
                        continue
                    l1 = res["lag:1"]

                    def P(v, key="fT"):
                        return res[v]["rel"] * res[v][key]
                    rows.append([gname, len(grp), fmt(math.sqrt(res["_dn2"])), fmt(l1["rel"]), fmt(res["lag:2"]["rel"]),
                                 fmt(l1["rho1"], 2), fmt(res["lag:2"]["rho1"], 2), fmt(P("lag:1")), fmt(P("lag:2")),
                                 fmt(P("lag:2") / P("lag:1"), 2), fmt(P("lag:3") / P("lag:1"), 2),
                                 fmt(P("headlag:1") / P("lag:1"), 2), fmt(P("alllag:1") / P("lag:1"), 2),
                                 fmt(P("alllag:2") / P("lag:1"), 2), fmt(P("own:1") / P("lag:1"), 2),
                                 fmt(P("own:2") / P("lag:1"), 2), fmt(P("own:8") / P("lag:1"), 2),
                                 fmt(P("ownhalf") / P("lag:1"), 2)])
                md.append(f"### Per kind, {orth}: PT = e_O² fT / d_noise² and ratios to lag:1\n")
                md.append(table(["kind", "parts", "d_noise", "lag:1 e_O²/d_n²", "lag:2 e_O²/d_n²", "lag:1 ρ1", "lag:2 ρ1",
                                 "lag:1 PT", "lag:2 PT", "lag:2 / lag:1", "lag:3 /", "headlag:1 /", "alllag:1 /",
                                 "alllag:2 /", "own:1 /", "own:2 /", "own:8 /", "ownhalf /"], rows) + "\n")
            # bootstrap over parts for the pooled ratios (polar, ns5run)
            if orth in ("polar", "ns5run") and len(sub) >= 8 and a.boot:
                names = ["lag:2", "lag:3", "headlag:1", "headlag:2", "alllag:1", "alllag:2", "own:1", "own:2", "own:4",
                         "own:8", "ownhalf"]
                samples = {(v, key): [] for v in names for key in ("f16", "fT")}
                for _ in range(a.boot):
                    grp = [sub[i] for i in rs.integers(0, len(sub), len(sub))]
                    res = variant_rows(grp, orth, VAR_ORDER)
                    for v in names:
                        for key in ("f16", "fT"):
                            samples[(v, key)].append(res[v]["rel"] * res[v][key] / (res["lag:1"]["rel"] * res["lag:1"][key]))
                rows = []
                for v in names:
                    q16 = np.percentile(samples[(v, "f16")], [16, 50, 84])
                    qT = np.percentile(samples[(v, "fT")], [16, 50, 84])
                    rows.append([v, f"{q16[1]:.2f} ({q16[0]:.2f} – {q16[2]:.2f})", f"{qT[1]:.2f} ({qT[0]:.2f} – {qT[2]:.2f})"])
                md.append(f"### Ratios to lag:1, {orth}: bootstrap over the {len(sub)} parts (median, 16–84%)\n")
                md.append(table(["variant", "P16 / P16(lag:1)", "PT / PT(lag:1)"], rows) + "\n")
            # per part
            for p in sub:
                res = variant_rows([p], orth, VAR_ORDER)
                for v in VAR_ORDER:
                    if v in res:
                        s = res[v]
                        csv_part.append(",".join(str(x) for x in [
                            win, p["label"].replace(" ", "_"), p["kind"], int(p["m"]), int(p["k"]), orth, v,
                            math.sqrt(s["eO2"]), math.sqrt(res["_dn2"]), s["rel"], s["rho1"], s["rho2"], s["f16"], s["fT"],
                            s["rel"] * s["f16"], s["rel"] * s["fT"]]))
        # per-part spread of the key ratio (polar)
        rat = []
        for p in parts:
            res = variant_rows([p], "polar", VAR_ORDER)
            rat.append((p["label"], res["lag:2"]["rel"] * res["lag:2"]["fT"] / (res["lag:1"]["rel"] * res["lag:1"]["fT"]),
                        res["lag:1"]["rho1"], res["lag:2"]["rho1"]))
        r = np.array([x[1] for x in rat])
        md.append(f"Per part, polar: PT(lag:2) / PT(lag:1) min {r.min():.2f}, median {np.median(r):.2f}, max {r.max():.2f} "
                  f"(largest: {max(rat, key=lambda x: x[1])[0]}); ρ1 of lag:1 from {min(x[2] for x in rat):.2f} to "
                  f"{max(x[2] for x in rat):.2f}, of lag:2 from {min(x[3] for x in rat):.2f} to {max(x[3] for x in rat):.2f}.\n")

        # ---- the linear chain: gradient error and Nesterov-input error
        gr = grad_rows(parts, VAR_ORDER[1:])
        rows = []
        for v in VAR_ORDER[1:]:
            if v not in gr:
                continue
            sg, sn = gr[v]
            a2 = (1 - MU * MU) ** 2
            rows.append([v, fmt(sg["p1"] / gr["_d2"]), fmt(sg["p1"] / gr["_g2"]), fmt(sg["rho1"], 2), fmt(sg["rho2"], 2),
                         fmt(sg["f16"], 2), fmt(sn["p1"] / (a2 * gr["_d2"])), fmt(sn["rho1"], 2), fmt(sn["rho2"], 2),
                         fmt(sn["f4"], 2), fmt(sn["f16"], 2), fmt(sn["fT"], 2),
                         fmt(sn["p1"] * sn["f16"] / (a2 * gr["_d2"])), fmt(sn["p1"] * sn["fT"] / (a2 * gr["_d2"]))])
        md.append("### Linear part of the chain: error of the applied gradient and of the Nesterov input N (pooled, weight s²)\n")
        md.append(f"Units: gradient error power in units of the batch noise of G, |d|² = |a − b|²/4 "
                  f"(|d|²/|G|² = {gr['_d2'] / gr['_g2']:.3f}); N error in units of the one-step batch noise of N, (1 − μ²)²|d|².\n")
        md.append(table(["variant", "\\|ΔG\\|² / \\|d\\|²", "\\|ΔG\\|² / \\|G\\|²", "ΔG ρ1", "ΔG ρ2", "ΔG f16", "\\|ΔN\\|² / noise",
                         "ΔN ρ1", "ΔN ρ2", "ΔN f4", "ΔN f16", "ΔN fT", "ΔN P16", "ΔN PT"], rows) + "\n")

        # ---- per bin
        br = bin_rows(parts, VAR_ORDER)
        dn = br["_dn"]
        md.append("### Per rank bin of the undisturbed update's basis (polar; blocks of 16 steps, basis of N at the block start)\n")
        md.append(f"Share of d_noise² per bin (one step, at the block starts): " +
                  ", ".join(f"{b} {x:.3f}" for b, x in zip(BIN_LABELS, dn / dn.sum())) + "\n")
        for title, fn, nd in (
                ("One-step e_O² per bin / d_noise² of the same bin (block start, the bin's own basis)", lambda o: o["own"] / dn, 3),
                ("Share of the bin in the variant's e_O² (block start)", lambda o: o["own"] / o["own"].sum(), 3),
                ("Lag-1 autocorrelation ρ1 of the error per bin", lambda o: o["rho1"], 2),
                ("Lag-2 autocorrelation ρ2 of the error per bin", lambda o: o["rho2"], 2),
                ("f16 per bin (|sum of 16 errors|² / sum of 16 |error|²)", lambda o: o["f16"], 2),
                ("P16 per bin: power per step of the 16-step sum / d_noise² of the same bin", lambda o: o["P16"] / dn, 3),
                ("Share of the bin in the variant's P16", lambda o: o["P16"] / o["P16"].sum(), 3)):
            rows = []
            for v in VAR_ORDER:
                if v in br:
                    x = fn(br[v])
                    rows.append([v] + [fmt(float(y), nd) for y in x])
            md.append(f"**{title}**\n")
            md.append(table(["variant"] + list(BIN_LABELS), rows) + "\n")
        for v in VAR_ORDER:
            if v in br:
                o = br[v]
                for bi, bl in enumerate(BIN_LABELS):
                    csv_bin.append(",".join(str(x) for x in [win, v, bl, o["own"][bi] / dn[bi], o["own"][bi] / o["own"].sum(),
                                                               o["rho1"][bi], o["rho2"][bi], o["f4"][bi], o["f16"][bi],
                                                               o["P16"][bi] / dn[bi]]))

        # ---- (3) head / bulk consistency
        md.append("### Head and bulk of the gradient in the undisturbed run's proxy basis: lag cosines\n")
        md.append("Own basis: part_t cut in the basis of step t, part_{t+k} in the basis of step t+k (what lag:d mixes). "
                  "Fixed basis: the projector of step t applied to the gradients of steps t and t+k. whole = ⟨x_t, x_{t+k}⟩ / "
                  "(|x_t||x_{t+k}|) of the mean gradient; signal = the same numerator / √(⟨x^a,x^b⟩_t ⟨x^a,x^b⟩_{t+k}). "
                  "Raw sums over parts and steps.\n")
        rows = []
        for gname, kinds in KIND_GROUPS:
            grp = [p for p in parts if kinds is None or p["kind"] in kinds]
            if not grp:
                continue
            cw = consistency(grp, "gram_ab")
            chd = consistency(grp, "gram_head")
            cb = consistency(grp, "gram_bulk")
            fb = fixed_basis(grp)
            for nm, c, f in (("whole G", cw, None), ("head", chd, fb["head"]), ("bulk", cb, fb["bulk"])):
                rows.append([gname, nm, fmt(c["energy"] / cw["energy"]), fmt(c["r"]),
                             " / ".join(fmt(c[f"w{k}"], 2) for k in (1, 2, 3)),
                             " / ".join(fmt(c[f"s{k}"], 2) for k in (1, 2, 3)),
                             " / ".join(fmt(f[f"w{k}"], 2) for k in (1, 2, 3)) if f else "",
                             " / ".join(fmt(f[f"s{k}"], 2) for k in (1, 2, 3)) if f else ""])
        md.append(table(["kind", "part", "share of \\|G\\|²", "noise/signal r", "own basis, whole lag 1 / 2 / 3",
                         "own basis, signal 1 / 2 / 3", "fixed basis, whole 1 / 2 / 3", "fixed basis, signal 1 / 2 / 3"],
                        rows) + "\n")
        onestep_table(parts, a.onestep, win, md)
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag
    open(os.path.join(a.out, f"offline_replay{tag}_tables.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(a.out, f"offline_replay{tag}_variants.csv"), "w").write("\n".join(csv_var) + "\n")
    open(os.path.join(a.out, f"offline_replay{tag}_parts.csv"), "w").write("\n".join(csv_part) + "\n")
    open(os.path.join(a.out, f"offline_replay{tag}_bins.csv"), "w").write("\n".join(csv_bin) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
