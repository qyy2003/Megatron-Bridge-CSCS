#!/usr/bin/env python3
"""Ping-pong toy, Part 1: CPU numpy simulations of Muon's step hop (claims C1-C7, toy/LOG.md).

Model (one direction): x = distance to the optimum, loss h x^2 / 2, gradient g = h x + xi.
Megatron's Muon with Nesterov (lerp form, as in the codec bench):
    M_t = mu M_{t-1} + (1 - mu) g_t,   N_t = lerp(g_t, M_t, mu) = (1 - mu^2) g_t + mu^2 M_{t-1},
    x_{t+1} = x_t - c eta phi(N_t),  phi = sign (Muon),  mu = 0.95.
Comparison filters: "none" (N = g) and "hb" (heavy ball, N = M_t). Filter from g to N:
H(z) = (1 - mu)(1 + mu - mu z^-1) / (1 - mu z^-1), H(1) = 1, H(-1) = (1 - mu)(1 + 2 mu)/(1 + mu) = 0.0744.
Two datacenters: xi = (xi_a + xi_b) / 2; s = noise std of the synced gradient g (each DC: sqrt(2) s).
Monitor (as trace_rank.py): direction sign(N^a) with N^a built from DC a's gradient and the shared
momentum; before = DC b's gradient along it; after = next synced gradient along it; uphill = after < 0.
Units: h = 1, c eta = 1 unless stated, so rho = h eta / s = 1 / s.

Corrected predictions (toy/LOG.md desk analysis):
  C1 at constant eta x stays on x0 + c eta Z; period-2 hop only for offsets in a band of width
     H(-1) c eta; period-4 orbit (0, -c eta, 0, +c eta) only for |q| < |Im H(i)| c eta; warmup test.
  C3 E[x sign N] = c eta / 2 exactly at stationarity -> after/before = (D - (c eta)^2)/(D + (c eta)^2),
     D = E[x_t^2 - x_{t+1}^2], i.e. -1 at stationarity for any noise (replaces the old +0.9).
  C4 boundary layer phi = sat(n / w), w = (1 - mu) h^ eta / k: stable iff 0 < k h / h^ < 1.345,
     deadbeat at k = 1; residual hop amplitude alpha c eta / (2 (1 - 0.744 (1 - alpha) k)).
  C6 valley equilibrium h c^2 = (8 a / (beta^2 eta^2)) ln(h0 / h) (only for the centred hop).
  C7 matrix toy: rank fronts; boundary-layer controller (oracle / online curvature), residual hop,
     and a variant that shortens only rank bins whose after/before is ~ -1.

Usage:  python pingpong_toy.py {c1,c2,c3,c4,c5,c6,c7,all,r2} [--out DIR] [--workers N]
(r2 = Part 2 rerun of C2, C4 linear, C6, C7 after the fixes listed in toy/LOG.md "Part 2".)
Each check prints PASS / FAIL (against its predicted number and tolerance) or INFO (no prediction).
CSVs go to --out (default: ../data next to this script); all checks also to checks.csv.
"""
import argparse
import cmath
import csv
import math
import os
import sys
import time
import traceback

import numpy as np

MU = 0.95
FILTERS = ("none", "hb", "nest")
SQ2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------- filter algebra
def kappa(f, mu=MU):
    """Weight of the fresh gradient in N (so N^a = N + kappa (g^a - g))."""
    return {"none": 1.0, "hb": 1.0 - mu, "nest": 1.0 - mu * mu}[f]


def Hz(f, z, mu=MU):
    zi = 1.0 / z
    if f == "none":
        return complex(1.0)
    if f == "hb":
        return (1 - mu) / (1 - mu * zi)
    return (1 - mu) * (1 + mu - mu * zi) / (1 - mu * zi)


def Hm1(f, mu=MU):
    return Hz(f, -1.0, mu).real


def p4_half(f, mu=MU):
    """Half-width of the offset band |q| < . that admits the period-4 orbit (q, q-1, q, q+1)."""
    z = Hz(f, 1j, mu)
    ph = cmath.phase(z)
    if -math.pi / 2 < ph < 0:
        return min(-z.imag, z.real)
    return 0.0


def lag_tau(f, mu=MU):
    return {"none": 0.0, "hb": mu / (1 - mu), "nest": mu * mu / (1 - mu)}[f]


def fstep(f, M, g, mu=MU):
    """One filter step: returns (N_t, M_t)."""
    if f == "none":
        return g, M
    Mn = mu * M + (1 - mu) * g
    if f == "hb":
        return Mn, Mn
    return (1 - mu * mu) * g + mu * mu * M, Mn


KSTAB = 2 * (1 + MU) / (1 + 2 * MU)          # 1.3448: BL linear-zone stability limit
G744 = (1 + 2 * MU) / (2 * (1 + MU))         # 0.7436 = 1 / KSTAB


# ----------------------------------------------------------------------------- bookkeeping
def fmt(v):
    if isinstance(v, (tuple, list)):
        return "[" + ", ".join(fmt(u) for u in v) + "]"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "%.5g" % float(v)
    return str(v)


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, claim, name, measured, predicted, tol=None, mode="abs", note=""):
        m, p = measured, predicted
        try:
            if mode == "info":
                ok = None
            elif isinstance(m, (float, np.floating)) and not np.isfinite(m):
                ok = False
            elif mode == "abs":
                ok = abs(m - p) <= tol
            elif mode == "rel":
                ok = abs(m - p) <= tol * abs(p)
            elif mode == "range":
                ok = p[0] <= m <= p[1]
            elif mode == "ge":
                ok = m >= p
            elif mode == "le":
                ok = m <= p
            elif mode == "bool":
                ok = bool(m) == bool(p)
            else:
                raise ValueError(mode)
        except Exception:  # noqa: BLE001 - a broken comparison is a failed check
            ok = False
        verdict = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append(dict(claim=claim, verdict=verdict, check=name, measured=fmt(m),
                              predicted=fmt(p) if mode != "info" else "",
                              tol=("" if tol is None else fmt(tol)), mode=mode, note=note))

    def info(self, claim, name, measured, note=""):
        self.add(claim, name, measured, None, mode="info", note=note)


def newres():
    return dict(csv={}, checks=Checks(), data={})


def add_csv(R, name, header, rows):
    if name in R["csv"]:
        R["csv"][name][1].extend(rows)
    else:
        R["csv"][name] = (header, list(rows))


def period_of(tail, maxP=64, tol=None):
    """Minimal period (<= maxP) of each column of tail (W, L); 0 if none."""
    per = np.zeros(tail.shape[1], dtype=np.int64)
    for P in range(1, maxP + 1):
        d = tail[P:] - tail[:-P]
        eq = np.all(d == 0, axis=0) if tol is None else np.all(np.abs(d) <= tol, axis=0)
        per[eq & (per == 0)] = P
    return per


def loginterp_cross(xs, ys, level):
    """First crossing of ys >= level (xs ascending, log-interpolated in xs); nan if none."""
    for i in range(len(xs)):
        if ys[i] >= level:
            if i == 0:
                return float(xs[0])
            x0, x1, y0, y1 = math.log(xs[i - 1]), math.log(xs[i]), ys[i - 1], ys[i]
            return float(math.exp(x0 + (level - y0) * (x1 - x0) / (y1 - y0)))
    return float("nan")


# ============================================================================= C1: lattice, bands
def task_c1_lattice(f, seed=1):
    """Deterministic (s = 0) Muon at constant step from far (ramp momentum) or near (random M)."""
    R = newres(); ck = R["checks"]
    nq = 2000
    q = (np.arange(nq) + 0.37) / nq                    # lattice offset of x, in [0, 1)
    hm, w4 = Hm1(f), p4_half(f)
    qc = np.where(q < 0.5, q, q - 1.0)                 # offset wrapped to [-1/2, 1/2)
    band2 = np.abs(q - 0.5) < hm / 2                   # hop points q-1, q; centre q - 1/2
    band4 = np.abs(qc) < w4
    rng = np.random.default_rng(seed)
    T, W = 4000, 256
    rows = []
    for init in ("far", "near"):
        if init == "far":
            n = np.full(nq, 300, dtype=np.int64); M = q + 300.0
        else:
            n = rng.integers(-3, 4, nq).astype(np.int64); M = rng.uniform(-3, 3, nq)
        tail = np.empty((W, nq), dtype=np.int64)
        for t in range(T):
            N, M = fstep(f, M, q + n)
            n = n - np.sign(N).astype(np.int64)
            if t >= T - W:
                tail[t - (T - W)] = n
        per = period_of(tail)
        xt = q[None, :] + tail
        cen, mx2 = xt.mean(0), (xt ** 2).mean(0)
        rows += [[f, init, q[i], int(per[i]), cen[i], mx2[i], int(band2[i]), int(band4[i])]
                 for i in range(nq)]
        p2, p4 = per == 2, per == 4
        tag = "%s/%s" % (f, init)
        ck.add("C1", tag + ": period-2 lanes outside the band |q-1/2| < H(-1)/2 (must be 0)",
               int(np.sum(p2 & ~band2)), 0, tol=0)
        ck.add("C1", tag + ": period-4 lanes outside |q| < |Im H(i)| (must be 0)",
               int(np.sum(p4 & ~band4)), 0, tol=0)
        if p2.any():
            ck.add("C1", tag + ": hop centre = q - 1/2 (max error, period-2 lanes)",
                   float(np.max(np.abs(cen[p2] - (q[p2] - 0.5)))), 0.0, tol=1e-9)
            ck.add("C1", tag + ": hop loss = h(c eta)^2/8 (1 + 4 delta^2) (max error of mean x^2)",
                   float(np.max(np.abs(mx2[p2] - (0.25 + cen[p2] ** 2)))), 0.0, tol=1e-9)
        if init == "far":
            ck.add("C1", tag + ": share of offsets ending in the period-2 hop = H(-1)",
                   float(p2.mean()), hm, tol=0.005)
            ck.add("C1", tag + ": in-band offsets that reach the hop", float(p2[band2].mean()), 1.0,
                   tol=0.02)
            ck.add("C1", tag + ": share ending in period 4 = 2|Im H(i)|", float(p4.mean()), 2 * w4,
                   tol=0.005)
        else:
            ck.info("C1", tag + ": share ending in period 2 / period 4",
                    (float(p2.mean()), float(p4.mean())))
        other = ~(p2 | p4)
        hist = {P: int(np.sum(per == P)) for P in (6, 8, 10, 12)}
        ck.info("C1", tag + ": periods (2, 4, 6, 8, 10, 12, other<=64, none)",
                (int(p2.sum()), int(p4.sum()), hist[6], hist[8], hist[10], hist[12],
                 int(np.sum(other & (per > 0)) - sum(hist.values())), int(np.sum(per == 0))))
        ck.info("C1", tag + ": mean excess over all offsets / h(c eta)^2/8",
                float(mx2.mean() / 0.25),
                note="non-hop lanes: median %.3g, max %.3g" % (
                    float(np.median(mx2[~p2] / 0.25)) if (~p2).any() else float("nan"),
                    float(np.max(mx2[~p2] / 0.25)) if (~p2).any() else float("nan")))
    add_csv(R, "c1_lattice.csv", ["filter", "init", "q", "period", "centre", "mean_x2", "band2",
                                  "band4"], rows)
    return R


def task_c1_warmup(f, seed=2):
    """Rising step (linear warmup to c eta = 1 over Tw steps), then 3000 constant steps."""
    R = newres(); ck = R["checks"]
    nl = 2000
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.uniform(20, 200, nl), rng.uniform(-2, 2, nl)])
    grp = np.array(["far"] * nl + ["near"] * nl)
    hm = Hm1(f)
    rows = []
    shares = {}
    for Tw in (0, 100, 300, 1000):
        T, W = Tw + 3000, 256
        x, M = x0.copy(), x0.copy()
        tail = np.empty((W, 2 * nl))
        for t in range(T):
            eta = 1.0 if Tw == 0 else min(1.0, (t + 1) / Tw)
            N, M = fstep(f, M, x)
            x = x - eta * np.sign(N)
            if t >= T - W:
                tail[t - (T - W)] = x
        per = period_of(tail, tol=1e-7)
        cen, mx2 = tail.mean(0), (tail ** 2).mean(0)
        rows += [[f, Tw, grp[i], x0[i], int(per[i]), cen[i], mx2[i]] for i in range(2 * nl)]
        p2 = per == 2
        ck.add("C1w", "%s Tw=%d: period-2 lanes with |centre| >= H(-1)/2 (must be 0)" % (f, Tw),
               int(np.sum(p2 & (np.abs(cen) >= hm / 2 + 1e-9))), 0, tol=0)
        for gname in ("far", "near"):
            sel = grp == gname
            sh2, sh4 = float(p2[sel].mean()), float((per == 4)[sel].mean())
            shares[(Tw, gname)] = sh2
            if Tw == 0:
                ck.add("C1w", "%s const eta, %s start: period-2 share = H(-1)" % (f, gname), sh2, hm,
                       tol=0.02)
            elif Tw >= 300:
                ck.add("C1w", "%s Tw=%d, %s start: warmup raises the period-2 share above 2 H(-1)"
                       " (desk prediction: the band widens with eta and captures)" % (f, Tw, gname),
                       sh2, min(1.0, 2 * hm), mode="ge")
            ck.info("C1w", "%s Tw=%d, %s start: shares period 2 / period 4 / mean x^2/(1/4)"
                    % (f, Tw, gname), (sh2, sh4, float(mx2[sel].mean() / 0.25)))
    add_csv(R, "c1_warmup.csv", ["filter", "Tw", "start", "x0", "period", "centre", "mean_x2"], rows)
    return R


# ============================================================================= C2: transient
def transient_stats(X, S, E):
    out = []
    for i in range(X.shape[1]):
        x, s = X[:, i], S[:, i]
        neg = np.nonzero(x < 0)[0]
        if len(neg) == 0:
            out.append((np.nan,) * 6 + ([],)); continue
        tc = int(neg[0])
        rv = np.nonzero(s[tc:] < 0)[0]
        if len(rv) == 0:
            out.append((np.nan,) * 6 + ([],)); continue
        tr = tc + int(rv[0])
        lag, over = tr - tc, -x[tr]
        big = np.nonzero(np.abs(x) > 1.5 * E)[0]
        settle = (int(big[-1]) + 1 - tc) if len(big) else 0
        ch = np.nonzero(s[tc + 1:] != s[tc:-1])[0] + tc + 1
        A = np.abs(x[ch]); sel = A > 3 * E[ch]
        taud = np.nan
        if sel.sum() >= 3:
            sl = np.polyfit(ch[sel].astype(float), np.log(A[sel]), 1)[0]
            taud = -1.0 / sl if sl < 0 else np.inf
        out.append((lag, over, over / E[tc], settle, taud, int(sel.sum()), list(A[sel][:6])))
    return out


def task_c2():
    R = newres(); ck = R["checks"]
    q = (np.arange(64) + 0.37) / 64
    variants = [("const", 0, 0.0)] + [("warm%d_cross%.1f" % (Tw, fr), Tw, fr)
                                      for Tw in (100, 300, 1000) for fr in (0.5, 1.0)]
    trows, srows = [], []
    for f in FILTERS:
        tau = lag_tau(f)
        for name, Tw, fr in variants:
            if Tw == 0:
                x0, T = 300.0 + q, 1500
            else:
                tc = int(fr * Tw); x0, T = tc * (tc + 1) / (2.0 * Tw) + q, Tw + 1500
            x, M = x0.copy(), x0.copy()
            X = np.empty((T, len(q))); S = np.empty((T, len(q))); E = np.empty(T)
            for t in range(T):
                eta = 1.0 if Tw == 0 else min(1.0, (t + 1) / Tw)
                N, M = fstep(f, M, x); s = np.sign(N)
                X[t], S[t], E[t] = x, s, eta
                x = x - eta * s
            st = transient_stats(X, S, E)
            arr = np.array([r[:6] for r in st], dtype=float)
            lag, over, over_eta, settle, taud, next_ = (np.nanmean(arr[:, j]) for j in range(6))
            taud_med = float(np.nanmedian(arr[:, 4])) if np.isfinite(arr[:, 4]).any() else np.nan
            ext = st[0][6]
            srows.append([f, name, Tw, fr, lag, over, over_eta, settle, taud_med, next_] +
                         [ext[j] if j < len(ext) else "" for j in range(6)])
            trows += [[f, name, t, X[t, 0], S[t, 0], E[t]] for t in range(T)]
            tag = "%s/%s" % (f, name)
            if Tw == 0:
                ck.add("C2", tag + ": reversal lag (steps from g flip to N flip) = mu^2/(1-mu) "
                       "(Nesterov) | mu/(1-mu) (HB) | 0", lag, tau, tol=1.5)
                ck.add("C2", tag + ": overshoot / (c eta) in [tau, tau+1)", over, tau + 0.5, tol=1.0)
                if f != "none":
                    ck.add("C2", tag + ": OLD prediction: settling time to |x| <= 1.5 c eta, 'order "
                           "1/(1-mu) = 20'", settle, (10.0, 40.0), mode="range")
                    ck.add("C2", tag + ": OLD prediction: exponential decay time of the swing "
                           "extremes, 'order 20'", taud_med, (10.0, 40.0), mode="range")
                    ck.info("C2", tag + ": swing extremes |x| of lane 0 (first 6 above 3 c eta)",
                            tuple(round(float(a), 2) for a in ext))
                    # Part 2: time to enter the final cycle (lattice index, exact) and final periods
                    tc_l = np.argmax(X < 0, axis=0)
                    Ilat = np.round(X - q[None, :]).astype(np.int64)    # lattice index (eta = 1)
                    per = period_of(Ilat[-256:], maxP=128)
                    tent, sett = [], []
                    for i in range(len(q)):
                        if per[i] == 0:
                            continue
                        P = int(per[i])
                        mism = np.nonzero(Ilat[P:, i] != Ilat[:-P, i])[0]
                        tent.append((int(mism[-1]) + 1 if len(mism) else 0) - int(tc_l[i]))
                        if np.max(np.abs(X[-256:, i])) <= 1.5:
                            sett.append(arr[i, 3])
                    hist = {int(P): int(np.sum(per == P)) for P in sorted(set(per.tolist()))}
                    ck.info("C2", tag + ": final period histogram over 64 lanes {period: lanes} "
                            "(0 = none <= 128)", hist)
                    ck.info("C2", tag + ": steps from first crossing to entering the final cycle: "
                            "median, IQR, max", (float(np.median(tent)) if tent else np.nan,
                                                 tuple(np.percentile(tent, [25, 75]).round(1))
                                                 if tent else (), max(tent) if tent else np.nan))
                    ck.info("C2", tag + ": lanes whose final cycle stays within |x| <= 1.5 c eta, and "
                            "their median settling time", (len(sett), float(np.median(sett))
                                                           if sett else np.nan))
            else:
                ck.info("C2", tag + ": lag / overshoot (units of eta at crossing) / settle steps / "
                        "decay time", (lag, over_eta, settle, taud_med))
    add_csv(R, "c2_traj.csv", ["filter", "variant", "t", "x", "sign_N", "eta"], trows)
    add_csv(R, "c2_summary.csv", ["filter", "variant", "Tw", "cross_frac", "lag", "overshoot",
                                  "overshoot_over_eta", "settle", "decay_time_median",
                                  "n_extremes"] + ["ext%d" % j for j in range(6)], srows)
    return R


# ============================================================================= C3/C5: stationary
STAT_KEYS = ("y2", "ys", "yns", "ysab", "ynsab", "ssab", "ins", "xis", "bef_raw", "s", "y", "ss1",
             "up", "aft_raw", "nup")


def stationary(f, rho, v, q, T_burn, T_meas, seed, chunk=1000, mu=MU):
    """Plain Muon (sign) with filter f; lanes = arrays rho (inf -> s = 0), drift v, start offset q.
    h = 1, c eta = 1. Returns per-lane sums (normalised) of the monitor quantities."""
    rng = np.random.default_rng(seed)
    L = len(rho)
    s = np.where(np.isfinite(rho), 1.0 / np.where(np.isfinite(rho), rho, 1.0), 0.0)
    sd = SQ2 * s
    kap = kappa(f, mu)
    y = np.asarray(q, float).copy(); M = y.copy()
    A = {k: np.zeros(L) for k in STAT_KEYS}
    psa = psb = ps = None
    y_start = None
    total, t = T_burn + T_meas, 0
    while t < total:
        nb = min(chunk, total - t)
        Z = rng.standard_normal((nb, 2, L))
        for i in range(nb):
            xa = Z[i, 0] * sd; xb = Z[i, 1] * sd; xi = 0.5 * (xa + xb)
            g = y + xi
            meas = t >= T_burn
            if meas and psa is not None:
                aa, ab = psa * g, psb * g
                A["up"] += (aa < 0); A["up"] += (ab < 0)
                A["aft_raw"] += aa + ab; A["nup"] += 2
            N, Mn = fstep(f, M, g, mu)
            sg = np.sign(N)
            sa = np.sign(N + kap * (xa - xi)); sb = np.sign(N + kap * (xb - xi))
            yn = y - sg - v
            if meas:
                if y_start is None:
                    y_start = y.copy()
                sab = sa + sb
                A["y2"] += y * y; A["ys"] += y * sg; A["yns"] += yn * sg
                A["ysab"] += y * sab; A["ynsab"] += yn * sab; A["ssab"] += sg * sab
                A["ins"] += sg * g; A["xis"] += sg * xi
                A["bef_raw"] += sa * (y + xb) + sb * (y + xa)
                A["s"] += sg; A["y"] += y
                if ps is not None:
                    A["ss1"] += sg * ps
                psa, psb, ps = sa, sb, sg
            y, M = yn, Mn
            t += 1
    A["y_start"], A["y_end"], A["T"] = y_start, y, T_meas
    return A


def pooled(A, sel):
    """Pooled (ratio-of-sums) statistics over lanes sel; sums are per measured step."""
    T = A["T"]
    S = {k: float(np.sum(A[k][sel])) / T for k in STAT_KEYS if k not in ("up", "aft_raw", "nup")}
    n = float(np.sum(sel))
    nup = float(np.sum(A["nup"][sel]))
    out = dict(
        excess=0.5 * S["y2"] / n, d=S["ys"] / n, ratio_id=S["yns"] / S["ys"],
        ratio_cf=S["ynsab"] / S["ysab"],
        ratio_cf_raw=float(np.sum(A["aft_raw"][sel])) / nup / (S["bef_raw"] / (2 * n)),
        uphill=float(np.sum(A["up"][sel])) / nup, s_sa=S["ssab"] / (2 * n), ins=S["ins"] / n,
        xis=S["xis"] / n, Es=S["s"] / n, Ey=S["y"] / n, ss1=S["ss1"] * T / (T - 1) / n)
    return out


def task_c5(f, seed):
    """Noise sweep rho = h eta / s in 1e-3 .. 1e2, 32 lanes per rho with offsets on a grid."""
    R = newres(); ck = R["checks"]
    rhos = np.logspace(-3, 2, 21); reps = 32
    rho = np.repeat(rhos, reps)
    qg = (np.arange(reps) + 0.5) / reps
    q = np.tile(qg, len(rhos))
    A = stationary(f, rho, np.zeros_like(rho), q, T_burn=20000, T_meas=200000, seed=seed)
    hm = Hm1(f)
    inb = np.abs(q - 0.5) < hm / 2
    rows, res, resb = [], [], []
    for r in rhos:
        sel = rho == r
        P = pooled(A, sel); res.append(P)
        Pb = pooled(A, sel & inb) if np.any(sel & inb) else None; resb.append(Pb)
        s = 1.0 / r
        rows.append([f, r, P["excess"], P["excess"] / s, P["excess"] / P["ins"], P["d"],
                     P["ratio_id"], P["ratio_cf"], P["ratio_cf_raw"], P["uphill"], P["s_sa"],
                     P["ss1"], P["xis"] / s, P["ins"],
                     Pb["excess"] if Pb else "", Pb["uphill"] if Pb else "",
                     Pb["ratio_cf"] if Pb else "", int(np.sum(sel & inb))])
    add_csv(R, "c5_regimes.csv",
            ["filter", "rho", "excess", "excess_over_ceta_s", "excess_over_insample", "E_x_signN",
             "ratio_ideal", "ratio_crossfit", "ratio_crossfit_raw", "uphill", "E_s_sa",
             "E_s_s_lag1", "E_xi_s_over_s", "insample_slope", "excess_inband", "uphill_inband",
             "ratio_crossfit_inband", "n_inband"], rows)
    T = A["T"]
    lane_rows = [[f, rho[i], q[i], 0.5 * A["y2"][i] / T, A["up"][i] / max(A["nup"][i], 1),
                  A["ynsab"][i] / A["ysab"][i]] for i in range(len(rho)) if rho[i] >= 1.0]
    add_csv(R, "c5_lanes.csv", ["filter", "rho", "q", "excess", "uphill", "ratio_crossfit"],
            lane_rows)
    # ---- C3: exact stationary identity, across the sweep
    dev_d = max(abs(2 * P["d"] - 1) for P in res)
    dev_r = max(abs(P["ratio_id"] + 1) for P in res)
    bterm = float(np.max(np.abs(A["y_end"] ** 2 - A["y_start"] ** 2)) / (2 * T))
    ck.add("C3", "%s: E[x sign N] = c eta/2 at stationarity, max |2E/(c eta) - 1| over rho" % f,
           dev_d, 0.0, tol=0.02, note="boundary term max |x_T^2-x_0^2|/(2T) = %.3g" % bterm)
    ck.add("C3", "%s: after/before (same direction) = -1 for every rho, max |ratio + 1|" % f,
           dev_r, 0.0, tol=0.04)
    ck.add("C3", "%s: monitor after/before (cross-fit) at rho = 100" % f, res[-1]["ratio_cf"], -1.0,
           tol=0.05)
    if f == "nest":
        ck.add("C3", "nest: OLD prediction (brief C5) cross-fit ratio at small rho = +0.9",
               res[0]["ratio_cf"], 0.9, tol=0.2, note="corrected prediction: about -1")
    ck.info("C3", "%s: cross-fit ratio at rho = 1e-3, 1e-2, 0.1, 1, 10, 100" % f,
            tuple(round(res[i]["ratio_cf"], 3) for i in (0, 4, 8, 12, 16, 20)))
    ck.info("C3", "%s: E[s s^a] (agreement of the update sign with DC a's sign) at the same rho" % f,
            tuple(round(res[i]["s_sa"], 3) for i in (0, 4, 8, 12, 16, 20)))
    # ---- C5
    if resb[-1] is not None:
        qb = q[(rho == rhos[-1]) & inb]
        pred = float(np.mean(0.125 + 0.5 * (qb - 0.5) ** 2))
        ck.add("C5", "%s: rho = 100, in-band offsets: excess = h(c eta)^2/8 (1+4 delta^2)" % f,
               resb[-1]["excess"], pred, tol=0.03, mode="rel")
        ck.add("C5", "%s: rho = 100, in-band offsets: uphill -> 1" % f, resb[-1]["uphill"], 0.95,
               mode="ge")
    ck.add("C5", "%s: rho = 100, all offsets: excess = h(c eta)^2/8 (brief; corrected: offset-"
           "dependent)" % f, res[-1]["excess"], 0.125, tol=0.05, mode="rel")
    ck.add("C5", "%s: rho = 100, all offsets: uphill >= 0.9" % f, res[-1]["uphill"], 0.9, mode="ge")
    small = res[0]
    if f == "none":
        ck.add("C5", "none: rho = 1e-3 excess / (c eta s) = 0.313", small["excess"] * rhos[0],
               0.3133, tol=0.10, mode="rel")
        ck.add("C5", "none: rho = 1e-3 excess / (eta in-sample slope) = pi/8",
               small["excess"] / small["ins"], math.pi / 8, tol=0.10, mode="rel")
    elif f == "nest":
        ck.add("C5", "nest: rho = 1e-3 excess / (c eta s) ~ 1.2", small["excess"] * rhos[0], 1.2,
               tol=0.20, mode="rel")
        ck.add("C5", "nest: rho = 1e-3 excess / (eta in-sample slope) ~ 2.7",
               small["excess"] / small["ins"], 2.7, tol=0.20, mode="rel")
    else:
        ck.info("C5", "hb: rho = 1e-3 excess/(c eta s), excess/in-sample",
                (small["excess"] * rhos[0], small["excess"] / small["ins"]))
    up = [P["uphill"] for P in res]
    r90 = loginterp_cross(rhos, up, 0.9)
    upb = [Pb["uphill"] if Pb else 0.0 for Pb in resb]
    r90b = loginterp_cross(rhos, upb, 0.9)
    if f == "nest":
        ck.add("C5", "nest: clean hop (uphill >= 0.9) from rho ~ 5", r90, (5 / 1.5, 5 * 1.5),
               mode="range", note="in-band lanes: rho %.3g" % r90b)
    elif f == "none":
        ck.add("C5", "none: clean hop (uphill >= 0.9) from rho ~ 2", r90, (2 / 1.5, 2 * 1.5),
               mode="range", note="in-band lanes: rho %.3g" % r90b)
    else:
        ck.info("C5", "hb: uphill >= 0.9 from rho (all / in-band)", (r90, r90b))
    ratio = [P["excess"] / P["ins"] for P in res]
    lo = [i for i in range(len(rhos) - 1) if (ratio[i] - 0.66) * (ratio[i + 1] - 0.66) <= 0]
    hi = [i for i in range(len(rhos) - 1) if (ratio[i] - 0.72) * (ratio[i + 1] - 0.72) <= 0]

    def cross(i, lev):
        x0, x1 = math.log(rhos[i]), math.log(rhos[i + 1])
        dr = ratio[i + 1] - ratio[i]
        return math.exp(x0 if dr == 0 else x0 + (lev - ratio[i]) * (x1 - x0) / dr)
    ck.info("C5", "%s: rho where excess / in-sample = 0.66 .. 0.72 (0.8B at step 1,000)" % f,
            ([round(cross(i, 0.66), 4) for i in lo], [round(cross(i, 0.72), 4) for i in hi]))
    ck.info("C5", "%s: excess/in-sample at rho = 1e-3, 1e-2, 0.1, 1, 10, 100" % f,
            tuple(round(ratio[i], 3) for i in (0, 4, 8, 12, 16, 20)))
    return R


def task_c3_transient(seed=11):
    """Ensemble approach from x0 = 50: after/before vs (D - 1)/(D + 1) per step."""
    R = newres(); ck = R["checks"]
    f, Lr, T = "nest", 4096, 600
    rng = np.random.default_rng(seed)
    rows, maxdev = [], 0.0
    for rho in (np.inf, 10.0, 1.0):
        s = 0.0 if not np.isfinite(rho) else 1.0 / rho
        y = 50.0 + rng.uniform(0, 1, Lr); M = y.copy()
        kap = kappa(f)
        for t in range(T):
            xa = rng.standard_normal(Lr) * SQ2 * s; xb = rng.standard_normal(Lr) * SQ2 * s
            xi = 0.5 * (xa + xb)
            N, M = fstep(f, M, y + xi)
            sg = np.sign(N); sa = np.sign(N + kap * (xa - xi))
            yn = y - sg
            D = float(np.mean(y * y - yn * yn))
            bef, aft = float(np.mean(y * sg)), float(np.mean(yn * sg))
            ratio = aft / bef if abs(bef) > 1e-9 else np.nan
            pred = (D - 1) / (D + 1)
            bcf, acf = float(np.mean(y * sa)), float(np.mean(yn * sa))
            if np.isfinite(ratio):
                maxdev = max(maxdev, abs(ratio - pred))
            rows.append([rho, t, D, ratio, pred, acf / bcf if abs(bcf) > 1e-9 else np.nan,
                         float(np.mean(y * y))])
            y = yn
    add_csv(R, "c3_transient.csv", ["rho", "t", "Delta", "ratio_ideal", "pred_(D-1)/(D+1)",
                                    "ratio_crossfit", "mean_x2"], rows)
    ck.add("C3", "nest transient: after/before = (D-(c eta)^2)/(D+(c eta)^2), max |error|", maxdev,
           0.0, tol=1e-9)
    return R


def task_c3_drift(seed=12):
    """Optimum drifting at v per step: identity after/before = (d - c eta - v E[s]) / d."""
    R = newres(); ck = R["checks"]
    rhos, vs, reps = (10.0, 1.0, 0.1), (0.0, 0.01, 0.03, 0.1, 0.3), 16
    rho = np.repeat(np.array([[r] * len(vs) for r in rhos]).ravel(), reps)
    v = np.repeat(np.array([vs] * len(rhos)).ravel(), reps)
    q = np.tile((np.arange(reps) + 0.5) / reps, len(rhos) * len(vs))
    A = stationary("nest", rho, v, q, T_burn=20000, T_meas=100000, seed=seed)
    rows, maxdev = [], 0.0
    for r in rhos:
        for vv in vs:
            sel = (rho == r) & (v == vv)
            P = pooled(A, sel)
            ident = (P["d"] - 1.0 - vv * P["Es"]) / P["d"]
            maxdev = max(maxdev, abs(P["ratio_id"] - ident))
            rows.append([r, vv, P["d"], P["Es"], P["Ey"], P["ratio_id"], ident, P["ratio_cf"],
                         P["uphill"], P["excess"]])
    add_csv(R, "c3_drift.csv", ["rho", "v", "E_y_signN", "E_signN", "E_y_lag", "ratio_ideal",
                                "identity", "ratio_crossfit", "uphill", "mean_y2_half"], rows)
    ck.add("C3", "nest drift: after/before = (d - c eta - v E[s])/d, max |error|", maxdev, 0.0,
           tol=1e-6)
    ck.info("C3", "nest drift rho=1: ratio (ideal) at v = 0, .01, .03, .1, .3",
            tuple(round(rw[5], 3) for rw in rows if rw[0] == 1.0))
    ck.info("C3", "nest drift rho=1: uphill at v = 0, .01, .03, .1, .3",
            tuple(round(rw[8], 3) for rw in rows if rw[0] == 1.0))
    return R


# ============================================================================= C4: boundary layer
def bl_roots_radius(k, mu=MU):
    a1, a0 = -(1 + mu) * (1 - k), mu * (1 - k)
    disc = a1 * a1 - 4 * a0 + 0j
    r1, r2 = (-a1 + np.sqrt(disc)) / 2, (-a1 - np.sqrt(disc)) / 2
    return np.maximum(np.abs(r1), np.abs(r2))


def bl_linear_var(k, r=1.0, mu=MU):
    """Stationary Var(x) per unit noise variance of the linear zone (gain k h / h^ = k / r)."""
    G = k / ((1 - mu) * r)
    A = np.array([[1 - G * (1 - mu * mu), -G * mu * mu], [1 - mu, mu]])
    B = np.array([-G * (1 - mu * mu), 1 - mu])
    P = np.zeros((2, 2)); BB = np.outer(B, B)
    for _ in range(200000):
        Pn = A @ P @ A.T + BB
        if np.max(np.abs(Pn - P)) < 1e-15 * max(1.0, np.max(np.abs(Pn))):
            P = Pn; break
        P = Pn
    return float(P[0, 0])


def bl_engine(rho, wfix, alpha, q, T_burn, T_meas, seed, est=None, k=None, hinit=1.0,
              beta_ema=0.98, chunk=1000, mu=MU):
    """Nesterov Muon with phi = (1-alpha) sat(N/w) + alpha sign(N) (w <= 0: sign). h = eta = c = 1.
    est=None: w = wfix per lane. est in {'in','cf','cfp'}: w = (1-mu) h^/k with h^ from an EMA of the
    secant (before - after) / step: 'in' in-sample (update sign, same g); 'cf' cross-fit (DC a's sign,
    DC b's gradient) over |phi| (naive); 'cfp' cross-fit over phi*s^a (projected step)."""
    rng = np.random.default_rng(seed)
    L = len(rho)
    s = np.where(np.isfinite(rho), 1.0 / np.where(np.isfinite(rho), rho, 1.0), 0.0)
    sd = SQ2 * s
    kap = kappa("nest", mu)
    alpha = np.broadcast_to(np.asarray(alpha, float), (L,))
    y = np.asarray(q, float).copy(); M = y.copy()
    hh = np.full(L, float(hinit)); numE = hh.copy(); denE = np.ones(L)
    keys = ("y2", "ys", "yns", "ysab", "ynsab", "phis", "sat", "hh", "up", "nup", "hneg")
    A = {kk: np.zeros(L) for kk in keys}
    prev = None
    total, t = T_burn + T_meas, 0
    while t < total:
        nb = min(chunk, total - t)
        Z = rng.standard_normal((nb, 2, L))
        for i in range(nb):
            xa = Z[i, 0] * sd; xb = Z[i, 1] * sd; xi = 0.5 * (xa + xb)
            g = y + xi
            meas = t >= T_burn
            if prev is not None:
                ps, psa, psb, pbin, pbea, pabs, pphi = prev
                aa, ab = psa * g, psb * g
                if meas:
                    A["up"] += (aa < 0); A["up"] += (ab < 0); A["nup"] += 2
                if est is not None:
                    if est == "in":
                        num, den = pbin - ps * g, pabs
                    elif est == "cf":
                        num, den = pbea - aa, pabs
                    else:
                        num, den = pbea - aa, pphi * psa
                    numE = beta_ema * numE + (1 - beta_ema) * num
                    denE = beta_ema * denE + (1 - beta_ema) * den
                    ok = np.abs(denE) > 1e-12
                    hh = np.where(ok, numE / np.where(ok, denE, 1.0), hh)
            N, Mn = fstep("nest", M, g, mu)
            sg = np.sign(N)
            sa = np.sign(N + kap * (xa - xi)); sb = np.sign(N + kap * (xb - xi))
            if est is None:
                w = wfix
            else:
                w = np.where(hh > 0, (1 - mu) * hh / k, 0.0)
            wpos = w > 0
            sat = np.clip(N / np.where(wpos, w, 1.0), -1.0, 1.0)
            phi = np.where(wpos, (1 - alpha) * sat + alpha * sg, sg)
            yn = y - phi
            if meas:
                sab = sa + sb
                A["y2"] += y * y; A["ys"] += y * sg; A["yns"] += yn * sg
                A["ysab"] += y * sab; A["ynsab"] += yn * sab
                A["phis"] += np.abs(phi)
                A["sat"] += (~wpos) | (np.abs(N) >= w)
                A["hh"] += hh; A["hneg"] += hh <= 0
            prev = (sg, sa, sb, sg * g, sa * (y + xb), np.abs(phi), phi)
            y, M = yn, Mn
            t += 1
    for kk in keys:
        if kk not in ("up", "nup"):
            A[kk] = A[kk] / T_meas
    A["uphill"] = A["up"] / np.maximum(A["nup"], 1)
    return A


def bl_pool(A, sel):
    n = float(np.sum(sel))
    ys, yns = float(np.sum(A["ys"][sel])), float(np.sum(A["yns"][sel]))
    ysab, ynsab = float(np.sum(A["ysab"][sel])), float(np.sum(A["ynsab"][sel]))
    return dict(excess=0.5 * float(np.sum(A["y2"][sel])) / n,
                ratio_id=yns / ys if ys != 0 else np.nan,
                ratio_cf=ynsab / ysab if ysab != 0 else np.nan,
                uphill=float(np.sum(A["up"][sel])) / max(float(np.sum(A["nup"][sel])), 1.0),
                sat=float(np.mean(A["sat"][sel])), hh=float(np.mean(A["hh"][sel])),
                hneg=float(np.mean(A["hneg"][sel])), phis=float(np.mean(A["phis"][sel])))


def task_c4_linear():
    """k scan of the linear zone, deadbeat, sat from far vs k and h^/h, residual-hop amplitude."""
    R = newres(); ck = R["checks"]
    mu = MU
    # (a) k scan, pure linear map (no saturation), state (x, M_{t-1})
    kk = np.round(np.arange(0.0, 2.0 + 1e-9, 0.0005), 6)
    rad = bl_roots_radius(kk)
    x = np.full(len(kk), 0.3); M = np.full(len(kk), -0.2); lognorm = np.zeros(len(kk))
    T = 4000
    G = kk / (1 - mu)
    for t in range(T):
        N = (1 - mu * mu) * x + mu * mu * M
        M = mu * M + (1 - mu) * x
        x = x - G * N
        nrm = np.maximum(np.sqrt(x * x + M * M), 1e-300)   # k = 1 can hit exact zero
        lognorm += np.log(nrm); x /= nrm; M /= nrm
    rate = np.exp(lognorm / T)
    # eigenvalues of the 2x2 loop matrix agree with the quoted polynomial
    emax = 0.0
    for kv in (0.3, 1.0, 1.3, 1.6):
        Gv = kv / (1 - mu)
        Am = np.array([[1 - Gv * (1 - mu * mu), -Gv * mu * mu], [1 - mu, mu]])
        emax = max(emax, abs(np.max(np.abs(np.linalg.eigvals(Am))) - bl_roots_radius(kv)))
    # Part 2: k = 1 gives a nilpotent (defective) 2x2 matrix; eigvals then carries an error of
    # order sqrt(eps |A|) ~ 6e-8, so the tolerance is 1e-6 (Part 1 used 1e-9 and failed at 3.4e-8).
    ck.add("C4", "loop matrix eigenvalues = roots of z^2 - (1+mu)(1-k)z + mu(1-k) (tol 1e-6: k = 1 "
           "is defective)", emax, 0.0,
           tol=1e-6)
    up = np.nonzero((kk > 0.5) & (rate > 1.0))[0]
    thr = float(kk[up[0]]) if len(up) else np.nan
    ck.add("C4", "linear-zone stability limit from the k scan = 2(1+mu)/(1+2mu)", thr, KSTAB,
           tol=0.002)
    ck.add("C4", "k = 0.001 is stable (rate < 1)", float(rate[2]), 1.0, mode="le")
    ck.add("C4", "k = 1 decays fastest in the scan (deadbeat)", float(kk[np.argmin(rate)]), 1.0,
           tol=0.01)
    add_csv(R, "c4_kscan.csv", ["k", "radius_theory", "rate_sim"],
            [[kk[i], rad[i], rate[i]] for i in range(0, len(kk), 10)])
    # (b) deadbeat with the real sat nonlinearity, k = 1, start inside the zone
    rng = np.random.default_rng(21)
    L = 1000; w = (1 - mu) / 1.0
    x = rng.uniform(-0.1, 0.1, L); M = rng.uniform(-0.02, 0.02, L); x0 = x.copy()
    insat = np.zeros(L, bool); X = []
    for t in range(6):
        N, M = fstep("nest", M, x)
        insat |= np.abs(N) > w
        x = x - np.clip(N / w, -1, 1)
        X.append(x.copy())
    ok = ~insat
    ck.add("C4", "deadbeat k = 1: max |x_2|, |x_3| / max |x_0| (lanes inside the zone)",
           float(max(np.max(np.abs(X[1][ok])), np.max(np.abs(X[2][ok]))) / np.max(np.abs(x0))),
           0.0, tol=1e-12, note="%d of %d lanes stayed in the zone" % (int(ok.sum()), L))
    # (c) sat nonlinearity, s = 0, from x0 = 2 and x0 = 50: converge iff k h/h^ < 1.345
    ks = (0.25, 0.5, 0.75, 1.0, 1.2, 1.3, 1.34, 1.35, 1.4, 1.6, 2.0, 3.0)
    rs = (0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 1.0, 1.5, 2.0)
    lanes = [(kv, 1.0, x0v) for kv in ks for x0v in (2.37, 50.37)]
    lanes += [(kv, rv, x0v) for kv in (0.5, 1.0) for rv in rs if rv != 1.0 for x0v in (2.37, 50.37)]
    kl = np.array([a[0] for a in lanes]); rl = np.array([a[1] for a in lanes])
    xl = np.array([a[2] for a in lanes])
    wl = (1 - mu) * rl / kl
    x, M = xl.copy(), xl.copy()
    T, W = 8000, 500
    tail = np.empty((W, len(lanes)))
    for t in range(T):
        N, M = fstep("nest", M, x)
        x = x - np.clip(N / wl, -1, 1)
        if t >= T - W:
            tail[t - (T - W)] = x
    conv = np.max(np.abs(tail), axis=0) < 1e-8
    amp = 0.5 * (tail.max(0) - tail.min(0))
    keff = kl / rl
    pred = keff < KSTAB
    ck.add("C4", "sat, s = 0: converges iff k h/h^ < 1.345 (mismatches over %d lanes)" % len(lanes),
           int(np.sum(conv != pred)), 0, tol=0)
    ck.info("C4", "sat, s = 0: limit-cycle amplitude / (c eta) at k_eff = 1.35, 1.4, 1.6, 2, 3 "
            "(x0 = 50, h^ = h)", tuple(round(float(amp[(kl == kv) & (rl == 1.0) & (xl > 10)][0]), 4)
                                      for kv in (1.35, 1.4, 1.6, 2.0, 3.0)))
    add_csv(R, "c4_sat_keff.csv", ["k", "hhat_over_h", "k_eff", "x0", "converged", "amp_tail",
                                   "pred_converge"],
            [[kl[i], rl[i], keff[i], xl[i], int(conv[i]), amp[i], int(pred[i])]
             for i in range(len(lanes))])
    # (d) residual hop phi = (1-alpha) sat + alpha sign, s = 0
    lanes = [(al, kv) for al in (0.1, 0.25, 0.5) for kv in (0.5, 1.0)]
    al = np.array([a[0] for a in lanes]); kl = np.array([a[1] for a in lanes])
    wl = (1 - mu) / kl
    x = np.full(len(lanes), 3.37); M = x.copy()
    T, W = 6000, 200
    tail = np.empty((W, len(lanes))); satc = np.zeros(len(lanes))
    for t in range(T):
        N, M = fstep("nest", M, x)
        if t >= T - W:
            satc += np.abs(N) >= wl
        x = x - ((1 - al) * np.clip(N / wl, -1, 1) + al * np.sign(N))
        if t >= T - W:
            tail[t - (T - W)] = x
    amp = 0.5 * (tail.max(0) - tail.min(0)); cen = tail.mean(0)
    per = period_of(tail, maxP=16, tol=1e-9)
    rows = []
    for i, (a_, kv) in enumerate(lanes):
        pred = a_ / (2 * (1 - G744 * (1 - a_) * kv))
        rows.append([a_, kv, amp[i], pred, a_ / 2, cen[i], int(per[i]), satc[i] / W])
        ck.add("C4", "residual hop alpha=%.2f k=%.1f: amplitude = alpha c eta/(2(1-0.744(1-alpha)k))"
               % (a_, kv), float(amp[i]), pred, tol=0.01, mode="rel",
               note="old alpha c eta/2 = %.3f; period %d; centre %.1e" % (a_ / 2, per[i], cen[i]))
    add_csv(R, "c4_residual.csv", ["alpha", "k", "amp", "pred_corrected", "pred_old", "centre",
                                   "period", "sat_frac"], rows)
    return R


def task_c4_noise(seed=31):
    """Excess loss vs noise for BL k = 0.5, 1 (h^ = h) and Muon; linear-zone theory at small s."""
    R = newres(); ck = R["checks"]
    rhos = np.logspace(-2, 3, 11); reps = 16
    var = [("muon", 0.0), ("bl_k1", 1.0), ("bl_k0.5", 0.5)]
    rho, wl, vn, q = [], [], [], []
    for name, kv in var:
        for r in rhos:
            for j in range(reps):
                rho.append(r); vn.append(name); q.append((j + 0.5) / reps)
                wl.append(0.0 if kv == 0 else (1 - MU) / kv)
    rho, wl, vn, q = np.array(rho), np.array(wl), np.array(vn), np.array(q)
    A = bl_engine(rho, wl, 0.0, q, T_burn=20000, T_meas=100000, seed=seed)
    rows, P = [], {}
    for name, kv in var:
        for r in rhos:
            P[(name, r)] = bl_pool(A, (vn == name) & (rho == r))
    for name, kv in var:
        lin = bl_linear_var(kv) if kv > 0 else np.nan
        for r in rhos:
            p, pm = P[(name, r)], P[("muon", r)]
            s = 1.0 / r
            rows.append([name, r, p["excess"], 0.5 * lin * s * s if kv > 0 else "",
                         p["excess"] / pm["excess"], p["uphill"], p["ratio_cf"], p["ratio_id"],
                         p["sat"]])
        if kv > 0:
            for r in (1e3, 1e2):
                ck.add("C4", "%s rho=%g: excess = linear-zone theory 0.5 s^2 Var" % (name, r),
                       P[(name, r)]["excess"], 0.5 * lin / r ** 2, tol=0.10, mode="rel")
            ck.add("C4", "%s rho=0.01 (s >> h eta): saturates, excess / Muon's ~ 1" % name,
                   P[(name, 0.01)]["excess"] / P[("muon", 0.01)]["excess"], (0.75, 1.25),
                   mode="range")
            ck.info("C4", "%s: excess/Muon at rho = 0.01, 0.1, 1, 10, 100, 1000" % name,
                    tuple(round(P[(name, r)]["excess"] / P[("muon", r)]["excess"], 3)
                          for r in rhos[::2]))
            ck.info("C4", "%s: uphill (monitor) at rho = 0.01, 0.1, 1, 10, 100, 1000" % name,
                    tuple(round(P[(name, r)]["uphill"], 3) for r in rhos[::2]))
    add_csv(R, "c4_noise.csv", ["variant", "rho", "excess", "linear_theory", "excess_over_muon",
                                "uphill", "ratio_crossfit", "ratio_ideal", "sat_frac"], rows)
    return R


def task_c4_map(seed=32):
    """When does the BL remove the chatter? k x (h^/h) x noise, plus Muon reference."""
    R = newres(); ck = R["checks"]
    ks, rs = (0.5, 1.0), (0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
    rhos, reps = (np.inf, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1), 8
    lanes = [(kv, rv, r) for kv in ks for rv in rs for r in rhos for _ in range(reps)]
    lanes += [(0.0, 1.0, r) for r in rhos for _ in range(reps)]
    kl = np.array([a[0] for a in lanes]); rl = np.array([a[1] for a in lanes])
    rho = np.array([a[2] for a in lanes])
    q = np.tile((np.arange(reps) + 0.5) / reps, len(lanes) // reps)
    wl = np.where(kl > 0, (1 - MU) * rl / np.where(kl > 0, kl, 1.0), 0.0)
    A = bl_engine(rho, wl, 0.0, q, T_burn=20000, T_meas=60000, seed=seed)
    rows, mism = [], 0
    Pm = {r: bl_pool(A, (kl == 0) & (rho == r)) for r in rhos}
    for kv in ks:
        for rv in rs:
            for r in rhos:
                p = bl_pool(A, (kl == kv) & (rl == rv) & (rho == r))
                keff = kv / rv
                rows.append([kv, rv, keff, r, p["excess"], p["excess"] / Pm[r]["excess"],
                             p["uphill"], p["ratio_cf"], p["sat"], Pm[r]["uphill"]])
                if not np.isfinite(r):
                    removed = p["excess"] < 1e-8
                    mism += int(removed != (keff < KSTAB))
    ck.add("C4", "map, s = 0: chatter removed iff k h/h^ < 1.345 (mismatches over 12 settings)",
           mism, 0, tol=0)
    for kv in ks:
        sel = [rw for rw in rows if rw[0] == kv and rw[1] == 1.0]
        ck.info("C4", "map k=%.1f h^=h: excess/Muon at rho = inf, 30, 10, 3, 1, 0.3, 0.1" % kv,
                tuple(round(rw[5], 3) for rw in sel))
        ck.info("C4", "map k=%.1f h^=h: uphill at rho = inf, 30, 10, 3, 1, 0.3, 0.1" % kv,
                tuple(round(rw[6], 3) for rw in sel))
    ck.info("C4", "map Muon: uphill at rho = inf, 30, 10, 3, 1, 0.3, 0.1",
            tuple(round(Pm[r]["uphill"], 3) for r in rhos))
    add_csv(R, "c4_map.csv", ["k", "hhat_over_h", "k_eff", "rho", "excess", "excess_over_muon",
                              "uphill", "ratio_crossfit", "sat_frac", "muon_uphill"], rows)
    return R


def task_c4_online(est, seed=33):
    """BL k = 1 with an online curvature estimate (secant EMA), vs Muon."""
    R = newres(); ck = R["checks"]
    rhos, reps = (np.inf, 100.0, 30.0, 10.0, 3.0, 1.0, 0.3, 0.1), 8
    rho = np.repeat(np.array(rhos), reps); q = np.tile((np.arange(reps) + 0.5) / reps, len(rhos))
    A = bl_engine(rho, None, 0.0, q, T_burn=20000, T_meas=60000, seed=seed, est=est, k=1.0)
    Am = bl_engine(rho, np.zeros(len(rho)), 0.0, q, T_burn=20000, T_meas=60000, seed=seed)
    rows = []
    for r in rhos:
        p, pm = bl_pool(A, rho == r), bl_pool(Am, rho == r)
        rows.append([est, r, p["hh"], p["hneg"], p["excess"], p["excess"] / pm["excess"],
                     p["uphill"], pm["uphill"], p["ratio_cf"], p["sat"]])
    add_csv(R, "c4_online.csv", ["estimator", "rho", "hhat_over_h", "frac_hhat_le0", "excess",
                                 "excess_over_muon", "uphill", "muon_uphill", "ratio_crossfit",
                                 "sat_frac"], rows)
    names = {"in": "in-sample secant", "cf": "cross-fit secant over |phi|",
             "cfp": "cross-fit secant over phi s^a"}
    noisy = [rw for rw in rows if np.isfinite(rw[1]) and rw[1] <= 10]
    if est == "in":
        ck.add("C4", "online %s: h^/h >= 1 at rho <= 10 (noise-selection bias up; desk)" % names[est],
               min(rw[2] for rw in noisy), 1.0, mode="ge")
    elif est == "cf":
        ck.add("C4", "online %s: h^/h <= 1 at rho <= 10 (step overcounted; desk)" % names[est],
               max(rw[2] for rw in noisy), 1.0, mode="le")
    else:
        ck.add("C4", "online %s: h^/h ~ 1 at rho >= 3 (unbiased secant; desk)" % names[est],
               max(abs(rw[2] - 1) for rw in rows if rw[1] >= 3), 0.0, tol=0.15)
    ck.info("C4", "online %s: h^/h at rho = inf, 100, 30, 10, 3, 1, 0.3, 0.1" % names[est],
            tuple(round(rw[2], 3) for rw in rows))
    ck.info("C4", "online %s: excess/Muon at the same rho" % names[est],
            tuple(round(rw[5], 3) for rw in rows))
    ck.info("C4", "online %s: uphill (Muon) at the same rho" % names[est],
            tuple("%.2f(%.2f)" % (rw[6], rw[7]) for rw in rows))
    return R


# ============================================================================= C6: valley
def task_c6(seed=41):
    R = newres(); ck = R["checks"]
    h0, beta, eta = 100.0, 1.0, 0.01
    a = (h0 / math.e) * beta ** 2 * eta ** 2 / 8.0
    K = 8 * a / (beta ** 2 * eta ** 2)

    def h_pred(c):          # solve h c^2 = K ln(h0/h)
        lo, hi = 1e-9, h0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid * c * c - K * math.log(h0 / mid) > 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
    lr_y, mu_y = 0.05, 0.9
    T1 = T2 = 40000; win = 10000; rec = 50
    kinds = [("p2", 0.51, 0.0), ("p4", 0.01, 0.0), ("mid", 0.25, 0.0), ("p2_recentre", 0.51, 0.0),
             ("noise_rho10", 0.51, 10.0), ("noise_rho1", 0.51, 1.0)]
    lanes = [(c2, kd) for c2 in (1.0, 0.5, 0.25) for kd in kinds]
    L = len(lanes)
    c2 = np.array([l[0] for l in lanes]); qo = np.array([l[1][1] for l in lanes])
    rho = np.array([l[1][2] for l in lanes])
    recentre = np.array([l[1][0] == "p2_recentre" for l in lanes])
    snoise = np.where(rho > 0, (h0 / math.e) * eta / np.where(rho > 0, rho, 1.0), 0.0)
    rng = np.random.default_rng(seed)
    x = (qo + 20.0) * eta; M = h0 * x; y = np.zeros(L); vy = np.zeros(L); c = np.ones(L)
    accs = {ph: {k: np.zeros(L) for k in ("h", "y", "x2", "gy", "hx2")} for ph in (1, 2)}
    blk = {k: np.zeros(L) for k in ("x", "x2", "gy", "h", "y")}
    hop_lane = np.array([l[1][0] in ("p2", "p2_recentre") for l in lanes])
    trows = []
    maxrel_gy = 0.0
    for t in range(T1 + T2):
        if t == T1:
            c = c2.copy()
            ce = c * eta
            xr = (np.floor(x / ce) + 0.51) * ce
            x = np.where(recentre, xr, x)
        h = h0 * np.exp(beta * y)
        gx = h * x + snoise * rng.standard_normal(L)
        N, M = fstep("nest", M, gx)
        gy = 0.5 * beta * h * x * x + a * y
        blk["x"] += x; blk["x2"] += x * x; blk["gy"] += gy; blk["h"] += h; blk["y"] += y
        ph = 1 if t < T1 else 2
        if (t < T1 and t >= T1 - win) or (t >= T1 + T2 - win):
            A = accs[ph]
            A["h"] += h; A["y"] += y; A["x2"] += x * x; A["gy"] += gy; A["hx2"] += h * x * x
        x = x - c * eta * np.sign(N)
        vy = mu_y * vy + gy
        y = y - lr_y * vy
        if (t + 1) % rec == 0:
            xm, x2m, gym = blk["x"] / rec, blk["x2"] / rec, blk["gy"] / rec
            hm_, ym_ = blk["h"] / rec, blk["y"] / rec
            ce = c * eta
            form = (ce ** 2 / 8) * beta * hm_ * (1 + 4 * xm ** 2 / ce ** 2) + a * ym_
            for i in range(L):
                trows.append([lanes[i][0], lanes[i][1][0], t + 1, h[i], y[i], x2m[i] / ce[i] ** 2,
                              gym[i], form[i]])
            if 2000 <= t < T1:   # hop lanes in phase 1, after the approach: y-gradient vs formula
                # Part 2: normalised by the size of each term (a |y|); Part 1 divided by |mean gy|,
                # which tends to 0 at the valley equilibrium by construction.
                maxrel_gy = max(maxrel_gy, float(np.max(np.abs(gym[hop_lane] - form[hop_lane]) /
                                                        np.maximum(a * np.abs(ym_[hop_lane]),
                                                                   1e-12))))
            for k_ in blk:
                blk[k_][:] = 0
    add_csv(R, "c6_valley_traj.csv", ["c_after", "lane", "t", "h", "y", "mean_x2_over_ceta2",
                                      "mean_gy", "hop_formula_gy"], trows)
    S = {ph: {k_: v_ / win for k_, v_ in accs[ph].items()} for ph in (1, 2)}
    rows = []
    hp1 = h_pred(1.0)
    for i, (cc, kd) in enumerate(lanes):
        r = [cc, kd[0], kd[2]]
        for ph, ceta in ((1, eta), (2, cc * eta)):
            hS, yS, x2S = S[ph]["h"][i], S[ph]["y"][i], S[ph]["x2"][i]
            # Part 2: E[h x^2], not E[h] E[x^2] (they differ when h and x^2 fluctuate together)
            bal = abs(a * yS + 0.5 * beta * S[ph]["hx2"][i]) / (a * abs(yS))
            r += [hS, yS, x2S / ceta ** 2, bal]
        r += [hp1, h_pred(cc), S[2]["h"][i] * cc / (S[1]["h"][i] * 1.0),
              h_pred(cc) * cc / hp1]
        rows.append(r)
    add_csv(R, "c6_summary.csv", ["c_after", "lane", "rho", "h_end1", "y_end1", "x2_over_ceta2_1",
                                  "balance_resid1", "h_end2", "y_end2", "x2_over_ceta2_2",
                                  "balance_resid2", "h_pred_c1", "h_pred_c2", "hc_ratio_meas",
                                  "hc_ratio_pred"], rows)
    ck.add("C6", "averaged y-gradient over the hop = (c^2 eta^2/8) h'(y)(1+4delta^2/(c eta)^2) + a y "
           "(phase 1, hop lanes, max rel. error)", maxrel_gy, 0.0, tol=0.02)
    p2 = [rw for rw in rows if rw[1] == "p2"][0]
    ck.add("C6", "phase 1 (c = 1) hop lane: h c^2 = (8a/(beta^2 eta^2)) ln(h0/h)", p2[3], hp1,
           tol=0.02, mode="rel", note="x^2/(c eta)^2 = %.4f (hop 0.25)" % p2[5])
    # Part 2: the general balance uses E[h x^2]; the rho = 1 noise lane is reported apart (its y
    # wanders over ~1 unit within the averaging window, so a window balance is not expected).
    ck.add("C6", "general balance a y + (beta/2) E[h x^2] = 0 at both phase ends, all lanes except "
           "noise_rho1 (max rel. residual)", max(max(rw[6], rw[10]) for rw in rows
                                                if rw[1] != "noise_rho1"), 0.0, tol=0.03)
    for rw in rows:
        if rw[1] != "noise_rho1":
            continue
        # small-rho law (C5, Nesterov): E[h x^2]/2 = 1.2 c eta s  ->  y* = -1.2 beta c eta s / a
        sn = (h0 / math.e) * eta / 1.0
        hstar = [h0 * math.exp(-1.2 * beta * ce_ * sn / a) for ce_ in (eta, rw[0] * eta)]
        ck.info("C6", "noise_rho1 lane, c -> %.2f: balance residual (phase 1, 2); h_end (1, 2); "
                "h* from the small-rho law E[h x^2]/2 = 1.2 c eta s (1, 2)" % rw[0],
                (round(rw[6], 3), round(rw[10], 3), round(rw[3], 4), round(rw[7], 4),
                 round(hstar[0], 4), round(hstar[1], 4)))
    for cc in (0.5, 0.25):
        rc = [rw for rw in rows if rw[0] == cc and rw[1] == "p2_recentre"][0]
        ck.add("C6", "c -> %.2f, hop re-centred: h c^2 law" % cc, rc[7], rc[12], tol=0.02,
               mode="rel", note="x^2/(c eta)^2 = %.4f" % rc[9])
        ck.add("C6", "c -> %.2f: h c ratio after/before = formula (h c not pinned)" % cc, rc[13],
               rc[14], tol=0.02, mode="rel")
        for kd in ("p2", "p4", "mid", "noise_rho10", "noise_rho1"):
            rw = [r_ for r_ in rows if r_[0] == cc and r_[1] == kd][0]
            ck.info("C6", "c -> %.2f, lane %s (no re-centring): h_end2 vs centred-hop law; x^2/(c "
                    "eta)^2 after; h c ratio" % (cc, kd), (round(rw[7], 3), round(rw[12], 3),
                                                         round(rw[9], 4), round(rw[13], 3)))
    # lattice rule after a switch c: 1 -> 0.5 for the p2 lane (hop at x = 0.01 +- 0.5 eta): new
    # offset q' = 0.02 < |Im H(i)| = 0.0237 -> period-4 orbit, E[x^2]/(c eta)^2 = 1/2 + q'^2
    rw = [r_ for r_ in rows if r_[0] == 0.5 and r_[1] == "p2"][0]
    ck.add("C6", "c -> 0.50, lane p2: lattice rule (q' = 0.02 in the period-4 band) gives E[x^2]/(c "
           "eta)^2 = 1/2 + q'^2", rw[9], 0.5 + 0.02 ** 2, tol=0.002)
    ck.add("C6", "shortening (c -> 0.5, 0.25) moves y back to sharper h, all lanes (count of "
           "lanes with h_end2 <= h_end1)", sum(1 for rw in rows if rw[0] < 1 and rw[7] <= rw[3]), 0,
           tol=0)
    return R


# ============================================================================= C7: matrix toy
RANK_FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
RANK_LABELS = ("r1", "1%", "2%", "5%", "10%", "25%", "50%", "100%")


def rank_bins(n):
    b = np.full(n, -1)
    b[0] = 0
    lo = 1
    for j, fr in enumerate(RANK_FRACS, start=1):
        hi = int(math.floor(fr * n + 1e-9))
        r = np.arange(1, n + 1)
        b[(r > lo) & (r <= hi)] = j
        lo = max(lo, hi)
    used = sorted(set(b.tolist()))
    remap = {u: i for i, u in enumerate(used)}
    bins = np.array([remap[u] for u in b])
    labels = [RANK_LABELS[u] for u in used]
    upper = [float(np.max(np.nonzero(bins == i)[0]) + 1) / n for i in range(len(used))]
    return bins, labels, upper


C7 = dict(m=256, n=128, H0=1.0, eta=0.01, e0=0.1, Tw=300, Tc=600, Td=600, floor=0.1, blk=10,
          top_ij=16)


def eta_sched(t, P=C7):
    if t < P["Tw"]:
        return P["eta"] * (t + 1) / P["Tw"]
    if t < P["Tw"] + P["Tc"]:
        return P["eta"]
    u = min(1.0, (t - P["Tw"] - P["Tc"]) / P["Td"])
    return P["eta"] * (1 - (1 - P["floor"]) * u)


def task_c7_run(name, sigma, seed, est="none", k=1.0, hscale=1.0, alpha=0.0, gate=False, e0=None):
    """Matrix Muon (exact polar via SVD) on 0.5||P^1/2 (W - W*) Q^1/2||^2, W* = 0.

    Part 2: e0 = init scale. Part 1 used e0 = 0.1 (||W0||_2 ~ 2.7): every direction was still in
    transit (Muon moves each direction by eta per step) until step ~420, so no front could form
    during warmup. e0 = 1e-4 starts the lanes at their optimum (reached within ~13 steps)."""
    Pm = C7
    e0 = Pm["e0"] if e0 is None else e0
    m, n, H0 = Pm["m"], Pm["n"], Pm["H0"]
    T = Pm["Tw"] + Pm["Tc"] + Pm["Td"]; blk = Pm["blk"]; nbk = T // blk
    rs = np.random.default_rng(1000 + seed)
    Up = np.linalg.qr(rs.standard_normal((m, m)))[0]
    Uq = np.linalg.qr(rs.standard_normal((n, n)))[0]
    p = 1.0 / np.arange(1, m + 1); qv = 1.0 / np.arange(1, n + 1)
    P = (Up * p) @ Up.T; Q = (Uq * qv) @ Uq.T
    W = e0 * rs.standard_normal((m, n))
    rn = np.random.default_rng(2000 + seed)          # same noise for all variants of a seed
    topw = 0.5 * H0 * np.outer(p, qv) * (np.outer(np.arange(1, m + 1), np.arange(1, n + 1))
                                         <= Pm["top_ij"])
    allw = 0.5 * H0 * np.outer(p, qv)
    bins, labels, upper = rank_bins(n); nb = len(labels)
    bcnt = np.bincount(bins, minlength=nb).astype(float)
    M = np.zeros((m, n))
    bE = 0.95
    numE = np.zeros(nb); denE = np.zeros(nb); aftE = np.zeros(nb); befE = np.zeros(nb)
    have = False
    rec = {k_: np.zeros((nbk, nb)) for k_ in ("up", "cnt", "aft", "bef", "c", "hrat", "aft_in",
                                              "bef_in", "aabs")}
    rec1 = {k_: np.zeros(nbk) for k_ in ("loss", "loss_top", "loss_eig", "eta")}
    prev = None
    a2 = 1 - MU * MU
    for t in range(T):
        et = eta_sched(t)
        bi = t // blk
        grad = H0 * (P @ W @ Q)
        Za = rn.standard_normal((m, n)); Zb = rn.standard_normal((m, n))
        Ga = grad + SQ2 * sigma * Za; Gb = grad + SQ2 * sigma * Zb; G = 0.5 * (Ga + Gb)
        Wt = Up.T @ W @ Uq
        rec1["loss"][bi] += 0.5 * float(np.sum(W * grad)) / blk
        rec1["loss_top"][bi] += float(np.sum(topw * Wt * Wt)) / blk
        rec1["loss_eig"][bi] += float(np.sum(allw * Wt * Wt)) / blk
        rec1["eta"][bi] += et / blk
        if prev is not None:
            Ua_p, Va_p, U_p, V_p, bcf_p, bin_p, sin_p, sa_p = prev
            aft_cf = np.sum(Ua_p * (G @ Va_p), axis=0)
            aft_in = np.sum(U_p * (G @ V_p), axis=0)
            pb = (t - 1) // blk
            rec["up"][pb] += np.bincount(bins, weights=(aft_cf < 0).astype(float), minlength=nb)
            rec["cnt"][pb] += bcnt
            rec["aft"][pb] += np.bincount(bins, weights=aft_cf, minlength=nb)
            rec["aabs"][pb] += np.bincount(bins, weights=np.abs(aft_cf), minlength=nb)
            rec["bef"][pb] += np.bincount(bins, weights=bcf_p, minlength=nb)
            rec["aft_in"][pb] += np.bincount(bins, weights=aft_in, minlength=nb)
            rec["bef_in"][pb] += np.bincount(bins, weights=bin_p, minlength=nb)
            aftE = bE * aftE + (1 - bE) * np.bincount(bins, weights=aft_cf, minlength=nb)
            befE = bE * befE + (1 - bE) * np.bincount(bins, weights=bcf_p, minlength=nb)
            if est in ("insample", "crossfit"):
                if est == "insample":
                    num, den = bin_p - aft_in, sin_p
                else:
                    num, den = bcf_p - aft_cf, sa_p
                numE = bE * numE + (1 - bE) * np.bincount(bins, weights=num, minlength=nb)
                denE = bE * denE + (1 - bE) * np.bincount(bins, weights=den, minlength=nb)
                have = True
        N = a2 * G + MU * MU * M
        Na = N + a2 * (Ga - G)
        M = MU * M + (1 - MU) * G
        U, S, Vt = np.linalg.svd(N, full_matrices=False); V = Vt.T
        Ua, Sa, Vat = np.linalg.svd(Na, full_matrices=False); Va = Vat.T
        bef_cf = np.sum(Ua * (Gb @ Va), axis=0)
        bef_in = np.sum(U * (G @ V), axis=0)
        h_or = H0 * np.sum(U * (P @ U), axis=0) * np.sum(V * (Q @ V), axis=0)
        if est == "none":
            c = np.ones(n); hh = h_or
        else:
            if est == "oracle":
                hh = hscale * h_or
            elif have:
                okb = denE > 0
                hb = np.where(okb, numE / np.where(okb, denE, 1.0), -1.0)
                hh = hb[bins]
            else:
                hh = -np.ones(n)
            pos = hh > 0
            w = (1 - MU) * np.where(pos, hh, 1.0) * et / k
            c = np.where(pos, np.minimum(1.0, S / w), 1.0)
            if alpha:
                c = (1 - alpha) * c + alpha
            if gate:
                okb = befE > 0
                rb = np.where(okb, aftE / np.where(okb, befE, 1.0), 0.0)
                on = okb & (rb > -1.3) & (rb < -0.7)
                c = np.where(on[bins], c, 1.0)
        rec["c"][bi] += np.bincount(bins, weights=c, minlength=nb) / blk
        rec["hrat"][bi] += np.bincount(bins, weights=hh / h_or, minlength=nb) / blk
        upd = (U * c) @ Vt
        sin = et * c
        sa = et * np.sum(Ua * (upd @ Va), axis=0)
        W = W - et * upd
        prev = (Ua, Va, U, V, bef_cf, bef_in, sin, sa)
    return dict(csv={}, checks=Checks(), data={"c7": dict(
        name=name, sigma=sigma, seed=seed, labels=labels, upper=upper, bcnt=bcnt, rec=rec,
        rec1=rec1)})


def c7_specs():
    var = [("bl_or_k1", dict(est="oracle")), ("bl_or_k0.5", dict(est="oracle", k=0.5)),
           ("bl_or_k1_h0.3", dict(est="oracle", hscale=0.3)),
           ("bl_or_k1_h0.5", dict(est="oracle", hscale=0.5)),
           ("bl_or_k1_h2", dict(est="oracle", hscale=2.0)),
           ("res0.25_or_k1", dict(est="oracle", alpha=0.25)),
           ("bl_insample_k1", dict(est="insample")), ("bl_crossfit_k1", dict(est="crossfit")),
           ("gate_or_k1", dict(est="oracle", gate=True)),
           ("gate_crossfit_k1", dict(est="crossfit", gate=True)),
           ("bl_or_k0.25", dict(est="oracle", k=0.25))]
    # Part 2: near start (e0 = 1e-4) for all variants; sigma recalibrated (Part 1: 1e-4 never
    # formed a front, 1e-6 -> ~25%, 1e-5 -> ~2%), so 1e-7 replaces 1e-4. "muon_far" keeps Part 1's
    # far start (e0 = 0.1) as the transit reference.
    near = 1e-4
    sigs = (1e-7, 1e-6, 1e-5)
    out = [("c7_run", dict(name="muon", sigma=sg, seed=0, e0=near)) for sg in sigs]
    out += [("c7_run", dict(name="muon_far", sigma=sg, seed=0, e0=0.1)) for sg in sigs]
    for sg in sigs:
        out += [("c7_run", dict(name=nm, sigma=sg, seed=0, e0=near, **kw)) for nm, kw in var]
    out += [("c7_run", dict(name=nm, sigma=1e-5, seed=1, e0=near, **kw))
            for nm, kw in [("muon", {}), ("bl_or_k1", dict(est="oracle"))]]
    return out


def c7_post(runs, ck):
    """runs: list of data dicts from task_c7_run. Writes rows; adds checks."""
    rows_b, rows_s = [], []
    blk = C7["blk"]
    D = {(r["sigma"], r["name"], r["seed"]): r for r in runs}

    def uph(r):
        return r["rec"]["up"] / np.maximum(r["rec"]["cnt"], 1)

    def win(arr, a, b):          # mean over blocks covering steps [a, b)
        return arr[a // blk:b // blk].mean(axis=0)

    def front_idx(u):            # number of contiguous top bins with uphill >= 0.9
        k_ = 0
        for v_ in u:
            if v_ >= 0.9:
                k_ += 1
            else:
                break
        return k_
    for r in runs:
        u = uph(r); rec = r["rec"]; rec1 = r["rec1"]
        ratio = rec["aft"] / np.where(rec["bef"] != 0, rec["bef"], np.nan)
        aabs = rec["aabs"] / np.maximum(rec["cnt"], 1)
        for bi in range(u.shape[0]):
            fi = front_idx(u[bi])
            for j, lab in enumerate(r["labels"]):
                rows_b.append([r["name"], r["sigma"], r["seed"], (bi + 1) * blk, rec1["eta"][bi],
                               rec1["loss"][bi], rec1["loss_top"][bi], lab, u[bi, j],
                               ratio[bi, j], rec["c"][bi, j] / r["bcnt"][j],
                               rec["hrat"][bi, j] / r["bcnt"][j],
                               r["upper"][fi - 1] if fi > 0 else 0.0, aabs[bi, j]])
    for sg in sorted(set(k_[0] for k_ in D)):
        far = D.get((sg, "muon_far", 0))
        if far is not None:
            uf = uph(far)
            frf = [front_idx(uf[bi]) for bi in range(uf.shape[0])]
            lab_f = far["labels"]
            nmf = lambda i: ("none" if i == 0 else "%s (top %.3g%%)" % (lab_f[i - 1], 100 * far["upper"][i - 1]))  # noqa: E731
            ck.info("C7", "sigma=%g Muon far start (e0 = 0.1, Part 1 set-up): front at steps 50-100, "
                    "250-300, 450-500, 850-900, 1450-1500" % sg,
                    tuple(nmf(int(round(np.mean(frf[a // blk:b // blk])))) for a, b in
                          ((50, 100), (250, 300), (450, 500), (850, 900), (1450, 1500))))
        mu_r = D.get((sg, "muon", 0))
        if mu_r is None:
            continue
        u = uph(mu_r)
        fr = [front_idx(u[bi]) for bi in range(u.shape[0])]
        fw = lambda a, b: int(round(np.mean(fr[a // blk:b // blk])))  # noqa: E731
        f_e, f_w, f_c, f_d = fw(50, 100), fw(250, 300), fw(850, 900), fw(1450, 1500)
        lab = mu_r["labels"]
        name_f = lambda i: ("none" if i == 0 else "%s (top %.3g%%)" % (lab[i - 1], 100 * mu_r["upper"][i - 1]))  # noqa: E731
        tag = "sigma=%g Muon" % sg
        ck.info("C7", tag + ": front (contiguous top bins with uphill >= 0.9) at steps 50-100, "
                "250-300, 850-900, 1450-1500", (name_f(f_e), name_f(f_w), name_f(f_c), name_f(f_d)))
        ck.add("C7", tag + ": front moves down during warmup (bins at 250-300 > at 50-100)", f_w,
               f_e + 1, mode="ge")
        ck.add("C7", tag + ": front stops at constant eta (850-900 at most 1 bin deeper than at "
               "250-300)", f_c - f_w, 1, mode="le")
        ck.add("C7", tag + ": front moves back up during the decay (bins at 1450-1500 < at 850-900)",
               f_d, f_c - 1, mode="le")
        ck.info("C7", tag + ": uphill per bin %s, steps 600-900" % "/".join(lab),
                tuple(round(float(v_), 3) for v_ in win(u, 600, 900)))
        if (sg, "bl_or_k1", 0) not in D:
            continue
        hop = win(u, 600, 900) >= 0.9
        lt_m = float(win(mu_r["rec1"]["loss_top"], 600, 900))
        la_m = float(win(mu_r["rec1"]["loss"], 600, 900))
        for nm in ("bl_or_k1", "bl_or_k0.5", "bl_or_k0.25", "bl_or_k1_h0.3", "bl_or_k1_h0.5",
                   "bl_or_k1_h2", "res0.25_or_k1", "bl_insample_k1", "bl_crossfit_k1", "gate_or_k1",
                   "gate_crossfit_k1"):
            r = D.get((sg, nm, 0))
            if r is None:
                continue
            ur = win(uph(r), 600, 900)
            lt, la = float(win(r["rec1"]["loss_top"], 600, 900)), float(win(r["rec1"]["loss"], 600,
                                                                               900))
            cm = win(r["rec"]["c"], 600, 900) / r["bcnt"]
            hr = win(r["rec"]["hrat"], 600, 900) / r["bcnt"]
            am_r = win(r["rec"]["aabs"] / np.maximum(r["rec"]["cnt"], 1), 600, 900)
            am_m = win(mu_r["rec"]["aabs"] / np.maximum(mu_r["rec"]["cnt"], 1), 600, 900)
            rows_s.append([sg, nm, lt / lt_m, la / la_m] + list(ur) + list(cm) + list(hr))
            tg = "sigma=%g %s" % (sg, nm)
            if nm == "bl_or_k1":
                ck.add("C7", tg + ": top-subspace loss (steps 600-900) below Muon's (ratio < 1)",
                       lt / lt_m, 1.0, mode="le")
            if hop.any():
                mx, mn = float(np.max(ur[hop])), float(np.min(ur[hop]))
                if nm in ("bl_or_k1", "bl_or_k1_h2", "bl_or_k0.5", "bl_or_k0.25"):
                    ck.add("C7", tg + ": k_eff < 1.345 removes the chatter in Muon's hop bins (max "
                           "uphill < 0.9)", mx, 0.9, mode="le")
                elif nm in ("bl_or_k1_h0.3", "bl_or_k1_h0.5"):
                    ck.add("C7", tg + ": k_eff > 1.345 keeps chattering in Muon's hop bins (min "
                           "uphill >= 0.9)", mn, 0.9, mode="ge")
                else:
                    ck.info("C7", tg + ": uphill in Muon's hop bins (min, max)", (mn, mx))
                ck.info("C7", tg + ": per Muon hop bin: uphill; mean |after| / Muon's (amplitude of "
                        "the after-gradient)", (tuple(round(float(v_), 3) for v_ in ur[hop]),
                                                tuple(round(float(v_), 3) for v_ in
                                                      (am_r / np.maximum(am_m, 1e-300))[hop])))
            ck.info("C7", tg + ": loss ratio vs Muon (top subspace, all); mean c per bin; h^/h_oracle "
                    "per bin", (round(lt / lt_m, 4), round(la / la_m, 4),
                                tuple(round(float(v_), 3) for v_ in cm),
                                tuple(round(float(v_), 3) for v_ in hr)))
        if not hop.any():
            ck.info("C7", "sigma=%g: Muon has no bin with uphill >= 0.9 at constant eta; chatter "
                    "checks skipped" % sg, 0)
    s1m, s1b = D.get((1e-5, "muon", 1)), D.get((1e-5, "bl_or_k1", 1))
    if s1m and s1b:
        ck.info("C7", "sigma=1e-05 seed 1: BL k=1 top-subspace loss / Muon's (steps 600-900)",
                float(win(s1b["rec1"]["loss_top"], 600, 900) / win(s1m["rec1"]["loss_top"], 600,
                                                                     900)))
    labs = runs[0]["labels"] if runs else []
    hdr_s = (["sigma", "variant", "top_loss_over_muon", "loss_over_muon"] +
             ["uphill_" + l_ for l_ in labs] + ["c_" + l_ for l_ in labs] +
             ["hhat_over_oracle_" + l_ for l_ in labs])
    return rows_b, rows_s, hdr_s


# ============================================================================= driver
FUNCS = dict(c1_lattice=task_c1_lattice, c1_warmup=task_c1_warmup, c2=task_c2, c5=task_c5,
             c3_transient=task_c3_transient, c3_drift=task_c3_drift, c4_linear=task_c4_linear,
             c4_noise=task_c4_noise, c4_map=task_c4_map, c4_online=task_c4_online, c6=task_c6,
             c7_run=task_c7_run)


def task_list(cmd):
    c5 = [("c5", dict(f=f, seed=50 + i)) for i, f in enumerate(FILTERS)]
    T = dict(
        c1=[("c1_lattice", dict(f=f)) for f in FILTERS] + [("c1_warmup", dict(f=f)) for f in FILTERS],
        c2=[("c2", {})],
        c3=[("c3_transient", {}), ("c3_drift", {})] + c5,
        c4=[("c4_linear", {}), ("c4_noise", {}), ("c4_map", {})] +
           [("c4_online", dict(est=e)) for e in ("in", "cf", "cfp")],
        c5=c5, c6=[("c6", {})], c7=c7_specs())
    if cmd == "all":
        out = T["c7"] + T["c3"] + T["c4"] + T["c1"] + T["c2"] + T["c6"]
    elif cmd == "r2":            # Part 2 rerun: the fixed claims only (C1, C3, C5 unchanged)
        out = T["c7"] + T["c2"] + [("c4_linear", {})] + T["c6"]
    else:
        out = T[cmd]
    return out


def run_task(item):
    name, kw = item
    t0 = time.time()
    try:
        R = FUNCS[name](**kw)
        R["checks"] = R["checks"].rows
        R["error"] = None
    except Exception:  # noqa: BLE001 - report and continue with the other tasks
        R = dict(csv={}, checks=[], data={}, error=traceback.format_exc())
    R["task"], R["kw"], R["sec"] = name, kw, time.time() - t0
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["c1", "c2", "c3", "c4", "c5", "c6", "c7", "all", "r2"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                  "data"))
    ap.add_argument("--workers", type=int, default=0, help="0: number of usable CPUs (max 64)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tasks = task_list(args.cmd)
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:
        ncpu = os.cpu_count() or 1
    nw = min(len(tasks), args.workers if args.workers > 0 else min(64, ncpu))
    print("pingpong_toy %s: %d tasks, %d workers, %d usable CPUs, numpy %s, python %s" % (
        args.cmd, len(tasks), nw, ncpu, np.__version__, sys.version.split()[0]), flush=True)
    t0 = time.time()
    results = []
    if nw <= 1:
        for it in tasks:
            results.append(run_task(it))
            print("[done %6.1fs] %s %s (%.1fs)%s" % (time.time() - t0, it[0], it[1],
                                                     results[-1]["sec"],
                                                     " ERROR" if results[-1]["error"] else ""),
                  flush=True)
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nw) as pool:
            for R in pool.imap_unordered(run_task, tasks):
                results.append(R)
                print("[done %6.1fs] %s %s (%.1fs)%s" % (time.time() - t0, R["task"], R["kw"],
                                                         R["sec"], " ERROR" if R["error"] else ""),
                      flush=True)
    csvs, checks, errors, c7runs = {}, [], [], []
    for R in results:
        if R["error"]:
            errors.append((R["task"], R["kw"], R["error"]))
        for nm, (hdr, rows) in R["csv"].items():
            if nm in csvs:
                csvs[nm][1].extend(rows)
            else:
                csvs[nm] = (hdr, list(rows))
        checks.extend(R["checks"])
        if "c7" in R["data"]:
            c7runs.append(R["data"]["c7"])
    if c7runs:
        ck = Checks()
        try:
            rows_b, rows_s, hdr_s = c7_post(c7runs, ck)
            csvs["c7_blocks.csv"] = (["variant", "sigma", "seed", "step", "eta", "loss", "loss_top",
                                      "bin", "uphill", "ratio_crossfit", "c_mean",
                                      "hhat_over_oracle", "front_upper_frac", "abs_after"], rows_b)
            csvs["c7_summary.csv"] = (hdr_s, rows_s)
        except Exception:  # noqa: BLE001
            errors.append(("c7_post", {}, traceback.format_exc()))
        checks.extend(ck.rows)
    for nm, (hdr, rows) in csvs.items():
        with open(os.path.join(args.out, nm), "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(hdr); wr.writerows(rows)
        print("wrote %s (%d rows)" % (os.path.join(args.out, nm), len(rows)), flush=True)
    order = {c: i for i, c in enumerate(("C1", "C1w", "C2", "C3", "C4", "C5", "C6", "C7"))}
    checks.sort(key=lambda r: order.get(r["claim"], 99))
    tag = args.cmd
    with open(os.path.join(args.out, "checks_%s.csv" % tag), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["claim", "verdict", "check", "measured", "predicted",
                                             "tol", "mode", "note"])
        wr.writeheader(); wr.writerows(checks)
    print("\n==== checks ====")
    for r in checks:
        line = "%s [%s] %s: measured %s" % (r["verdict"], r["claim"], r["check"], r["measured"])
        if r["verdict"] != "INFO":
            line += " | predicted %s (%s%s)" % (r["predicted"], r["mode"],
                                                 (" tol " + r["tol"]) if r["tol"] else "")
        if r["note"]:
            line += " | " + r["note"]
        print(line)
    n = {v: sum(1 for r in checks if r["verdict"] == v) for v in ("PASS", "FAIL", "INFO")}
    print("\nSUMMARY: %d PASS, %d FAIL, %d INFO, %d task errors, %.1f s" % (
        n["PASS"], n["FAIL"], n["INFO"], len(errors), time.time() - t0))
    for task, kw, err in errors:
        print("\nERROR in %s %s:\n%s" % (task, kw, err))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
