#!/usr/bin/env python3
"""Ping-pong toy, Part 4 (toy/LOG.md "Part 4"): four open items of THEORY.md.

(a) reversal lag: real ~7 steps vs the toy's 18.05 (14.5 with warmup). Scalar variants: power-law and
    asymmetric curvature, a sharp well inside a broad basin, own-gradient clipping, Newton-Schulz gain < 1,
    weight decay, warmup, gain ramp (global clipping relaxing), short approach from rest, noise.
    Matrix: far start, lag per eigen-coordinate (x crosses 0 -> the update's component flips), exact polar
    vs NS5 vs rotating Hessian bases; lag of N's own coordinate separates trajectory shape from the polar
    coupling.
(b) boundary layer (BL) on a landscape that re-sharpens: matrix toy whose row curvatures p_i e^{beta y_i}
    follow slow coordinates y_i in a valley 1/2 a_i y_i^2 (C6 law, depth D = h0/h at Muon's equilibrium).
(c) why BL's c = 1 below the top bins: singular values of N vs w = (1-mu) h eta / k, split into the noise
    part (singular values of N - N_clean) and the signal along the direction (|u^T N_clean v|); matrix
    size scan; counterfactual BL that uses the clean signal.
(d) batch size: sigma = sigma_1 / sqrt(B); B_noise / B = m n sigma^2 / |grad|^2 (true gradient), as the
    real B_simple / GBS; stationary front depth vs B_noise / B for three curvature spectra; recession at
    fixed batch when sigma^2 grows, when the curvature (signal) shrinks, or when the hop's own sharpness
    penalty flattens the valley slowly.

Usage: python pingpong_p4.py p4 [--out DIR] [--workers N] [--only a,b,c,d] [--smoke]
"""
import argparse
import csv
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pingpong_toy as PT  # noqa: E402

MU, SQ2 = PT.MU, PT.SQ2
NS_ABC = (3.4445, -4.7750, 2.0315)
SMOKE = False


# ============================================================================= helpers
def ns5_scalar(z):
    a, b, c = NS_ABC
    for _ in range(5):
        z = a * z + b * z ** 3 + c * z ** 5
    return z


def ns5(N):
    a, b, c = NS_ABC
    X = N / (np.linalg.norm(N) + 1e-30)
    tr = X.shape[0] > X.shape[1]
    if tr:
        X = X.T
    for _ in range(5):
        A = X @ X.T
        X = a * X + (b * A + c * (A @ A)) @ X
    return X.T if tr else X


def cayley(rs, d, omega):
    A = rs.standard_normal((d, d))
    S = A - A.T
    S /= np.linalg.norm(S, 2)
    K = omega * S
    I = np.eye(d)
    return np.linalg.solve(I - K / 2, I + K / 2)


def front_of(up, labels, upper, thr=0.9):
    d = -1
    for b in range(len(up)):
        if up[b] >= thr:
            d = b
        else:
            break
    return ("none", 0.0) if d < 0 else (labels[d], float(upper[d]))


# ============================================================================= (a) scalar lag
def sim_scalar(gfun, x0, M0, T, eta_fn=None, phi=None, s=0.0, seed=0, decay=None, gain=None):
    rng = np.random.default_rng(seed)
    x, M = x0.astype(float).copy(), M0.astype(float).copy()
    X = np.empty((T, len(x))); S = np.empty_like(X); E = np.empty(T)
    for t in range(T):
        et = 1.0 if eta_fn is None else eta_fn(t)
        g = gfun(x)
        if gain is not None:
            g = g * gain(t)
        if s:
            g = g + s * rng.standard_normal(len(x))
        N, M = PT.fstep("nest", M, g)
        X[t], S[t], E[t] = x, np.sign(N), et
        x = x - et * (np.sign(N) if phi is None else phi(N))
        if decay is not None:
            x = x - decay[0] * (x + decay[1])
    return X, S, E


def lag_row(group, variant, X, S, E):
    st = PT.transient_stats(X, S, E)
    arr = np.array([r[:3] for r in st], dtype=float)
    ok = np.isfinite(arr[:, 0])
    if not ok.any():
        return [group, variant, 0, "", "", "", ""]
    lag = arr[ok, 0]
    return [group, variant, int(ok.sum()), float(np.mean(lag)), float(np.median(lag)),
            float(np.mean(arr[ok, 1])), float(np.mean(arr[ok, 2]))]


def task_a_scalar(group):
    R = PT.newres(); ck = R["checks"]
    q = (np.arange(64) + 0.37) / 64
    T = 1500 if not SMOKE else 400
    x0f = (300.0 if not SMOKE else 100.0) + q
    rows = []
    lin = lambda x: x  # noqa: E731

    def run(variant, gfun, x0=x0f, M0=None, **kw):
        M0 = gfun(x0) if M0 is None else M0
        X, S, E = sim_scalar(gfun, x0, M0, T, **kw)
        rows.append(lag_row(group, variant, X, S, E))
        return rows[-1]

    if group == "shape":
        r = run("base quadratic", lin)
        ck.add("P4a", "base quadratic lag = mu^2/(1-mu)", r[3], PT.lag_tau("nest"), tol=1.5)
        for p in (0.0, 0.25, 0.5, 2.0):
            r = run("power p=%g (g = sign(x)|x|^p)" % p, lambda x, p=p: np.sign(x) * np.abs(x) ** p)
            if p == 0.0:
                ck.add("P4a", "sign gradient (p=0) lag = 12 (mu^(j+2) < 1/2)", r[4], 12, tol=0.5)
        for rr in (0.25, 0.5, 2, 4, 8, 16, 64):
            run("asym r=%g (overshoot side r x curvature)" % rr,
                lambda x, rr=rr: np.where(x > 0, x, rr * x))
        for rr, ell in ((4, 5), (16, 5), (4, 20), (16, 20)):
            run("well r=%g l=%g (curvature r near 0, 1 far)" % (rr, ell),
                lambda x, rr=rr, ell=ell: x * (1 + (rr - 1) * np.exp(-x * x / (2.0 * ell * ell))))
        for C in (5.0, 20.0):
            run("own clip C=%g (g = clip(x, -C, C))" % C, lambda x, C=C: np.clip(x, -C, C))
    elif group == "opt":
        for q0 in (0.1, 0.01, 0.003, 0.001):
            F = PT.lag_tau("nest") / q0
            run("NS5 gain, |N|/F at crossing = %g" % q0, lin,
                phi=lambda N, F=F: ns5_scalar(N / np.maximum(F, np.abs(N))))
        for D in (-0.2, -0.05, 0.05, 0.2):
            run("weight decay eta*lambda=1e-3, drift %+g c eta" % D, lin, decay=(1e-3, D / 1e-3))
        Tw = 100
        tc = Tw // 2
        x0w = tc * (tc + 1) / (2.0 * Tw) + q
        ew = lambda t: min(1.0, (t + 1) / Tw)  # noqa: E731
        run("warmup Tw=100, crossing mid-ramp (C2: 14.5)", lin, x0=x0w, eta_fn=ew)
        run("warmup Tw=100 + asym r=8", lambda x: np.where(x > 0, x, 8 * x), x0=x0w, eta_fn=ew)
        run("warmup Tw=100 + power p=0.5", lambda x: np.sign(x) * np.abs(x) ** 0.5, x0=x0w, eta_fn=ew)
        for Tg in (100, 300):
            run("gain ramp kappa=t/%d (global clip relaxing), from rest" % Tg, lin, x0=Tg / 2.0 + q,
                M0=np.zeros_like(q), gain=lambda t, Tg=Tg: min(1.0, (t + 1) / Tg))
        for A in (5, 10, 20, 40, 80):
            run("short approach from rest, x0 = %d c eta, M0 = 0" % A, lin, x0=A + q,
                M0=np.zeros_like(q))
    elif group == "noise":
        nl = 2000 if not SMOKE else 200
        rng = np.random.default_rng(7)
        x0 = x0f[0] + rng.uniform(0, 1, nl)
        for rho in (30.0, 10.0, 3.0, 1.0, 0.3, 0.1):
            X, S, E = sim_scalar(lin, x0, x0.copy(), T, s=1.0 / rho, seed=int(100 * rho))
            r = lag_row(group, "noise rho=%g: per-lane first passage" % rho, X, S, E)
            rows.append(r)
            mx, ms = X.mean(1), S.mean(1)
            tcm = int(np.nonzero(mx < 0)[0][0]) if (mx < 0).any() else -1
            rv = np.nonzero(ms[tcm:] < 0)[0] if tcm >= 0 else []
            lagm = float(rv[0]) if len(rv) else float("nan")
            rows.append([group, "noise rho=%g: lane-mean x and lane-mean sign(N)" % rho, nl, lagm, lagm,
                         float(-mx[tcm + int(rv[0])]) if len(rv) else "", ""])
    PT.add_csv(R, "p4a_scalar.csv", ["group", "variant", "lanes", "lag_mean", "lag_median",
                                     "overshoot_mean", "overshoot_over_eta"], rows)
    return R


# ============================================================================= matrix engine
def mrun(exp, name, m=256, n=128, pexp=1.0, eta=0.01, Tw=300, Tc=900, sigma=1e-6, s2grow=1.0,
         hfall=1.0, ramp=(500, 1300), H0=1.0, e0=1e-4, seed=0, orth="polar", omega=0.0,
         est="none", k=1.0, fixc=None, fixtop=6, clean_s=False, valleyD=None, lr_y=0.0, beta=1.0,
         mu_y=0.9, lagrec=0, recnoise=False, top_ij=16, wins=()):
    if SMOKE:
        m, n = min(m, 64), min(n, 32)
        Tw, Tc = min(Tw, 30), min(Tc, 60)
        ramp = (40, 90)
    T = Tw + Tc; blk = 10; nbk = (T + blk - 1) // blk
    rs = np.random.default_rng(1000 + seed)
    Up = np.linalg.qr(rs.standard_normal((m, m)))[0]
    Uq = np.linalg.qr(rs.standard_normal((n, n)))[0]
    p0 = np.arange(1, m + 1, dtype=float) ** -pexp
    q = np.arange(1, n + 1, dtype=float) ** -pexp
    W = e0 * rs.standard_normal((m, n))
    Rp = Rq = None
    if omega:
        Rp, Rq = cayley(rs, m, omega), cayley(rs, n, omega)
    rn = np.random.default_rng(2000 + seed)
    valley = valleyD is not None
    y = np.zeros(m); vy = np.zeros(m)
    a_y = (beta ** 2 * (H0 * p0 / valleyD) * eta ** 2 / (8 * math.log(valleyD))) if valley else None
    topmask = (np.outer(np.arange(1, m + 1), np.arange(1, n + 1)) <= top_ij).astype(float)
    bins, labels, upper = PT.rank_bins(n); nb = len(labels)
    bcnt = np.bincount(bins, minlength=nb).astype(float)
    keys = ("up", "cnt", "aft", "bef", "aabs", "bef_in", "c", "h", "rho", "sw", "snw", "scw")
    rec = {k_: np.zeros((nbk, nb)) for k_ in keys}
    rec1 = {k_: np.zeros(nbk) for k_ in ("loss", "loss_top", "gn2", "nz2", "eta", "sig", "ymean1",
                                         "ymean_all")}
    L = lagrec
    if L:
        lagX = np.zeros((T, L, L)); lagD = np.zeros((T, L, L)); lagN = np.zeros((T, L, L))
    M = np.zeros((m, n)); Mc = np.zeros((m, n))
    a2 = 1 - MU * MU
    bE = 0.95
    numE = np.zeros(nb); denE = np.zeros(nb); have = False
    prev = None
    bc = lambda w: np.bincount(bins, weights=w, minlength=nb)  # noqa: E731
    for t in range(T):
        et = eta * (t + 1) / Tw if t < Tw else eta
        u = min(1.0, max(0.0, (t - ramp[0]) / float(ramp[1] - ramp[0])))
        sig = sigma * math.sqrt(1 + (s2grow - 1) * u)
        Ht = H0 / math.sqrt(1 + (hfall ** -2 - 1) * u)   # mirrors s2grow: h/sqrt(x) <-> sigma*sqrt(x)
        p = p0 * np.exp(beta * y) if valley else p0
        bi = t // blk
        X = Up.T @ W @ Uq
        Ge = Ht * p[:, None] * X * q[None, :]
        grad = Up @ Ge @ Uq.T
        gn2 = float(np.sum(Ge * Ge))
        nz2 = m * n * sig * sig
        rec1["loss"][bi] += 0.5 * float(np.sum(Ge * X)) / blk
        rec1["loss_top"][bi] += 0.5 * float(np.sum(Ge * X * topmask)) / blk
        rec1["gn2"][bi] += gn2 / blk; rec1["nz2"][bi] += nz2 / blk
        rec1["eta"][bi] += et / blk; rec1["sig"][bi] += sig / blk
        rec1["ymean1"][bi] += float(y[0]) / blk; rec1["ymean_all"][bi] += float(np.mean(y[:16])) / blk
        if sig > 0:
            Ga = grad + SQ2 * sig * rn.standard_normal((m, n))
            Gb = grad + SQ2 * sig * rn.standard_normal((m, n))
        else:
            Ga = Gb = grad
        G = 0.5 * (Ga + Gb)
        if prev is not None:
            Ua_p, Va_p, bcf_p, bin_p, sa_p = prev
            aft = np.sum(Ua_p * (G @ Va_p), axis=0)
            pb = (t - 1) // blk
            rec["up"][pb] += bc((aft < 0).astype(float)); rec["cnt"][pb] += bcnt
            rec["aft"][pb] += bc(aft); rec["aabs"][pb] += bc(np.abs(aft))
            rec["bef"][pb] += bc(bcf_p); rec["bef_in"][pb] += bc(bin_p)
            if est == "crossfit":
                numE = bE * numE + (1 - bE) * bc(bcf_p - aft)
                denE = bE * denE + (1 - bE) * bc(sa_p)
                have = True
        N = a2 * G + MU * MU * M
        Na = N + a2 * (Ga - G)
        M = MU * M + (1 - MU) * G
        Nc = a2 * grad + MU * MU * Mc
        Mc = MU * Mc + (1 - MU) * grad
        U, S, Vt = np.linalg.svd(N, full_matrices=False); V = Vt.T
        Ua, Sa, Vat = np.linalg.svd(Na, full_matrices=False); Va = Vat.T
        bef_cf = np.sum(Ua * (Gb @ Va), axis=0)
        bef_in = np.sum(U * (G @ V), axis=0)
        Ue = Up.T @ U; Ve = Uq.T @ V
        h_or = Ht * np.sum(p[:, None] * Ue * Ue, axis=0) * np.sum(q[:, None] * Ve * Ve, axis=0)
        w_or = (1 - MU) * h_or * et / k
        s_cl = np.abs(np.sum(U * (Nc @ V), axis=0))
        if est == "none":
            c = np.ones(n)
        else:
            if est == "oracle":
                hh = h_or
            elif have:
                okb = denE > 0
                hh = np.where(okb, numE / np.where(okb, denE, 1.0), -1.0)[bins]
            else:
                hh = -np.ones(n)
            pos = hh > 0
            w = (1 - MU) * np.where(pos, hh, 1.0) * et / k
            s_use = s_cl if clean_s else S
            c = np.where(pos, np.minimum(1.0, s_use / w), 1.0)
        if fixc is not None:
            c = np.ones(n); c[:fixtop] = fixc
        rec["c"][bi] += bc(c) / blk
        rec["h"][bi] += bc(h_or) / blk
        if sig > 0:
            rec["rho"][bi] += bc(h_or * et / sig) / blk
        rec["sw"][bi] += bc(S / w_or) / blk
        rec["scw"][bi] += bc(s_cl / w_or) / blk
        if recnoise:
            sn = np.linalg.svd(N - Nc, compute_uv=False)
            rec["snw"][bi] += bc(sn / w_or) / blk
        upd = ns5(N) if orth == "ns5" else (U * c) @ Vt
        if L:
            lagX[t] = X[:L, :L]
            lagD[t] = Up.T[:L] @ upd @ Uq[:, :L]
            lagN[t] = Up.T[:L] @ N @ Uq[:, :L]
        sa = et * np.sum(Ua * (upd @ Va), axis=0)
        W = W - et * upd
        if valley and lr_y:
            gy = 0.5 * beta * Ht * p * ((X * X) @ q) + a_y * y
            vy = mu_y * vy + gy / a_y
            y = y - lr_y * vy
        if omega:
            Up = Up @ Rp; Uq = Uq @ Rq
        prev = (Ua, Va, bef_cf, bef_in, sa)
    data = dict(exp=exp, name=name, m=m, n=n, pexp=pexp, sigma=sigma, s2grow=s2grow, hfall=hfall,
                valleyD=valleyD, est=est, k=k, T=T, labels=labels, upper=upper, bcnt=bcnt, rec=rec,
                rec1=rec1, wins=wins, recnoise=recnoise)
    if L:
        data["lags"] = mat_lags(lagX, lagD, lagN)
    return dict(csv={}, checks=PT.Checks(), data={"m": data})


def mat_lags(X, D, Nx, tmin=20, persist=3):
    T, L, _ = X.shape
    out = []
    for i in range(L):
        for j in range(L):
            x, d, nn = X[:, i, j], D[:, i, j], Nx[:, i, j]
            s0 = np.sign(x[0])
            cr = np.nonzero(np.sign(x) != s0)[0]
            if not len(cr) or cr[0] < tmin:
                continue
            tc = int(cr[0])
            r = (d * s0 < 0)
            r1 = np.nonzero(r[tc:])[0]
            conv = np.convolve(r[tc:].astype(int), np.ones(persist, dtype=int), "valid")
            p3 = np.nonzero(conv == persist)[0]
            rn_ = np.nonzero(nn[tc:] * s0 < 0)[0]
            out.append((i, j, tc, float(r1[0]) if len(r1) else np.nan,
                        float(p3[0]) if len(p3) else np.nan, float(rn_[0]) if len(rn_) else np.nan,
                        float(np.mean(r[10:tc])) if tc > 10 else np.nan,
                        float(np.mean(np.abs(d[max(0, tc - 20):tc])))))
    return out


def agg(D, s0, s1):
    b0, b1 = s0 // 10, min(s1 // 10, len(D["rec1"]["loss"]))
    rec, r1, bcnt = D["rec"], D["rec1"], D["bcnt"]
    nbl = max(1, b1 - b0)
    S = {k_: rec[k_][b0:b1].sum(0) for k_ in rec}
    cnt = np.maximum(S["cnt"], 1)
    norm = nbl * bcnt
    o = dict(up=S["up"] / cnt, ratio=S["aft"] / np.where(S["bef"] != 0, S["bef"], np.nan),
             aabs=S["aabs"] / cnt, c=S["c"] / norm, h=S["h"] / norm, rho=S["rho"] / norm,
             sw=S["sw"] / norm, snw=S["snw"] / norm, scw=S["scw"] / norm)
    gn2, nz2 = r1["gn2"][b0:b1].sum(), r1["nz2"][b0:b1].sum()
    o.update(loss=float(r1["loss"][b0:b1].mean()), loss_top=float(r1["loss_top"][b0:b1].mean()),
             bnb=float(nz2 / gn2) if gn2 > 0 else np.nan,
             share=float(nz2 / (nz2 + gn2)) if gn2 + nz2 > 0 else np.nan,
             eta=float(r1["eta"][b0:b1].mean()), sig=float(r1["sig"][b0:b1].mean()),
             y1=float(r1["ymean1"][b0:b1].mean()), y16=float(r1["ymean_all"][b0:b1].mean()))
    o["front"] = front_of(o["up"], D["labels"], D["upper"])
    return o


# ============================================================================= specs
def specs(only):
    out = []
    if "a" in only:
        out += [("a_scalar", dict(group=g)) for g in ("shape", "opt", "noise")]
        av = [("polar", {}), ("ns5", dict(orth="ns5")), ("rot0.003", dict(omega=0.003)),
              ("rot0.01", dict(omega=0.01)), ("rot0.03", dict(omega=0.03)),
              ("ns5_rot0.01", dict(orth="ns5", omega=0.01)), ("polar_flat", dict(pexp=0.5))]
        for nm, kw in av:
            for sd in range(4):
                out.append(("mrun", dict(exp="a", name=nm, seed=sd, Tw=1, Tc=599, sigma=0.0, e0=0.3,
                                         lagrec=8, **kw)))
    if "b" in only:
        var = [("muon", {}), ("bl_or_k1", dict(est="oracle")), ("bl_or_k0.5", dict(est="oracle", k=0.5)),
               ("bl_cf_k1", dict(est="crossfit")), ("fix0.2_top6", dict(fixc=0.2))]
        for sg in (1e-6, 1e-5):
            for land, lk in (("frozen", {}), ("valleyDe", dict(valleyD=math.e, lr_y=0.002)),
                             ("valleyD20", dict(valleyD=20.0, lr_y=0.002))):
                for nm, kw in var:
                    out.append(("mrun", dict(exp="b", name="%s|%s" % (land, nm), sigma=sg, Tw=300,
                                             Tc=900, wins=((600, 1200),), **lk, **kw)))
    if "c" in only:
        for (m, n) in ((512, 256), (256, 128), (64, 32)):
            vs = [("muon", {}), ("bl_or_k1", dict(est="oracle"))]
            if n <= 128:
                vs.append(("bl_or_k1_cleans", dict(est="oracle", clean_s=True)))
            if n == 128:
                vs.append(("bl_or_k0.5", dict(est="oracle", k=0.5)))
            for nm, kw in vs:
                out.append(("mrun", dict(exp="c", name="%dx%d|%s" % (m, n, nm), m=m, n=n, sigma=1e-6,
                                         Tw=300, Tc=900, recnoise=True, wins=((600, 1200),), **kw)))
    if "d" in only:
        grids = {1.0: [j * 1.0 for j in range(0, 15)], 0.5: [j * 0.5 for j in range(0, 21)],
                 0.25: [j * 0.5 for j in range(-2, 17)]}
        for pe, js in grids.items():
            for j in js:
                sg = 0.01 / 10 * 2.0 ** (-j)
                out.append(("mrun", dict(exp="d1", name="p%g|j%g" % (pe, j), pexp=pe, sigma=sg, Tw=300,
                                         Tc=600, wins=((600, 900),))))
        for pe, sgs in ((1.0, (4e-6, 2e-6)), (0.5, (2.5e-5, 1.25e-5)), (0.25, (8e-5, 4e-5))):
            for sg in sgs:
                for nm, kw in (("fixed", {}), ("sig2x2.2", dict(s2grow=2.2)),
                               ("hfall1/sqrt2.2", dict(hfall=1 / math.sqrt(2.2))),
                               ("valley_slow", dict(valleyD=20.0, lr_y=5e-5))):
                    out.append(("mrun", dict(exp="d2", name="p%g|s%g|%s" % (pe, sg, nm), pexp=pe,
                                             sigma=sg, Tw=300, Tc=1000, ramp=(500, 1300),
                                             wins=((400, 500), (1200, 1300)), **kw)))
        # deep fronts: the GBS-512 analogue (B_noise/B 0.05 -> 0.13, x2.6, with the 50% front held)
        for pe, sgs in ((1.0, (1e-6, 4e-7)), (0.5, (5e-6, 2e-6)), (0.25, (1.5e-5, 6e-6))):
            for sg in sgs:
                for nm, kw in (("fixed", {}), ("sig2x2.6", dict(s2grow=2.6))):
                    out.append(("mrun", dict(exp="d2", name="p%g|s%g|%s" % (pe, sg, nm), pexp=pe,
                                             sigma=sg, Tw=300, Tc=1000, ramp=(500, 1300),
                                             wins=((400, 500), (1200, 1300)), **kw)))
    cost =lambda it: (it[1].get("m", 256) * it[1].get("n", 128) ** 2 *  # noqa: E731
                       (it[1].get("Tw", 1) + it[1].get("Tc", 0) + 1)) if it[0] == "mrun" else 1e12
    return sorted(out, key=cost, reverse=True)


FUNCS = dict(a_scalar=task_a_scalar, mrun=mrun)


def run_task(item):
    name, kw = item
    t0 = time.time()
    try:
        R = FUNCS[name](**kw)
        R["checks"] = R["checks"].rows
        R["error"] = None
    except Exception:  # noqa: BLE001
        R = dict(csv={}, checks=[], data={}, error=traceback.format_exc())
    R["task"], R["kw"], R["sec"] = name, kw, time.time() - t0
    return R


# ============================================================================= post
def f3(v):
    return "%.3g" % v if isinstance(v, (float, np.floating)) and np.isfinite(v) else (
        "-" if isinstance(v, (float, np.floating)) else str(v))


def post(runs, ck):
    csvs = {}
    blocks, summ, lagrows = [], [], []
    byexp = {}
    for D in runs:
        byexp.setdefault(D["exp"], []).append(D)
        T = D["T"]
        for s in range(0, T - T % 100, 100):
            o = agg(D, s, s + 100)
            for b, lab in enumerate(D["labels"]):
                blocks.append([D["exp"], D["name"], D["m"], D["n"], D["pexp"], D["sigma"], s + 1, s + 100,
                               o["eta"], o["sig"], o["loss"], o["loss_top"], o["bnb"], o["share"],
                               o["front"][0], o["front"][1], lab, o["up"][b], o["ratio"][b], o["aabs"][b],
                               o["c"][b], o["h"][b], o["rho"][b], o["sw"][b], o["snw"][b], o["scw"][b],
                               o["y1"]])
        for (s0, s1) in D["wins"]:
            o = agg(D, s0, s1)
            for b, lab in enumerate(D["labels"]):
                summ.append([D["exp"], D["name"], D["m"], D["n"], D["pexp"], D["sigma"], s0 + 1, s1,
                             o["loss"], o["loss_top"], o["bnb"], o["share"], o["front"][0], lab, o["up"][b],
                             o["ratio"][b], o["aabs"][b], o["c"][b], o["h"][b], o["rho"][b], o["sw"][b],
                             o["snw"][b], o["scw"][b], o["y1"]])
        if "lags" in D:
            for r in D["lags"]:
                lagrows.append([D["name"], D["pexp"]] + list(r))
    hb = ["exp", "name", "m", "n", "pexp", "sigma", "step_from", "step_to", "eta", "sig", "loss", "loss_top",
          "bnoise_over_b", "noise_share", "front", "front_upper_frac", "bin", "uphill", "ratio", "abs_after",
          "c", "h_oracle", "rho", "s_over_w", "snoise_over_w", "sclean_over_w", "y1"]
    csvs["p4_blocks.csv"] = (hb, blocks)
    hs = ["exp", "name", "m", "n", "pexp", "sigma", "step_from", "step_to", "loss", "loss_top",
          "bnoise_over_b", "noise_share", "front", "bin", "uphill", "ratio", "abs_after", "c", "h_oracle",
          "rho", "s_over_w", "snoise_over_w", "sclean_over_w", "y1"]
    csvs["p4_summary.csv"] = (hs, summ)
    if lagrows:
        csvs["p4a_matrix_lags.csv"] = (["name_seed", "pexp", "i", "j", "t_cross", "lag_update",
                                        "lag_update_persist3", "lag_N", "preflip_share",
                                        "mean_abs_update_before"], lagrows)
    lines = []
    # ---- (a) matrix lags
    if "a" in byexp:
        lines.append("\n[P4a matrix] variant: coords | lag update median (IQR) | persist-3 | lag N median | "
                     "t_cross median | preflip | |d| before")
        names = sorted(set(D["name"] for D in byexp["a"]))
        for nm in names:
            L = [r for D in byexp["a"] if D["name"] == nm for r in D["lags"]]
            if not L:
                lines.append("  %s: no valid coordinates" % nm); continue
            A = np.array([r[2:] for r in L], dtype=float)
            q1, md, q3 = np.nanpercentile(A[:, 1], [25, 50, 75])
            lines.append("  %-12s %3d | %5.1f (%4.1f-%4.1f) | %5.1f | %5.1f | %5.0f | %.2f | %.2f" % (
                nm, len(L), md, q1, q3, np.nanmedian(A[:, 2]), np.nanmedian(A[:, 3]), np.nanmedian(A[:, 0]),
                np.nanmedian(A[:, 4]), np.nanmedian(A[:, 5])))
            ck.info("P4a", "matrix %s: median lag of the update / of N (coords)" % nm,
                    (float(md), float(np.nanmedian(A[:, 3])), len(L)))
    # ---- (b) and (c): per-bin tables vs muon of the same group
    for ex in ("b", "c"):
        if ex not in byexp:
            continue
        lines.append("\n[P4%s] window 601-1200; per bin: uphill / ratio / |after| vs muon / c / h vs muon%s" % (
            ex, " / rho / S/w / Snoise/w / Sclean/w" if ex == "c" else " / rho"))
        groups = {}
        for D in byexp[ex]:
            grp = (D["sigma"], D["name"].split("|")[0])
            groups.setdefault(grp, {})[D["name"].split("|")[1]] = D
        for grp in sorted(groups, key=lambda g: (g[0], g[1])):
            G = groups[grp]
            ref = agg(G["muon"], 600, 1200) if "muon" in G else None
            for vn, D in G.items():
                o = agg(D, 600, 1200)
                lines.append("  sigma %g %s | %s: loss %.3g top %.3g (vs muon %s / %s) front %s y1 %.2f" % (
                    grp[0], grp[1], vn, o["loss"], o["loss_top"],
                    f3(o["loss"] / ref["loss"]) if ref else "-", f3(o["loss_top"] / ref["loss_top"]) if ref else "-",
                    o["front"][0], o["y1"]))
                for b, lab in enumerate(D["labels"]):
                    ar = o["aabs"][b] / ref["aabs"][b] if ref else np.nan
                    hr = o["h"][b] / ref["h"][b] if ref else np.nan
                    extra = " %s %s %s %s" % (f3(o["sw"][b]), f3(o["snw"][b]), f3(o["scw"][b]), "") \
                        if ex == "c" else ""
                    lines.append("      %-5s %s %s %s %s %s %s%s" % (
                        lab, f3(o["up"][b]), f3(o["ratio"][b]), f3(ar), f3(o["c"][b]), f3(hr), f3(o["rho"][b]),
                        extra))
    # ---- (d1) mapping
    if "d1" in byexp:
        lines.append("\n[P4d1] stationary 601-900: pexp sigma | B_noise/B share | front per 100-block | "
                     "uphill r1/2%/5%/10%/25% | rho r1/5%/25%")
        for D in sorted(byexp["d1"], key=lambda D: (-D["pexp"], D["sigma"])):
            o = agg(D, 600, 900)
            fr = [agg(D, s, s + 100)["front"][0] for s in (600, 700, 800)]
            lines.append("  p%-4g s%-9.3g | %7.3g %5.3f | %-15s | %s | %s" % (
                D["pexp"], D["sigma"], o["bnb"], o["share"], "/".join(fr),
                " ".join(f3(v) for v in o["up"][:5]), " ".join(f3(o["rho"][b]) for b in (0, 2, 4))))
            ck.info("P4d1", "p%g sigma %.3g: B_noise/B, front" % (D["pexp"], D["sigma"]),
                    (o["bnb"], o["front"][1]))
    if "d2" in byexp:
        lines.append("\n[P4d2] fronts per 100-block 1..1300 | B_noise/B 401-500 -> 1201-1300 | "
                     "uphill r1/2%/5%/10% 401-500 -> 1201-1300 | h r1 ratio end/start")
        for D in sorted(byexp["d2"], key=lambda D: (-D["pexp"], -D["sigma"], D["name"])):
            fr = [agg(D, s, s + 100)["front"][0] for s in range(0, 1300, 100)]
            a0, a1 = agg(D, 400, 500), agg(D, 1200, 1300)
            lines.append("  %-32s | %s | %.3g -> %.3g | %s -> %s | %.2f" % (
                D["name"], " ".join(fr), a0["bnb"], a1["bnb"], " ".join(f3(v) for v in a0["up"][:4]),
                " ".join(f3(v) for v in a1["up"][:4]), a1["h"][0] / a0["h"][0]))
        byn = {D["name"]: D for D in byexp["d2"]}
        for nm, D in byn.items():
            a0, a1 = agg(D, 400, 500), agg(D, 1200, 1300)
            if nm.endswith("|fixed"):
                ck.add("P4d2", "%s: fixed sigma and landscape holds the front, max |d uphill| 401-500 -> "
                       "1201-1300" % nm, float(np.max(np.abs(a1["up"] - a0["up"]))), 0.0, tol=0.05)
            E = byn.get(nm.replace("sig2x2.2", "hfall1/sqrt2.2")) if nm.endswith("|sig2x2.2") else None
            if E is not None:
                e1 = agg(E, 1200, 1300)
                ck.add("P4d2", "%s: h/sqrt(2.2) == sigma*sqrt(2.2) (polar factor is scale-free), max |d uphill| "
                       "1201-1300" % nm, float(np.max(np.abs(a1["up"] - e1["up"]))), 0.0, tol=0.03)
                ck.add("P4d2", "%s: same B_noise/B under h fall and sigma growth" % nm, e1["bnb"], a1["bnb"],
                       tol=0.05, mode="rel")
    if "b" in byexp:
        for D in byexp["b"]:
            if D["name"] == "frozen|bl_or_k1" and D["sigma"] == 1e-6:
                R = [E for E in byexp["b"] if E["name"] == "frozen|muon" and E["sigma"] == 1e-6]
                if R:
                    o, r = agg(D, 600, 1200), agg(R[0], 600, 1200)
                    ck.add("P4b", "frozen landscape, oracle BL k=1: |after| rank 1 vs Muon (C7: 1-30%)",
                           float(o["aabs"][0] / r["aabs"][0]), (0.0, 0.35), mode="range")
    return csvs, lines


def main():
    global SMOKE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["p4"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                  "data_p4"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--only", default="a,b,c,d")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes and steps (code-path check only)")
    args = ap.parse_args()
    SMOKE = args.smoke
    os.makedirs(args.out, exist_ok=True)
    tasks = specs(args.only.split(","))
    if SMOKE:   # one task per kind
        seen, keep = set(), []
        for it in tasks:
            key = (it[0], it[1].get("exp"), it[1].get("group"), it[1].get("est"), bool(it[1].get("valleyD")),
                   bool(it[1].get("fixc")), it[1].get("orth"), bool(it[1].get("omega")))
            if key not in seen:
                seen.add(key); keep.append(it)
        tasks = keep
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:
        ncpu = os.cpu_count() or 1
    nw = min(len(tasks), args.workers if args.workers > 0 else min(64, ncpu))
    print("pingpong_p4: %d tasks, %d workers, %d CPUs, numpy %s%s" % (len(tasks), nw, ncpu, np.__version__,
                                                                    " SMOKE" if SMOKE else ""), flush=True)
    t0 = time.time()
    results = []
    if nw <= 1:
        for it in tasks:
            results.append(run_task(it))
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(nw) as pool:
            for R in pool.imap_unordered(run_task, tasks):
                results.append(R)
                kw = {k_: v for k_, v in R["kw"].items() if k_ in ("exp", "name", "group", "sigma", "seed")}
                print("[done %6.1fs] %s %s (%.1fs)%s" % (time.time() - t0, R["task"], kw, R["sec"],
                                                         " ERROR" if R["error"] else ""), flush=True)
    csvs, checks, errors, mruns = {}, [], [], []
    for R in results:
        if R["error"]:
            errors.append((R["task"], R["kw"], R["error"]))
        for nm, (hdr, rows) in R["csv"].items():
            csvs.setdefault(nm, (hdr, []))[1].extend(rows)
        checks.extend(R["checks"])
        if "m" in R["data"]:
            mruns.append(R["data"]["m"])
    lines = []
    if mruns:
        ck = PT.Checks()
        try:
            c2, lines = post(mruns, ck)
            csvs.update(c2)
        except Exception:  # noqa: BLE001
            errors.append(("post", {}, traceback.format_exc()))
        checks.extend(ck.rows)
    for nm, (hdr, rows) in csvs.items():
        with open(os.path.join(args.out, nm), "w", newline="") as fh:
            wr = csv.writer(fh); wr.writerow(hdr); wr.writerows(rows)
        print("wrote %s (%d rows)" % (os.path.join(args.out, nm), len(rows)), flush=True)
    with open(os.path.join(args.out, "checks_p4.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["claim", "verdict", "check", "measured", "predicted", "tol", "mode",
                                             "note"])
        wr.writeheader(); wr.writerows(checks)
    if "p4a_scalar.csv" in csvs:
        print("\n[P4a scalar] group | variant | lanes | lag mean | lag median | overshoot | overshoot/eta")
        for r in csvs["p4a_scalar.csv"][1]:
            print("  " + " | ".join(f3(v) if isinstance(v, float) else str(v) for v in r))
    for ln in lines:
        print(ln)
    print("\n==== checks ====")
    for r in checks:
        print("%s [%s] %s: measured %s%s" % (r["verdict"], r["claim"], r["check"], r["measured"],
                                             (" | predicted %s" % r["predicted"]) if r["verdict"] != "INFO" else ""))
    n = {v: sum(1 for r in checks if r["verdict"] == v) for v in ("PASS", "FAIL", "INFO")}
    print("\nSUMMARY: %d PASS, %d FAIL, %d INFO, %d task errors, %.1f s" % (n["PASS"], n["FAIL"], n["INFO"],
                                                                         len(errors), time.time() - t0))
    for task, kw, err in errors:
        print("\nERROR in %s %s:\n%s" % (task, kw, err))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
