#!/usr/bin/env python3
"""Figures F1-F7 of the ping-pong toy model from the CSVs of jobs 5584985 (data/) and 5585106 (data_r2/).

    <venv with matplotlib>/bin/python make_toy_figures.py [--toy <toy dir>]

Reads only CSVs (no simulation). C2, C4 (k scan, sat, residual), C6 and C7 come from data_r2/,
C1, C4 noise and C5 from data/. Writes figures/F*.png and prints the numbers quoted in THEORY.md.
"""
import argparse
import csv
import math
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# palette (validated categorical order: blue, orange, aqua, yellow, magenta, green, violet, red)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TXT, TXT2, GRID, GREY = "#191919", "#666666", "#e3e3e3", "#9c9c9c"
FIL = {"nest": ("Nesterov (Muon)", C[0]), "hb": ("heavy ball", C[1]), "none": ("no momentum", C[2])}
MU = 0.95
H_M1 = {"nest": (1 - MU) * (1 + 2 * MU) / (1 + MU), "hb": (1 - MU) / (1 + MU), "none": 1.0}
IMH = {"nest": 0.0237, "hb": 0.0250, "none": 0.0}
TAU = {"nest": MU ** 2 / (1 - MU), "hb": MU / (1 - MU), "none": 0.0}
KSTAR = 2 * (1 + MU) / (1 + 2 * MU)

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.edgecolor": GREY, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    "text.color": TXT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "legend.frameon": False,
    "axes.titlelocation": "left", "figure.dpi": 150, "savefig.bbox": "tight",
})


def rd(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def tag(ax, s):
    ax.set_title(s, fontweight="bold")


# ---------------------------------------------------------------- F1: C2 transient + final cycles
def final_period(x, maxp=64):
    """Smallest even period p of the tail of x (exact lattice values)."""
    tail = np.round(np.asarray(x[-256:]), 9)
    for p in range(1, maxp + 1):
        if np.all(tail[p:] == tail[:-p]):
            return p
    return 0


def f1(D, R, out):
    traj = defaultdict(list)
    for r in rd(f"{R}/c2_traj.csv"):
        traj[(r["filter"], r["variant"])].append((int(r["t"]), fl(r["x"])))
    summ = {(r["filter"], r["variant"]): r for r in rd(f"{R}/c2_summary.csv")}
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.55, wspace=0.32)
    ax = fig.add_subplot(gs[0, :3])
    tcross = {}
    for f in ("none", "hb", "nest"):
        t, x = map(np.array, zip(*sorted(traj[(f, "const")])))
        i0 = int(np.argmax(x <= 0)); tcross[f] = t[i0]
        lab, col = FIL[f]
        ax.plot(t - t[i0], x, color=col, lw=1.3, label=lab, zorder=3 if f == "nest" else 2)
        ov = fl(summ[(f, "const")]["overshoot"])
        if ov > 1:
            ax.axhline(-ov, color=col, lw=0.8, ls="--")
            up = f == "nest"
            ax.text(205, -ov + (0.6 if up else -0.6), f"{lab}: overshoot {ov:.2f} cη (τ + ½ = {TAU[f] + 0.5:.2f})",
                    color=TXT2, fontsize=7.5, ha="right", va="bottom" if up else "top")
    ax.set_xlim(-30, 210); ax.set_ylim(-26, 32)
    ax.set_xlabel("steps after the first crossing of x = 0"); ax.set_ylabel("x / (cη)")
    ax.legend(loc="upper right", ncol=3)
    ax.text(0.0, -0.22, "s = 0, constant η, ramp-steady momentum from x₀ = 300 cη (lane 0).\n"
            "Nesterov swings 19, 10, 6, 4 … then its final cycle: median 80 steps after the crossing (64 lanes);\n"
            "heavy ball 161 steps, into period 10–36 cycles. A sequence of swings, not an e^(−t/20) decay.",
            transform=ax.transAxes, va="top", fontsize=7.5, color=TXT2)
    tag(ax, "a  Approach from far (C2)")
    # final cycles
    for j, f in enumerate(("none", "nest", "hb")):
        a2 = fig.add_subplot(gs[1, j])
        t, x = map(np.array, zip(*sorted(traj[(f, "const")])))
        p = final_period(x)
        n = 24
        a2.plot(t[-n:] - t[-n], x[-n:], color=FIL[f][1], marker="o", ms=3.5, lw=1.0)
        for v in (0.5, -0.5):
            a2.axhline(v, color=TXT2, lw=0.8, ls=":")
        a2.set_ylim(-2.6, 2.6); a2.set_xlabel("last 24 steps")
        if j == 0:
            a2.set_ylabel("x / (cη)")
        desc = {2: "±cη/2 hop", 4: "period 4", 8: "period 8"}.get(p, f"period {p}")
        tag(a2, f"{'bcd'[j]}  {FIL[f][0]}: {desc}")
    fig.text(0.02, -0.04, "Dotted: ±cη/2. Lane 0 has lattice offset q = 0.006 (x₀ mod cη): inside Nesterov's P4 band, "
             "outside its P2 band (|q − ½| < 0.037), so it cannot reach the hop (C1: existence ≠ capture).",
             fontsize=7.5, color=TXT2)
    # lag under warmup
    a3 = fig.add_subplot(gs[0, 3])
    variants = ["const", "warm100_cross0.5", "warm100_cross1.0", "warm300_cross0.5", "warm300_cross1.0",
                "warm1000_cross0.5", "warm1000_cross1.0"]
    labels = ["const", "100 ½", "100 end", "300 ½", "300 end", "1000 ½", "1000 end"]
    for f, dx in (("nest", -0.12), ("hb", 0.12)):
        y = [fl(summ[(f, v)]["lag"]) for v in variants]
        a3.plot(np.arange(len(variants)) + dx, y, "o", color=FIL[f][1], ms=5, label=FIL[f][0])
        a3.axhline(TAU[f], color=FIL[f][1], lw=0.8, ls="--")
    a3.axhline(7, color=TXT, lw=0.8, ls=":")
    a3.text(6.3, 7.4, "real 0.8B ≈ 7", fontsize=7.5, ha="right", color=TXT2)
    a3.text(0, 4.5, "dashed: τ = 18.05 (Nest.), 19 (HB)", fontsize=7, color=TXT2)
    a3.set_xticks(range(len(variants))); a3.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    a3.set_ylim(0, 22); a3.set_ylabel("steps from g flip to N flip")
    a3.legend(loc="lower left", bbox_to_anchor=(0, 0.40))
    tag(a3, "e  Reversal lag")
    a4 = fig.add_subplot(gs[1, 3])
    for f, dx in (("nest", -0.12), ("hb", 0.12)):
        y = [fl(summ[(f, v)]["overshoot_over_eta"]) for v in variants]
        a4.plot(np.arange(len(variants)) + dx, y, "o", color=FIL[f][1], ms=5)
    a4.set_xticks(range(len(variants))); a4.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    a4.set_ylim(0, 22); a4.set_ylabel("first overshoot / η at crossing")
    a4.set_xlabel("warmup Tw; crossing at ½ / end of ramp")
    tag(a4, "f  Overshoot under warmup")
    fig.savefig(f"{out}/F1_hop.png"); plt.close(fig)
    lags = {v: round(fl(summ[("nest", v)]["lag"]), 2) for v in variants}
    print("F1 Nesterov lag by variant:", lags)


# ---------------------------------------------------------------- F2: C1 bands, existence vs capture
PCLS = [("2", C[0]), ("4", C[1]), ("6–16", C[2]), ("18–64", C[6]), ("no period ≤ 64", GREY)]


def pcls(p):
    if p == 2:
        return 0
    if p == 4:
        return 1
    if 6 <= p <= 16:
        return 2
    if p >= 18:
        return 3
    return 4


def f2(D, R, out):
    rows = rd(f"{D}/c1_lattice.csv")
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.2), gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.45,
                                                                      wspace=0.25))
    for j, f in enumerate(("none", "nest", "hb")):
        ax = axs[0, j]
        s = [r for r in rows if r["filter"] == f and r["init"] == "far"]
        q = np.array([fl(r["q"]) for r in s]); cen = np.array([fl(r["centre"]) for r in s])
        pc = np.array([pcls(int(r["period"])) for r in s])
        b2, b4 = H_M1[f] / 2, IMH[f]
        if f != "none":
            ax.axvspan(0.5 - b2, 0.5 + b2, color=C[0], alpha=0.12, lw=0)
            ax.axvspan(0, b4, color=C[1], alpha=0.12, lw=0); ax.axvspan(1 - b4, 1, color=C[1], alpha=0.12, lw=0)
        for k, (lab, col) in enumerate(PCLS):
            m = pc == k
            if m.any():
                ax.scatter(q[m], cen[m], s=4 if k < 2 else 2, color=col, lw=0, label=(f"period {lab}" if k < 4 else lab),
                           zorder=3 if k < 2 else 2)
        ax.set_xlim(0, 1); ax.set_ylim((-0.55, 0.55) if f == "none" else (-0.12, 0.12))
        ax.set_xlabel("initial lattice offset q = x₀ mod cη  (units cη)")
        if j == 0:
            ax.set_ylabel("centre of the final cycle / (cη)")
        n2 = int((pc == 0).sum())
        txt = (f"P2 band |q−½| < H(−1)/2 = {b2:.4f}\nP2 lanes: {n2}/2000 = {n2 / 2000:.3f} (H(−1) = {H_M1[f]:.4f})"
               if f != "none" else "every offset hops: P2 2000/2000\ncentre = q − ½, |δ| < ½")
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7.5, color=TXT2)
        tag(ax, f"{'abc'[j]}  {FIL[f][0]}, far start")
        if j == 1:
            ax.legend(loc="lower right", markerscale=2.5, fontsize=7)
        # period mix
        a2 = axs[1, j]
        x = np.arange(len(PCLS))
        for init, dx, hatch in (("far", -0.2, None), ("near", 0.2, "////")):
            s = [r for r in rows if r["filter"] == f and r["init"] == init]
            cnt = Counter(pcls(int(r["period"])) for r in s)
            sh = [cnt.get(k, 0) / len(s) for k in range(len(PCLS))]
            a2.bar(x + dx, sh, width=0.38, color=[c for _, c in PCLS], hatch=hatch, edgecolor="white", lw=0.5,
                   label=f"{init} start")
        if f != "none":
            a2.plot([-0.45, 0.45], [H_M1[f]] * 2, color=TXT, lw=1.0, ls="--")
            a2.plot([0.55, 1.45], [2 * IMH[f]] * 2, color=TXT, lw=1.0, ls="--")
        a2.set_xticks(x); a2.set_xticklabels([lab for lab, _ in PCLS], fontsize=7.5)
        a2.set_xlabel("final period"); a2.set_yscale("log"); a2.set_ylim(3e-4, 1.5)
        if j == 0:
            a2.set_ylabel("share of 2000 lanes")
        if j == 1:
            a2.legend(loc="upper right", fontsize=7)
        tag(a2, f"{'def'[j]}  final periods, {FIL[f][0]}")
    fig.text(0.02, 0.005, "s = 0, constant η. Shaded: existence bands (blue P2, orange P4). No P2/P4 lane ever lies "
             "outside its band; heavy ball never enters its bands from far (in-band lanes end in period 14). "
             "Dashed in d–f: band width = predicted share if every in-band lane were captured.",
             fontsize=7.5, color=TXT2)
    fig.savefig(f"{out}/F2_band.png"); plt.close(fig)


# ---------------------------------------------------------------- F3: C5 regimes
def f3(D, R, out):
    rows = rd(f"{D}/c5_regimes.csv")
    by = defaultdict(list)
    for r in rows:
        by[r["filter"]].append(r)
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.7), gridspec_kw=dict(wspace=0.32))
    for f in ("none", "hb", "nest"):
        s = sorted(by[f], key=lambda r: fl(r["rho"]))
        rho = np.array([fl(r["rho"]) for r in s]); col = FIL[f][1]
        axs[0].plot(rho, [fl(r["ratio_crossfit"]) for r in s], "-o", ms=3, color=col, label=FIL[f][0])
        axs[1].plot(rho, [fl(r["uphill"]) for r in s], "-o", ms=3, color=col, label=FIL[f][0])
        axs[2].plot(rho, [fl(r["excess_over_ceta_s"]) for r in s], "-o", ms=3, color=col, label=FIL[f][0])
        axs[3].plot(rho, [fl(r["excess_over_insample"]) for r in s], "-o", ms=3, color=col, label=FIL[f][0])
        if f == "nest":
            axs[0].plot(rho, [fl(r["ratio_ideal"]) for r in s], ":", color=col, lw=1.2)
            axs[1].plot(rho, [fl(r["uphill_inband"]) for r in s], "--", color=col, lw=1.0)
            axs[2].plot(rho, [fl(r["excess_inband"]) / (1 / fl(r["rho"])) for r in s], "--", color=col, lw=1.0)
    rr = np.logspace(-3, 2, 50)
    a = axs[0]
    a.axhline(-1, color=TXT, lw=0.8, ls="--"); a.axhline(0, color=GREY, lw=0.6)
    a.plot([1e-3, 3e-2], [0.9, 0.9], color=C[7], lw=1.2, ls="--")
    a.text(1.2e-3, 0.78, "old prediction +0.9 (refuted)", fontsize=7, color=TXT2)
    a.text(1.2e-3, -0.93, "own-sign identity −1 (dotted: measured)", fontsize=7, color=TXT2)
    a.set_ylim(-1.15, 1.05); a.set_ylabel("after / before (cross-fit monitor)")
    tag(a, "a  Ratio (C3, C5)")
    a = axs[1]
    a.axhline(0.9, color=TXT, lw=0.8, ls="--"); a.axvline(10, color=TXT, lw=0.8, ls=":")
    a.text(11, 0.55, "clean hop\nfrom ρ ≈ 10", fontsize=7, color=TXT2)
    a.text(1.2e-3, 0.93, "uphill ≥ 0.9", fontsize=7, color=TXT2)
    a.text(1.2e-3, 0.62, "dashed: Nesterov,\nin-band offsets only", fontsize=7, color=TXT2)
    a.set_ylim(0.45, 1.02); a.set_ylabel("uphill share P(slope after < 0)")
    tag(a, "b  Uphill share")
    a = axs[2]
    a.plot(rr, rr / 8, color=TXT, lw=0.8, ls="--")
    a.text(4, 0.25, "h(cη)²/8", fontsize=7, color=TXT2, rotation=38)
    a.text(1.2e-3, 7, "dashed blue: Nesterov in-band offsets", fontsize=7, color=TXT2)
    for v, f in ((0.313, "none"), (1.2, "nest")):
        a.plot([1e-3, 0.3], [v, v], color=FIL[f][1], lw=0.9, ls="--")
    a.set_yscale("log"); a.set_ylim(0.1, 20); a.set_ylabel("excess loss / (cη·s)")
    a.text(1.2e-3, 0.36, "0.31 (no mom.)", fontsize=7, color=TXT2); a.text(1.2e-3, 1.4, "1.2 (Nesterov)",
                                                                             fontsize=7, color=TXT2)
    tag(a, "c  Excess loss")
    a = axs[3]
    a.axhline(math.pi / 8, color=FIL["none"][1], lw=0.9, ls="--")
    a.axhline(2.7, color=FIL["nest"][1], lw=0.9, ls="--")
    a.axhspan(0.66, 0.72, color=TXT, alpha=0.15, lw=0)
    a.text(1.2e-3, 0.74, "real 0.8B, step 1,000: 0.66–0.72", fontsize=7, color=TXT2)
    a.text(1.2e-3, 2.8, "2.7", fontsize=7, color=TXT2); a.text(1.2e-3, 0.30, "π/8", fontsize=7, color=TXT2)
    a.axvspan(0.95, 1.25, color=TXT, alpha=0.15, lw=0)
    a.text(1.4, 1.1, "Nesterov: ρ ≈ 0.95–1.25", fontsize=7, color=TXT2)
    a.set_ylim(0.2, 3.2); a.set_ylabel("excess loss / (η·in-sample slope before)")
    tag(a, "d  Excess / in-sample")
    for a in axs:
        a.set_xscale("log"); a.set_xlabel("ρ = hη / s")
    axs[0].legend(loc="center right", fontsize=7)
    fig.savefig(f"{out}/F3_regimes.png"); plt.close(fig)
    s = sorted(by["nest"], key=lambda r: fl(r["rho"]))
    rho = np.array([fl(r["rho"]) for r in s]); e = np.array([fl(r["excess_over_insample"]) for r in s])
    for lo, hi in ((0.66, 0.72),):
        lr = np.interp([hi, lo], e[::-1], rho[::-1]) if np.all(np.diff(e) < 0) else None
        print("F3 Nesterov excess/in-sample by rho:", [(round(a, 3), round(b, 3)) for a, b in zip(rho, e)])
        print("F3 rho range for 0.66-0.72 (monotone interp):", lr)


# ---------------------------------------------------------------- F4: C4 boundary layer
def f4(D, R, out):
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.7), gridspec_kw=dict(wspace=0.32))
    ks = rd(f"{R}/c4_kscan.csv")
    k = np.array([fl(r["k"]) for r in ks])
    a = axs[0]
    a.plot(k, [fl(r["radius_theory"]) for r in ks], color=GREY, lw=4, label="theory: largest |root|")
    a.plot(k[::8], [fl(r["rate_sim"]) for r in ks][::8], "o", ms=3, color=C[0], label="simulated decay rate")
    a.axvline(KSTAR, color=C[7], lw=0.9, ls=":"); a.axhline(1, color=GREY, lw=0.6)
    a.text(KSTAR + 0.03, 0.15, f"k* = {KSTAR:.3f}", fontsize=7, color=TXT2)
    a.text(1.02, 0.02, "deadbeat k = 1", fontsize=7, color=TXT2)
    a.set_xlabel("k = (1−μ)hη / w"); a.set_ylabel("per-step contraction (linear zone)")
    a.set_ylim(0, 1.6); a.legend(loc="upper left", fontsize=7)
    tag(a, "a  Linear-zone k scan")
    sk = rd(f"{R}/c4_sat_keff.csv")
    a = axs[1]
    for x0, mk, col in (("2.37", "o", C[0]), ("50.37", "s", C[1])):
        s = [r for r in sk if r["x0"] == x0]
        ke = np.array([fl(r["k_eff"]) for r in s]); amp = np.array([fl(r["amp_tail"]) for r in s])
        cv = np.array([int(r["converged"]) for r in s])
        a.scatter(ke[cv == 1], np.maximum(amp[cv == 1], 1e-3), marker=mk, s=18, color=col,
                  label=f"x₀ = {float(x0):g} cη, converges")
        a.scatter(ke[cv == 0], np.maximum(amp[cv == 0], 1e-3), marker=mk, s=18, facecolor="white",
                  edgecolor=col, label=f"x₀ = {float(x0):g} cη, not converged")
    a.axvline(KSTAR, color=C[7], lw=0.9, ls=":")
    a.set_yscale("log"); a.set_ylim(5e-4, 30); a.set_xlim(0, 3.5)
    a.set_xlabel("k_eff = k·h/ĥ"); a.set_ylabel("tail amplitude / (cη)  (floor 1e−3 = 0)")
    a.legend(loc="center right", fontsize=6.5)
    a.text(0.05, 12, "below k*: tail 0 (deadbeat-like);\nabove: the ±cη/2 hop returns (0.5)", fontsize=6.5, color=TXT2)
    tag(a, "b  sat(n/w): threshold")
    no = rd(f"{D}/c4_noise.csv")
    a = axs[2]
    for v, col, lab in (("muon", C[0], "Muon (sign)"), ("bl_k0.5", C[2], "sat, k = 0.5"), ("bl_k1", C[3], "sat, k = 1")):
        s = sorted([r for r in no if r["variant"] == v], key=lambda r: fl(r["rho"]))
        rho = np.array([fl(r["rho"]) for r in s])
        a.plot(rho, [fl(r["excess"]) for r in s], "-o", ms=3, color=col, label=lab)
        if v != "muon":
            m = rho >= 1
            a.plot(rho[m], np.array([fl(r["linear_theory"]) for r in s])[m], ls="--", lw=0.9, color=TXT)
    a.axhline(0.125, color=GREY, lw=0.6, ls=":")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("ρ = hη / s"); a.set_ylabel("excess loss (h = cη = 1)")
    a.legend(loc="upper right", fontsize=7)
    a.text(0.011, 2e-6, "dashed: linear-zone theory\ndotted: hop h(cη)²/8", fontsize=6.5, color=TXT2)
    tag(a, "c  Excess loss under noise")
    rs = rd(f"{R}/c4_residual.csv")
    a = axs[3]
    al = np.linspace(0, 0.6, 61)
    for kk, col in (("0.5", C[2]), ("1.0", C[3])):
        s = [r for r in rs if r["k"] == kk]
        a.plot([fl(r["alpha"]) for r in s], [fl(r["amp"]) for r in s], "o", ms=6, color=col, label=f"measured, k = {kk}")
        kf = float(kk)
        a.plot(al, al / (2 * (1 - 0.744 * (1 - al) * kf)), color=col, lw=1.0)
    a.plot(al, al / 2, color=TXT, lw=0.9, ls="--", label="old αcη/2")
    a.set_xlabel("α (residual sign share)"); a.set_ylabel("hop amplitude / (cη)")
    a.legend(loc="upper left", fontsize=7)
    a.text(0.22, 0.03, "line: αcη / (2(1 − 0.744(1−α)k))", fontsize=7, color=TXT2)
    tag(a, "d  Residual hop amplitude")
    fig.savefig(f"{out}/F4_boundary.png"); plt.close(fig)


# ---------------------------------------------------------------- F5: C6 valley
def f5(D, R, out):
    tr = rd(f"{R}/c6_valley_traj.csv")
    sm = rd(f"{R}/c6_summary.csv")
    h0, eta = 100.0, 0.01
    K = h0 / math.e

    def h_gen(c, x2r):  # h c^2 (4 E[x^2]/(c eta)^2) = K ln(h0/h)
        lo, hi = 1e-9, h0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid * c * c * 4 * x2r - K * math.log(h0 / mid) > 0:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.7), gridspec_kw=dict(wspace=0.32))
    cc = {"1.0": C[0], "0.5": C[1], "0.25": C[2]}
    for j, lane in enumerate(("p2_recentre", "p2")):
        a = axs[j]
        for c in ("1.0", "0.5", "0.25"):
            s = [r for r in tr if r["lane"] == lane and r["c_after"] == c]
            a.plot([int(r["t"]) / 1000 for r in s], [fl(r["h"]) for r in s], color=cc[c], lw=1.4,
                   label=f"c → {c}")
            m = [r for r in sm if r["lane"] == lane and r["c_after"] == c][0]
            hp = fl(m["h_pred_c2"]) if lane == "p2_recentre" else h_gen(float(c), fl(m["x2_over_ceta2_2"]))
            a.plot([40, 80], [hp, hp], color=TXT, lw=0.9, ls="--")
        a.axvline(40, color=GREY, lw=0.8, ls=":")
        a.set_ylim(0, 115); a.set_xlabel("step (thousands)")
        a.set_ylabel("h(y) = h0·e^(βy)")
        a.legend(loc="center right", fontsize=7)
        if lane == "p2_recentre":
            a.text(1, 112, "re-centred hop after the switch\ndashed: h c² = (8a/β²η²) ln(h0/h)", fontsize=7,
                   color=TXT2, va="top")
            tag(a, "a  Centred hop: h rises as c shrinks")
        else:
            a.text(1, 112, "no re-centring: lattice moves, c = ½ → period 4\ndashed: general balance with "
                   "measured E[x²]", fontsize=7, color=TXT2, va="top")
            tag(a, "b  Same start, lattice not re-centred")
    a = axs[2]
    for c in ("1.0", "0.5", "0.25"):
        s = [r for r in tr if r["lane"] in ("p2", "p2_recentre", "p4", "mid") and r["c_after"] == c
             and 2000 <= int(r["t"]) <= 40000]
        a.scatter([1e4 * fl(r["hop_formula_gy"]) for r in s], [1e4 * fl(r["mean_gy"]) for r in s], s=4,
                  color=cc["1.0"], lw=0, alpha=0.6)
    a.plot([-2.1, 0.3], [-2.1, 0.3], color=TXT, lw=0.8, ls="--")
    a.set_xlim(-2.1, 0.3); a.set_ylim(-2.1, 0.3)
    a.set_xlabel("formula (c²η²/8)h′(y)(1+4δ²/(cη)²) + a·y  (×10⁻⁴)")
    a.set_ylabel("measured hop-averaged ∂L/∂y  (×10⁻⁴)")
    a.text(0.03, 0.97, "c = 1, steps 2k–40k, 50-step means,\n4 lanes; max error / (a|y|) = 1.7e−6", transform=a.transAxes,
           va="top", fontsize=7, color=TXT2)
    tag(a, "c  Averaged y-gradient vs formula")
    a = axs[3]
    lanes = [("p2_recentre", "centred"), ("p2", "p2 start"), ("p4", "p4 start"), ("mid", "mid offset"),
             ("noise_rho10", "noise ρ=10")]
    x = np.arange(len(lanes))
    for c, dx in (("0.5", -0.2), ("0.25", 0.2)):
        mv = [fl([r for r in sm if r["lane"] == ln and r["c_after"] == c][0]["hc_ratio_meas"]) for ln, _ in lanes]
        pv = fl([r for r in sm if r["lane"] == "p2" and r["c_after"] == c][0]["hc_ratio_pred"])
        a.bar(x + dx, mv, width=0.38, color=cc[c], label=f"c = {c}: measured", edgecolor="white", lw=0.5)
        a.plot([-0.5, len(lanes) - 0.5], [pv, pv], color=cc[c], lw=1.0, ls="--")
    a.axhline(1, color=TXT, lw=0.9, ls=":")
    a.text(len(lanes) - 0.5, 1.03, "pinned (real runs: back to control)", fontsize=7, color=TXT2, ha="right")
    a.set_xticks(x); a.set_xticklabels([l for _, l in lanes], rotation=30, ha="right", fontsize=7)
    a.set_ylim(0, 1.55); a.set_ylabel("(h·c) after / before the switch")
    a.legend(loc="upper left", fontsize=7, ncol=2)
    a.text(0.02, 0.86, "dashed: centred-hop law", transform=a.transAxes, fontsize=7, color=TXT2)
    tag(a, "d  h·c is not pinned")
    fig.savefig(f"{out}/F5_valley.png"); plt.close(fig)


# ---------------------------------------------------------------- F6/F7: C7 matrix toy
BINS = ["r1", "2%", "5%", "10%", "25%", "50%", "100%"]
BINLAB = ["rank 1", "≤2%", "2–5%", "5–10%", "10–25%", "25–50%", "50–100%"]


def c7_load(R):
    blk = defaultdict(dict)
    for r in rd(f"{R}/c7_blocks.csv"):
        if r["seed"] != "0":
            continue
        key = (r["variant"], r["sigma"])
        st = int(r["step"])
        blk[key].setdefault(st, {})[r["bin"]] = r
    return blk


def f6(D, R, out, blk):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blu", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be",
                                                     "#0e3d7e"])
    fig = plt.figure(figsize=(13.5, 7.6))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.9, 1.25], hspace=0.22)
    gs = gs0[0].subgridspec(2, 3, height_ratios=[1.5, 0.42], hspace=0.08, wspace=0.25)
    gl = gs0[1].subgridspec(1, 3, wspace=0.25)
    sigmas = ["1e-07", "1e-06", "1e-05"]
    for j, sg in enumerate(sigmas):
        d = blk[("muon", sg)]
        steps = sorted(d)
        U = np.array([[fl(d[s][b]["uphill"]) for s in steps] for b in BINS])
        Us = np.array([np.convolve(row, np.ones(5) / 5, mode="same") for row in U])  # 50-step mean for the front
        a = fig.add_subplot(gs[0, j])
        a.grid(False)
        im = a.imshow(U, aspect="auto", cmap=cmap, vmin=0.5, vmax=1.0, origin="upper",
                      extent=[steps[0] - 5, steps[-1] + 5, len(BINS) - 0.5, -0.5], interpolation="nearest")
        # front: deepest bin, contiguous from rank 1, with uphill >= 0.9
        fr = []
        for col in Us.T:
            n = 0
            while n < len(BINS) and col[n] >= 0.9:
                n += 1
            fr.append(n - 0.5)
        a.step(steps, fr, where="mid", color=C[1], lw=1.6)
        for xv in (300, 900):
            a.axvline(xv, color="white", lw=0.8, ls="--")
        a.set_yticks(range(len(BINS))); a.set_yticklabels(BINLAB if j == 0 else [], fontsize=7)
        a.set_xticklabels([])
        rho_note = {"1e-07": "low noise", "1e-06": "", "1e-05": "high noise"}[sg]
        tag(a, f"{'abc'[j]}  Muon, noise σ = {float(sg):.0e} {rho_note}".rstrip())
        e = fig.add_subplot(gs[1, j], sharex=a)
        e.plot(steps, [fl(d[s]["r1"]["eta"]) for s in steps], color=TXT, lw=1.2)
        e.set_ylim(0, 0.011); e.set_yticks([0, 0.01])
        if j == 0:
            e.set_ylabel("η")
    cax = fig.add_axes([0.915, 0.53, 0.008, 0.33])
    cb = fig.colorbar(im, cax=cax); cb.set_label("uphill share", fontsize=7.5); cb.ax.tick_params(labelsize=7)
    # loss panels
    var = [("muon", "Muon", C[0]), ("bl_or_k1", "BL oracle k = 1", C[1]), ("bl_or_k0.5", "BL oracle k = 0.5", C[2]),
           ("bl_or_k0.25", "BL oracle k = 0.25", C[3]), ("res0.25_or_k1", "residual α = 0.25", C[4]),
           ("bl_crossfit_k1", "BL online cross-fit ĥ", C[5])]
    for j, (sg, which) in enumerate((("1e-06", "loss_top"), ("1e-06", "loss"), ("1e-05", "loss_top"))):
        a = fig.add_subplot(gl[0, j])
        for v, lab, col in var:
            d = blk[(v, sg)]; steps = sorted(d)
            a.plot(steps, [fl(d[s]["r1"][which]) for s in steps], color=col, lw=1.2, label=lab)
        a.set_yscale("log"); a.set_xlabel("step")
        a.set_ylabel({"loss_top": "top-subspace loss", "loss": "total loss"}[which])
        tag(a, f"{'def'[j]}  {'top-subspace' if which == 'loss_top' else 'total'} loss, σ = {float(sg):.0e}")
        if j == 1:
            a.legend(loc="lower right", fontsize=7, ncol=2)
    fig.text(0.02, -0.01, "W 256×128, P, Q spectra i⁻¹, exact polar, near start (e0 = 1e−4), schedule 300 warmup / "
             "600 constant / 600 decay to 10%. Orange line: deepest bin, contiguous from rank 1, with uphill ≥ 0.9 "
             "(50-step mean). Dashed: end of warmup, start of decay.", fontsize=7.5, color=TXT2)
    fig.savefig(f"{out}/F6_fronts.png"); plt.close(fig)
    # fronts quoted in THEORY.md
    for sg in sigmas:
        d = blk[("muon", sg)]
        res = []
        for lo, hi in ((50, 100), (250, 300), (450, 500), (850, 900), (1150, 1200), (1450, 1500)):
            ss = [s for s in d if lo < s <= hi]
            U = [np.mean([fl(d[s][b]["uphill"]) for s in ss]) for b in BINS]
            n = 0
            while n < len(BINS) and U[n] >= 0.9:
                n += 1
            res.append((f"{lo}-{hi}", BINLAB[n - 1] if n else "none", round(U[-1], 2)))
        print("F6 front muon", sg, res)


def f7(D, R, out, blk):
    lo, hi = 400, 900
    var = [("muon", "Muon", C[0]), ("bl_or_k1", "BL oracle k = 1", C[1]), ("bl_or_k0.5", "BL oracle k = 0.5", C[2]),
           ("bl_or_k0.25", "BL oracle k = 0.25", C[3]), ("bl_crossfit_k1", "BL online cross-fit ĥ", C[5])]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 6.2), gridspec_kw=dict(hspace=0.5, wspace=0.28))
    x = np.arange(len(BINS))
    stats = {}
    for i, sg in enumerate(("1e-06", "1e-05")):
        mu_abs = None
        for v, lab, col in var:
            d = blk[(v, sg)]
            ss = [s for s in d if lo < s <= hi]
            up = [np.mean([fl(d[s][b]["uphill"]) for s in ss]) for b in BINS]
            cm = [np.mean([fl(d[s][b]["c_mean"]) for s in ss]) for b in BINS]
            ab = np.array([np.mean([fl(d[s][b]["abs_after"]) for s in ss]) for b in BINS])
            if v == "muon":
                mu_abs = ab
            stats[(v, sg)] = (up, cm, ab / mu_abs)
            kw = dict(color=col, marker="o", ms=4, lw=1.2, label=lab)
            axs[i, 0].plot(x, up, **kw)
            axs[i, 1].plot(x, cm, **kw)
            axs[i, 2].plot(x, ab / mu_abs, **kw)
        axs[i, 0].axhline(0.9, color=TXT, lw=0.8, ls="--"); axs[i, 0].set_ylim(0, 1.05)
        axs[i, 0].set_ylabel("uphill share")
        axs[i, 1].set_ylim(0, 1.05); axs[i, 1].set_ylabel("mean step factor c")
        axs[i, 2].set_yscale("log"); axs[i, 2].axhline(1, color=TXT, lw=0.8, ls=":")
        axs[i, 2].set_ylabel("|slope after| / Muon's")
        for j in range(3):
            axs[i, j].set_xticks(x); axs[i, j].set_xticklabels(BINLAB, rotation=30, ha="right", fontsize=7)
        tag(axs[i, 0], f"{'ad'[i]}  uphill per rank bin, σ = {float(sg):.0e}")
        tag(axs[i, 1], f"{'be'[i]}  BL step factor c per bin")
        tag(axs[i, 2], f"{'cf'[i]}  |after| amplitude vs Muon")
    axs[0, 0].legend(loc="lower left", fontsize=6.5)
    fig.text(0.02, 0.0, f"Means over steps {lo}–{hi} (constant η). BL c_i = min(1, k·s_i/((1−μ)ĥ_iη)). "
             "BL removes the chatter (uphill < 0.9) only in the top bins; below, c ≈ 1 and it is plain Muon.",
             fontsize=7.5, color=TXT2)
    fig.savefig(f"{out}/F7_bl_bins.png"); plt.close(fig)
    for k_, (up, cm, ar) in stats.items():
        print("F7", k_, "uphill", [round(u, 2) for u in up], "c", [round(c, 2) for c in cm],
              "|after|/muon", [round(a, 2) for a in ar])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toy", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    args = ap.parse_args()
    D, R, out = f"{args.toy}/data", f"{args.toy}/data_r2", f"{args.toy}/figures"
    os.makedirs(out, exist_ok=True)
    f1(D, R, out); f2(D, R, out); f3(D, R, out); f4(D, R, out); f5(D, R, out)
    blk = c7_load(R)
    f6(D, R, out, blk); f7(D, R, out, blk)
    print("wrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
