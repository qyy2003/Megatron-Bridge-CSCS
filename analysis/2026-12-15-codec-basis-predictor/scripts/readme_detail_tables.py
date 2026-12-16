"""Condensed README tables of the detail bench (stdlib), from codec_detail.py's CSVs:

    python3 scripts/readme_detail_tables.py data/detail_raw > data/detail_summary/readme_tables.md
"""

import math
import sys

import summarize_detail as SD
from summarize_detail import BINS, NB, Pool, div, fmt, sq, table

raw = sys.argv[1]
tot, f = SD.load(raw, "inside_tot")
cross, fc = SD.load(raw, "inside_cross")
steps, fs = SD.load(raw, "replay_steps")
sig, fg = SD.load(raw, "replay_signal")
kinds, fk = SD.load(raw, "replay_kinds")
C4 = ("zero", "cur", "t2", "oracle")
A = {"0.354": SD.A35, "1.414": SD.A14}
GROUPS = (("top 1%", (0, 1)), ("1-10%", (2, 3, 4)), ("10-25%", (5,)), ("25-50%", (6,)), ("50-100%", (7,)))


def P1(w, c, a):
    return Pool(tot, f, lambda k: k[0] == w and k[3] == c and k[4] == a)


def j(vals, d=3):
    return " / ".join(fmt(v, d) for v in vals)


out = []
out.append("**Table D.1** Totals (one step, exact state; pooled over the 4 eval steps and 122 parts). Cells zero / cur / t2 / oracle.\n")
rows = []
for w in ("104", "494", "1004"):
    for al, a in A.items():
        Ps = [P1(w, c, a) for c in C4]
        rows.append([w, al, j([div(P["bits"], P["values"]) for P in Ps]), j([sq(P["eO2"], P["O2"]) for P in Ps]),
                     j([sq(P["eO2"], P["dn2"]) for P in Ps]), j([div(P["OhO"], math.sqrt(P["Oh2"] * P["O2"])) for P in Ps]),
                     j([sq(P["eG2"], P["G2"]) for P in Ps])])
out.append(table(["window", "alpha", "bits/value", "e_O/|O|", "e_O/d_noise", "cos(O_hat, O)", "e_G"], rows))

out.append("\n**Table D.2** Per rank bin of each candidate's own basis, window 1004, alpha 1.414 (cells zero / cur / t2 / oracle). "
           "energy = share of |G_X|^2; noise = |G_X - G|^2 / |G_X|^2 in the bin; capped = value-weighted share of (part, bin, "
           "datacenter) steps set by the noise cap; err/noise = per-datacenter quantization error / bin noise.\n")
Ps = [P1("1004", c, SD.A14) for c in C4]
rows = []
for b in range(NB):
    def col(fn):
        return j([fn(P) for P in Ps], 2)
    BT = [sum(P[f"bits_b{i}"] for i in range(NB)) for P in Ps]
    GX = [sum(P[f"GX2{i}"] for i in range(NB)) for P in Ps]
    rows.append([BINS[b], fmt(div(Ps[1][f"vals{b}"], sum(Ps[1][f"vals{i}"] for i in range(NB))), 4),
                 j([div(P[f"GX2{b}"], g) for P, g in zip(Ps, GX)], 3), col(lambda P: div(P[f"noise2{b}"], P[f"GX2{b}"])),
                 col(lambda P: sq(P[f"step2n{b}"], P[f"GX2{b}"])), col(lambda P: div(P[f"capn{b}"], P[f"vals{b}"])),
                 col(lambda P: div(P[f"bits_b{b}"], P[f"vals{b}"])), j([div(P[f"bits_b{b}"], t) for P, t in zip(Ps, BT)], 3),
                 col(lambda P: div(P[f"qerr{b}"], P[f"noise2{b}"]))])
out.append(table(["bin", "values", "energy", "noise", "step/rms", "capped", "bits/value", "bit share", "err/noise"], rows))

out.append("\n**Table D.3** Where the update error lands: share of |O_hat - O|^2 per rank bin of the TRUE N (left), and the "
           "attribution by source bin of the candidate's basis, s^2|O(G + err_b) - O|^2 / e_O^2 (right), alpha 1.414.\n")
rows = []
for w in ("104", "494", "1004"):
    for c in C4:
        P = P1(w, c, SD.A14)
        T = sum(P[f"OerrN{b}"] for b in range(NB))
        rows.append([w, c] + [div(sum(P[f"OerrN{b}"] for b in bs), T) for _, bs in GROUPS]
                    + [div(sum(P[f"attr{b}"] for b in bs), P["eO2"]) for _, bs in GROUPS] + [div(P["attr_sum"], P["eO2"])])
out.append(table(["window", "cand"] + [f"N: {g}" for g, _ in GROUPS] + [f"src: {g}" for g, _ in GROUPS] + ["src: sum"], rows))

out.append("\n**Table D.4** Two candidates at the same step and dither (pairs cur-t2 / cur-zero / t2-zero).\n")
rows = []
for w in ("104", "494", "1004"):
    for al, a in A.items():
        Ps = [Pool(cross, fc, lambda k: k[0] == w and k[3] == pr and k[4] == a) for pr in ("cur-t2", "cur-zero", "t2-zero")]
        rows.append([w, al, j([sq(P["d12"], P["O2"]) for P in Ps]), j([sq(P["e1sq"], P["O2"]) for P in Ps[:1]] + [sq(P["e2sq"], P["O2"]) for P in Ps[:2]]),
                     j([div(P["dot12"], math.sqrt(P["e1sq"] * P["e2sq"])) for P in Ps]), j([sq(P["d12"], P["e1sq"] + P["e2sq"]) for P in Ps])])
out.append(table(["window", "alpha", "|O_1 - O_2|/|O|", "e_O/|O| cur / t2 / zero", "cos(err_1, err_2)", "|O_1-O_2| / sqrt(e_1^2 + e_2^2)"], rows))

out.append("\n**Table D.5** Replay through the filter (steady state, coded steps >= 20; T = 46 coded steps; open loop). "
           "one-step = training's diagnostic (coded momentum, exact gradient) over |O1| and over its d_noise; shadow = against "
           "the exact-momentum update; gain = |N_hat - N*|^2 / |c q|^2; bias = |sum_t dO_t| / sqrt(sum_t |dO_t|^2), whole window.\n")
rows = []
for w in ("1000", "450"):
    for m in SD.MODES2:
        for c in SD.CANDS2:
            cfg = f"{c}:{m}"
            P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= SD.SS_FROM)
            K = Pool(kinds, fk, lambda k: k[0] == w and k[1] == cfg and k[2] == "all")
            mm = SD.p2_metrics(P)
            rows.append([w, cfg, mm["bits"], mm["eG"], mm["one"], mm["one_dn1"], mm["sh"], mm["sh_dn"], mm["ratio"], mm["gq"], sq(K["S2"], K["eO2"])])
out.append(table(["window", "config", "bits/value", "e_G", "one-step", "one-step/d_noise", "shadow", "shadow/d_noise", "shadow/one-step",
                  "gain", "bias"], rows))
out.append("\nTraining (in-loop, cur): B:1.4+EF 1.42 bits, one-step 0.71 (1.34 x d_noise), shadow 0.57, ratio 0.81; "
           "B:0.35 2.15 bits, one-step 0.25, shadow 0.47, ratio 1.87.\n")

out.append("\n**Table D.6** Lag structure (coded steps >= 2, pooled over the window; coefficients in N*_t's basis), cur. zero and t2: "
           "lags equal to +-0.005; N error share in rank 1 at 1000: 0.20 (zero) / 0.18 (t2), at 450: 0.09 / 0.08. Theory for "
           "the N error at steady state: lag-1 -0.40 (EF), +0.80 / lag-2 +0.76 (white).\n")
rows = []
for w in ("1000", "450"):
    for m in SD.MODES2:
        cfg = f"cur:{m}"
        P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= 2)
        T = sum(P[f"dNt2L{b}"] for b in range(NB))
        rows.append([w, m, SD.rho(P, "E", 1), SD.rho(P, "E", 2), SD.rho(P, "dN", 1), SD.rho(P, "dN", 2), div(P["dNt2L0"], T),
                     div(sum(P[f"dNt2L{b}"] for b in (6, 7)), T)])
out.append(table(["window", "mode", "E lag-1", "E lag-2", "N err lag-1", "N err lag-2", "N err share rank 1", "N err share 25-100%"], rows))

out.append("\n**Table D.7** The signal before (G) and after (N*) the filter, per rank bin of N*_t, window 1000 (44 steps; window 450 "
           "in brackets for rank 1 and 50-100%). Shares from the lag products: persistent (x2 + x1)/2, alternating (x2 - x1)/2, "
           "rest 1 - x2 (a model: X_t = S + (-1)^t D + rest).\n")
for w in ("1000", "450"):
    pass
P = Pool(sig, fg, lambda k: k[0] == "1000")
Q = Pool(sig, fg, lambda k: k[0] == "450")
rows = []
for X, lab in (("G", "G"), ("N", "N*")):
    for name, fn in (("energy share", lambda P_, b: div(P_[f"{X}t2L{b}"], sum(P_[f"{X}t2L{i}"] for i in range(NB)))),
                     ("persistent", lambda P_, b: SD.split3(P_, X, b)[0]), ("alternating", lambda P_, b: SD.split3(P_, X, b)[1]),
                     ("rest", lambda P_, b: SD.split3(P_, X, b)[2]), ("lag-1", lambda P_, b: SD.rho(P_, X, 1, b))):
        cells = []
        for b in range(NB):
            v = fmt(fn(P, b), 2)
            if b in (0, 7):
                v += f" ({fmt(fn(Q, b), 2)})"
            cells.append(v)
        rows.append([lab, name] + cells)
out.append(table(["X", ""] + list(BINS), rows))
print("\n".join(out))
