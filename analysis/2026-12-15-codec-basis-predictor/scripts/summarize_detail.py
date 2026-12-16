"""Summary of codec_detail.py (stdlib only):

    python3 scripts/summarize_detail.py data/detail_raw data/detail_summary --ref data/raw

Part 1 (inside_tot_*, inside_cross_*): regression of the totals against basis_bench's curves (--ref, job 5640755),
totals per window, per rank bin of the candidate's basis (gradient side), the update error per rank bin of the true N
and its attribution by source bin, per kind at alpha 1.414, and the cross-candidate differences.
Part 2 (replay_*): per configuration pooled over all coded steps and over the steady state (coded step >= 20),
against the training targets; trajectories; lag correlations of the gradient error E and of N_hat - N* per rank bin
of N*; the signal's persistent / alternating / rest split before (G) and after (N*) the filter; per kind; bias.
Writes <out>/tables.md and <out>/replay_traj.csv.
"""

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

NB = 8
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
A35, A14 = "0.353553", "1.41421"
CANDS1 = ("zero", "cur", "t2", "oracle")
CANDS2 = ("zero", "cur", "t2")
MODES2 = ("a1.4ef", "a1.4", "a0.35")
BENCH9 = ("parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2")
SS_FROM = 20
# training (in-loop, scheme B, cur) targets: (one-step e_O/|O|, one-step / d_noise, shadow e_O/|O|, shadow / one-step, bits)
TARGETS = {"a1.4ef": (0.71, 1.34, 0.57, 0.81, 1.42), "a0.35": (0.25, None, 0.47, 1.87, 2.15)}
KEYS = {"inside_tot": 5, "inside_cross": 5, "replay_steps": 4, "replay_signal": 3, "replay_kinds": 4}


def read(path, nkey):
    with open(path, newline="") as fh:
        r = csv.reader(fh)
        head = next(r)
        rows = []
        for row in r:
            rows.append((tuple(row[:nkey]), [float(x) for x in row[nkey:]]))
    return head[nkey:], rows


def load(raw, prefix):
    """{key: summed values} over all processes (sums of per-part sums), and the field names."""
    acc, fields = defaultdict(lambda: None), None
    for path in sorted(glob.glob(os.path.join(raw, f"{prefix}_*_p*.csv"))):
        f, rows = read(path, KEYS[prefix])
        fields = fields or f
        assert f == fields, f"field mismatch in {path}"
        for k, v in rows:
            a = acc[k]
            acc[k] = list(v) if a is None else [x + y for x, y in zip(a, v)]
    return dict(acc), fields


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "-"
    if isinstance(x, str):
        return x
    if x != 0 and (abs(x) < 10 ** -(d - 1) or abs(x) >= 1e4):
        return f"{x:.{max(d - 1, 1)}e}"
    return f"{x:.{d}f}"


def table(head, rows):
    esc = lambda x: x.replace("|", "\\|")  # noqa: E731  (|O| etc. inside a markdown cell)
    out = ["| " + " | ".join(esc(h) for h in head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(x) if not isinstance(x, str) else esc(x) for x in r) + " |")
    return "\n".join(out)


def div(a, b):
    return a / b if b else float("nan")


def sq(a, b):
    v = div(a, b)
    return math.sqrt(v) if v == v and v >= 0 else float("nan")


class Pool:
    """Sum of field vectors selected by a key predicate; access by field name."""

    def __init__(self, acc, fields, pred):
        self.f = {n: i for i, n in enumerate(fields)}
        self.v = [0.0] * len(fields)
        self.n = 0
        for k, v in acc.items():
            if pred(k):
                self.n += 1
                for i, x in enumerate(v):
                    self.v[i] += x

    def __getitem__(self, name):
        return self.v[self.f[name]]


# ------------------------------------------------------------------------------------------
# Part 1
# ------------------------------------------------------------------------------------------

def regression(raw, ref):
    """Per process file: inside_tot rows (cand in zero/cur/t2/oracle) against basis_bench's curves rows, exact."""
    lines, n_cmp, n_same, worst, missing = [], 0, 0, 0.0, 0
    for path in sorted(glob.glob(os.path.join(raw, "inside_tot_e*_p*.csv"))):
        e, p = re.search(r"_e(\d+)_p(\d+)", path).groups()
        rp = os.path.join(ref, f"curves_e{e}_p{p}.csv")
        if not os.path.exists(rp):
            lines.append(f"- window {e} p{p}: no reference file {rp}")
            continue
        with open(path, newline="") as fh:
            mine = list(csv.DictReader(fh))
        with open(rp, newline="") as fh:
            theirs = {(r["eval0"], r["t"], r["kind"], r["cand"], r["alpha"]): r for r in csv.DictReader(fh)}
        for r in mine:
            k = (r["eval0"], r["t"], r["kind"], r["cand"], r["alpha"])
            if k not in theirs:
                missing += 1
                continue
            o = theirs[k]
            for fld in BENCH9:
                n_cmp += 1
                if r[fld] == o[fld]:
                    n_same += 1
                a, b = float(r[fld]), float(o[fld])
                worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    lines.insert(0, f"- {n_cmp} values compared ({n_cmp // len(BENCH9)} rows), {n_same} identical as written (8 significant digits), "
                    f"max rel. difference {worst:.1e}; {missing} rows without a reference row")
    return "\n".join(lines), worst, missing


def part1(raw, out):
    tot, f = load(raw, "inside_tot")
    cross, fc = load(raw, "inside_cross")
    if not tot:
        return ["(no Part 1 output)"]
    md = []
    wins = sorted({k[0] for k in tot}, key=int)
    kinds = sorted({k[2] for k in tot})
    # ---- P1.1 totals ----
    md.append("### P1.1 Totals per window (pooled over the 4 eval steps and all parts)\n")
    rows = []
    for w in wins:
        for a in (A35, A14):
            for c in CANDS1:
                P = Pool(tot, f, lambda k: k[0] == w and k[3] == c and k[4] == a)
                if not P.n:
                    continue
                rows.append([w, a[:5], c, div(P["bits"], P["values"]), sq(P["eG2"], P["G2"]), sq(P["eO2"], P["O2"]), sq(P["eO2"], P["dn2"]),
                             div(P["OhO"], math.sqrt(P["Oh2"] * P["O2"])) if P["Oh2"] > 0 else float("nan"), div(P["shrink"], P["O2"]),
                             sq(P["Oh2"], P["O2"]), div(P["attr_sum"], P["eO2"]), div(P["lin_res"], P["eO2"])])
    md.append(table(["window", "alpha", "cand", "bits/value", "e_G", "e_O/|O|", "e_O/d_noise", "cos(O_hat,O)", "<O_hat-O,O>/|O|^2",
                     "|O_hat|/|O|", "sum_b attr / e_O^2", "lin. residual / e_O^2"], rows))
    # ---- P1.2 gradient side per bin ----
    md.append("\n### P1.2 Gradient side per rank bin of the candidate's own basis (pooled over steps and parts)\n")
    md.append("Columns: share of values; share of |G_X|^2; noise |G_X - G|^2 / |G_X|^2 in the bin; quantizer step / bin rms; share of "
              "(part, bin, datacenter) steps set by the noise cap (value-weighted); rms NS gain; bits per value in the bin; bin's share "
              "of the entropy bits; per-datacenter quantization error / bin |G_X|^2; / bin noise; bin's share of the global error "
              "|G_hat - G|^2; bin's attribution s^2|O(G + err_b) - O|^2 / e_O^2.\n")
    for w in wins:
        for a in (A35, A14):
            for c in CANDS1:
                P = Pool(tot, f, lambda k: k[0] == w and k[3] == c and k[4] == a)
                if not P.n:
                    continue
                V = sum(P[f"vals{b}"] for b in range(NB))
                GX = sum(P[f"GX2{b}"] for b in range(NB))
                BT = sum(P[f"bits_b{b}"] for b in range(NB))
                EG = sum(P[f"eGb{b}"] for b in range(NB))
                rows = []
                for b in range(NB):
                    v = P[f"vals{b}"]
                    rows.append([BINS[b], div(v, V), div(P[f"GX2{b}"], GX), div(P[f"noise2{b}"], P[f"GX2{b}"]), sq(P[f"step2n{b}"], P[f"GX2{b}"]),
                                 div(P[f"capn{b}"], v), sq(P[f"gain2n{b}"], v), div(P[f"bits_b{b}"], v), div(P[f"bits_b{b}"], BT),
                                 div(P[f"qerr{b}"], P[f"GX2{b}"]), div(P[f"qerr{b}"], P[f"noise2{b}"]), div(P[f"eGb{b}"], EG),
                                 div(P[f"attr{b}"], P["eO2"])])
                rows.append(["all", 1.0, 1.0, div(sum(P[f"noise2{b}"] for b in range(NB)), GX), float("nan"),
                             div(sum(P[f"capn{b}"] for b in range(NB)), V), float("nan"), div(BT, V), 1.0,
                             div(sum(P[f"qerr{b}"] for b in range(NB)), GX), div(sum(P[f"qerr{b}"] for b in range(NB)), sum(P[f"noise2{b}"] for b in range(NB))),
                             1.0, div(P["attr_sum"], P["eO2"])])
                md.append(f"**window {w}, alpha {a[:5]}, {c}** (e_G {fmt(sq(P['eG2'], P['G2']))}, e_O/|O| {fmt(sq(P['eO2'], P['O2']))}, "
                          f"{fmt(div(P['bits'], P['values']))} bits/value)\n")
                md.append(table(["bin", "values", "|G_X|^2", "noise/G_X", "step/rms", "capped", "gain", "bits/val", "bit share",
                                 "qerr/G_X", "qerr/noise", "err share", "attr/e_O^2"], rows) + "\n")
    # ---- P1.3 update error per bin of the true N ----
    md.append("\n### P1.3 Update error |O_hat - O|^2 per rank bin of the TRUE N (share), all candidates\n")
    rows = []
    for w in wins:
        for a in (A35, A14):
            for c in CANDS1:
                P = Pool(tot, f, lambda k: k[0] == w and k[3] == c and k[4] == a)
                if not P.n:
                    continue
                T = sum(P[f"OerrN{b}"] for b in range(NB))
                rows.append([w, a[:5], c, sq(P["eO2"], P["O2"])] + [div(P[f"OerrN{b}"], T) for b in range(NB)])
    md.append(table(["window", "alpha", "cand", "e_O/|O|"] + list(BINS), rows))
    md.append("\nAttribution by source bin of the candidate's basis, s^2|O(G + err_b) - O|^2 / e_O^2 (the sum is in P1.1):\n")
    rows = []
    for w in wins:
        for a in (A35, A14):
            for c in CANDS1:
                P = Pool(tot, f, lambda k: k[0] == w and k[3] == c and k[4] == a)
                if P.n:
                    rows.append([w, a[:5], c] + [div(P[f"attr{b}"], P["eO2"]) for b in range(NB)])
    md.append(table(["window", "alpha", "cand"] + list(BINS), rows))
    # ---- P1.4 per kind ----
    md.append("\n### P1.4 Per kind at alpha 1.414 (pooled over the 4 eval steps)\n")
    for w in wins:
        rows = []
        for kd in kinds:
            r = [kd]
            for met in ("bits", "eO", "cos", "shr"):
                for c in CANDS1:
                    P = Pool(tot, f, lambda k: k[0] == w and k[2] == kd and k[3] == c and k[4] == A14)
                    if not P.n:
                        r.append(float("nan"))
                    elif met == "bits":
                        r.append(div(P["bits"], P["values"]))
                    elif met == "eO":
                        r.append(sq(P["eO2"], P["O2"]))
                    elif met == "cos":
                        r.append(div(P["OhO"], math.sqrt(P["Oh2"] * P["O2"])) if P["Oh2"] > 0 else float("nan"))
                    else:
                        r.append(div(P["shrink"], P["O2"]))
            rows.append(r)
        md.append(f"**window {w}** (z = zero, c = cur, t = t2, o = oracle)\n")
        md.append(table(["kind"] + [f"{m} {c[0]}" for m in ("bits", "e_O/|O|", "cos", "shrink") for c in CANDS1], rows) + "\n")
    # ---- P1.5 cross ----
    md.append("\n### P1.5 Across candidates at the same step and dither\n")
    rows = []
    for w in wins:
        for a in (A35, A14):
            for pair in sorted({k[3] for k in cross}):
                P = Pool(cross, fc, lambda k: k[0] == w and k[3] == pair and k[4] == a)
                if not P.n:
                    continue
                rows.append([w, a[:5], pair, sq(P["d12"], P["O2"]), sq(P["e1sq"], P["O2"]), sq(P["e2sq"], P["O2"]),
                             div(P["dot12"], math.sqrt(P["e1sq"] * P["e2sq"])), sq(P["d12"], P["e1sq"] + P["e2sq"])])
    md.append(table(["window", "alpha", "pair", "|O_1 - O_2|/|O|", "e_O1/|O|", "e_O2/|O|", "cos(err_1, err_2)",
                     "|O_1-O_2| / sqrt(e1^2+e2^2)"], rows))
    return md


# ------------------------------------------------------------------------------------------
# Part 2
# ------------------------------------------------------------------------------------------

def p2_metrics(P):
    return dict(bits=div(P["bits"], P["values"]), eG=sq(P["eG2"], P["G2"]), eps=sq(P["eps2"], P["A2"]), dM=sq(P["dM2"], P["M2"]),
                dN=sq(P["dN2"], P["N2"]), sh=sq(P["eO2"], P["O2"]), sh_dn=sq(P["eO2"], P["dn2"]), sh_dn1=sq(P["eO2"], P["dn1"]),
                one=sq(P["eO1"], P["O1_2"]), one_dn1=sq(P["eO1"], P["dn1"]), onex=sq(P["eO1x"], P["O2"]),
                ratio=div(sq(P["eO2"], P["O2"]), sq(P["eO1"], P["O1_2"])), ratiox=div(sq(P["eO2"], P["O2"]), sq(P["eO1x"], P["O2"])),
                gq=div(P["dN2"], P["q2"]), gE=div(P["dN2"], P["E2"]))


def rho(P, X, lag, b=None):
    bs = range(NB) if b is None else (b,)
    t2 = sum(P[f"{X}t2L{i}"] for i in bs)
    x = sum(P[f"{X}x{lag}{i}"] for i in bs)
    s = sum(P[f"{X}s{lag}{i}"] for i in bs)
    return div(x, math.sqrt(t2 * s)) if t2 > 0 and s > 0 else float("nan")


def split3(P, X, b=None):
    """Persistent / alternating / rest shares of |X_t|^2 from the lag-1 and lag-2 products
    (X_t = S + (-1)^t D + white: <X_t, X_{t-1}> = |S|^2 - |D|^2, <X_t, X_{t-2}> = |S|^2 + |D|^2)."""
    bs = range(NB) if b is None else (b,)
    t2 = sum(P[f"{X}t2L{i}"] for i in bs)
    x1 = sum(P[f"{X}x1{i}"] for i in bs)
    x2 = sum(P[f"{X}x2{i}"] for i in bs)
    return div(x2 + x1, 2 * t2), div(x2 - x1, 2 * t2), 1 - div(x2, t2)


def part2(raw, out):
    steps, fs = load(raw, "replay_steps")
    sig, fg = load(raw, "replay_signal")
    kinds, fk = load(raw, "replay_kinds")
    if not steps:
        return ["(no Part 2 output)"]
    md = []
    wins = sorted({k[0] for k in steps}, key=int)
    cfgs = [f"{c}:{m}" for m in MODES2 for c in CANDS2]
    maxic = max(int(k[2]) for k in steps)
    # ---- P2.1 pooled ----
    md.append("### P2.1 Replay pooled over coded steps (all = every coded step; ss = coded step >= 20, the filter's steady state)\n")
    md.append("e_O 'shadow' = |O_hat - O*| with O* = NS of the exact-momentum Nesterov input; 'one-step' = the in-loop diagnostic "
              "|O_hat - O1|, O1 from the CODED momentum and the exact gradient (training's one-step); 'one-step x' = exact momentum and "
              "this step's decoded gradient; d_noise1 = the in-loop d_noise (around O1); gain = |N_hat - N*|^2 / |c q|^2 (q = the "
              "step's quantization error averaged over the two datacenters; theory 0.030 white, 0.012 with EF) and / |c E|^2.\n")
    rows = []
    for w in wins:
        for ph, lo in (("all", 0), ("ss", SS_FROM)):
            if lo > maxic:
                continue
            for cfg in cfgs:
                P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= lo)
                if not P.n:
                    continue
                m = p2_metrics(P)
                rows.append([w, ph, cfg, m["bits"], m["eG"], m["eps"], m["dM"], m["dN"], m["sh"], m["sh_dn"], m["one"], m["one_dn1"], m["onex"],
                             m["ratio"], m["ratiox"], m["gq"], m["gE"]])
    md.append(table(["window", "steps", "config", "bits/val", "e_G", "|eps|/|A|", "|dM|/|M|", "|dN|/|N|", "shadow e_O/|O|", "shadow/d_noise",
                     "one-step", "one-step/d_noise1", "one-step x", "shadow/one-step", "shadow/one-step x", "gain (q)", "gain (E)"], rows))
    md.append("\nTraining targets (in-loop, cur): " + "; ".join(
        f"{k}: one-step {v[0]}" + (f" ({v[1]} x d_noise)" if v[1] else "") + f", shadow {v[2]} (ratio {v[3]}), {v[4]} bits"
        for k, v in TARGETS.items()) + ".\n")
    # ---- P2.2 trajectories ----
    traj = []
    for w in wins:
        for ic in range(maxic + 1):
            for cfg in cfgs:
                P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) == ic)
                if P.n:
                    m = p2_metrics(P)
                    traj.append([w, ic, cfg] + [m[x] for x in ("bits", "eG", "eps", "dM", "dN", "sh", "one", "onex", "gq")])
    with open(os.path.join(out, "replay_traj.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["w0", "ic", "config", "bits", "eG", "eps_over_A", "dM_over_M", "dN_over_N", "shadow_eO", "onestep_eO", "onestep_x_eO", "gain_q"])
        for r in traj:
            wr.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])
    md.append("\n### P2.2 Shadow e_O/|O| along the window (coded step index; full series in replay_traj.csv)\n")
    sel = sorted(set(list(range(0, maxic + 1, 5)) + [maxic]))
    for w in wins:
        rows = []
        for ic in sel:
            r = [ic]
            for cfg in cfgs:
                P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) == ic)
                r.append(sq(P["eO2"], P["O2"]) if P.n else float("nan"))
            rows.append(r)
        md.append(f"**window {w}**\n")
        md.append(table(["ic"] + cfgs, rows) + "\n")
    # ---- P2.3 lag correlations ----
    md.append("\n### P2.3 Lag correlations of E = G_hat - G and of N_hat - N* (coefficients in N*_t's basis; coded steps >= 2)\n")
    rows = []
    for w in wins:
        for cfg in cfgs:
            P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= 2)
            if not P.n:
                continue
            ps, pa, pr = split3(P, "E")
            rows.append([w, cfg, rho(P, "E", 1), rho(P, "E", 2), pa, rho(P, "dN", 1), rho(P, "dN", 2)])
    md.append(table(["window", "config", "E lag-1", "E lag-2", "E alternating share", "dN lag-1", "dN lag-2"], rows))
    md.append("\nE lag-1 correlation per rank bin of N*:\n")
    rows = []
    for w in wins:
        for cfg in cfgs:
            P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= 2)
            if P.n:
                rows.append([w, cfg] + [rho(P, "E", 1, b) for b in range(NB)])
    md.append(table(["window", "config"] + list(BINS), rows))
    md.append("\nShare of |N_hat - N*|^2 per rank bin of N*, and dN lag-1 per bin (configs at alpha 1.414 + EF and 0.354):\n")
    rows = []
    for w in wins:
        for cfg in cfgs:
            if not cfg.endswith(("a1.4ef", "a0.35")):
                continue
            P = Pool(steps, fs, lambda k: k[0] == w and k[3] == cfg and int(k[2]) >= 2)
            if not P.n:
                continue
            T = sum(P[f"dNt2L{b}"] for b in range(NB))
            rows.append([w, cfg, "share"] + [div(P[f"dNt2L{b}"], T) for b in range(NB)])
            rows.append([w, cfg, "lag-1"] + [rho(P, "dN", 1, b) for b in range(NB)])
    md.append(table(["window", "config", ""] + list(BINS), rows))
    # ---- P2.4 signal ----
    md.append("\n### P2.4 The signal before (G) and after (N*) the filter: persistent / alternating / rest share per rank bin of N*\n")
    md.append("From the lag products (X_t = S + (-1)^t D + rest): persistent (x2 + x1)/2|X|^2, alternating (x2 - x1)/2|X|^2, rest "
              "1 - x2/|X|^2; '|X|^2 share' = the bin's share of |X|^2.\n")
    for w in wins:
        P = Pool(sig, fg, lambda k: k[0] == w)
        if not P.n:
            continue
        rows = []
        for X, lab in (("G", "G"), ("N", "N*")):
            T = sum(P[f"{X}t2L{b}"] for b in range(NB))
            for name, fn in (("|X|^2 share", lambda b: div(P[f"{X}t2L{b}"], T)), ("persistent", lambda b: split3(P, X, b)[0]),
                             ("alternating", lambda b: split3(P, X, b)[1]), ("rest", lambda b: split3(P, X, b)[2]),
                             ("lag-1", lambda b: rho(P, X, 1, b)), ("lag-2", lambda b: rho(P, X, 2, b))):
                whole = {"|X|^2 share": 1.0, "persistent": split3(P, X)[0], "alternating": split3(P, X)[1], "rest": split3(P, X)[2],
                         "lag-1": rho(P, X, 1), "lag-2": rho(P, X, 2)}[name]
                rows.append([lab, name, whole] + [fn(b) for b in range(NB)])
        md.append(f"**window {w}** ({P.n} steps)\n")
        md.append(table(["X", "", "all"] + list(BINS), rows) + "\n")
    # ---- P2.5 per kind + bias ----
    md.append("\n### P2.5 Per kind (steady state, coded steps >= 20; bias over the whole window)\n")
    md.append("bias = |sum_t (O_hat_t - O*_t)| / (T |O|) over e_O / sqrt(T) = sqrt(s^2|sum_t dO_t|^2 / sum_t e_O^2): 1 for errors independent "
              "across steps, up to sqrt(T) for a persistent error, < 1 for alternating ones.\n")
    kk = sorted({k[3] for k in kinds})
    for w in wins:
        for mode in MODES2:
            rows = []
            for kd in kk + ["all"]:
                r = [kd]
                for met in ("bits", "sh", "one", "bias"):
                    for c in CANDS2:
                        cfg = f"{c}:{mode}"
                        ph = "all" if met == "bias" else ("ss" if any(k[0] == w and k[2] == "ss" for k in kinds) else "all")
                        P = Pool(kinds, fk, lambda k: k[0] == w and k[1] == cfg and k[2] == ph and (kd == "all" or k[3] == kd))
                        if not P.n:
                            r.append(float("nan"))
                            continue
                        r.append({"bits": div(P["bits"], P["values"]), "sh": sq(P["eO2"], P["O2"]), "one": sq(P["eO1"], P["O1_2"]),
                                  "bias": sq(P["S2"], P["eO2"])}[met])
                rows.append(r)
            md.append(f"**window {w}, {mode}** (z = zero, c = cur, t = t2)\n")
            md.append(table(["kind"] + [f"{m} {c[0]}" for m in ("bits", "shadow", "one-step", "bias") for c in CANDS2], rows) + "\n")
    md.append("Bias check pooled over all parts (|sum dO| / (T|O|), e_O/sqrt(T), ratio):\n")
    rows = []
    for w in wins:
        for cfg in cfgs:
            P = Pool(kinds, fk, lambda k: k[0] == w and k[1] == cfg and k[2] == "all")
            if not P.n:
                continue
            T = div(P["Sn"], P["parts"])
            rows.append([w, cfg, T, sq(P["S2"], T * P["O2"]), sq(P["eO2"], P["O2"]) / math.sqrt(T), sq(P["S2"], P["eO2"])])
    md.append(table(["window", "config", "T", "|sum dO|/(T|O|)", "e_O/sqrt(T)", "ratio"], rows))
    return md


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--ref", default=None, help="basis_bench output (curves_e*_p*.csv) for the Part 1 regression")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# codec_detail summary", ""]
    if a.ref:
        txt, worst, missing = regression(a.raw, a.ref)
        md += ["## P1.0 Regression against basis_bench (zero/cur/t2/oracle, alpha 0.354 and 1.414)", "", txt, ""]
        print(f"regression: max rel. difference {worst:.1e}, {missing} rows without reference")
    md += ["## Part 1: one step inside the codec", ""] + part1(a.raw, a.out) + ["", "## Part 2: replay through the momentum filter", ""]
    md += part2(a.raw, a.out)
    path = os.path.join(a.out, "tables.md")
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
