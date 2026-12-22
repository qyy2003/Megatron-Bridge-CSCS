"""Summary of twoclock.py (stdlib only, python3.11):

    cd analysis/2026-12-22-codec-two-clock
    python3.11 scripts/summarize_twoclock.py data/raw data/summary --ref ../2026-12-15-codec-basis-predictor/data/capscale_raw
    python3.11 scripts/summarize_twoclock.py data/smoke data/smoke_summary --ref ../2026-12-15-codec-basis-predictor/data/capscale_smoke

Input: twoclock_{steps,kinds}_<set>_w<w>_p<p>.csv. Every set carries R0; R0 is taken from one set (first of a, t1, t5,
x1, x5, all present) and every other configuration from the first set that contains it, so nothing is counted twice.
Cells: window 1000 / 450; all coded steps and the steady state (coded step >= 20).
S.0 regression: R0 rows of every set = capscale's a1.41:k1:ef rows (--ref) for all capscale STEP_SCAL fields, per (w, p)
     file, as written (string) and as floats; R0 identical across the sets (all fields).
S.1 per configuration: bits/value, e_G, |r|/|A|, |acc|/|A|, one-step and shadow e_O (over |O| and over d_noise),
     f = S2 / sum eO2 over the window (phase all), X = shadow^2 f, filter gain dN2/q2, bias ratio sqrt(f), send share.
S.2 change against R0 + the two-term loss model of the capscale README (labelled as a model).
S.3 A1: alpha at R0's bits and at 1.42 bits (bits linear in ln alpha), A1's shadow and one-step e_O there.
S.4 A2: bits at R0's shadow e_O (bits linear in ln shadow), and against B's cap-scale curve (--ref) at each A2 point.
S.5 per rank bin (ss): bits/value of the bin, share of bits, |dN_b|/|N_b| and share, |dG_b|/|G_b| (true-N basis).
S.6 per kind (ss): bits/value and shadow e_O of R0, the A1 closest to R0's bits, A2:m1 and each T at h = 1%.
Writes <out>/tables.md.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-15-codec-basis-predictor", "scripts"))
import summarize_capscale as SC  # noqa: E402  (also registers the capscale CSV key widths in summarize_detail)
import summarize_detail as SD  # noqa: E402
from summarize_detail import BINS, NB, Pool, div, fmt, sq, table  # noqa: E402

SS_FROM = 20
REF_CFG = SC.REG  # "a1.41:k1:ef" = capscale.label(A14, 1.0, "ef"), the string written in capscale_steps_*.csv
REG_FIELDS = SC.REG_FIELDS  # = capscale.STEP_SCAL
B_CURVE = ("a1.41:k1:ef", "a1.41:k1.26:ef", "a1.41:k1.58:ef")  # B's own cap-scale curve in the --ref data
SET_ORDER = ("a", "t1", "t5", "x1", "x5", "all")
LOSS_A, LOSS_B, LOSS_X0, LOSS_Y0 = 0.0025, 0.0039, 0.82, 0.50  # g = a X + b Y; B:1.4+EF has X = 0.82, Y = 0.50
BITS_TARGET = 1.42
FILE_RE = re.compile(r"^twoclock_(steps|kinds)_([A-Za-z0-9]+)_w(\d+)_p(\d+)\.csv$")
NAN = float("nan")


def set_rank(s):
    return SET_ORDER.index(s) if s in SET_ORDER else len(SET_ORDER)


def files(raw, what):
    """[(set, w, p, path)] of twoclock_<what>_*.csv."""
    out = []
    for path in sorted(glob.glob(os.path.join(raw, f"twoclock_{what}_*_w*_p*.csv"))):
        m = FILE_RE.match(os.path.basename(path))
        if m:
            out.append((m.group(2), m.group(3), m.group(4), path))
    return out


def read_rows(path, cfg):
    """{(w0, t, ic): {field: string}} of the rows of configuration cfg."""
    with open(path, newline="") as fh:
        return {(r["w0"], r["t"], r["ic"]): r for r in csv.DictReader(fh) if r["config"] == cfg}


def load_merged(raw, what):
    """({key: values summed over the p files}, fields, {config: set it was taken from})."""
    per_set, fields = {}, None
    for cset, w, p, path in files(raw, what):
        f, rows = SD.read(path, 4)
        fields = fields or f
        assert f == fields, f"field mismatch in {path}"
        acc = per_set.setdefault(cset, {})
        for k, v in rows:
            a = acc.get(k)
            acc[k] = list(v) if a is None else [x + y for x, y in zip(a, v)]
    col = 3 if what == "steps" else 1
    owner = {}
    for cset in sorted(per_set, key=set_rank):
        for k in per_set[cset]:
            owner.setdefault(k[col], cset)
    merged = {k: v for cset, acc in per_set.items() for k, v in acc.items() if owner[k[col]] == cset}
    return merged, fields, owner


def order(cfgs):
    def key(c):
        if c == "R0":
            return (0, 0.0, 0, "")
        if c.startswith("E:a"):
            return (1, float(c[3:]), 0, "")
        if c.startswith("A2:m"):
            return (2, float(c[4:]), 0, "")
        fam, k, h, md = c.split(":")
        return (3 if fam == "T" else 4, float(h[1:]), int(k[1:]), md)
    return sorted(cfgs, key=key)


def regression(raw, ref):
    """R0 of every set against capscale's a1.41:k1:ef (per (w, p) file, STEP_SCAL fields), and R0 across the sets."""
    n_rows = n_cmp = n_same = missing = 0
    worst = 0.0
    for cset, w, p, path in files(raw, "steps"):
        rp = os.path.join(ref, f"capscale_steps_w{w}_p{p}.csv")
        if not os.path.exists(rp):
            missing += 1
            continue
        theirs = read_rows(rp, REF_CFG)
        for key, r in read_rows(path, "R0").items():
            o = theirs.get(key)
            if o is None:
                missing += 1
                continue
            n_rows += 1
            for f in REG_FIELDS:
                n_cmp += 1
                n_same += r[f] == o[f]
                a, b = float(r[f]), float(o[f])
                worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    lines = [f"- R0 against capscale `{REF_CFG}` (`{ref}`): {n_rows} rows, {n_cmp} values, {n_same} identical as written, max rel. "
             f"difference {worst:.1e}; {missing} files/rows without a reference"]
    by = {}
    for cset, w, p, path in files(raw, "steps"):
        by.setdefault((w, p), {})[cset] = read_rows(path, "R0")
    n_x = n_xsame = 0
    sets = set()
    for (w, p), d in sorted(by.items()):
        d = {cs: r for cs, r in d.items() if r}  # sets run without R0 (CONFIG_LABELS subsets) are not compared
        if not d:
            continue
        ss = sorted(d, key=set_rank)
        sets.update(ss)
        base = d[ss[0]]
        for cs in ss[1:]:
            n_x += abs(len(d[cs]) - len(base))  # a missing row counts as a difference
            for key, r in d[cs].items():
                o = base.get(key, {})
                for f, v in r.items():
                    n_x += 1
                    n_xsame += o.get(f) == v
    if len(sets) > 1:
        lines.append(f"- R0 across the sets {', '.join(sorted(sets, key=set_rank))}: {n_x} values compared, {n_xsame} identical")
    else:
        lines.append(f"- R0 across the sets: only one set contains R0 ({', '.join(sets)})")
    return lines, dict(worst=worst, rows=n_rows, cmp=n_cmp, same=n_same, missing=missing, x=n_x, xsame=n_xsame)


def metrics(P, K):
    """P: step pool; K: kind pool of the 'all' phase (S2 for f)."""
    f = div(K["S2"], K["eO2"]) if K is not None and K.n else NAN
    sh2 = div(P["eO2"], P["O2"])
    return dict(bits=div(P["bits"], P["values"]), eG=sq(P["eG2"], P["G2"]), eps=sq(P["eps2"], P["A2"]), acc=sq(P["acc2"], P["A2"]),
                one=sq(P["eO1"], P["O1_2"]), one_dn=sq(P["eO1"], P["dn1"]), sh=sq(P["eO2"], P["O2"]), sh_dn=sq(P["eO2"], P["dn2"]), f=f,
                X=sh2 * f, gain=div(P["dN2"], P["q2"]), bias=math.sqrt(f) if f == f and f >= 0 else NAN, send=div(P["send"], P["parts"]),
                rem=div(P["bits_rem"], P["values"]))


def ln(x):
    return math.log(x) if x == x and x > 0 else NAN


def interp_at(xs, ys, x0):
    """Piecewise-linear y(x) through the points (sorted by x), linear extrapolation from the end segments.
    Returns (y, extrapolated)."""
    pts = sorted((x, y) for x, y in zip(xs, ys) if x == x and y == y)
    if len(pts) < 2 or x0 != x0:
        return NAN, True
    j = 1
    while j < len(pts) - 1 and pts[j][0] < x0:
        j += 1
    (x1, y1), (x2, y2) = pts[j - 1], pts[j]
    y = y1 + (y2 - y1) * (x0 - x1) / (x2 - x1) if x2 != x1 else NAN
    return y, not (pts[0][0] <= x0 <= pts[-1][0])


def a1_at_bits(alphas, bits, shs, ones, target):
    """alpha where A1's bits = target (bits linear in ln alpha), and A1's shadow / one-step e_O there (linear in ln alpha)."""
    la, ext = interp_at(bits, [math.log(a) for a in alphas], target)
    if la != la:
        return NAN, NAN, NAN, True
    lal = [math.log(a) for a in alphas]
    return math.exp(la), interp_at(lal, shs, la)[0], interp_at(lal, ones, la)[0], ext


def loss_model(r0, m):
    """g = a X + b Y with X = 0.82 (shadow ratio)^2 (f ratio), Y = 0.50 (one-step ratio)^2, ratios against R0."""
    xr = div(m["sh"], r0["sh"]) ** 2 * div(m["f"], r0["f"])
    yr = div(m["one"], r0["one"]) ** 2
    return LOSS_A * LOSS_X0 * xr + LOSS_B * LOSS_Y0 * yr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--ref", default=None, help="capscale output (capscale_steps_w*_p*.csv) for S.0 and B's cap-scale curve in S.4")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps, fs, owner = load_merged(a.raw, "steps")
    kinds, fk, _ = load_merged(a.raw, "kinds")
    if not steps:
        sys.exit(f"no twoclock_steps CSVs in {a.raw}")
    per = {}
    for c, s_ in owner.items():
        per[s_] = per.get(s_, 0) + 1
    md = ["# twoclock summary", "", f"{len(owner)} configurations; R0 taken from set `{owner.get('R0', '-')}`; configurations per set: "
          + ", ".join(f"{s_} {n}" for s_, n in sorted(per.items(), key=lambda x: set_rank(x[0]))), ""]
    if a.ref:
        lines, _ = regression(a.raw, a.ref)
        md += ["## S.0 Regression", ""] + lines + [""]
        print("\n".join(lines))
    wins = sorted({k[0] for k in steps}, key=lambda x: -int(x))  # 1000 first
    cfgs = order({k[3] for k in steps})
    maxic = max(int(k[2]) for k in steps)
    phases = [("all", 0)] + ([("ss", SS_FROM)] if maxic >= SS_FROM else [])
    ph = phases[-1][0]
    res = {}
    for w in wins:
        for phn, lo in phases:
            for c in cfgs:
                P = Pool(steps, fs, lambda k: k[0] == w and k[3] == c and int(k[2]) >= lo)
                K = Pool(kinds, fk, lambda k: k[0] == w and k[1] == c and k[2] == "all")
                if P.n:
                    res[(w, phn, c)] = (metrics(P, K), P)
    md.append("## S.1 Per configuration\n")
    md.append("one-step = |O_hat - O1| / |O1| (coded momentum, exact gradient), over its d_noise; shadow = |O_hat - O*| / |O*| against the "
              "exact-momentum update, over d_noise around M*; f = |sum_t dO_t|^2 / sum_t |dO_t|^2 over the window (phase all; 1 = "
              "independent errors); X = shadow^2 f; gain = |N_hat - N*|^2 / |c q|^2; bias = sqrt(f); send = share of coded steps that "
              "send the bulk; e_G of the APPLIED gradient.\n")
    for w in wins:
        for phn, _ in phases:
            rows = []
            for c in cfgs:
                if (w, phn, c) in res:
                    m = res[(w, phn, c)][0]
                    rows.append([c, m["bits"], m["eG"], m["eps"], m["acc"], m["one"], m["one_dn"], m["sh"], m["sh_dn"], m["f"], m["X"], m["gain"],
                                 m["bias"], m["send"]])
            md.append(f"**window {w}, {phn}**\n")
            md.append(table(["config", "bits/val", "e_G", "|r|/|A|", "|acc|/|A|", "one-step", "one-step/d_noise", "shadow", "shadow/d_noise",
                             "f", "X", "gain", "bias", "send"], rows) + "\n")
    md.append(f"## S.2 Change against R0 ({ph}) and loss model\n")
    md.append(f"Model, not a measurement: g = a X + b Y, a = {LOSS_A}, b = {LOSS_B}, with X = {LOSS_X0} (shadow ratio)^2 (f ratio) and "
              f"Y = {LOSS_Y0} (one-step ratio)^2, ratios against R0 of the same window (R0: g = {LOSS_A * LOSS_X0 + LOSS_B * LOSS_Y0:.4f}). "
              "f is the phase-all value.\n")
    rows = []
    for w in wins:
        if (w, ph, "R0") not in res:
            continue
        r0 = res[(w, ph, "R0")][0]  # f is the phase-all value in every phase (kind pool of phase all)
        g0 = loss_model(r0, r0)
        for c in cfgs:
            if (w, ph, c) not in res:
                continue
            m = res[(w, ph, c)][0]
            g = loss_model(r0, m)
            rows.append([w, c, m["bits"], m["bits"] - r0["bits"], div(m["bits"] - r0["bits"], r0["bits"]), div(m["one"], r0["one"]),
                         div(m["sh"], r0["sh"]), div(m["f"], r0["f"]), g, g - g0])
    md.append(table(["window", "config", "bits/val", "d bits", "d bits (rel.)", "one-step ratio", "shadow ratio", "f ratio", "g (model)",
                     "d g (model)"], rows))
    # S.3 A1
    a1 = [c for c in cfgs if c.startswith("E:a")]
    md.append(f"\n## S.3 A1 (uniform + EF): alpha at R0's bits and at {BITS_TARGET} bits ({ph}; bits linear in ln alpha)\n")
    rows = []
    cells = []
    for w in wins:
        if all((w, ph, c) in res for c in a1 + ["R0"]):
            cells.append((w, {c: res[(w, ph, c)][0] for c in a1 + ["R0"]}))
    if len(cells) > 1:
        cells.append(("mean", {c: {key: sum(cl[1][c][key] for cl in cells) / len(cells) for key in ("bits", "sh", "one")} for c in a1 + ["R0"]}))
    for w, mm in cells:
        alphas = [float(c[3:]) for c in a1]
        bits = [mm[c]["bits"] for c in a1]
        shs = [mm[c]["sh"] for c in a1]
        ones = [mm[c]["one"] for c in a1]
        r0 = mm["R0"]
        for tname, tgt in (("R0 bits", r0["bits"]), (f"{BITS_TARGET} bits", BITS_TARGET)):
            al, sh, one, ext = a1_at_bits(alphas, bits, shs, ones, tgt)
            rows.append([w, tname, tgt, al, sh, div(sh, r0["sh"]), one, div(one, r0["one"]), "yes" if ext else "no"])
    md.append(table(["window", "target", "bits/val", "alpha", "A1 shadow", "/ R0 shadow", "A1 one-step", "/ R0 one-step", "extrapolated"], rows)
              if rows else "(A1 not in the data)")
    # S.4 A2
    a2 = [c for c in cfgs if c.startswith("A2:m")]
    md.append(f"\n## S.4 A2 (peel + entrywise + EF): bits at equal shadow e_O ({ph}; bits linear in ln shadow)\n")
    rows = []
    bref = {}
    if a.ref:
        rsteps, rfs = SD.load(a.ref, "capscale_steps")
        lo = dict(phases)[ph]
        for w in wins:
            for c in B_CURVE:
                P = Pool(rsteps, rfs, lambda k: k[0] == w and k[3] == c and int(k[2]) >= lo)
                if P.n:
                    bref[(w, c)] = (div(P["bits"], P["values"]), sq(P["eO2"], P["O2"]))
    for w in wins:
        if not all((w, ph, c) in res for c in a2 + ["R0"]):
            continue
        r0 = res[(w, ph, "R0")][0]
        lsh = [ln(res[(w, ph, c)][0]["sh"]) for c in a2]
        bits = [res[(w, ph, c)][0]["bits"] for c in a2]
        b_at, ext = interp_at(lsh, bits, ln(r0["sh"]))
        rows.append([w, "A2 at R0's shadow", r0["sh"], b_at, b_at - r0["bits"], "yes" if ext else "no"])
        curve = [bref[(w, c)] for c in B_CURVE if (w, c) in bref]
        for c in a2:
            m = res[(w, ph, c)][0]
            if len(curve) >= 2:
                bb, ext = interp_at([ln(x[1]) for x in curve], [x[0] for x in curve], ln(m["sh"]))
                rows.append([w, f"{c} vs B cap-scale curve", m["sh"], m["bits"], m["bits"] - bb, "yes" if ext else "no"])
            else:
                rows.append([w, f"{c} (no B curve)", m["sh"], m["bits"], NAN, "-"])
    md.append("d bits = A2 - R0 at R0's shadow e_O (first row per window), then each A2 point - B's curve (capscale a1.41 k 1 / 1.26 / 1.58 "
              "+ EF) at that point's shadow e_O.\n")
    md.append(table(["window", "comparison", "shadow", "bits/val", "d bits", "extrapolated"], rows) if rows else "(A2 not in the data)")
    # S.5 per rank bin
    md.append(f"\n## S.5 Per rank bin ({ph}; errors in the basis of the true N of the step)\n")
    md.append("bits/value of a bin = its bits (entropy + table + side) over the values coded in it; share = of all bits (rem = the "
              "entrywise part: A1, A2's remainder); |dN_b|/|N_b| = sqrt(sum fwd(N_hat - N*)^2 / sum fwd(N*)^2) in bin b of N*'s "
              "basis, share = of the summed |dN|^2; |dG_b|/|G_b| likewise for the applied gradient.\n")
    for w in wins:
        tabs = {"bits/value": [], "share of bits": [], "|dN_b|/|N_b|": [], "share of |dN|^2": [], "|dG_b|/|G_b|": []}
        for c in cfgs:
            if (w, ph, c) not in res:
                continue
            P = res[(w, ph, c)][1]
            en = sum(P[f"eNb{b}"] for b in range(NB))
            tabs["bits/value"].append([c] + [div(P[f"bitsb{b}"], P[f"vals{b}"]) for b in range(NB)])
            tabs["share of bits"].append([c] + [div(P[f"bitsb{b}"], P["bits"]) for b in range(NB)] + [div(P["bits_rem"], P["bits"])])
            tabs["|dN_b|/|N_b|"].append([c] + [sq(P[f"eNb{b}"], P[f"N2b{b}"]) for b in range(NB)])
            tabs["share of |dN|^2"].append([c] + [div(P[f"eNb{b}"], en) for b in range(NB)])
            tabs["|dG_b|/|G_b|"].append([c] + [sq(P[f"eGb{b}"], P[f"G2b{b}"]) for b in range(NB)])
        for tn, rows in tabs.items():
            md.append(f"**window {w}: {tn}**\n")
            md.append(table(["config"] + list(BINS) + (["rem"] if tn == "share of bits" else []), rows) + "\n")
    # S.6 per kind
    md.append(f"## S.6 Per kind ({ph}): bits/value and shadow e_O\n")
    kk = sorted({k[3] for k in kinds})
    for w in wins:
        if (w, ph, "R0") not in res:
            continue
        r0b = res[(w, ph, "R0")][0]["bits"]
        sel = ["R0"]
        a1w = [c for c in a1 if (w, ph, c) in res]
        if a1w:
            sel.append(min(a1w, key=lambda c: abs(res[(w, ph, c)][0]["bits"] - r0b)))
        sel += [c for c in ["A2:m1"] + [c for c in cfgs if c.startswith("T:") and ":h1:" in c] if (w, ph, c) in res]
        rows = []
        for kd in kk:
            r = [kd]
            for met in ("bits", "sh"):
                for c in sel:
                    K = Pool(kinds, fk, lambda k: k[0] == w and k[1] == c and k[2] == ph and k[3] == kd)
                    r.append(NAN if not K.n else (div(K["bits"], K["values"]) if met == "bits" else sq(K["eO2"], K["O2"])))
            rows.append(r)
        md.append(f"**window {w}** (best A1 = closest bits to R0)\n")
        md.append(table(["kind"] + [f"{m} {c}" for m in ("bits", "shadow") for c in sel], rows) + "\n")
    path = os.path.join(a.out, "tables.md")
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
