"""Summary of capscale.py (stdlib only):

    python3 scripts/summarize_capscale.py data/capscale_raw data/capscale_summary --ref data/detail_raw

Regression: the k = 1, alpha 1.414, EF rows against codec_detail's cur:a1.4ef rows (--ref; same rank per file index),
field by field. Tables: per window and configuration, pooled over all coded steps and over the steady state (coded
step >= 20): bits/value, e_G, |eps|/|A|, one-step and shadow e_O over |O| and over d_noise, shadow / one-step, the filter
gain, the bias ratio and the share of (part, bin, datacenter) steps set by the cap; the capped share per rank bin; the
change against k = 1 at alpha 1.414; per kind (steady state). Writes <out>/tables.md.
"""

import argparse
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_detail as SD  # noqa: E402
from summarize_detail import BINS, NB, Pool, div, fmt, sq, table  # noqa: E402

SD.KEYS.update({"capscale_steps": 4, "capscale_kinds": 4})
SS_FROM = 20
REG = "a1.41:k1:ef"
REF_CFG = "cur:a1.4ef"
REG_FIELDS = ("parts", "values", "bits", "eG2", "G2", "eps2", "A2", "dM2", "M2", "dN2", "N2", "eO2", "O2", "dn2", "eO1", "O1_2", "dn1",
              "q2", "E2")


def order(cfgs):
    def key(c):
        a, k, mode = c.split(":")
        return (mode != "ef", float(a[1:]), float(k[1:]))
    return sorted(cfgs, key=key)


def regression(raw, ref):
    n_cmp, n_same, worst, rows_cmp, missing = 0, 0, 0.0, 0, 0
    for path in sorted(glob.glob(os.path.join(raw, "capscale_steps_w*_p*.csv"))):
        w, p = re.search(r"_w(\d+)_p(\d+)", path).groups()
        rp = os.path.join(ref, f"replay_steps_w{w}_p{p}.csv")
        if not os.path.exists(rp):
            missing += 1
            continue
        with open(rp, newline="") as fh:
            theirs = {(r["w0"], r["t"], r["ic"]): r for r in csv.DictReader(fh) if r["config"] == REF_CFG}
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                if r["config"] != REG:
                    continue
                o = theirs.get((r["w0"], r["t"], r["ic"]))
                if o is None:
                    missing += 1
                    continue
                rows_cmp += 1
                for f in REG_FIELDS:
                    n_cmp += 1
                    n_same += r[f] == o[f]
                    a, b = float(r[f]), float(o[f])
                    worst = max(worst, abs(a - b) / max(abs(b), 1e-300))
    return (f"- {rows_cmp} rows ({n_cmp} values) of {REG} against codec_detail {REF_CFG}: {n_same} identical as written, "
            f"max rel. difference {worst:.1e}; {missing} files/rows without a reference"), worst, rows_cmp


def metrics(P, K):
    """P: step pool; K: kind pool of the 'all' phase (bias)."""
    capn = sum(P[f"capc{b}"] for b in range(NB))
    nb = sum(P[f"nbin{b}"] for b in range(NB))
    capv = sum(P[f"capv{b}"] for b in range(NB))
    vals = sum(P[f"vals{b}"] for b in range(NB))
    return dict(bits=div(P["bits"], P["values"]), eG=sq(P["eG2"], P["G2"]), eps=sq(P["eps2"], P["A2"]), one=sq(P["eO1"], P["O1_2"]),
                one_dn=sq(P["eO1"], P["dn1"]), sh=sq(P["eO2"], P["O2"]), sh_dn=sq(P["eO2"], P["dn2"]),
                ratio=div(sq(P["eO2"], P["O2"]), sq(P["eO1"], P["O1_2"])), gain=div(P["dN2"], P["q2"]), dN=sq(P["dN2"], P["N2"]),
                bias=sq(K["S2"], K["eO2"]) if K is not None and K.n else float("nan"), capc=div(capn, nb), capv=div(capv, vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--ref", default=None, help="codec_detail output (replay_steps_w*_p*.csv) for the regression")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    steps, fs = SD.load(a.raw, "capscale_steps")
    kinds, fk = SD.load(a.raw, "capscale_kinds")
    if not steps:
        sys.exit(f"no capscale_steps CSVs in {a.raw}")
    md = ["# capscale summary", ""]
    if a.ref:
        txt, worst, nrows = regression(a.raw, a.ref)
        md += ["## C.0 Regression (k = 1, alpha 1.414, EF against codec_detail cur:a1.4ef)", "", txt, ""]
        print(txt)
    wins = sorted({k[0] for k in steps}, key=int)
    cfgs = order({k[3] for k in steps})
    maxic = max(int(k[2]) for k in steps)
    phases = [("all", 0)] + ([("ss", SS_FROM)] if maxic >= SS_FROM else [])
    res = {}
    for w in wins:
        for ph, lo in phases:
            for c in cfgs:
                P = Pool(steps, fs, lambda k: k[0] == w and k[3] == c and int(k[2]) >= lo)
                K = Pool(kinds, fk, lambda k: k[0] == w and k[1] == c and k[2] == "all")
                if P.n:
                    res[(w, ph, c)] = (metrics(P, K), P)
    md.append("## C.1 Per configuration (all = every coded step; ss = coded step >= 20)\n")
    md.append("one-step = |O_hat - O1| / |O1|, O1 from the coded momentum and the exact gradient (training's diagnostic), over its "
              "d_noise; shadow = |O_hat - O*| / |O*| against the exact-momentum update, over d_noise around M*; gain = "
              "|N_hat - N*|^2 / |c q|^2 (theory EF 0.0123, leak 0.0118); bias = |sum_t dO_t| / sqrt(sum_t |dO_t|^2) over the whole "
              "window (1 = independent across steps); capped = share of (part, bin, datacenter) steps set by the cap (count; "
              "value-weighted in brackets).\n")
    rows = []
    for w in wins:
        for ph, _ in phases:
            for c in cfgs:
                if (w, ph, c) not in res:
                    continue
                m = res[(w, ph, c)][0]
                rows.append([w, ph, c, m["bits"], m["eG"], m["eps"], m["one"], m["one_dn"], m["sh"], m["sh_dn"], m["ratio"], m["gain"],
                             m["bias"], f"{fmt(m['capc'])} ({fmt(m['capv'])})"])
    md.append(table(["window", "steps", "config", "bits/val", "e_G", "|eps|/|A|", "one-step", "one-step/d_noise", "shadow", "shadow/d_noise",
                     "shadow/one-step", "gain", "bias", "capped"], rows))
    md.append("\n## C.2 Change against k = 1 at alpha 1.414 + EF (steady state if available)\n")
    ph = phases[-1][0]
    rows = []
    for w in wins:
        if (w, ph, REG) not in res:
            continue
        r0 = res[(w, ph, REG)][0]
        for c in cfgs:
            if (w, ph, c) not in res:
                continue
            m = res[(w, ph, c)][0]
            rows.append([w, c, m["bits"] - r0["bits"], div(m["bits"] - r0["bits"], r0["bits"]), div(m["one"], r0["one"]) - 1,
                         div(m["sh"], r0["sh"]) - 1, div(m["eG"], r0["eG"]) - 1])
    md.append(table(["window", "config", "d bits/val", "d bits (rel.)", "d one-step (rel.)", "d shadow (rel.)", "d e_G (rel.)"], rows))
    md.append(f"\n## C.3 Share of (part, bin, datacenter) steps set by the cap, per rank bin ({ph})\n")
    rows = []
    for w in wins:
        for c in cfgs:
            if (w, ph, c) in res:
                P = res[(w, ph, c)][1]
                rows.append([w, c] + [div(P[f"capc{b}"], P[f"nbin{b}"]) for b in range(NB)])
    md.append(table(["window", "config"] + list(BINS), rows))
    md.append(f"\n## C.4 Per kind ({ph}): bits/value and shadow e_O/|O| at alpha 1.414 + EF, k = 1 / 1.58 / 2.5\n")
    sel = [c for c in ("a1.41:k1:ef", "a1.41:k1.58:ef", "a1.41:k2.5:ef") if c in cfgs]
    kk = sorted({k[3] for k in kinds})
    for w in wins:
        rows = []
        for kd in kk:
            r = [kd]
            for met in ("bits", "sh"):
                for c in sel:
                    K = Pool(kinds, fk, lambda k: k[0] == w and k[1] == c and k[2] == ph and k[3] == kd)
                    r.append(float("nan") if not K.n else (div(K["bits"], K["values"]) if met == "bits" else sq(K["eO2"], K["O2"])))
            rows.append(r)
        md.append(f"**window {w}**\n")
        md.append(table(["kind"] + [f"{m} {c.split(':')[1]}" for m in ("bits", "shadow") for c in sel], rows) + "\n")
    path = os.path.join(a.out, "tables.md")
    with open(path, "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
