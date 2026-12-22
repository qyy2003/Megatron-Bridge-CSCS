#!/usr/bin/env python3
"""Summary of snapshot_bench.py (login node, standard library):

    python3 scripts/summarize_snapshot.py <raw dir> <out dir>

Pools the per-part CSVs (bins_*, one_*, two_*) over parts and eval steps and compares the measured bits with the
Gaussian entropy model of qmodel.py, evaluated per (part, bin, step) from that row's own second moments. Writes
<out>/tables.md and <out>/pooled.csv. Exit 1 if the raw data are incomplete or a consistency check fails.

Bits per value. "plain" = one frequency table per (part, bin), the bench's coder. "bucketed" = per (part, bin) the
cheaper of the plain coder and one table per dither bucket (8 buckets), plus one flag bit. Measured bits include the
table cost and the side information (16 bits per step size and per prediction coefficient); "entropy" columns and the
model do not.
"""
import csv
import glob
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qmodel as qm  # noqa: E402

NB, SIDE, NBUCKETS = 8, 16, 8
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")


def read(raw, prefix):
    rows = []
    for path in sorted(glob.glob(os.path.join(raw, f"{prefix}_e*_p*.csv"))):
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    return rows


def fnum(x):
    return f"{x:.3f}"


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    bins, one, two = read(raw, "bins"), read(raw, "one"), read(raw, "two")
    problems = []
    if not (bins and one and two):
        print(f"no data in {raw}: bins {len(bins)}, one {len(one)}, two {len(two)} rows")
        return 1

    mom = {}
    for r in bins:
        n = int(r["values"])
        saa, sbb, sab = float(r["Saa"]), float(r["Sbb"]), float(r["Sab"])
        nu2 = (saa + sbb - 2 * sab) / 4 / n if n else 0.0
        key = (int(r["eval0"]), int(r["t"]), r["pid"], int(r["bin"]))
        if key in mom:
            problems.append(f"duplicate bin row {key}")
        mom[key] = dict(n=n, nu2=nu2, vg=(saa + sbb + 2 * sab) / 4 / n / nu2 if nu2 > 0 else 0.0,
                        va=saa / n / nu2 if nu2 > 0 else 0.0, cov=(saa + sab) / 2 / n / nu2 if nu2 > 0 else 0.0,
                        sgg=(saa + sbb + 2 * sab) / 4, sdd=(saa + sbb - 2 * sab) / 4)
    windows = sorted({k[0] for k in mom})
    cfs = sorted({float(r["cf"]) for r in one})
    ratios = sorted({float(r["ratio"]) for r in two})
    msgs = defaultdict(set)   # window -> {(t, pid)}: one message each
    for k in mom:
        msgs[k[0]].add((k[1], k[2]))
    parts = {w: len({p for _, p in msgs[w]}) for w in windows}
    for w in windows:
        steps = sorted({t for t, _ in msgs[w]})
        if steps != list(range(w, w + 4)):
            problems.append(f"window {w}: eval steps {steps}, expected {w}..{w + 3}")
        if len(msgs[w]) != 4 * parts[w]:
            problems.append(f"window {w}: {len(msgs[w])} (step, part) pairs for {parts[w]} parts")
    exp_one = len(mom) * len(cfs)
    exp_two = len(mom) * len(cfs) * len(ratios)
    if len(one) != exp_one or len(two) != exp_two:
        problems.append(f"row counts: one {len(one)} (expected {exp_one}), two {len(two)} (expected {exp_two})")

    # accumulators: key (window or 'all' or 'late', cf[, ratio][, bin])
    def groups(w):
        return [w, "all"] + (["late"] if w >= 400 else [])

    A1 = defaultdict(lambda: defaultdict(float))
    A2 = defaultdict(lambda: defaultdict(float))
    B1 = defaultdict(lambda: defaultdict(float))
    B2 = defaultdict(lambda: defaultdict(float))
    skipped = 0
    for r in one:
        w, t, bi, cf = int(r["eval0"]), int(r["t"]), int(r["bin"]), float(r["cf"])
        m = mom.get((w, t, r["pid"], bi))
        if m is None:
            problems.append(f"one row without bin row: {(w, t, r['pid'], bi)}")
            continue
        if m["n"] == 0:
            continue
        eu, tu, ec, tc = (float(r[k]) for k in ("ent_u", "tab_u", "ent_c", "tab_c"))
        rec = dict(n=m["n"], ent_u=eu, bits_u=eu + tu, ent_c=ec, bits_c=min(eu + tu, ec + tc) + 1)
        if m["nu2"] > 0:
            s = math.sqrt(m["vg"] / (12 * cf))
            rec.update(mod_n=m["n"], mod_u=m["n"] * qm.h_uncond(s), mod_c=m["n"] * qm.h_cond_buckets(s, NBUCKETS),
                       err=float(r["err2"]), err_ref=m["n"] * cf * m["nu2"], sgg=m["sgg"], sdd=m["sdd"])
        else:
            skipped += 1
        for g in groups(w):
            for acc, key in ((A1, (g, cf)), (B1, (g, cf, bi))):
                for k, v in rec.items():
                    acc[key][k] += v
    for r in two:
        w, t, bi, cf, ratio = int(r["eval0"]), int(r["t"]), int(r["bin"]), float(r["cf"]), float(r["ratio"])
        m = mom.get((w, t, r["pid"], bi))
        if m is None or m["n"] == 0:
            continue
        v = {k: float(r[k]) for k in ("d_ent_u", "d_tab_u", "d_ent_c", "d_tab_c", "i_ent_u", "i_tab_u", "i_ent_c", "i_tab_c")}
        rec = dict(n=m["n"], d_ent_u=v["d_ent_u"], d_bits_u=v["d_ent_u"] + v["d_tab_u"],
                   d_bits_c=min(v["d_ent_u"] + v["d_tab_u"], v["d_ent_c"] + v["d_tab_c"]) + 1,
                   i_ent_u=v["i_ent_u"], i_bits_u=v["i_ent_u"] + v["i_tab_u"], i_ent_c=v["i_ent_c"],
                   i_bits_c=min(v["i_ent_u"] + v["i_tab_u"], v["i_ent_c"] + v["i_tab_c"]) + 1)
        if m["nu2"] > 0:
            d_e = ratio * ratio * cf
            res = max(qm.res_var(m["vg"], m["va"], m["cov"], d_e), 0.0)
            sr = math.sqrt(res / (12 * cf))
            rec.update(mod_n=m["n"], d_mod_u=m["n"] * qm.h_uncond(math.sqrt(m["va"] / (12 * d_e))),
                       i_mod_u=m["n"] * qm.h_uncond(sr), i_mod_c=m["n"] * qm.h_cond_buckets(sr, NBUCKETS),
                       res=float(r["res2"]), res_mod=m["n"] * m["nu2"] * res, noise=m["n"] * m["nu2"],
                       err=float(r["err2"]), err_ref=m["n"] * cf * m["nu2"])
        for g in groups(w):
            for acc, key in ((A2, (g, cf, ratio)), (B2, (g, cf, ratio, bi))):
                for k, val in rec.items():
                    acc[key][k] += val

    def nmsg(g):
        if g == "all":
            return sum(len(msgs[w]) for w in windows)
        if g == "late":
            return sum(len(msgs[w]) for w in windows if w >= 400)
        return len(msgs[g])

    side = SIDE * NB
    L = []
    P = L.append

    def table(head, rows):
        P("| " + " | ".join(head) + " |")
        P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for row in rows:
            P("| " + " | ".join(str(c) for c in row) + " |")
        P("")

    glist = windows + (["late"] if any(w >= 400 for w in windows) and len(windows) > 1 else []) + (["all"] if len(windows) > 1 else [])
    P("# Snapshot bench: summary")
    P("")
    P(f"Written by `scripts/summarize_snapshot.py {raw} {out}`; do not edit. Source g = (G_A + G_B) / 2, snapshot")
    P("a = G_A (half of the batch, phi = 0.5), basis `cur`. cf = error variance / the source's noise variance.")
    P("Bits per value; \"late\" = windows from step 400 on.")
    P("")
    P("## S.0 Data")
    P("")
    table(["window", "parts", "(step, part) messages", "values per step"],
          [[w, parts[w], len(msgs[w]), f"{sum(m['n'] for k, m in mom.items() if k[0] == w) // 4:,}"] for w in windows])
    if skipped:
        P(f"{skipped} (row, bin) cells with zero noise were left out of the model columns.")
        P("")

    P("## S.1 One message: measured against the model")
    P("")
    rows, pooled = [], []
    for g in glist:
        for cf in cfs:
            a = A1[(g, cf)]
            n, mn = a["n"], max(a["mod_n"], 1)
            meas_u = (a["bits_u"] + side * nmsg(g)) / n
            meas_c = (a["bits_c"] + side * nmsg(g)) / n
            rows.append([g, f"{cf:g}", fnum(meas_u), fnum(a["ent_u"] / n), fnum(a["mod_u"] / mn),
                         f"{a['ent_u'] / n - a['mod_u'] / mn:+.3f}", fnum(meas_c), fnum(a["ent_c"] / n),
                         fnum(a["mod_c"] / mn), fnum(a["err"] / max(a["err_ref"], 1e-300)),
                         fnum(a["sdd"] / max(a["sgg"], 1e-300))])
            pooled.append([g, cf, "", "one", meas_u, a["ent_u"] / n, a["mod_u"] / mn, meas_c, a["ent_c"] / n, a["mod_c"] / mn,
                           "", "", a["err"] / max(a["err_ref"], 1e-300)])
    table(["window", "cf", "plain: bits", "entropy", "model", "entropy - model", "bucketed: bits", "entropy", "model",
           "error / (cf x noise)", "noise share of g"], rows)

    P("## S.2 Two-phase: dictionary (early) and index (late)")
    P("")
    P("Index share = index bits / the one message's bits at the same cf (plain coder, with overhead).")
    P("")
    rows = []
    for g in glist:
        for cf in cfs:
            o = A1[(g, cf)]
            one_u = (o["bits_u"] + side * nmsg(g)) / o["n"]
            one_mod = o["mod_u"] / max(o["mod_n"], 1)
            for ratio in ratios:
                a = A2[(g, cf, ratio)]
                n, mn = a["n"], max(a["mod_n"], 1)
                d_u = (a["d_bits_u"] + side * nmsg(g)) / n
                i_u = (a["i_bits_u"] + 2 * side * nmsg(g)) / n
                i_c = (a["i_bits_c"] + 2 * side * nmsg(g)) / n
                rows.append([g, f"{cf:g}", f"{ratio:g}", fnum(d_u), fnum(a["d_mod_u"] / mn), fnum(i_u),
                             fnum(a["i_ent_u"] / n), fnum(a["i_mod_u"] / mn), f"{i_u / one_u:.2f}",
                             f"{a['i_mod_u'] / mn / one_mod:.2f}", fnum(i_c), fnum(a["i_mod_c"] / mn),
                             fnum(a["res"] / max(a["noise"], 1e-300)), fnum(a["res_mod"] / max(a["noise"], 1e-300)),
                             fnum(a["err"] / max(a["err_ref"], 1e-300))])
                pooled.append([g, cf, ratio, "two", i_u, a["i_ent_u"] / n, a["i_mod_u"] / mn, i_c, a["i_ent_c"] / n,
                               a["i_mod_c"] / mn, d_u, a["d_mod_u"] / mn, a["err"] / max(a["err_ref"], 1e-300)])
                if abs(a["err"] / max(a["err_ref"], 1e-300) - 1) > 0.05:
                    problems.append(f"{g} cf {cf:g} ratio {ratio:g}: decoded error / (cf x noise) = "
                                    f"{a['err'] / max(a['err_ref'], 1e-300):.3f}, expected 1")
    table(["window", "cf", "ratio", "dictionary: bits", "model", "index: bits", "entropy", "model", "index share",
           "model share", "index, bucketed: bits", "model", "residual / noise", "model", "error / (cf x noise)"], rows)

    g = "late" if "late" in glist else glist[-1]
    cf0 = 0.5 if 0.5 in cfs else cfs[0]
    r0 = 0.5 if 0.5 in ratios else ratios[0]
    P(f"## S.3 Per rank bin ({g}, cf {cf0:g}, ratio {r0:g}; entropies without overhead)")
    P("")
    rows = []
    ntot = sum(B1[(g, cf0, bi)]["n"] for bi in range(NB))
    for bi in range(NB):
        o, a = B1[(g, cf0, bi)], B2[(g, cf0, r0, bi)]
        if o["n"] == 0:
            continue
        mn, mn2 = max(o["mod_n"], 1), max(a["mod_n"], 1)
        rows.append([BINS[bi], f"{100 * o['n'] / ntot:.1f}%", fnum(o["sdd"] / max(o["sgg"], 1e-300)),
                     fnum(o["ent_u"] / o["n"]), fnum(o["mod_u"] / mn), fnum(a["i_ent_u"] / a["n"]),
                     fnum(a["i_mod_u"] / mn2), fnum(a["i_ent_c"] / a["n"]), fnum(a["i_mod_c"] / mn2),
                     fnum(a["res"] / max(a["noise"], 1e-300)), f"{100 * a['i_ent_u'] / max(A2[(g, cf0, r0)]['i_ent_u'], 1e-300):.0f}%"])
    table(["bin", "values", "noise share of g", "one: entropy", "model", "index: entropy", "model", "index, bucketed",
           "model", "residual / noise", "share of the index bits"], rows)

    P("## S.4 Checks")
    P("")
    if problems:
        for p in problems:
            P(f"- PROBLEM: {p}")
    else:
        P("- All windows complete (4 eval steps per part, every (bin, cf, ratio) row present).")
        P("- The decoded two-phase gradient has the one-message error (error / (cf x noise) within 5% of 1).")
    P("")
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "pooled.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "cf", "ratio", "arm", "bits_plain", "entropy_plain", "model_plain", "bits_bucketed",
                     "entropy_bucketed", "model_bucketed", "dict_bits", "dict_model", "err_ratio"])
        for row in pooled:
            wr.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
    print("\n".join(L))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
