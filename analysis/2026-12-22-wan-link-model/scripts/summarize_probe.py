#!/usr/bin/env python3
"""Summary of train/splitprobe.py's CSVs (login node, standard library):

    python3 scripts/summarize_probe.py <out dir> [--K 32] LABEL=<run>/logs/splitprobe [LABEL=<dir> ...]

One LABEL per job (for example 500, 1000, 1500 = the checkpoint the job started from). Writes
<out>/probe_tables.md and <out>/probe_pooled.csv; exit 1 if a directory is incomplete.

Way 1 (snapshot after k of K microbatches): the assumption under the forecast, the bits of dictionary
and index against the entropy model of qmodel.py, and the composition "dictionary for everything,
index for the head only". Way 2 (optimistic step): how far the gradient moves when an instance
computes at its provisional weights, and what a share f of such microbatches does to the next update.

Units: bits per value; noise = the full batch's noise variance of a value (the codec's error at B's
cap); "head" = rank bins 0-3 (top 5% of the directions), "bulk" = bins 4-7.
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

NB, SIDE, HEAD = 8, 16, 4
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")


def read(d, prefix):
    rows = []
    for path in sorted(glob.glob(os.path.join(d, f"{prefix}_r*.csv"))):
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    return rows


def fl(r, k):
    v = r.get(k, "")
    return float(v) if v not in ("", None) else float("nan")


def sig3(x):
    return float(f"{x:.3g}")


def main():
    args = sys.argv[1:]
    K = 32
    if "--K" in args:
        i = args.index("--K")
        K = int(args[i + 1])
        del args[i:i + 2]
    out, runs = args[0], [a.split("=", 1) for a in args[1:]]
    if not runs:
        print(__doc__)
        return 1
    os.makedirs(out, exist_ok=True)
    L, pooled, problems = [], [], []
    P = L.append

    def table(head, rows):
        P("| " + " | ".join(head) + " |")
        P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for row in rows:
            P("| " + " | ".join(str(c) for c in row) + " |")
        P("")

    P("# Split probe: summary")
    P("")
    P(f"Written by `scripts/summarize_probe.py`; do not edit. K = {K} microbatches per rank. Bits per value;")
    P("noise = the full batch's noise variance of a value; head = top 5% of the directions (bins 0-3).")
    P("")
    data = {}
    for label, d in runs:
        snap, prov, part, prep = (read(d, p) for p in ("snap", "prov", "provpart", "prep"))
        steps = []
        if os.path.exists(os.path.join(d, "steps.csv")):
            with open(os.path.join(d, "steps.csv")) as f:
                steps = list(csv.DictReader(f))
        if not snap or not steps:
            problems.append(f"{label}: no snap rows or no steps.csv in {d}")
            continue
        data[label] = (snap, prov, part, prep, steps)

    # ------------------------------------------------------------------ P.0
    P("## P.0 Data and controls")
    P("")
    rows = []
    for label, (snap, prov, part, prep, steps) in data.items():
        st = sorted({int(r["step"]) for r in snap})
        parts = len({(r["name"], r["part"]) for r in snap})
        ks = sorted({int(r["k"]) for r in snap})
        ratios = sorted({float(r["ratio"]) for r in snap})
        per = defaultdict(int)
        for r in snap:
            per[int(r["step"])] += 1
        if len(set(per.values())) != 1:
            problems.append(f"{label}: snap rows per step differ: {dict(per)}")
        if len(steps) != len(st):
            problems.append(f"{label}: {len(steps)} step lines for {len(st)} measured steps")
        cos = min(fl(r, "ctl_cos") for r in steps)
        own = min(fl(r, "ctl_own_cos") for r in steps)
        dl = max(abs(fl(r, "loss_control") - fl(r, "loss_train")) for r in steps)
        resid = max([fl(r, "prep_resid_max") for r in steps if int(float(r["prep_parts"])) > 0] or [float("nan")])
        if resid == resid and resid > 0.05:
            problems.append(f"{label}: the fit of the optimizer's step leaves a residual of {resid:.3f} (> 0.05): the "
                            f"probe's Newton-Schulz or step model differs from the optimizer's")
        nprov = sum(1 for r in steps if fl(r, "loss_prov") == fl(r, "loss_prov"))
        rows.append([label, f"{st[0]}-{st[-1]}", len(st), parts, f"{cos:.5f}", f"{own:.5f}", f"{dl:.1e}", nprov,
                     f"{resid:.4f}", ",".join(map(str, ks)), ",".join(f"{x:g}" for x in ratios)])
    table(["run", "steps", "measured", "parts", "control: min cos", "own cos", "max loss diff", "steps with way 2",
           "max fit residual", "k", "ratios"], rows)

    # ------------------------------------------------------------------ way 1
    P("## P.1 Way 1: does a partial batch's noise scale as K / k?")
    P("")
    P("sum (e_k - x)^2 against (K / k - 1) x the instance's own noise (= N x the full batch's noise, N = 2")
    P("instances assumed). 1.00 = the assumption of the forecast. Above 1: a snapshot is worse than assumed.")
    P("")
    rows = []
    acc1 = {}
    for label, (snap, *_rest) in data.items():
        a = defaultdict(lambda: defaultdict(float))
        r0 = min(float(r["ratio"]) for r in snap)
        for r in snap:
            if float(r["ratio"]) != r0:  # moments do not depend on the ratio
                continue
            k, b = int(r["k"]), int(r["bin"])
            dev2 = fl(r, "See") - 2 * fl(r, "Sxe") + fl(r, "Sxx")
            for grp in ("all", "head" if b < HEAD else "bulk", f"bin{b}"):
                a[(k, grp)]["dev2"] += dev2
                a[(k, grp)]["nn"] += fl(r, "Snn")
                a[(k, grp)]["xx"] += fl(r, "Sxx")
        acc1[label] = a
        for k in sorted({kk for kk, _ in a}):
            row = [label, k, f"{K / k - 1:.3f}"]
            for grp in ["all", "head", "bulk"] + [f"bin{b}" for b in range(NB)]:
                v = a[(k, grp)]
                row.append(f"{v['dev2'] / (2 * v['nn']) / (K / k - 1):.3f}" if v["nn"] > 0 else "-")
            rows.append(row)
            pooled.append([label, "scaling", k, "", a[(k, "all")]["dev2"] / (2 * a[(k, "all")]["nn"]) / (K / k - 1),
                           a[(k, "bulk")]["dev2"] / (2 * a[(k, "bulk")]["nn"]) / (K / k - 1), "", "", ""])
    table(["run", "k", "K/k - 1", "measured / assumed: all", "head", "bulk"] + list(BINS), rows)

    P("## P.2 Way 1: bits of dictionary and index, measured against the model")
    P("")
    P("With table cost and side information (16 bits per step size and coefficient). Model = entropy of a")
    P("Gaussian with each row's own second moments. \"Bulk left\" = variance of what the index would have to")
    P("carry in the bulk, in units of the noise: below 1.00 the bulk needs no index at today's error.")
    P("")
    rows = []
    for label, (snap, *_rest) in data.items():
        msgs = len({(r["step"], r["name"], r["part"]) for r in snap})
        a = defaultdict(lambda: defaultdict(float))
        for r in snap:
            k, ratio, b, n = int(r["k"]), float(r["ratio"]), int(r["bin"]), float(r["values"])
            nu2 = fl(r, "Snn") / n
            rec = a[(k, ratio)]
            rec["n"] += n
            one_u = fl(r, "one_ent_u") + fl(r, "one_tab_u")
            one_c = min(one_u, fl(r, "one_ent_c") + fl(r, "one_tab_c")) + 1
            d_u = fl(r, "d_ent_u") + fl(r, "d_tab_u")
            d_c = min(d_u, fl(r, "d_ent_c") + fl(r, "d_tab_c")) + 1
            i_u = fl(r, "i_ent_u") + fl(r, "i_tab_u")
            i_c = min(i_u, fl(r, "i_ent_c") + fl(r, "i_tab_c")) + 1
            for key, v in (("one_u", one_u), ("one_c", one_c), ("d_u", d_u), ("d_c", d_c), ("i_u", i_u), ("i_c", i_c),
                           ("res", fl(r, "res2")), ("nn", fl(r, "Snn")), ("err", fl(r, "err2"))):
                rec[key] += v
            g = "h" if b < HEAD else "b"
            for key, v in (("i_u", i_u), ("i_c", i_c), ("res", fl(r, "res2")), ("nn", fl(r, "Snn")), ("n", n)):
                rec[f"{g}_{key}"] += v
            if nu2 > 0:
                vx, ve, cov = fl(r, "Sxx") / n / nu2, fl(r, "See") / n / nu2, fl(r, "Sxe") / n / nu2
                res = max(qm.res_var(vx, ve, cov, ratio * ratio), 0.0)
                rec["mn"] += n
                rec["m_one"] += n * qm.h_uncond(sig3(math.sqrt(vx / 12)))
                rec["m_d"] += n * qm.h_uncond(sig3(math.sqrt(ve / (12 * ratio * ratio))))
                rec["m_i"] += n * qm.h_uncond(sig3(math.sqrt(res / 12)))
                rec["m_res"] += n * nu2 * res
        for (k, ratio), rec in sorted(a.items()):
            n, mn = rec["n"], max(rec["mn"], 1)
            side = SIDE * NB * msgs
            one_u, d_u, i_u = (rec["one_u"] + side) / n, (rec["d_u"] + side) / n, (rec["i_u"] + 2 * side) / n
            i_c = (rec["i_c"] + 2 * side) / n
            head_u, head_c = (rec["h_i_u"] + 2 * side) / n, (rec["h_i_c"] + 2 * side) / n
            bulk_left = rec["b_res"] / max(rec["b_nn"], 1e-300)
            err = rec["err"] / max(rec["nn"], 1e-300)
            if abs(err - 1) > 0.05:
                problems.append(f"{label} k {k} ratio {ratio:g}: decoded error / noise = {err:.3f}, expected 1")
            rows.append([label, k, f"{ratio:g}", f"{one_u:.3f}", f"{rec['m_one'] / mn:.3f}", f"{(rec['one_c'] + side) / n:.3f}",
                         f"{d_u:.3f}", f"{rec['m_d'] / mn:.3f}", f"{i_u:.3f}", f"{rec['m_i'] / mn:.3f}", f"{i_c:.3f}",
                         f"{head_u:.3f}", f"{head_c:.3f}", f"{bulk_left:.3f}", f"{rec['res'] / max(rec['nn'], 1e-300):.3f}",
                         f"{rec['m_res'] / max(rec['nn'], 1e-300):.3f}", f"{err:.3f}"])
            pooled.append([label, "way1", k, ratio, one_u, d_u, i_u, head_u, bulk_left])
    table(["run", "k", "ratio", "one message", "model", "one, bucketed", "dictionary", "model", "index", "model",
           "index, bucketed", "index, head only", "head only, bucketed", "bulk left / noise", "all left / noise", "model",
           "decoded error / noise"], rows)

    # ------------------------------------------------------------------ way 2
    P("## P.3 Way 2: the gradient at provisional weights")
    P("")
    P("dG = gradient with every instance at its provisional weights minus the control's, same microbatches.")
    P("A share f of a step's microbatches computed before the correction arrives adds f x dG to the gradient.")
    P("")
    rows = []
    for label, (snap, prov, part, prep, steps) in data.items():
        if not prov:
            continue
        a = defaultdict(lambda: defaultdict(float))
        for r in prov:
            b = int(r["bin"])
            for grp in ("all", "head" if b < HEAD else "bulk"):
                for key in ("Sgg", "Snn", "Sdd", "Sdg", "Sdo"):
                    a[grp][key] += fl(r, key)
        for grp in ("all", "head", "bulk"):
            v = a[grp]
            rows.append([label, grp, f"{math.sqrt(v['Sdd'] / max(v['Sgg'], 1e-300)):.4f}", f"{v['Sdd'] / max(v['Snn'], 1e-300):.4f}",
                         f"{v['Sdg'] / math.sqrt(max(v['Sdd'] * v['Sgg'], 1e-300)):+.3f}",
                         f"{v['Sdo'] / max(v['Sdd'], 1e-300):.2f}"])
            pooled.append([label, "way2_" + grp, "", "", v["Sdd"] / max(v["Sgg"], 1e-300), v["Sdd"] / max(v["Snn"], 1e-300),
                           "", "", ""])
    table(["run", "values", "|dG| / |G|", "|dG|^2 / noise", "cos(dG, G)", "own |dG|^2 / reduced |dG|^2"], rows)

    P("## P.4 Way 2: what it does to the next update, and to the loss")
    P("")
    P("e_O(f) = |O(N(G + f dG)) - O(N(G))|, pooled over the parts, against d_noise (one instance's gradient in")
    P("place of the mean). For comparison: B:1.4 + EF has a one-step e_O / d_noise of 1.34, B:0.35 of 0.50.")
    P("")
    rows = []
    for label, (snap, prov, part, prep, steps) in data.items():
        if not part:
            continue
        fs = [c for c in part[0] if c.startswith("eO2_f")]
        tot = defaultdict(float)
        for r in part:
            for c in ["O2", "dn2"] + fs:
                tot[c] += fl(r, c)
        pv = [r for r in steps if fl(r, "loss_prov") == fl(r, "loss_prov")]
        dl = sum(fl(r, "loss_prov") - fl(r, "loss_control") for r in pv) / max(len(pv), 1)
        pq = defaultdict(float)
        for r in prep:
            for c in ("O2", "dprov2", "dn2", "del2", "dth2"):
                pq[c] += fl(r, c)
        rows.append([label, f"{math.sqrt(tot['dn2'] / max(tot['O2'], 1e-300)):.3f}"] +
                    [f"{math.sqrt(tot[c] / max(tot['dn2'], 1e-300)):.3f}" for c in fs] +
                    [f"{dl:+.5f}", f"{math.sqrt(pq['dprov2'] / max(pq['O2'], 1e-300)):.3f}",
                     f"{math.sqrt(pq['dprov2'] / max(pq['dn2'], 1e-300)):.3f}", f"{math.sqrt(pq['del2'] / max(pq['dth2'], 1e-300)):.3f}"])
        for c in fs:
            pooled.append([label, "way2_eO", c[5:], "", math.sqrt(tot[c] / max(tot["dn2"], 1e-300)), "", "", "", ""])
    if rows:
        fs_head = [f"e_O / d_noise at f = {c[5:]}" for c in fs]
        table(["run", "d_noise / |O|"] + fs_head + ["loss at provisional weights - control", "provisional step: |O_prov - O| / |O|",
                                                     "against one instance alone", "weight shift / step"], rows)

    P("## P.5 Checks")
    P("")
    for p in problems:
        P(f"- PROBLEM: {p}")
    if not problems:
        P("- Every run complete; the control reproduced training on every measured step (the probe stops otherwise).")
        P("- The decoded two-phase message has today's error (decoded error / noise within 5% of 1).")
    P("")
    with open(os.path.join(out, "probe_tables.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "probe_pooled.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "what", "k_or_f", "ratio", "v1", "v2", "v3", "v4", "v5"])
        for row in pooled:
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
    print("\n".join(L))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
