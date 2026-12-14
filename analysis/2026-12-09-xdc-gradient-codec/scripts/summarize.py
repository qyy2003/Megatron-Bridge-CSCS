"""Summarize the bench output (standard library only, login node):

    python3 summarize.py <raw dir> <out dir>

Reads curves_e*_p*.csv, bins_e*_p*.csv, parts_e*_p*.csv written by xdc_codec_bench.py and writes
<out>/tables.md (main table, per matrix kind, sensitivity, predictability, reference levels), curves.csv,
kinds.csv, sensitivity.csv, predictability.csv.
Windows are named by their first eval step (eval0); "all" pools the windows.
"""

import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict


TARGETS = (0.25, 0.5, 1.0)
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
ORDER = ("E", "A-P1", "A-P2", "A-P3", "B", "B-nocap", "AB", "C16", "C4", "D", "D-rel")
ZERO = ("Z0", "ZM", "ZP1")


def rows_of(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            out.extend(csv.DictReader(fh))
    return out


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def bits_at(points, target):
    """points: [(alpha, bits, ratio)] -> bits where ratio crosses target (fine -> coarse), log-interpolated.

    Target below the finest step: extrapolated ("~") from the finest step with max(1, local slope) bits per
    halving of e_O (high-rate limit of a dithered uniform quantizer: 1 bit per halving of the step), only if
    the error still falls (>= 10% per sqrt(2) step, i.e. no floor) and at most 2 halvings away; else n.r."""
    pts = sorted(points)
    if not pts:
        return None, "n.r."
    if pts[0][2] > target:
        if len(pts) > 1 and pts[1][2] >= 1.1 * pts[0][2] and pts[0][2] <= 4 * target:
            (a0, b0, r0), (a1, b1, r1) = pts[0], pts[1]
            slope = max(1.0, (b0 - b1) / math.log2(r1 / r0))
            return b0 + slope * math.log2(r0 / target), "~"
        return None, "n.r."
    for (a0, b0, r0), (a1, b1, r1) in zip(pts, pts[1:]):
        if r0 <= target < r1:
            w = (math.log(target) - math.log(r0)) / (math.log(r1) - math.log(r0))
            return b0 + w * (b1 - b0), ""
    return pts[-1][1], "<="


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    md = []

    # ---------------- curves ----------------
    cur = defaultdict(lambda: [0.0] * 9)
    for r in rows_of(os.path.join(raw, "curves_e*_p*.csv")):
        for w in (r["eval0"], "all"):
            a = cur[(w, r["scheme"], r["alpha"])]
            for i, f in enumerate(("parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2")):
                a[i] += fl(r[f])
    windows = sorted({k[0] for k in cur if k[0] != "all"}, key=int) + ["all"]
    curve_rows = []
    pts = defaultdict(list)
    for (w, sch, al), a in cur.items():
        bits = a[2] / a[1]
        ratio = math.sqrt(a[3] / a[5])
        eg = math.sqrt(a[6] / a[8])
        curve_rows.append([w, sch, al, bits, ratio, eg, math.sqrt(a[3] / a[4]), math.sqrt(a[5] / a[4]), int(a[0])])
        pts[(w, sch)].append((fl(al), bits, ratio))
    curve_rows.sort(key=lambda r: (windows.index(r[0]), r[1], fl(r[2])))
    with open(os.path.join(out, "curves.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["window", "scheme", "alpha", "bits_per_value", "eO_over_dnoise", "eG_over_gnoise", "eO_rel", "dnoise_rel", "part_steps"])
        for r in curve_rows:
            wr.writerow(r[:3] + [f"{x:.5g}" for x in r[3:8]] + [r[8]])

    md.append("## Main table: bits per value (one datacenter's message; bf16 = 16) for e_O = q x d_noise\n")
    md.append("e_O = |O(G_hat) - O| / |O|, d_noise = |O(G_A) - O| / |O| (rms of both datacenters), pooled over all Muon "
              "matrix parts (weight max(m, n)) and the 4 eval steps of the window. n.r. = not reached on the grid; "
              "<= = reached already at the coarsest step; ~ = below the finest step, extrapolated with max(1, local "
              "slope) bits per halving of e_O.\n")
    for w in windows:
        dn = next((math.sqrt(a[5] / a[4]) for (ww, s, _), a in cur.items() if ww == w), float("nan"))
        md.append(f"\n**Window {w}** (d_noise = {dn:.3f} of |O|)\n")
        md.append("| scheme | " + " | ".join(f"{q} x d_noise" for q in TARGETS) + " | e_O/d_noise at finest step |")
        md.append("|---|" + "---:|" * (len(TARGETS) + 1))
        for sch in ORDER:
            if (w, sch) not in pts:
                continue
            cells = []
            for q in TARGETS:
                b, flag = bits_at(pts[(w, sch)], q)
                cells.append("n.r." if b is None else f"{flag}{b:.2f}")
            md.append(f"| {sch} | " + " | ".join(cells) + f" | {min(p[2] for p in pts[(w, sch)]):.3f} |")
        zr = [f"{s}: {pts[(w, s)][0][2]:.2f}" for s in ZERO if (w, s) in pts]
        md.append("\nZero-rate references, e_O / d_noise: " + ", ".join(zr) + "\n")

    # ---------------- per matrix kind (target = the kind's own d_noise) ----------------
    def group(kind):
        if kind.startswith("mtp") or kind == "eh_proj":
            return "MTP layer + eh_proj"
        if "linear_qkv" in kind:
            return "attention QKV (4 parts)"
        return {"self_attention.linear_proj": "attention proj", "self_attention.in_proj": "GDN in_proj",
                "self_attention.out_proj": "GDN out_proj", "mlp.linear_fc1": "MLP fc1",
                "mlp.linear_fc2": "MLP fc2"}.get(kind, kind)

    kcur = defaultdict(lambda: [0.0] * 5)
    for r in rows_of(os.path.join(raw, "curves_e*_p*.csv")):
        a = kcur[(r["eval0"], group(r["kind"]), r["scheme"], r["alpha"])]
        for i, f in enumerate(("values", "bits", "eO2", "dn2", "O2")):
            a[i] += fl(r[f])
    kpts, kinfo = defaultdict(list), {}
    for (w, g, sch, al), a in kcur.items():
        kpts[(w, g, sch)].append((fl(al), a[1] / a[0], math.sqrt(a[2] / a[3])))
        if sch == "E" and (w, g) not in kinfo:
            kinfo[(w, g)] = (a[0], math.sqrt(a[3] / a[4]))
    groups = sorted({g for (_, g) in kinfo})
    KS = ("E", "A-P1", "A-P3", "B", "AB")
    with open(os.path.join(out, "kinds.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["window", "group", "value_share", "dnoise_rel", "scheme"] + [f"bits_at_{q}" for q in TARGETS])
        for w in windows[:-1]:
            tot = sum(kinfo[(w, g)][0] for g in groups if (w, g) in kinfo)
            for g in groups:
                for sch in ORDER + ZERO:
                    if (w, g, sch) not in kpts:
                        continue
                    cells = []
                    for q in TARGETS:
                        b, flag = bits_at(kpts[(w, g, sch)], q)
                        cells.append("n.r." if b is None else f"{flag}{b:.3f}")
                    wr.writerow([w, g, f"{kinfo[(w, g)][0] / tot:.4f}", f"{kinfo[(w, g)][1]:.4f}", sch] + cells)
    md.append("\n## Per matrix kind: bits per value for e_O = 0.5 x (the kind's own d_noise)\n")
    md.append("Pooled over the kind's parts and the window's 4 steps; all targets and schemes in kinds.csv. Z0 = e_O / d_noise "
              "when nothing is sent.\n")
    for w in windows[:-1]:
        tot = sum(kinfo[(w, g)][0] for g in groups if (w, g) in kinfo)
        md.append(f"\n**Window {w}**\n")
        md.append("| kind | values | d_noise | Z0 | " + " | ".join(KS) + " |")
        md.append("|---|---:|---:|---:|" + "---:|" * len(KS))
        for g in groups:
            if (w, g) not in kinfo:
                continue
            cells = []
            for sch in KS:
                b, flag = bits_at(kpts.get((w, g, sch), []), 0.5)
                cells.append("n.r." if b is None else f"{flag}{b:.2f}")
            z0 = kpts.get((w, g, "Z0"), [(0, 0, float("nan"))])[0][2]
            md.append(f"| {g} | {kinfo[(w, g)][0] / tot:.3f} | {kinfo[(w, g)][1]:.3f} | {z0:.2f} | " + " | ".join(cells) + " |")

    # ---------------- bins: sensitivity, predictability, hop ----------------
    brows = rows_of(os.path.join(raw, "bins_e*_p*.csv"))
    part_tot = defaultdict(lambda: [0.0, 0.0])  # (eval0, t, name) -> G2 total, GX2 total
    for r in brows:
        k = (r["eval0"], r["t"], r["name"])
        part_tot[k][0] += fl(r["G2"])
        part_tot[k][1] += fl(r["GX2"])
    sens = defaultdict(lambda: defaultdict(list))
    pool = defaultdict(lambda: defaultdict(float))
    for r in brows:
        if fl(r["values"]) == 0:
            continue
        G2t, GX2t = part_tot[(r["eval0"], r["t"], r["name"])]
        O2, s2 = fl(r["O2"]), fl(r["s2"])
        for w in (r["eval0"], "all"):
            key = (w, r["bin"])
            for g in ("g2_noise", "g2_small", "g2_polar"):
                v = fl(r[g])
                if v == v:
                    sens[key][g].append(math.sqrt(v * G2t / O2))
            if fl(r["g2_polar"]) > 0:
                sens[key]["ns_over_polar"].append(math.sqrt(fl(r["g2_noise"]) / fl(r["g2_polar"])))
            p = pool[key]
            p["values"] += fl(r["values"])
            p["dirs"] += fl(r["dirs"])
            for f in ("G2", "GX2", "noise2", "res2_P1", "res2_P2", "res2_P3", "diag2", "diag_res_persist", "diag_res_pp"):
                p[f] += fl(r[f])
            p["dn_pred"] += s2 * fl(r["g2_noise"]) * fl(r["noise2"])
            p["hop_values"] += fl(r["values"]) * int(r["hop"])
            p["hoprel_values"] += fl(r["values"]) * int(r["hop_rel"])
            if r["bin"] == "rank 1":
                pool[(w, "_part")]["dn2"] += s2 * fl(r["dn2"])
    sens_rows, pred_rows = [], []
    md.append("\n## Sensitivity of Muon's update per rank bin (shared basis)\n")
    md.append("Relative gain = (|dO| / |O|) / (|dG| / |G|) for a white error dG restricted to the bin's coefficients "
              "(medians over parts and steps). noise-level: error of the batch noise's size in that bin; small: |k dG| = 1e-4 |N|; "
              "polar: first-order exact polar factor (1/(s_i+s_j), 1/s_i). Noise share = |G_X - G|^2 / |G_X|^2 in the bin. "
              "Share of d_noise^2 = linear prediction gain^2 x noise energy per bin (sum over bins vs measured d_noise^2 in the last line).\n")
    for w in windows:
        md.append(f"\n**Window {w}**\n")
        md.append("| bin | values | G_X energy | rel. gain noise-level | small | polar | NS/polar | noise share | share of d_noise^2 | hop values (D / D-rel) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        tot_v = sum(pool[(w, b)]["values"] for b in BINS)
        tot_e = sum(pool[(w, b)]["GX2"] for b in BINS)
        tot_dn = sum(pool[(w, b)]["dn_pred"] for b in BINS)
        for b in BINS:
            p, sv = pool[(w, b)], sens[(w, b)]
            if p["values"] == 0:
                continue
            med = {g: (statistics.median(sv[g]) if sv[g] else float("nan")) for g in ("g2_noise", "g2_small", "g2_polar", "ns_over_polar")}
            row = [w, b, p["values"] / tot_v, med["g2_noise"], med["g2_small"], med["g2_polar"], med["ns_over_polar"],
                   p["noise2"] / p["GX2"], p["dn_pred"] / tot_dn, p["hop_values"] / p["values"], p["hoprel_values"] / p["values"],
                   p["GX2"] / tot_e]
            sens_rows.append(row)
            md.append(f"| {b} | {row[2]:.4f} | {row[11]:.4f} | {row[3]:.3g} | {row[4]:.3g} | {row[5]:.3g} | {row[6]:.2f} | {row[7]:.3f} | "
                      f"{row[8]:.3f} | {row[9]:.2f} / {row[10]:.2f} |")
        md.append(f"\nLinearity: sum over bins of gain^2 x noise energy / measured d_noise^2 = {tot_dn / max(pool[(w, '_part')]['dn2'], 1e-300):.3f}\n")
        for b in BINS + ("all bins",):
            if b == "all bins":
                p = defaultdict(float)
                for bb in BINS:
                    for f, v in pool[(w, bb)].items():
                        # slope fits are per part and bin: the rank-1 bin has one slope, so its fit is exact (in-sample)
                        if bb == "rank 1" and f in ("diag2", "diag_res_persist", "diag_res_pp"):
                            continue
                        p[f] += v
            else:
                p = pool[(w, b)]
            if p["values"] == 0:
                continue
            nan = float("nan")
            exact = b == "rank 1"
            pred_rows.append([w, b] + [math.sqrt(p[f] / p["GX2"]) for f in ("noise2", "res2_P1", "res2_P2", "res2_P3")] +
                             [math.sqrt(p["diag_res_persist"] / p["diag2"]) if p["diag2"] and not exact else nan,
                              math.sqrt(p["diag_res_pp"] / p["diag2"]) if p["diag2"] and not exact else nan])
    with open(os.path.join(out, "sensitivity.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["window", "bin", "value_share", "relgain_noise", "relgain_small", "relgain_polar", "ns_over_polar", "noise_share",
                     "dnoise2_share", "hop_value_share", "hoprel_value_share", "gx_energy_share"])
        for r in sens_rows:
            wr.writerow(r[:2] + [f"{x:.5g}" for x in r[2:]])
    md.append("\n## Predictability per rank bin: |G_X - P| / |G_X| (open loop, exact previous quantities)\n")
    md.append("P1 = beta G_{t-1}, P2 = beta M_t, P3 = per-bin fit on the previous step's directions (off-diagonal L-shape, slopes, "
              "step). noise = |G_X - G| / |G_X| (what no predictor from shared data can remove). Slopes: u_i^T G_X v_i along "
              "N_{t-1}'s directions, residual after a per-bin fit on the previous slope (persist) or on previous slope + step "
              "(ping-pong identity); fits are in-sample per part and bin, so rank 1 (one slope) is exact (nan) and is left out "
              "of 'all bins', and few-direction bins are optimistic.\n")
    for w in windows:
        md.append(f"\n**Window {w}**\n")
        md.append("| bin | noise | P1 | P2 | P3 | slopes: persist | slopes: ping-pong |")
        md.append("|---|---:|---:|---:|---:|---:|---:|")
        for r in pred_rows:
            if r[0] == w:
                md.append(f"| {r[1]} | " + " | ".join(f"{x:.3f}" for x in r[2:]) + " |")
    with open(os.path.join(out, "predictability.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["window", "bin", "noise", "P1", "P2", "P3", "slope_persist", "slope_pingpong"])
        for r in pred_rows:
            wr.writerow(r[:2] + [f"{x:.5g}" for x in r[2:]])

    # ---------------- parts: floors ----------------
    prow = rows_of(os.path.join(raw, "parts_e*_p*.csv"))
    pp = defaultdict(lambda: defaultdict(float))
    lists = defaultdict(lambda: defaultdict(list))
    for r in prow:
        s2 = fl(r["s2"])
        for w in (r["eval0"], "all"):
            p = pp[w]
            p["n"] += 1
            for f in ("O2", "dn2", "d_medium2", "d_polar2"):
                p[f] += s2 * fl(r[f])
            p["G2"] += fl(r["G2"])
            p["gn2"] += fl(r["gn2"])
            for f in ("c", "beta_P1", "beta_P2", "seconds"):
                if fl(r[f]) == fl(r[f]):
                    lists[w][f].append(fl(r[f]))
    md.append("\n## Reference levels per window\n")
    md.append("| window | part-steps | d_noise / O | noise / G (|G_A - G| / |G|) | NS 'medium' vs fp32, / d_noise | NS vs exact polar, / O | clip c (median) | beta P1 / P2 (median) | bench s per part |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in windows:
        p, li = pp[w], lists[w]
        if not p["n"]:
            continue
        med = {f: (statistics.median(li[f]) if li[f] else float("nan")) for f in ("c", "beta_P1", "beta_P2", "seconds")}
        md.append(f"| {w} | {int(p['n'])} | {math.sqrt(p['dn2'] / p['O2']):.4f} | {math.sqrt(p['gn2'] / p['G2']):.3f} | "
                  f"{math.sqrt(p['d_medium2'] / p['dn2']):.4f} | {math.sqrt(p['d_polar2'] / p['O2']):.3f} | {med['c']:.3f} | "
                  f"{med['beta_P1']:.3f} / {med['beta_P2']:.3g} | {med['seconds']:.0f} |")
    text = "\n".join(md) + "\n"
    with open(os.path.join(out, "tables.md"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
