#!/usr/bin/env python3
"""Forecast of the two-phase exchange for one datacenter's own message, from the snapshot bench's
measured second moments (standard library, login node or local machine):

    python3 scripts/snapshot_forecast.py data/snapshot_raw data/snapshot_summary

The bench (snapshot_bench.py) measured, per part, rank bin and step, the two datacenters' coefficient
sums Saa, Sbb, Sab in the codec's basis. For datacenter X's own gradient that gives the signal variance
S^2 = Sab / n and its own noise variance sigma^2 = Sxx / n - S^2, so q = S^2 / sigma^2 per (part, bin,
step, datacenter). With these q, qmodel.py gives the bits of
  - today's message: final step sqrt(12 * 0.5) sigma (B's cap: error variance = half the datacenter's
    own noise = the full batch's noise);
  - a snapshot after k of K = 32 micro-batches (noise variance sigma^2 K / k: ASSUMED, not measured),
    quantized with step ratio x final step, and the index = residual at the final step;
  - no index: the snapshot quantized so that the prediction alone has the final error variance.
It replaces the 8 rounded noise shares that link_model.py used by about 23,000 measured cells per
window. Calibration: the bench's dictionary arm at cf 1, ratio 1 IS today's message of datacenter A
(source G_A, step sqrt(12) x full-batch noise rms), so its measured bits are printed next to the model.

Writes <out>/forecast.md and <out>/forecast.csv.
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

K = 32
KS = (16, 20, 24, 26, 28, 30)
RATIOS = (0.25, 0.5, 1.0)
CF = 0.5        # error variance / the datacenter's own noise variance at B's cap
NBUCKETS = 8


def sig3(s):
    return float(f"{s:.3g}")


def hu(s):
    return qm.h_uncond(sig3(s))


def hc(s):
    return qm.h_cond_buckets(sig3(s), NBUCKETS)


def read(raw, prefix):
    rows = []
    for path in sorted(glob.glob(os.path.join(raw, f"{prefix}_e*_p*.csv"))):
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    return rows


def main():
    raw, out = sys.argv[1], sys.argv[2]
    bins, two = read(raw, "bins"), read(raw, "two")
    if not bins or not two:
        print(f"no data in {raw}")
        return 1
    windows = sorted({int(r["eval0"]) for r in bins})

    def groups(w):
        return [w] + (["late"] if w >= 400 else [])

    acc = defaultdict(lambda: defaultdict(float))
    nvals = {}
    for r in bins:
        w, n = int(r["eval0"]), int(r["values"])
        nvals[(w, int(r["t"]), r["pid"], int(r["bin"]))] = n
        if n == 0:
            continue
        saa, sbb, sab = float(r["Saa"]), float(r["Sbb"]), float(r["Sab"])
        s2 = max(sab / n, 0.0)
        for sxx in (saa, sbb):
            sig2 = sxx / n - sab / n
            rec = defaultdict(float)
            rec["n"] = n
            if sig2 <= 0:
                rec["skipped"] = n
            else:
                q = s2 / sig2
                rec["one_u"] = n * hu(math.sqrt((q + 1) / (12 * CF)))
                rec["one_c"] = n * hc(math.sqrt((q + 1) / (12 * CF)))
                for k in KS:
                    phi = k / K
                    var_e = q + 1 / phi
                    for ratio in RATIOS:
                        d_e = ratio * ratio * CF
                        res = max(qm.res_var(q + 1, var_e, q + 1, d_e), 0.0)
                        rec[f"d_{k}_{ratio}"] = n * hu(math.sqrt(var_e / (12 * d_e)))
                        rec[f"iu_{k}_{ratio}"] = n * hu(math.sqrt(res / (12 * CF)))
                        rec[f"ic_{k}_{ratio}"] = n * hc(math.sqrt(res / (12 * CF)))
                    d_e = (q + 1) ** 2 / (q + CF) - q - 1 / phi
                    if d_e > 0:
                        rec[f"ni_{k}"] = n * hu(math.sqrt(var_e / (12 * d_e)))
                        rec[f"ni_n_{k}"] = n
            for g in groups(w):
                for key, v in rec.items():
                    acc[g][key] += v

    # calibration: datacenter A's message as measured by the bench (dictionary arm, cf 1, ratio 1)
    cal = defaultdict(lambda: defaultdict(float))
    msgs = defaultdict(set)
    for r in two:
        if float(r["cf"]) != 1.0 or float(r["ratio"]) != 1.0:
            continue
        w = int(r["eval0"])
        n = nvals.get((w, int(r["t"]), r["pid"], int(r["bin"])), 0)
        if n == 0:
            continue
        eu, tu, ec, tc = (float(r[x]) for x in ("d_ent_u", "d_tab_u", "d_ent_c", "d_tab_c"))
        for g in groups(w):
            c = cal[g]
            c["n"] += n
            c["ent_u"] += eu
            c["bits_u"] += eu + tu
            c["ent_c"] += ec
            c["bits_c"] += min(eu + tu, ec + tc) + 1
            msgs[g].add((w, r["t"], r["pid"]))

    glist = windows + (["late"] if sum(1 for w in windows if w >= 400) > 1 else [])
    L = []
    P = L.append

    def table(head, rows):
        P("| " + " | ".join(head) + " |")
        P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for row in rows:
            P("| " + " | ".join(str(c) for c in row) + " |")
        P("")

    P("# Two-phase exchange: forecast from the bench's measured moments")
    P("")
    P(f"Written by `scripts/snapshot_forecast.py {raw} {out}`; do not edit. One datacenter's own message, basis")
    P("`cur`, every bin at B's cap. Bits per value. \"late\" = windows from step 400 on.")
    P("")
    P("## F.1 Today's message: measured against the model")
    P("")
    P("Measured = the bench's dictionary arm at cf 1, ratio 1 (datacenter A's gradient, step sqrt(12) x the")
    P("full batch's noise rms), with table cost and 128 side bits per message. Model = both datacenters.")
    P("")
    rows, out_rows = [], []
    for g in glist:
        a, c = acc[g], cal[g]
        nm = a["n"] - a["skipped"]
        side = 16 * 8 * len(msgs[g])
        mu, mc = (c["bits_u"] + side) / c["n"], (c["bits_c"] + side) / c["n"]
        rows.append([g, f"{mu:.3f}", f"{c['ent_u'] / c['n']:.3f}", f"{a['one_u'] / nm:.3f}", f"{mc:.3f}",
                     f"{c['ent_c'] / c['n']:.3f}", f"{a['one_c'] / nm:.3f}", f"{mu - mc:.3f} ({100 * (mu - mc) / mu:.1f}%)",
                     f"{100 * a['skipped'] / a['n']:.2f}%"])
        out_rows.append([g, "one", "", "", mu, a["one_u"] / nm, mc, a["one_c"] / nm, ""])
    table(["window", "plain coder: bits", "entropy", "model", "bucketed coder: bits", "entropy", "model",
           "bucketed saves", "values left out (no noise)"], rows)

    P("## F.2 Snapshot after k of 32 micro-batches (model on the measured moments)")
    P("")
    P("Cells: dictionary bits / index bits (plain coder) / index bits (bucketed coder). The decoded gradient")
    P("has today's error in every cell. The noise of a partial batch is assumed to scale as 32 / k.")
    P("")
    for g in glist:
        a = acc[g]
        nm = a["n"] - a["skipped"]
        rows = []
        for k in KS:
            row = [f"{k}"]
            for ratio in RATIOS:
                d, iu, ic = (a[f"{x}_{k}_{ratio}"] / nm for x in ("d", "iu", "ic"))
                row.append(f"{d:.2f} / {iu:.2f} / {ic:.2f}")
                out_rows.append([g, "two", k, ratio, iu, "", ic, "", d])
            if a[f"ni_n_{k}"] > 0:
                share = a[f"ni_n_{k}"] / nm
                row.append(f"{a[f'ni_{k}'] / a[f'ni_n_{k}']:.2f}" + ("" if share > 0.9995 else f" ({100 * share:.0f}% of the values)"))
                out_rows.append([g, "none", k, "", "", "", "", "", a[f"ni_{k}"] / a[f"ni_n_{k}"]])
            else:
                row.append("-")
            rows.append(row)
        P(f"**Window {g}** (one message: model {a['one_u'] / nm:.2f}, bucketed {a['one_c'] / nm:.2f})")
        P("")
        table(["k \\ snapshot step / final step"] + [f"{r:g}" for r in RATIOS] + ["no index: dictionary bits"], rows)

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "forecast.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "forecast.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "arm", "k", "ratio", "late_bits_plain", "one_model_plain", "late_bits_bucketed",
                     "one_model_bucketed", "early_bits"])
        for row in out_rows:
            wr.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
