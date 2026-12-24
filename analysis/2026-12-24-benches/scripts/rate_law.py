"""Brief E1: measured bits per rank bin and matrix kind against the Gaussian rate of a dithered uniform quantizer.

Sources (read only):
  ACCT  = the in-loop accounting smoke 5708393 (brief B3; B:1.4 + EF, 501-515 from 5598743's step 500):
          xdc_bins_r<rank>.csv, rows (step, instance, kind, bin) at steps 502 / 507 / 512, additive over the kind's
          parts: values, bits (as counted), ent (marginal entropy term), entc (entropy conditional on 16 dither-phase
          buckets), sig2 (energy of the coded coefficients), nu2n (nu^2 n), capped, step2_n (step^2 n).
  R0    = analysis/2026-12-22-codec-two-clock/data/raw/twoclock_steps_dA1_w<450|1000>_p<0-3>.csv, config R0
          (B 1.414 + EF replayed): per step and rank bin bitsb (entropy + tables + side), capv (values in capped
          bins), vals. No per-bin energy, noise or step, no conditional entropy.
Prediction per ACCT row (finest unit available): s = sqrt(step2_n / sig2) (step / rms of the row's coefficients,
pooled over the kind's parts); Gaussian bits = values * H(s); also s_cap = sqrt(12 nu2n / sig2) (= s where capped).
Usage: python3.11 -B rate_law.py --acct <dir with xdc_bins_r*.csv> --replay <data/raw dir> --out <data dir>
"""
import argparse
import collections
import csv
import glob
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gauss_rate import rates_cached  # noqa: E402

BINS = ["rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%"]
SUMS = ("values", "bits", "ent", "entc", "sig2", "nu2n", "capped", "step2_n", "pm", "pc", "pm_cap", "pc_cap")


def fl(x):
    return float(x) if x not in ("", None) else float("nan")


def load_acct(d):
    rows = []
    for p in sorted(glob.glob(os.path.join(d, "xdc_bins_r*.csv"))):
        with open(p) as f:
            for r in csv.DictReader(f):
                r = {k: (v if k == "kind" else fl(v)) for k, v in r.items()}
                if r["values"] <= 0 or r["sent"] != 1.0 or not r["sig2"] > 0:
                    continue
                s = math.sqrt(r["step2_n"] / r["sig2"])
                sc = math.sqrt(12 * r["nu2n"] / r["sig2"])
                m, _, c = rates_cached(s)
                mc, _, cc = rates_cached(sc)
                r.update(pm=r["values"] * m, pc=r["values"] * c, pm_cap=r["values"] * mc, pc_cap=r["values"] * cc)
                rows.append(r)
    return rows


def pool(rows, key):
    acc = collections.defaultdict(lambda: collections.defaultdict(float))
    for r in rows:
        a = acc[key(r)]
        for k in SUMS:
            a[k] += r[k]
        a["n"] += 1
    return acc


def line(name, a, tot_v):
    v = a["values"]
    s = math.sqrt(a["step2_n"] / a["sig2"])
    mp, _, cp = rates_cached(s)
    return (f"| {name} | {v / tot_v:.4f} | {a['nu2n'] / a['sig2']:.3f} | {a['capped'] / v:.3f} | {s:.3f} | "
            f"{a['ent'] / v:.3f} | {a['pm'] / v:.3f} | {mp:.3f} | {a['ent'] / v - a['pm'] / v:+.3f} | "
            f"{a['entc'] / v:.3f} | {a['pc'] / v:.3f} | {cp:.3f} | {a['entc'] / v - a['pc'] / v:+.3f} | {a['bits'] / v:.3f} |")


HDR = ("| {} | values | noise share | cap share | step/rms | marginal measured | Gaussian (per row) | Gaussian (pooled s) "
       "| meas. − Gauss. | conditional measured | Gaussian (per row) | Gaussian (pooled s) | meas. − Gauss. | bits as counted |\n"
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")


def replay(d, out_csv):
    res = {}
    for w in ("450", "1000"):
        acc = collections.defaultdict(lambda: collections.defaultdict(float))
        for p in sorted(glob.glob(os.path.join(d, f"twoclock_steps_dA1_w{w}_p*.csv"))):
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r["config"] != "R0":
                        continue
                    for ph, ok in (("all", True), ("ss", int(r["ic"]) >= 20)):
                        if not ok:
                            continue
                        a = acc[ph]
                        a["steps"] += 1
                        for b in range(8):
                            a[f"bits{b}"] += fl(r[f"bitsb{b}"])
                            a[f"vals{b}"] += fl(r[f"vals{b}"])
                            a[f"capv{b}"] += fl(r[f"capv{b}"])
                        a["bits"] += fl(r["bits"])
                        a["values"] += fl(r["values"])
        res[w] = acc
    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["window", "phase", "bin", "bits_per_value_counted", "cap_share_values", "value_share"])
        for w, acc in res.items():
            for ph, a in acc.items():
                tv = sum(a[f"vals{b}"] for b in range(8))
                for b in range(8):
                    v = a[f"vals{b}"]
                    wr.writerow([w, ph, BINS[b], a[f"bits{b}"] / v, a[f"capv{b}"] / v, v / tv])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acct", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = load_acct(a.acct)
    if not rows:
        raise SystemExit("no accounting rows")
    tot_v = sum(r["values"] for r in rows)
    md = ["# E1 rate law: measured vs Gaussian (generated by scripts/rate_law.py)\n"]
    steps = sorted({int(r["step"]) for r in rows})
    md.append(f"ACCT: {len(rows)} rows (sent bins), steps {steps}, instances "
              f"{sorted({int(r['instance']) for r in rows})}, {tot_v:.4g} values. Bits per value; conditional = 16 "
              f"dither-phase buckets (measured and predicted alike). Gaussian (per row): H at each row's own step/rms, "
              f"value-weighted; (pooled s): H at the pooled step/rms of the line.\n")
    md.append("\n## Per rank bin (all kinds)\n")
    md.append(HDR.format("bin"))
    pb = pool(rows, lambda r: int(r["bin"]))
    for b in sorted(pb):
        md.append(line(BINS[b], pb[b], tot_v))
    md.append(line("**all**", pool(rows, lambda r: 0)[0], tot_v))
    md.append("\n## Per kind (all bins)\n")
    md.append(HDR.format("kind"))
    pk = pool(rows, lambda r: r["kind"])
    for k in sorted(pk):
        md.append(line(k, pk[k], tot_v))
    md.append("\n## Per step (all kinds and bins)\n")
    md.append(HDR.format("step"))
    ps = pool(rows, lambda r: int(r["step"]))
    for s in sorted(ps):
        md.append(line(str(s), ps[s], tot_v))
    md.append("\n## Noise-cap form: s = sqrt(12 noise share) per row instead of the row's step (per bin)\n")
    md.append("| bin | marginal measured | Gaussian at s_cap | conditional measured | Gaussian at s_cap |\n|---|---:|---:|---:|---:|")
    for b in sorted(pb):
        x = pb[b]
        v = x["values"]
        md.append(f"| {BINS[b]} | {x['ent'] / v:.3f} | {x['pm_cap'] / v:.3f} | {x['entc'] / v:.3f} | {x['pc_cap'] / v:.3f} |")
    # per kind x bin CSV
    pkb = pool(rows, lambda r: (r["kind"], int(r["bin"])))
    with open(os.path.join(a.out, "e1_kind_bin.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "bin", "values", "noise_share", "cap_share", "step_over_rms", "marg_meas", "marg_gauss",
                     "cond_meas", "cond_gauss", "bits_counted"])
        for (k, b), x in sorted(pkb.items()):
            v = x["values"]
            wr.writerow([k, BINS[b], int(v), f"{x['nu2n'] / x['sig2']:.5f}", f"{x['capped'] / v:.4f}",
                         f"{math.sqrt(x['step2_n'] / x['sig2']):.4f}", f"{x['ent'] / v:.4f}", f"{x['pm'] / v:.4f}",
                         f"{x['entc'] / v:.4f}", f"{x['pc'] / v:.4f}", f"{x['bits'] / v:.4f}"])
    md.append("\n## Per kind x bin: marginal measured − Gaussian (per row), bits per value (full table: e1_kind_bin.csv)\n")
    kinds = sorted(pk)
    md.append("| kind | " + " | ".join(BINS) + " |\n|---|" + "---:|" * len(BINS))
    for k in kinds:
        cells = []
        for b in range(8):
            x = pkb.get((k, b))
            cells.append(f"{(x['ent'] - x['pm']) / x['values']:+.3f}" if x else "")
        md.append(f"| {k} | " + " | ".join(cells) + " |")
    # replay
    res = replay(a.replay, os.path.join(a.out, "e1_replay_r0_bins.csv"))
    md.append("\n## R0 replay (windows 450 / 1000), bits per value as counted (entropy + tables + side) and cap share\n")
    md.append("| window, phase | " + " | ".join(BINS) + " | all |\n|---|" + "---:|" * 9)
    for w, acc in res.items():
        for ph in ("all", "ss"):
            x = acc[ph]
            cells = [f"{x[f'bits{b}'] / x[f'vals{b}']:.3f} ({x[f'capv{b}'] / x[f'vals{b}']:.2f})" for b in range(8)]
            md.append(f"| {w}, {ph} ({int(x['steps'])} rows) | " + " | ".join(cells) + f" | {x['bits'] / x['values']:.3f} |")
    with open(os.path.join(a.out, "e1_tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
