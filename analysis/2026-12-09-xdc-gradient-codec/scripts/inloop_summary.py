"""Summary of the in-loop codec runs (patch set xdc-codec): per step and per matrix kind.

    python3 scripts/inloop_summary.py OUT_DIR RUN_DIR [RUN_DIR ...]

Reads <run>/logs/xdc_codec/xdc_r*.csv (additive sums per rank, step and kind; see the module
docstring of megatron/core/optimizer/xdc_codec.py) and writes, per run (label = scheme + alpha):

- OUT_DIR/inloop_steps.csv: per step and run: bits per value (mean of the two datacenters'
  messages), e_A (message error), eps (|residual| / |A| with error feedback), e_G (decoded average
  vs exact), e_O against the shadow update,
  |M_hat - M*| / |M*|, bias of the shadow error |mean_T (O_hat - O*)| / |O*| with the number of
  steps T and the bias expected for independent errors (e_O / sqrt(T)); on the diagnostic steps the
  one-step e_O, d_noise, their ratio and the one-step bias; mismatch flags.
- OUT_DIR/inloop_kinds.csv and OUT_DIR/inloop.md: per kind pooled over windows of 100 steps.

Standard library only (login node).
"""

import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

ADD = ("parts", "values", "bits", "eA2", "A2", "eG2", "G2", "eO2", "O2", "dM2", "M2", "bS2", "eO1_2", "O1_2", "dn2", "b1_2", "eps2")


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def label_of(run):
    m = re.search(r"-xdc([BE][0-9.]+(?:ef)?)", run)
    return m.group(1) if m else os.path.basename(run.rstrip("/"))


def load(run):
    """rows[(step, instance, kind)] = summed fields over ranks; flags per step."""
    acc = defaultdict(lambda: defaultdict(float))
    meta = defaultdict(dict)
    files = sorted(glob.glob(os.path.join(run, "logs", "xdc_codec", "xdc_r*.csv")))
    for path in files:
        with open(path) as f:
            for r in csv.DictReader(f):
                key = (int(r["step"]), int(r["instance"]), r["kind"])
                a = acc[key]
                for k in ADD:
                    v = fnum(r.get(k))  # eps2: error feedback (absent in older logs)
                    if v == v:
                        a[k] += v
                m = meta[int(r["step"])]
                m["nS"] = fnum(r["nS"])
                if r["n1"] not in ("", "nan"):
                    m["n1"] = fnum(r["n1"])
                for flag in ("mom_mismatch", "basis_mismatch"):
                    v = fnum(r[flag])
                    if v == v:
                        m[flag] = max(m.get(flag, 0.0), v)
                for t in ("sec_hook", "sec_opt"):
                    v = fnum(r[t])
                    if v == v:
                        m[t] = max(m.get(t, 0.0), v)
    return acc, meta, len(files)


def ratio(a, b):
    return math.sqrt(a / b) if b > 0 else float("nan")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    step_rows, kind_rows, md = [], [], ["# In-loop codec runs", ""]
    for run in sys.argv[2:]:
        lab = label_of(run)
        acc, meta, nfiles = load(run)
        if not acc:
            print(f"{run}: no codec logs", file=sys.stderr)
            continue
        steps = sorted({k[0] for k in acc})
        per_step = defaultdict(lambda: defaultdict(float))
        per_inst_bits = defaultdict(lambda: defaultdict(float))
        for (s, inst, kind), a in acc.items():
            per_inst_bits[s][inst] += a["bits"]
            per_inst_bits[s][(inst, "v")] += a["values"]
            if inst == 0:  # errors and updates are the same on both instances (except e_A)
                for k in ADD:
                    per_step[s][k] += a[k]
            per_step[s]["eA2_all"] += a["eA2"]
            per_step[s]["A2_all"] += a["A2"]
            per_step[s]["eps2_all"] += a["eps2"]
        for s in steps:
            t = per_step[s]
            m = meta[s]
            insts = [i for i in per_inst_bits[s] if not isinstance(i, tuple)]
            bits = sum(per_inst_bits[s][i] / max(per_inst_bits[s][(i, "v")], 1) for i in insts) / max(len(insts), 1)
            eO = ratio(t["eO2"], t["O2"])
            T = m.get("nS", float("nan"))
            diag = t["O1_2"] > 0
            n1 = m.get("n1", float("nan"))
            step_rows.append(dict(
                run=lab, step=s, bits=bits, e_A=ratio(t["eA2_all"], t["A2_all"]), e_G=ratio(t["eG2"], t["G2"]),
                eps=ratio(t["eps2_all"], t["A2_all"]), e_O_shadow=eO, dM=ratio(t["dM2"], t["M2"]),
                bias_shadow=ratio(t["bS2"], t["O2"]) / T if T == T and T > 0 else float("nan"),
                bias_shadow_indep=eO / math.sqrt(T) if T == T and T > 0 else float("nan"), T=T,
                e_O_1step=ratio(t["eO1_2"], t["O1_2"]) if diag else "",
                d_noise=ratio(t["dn2"], t["O1_2"]) if diag else "",
                eO_over_dnoise=ratio(t["eO1_2"], t["dn2"]) if diag else "",
                bias_1step=ratio(t["b1_2"], t["O1_2"]) / n1 if diag and n1 == n1 and n1 > 0 else "",
                n1=n1 if diag else "",
                mom_mismatch=m.get("mom_mismatch", ""), basis_mismatch=m.get("basis_mismatch", ""),
                sec_hook=m.get("sec_hook", ""), sec_opt=m.get("sec_opt", ""),
            ))
        # per kind, windows of 100 steps
        md += [f"## {lab} ({run}; {nfiles} rank files, steps {steps[0]}-{steps[-1]})", "",
               "| steps | kind | values | bits | e_A | e_G | e_O shadow | e_O 1-step | d_noise | e_O/d_noise |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        win = defaultdict(lambda: defaultdict(float))
        for (s, inst, kind), a in acc.items():
            w = (s - 1) // 100 * 100 + 1
            for kk in (kind, "all"):
                b = win[(w, kk)]
                b["bits"] += a["bits"]
                b["bvalues"] += a["values"]
                b["eA2"] += a["eA2"]
                b["A2"] += a["A2"]
                if inst == 0:
                    for k in ("values", "eG2", "G2", "eO2", "O2", "eO1_2", "O1_2", "dn2"):
                        b[k] += a[k]
        for (w, kind) in sorted(win, key=lambda x: (x[0], x[1] != "all", x[1])):
            b = win[(w, kind)]
            row = dict(run=lab, steps=f"{w}-{w + 99}", kind=kind, values=int(b["values"] / max(1, len({s for s, _, _ in acc if (s - 1) // 100 * 100 + 1 == w}))),
                       bits=b["bits"] / max(b["bvalues"], 1), e_A=ratio(b["eA2"], b["A2"]), e_G=ratio(b["eG2"], b["G2"]),
                       e_O_shadow=ratio(b["eO2"], b["O2"]), e_O_1step=ratio(b["eO1_2"], b["O1_2"]),
                       d_noise=ratio(b["dn2"], b["O1_2"]), eO_over_dnoise=ratio(b["eO1_2"], b["dn2"]))
            kind_rows.append(row)
            md.append(f"| {row['steps']} | {kind} | {row['values']} | {row['bits']:.3f} | {row['e_A']:.3f} | {row['e_G']:.3f} | "
                      f"{row['e_O_shadow']:.3f} | {row['e_O_1step']:.3f} | {row['d_noise']:.3f} | {row['eO_over_dnoise']:.3f} |")
        md.append("")
    for name, rows in (("inloop_steps.csv", step_rows), ("inloop_kinds.csv", kind_rows)):
        if rows:
            with open(os.path.join(out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    with open(os.path.join(out, "inloop.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {out}/inloop_steps.csv ({len(step_rows)} rows), inloop_kinds.csv ({len(kind_rows)}), inloop.md")


if __name__ == "__main__":
    main()
