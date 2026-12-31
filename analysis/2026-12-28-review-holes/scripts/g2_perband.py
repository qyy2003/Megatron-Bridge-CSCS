#!/usr/bin/env python3
"""Brief G2.3: per-band error of the Muon input, |dN_b| / |N_b| per rank bin, from the in-loop xdc_nb CSVs (standard
library, login node):

    python3.11 analysis/2026-12-28-review-holes/scripts/g2_perband.py [--win 502-550,551-600] [--kinds] [--out FILE] \\
        LABEL=JOBID_or_RUN_DIR [LABEL=...]

e.g. S=<job of launch_g_code.sh S-pb> SB=<SB-pb> B1.4=<B1.4-pb>. A JOBID is resolved through
logs/*-<JOBID>.sbatch (RUN_DIR=...); the CSVs are <run>/logs/xdc_codec/xdc_nb_r<rank>.csv (written by the module with
XDC_CODEC_BINS_EVERY, every K-th coded step; NB_FIELDS: step, instance, kind, bin, values, dN2, N2, dG2, G2, additive
over parts and ranks). Per run and window of steps (inclusive): |dN_b| / |N_b| = sqrt(sum dN2 / sum N2) over all rows of
the window (all ranks, part kinds and logged steps), the same for the applied gradient (|dG_b| / |G_b|), and the share
of the summed |dN|^2 per bin. Instance 1 holds the same matrices as instance 0 (both datacenters keep the whole model and
apply the same decoded sum), so the sums use instance 0; the script checks that instance 1 gives the same ratios.
Reference rows: two-clock summary S.5 (analysis/2026-12-22-codec-two-clock/README.md, window 1000, open-loop replay of
recorded gradients): R0 = B:1.41 + EF and A1 E:a2. The in-loop numbers are measured against the module's shadow momentum
(exact gradients with the run's clip factor), not along the control's recorded gradients.
--kinds adds one table per part kind (fc1, fc2, qkv parts, ...). --selftest checks the arithmetic on a synthetic CSV."""

import csv
import glob
import math
import os
import sys
import tempfile
from collections import defaultdict

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
NB = len(BINS)
S5 = {  # two-clock summary S.5, window 1000, |dN_b| / |N_b| (README table "Where the two-clock error sits")
    "S.5 R0 = B:1.41 + EF (open loop)": (0.180, 0.271, 0.368, 0.395, 0.425, 0.473, 0.573, 0.785),
    "S.5 A1 E:a2 + EF (open loop)": (0.034, 0.210, 0.443, 0.649, 0.883, 1.216, 1.715, 2.546),
}


def run_dir(spec):
    if os.path.isdir(spec):
        return spec
    f = [p for p in glob.glob(f"{REPO}/logs/*-{spec}.sbatch")]
    if len(f) != 1:
        sys.exit(f"{spec}: expected one logs/*-{spec}.sbatch, found {len(f)}")
    for line in open(f[0]):
        if line.startswith("RUN_DIR="):
            return line.strip().split("=", 1)[1].strip("'\"")
    sys.exit(f"{spec}: no RUN_DIR in {f[0]}")


def read_rows(rd):
    files = sorted(glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_nb_r*.csv")))
    rows = []
    for f in files:
        rows += list(csv.DictReader(open(f)))
    return rows, len(files)


def sums(rows, lo, hi, inst, kind=None):
    """bin -> [dN2, N2, dG2, G2] summed over the rows of steps lo..hi of one instance (and kind)."""
    s = defaultdict(lambda: [0.0] * 4)
    steps = set()
    for r in rows:
        st = int(r["step"])
        if not lo <= st <= hi or int(r["instance"]) != inst or (kind is not None and r["kind"] != kind):
            continue
        steps.add(st)
        b = int(r["bin"])
        for i, k in enumerate(("dN2", "N2", "dG2", "G2")):
            s[b][i] += float(r[k])
    return s, sorted(steps)


def ratio(a, b):
    return math.sqrt(a / b) if b > 0 else float("nan")


def fmt(v):
    return "-" if v != v else f"{v:.3f}"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main(argv):
    wins, kinds, out = [(502, 550), (551, 600)], False, None
    args = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--win":
            wins = [tuple(int(x) for x in w.split("-")) for w in argv[i + 1].split(",")]
            i += 2
            continue
        if a == "--kinds":
            kinds = True
        elif a == "--out":
            out = argv[i + 1]
            i += 1
        elif a == "--selftest":
            return selftest()
        else:
            args.append(a)
        i += 1
    if not args:
        sys.exit(__doc__)
    md = ["# Per-band error of the Muon input, |dN_b| / |N_b| (brief G2.3)", ""]
    tabN, tabG, tabS, notes = [], [], [], []
    for spec in args:
        label, _, src = spec.partition("=")
        rd = run_dir(src)
        rows, nf = read_rows(rd)
        if not rows:
            notes.append(f"{label}: no xdc_nb rows in {rd}")
            continue
        for lo, hi in wins:
            s0, st0 = sums(rows, lo, hi, 0)
            s1, st1 = sums(rows, lo, hi, 1)
            rN = [ratio(s0[b][0], s0[b][1]) for b in range(NB)]
            rN1 = [ratio(s1[b][0], s1[b][1]) for b in range(NB)]
            dev = max((abs(x - y) / x for x, y in zip(rN, rN1) if x == x and y == y and x > 0), default=float("nan"))
            tot = sum(s0[b][0] for b in range(NB))
            w = f"{lo}-{hi}"
            tabN.append([label, w, len(st0)] + [fmt(v) for v in rN] + [fmt(ratio(tot, sum(s0[b][1] for b in range(NB))))])
            tabG.append([label, w, len(st0)] + [fmt(ratio(s0[b][2], s0[b][3])) for b in range(NB)])
            tabS.append([label, w] + [fmt(s0[b][0] / tot if tot > 0 else float("nan")) for b in range(NB)])
            notes.append(f"{label} {w}: {nf} CSV files, logged steps {st0}; instance 1 ratios within {dev:.1e} of instance 0's")
            if kinds:
                ks = sorted({r["kind"] for r in rows})
                kt = []
                for k in ks:
                    sk, _ = sums(rows, lo, hi, 0, k)
                    kt.append([k] + [fmt(ratio(sk[b][0], sk[b][1])) for b in range(NB)])
                md += [f"**{label}, steps {w}, per kind: |dN_b| / |N_b|**", "", table(["kind"] + list(BINS), kt), ""]
    for name, v in S5.items():
        tabN.append([name, "1000 (replay)", "-"] + [fmt(x) for x in v] + ["-"])
    md += ["**|dN_b| / |N_b| per rank bin (in the basis of the shadow's N*; all kinds)**", "",
           table(["run", "steps", "logged", *BINS, "all"], tabN), "",
           "**|dG_b| / |G_b| (applied gradient against c G)**", "", table(["run", "steps", "logged", *BINS], tabG), "",
           "**share of the summed |dN|^2 per bin**", "", table(["run", "steps", *BINS], tabS), ""]
    md += ["Notes:", ""] + [f"- {n}" for n in notes]
    text = "\n".join(md) + "\n"
    if out:
        open(out, "w").write(text)
    print(text)


def selftest():
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "logs", "xdc_codec"))
    f = os.path.join(d, "logs", "xdc_codec", "xdc_nb_r000.csv")
    with open(f, "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["step", "instance", "kind", "bin", "values", "dN2", "N2", "dG2", "G2"])
        for st in (502, 512, 552):
            for inst in (0, 1):
                for kind in ("fc1", "fc2"):
                    for b in range(NB):
                        w.writerow([st, inst, kind, b, 10, (b + 1) * 1.0, 4.0 * (b + 1), 2.0, 8.0])
    rows, _ = read_rows(d)
    s, st = sums(rows, 502, 550, 0)
    ok = st == [502, 512] and all(abs(ratio(s[b][0], s[b][1]) - 0.5) < 1e-12 for b in range(NB))
    s, st = sums(rows, 551, 600, 1, "fc1")
    ok &= st == [552] and abs(s[3][0] - 4.0) < 1e-12 and abs(ratio(s[0][2], s[0][3]) - 0.5) < 1e-12
    print("selftest", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
