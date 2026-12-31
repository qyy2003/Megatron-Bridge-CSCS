#!/usr/bin/env python3
"""|G|^2 of the exact gradient (Muon matrices, instance 0) per block: codec run from its xdc_r*.csv G2 column, the
control from its gradient recorder (seed_table.LagRecord / lag_block "G2"; same units, 101 matrices, memory G0 check).
    python3.11 -B g5c_g2.py CTLJOB:LAGJOB LABEL=JOB ..."""
import csv, glob, os, sys
REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
sys.path.insert(0, REPO + "/analysis/2026-12-24-horizon-seeds/scripts")
import seed_table as st
blocks = [(a, a + 19) for a in range(1, 200, 20)] + [(a, a + 99) for a in range(1, 1000, 100)]
ctl, lag = sys.argv[1].split(":")
rec = st.LagRecord(st.run_dir_of(st.job_log(int(lag))))
cg = {b: st.lag_block(rec, max(b[0], 3), b[1])["G2"] for b in blocks}
runs = {}
for a in sys.argv[2:]:
    lab, job = a.split("=")
    rd = st.run_dir_of(st.job_log(int(job)))
    g = {}
    for f in glob.glob(rd + "/logs/xdc_codec/xdc_r*.csv"):
        for r in csv.DictReader(open(f)):
            if r["instance"] == "0":
                s = int(r["step"]); g[s] = g.get(s, 0.0) + float(r["G2"])
    runs[lab] = g
print("| steps | ctl |G|^2 (" + lag + ") | " + " | ".join(f"{l} |G|^2 | {l} / ctl" for l in runs) + " |")
print("|---|---|" + "---|---|" * len(runs))
for b in blocks:
    cells = []
    for l, g in runs.items():
        ss = [s for s in range(max(b[0], 3), b[1] + 1) if s in g]
        m = sum(g[s] for s in ss) / len(ss) if ss else float("nan")
        cells += [f"{m:.3e}", f"{m / cg[b]:.3f}"]
    print(f"| {b[0]}-{b[1]} | {cg[b]:.3e} | " + " | ".join(cells) + " |")
