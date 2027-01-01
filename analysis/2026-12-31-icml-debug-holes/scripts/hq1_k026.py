#!/usr/bin/env python3
"""Brief H-Q1 part 1.2: H3-K0.26 (5771668) against H1r (5771346) and 5566130, and H1r against 5566130.

    python3.11 -B analysis/2026-12-31-icml-debug-holes/scripts/hq1_k026.py

Uses run_table.py's parser and statistics unchanged (analysis/2026-12-24-band-noise-baselines/scripts, imported):
paired lm-loss gap per step against the control's log on the same steps; window means over exactly 851-950 and
901-1000 +- Newey-West s.e. (lag 10); slope of the gap over the last 200 logged steps per 100 steps (OLS, NW lag 10);
first-step gap (exact = lm and mtp loss equal to every printed digit); skipped / nan counters; mom_mismatch /
basis_mismatch rows of the codec CSVs; bits/value = mean of the job log's per-step value, and pooled from the codec
CSVs (sum bits / sum values over ranks and steps); e_O(shadow) rms over the coded steps (job log).
"""
import csv
import glob
import math
import os
import sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
sys.path.insert(0, f"{REPO}/analysis/2026-12-24-band-noise-baselines/scripts")
import run_table as rt  # noqa: E402

RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
JOBS = {"5566130": "control 5566130 (2 nodes, Table 1 frame)", "5771346": "H1r (8 nodes)", "5771668": "H3-K0.26 + EF"}
PAIRS = [("5771668", "5566130"), ("5771668", "5771346"), ("5771346", "5566130")]
WINDOWS = [(851, 950), (901, 1000)]


def log_of(job):
    return glob.glob(f"{REPO}/logs/*-{job}.log")[0]


def csv_bits(log):
    run = os.path.join(RUNS, os.path.basename(log)[len("mbcscs-"):].rsplit("-", 1)[0])
    b = v = 0.0
    for p in glob.glob(os.path.join(run, "logs", "xdc_codec", "xdc_r*.csv")):
        for r in csv.DictReader(open(p)):
            try:
                b += float(r["bits"])
                v += float(r["values"])
            except (KeyError, ValueError):
                pass
    return b / v if v else None


def main():
    parsed = {j: rt.parse(log_of(j)) for j in JOBS}
    print("| run | control | steps | gap at 501 | skipped / nan | mismatch rows | bits/value (log · CSV) | e_O rms | "
          "gap 851-950 | gap 901-1000 | slope last 200 (/100 steps) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for run, ctl in PAIRS:
        it, xdc, _ = parsed[run]
        cit = parsed[ctl][0]
        steps = sorted(s for s in it if s in cit)
        gap = {s: float(it[s][0]) - float(cit[s][0]) for s in steps}
        exact = it[steps[0]][0] == cit[steps[0]][0] and it[steps[0]][1] == cit[steps[0]][1]
        wins = []
        for a, z in WINDOWS:
            ss = list(range(a, z + 1))
            wins.append("{:+.4f} ± {:.4f}".format(*rt.block_nw([gap[s] for s in ss])) if all(s in gap for s in ss)
                        else "n/a")
        sl = rt.ols_nw(steps[-200:], [gap[s] for s in steps[-200:]])
        run_dir = os.path.join(RUNS, os.path.basename(log_of(run))[len("mbcscs-"):].rsplit("-", 1)[0])
        n, bad = rt.flags(run_dir)
        cs = sorted(xdc)
        bits = f"{sum(xdc[s][0] for s in cs) / len(cs):.4f} · {csv_bits(log_of(run)):.4f}" if cs else "—"
        eos = [xdc[s][2] for s in cs if xdc[s][2] is not None]
        eo = f"{math.sqrt(sum(e * e for e in eos) / len(eos)):.3f}" if eos else "—"
        print(f"| {JOBS[run]} {run} | {ctl} | {steps[0]}-{steps[-1]} ({len(steps)}) | {gap[steps[0]]:+.6f}"
              f"{' (exact)' if exact else ''} | {max(v[2] for v in it.values())} / {max(v[3] for v in it.values())} | "
              f"{bad} of {n} | {bits} | {eo} | {wins[0]} | {wins[1]} | {sl[0] * 100:+.4f} ± {sl[1] * 100:.4f} |")


main()
