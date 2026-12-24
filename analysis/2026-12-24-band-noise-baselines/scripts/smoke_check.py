"""Checks of a 15-step smoke (or any run from 5566130's step 500) against the control 5566130 (brief B).

    python3.11 analysis/2026-12-24-band-noise-baselines/scripts/smoke_check.py <job log> [<job log> ...]

Per run: paired lm-loss gap against the control on the same batches at every logged step (and the mean over
502-515 / 506-515 for a smoke), whether the gap at the first step is exactly 0 (lm and mtp loss to every printed
digit), skipped / nan iterations, and from the codec (if any): bits/value per step from the job log, the
injected lambda (scheme N), mom_mismatch / basis_mismatch from <run>/logs/xdc_codec/xdc_r*.csv (non-nan rows)."""
import csv
import glob
import math
import os
import re
import sys

LOGS = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs"
CTL = os.path.join(LOGS, "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log")
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+).*?"
                r"number of skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
XDC = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+)(.*)")


def parse(path):
    it, xdc = {}, {}
    for line in open(path, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = (m.group(2), m.group(3), int(m.group(4)), int(m.group(5)))
            continue
        m = XDC.search(line)
        if m:
            lam = re.search(r"injected lambda ([0-9.na]+)", m.group(3))
            send = re.search(r"send (\d)", m.group(3))
            xdc[int(m.group(1))] = (float(m.group(2)), float(lam.group(1)) if lam else None, int(send.group(1)) if send else None)
    return it, xdc


def flags(run_dir):
    out = {"mom_mismatch": [], "basis_mismatch": []}
    for p in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv"))):
        for r in csv.DictReader(open(p)):
            for k in out:
                if r.get(k) not in (None, "", "nan"):
                    out[k].append(float(r[k]))
    return out


ctl, _ = parse(CTL)
for path in sys.argv[1:]:
    it, xdc = parse(path)
    name = os.path.basename(path)
    run = re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", name)
    print(f"## {name}")
    if not it:
        print("no training step logged\n")
        continue
    steps = sorted(it)
    first = steps[0]
    gaps = {s: float(it[s][0]) - float(ctl[s][0]) for s in steps if s in ctl}
    exact = it[first][0] == ctl[first][0] and it[first][1] == ctl[first][1]
    skipped = max(v[2] for v in it.values())
    nans = max(v[3] for v in it.values())
    print(f"steps {first}-{steps[-1]} ({len(steps)}); gap at {first}: {gaps.get(first, float('nan')):+.6f} "
          f"(lm {it[first][0]} / mtp {it[first][1]} vs control {ctl[first][0]} / {ctl[first][1]}: "
          f"{'EXACT' if exact else 'DIFFERENT'}); skipped iterations {skipped}, nan iterations {nans}")
    print("| step | lm loss | control | gap | bits/value | injected lambda | send |")
    print("|---|---|---|---|---|---|---|")
    for s in steps:
        b = xdc.get(s, (None, None, None))
        print(f"| {s} | {float(it[s][0]):.6f} | {float(ctl[s][0]):.6f} | {gaps[s]:+.4f} | "
              f"{'' if b[0] is None else f'{b[0]:.3f}'} | {'' if b[1] is None else f'{b[1]:.4f}'} | {'' if b[2] is None else b[2]} |")
    for a, z in ((502, 515), (506, 515)):
        g = [gaps[s] for s in range(a, z + 1) if s in gaps]
        if g:
            print(f"mean gap {a}-{z}: {sum(g) / len(g):+.4f} ({len(g)} steps)")
    if xdc:
        bv = [xdc[s][0] for s in sorted(xdc) if s >= 506]
        print(f"mean bits/value over the logged codec steps >= 506: {sum(bv) / max(len(bv), 1):.3f}")
    fl = flags(os.path.join(RUNS, run))
    for k, v in fl.items():
        if v:
            print(f"{k}: {len(v)} non-nan rows, all 0: {all(x == 0 for x in v)}")
    print()
