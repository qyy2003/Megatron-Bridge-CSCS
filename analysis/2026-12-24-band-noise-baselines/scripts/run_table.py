#!/usr/bin/env python3
"""Programme runs resumed from a control checkpoint, against that control on the same batches: one markdown table.

    python3.11 analysis/2026-12-24-band-noise-baselines/scripts/run_table.py [--ctl CONTROL_LOG] [--win N] \\
        LABEL=JOBID [LABEL=JOBID ...]

Reads only job logs (logs/*-<JOBID>.log) and the codec CSVs of the run directory. Per run:
- steps logged; gap at the first step (paired lm-loss gap, must be exactly 0: lm and mtp loss equal to every printed
  digit); largest "skipped iterations" / "nan iterations" counter; non-zero mom_mismatch / basis_mismatch rows in
  <run>/logs/xdc_codec/xdc_r*.csv (non-nan rows);
- mean paired gap per window of N steps (default 100) counted from the first step, +- Newey-West s.e. (Bartlett,
  lag 10; `block_nw` of analysis/2026-12-22-codec-two-clock/scripts/inloop_rate_point.py). Only full windows;
- slope of the per-step gap over the last 200 logged steps (OLS), per 100 steps, +- Newey-West s.e. lag 10
  (`ols_nw` of inloop_rerun_check.py); blank below 200 steps;
- bits/value: mean over the coded steps of the per-step "bits/value" of the job log (total over ranks, instances
  and kinds; with two clocks this averages send and non-send steps), over all coded steps and over the last window;
- rms of e_O(shadow) and the mean injected lambda over the coded steps (job log);
- validation lm loss at every evaluation in the log, and its difference to the control's at the same iteration.
The default control is 5566130 (MAX_STEPS 1000). Validation differences only mean something between runs with the
same MAX_STEPS and evaluation history (programme README)."""
import argparse
import csv
import glob
import math
import os
import re

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
CTL = REPO + "/logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log"
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+).*?"
                r"number of skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
XDC = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+)(.*)")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def parse(path):
    it, xdc, val = {}, {}, {}
    for line in open(path, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = (m.group(2), m.group(3), int(m.group(4)), int(m.group(5)))
            continue
        m = XDC.search(line)
        if m:
            lam = re.search(r"injected lambda ([0-9.]+)", m.group(3))
            eo = re.search(r"e_O\(shadow\) ([0-9.]+)", m.group(3))
            xdc[int(m.group(1))] = (float(m.group(2)), float(lam.group(1)) if lam else None,
                                    float(eo.group(1)) if eo else None)
            continue
        m = VAL.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
    return it, xdc, val


def block_nw(x, lag=10):
    n, m = len(x), sum(x) / len(x)
    u = [v - m for v in x]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * sum(u[i] * u[i - L] for i in range(L, n))
    return m, math.sqrt(max(s, 0)) / n


def ols_nw(t, y, lag=10):
    n = len(t)
    tm, ym = sum(t) / n, sum(y) / n
    stt = sum((a - tm) ** 2 for a in t)
    b = sum((a - tm) * (c - ym) for a, c in zip(t, y)) / stt
    a0 = ym - b * tm
    u = [(c - a0 - b * a) * (a - tm) for a, c in zip(t, y)]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * sum(u[i] * u[i - L] for i in range(L, n))
    return b, math.sqrt(max(s, 0)) / stt


def flags(run_dir):
    n = bad = 0
    for p in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv"))):
        for r in csv.DictReader(open(p)):
            for k in ("mom_mismatch", "basis_mismatch"):
                if r.get(k) not in (None, "", "nan"):
                    n += 1
                    try:
                        bad += float(r[k]) != 0
                    except ValueError:
                        bad += 1
    return n, bad


def table_rows(ctl_log, win, specs):
    """-> (rows, nwin): rows = [(label, job, dict or None)] as printed by render (importable: seed_table.py)."""
    ctl, _, cval = parse(ctl_log)
    rows, nwin = [], 0
    for spec in specs:
        label, job = spec.split("=")
        logs = glob.glob(f"{REPO}/logs/*-{job}.log")
        if not logs:
            rows.append((label, job, None))
            continue
        it, xdc, val = parse(logs[0])
        steps = sorted(s for s in it if s in ctl)
        if not steps:
            rows.append((label, job, None))
            continue
        rows.append((label, job, run_row(it, xdc, val, ctl, cval, steps, win, logs[0])))
        nwin = max(nwin, len(rows[-1][2]["wins"]))
    return rows, nwin


def run_row(it, xdc, val, ctl, cval, steps, win, log):
    first, last = steps[0], steps[-1]
    gap = {s: float(it[s][0]) - float(ctl[s][0]) for s in steps}
    exact = it[first][0] == ctl[first][0] and it[first][1] == ctl[first][1]
    wins = []
    for w0 in range(first, last + 1, win):
        ss = [s for s in range(w0, w0 + win)]
        if all(s in gap for s in ss):
            wins.append(block_nw([gap[s] for s in ss]))
    slope = ols_nw(steps[-200:], [gap[s] for s in steps[-200:]]) if len(steps) >= 200 else None
    cs = sorted(xdc)
    lastw = [s for s in cs if s > last - win]
    run_dir = os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(log)))
    return dict(
        first=first, last=last, n=len(steps), g0=gap[first], exact=exact,
        skipped=max(v[2] for v in it.values()), nans=max(v[3] for v in it.values()), flags=flags(run_dir),
        wins=wins, slope=slope,
        bits=sum(xdc[s][0] for s in cs) / len(cs) if cs else None,
        bits_last=sum(xdc[s][0] for s in lastw) / len(lastw) if lastw else None, ncoded=len(cs),
        eo=math.sqrt(sum(xdc[s][2] ** 2 for s in cs if xdc[s][2] is not None) / max(1, sum(xdc[s][2] is not None for s in cs))) if cs else None,
        lam=(lambda v: sum(v) / len(v) if v else None)([xdc[s][1] for s in cs if xdc[s][1] is not None]),
        val={k: (v, v - cval[k] if k in cval else None) for k, v in sorted(val.items())})


def render(rows, nwin, win):
    f0 = next((r[2]["first"] for r in rows if r[2]), 501)
    head = ["run", "job", "steps", "checks"] + [f"gap {f0 + i * win}-{f0 + (i + 1) * win - 1}" for i in range(nwin)] + \
           ["slope last 200 /100 steps", "bits/value (last window)", "e_O shadow rms", "lambda", "validation (vs control)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for label, job, r in rows:
        if r is None:
            print(f"| {label} | {job} | no step logged |" + " |" * (len(head) - 3))
            continue
        n, bad = r["flags"]
        chk = (f"gap at {r['first']} {r['g0']:+.6f} ({'exact' if r['exact'] else 'NOT EXACT'}); skipped {r['skipped']}, nan {r['nans']}; "
               + (f"mismatch rows {bad} of {n}" if n else "no codec CSV flags"))
        cells = [label, job, f"{r['first']}-{r['last']} ({r['n']})", chk]
        cells += [f"{m:+.4f} ± {se:.4f}" for m, se in r["wins"]] + [""] * (nwin - len(r["wins"]))
        cells.append("" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f} ± {100 * r['slope'][1]:.4f}")
        cells.append("" if r["bits"] is None else f"{r['bits']:.3f} ({r['bits_last']:.3f}); {r['ncoded']} coded steps")
        cells.append("" if r["eo"] is None else f"{r['eo']:.3f}")
        cells.append("" if r["lam"] is None else f"{r['lam']:.4f}")
        cells.append("; ".join(f"{k}: {v:.4f}" + ("" if d is None else f" ({d:+.4f})") for k, (v, d) in r["val"].items()))
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctl", default=CTL)
    ap.add_argument("--win", type=int, default=100)
    ap.add_argument("runs", nargs="+", metavar="LABEL=JOBID")
    a = ap.parse_args()
    render(*table_rows(a.ctl, a.win, a.runs), a.win)
