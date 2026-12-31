#!/usr/bin/env python3
"""G5c: codec runs from step 1 against the control 5566130 (job logs + xdc_nb CSVs). Standard library.
    python3.11 -B g5c_table.py LABEL=JOB [LABEL=JOB ...]
Per run: steps equal to the control (lm and mtp to every printed digit), max skipped / nan; paired lm-loss gap per 100
steps and per 20 over 1-200; validation gap; per 100 steps the means of the job log's bits/value, e_G, e_O(shadow) and
the grad-norm ratio run / control; from xdc_nb (every K-th coded step, sums over ranks and instances): per group of rank
bins of the shadow N*'s basis (T = bins 0-1 top 1%, U = 2-4 1-10%, M = 5-6 10-50%, L = 7 50-100%, the band-noise groups)
the relative error sqrt(sum dN2 / sum N2) of the coded Muon input, the share of N* energy N2_g / N2 and of the exact
gradient's energy G2_g / G2, per 100 steps (ratio of sums over the block's sampled steps) and per sampled step for 1-100;
e_head(t) = sqrt(dN2_T / N2_T) and the stable-head step = first sampled step from which e_head <= 1.25 x its median over
steps 502-997 at every later sampled step."""
import csv, glob, math, os, re, statistics, sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+).*?grad norm: ([0-9.]+)"
                r".*?skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")
XL = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+), e_A ([0-9.]+), e_G ([0-9.]+), e_O\(shadow\) ([0-9.na]+)")
GROUPS = (("T", (0, 1)), ("U", (2, 3, 4)), ("M", (5, 6)), ("L", (7,)))


def parse(job):
    f = glob.glob(f"{REPO}/logs/*-{job}.log")[0]
    it, val, xl = {}, {}, {}
    for line in open(f, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = (float(m.group(2)), m.group(2), m.group(3), float(m.group(4)), int(m.group(5)), int(m.group(6)))
        m = VAL.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
        m = XL.search(line)
        if m and m.group(1) not in xl:
            xl[int(m.group(1))] = tuple(float(x) for x in m.groups()[1:])
    exp = os.path.basename(f)[len("mbcscs-"):-len(f"-{job}.log")]
    return it, val, xl, os.path.join(RUNS, exp)


def nb(rundir):
    S = {}
    for f in glob.glob(rundir + "/logs/xdc_codec/xdc_nb_r*.csv"):
        for r in csv.DictReader(open(f)):
            k = (int(r["step"]), int(r["bin"]))
            v = [float(r[x]) for x in ("dN2", "N2", "dG2", "G2")]
            S[k] = [a + b for a, b in zip(S.get(k, [0.0] * 4), v)]
    return S


def grp(S, steps, bins, i):
    return sum(S[(s, b)][i] for s in steps for b in bins if (s, b) in S)


ref, rval, _, _ = parse(5566130)
for arg in sys.argv[1:]:
    lab, job = arg.split("=")
    it, val, xl, rd = parse(job)
    steps = sorted(it)
    eq = [s for s in steps if it[s][1:3] == ref[s][1:3]]
    print(f"## {lab} ({job}): steps {steps[0]}-{steps[-1]} ({len(steps)}); max skipped {max(it[s][4] for s in steps)}, "
          f"max nan {max(it[s][5] for s in steps)}; lm and mtp equal to 5566130 at steps {eq[:8]}; codec lines {len(xl)}\n")
    def gap(lo, hi):
        ss = [s for s in range(lo, hi + 1) if s in it]
        return sum(it[s][0] - ref[s][0] for s in ss) / len(ss), len(ss)
    print("| steps | gap | n | bits/value | e_G | e_O(shadow) | grad norm run / ctl |")
    print("|---|---|---|---|---|---|---|")
    for lo, hi in [(a, a + 19) for a in range(1, 200, 20)] + [(a, a + 99) for a in range(1, 1000, 100)]:
        if hi > steps[-1]:
            continue
        g, n = gap(lo, hi)
        x = [xl[s] for s in range(lo, hi + 1) if s in xl]
        bits = sum(v[0] for v in x) / len(x) if x else float("nan")
        eg = sum(v[2] for v in x) / len(x) if x else float("nan")
        eo = [v[3] for v in x if not math.isnan(v[3])]
        eo = sum(eo) / len(eo) if eo else float("nan")
        gn = sum(it[s][3] for s in range(lo, hi + 1)) / sum(ref[s][3] for s in range(lo, hi + 1))
        print(f"| {lo}-{hi} | {g:+.4f} | {n} | {bits:.3f} | {eg:.3f} | {eo:.3f} | {gn:.3f} |")
    for v in (500, 1000):
        if v in val:
            print(f"| validation {v} | {val[v] - rval[v]:+.4f} ({val[v]:.4f} vs {rval[v]:.4f}) | | | | | |")
    S = nb(rd)
    ns = sorted({k[0] for k in S})
    if not ns:
        print("\n(no xdc_nb rows)\n"); continue
    print(f"\nxdc_nb: {len(ns)} sampled steps {ns[0]}..{ns[-1]} (every {ns[1] - ns[0]})\n")
    print("| steps | e_T | e_U | e_M | e_L | N* share T / U / M / L | G share T / U / M / L |")
    print("|---|---|---|---|---|---|---|")
    blocks = [(a, a + 19) for a in range(1, 100, 20)] + [(a, a + 99) for a in range(1, 1000, 100)]
    for lo, hi in blocks:
        ss = [s for s in ns if lo <= s <= hi]
        if not ss:
            continue
        e = [math.sqrt(grp(S, ss, b, 0) / grp(S, ss, b, 1)) for _, b in GROUPS]
        n2 = grp(S, ss, range(8), 1); g2 = grp(S, ss, range(8), 3)
        sh = [grp(S, ss, b, 1) / n2 for _, b in GROUPS]; shg = [grp(S, ss, b, 3) / g2 for _, b in GROUPS]
        print(f"| {lo}-{hi} | " + " | ".join(f"{x:.3f}" for x in e) + " | " + " / ".join(f"{x:.3f}" for x in sh)
              + " | " + " / ".join(f"{x:.3f}" for x in shg) + " |")
    eh = {s: math.sqrt(grp(S, [s], (0, 1), 0) / grp(S, [s], (0, 1), 1)) for s in ns}
    med = statistics.median([eh[s] for s in ns if 502 <= s <= 997])
    thr = 1.25 * med
    stable = None
    for i, s in enumerate(ns):
        if all(eh[t] <= thr for t in ns[i:]):
            stable = s; break
    first = next((s for s in ns if eh[s] <= thr), None)
    last_above = max((s for s in ns if eh[s] > thr), default=None)
    print(f"\ne_head median over 502-997 {med:.3f}, threshold {thr:.3f}; first sampled step below {first}; "
          f"stable head from step {stable} (last sampled step above: {last_above}); "
          f"e_head at 2 / 12 / 22 / 52 / 102 / 202: " + " / ".join(f"{eh[s]:.3f}" for s in (2, 12, 22, 52, 102, 202) if s in eh))
    print("e_head per sampled step 2-152: " + " ".join(f"{s}:{eh[s]:.2f}" for s in ns if s <= 152) + "\n")
