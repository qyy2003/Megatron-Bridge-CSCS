#!/usr/bin/env python3
"""G5a controls: per-step checks against 5566130 (lr ratio, step-1 equality, skipped / nan), train loss per 100 steps
and difference to 3e-4, validation at 500 / 1,000, loss and cumulative lr at given steps. Job logs only.
    python3.11 -B g5a_ctl.py LABEL=JOB:RATIO ... [--at LABEL=STEP,...]"""
import glob, re, sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?learning rate: ([0-9.E+-]+) \|.*?lm loss: ([0-9.E+-]+) \| "
                r"mtp_1 loss: ([0-9.E+-]+).*?grad norm: ([0-9.]+).*?skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def parse(job):
    f = glob.glob(f"{REPO}/logs/*-{job}.log")[0]
    it, val = {}, {}
    for line in open(f, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = m.groups()[1:]
        m = VAL.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
    return it, val


argv = sys.argv[1:sys.argv.index("--at")] if "--at" in sys.argv else sys.argv[1:]
runs = [a for a in argv if "=" in a]
at = {}
if "--at" in sys.argv:
    for x in sys.argv[sys.argv.index("--at") + 1].split(","):
        k, v = x.split("="); at[k] = int(v)
ref, rval = parse(5566130)
data = {}
for r in runs:
    lab, rest = r.split("=")
    job, ratio = rest.split(":")
    it, val = parse(job)
    data[lab] = (it, val)
    steps = sorted(it)
    bad = [s for s in steps if abs(float(it[s][0]) / float(ref[s][0]) - float(ratio)) > 1e-6 * float(ratio)]
    w = [s for s in steps if s <= 500]
    badw = [s for s in w if float(it[s][0]) != float(ratio) * float(ref[s][0])]
    eq = [s for s in steps if it[s][1:3] == ref[s][1:3]]
    print(f"{lab} job {job}: steps {steps[0]}-{steps[-1]} ({len(steps)}); max skipped {max(int(it[s][4]) for s in steps)}, "
          f"max nan {max(int(it[s][5]) for s in steps)}; lr/ref = {ratio} within 1e-6 rel at all steps: {not bad} "
          f"(off: {bad[:5]}); printed lr exactly ratio x ref in 1-500: {not badw} (off: {badw[:5]}); "
          f"lr at 500 / 501 / 1000: {it[500][0]} / {it[501][0]} / {it[1000][0]} (ref {ref[500][0]} / {ref[1000][0]}); "
          f"lm and mtp equal to 5566130 at steps: {eq[:6]}")
print()
labs = [r.split("=")[0] for r in runs]
print("| steps | 3e-4 (5566130) | " + " | ".join(f"{l} | {l} - 3e-4" for l in labs) + " |")
print("|---|---|" + "---|---|" * len(labs))
for b in range(10):
    lo, hi = b * 100 + 1, b * 100 + 100
    m0 = sum(float(ref[s][1]) for s in range(lo, hi + 1)) / 100
    cells = []
    for l in labs:
        it = data[l][0]
        m = sum(float(it[s][1]) for s in range(lo, hi + 1)) / 100
        cells += [f"{m:.4f}", f"{m - m0:+.4f}"]
    print(f"| {lo}-{hi} | {m0:.4f} | " + " | ".join(cells) + " |")
for v in (500, 1000):
    cells = []
    for l in labs:
        x = data[l][1].get(v)
        cells += [f"{x:.4f}", f"{x - rval[v]:+.4f}"]
    print(f"| validation at {v} | {rval[v]:.4f} | " + " | ".join(cells) + " |")
print()
for l, s in at.items():
    it = ref if l == "3e-4" else data[l][0]
    cum = sum(float(it[k][0]) for k in range(1, s + 1))
    lo = sum(float(it[k][1]) for k in range(max(1, s - 2), s + 3)) / 5
    print(f"{l} at step {s}: lr {float(it[s][0]):.3e}, cumulative lr (sum 1..{s}) {cum:.4e}, lm loss {float(it[s][1]):.4f} "
          f"(5-step mean {lo:.4f}), grad norm {it[s][3]}")
