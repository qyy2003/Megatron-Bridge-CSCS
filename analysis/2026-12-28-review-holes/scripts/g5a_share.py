#!/usr/bin/env python3
"""G5a top-1% share: energy shares of the exact gradient per group of rank bins of the shadow N*'s basis (xdc_nb G2;
T = bins 0-1 top 1%, U = 2-4, M = 5-6, L = 7, the band-noise groups) over a step window, plus the run checks against
its control (first-step lm gap, lr equal, skipped / nan, e_A, mismatch rows, tracebacks). Standard library.
    python3.11 -B g5a_share.py LABEL=JOB:CTLJOB ... [--win 501-600,551-600]"""
import csv, glob, math, os, re, sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?learning rate: ([0-9.E+-]+) \|.*?lm loss: ([0-9.E+-]+) \|"
                r".*?skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
XL = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+), e_A ([0-9.]+), e_G ([0-9.]+)")
GROUPS = (("T", (0, 1)), ("U", (2, 3, 4)), ("M", (5, 6)), ("L", (7,)))


def log_of(job):
    return glob.glob(f"{REPO}/logs/*-{job}.log")[0]


def parse(job):
    it, xl, tb = {}, {}, 0
    for line in open(log_of(job), errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = m.groups()[1:]
        m = XL.search(line)
        if m and int(m.group(1)) not in xl:
            xl[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        tb += "Traceback" in line
    return it, xl, tb


def rundir(job):
    b = os.path.basename(log_of(job))
    return os.path.join(RUNS, b[len("mbcscs-"):-len(f"-{job}.log")])


wins = [(int(a), int(b)) for a, b in (w.split("-") for w in
        (sys.argv[sys.argv.index("--win") + 1] if "--win" in sys.argv else "501-600,551-600").split(","))]
args = [a for a in sys.argv[1:] if "=" in a]
rows = []
for a in args:
    lab, rest = a.split("="); job, ctl = rest.split(":")
    it, xl, tb = parse(job); cit, _, _ = parse(ctl)
    st = sorted(it)
    lr_eq = all(it[s][0] == cit[s][0] for s in st if s in cit)
    g = [float(it[s][1]) - float(cit[s][1]) for s in st if s in cit]
    eA = max((v[1] for v in xl.values()), default=float("nan"))
    bits = max((v[0] for v in xl.values()), default=float("nan"))
    mm = nrow = 0
    for f in glob.glob(rundir(job) + "/logs/xdc_codec/xdc_r*.csv"):
        for r in csv.DictReader(open(f)):
            if r["mom_mismatch"] in ("", "nan"):
                continue
            nrow += 1
            mm += float(r["mom_mismatch"]) != 0 or float(r["basis_mismatch"]) != 0
    print(f"{lab} ({job} vs {ctl}): steps {st[0]}-{st[-1]} ({len(st)}); first-step lm gap {g[0]:+.6f}; lr equal at every "
          f"step {lr_eq}; max skipped {max(int(it[s][2]) for s in st)}, nan {max(int(it[s][3]) for s in st)}; coded steps "
          f"{len(xl)}, max e_A {eA:.4f}, max bits/value {bits:.3f}; mismatch rows {mm} of {nrow}; tracebacks {tb}; "
          f"gap 502-600 mean {sum(g[1:]) / len(g[1:]):+.5f}, max |gap| {max(abs(x) for x in g[1:]):.5f}")
    S = {}
    for f in glob.glob(rundir(job) + "/logs/xdc_codec/xdc_nb_r*.csv"):
        for r in csv.DictReader(open(f)):
            k = (int(r["step"]), int(r["bin"]))
            S[k] = [x + float(r[c]) for x, c in zip(S.get(k, [0.0, 0.0]), ("G2", "N2"))]
    for lo, hi in wins:
        ss = sorted({s for s, _ in S if lo <= s <= hi})
        tot = [sum(S[(s, b)][i] for s in ss for b in range(8)) for i in (0, 1)]
        sh = [[sum(S[(s, b)][i] for s in ss for b in bins) / tot[i] for _, bins in GROUPS] for i in (0, 1)]
        rows.append((lab, f"{lo}-{hi}", len(ss), sh[0], sh[1]))
print("\n| run | steps (sampled) | G share T / U / M / L | N* share T / U / M / L |\n|---|---|---|---|")
for lab, w, n, g, nn in rows:
    print(f"| {lab} | {w} ({n}) | " + " / ".join(f"{x:.3f}" for x in g) + " | " + " / ".join(f"{x:.3f}" for x in nn) + " |")
