"""The two 0.8B B3 smokes against the plain B:1.4 + EF run 5598743 (steps 501-515), brief B / lead's 2026-12-24 request:

    python3.11 analysis/2026-12-24-band-noise-baselines/scripts/acct_smokes.py <acct job log> <lean job log>

Loss per step against 5598743 (and the control 5566130), step time, peak memory (Megatron's 'memory (GB)' lines, max over
ranks of mem-max-allocated), codec memory line, CSV columns that are nan in the lean run, and for the accounting run the
per-bin table (bins CSV summed over ranks, kinds and steps) and the arithmetic coder's rows."""
import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

LOGS = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
REF = os.path.join(LOGS, "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log")
CTL = os.path.join(LOGS, "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log")
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?\| lm loss: ([0-9.E+-]+)")
MEM = re.compile(r"\(after (\d+) iterations\) memory \(GB\).*?mem-max-allocated-gigabytes: ([0-9.]+)")
CODEC_MEM = re.compile(r"codec memory ([0-9.]+) GiB here, max over ranks ([0-9.]+) GiB")
BITS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")


def parse(path):
    it, mem, cm = {}, defaultdict(float), None
    for line in open(path, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        m = MEM.search(line)
        if m:
            mem[int(m.group(1))] = max(mem[int(m.group(1))], float(m.group(2)))
        m = CODEC_MEM.search(line)
        if m:
            cm = float(m.group(2))
    return it, mem, cm


def run_dir(path):
    return os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(path)))


ref, refmem, refcm = parse(REF)
ctl, _, _ = parse(CTL)
for path in sys.argv[1:]:
    it, mem, cm = parse(path)
    print(f"## {os.path.basename(path)}")
    steps = [s for s in range(501, 516) if s in it]
    d = [abs(it[s][1] - ref[s][1]) for s in steps]
    print(f"steps {steps[0]}-{steps[-1]}; |lm loss - 5598743| max {max(d):.2e}, mean {sum(d) / len(d):.2e}; at 501 {it[501][1] - ref[501][1]:+.1e}")
    print("per step (this - 5598743): " + " ".join(f"{s}:{it[s][1] - ref[s][1]:+.1e}" for s in steps))
    st = [it[s][0] / 1000 for s in steps if s >= 503 and s != 504]  # 501: start-up; 504: the monitor's / batch step spike
    rt = [ref[s][0] / 1000 for s in steps if s >= 503 and s != 504]
    print(f"step time over 503-515 without 504: {sum(st) / len(st):.2f} s (5598743: {sum(rt) / len(rt):.2f} s); "
          f"per step: " + " ".join(f"{it[s][0] / 1000:.2f}" for s in steps))
    print(f"peak memory (max over ranks of mem-max-allocated, GB): " + ", ".join(f"{s}: {v:.2f}" for s, v in sorted(mem.items()))
          + f"; 5598743: " + ", ".join(f"{s}: {v:.2f}" for s, v in sorted(refmem.items())))
    print(f"codec memory (max over ranks): {cm} GiB (5598743: {refcm} GiB)")
    rd = run_dir(path)
    rows = []
    for p in sorted(glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_r[0-9]*.csv"))):
        rows += list(csv.DictReader(open(p)))
    if rows:
        cols = [c for c in rows[0] if all(r[c] in ("nan", "") for r in rows)]
        print(f"main CSV: {len(rows)} rows; columns nan in every row: {cols}")
        fl = [float(r["mom_mismatch"]) for r in rows if r["mom_mismatch"] not in ("nan", "")]
        fb = [float(r["basis_mismatch"]) for r in rows if r["basis_mismatch"] not in ("nan", "")]
        bits = sum(float(r["bits"]) for r in rows if int(r["step"]) >= 506) / max(sum(float(r["values"]) for r in rows if int(r["step"]) >= 506), 1)
        print(f"mom_mismatch {len(fl)} rows all 0: {all(x == 0 for x in fl)}; basis_mismatch {len(fb)} rows all 0: {all(x == 0 for x in fb)}; "
              f"bits/value 506-515 {bits:.4f}")
    brows = []
    for p in sorted(glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_bins_r*.csv"))):
        brows += list(csv.DictReader(open(p)))
    if brows:
        T = defaultdict(lambda: defaultdict(float))
        for r in brows:
            b = int(r["bin"])
            for k in ("values", "bits", "ent", "used", "entc", "usedc", "sig2", "nu2n", "capped", "gain_n", "step2_n"):
                T[b][k] += float(r[k])
        print(f"bins CSV: {len(brows)} rows, steps {sorted({int(r['step']) for r in brows})}")
        print("| bin | values | bits/value as counted | marginal entropy | conditional on dither | saving | extra tables (bits/value) | noise share | cap share | mean gain |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        tot = defaultdict(float)
        for b in range(8):
            t = T[b]
            v = t["values"]
            for k in t:
                tot[k] += t[k]
            print(f"| {BITS[b]} | {v:.3g} | {t['bits'] / v:.4f} | {t['ent'] / v:.4f} | {t['entc'] / v:.4f} | {(t['ent'] - t['entc']) / v:.4f} | "
                  f"{16 * (t['usedc'] - t['used']) / v:.6f} | {t['nu2n'] / t['sig2']:.3f} | {t['capped'] / v:.3f} | {t['gain_n'] / v:.3f} |")
        v = tot["values"]
        print(f"| all | {v:.3g} | {tot['bits'] / v:.4f} | {tot['ent'] / v:.4f} | {tot['entc'] / v:.4f} | {(tot['ent'] - tot['entc']) / v:.4f} | "
              f"{16 * (tot['usedc'] - tot['used']) / v:.6f} | {tot['nu2n'] / tot['sig2']:.3f} | {tot['capped'] / v:.3f} | {tot['gain_n'] / v:.3f} |")
    rc = []
    for p in sorted(glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_rc_r*.csv"))):
        rc += list(csv.DictReader(open(p)))
    if rc:
        over = [(float(r["rc_bits"]) - float(r["ent_bits"])) for r in rc]
        rel = [o / float(r["ent_bits"]) for o, r in zip(over, rc)]
        print(f"coder: {len(rc)} rows ({sorted({r['kind'] for r in rc})}, {sorted({int(r['values']) for r in rc})} symbols); "
              f"stream - entropy term: {min(over):.0f} .. {max(over):.0f} bits (relative {min(rel):.1e} .. {max(rel):.1e}); "
              f"tables {sum(float(r['table_bits']) for r in rc) / len(rc):.0f} bits / call; {sum(float(r['sec']) for r in rc) / len(rc):.2f} s / call")
    print()
