"""Check a smoke job of the ping-pong monitor against a reference job log (standard library only).

    python3 smoke_check.py --log logs/<smoke job>.log --ref logs/<reference job>.log \
        [--netlog <run>/netlogs/job_<id>/steps] [--steady 5:10]

Prints per step: LM loss of the smoke and of the reference, their difference, the step times; the
median step time over --steady for both; the adapter's lines ("[spectral-adapt] ...": adapters
created, bytes held and seconds per step, maximum over ranks per reported step); the lowest free HBM
of any GPU (netlog step records, key gpu_hbm_min_free, printed in GB and GiB; records written before
the 2026-12-08 unit fix lack host_mem_unit and hold KiB / 1e6, converted × 1.024) and the largest
"mem-max-allocated" / "mem-reserved" of the job log.
"""
import argparse
import glob
import json
import os
import re
import statistics
from collections import defaultdict

ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+) \|.*?lm loss: ([0-9.Ee+-]+) \|"
                  r"(?:.*?grad norm: ([0-9.]+) \|)?")
ADAPT = re.compile(r"\[spectral-adapt\] rank (\d+) step (\d+) \(process step (\d+), every (\d+)\): holds ([0-9.]+) GB "
                   r"\(([0-9.]+) directions \+ ([0-9.]+) updates\) for (\d+) of (\d+) parts; ([0-9.]+) s in the adapter this step "
                   r"\((\d+) armed, (\d+) scored\)")
CREATED = re.compile(r"\[spectral-adapt\] rank (\d+): adapter created")
MEM = re.compile(r"mem-reserved-gigabytes: ([0-9.]+) \| mem-max-allocated-gigabytes: ([0-9.]+)")


def iters(path):
    out = {}
    for line in open(path, errors="replace"):
        m = ITER.search(line)
        if m:
            out[int(m.group(1))] = (float(m.group(2)) / 1e3, float(m.group(3)), float(m.group(4)) if m.group(4) else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--netlog", default="")
    ap.add_argument("--steady", default="5:10")
    args = ap.parse_args()
    a, r = iters(args.log), iters(args.ref)
    print(f"{'step':>4s} {'loss':>10s} {'ref loss':>10s} {'diff':>9s} {'gnorm':>7s} {'ref gn':>7s} {'time s':>7s} {'ref s':>7s}")
    worst = 0.0
    for s in sorted(a):
        t, loss, gn = a[s]
        rt, rl, rg = r.get(s, (float("nan"), float("nan"), None))
        worst = max(worst, abs(loss - rl)) if s in r else worst
        print(f"{s:4d} {loss:10.5f} {rl:10.5f} {loss - rl:+9.5f} {gn or float('nan'):7.3f} {rg or float('nan'):7.3f} {t:7.2f} {rt:7.2f}")
    lo, hi = (int(x) for x in args.steady.split(":"))
    st = [a[s][0] for s in a if lo <= s <= hi]
    rs = [r[s][0] for s in r if lo <= s <= hi]
    print(f"max |loss - ref| over {len([s for s in a if s in r])} steps: {worst:.5f}")
    if st and rs:
        print(f"median step time, steps {lo}-{hi}: {statistics.median(st):.2f} s (ref {statistics.median(rs):.2f} s, "
              f"{100 * (statistics.median(st) / statistics.median(rs) - 1):+.1f}%)")
    created, rep = set(), defaultdict(list)
    ncreated = 0
    mem = []
    for line in open(args.log, errors="replace"):
        m = CREATED.search(line)
        if m:
            ncreated += 1
            created.add(int(m.group(1)))
        m = ADAPT.search(line)
        if m:
            rep[int(m.group(3))].append(m)
        m = MEM.search(line)
        if m:
            mem.append((float(m.group(1)), float(m.group(2))))
    print(f"adapters created: {ncreated} lines for {len(created)} ranks")
    for ps in sorted(rep):
        ms = rep[ps]
        secs = [float(m.group(10)) for m in ms]
        held = [float(m.group(5)) for m in ms]
        print(f"process step {ps} (log step {ms[0].group(2)}, every {ms[0].group(4)}): {len(ms)} ranks; adapter s max "
              f"{max(secs):.3f} mean {statistics.mean(secs):.3f}; held GB max {max(held):.3f} mean {statistics.mean(held):.3f}; "
              f"parts per rank {min(int(m.group(9)) for m in ms)}-{max(int(m.group(9)) for m in ms)}, armed "
              f"{min(int(m.group(11)) for m in ms)}-{max(int(m.group(11)) for m in ms)}, scored "
              f"{min(int(m.group(12)) for m in ms)}-{max(int(m.group(12)) for m in ms)}")
    if mem:
        print(f"job log memory lines: {len(mem)}; max reserved {max(x for x, _ in mem):.2f} GB, max allocated {max(y for _, y in mem):.2f} GB")
    if args.netlog:
        free = []
        for path in glob.glob(os.path.join(args.netlog, "*.jsonl")):
            for line in open(path):
                rec = json.loads(line)
                f = rec.get("host_mem_gb", {}).get("gpu_hbm_min_free")
                if f is not None:
                    # records with host_mem_unit (train/pretrain.py since 2026-12-08) are GB (1e9 B);
                    # older ones are NUMA-node MemFree KiB / 1e6: * 1.024 = GB
                    gb = f if "host_mem_unit" in rec else f * 1.024
                    free.append((gb, rec["iter"], os.path.basename(path), f, "host_mem_unit" in rec))
        if free:
            def units(x):
                gb, raw, new = x[0], x[3], x[4]
                logged = "" if new else f"{raw:.2f} as logged (KiB / 1e6) = "
                return f"{logged}{gb:.2f} GB = {gb * 1e9 / 2**30:.2f} GiB"
            low = min(free)
            late = [x for x in free if x[1] >= lo]
            print(f"lowest free HBM of any GPU: {units(low)} (step {low[1]}, {low[2]})"
                  + (f"; from step {lo} on: {units(min(late))}" if late else ""))


if __name__ == "__main__":
    main()
