#!/usr/bin/env python3
"""Per-step paired train lm-loss gaps of the finished link screens against the reference B:1.4 + EF (5598743).

    python3.11 -B analysis/2026-12-25-adaptive-link-codec/scripts/screen_trace.py ID=JOB[:TAG] [...]

TAG: a substring of the log name, needed for a run inside a packed job (all its runs share the job id).

TO=<last step> BLOCK=<n> in the environment: range 501..TO (default 600) and block length (default 10), for the 8-node
`-fast8` runs (501-881). From the repository root. Prints, per step 501-TO: reference minus control (5566130), then run minus reference
for every run, and the same as 10-step block means.
"""
import glob
import os
import sys

sys.dont_write_bytecode = True
sys.path.append("analysis/2026-12-09-xdc-gradient-codec/scripts")
from inloop_gap import parse  # noqa: E402

L = "logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1"
ref = parse([L + "-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log"])
ctl = parse([L + "-gdp2-max1000-ppmon-5566130.log"])
runs = {}
for arg in sys.argv[1:]:
    name, job = arg.split("=")
    job, _, tag = job.partition(":")
    logs = [f for f in glob.glob(f"logs/*-{job}.log") if tag in f and "mbcscs-pack" not in f]
    assert len(logs) == 1, (arg, logs)
    runs[name] = parse(logs)
TO = int(os.environ.get("TO", "600"))
BLOCK = int(os.environ.get("BLOCK", "10"))
steps = [s for s in range(501, TO + 1) if s in ref and s in ctl]
nan = float("nan")
print("step  ref-ctl  " + "  ".join(f"{n}-ref" for n in runs))
for s in steps:
    row = [ref[s] - ctl[s]] + [r[s] - ref[s] if s in r else nan for r in runs.values()]
    print(s, "  ".join(f"{x:+.4f}" for x in row))
print(f"{BLOCK}-step block means")
for a in range(501, TO + 1, BLOCK):
    ss = [s for s in steps if a <= s < a + BLOCK]
    if not ss:
        continue
    row = [sum(ref[s] - ctl[s] for s in ss) / len(ss)]
    for r in runs.values():
        tt = [s for s in ss if s in r]
        row.append(sum(r[s] - ref[s] for s in tt) / len(tt) if tt else nan)
    print(a, "  ".join(f"{x:+.4f}" for x in row))
