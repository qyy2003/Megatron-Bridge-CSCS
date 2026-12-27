#!/usr/bin/env python3
"""Per-step table of a link-impairment run (brief L1): train lm-loss gap against the control 5566130, bits/value, mean
`send` (delivered bulk share), |acc|/|A| and |drop|/|A| (sqrt of the summed acc2 / drop2 over A2), mismatch flags
(max over the rows that carry them), from the job log and the codec CSVs of all ranks.

    python3.11 analysis/2026-12-25-adaptive-link-codec/scripts/smoke_steps.py <job log> <run dir> [first-last]
"""
import csv
import glob
import math
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-09-xdc-gradient-codec", "scripts"))
from inloop_gap import parse as parse_loss  # noqa: E402

CTL_LOG = "logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log"


def main():
    log, run_dir = sys.argv[1], sys.argv[2]
    lo, hi = (int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "501-515").split("-"))
    run, ctl = parse_loss([log]), parse_loss([CTL_LOG])
    t = defaultdict(lambda: defaultdict(float))
    sends, flags = defaultdict(list), defaultdict(float)
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv"))):
        for r in csv.DictReader(open(path, newline="")):
            try:
                s = int(r["step"])
                for k in ("bits", "values", "A2", "acc2", "drop2"):
                    t[s][k] += float(r.get(k) or 0.0)
            except (TypeError, ValueError):
                continue
            sends[s].append(float(r["send"]))
            for k in ("mom_mismatch", "basis_mismatch"):
                try:
                    x = float(r[k])
                except (TypeError, ValueError):
                    continue
                if x == x:
                    flags[(s, k)] = max(flags[(s, k)], x)
    print("| step | lm loss | gap vs control | bits/value | mean send | \\|acc\\|/\\|A\\| | \\|drop\\|/\\|A\\| | mom / basis flag |")
    print("|---|---|---|---|---|---|---|---|")
    for s in range(lo, hi + 1):
        if s not in run:
            continue
        g = run[s] - ctl[s] if s in ctl else float("nan")
        c = t.get(s)
        if c and c["values"] > 0:
            cols = (f"{c['bits'] / c['values']:.3f} | {sum(sends[s]) / len(sends[s]):.3f} | "
                    f"{math.sqrt(c['acc2'] / c['A2']):.3f} | {math.sqrt(c['drop2'] / c['A2']):.3f}")
        else:
            cols = "– | – | – | –"
        fl = [flags.get((s, k)) for k in ("mom_mismatch", "basis_mismatch")]
        fs = " / ".join("–" if f is None else f"{f:g}" for f in fl)
        print(f"| {s} | {run[s]:.6f} | {g:+.4f} | {cols} | {fs} |")


if __name__ == "__main__":
    main()
