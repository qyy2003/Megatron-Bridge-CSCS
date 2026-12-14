#!/usr/bin/env python3
"""Step-time statistics from Megatron Slurm logs (read only).

For every log: parse the lines "iteration N/ M | ... | elapsed time per iteration (ms): X | ...
| global batch size: G |", split into segments at each "Starting training loop" (in-job restart),
skip the first SKIP steps of each segment and after each change of the global batch size, and
report median / p10 / p90 per global batch size.

Usage: step_times.py OUT_CSV LOG:SKIP [LOG:SKIP ...]
Writes the per-step rows used (job, line, iteration, gbs, step_s, used) to OUT_CSV and prints a
JSON summary per (job, gbs) to stdout.
"""
import csv
import json
import re
import statistics
import sys

IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+) \|"
                r".*?global batch size:\s+(\d+) \|")
START = re.compile(r"Starting training loop at iteration")
JOB = re.compile(r"-(\d{6,8})\.log$")


def pct(xs, q):
    """Percentile with linear interpolation (numpy's default)."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def main():
    out_csv = sys.argv[1]
    rows, summary = [], []
    for arg in sys.argv[2:]:
        path, skip = arg.rsplit(":", 1)
        skip = int(skip)
        job = JOB.search(path).group(1)
        since_change, last_gbs, last_it = 0, None, None
        with open(path, "rb") as fh:
            for lineno, raw in enumerate(fh, 1):
                line = raw.decode("utf-8", "replace")
                if START.search(line):
                    since_change, last_gbs = 0, None
                    continue
                m = IT.search(line)
                if not m:
                    continue
                it, ms, gbs = int(m.group(1)), float(m.group(2)), int(m.group(3))
                if last_it is not None and it <= last_it:      # restart without the start line
                    since_change, last_gbs = 0, None
                if gbs != last_gbs:
                    since_change = 0
                since_change += 1
                used = since_change > skip
                rows.append(dict(job=job, line=lineno, iteration=it, gbs=gbs,
                                 step_s=round(ms / 1000, 4), used=int(used)))
                last_gbs, last_it = gbs, it
        for gbs in sorted({r["gbs"] for r in rows if r["job"] == job}):
            sel = [r for r in rows if r["job"] == job and r["gbs"] == gbs and r["used"]]
            xs = [r["step_s"] for r in sel]
            summary.append(dict(
                job=job, log=path, global_batch_seqs=gbs, skip_first=skip, n_steps=len(xs),
                iterations=[sel[0]["iteration"], sel[-1]["iteration"]] if sel else None,
                lines=[sel[0]["line"], sel[-1]["line"]] if sel else None,
                median=round(statistics.median(xs), 3) if xs else None,
                p10=round(pct(xs, 0.10), 3) if xs else None,
                p90=round(pct(xs, 0.90), 3) if xs else None,
                mean=round(statistics.fmean(xs), 3) if xs else None,
                max=round(max(xs), 3) if xs else None))
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job", "line", "iteration", "gbs", "step_s", "used"])
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
