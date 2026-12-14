#!/usr/bin/env python3
"""GPU power during training from a local .wandb file, aligned with the node's step log (read only).

The W&B system monitor of the logging rank records NVML `gpu.<i>.powerWatts` for the GPUs of its
node every few seconds. The node's netlogs `steps/<node>.jsonl` has t0_ns / t1_ns per iteration.

Usage: gpu_power_wandb.py RUN.wandb STEPS.jsonl FIRST_ITER OUT_CSV
Prints a JSON summary; writes the power samples (t, gpu0..3, sum, iteration or "") to OUT_CSV.
"""
import bisect
import csv
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wandb_stats import stats  # noqa: E402


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def describe(xs):
    if not xs:
        return None
    return dict(n=len(xs), mean=round(statistics.fmean(xs), 1), median=round(statistics.median(xs), 1),
                p10=round(pct(xs, 0.1), 1), p90=round(pct(xs, 0.9), 1))


def main():
    wandb_file, steps_file, first_iter, out_csv = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    steps = [json.loads(line) for line in open(steps_file)]
    steps = [(s["iter"], s["t0_ns"] / 1e9, s["t1_ns"] / 1e9) for s in steps]
    t0s = [s[1] for s in steps]
    durs = sorted(t1 - t0 for _, t0, t1 in steps if _ >= first_iter)
    med = statistics.median(durs)

    samples = []
    for ts, items in stats(wandb_file):
        w = [items.get(f"gpu.{i}.powerWatts") for i in range(4)]
        if ts is None or any(v is None for v in w):
            continue
        samples.append((ts, [float(v) for v in w]))
    samples.sort()

    rows, train, steady, stall, before = [], [], [], [], []
    win0 = next(t0 for it, t0, _ in steps if it == first_iter)
    win1 = steps[-1][2]
    for ts, w in samples:
        tot = sum(w)
        k = bisect.bisect_right(t0s, ts) - 1
        it = ""
        if 0 <= k < len(steps) and steps[k][1] <= ts <= steps[k][2]:
            it, t0, t1 = steps[k]
            if it >= first_iter:
                (steady if t1 - t0 <= 1.5 * med else stall).append(tot)
        if win0 <= ts <= win1:
            train.append(tot)
        if ts < steps[0][1]:
            before.append(tot)
        rows.append(dict(t=round(ts, 3), gpu0=w[0], gpu1=w[1], gpu2=w[2], gpu3=w[3], sum=round(tot, 3),
                         iteration=it))
    with open(out_csv, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    dts = [b[0] - a[0] for a, b in zip(samples, samples[1:])]
    per_gpu = [round(statistics.fmean(w[i] for ts, w in samples if win0 <= ts <= win1), 1) for i in range(4)]
    print(json.dumps(dict(
        wandb_file=wandb_file, steps_file=steps_file, first_iter=first_iter, last_iter=steps[-1][0],
        window_epoch_s=[round(win0, 3), round(win1, 3)], window_h=round((win1 - win0) / 3600, 3),
        n_samples_total=len(samples), sample_interval_s_median=round(statistics.median(dts), 3),
        median_step_s=round(med, 3),
        sum4_training_window=describe(train),
        sum4_in_steady_steps=describe(steady),
        sum4_in_slow_steps=describe(stall),
        sum4_before_first_step=describe(before),
        per_gpu_mean_training_window=per_gpu,
        enforced_power_limit_w=900.0), indent=1))


if __name__ == "__main__":
    main()
