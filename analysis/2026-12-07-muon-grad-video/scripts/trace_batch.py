"""Does the step-to-step sign flip of the gradient depend on the batch size?

Needs torch (a job in the container):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> OUT=analysis/.../data/batch WINDOW=1900 \
        TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_batch.py NPROC=1 \
        sbatch --job-name=mbcscs-gradbatch tests/run_dion_tests.sbatch

With a, b the two datacenters' own gradients of a step (each from half of the global batch, on
different sequences) and g = (a + b) / 2 the synced gradient (the whole batch), it compares, for
lags k = 1, 2 and pooled over all Muon matrices:

    half      cosine of a_t and a_{t-k} (and b_t, b_{t-k}; mean of the two): half the batch
    full      cosine of g_t and g_{t-k}: the whole batch
    cross     cosine of a_t and b_{t-k} (and b_t, a_{t-k}): two half batches that share no
              sequence and no step, so only what does not depend on the sampled batch survives
    signal    <a_t, b_{t-k}> / sqrt(<a_t, b_t> <a_{t-k}, b_{t-k}>): estimate of the cosine an
              infinitely large batch would give at these weights (the batch noise of a and b is
              independent, so every product of a with b is free of it)
    double    the same estimate for a batch of twice the size:
              <a_t, b_{t-k}> / (S + N / 4), S = <a, b>, N = (|a|^2 + |b|^2) / 2 - S

All of it is at the weights of the recorded run: a run with another batch size takes another path.

Output <OUT>/batch_w<first>.csv (one row per step) and batch_w<first>.txt (means).
"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

import torch

LAGS = (1, 2)


def main():
    trace_dir = os.environ["TRACE_DIR"]
    out_dir = os.environ.get("OUT", ".")
    first = int(os.environ["WINDOW"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    files = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt"))):
        step, inst = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r", os.path.basename(path)).groups())
        files[step][inst].append(path)
    end = first
    while end in files:
        end += 1
    if end - first < 3:
        sys.exit(f"no trace window starting at {first} in {trace_dir}")

    hist = []  # [{name: (a, b)}] of earlier steps, newest last
    rows = []
    for step in range(first, end):
        own = {}
        for inst, paths in files[step].items():
            merged = {}
            for p in paths:
                merged.update(torch.load(p, map_location="cpu")["own"])
            own[inst] = merged
        insts = sorted(own)
        if len(insts) != 2:
            sys.exit(f"step {step}: {len(insts)} instances, this script needs 2")
        cur = {n: (own[insts[0]][n].to(dev).float(), own[insts[1]][n].to(dev).float()) for n in sorted(own[insts[0]])}
        acc = defaultdict(float)
        for n, (a, b) in cur.items():
            def dot(x, y):
                return float((x * y).sum(dtype=torch.float64))
            acc["aa"] += dot(a, a)
            acc["bb"] += dot(b, b)
            acc["ab"] += dot(a, b)
            for k in LAGS:
                if len(hist) >= k:
                    pa, pb = hist[-k][n]
                    acc[f"aa{k}"] += dot(a, pa)
                    acc[f"bb{k}"] += dot(b, pb)
                    acc[f"ab{k}"] += dot(a, pb) + dot(b, pa)  # both cross pairs
        hist.append(cur)
        if len(hist) > max(LAGS):
            hist.pop(0)
        rows.append((step, dict(acc)))
        print(f"window {first}: step {step}", flush=True)

    by_step = {s: r for s, r in rows}
    out = []
    for step, r in rows:
        line = {"step": step, "cos_ab": r["ab"] / (r["aa"] * r["bb"]) ** 0.5}
        for k in LAGS:
            p = by_step.get(step - k)
            if p is None or f"aa{k}" not in r:
                continue
            gg = (r["aa"] + r["bb"] + 2 * r["ab"]) / 4
            pgg = (p["aa"] + p["bb"] + 2 * p["ab"]) / 4
            cross = r[f"ab{k}"] / 2  # mean of <a_t, b_{t-k}> and <b_t, a_{t-k}>: estimate of <s_t, s_{t-k}>
            line[f"half{k}"] = 0.5 * (r[f"aa{k}"] / (r["aa"] * p["aa"]) ** 0.5 + r[f"bb{k}"] / (r["bb"] * p["bb"]) ** 0.5)
            line[f"full{k}"] = (r[f"aa{k}"] + r[f"bb{k}"] + r[f"ab{k}"]) / 4 / (gg * pgg) ** 0.5
            line[f"cross{k}"] = cross / ((r["aa"] * p["bb"]) ** 0.5 + (r["bb"] * p["aa"]) ** 0.5) * 2
            if r["ab"] > 0 and p["ab"] > 0:
                line[f"signal{k}"] = cross / (r["ab"] * p["ab"]) ** 0.5
                dbl = [x["ab"] + ((x["aa"] + x["bb"]) / 2 - x["ab"]) / 4 for x in (r, p)]
                line[f"double{k}"] = cross / (dbl[0] * dbl[1]) ** 0.5
        out.append(line)

    cols = ["cos_ab"] + [f"{q}{k}" for k in LAGS for q in ("half", "full", "double", "signal", "cross")]
    text = [f"trace window {first}-{end - 1}: cosine with the gradient k steps earlier, by batch size (pooled over the Muon matrices)"]
    for c in cols:
        v = [line[c] for line in out if c in line]
        if v:
            text.append(f"  {c:10s} mean {sum(v) / len(v):+.3f}  min {min(v):+.3f}  max {max(v):+.3f}  ({len(v)} steps)")
    with open(os.path.join(out_dir, f"batch_w{first}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["window", "step"] + cols)
        for line in out:
            w.writerow([first, line["step"]] + [f"{line[c]:.6g}" if c in line else "" for c in cols])
    with open(os.path.join(out_dir, f"batch_w{first}.txt"), "w") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
