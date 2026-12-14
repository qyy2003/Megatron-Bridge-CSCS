"""Check a gradient trace written with GRADSTAT_TRACE (patch set xdc-gradstat). Needs torch:

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat MOMENTUM=0.95 \
        TEST=analysis/2026-12-07-muon-grad-video/scripts/check_trace.py NPROC=1 \
        sbatch --job-name=mbcscs-gradstat-check tests/run_dion_tests.sbatch

1. Every traced step has the same matrices from every instance.
2. In buffer steps the mean of the instances' own gradients is the reduced gradient the optimizer
   saw, up to bf16 rounding: the copies were taken after the reduce-scatter inside the instance
   and before the all-reduce across instances.
3. The own gradients are not the reduced one (the copy was not taken after the all-reduce).
4. Replaying M' = mu M + (1 - mu) c g over a window, from the momentum saved at its first step
   with the clip factors c of the statistics, gives the momentum saved after its last step.
"""

import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch

trace_dir = os.environ["TRACE_DIR"]
stats_dir = os.environ.get("STATS_DIR", "")
mu = float(os.environ.get("MOMENTUM", "0.95"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


g_files = defaultdict(lambda: defaultdict(list))  # step -> instance -> files
for path in sorted(glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt"))):
    step, inst = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r", os.path.basename(path)).groups())
    g_files[step][inst].append(path)
m_files = defaultdict(list)
for path in sorted(glob.glob(os.path.join(trace_dir, "m_s*_r*.pt"))):
    m_files[int(re.search(r"m_s(\d+)_r", os.path.basename(path)).group(1))].append(path)
size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(trace_dir, "*.pt")))
print(f"{trace_dir}: {len(g_files)} gradient steps {sorted(g_files)[:3]}..{sorted(g_files)[-3:]}, "
      f"buffer steps {sorted(m_files)}, {size / 2**30:.2f} GB")


def load_own(step):
    """-> {instance: {name: tensor}}"""
    out = {}
    for inst, paths in g_files[step].items():
        merged = {}
        for p in paths:
            merged.update(torch.load(p, map_location="cpu")["own"])
        out[inst] = merged
    return out


def load_buffers(step):
    mom, red = {}, {}
    for p in m_files[step]:
        f = torch.load(p, map_location="cpu")
        mom.update(f["momentum"])
        red.update(f["reduced"])
    return mom, red


clip = {}  # (step, name) -> clip factor
if stats_dir:
    for path in glob.glob(os.path.join(stats_dir, "stats_r*_s*.npz")):
        z = np.load(path)
        fields = [str(f) for f in z["fields"]]
        gc, gg = z["data"][:, :, fields.index("gc")], z["data"][:, :, fields.index("gg")]
        for i, s in enumerate(z["steps"]):
            for j, n in enumerate(z["names"]):
                clip[(int(s), str(n))] = float(np.sqrt(gc[i, j] / gg[i, j])) if gg[i, j] > 0 else 1.0

names_ref = None
for step in sorted(g_files):
    own = load_own(step)
    insts = sorted(own)
    names = [sorted(own[i]) for i in insts]
    same = all(n == names[0] for n in names)
    if names_ref is None:
        names_ref = names[0]
        values = sum(own[insts[0]][n].numel() for n in names_ref)
        dtypes = {str(t.dtype) for t in own[insts[0]].values()}
        print(f"step {step}: instances {insts}, {len(names_ref)} matrices, {values:,} values per instance, dtypes {dtypes}")
        shapes = defaultdict(int)
        for n in names_ref:
            shapes[tuple(own[insts[0]][n].shape)] += 1
        print("shapes: " + ", ".join(f"{k[0]}x{k[1]} x{v}" for k, v in sorted(shapes.items(), key=lambda kv: -kv[1])))
    if not (same and names[0] == names_ref and len(insts) >= 2):
        check(f"step {step}: same matrices from every instance", False, f"instances {insts}")
check("every traced step has the same matrices from every instance", "same matrices" not in " ".join(failures))

for step in sorted(m_files):
    if step not in g_files:
        continue
    own = load_own(step)
    mom, red = load_buffers(step)
    insts = sorted(own)
    num = den = dot = na = nb = diff_a = 0.0
    for n in names_ref:
        parts = [own[i][n].to(dev).float() for i in insts]
        mean = sum(parts) / len(parts)
        g = red[n].to(dev).float()
        num += float(((mean - g) ** 2).sum(dtype=torch.float64))
        den += float((g ** 2).sum(dtype=torch.float64))
        diff_a += float(((parts[0] - g) ** 2).sum(dtype=torch.float64))
        dot += float((parts[0] * parts[1]).sum(dtype=torch.float64))
        na += float((parts[0] ** 2).sum(dtype=torch.float64))
        nb += float((parts[1] ** 2).sum(dtype=torch.float64))
    rel = (num / den) ** 0.5
    check(f"step {step}: mean of the own gradients = reduced gradient", rel < 5e-3, f"relative error {rel:.2e}")
    check(f"step {step}: own gradient differs from the reduced one", (diff_a / den) ** 0.5 > 10 * rel,
          f"|a - g| / |g| = {(diff_a / den) ** 0.5:.3f}, cosine of the two instances {dot / (na * nb) ** 0.5:.4f}")

buffer_steps = sorted(m_files)
for s0, s1 in zip(buffer_steps[:-1], buffer_steps[1:]):
    if not all(t in g_files for t in range(s0, s1)):
        continue
    if not clip:
        print(f"window {s0}-{s1 - 1}: no statistics given, momentum replay skipped")
        continue
    mom0, _ = load_buffers(s0)
    mom1, _ = load_buffers(s1)
    if not mom0:
        print(f"window {s0}-{s1 - 1}: no momentum at step {s0} yet, replay skipped")
        continue
    m = {n: mom0[n].to(dev).float() for n in names_ref}
    for t in range(s0, s1):
        own = load_own(t)
        for n in names_ref:
            g = sum(own[i][n].to(dev).float() for i in sorted(own)) / len(own)
            m[n].lerp_(clip[(t, n)] * g, 1 - mu)
    num = sum(float(((m[n] - mom1[n].to(dev).float()) ** 2).sum(dtype=torch.float64)) for n in names_ref)
    den = sum(float((mom1[n].float() ** 2).sum(dtype=torch.float64)) for n in names_ref)
    rel = (num / den) ** 0.5
    check(f"window {s0}-{s1 - 1}: replayed momentum = saved momentum", rel < 1e-2, f"relative error {rel:.2e}")

print("ALL PASSED" if not failures else "FAILED: " + ", ".join(failures))
sys.exit(1 if failures else 0)
