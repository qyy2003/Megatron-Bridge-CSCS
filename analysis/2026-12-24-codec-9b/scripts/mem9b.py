"""Device free memory per GPU of a 9B job from its netmon log (1 s samples of gpu_hbm_free_kb), by pipeline stage
(nodes in nodelist order; ranks 0-7 = stage 0, 8-15 = stage 1), in step windows from the job log's iteration times.

    python3.11 analysis/2026-12-24-codec-9b/scripts/mem9b.py <job log> <run dir>"""
import datetime, glob, json, os, re, subprocess, sys

log, run = sys.argv[1], sys.argv[2]
job = re.search(r"-(\d+)\.log$", log).group(1)
txt = open(log, errors="replace").read()
nodes = subprocess.run(["scontrol", "show", "hostnames", re.search(r"nodes=\d+ \(([^)]*)\)", txt).group(1)],
                       capture_output=True, text=True).stdout.split()
its = {}
for m in re.finditer(r"\[(2026-\d\d-\d\d \d\d:\d\d:\d\d)\] iteration\s+(\d+)/", txt):
    its[int(m.group(2))] = datetime.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
steps = sorted(its)
print(f"job {job}: nodes {nodes}; steps {steps[0]}-{steps[-1]}" if steps else f"job {job}: no step")
wins = []
if steps:
    wins.append(("to step 505", its[steps[0]] - 300, its.get(505, its[steps[-1]])))
    if 505 in its:
        wins.append((f"steps 506-{steps[-1]}", its[505], its[steps[-1]] + 5))
for k, node in enumerate(nodes):
    f = os.path.join(run, "netlogs", f"job_{job}", "netmon", f"{node}.jsonl")
    if not os.path.exists(f):
        print(node, "no netmon"); continue
    rows = [json.loads(l) for l in open(f)]
    rows = [(r["t_ns"] / 1e9, r["gpu_hbm_free_kb"]) for r in rows if "gpu_hbm_free_kb" in r]
    out = []
    for lab, a, b in wins:
        seg = [fr for t, fr in rows if a <= t < b]
        if seg:
            out.append(f"{lab}: " + "/".join(f"{min(x[i] for x in seg) / 2**20:.2f}" for i in range(4)))
    print(f"{node} (ranks {4 * k}-{4 * k + 3}, stage {0 if k < 2 else 1}): " + " | ".join(out))
