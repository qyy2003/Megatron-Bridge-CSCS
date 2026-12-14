"""Compare the 300-step runs restarted from the baseline's step-1,000 checkpoint.

    python3 compare_from1000.py --logs <repo>/logs --data ../data/from1000 > ../data/from1000/compare.md

Standard library only. Runs (job logs logs/mbcscs-<run name>-<job>.log):
    base   the 2,000-step baseline itself (steps 1,001-1,300 of it)
    ctl    control: unchanged Muon, restarted from step 1,000
    damp   step along the top 1% of the momentum's singular directions x 0.25
    half   Muon's whole update x 0.5 (optimizer.muon_extra_scale_factor=0.5; the learning rate itself
           cannot change on a restart: the optimizer state is keyed by it)
The batches of a step are the same in all runs, so the loss of a step is compared in pairs
(run - control), which removes most of the batch noise.
<data>/<tag>/gradstat_steps.csv (gradstat_summary.py of each run) adds the gradient statistics.
"""
import argparse
import csv
import glob
import math
import os
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True)
ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data" / "from1000"))
args = ap.parse_args()

P = "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1"
RUNS = (
    ("base", "baseline run (no restart)", f"{P}-gradstat-gdp2-max2000-[0-9]*.log"),
    ("ctl", "control (restart, unchanged)", f"{P}-gradstat-gdp2-max1300-from1000-ctl-*.log"),
    ("damp", "top 1% of directions x 0.25", f"{P}-spec-damp0.01x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("damp10", "top 10% of directions x 0.25", f"{P}-spec-damp0.1x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("damp25", "top 25% of directions x 0.25", f"{P}-spec-damp0.25x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("half", "Muon's whole step x 0.5", f"{P}-gradstat-gdp2-max1300-from1000-muonx0.5-*.log"),
    ("adapt", "online control (gain 0.05, floor 0.1)", f"{P}-spec-adapt0.05x0.1-gradstat-gdp2-max1300-from1000-*.log"),
    ("quarter", "Muon's whole step x 0.25", f"{P}-gradstat-gdp2-max1300-from1000-muonx0.25-*.log"),
)
RANGES = ((1001, 1020), (1021, 1050), (1051, 1100), (1101, 1200), (1201, 1300), (1001, 1300))


def read_log(pattern):
    steps, val = {}, {}
    for path in sorted(glob.glob(os.path.join(args.logs, pattern))):
        for line in open(path, errors="replace"):
            m = re.search(r"iteration +(\d+)/.*learning rate: ([0-9.E+-]+).*lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+).*grad norm: ([0-9.]+)", line)
            if m:
                steps[int(m[1])] = {"lr": float(m[2]), "lm": float(m[3]), "mtp": float(m[4]), "gn": float(m[5])}
            m = re.search(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)", line)
            if m:
                val[int(m[1])] = float(m[2])
    return steps, val


def read_stats(tag):
    out = {}
    path = os.path.join(args.data, tag, "gradstat_steps.csv")
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            if r["group"] == "all":
                out[int(r["step"])] = r
    return out


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def mean(v):
    return sum(v) / len(v) if v else float("nan")


logs = {tag: read_log(pat) for tag, _, pat in RUNS}
stats = {tag: read_stats(tag) for tag, _, _ in RUNS}
label = {tag: lab for tag, lab, _ in RUNS}
have = [tag for tag, _, _ in RUNS if logs[tag][0]]
ctl = logs["ctl"][0]

print("## Steps logged, learning rate, validation loss\n")
table(["run", "steps", "learning rate at 1,001 / last", "validation 1,100", "1,200", "1,300"],
      [[label[t], f"{min(s for s in logs[t][0] if s > 1000) if any(s > 1000 for s in logs[t][0]) else 0}–{max(logs[t][0])}",
        f"{logs[t][0].get(1001, {}).get('lr', float('nan')):.3g} / {logs[t][0][max(logs[t][0])]['lr']:.3g}"]
       + [f"{logs[t][1][s]:.4f}" if s in logs[t][1] else "–" for s in (1100, 1200, 1300)] for t in have])

for key, name in (("lm", "Training loss (LM)"), ("mtp", "Training loss (MTP)")):
    print(f"## {name}: mean over the steps, and difference to the control on the same batches (mean ± standard error)\n")
    rows = []
    for a, b in RANGES:
        row = [f"{a:,}–{b:,}"]
        for t in have:
            s = logs[t][0]
            v = [s[i][key] for i in range(a, b + 1) if i in s]
            cell = f"{mean(v):.4f}" if v else "–"
            if t != "ctl" and ctl:
                d = [s[i][key] - ctl[i][key] for i in range(a, b + 1) if i in s and i in ctl]
                if len(d) > 1:
                    m_ = mean(d)
                    se = math.sqrt(sum((x - m_) ** 2 for x in d) / (len(d) - 1) / len(d))
                    cell += f" ({m_:+.4f} ± {se:.4f})"
            row.append(cell)
        rows.append(row)
    table(["steps"] + [label[t] for t in have], rows)

print("## Gradient: total norm from the job log\n")
table(["steps"] + [label[t] for t in have],
      [[f"{a:,}–{b:,}"] + [f"{mean([logs[t][0][i]['gn'] for i in range(a, b + 1) if i in logs[t][0]]):.4f}" for t in have] for a, b in RANGES])

for key, name in (("g_norm", "norm of the synced gradient of the Muon matrices"), ("cos_l1", "cosine of the synced gradient with the previous step's"),
                  ("cos_l2", "cosine with the gradient two steps earlier"), ("keep_l1", "the same for the part both datacenters share (1 step)"),
                  ("cos_ab", "cosine of the two datacenters' gradients"), ("cos_gm", "cosine of the gradient with the momentum"),
                  ("mm_over_gg", "momentum energy / gradient energy")):
    tags = [t for t in have if stats[t]]
    if not tags:
        continue
    print(f"## Recorder: {name}\n")
    rows = []
    for a, b in RANGES:
        row = [f"{a:,}–{b:,}"]
        for t in tags:
            v = [float(stats[t][i][key]) for i in range(a, b + 1) if i in stats[t] and stats[t][i].get(key) not in ("", "nan", None)]
            row.append(f"{mean(v):+.4f}" if v else "–")
        rows.append(row)
    table(["steps"] + [label[t] for t in tags], rows)
