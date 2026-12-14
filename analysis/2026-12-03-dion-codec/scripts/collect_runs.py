"""Losses and Dion diagnostics of the 0.8B runs of WORKLOG §14 (standard library only).

    python3.11 collect_runs.py        # reads the Slurm logs in logs/ and <RUN_ROOT>/<run>/logs/dion_diag.jsonl

Writes data/runs.csv (one row per run: validation at 250 / 500, train and MTP loss as 10-step
means, step time, diagnostics at 500), data/diag_runs.csv (the diagnostics every 25 steps) and
data/loss_curves.csv (training LM loss of every step, one column per run).
Runs whose log is not there yet are skipped.
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
RUN_ROOT = Path("/capstor/scratch/cscs/yqin/mbcscs/runs")
BASE = "train-q35-0.8b-gbs512to2560-sl4096-dion-zero1-r0.25-"
# label, run-name middle, Slurm job, delta of P, delta of R, steps between two averagings of the momenta
RUNS = [
    ("C′ (bf16, 2026-11-21)", "x2-gdp2-max500-diag", 5415381, 0.0, 0.0, 100),
    ("trace run (bf16)", "x2-gdp2-max500-trace", 5523463, 0.0, 0.0, 250),
    ("δ 1/16", "x2-quant0.0625-gdp2-max500-codec", 5523627, 0.0625, 0.0625, 100),
    ("δ 1/4", "x2-quant0.25-gdp2-max500-codec", 5523629, 0.25, 0.25, 100),
    ("δ 1/2", "x2-quant0.5-gdp2-max500-codec", 5525006, 0.5, 0.5, 100),
    ("δ 1", "x2-quant1-gdp2-max500-codec", 5523630, 1.0, 1.0, 100),
    ("P: δ 1, R: δ 1/4", "x2-quantP1R0.25-gdp2-max500-codec", 5525007, 1.0, 0.25, 100),
    ("P: δ 1/4, R: δ 1", "x2-quantP0.25R1-gdp2-max500-codec", 5525008, 0.25, 1.0, 100),
    ("consensus (fp32 sums)", "fp32comm-x2-cons1-gdp2-max500-codec", 5525423, 0.0, 0.0, 250),
    ("consensus + δ 1/4 (fp32 sums)", "fp32comm-x2-quant0.25-cons1-gdp2-max500-codec", 5525424, 0.25, 0.25, 250),
    ("coder: P 7.2%, R 7.2%", "fp32comm-x2-quant0.25-pred-cons1-gdp2-max500-codec", 5533173, 0.25, 0.25, 250),
    ("coder: P 7.2%, R 14%", "fp32comm-x2-quantP0.25R0.5-pred-cons1-gdp2-max500-codec", 5533174, 0.25, 0.5, 250),
    ("coder: P 10%, R 10%", "fp32comm-x2-quant0.35-pred-cons1-gdp2-max500-codec", 5545219, 0.35, 0.35, 250),
    ("coder: P 10%, R 14%", "fp32comm-x2-quantP0.35R0.5-pred-cons1-gdp2-max500-codec", 5545220, 0.35, 0.5, 250),
    ("C′ with model seed 4321", "x2-gdp2-max500-seed4321", 5533175, 0.0, 0.0, 100),
]
STEPS = (50, 100, 200, 300, 400, 500)
ITER_RE = re.compile(r"iteration +(\d+)/ +\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?"
                     r"lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+)")
VAL_RE = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def mean10(series, step):
    vals = [series[s] for s in range(step - 9, step + 1) if s in series]
    return sum(vals) / len(vals) if vals else float("nan")


rows, diag_rows, curves = [], [], {}
base_val = None
for label, mid, job, dp, dr, avg in RUNS:
    logs = list((REPO / "logs").glob(f"*-{job}.log"))
    if not logs:
        print(f"skip {label}: no log of job {job}")
        continue
    lm, mtp, ms, val = {}, {}, {}, {}
    for line in open(logs[0], errors="replace"):
        m = ITER_RE.search(line)
        if m:
            step = int(m[1])
            ms[step], lm[step], mtp[step] = float(m[2]), float(m[3]), float(m[4])
        m = VAL_RE.search(line)
        if m:
            val[int(m[1])] = float(m[2])
    if 500 not in val:
        print(f"skip {label}: job {job} has no validation at 500 yet (last step {max(lm) if lm else 0})")
        continue
    if base_val is None:
        base_val = val[500]
    curves[label] = lm
    row = {"run": label, "job": job, "delta_p": dp, "delta_r": dr,
           "rms_error_p": round(dp / 12 ** 0.5, 4), "rms_error_r": round(dr / 12 ** 0.5, 4),
           "steps_between_averagings": avg, "val_250": round(val.get(250, float("nan")), 4),
           "val_500": round(val[500], 4), "val_500_minus_c_prime": round(val[500] - base_val, 4),
           **{f"train_{s}": round(mean10(lm, s), 4) for s in STEPS},
           "mtp_500": round(mean10(mtp, 500), 4), "median_step_s": round(st.median(ms.values()) / 1000, 3)}
    diag = RUN_ROOT / (BASE + mid) / "logs" / "dion_diag.jsonl"
    if diag.exists():
        for line in open(diag):
            d = json.loads(line)
            rec = {"run": label, "step": d["iter"]}
            for key in ("overlap_1", "overlap_k", "served", "top_r", "cancel_p", "cancel_r", "cancel_b",
                        "bits", "bits_p", "bits_r"):
                if f"dion/{key}/all" in d:
                    rec[key] = d[f"dion/{key}/all"]
            diag_rows.append(rec)
            if d["iter"] == 500:
                for key in ("overlap_1", "served", "top_r"):
                    row[f"{key}_500"] = round(rec.get(key, float("nan")), 4)
        cancels = [r["cancel_p"] for r in diag_rows if r["run"] == label and "cancel_p" in r]
        if cancels:
            row["cancel_p_max"] = round(max(cancels), 3)
    rows.append(row)
    print(f"{label:24s} val 250 / 500: {row['val_250']:.4f} / {row['val_500']:.4f} ({row['val_500_minus_c_prime']:+.4f})"
          f"  train 500 {row['train_500']:.4f}  mtp 500 {row['mtp_500']:.4f}  step {row['median_step_s']:.2f} s")

(HERE / "data").mkdir(exist_ok=True)
for name, data in (("runs.csv", rows), ("diag_runs.csv", diag_rows)):
    keys = list(dict.fromkeys(k for r in data for k in r))
    with open(HERE / "data" / name, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(data)
with open(HERE / "data" / "loss_curves.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["step"] + list(curves))
    for step in range(1, 501):
        wr.writerow([step] + [curves[k].get(step, "") for k in curves])
print(f"wrote data/runs.csv ({len(rows)} runs), data/diag_runs.csv, data/loss_curves.csv")
