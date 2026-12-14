"""Runs restarted from the step-1,000 checkpoint over their whole length: lead in loss and in baseline steps.

    python3 headstart.py --logs <repo>/logs --csv ../data/to2000/headstart.csv > ../data/to2000/headstart.md

Standard library only. For every run: the paired training loss against the baseline (same batches),
the gradient norm, and the head start: how many steps later the baseline's training loss reaches
the level the run has now. The baseline's training loss is smoothed for this by a least-squares
cubic in log(step) over steps 900 to its end (baseline run and its continuation 2,000-2,400);
the head start h of a range with middle t and paired lead d solves fit(t + h) = fit(t) + d. No
entry where t + h lies beyond the baseline's last step.

Validation losses are printed too, but they compare only between runs with the same evaluation
history: every evaluation reads the next 16 batches of the validation data, and the position is
saved in the checkpoint (train_state.consumed_valid_samples). The six runs restarted from step
1,000 with an evaluation every 100 steps and their control share their slices at 1,100-1,300; so
do the half-step and top-25% runs between themselves up to 2,000. Any other pair of validation
losses is on different slices (differences of about 0.005 from the slice alone).
"""
import argparse
import glob
import math
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--logs", required=True)
ap.add_argument("--csv", default="")
args = ap.parse_args()
P = "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1"
BASE = (f"{P}-gradstat-gdp2-max2000-[0-9]*.log", f"{P}-gradstat-gdp2-max2400-[0-9]*.log")
CTL = f"{P}-gradstat-gdp2-max1300-from1000-ctl-*.log"
RUNS = (
    ("top 1% x 0.25", f"{P}-spec-damp0.01x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("top 10% x 0.25", f"{P}-spec-damp0.1x0.25-gradstat-gdp2-max1300-from1000-*.log"),
    ("top 25% x 0.25", f"{P}-spec-damp0.25x0.25-gradstat-gdp2-max*-from1000-*.log"),
    ("whole step x 0.5", f"{P}-gradstat-gdp2-max*-from1000-muonx0.5-*.log"),
    ("whole step x 0.25", f"{P}-gradstat-gdp2-max1300-from1000-muonx0.25-*.log"),
    ("online control", f"{P}-spec-adapt0.05x0.1-gradstat-gdp2-max*-from1000-*.log"),
)
RANGES = ((1001, 1050), (1051, 1100), (1101, 1150), (1151, 1200), (1201, 1250), (1251, 1300), (1301, 1400), (1401, 1500),
          (1501, 1600), (1601, 1700), (1701, 1800), (1801, 1900), (1901, 2000), (2001, 2100), (2101, 2200), (2201, 2300),
          (2301, 2400))


def read(*patterns):
    steps, val = {}, {}
    for pattern in patterns:
        for path in sorted(glob.glob(os.path.join(args.logs, pattern))):
            for line in open(path, errors="replace"):
                m = re.search(r"iteration +(\d+)/.*lm loss: ([0-9.E+-]+).*grad norm: ([0-9.]+)", line)
                if m:
                    steps[int(m[1])] = (float(m[2]), float(m[3]))
                m = re.search(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)", line)
                if m:
                    val[int(m[1])] = float(m[2])
    return steps, val


base, base_val = read(*BASE)
ctl_val = read(CTL)[1]

# least-squares cubic in x = log(step / 1500) of the baseline's training loss, steps 900..end
xs = [(math.log(i / 1500.0), base[i][0]) for i in sorted(base) if i >= 900]
A = [[sum(x ** (j + k) for x, _ in xs) for k in range(4)] for j in range(4)]
rhs = [sum(y * x ** j for x, y in xs) for j in range(4)]
for c in range(4):                                  # Gaussian elimination with partial pivoting
    piv = max(range(c, 4), key=lambda r: abs(A[r][c]))
    A[c], A[piv], rhs[c], rhs[piv] = A[piv], A[c], rhs[piv], rhs[c]
    for r in range(c + 1, 4):
        f = A[r][c] / A[c][c]
        A[r] = [a - f * b for a, b in zip(A[r], A[c])]
        rhs[r] -= f * rhs[c]
coef = [0.0] * 4
for c in range(3, -1, -1):
    coef[c] = (rhs[c] - sum(A[c][k] * coef[k] for k in range(c + 1, 4))) / A[c][c]
last_base = max(base)


def fit(step):
    x = math.log(step / 1500.0)
    return sum(c * x ** k for k, c in enumerate(coef))


def head_start(step, lead):
    """h with fit(step + h) = fit(step) + lead (lead < 0); None beyond the baseline's last step."""
    target = fit(step) + lead
    if lead >= 0 or fit(last_base) > target:
        return None
    lo, hi = 0.0, last_base - step
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if fit(step + mid) > target else (lo, mid)
    return (lo + hi) / 2


runs = [(name, *read(pattern)) for name, pattern in RUNS]
resid = [y - fit(1500.0 * math.exp(x)) for x, y in xs]
print(f"Baseline training loss, steps 900-{last_base:,}: cubic in log(step), residual standard deviation "
      f"{(sum(r * r for r in resid) / len(resid)) ** 0.5:.4f}; fitted decrease per 100 steps at 1,100 / 1,300 / 1,500 / 2,000"
      + (" / 2,300" if last_base >= 2400 else "") + ": "
      + ", ".join(f"{fit(t - 50) - fit(t + 50):.4f}" for t in (1100, 1300, 1500, 2000) + ((2300,) if last_base >= 2400 else ())) + "\n")
rows = []
print("**Training loss minus the baseline's on the same batches (mean over the steps)**\n")
print("| Steps | " + " | ".join(name for name, _, _ in runs) + " |")
print("|---|" + "---:|" * len(runs))
for lo, hi in RANGES:
    cells = []
    for name, steps, _ in runs:
        ii = [i for i in range(lo, hi + 1) if i in steps and i in base]
        if len(ii) < hi - lo + 1:
            cells.append("")
            continue
        lead = sum(steps[i][0] - base[i][0] for i in ii) / len(ii)
        rows.append((name, lo, hi, lead, head_start((lo + hi) / 2, lead)))
        cells.append(f"{lead:+.4f}")
    if any(cells):
        print(f"| {lo:,}–{hi:,} | " + " | ".join(cells) + " |")
print("\n**Head start in steps (how much later the baseline's smoothed training loss reaches the run's level)**\n")
print("| Steps | " + " | ".join(name for name, _, _ in runs) + " |")
print("|---|" + "---:|" * len(runs))
for lo, hi in RANGES:
    cells = [next((f"{h:.0f}" if h is not None else "beyond" for n, a, b, _, h in rows if n == name and (a, b) == (lo, hi)), "")
             for name, _, _ in runs]
    if any(cells):
        print(f"| {lo:,}–{hi:,} | " + " | ".join(cells) + " |")
print("\n**Gradient norm (mean over the steps)**\n")
print("| Steps | baseline | " + " | ".join(name for name, _, _ in runs) + " |")
print("|---|---:|" + "---:|" * len(runs))
for lo, hi in RANGES:
    cells = []
    for steps in [base] + [steps for _, steps, _ in runs]:
        ii = [i for i in range(lo, hi + 1) if i in steps]
        cells.append(f"{sum(steps[i][1] for i in ii) / len(ii):.4f}" if len(ii) == hi - lo + 1 else "")
    if any(cells[1:]):
        print(f"| {lo:,}–{hi:,} | " + " | ".join(cells) + " |")
evals = sorted({s for _, _, val in runs for s in val if s > 1000})
print("\n**Validation loss** (same slices of the validation data only within: all runs and the control at "
      "1,100-1,300; top 25% and whole step x 0.5 at 1,400-2,000; baseline and online control are on different "
      "slices from 1,500 on)\n")
print("| Step | baseline or control | " + " | ".join(name for name, _, _ in runs) + " |")
print("|---|---:|" + "---:|" * len(runs))
for s in evals:
    ref = ctl_val.get(s, base_val.get(s))
    print(f"| {s:,} | " + (f"{ref:.4f}" if ref else "") + " | " + " | ".join(f"{val[s]:.4f}" if s in val else "" for _, _, val in runs) + " |")
if args.csv:
    with open(args.csv, "w") as f:
        f.write("run,first_step,last_step,paired_training_loss_lead,head_start_steps\n")
        for name, lo, hi, lead, h in rows:
            f.write(f"{name},{lo},{hi},{lead:.6f},{'' if h is None else round(h, 1)}\n")
