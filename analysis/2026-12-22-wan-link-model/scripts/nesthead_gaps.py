"""Brief S3 (way 3): paired lm-loss gap of the `nesthead` runs against the control on the same batches.

Standard library only. Reads Megatron job logs (the "iteration N/ M | ... | lm loss: ... | grad norm: ..."
lines of rank 0), writes

    <out>/gaps.csv   one row per step: control loss, and per run its loss and gap
    <out>/gaps.md    means per window with standard errors, signs, the gap in control steps, grad norms

usage (repo root):
    python3.11 analysis/2026-12-22-wan-link-model/scripts/nesthead_gaps.py OUT CONTROL_LOG \
        --windows 502-515,516-560,561-620 [--repeat LABEL=LOG ...] LABEL=LOG [LABEL=LOG ...]

--repeat LABEL=LOG: a second run of LABEL's command (the 15-step smoke); the largest loss difference on
the common steps is printed as the run-to-run level.

The standard error uses the lag-1 autocorrelation r1 of the per-step gaps: n_eff = n (1 − r1) / (1 + r1)
for r1 > 0, else n. "Steps behind" = gap / (−slope), slope = least-squares slope of the control's loss
per step over the window widened by 20 steps on each side.
"""
import argparse
import csv
import os
import re
import statistics as st

LOSS = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+)")
GNORM = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| grad norm: ([0-9.]+)")


def parse(path, pat):
    d = {}
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if m:
            d[int(m.group(1))] = float(m.group(2))
    return d


def stats(x):
    n = len(x)
    m = st.mean(x)
    sd = st.stdev(x)
    den = sum((v - m) ** 2 for v in x)
    r1 = sum((x[i] - m) * (x[i + 1] - m) for i in range(n - 1)) / den if den > 0 else 0.0
    neff = n * (1 - r1) / (1 + r1) if r1 > 0 else n
    return m, sd / neff ** 0.5, r1, sum(v > 0 for v in x), n


def slope(ctl, a, b):
    xs = [s for s in range(a - 20, b + 21) if s in ctl]
    ys = [ctl[s] for s in xs]
    mx, my = st.mean(xs), st.mean(ys)
    return sum((u - mx) * (v - my) for u, v in zip(xs, ys)) / sum((u - mx) ** 2 for u in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("control")
    ap.add_argument("runs", nargs="+", help="LABEL=LOG")
    ap.add_argument("--windows", default="502-515,516-560,561-620")
    ap.add_argument("--repeat", action="append", default=[], help="LABEL=LOG of a second run of LABEL")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ctl, ctl_g = parse(a.control, LOSS), parse(a.control, GNORM)
    runs = dict(r.split("=", 1) for r in a.runs)
    loss = {k: parse(v, LOSS) for k, v in runs.items()}
    gn = {k: parse(v, GNORM) for k, v in runs.items()}
    steps = sorted(set().union(*[set(d) for d in loss.values()]))
    windows = [tuple(int(v) for v in w.split("-")) for w in a.windows.split(",")]

    with open(os.path.join(a.out, "gaps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "control_lm_loss"] + [c for k in runs for c in (f"{k}_lm_loss", f"{k}_gap")])
        for s in steps:
            row = [s, f"{ctl[s]:.6f}"]
            for k in runs:
                row += [f"{loss[k][s]:.6f}", f"{loss[k][s] - ctl[s]:+.6f}"] if s in loss[k] else ["", ""]
            w.writerow(row)

    L = ["# Brief S3: paired lm-loss gap of the `nesthead` runs against the control", ""]
    L += [f"Control: `{os.path.basename(a.control)}`", ""]
    for k, v in runs.items():
        L.append(f"- `{k}`: `{os.path.basename(v)}`, steps {min(loss[k])}–{max(loss[k])} ({len(loss[k])} steps), "
                 f"gap at step {min(loss[k])}: {loss[k][min(loss[k])] - ctl[min(loss[k])]:+.6f}")
    L += ["", "## Mean gap per window (run − control; ± standard error with the lag-1 correction)", "",
          "| window | control slope per step | " + " | ".join(f"{k}: gap | steps with gap > 0 | steps behind" for k in runs) + " |",
          "|---|---:|" + "---:|---:|---:|" * len(runs)]
    for lo, hi in windows:
        sl = slope(ctl, lo, hi)
        cells = []
        for k in runs:
            if not all(s in loss[k] for s in range(lo, hi + 1)):
                cells += ["incomplete", "", ""]
                continue
            m, se, r1, pos, n = stats([loss[k][s] - ctl[s] for s in range(lo, hi + 1)])
            cells += [f"{m:+.4f} ± {se:.4f}", f"{pos} / {n}", f"{m / -sl:.1f}"]
        L.append(f"| {lo}–{hi} | {sl:+.5f} | " + " | ".join(cells) + " |")
    ks = list(runs)
    if len(ks) >= 2:
        L += ["", "## Difference between the runs (second − first)", "", "| window | difference | steps > 0 |", "|---|---:|---:|"]
        for lo, hi in windows:
            if all(s in loss[k] for k in ks[:2] for s in range(lo, hi + 1)):
                m, se, r1, pos, n = stats([loss[ks[1]][s] - loss[ks[0]][s] for s in range(lo, hi + 1)])
                L.append(f"| {lo}–{hi} | {m:+.4f} ± {se:.4f} | {pos} / {n} |")
    L += ["", "## Gradient norm (mean over the window, as printed in the job log)", "",
          "| window | control | " + " | ".join(runs) + " |", "|---|---:|" + "---:|" * len(runs)]
    for lo, hi in windows:
        rng = range(lo, hi + 1)
        L.append(f"| {lo}–{hi} | {st.mean(ctl_g[s] for s in rng):.3f} | " + " | ".join(
            f"{st.mean(gn[k][s] for s in rng):.3f}" if all(s in gn[k] for s in rng) else "incomplete" for k in runs) + " |")
    if a.repeat:
        L += ["", "## Run-to-run level (the 15-step smoke against the 120-step run, same command and batches)", "",
              "| run | common steps | max abs loss difference | mean abs |", "|---|---:|---:|---:|"]
        for r in a.repeat:
            k, v = r.split("=", 1)
            d2 = parse(v, LOSS)
            common = sorted(set(d2) & set(loss[k]))
            diffs = [abs(d2[s] - loss[k][s]) for s in common]
            L.append(f"| {k} | {common[0]}–{common[-1]} | {max(diffs):.6f} | {st.mean(diffs):.6f} |")
    L += ["", "## Every 10th step", "", "| step | control | " + " | ".join(runs) + " |", "|---:|---:|" + "---:|" * len(runs)]
    for s in steps:
        if s % 10 == 0 or s in (steps[0], steps[1], steps[-1]):
            L.append(f"| {s} | {ctl[s]:.6f} | " + " | ".join(f"{loss[k][s] - ctl[s]:+.4f}" if s in loss[k] else "–" for k in runs) + " |")
    open(os.path.join(a.out, "gaps.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
