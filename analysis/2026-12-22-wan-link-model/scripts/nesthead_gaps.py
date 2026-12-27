"""Brief S3 (way 3): paired lm-loss gap of the `nesthead` runs against the control on the same batches.

Standard library only. Reads Megatron job logs (the "iteration N/ M | ... | lm loss: ... | grad norm: ..."
lines of rank 0), writes

    <out>/gaps.csv   one row per step: control loss, and per run its loss and gap
    <out>/gaps.md    means per window with standard errors, signs, the gap in control steps, grad norms

usage (repo root):
    python3.11 analysis/2026-12-22-wan-link-model/scripts/nesthead_gaps.py OUT CONTROL_LOG \
        --windows 502-515,516-560,561-620 [--nw-windows 901-1000,801-1000] [--repeat LABEL=LOG ...] \
        LABEL=LOG [LABEL=LOG ...]

--repeat LABEL=LOG: a second run of LABEL's command (a smoke or a shorter run); the largest loss
difference on the common steps is printed as the run-to-run level.

--nw-windows: per window the mean gap and the OLS slope of the gap per 100 steps, both with Newey-West
(Bartlett, lag 10) standard errors: the convention of the in-loop codec tables (`block_nw`, `ols_nw` of
analysis/2026-12-09-xdc-gradient-codec/scripts), so that the numbers compare with WORKLOG section 31.
Validation lm losses ("validation loss at iteration N | lm loss value: ...") are tabulated when the logs
have them.

The standard error uses the lag-1 autocorrelation r1 of the per-step gaps: n_eff = n (1 − r1) / (1 + r1)
for r1 > 0, else n. "Steps behind" = gap / (−slope), slope = least-squares slope of the control's loss
per step over the window widened by 20 steps on each side.
"""
import argparse
import csv
import math
import os
import re
import statistics as st

LOSS = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+)")
GNORM = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| grad norm: ([0-9.]+)")
VAL = re.compile(r"validation loss at iteration\s+(\d+)\s*\|\s*lm loss value:\s*([0-9.Ee+-]+)")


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


def mean_nw(x, lag=10):
    """Mean with Newey-West (Bartlett) s.e.: `block_nw` of inloop_rate_point.py."""
    n, m = len(x), st.mean(x)
    u = [v - m for v in x]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * sum(u[i] * u[i - L] for i in range(L, n))
    return m, math.sqrt(max(s, 0)) / n


def ols_nw(t, y, lag=10):
    """OLS slope with Newey-West (Bartlett) s.e.: `ols_nw` of inloop_rerun_check.py."""
    n = len(t)
    tm, ym = st.mean(t), st.mean(y)
    stt = sum((a - tm) ** 2 for a in t)
    b = sum((a - tm) * (c - ym) for a, c in zip(t, y)) / stt
    a0 = ym - b * tm
    u = [(c - a0 - b * a) * (a - tm) for a, c in zip(t, y)]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * sum(u[i] * u[i - L] for i in range(L, n))
    return b, math.sqrt(max(s, 0)) / stt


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
    ap.add_argument("--nw-windows", default="", help="windows for mean and slope of the gap with Newey-West s.e.")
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
    if a.nw_windows:
        L += ["", "## Mean and trend of the gap, Newey-West s.e. (Bartlett, lag 10)", "",
              "| window | " + " | ".join(f"{k}: gap | slope per 100 steps" for k in runs) + " |",
              "|---|" + "---:|---:|" * len(runs)]
        for lo, hi in (tuple(int(v) for v in w.split("-")) for w in a.nw_windows.split(",")):
            cells = []
            for k in runs:
                if not all(s in loss[k] for s in range(lo, hi + 1)):
                    cells += ["incomplete", ""]
                    continue
                t = list(range(lo, hi + 1))
                g = [loss[k][s] - ctl[s] for s in t]
                m, se = mean_nw(g)
                b, sb = ols_nw(t, g)
                cells += [f"{m:+.4f} ± {se:.4f}", f"{100 * b:+.4f} ± {100 * sb:.4f}"]
            L.append(f"| {lo}–{hi} | " + " | ".join(cells) + " |")
    cval = parse(a.control, VAL)
    rval = {k: parse(v, VAL) for k, v in runs.items()}
    its = sorted(set().union(*[set(d) for d in rval.values()]))
    if its:
        L += ["", "## Validation lm loss (from the job logs)", "", "| iteration | control | " + " | ".join(
            f"{k} | {k} − control" for k in runs) + " |", "|---:|---:|" + "---:|---:|" * len(runs)]
        for it in its:
            c = cval.get(it)
            cells = []
            for k in runs:
                v = rval[k].get(it)
                cells += [f"{v:.6f}" if v is not None else "–",
                          f"{v - c:+.6f}" if v is not None and c is not None else "–"]
            L.append(f"| {it} | " + (f"{c:.6f}" if c is not None else "–") + " | " + " | ".join(cells) + " |")
    if a.repeat:
        L += ["", "## Run-to-run level (a second run of the same command on the same batches)", "",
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
