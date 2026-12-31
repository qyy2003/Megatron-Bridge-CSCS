#!/usr/bin/env python3
"""Paired train lm-loss gap of one run against several references, in 100-step blocks, from screen_trace.py's output.

    TO=946 BLOCK=100 python3.11 -B analysis/2026-12-25-adaptive-link-codec/scripts/screen_trace.py RUN=<job> A=<job> ... > T
    python3.11 -B analysis/2026-12-30-nsdi-wan-systems/scripts/gap_blocks.py T RUN [A B ...]

screen_trace prints per step: ref-ctl (2-node reference 5598743 minus control 5566130) and <id>-ref for every id. Here:
gap(RUN, X) = (RUN-ref) - (X-ref) on the steps both have; X = "ref" (5598743) and "ctl" (5566130) are built in. Per
reference: mean gap per block (501-600, ..., last partial block) +- the Newey-West (Bartlett, lag 10) s.e. of the mean, and
the OLS slope over RUN's last 200 common steps per 100 steps +- its Newey-West (lag 10) s.e. Brief N worker A, 2026-12-30.
"""
import math
import sys

LAG = 10


def nw_var_mean(e):
    n = len(e)
    m = sum(e) / n
    u = [x - m for x in e]
    v = sum(x * x for x in u)
    for k in range(1, min(LAG, n - 1) + 1):
        v += 2 * (1 - k / (LAG + 1)) * sum(u[t] * u[t + k] for t in range(n - k))
    return m, math.sqrt(max(v, 0.0)) / n


def nw_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    x = [a - mx for a in xs]
    sxx = sum(a * a for a in x)
    b = sum(a * (c - my) for a, c in zip(x, ys)) / sxx
    u = [(c - my) - b * a for a, c in zip(x, ys)]
    g = [a * r for a, r in zip(x, u)]
    v = sum(q * q for q in g)
    for k in range(1, min(LAG, n - 1) + 1):
        v += 2 * (1 - k / (LAG + 1)) * sum(g[t] * g[t + k] for t in range(n - k))
    return 100 * b, 100 * math.sqrt(max(v, 0.0)) / sxx


def main():
    path, run, refs = sys.argv[1], sys.argv[2], sys.argv[3:]
    head, rows = None, {}
    for line in open(path):
        f = line.split()
        if f and f[0] == "step":
            head = [h[:-4] if h.endswith("-ref") else h for h in f[1:]]   # "ref-ctl" -> "ref-ctl", "<id>-ref" -> id
            continue
        if head and f and f[0].isdigit() and len(f) == len(head) + 1:
            rows[int(f[0])] = dict(zip(head, (float(x) for x in f[1:])))
        elif head and f and not f[0].isdigit():
            break                                                       # block means follow
    def rel(s, x):   # x minus the 2-node reference at step s
        r = rows[s]
        if x == "ref":
            return 0.0
        if x == "ctl":
            return -r["ref-ctl"]
        return r[x]
    steps = sorted(s for s in rows if not math.isnan(rows[s][run]))
    print(f"run {run}: steps {steps[0]}-{steps[-1]}")
    for x in ["ctl", "ref"] + refs:
        common = [s for s in steps if not math.isnan(rel(s, x))]
        gap = {s: rows[s][run] - rel(s, x) for s in common}
        cells = []
        for a in range(501, common[-1] + 1, 100):
            ss = [s for s in common if a <= s < a + 100]
            if ss:
                m, se = nw_var_mean([gap[s] for s in ss])
                cells.append(f"{ss[0]}-{ss[-1]} {m:+.4f}±{se:.4f}")
        last = common[-200:]
        b, bse = nw_slope(last, [gap[s] for s in last])
        print(f"  vs {x:5s}: " + " | ".join(cells) + f" | slope {last[0]}-{last[-1]} {b:+.4f}±{bse:.4f} per 100")


if __name__ == "__main__":
    main()
