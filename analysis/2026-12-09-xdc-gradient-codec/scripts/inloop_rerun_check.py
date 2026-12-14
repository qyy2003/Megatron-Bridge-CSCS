"""B:1.4+EF rerun (5598743) against the pass criteria: gap trend, reproducibility, f(T), noise of validation.

    python3 scripts/inloop_rerun_check.py GAP_CSV STEPS_CSV[,STEPS_CSV...] [VAL=label:gap,...]

GAP_CSV: output of inloop_gap.py (labels B0.35, E0.71, B1.4ef_rerun, B1.4ef_first).
STEPS_CSV: inloop_steps.csv files of inloop_summary.py (f(T) = (bias_shadow / bias_shadow_indep)^2,
eps trend). Prints markdown to stdout. Standard library only.
"""

import csv
import math
import sys
from collections import defaultdict


def load_gap(path):
    d = defaultdict(dict)
    with open(path) as f:
        for r in csv.DictReader(f):
            d[r["label"]][int(r["step"])] = float(r["gap"])
    return d


def mean(x):
    return sum(x) / len(x)


def ols_nw(t, y, lag=10):
    """Slope with Newey-West (Bartlett) standard error."""
    n = len(t)
    tm, ym = mean(t), mean(y)
    stt = sum((a - tm) ** 2 for a in t)
    b = sum((a - tm) * (c - ym) for a, c in zip(t, y)) / stt
    a0 = ym - b * tm
    u = [(c - a0 - b * a) * (a - tm) for a, c in zip(t, y)]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        s += 2 * w * sum(u[i] * u[i - L] for i in range(L, n))
    return b, math.sqrt(s) / stt, a0


def acf(x, lags):
    m = mean(x)
    v = sum((a - m) ** 2 for a in x)
    return [sum((x[i] - m) * (x[i - L] - m) for i in range(L, len(x))) / v for L in lags]


def sat_fit(steps, y, t0):
    """y = g_inf - c * exp(-(t - t0) / tau): grid over tau, linear LS for g_inf, c."""
    best = None
    for tau in [10 * k for k in range(3, 301)]:
        z = [math.exp(-(s - t0) / tau) for s in steps]
        zm, ym = mean(z), mean(y)
        szz = sum((a - zm) ** 2 for a in z)
        c = -sum((a - zm) * (b - ym) for a, b in zip(z, y)) / szz
        g = ym + c * zm
        sse = sum((b - g + c * a) ** 2 for a, b in zip(z, y))
        if best is None or sse < best[0]:
            best = (sse, tau, g, c)
    return best


def main():
    gap = load_gap(sys.argv[1])
    print("## Slope 801-1000 (OLS on per-step gap, Newey-West s.e. lag 10), per 100 steps\n")
    print("| run | slope | s.e. | block diff (901-1000) - (801-900) | gap 901-1000 | gap at 1000 (fit) |")
    print("|---|---:|---:|---:|---:|---:|")
    for lab in ("B0.35", "E0.71", "B1.4ef_rerun"):
        g = gap[lab]
        st = [s for s in sorted(g) if 801 <= s <= 1000]
        if len(st) < 150:
            continue
        b, se, a0 = ols_nw(st, [g[s] for s in st])
        m1 = mean([g[s] for s in st if s <= 900])
        m2 = mean([g[s] for s in st if s > 900])
        print(f"| {lab} | {100 * b:+.4f} | {100 * se:.4f} | {m2 - m1:+.4f} | {m2:+.4f} | {a0 + 1000 * b:+.4f} |")
    # slopes per 100-step window for every run
    print("\n## Slope per 100-step window (per 100 steps, NW s.e.)\n")
    print("| run | " + " | ".join(f"{w}-{w + 99}" for w in range(501, 1001, 100)) + " |")
    print("|---|" + "---:|" * 5)
    for lab in ("B0.35", "E0.71", "B1.4ef_first", "B1.4ef_rerun"):
        g = gap[lab]
        cells = []
        for w in range(501, 1001, 100):
            st = [s for s in sorted(g) if w <= s < w + 100]
            if len(st) < 50:
                cells.append("")
                continue
            b, se, _ = ols_nw(st, [g[s] for s in st])
            cells.append(f"{100 * b:+.4f} ± {100 * se:.4f}")
        print(f"| {lab} | " + " | ".join(cells) + " |")

    # saturating fits
    print("\n## Saturating fit g(t) = g_inf - c exp(-(t - t0)/tau)\n")
    print("| run | range | tau | g_inf | c | rms resid |")
    print("|---|---|---:|---:|---:|---:|")
    for lab, lo in (("B0.35", 551), ("B1.4ef_rerun", 551), ("B1.4ef_rerun", 601), ("B1.4ef_rerun", 701)):
        g = gap[lab]
        st = [s for s in sorted(g) if lo <= s <= 1000]
        sse, tau, gi, c = sat_fit(st, [g[s] for s in st], lo)
        print(f"| {lab} | {lo}-1000 | {tau} | {gi:+.4f} | {c:+.4f} | {math.sqrt(sse / len(st)):.4f} |")

    # reproducibility rerun vs first
    a, b = gap["B1.4ef_rerun"], gap["B1.4ef_first"]
    common = sorted(set(a) & set(b))
    d = {s: a[s] - b[s] for s in common}
    first_diff = next((s for s in common if d[s] != 0.0), None)
    print(f"\n## Reproducibility: rerun - first over {common[0]}-{common[-1]} ({len(common)} steps)\n")
    print(f"first step with a different loss: {first_diff}; identical steps: "
          f"{sum(1 for s in common if d[s] == 0.0)}\n")
    print("| steps | mean diff | s.d. per step | lag-1 ac | corr(rerun gap, first gap) detrended ±10 |")
    print("|---|---:|---:|---:|---:|")

    def detr(g, s, h=10):
        w = [g[k] for k in range(s - h, s + h + 1) if k in g]
        return g[s] - mean(w)

    for lo, hi in ((501, 550), (551, 600), (601, 650), (651, 700), (701, 761)):
        x = [d[s] for s in common if lo <= s <= hi]
        m = mean(x)
        sd = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))
        ac = acf(x, [1])[0]
        st = [s for s in common if lo + 10 <= s <= hi - 10] or [s for s in common if lo <= s <= hi]
        ra, rb = [detr(a, s) for s in st], [detr(b, s) for s in st]
        ma, mb = mean(ra), mean(rb)
        r = sum((p - ma) * (q - mb) for p, q in zip(ra, rb)) / math.sqrt(
            sum((p - ma) ** 2 for p in ra) * sum((q - mb) ** 2 for q in rb))
        print(f"| {lo}-{hi} | {m:+.5f} | {sd:.5f} | {ac:+.2f} | {r:.2f} |")

    # per-step gap residual around a linear trend near 1000: total and slow part
    print("\n## Per-step gap residual around a linear trend, 901-1000 (proxy for validation noise)\n")
    print("| run | s.d. resid | acf lag 1 / 2 / 5 / 10 | s.d. slow part (sqrt(acf1)·s.d.) |")
    print("|---|---:|---|---:|")
    for lab in ("B0.35", "B1.4ef_rerun"):
        g = gap[lab]
        st = [s for s in sorted(g) if 901 <= s <= 1000]
        b_, _, a0 = ols_nw(st, [g[s] for s in st])
        r = [g[s] - a0 - b_ * s for s in st]
        sd = math.sqrt(sum(v * v for v in r) / (len(r) - 2))
        ac = acf(r, [1, 2, 5, 10])
        print(f"| {lab} | {sd:.5f} | " + " / ".join(f"{v:+.2f}" for v in ac) +
              f" | {math.sqrt(max(ac[0], 0)) * sd:.5f} |")
    for lab in ("B0.35", "B1.4ef_rerun"):
        g = gap[lab]
        print(f"{lab}: per-step gap 991-1000: " + " ".join(f"{g[s]:+.4f}" for s in range(991, 1001) if s in g))

    # f(T) and eps trend from the codec step CSVs
    print("\n## f(T) = (bias_shadow / bias_shadow_indep)^2 and EF residual eps = |r| / |A|\n")
    print("| run | T=50 | 100 | 200 | 300 | 400 | last (T) | eps 502-600 | 601-700 | 701-800 | 801-900 | 901-1000 |")
    print("|---|" + "---:|" * 11)
    for path in sys.argv[2].split(","):
        rows = defaultdict(list)
        with open(path) as f:
            for r in csv.DictReader(f):
                rows[r["run"] + ("" if "rerun" not in path else "_rerun")].append(r)
        for lab, rr in rows.items():
            rr.sort(key=lambda r: int(r["step"]))
            fT = {}
            for r in rr:
                try:
                    fT[int(float(r["T"]))] = (float(r["bias_shadow"]) / float(r["bias_shadow_indep"])) ** 2
                except (ValueError, ZeroDivisionError):
                    pass
            # first segment only (T resets at a codec restart)
            cells = [f"{fT[T]:.2f}" if T in fT else "" for T in (50, 100, 200, 300, 400)]
            seg = []
            for r in rr:
                T = int(float(r["T"])) if r["T"] else 0
                if seg and T < int(float(seg[-1]["T"])):
                    break
                seg.append(r)
            Tl = int(float(seg[-1]["T"]))
            cells.append(f"{fT[Tl]:.2f} ({Tl})")
            for lo in (502, 601, 701, 801, 901):
                e = [float(r["eps"]) for r in rr if lo <= int(r["step"]) < (lo // 100 + 1) * 100 + 1 and r["eps"]]
                cells.append(f"{math.sqrt(mean([v * v for v in e])):.3f}" if e else "")
            print(f"| {lab} | " + " | ".join(cells) + " |")
    if len(sys.argv) > 3:
        print("\nValidation gaps: " + sys.argv[3])


if __name__ == "__main__":
    main()
