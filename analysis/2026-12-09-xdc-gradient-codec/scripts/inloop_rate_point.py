"""B:0.7+EF rate point (5604116) against B:1.4+EF (5598743) and B:0.35 (5592187+5593873); refit of the gap model.

    python3 scripts/inloop_rate_point.py GAP_CSV LABEL=STEPS_CSV[:RUNNAME] ... [--val=LABEL=GAP,...]

GAP_CSV: output of inloop_gap.py with labels B0.35, B1.4ef_rerun, B0.7ef (paired against 5566130).
STEPS_CSV: inloop_steps.csv of inloop_summary.py (RUNNAME = the 'run' column, default LABEL).
Prints markdown to stdout. Standard library only. Helpers from inloop_rerun_check.py.
"""

import csv
import math
import sys
from collections import defaultdict

from inloop_rerun_check import acf, load_gap, mean, ols_nw, sat_fit

RUNS = ("B0.35", "B1.4ef_rerun", "B0.7ef")


def block_nw(x, lag=10):
    """Mean with Newey-West s.e."""
    n, m = len(x), mean(x)
    u = [v - m for v in x]
    s = sum(v * v for v in u)
    for L in range(1, lag + 1):
        s += 2 * (1 - L / (lag + 1)) * sum(u[i] * u[i - L] for i in range(L, n))
    return m, math.sqrt(max(s, 0)) / n


def dip_sat_fit(steps, ys, taus_d, taus):
    """Joint fit over runs: g_r(t) = -d_r exp(-(t-501)/tau_d) + G_r (1 - exp(-(t-501)/tau)), shared taus.

    ys: list of per-run value lists on `steps`. Linear LS per run for (d_r, G_r) given the taus."""
    best = None
    for td in taus_d:
        for tau in taus:
            a = [-math.exp(-(s - 501) / td) for s in steps]
            b = [1 - math.exp(-(s - 501) / tau) for s in steps]
            saa = sum(v * v for v in a)
            sbb = sum(v * v for v in b)
            sab = sum(p * q for p, q in zip(a, b))
            det = saa * sbb - sab * sab
            sse, par = 0.0, []
            for y in ys:
                say = sum(p * q for p, q in zip(a, y))
                sby = sum(p * q for p, q in zip(b, y))
                d = (sbb * say - sab * sby) / det
                G = (saa * sby - sab * say) / det
                sse += sum((q - d * p - G * r) ** 2 for p, q, r in zip(a, y, b))
                par.append((d, G))
            if best is None or sse < best[0]:
                best = (sse, td, tau, par)
    return best


def lsq(X, y):
    """Least squares y = X beta (small dense normal equations, Gauss elimination)."""
    k = len(X[0])
    A = [[sum(r[i] * r[j] for r in X) for j in range(k)] for i in range(k)]
    b = [sum(r[i] * v for r, v in zip(X, y)) for i in range(k)]
    for i in range(k):
        p = A[i][i]
        for j in range(i + 1, k):
            f = A[j][i] / p
            for c in range(i, k):
                A[j][c] -= f * A[i][c]
            b[j] -= f * b[i]
    x = [0.0] * k
    for i in reversed(range(k)):
        x[i] = (b[i] - sum(A[i][c] * x[c] for c in range(i + 1, k))) / A[i][i]
    return x


def codec_stats(path, run):
    rr = sorted((r for r in csv.DictReader(open(path)) if r["run"] == run), key=lambda r: int(r["step"]))
    seg = []
    for r in rr:  # first codec segment (T resets at a restart)
        if seg and r["T"] and float(r["T"]) < float(seg[-1]["T"]):
            break
        seg.append(r)
    last = seg[-1]
    T = int(float(last["T"]))
    f = (float(last["bias_shadow"]) / float(last["bias_shadow_indep"])) ** 2
    rms = lambda col, sel: math.sqrt(mean([float(r[col]) ** 2 for r in sel if r[col]]))
    win = {}
    for lo in (502, 601, 701, 801, 901):
        sel = [r for r in rr if lo <= int(r["step"]) <= (lo // 100 + 1) * 100]
        win[lo] = dict(bits=mean([float(r["bits"]) for r in sel]), eps=rms("eps", sel), eA=rms("e_A", sel),
                       eOs=rms("e_O_shadow", sel), eO1=rms("e_O_1step", sel), ratio=rms("eO_over_dnoise", sel))
    return dict(T=T, f=f, bits=mean([float(r["bits"]) for r in rr]), eOs=rms("e_O_shadow", seg),
                eO1=rms("e_O_1step", seg), ratio=rms("eO_over_dnoise", seg), eps_end=win[901]["eps"],
                fT={int(float(r["T"])): (float(r["bias_shadow"]) / float(r["bias_shadow_indep"])) ** 2
                    for r in seg if r["T"]}, win=win)


def main():
    gap = load_gap(sys.argv[1])
    val = {}
    specs = []
    for a in sys.argv[2:]:
        if a.startswith("--val="):
            val = {k: float(v) for k, v in (p.split("=") for p in a[6:].split(","))}
        elif "=" in a:
            lab, rest = a.split("=", 1)
            path, _, run = rest.partition(":")
            specs.append((lab, path, run or lab))
    # ---- gap blocks + paired difference
    print("## Paired train-loss gap vs 5566130, 100-step means (Newey-West s.e., lag 10)\n")
    print("| steps | " + " | ".join(RUNS) + " | B0.7ef - B1.4ef |")
    print("|---|" + "---:|" * (len(RUNS) + 1))
    for lo in range(501, 1001, 100):
        cells = []
        for lab in RUNS:
            m, se = block_nw([gap[lab][s] for s in range(lo, lo + 100) if s in gap[lab]])
            cells.append(f"{m:+.4f} ± {se:.4f}")
        d = [gap["B0.7ef"][s] - gap["B1.4ef_rerun"][s] for s in range(lo, lo + 100)]
        m, se = block_nw(d)
        print(f"| {lo}-{lo + 99} | " + " | ".join(cells) + f" | {m:+.4f} ± {se:.4f} |")
    print("\n50-step means:\n")
    print("| steps | " + " | ".join(RUNS) + " | B0.7ef - B1.4ef |")
    print("|---|" + "---:|" * (len(RUNS) + 1))
    for lo in range(501, 1001, 50):
        cells = [f"{mean([gap[l][s] for s in range(lo, lo + 50) if s in gap[l]]):+.4f}" for l in RUNS]
        d = mean([gap["B0.7ef"][s] - gap["B1.4ef_rerun"][s] for s in range(lo, lo + 50)])
        print(f"| {lo}-{lo + 49} | " + " | ".join(cells) + f" | {d:+.4f} |")
    print("\nDip minimum (min of the 20-step running mean of the gap):\n")
    for lab in RUNS:
        g = gap[lab]
        rm = [(mean([g[k] for k in range(s - 10, s + 10)]), s) for s in range(512, 990)]
        print(f"- {lab}: {min(rm)[0]:+.4f} at step {min(rm)[1]}; first zero crossing of the running mean: "
              f"{next((s for m, s in rm if m > 0 and s > min(rm)[1]), None)}")

    # ---- slopes and trend
    print("\n## Slopes per 100 steps (OLS, NW s.e.) and trend value at 1000\n")
    print("| run | 701-800 | 801-900 | 901-1000 | 801-1000 | trend at 1000 (801-1000) |")
    print("|---|---:|---:|---:|---:|---:|")
    for lab in RUNS + ("diff",):
        g = gap[lab] if lab != "diff" else {s: gap["B0.7ef"][s] - gap["B1.4ef_rerun"][s] for s in range(501, 1001)}
        cells = []
        for lo, hi in ((701, 800), (801, 900), (901, 1000), (801, 1000)):
            st = [s for s in range(lo, hi + 1) if s in g]
            b, se, a0 = ols_nw(st, [g[s] for s in st])
            cells.append(f"{100 * b:+.4f} ± {100 * se:.4f}")
        print(f"| {lab} | " + " | ".join(cells) + f" | {a0 + 1000 * b:+.4f} |")

    # ---- saturating fits
    print("\n## Single saturating fit g = g_inf - c exp(-(t-t0)/tau) (per run)\n")
    print("| run | range | tau | g_inf | rms resid |")
    print("|---|---|---:|---:|---:|")
    ginf = {}
    for lab in RUNS:
        for lo in (551, 601, 701):
            st = [s for s in sorted(gap[lab]) if lo <= s <= 1000]
            sse, tau, gi, c = sat_fit(st, [gap[lab][s] for s in st], lo)
            ginf.setdefault(lab, []).append(gi)
            print(f"| {lab} | {lo}-1000 | {tau} | {gi:+.4f} | {math.sqrt(sse / len(st)):.4f} |")

    # ---- dip + saturation, shared time constants
    print("\n## Dip + saturation: g = -d exp(-(t-501)/tau_d) + G (1 - exp(-(t-501)/tau)), fit 503-1000\n")
    st = list(range(503, 1001))
    taus_d = list(range(20, 401, 10))
    taus = list(range(40, 601, 10))
    print("| runs fitted jointly | tau_d | tau | run: d, G (= equilibrium gap), value at 1000 | rms resid |")
    print("|---|---:|---:|---|---:|")
    dipfit = {}
    for group in (("B1.4ef_rerun", "B0.7ef"), ("B1.4ef_rerun",), ("B0.7ef",), ("B0.35",)):
        ys = [[gap[l][s] for s in st] for l in group]
        sse, td, tau, par = dip_sat_fit(st, ys, taus_d, taus)
        cells = []
        for l, (d, G) in zip(group, par):
            v = -d * math.exp(-499 / td) + G * (1 - math.exp(-499 / tau))
            cells.append(f"{l}: {d:+.4f}, **{G:+.4f}**, {v:+.4f}")
            if len(group) == 2:
                dipfit[l] = (d, G)
        print(f"| {'+'.join(group)} | {td} | {tau} | " + "; ".join(cells) +
              f" | {math.sqrt(sse / (len(st) * len(group))):.4f} |")
    # tau profile for the joint EF fit: G as a function of a fixed tau (to show how well G is determined)
    print("\nJoint EF fit, profile over tau (tau_d re-optimized):\n")
    print("| tau | tau_d | G(B1.4ef) | G(B0.7ef) | rms resid |")
    print("|---:|---:|---:|---:|---:|")
    ys = [[gap[l][s] for s in st] for l in ("B1.4ef_rerun", "B0.7ef")]
    for tau in (100, 150, 200, 250, 300, 400):
        sse, td, _, par = dip_sat_fit(st, ys, taus_d, [tau])
        print(f"| {tau} | {td} | {par[0][1]:+.4f} | {par[1][1]:+.4f} | {math.sqrt(sse / (2 * len(st))):.5f} |")

    # ---- residual noise at the end
    print("\n## Per-step gap residual around a linear trend, 901-1000\n")
    for lab in RUNS:
        g = gap[lab]
        s9 = list(range(901, 1001))
        b_, _, a0 = ols_nw(s9, [g[s] for s in s9])
        r = [g[s] - a0 - b_ * s for s in s9]
        sd = math.sqrt(sum(v * v for v in r) / (len(r) - 2))
        ac = acf(r, [1])[0]
        print(f"- {lab}: s.d. {sd:.5f}, lag-1 ac {ac:+.2f}, slow part {math.sqrt(max(ac, 0)) * sd:.5f}; "
              f"996-1000 mean {mean([g[s] for s in range(996, 1001)]):+.4f}, trend at 1000 {a0 + 1000 * b_:+.4f}")

    # ---- codec stats
    cs = {lab: codec_stats(p, run) for lab, p, run in specs}
    print("\n## Codec statistics (first segment for f; pooled rms over steps)\n")
    print("| run | bits | e_O 1-step | e_O1/d_noise | e_O shadow | f (T) | e_O,sh^2 f | e_O1^2 | eps 901-1000 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lab, c in cs.items():
        print(f"| {lab} | {c['bits']:.3f} | {c['eO1']:.3f} | {c['ratio']:.3f} | {c['eOs']:.3f} | "
              f"{c['f']:.2f} ({c['T']}) | {c['eOs'] ** 2 * c['f']:.3f} | {c['eO1'] ** 2:.3f} | {c['eps_end']:.3f} |")
    print("\nPer 100-step window: bits / e_A / eps / e_O shadow / e_O1:\n")
    print("| run | " + " | ".join(f"{w}-{(w // 100 + 1) * 100}" for w in (502, 601, 701, 801, 901)) + " |")
    print("|---|" + "---|" * 5)
    for lab, c in cs.items():
        print(f"| {lab} | " + " | ".join(
            f"{v['bits']:.3f} / {v['eA']:.3f} / {v['eps']:.3f} / {v['eOs']:.3f} / {v['eO1']:.3f}"
            for v in c["win"].values()) + " |")
    print("\nf(T):\n")
    for lab, c in cs.items():
        print(f"- {lab}: " + ", ".join(f"T={T}: {c['fT'][T]:.2f}" for T in (50, 100, 200, 300, 400, 499)
                                       if T in c["fT"]))

    # ---- model refit on the equilibrium level
    key = {"B0.35": "B0.35", "B1.4ef_rerun": "B1.4ef", "B0.7ef": "B0.7ef"}
    feat = {}
    for lab in RUNS:
        c = cs[key[lab]]
        feat[lab] = dict(X=c["eOs"] ** 2 * c["f"], Y=c["eO1"] ** 2, E2=c["eps_end"] ** 2,
                         EF=0.0 if c["eps_end"] == 0 else 1.0)
    targets = {
        "gap 901-1000": {l: mean([gap[l][s] for s in range(901, 1001)]) for l in RUNS},
        "sat-fit g_inf (601-1000)": {l: ginf[l][1] for l in RUNS},
        "validation gap": {l: val.get(l, float("nan")) for l in RUNS},
    }
    if dipfit:  # EF runs from the joint dip+sat fit, B0.35 from its single fit
        targets["dip+sat G (EF joint)"] = {"B0.35": ginf["B0.35"][1], **{l: dipfit[l][1] for l in dipfit}}
    models = {
        "a: a X": lambda f: [f["X"]],
        "b: a X + b e_O1^2": lambda f: [f["X"], f["Y"]],
        "c: c_EF [EF] + a X": lambda f: [f["EF"], f["X"]],
        "d: a X + k eps^2": lambda f: [f["X"], f["E2"]],
    }
    print("\n## Model refit (X = e_O,shadow^2 f, Y = e_O1^2, eps^2 at 901-1000; 3 runs)\n")
    print("| target | " + " | ".join(RUNS) + " |")
    print("|---|" + "---:|" * len(RUNS))
    for t, v in targets.items():
        print(f"| {t} | " + " | ".join(f"{v[l]:+.4f}" for l in RUNS) + " |")
    print("| X | " + " | ".join(f"{feat[l]['X']:.3f}" for l in RUNS) + " |")
    print("| Y | " + " | ".join(f"{feat[l]['Y']:.3f}" for l in RUNS) + " |")
    print("| eps^2 | " + " | ".join(f"{feat[l]['E2']:.4f}" for l in RUNS) + " |")
    print()
    print("| target | model | coefficients | fitted " + " / ".join(RUNS) + " | rms resid |")
    print("|---|---|---|---|---:|")
    fits = {}
    for t, v in targets.items():
        if any(math.isnan(v[l]) for l in RUNS):
            continue
        for mname, mf in models.items():
            Xm = [mf(feat[l]) for l in RUNS]
            beta = lsq(Xm, [v[l] for l in RUNS])
            fit = [sum(p * q for p, q in zip(r, beta)) for r in Xm]
            res = math.sqrt(mean([(fv - v[l]) ** 2 for fv, l in zip(fit, RUNS)]))
            fits[(t, mname)] = beta
            print(f"| {t} | {mname} | " + ", ".join(f"{b:.4g}" for b in beta) + " | " +
                  " / ".join(f"{x:+.4f}" for x in fit) + f" | {res:.4f} |")
    # predictions at other settings (EF): alpha 0.35 extrapolated with the bench's error ratio
    b14, b07 = cs["B1.4ef"], cs["B0.7ef"]
    r = 0.70  # bench e_O/d_noise ratio alpha 0.35 / alpha 0.7 (windows 494 / 1002: 0.70 / 0.705)
    fr = b07["f"] / b14["f"]
    pred = {
        "B:0.35+EF (extrap.)": dict(X=(r * b07["eOs"]) ** 2 * b07["f"] * fr, Y=(r * b07["eO1"]) ** 2,
                                    E2=(r * b07["eps_end"]) ** 2, EF=1.0),
        "EF, zero codec error": dict(X=0.0, Y=0.0, E2=0.0, EF=1.0),
    }
    print("\nPredictions (EF; B:0.35+EF errors = B:0.7+EF's x 0.70, the bench ratio; f scaled like 1.4 -> 0.7):\n")
    print("| target | model | " + " | ".join(pred) + " |")
    print("|---|---|" + "---:|" * len(pred))
    for (t, mname), beta in fits.items():
        mf = models[mname]
        print(f"| {t} | {mname} | " + " | ".join(
            f"{sum(p * q for p, q in zip(mf(f), beta)):+.4f}" for f in pred.values()) + " |")


if __name__ == "__main__":
    main()
