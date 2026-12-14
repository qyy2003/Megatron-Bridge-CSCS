"""Hand-back tables T1-T5 for the 0.8B ping-pong front, and the monitor-vs-baseline loss comparison
(standard library only).

    python3.11 tables_0p8b.py --data analysis/2026-12-08-pingpong-scaling/data/0.8b \
        --adapt <run>/logs/spectral_adapt --joblog logs/<5566130 log> \
        --baseline logs/<5553596 log> [--control logs/<5558939 log>] > .../data/0.8b/tables.md

Inputs: front_windows.csv / front_onset.csv written by pingpong_front.py (windows and onsets), the
adapter logs (per-step uphill share for the slopes in T5), the job logs (learning rate, lm loss, grad
norm, validation). The control run (same code snapshot as the baseline, restarted from the baseline's
step-1,000 checkpoint) gives the run-to-run noise of two identical trainings over steps 1,001-1,300.
"""
import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
ITER_RE = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?learning rate: ([0-9.Ee+-]+) \|.*?lm loss: ([0-9.Ee+-]+) \|"
                     r".*?grad norm: ([0-9.Ee+-]+) \|")
VAL_RE = re.compile(r"validation loss at iteration\s+(\d+) \| lm loss value: ([0-9.Ee+-]+)")
KINDS_T4 = ("MLP fc1", "MLP fc2", "GDN in_proj", "GDN out_proj + attn proj + eh_proj", "attn Q", "attn gate", "attn K", "attn V")


def edge(f):
    f = float(f)
    if f == 0:
        return "none"
    return f"{100 * f:.1f}%" if f < 0.01 else f"{100 * f:.0f}%"


def read_windows(path):
    w = defaultdict(dict)  # (kind, centre) -> {bin: row}
    for row in csv.DictReader(open(path)):
        w[row["kind"], int(row["centre"])][int(row["bin"])] = row
    return w


def read_onsets(path):
    o = defaultdict(dict)  # kind -> {bin: row}
    for row in csv.DictReader(open(path)):
        o[row["kind"]][int(row["bin"])] = row
    return o


def read_job(path):
    it, val = {}, {}
    for line in open(path, errors="replace"):
        m = ITER_RE.search(line)
        if m:
            it[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
        m = VAL_RE.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
    return it, val


def per_step_uphill(adapt_dir):
    """per[(step, bin)] = [uphill, dirs_after] summed over ranks and shape groups."""
    per = defaultdict(lambda: [0.0, 0.0])
    for path in sorted(glob.glob(os.path.join(adapt_dir, "adapt_r*.csv"))):
        for row in csv.DictReader(open(path)):
            v = per[int(row["step"]), int(row["bin"])]
            v[0] += float(row["uphill"])
            v[1] += float(row["dirs_after"])
    return per


def ols_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    res = [y - my - b * (x - mx) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in res) / (n - 2)
    return b, math.sqrt(s2 / sxx)


def mean_se(d):
    """mean, naive standard error, lag-1 autocorrelation, AR(1)-corrected standard error."""
    n = len(d)
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1)
    se = math.sqrt(var / n)
    c0 = sum((x - m) ** 2 for x in d)
    rho = sum((d[i] - m) * (d[i + 1] - m) for i in range(n - 1)) / c0 if c0 else 0.0
    rho_c = max(min(rho, 0.99), -0.99)
    return m, se, rho, se * math.sqrt((1 + rho_c) / (1 - rho_c)), math.sqrt(var)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--adapt", required=True)
    ap.add_argument("--joblog", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--control", default=None)
    a = ap.parse_args()
    win = read_windows(os.path.join(a.data, "front_windows.csv"))
    ons = read_onsets(os.path.join(a.data, "front_onset.csv"))
    job, val = read_job(a.joblog)
    base, bval = read_job(a.baseline)
    centres = sorted({c for k, c in win if k == "all"})
    lr = {s: v[0] for s, v in job.items()}
    out = []

    def wrow(kind, c):
        return win[kind, c]

    def span(c):
        r = wrow("all", c)[0]
        return f"{r['first']}–{r['last']}"

    # T1
    out.append("## T1. Uphill share per bin (all matrices), fronts\n")
    out.append("Uphill share = Σ uphill / Σ dirs_after over the 20 line steps of the window; front<0: deepest rank "
               "share down to which every bin has Σ after < 0; front≥0.9: every bin uphill ≥ 0.9.\n")
    rows = []
    for c in centres:
        w = wrow("all", c)
        rows.append([c, span(c), f"{float(w[0]['lr']):.2e}"] + [f"{float(w[b]['uphill']):.3f}" for b in range(8)]
                    + [edge(w[0]["front_neg"]), edge(w[0]["front_hop"])])
    out.append(table(["centre", "line steps", "LR"] + list(BINS) + ["front<0", "front≥0.9"], rows))
    # T2
    out.append("\n## T2. r = Σ after / Σ |after| per bin (all matrices)\n")
    rows = [[c, span(c)] + [f"{float(wrow('all', c)[b]['r']):+.3f}" for b in range(8)] for c in centres]
    out.append(table(["centre", "line steps"] + list(BINS), rows))
    # T3
    out.append("\n## T3. Onsets per bin (all matrices)\n")
    out.append("raw: first line step of 20 consecutive steps with the per-step value; smoothed: first step from which the "
               "20-step centred moving value holds to step 1,000 (\"first\" in brackets where it differs). LR from the job "
               "log at that line step (the scored step was taken one step earlier, 6e-7 lower).\n")
    rows = []

    def lr_at(s):
        return f"{lr[int(s)]:.2e}" if s not in ("", None) and int(s) in lr else "–"

    for b in range(8):
        o = ons["all"][b]
        sm_hop = o["onset_hop"] or "–"
        if o["first_hop"] and o["first_hop"] != o["onset_hop"]:
            sm_hop = f"{sm_hop} ({o['first_hop']})"
        sm_neg = o["onset_neg"] or "–"
        if o["first_neg"] and o["first_neg"] != o["onset_neg"]:
            sm_neg = f"{sm_neg} ({o['first_neg']})"
        rows.append([BINS[b], o["raw_neg"] or "–", sm_neg, lr_at(o["raw_neg"]), lr_at(o["onset_neg"]),
                     o["raw_hop"] or "–", sm_hop, lr_at(o["raw_hop"]), lr_at(o["first_hop"] or o["onset_hop"])])
    out.append(table(["bin", "after<0 raw", "after<0 smoothed", "LR raw", "LR smoothed",
                      "uphill≥0.9 raw", "uphill≥0.9 smoothed", "LR raw", "LR smoothed (first)"], rows))
    # T4
    out.append("\n## T4. Per kind of matrix: uphill ≥ 0.9 onset per bin (raw / smoothed-stays), bottom-half uphill share\n")
    out.append("MTP is not separable: the log has no layer identity and the MTP layer's matrices share the main layers' "
               "shapes (and ranks, via the size-sorted bucket assignment). 1024×2048 = GDN out_proj + attention proj + "
               "eh_proj together.\n")
    rows = []
    for k in KINDS_T4:
        r = [k]
        for b in range(8):
            o = ons[k][b]
            r.append(f"{o['raw_hop'] or '–'} / {o['onset_hop'] or '–'}")
        r += [f"{float(wrow(k, c)[7]['uphill']):.3f}" for c in (300, 500, 990)]
        rows.append(r)
    out.append(table(["kind"] + list(BINS) + ["50–100% @300", "@500", "@990"], rows))
    rows = []
    for k in KINDS_T4:
        rows.append([k] + [f"{float(wrow(k, c)[b]['uphill']):.3f}" for c in (500, 990) for b in (5, 6, 7)])
    out.append("\nSame kinds, lower bins at 500 and 990:\n")
    out.append(table(["kind", "10–25% @500", "25–50% @500", "50–100% @500", "10–25% @990", "25–50% @990", "50–100% @990"], rows))
    # T5
    out.append("\n## T5. Test of (b): lower bins and front≥0.9 around the end of the warmup\n")
    rows = []
    for c in (300, 400, 500, 600, 800, 990):
        w = wrow("all", c)
        rows.append([c, span(c), f"{float(w[0]['lr']):.2e}"] + [f"{float(w[b]['uphill']):.3f}" for b in (5, 6, 7)]
                    + [f"{float(w[b]['r']):+.3f}" for b in (5, 6, 7)] + [edge(w[0]["front_hop"])])
    out.append(table(["centre", "line steps", "LR", "up 10–25%", "up 25–50%", "up 50–100%", "r 10–25%", "r 25–50%",
                      "r 50–100%", "front≥0.9"], rows))
    per = per_step_uphill(a.adapt)

    def share(s, bins):
        u = sum(per[s, b][0] for b in bins)
        d = sum(per[s, b][1] for b in bins)
        return u / d if d else float("nan")

    out.append("\nRate of change per 100 steps of the uphill share (per-step values over all matrices; OLS slope ± its "
               "standard error, and the difference of the 20-step window values; the window rate uses the windows "
               "centred on the span's ends):\n")
    rows = []
    spans = [(101, 200), (201, 300), (301, 400), (401, 500), (300, 500), (501, 600), (601, 700), (701, 800), (801, 900),
             (901, 1000), (500, 990), (501, 1000)]
    wvals = {c: float(wrow("all", c)[7]["uphill"]) for c in centres}
    for lo, hi in spans:
        xs = list(range(lo, hi + 1))
        r = [f"{lo}–{hi}", f"{lr[lo]:.2e} → {lr[hi]:.2e}"]
        for bins in ((5,), (6,), (7,)):
            b, se = ols_slope(xs, [share(s, bins) for s in xs])
            r.append(f"{100 * b:+.4f} ± {100 * se:.4f}")
        if lo in wvals and hi in wvals:
            r.append(f"{100 * (wvals[hi] - wvals[lo]) / (hi - lo):+.4f}")
        else:
            r.append("")
        rows.append(r)
    out.append(table(["steps", "LR", "10–25% per 100", "25–50% per 100", "50–100% per 100", "50–100% windows per 100"], rows))
    # Loss comparison
    out.append("\n## Monitor (5566130) vs baseline (5553596): training lm loss and grad norm, 100-step blocks\n")
    out.append("d = monitor − baseline per step (same batches); SE = sd(d)/√100; ρ1 = lag-1 autocorrelation of d; "
               "SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).\n")
    lr_same = all(abs(job[s][0] - base[s][0]) <= 1e-12 for s in range(1, 1001))
    rows = []
    allstats = {}
    for lo in range(1, 1001, 100):
        hi = lo + 99
        steps = range(lo, hi + 1)
        lm = [job[s][1] for s in steps]
        lb = [base[s][1] for s in steps]
        d = [x - y for x, y in zip(lm, lb)]
        m, se, rho, se_ar, sd = mean_se(d)
        gm = [job[s][2] for s in steps]
        gb = [base[s][2] for s in steps]
        g = [x - y for x, y in zip(gm, gb)]
        gmn, gse, grho, gse_ar, _ = mean_se(g)
        allstats[lo] = (m, se, se_ar, sd)
        rows.append([f"{lo}–{hi}", f"{sum(lm) / 100:.4f}", f"{sum(lb) / 100:.4f}", f"{m:+.4f}", f"{se:.4f}", f"{rho:+.2f}",
                     f"{se_ar:.4f}", f"{sd:.4f}", f"{max(abs(x) for x in d):.4f}",
                     f"{sum(gm) / 100:.4f}", f"{sum(gb) / 100:.4f}", f"{gmn:+.4f} ± {gse:.4f}"])
    out.append(table(["steps", "loss mon", "loss base", "d mean", "SE", "ρ1", "SE_AR1", "sd(d)", "max |d|",
                      "gnorm mon", "gnorm base", "gnorm d ± SE"], rows))
    d_all = [job[s][1] - base[s][1] for s in range(1, 1001)]
    m, se, rho, se_ar, sd = mean_se(d_all)
    for lo, hi in ((1, 1000), (501, 1000)):
        bm = [allstats[b][0] for b in range(lo, hi, 100)]
        bmean, bse, _, _, _ = mean_se(bm)
        out.append(f"\nMean of the {len(bm)} block means {lo}–{hi}: d = {bmean:+.5f} ± {bse:.5f} (SE across blocks, "
                   "robust to correlation within a block).")
    out.append(f"\nSteps 1–1,000: d = {m:+.5f}, SE {se:.5f} (ρ1 {rho:+.2f}, SE_AR1 {se_ar:.5f}). "
               f"First step with d ≠ 0: {next((s for s in range(1, 1001) if job[s][1] != base[s][1]), None)}. "
               f"Learning rate identical at all 1,000 steps: {lr_same}.")
    out.append(f"Validation: 500 {val.get(500, float('nan')):.5f} vs {bval.get(500, float('nan')):.5f} "
               f"({val.get(500, 0) - bval.get(500, 0):+.5f}); 1,000 {val.get(1000, float('nan')):.5f} vs "
               f"{bval.get(1000, float('nan')):.5f} ({val.get(1000, 0) - bval.get(1000, 0):+.5f}).")
    if a.control:
        ctl, cval = read_job(a.control)
        out.append("\nRun-to-run reference: control 5558939 (same code snapshot as 5553596, restarted from its step-1,000 "
                   "checkpoint, same batches) − 5553596:\n")
        rows = []
        for lo in (1001, 1101, 1201):
            steps = [s for s in range(lo, lo + 100) if s in ctl and s in base]
            d = [ctl[s][1] - base[s][1] for s in steps]
            m, se, rho, se_ar, sd = mean_se(d)
            g = [ctl[s][2] - base[s][2] for s in steps]
            gmn, gse, _, _, _ = mean_se(g)
            rows.append([f"{lo}–{lo + 99}", len(steps), f"{m:+.4f}", f"{se:.4f}", f"{rho:+.2f}", f"{se_ar:.4f}", f"{sd:.4f}",
                         f"{max(abs(x) for x in d):.4f}", f"{gmn:+.4f} ± {gse:.4f}"])
        out.append(table(["steps", "n", "d mean", "SE", "ρ1", "SE_AR1", "sd(d)", "max |d|", "gnorm d ± SE"], rows))
    print("\n".join(out))


if __name__ == "__main__":
    main()
