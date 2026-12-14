"""Hand-back tables T1-T4 for one model's ping-pong front, and paired training-loss comparisons with
reference runs (standard library only).

    python3.11 tables_model.py --data analysis/2026-12-08-pingpong-scaling/data/35b --model 35b-a3b \
        --joblog logs/<monitor job log> \
        --pair "monitor - 3708048|logs/<monitor log>|logs/<3708048 log>" [--pair ...] > .../data/35b/tables.md

Inputs: front_windows.csv / front_onset.csv written by pingpong_front.py (any window width; windows
that run past the log are flagged), the monitor run's job log (learning rate at the onset steps) and,
per --pair "LABEL|A|B", two job logs whose training lm loss and grad norm are compared per step
(A - B) over the steps both logged, in 100-step blocks: mean, SE = sd/sqrt(n), lag-1 autocorrelation
rho1 and SE_AR1 = SE * sqrt((1 + rho1) / (1 - rho1)); the mean of the block means with the SE across
blocks (robust to correlation within a block). Generalises scripts/tables_0p8b.py (0.8B only).
"""
import argparse
import csv
import math
import os
import re
from collections import defaultdict

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
ITER_RE = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?learning rate: ([0-9.Ee+-]+) \|.*?lm loss: ([0-9.Ee+-]+) \|"
                     r".*?grad norm: ([0-9.Ee+-]+) \|")
# T4 order and notes per model (kinds as named by pingpong_front.py's KINDS table)
T4 = {
    "0.8b": (["MLP fc1", "MLP fc2", "GDN in_proj", "GDN out_proj + attn proj + eh_proj", "attn Q", "attn gate", "attn K",
              "attn V"],
             "1024×2048 = GDN out_proj + attention proj + eh_proj together; the MTP layer shares the main layers' shapes."),
    "9b": (["MLP fc1", "MLP fc2", "GDN in_proj", "GDN out_proj + attn proj", "attn Q", "attn gate", "attn K", "attn V",
            "eh_proj"],
           "4096×4096 (whole) = GDN out_proj + attention proj together; eh_proj (4096×8192) is the MTP layer's input "
           "projection; the MTP layer's other matrices share the main layers' shapes and are counted with them."),
    "35b-a3b": (["MoE expert fc1 (+ shared)", "MoE expert fc2 (+ shared)", "attn Q", "attn gate", "attn K", "attn V",
                 "GDN in_proj", "GDN out_proj + attn proj + eh_proj", "router", "shared-expert gate"],
                "Routed experts: fc1 1024×2048 and fc2 2048×512, 256 per layer; the shared expert has the same shapes "
                "(1 of 257 matrices per layer in these groups) and cannot be separated. 2048×4096 = GDN out_proj + "
                "attention proj + eh_proj (all the same shape). Router 256×2048 and shared-expert gate 1×2048 (one "
                "singular direction: rank 1 only). The MTP layer's matrices share the main layers' shapes and are "
                "counted with them."),
}


def edge(f):
    f = float(f)
    if f == 0:
        return "none"
    # bin edges are rank 1, 1%, 2%, ...: a front below 1% is the rank-1 bin alone (its share depends on k)
    return "rank 1" if f < 0.01 else f"{100 * f:.0f}%"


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
    it = {}
    for line in open(path, errors="replace"):
        m = ITER_RE.search(line)
        if m:
            it[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return it


def mean_se(d):
    """mean, naive SE, lag-1 autocorrelation, AR(1)-corrected SE, sd."""
    n = len(d)
    m = sum(d) / n
    var = sum((x - m) ** 2 for x in d) / (n - 1) if n > 1 else float("nan")
    se = math.sqrt(var / n)
    c0 = sum((x - m) ** 2 for x in d)
    rho = sum((d[i] - m) * (d[i + 1] - m) for i in range(n - 1)) / c0 if c0 else 0.0
    rho_c = max(min(rho, 0.99), -0.99)
    return m, se, rho, se * math.sqrt((1 + rho_c) / (1 - rho_c)), math.sqrt(var)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def fnum(x, spec):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    return "–" if math.isnan(v) else format(v, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True, choices=sorted(T4))
    ap.add_argument("--joblog", required=True)
    ap.add_argument("--pair", action="append", default=[], help='"LABEL|A_LOG|B_LOG": A - B per step')
    ap.add_argument("--t4-centres", default="300,490")
    a = ap.parse_args()
    win = read_windows(os.path.join(a.data, "front_windows.csv"))
    ons = read_onsets(os.path.join(a.data, "front_onset.csv"))
    job = read_job(a.joblog)
    lr = {s: v[0] for s, v in job.items()}
    centres = sorted({c for k, c in win if k == "all"})
    any_row = win["all", centres[0]][0]
    width, every = int(any_row["width"]), int(any_row["every"])
    last_step = int(next(iter(ons["all"].values()))["last_step"])
    out = [f"Window width {width} line steps (stagger K = {every}); log to line step {last_step}. "
           "'~' marks a window that runs past the log (fewer steps than the width; with K > 1 its parts are not "
           "weighted equally)."]

    def span(c):
        r = win["all", c][0]
        part = "~" if int(r["steps"]) < width else ""
        return f"{part}{r['first']}–{r['last']}"

    # T1
    out.append("\n## T1. Uphill share per bin (all matrices), fronts\n")
    out.append("Uphill share = Σ uphill / Σ dirs_after over the window; front<0: deepest rank share down to which every "
               "bin has Σ after < 0; front≥0.9: every bin uphill share ≥ 0.9.\n")
    rows = []
    for c in centres:
        w = win["all", c]
        rows.append([c, span(c), f"{float(w[0]['lr']):.2e}"] + [fnum(w[b]["uphill"], ".3f") for b in range(8)]
                    + [edge(w[0]["front_neg"]), edge(w[0]["front_hop"])])
    out.append(table(["centre", "line steps", "LR"] + list(BINS) + ["front<0", "front≥0.9"], rows))
    # T2
    out.append("\n## T2. r = Σ after / Σ |after| per bin (all matrices)\n")
    rows = [[c, span(c)] + [fnum(win["all", c][b]["r"], "+.3f") for b in range(8)] for c in centres]
    out.append(table(["centre", "line steps"] + list(BINS), rows))
    # T3
    out.append("\n## T3. Onsets per bin (all matrices)\n")
    out.append(f"raw: first line step of {width} consecutive steps with the per-step value; smoothed: first step from "
               f"which the {width}-step centred moving value (complete windows) holds to the end of the log (the first "
               "step where it holds in brackets where it differs). LR from the job log at that line step.\n")

    def lr_at(s):
        return f"{lr[int(s)]:.2e}" if s not in ("", None) and int(s) in lr else "–"

    rows = []
    for b in range(8):
        o = ons["all"][b]
        sm = {}
        for kind in ("neg", "hop"):
            v = o[f"onset_{kind}"] or "–"
            if o[f"first_{kind}"] and o[f"first_{kind}"] != o[f"onset_{kind}"]:
                v = f"{v} ({o[f'first_{kind}']})"
            sm[kind] = v
        rows.append([BINS[b], o["raw_neg"] or "–", sm["neg"], lr_at(o["raw_neg"]), lr_at(o["onset_neg"]),
                     o["raw_hop"] or "–", sm["hop"], lr_at(o["raw_hop"]), lr_at(o["onset_hop"] or o["first_hop"])])
    out.append(table(["bin", "after<0 raw", "after<0 smoothed", "LR raw", "LR smoothed",
                      "uphill≥0.9 raw", "uphill≥0.9 smoothed", "LR raw", "LR smoothed"], rows))
    # T4
    t4c = [int(x) for x in a.t4_centres.split(",")]
    kinds, note = T4[a.model]
    kinds = [k for k in kinds if k in ons] + sorted(k for k in ons if k != "all" and k not in kinds)
    out.append("\n## T4. Per kind of matrix: uphill ≥ 0.9 onset per bin (raw / smoothed), bottom-half uphill share\n")
    out.append(note + " 'n/a': the kind has no directions in that bin; '–': not reached by the end of the log.\n")
    if every > 1:
        out.append(f"With K = {every} a kind's per-step value exists only on the steps that score at least one of its "
                   "parts, and holds 1/K of them: for a kind with gaps (fewer parts per rank than K) the raw onset "
                   f"({width} consecutive steps) cannot be met, so a raw '–' there means 'not measurable', not 'not "
                   "reached'; where raw onsets exist they rest on noisier per-step values than at K = 1 and so tend to come later. The smoothed "
                   f"onsets ({width}-step windows, each part scored once per {every} steps) are the ones to compare "
                   "across models.\n")
    rows = []
    for k in kinds:
        r = [k]
        for b in range(8):
            has = any(float(win[k, c][b]["dirs_after"]) > 0 for c in centres if (k, c) in win)
            o = ons[k].get(b)
            r.append("n/a" if not has or o is None else f"{o['raw_hop'] or '–'} / {o['onset_hop'] or '–'}")
        for c in t4c:
            w = win.get((k, c), {}).get(7)
            r.append(fnum(w["uphill"], ".3f") if w and float(w["dirs_after"]) > 0 else "n/a")
        rows.append(r)
    out.append(table(["kind"] + list(BINS) + [f"50–100% @{c}" for c in t4c], rows))
    out.append("\nSame kinds, after < 0 onset per bin (raw / smoothed):\n")
    rows = []
    for k in kinds:
        r = [k]
        for b in range(8):
            has = any(float(win[k, c][b]["dirs_after"]) > 0 for c in centres if (k, c) in win)
            o = ons[k].get(b)
            r.append("n/a" if not has or o is None else f"{o['raw_neg'] or '–'} / {o['onset_neg'] or '–'}")
        rows.append(r)
    out.append(table(["kind"] + list(BINS), rows))
    # loss comparisons
    for item in a.pair:
        label, pa, pb = item.split("|")
        A, B = read_job(pa), read_job(pb)
        common = sorted(set(A) & set(B))
        hi_all = max(common)
        out.append(f"\n## Training lm loss and grad norm, {label}: 100-step blocks, paired per step\n")
        out.append(f"A = {os.path.basename(pa)}, B = {os.path.basename(pb)}; d = A − B over the steps both logged "
                   f"({len(common)} of {hi_all}); SE = sd(d)/√n; ρ1 = lag-1 autocorrelation; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).\n")
        rows, bms = [], []
        for lo in range(1, hi_all + 1, 100):
            steps = [s for s in common if lo <= s <= lo + 99]
            if len(steps) < 3:
                continue
            d = [A[s][1] - B[s][1] for s in steps]
            m, se, rho, se_ar, sd = mean_se(d)
            g = [A[s][2] - B[s][2] for s in steps]
            gm, gse, _, _, _ = mean_se(g)
            bms.append(m)
            rows.append([f"{lo}–{lo + 99}", len(steps), f"{sum(A[s][1] for s in steps) / len(steps):.4f}",
                         f"{sum(B[s][1] for s in steps) / len(steps):.4f}", f"{m:+.4f}", f"{se:.4f}", f"{rho:+.2f}",
                         f"{se_ar:.4f}", f"{sd:.4f}", f"{max(abs(x) for x in d):.4f}", f"{gm:+.4f} ± {gse:.4f}"])
        out.append(table(["steps", "n", "loss A", "loss B", "d mean", "SE", "ρ1", "SE_AR1", "sd(d)", "max |d|",
                          "gnorm d ± SE"], rows))
        bm, bse, _, _, _ = mean_se(bms)
        d_all = [A[s][1] - B[s][1] for s in common]
        m, se, rho, se_ar, sd = mean_se(d_all)
        first = next((s for s in common if A[s][1] != B[s][1]), None)
        lr_same = all(abs(A[s][0] - B[s][0]) <= 1e-12 for s in common)
        out.append(f"\nMean of the {len(bms)} block means: d = {bm:+.5f} ± {bse:.5f} (SE across blocks). All common "
                   f"steps: d = {m:+.5f}, SE {se:.5f}, ρ1 {rho:+.2f}, SE_AR1 {se_ar:.5f}. First step with d ≠ 0: {first}. "
                   f"Learning rate identical at all common steps: {lr_same}.")
    print("\n".join(out))


if __name__ == "__main__":
    main()
