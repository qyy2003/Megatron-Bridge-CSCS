"""How far down the ranks Muon's step ping-pongs, by training step (standard library only).

    python3 pingpong_front.py --run 0.8b-ppmon:0.8b:<run>/logs/spectral_adapt[:K] [--joblog 0.8b-ppmon:<job log> ...] \
        [--run 9b-ppmon:9b:<dir> ...] [--windows 25,50,75,100,150,200,300,400,500,750,1000] [--width W] \
        [--max-step N] [--out analysis/2026-12-08-pingpong-scaling/data]

Input: the per-rank logs adapt_r<rank>.csv of MUON_SPECTRAL=adapt (patch set muon-spectral,
SpectralStepAdapter), one line per step, shape group (rows, cols, part) and rank bin of the Nesterov
momentum's singular directions (rank 1, to 1%, 1-2%, 2-5%, 5-10%, 10-25%, 25-50%, 50-100%):

    after, abs_after  slope of the loss along the previous measured step's directions from this line's
                      gradient, summed over directions, and the same with absolute values
                      (negative after = that step went beyond the optimum)
    uphill            number of those directions with a negative slope
    dirs_after        number of directions scored in this line (denominator of the three above);
                      logs written before the measurement stagger have no such column: there it is the
                      previous line's dirs (every matrix was measured on every step)
    before_in         in-sample slope before the step along this line's own directions (dirs)

Steps are the log's line steps: step s is the step whose gradient scores the step taken just before
it (as in adapt_summary.py and REPORT_PINGPONG.md: "rank 1 turns at step 57").

Window width. With the measurement stagger (MUON_ADAPT_EVERY=K) each matrix part is measured once
per K steps, so only a window of a multiple of K steps weights every part equally. The default width
is therefore per run the smallest multiple of the run's K that is >= 20 (K = 1 or 4: 20; K = 24: 24).
K comes from the --run field (LABEL:MODEL:LOG_DIR:K), else from the job log's "adapter created
(..., every K, ...)" lines (--joblog), else from the adapter log itself (the smallest period with which
the number of matrices armed per step repeats in every rank file and shape group). --width W overrides
the default (flagged when it is not a multiple of K). The width used is printed.

Per window of width W centred on each --windows step c (line steps s in [c - W//2 + 1, c - W//2 + W];
for even W [c - W/2 + 1, c + W/2]; windows that run past the log are marked "~") and per bin:

    uphill share         sum uphill / sum dirs_after
    r                    sum after / sum abs_after (-1: every direction uphill after the step)
    after / before(in)   sum of after of line s over sum of before_in of line s - 1 (the same matrices,
                         also with the stagger, where line s scores exactly the parts armed in s - 1)

Two fronts per window, the largest cumulative rank share (upper edge of a bin, from the top) up to
which every bin has
    front_neg            sum after < 0     ("past the optimum on average")
    front_hop            uphill share >= 0.9 ("hops almost symmetrically")
Per bin the onset steps: the first step from which the W-step centred moving sum of after (complete
windows only) stays negative to the end of the log (onset_neg; first_neg = the first step where it is
negative), and the same for the moving uphill share >= 0.9 (onset_hop, first_hop). The centred sum
moves a sharp turn up to W/2 steps earlier; raw_neg / raw_hop are the first step from which the
unsmoothed per-step value holds for W steps in a row (with K > 1 a per-step value covers 1/K of the
parts). The same per kind of matrix
(shape groups mapped to kinds per model; shapes that several kinds share are reported together).
The learning rate at each window's centre comes from the job logs (--joblog), else from the schedule
(linear warmup to 3e-4 over 500 steps; flagged "sched").

--max-step N ignores log lines after line step N (to compare runs of different length: the
"stays to the end" onsets depend on where the log ends).

Both mock datacenters hold and log every matrix, so each matrix is counted twice; the ratios do not
change. Output per run label: <out>/<label>/front_summary.txt, front_windows.csv, front_onset.csv.
"""
import argparse
import bisect
import csv
import glob
import math
import os
import re
from collections import defaultdict

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
EDGES = (None, 0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)  # cumulative rank share at a bin's upper edge
SUMS = ("matrices", "dirs", "after", "abs_after", "before_in", "uphill", "dirs_after", "mats_after")

# (rows, cols, part) -> kind. part = index of the separately orthogonalized block of the attention
# QKV matrix (0 Q, 1 output gate, 2 K, 3 V), -1 for a whole matrix. Shapes that several kinds share
# carry all of them. The multi-token-prediction (MTP) layer has the main layers' shapes.
KINDS = {
    "0.8b": {
        (7168, 1024, -1): "MLP fc1", (1024, 3584, -1): "MLP fc2",
        (8224, 1024, -1): "GDN in_proj", (1024, 2048, -1): "GDN out_proj + attn proj + eh_proj",
        (2048, 1024, 0): "attn Q", (2048, 1024, 1): "attn gate", (512, 1024, 2): "attn K", (512, 1024, 3): "attn V",
    },
    "9b": {
        (24576, 4096, -1): "MLP fc1", (4096, 12288, -1): "MLP fc2",
        (12352, 4096, -1): "GDN in_proj", (4096, 4096, -1): "GDN out_proj + attn proj",
        (4096, 4096, 0): "attn Q", (4096, 4096, 1): "attn gate", (1024, 4096, 2): "attn K", (1024, 4096, 3): "attn V",
        (4096, 8192, -1): "eh_proj",
    },
    "35b-a3b": {
        (1024, 2048, -1): "MoE expert fc1 (+ shared)", (2048, 512, -1): "MoE expert fc2 (+ shared)",
        (12352, 2048, -1): "GDN in_proj", (2048, 4096, -1): "GDN out_proj + attn proj + eh_proj",
        (4096, 2048, 0): "attn Q", (4096, 2048, 1): "attn gate", (512, 2048, 2): "attn K", (512, 2048, 3): "attn V",
        (256, 2048, -1): "router", (1, 2048, -1): "shared-expert gate",
    },
}
DEFAULT_WINDOWS = "25,50,75,100,150,200,300,400,500,750,1000"
EVERY_RE = re.compile(r"adapter created \(.*?\bevery (\d+)\b")
DEFAULT_MIN_WIDTH = 20
ITER_RE = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?learning rate: ([0-9.Ee+-]+) \|.*?lm loss: ([0-9.Ee+-]+) \|")


def ratio(a, b):
    return a / b if b else float("nan")


def kind_of(model, group):
    return KINDS.get(model, {}).get(group, f"other {group[0]}x{group[1]}" + ("" if group[2] < 0 else f" p{group[2]}"))


def read_logs(log_dir, max_step=None, ranks=None):
    """per[(step, group, bin)] = sums; groups; number of rank files (lines after max_step ignored; only the
    rank files adapt_r<R>.csv with R in ranks, if given, e.g. one pipeline stage)."""
    files = sorted(glob.glob(os.path.join(log_dir, "adapt_r*.csv")))
    if ranks is not None:
        files = [p for p in files if int(re.search(r"adapt_r(\d+)\.csv$", p).group(1)) in ranks]
    if not files:
        raise SystemExit(f"no adapt_r*.csv in {log_dir}")
    per = defaultdict(lambda: defaultdict(float))
    armed = defaultdict(dict)  # (file index, group) -> {step: matrices armed}, for infer_every
    staggered = True
    for fi, path in enumerate(files):
        rows = [r for r in csv.DictReader(open(path)) if max_step is None or int(r["step"]) <= max_step]
        if rows and "dirs_after" not in rows[0]:  # log from before the stagger: every matrix every step
            staggered = False
            prev = {}
            for row in rows:
                key = (int(row["step"]), int(row["rows"]), int(row["cols"]), int(row["part"]), int(row["bin"]))
                prev[key] = (int(row["dirs"]), int(row["matrices"]))
            for row in rows:
                s, g = int(row["step"]), (int(row["rows"]), int(row["cols"]), int(row["part"]))
                d, mtx = prev.get((s - 1, *g, int(row["bin"])), (0, 0))
                row["dirs_after"], row["mats_after"] = d, mtx
        for row in rows:
            s, b = int(row["step"]), int(row["bin"])
            g = (int(row["rows"]), int(row["cols"]), int(row["part"]))
            v = per[s, g, b]
            for name in SUMS:
                v[name] += float(row[name])
            if b == 0:
                armed[fi, g][s] = int(row["matrices"])
    groups = sorted({g for _, g, _ in per})
    return per, groups, len(files), staggered, armed


def infer_every(armed, steps, kmax=64):
    """Smallest K with which the number of matrices armed per step repeats in every rank file and shape
    group (each part is armed once per K steps); None if the log is shorter than 2K for every candidate."""
    steps = sorted(steps)
    present = set(steps)
    for k in range(1, kmax + 1):
        if len(steps) < 2 * k:
            return None
        if all(seq.get(s, 0) == seq.get(s + k, 0) for seq in armed.values() for s in steps if s + k in present):
            return k
    return None


def joblog_every(paths):
    """Set of K values in the job logs' "[spectral-adapt] rank R: adapter created (..., every K, ...)" lines."""
    ks = set()
    for path in paths:
        for line in open(path, errors="replace"):
            if "adapter created" in line:
                m = EVERY_RE.search(line)
                if m:
                    ks.add(int(m.group(1)))
    return ks


def window_bounds(c, width):
    lo = c - width // 2 + 1
    return lo, lo + width - 1


def read_joblogs(paths):
    lr, loss = {}, {}
    for path in paths:
        for line in open(path, errors="replace"):
            m = ITER_RE.search(line)
            if m:
                it = int(m.group(1))
                lr[it], loss[it] = float(m.group(2)), float(m.group(3))
    return lr, loss


def sched_lr(step, peak=3e-4, warmup=500):
    return peak * min(step, warmup) / warmup  # after the warmup the cosine stays within 0.1% of the peak to step 2,000


def total(per, steps, groups, b, names=SUMS):
    out = defaultdict(float)
    for s in steps:
        for g in groups:
            v = per.get((s, g, b))
            if v:
                for name in names:
                    out[name] += v[name]
    return out


def window_stats(per, steps_present, groups, lo, hi):
    """Per bin: uphill share, r, after / before(in), sums."""
    sel = [s for s in steps_present if lo <= s <= hi]
    prev = [s for s in sel if s - 1 in steps_present]
    res = []
    for b in range(len(BINS)):
        t = total(per, sel, groups, b)
        num = total(per, prev, groups, b, ("after",))["after"]
        den = total(per, [s - 1 for s in prev], groups, b, ("before_in",))["before_in"]
        res.append({"steps": len(sel), "dirs": t["dirs"], "dirs_after": t["dirs_after"], "after": t["after"],
                    "abs_after": t["abs_after"], "before_in": t["before_in"], "uphill": ratio(t["uphill"], t["dirs_after"]),
                    "r": ratio(t["after"], t["abs_after"]), "after_over_before_in": ratio(num, den)})
    return res


def fronts(stats):
    """Largest cumulative rank share (bin edge, from the top) up to which every bin is past the optimum on
    average (front_neg) / hops almost symmetrically (front_hop). Rank 1's edge is its share of the directions."""
    dirs = sum(x["dirs"] for x in stats) or sum(x["dirs_after"] for x in stats)
    edges = list(EDGES)
    edges[0] = ratio(stats[0]["dirs"] or stats[0]["dirs_after"], dirs)
    out = []
    for test in (lambda x: x["dirs_after"] > 0 and x["after"] < 0, lambda x: x["dirs_after"] > 0 and x["uphill"] >= 0.9):
        f = 0.0
        for b, x in enumerate(stats):
            if not test(x):
                break
            f = edges[b]
        out.append(f)
    return out


def onsets(per, steps_present, groups, width):
    """Per bin: (onset_neg, first_neg, onset_hop, first_hop) from centred moving sums over `width` steps, and
    (raw_neg, raw_hop): the first step from which the unsmoothed per-step value holds for `width` steps in a row."""
    steps = sorted(steps_present)
    res = []
    for b in range(len(BINS)):
        a = {s: 0.0 for s in steps}
        up = {s: 0.0 for s in steps}
        da = {s: 0.0 for s in steps}
        for s in steps:
            for g in groups:
                v = per.get((s, g, b))
                if v:
                    a[s] += v["after"]
                    up[s] += v["uphill"]
                    da[s] += v["dirs_after"]
        pa, pu, pd = [0.0], [0.0], [0.0]  # prefix sums over the sorted steps
        for s in steps:
            pa.append(pa[-1] + a[s])
            pu.append(pu[-1] + up[s])
            pd.append(pd[-1] + da[s])
        neg, hop = {}, {}
        for s in steps:
            lo, hi = window_bounds(s, width)
            i, j = bisect.bisect_left(steps, lo), bisect.bisect_right(steps, hi)
            if j - i < width:  # complete windows only (with the stagger a partial one weights the parts unevenly)
                continue
            sd = pd[j] - pd[i]
            if sd == 0:
                continue
            neg[s] = pa[j] - pa[i] < 0
            hop[s] = (pu[j] - pu[i]) / sd >= 0.9
        row = []
        for flags in (neg, hop):
            keys = sorted(flags)
            onset = None
            for s in reversed(keys):
                if flags[s]:
                    onset = s
                else:
                    break
            first = next((s for s in keys if flags[s]), None)
            row += [onset, first]
        for test in (lambda s: da[s] > 0 and a[s] < 0, lambda s: da[s] > 0 and up[s] / da[s] >= 0.9):
            raw, run = None, 0
            for s in steps:
                run = run + 1 if test(s) else 0
                if run == width:
                    raw = steps[steps.index(s) - width + 1]
                    break
            row.append(raw)
        res.append(row)
    return res


def fmt(x, spec="+.3f"):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def edge_str(f):
    if f == 0:
        return "none"
    return f"{100 * f:.1f}%" if f < 0.01 else f"{100 * f:.0f}%"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True,
                    help="LABEL:MODEL:LOG_DIR[:K] (MODEL 0.8b, 9b or 35b-a3b; K = measurement stagger, else from the job log / the adapter log)")
    ap.add_argument("--joblog", action="append", default=[], help="LABEL:JOB_LOG (learning rate, loss); repeatable")
    ap.add_argument("--windows", default=DEFAULT_WINDOWS)
    ap.add_argument("--width", type=int, default=None,
                    help=f"window width in line steps (default per run: smallest multiple of its K that is >= {DEFAULT_MIN_WIDTH})")
    ap.add_argument("--max-step", type=int, default=None, help="ignore log lines after this line step")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    args = ap.parse_args()
    centres = [int(x) for x in args.windows.split(",") if x]
    joblogs = defaultdict(list)
    for item in args.joblog:
        label, path = item.split(":", 1)
        joblogs[label].append(path)
    for item in args.run:
        label, model, log_dir = item.split(":", 2)
        k_field = None
        m = re.fullmatch(r"(.*):(\d+)", log_dir)
        if m and not os.path.isdir(log_dir):
            log_dir, k_field = m.group(1), int(m.group(2))
        per, groups, nfiles, staggered, armed = read_logs(log_dir, args.max_step)
        steps_present = {s for s, _, _ in per}
        first_step, last = min(steps_present), max(steps_present)
        lr, loss = read_joblogs(joblogs.get(label, []))
        k_log = joblog_every(joblogs.get(label, []))
        k_inf = infer_every(armed, steps_present)
        notes = []
        if k_field is not None:
            every, k_src = k_field, "--run field"
        elif len(k_log) == 1:
            every, k_src = next(iter(k_log)), "job log"
        elif k_inf is not None:
            every, k_src = k_inf, "inferred from the adapter log"
        else:
            every, k_src = 1, "default (no K in the job log, log too short to infer)"
        if len(k_log) > 1:
            notes.append(f"WARNING: the job logs name several K: {sorted(k_log)}")
        if k_inf is not None and k_inf != every:
            notes.append(f"WARNING: the adapter log repeats with period {k_inf}, not K = {every}")
        if args.width is None:
            width = every * math.ceil(DEFAULT_MIN_WIDTH / every)
            w_src = f"smallest multiple of K >= {DEFAULT_MIN_WIDTH}"
        else:
            width, w_src = args.width, "--width"
            if width % every:
                notes.append(f"WARNING: width {width} is not a multiple of K = {every}: the parts are not weighted equally")
        kinds = defaultdict(list)
        for g in groups:
            kinds[kind_of(model, g)].append(g)
        out_dir = os.path.join(args.out, label)
        os.makedirs(out_dir, exist_ok=True)
        wins = [(c, *window_bounds(c, width)) for c in centres if window_bounds(c, width)[0] <= last]
        # matrices per step and group at the first step where every part was armed once (stagger: sum over K steps)
        lines = [f"run {label} (model {model}): {log_dir}" + (f" (lines after step {args.max_step} ignored)" if args.max_step else ""),
                 f"{nfiles} rank files, line steps {min(steps_present)}-{last}, {len(groups)} shape groups; "
                 f"log format {'with' if staggered else 'without'} dirs_after (before the stagger: taken from the previous line)",
                 f"stagger K = {every} ({k_src}"
                 + ("" if k_src.startswith("inferred") else f"; adapter log period: {k_inf if k_inf is not None else 'too short to tell'}")
                 + "); "
                 f"window width {width} line steps ({w_src})",
                 *notes,
                 f"windows centred on {', '.join(str(c) for c, _, _ in wins)} ('~': runs past the log); "
                 "step s = the step whose gradient scores the step taken before it",
                 "both mock datacenters log every matrix: counts are twice the model's, ratios unaffected", "",
                 "shape group -> kind (matrices armed per step, summed over ranks, mean over the log):"]
        nsteps = len(steps_present)
        for g in groups:
            mats = sum(per[s, g, 0]["matrices"] for s in steps_present if (s, g, 0) in per)
            lines.append(f"  {g[0]:>6d} x {g[1]:<6d} part {g[2]:>2d}: {kind_of(model, g):38s} {mats / nsteps:9.2f}")
        lines.append("")
        wrows = []
        for kind_name, gsel in [("all", groups)] + sorted(kinds.items()):
            wstats = []
            for c, lo, hi in wins:
                st = window_stats(per, steps_present, gsel, lo, hi)
                fneg, fhop = fronts(st)
                lr_c = lr.get(c)
                lr_src = "log" if lr_c is not None else "sched"
                if lr_c is None:
                    lr_c = sched_lr(c)
                wl = [loss[s] for s in range(lo, hi + 1) if s in loss]
                wstats.append((c, lo, hi, st, fneg, fhop, lr_c, lr_src, wl))
                for b, x in enumerate(st):
                    wrows.append([label, model, kind_name, every, width, c, lo, min(hi, last), x["steps"], f"{lr_c:.4e}", lr_src,
                                  f"{sum(wl) / len(wl):.4f}" if wl else "", b, BINS[b], int(x["dirs"]), int(x["dirs_after"]),
                                  fmt(x["uphill"], ".4f"), fmt(x["r"], "+.4f"), fmt(x["after_over_before_in"], "+.4f"),
                                  f"{x['after']:.6e}", f"{x['abs_after']:.6e}", f"{x['before_in']:.6e}",
                                  f"{fneg:.4f}", f"{fhop:.4f}"])
            # text tables
            lines.append(f"== {kind_name}: " + (", ".join(f"{g[0]}x{g[1]}" + ("" if g[2] < 0 else f" p{g[2]}") for g in gsel)
                                                  if kind_name != "all" else "all matrices"))
            for title, key, spec in (("uphill share after the step", "uphill", ".2f"), ("r = sum after / sum |after|", "r", "+.2f"),
                                     ("after / before (in-sample, previous line)", "after_over_before_in", "+.2f")):
                lines.append(f"  {title}")
                lines.append(f"  {'window':>11s} {'lr':>8s} {'loss':>6s} " + " ".join(f"{n:>7s}" for n in BINS)
                             + f" {'front<0':>8s} {'front.9':>8s}")
                for c, lo, hi, st, fneg, fhop, lr_c, lr_src, wl in wstats:
                    part = "~" if hi > last or lo < first_step else " "
                    lines.append(f" {part}{lo:>5d}-{min(hi, last):<5d} {lr_c:8.2e}{'*' if lr_src == 'sched' else ' '}"
                                 f"{(sum(wl) / len(wl)) if wl else float('nan'):6.3f} "
                                 + " ".join(f"{fmt(x[key], spec):>7s}" for x in st)
                                 + f" {edge_str(fneg):>8s} {edge_str(fhop):>8s}")
            ons = onsets(per, steps_present, gsel, width)
            lines.append(f"  onset per bin ({width}-step centred moving sums, complete windows: from which step on it stays (to the end) / first step;"
                         f" raw: first step of {width} in a row with the per-step value; '-' = not reached by step {last})")
            lines.append(f"  {'':11s} " + " ".join(f"{n:>7s}" for n in BINS))
            for i, name in enumerate(("after<0 stays", "after<0 first", "up>=.9 stays", "up>=.9 first", "after<0 raw", "up>=.9 raw")):
                lines.append(f"  {name:13s}" + " ".join(f"{('-' if o[i] is None else o[i]):>7}" for o in ons))
            lines.append("")
            with open(os.path.join(out_dir, "front_onset.csv"), "a" if kind_name != "all" else "w", newline="") as f:
                w = csv.writer(f)
                if kind_name == "all":
                    w.writerow(["label", "model", "kind", "every", "width", "bin", "name", "onset_neg", "first_neg", "onset_hop",
                                "first_hop", "raw_neg", "raw_hop", "last_step"])
                for b, o in enumerate(ons):
                    w.writerow([label, model, kind_name, every, width, b, BINS[b]] + ["" if x is None else x for x in o] + [last])
        with open(os.path.join(out_dir, "front_windows.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "model", "kind", "every", "width", "centre", "first", "last", "steps", "lr", "lr_source", "lm_loss",
                        "bin", "name", "dirs", "dirs_after", "uphill", "r", "after_over_before_in", "after", "abs_after",
                        "before_in", "front_neg", "front_hop"])
            w.writerows(wrows)
        text = "\n".join(lines) + "\n"
        open(os.path.join(out_dir, "front_summary.txt"), "w").write(text)
        print(text, end="")


if __name__ == "__main__":
    main()
