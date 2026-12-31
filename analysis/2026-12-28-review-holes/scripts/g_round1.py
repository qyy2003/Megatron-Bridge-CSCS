#!/usr/bin/env python3
"""Brief G round 1 (analysis only, login node, standard library): regenerate every table of G_round1.md.

    cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
    python3.11 -B analysis/2026-12-28-review-holes/scripts/g_round1.py [--skip-inloop]

1. Raw tool output (the existing tools, unchanged), each file headed by the exact command:
   - data/g1r_rt_<group>.md: run_table.py (analysis/2026-12-24-band-noise-baselines/scripts) per group and control;
   - data/g1r_decay_table.md: decay_table.py decay=5710664 const=5710665 --ctl 5707219 (rate, lag-1 per 100 steps);
   - data/inloop/<job>/: inloop_summary.py (analysis/2026-12-09-xdc-gradient-codec/scripts) per codec run.
2. Derived tables -> data/g1r_tables.md (pasted into G_round1.md): means only, no Newey-West column (the seed spread
   0.0008 is the resolution of a single run's gap). Gaps come from run_table.table_rows (imported); differences of
   two runs' gaps are differences of their window means (same steps, same control). Codec error columns come from
   the inloop_summary CSVs: per 100-step window, kind "all" of inloop_kinds.csv (pooled ratios e_A, e_G, e_O shadow)
   and the mean of the per-step eps of inloop_steps.csv; |G|^2 is the mean per step of the codec CSVs' G2 summed over
   ranks and kinds of instance 0 (the exact gradient at the coded weights, same units as decay_table's "|G|^2 Muon").
   Learning-rate check: largest |printed rate of the run - printed rate of its control| over the common steps.

Queued runs are already in the lists (SB horizon 5734165, G3.2 5735458-5735462, G3.3 SB 5735463 / 5735464, screens
5735465 / 5735466): a job without a log gives an empty row; rerun the script when they finish.
"""
import csv
import glob
import math
import os
import re
import subprocess
import sys
from collections import defaultdict

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
OUT = f"{REPO}/analysis/2026-12-28-review-holes/data"
RT = f"{REPO}/analysis/2026-12-24-band-noise-baselines/scripts/run_table.py"
DT = f"{REPO}/analysis/2026-12-24-adam-profiles-decay/scripts/decay_table.py"
IL = f"{REPO}/analysis/2026-12-09-xdc-gradient-codec/scripts/inloop_summary.py"
PY = "python3.11"

# ---------------------------------------------------------------- job lists (add queued runs here)
CTL = {"s0": 5566130, "s4321": 5708350, "s8765": 5708354, "horizon": 5707219, "decay": 5710664, "const_twin": 5710665}
G1 = {  # G1.2 / G1.3: scheme X (exact gradients) + EF, 501 -> 1,000; head (top 5%) / bulk one step late
    "s0": dict(head=5734157, bulk=5734158),
    "s4321": dict(head=5734159, bulk=5734160),
    "s8765": dict(head=5734161, bulk=5734162),
}
G1_INCODEC = dict(head=5725935, bulk=5725934, B=5598743)  # brief F3, inside B:1.4 + EF, seed 0
G1_NESTHEAD = 5709457  # G1.5, MUON_SPECTRAL=nesthead:0.05, no codec, seed 0
G1_SCREENS = dict(head2=5735465, bulk2=5735466)  # G1.4, 100-step screens, seed 0 (queued)
G2_1 = {  # G2.1: SB + EF, S + EF, B:1.4 + EF, 501 -> 1,000, per seed
    "s0": dict(SB=5726057, S=5707572, B=5598743),
    "s4321": dict(SB=5734163, S=5733791, B=5708351),
    "s8765": dict(SB=5734164, S=5733792, B=5708355),
}
G2_2 = dict(S=5733851, SB=5734165)  # G2.2 horizon from step 1,000, pair 5707219 (SB queued)
G3 = {  # G3 from 5707219's step 2,000, 2,001 -> 2,500
    "decay": dict(T=5733818, L=5733820, S=5733849, head=5735458, bulk=5735460, SB=5735463),  # pair 5710664
    "const": dict(T=5733821, L=5733822, S=5733850, head=5735459, bulk=5735462, SB=5735464),  # pair 5707219
}
G3_STEP500 = dict(T=5707434, L=5707437)  # brief B / F1: N:T:0.05, N:L:0.05 from step 500, seed 0, pair 5566130
G2_3 = dict(S=(5735467, 5707572), SB=(5735468, 5726057), B=(5735469, 5598743))  # G2.3 per-band runs 501 -> 600
# (XDC_CODEC_BINS_EVERY=10) and their originals, seed 0, pair 5566130
PB = f"{REPO}/analysis/2026-12-28-review-holes/scripts/g2_perband.py"
G4 = dict(K1=5726057, K10=5740092, K50=5740093)  # G4: SB + EF, basis rebuilt every K state updates, 501 -> 1,000
G0L = dict(B=(5740094, 5598743), SB=(5740095, 5726057))  # G0 reruns with XDC_CODEC_LAGS=1 (501 -> 700), originals
G25 = dict(SB_2c=5740329, SB=5726057, B_2c=5690936)  # G2.5: SB + EF with clocks 2:5:hold; plain SB; B:1.4 + EF 2:5:hold
G0_CTLREC = 5733817  # control rerun with the gradient recorder (lags), 501 -> 700


def log_of(job):
    g = glob.glob(f"{REPO}/logs/*-{job}.log")
    return g[0] if g else None


def run_dir(job):
    lg = log_of(job)
    return os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(lg))) if lg else None


def groups():
    """(name, control job, win, [LABEL=JOB]) for run_table.py."""
    g = []
    for s in ("s0", "s4321", "s8765"):
        specs = [f"X_head_{s}={G1[s]['head']}", f"X_bulk_{s}={G1[s]['bulk']}"]
        if s == "s0":
            specs += [f"nesthead={G1_NESTHEAD}", f"B_head={G1_INCODEC['head']}", f"B_bulk={G1_INCODEC['bulk']}",
                      f"B={G1_INCODEC['B']}"] + [f"X_{k}={v}" for k, v in G1_SCREENS.items()]
        g.append((f"g1_{s}", CTL[s], 100, specs))
    for s in ("s0", "s4321", "s8765"):
        g.append((f"g21_{s}", CTL[s], 100, [f"{k}_{s}={v}" for k, v in G2_1[s].items()]))
    for w in (100, 500):
        g.append((f"g22_win{w}", CTL["horizon"], w, [f"{k}_h={v}" for k, v in G2_2.items()]))
    g.append(("g3_decay", CTL["decay"], 100, [f"{k}_decay={v}" for k, v in G3["decay"].items()]))
    g.append(("g3_const", CTL["horizon"], 100, [f"{k}_const={v}" for k, v in G3["const"].items()]))
    g.append(("g3_const_vs_twin", CTL["const_twin"], 100, [f"{k}_const={v}" for k, v in G3["const"].items()]))
    g.append(("g3_step500", CTL["s0"], 100, [f"{k}_500={v}" for k, v in G3_STEP500.items()]))
    g.append(("g14_win20", CTL["s0"], 20, [f"X_{k}={v}" for k, v in G1_SCREENS.items()]
              + [f"X_head1_s0={G1['s0']['head']}", f"X_bulk1_s0={G1['s0']['bulk']}"]))
    g.append(("g23_checks", CTL["s0"], 100, [f"{k}_{t}={j}" for k, (a, b) in G2_3.items() for t, j in (("pb", a), ("orig", b))]))
    g.append(("g4", CTL["s0"], 100, [f"SB_{k}={v}" for k, v in G4.items()]))
    g.append(("g4_win20", CTL["s0"], 20, [f"SB_{k}={v}" for k, v in G4.items()]))
    g.append(("g0l", CTL["s0"], 100, [f"{k}_{t}={j}" for k, (a, b) in G0L.items() for t, j in (("lags", a), ("orig", b))]))
    g.append(("g25", CTL["s0"], 100, [f"{k}={v}" for k, v in G25.items()]))
    g.append(("g25_win20", CTL["s0"], 20, [f"{k}={v}" for k, v in G25.items()]))
    # control against control (artefact check of the G3 pairing)
    g.append(("g3_ctl_vs_ctl", CTL["horizon"], 100, [f"decay_ctl={CTL['decay']}", f"const_twin={CTL['const_twin']}"]))
    return g


def run(cmd, path):
    res = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    with open(path, "w") as f:
        f.write("<!-- " + " ".join(c.replace(REPO + "/", "") for c in cmd) + " -->\n\n" + res.stdout)
        if res.stderr.strip():
            f.write("\n<!-- stderr:\n" + res.stderr + "-->\n")
    return res


# ---------------------------------------------------------------- derived quantities
sys.path.insert(0, os.path.dirname(RT))
import run_table  # noqa: E402  (existing tool; table_rows / parse used as imported functions)


def rows_of(ctl, win, specs):
    rows, _ = run_table.table_rows(log_of(ctl), win, specs)
    return {lab: (job, r) for lab, job, r in rows}


def f4(x):
    return "" if x is None else f"{x:+.4f}"


def wins(r):
    return [m for m, _ in r["wins"]] if r else []


def lr_series(job):
    out = {}
    lg = log_of(job)
    if not lg:
        return out
    pat = re.compile(r"iteration\s+(\d+)/.*?learning rate: ([0-9.E+-]+)")
    for line in open(lg, errors="replace"):
        m = pat.search(line)
        if m:
            out[int(m.group(1))] = float(m.group(2))
    return out


def lr_check(job, ctl):
    a, b = lr_series(job), lr_series(ctl)
    common = [s for s in a if s in b]
    return max(abs(a[s] - b[s]) for s in common) if common else None


def g2_steps(job):
    """{step: |G|^2} = codec CSV G2 summed over ranks and kinds of instance 0."""
    g2 = defaultdict(float)
    for p in glob.glob(os.path.join(run_dir(job), "logs", "xdc_codec", "xdc_r*.csv")):
        for r in csv.DictReader(open(p)):
            if r["instance"] == "0" and r["G2"] not in ("", "nan"):
                g2[int(r["step"])] += float(r["G2"])
    return g2


def inloop_steps(job):
    p = os.path.join(OUT, "inloop", str(job), "inloop_steps.csv")
    return {int(r["step"]): r for r in csv.DictReader(open(p))} if os.path.exists(p) else {}


def step_gap(job, ctl):
    """{step: lm loss of job - lm loss of ctl} (run_table.parse), {step: grad norm} of job and of ctl."""
    a, b = run_table.parse(log_of(job))[0], run_table.parse(log_of(ctl))[0]
    pat = re.compile(r"iteration\s+(\d+)/.*?grad norm: ([0-9.]+)")
    gn = []
    for j in (job, ctl):
        d = {}
        for line in open(log_of(j), errors="replace"):
            m = pat.search(line)
            if m:
                d[int(m.group(1))] = float(m.group(2))
        gn.append(d)
    return {s: float(a[s][0]) - float(b[s][0]) for s in a if s in b}, gn[0], gn[1]


def inloop_windows(job):
    """{window first step: dict(bits, e_A, e_G, e_O, eps, G2)} from data/inloop/<job>/ and the codec CSVs."""
    d = os.path.join(OUT, "inloop", str(job))
    out = defaultdict(dict)
    if not os.path.exists(os.path.join(d, "inloop_kinds.csv")):
        return out
    for r in csv.DictReader(open(os.path.join(d, "inloop_kinds.csv"))):
        if r["kind"] == "all":
            w = int(r["steps"].split("-")[0])
            out[w].update(bits=float(r["bits"]), e_A=float(r["e_A"]), e_G=float(r["e_G"]), e_O=float(r["e_O_shadow"]))
    eps = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(d, "inloop_steps.csv"))):
        s = int(r["step"])
        eps[(s - 1) // 100 * 100 + 1].append(float(r["eps"]))
    for w, v in eps.items():
        out[w]["eps"] = sum(v) / len(v)
    g2 = g2_steps(job)
    per = defaultdict(list)
    for s, v in g2.items():
        per[(s - 1) // 100 * 100 + 1].append(v)
    for w, v in per.items():
        out[w]["G2"] = sum(v) / len(v)
    return out


def decay_cols(path):
    """{(block, 'decay'|'const'): (lr first -> last, lag-1, |G|^2 Muon)} from decay_table.py's output."""
    out = {}
    for line in open(path):
        m = re.match(r"\| (\d+)-\d+ \| (decay|const) \(\d+\) \| ([^|]+) \| ([+-][0-9.]+) / ([+-][0-9.]+)[^|]*\| [^|]+\| ([0-9.]+) /", line)
        if m:
            out[(int(m.group(1)), m.group(2))] = (m.group(3).strip(), m.group(4), m.group(6), m.group(5))
    return out


def key_value():
    """The W&B key from config.sh (never printed; only used to count occurrences)."""
    for line in open(f"{REPO}/config.sh"):
        m = re.match(r'\s*(?:export\s+)?WANDB_API_KEY=["\']?([^"\'\s#]*)', line)
        if m and m.group(1) and not m.group(1).startswith("$"):
            return m.group(1)
    return None


def third_batch(R, dc):
    """G3.2 / G3.3 (runs 5735458-5735464): checks, head / bulk late and SB - S per 100 steps, decay against 5710664,
    constant rate against 5710665 (group g3_const_vs_twin; 5710665 - 5707219 is +0.0000 per window)."""
    rd_, rt_ = R["g3_decay"][1], R["g3_const_vs_twin"][1]
    key = key_value()
    md = ["## Third batch: G3.2 / G3.3 from step 2,000 (decay against 5710664, constant rate against 5710665)", ""]
    body = []
    for mode, rows, ctl in (("decay", rd_, CTL["decay"]), ("const", rt_, CTL["const_twin"])):
        for k in ("head", "bulk", "SB"):
            job, r = rows[f"{k}_{mode}"]
            if r is None:
                body.append([f"{k} {mode}", str(job), str(ctl), "no log yet"] + [""] * 5)
                continue
            n, bad = r["flags"]
            txt = open(log_of(job), errors="replace").read()
            sb = glob.glob(f"{REPO}/logs/*-{job}.sbatch")
            kc = "key not found" if key is None else str(txt.count(key) + sum(open(f, errors="replace").read().count(key) for f in sb))
            eg = ""
            if k != "SB":
                st = inloop_steps(job)
                if st:
                    ea, egs = [float(x["e_A"]) for x in st.values()], sorted(float(x["e_G"]) for x in st.values())
                    eg = f"e_A max {max(ea):.1e}; e_G median {egs[len(egs) // 2]:.3f}, max {egs[-1]:.3f}"
                else:
                    eg = "no inloop"
            body.append([f"{k} {mode}", str(job), str(ctl), f"{r['first']}-{r['last']}; gap at {r['first']} {r['g0']:+.6f} "
                         f"({'exact' if r['exact'] else 'NOT EXACT'}); skipped {r['skipped']}, nan {r['nans']}; mismatch {bad}/{n}",
                         str(txt.count("Traceback")), f"{kc} ({len(sb)} job script)", eg,
                         "" if r["bits"] is None else f"{r['bits']:.3f}", f"{lr_check(job, ctl):.1e}"])
    md += table(["run", "job", "control", "steps; checks", "tracebacks", "key count (log + script)", "X runs: e_A (message) / e_G (applied vs exact)",
                 "bits/value", "max |lr - lr of control|"], body) + [""]
    W = lambda rows, k: wins(rows[k][1]) if rows.get(k) and rows[k][1] else []  # noqa: E731
    g = lambda v, i: v[i] if i < len(v) else None  # noqa: E731
    rat = lambda a, b: "" if a is None or b is None or b <= 0 else f"{a / b:.1f}"  # noqa: E731
    sub = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
    Hd, Bd, Hc, Bc = W(rd_, "head_decay"), W(rd_, "bulk_decay"), W(rt_, "head_const"), W(rt_, "bulk_const")
    body = []
    for i in range(5):
        blk = 2001 + 100 * i
        lr, l1d, _, l2d = dc.get((blk, "decay"), ("", "", "", ""))
        _, l1c, _, l2c = dc.get((blk, "const"), ("", "", "", ""))
        body.append([f"{blk}-{blk + 99}", lr, f"{l1d} / {l2d}", f4(g(Hd, i)), f4(g(Bd, i)), rat(g(Hd, i), g(Bd, i)),
                     f"{l1c} / {l2c}", f4(g(Hc, i)), f4(g(Bc, i)), rat(g(Hc, i), g(Bc, i))])
    md += ["### G3.2 head late / bulk late (exact gradients, one step late) per 100 steps", ""]
    md += table(["steps", "lr 5710664 (first -> last)", "lag-1 / lag-2 5710664", "head decay", "bulk decay", "head/bulk decay",
                 "lag-1 / lag-2 5710665", "head const", "bulk const", "head/bulk const"], body) + [""]
    SBd, Sd, SBc, Sc = W(rd_, "SB_decay"), W(rd_, "S_decay"), W(rt_, "SB_const"), W(rt_, "S_const")
    body = []
    for i in range(5):
        blk = 2001 + 100 * i
        body.append([f"{blk}-{blk + 99}", f4(g(SBd, i)), f4(g(Sd, i)), f4(sub(g(SBd, i), g(Sd, i))),
                     f4(g(SBc, i)), f4(g(Sc, i)), f4(sub(g(SBc, i), g(Sc, i))) + (" (S spike at 2,415)" if i == 4 else "")])
    md += ["### G3.3 SB + EF against S + EF per 100 steps", ""]
    md += table(["steps", "SB decay", "S decay", "SB - S decay", "SB const", "S const", "SB - S const"], body) + [""]
    mean = lambda d, a, b: sum(d[s] for s in range(a, b + 1)) / (b - a + 1)  # noqa: E731
    if rt_["SB_const"][1] and rd_["SB_decay"][1]:
        gsb, _, _ = step_gap(G3["const"]["SB"], CTL["const_twin"])
        gs, _, _ = step_gap(G3["const"]["S"], CTL["const_twin"])
        gsbd, _, _ = step_gap(G3["decay"]["SB"], CTL["decay"])
        gsd, _, _ = step_gap(G3["decay"]["S"], CTL["decay"])
        md += [f"- SB - S over 2,401-2,414 (before the spike): constant {mean(gsb, 2401, 2414) - mean(gs, 2401, 2414):+.4f}, "
               f"decay {mean(gsbd, 2401, 2414) - mean(gsd, 2401, 2414):+.4f}; over 2,001-2,400: constant "
               f"{mean(gsb, 2001, 2400) - mean(gs, 2001, 2400):+.4f}, decay {mean(gsbd, 2001, 2400) - mean(gsd, 2001, 2400):+.4f}"]
    body = []
    for mode, rows in (("decay", rd_), ("const", rt_)):
        for k in ("head", "bulk", "SB", "S", "T", "L"):
            job, r = rows[f"{k}_{mode}"]
            if r:
                body.append([f"{k} {mode}", str(job), "" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f}",
                             "; ".join(f"{a}: {d:+.4f}" for a, (_, d) in r["val"].items() if d is not None)])
    md += ["", "### Slope over the last 200 steps and validation gap (same control as above)", ""]
    md += table(["run", "job", "slope last 200 /100 steps", "validation gap"], body) + [""]
    return md


def check_cells(job, r, key):
    """steps; checks | tracebacks | key count (log + job script) for one run_table row."""
    n, bad = r["flags"]
    txt = open(log_of(job), errors="replace").read()
    sb = glob.glob(f"{REPO}/logs/*-{job}.sbatch")
    kc = "key not found" if key is None else str(txt.count(key) + sum(open(f, errors="replace").read().count(key) for f in sb))
    return [f"{r['first']}-{r['last']}; gap at {r['first']} {r['g0']:+.6f} ({'exact' if r['exact'] else 'NOT EXACT'}); "
            f"skipped {r['skipped']}, nan {r['nans']}; mismatch {bad}/{n}", str(txt.count("Traceback")), f"{kc} ({len(sb)} script)"]


def fourth_batch(R):
    """G4: SB + EF with the shared basis rebuilt every K state updates (K = 1 / 10 / 50), 501-1,000 against 5566130."""
    key = key_value()
    rows, r20 = R["g4"][1], R["g4_win20"][1]
    md = ["## Fourth batch: G4, SB + EF with the basis rebuilt every K state updates (pair 5566130)", ""]
    body = []
    for k, job in G4.items():
        r = rows[f"SB_{k}"][1]
        if r is None:
            body.append([k, str(job), "no log yet", "", "", "", ""])
            continue
        st = inloop_steps(job)
        sec = [float(x["sec_hook"]) + float(x["sec_opt"]) for x in st.values()] if st else []
        Kv = int(k[1:])
        ref = [float(x["sec_hook"]) + float(x["sec_opt"]) for s_, x in st.items() if (s_ - 501) % Kv == 0] if st else []
        body.append([k, str(job)] + check_cells(job, r, key) + [f"{r['bits']:.3f}",
                     f"{sum(sec) / len(sec):.3f} (refresh steps {sum(ref) / len(ref):.3f}, n {len(ref)})" if sec and ref else ""])
    md += table(["K", "job", "steps; checks", "tracebacks", "key count", "bits/value",
                 "codec s per step, sec_hook + sec_opt (mean; on steps whose after_step rebuilds the basis)"], body) + [""]
    w = {k: wins(rows[f"SB_{k}"][1]) for k in G4}
    ew = {k: inloop_windows(job) for k, job in G4.items()}
    body = []
    for i in range(5):
        lo = 501 + 100 * i
        c = [w[k][i] if i < len(w[k]) else None for k in G4]
        d = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
        body.append([f"{lo}-{lo + 99}"] + [f4(x) for x in c] + [f4(d(c[1], c[0])), f4(d(c[2], c[0])), f4(d(c[1], c[2]))]
                    + [f"{ew[k].get(lo, {}).get('e_G', float('nan')):.3f}" for k in G4])
    md += table(["steps", "K=1", "K=10", "K=50", "K10 - K1", "K50 - K1", "K10 - K50", "e_G K=1", "e_G K=10", "e_G K=50"], body) + [""]
    body = []
    for k in G4:
        r = rows[f"SB_{k}"][1]
        if r:
            body.append([k, "" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f}",
                         "; ".join(f"{a}: {d_:+.4f}" for a, (_, d_) in r["val"].items() if d_ is not None)])
    md += table(["K", "slope last 200 /100 steps", "validation gap"], body) + [""]
    # first 100 steps per 20 steps: gap and mean per-step e_G
    body = []
    for k, job in G4.items():
        st = inloop_steps(job)
        eg = [(sum(float(st[s_]["e_G"]) for s_ in range(lo, lo + 20) if s_ in st) /
               max(1, sum(s_ in st for s_ in range(lo, lo + 20)))) for lo in range(501, 601, 20)] if st else []
        body.append([k, " / ".join(f"{m:+.4f}" for m in wins(r20[f"SB_{k}"][1])[:5]), " / ".join(f"{x:.3f}" for x in eg)])
    md += ["### 501-600 per 20 steps (gap; mean per-step e_G, coded steps from 502)", ""]
    md += table(["K", "gap 501-520 ... 581-600", "e_G 501-520 ... 581-600"], body) + [""]
    sys.path.insert(0, f"{REPO}/analysis/2026-12-24-horizon-seeds/scripts")
    import seed_table as stb
    rec = stb.LagRecord(stb.run_dir_of(log_of(G0_CTLREC)))
    blocks = [(max(lo, 503), lo + 19) for lo in range(501, 701, 20)] + [(503, 600), (601, 700)]
    cg = {b: stb.lag_block(rec, *b)["G2"] for b in blocks}
    body = []
    for k, job in G4.items():
        g2 = g2_steps(job)
        body.append([k] + [f"{sum(g2[s_] for s_ in range(lo, hi + 1)) / (hi - lo + 1) / cg[(lo, hi)]:.2f}" for lo, hi in blocks])
    md += ["### |G|^2 of the run (main codec CSV G2) / the control's (5733817's recorder, same steps)", ""]
    md += table(["K"] + [f"{lo}-{hi}" for lo, hi in blocks], body) + [""]
    # e_G by the age of the basis (coded steps since its build; the warm-up step 501 builds the first)
    st1 = inloop_steps(G4["K1"])
    body = []
    for k, job in G4.items():
        Kv = int(k[1:])
        if Kv == 1:
            continue
        st = inloop_steps(job)
        by = defaultdict(list)
        b1 = defaultdict(list)
        for s_, x in st.items():
            a = (s_ - 502) % Kv + 1
            g_ = (a - 1) // 10 if Kv > 10 else a - 1
            by[g_].append(float(x["e_G"]))
            if s_ in st1:
                b1[g_].append(float(st1[s_]["e_G"]))
        lab = (lambda g_: f"{10 * g_ + 1}-{10 * g_ + 10}") if Kv > 10 else (lambda g_: str(g_ + 1))
        body.append([k, " / ".join(f"{lab(g_)}: {sum(v) / len(v):.3f}" for g_, v in sorted(by.items())),
                     " / ".join(f"{sum(v) / len(v):.3f}" for _, v in sorted(b1.items()))])
    md += ["### e_G by the age of the basis (coded steps since the build), 502-1,000; K=1 on the same steps", ""]
    md += table(["K", "mean e_G per age", "K=1 on the same steps"], body) + [""]
    md.append("Per-band error: the G4 runs wrote no xdc_nb CSV (XDC_CODEC_BINS_EVERY not set), so only e_G is available.")
    md.append("")
    return md


def send_steps(job):
    """{step: (send flag, bits/value)} from the main codec CSV: send = max over rows; bits/value = mean over the
    instances of (sum bits / sum values) over ranks and kinds (as inloop_summary)."""
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    snd = defaultdict(float)
    for p in glob.glob(os.path.join(run_dir(job), "logs", "xdc_codec", "xdc_r*.csv")):
        for r in csv.DictReader(open(p)):
            st_ = int(r["step"])
            a = acc[st_][r["instance"]]
            a[0] += float(r["bits"])
            a[1] += float(r["values"])
            if r.get("send") not in (None, "", "nan"):
                snd[st_] = max(snd[st_], float(r["send"]))
    return {st_: (snd.get(st_), sum(b / v for b, v in d.values() if v) / len(d)) for st_, d in acc.items()}


def fifth_batch(R):
    """G2.5: SB + EF with two clocks 2:5:hold (5740329) beside plain SB and B:1.4 + EF with the same clocks."""
    key = key_value()
    rows, r20 = R["g25"][1], R["g25_win20"][1]
    md = ["## Fifth batch: G2.5, SB + EF with two clocks 2:5:hold (pair 5566130)", ""]
    body = []
    for k, job in G25.items():
        r = rows[k][1]
        if r is None:
            body.append([k, str(job), "no log yet"] + [""] * 6)
            continue
        ss = send_steps(job)
        st = inloop_steps(job)
        cells = []
        for flag in (0.0, 1.0):
            sel = [s_ for s_, (f_, _) in ss.items() if f_ == flag]
            cells.append(f"{sum(ss[s_][1] for s_ in sel) / len(sel):.3f} ({len(sel)})" if sel else "-")
            eg = [float(st[s_]["e_G"]) for s_ in sel if s_ in st]
            cells.append(f"{sum(eg) / len(eg):.3f}" if eg else "-")
        gp = step_gap(job, CTL["s0"])[0]
        pat = []
        for flag in (0.0, 1.0):  # the loss at step s shows the update of step s - 1
            v = [gp[s_] for s_ in gp if s_ - 1 in ss and ss[s_ - 1][0] == flag]
            pat.append(f"{sum(v) / len(v):+.4f}" if v else "-")
        par = [sum(gp[s_] for s_ in gp if s_ > 501 and s_ % 2 == m) / max(1, sum(1 for s_ in gp if s_ > 501 and s_ % 2 == m)) for m in (0, 1)]
        body.append([k, str(job)] + check_cells(job, r, key) + [f"{r['bits']:.3f}", cells[0], cells[2], cells[1], cells[3],
                     f"{pat[0]} / {pat[1]}", f"{par[0]:+.4f} / {par[1]:+.4f}"])
    md += table(["run", "job", "steps; checks", "tracebacks", "key count", "bits/value mean (job log)",
                 "bits/value head-only steps (n)", "bits/value send steps (n)", "e_G head-only", "e_G send",
                 "gap after head-only / after send step", "gap even / odd steps (502-1,000)"], body) + [""]
    body = []
    for k, job in G25.items():
        r = rows[k][1]
        if r:
            body.append([k, str(job), " / ".join(f"{m:+.4f}" for m in wins(r)), " / ".join(f"{m:+.4f}" for m in wins(r20[k][1])[:5]),
                         "" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f}",
                         "; ".join(f"{a}: {d_:+.4f}" for a, (_, d_) in r["val"].items() if d_ is not None)])
    md += table(["run", "job", "gap per 100 steps 501-1,000", "gap per 20 steps 501-600", "slope last 200 /100",
                 "validation gap"], body) + [""]
    return md


def g0_lags(R):
    """G0 reruns with XDC_CODEC_LAGS=1: lag-1 / lag-2 cosines of the exact gradient G (xdc_g CSV, instance 0 pooled
    over ranks and kinds) per window, against the control rerun 5733817's recorder (seed_table.LagRecord / lag_block,
    the same pooled definition: sum <G_t, G_t-k> / sqrt(sum |G_t|^2 sum |G_t-k|^2)); windows start at 503 so both lags
    have their predecessors in both sources."""
    sys.path.insert(0, f"{REPO}/analysis/2026-12-24-horizon-seeds/scripts")
    import seed_table as stb
    rec = stb.LagRecord(stb.run_dir_of(log_of(G0_CTLREC)))
    key = key_value()
    rows = R["g0l"][1]
    md = ["# G0 reruns with the lag terms (generated by scripts/g_round1.py)", "",
          "## Checks (gap against 5566130; the reruns against their originals over 501-600 / 601-700)", ""]
    body = []
    for k, (a, b) in G0L.items():
        ra, rb = rows[f"{k}_lags"][1], rows[f"{k}_orig"][1]
        if ra is None:
            body.append([k, str(a), "no log yet"] + [""] * 4)
            continue
        wa, wb = wins(ra), wins(rb)
        body.append([k, str(a)] + check_cells(a, ra, key) + [
            " / ".join(f"{x:+.4f} vs {y:+.4f}" for x, y in zip(wa, wb))])
    md += table(["codec", "job", "steps; checks", "tracebacks", "key count", "gap 501-600 / 601-700: rerun vs original"], body) + [""]
    data = {}
    for k, (a, _) in G0L.items():
        d = defaultdict(lambda: [0.0, 0.0, 0.0])
        for p in glob.glob(os.path.join(run_dir(a), "logs", "xdc_codec", "xdc_g_r*.csv")):
            for r in csv.DictReader(open(p)):
                if r["instance"] == "0":
                    v = d[int(r["step"])]
                    for i, c in enumerate(("G2", "gg1", "gg2")):
                        x = float(r[c]) if r[c] not in ("", "nan") else float("nan")
                        v[i] += x
        data[k] = d
    gaps = {k: step_gap(a, CTL["s0"])[0] for k, (a, _) in G0L.items()}
    wins_ = [(503, 600), (601, 700)] + [(max(lo, 503), lo + 19) for lo in range(501, 701, 20)]
    body = []
    for lo, hi in wins_:
        c = stb.lag_block(rec, lo, hi)
        row = [f"{lo}-{hi}", f"{c['wl1']:+.3f} / {c['wl2']:+.3f}", f"{c['G2']:.5f}"]
        for k in G0L:
            d = data[k]
            out = []
            for lag, col in ((1, 1), (2, 2)):
                ts = [t for t in range(lo, hi + 1) if t in d and t - lag in d and d[t][col] == d[t][col]]
                X = sum(d[t][col] for t in ts)
                out.append(X / math.sqrt(sum(d[t][0] for t in ts) * sum(d[t - lag][0] for t in ts)) if ts else float("nan"))
            g2 = sum(d[t][0] for t in range(lo, hi + 1) if t in d) / max(1, sum(t in d for t in range(lo, hi + 1)))
            gp = gaps[k]
            gl = 501 if lo == 503 else lo  # gap over the whole nominal window
            gm = sum(gp[t] for t in range(gl, hi + 1)) / (hi - gl + 1)
            row += [f"{gm:+.4f}", f"{out[0]:+.3f} / {out[1]:+.3f}", f"{g2 / c['G2']:.3f}"]
        body.append(row)
    md += ["## Lag-1 / lag-2 cosine of the exact gradient and |G|^2, codec runs against the control (5733817's recorder)", ""]
    md += table(["steps", "control lag-1 / lag-2", "control |G|^2 (mean/step)"]
                + [x for k in G0L for x in (f"{k} gap", f"{k} lag-1 / lag-2", f"{k} |G|^2 / ctl")], body) + [""]
    return md


def table(head, body):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]


def main():
    os.makedirs(os.path.join(OUT, "inloop"), exist_ok=True)
    G = groups()
    for name, ctl, win, specs in G:
        run([PY, "-B", RT, "--ctl", log_of(ctl), "--win", str(win)] + specs, f"{OUT}/g1r_rt_{name}.md")
    run([PY, "-B", DT, f"decay={CTL['decay']}", f"const={CTL['const_twin']}", "--ctl", str(CTL["horizon"]),
         "--range", "2001-2500", "--block", "100"], f"{OUT}/g1r_decay_table.md")
    run([PY, "-B", PB] + [f"{k}={a}" for k, (a, b) in G2_3.items()], f"{OUT}/g1r_perband.md")
    codec = sorted({v for s in G1.values() for v in s.values()} | set(G1_INCODEC.values()) | set(G1_SCREENS.values())
                   | {v for s in G2_1.values() for v in s.values()} | set(G2_2.values())
                   | {v for s in G3.values() for v in s.values()} | set(G3_STEP500.values()) | set(G4.values()) | set(G25.values()))
    if "--skip-inloop" not in sys.argv:
        for job in codec:
            rd = run_dir(job)
            if rd and glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_r*.csv")):
                d = os.path.join(OUT, "inloop", str(job))
                os.makedirs(d, exist_ok=True)
                subprocess.run([PY, "-B", IL, d, rd], cwd=REPO, capture_output=True, text=True)

    md = ["# Brief G round 1: derived tables (generated by scripts/g_round1.py; means only, no Newey-West column)", ""]
    R = {name: (ctl, rows_of(ctl, win, specs)) for name, ctl, win, specs in G}

    # ---- every run
    md += ["## Every run: paired train-loss gap per window, slope, validation, checks", ""]
    body = []
    for name, (ctl, rows) in R.items():
        if name in ("g22_win500", "g3_const_vs_twin", "g14_win20", "g4_win20", "g25_win20"):
            continue
        for lab, (job, r) in rows.items():
            if r is None:
                body.append([name, lab, str(job), str(ctl), "no log yet"] + [""] * 6)
                continue
            n, bad = r["flags"]
            chk = (f"{r['first']}-{r['last']}; gap at {r['first']} {r['g0']:+.6f} ({'exact' if r['exact'] else 'NOT EXACT'}); "
                   f"skipped {r['skipped']}, nan {r['nans']}; " + (f"mismatch {bad}/{n}" if n else "no codec CSV"))
            body.append([name, lab, str(job), str(ctl), chk, " / ".join(f"{m:+.4f}" for m in wins(r)),
                         "" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f}",
                         "" if r["bits"] is None else f"{r['bits']:.3f} ({r['bits_last']:.3f})",
                         "" if r["eo"] is None else f"{r['eo']:.3f}",
                         "; ".join(f"{k}: {d:+.4f}" for k, (v, d) in r["val"].items() if d is not None)])
    md += table(["group", "run", "job", "control", "steps; checks", "gap per 100 steps (from the first step)",
                 "slope last 200 /100", "bits/value (last 100)", "e_O shadow rms", "validation gap (same step)"], body) + [""]

    # ---- G1
    md += ["## G1: head late / bulk late on exact gradients, per 100 steps", ""]
    body = []
    for s in ("s0", "s4321", "s8765"):
        rows = R[f"g1_{s}"][1]
        h, b = wins(rows[f"X_head_{s}"][1]), wins(rows[f"X_bulk_{s}"][1])
        for i in range(min(len(h), len(b))):
            body.append([s, f"{501 + 100 * i}-{600 + 100 * i}", f4(h[i]), f4(b[i]), f"{h[i] / b[i]:.1f}"])
    rows = R["g1_s0"][1]
    bh, bb, bB = (wins(rows[k][1]) for k in ("B_head", "B_bulk", "B"))
    for i in range(len(bB)):
        body.append(["s0 in codec (over B)", f"{501 + 100 * i}-{600 + 100 * i}", f4(bh[i] - bB[i]), f4(bb[i] - bB[i]),
                     f"{(bh[i] - bB[i]) / (bb[i] - bB[i]):.1f}" if bb[i] - bB[i] > 0 else "n/a (bulk <= 0)"])
    md += table(["seed", "steps", "head late", "bulk late", "head / bulk"], body) + [""]
    xb, nh = wins(rows["X_bulk_s0"][1]), wins(rows["nesthead"][1])
    md += ["### G1.5 nesthead:0.05 (5709457) beside the exact bulk-late run of seed 0 (5734158)", ""]
    md += table(["steps", "exact bulk late", "nesthead:0.05", "nesthead - bulk late"],
                [[f"{501 + 100 * i}-{600 + 100 * i}", f4(xb[i]), f4(nh[i]), f4(nh[i] - xb[i])] for i in range(min(len(xb), len(nh)))]) + [""]

    # ---- G1.4 screens: late by 2 beside late by 1, per 20 steps and over 501-600
    r20, r100 = R["g14_win20"][1], R["g1_s0"][1]
    md += ["## G1.4: screens late by 2 (501-600) beside the one-step runs, per 20 steps and over 501-600", ""]
    body = []
    for lab, k100 in (("X_head2", "X_head2"), ("X_head1_s0", "X_head_s0"), ("X_bulk2", "X_bulk2"), ("X_bulk1_s0", "X_bulk_s0")):
        job, r = r20[lab]
        if r is None:
            body.append([lab, str(job), "no log yet", "", ""])
            continue
        n, bad = r["flags"]
        w1 = wins(r100[k100][1])
        body.append([lab, str(job), f"{r['first']}-{r['last']}; gap at {r['first']} {r['g0']:+.6f} "
                     f"({'exact' if r['exact'] else 'NOT EXACT'}); skipped {r['skipped']}, nan {r['nans']}; mismatch {bad}/{n}",
                     " / ".join(f"{m:+.4f}" for m in wins(r)[:5]), f4(w1[0]) if w1 else ""])
    md += table(["run", "job", "checks", "gap per 20 steps, 501-520 ... 581-600", "gap 501-600"], body) + [""]
    q = lambda a, b: " / ".join(f"{x / y:.2f}" if y > 0 else "n/a" for x, y in zip(a, b))  # noqa: E731
    h2, h1, b2, b1 = (wins(r20[k][1])[:5] for k in ("X_head2", "X_head1_s0", "X_bulk2", "X_bulk1_s0"))
    md += [f"- late by 2 / late by 1 per 20 steps: head {q(h2, h1)}; bulk {q(b2, b1)}",
           f"- head / bulk per 20 steps: late by 2 {q(h2, b2)}; late by 1 {q(h1, b1)}", ""]

    # ---- G2.3 checks and per-band error
    rows = R["g23_checks"][1]
    md += ["## G2.3: per-band runs (BINS_EVERY=10) against the originals, gap over 501-600 (pair 5566130)", ""]
    body = []
    for k, (a, b) in G2_3.items():
        ra, rb = rows[f"{k}_pb"][1], rows[f"{k}_orig"][1]
        if ra is None:
            body.append([k, str(a), str(b), "no log yet", "", "", ""])
            continue
        n, bad = ra["flags"]
        ga, gb = wins(ra)[0], wins(rb)[0]
        body.append([k, str(a), str(b), f"{ra['first']}-{ra['last']}; gap at {ra['first']} {ra['g0']:+.6f} "
                     f"({'exact' if ra['exact'] else 'NOT EXACT'}); skipped {ra['skipped']}, nan {ra['nans']}; mismatch {bad}/{n}; "
                     f"bits/value {ra['bits']:.3f}", f4(ga), f4(gb), f4(ga - gb)])
    md += table(["codec", "per-band job", "original", "checks (per-band run)", "gap 501-600 per-band", "gap 501-600 original",
                 "difference"], body) + [""]
    sys.path.insert(0, os.path.dirname(PB))
    import g2_perband as pb  # existing tool (functions used as imported)
    rn = {}
    for k, (a, _) in G2_3.items():
        rws, _ = pb.read_rows(pb.run_dir(str(a)))
        for lo, hi in ((502, 550), (551, 600)):
            s0, _ = pb.sums(rws, lo, hi, 0)
            rn[(k, lo)] = [pb.ratio(s0[b][0], s0[b][1]) for b in range(pb.NB)]
    b5 = list(pb.S5.values())[0]
    for lo, hi in ((551, 600), (502, 550)):
        S_, SB_, B_ = rn[("S", lo)], rn[("SB", lo)], rn[("B", lo)]
        md += [f"### |dN_b| / |N_b| per rank bin, coded steps {lo}-{hi} (from g2_perband.py), beside S.5", ""]
        md += table(["bin", "S", "SB", "B:1.4", "SB / S", "SB - S", "SB / B", "S.5 R0 = B:1.41 open loop", "in-loop B / S.5 B"],
                    [[pb.BINS[b], f"{S_[b]:.3f}", f"{SB_[b]:.3f}", f"{B_[b]:.3f}", f"{SB_[b] / S_[b]:.2f}",
                      f"{SB_[b] - S_[b]:+.3f}", f"{SB_[b] / B_[b]:.2f}", f"{b5[b]:.3f}", f"{B_[b] / b5[b]:.2f}"]
                     for b in range(pb.NB)]) + [""]

    # ---- G2.1
    md += ["## G2.1: SB - S and SB - B paired per seed (difference of the gaps), per 100 steps", ""]
    body, last = [], defaultdict(list)
    for s in ("s0", "s4321", "s8765"):
        rows = R[f"g21_{s}"][1]
        sb, sx, bx = (wins(rows[f"{k}_{s}"][1]) for k in ("SB", "S", "B"))
        for i in range(min(len(sb), len(sx), len(bx))):
            body.append([s, f"{501 + 100 * i}-{600 + 100 * i}", f4(sb[i]), f4(sx[i]), f4(bx[i]), f4(sb[i] - sx[i]), f4(sb[i] - bx[i])])
            if i == 4:
                last["SB-S"].append(sb[i] - sx[i])
                last["SB-B"].append(sb[i] - bx[i])
    md += table(["seed", "steps", "SB", "S", "B", "SB - S", "SB - B"], body) + [""]
    for k, v in last.items():
        md.append(f"- {k} at 901-1,000: " + " / ".join(f"{x:+.4f}" for x in v) +
                  f" (seeds 0 / 4321 / 8765); mean {sum(v) / len(v):+.4f}, range {max(v) - min(v):.4f}")
    md.append("")

    # ---- G2.2
    md += ["## G2.2: horizon from step 1,000 against 5707219 (codec state restarts at 1,001)", ""]
    for w in (500, 100):
        rows = R[f"g22_win{w}"][1]
        body = []
        for lab, (job, r) in rows.items():
            if r is None:
                body.append([lab, str(job), "no log yet", "", ""])
                continue
            body.append([lab, str(job), f"{r['g0']:+.6f}", " / ".join(f"{m:+.4f}" for m in wins(r)),
                         "" if r["slope"] is None else f"{100 * r['slope'][0]:+.4f}"])
        md += [f"### per {w} steps (from 1,001)", ""]
        md += table(["run", "job", "gap at 1,001", f"gap per {w} steps", "slope last 200 /100"], body) + [""]

    # ---- G3
    dc = decay_cols(f"{OUT}/g1r_decay_table.md")
    rd_, rc_, r5 = R["g3_decay"][1], R["g3_const"][1], R["g3_step500"][1]
    W = lambda rows, k: wins(rows[k][1]) if rows.get(k) and rows[k][1] else []  # noqa: E731
    Td, Ld, Sd = W(rd_, "T_decay"), W(rd_, "L_decay"), W(rd_, "S_decay")
    Tc, Lc, Sc = W(rc_, "T_const"), W(rc_, "L_const"), W(rc_, "S_const")
    T5, L5 = W(r5, "T_500"), W(r5, "L_500")
    Hd, Bd, SBd = W(rd_, "head_decay"), W(rd_, "bulk_decay"), W(rd_, "SB_decay")
    Hc, Bc, SBc = W(rc_, "head_const"), W(rc_, "bulk_const"), W(rc_, "SB_const")
    g = lambda v, i: v[i] if i < len(v) else None  # noqa: E731
    ratio = lambda a, b: "" if a is None or b is None or b <= 0 else f"{a / b:.1f}"  # noqa: E731
    sub = lambda a, b: None if a is None or b is None else a - b  # noqa: E731
    body = []
    for i in range(5):
        blk = 2001 + 100 * i
        lr, l1 = dc.get((blk, "decay"), ("", ""))[:2]
        l1c = dc.get((blk, "const"), ("", "", ""))[1]
        body.append([f"{blk}-{blk + 99}", lr, l1, l1c,
                     f4(g(Td, i)), f4(g(Ld, i)), ratio(g(Ld, i), g(Td, i)),
                     f4(g(Tc, i)), f4(g(Lc, i)), ratio(g(Lc, i), g(Tc, i)),
                     f4(g(Sd, i)), f4(g(Sc, i)),
                     ratio(g(Hd, i), g(Bd, i)), ratio(g(Hc, i), g(Bc, i)),
                     f4(sub(g(SBd, i), g(Sd, i))), f4(sub(g(SBc, i), g(Sc, i))),
                     f"{501 + 100 * i}-{600 + 100 * i}", f4(g(T5, i)), f4(g(L5, i)), ratio(g(L5, i), g(T5, i))])
    md += ["## G3: per 100 steps beside the learning rate and lag-1 cosine of 5710664", ""]
    md += table(["steps", "lr 5710664 (first -> last)", "lag-1 5710664", "lag-1 5710665 (const)", "N:T decay", "N:L decay", "L/T decay",
                 "N:T const", "N:L const", "L/T const", "S decay", "S const", "head/bulk decay", "head/bulk const",
                 "SB-S decay", "SB-S const", "step-500 window", "N:T 500", "N:L 500", "L/T 500"], body) + [""]
    md += ["### G3 checks: pairing, learning rate, validation", ""]
    body = []
    for mode, rows, ctl in (("decay", rd_, CTL["decay"]), ("const", rc_, CTL["horizon"])):
        tw = R["g3_const_vs_twin"][1] if mode == "const" else {}
        for lab, (job, r) in rows.items():
            if r is None:
                body.append([lab, str(job), str(ctl), "no log yet", "", "", ""])
                continue
            v = "; ".join(f"{k}: {d:+.4f}" for k, (_, d) in r["val"].items() if d is not None)
            vt = ""
            if lab in tw and tw[lab][1]:
                vt = "; ".join(f"{k}: {d:+.4f}" for k, (_, d) in tw[lab][1]["val"].items() if d is not None)
            body.append([lab, str(job), str(ctl), f"{r['g0']:+.6f} ({'exact' if r['exact'] else 'NOT EXACT'})",
                         f"{lr_check(job, ctl):.1e}", v, vt])
    md += table(["run", "job", "paired with", "gap at 2,001", "max |lr - lr of control|", "validation gap vs control",
                 "validation gap vs 5710665 (const twin, same history)"], body) + [""]
    cc = R["g3_ctl_vs_ctl"][1]
    md += ["Controls against 5707219 (what a wrong pairing would add), per 100 steps: " +
           "; ".join(f"{lab} {job}: " + " / ".join(f"{m:+.4f}" for m in wins(r)) for lab, (job, r) in cc.items() if r), ""]

    # ---- S puzzle: codec error size per 100 steps
    md += ["## S + EF from step 2,000: codec error relative to the gradient per 100 steps (inloop_summary, kind all)", ""]
    body = []
    for lab, job, rows, key in (("S decay", G3["decay"]["S"], rd_, "S_decay"), ("S const", G3["const"]["S"], rc_, "S_const"),
                                ("N:T decay", G3["decay"]["T"], rd_, "T_decay"), ("N:T const", G3["const"]["T"], rc_, "T_const"),
                                ("N:L decay", G3["decay"]["L"], rd_, "L_decay"), ("N:L const", G3["const"]["L"], rc_, "L_const")):
        iw = inloop_windows(job)
        gw = W(rows, key)
        for i, w in enumerate(sorted(iw)):
            x = iw[w]
            mode = "decay" if "decay" in lab else "const"
            gctl = dc.get((w, mode), ("", "", ""))[2]
            body.append([lab, str(job), f"{w}-{w + 99}", f4(g(gw, i)), f"{x.get('bits', float('nan')):.3f}",
                         f"{x.get('e_A', float('nan')):.3f}", f"{x.get('e_G', float('nan')):.3f}",
                         f"{x.get('e_O', float('nan')):.3f}", f"{x.get('eps', float('nan')):.3f}",
                         f"{x.get('G2', float('nan')):.6f}", gctl,
                         f"{x['G2'] / float(gctl):.2f}" if gctl and "G2" in x else ""])
    md += table(["run", "job", "steps", "gap", "bits/value", "e_A", "e_G", "e_O shadow", "eps (mean/step)",
                 "|G|^2 run (codec CSV)", "|G|^2 Muon of the control (5710664 decay / 5710665 const)",
                 "run / control"], body) + [""]
    # the event in S const: per step around it, sub-range means of both S runs
    gs, gns, gnc = step_gap(G3["const"]["S"], CTL["horizon"])
    gd, gnd, _ = step_gap(G3["decay"]["S"], CTL["decay"])
    st, g2s = inloop_steps(G3["const"]["S"]), g2_steps(G3["const"]["S"])
    std = inloop_steps(G3["decay"]["S"])
    big = max((v, s) for s, v in gns.items() if s > 2001)
    md += [f"### S const {G3['const']['S']}: per step around its largest grad norm ({big[0]:.3f} at step {big[1]}; "
           f"S decay {G3['decay']['S']} largest {max((v, s) for s, v in gnd.items() if s > 2001)})", ""]
    body = []
    for s in list(range(big[1] - 3, big[1] + 7)) + [big[1] + 15, big[1] + 35, big[1] + 55, 2500]:
        if s in gs and s in st:
            body.append([str(s), f4(gs[s]), f"{gns[s]:.3f}", f"{gnc[s]:.3f}", f"{g2s[s]:.5f}", f"{float(st[s]['eps']):.2f}",
                         f"{float(st[s]['e_A']):.3f}", f"{float(st[s]['e_O_shadow']):.3f}"])
    md += table(["step", "gap vs 5707219", "grad norm S", "grad norm 5707219", "|G|^2 S (codec CSV)", "eps", "e_A",
                 "e_O shadow"], body) + [""]
    kinds = defaultdict(float)
    for p in glob.glob(os.path.join(run_dir(G3["const"]["S"]), "logs", "xdc_codec", "xdc_r*.csv")):
        for r in csv.DictReader(open(p)):
            if r["instance"] == "0" and int(r["step"]) in (big[1] - 1, big[1]):
                kinds[(int(r["step"]), r["kind"])] += float(r["G2"])
    top = sorted((v, k) for (s, k), v in kinds.items() if s == big[1])[::-1][:4]
    md += [f"|G|^2 by matrix kind at step {big[1]} (share of {g2s[big[1]]:.4f}; times its value at step {big[1] - 1}): " +
           "; ".join(f"{k} {v:.4f} ({v / g2s[big[1]]:.0%}; x{v / kinds[(big[1] - 1, k)]:.0f})" for v, k in top), ""]
    mean = lambda d, a, b: sum(d[s] for s in range(a, b + 1)) / (b - a + 1)  # noqa: E731
    e = big[1]
    rngs = [(2301, 2400), (2401, e - 1), (e, e + 35), (e + 36, 2500)]
    md += table(["run"] + [f"gap {a}-{b}" for a, b in rngs] + ["eps median before / after " + str(e)],
                [[n, *[f4(mean(d, a, b)) for a, b in rngs],
                  " / ".join(f"{sorted(float(t[s]['eps']) for s in t if (s < e) == bef)[len([s for s in t if (s < e) == bef]) // 2]:.2f}"
                             for bef in (True, False))]
                 for n, d, t in (("S const", gs, st), ("S decay", gd, std))]) + [""]
    # G2.2 continuity: the S run's last steps against 5566130, the horizon run's first steps against 5707219
    g500, _, _ = step_gap(G2_1["s0"]["S"], CTL["s0"])
    gh, _, _ = step_gap(G2_2["S"], CTL["horizon"])
    md += [f"G2.2 continuity: 5707572 gap at 1,000 {g500[1000]:+.4f} (mean 991-1,000 {mean(g500, 991, 1000):+.4f}); "
           f"5733851 gap at 1,001 {gh[1001]:+.4f} (mean 1,001-1,010 {mean(gh, 1001, 1010):+.4f}, "
           f"1,011-1,100 {mean(gh, 1011, 1100):+.4f})", ""]
    for name, job in (("S step 500 (5707572)", G2_1["s0"]["S"]), ("S horizon (5733851)", G2_2["S"])):
        iw = inloop_windows(job)
        md.append(f"- {name}: e_G per 100 steps " + " / ".join(f"{iw[w].get('e_G', float('nan')):.3f}" for w in sorted(iw))
                  + "; e_O " + " / ".join(f"{iw[w].get('e_O', float('nan')):.3f}" for w in sorted(iw)))
    md.append("")
    md += third_batch(R, dc)
    md += fourth_batch(R)
    md += fifth_batch(R)
    with open(f"{OUT}/g0_lags.md", "w") as f:
        f.write("\n".join(g0_lags(R)) + "\n")
    with open(f"{OUT}/g1r_tables.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {OUT}/g1r_tables.md and {len(G) + 1} raw tool outputs")


if __name__ == "__main__":
    main()
