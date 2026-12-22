#!/usr/bin/env python3
"""In-loop codec runs (stage 2) against the B:1.4+EF reference 5598743: one markdown table and a verdict.

    python3.11 analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py [--out DIR] [--ref LABEL] \\
        [--ratio LABEL[,LABEL]] [--pass LABEL[,LABEL]] [--timeout SEC] \\
        CONTROL_LOG LABEL=RUN_DIR:JOB_LOG[,JOB_LOG...] [LABEL=RUN_DIR:JOB_LOG ...]

Stage-2 table (from the repository root):

    R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
    L=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
    timeout 1800 python3.11 analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py \\
      $L-gdp2-max1000-ppmon-5566130.log \\
      B1.4ef_ref=$R-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun:$L-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log \\
      I1=$R-xdcE1.89ef-gdp2-max1000-ppmon-from500:$L-xdcE1.89ef-gdp2-max1000-ppmon-from500-5690625.log \\
      I3=$R-xdcB1.4ef-ck2h1h-gdp2-max1000-ppmon-from500:$L-xdcB1.4ef-ck2h1h-gdp2-max1000-ppmon-from500-5690624.log

Outputs (default DIR = data/inloop next to this scripts/ folder):
- DIR/inloop_gap.csv, DIR/gap_blocks.md: `inloop_gap.py` of 2026-12-09 (subprocess, unchanged; stdout = gap_blocks.md).
- DIR/<LABEL>/inloop_steps.csv, inloop_kinds.csv, inloop.md: `inloop_summary.py` of 2026-12-09, run once per run.
  Its `run` column is label_of(RUN_DIR), which is "B1.4ef" for both the reference and I3: the directory is the label.
- DIR/inloop_table.md: the table and the verdict, as printed on stdout. Progress notes go to stderr.

Columns (the conventions of the 2026-12-09 README, section "B:1.4+EF rerun 5598743: final"):
1. bits/value: total bits / total values over all coded steps (502 to the last coded step), summed over ranks, both
   instances and all kinds; in parentheses the same over 901-1000. With a two-clock codec this averages send and
   non-send steps (it is never a per-step median).
2. gap 901-1000: mean of the paired per-step train-loss gap (inloop_gap.csv) ± Newey-West (Bartlett, lag 10) s.e. of
   the mean (`block_nw` of inloop_rate_point.py). This convention gives the README's "+0.0023 ± 0.0002" (it is the
   s.e. of rate_point.md); the iid s.e. printed in gap_blocks.md is 0.0001 for the same block.
3. slope of the per-step gap over 801-1000 (OLS), per 100 steps, ± Newey-West s.e. lag 10 (`ols_nw` of
   inloop_rerun_check.py).
4. validation lm loss at iteration 1000 from the job log, and its difference to the control's (parsed from CONTROL_LOG;
   2.431111 for 5566130).
5. shadow e_O: rms over the steps of the per-step e_O_shadow of inloop_steps.csv, first codec segment (as `codec_stats`
   of inloop_rate_point.py).
6. f = (bias_shadow / bias_shadow_indep)^2 at the last step of the first codec segment; T = its number of steps.
7. e_O^2 f.
8. checks: gap at step 501 (must be exactly 0: that loss is computed from the resumed checkpoint); codec-CSV rows
   (all ranks) with mom_mismatch non-nan and != 0, steps in parentheses; coded steps in the codec CSVs (expect
   502-1000, 499) and train steps in the log (expect 501-1000, 500); for runs with a `send` column the share of send
   steps and the bits/value on send / non-send steps.
A row is INCOMPLETE if the log does not cover 501-1000, the coded steps are not 502-1000, the validation at 1000 is
missing, the codec CSVs hold more than one segment (a codec restart), a codec step is partial (fewer rows than the
others: rank files flushed to different steps, or a cut line; such steps are dropped), or a 2026-12-09 script failed.
Its numbers use what exists; n is shown when a window is short (the slope needs >= 30 steps in 801-1000).

Verdict: --ratio rows (default I1): gap 901-1000, e_O^2 f and shadow e_O divided by the --ref row's (default
B1.4ef_ref). --pass rows (default I3): PASS iff gap 901-1000 <= +0.005 and slope 801-1000 <= +0.001 per 100 steps and
bits (all coded steps) <= 0.8; provisional if the row is INCOMPLETE.

Standard library only (login node).
"""

import argparse
import csv
import glob
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
S09 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-09-xdc-gradient-codec", "scripts")
sys.dont_write_bytecode = True
sys.path.append(S09)
from inloop_gap import parse as parse_train_loss  # noqa: E402
from inloop_rate_point import block_nw  # noqa: E402
from inloop_rerun_check import load_gap, ols_nw  # noqa: E402

NAN = float("nan")
VAL = re.compile(r"validation loss at iteration\s+(\d+)\s*\|\s*lm loss value:\s*([0-9.Ee+-]+)")
MIN_SLOPE = 30
GAP_MAX, SLOPE_MAX, BITS_MAX = 0.005, 0.001, 0.8


def note(msg):
    print(msg, file=sys.stderr, flush=True)


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def ok(x):
    return x is not None and x == x


def mean(x):
    return sum(x) / len(x)


def parse_val(paths):
    out = {}
    for p in paths:
        if os.path.exists(p):
            with open(p, errors="replace") as f:
                for line in f:
                    m = VAL.search(line)
                    if m:
                        out[int(m.group(1))] = float(m.group(2))
    return out


def read_codec(run_dir):
    """Per-step totals over ranks, instances and kinds; send flag per step; mom_mismatch rows.

    Steps with fewer rows than the usual number per step (rank files flushed to different steps, or a line cut by a
    running job) are partial: they are dropped from bits, send and the shadow statistics and listed in c["partial"]."""
    files = sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv")))
    c = dict(files=len(files), bits=defaultdict(float), vals=defaultdict(float), send=None, mm_rows=0,
             mm_steps=set(), bad=0, rows=defaultdict(int), partial=[])
    for path in files:
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            has_send = "send" in (rd.fieldnames or [])
            if has_send and c["send"] is None:
                c["send"] = {}
            for r in rd:
                try:
                    s, b, v = int(r["step"]), float(r["bits"]), float(r["values"])
                except (TypeError, ValueError, KeyError):
                    c["bad"] += 1  # e.g. a line cut by a flush of a running job
                    continue
                c["rows"][s] += 1
                c["bits"][s] += b
                c["vals"][s] += v
                m = fnum(r.get("mom_mismatch"))
                if m == m and m != 0:
                    c["mm_rows"] += 1
                    c["mm_steps"].add(s)
                if has_send:
                    sd = fnum(r.get("send"))
                    if sd == sd:
                        c["send"][s] = max(c["send"].get(s, 0.0), sd)
    if c["rows"]:
        full = Counter(c["rows"].values()).most_common(1)[0][0]
        c["partial"] = sorted(s for s, n in c["rows"].items() if n < full)
        for s in c["partial"]:
            for k in ("bits", "vals"):
                del c[k][s]
            if c["send"] is not None:
                c["send"].pop(s, None)
    return c


def rate(c, steps):
    v = sum(c["vals"][s] for s in steps)
    return sum(c["bits"][s] for s in steps) / v if v > 0 else NAN


def shadow_stats(path, steps_ok):
    """rms shadow e_O and f(T) over the first codec segment (T resets at a codec restart), as codec_stats.

    Only rows of complete codec steps (steps_ok) with a finite T are used."""
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        rr = sorted((r for r in csv.DictReader(f) if int(r["step"]) in steps_ok and ok(fnum(r["T"]))),
                    key=lambda r: int(r["step"]))
    if not rr:
        return None
    segs = [[]]
    for r in rr:
        if segs[-1] and float(r["T"]) < float(segs[-1][-1]["T"]):
            segs.append([])
        segs[-1].append(r)
    seg, last = segs[0], segs[0][-1]
    e = [float(r["e_O_shadow"]) ** 2 for r in seg if r["e_O_shadow"]]
    try:
        f_t = (float(last["bias_shadow"]) / float(last["bias_shadow_indep"])) ** 2
    except (ValueError, ZeroDivisionError):
        f_t = NAN
    return dict(eOs=math.sqrt(mean(e)) if e else NAN, f=f_t, T=int(float(last["T"])),
                nseg=len(segs), seg=(int(seg[0]["step"]), int(last["step"])))


def call(cmd, timeout):
    note("+ " + " ".join(cmd))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        note(f"  timeout after {timeout} s")
        return None
    if p.stderr:
        note(p.stderr.rstrip())
    if p.returncode != 0:
        note(f"  exit {p.returncode}")
        return None
    return p


def rng(steps):
    return f"{steps[0]}–{steps[-1]} ({len(steps)})" if steps else "none"


def fmt(x, spec):
    return format(x, spec) if ok(x) else "n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("control_log")
    ap.add_argument("runs", nargs="+", metavar="LABEL=RUN_DIR:JOB_LOG[,JOB_LOG...]")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "data", "inloop"))
    ap.add_argument("--ref", default="B1.4ef_ref")
    ap.add_argument("--ratio", default="I1", help="labels compared to --ref by ratios (comma-separated)")
    ap.add_argument("--pass", dest="pass_rows", default="I3", help="labels judged PASS/FAIL (comma-separated)")
    ap.add_argument("--timeout", type=int, default=1800, help="per subprocess, seconds")
    a = ap.parse_args()

    runs = []
    for spec in a.runs:
        lab, sep, rest = spec.partition("=")
        run_dir, sep2, logs = rest.partition(":")
        if not (sep and sep2 and run_dir and logs) or not re.fullmatch(r"[A-Za-z0-9._+-]+", lab):
            sys.exit(f"bad run spec {spec!r}: expected LABEL=RUN_DIR:JOB_LOG[,JOB_LOG...], LABEL in [A-Za-z0-9._+-]")
        if lab in [r["label"] for r in runs]:
            sys.exit(f"duplicate label {lab}")
        runs.append(dict(label=lab, run_dir=run_dir, logs=logs.split(",")))
    if not os.path.exists(a.control_log):
        sys.exit(f"control log not found: {a.control_log}")
    os.makedirs(a.out, exist_ok=True)

    # ---- paired train-loss gap (inloop_gap.py; only runs with steps > 500 in both logs, else it would crash)
    ctl = parse_train_loss([a.control_log])
    ctl_val = parse_val([a.control_log]).get(1000)
    gap_specs = []
    for r in runs:
        r["flags"], r["checks"] = [], []
        missing = [p for p in r["logs"] if not os.path.exists(p)]
        if missing:
            r["flags"].append("log missing: " + ", ".join(missing))
        present = [p for p in r["logs"] if os.path.exists(p)]
        steps = [s for s in parse_train_loss(present) if s in ctl and s > 500] if present else []
        if steps:
            gap_specs.append(f"{r['label']}=" + ",".join(present))
        else:
            r["flags"].append("no train steps > 500 in the log")
        r["val"] = parse_val(present).get(1000)
    gaps = {}
    gap_csv = os.path.join(a.out, "inloop_gap.csv")
    if gap_specs:
        p = call([sys.executable, os.path.join(S09, "inloop_gap.py"), gap_csv, a.control_log] + gap_specs, a.timeout)
        if p is not None:
            with open(os.path.join(a.out, "gap_blocks.md"), "w") as f:
                f.write(p.stdout)
            gaps = load_gap(gap_csv)
        else:
            for r in runs:
                r["flags"].append("inloop_gap.py failed")

    # ---- codec: inloop_summary.py per run (own directory), raw CSVs for bits / send / mom_mismatch
    for r in runs:
        lab, d = r["label"], os.path.join(a.out, r["label"])
        os.makedirs(d, exist_ok=True)
        for name in ("inloop_steps.csv", "inloop_kinds.csv"):  # never read a stale file of an earlier call
            try:
                os.remove(os.path.join(d, name))
            except FileNotFoundError:
                pass
        r["codec"] = read_codec(r["run_dir"])
        r["sh"] = None
        if r["codec"]["files"] == 0:
            r["flags"].append("no codec CSVs")
            continue
        p = call([sys.executable, os.path.join(S09, "inloop_summary.py"), d, r["run_dir"]], a.timeout)
        if p is None:
            r["flags"].append("inloop_summary.py failed")
        else:
            note(p.stdout.rstrip())
            r["sh"] = shadow_stats(os.path.join(d, "inloop_steps.csv"), set(r["codec"]["bits"]))
        if r["codec"]["bad"]:
            r["flags"].append(f"{r['codec']['bad']} unreadable codec rows skipped")
        if r["codec"]["partial"]:
            r["flags"].append(f"partial codec steps dropped: {', '.join(map(str, r['codec']['partial']))}")

    # ---- rows
    head = ["run", "bits/value 502–end (901–1000)", "gap 901–1000 ± NW s.e.", "slope 801–1000 / 100 steps ± NW s.e.",
            f"val@1000 (Δ vs {fmt(ctl_val, '.4f')})", "shadow e_O", "f (T)", "e_O²·f", "gap@501",
            "mom_mismatch rows (steps)", "coded steps / log steps", "send share (bits send / non-send)", "status"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 2) + "---|"]
    res = {}
    for r in runs:
        lab, c, sh, g = r["label"], r["codec"], r["sh"], gaps.get(r["label"], {})
        log_steps = sorted(g)
        coded = sorted(c["bits"])
        bits_all = rate(c, coded)
        st9c = [s for s in coded if 901 <= s <= 1000]
        bits9 = rate(c, st9c)
        w9 = [g[s] for s in range(901, 1001) if s in g]
        gap9, se9 = block_nw(w9) if w9 else (NAN, NAN)
        st8 = [s for s in range(801, 1001) if s in g]
        slope, sse = (NAN, NAN)
        if len(st8) >= MIN_SLOPE:
            b, se, _ = ols_nw(st8, [g[s] for s in st8])
            slope, sse = 100 * b, 100 * se
        eOs, f_t, T = (sh["eOs"], sh["f"], sh["T"]) if sh else (NAN, NAN, None)
        x = eOs ** 2 * f_t if ok(eOs) and ok(f_t) else NAN
        g501 = g.get(501)
        # completeness and checks
        fl = r["flags"]
        if log_steps and log_steps != list(range(501, 1001)):
            fl.append(f"log steps {rng(log_steps)}")
        if coded and coded != list(range(502, 1001)):
            fl.append(f"coded steps {rng(coded)}")
        if r["val"] is None:
            fl.append("no val@1000")
        if sh and sh["nseg"] > 1:
            fl.append(f"{sh['nseg']} codec segments (e_O, f from {sh['seg'][0]}–{sh['seg'][1]})")
        chk = []
        if g501 is not None and g501 != 0.0:
            chk.append("gap@501 != 0")
        if c["mm_rows"]:
            chk.append("mom_mismatch")
        status = "complete" if not fl else "INCOMPLETE: " + "; ".join(fl)
        if fl and log_steps:
            tail = log_steps[-50:]
            status += f"; gap {tail[0]}–{tail[-1]} mean {mean([g[s] for s in tail]):+.4f}"
        if chk:
            status += "; CHECK FAILED: " + ", ".join(chk)
        if c["send"] is not None:
            snd = [s for s in coded if c["send"].get(s, 0.0) > 0]
            nsd = [s for s in coded if c["send"].get(s, 0.0) <= 0]
            send_cell = (f"{len(snd) / len(coded):.3f} ({fmt(rate(c, snd), '.3f')} / {fmt(rate(c, nsd), '.3f')})"
                         if coded else "n/a")
        else:
            send_cell = "–"
        cells = [
            lab,
            f"{fmt(bits_all, '.3f')} ({fmt(bits9, '.3f')}" + (f", n={len(st9c)}" if 0 < len(st9c) < 100 else "") + ")",
            (f"{gap9:+.4f} ± {se9:.4f}" + (f" (n={len(w9)})" if len(w9) < 100 else "")) if w9 else "n/a",
            (f"{slope:+.4f} ± {sse:.4f}" + (f" (n={len(st8)})" if len(st8) < 200 else "")) if ok(slope) else
            (f"n/a (n={len(st8)})" if st8 else "n/a"),
            f"{r['val']:.4f} ({r['val'] - ctl_val:+.4f})" if r["val"] is not None and ctl_val is not None else "n/a",
            fmt(eOs, ".3f"),
            f"{fmt(f_t, '.2f')} ({T})" if T is not None else "n/a",
            fmt(x, ".3f"),
            "n/a" if g501 is None else ("0 (exact)" if g501 == 0.0 else f"{g501:+.2e} (NOT 0)"),
            f"{c['mm_rows']} ({len(c['mm_steps'])})" if c["files"] else "n/a",
            f"{rng(coded)} / {rng(log_steps)}",
            send_cell,
            status,
        ]
        lines.append("| " + " | ".join(cells) + " |")
        res[lab] = dict(bits=bits_all, gap9=gap9, slope=slope, x=x, eOs=eOs, complete=not fl)

    # ---- verdict
    out = ["## In-loop runs against the control "
           f"({os.path.basename(a.control_log)}; validation at 1000 = {fmt(ctl_val, '.6f')})", ""] + lines
    out += ["", "bits: all coded steps (in parentheses 901–1000). gap, slope: paired per-step train-loss gap against the "
            "control, Newey-West s.e. lag 10. e_O, f: first codec segment, f at its last step T.", "", "### Verdict", ""]
    ref = res.get(a.ref)

    def ratio(lab, key):
        u, v = res[lab][key], ref[key] if ref else NAN
        return f"{fmt(u, '.4g')} / {fmt(v, '.4g')} = **{fmt(u / v if ok(u) and ok(v) and v != 0 else NAN, '.2f')}**"

    for lab in [s for s in a.ratio.split(",") if s]:
        if lab not in res:
            out.append(f"- {lab}: not given")
            continue
        if ref is None:
            out.append(f"- {lab}: reference row {a.ref} not given, no ratios")
            continue
        prov = "" if res[lab]["complete"] and ref["complete"] else " (provisional: a row is INCOMPLETE)"
        out.append(f"- {lab} / {a.ref}: gap 901–1000 {ratio(lab, 'gap9')}; e_O²·f {ratio(lab, 'x')}; "
                   f"shadow e_O {ratio(lab, 'eOs')}{prov}")
    for lab in [s for s in a.pass_rows.split(",") if s]:
        if lab not in res:
            out.append(f"- {lab}: not given")
            continue
        q = res[lab]
        conds = [("gap 901–1000", q["gap9"], GAP_MAX, "+.5f"), ("slope 801–1000 / 100 steps", q["slope"], SLOPE_MAX, "+.5f"),
                 ("bits (all coded steps)", q["bits"], BITS_MAX, ".4f")]
        parts, verdict = [], "PASS"
        for name, v, lim, spec in conds:
            lim_s = format(lim, "+g" if spec.startswith("+") else "g")
            if not ok(v):
                parts.append(f"{name} n/a (limit {lim_s})")
                verdict = "UNDECIDED"
                continue
            good = v <= lim
            parts.append(f"{name} {v:{spec}} ≤ {lim_s}: {'yes' if good else 'NO'}")
            if not good and verdict == "PASS":
                verdict = "FAIL"
        prov = "" if q["complete"] else " (provisional: row INCOMPLETE)"
        out.append(f"- {lab}: " + "; ".join(parts) + f" → **{verdict}**{prov}")
    text = "\n".join(out) + "\n"
    print(text, end="")
    with open(os.path.join(a.out, "inloop_table.md"), "w") as f:
        f.write(text)
    note(f"wrote {a.out}/inloop_table.md, inloop_gap.csv, gap_blocks.md, <LABEL>/inloop_steps.csv")


if __name__ == "__main__":
    main()
