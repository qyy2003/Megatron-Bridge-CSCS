#!/usr/bin/env python3
"""One line per Adam-part run (brief A1): rate, paired lm-loss gap against the control, codec checks, step time.

    python3.11 analysis/2026-12-25-adaptive-link-codec/scripts/screen_line_adam.py --id V --job 5711xxx \\
        --log logs/<job log> --run-dir <run dir> [--window 541-600] [--out analysis/.../data/screens_adam.md]

From the repository root. Columns: id, job, scheme (from the job log's command line: --xdc-adam, "+ EF" with
--xdc-adam-ef), bits per value of the whole Adam part and of the coded tensors alone (total bits / total values over
all coded steps and ranks of the xdc_adam CSVs; the exact small tensors count 16 bits), mean paired per-step train
lm-loss gap over the window against the control 5566130 (Muon exact, Adam exact) +- the Newey-West (Bartlett, lag 10)
s.e. of the mean (block_nw of the 2026-12-09 scripts), the gap at step 501 (must be 0), adam_mismatch max over the CSV
rows, and over the window: e_U(shadow) = sqrt(sum eU2 / sum U2) (update against the shadow Adam state), e_U(shadow) /
d_noise = sqrt(mean per step of eU2 / mean per diagnostic step of dn2), e_U(1-step) / d_noise = sqrt(sum eU1_2 / sum
dn2) over the diagnostic steps, |dv|/|v| = sqrt(sum dV2 / sum V2) over the window and at its last step (the second
moment against the shadow's: error feedback's residual energy shows here), |eps|/|A|, skipped / nan iterations, median
step time (ms), the last train step in the log. A short window (job stopped early) is marked with n.
With --out the line is appended to that markdown file (header written if the file is new); always printed.
"""
import argparse
import csv
import glob
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S09 = os.path.join(os.path.dirname(os.path.dirname(HERE)), "2026-12-09-xdc-gradient-codec", "scripts")
sys.dont_write_bytecode = True
sys.path.append(S09)
from inloop_gap import parse as parse_loss  # noqa: E402
from inloop_rate_point import block_nw  # noqa: E402

L = "logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1"
CTL_LOG = L + "-gdp2-max1000-ppmon-5566130.log"
ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?"
                  r"number of skipped iterations:\s*(\d+) \| number of nan iterations:\s*(\d+)")
SPEC = re.compile(r"--xdc-adam\s+(\S+)")
HEADER = ("| id | job | scheme | bits/value Adam part | coded tensors | gap vs control 5566130 | gap 501 | adam_mismatch max | "
          "e_U(shadow) | e_U(shadow) / d_noise | e_U(1-step) / d_noise | \\|dv\\|/\\|v\\| window | last step | \\|eps\\|/\\|A\\| | "
          "skipped / nan | ms/step | last step |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
NAN = float("nan")


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def log_info(path):
    ms, bad, spec = {}, 0, ""
    with open(path, errors="replace") as f:
        for line in f:
            m = ITER.search(line)
            if m:
                ms[int(m.group(1))] = float(m.group(2))
                bad = max(bad, int(m.group(3)) + int(m.group(4)))
            elif not spec and "--xdc-adam" in line:
                s = SPEC.search(line)
                if s:
                    spec = s.group(1) + (" + EF" if "--xdc-adam-ef" in line else "")
                elif "--xdc-adam-bench" in line:
                    spec = "bench"
    return ms, bad, spec


def ratio(a, b):
    return math.sqrt(a / b) if b > 0 and a == a else NAN


def codec_info(run_dir, lo, hi):
    bits = vals = exact = 0.0
    mm = NAN
    w = dict(eU2=0.0, U2=0.0, dV2=0.0, V2=0.0, eps2=0.0, A2=0.0, eU1_2=0.0, dn2=0.0)
    steps, dsteps, last = set(), set(), {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_adam_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    s = int(r["step"])
                    b, v, ex = float(r["bits"]), float(r["values"]), float(r["exact"])
                except (TypeError, ValueError, KeyError):
                    continue  # a line cut by a running job's flush
                bits += b
                vals += v
                exact += ex
                x = fnum(r.get("adam_mismatch"))
                if x == x:
                    mm = x if mm != mm else max(mm, x)
                if lo <= s <= hi:
                    steps.add(s)
                    for k in ("eU2", "U2", "dV2", "V2", "eps2", "A2"):
                        x = fnum(r.get(k))
                        w[k] += x if x == x else 0.0
                    d = fnum(r.get("dn2"))
                    if d == d:
                        dsteps.add(s)
                        w["dn2"] += d
                        w["eU1_2"] += fnum(r.get("eU1_2"))
                    t = last.setdefault(s, [0.0, 0.0])
                    t[0] += fnum(r.get("dV2")) if fnum(r.get("dV2")) == fnum(r.get("dV2")) else 0.0
                    t[1] += fnum(r.get("V2")) if fnum(r.get("V2")) == fnum(r.get("V2")) else 0.0
    cv = vals - exact
    sh = NAN
    if steps and dsteps and w["dn2"] > 0:
        sh = math.sqrt((w["eU2"] / len(steps)) / (w["dn2"] / len(dsteps)))
    smax = max(last) if last else None
    return dict(bits=bits / vals if vals > 0 else NAN, cbits=(bits - 16.0 * exact) / cv if cv > 0 else NAN, mm=mm,
                eU=ratio(w["eU2"], w["U2"]), sh=sh, one=ratio(w["eU1_2"], w["dn2"]), dv=ratio(w["dV2"], w["V2"]),
                dvl=ratio(*last[smax]) if smax is not None else NAN, eps=ratio(w["eps2"], w["A2"]))


def gap(run, base, steps):
    x = [run[s] - base[s] for s in steps if s in run and s in base]
    if len(x) < 2:
        return NAN, NAN, len(x)
    m, se = block_nw(x)
    return m, se, len(x)


def fmt_gap(g, want):
    m, se, n = g
    if m != m:
        return "–"
    return f"{m:+.4f} ± {se:.4f}" + ("" if n == want else f" (n {n})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--window", default="541-600")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.window.split("-"))
    steps = list(range(lo, hi + 1))
    run, ctl = parse_loss([a.log]), parse_loss([CTL_LOG])
    ms, bad, spec = log_info(a.log)
    c = codec_info(a.run_dir, lo, hi)
    g_ctl = gap(run, ctl, steps)
    g501 = run[501] - ctl[501] if 501 in run and 501 in ctl else NAN
    t = [ms[s] for s in steps if s in ms]
    last = max(run) if run else 0
    line = (f"| {a.id} | {a.job} | `{spec}` | {c['bits']:.3f} | {c['cbits']:.3f} | {fmt_gap(g_ctl, len(steps))} | {g501:+.6f} | "
            f"{c['mm']:g} | {c['eU']:.4f} | {c['sh']:.3f} | {c['one']:.3f} | {c['dv']:.4f} | {c['dvl']:.4f} | {c['eps']:.3f} | "
            f"{bad} | {statistics.median(t) if t else NAN:.0f} | {last} |")
    print(line, flush=True)
    if a.out:
        new = not os.path.exists(a.out)
        with open(a.out, "a") as f:
            if new:
                f.write(f"# Brief A1 screens: 100 steps (501-600) on debug, window {a.window}\n\n"
                        "Written by `scripts/screen_line_adam.py` (one line per screen, appended by the driver "
                        "`scripts/screen_driver_a1.sh` when the job has left the queue). Reference: the control 5566130 (Muon "
                        "and Adam part exact). Gap: mean paired per-step train lm-loss gap ± Newey-West (lag 10) s.e.; "
                        "bits per value: all coded steps; e_U, d_noise, |dv|/|v| (second moment against the shadow Adam "
                        "state), |eps|/|A|: over the window (definitions: the script's docstring).\n\n" + HEADER)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
