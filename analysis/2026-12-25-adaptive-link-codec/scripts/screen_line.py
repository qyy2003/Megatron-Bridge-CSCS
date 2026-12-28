#!/usr/bin/env python3
"""One line per link-impairment run (brief L1): rate, paired lm-loss gaps, codec checks, step time.

    python3.11 analysis/2026-12-25-adaptive-link-codec/scripts/screen_line.py --id P1 --job 5711xxx \\
        --log logs/<job log> --run-dir <run dir> [--window 541-600] [--out analysis/.../data/screens.md]

From the repository root. Columns: id, job, spec (from the job log's CMD line), bits/value over all coded steps in the
codec CSVs (all ranks; total bits / total values, as inloop_table.py's rate), mean paired per-step train lm-loss gap over
the window against the B:1.4 + EF reference 5598743 and against the control 5566130, each +- the Newey-West (Bartlett, lag
10) s.e. of the mean (block_nw of the 2026-12-09 scripts, the convention of inloop_table.py), the gap at step 501 against
the control (must be 0: the first step's loss comes from the checkpoint), mom_mismatch and basis_mismatch max over the
CSV rows, mean `send` (delivered bulk share; mean over rows of the window), drop2 / A2 summed over the window, skipped /
nan iterations (max of the log's counters), median step time over the window (ms, the log's "elapsed time per
iteration"), the last train step in the log. A short window (job stopped early) is marked with n.
Brief L2: with --xdc-codec-link-dark hold in the command line the link cell adds "hold (N held)", N = coded steps whose
CSV rows have held = 1 (all steps of the CSVs). Brief L3: with --xdc-codec-link-gap head it adds "gap head (N restricted)",
N = coded steps whose CSV rows have gapn > 0. Brief L5: with --xdc-codec-link-catchup C it adds "catch-up C (mean c M on N
bulk steps)" from the CSV column catchup (> 0 on the steps with an applied bulk).
Brief L8: with own2:<d> (two weight sets) the link cell adds "avg R" (--xdc-codec-link-avg) and, from the codec's
xdc_w_r*.csv (instance 0's ranks, steps with rows from all of them), "wdist L (last, max X), wmove M (mean), N averaged":
wdist = sqrt(sum wd2 / sum w2) = |W^A - W^B| / |W^A| of the coded matrices after the step and before an averaging, at the
last step and its max over the CSV's steps; wmove = sqrt(sum wm2 / sum w2) = |W_n - W_(n-1)| / |W_n|, mean over the steps;
N = steps with avg = 1.
Brief L9: ownhead2:<d> gets the same weight cell; ownhead:<d> and ownhead2:<d> add "heads differ M (mean), head share S"
from the codec's xdc_h_r*.csv (instance 0's ranks, steps with rows from all of them): M = mean over the steps of
sqrt(sum hd2 / sum hg2) = |H(a) - H(b)| / |H(g_hat)|, S = mean of sum hx2 / sum x2 (the own head's share of the own
gradient's energy).
Brief L10: with +tail:t:d2 in the link the cell adds "tail from t% of the ranks d2 steps late".
Brief L12: with --xdc-codec-link-extrap K in the command line the cell adds "late piece extrapolated, kappa K".
Brief L14: --xdc-codec-link-mextrap K adds "late piece extrapolated by its momentum slope, kappa_m K"; with
--xdc-codec-link-extrap-gap 2 the raw-difference cell reads "late piece extrapolated (raw difference over 2 steps), kappa K".
Brief L13: headlag:dh+lag:db adds "head dh late, bulk db late"; --xdc-codec-link-hextrap K adds "head extrapolated over two
steps, kappa_h K".
Brief L11: with --xdc-adam in the command line the cell adds "Adam <scheme>[ + EF][, link <spec>] (bits/value B,
mismatch M)" from the codec's xdc_adam_r*.csv (all ranks and coded steps; B = total bits / total values of the Adam part,
the exact small tensors at 16; M = adam_mismatch max). The link column then shows "-" when the Muon side has no link.
Brief S5 (analysis/2026-12-22-wan-link-model): with --xdc-codec-snap P:R in the command line the link cell adds "head snapshot
P:R (k of K; early bits/value E, head error H x cap, partial batch D x cap)" from the codec's xdc_s_r*.csv (all ranks):
k / K of the last row, E = sum bits_snap / sum values over all coded steps (the bits/value column holds both the early and
the late bits), H = mean over the steps (rows from all ranks) of sum hs2 / sum cap2 (desk law 2 (K/k - 1) + r^2 at the
cap), D = the same with dk2 (the partial batch alone). Runs without the knob: the line as before.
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
REF_LOG = L + "-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log"
CTL_LOG = L + "-gdp2-max1000-ppmon-5566130.log"
ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?"
                  r"number of skipped iterations:\s*(\d+) \| number of nan iterations:\s*(\d+)")
SPEC = re.compile(r"--xdc-codec-link\s+(\S+)")
DARK = re.compile(r"--xdc-codec-link-dark\s+(\S+)")
GAP = re.compile(r"--xdc-codec-link-gap\s+(\S+)")
CATCHUP = re.compile(r"--xdc-codec-link-catchup\s+(\S+)")
AVG = re.compile(r"--xdc-codec-link-avg\s+(\S+)")
ADAM = re.compile(r"--xdc-adam\s+(\S+)")
EXTRAP = re.compile(r"--xdc-codec-link-extrap\s+(\S+)")
HEXTRAP = re.compile(r"--xdc-codec-link-hextrap\s+(\S+)")
MEXTRAP = re.compile(r"--xdc-codec-link-mextrap\s+(\S+)")
EXGAP = re.compile(r"--xdc-codec-link-extrap-gap\s+(\S+)")
ADAM_LINK = re.compile(r"--xdc-adam-link\s+(\S+)")
SNAP = re.compile(r"--xdc-codec-snap\s+(\S+)")  # brief S5
HEADER = ("| id | job | link | bits/value | gap vs ref 5598743 | gap vs control 5566130 | gap 501 | mom / basis mismatch max | "
          "mean send | drop2/A2 | skipped / nan | ms/step | last step |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
NAN = float("nan")


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def log_info(path):
    ms, bad, spec, dark, gap, cu, avg = {}, 0, "", "", "", "", ""
    with open(path, errors="replace") as f:
        for line in f:
            m = ITER.search(line)
            if m:
                ms[int(m.group(1))] = float(m.group(2))
                bad = max(bad, int(m.group(3)) + int(m.group(4)))
            elif not spec and "--xdc-codec-link" in line:
                s = SPEC.search(line)
                spec = s.group(1) if s else ""
                d = DARK.search(line)
                dark = d.group(1) if d else ""
                g = GAP.search(line)
                gap = g.group(1) if g else ""
                u = CATCHUP.search(line)
                cu = u.group(1) if u else ""
                v = AVG.search(line)
                avg = v.group(1) if v else ""
    return ms, bad, spec, dark, gap, cu, avg


def adam_info(log_path, run_dir):
    """Brief L11: the Adam part's scheme, error feedback and link from the job log's command line, and bits / mismatch
    from xdc_adam_r*.csv; None without --xdc-adam."""
    sch = ef = lk = None
    with open(log_path, errors="replace") as f:
        for line in f:
            m = ADAM.search(line)
            if m:
                sch, ef = m.group(1), "--xdc-adam-ef" in line
                k = ADAM_LINK.search(line)
                lk = k.group(1) if k else None
                break
    if sch is None:
        return None
    bits = vals = 0.0
    mm = NAN
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_adam_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    b, v = float(r["bits"]), float(r["values"])
                except (TypeError, ValueError, KeyError):
                    continue
                bits += b
                vals += v
                x = fnum(r.get("adam_mismatch"))
                if x == x:
                    mm = x if mm != mm else max(mm, x)
    return dict(sch=sch, ef=ef, link=lk, bits=bits / vals if vals > 0 else NAN, mm=mm)


def weight_info(run_dir):
    """Brief L8 (own2): totals per step over instance 0's ranks of xdc_w_r*.csv (steps with rows from all of them)."""
    tot, cnt = {}, {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_w_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    s, inst = int(r["step"]), int(r["instance"])
                    w2, wd2, wm2 = float(r["w2"]), float(r["wd2"]), float(r["wm2"])
                except (TypeError, ValueError, KeyError):
                    continue  # a line cut by a running job's flush
                if inst != 0:
                    continue
                t = tot.setdefault(s, [0.0, 0.0, 0.0, 0.0])
                t[0] += w2
                t[1] += wd2
                t[2] += wm2
                t[3] = max(t[3], fnum(r.get("avg")))
                cnt[s] = cnt.get(s, 0) + 1
    if not tot:
        return None
    full = max(cnt.values())
    steps = [s for s in sorted(tot) if cnt[s] == full and tot[s][0] > 0]
    if not steps:
        return None
    wd = [math.sqrt(tot[s][1] / tot[s][0]) for s in steps]
    wm = [math.sqrt(tot[s][2] / tot[s][0]) for s in steps]
    return dict(last=wd[-1], max=max(wd), wmove=sum(wm) / len(wm), navg=sum(1 for s in steps if tot[s][3] == 1.0))


def head_info(run_dir):
    """Brief L9 (ownhead, ownhead2): totals per step over instance 0's ranks of xdc_h_r*.csv (steps with rows from all)."""
    tot, cnt = {}, {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_h_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    s, inst = int(r["step"]), int(r["instance"])
                    x2, hx2, hd2, hg2 = float(r["x2"]), float(r["hx2"]), float(r["hd2"]), float(r["hg2"])
                except (TypeError, ValueError, KeyError):
                    continue  # a line cut by a running job's flush
                if inst != 0:
                    continue
                t = tot.setdefault(s, [0.0, 0.0, 0.0, 0.0])
                t[0] += x2
                t[1] += hx2
                t[2] += hd2
                t[3] += hg2
                cnt[s] = cnt.get(s, 0) + 1
    if not tot:
        return None
    full = max(cnt.values())
    steps = [s for s in sorted(tot) if cnt[s] == full and tot[s][3] > 0 and tot[s][0] > 0]
    if not steps:
        return None
    hd = [math.sqrt(tot[s][2] / tot[s][3]) for s in steps]
    sh = [tot[s][1] / tot[s][0] for s in steps]
    return dict(hdiff=sum(hd) / len(hd), share=sum(sh) / len(sh))


def snap_spec(path):
    """Brief S5: the --xdc-codec-snap value on the job log's command line (the first line with --xdc-codec-link), or ''."""
    with open(path, errors="replace") as f:
        for line in f:
            if "--xdc-codec-link" in line:
                m = SNAP.search(line)
                return m.group(1) if m else ""
    return ""


def snap_info(run_dir):
    """Brief S5: totals of xdc_s_r*.csv over all ranks; per-step ratios over the steps with rows from all ranks."""
    bs = vals = 0.0
    tot, cnt, kk = {}, {}, None
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_s_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    s = int(r["step"])
                    b, v, hs, dk, cp = (float(r[c]) for c in ("bits_snap", "values", "hs2", "dk2", "cap2"))
                    k, K = int(r["k"]), int(r["K"])
                except (TypeError, ValueError, KeyError):
                    continue  # a line cut by a running job's flush
                bs += b
                vals += v
                t = tot.setdefault(s, [0.0, 0.0, 0.0])
                t[0] += hs
                t[1] += dk
                t[2] += cp
                cnt[s] = cnt.get(s, 0) + 1
                if kk is None or s >= kk[0]:
                    kk = (s, k, K)
    if not tot:
        return None
    full = max(cnt.values())
    steps = [s for s in sorted(tot) if cnt[s] == full and tot[s][2] > 0]
    if not steps:
        return None
    return dict(early=bs / vals if vals > 0 else NAN, k=kk[1], K=kk[2],
                hs=sum(tot[s][0] / tot[s][2] for s in steps) / len(steps),
                dk=sum(tot[s][1] / tot[s][2] for s in steps) / len(steps))


def codec_info(run_dir, lo, hi):
    bits = vals = drop = a2 = 0.0
    mm, bm, sends, held, gapped, cus = NAN, NAN, [], set(), set(), {}
    for path in sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv"))):
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                try:
                    s = int(r["step"])
                    b, v = float(r["bits"]), float(r["values"])
                except (TypeError, ValueError, KeyError):
                    continue  # a line cut by a running job's flush
                bits += b
                vals += v
                if fnum(r.get("held")) == 1.0:
                    held.add(s)
                if fnum(r.get("gapn")) > 0:
                    gapped.add(s)
                if fnum(r.get("catchup")) > 0:
                    cus[s] = fnum(r.get("catchup"))
                for key in ("mom_mismatch", "basis_mismatch"):
                    x = fnum(r.get(key))
                    if x == x:
                        if key == "mom_mismatch":
                            mm = x if mm != mm else max(mm, x)
                        else:
                            bm = x if bm != bm else max(bm, x)
                if lo <= s <= hi:
                    sd = fnum(r.get("send"))
                    if sd == sd:
                        sends.append(sd)
                    drop += fnum(r.get("drop2")) if r.get("drop2") not in (None, "") else 0.0
                    a2 += fnum(r.get("A2"))
    return dict(bits=bits / vals if vals > 0 else NAN, mm=mm, bm=bm, send=sum(sends) / len(sends) if sends else NAN,
                drop=drop / a2 if a2 > 0 else NAN, held=len(held), gapped=len(gapped),
                cu_n=len(cus), cu_mean=sum(cus.values()) / len(cus) if cus else NAN)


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
    run, ref, ctl = parse_loss([a.log]), parse_loss([REF_LOG]), parse_loss([CTL_LOG])
    ms, bad, spec, dark, gapmode, cuspec, avg = log_info(a.log)
    c = codec_info(a.run_dir, lo, hi)
    two = ":own2:" in spec or ":ownhead2:" in spec
    w = weight_info(a.run_dir) if two else None
    hh = head_info(a.run_dir) if (":ownhead:" in spec or ":ownhead2:" in spec) else None
    g_ref, g_ctl = gap(run, ref, steps), gap(run, ctl, steps)
    g501 = run[501] - ctl[501] if 501 in run and 501 in ctl else NAN
    t = [ms[s] for s in steps if s in ms]
    last = max(run) if run else 0
    tm = re.search(r"\+tail:([0-9]+):([0-9]+)", spec)
    ad = adam_info(a.log, a.run_dir)
    ex = hx = mx = gp = None
    with open(a.log, errors="replace") as f:  # brief L12-L14: kappa (raw difference), kappa_h (head), kappa_m (momentum slope)
        for ln in f:
            m, mh, mm, mg = EXTRAP.search(ln), HEXTRAP.search(ln), MEXTRAP.search(ln), EXGAP.search(ln)
            if m or mh or mm:
                ex, hx = (m.group(1) if m else None), (mh.group(1) if mh else None)
                mx, gp = (mm.group(1) if mm else None), (mg.group(1) if mg else None)
                break
    hb = re.search(r":headlag:([0-9]+)\+lag:([0-9]+)$", spec)
    sn = snap_spec(a.log)  # brief S5
    si = snap_info(a.run_dir) if sn else None
    link = ((f"`{spec}`" if spec else "-") + (f" tail from {tm.group(1)}% of the ranks {tm.group(2)} steps late" if tm else "")
            + (f" head {hb.group(1)} late, bulk {hb.group(2)} late" if hb else "")
            + ((f" head snapshot {sn} (k {si['k']} of K {si['K']}; early bits/value {si['early']:.3f}, head error "
                f"{si['hs']:.2f} x cap, partial batch {si['dk']:.2f} x cap)" if si else f" head snapshot {sn} (no xdc_s CSV)")
               if sn else "")
            + (f" head extrapolated over two steps, kappa_h {hx}" if hx else "")
            + (f" late piece extrapolated{' (raw difference over 2 steps)' if gp == '2' else ''}, kappa {ex}" if ex else "")
            + (f" late piece extrapolated by its momentum slope, kappa_m {mx}" if mx else "")
            + (f" Adam {ad['sch']}{' + EF' if ad['ef'] else ''}{', link ' + ad['link'] if ad['link'] else ''} (bits/value "
               f"{ad['bits']:.3f}, mismatch {ad['mm']:g})" if ad else "")
            + (f" hold ({c['held']} held)" if dark == "hold" else "")
            + (f" gap head ({c['gapped']} restricted)" if gapmode == "head" else "")
            + (f" catch-up {cuspec} (mean c {c['cu_mean']:.2f} on {c['cu_n']} bulk steps)" if cuspec else "")
            + (f" avg {avg}" if avg else "")
            + (f" wdist {w['last']:.2e} (last, max {w['max']:.2e}), wmove {w['wmove']:.2e} (mean), {w['navg']} averaged"
               if w else (" (no xdc_w CSV)" if two else ""))
            + (f" heads differ {hh['hdiff']:.3f} (mean), head share {hh['share']:.3f}" if hh
               else (" (no xdc_h CSV)" if (":ownhead:" in spec or ":ownhead2:" in spec) else "")))
    line = (f"| {a.id} | {a.job} | {link} | {c['bits']:.3f} | {fmt_gap(g_ref, len(steps))} | {fmt_gap(g_ctl, len(steps))} | "
            f"{g501:+.6f} | {c['mm']:g} / {c['bm']:g} | {c['send']:.3f} | {c['drop']:.4f} | {bad} | "
            f"{statistics.median(t) if t else NAN:.0f} | {last} |")
    print(line, flush=True)
    if a.out:
        new = not os.path.exists(a.out)
        with open(a.out, "a") as f:
            if new:
                f.write(f"# Brief L1 screens: 100 steps (501-600) on debug, window {a.window}\n\n"
                        "Written by `scripts/screen_line.py` (one line per screen, appended by the driver "
                        "`scripts/screen_driver.sh` when the job has left the queue). Gaps: mean paired per-step train "
                        "lm-loss gap ± Newey-West (lag 10) s.e.\n\n" + HEADER)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
