#!/usr/bin/env python3
"""Brief D2 (decay probe): per block of steps, decay beside const, the learning rate, whole-gradient lag-1 / lag-2
cosines, the alternating share, |G|^2 and the fronts; the paired train-loss difference of each run to the horizon
control; validation decay vs const. Standard library only (python3.11, login node, seconds).

    cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
    python3.11 -B analysis/2026-12-24-adam-profiles-decay/scripts/decay_table.py decay=5710664 const=5710665 \\
        [--ctl 5707219] [--range 2001-2500] [--block 100] [--width W] [--lr-check decay=2000] [--val-at 2500]

LABEL=JOB: the run directory comes from the job log's name (logs/*-<JOB>.log -> <runs>/<name>); it must hold the
gradient-norm recorder with lags (logs/gradnorms, GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8) and the monitor
(logs/spectral_adapt, MUON_SPECTRAL=adapt:0:1). --ctl: the run both are paired with on the same batches (the horizon
control 5707219, which has the monitor but no gradient recorder; only its loss is used).

Definitions: the helpers of analysis/2026-12-24-horizon-seeds/scripts/seed_table.py (docstring there): whole lag-k
cosine (gradstat_consistency / layer_profiles), alternating share (summarize_detail.split3, 2026-12-15; in brackets
the 2026-12-14 hill share of |G|^2, (wl_2 - wl_1)/2), |G|^2 = mean per step of sum |G_t|^2 over the Muon matrices with
the lag field ("all": every parameter segment), front = pingpong_front.fronts of each window of width W (default 20)
tiling the block, uphill shares of the bins 25-50% and 50-100% pooled over the block (pingpong_front.window_stats).
Learning rate and lm loss from the job log (pingpong_front.ITER_RE / run_table.parse). Paired loss: mean over the
block of run - ctl per step, +- Newey-West s.e. (run_table.block_nw), and the largest |run - ctl| with its step.
--lr-check LABEL=S0: largest relative deviation of the printed rate from 3e-5 + 2.7e-4 (1 - (s - S0)/500) over the
run's logged steps in (S0, S0 + 500] (the D2 schedule: linear from 3e-4 at S0 to 3e-5 at S0 + 500).

Blocks a run does not cover are refused ("NOT COVERED: ..." in the cell, a line on stderr, exit status 1).
"""
import argparse
import os
import sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-24-horizon-seeds/scripts"))
import seed_table as st  # noqa: E402

pf, rt = st.pf, st.rt


def lr_formula(s, s0, peak=3e-4, low=3e-5, length=500):
    return low + (peak - low) * (1 - (s - s0) / length)


class Run:
    def __init__(self, label, job, width):
        self.label, self.job = label, job
        self.err = {}
        self.log = st.job_log(job)  # NotCovered if the job has not started
        self.lr, _ = pf.read_joblogs([self.log])
        self.it, _, self.val = rt.parse(self.log)
        try:
            self.rec = st.LagRecord(st.run_dir_of(self.log))
        except st.NotCovered as e:
            self.rec, self.err["rec"] = None, e
        try:
            self.ad = st.Adapt(self.log, width)
        except st.NotCovered as e:
            self.ad, self.err["ad"] = None, e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", metavar="LABEL=JOB")
    ap.add_argument("--ctl", default="5707219", help="job paired on the same batches (loss only)")
    ap.add_argument("--range", default="2001-2500")
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--width", type=int, default=None, help="front window width (default: smallest multiple of K >= 20)")
    ap.add_argument("--lr-check", action="append", default=None, metavar="LABEL=S0")
    ap.add_argument("--val-at", type=int, default=2500)
    a = ap.parse_args()
    first, last = (int(x) for x in a.range.split("-"))
    blocks = [(lo, min(lo + a.block - 1, last)) for lo in range(first, last + 1, a.block)]
    runs = []
    for spec in a.runs:
        label, job = spec.split("=")
        try:
            runs.append(Run(label, job, a.width))
        except st.NotCovered as e:
            runs.append((label, job, st.refuse(f"{label} {job}", e)))

    print(f"### D2 per {a.block}-step block: learning rate, whole-gradient lags, alternating share, |G|², fronts\n")
    head = ["block", "run", "lr first → last (job log)", "lag-1 / lag-2", "alternating (hill)", "|G|² Muon / all (mean per step)",
            "fronts ≥ 0.9 of the windows", "uphill 25-50% / 50-100% (block)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    widths = set()
    for lo, hi in blocks:
        for r in runs:
            if isinstance(r, tuple):
                print(f"| {lo}-{hi} | {r[0]} ({r[1]}) | {r[2]} |" + " |" * (len(head) - 3))
                continue
            where = f"{r.label} {lo}-{hi}"
            miss = [s for s in (lo, hi) if s not in r.lr]
            lr = (st.refuse(where + " lr", st.NotCovered(f"steps {', '.join(map(str, miss))} not in the job log"))
                  if miss else f"{r.lr[lo]:.4e} → {r.lr[hi]:.4e}")
            if r.rec is None:
                lag = alt = g2 = st.refuse(where + " lags", r.err["rec"])
            else:
                try:
                    o = st.lag_block(r.rec, lo, hi)
                    note = f" [{o['note']}]" if o["note"] else ""
                    lag = f"{o['wl1']:+.3f} / {o['wl2']:+.3f}{note}"
                    alt = f"{o['alt']:.3f} ({o['hillG']:.3f})"
                    g2 = f"{o['G2']:#.4g} / " + ("n/a" if o["G2all"] is None else f"{o['G2all']:#.4g}")
                except st.NotCovered as e:
                    lag = alt = g2 = st.refuse(where + " lags", e)
            if r.ad is None:
                fr = up = st.refuse(where + " fronts", r.err["ad"])
            else:
                widths.add(r.ad.width)
                try:
                    ws = [r.ad.window(w, w + r.ad.width - 1) for w in range(lo, hi + 1, r.ad.width)]
                    if ws[-1]["hi"] > hi:
                        raise st.NotCovered(f"block {lo}-{hi} is not a multiple of the window width {r.ad.width}")
                    fr = " ".join(st.fname(w["front"]) for w in ws)
                    b = r.ad.window(lo, hi)
                    up = f"{b['uphill'][6]:.3f} / {b['uphill'][7]:.3f}"
                except st.NotCovered as e:
                    fr = up = st.refuse(where + " fronts", e)
            print(f"| {lo}-{hi} | {r.label} ({r.job}) | {lr} | {lag} | {alt} | {g2} | {fr} | {up} |")
    print(f"\nWindow width of the fronts: {', '.join(map(str, sorted(widths))) or 'n/a'} steps, tiling the block.")

    # paired loss against the control
    print(f"\n### Paired train lm loss against the control (job {a.ctl}), per {a.block}-step block\n")
    try:
        ctl = rt.parse(st.job_log(a.ctl))[0]
    except st.NotCovered as e:
        ctl = None
        print(st.refuse(f"control {a.ctl}", e))
    real = [r for r in runs if not isinstance(r, tuple)]
    if ctl is not None and real:
        print("| block | " + " | ".join(f"{r.label} − ctl: mean ± s.e.; largest |diff| (step)" for r in real) + " |")
        print("|---|" + "---|" * len(real))
        for lo, hi in blocks:
            cells = []
            for r in real:
                miss = [s for s in range(lo, hi + 1) if s not in r.it or s not in ctl]
                if miss:
                    cells.append(st.refuse(f"{r.label} loss {lo}-{hi}", st.NotCovered(f"steps {st.ranges(miss)} not in both logs")))
                    continue
                d = {s: float(r.it[s][0]) - float(ctl[s][0]) for s in range(lo, hi + 1)}
                m, se = rt.block_nw(list(d.values()))
                smax = max(d, key=lambda s: abs(d[s]))
                cells.append(f"{m:+.5f} ± {se:.5f}; {d[smax]:+.5f} ({smax})")
            print(f"| {lo}-{hi} | " + " | ".join(cells) + " |")
        print()
        for r in real:
            both = sorted(s for s in r.it if s in ctl and first <= s <= last)
            if not both:
                print(f"- {r.label}: no common step with the control in {first}-{last}")
                continue
            d = {s: float(r.it[s][0]) - float(ctl[s][0]) for s in both}
            smax = max(d, key=lambda s: abs(d[s]))
            s0 = both[0]
            exact = r.it[s0][0] == ctl[s0][0] and r.it[s0][1] == ctl[s0][1]
            cover = "all" if len(both) == last - first + 1 else f"{len(both)} of {last - first + 1}"
            print(f"- {r.label}: common steps {st.ranges(both)} ({cover}); first step {s0}: lm {r.it[s0][0]} vs {ctl[s0][0]}, "
                  f"mtp {r.it[s0][1]} vs {ctl[s0][1]} ({'exact' if exact else 'NOT EXACT'}); largest |diff| over them "
                  f"{d[smax]:+.6f} at step {smax}; skipped {max(v[2] for v in r.it.values())}, nan {max(v[3] for v in r.it.values())}")

    # validation
    print(f"\n### Validation lm loss at {a.val_at} (decay against const only: same MAX_STEPS and evaluation history)\n")
    for r in real:
        v = r.val.get(a.val_at)
        print(f"- {r.label}: " + (f"{v:.4f}" if v is not None else st.refuse(f"{r.label} validation", st.NotCovered(
            f"no validation at {a.val_at} in the job log (evaluations at {', '.join(map(str, sorted(r.val))) or 'none'})"))))
    if len(real) == 2 and all(a.val_at in r.val for r in real):
        print(f"- {real[0].label} − {real[1].label}: {real[0].val[a.val_at] - real[1].val[a.val_at]:+.4f}")

    # learning-rate check
    checks = a.lr_check if a.lr_check is not None else ["decay=2000"]
    print("\n### Learning-rate check: printed rate against 3e-5 + 2.7e-4 (1 − (s − S0)/500)\n")
    for spec in checks:
        label, s0 = spec.split("=")
        s0 = int(s0)
        r = next((x for x in real if x.label == label), None)
        if r is None:
            print(f"- {label}: not among the runs read")
            continue
        ss = sorted(s for s in r.lr if s0 < s <= s0 + 500)
        if not ss:
            print("- " + st.refuse(f"{label} lr check", st.NotCovered(f"no logged step in {s0 + 1}-{s0 + 500}")))
            continue
        dev = max(abs(r.lr[s] - lr_formula(s, s0)) / lr_formula(s, s0) for s in ss)
        print(f"- {label} (S0 = {s0}): steps {st.ranges(ss)}; at {ss[0]} printed {r.lr[ss[0]]:.6e}, formula "
              f"{lr_formula(ss[0], s0):.6e}; at {ss[-1]} printed {r.lr[ss[-1]]:.6e}, formula {lr_formula(ss[-1], s0):.6e}; "
              f"largest relative deviation {dev:.1e} (7 printed digits: < 5e-7 expected)")

    if st.REFUSED:
        print("\nREFUSED (not covered by the runs):\n" + "\n".join("  " + m for m in st.REFUSED), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
