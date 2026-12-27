#!/usr/bin/env python
"""Link simulator, second round: a compressed Adam part and an adaptive bulk schedule (desk model, no GPU).

    /iopsstor/scratch/cscs/yqin/mbcscs/venv-plots/bin/python -B scripts/link_sim2.py [out_dir]

Same link traces, step timeline and sizes as link_sim.py (35B-A3B; head 3.15 Gbit, bulk 46.5 Gbit). New:

1. The Adam part at 16 bits per value (today, 18.9 Gbit), 4 bits (4.7 Gbit; loss-neutral in the 100-step screen)
   and 1.5 bits (1.8 Gbit; open).
2. Policy A:f, built from what the in-loop screens showed (README 2.1, 2.3): one step without bulk is free, a
   run of them costs about 0.007 loss per step, bulk on every second step is free, a lost packet is resent
   with the next bulk.
     - head + Adam part: after the backward pass, the step waits for them (as L);
     - bulk: sent while the optimizer and the next forward-backward run. When a bulk message starts, the sender
       picks its period from its capacity estimate: 1 (due at share f of the next forward-backward) if the
       message fits that window with a 10% margin, else 2 (due at share f of the forward-backward after next;
       the step in between runs on its head alone, and its head and Adam part go first on the link);
     - a bulk that is not complete at its due time is waited for (the forward-backward pauses), so there is
       never more than one step in a row without bulk;
     - capacity estimate: mean goodput over the previous step, smoothed (EWMA 0.5). Idealised: a sender sees
       its goodput only while it sends.
   F and L:f as in link_sim.py, for comparison.

Output per scenario, Adam bits and policy: mean step time, slowdown against no link, p99, and for A the share
of steps with the bulk on time / after a wait / skipped by plan; for L the share of steps whose bulk came whole
and the longest run of steps with less than half of it.
"""
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from link_sim import BULK, DT, EXACT, HEAD, HOURS, SCENARIOS, T_C, T_OPT, trace  # noqa: E402

MARGIN, EWMA = 0.9, 0.5


def run(policy, good, exact):
    cum = np.concatenate(([0.0], np.cumsum(good)))
    n = len(good)
    tc, topt = int(round(T_C / DT)), int(round(T_OPT / DT))
    kind, par = (policy.split(":") + ["0"])[:2]
    f = float(par)
    first = HEAD + exact  # what every step waits for

    def finish(k0, bits):
        return int(np.searchsorted(cum, cum[k0] + bits, side="left"))

    times, got, share = [], [], []  # got: 1 bulk on time, 2 after a wait, 0 none this step
    k, pend, est = 0, None, good[0] / DT
    while True:
        start, end_c, g, s = k, k + tc, 0, 0.0
        if kind == "F":
            k1 = finish(end_c, first + BULK) if end_c < n else n
            if k1 >= n:
                break
            g, s = 1, 1.0
        else:
            if pend is not None:
                p0, due, prio = pend
                if due > 0:
                    pend = (p0, due - 1, prio)
                else:
                    dl = k + int(round(f * tc))
                    if dl >= n:
                        break
                    done = int(np.searchsorted(cum, cum[p0] + prio + BULK, side="left"))
                    if done <= dl:
                        g, s = 1, 1.0
                    elif kind == "A":
                        if done >= n:
                            break
                        end_c += done - dl
                        g, s = 2, 1.0
                    else:  # L: what is not in by the deadline stays with the sender
                        s = (cum[dl] - cum[p0]) / BULK
                        g = 1 if s >= 1 else 0
                    pend = None
            if end_c >= n:
                break
            k1 = finish(end_c, first)
            if k1 >= n:
                break
            if pend is not None:
                pend = (pend[0], pend[1], pend[2] + first)
            else:
                period = 1
                if kind == "A" and BULK > MARGIN * est * (T_OPT + f * T_C):
                    period = 2
                pend = (k1, period - 1, 0.0)
        k = k1 + topt
        if k >= n:
            break
        est = (1 - EWMA) * est + EWMA * (cum[k] - cum[start]) / ((k - start) * DT)
        times.append((k - start) * DT)
        got.append(g)
        share.append(s)
    return np.array(times), np.array(got), np.array(share)


def longest(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


ADAM = [(16, "16 bits (today)"), (4, "4 bits"), (1.5, "1.5 bits")]
POLICIES = ["F", "L:0.5", "A:0.5", "A:0.9"]
PICK = ["40G steady", "10G steady", "40G, capacity halved 3 h in 6 h (fibre cut / diurnal)",
        "10G, the same dropouts and blackouts", "10G, capacity halved 3 h in 6 h",
        "40G +-30% over 1 min (assumed, shared path)",
        "10G +-60%, brownouts to 25% for 5 min every 30 min (assumed, shared path)"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
    names = list(SCENARIOS)
    lines = ["# Link simulator, second round: compressed Adam part, adaptive bulk schedule", "",
             f"{HOURS:.0f} h of link time per cell, the traces of link_sim.md; no-link step {T_C + T_OPT:.2f} s; head "
             f"{HEAD / 1e9:.2f} Gbit, bulk {BULK / 1e9:.1f} Gbit, Adam part {EXACT / 1e9:.1f} Gbit at 16 bits per value.", "",
             "Columns: slowdown of the mean step against no link; p99 step time; bulk on time / after a wait / none "
             "(share of steps); longest run of steps with less than half of the bulk.", ""]
    rows = []
    for name in PICK:
        good = trace(1000 + names.index(name), **SCENARIOS[name])
        lines += [f"## {name}", "", "| Adam part | policy | mean step s | slowdown | p99 s | on time | waited | none | longest run |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for bits, label in ADAM:
            for pol in POLICIES:
                t, g, s = run(pol, good, EXACT * bits / 16)
                if len(t) == 0:
                    continue
                r = (name, bits, pol, t.mean(), t.mean() / (T_C + T_OPT) - 1, np.percentile(t, 99), (g == 1).mean(),
                     (g == 2).mean(), (g == 0).mean(), longest(s < 0.5))
                rows.append(r)
                lines.append(f"| {label} | {pol} | {r[3]:.2f} | {100 * r[4]:+.1f}% | {r[5]:.1f} | {100 * r[6]:.1f}% | "
                             f"{100 * r[7]:.1f}% | {100 * r[8]:.1f}% | {r[9]} |")
        lines.append("")
    with open(os.path.join(out, "link_sim2.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "link_sim2.csv"), "w") as fh:
        fh.write("scenario,adam_bits,policy,mean_s,slowdown,p99_s,on_time,waited,none,longest_low\n")
        for r in rows:
            fh.write(",".join([f'"{r[0]}"', str(r[1]), r[2]] + [f"{x:.4f}" if isinstance(x, float) else str(x) for x in r[3:]]) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
