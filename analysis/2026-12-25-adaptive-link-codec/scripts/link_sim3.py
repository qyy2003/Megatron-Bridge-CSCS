#!/usr/bin/env python
"""Link simulator, third round: the policies that the measurements allow, with their measured loss cost.

    /iopsstor/scratch/cscs/yqin/mbcscs/venv-plots/bin/python -B scripts/link_sim3.py [out_dir]

Desk model, no GPU, no training. It answers one question: for a given link, how much step time does each
exchange policy cost, and which measured loss cost goes with it.

Reused from link_sim.py / link_sim2.py (IMPORTED, not copied)
-------------------------------------------------------------
- Timing model (35B-A3B): forward-backward T_C = 10.1 s, optimizer T_OPT = 2.97 s, tick DT = 0.05 s.
  A step is: forward-backward, then wait for what the policy needs before the step, then the optimizer.
  On the tick grid the optimizer is 59 ticks = 2.95 s, so a step without any wait takes 13.05 s, not 13.07 s
  (the same in link_sim2.py). Slowdowns here are against 13.05 s, so that no wait is 0%. link_sim2.py divides
  by 13.07 s: for the same mean step time its slowdown column is lower by 0.15% of the step time
  (0.15 points at no slowdown, 0.3 points at +100%).
- Traffic per step and direction: Muon head 3.15 Gbit, Muon bulk 46.55 Gbit, Adam part 18.88 Gbit at 16 bits.
- Link traces: link_sim.trace() with the seeds of link_sim2.py (1000 + index in SCENARIOS), the seven traces of
  link_sim2.PICK. Added here: "blackout" (10G steady, one 60 s outage every 30 min, periodic, first at
  15 min), "slow" (2.5G steady), and a 1e6 Gbit/s trace used only for the sanity check.
- link_sim2.run("F", ...) is called for the comparison with SYNC.
One direction is modelled; both directions are taken to be alike (as in link_sim.py).

Traffic by rank band
--------------------
The head (top 5% of the ranks) uses link_sim.py's measured number: 0.09 of 1.42 bits per value = 3.15 Gbit.
This is 6.3% of the Muon bits, less than the head's share of the coefficients (1 - 0.95^2 = 9.75%).
link_sim2.py has no numbers for the bands inside the bulk, so the bulk (46.55 Gbit) is split in proportion to
the number of coefficients: 5-25% of the ranks 0.95^2 - 0.75^2 = 0.34, 25-50% 0.3125, below 50% 0.25, each
divided by 0.9025. Parts per step: head, mid (5-25%), b25 (25-50%), tail (below 50%), adam.

Adam codings: 16, 4 and 1.5 bits per value (link_sim2.ADAM, so that SYNC can be compared with F), and
1.02 bits per value, the bench rate of the 1-bit scheme `S` (A1_adam_part.md), the scheme of the loss table.

Link and queue
--------------
The link carries cum[k] bits up to tick k (the trace). Each part of each step is one item. Items are sent in
the order the policy gives; the link never idles while an item is queued. "Part p is d steps late at step n"
means: the newest step whose part p has fully arrived when step n is taken is n - d.
Times are rounded up to ticks, as in link_sim2.py: a non-empty wait is at least 0.05 s (0.38% of a step),
so SYNC and HEAD-FIRST read up to 0.38 points too high.

Policies
--------
All parts of step n are queued when the backward pass of step n ends.
- SYNC        Step n is taken when every part of step n has arrived. (= policy F of link_sim2.py.)
- HEAD-FIRST  Step n is taken when the head of step n and every other part of step n-1 have arrived.
              Send order: what the next step needs first; the head of step n before the rest of step n-1
              makes no difference because both are needed.
- LOCAL-HEAD  Step n is taken when every part of step n-1 has arrived (the head of step n comes from the
              datacenter's own gradient). Nothing of step n is needed.
- LOCAL-HEAD+SLIP  As LOCAL-HEAD, but a part may be later than one step up to a hard limit:
              adam 4 steps, tail (below 50%) 8 steps; head, mid and b25 1 step. Step n is taken when part p
              of every step <= n - limit(p) has arrived; else the step waits.
              Send order: first what the next step needs (items at their limit), then the rest by class:
              head, mid, b25, tail, adam, oldest first inside a class. So the Adam part slips first, the tail
              next, and an item that reaches its limit jumps the queue.
              Fallback: at the end of each backward pass the sender estimates the long-run capacity as the
              trailing mean of the link's goodput over EST_S = 600 s (idealised: known also while the sender
              is idle). If estimate x no-link step time (13.05 s) < traffic per step / 0.9, slipping is off:
              every limit is 1, so the step waits until the whole backlog is in (= LOCAL-HEAD). Slipping is
              on again when the estimate is back above the threshold. The hard limits bound the backlog in
              any case (at most 3 Adam parts and 7 tails behind); the fallback is there because on a link
              that is too slow for good, slipping pays the loss cost and saves no time.
- LOCAL-HEAD+SLIP25  The same with b25 (25-50%) allowed 2 steps late, class order head, mid, b25, tail, adam.
- OWN-ALL     Step n is taken on the datacenter's own gradient. Every part of step n-8 must have arrived;
              else the step waits. Send order: oldest step first. No fallback rule.

Loss cost (inputs, measured on a 0.8B model against the plain codec; not re-derived here)
-----------------------------------------------------------------------------------------
- SYNC 0. HEAD-FIRST +0.004 (flat over 444 steps). LOCAL-HEAD +0.004 with one weight set; with two real
  weight sets +0.010 (100 steps) rising to +0.012 (400 steps, averaged model). A deployment of LOCAL-HEAD has
  two weight sets, so two columns are reported: "1 ws" and "2 ws" (= 1 ws + 0.008).
- Adam part: one step late 0.000 (measured with the 1-bit scheme; assumed for the other codings), four late
  +0.005. Two or three late is not measured and is charged as four late.
- Tail below 50% four or eight late: +0.025 in total (this row contains the +0.004). Two or three late is not
  measured and is charged the same.
- Tail from 25% two late: +0.031 in total.
- OWN-ALL: +0.02 (+-0.01) on every step, whatever the lateness up to 8.
Rule per step: Muon cost of the state + Adam cost. The measured rows are totals of a whole Muon state, so the
script adds increments over the +0.004 state, not the totals:
    all Muon parts one late                0.004
    tail 2-8 late, b25 one late            0.025
    b25 two late, tail two late            0.031
    b25 two late, tail 3-8 late            0.031 + (0.025 - 0.004) = 0.052   (not measured; additive)
    Adam 2-4 late                          + 0.005
    two weight sets (LOCAL-HEAD and SLIP)  + 0.008
ADDITIVITY IS AN ASSUMPTION. The measurements show roughly additive costs across bands for two-step lateness.
They show that head and bulk are NOT additive when the head itself is late; no policy here lets the head's
fresh term be late, so that case does not occur. The mean is weighted by step time (a step that waits for
the link counts for longer); the mean per step is reported next to it, because the measured gaps are at equal
step count. Both treat the cost as immediate and without memory; the measurements are of states held for 100
steps or more.
The cost of the Adam coding itself (4 bits, 1 bit) is not in the table and not in the loss cost.

Output: data/link_sim3.md, data/link_sim3.csv (one row per trace, Adam coding and policy), with the sanity
checks: infinite link, SYNC against link_sim2's F, and the ordering of the slowdowns.
"""
import os
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from link_sim import BULK, DT, EXACT, HEAD, HOURS, SCENARIOS, T_C, T_OPT, trace  # noqa: E402
from link_sim2 import PICK, run as run2  # noqa: E402

W_NOM = T_C + T_OPT  # nominal no-link step, s (link_sim2's divisor)
W_STEP = (int(round(T_C / DT)) + int(round(T_OPT / DT))) * DT  # no-link step on the tick grid, s
EPS = 1.0e3  # bits; float slack on a queue of 1e10-bit items
EST_S, MARGIN = 600.0, 0.9
PARTS = ["head", "mid", "b25", "tail", "adam"]
ADAM = [(16, "16 bits"), (4, "4 bits"), (1.5, "1.5 bits"), (1.02, "1-bit scheme (1.02 bits)")]

# measured loss costs (the brief's table)
C_HEAD_FIRST = 0.004
C_LOCAL_1WS = 0.004
C_LOCAL_2WS_100, C_LOCAL_2WS_400 = 0.010, 0.012
C_ADAM_4LATE = 0.005
C_TAIL50 = 0.025
C_TAIL25_2 = 0.031
C_OWN_ALL, C_OWN_ALL_PM = 0.02, 0.01
INC_2WS = C_LOCAL_2WS_400 - C_LOCAL_1WS
INC_TAIL50 = C_TAIL50 - C_LOCAL_1WS

ONE = {p: 1 for p in PARTS}
POLICIES = {
    "SYNC": dict(dmax={p: 0 for p in PARTS}, fifo=False, slip=False),
    "HEAD-FIRST": dict(dmax=dict(ONE, head=0), fifo=False, slip=False),
    "LOCAL-HEAD": dict(dmax=ONE, fifo=False, slip=False),
    "LOCAL-HEAD+SLIP": dict(dmax=dict(ONE, adam=4, tail=8), fifo=False, slip=True),
    "LOCAL-HEAD+SLIP25": dict(dmax=dict(ONE, adam=4, tail=8, b25=2), fifo=False, slip=True),
    "OWN-ALL": dict(dmax={p: 8 for p in PARTS}, fifo=True, slip=False),
}
ORDERED = ["SYNC", "HEAD-FIRST", "LOCAL-HEAD", "LOCAL-HEAD+SLIP"]


def sizes(adam_bits):
    n5, n25, n50 = 0.95 ** 2, 0.75 ** 2, 0.5 ** 2
    return {"head": HEAD, "mid": BULK * (n5 - n25) / n5, "b25": BULK * (n25 - n50) / n5, "tail": BULK * n50 / n5,
            "adam": EXACT * adam_bits / 16}


def simulate(policy, good, size, est_s=EST_S):
    """Replay the step loop. Returns per-step arrays: time s, wait s, lateness per part, slipping allowed."""
    spec = POLICIES[policy]
    cum = np.concatenate(([0.0], np.cumsum(good)))
    n = len(good)
    tc, topt = int(round(T_C / DT)), int(round(T_OPT / DT))
    total = sum(size.values())
    rank = {p: i for i, p in enumerate(PARTS)}
    q = []  # [step, part, bits left], in send order
    newest = {p: -1 for p in PARTS}  # newest step whose part p has fully arrived

    def serve(a, b):
        cap = cum[b] - cum[a]
        while q and cap > -EPS:
            it = q[0]
            if it[2] <= cap + EPS:
                cap -= it[2]
                newest[it[1]] = max(newest[it[1]], it[0])
                q.pop(0)
            else:
                it[2] -= max(cap, 0.0)
                break

    times, waits, late, slip_on = [], [], [], []
    k = now = step = 0
    while True:
        start, end_c = k, k + tc
        if end_c >= n:
            break
        serve(now, end_c)
        for p in PARTS:
            if size[p] > 0:
                q.append([step, p, size[p]])
        dmax, on = spec["dmax"], True
        if spec["slip"] and est_s is not None:
            w0 = max(0, end_c - int(round(est_s / DT)))
            est = (cum[end_c] - cum[w0]) / ((end_c - w0) * DT)
            on = est * W_STEP >= total / MARGIN
            if not on:
                dmax = ONE

        def key(it):
            m, p = it[0], it[1]
            urgent = 0 if m <= step - dmax[p] else (1 if m <= step + 1 - dmax[p] else 2)
            return (urgent, m, rank[p]) if spec["fifo"] else (urgent, rank[p], m)

        q.sort(key=key)
        need = sum(it[2] for it in q if it[0] <= step - dmax[it[1]])
        k1 = int(np.searchsorted(cum, cum[end_c] + need, side="left")) if need > EPS else end_c
        if k1 >= n:
            break
        serve(end_c, k1)
        now = k1
        k = k1 + topt
        if k >= n:
            break
        times.append((k - start) * DT)
        waits.append((k1 - end_c) * DT)
        late.append([step - newest[p] for p in PARTS])
        slip_on.append(on)
        step += 1
    return np.array(times), np.array(waits), np.array(late, dtype=int).reshape(-1, len(PARTS)), np.array(slip_on)


def loss_cost(policy, t, late):
    """Mean loss cost: weighted by step time (one weight set, two weight sets), and per step (the same two)."""
    L = dict(zip(PARTS, late.T))
    adam = np.where(L["adam"] >= 2, C_ADAM_4LATE, 0.0)
    if policy == "SYNC":
        c1 = np.zeros(len(t))
        c2 = c1
    elif policy == "HEAD-FIRST":
        c1 = C_HEAD_FIRST + adam
        c2 = c1  # one weight set by construction
    elif policy == "OWN-ALL":
        c1 = np.full(len(t), np.nan)  # the brief's row is for two weight sets
        c2 = np.full(len(t), C_OWN_ALL)
    else:
        muon = np.where(L["b25"] >= 2, C_TAIL25_2 + np.where(L["tail"] >= 3, INC_TAIL50, 0.0),
                        np.where(L["tail"] >= 2, C_TAIL50, C_LOCAL_1WS))
        c1 = muon + adam
        c2 = c1 + INC_2WS
    w = t / t.sum()
    return float((c1 * w).sum()), float((c2 * w).sum()), float(c1.mean()), float(c2.mean())


def stats(policy, t, wait, late, on):
    L = dict(zip(PARTS, late.T))
    c1, c2, c1s, c2s = loss_cost(policy, t, late)
    msg = late.max(axis=1)

    def sl(x):  # share of steps at least two late, mean lateness of those, largest lateness
        m = x >= 2
        return float(m.mean()), float(x[m].mean()) if m.any() else 0.0, int(x.max())

    a, tl, b = sl(L["adam"]), sl(L["tail"]), sl(L["b25"])
    o = sl(msg)
    slipped = (L["adam"] >= 2) | (L["tail"] >= 2) | (L["b25"] >= 2)
    return dict(steps=len(t), mean_s=float(t.mean()), slowdown=float(t.mean() / W_STEP - 1), p99_s=float(np.percentile(t, 99)),
                max_wait_s=float(wait.max()), waited=float((wait > DT + 1e-9).mean()),
                adam_slip=a[0], adam_late_mean=a[1], adam_late_max=a[2],
                tail_slip=tl[0], tail_late_mean=tl[1], tail_late_max=tl[2],
                b25_slip=b[0], b25_late_max=b[2],
                msg_slip=o[0], msg_late_mean=float(msg.mean()), msg_slip_mean=o[1], msg_late_max=o[2],
                unmeasured_state=float(((L["b25"] >= 2) & (L["tail"] >= 3)).mean()),
                wait_while_slipped=float(((wait > DT + 1e-9) & slipped).mean()),
                fallback_time=float(t[~on].sum() / t.sum()) if len(on) else 0.0,
                loss_1ws=c1, loss_2ws=c2, loss_1ws_step=c1s, loss_2ws_step=c2s, t_total=float(t.sum()))


def blackout_trace(nominal=10.0, every=1800.0, dur=60.0, first=900.0):
    c = np.full(int(HOURS * 3600 / DT), nominal * 1e9)
    t0 = first
    while t0 < HOURS * 3600:
        c[int(t0 / DT):int((t0 + dur) / DT)] = 0.0
        t0 += every
    return c * DT


def steady(gbit):
    return np.full(int(HOURS * 3600 / DT), gbit * 1e9 * DT)


def pct(x):
    return f"{100 * x:+.1f}%"


def lc(x):
    return "–" if x != x else f"{x:+.4f}"


def slipcell(share, mean):
    return "0" if share == 0 else f"{100 * share:.1f}% ({mean:.1f})"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data")
    t_begin = time.time()
    names = list(SCENARIOS)
    traces = [(nm, trace(1000 + names.index(nm), **SCENARIOS[nm])) for nm in PICK]
    traces.append(("10G steady, one 60 s outage every 30 min (blackout; added)", blackout_trace()))
    traces.append(("2.5G steady (slow; added)", steady(2.5)))
    pols = list(POLICIES)
    res = {}  # (trace, bits, policy) -> stats
    raw = {}
    for nm, good in traces:
        for bits, _ in ADAM:
            for pol in pols:
                r = simulate(pol, good, sizes(bits))
                res[nm, bits, pol] = stats(pol, *r)
                raw[nm, bits, pol] = r[0]
        print(f"[{time.time() - t_begin:6.1f} s] done: {nm}", flush=True)

    size1 = sizes(1.02)
    L = ["# Link simulator, third round: measured policies and their loss cost", "",
         f"{HOURS:.0f} h of link time per cell; no-link step {W_STEP:.2f} s on the tick grid of {DT} s (forward-backward {T_C} s + "
         f"optimizer {T_OPT} s = {W_NOM:.2f} s nominal; the optimizer rounds to 2.95 s). Slowdowns are against {W_STEP:.2f} s. "
         f"link_sim2.md divides by {W_NOM:.2f} s, so for the same mean step time its slowdowns are lower by "
         f"{100 * (W_NOM / W_STEP - 1):.2f}% of the step time. Timing, traffic and traces imported from link_sim.py / link_sim2.py.", "",
         f"Traffic per step and direction (Gbit): head {HEAD / 1e9:.2f}, 5-25% {size1['mid'] / 1e9:.2f}, 25-50% "
         f"{size1['b25'] / 1e9:.2f}, below 50% {size1['tail'] / 1e9:.2f} (Muon {(HEAD + BULK) / 1e9:.2f}); Adam part "
         + ", ".join(f"{EXACT * b / 16 / 1e9:.2f} at {lab}" for b, lab in ADAM) + ".",
         "Head: link_sim.py's measured bits. Bands inside the bulk: in proportion to the number of coefficients.", "",
         "Policies and the loss-cost rule: docstring of scripts/link_sim3.py. Loss cost = gap in training loss "
         "against the plain codec, measured on a 0.8B model, weighted by step time. '1 ws' = one weight set "
         "(emulation), '2 ws' = two real weight sets (+0.008 for LOCAL-HEAD and its variants; the deployment case). "
         f"OWN-ALL is +{C_OWN_ALL} ± {C_OWN_ALL_PM}. Adding costs is an assumption.", "",
         "Columns: slowdown of the mean step against no link; p99 step time; longest wait for the link in one step; "
         "share of steps that waited more than one tick; slipped parts as share of steps at least two steps late "
         "(mean lateness of those steps); for OWN-ALL the 'tail' column is the whole message; share of steps that waited "
         "although a part was already slipped; share of time with slipping switched off (fallback); loss cost weighted "
         "by time for one and two weight sets, and per step for two.", ""]

    # ---- summary
    L += ["## Summary: slowdown / loss cost (2 ws where the policy has two weight sets)", "",
          "rho = mean capacity of the trace x no-link step time / traffic per step (see the next section).", ""]
    for bits, lab in (ADAM[3], ADAM[1]):
        tot = sum(sizes(bits).values())
        L += [f"### Adam part at {lab}: traffic {tot / 1e9:.1f} Gbit per step", "",
              "| trace | mean Gbit/s | rho | " + " | ".join(pols) + " |", "|---|---:|---:|" + "---:|" * len(pols)]
        for nm, good in traces:
            cap = good.mean() / DT
            L.append(f"| {nm} | {cap / 1e9:.1f} | {cap * W_STEP / tot:.2f} | " + " | ".join(f"{pct(res[nm, bits, p]['slowdown'])} / {lc(res[nm, bits, p]['loss_2ws'])}"
                                               for p in pols) + " |")
        L.append("")
        L += ["Longest wait for the link in one step (s):", "", "| trace | " + " | ".join(pols) + " |", "|---|" + "---:|" * len(pols)]
        for nm, _ in traces:
            L.append(f"| {nm} | " + " | ".join(f"{res[nm, bits, p]['max_wait_s']:.1f}" for p in pols) + " |")
        L.append("")

    # ---- steady sweep in rho = capacity x no-link step / traffic per step
    RHOS = [0.25, 0.5, 0.75, 0.9, 0.95, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0]
    sweep = {}
    L += ["## Steady link, by rho = capacity x no-link step time / traffic per step", "",
          f"rho = 1: the link carries exactly one step's traffic in one no-link step ({W_STEP:.2f} s). Slowdown / loss cost "
          "(2 ws where it applies). SLIP is at fallback below rho = 1.11 (the 0.9 margin).", ""]
    for bits, lab in ADAM:
        sz = sizes(bits)
        tot = sum(sz.values())
        L += [f"### Adam part at {lab}: traffic {tot / 1e9:.1f} Gbit per step, head {100 * HEAD / tot:.1f}% of it", "",
              "| rho | capacity Gbit/s | " + " | ".join(pols) + " | OWN-ALL: mean lateness |", "|---:|---:|" + "---:|" * (len(pols) + 1)]
        for rho in RHOS:
            cap = rho * tot / W_STEP / 1e9
            good = steady(cap)
            cells = []
            for pol in pols:
                s = stats(pol, *simulate(pol, good, sz))
                sweep[bits, rho, pol] = s
                cells.append(f"{pct(s['slowdown'])} / {lc(s['loss_2ws'])}")
            L.append(f"| {rho:g} | {cap:.2f} | " + " | ".join(cells) + f" | {sweep[bits, rho, 'OWN-ALL']['msg_late_mean']:.1f} |")
        L.append("")
        print(f"[{time.time() - t_begin:6.1f} s] sweep done: {lab}", flush=True)

    # ---- sanity checks
    L += ["## Sanity checks", ""]
    inf = steady(1.0e6)
    ticks = {}  # policy -> set of waits per step in ticks, over the Adam codings
    for bits, lab in ADAM:
        for pol in pols:
            s = stats(pol, *simulate(pol, inf, sizes(bits)))
            ticks.setdefault(pol, set()).add(round(s["slowdown"] * W_STEP / DT, 6))
    f_inf = run2("F", inf, EXACT)[0].mean()
    zero = [p for p in pols if ticks[p] == {0.0}]
    tick = [p for p in pols if ticks[p] == {1.0}]
    ok1 = len(zero) + len(tick) == len(pols)
    L += [f"1. Infinite link (1e6 Gbit/s), all Adam codings. Slowdown exactly 0: {', '.join(zero)}. "
          f"Exactly one tick ({DT} s) per step, {pct(DT / W_STEP)}: {', '.join(tick) if tick else 'none'}. These two wait for a "
          f"non-empty message before the step, and a non-empty wait is rounded up to one tick (link_sim2's F on the same "
          f"trace: mean step {f_inf:.2f} s = {W_STEP:.2f} s + one tick). {'PASS' if ok1 else 'FAIL'}: no policy waits for the "
          f"link beyond the time resolution.", ""]

    L += ["2. SYNC against policy F of link_sim2.py (same trace, same Adam bits). 'F rerun' calls link_sim2.run; 'F file' is "
          f"data/link_sim2.csv. Slowdowns in the last two columns are both computed link_sim2's way (divided by {W_NOM:.2f} s).", "",
          "| trace | Adam bits | SYNC mean step s | F rerun | F file | SYNC − F rerun | SYNC slowdown ÷13.07 | F file slowdown |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    f_file = {}
    p2 = os.path.join(HERE, "..", "data", "link_sim2.csv")
    if os.path.exists(p2):
        with open(p2) as fh:
            next(fh)
            for line in fh:
                sc, rest = line.rsplit('",', 1)
                c = rest.strip().split(",")
                if c[1] == "F":
                    f_file[sc.lstrip('"'), float(c[0])] = (float(c[2]), float(c[3]))
    worst_f = worst_file = worst_sd = 0.0
    for nm, good in traces[:len(PICK)]:
        for bits in (16, 4, 1.5):
            tf = run2("F", good, EXACT * bits / 16)[0]
            s = res[nm, bits, "SYNC"]
            d = s["mean_s"] - tf.mean()
            sd = s["mean_s"] / W_NOM - 1
            worst_f = max(worst_f, abs(d), abs(s["steps"] - len(tf)))
            ff = f_file.get((nm, float(bits)))
            if ff is not None:
                worst_file = max(worst_file, abs(round(s["mean_s"], 4) - ff[0]))
                worst_sd = max(worst_sd, abs(round(sd, 4) - ff[1]))
            L.append(f"| {nm} | {bits:g} | {s['mean_s']:.4f} | {tf.mean():.4f} | {'–' if ff is None else f'{ff[0]:.4f}'} | {d:+.1e} | "
                     f"{pct(sd)} | {'–' if ff is None else pct(ff[1])} |")
    ok2 = worst_f < 1e-9 and worst_file < 1e-4 + 1e-12 and worst_sd < 1e-4 + 1e-12 and len(f_file) == 21
    L += ["", f"{'PASS' if ok2 else 'FAIL'}: largest difference in mean step time to the rerun {worst_f:.1e} s (step counts equal), "
          f"to the file {worst_file:.1e} s, in slowdown to the file {worst_sd:.1e} ({len(f_file)} F rows read). "
          f"The SYNC slowdowns in the other tables of this file are against {W_STEP:.2f} s and therefore higher than "
          f"link_sim2.md's by {100 * (W_NOM / W_STEP - 1):.2f}% of the step time.", ""]

    viol, n_cmp, viol_common = [], 0, []
    for nm, _ in traces:
        for bits, lab in ADAM:
            for a, b in zip(ORDERED[:-1], ORDERED[1:]):
                n_cmp += 1
                if res[nm, bits, a]["mean_s"] < res[nm, bits, b]["mean_s"] - 1e-9:
                    viol.append((nm, lab, a, b, res[nm, bits, a]["mean_s"] - res[nm, bits, b]["mean_s"]))
                m = min(len(raw[nm, bits, a]), len(raw[nm, bits, b]))
                if raw[nm, bits, a][:m].sum() < raw[nm, bits, b][:m].sum() - 1e-6:
                    viol_common.append((nm, lab, a, b))
    extra = {"SLIP25 <= SLIP": 0, "OWN-ALL <= LOCAL-HEAD": 0}
    for nm, _ in traces:
        for bits, _ in ADAM:
            extra["SLIP25 <= SLIP"] += res[nm, bits, "LOCAL-HEAD+SLIP25"]["mean_s"] > res[nm, bits, "LOCAL-HEAD+SLIP"]["mean_s"] + 1e-9
            extra["OWN-ALL <= LOCAL-HEAD"] += res[nm, bits, "OWN-ALL"]["mean_s"] > res[nm, bits, "LOCAL-HEAD"]["mean_s"] + 1e-9
    ok3 = not viol_common
    L += [f"3. Ordering SYNC ≥ HEAD-FIRST ≥ LOCAL-HEAD ≥ LOCAL-HEAD+SLIP, {n_cmp} comparisons ({len(traces)} traces × "
          f"{len(ADAM)} codings × 3 pairs). On the time for the same number of steps: {len(viol_common)} violations. "
          f"On the reported mean step time (each run has its own number of steps in {HOURS:.0f} h): {len(viol)} violations"
          + (": " + "; ".join(f"{v[0]} / {v[1]}: {v[2]} < {v[3]} by {-v[4]:.4f} s" for v in viol) if viol else "")
          + f". {'PASS' if ok3 else 'FAIL'}.",
          f"   Not guaranteed, observed: LOCAL-HEAD+SLIP25 slower than LOCAL-HEAD+SLIP in {extra['SLIP25 <= SLIP']} of "
          f"{len(traces) * len(ADAM)} cells; OWN-ALL slower than LOCAL-HEAD in {extra['OWN-ALL <= LOCAL-HEAD']}.", ""]

    # ---- fallback detection: sensitivity
    L += ["## LOCAL-HEAD+SLIP: the fallback rule (trailing-mean window of the capacity estimate)", "",
          "Slowdown / loss cost (2 ws, by time) / share of time with slipping off / longest wait for the link in one step (s). "
          "'none' = slipping never switched off.", "",
          "| trace | Adam part | LOCAL-HEAD | 60 s | 600 s (used) | 3600 s | none |", "|---|---|---:|---:|---:|---:|---:|"]
    for nm, good in traces:
        if nm in PICK[:2] or nm.startswith("40G"):
            continue
        for bits, lab in ADAM:
            if bits not in (1.02, 4, 16):
                continue
            cells = []
            for est in (60.0, 600.0, 3600.0, None):
                s = stats("LOCAL-HEAD+SLIP", *simulate("LOCAL-HEAD+SLIP", good, sizes(bits), est_s=est))
                cells.append(f"{pct(s['slowdown'])} / {lc(s['loss_2ws'])} / {100 * s['fallback_time']:.0f}% / {s['max_wait_s']:.0f}")
            b = res[nm, bits, "LOCAL-HEAD"]
            L.append(f"| {nm} | {lab} | {pct(b['slowdown'])} / {lc(b['loss_2ws'])} / – / {b['max_wait_s']:.0f} | " + " | ".join(cells) + " |")
        print(f"[{time.time() - t_begin:6.1f} s] fallback sensitivity done: {nm}", flush=True)
    L.append("")

    # ---- full tables
    L += ["## Full tables", ""]
    for nm, _ in traces:
        L += [f"### {nm}", "",
              "| Adam part | policy | mean step s | slowdown | p99 s | longest wait s | steps waited | Adam ≥2 late | tail ≥2 late | "
              "25-50% 2 late | wait while slipped | fallback | loss 1 ws | loss 2 ws | loss 2 ws per step |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for bits, lab in ADAM:
            for pol in pols:
                s = res[nm, bits, pol]
                own = pol == "OWN-ALL"
                L.append(f"| {lab} | {pol} | {s['mean_s']:.2f} | {pct(s['slowdown'])} | {s['p99_s']:.1f} | {s['max_wait_s']:.1f} | "
                         f"{100 * s['waited']:.1f}% | {'–' if own else slipcell(s['adam_slip'], s['adam_late_mean'])} | "
                         + (slipcell(s['msg_slip'], s['msg_slip_mean']) if own else slipcell(s['tail_slip'], s['tail_late_mean']))
                         + f" | {slipcell(s['b25_slip'], 2.0) if not own else '–'} | {100 * s['wait_while_slipped']:.1f}% | "
                         f"{100 * s['fallback_time']:.0f}% | {lc(s['loss_1ws'])} | {lc(s['loss_2ws'])} | {lc(s['loss_2ws_step'])} |")
        L.append("")

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "link_sim3.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    cols = ["steps", "mean_s", "slowdown", "p99_s", "max_wait_s", "waited", "adam_slip", "adam_late_mean", "adam_late_max",
            "tail_slip", "tail_late_mean", "tail_late_max", "b25_slip", "b25_late_max", "unmeasured_state", "msg_slip",
            "msg_late_mean", "msg_slip_mean", "msg_late_max", "wait_while_slipped", "fallback_time", "loss_1ws", "loss_2ws",
            "loss_1ws_step", "loss_2ws_step"]
    with open(os.path.join(out, "link_sim3.csv"), "w") as fh:
        fh.write("kind,scenario,rho,adam_bits,policy," + ",".join(cols) + "\n")

        def row(kind, sc, rho, bits, pol, s):
            v = [("" if s[c] != s[c] else f"{s[c]:.5f}") if isinstance(s[c], float) else str(s[c]) for c in cols]
            fh.write(",".join([kind, f'"{sc}"', rho, f"{bits:g}", pol] + v) + "\n")

        for (nm, bits, pol), s in res.items():
            row("trace", nm, "", bits, pol, s)
        for (bits, rho, pol), s in sweep.items():
            row("steady", f"steady at rho {rho:g}", f"{rho:g}", bits, pol, s)
    print("\n".join(L[:L.index("## Full tables")]))
    print(f"[{time.time() - t_begin:6.1f} s] wrote link_sim3.md and link_sim3.csv to {os.path.abspath(out)}; "
          f"sanity: infinite link {'PASS' if ok1 else 'FAIL'}, SYNC = F {'PASS' if ok2 else 'FAIL'}, ordering {'PASS' if ok3 else 'FAIL'}")


if __name__ == "__main__":
    main()
