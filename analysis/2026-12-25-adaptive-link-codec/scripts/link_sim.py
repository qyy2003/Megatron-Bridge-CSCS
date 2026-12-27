#!/usr/bin/env python
"""A time-varying WAN link against the step timeline of cross-datacenter training (desk model, no GPU).

    /iopsstor/scratch/cscs/yqin/mbcscs/venv-plots/bin/python -B scripts/link_sim.py [out_dir]

Deployment modelled: 35B-A3B, two datacenters (numbers of analysis/2026-12-22-wan-link-model):
35.0e9 Muon values, forward-backward 10.1 s (link idle), 2.97 s of optimizer work after the exchange,
the exact (Adam) part 2.36 GB per direction. Bits per value from the 0.8B in-loop runs: one message 1.42,
head (top 5% of the directions) 0.09, bulk 1.33.

Link: capacity C(t) = nominal x slow fluctuation (lognormal AR(1)) x state (good / brownout / outage, a Markov
chain), one direction, both directions alike. Goodput = C (1 - loss) for a transport that resends what was lost.

Policies (what the sender does with one step's data):
  F      fixed: one message (head + bulk + exact part) after the backward pass; the step waits for all of it.
  D:tau  deadline, no overlap: head + exact part always; then bulk for at most tau seconds; what is not out
         by then stays with the sender (error feedback) and the step goes on.
  L:f    layered with overlap: head + exact part after the backward pass (the step waits for them); the bulk
         goes out while the optimizer and the next forward-backward run, until a share f of the next
         forward-backward has passed; what is not out by then stays with the sender.
  W:f    as L, but the next step waits for the bulk at f instead of leaving it behind (nothing is ever late
         beyond f; the wait is added to the step).
Leftover bulk costs no extra bits later: an accumulated bulk codes to about the same size as a fresh one
(two clocks, measured: 1.458 bits on send steps against 1.42).

Output: per scenario and policy the mean / p50 / p99 step time, the share of steps whose bulk arrived whole, the
mean delivered share, the longest run of steps with less than half of the bulk, and the mean f actually used.
"""
import math
import os
import sys

import numpy as np

DT = 0.05  # s per tick
T_C, T_OPT = 10.1, 2.97  # forward-backward, optimizer work (s)
VALUES = 35.0e9
EXACT = 2.36e9 * 8  # bits per direction per step (Adam part)
HEAD, BULK = 0.09 * VALUES, 1.33 * VALUES  # bits
HOURS = 12.0


def trace(seed, nominal, sigma=0.0, corr_s=60.0, brown=None, outage=None, loss=0.0):
    """Goodput per tick (bit). brown / outage = (mean seconds between events, mean duration s[, factor])."""
    rng = np.random.default_rng(seed)
    n = int(HOURS * 3600 / DT)
    c = np.full(n, nominal * 1e9)
    if sigma > 0:  # lognormal AR(1) with unit mean, updated once per second
        m = int(HOURS * 3600) + 1
        a = math.exp(-1.0 / corr_s)
        z = np.empty(m)
        z[0] = rng.standard_normal()
        e = rng.standard_normal(m) * math.sqrt(1 - a * a)
        for i in range(1, m):
            z[i] = a * z[i - 1] + e[i]
        f = np.exp(sigma * z - 0.5 * sigma * sigma)
        c *= np.repeat(f, int(round(1 / DT)))[:n]
    for ev, default in ((brown, None), (outage, 0.0)):
        if ev is None:
            continue
        gap, dur = ev[0], ev[1]
        fac = ev[2] if len(ev) > 2 else default
        t = rng.exponential(gap)
        while t < HOURS * 3600:
            d = rng.exponential(dur)
            c[int(t / DT):int((t + d) / DT)] *= fac
            t += d + rng.exponential(gap)
    return c * (1.0 - loss) * DT


def run(policy, good):
    """Replay the step loop on a goodput-per-tick array. Returns per-step arrays (time s, delivered share, f)."""
    cum = np.concatenate(([0.0], np.cumsum(good)))
    n = len(good)
    tc, topt = int(round(T_C / DT)), int(round(T_OPT / DT))
    kind, par = (policy.split(":") + ["0"])[:2]
    par = float(par)

    def finish(k0, bits):  # first tick index k with cum[k] - cum[k0] >= bits
        return int(np.searchsorted(cum, cum[k0] + bits, side="left"))

    times, share, fs = [], [], []
    k = 0  # tick at which a forward-backward starts
    pend = None  # (start tick of the previous step's bulk on the link) for L / W
    while True:
        start = k
        end_c = k + tc
        if kind in "LW" and pend is not None:  # the previous step's bulk is still going out
            dl = k + int(round(par * tc))
            if dl >= n:
                break
            done = finish(pend, BULK)
            if done <= dl:
                share.append(1.0)
                fs.append(max(0.0, (done - k) / tc))
            elif kind == "W":
                if done >= n:
                    break
                share.append(1.0)
                fs.append(par)
                end_c += done - dl  # the forward-backward pauses at f until the bulk is in
            else:
                share.append((cum[dl] - cum[pend]) / BULK)
                fs.append(par)
        if end_c >= n:
            break
        if kind == "F":
            k1 = finish(end_c, HEAD + BULK + EXACT)
            if k1 >= n:
                break
            share.append(1.0)
            fs.append(0.0)
        else:
            k1 = finish(end_c, HEAD + EXACT)  # the step waits for the head and the exact part
            if k1 >= n:
                break
            if kind == "D":
                dl = k1 + int(round(par / DT))
                if dl >= n:
                    break
                done = finish(k1, BULK)
                share.append(1.0 if done <= dl else (cum[dl] - cum[k1]) / BULK)
                fs.append(0.0)
                k1 = min(done, dl)
            else:
                pend = k1
        k = k1 + topt
        if k >= n:
            break
        times.append((k - start) * DT)
    m = min(len(times), len(share))
    return np.array(times[:m]), np.array(share[:m]), np.array(fs[:m])


def longest_low(share, thr=0.5):
    best = cur = 0
    for s in share:
        cur = cur + 1 if s < thr else 0
        best = max(best, cur)
    return best


# name -> trace arguments. "measured" rows follow the survey in README (managed backbones: capacity steady to a
# few percent over hours, a diurnal factor of 2, loss in sub-second bursts, rare blackouts of 5-60 s, fibre cuts
# that halve capacity for hours). "assumed" rows are a shared or public path, harsher than any source found.
SCENARIOS = {
    "100G steady": dict(nominal=100),
    "40G steady": dict(nominal=40),
    "10G steady": dict(nominal=10),
    "40G, +-2% (measured backbone)": dict(nominal=40, sigma=0.02, corr_s=1800),
    "40G, half-second dropouts every 10 min + 20 s blackout every 2 h (measured kind)":
        dict(nominal=40, sigma=0.02, corr_s=1800, brown=(600, 0.5, 0.0), outage=(7200, 20)),
    "40G, capacity halved 3 h in 6 h (fibre cut / diurnal)": dict(nominal=40, sigma=0.02, corr_s=1800, brown=(21600, 10800, 0.5)),
    "10G, the same dropouts and blackouts": dict(nominal=10, sigma=0.02, corr_s=1800, brown=(600, 0.5, 0.0), outage=(7200, 20)),
    "10G, capacity halved 3 h in 6 h": dict(nominal=10, sigma=0.02, corr_s=1800, brown=(21600, 10800, 0.5)),
    "40G +-30% over 1 min (assumed, shared path)": dict(nominal=40, sigma=0.3, corr_s=60),
    "10G +-60%, brownouts to 25% for 5 min every 30 min (assumed, shared path)": dict(nominal=10, sigma=0.6, brown=(1800, 300, 0.25)),
}
POLICIES = ["F", "D:1", "D:3", "L:0.25", "L:0.5", "L:1", "W:1"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out, exist_ok=True)
    lines = ["# Link simulator: step time and bulk delivery per scenario and policy", "",
             f"{HOURS:.0f} h of link time per cell; no-link step {T_C + T_OPT:.2f} s; one message "
             f"{(HEAD + BULK + EXACT) / 1e9:.1f} Gbit, of which head {HEAD / 1e9:.2f}, exact part {EXACT / 1e9:.1f}, "
             f"bulk {BULK / 1e9:.1f}.", ""]
    rows = []
    for si, (name, kw) in enumerate(SCENARIOS.items()):
        good = trace(1000 + si, **kw)
        lines += [f"## {name}", "",
                  "| policy | steps | mean step s | slowdown | p50 | p99 | max | bulk whole | mean share | longest run < 50% | mean f |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for pol in POLICIES:
            t, s, f = run(pol, good)
            if len(t) == 0:
                continue
            r = (name, pol, len(t), t.mean(), t.mean() / (T_C + T_OPT) - 1, np.median(t), np.percentile(t, 99), t.max(),
                 (s >= 1).mean(), s.mean(), longest_low(s), f.mean())
            rows.append(r)
            lines.append(f"| {pol} | {r[2]} | {r[3]:.2f} | {100 * r[4]:+.1f}% | {r[5]:.2f} | {r[6]:.2f} | {r[7]:.1f} | "
                         f"{100 * r[8]:.1f}% | {r[9]:.3f} | {r[10]} | {r[11]:.2f} |")
        lines.append("")
    lines += ["## One loss-based TCP flow (Mathis bound, 8,948-byte segments): Mbit/s, and flows needed for 40 Gbit/s", "",
              "| loss | RTT 10 ms | 30 ms | 100 ms |", "|---|---|---|---|"]
    for p in (1e-5, 5e-5, 1e-4, 1e-3):
        cells = []
        for rtt in (0.01, 0.03, 0.1):
            r = 8948 * 8 / rtt * 1.22 / math.sqrt(p) / 1e6
            cells.append(f"{r:,.0f} ({math.ceil(40000 / r)})")
        lines.append(f"| {p:g} | " + " | ".join(cells) + " |")
    lines.append("")
    with open(os.path.join(out, "link_sim.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "link_sim.csv"), "w") as fh:
        fh.write("scenario,policy,steps,mean_s,slowdown,p50_s,p99_s,max_s,bulk_whole,mean_share,longest_low,mean_f\n")
        for r in rows:
            fh.write(",".join([f'"{r[0]}"', r[1]] + [f"{x:.4f}" if isinstance(x, float) else str(x) for x in r[2:]]) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
