# Which exchange policy for which link: step-time simulator, third round (2026-12-26)

Script `scripts/link_sim3.py`. Tables `data/link_sim3.md`, `data/link_sim3.csv`. Desk model: the 35B step timing
and the link traces of `link_sim2.py`, with the loss costs measured on the 0.8B model as inputs. No training was
run. Every slowdown below is a number from `data/link_sim3.md`; every loss cost is an input or a time-weighted
mean of inputs.

## Conclusions

1. **One ratio decides the step time**: ρ = link capacity × no-link step time (13.05 s) / traffic per step and
   direction. The traffic is 50.9 Gbit with the 1-bit Adam part, 54.4 Gbit at 4 bits, 68.6 Gbit at 16 bits. With
   the 1-bit Adam part, 40 Gbit/s is ρ = 10.25, 10 Gbit/s is ρ = 2.56, 2.5 Gbit/s is ρ = 0.64.
2. **Above ρ = 1, time is lost only to what must cross before the step.** SYNC loses about 100%/ρ (+10.3% at
   ρ = 10, +50.2% at ρ = 2). HEAD-FIRST loses the head's share of that (+0.8% at ρ = 10, +2.3% at 3, +3.4% at 2,
   +5.7% at 1.1; the head is 6.2% of the traffic). LOCAL-HEAD loses nothing (0.0% for ρ ≥ 1).
3. **Below ρ = 1 no schedule helps.** Lateness moves traffic to a later time; it does not remove it. HEAD-FIRST,
   LOCAL-HEAD and both slip variants all run at one message per link-limited step: +11.1% at ρ = 0.9, +33.3% at
   0.75, +99.9% at 0.5. OWN-ALL is 0.3 to 0.8 points lower, and only through a one-off credit of seven messages.
   At equal step time HEAD-FIRST has the lowest loss cost (+0.004). The lever below ρ = 1 is fewer bits per step.
4. **Slipping the Adam part and the tail buys little, and nowhere is it the best choice.** On the backbone-like
   traces it changes nothing (within 0.1 point of LOCAL-HEAD). On the assumed shared path with brownouts it takes
   LOCAL-HEAD from +8.7% to +6.4% (+6.0% if the 25–50% band may slip too) and raises the loss cost from +0.012 to
   +0.017 (+0.021). On the trace with a 60 s outage every 30 min: +2.9% to +2.8% (+2.5%), loss cost +0.0129
   (+0.0135). OWN-ALL is faster on both traces (+2.4% and 0.0%) at +0.02 ± 0.01. The reason is size: the parts
   that may not slip (head 3.15, 5–25% 17.54, 25–50% 16.12 Gbit) are most of the 50.9 Gbit.
5. **Only OWN-ALL rides through an outage.** With a 60 s outage every 30 min at 10 Gbit/s OWN-ALL never waits
   (0.0%; the exchange is two or more steps late on 4.9% of the steps, at most 5). LOCAL-HEAD stalls for 52 s
   (+2.9%), HEAD-FIRST for 58 s (+6.1%), SYNC for 65 s (+43.7%).
6. **The fallback rule is needed.** On the 2.5 Gbit/s link, slipping without it costs +0.038 instead of +0.012
   for 0.1 point of step time (+55.9% against +56.0%). With it, SLIP equals LOCAL-HEAD there.

## Decision table

1-bit Adam part; at the ρ values quoted in the table the 4-bit numbers are within 0.3 points. Loss cost is the gap in training loss
against the plain codec (0.8B measurements). LOCAL-HEAD is given with two real weight sets (+0.012 at 400 steps;
+0.004 in the one-weight-set emulation).

| link: ρ = capacity × 13.05 s / traffic per step | policy | slowdown | loss cost |
|---|---|---|---|
| ρ ≥ 5 (the 40G traces: ρ 8.7 to 10.3) | HEAD-FIRST | +1.5% (ρ = 5), +0.8% (ρ = 10); 40G traces +0.8% to +1.0% | +0.004 |
| 1 ≤ ρ < 5 (the 10G backbone traces: ρ 2.2 to 2.6) | HEAD-FIRST; LOCAL-HEAD if 2–6% of step time is worth more than 0.008 of loss | HEAD-FIRST +2.3% (ρ = 3), +3.4% (2), +5.7% (1.1); 10G traces +2.7% to +3.3%. LOCAL-HEAD 0.0%; 10G traces 0.0% to +0.2% | +0.004; +0.012 |
| ρ ≤ 0.9 (2.5G: ρ = 0.64) | HEAD-FIRST, and cut the traffic | +11.1% (ρ = 0.9), +33.3% (0.75), +99.9% (0.5); 2.5G +56.0%. LOCAL-HEAD and SLIP: the same | +0.004 |
| ρ > 1 on average, dips below 1 for minutes (assumed shared path, ρ = 2.3) | no clear winner | HEAD-FIRST +11.7%; LOCAL-HEAD +8.7%; SLIP +6.4%; OWN-ALL +2.4% | +0.004; +0.012; +0.017; +0.02 ± 0.01 |
| outages of about a minute (10G, 60 s every 30 min) | OWN-ALL if the stall matters, else HEAD-FIRST or LOCAL-HEAD | OWN-ALL 0.0%, no stall; LOCAL-HEAD +2.9%, 52 s stall; HEAD-FIRST +6.1%, 58 s stall | +0.02 ± 0.01; +0.012; +0.004 |
| any ρ, if no loss cost is accepted | SYNC | +10.3% (ρ = 10), +20.3% (5), +50.2% (2), +100.3% (1) | 0 |

Between ρ = 0.9 and 1 LOCAL-HEAD is still ahead of HEAD-FIRST (ρ = 0.95: +5.3% against +6.9%).

## Key numbers per trace

Slowdown / loss cost. SLIP25 = SLIP with the 25–50% band allowed two steps late.

1-bit Adam part (50.9 Gbit per step):

| trace | SYNC | HEAD-FIRST | LOCAL-HEAD | SLIP | SLIP25 | OWN-ALL |
|---|---:|---:|---:|---:|---:|---:|
| 40G steady | +10.0% / 0 | +0.8% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G steady | +39.1% / 0 | +2.7% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 40G, halved 3 h in 6 h | +12.8% / 0 | +1.0% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G, dropouts and blackouts | +39.5% / 0 | +2.9% / +0.004 | +0.2% / +0.0120 | +0.2% / +0.0121 | +0.1% / +0.0121 | 0.0% / +0.02 |
| 10G, halved 3 h in 6 h | +47.7% / 0 | +3.3% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 40G ±30% (assumed) | +10.8% / 0 | +0.9% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G ±60% with brownouts (assumed) | +60.5% / 0 | +11.7% / +0.004 | +8.7% / +0.0120 | +6.4% / +0.0173 | +6.0% / +0.0208 | +2.4% / +0.02 |
| 10G, 60 s outage every 30 min (added) | +43.7% / 0 | +6.1% / +0.004 | +2.9% / +0.0120 | +2.8% / +0.0129 | +2.5% / +0.0135 | 0.0% / +0.02 |
| 2.5G steady (added) | +156.3% / 0 | +56.0% / +0.004 | +56.0% / +0.012 | +56.0% / +0.012 | +56.0% / +0.012 | +55.5% / +0.02 |

4-bit Adam part (54.4 Gbit per step):

| trace | SYNC | HEAD-FIRST | LOCAL-HEAD | SLIP | SLIP25 | OWN-ALL |
|---|---:|---:|---:|---:|---:|---:|
| 40G steady | +10.7% / 0 | +0.8% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G steady | +41.8% / 0 | +2.7% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 40G, halved 3 h in 6 h | +13.6% / 0 | +1.0% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G, dropouts and blackouts | +42.3% / 0 | +2.9% / +0.004 | +0.2% / +0.0120 | +0.2% / +0.0121 | +0.1% / +0.0121 | 0.0% / +0.02 |
| 10G, halved 3 h in 6 h | +50.9% / 0 | +3.3% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 40G ±30% (assumed) | +11.6% / 0 | +0.9% / +0.004 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G ±60% with brownouts (assumed) | +64.1% / 0 | +12.6% / +0.004 | +9.7% / +0.0120 | +7.2% / +0.0173 | +6.8% / +0.0209 | +2.8% / +0.02 |
| 10G, 60 s outage every 30 min (added) | +46.5% / 0 | +6.1% / +0.004 | +2.9% / +0.0120 | +2.8% / +0.0129 | +2.5% / +0.0135 | 0.0% / +0.02 |
| 2.5G steady (added) | +167.0% / 0 | +66.8% / +0.004 | +66.8% / +0.012 | +66.8% / +0.012 | +66.8% / +0.012 | +66.2% / +0.02 |

What slipped, on the two traces where anything did (1-bit Adam part, share of steps): brownout trace, SLIP: Adam
part two or more steps late on 17.5% of the steps (mean 3.5), tail on 16.8% (mean 4.4), and 7.6% of the steps
waited although parts were already slipped; slipping was off for 5% of the time. Outage trace, SLIP: Adam part
and tail late on 0.9% of the steps. OWN-ALL on the brownout trace: the exchange two or more steps late on 25.0%
of the steps (mean 4.1, at most 8), and 1.9% of the steps waited.

## Sanity checks (all pass)

1. Infinite link (1e6 Gbit/s), all Adam codings: LOCAL-HEAD, both SLIP variants and OWN-ALL have exactly 0%.
   SYNC and HEAD-FIRST have exactly one tick per step (0.05 s, +0.4%): they wait for a non-empty message, and a
   non-empty wait is rounded up to a tick. `link_sim2.py`'s F has the same on that trace (13.10 s = 13.05 s + one
   tick).
2. SYNC against policy F of `link_sim2.py`: 21 cells (7 traces × 16 / 4 / 1.5 bits). The mean step time is
   identical to a rerun of `link_sim2.run` and to `data/link_sim2.csv` (largest difference 0.0 s, step counts
   equal). One difference in presentation: `link_sim2.py` divides by 13.07 s, but its own timeline has a no-link
   step of 13.05 s (the optimizer's 2.97 s becomes 59 ticks). This report divides by 13.05 s, so that no wait is
   0%. Example, 10G steady at 16 bits: mean step 19.95 s in both; +52.6% in `link_sim2.md`, +52.9% here.
3. Ordering SYNC ≥ HEAD-FIRST ≥ LOCAL-HEAD ≥ LOCAL-HEAD+SLIP: 108 comparisons (9 traces × 4 codings × 3 pairs),
   0 violations, both on the reported mean step time and on the time for an equal number of steps. Also observed,
   not guaranteed: SLIP25 was never slower than SLIP, OWN-ALL never slower than LOCAL-HEAD.

## What the simulator assumes

- Step timing of 35B (forward-backward 10.1 s, optimizer 2.97 s), traffic and traces imported from
  `link_sim.py` / `link_sim2.py`. Loss costs from the 0.8B runs of 100 to 444 steps.
- Head traffic: the measured 3.15 Gbit of `link_sim.py` (of 49.70 Gbit of Muon traffic). The bands inside the
  bulk are split by the number of coefficients; there is no measurement of bits per band.
- 1-bit Adam part at 1.02 bits per value (the bench rate of scheme `S`). The 1.5-bit column of `link_sim2.py` is
  kept in the tables.
- One direction, both alike. Goodput equals capacity. No round-trip time, no packet loss, no congestion control.
  The sender reorders its queue freely and at no cost.
- Loss cost per step = cost of the Muon state + cost of the Adam part, as increments over the +0.004 state.
  **Adding them is an assumption.** The measurements show roughly additive costs across bands for two-step
  lateness. They show that head and bulk are not additive when the head itself is late; no policy here lets the
  head be late.
- States that were not measured are charged like the nearest worse one: Adam part two or three late like four
  late; tail two or three late like four or eight late. The 25–50% band two late together with the tail three or
  more late is not measured at all and is charged +0.052 (one weight set); in SLIP25 on the brownout trace that is
  9.2% of the steps.
- The Adam part one step late costs 0.000 for every coding. It was measured with the 1-bit scheme only.
- OWN-ALL costs +0.02 whatever its lateness up to 8.
- The cost is weighted by step time and has no memory: a state costs its measured gap from the first step and
  nothing after it ends. Per step instead of per second the SLIP cost on the brownout trace is +0.0164 instead of
  +0.0173.
- Fallback of SLIP: trailing mean of the true link capacity over 600 s, known even while the sender is idle; below
  traffic / 0.9 per step, slipping is off and the backlog is waited for at once. That wait made the longest stall
  longer than LOCAL-HEAD's on the brownout trace (68 s against 57 s at 1 bit, 124 s against 68 s at 16 bits). A
  60 s window switches off too often (slowdown +8.5%, close to LOCAL-HEAD's +8.7%); 3600 s gives +6.0%.
- Time resolution 0.05 s: SYNC and HEAD-FIRST read up to 0.4 points too high.

## What it cannot say

- Whether a loss cost is worth a slowdown. There is no conversion between a loss gap and step time in the
  inputs. The choice between HEAD-FIRST and LOCAL-HEAD for ρ between 1 and 5 depends on it.
- What LOCAL-HEAD costs in the long run. The +0.012 with two weight sets was still rising slowly at 400 steps.
- The loss cost of a lateness that changes from step to step, or of switching policy during a run (for example
  HEAD-FIRST normally and OWN-ALL during an outage). Only steady states were measured. That hybrid is not
  simulated.
- Whether the 0.8B loss costs hold at 35B.
- The cost of the Adam coding itself (4 bits, 1 bit). It is not in the table of inputs.
- Whether the Adam row adds to the own-head row for a lossless Adam part. Not an input here, from
  `THEORY_link.md` §15: the whole system with nothing before the step and a lossless Adam part one step late (Z5)
  was +0.007 with one weight set, against +0.004 by this report's rule.
- Anything about a real transport: loss recovery, congestion control, sharing the link with the other direction.
- The schemes of `THEORY_link.md` §16–17 (head exactly two steps late; extrapolated late bulk). They were written
  while this ran, their costs are not in the input table, and they are not simulated. Conclusion 3 applies to
  them as well: a longer deadline for a part does not lower the traffic per step.
