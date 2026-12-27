# Does the cross-datacenter codec have to adapt to the link? (started 2026-12-25)

User's question (2026-12-25): on a real WAN the bandwidth and latency change over time and packets are lost. Do we
need an adaptive codec, how should it monitor the network and adapt, and can the link's idle time during each
datacenter's own compute be used? Grant: 100 node-h for the first round. Long-running; one step at a time.

Files: this README (the lead's record, step by step); `L1_link_emulator.md` (the worker's record of brief L1:
what `XDC_CODEC_LINK` does, job table, smokes); `BRIEF_L1_link_emulator.md`; `data/screens.md` (one line per
finished 100-step screen); `scripts/link_sim.py` → `data/link_sim.md`.

## Step 1 (2026-12-25): what a real link looks like, and what it does to the step

No GPU. A survey of measured WAN behaviour and prior work, and a simulator of the link against the step timeline.

### 1.1 Survey (web, by a sub-agent; every row read on the source page unless marked)

| What | Number | Source |
|---|---|---|
| Capacity on a managed backbone over hours | coefficient of variation 0.8–2.3% over 24 h; rates reallocated every 5 min; diurnal peak-to-mean 2.17 | Atlas (arXiv 2411.14458), SWAN (SIGCOMM'13) |
| Loss on inter-continental cloud paths | 0.01–0.1% average (public internet 0.1–1%); ~70% of degraded periods < 1 s, some minutes | Tufts TR 2016-01 |
| Backbone outages | bimodal: a flow works or loses everything; reroute in seconds, routing in tens of seconds, traffic engineering in minutes; half of the fibre cuts last > 9 h (at reduced capacity) | PRR (SIGCOMM'23), ARROW |
| Loss against TCP | 0.0046% loss at 90 ms: 490 Mbit/s instead of 8.2 Gbit/s on a 10G path | ESnet fasterdata |
| RTT | ~1 ms metro, ~10 ms continental, ~100 ms global; level shifts lasting hours to days; path changes every seconds to tens of seconds on some clouds | PRR; arXiv 2201.06989; APNIC 2019 |
| Loss tolerance of training, uncompressed gradients | 0.7–3.3% random loss tolerable (MLT, NSDI'24); 10% with unbiased aggregation costs +0.8–1.2% perplexity on a 7B model (arXiv 2507.07114) | |
| Adaptive compression, prior art | DC2 (INFOCOM'21): top-k ratio from the measured per-iteration delay; Kimad (2023): top-k budget from a bandwidth estimate; NetSenseML (2025). All react to delay or bandwidth, none to loss, none on a 1–2 bit error-feedback stream | abstracts / sections only |
| Stale updates | an update applied one step late, naively: eval loss 2.67 → 3.01 (DiLoCo, 500M); with the local part applied at once ("eager"): 2.69 | arXiv 2502.12996 |

Not found: sub-second available-bandwidth traces; numbers for dedicated AI WANs.

**What it means.** On a managed backbone the rate hardly moves from step to step. What moves is (a) the slow
level: a factor of 2 over the day, or half the capacity for hours after a fibre cut; (b) loss, in sub-second
bursts; (c) rare blackouts of seconds to a minute. So "adaptive" is three problems: a slow one (the operating
point for the capacity of the hour), a fast one (survive loss without waiting for retransmissions), and a rare
one (20 s with no link at all).

### 1.2 Simulator (`scripts/link_sim.py` → `data/link_sim.md`, `link_sim.csv`)

Deployment as in `analysis/2026-12-22-wan-link-model`: 35B-A3B, forward-backward 10.1 s, optimizer 2.97 s,
35.0e9 Muon values at 1.42 bits (head 0.09, bulk 1.33) plus the exact (Adam) part 18.9 Gbit: one message is
68.6 Gbit per direction. 12 h of link per cell. Policies: **F** one message, the step waits for all of it;
**D:1** head + exact part, then bulk for at most 1 s, the rest stays with the sender; **L:0.5** head + exact part,
the bulk goes out during the optimizer and the first half of the next forward-backward, the rest stays with the
sender; **W:1** as L but the next step waits for the bulk.

| link | F: slowdown | L:0.5: slowdown | L:0.5: steps whose bulk arrived whole | longest run of steps with < 50% of the bulk |
|---|---:|---:|---:|---:|
| 100 Gbit/s steady | +5.2% | +1.8% | 100% | 0 |
| 40 Gbit/s steady or ±2% | +13.2% | +4.3% | 100% | 0 |
| 40 Gbit/s, dropouts of 0.5 s every 10 min and a 20 s blackout every 2 h | +13.4% (worst step 64 s) | +4.5% (66 s) | 100% | 0 |
| 40 Gbit/s, halved for 3 h in 6 | +16.9% | +5.5% | 100% | 0 |
| 10 Gbit/s steady | +52.6% | +17.1% | 100% | 0 |
| 10 Gbit/s, halved for 3 h in 6 | +63.6% | +20.9% | 77% | 0 |
| 10 Gbit/s ±60%, brownouts to 25% (assumed shared path) | +77.9% (p99 62 s) | +28.8% (p99 32 s) | 72% | 16 |

1. **Moving the bulk out of the critical window is worth more than any rate adaptation at these capacities**: it
   cuts the link's cost to a third on every link, without knowing the capacity.
2. **From 40 Gbit/s up nothing needs to adapt.** The bulk (46.5 Gbit) fits into the idle window (13 s) even at
   half capacity; no step loses any of it. The measured ±2% variation is invisible.
3. **What is left in the critical window is the exact (Adam) part**: 18.9 of 22.0 Gbit. It is the whole slowdown
   of policy L (+4.3% at 40 Gbit/s, +17% at 10). Coding it, or sending it late too, is the next lever.
4. **Adaptation starts to matter near 10 Gbit/s**, where the bulk takes 4.7 s of a 13 s window: a halved link
   leaves 23% of the steps with a partial bulk, and a shared path gives runs of up to 16 steps with less than
   half of it. Whether that is harmless is what brief L1 measures.
5. **A blackout stalls every policy** (worst step 64–77 s): the head and the exact part cannot pass. At one 20 s
   blackout per 2 h this is 0.3% of the time: a robustness item, not a speed item.
6. **Loss decides the transport, not the codec's rate.** A loss-based TCP flow at 0.01% loss and 30 ms gives
   0.29 Gbit/s (Mathis bound; table at the end of `data/link_sim.md`): 138 flows for 40 Gbit/s. A stream that
   tolerates missing packets (send once, learn what arrived, resend with the next step's data through error
   feedback) needs no retransmission inside the step. Brief L1's `pkt` runs test this.

Limits: step times are 35B's and bits per value are 0.8B's; one direction modelled; no congestion-control
dynamics (goodput = capacity × (1 − loss)); RTT is not in it (one message per step: ≤ 0.03 s at 50 ms).

### 1.3 Design that step 1 points to (to be tested, not yet a result)

A layered stream with deadlines instead of a rate controller:

| layer | size (35B) | deadline | if it misses |
|---|---:|---|---|
| head (top 5% of directions) + exact part | 22 Gbit | before the optimizer step; reliable | the step waits |
| bulk | 46.5 Gbit | a share f of the next forward-backward | stays with the sender, goes with the next bulk (error feedback) |
| lost packets of the bulk | – | none | the same |

The deadline does the adapting, so the fast time scale needs no bandwidth prediction. Monitoring is needed for
three things: the loss mask of each message (which packets arrived, so both sides apply the same update), the
slow capacity level (head size; whether the bulk goes every step), and blackout detection.

Open, in order: (1) brief L1: tolerance to late / lost bulk and lost head; (2) the bulk arriving during the next
step means part of that step runs on weights without the remote bulk ("way 2" of the WAN link model; open loop
0.5–2% of the noise, never run in the loop); (3) the exact part; (4) blackouts.

## Step 2 (2026-12-25): the link emulator in the codec, first numbers

Brief L1, worker record in `L1_link_emulator.md`. `XDC_CODEC_LINK` is built; unit test 5711441 ALL PASSED (2,206
checks). Ten full runs (501 → 1,000) wait in `normal`; ten 100-step screens run one after another on `debug`.
Worst case of everything submitted: 59.90 node-h.

Two 15-step smokes (501–515), paired train-loss gap against the reference B:1.4 + EF (5598743):

| smoke | what the link does | gap | reading |
|---|---|---:|---|
| `5:acc:pkt:0.1+h` | 10% of all packets lost, head included, resent later | −0.005 ± 0.001 | no harm visible in 14 steps |
| `5:acc:out:6:3+h` | nothing arrives in 3 of every 6 steps; Muon steps on momentum alone, then the 3 accumulated gradients arrive at once | +0.137 ± 0.056, rising | harmful: +0.25 after the first blackout, +0.51 after the second |

First reading of the blackout smoke (an extreme pattern, 50% of the time dark): stepping on through a blackout is
the wrong reaction. The loss climbs during the dark steps and jumps when the backlog lands. A stalled step costs
time only. Screens O3 (5 dark steps in 50) and O1 (the same with the head arriving) will say how much of this
remains at a realistic duty cycle.

## Step 3 (2026-12-25): the Adam part, with published methods

User, 2026-12-25: "let's also invest on the compressor for the Adam part, I think lots of works exist, so we just
test and use them". Brief `BRIEF_A1_adam_part.md` (+ Amendment 1), worker record `A1_adam_part.md`.

Why it matters: at 0.8B the Adam part is one matrix, the token embedding tied with the output layer (254M of 773M
values); with the Muon matrices at 1.42 bits it is about 85% of the bits on the wire. At 35B it is 18.9 of the
22 Gbit the step waits for.

Literature check (sub-agent, pages opened unless noted). What exists for **per-step gradients under AdamW in LLM
pre-training** is thin; most "loss-neutral" numbers are for DiLoCo-style pseudo-gradients or fine-tuning.

| Method | Setting reported as loss-neutral | Evidence | Note for us |
|---|---|---|---|
| SDP4Bit (NeurIPS'24, arXiv 2410.15526) | 4-bit gradient, group-of-128 max scale, Hadamard; val loss within 0.24% | GPT 125M–1.3B pre-training, AdamW, per step | the one direct precedent; no error feedback |
| MuLoCo / SparseLoCo (2505.23725, 2508.15706) | 4-bit lossless; 2-bit only with statistical (centroid) quantization, row-wise | pseudo-gradients of 15–30 steps | tests whether per-step gradients tolerate 2 bits |
| 1-bit Adam / 0/1 Adam (2102.02888, 2202.06009) | 1 bit, but on the momentum, with v frozen after a full-precision warm-up | BERT, GPT-2 pre-training | changes the optimizer, not only the exchange: later |
| Lion Cub (2411.16462) | 8-bit with mean-abs scale 2.97 vs 2.94; max scale 4.64 | embedding / LM head specifically: heavy tails | max scaling fails on this layer |
| top-k + error feedback under AdamW | fails or drifts (Radius MLSys'25, SCAPE 2026, MicroAdam authors) | GPT-2-size pre-training | negative control only |
| Error feedback and Adam's v | the residual's energy enters v and does not cancel (1-bit Adam, CD-Adam) | – | watch |v − v*| |

Not found: any codec made for the LM embedding / softmax gradient, or one quantizing in Adam-preconditioned units.

Plan: one bench job (all candidates on the same real gradients and Adam state: bits against one-step update
error), then five full runs (`Q:4`, `QS:2`, `S` + EF, `E` + EF and `V` + EF at ≈ 1.5 bits) and six 100-step screens
(+ `K:0.05` + EF as the negative control). `V` (step ∝ sqrt(v̂), which both sides share) is the only candidate that
is not a published method as such. Budget 33 node-h worst case.

### 2.1 First four screens (100 steps, 501–600; `data/screens.md`, per step: `scripts/screen_trace.py`)

Gap = paired train-loss difference to the reference B:1.4 + EF without link faults (5598743), mean over 541–600.

| screen | job | what the link does | gap 541–600 | per-step picture |
|---|---|---|---:|---|
| P1 `5:acc:pkt:0.1` | 5711506 | 10% of the bulk packets lost every step, resent later | −0.0011 ± 0.0002 | flat from step 503 |
| P4 `5:acc:pkt:0.1+h` | 5711653 | the same, head packets lost too | −0.0066 ± 0.0003 | flat from step 503 |
| O1 `5:acc:out:50:5` | 5711507 | no bulk for 5 steps in 50, head arrives | +0.0051 ± 0.0019 | rises to +0.030 in the 5 steps, back to +0.002 about 20 steps later |
| O3 `5:acc:out:50:5+h` | 5711759 | nothing arrives for 5 steps in 50 | +0.0564 ± 0.0209 | +0.06, +0.15, +0.25, +0.38, +0.51 during the 5 steps; +0.15 when the link is back; still +0.015 after 45 steps, when the next outage starts |

All four: loss at 501 equal to the control, mismatch flags 0, no skipped / nan step, 9.3–9.6 s per step.

Reading:

1. **Random packet loss with resend-later is harmless at 10% in 100 steps** (H1 holds so far; the 500-step runs
   5711496 and 5711498 decide). The gaps are negative, but so is the reference against the uncompressed control
   in this window (−0.007), and that reference ends at +0.0023 on validation at step 1,000. A lower train loss
   in the first 100 steps is therefore not evidence of a gain. My reading, not tested: a noisier or thinner
   update acts like a smaller step, which helps early. The screens can show harm; they cannot rank small effects.
2. **A bulk outage with the head still arriving is a bump, not a break**: +0.03 at the fifth step, almost gone
   20 steps after the backlog arrived. A deadline that sometimes delivers no bulk is tolerable.
3. **Stepping through a total outage is harmful even at 5 steps in 50.** The loss rises by about 0.1 per dark
   step. Cause (the emulator's behaviour, as specified): with no gradient Muon keeps taking full-size steps
   along the old momentum, because its update is normalised and does not shrink when the input does. The burst
   after the outage is not the problem here (the gap falls when it lands); the dark steps are.
   Consequence for the design: when not even the head arrives, the optimizer must not step. Waiting costs time
   only (§1.2, finding 5).

Queue decision: the full run of O3 (5711499) is cancelled, the screen answers it and the watchdog's +0.05 rule
would have stopped it. The other nine stay.

Open after this: the same normalisation may be why O1 rises at all (head + momentum, full step size). A step
scaled by the share of the gradient that arrived is the obvious thing to try next; not built.

Added 12:25: P2 `5:acc:pkt:0.3` (5711850), 30% of the bulk packets lost every step and resent later: 1.048 bits,
gap −0.0014 ± 0.0004 against the reference, mismatch flags 0. Same picture as P1 at three times the loss.

### 2.2 Pace (2026-12-25, 12:40)

`debug` runs one job per user and the wait per job grew from seconds (09:24) to 50–70 min (11:00 onwards), with
the Adam-part jobs sharing the slot: one screen per 70–90 min. `normal`: a 2-node 26-min job is estimated to
start in about four days (`sbatch --test-only`). A debug job may have 10 nodes, so the remaining screens go as
packed jobs, five 2-node runs side by side (`scripts/pack_screens.sh`, record `PACK_debug_jobs.md`; in work).

### 3.1 Bench on real gradients (job 5711888, steps 502 / 507 / 512; table `data/bench_adam.md`, record `A1_adam_part.md` §4)

The Adam part at 0.8B is 141 tensors, 254.65M values; one of them, the embedding matrix tied with the output
layer (248,192 × 1,024), is 99.8% of it and is the only coded tensor. The same holds at 9B and 35B (first
pipeline stage, from job logs). Unit test 5711883 ALL PASSED (5711819 failed on a wrong formula in the test).

What the tensor looks like: no row has a zero gradient (the output layer touches every token); 1% of the rows
hold 94–97% of the energy; the two datacenters' gradients differ little (noise share 0.06–0.12, the Muon
matrices are noise-dominated). The update from one datacenter's own gradient is 30% off the exact update.

Measure: error of the Adam update after one step with the decoded gradient, relative to the error from using one
datacenter's own exact gradient (`e_U / d_noise`; below 1 = the codec adds less than the sampling noise that is
there anyway). No error feedback in the bench.

| candidate | bits per value | e_U / d_noise | note |
|---|---:|---:|---|
| today: bf16 | 16 | 0 | |
| `Q:4:g128` (SDP4Bit's scale) | 3.61 (4.125 fixed length) | 0.235 | best 4-bit variant; per-row max 0.278, 6σ clip 0.477; the Hadamard rotation does not help |
| `QS:3` | 1.71 | 0.48 | |
| `V:1.4` (step ∝ sqrt(v̂)) | 1.55 | 0.44 | best near 1.5 bits; rate moves 1.34–1.90 between steps |
| `E:2` (per-row rms step) | 1.43 | 0.76 | |
| `QS:2` (centroids, MuLoCo) | 1.08 | 0.63 | best near 1 bit, with `S` |
| `S` (per-row scaled sign) | 1.02 | 0.64 | |
| `Q:2`, linear, any scale | 1.1–1.3 | 1.12–1.25 | worse than not averaging |
| `K:0.05` (top 5%) | 0.44 | 0.80 | |
| one scale for the whole tensor (`Et`, `St`) | 0.3–1.0 | 3–6 | useless: a few energetic rows set the step |
| rank 10% | 1.62 | 1.04 | low rank does not fit this tensor |

Chosen for the in-loop runs: `Q:4:g128`, `QS:2`, `S` + EF, `E:1.87` + EF and `V:1.5` + EF (the last two at
1.5 bits by interpolation). What the wire would carry per direction and step at 0.8B: today 0.74 Gbit Muon (1.42
bits) + 4.07 Gbit Adam part; with `V:1.5` 0.74 + 0.38 = 1.12 Gbit (4.3 times less), with `Q:4:g128` 1.66 Gbit.
At 35B the part the step waits for would fall from about 22 to about 5 Gbit at 1.5 bits. All of this is one-step
error; the loss effect is what the runs measure.

Added 15:10: P3 `5:drop:pkt:0.3` (5712094), the same 30% loss as P2 but the lost packets are discarded instead of
resent: 1.047 bits, gap +0.0145 ± 0.0018 against the reference (P2: −0.0014 ± 0.0004). H4 holds in the screen:
what the link loses must go back into the sender's accumulator; retransmission inside the step is not needed.

### 3.2 Adam part in the loop: smokes and queued runs (record `A1_adam_part.md` §5–6)

Two 15-step smokes (501–515), Muon exchange exact, only the embedding coded, error feedback on:

| | `S` + EF (5711939) | `V:1.5` + EF (5712103) |
|---|---|---|
| bits per value of the coded tensor | 1.02 | 1.33 at 502, then 1.54–1.90 (mean 1.70) |
| loss gap to the control, 502–515 | −0.0003 … +0.0005 | −0.00003 … +0.0002 |
| \|v − v*\| / \|v*\| at 502 / 507 / 512 / 515 | 0.04 / 0.21 / 0.32 / 0.38 | 0.03 / 0.13 / 0.19 / 0.21 |
| update error against the exact-state shadow, 502 → 515 | 0.18 → 0.34 | 0.14 → 0.155 |
| both datacenters' Adam state identical | yes | yes |

The gaps are at the run-to-run floor (1e-4); 15 steps cannot show a loss effect. The drift of Adam's second
moment that the literature warns about is there and was still rising at step 515. With error feedback `V` runs
above its bench rate, so the full run uses `V:2` (about 1.47 bits by extrapolation, not measured).

Queued in `normal` (2 × 2:30, 501 → 1,000, snapshot `src-7d106578d777`, on the watchdog): `V:2` + EF 5712397,
`E:1.87` + EF 5712398, `QS:2` 5712399, `Q:4:g128` 5712400, `S` + EF 5712401. Six 100-step screens (these five and
`K:0.05` + EF) go as packed debug jobs. Worst case of the Adam track so far 26.68 node-h, 31.9 with the screens.

Not checked: `xdc_adam` with pipeline parallelism or at 9B (memory: 12 bytes per coded value for the shadow state
and the residual).

### 2.3 The remaining link screens (packed job 5712406; all ten screens now in `data/screens.md`)

Packing works (record `PACK_debug_jobs.md`): five 2-node runs side by side in one 10-node debug job, each on its
own node pair, step times as in the single jobs. Ten screens came back from two packs within one queue wait.

| screen | what the link does | bits | gap 541–600 vs reference | per-step picture (`scripts/screen_trace.py`) |
|---|---|---:|---:|---|
| R0 `5:acc:per:2` | bulk every second step | 0.770 | −0.0020 ± 0.0002 | flat |
| A1 `5:acc:rand:0.5` | bulk lost in a random half of the steps, resent | 0.801 | +0.0359 ± 0.0054 | +0.02 … +0.09; the pattern has runs of 5–6 steps without bulk |
| O2 `5:drop:out:50:5` | no bulk for 5 steps in 50, discarded | 1.308 | +0.0084 ± 0.0025 | peak +0.036, +0.004 after 30 steps (O1, resent: +0.030, +0.002) |
| O4 `5:acc:out:100:20` | no bulk for 20 steps (583–602) | 1.173 | +0.0197 ± 0.0135 | 0 until 583, then +0.008 per step: +0.131 at step 600, still rising |

Reading, with §2.1:

1. **What costs is the length of a run of steps without bulk, not the share of bulk that is missing.** R0 and A1
   deliver the same half of the bulk messages; alternating costs nothing, runs of five cost +0.03 to +0.09.
   While the bulk is missing with the head arriving, the gap grows by 0.006–0.008 per step (O1, O2, O4, A1),
   linearly for at least 17 steps.
2. Compare with standing still: the reference's train loss falls by roughly 0.001 per step at this stage (2.94 at
   step 501, validation 2.43 at step 1,000; a rough number, not fitted). So a head-only step looks several times
   worse than no step. My reading (not tested): the same mechanism as the blackout at one tenth of the size.
   Muon's update is normalised, so directions whose momentum only decays keep being applied at full size.
3. Design consequence: one skipped bulk is free, a run of them is not. The deadline rule needs a cap on
   consecutive misses (after one or two, the step waits for the bulk), or a step that does not move in directions
   without fresh information. When capacity is low for long, sending the bulk every second step (R0) is the
   graceful mode, not sending when possible.
4. Discarding instead of resending is a little worse in the outage pattern too (O2 vs O1), clearly worse for
   packet loss (P3 vs P2).

Queue decisions: none cancelled on this evidence; the full runs of O4 (5711504) and A1 (5711503) may trip the
watchdog's +0.05 rule, which is the intended stop.

### 3.3 Adam-part screens (packed jobs 5712406 / 5712407; `data/screens_adam.md`)

100 steps, Muon exchange exact, gap against the uncompressed control over 541–600:

| scheme | bits per value | gap | \|v − v*\| / \|v*\| at step 600 | accumulated update error / d_noise |
|---|---:|---:|---:|---:|
| `Q:4:g128` (SDP4Bit's) | 3.62 | +0.0001 ± 0.0002 | 0.03 | 0.60 |
| `E:1.87` + EF | 1.52 | +0.0051 ± 0.0006 | 0.38 | 1.50 |
| `V:2` + EF | 1.47 | +0.0032 ± 0.0004 | 0.66 | 1.00 |
| `QS:2` | 1.11 | +0.0052 ± 0.0004 | 0.70 | 1.65 |
| `S` + EF | 1.05 | −0.0008 ± 0.0002 | 0.71 | 1.38 |
| `K:0.05` + EF (negative control) | 0.45 | +0.0034 ± 0.0003 | 0.20 | 2.02 |

Both datacenters' Adam states identical in all six. Reading: four bits are free at this length, as the one direct
precedent says (4.4 times fewer bits than bf16). Near one bit nothing breaks in 100 steps, the gaps are within
±0.005, but Adam's second moment is off by 40–70% for every scheme below two bits, with or without error
feedback, and the ranking does not follow the one-step bench (`S` best, `QS:2` worst at the same rate). The
500-step runs (5712397–5712401) decide; top-k is not the disaster the literature reports, in 100 steps.

## Step 4 (2026-12-25): late bulk, hold, both codecs; the schedule that the screens imply

### 4.1 Built (brief `BRIEF_L2_late_bulk.md`, worker record: section "Brief L2" of `L1_link_emulator.md`)

`XDC_CODEC_LINK=<h>:<mode>:lag:<d>[+pkt:<p>]` (head on time, bulk applied d steps late) and
`XDC_CODEC_LINK_DARK=hold` (no optimizer step, Muon and Adam, while nothing arrives). Unit test 5713064 ALL PASSED
(3,112 checks; 5713023 had found a real startup bug for `lag`). `5:acc:per:1` is bitwise plain B:1.4 + EF, so the
reference 5598743 is the exact control. Snapshot `src-c3b548fd999c`. Packed job 5713078 (10 × 0:28, pending):
G1 `lag:1`, G2 `lag:2`, G3 `lag:1+pkt:0.1`, H1 `out:50:5+h` with hold, C1 B:1.4 + EF with `XDC_ADAM=V:2` + EF.

### 4.2 Desk model, second round (`scripts/link_sim2.py` → `data/link_sim2.md`)

Two changes to the simulator of §1.2: the Adam part at 16 / 4 / 1.5 bits per value, and a policy A:f built from
the screens (one step without bulk is free, a run is not, bulk every second step is free): the sender picks the
bulk's period from its capacity estimate, 1 if the message fits the window to share f of the next
forward-backward, else 2; a bulk that is late at its due time is waited for. L:0.5 is the blind deadline of
§1.2. Slowdown of the mean step against no link; in brackets the longest run of steps with less than half of
the bulk.

| scenario | Adam part | F (wait for all) | L:0.5 | A:0.9 |
|---|---|---:|---:|---:|
| 40G steady | 16 bits | +13.2% | +4.3% | +4.3% |
| | 4 bits | +10.6% | +1.4% | +1.4% |
| 10G steady | 16 bits | +52.6% | +17.1% | +17.1% |
| | 4 bits | +41.5% | +6.0% | +6.0% |
| | 1.5 bits | +39.3% | +3.7% | +3.7% |
| 10G, capacity halved 3 h in 6 | 4 bits | +50.7% | +7.5%, bulk incomplete in 24% of steps | +7.5%, every bulk on time |
| 10G ±60%, brownouts (assumed shared path) | 4 bits | +63.8% | +11.3% (24) | +14.1% (1); 8% of steps wait, 8% skip by plan |
| | 1.5 bits | +60.7% | +7.3% (27) | +10.2% (1) |

Reading:

1. **Compressing the Adam part is worth more step time than any schedule.** With the bulk sent during compute,
   the step waits only for the head and the Adam part; at 10 Gbit/s that wait is 17% of the step at 16 bits, 6%
   at 4 bits, 3.7% at 1.5 bits.
2. **On the measured kind of backbone a fixed layered schedule is enough**: A and L give the same times and the
   bulk is never late twice in a row. The estimate-and-choose logic changes nothing there.
3. **Adaptation earns its keep on a link that sags for minutes**: the blind deadline leaves runs of 16–27 steps
   with less than half of the bulk (screens: about +0.007 loss per such step); the adaptive schedule keeps
   every run at one step for 3–4 points of step time.
4. A later deadline (f = 0.9 against 0.5) is better for A: fewer planned skips, same time.

Limits as §1.2; in addition A's capacity estimate is idealised, a period above 2 is not modelled (not measured in
the loop), and all of this assumes the late bulk itself is harmless, which G1 / G2 measure.

### 4.3 Results of the Step 4 screens (packed job 5713078; `data/screens.md`, per step `scripts/screen_trace.py`)

Gap to the reference B:1.4 + EF on a perfect link (5598743), 541–600; all five: loss at 501 = control, mismatch
flags 0, no skipped / nan step.

| screen | setting | bits (Muon) | gap | per-step picture |
|---|---|---:|---:|---|
| G1 | bulk one step late | 1.456 | +0.0041 ± 0.0003 | level from step ~510 on (10-step means +0.003 … +0.0075, not growing) |
| G2 | bulk two steps late | 1.501 | +0.111 ± 0.003 (to step 590) | +0.12 by step 535, then slowly down to +0.10 |
| G3 | one step late and 10% packet loss, resent | 1.323 | +0.0062 ± 0.0003 | level |
| H1 | 5-step total outage, hold | 1.308 | +0.0116 ± 0.0018 | +0.002 per held step, +0.065 for two steps when the backlog lands, then level at +0.007 … +0.013 |
| C1 | Muon B:1.4 + EF and Adam `V:2` + EF, no faults | 1.428 + 1.47 (Adam) | +0.0031 ± 0.0004 | rising: +0.002 at 541–550, +0.0045 at 591–600 |

1. **H5 holds for one step, and fails by a wide margin for two.** A bulk that is one step late costs a constant
   +0.004 (about two steps of progress at 0.002 per step, the rate the held steps of H1 show), level over 90
   steps. Two steps late costs +0.11. So the bulk can use the next step's compute time, and that window is a
   hard deadline. The sign of the effect at two steps is not explained (the gradient study of 12-07 has the
   synced gradient anticorrelated one step back and correlated two back, which would suggest the opposite).
2. **H6 roughly holds**: lag 1 with 10% loss +0.0062 against +0.0041 (lag) and −0.0011 (loss) alone; about
   +0.003 more than the sum, level.
3. **H7 holds.** Holding through the outage leaves the run where a run five steps behind would be (+0.010), with
   a two-step spike of +0.065 when the five accumulated gradients land, against +0.51 and a lasting +0.02 when
   Muon steps on (O3). Held steps were logged and not counted as skipped iterations.
4. **C1**: the Adam codec's gap is the same with and without the Muon codec (+0.0031 here, +0.0032 for `V:2`
   alone against the control): no compounding. But it is rising, see the correction below.

**Correction to §3.3.** The window means hid a trend. 10-step means of the gap against the control, 501 → 600:
`Q:4:g128` stays at 0.000 ± 0.001 and `S` + EF at −0.001 … 0.000; `V:2` + EF rises steadily to +0.0046, `E:1.87`
+ EF to +0.0068, `QS:2` to +0.0062, `K:0.05` + EF to +0.004. So of the low-rate schemes only scaled sign with
error feedback is level over 100 steps; the others are not "within ±0.005", they are still growing.

**Correction to §4.2.** Policy A's slow-link mode ("period 2": the bulk due at the forward-backward after next)
makes the bulk two or more steps old when it is applied. G2 says that is harmful. What the screens support for a
link that cannot carry the whole bulk in one step's window is different: deliver what fits and resend the rest
(P2: 70% delivered every step, no harm), or wait. The simulator's A rows for the sagging links therefore
overstate what is safe; the steady and measured-backbone rows (period 1 throughout) stand.

## Step 5 (2026-12-25, evening): partial delivery under the late bulk; the whole system

Launcher `scripts/launch_l3.sh` (lead), snapshot `src-c3b548fd999c`.

Packed job 5713189 (10 × 0:28, pending): G4 `lag:1+pkt:0.3`, G5 `lag:1+pkt:0.5`, G6 `pkt:0.5` (how small a share
of the bulk per step is enough, late and on time: the rate-adaptation question), C2 Muon B:1.4 + EF with Adam `S`
+ EF, C3 late bulk with Adam `Q:4:g128` (the conservative whole system).

Full runs: cancelled 5711501 (P3, drop), 5711502 (O2, drop), 5711503 (A1, rand:0.5), 5711504 (O4, 20-step
outage): the screens answer them (drop is worse than resend; runs without bulk cost +0.007 per step; the last two
would have hit the watchdog's +0.05). Submitted instead (2 × 2:30, 501 → 1,000, on the watchdog): G1 `lag:1`
**5713190**, C3 `lag:1` + `Q:4:g128` **5713191**. Queue of this campaign: 12 full runs (5 link, 5 Adam, 2 new).
Node-hours: about 18 used; worst case of everything submitted 83 of 100.

## Step 6 (2026-12-25, evening): step only where fresh information arrived

User, on the head / bulk split: "But the muon optimizer treat every direction equally, right". Yes (these runs use
`MUON_SPECTRAL=adapt:0:1`: gain 0, all step factors 1), and that is the reading of why steps without bulk hurt: the
bulk directions are stepped at full size along momentum that only decays. Brief `BRIEF_L3_head_step.md`
(H8–H10), worker record: section "Brief L3" of `L1_link_emulator.md`.

Built: `XDC_CODEC_LINK_GAP=head`. In a step in which no bulk is delivered the Muon update of every coded matrix
is −lr · P_U O P_V: O as Muon computes it today, projected on the top 5% of the directions of the basis the codec
used for that step (the square head block; the codec's own head message is the wider L-shaped set). Momentum,
weight decay, uncoded matrices, the Adam part and every step with bulk are unchanged. Unit test 5713280 ALL
PASSED (3,310 checks; 5713254 failed three precision checks, the projection is now in float64). Snapshot
`src-97f9d64ce1de`. Not verified before the screens: the restriction inside a real training run, and its cost.

Packed job 5713287 (10 × 0:28, pending): J1 `out:100:20` + head step (against O4), J2 `rand:0.5` + head step
(against A1), J3 `per:2` + head step (against R0), J4 `per:4` + head step, J5 `per:4` as today (control of J4).

### 5.1 Results of the Step 5 screens (packed job 5713189)

Gap to the reference B:1.4 + EF on a perfect link, 541–600; loss at 501 = control, flags 0, no skipped / nan step.

| screen | setting | Muon bits | gap | over time |
|---|---|---:|---:|---|
| G6 | 50% of the bulk packets per step, on time, rest resent | 0.818 | +0.0038 ± 0.0005 | rising slowly (+0.006 at 591–600) |
| G4 | one step late, 70% delivered, rest resent | 1.067 | +0.0192 ± 0.0006 | level at +0.02 from step ~520 |
| G5 | one step late, 50% delivered, rest resent | 0.811 | +0.0456 ± 0.0009 | level at +0.045 |
| C2 | Muon B:1.4 + EF with Adam `S` + EF (1.05 bits), no faults | 1.428 | −0.0005 ± 0.0004 | level at 0 |
| C3 | one step late with Adam `Q:4:g128` (3.62 bits) | 1.456 | +0.0043 ± 0.0003 | level (G1 alone: +0.0041) |

1. **The variable is the age of the bulk information when it is applied.** On time, half of the bulk resent a
   step later costs little (G6; P2 at 70%: nothing). With the bulk already one step late, a resent packet is two
   steps old, and the cost grows with the share that is two steps old: 10% +0.002 over the lag alone (G3), 30%
   +0.015 (G4), 50% +0.04 (G5), 100% +0.11 (G2). So H6 fails beyond small loss: late bulk and resend-later do
   compound.
2. Consequence for the schedule: with the bulk sent during the next step's compute, nothing may be carried over
   to the step after. What is lost in transit has to be repaired inside the same window (the window is 10 s
   long; a retransmission or a few percent of forward error correction fits), and a link too slow for the whole
   bulk in one window needs a smaller bulk (coarser quantisation) or a waiting step, not a backlog.
3. **Both codecs together, low rate**: Muon at 1.43 bits and the Adam part at 1.05 bits (`S` + EF) are level at
   the Muon codec's own loss for 100 steps. Wire per step and direction at 0.8B: 0.74 + 0.27 = 1.01 Gbit, against
   4.81 with the Adam part in bf16 (4.8 times less) and 12.4 for everything in bf16. Adam's second moment is 71%
   off at step 600 as in the run without the Muon codec; only a long run can say whether that matters.
4. **The conservative whole system** (late bulk + 4-bit Adam part) costs the late bulk's constant +0.004 and
   nothing else.

Full runs after this: cancelled the Adam-only runs of `E:1.87` + EF (5712398) and `QS:2` (5712399), both rising
in their screens (+0.0068 and +0.0062 at step 600); submitted C2 (Muon + `S` + EF) and C4 (late bulk + `S` + EF,
the low-rate whole system), job ids in WORKLOG §44.

### 6.1 Results of the head-only step (packed job 5713287)

Gap to the reference B:1.4 + EF on a perfect link, 541–600 unless noted; loss at 501 = control, flags 0.

| screen | link | head-only step | Muon bits | gap | the same without it |
|---|---|---|---:|---:|---:|
| J1 | no bulk for 20 steps (583–602) | yes | 1.173 | −0.010 over 591–600 | O4: +0.098 over 591–600, rising |
| J2 | bulk lost in a random half of the steps | yes | 0.790 | −0.0107 ± 0.0025 (to 597) | A1: +0.0359 |
| J3 | bulk every second step | yes | 0.805 | +0.0043 ± 0.0012 (to 590) | R0: −0.0020 |
| J4 | bulk every fourth step | yes | 0.452 | +0.0016 ± 0.0023 | J5: +0.0604 |

1. **H8 holds, by far: the damage of steps without bulk is gone.** With the update restricted to the head
   directions, the 20-step outage and the random half loss sit below the reference instead of +0.13 and +0.04
   above it. This supports the reading of §2.3: what hurt was stepping the bulk directions at full size along
   stale momentum, not the missing information itself.
2. **H10 holds on the mean**: bulk every fourth step runs at 0.45 bits per value with a gap of +0.002, against
   +0.06 without the restriction (the two-clock study had k = 4 as a failure).
3. **Not a free lunch, and not a gain.** The negative gaps are the early-dip effect again (a smaller update lowers
   the train loss at first; the reference itself is 0.007 below the control here). Where steps are restricted
   all the time, the gap drifts up: J4 from −0.008 (501–540) to +0.011 (591–600), J3 from 0 to +0.007; H9 fails
   narrowly (J3 is 0.006 above R0). The bulk directions move only when a bulk arrives, so they learn more
   slowly. Whether the drift saturates needs a long run.
4. Cost in the emulation: +5% step time on the runs with many restricted steps (9.8 s against 9.35 s; two
   float64 projections per matrix). J2 and J3 did not reach step 600 in the 26 minutes for that reason.

Full runs: R0 (`per:2`, 5711505) cancelled, the two-clock run I3 (5690936, +0.0040 at 0.77 bits) already answers
it; J4 (`per:4` + head-only step, 0.45 bits) submitted in its place, job id in WORKLOG §44.

## Step 7 (2026-12-25, night): the slow-link mode under the late bulk

Brief `BRIEF_L4_slow_link_mode.md` (H11, H12), worker record: section "Brief L4" of `L1_link_emulator.md`. Codec B's
rate cannot be lowered by its parameter (the noise cap flattens it at 1.42 bits), so a slow link can only get fewer
bulk bits by getting the bulk on fewer steps, and on a real slow link that bulk arrives late. Built:
`XDC_CODEC_LINK=<h>:acc:per:<k>+lag:<d>` (sender as `per:k`; the bulk sent at step n is applied at n + d; with
`XDC_CODEC_LINK_GAP=head` every step without an applied bulk is head-only). Unit test 5713590 ALL PASSED (3,476
checks, first submission). Snapshot `src-b53c6b021c8d`. (The first dispatch at 19:42 stopped at the Opus account's
usage limit before any work; resent 20:11.)

Packed job 5713598 (10 × 0:28, pending): M1 `per:2+lag:1` + head step (H11), M2 `per:2+lag:2` + head step (H12),
M3 `per:4+lag:1` + head step, M4 `per:2+lag:1` with today's full step, M5 `lag:2` + head step (control: G2 again).

### 7.1 Results (pack 5713598, COMPLETED 27 min; steps 501–600, gap to the reference B:1.4+EF 5598743 over 541–600)

All five: loss at 501 equal to the control, mismatch flags 0, no skipped or nan iterations. Table lines in
`data/screens.md`; traces with `scripts/screen_trace.py M1=5713598:per2lag1-gaphead …`.

| id | bulk | step without a bulk | bits | gap 541–600 | 10-step blocks 541 → 591 |
|---|---|---|---|---|---|
| M1 | every 2nd step, one step late | head-only | 0.786 | −0.0032 ± 0.0010 | −0.007 −0.006 −0.004 −0.002 −0.002 +0.001 |
| M2 | every 2nd step, two steps late | head-only | 0.830 | +0.0695 ± 0.0002 | level at +0.069 |
| M3 | every 4th step, one step late | head-only | 0.462 | +0.0115 ± 0.0028 | 0.000 +0.007 +0.007 +0.015 +0.017 +0.023 |
| M4 | every 2nd step, one step late | full step | 0.811 | +0.0424 ± 0.0016 (to 589) | +0.047 falling to +0.037 |
| M5 | every step, two steps late | (2 head-only) | 1.503 | +0.1133 ± 0.0038 | +0.127 falling to +0.100 (G2: +0.111) |

Reading:

1. **H11 holds in the window.** The slow-link mode works when the bulk uses the compute time: M1 is at −0.003,
   no worse than the same mode with an on-time bulk (J3, +0.004). The head-only step is what makes it work:
   without it the same link costs +0.042 (M4).
2. **H12 holds: the one-step age limit is firm.** A two-step-old bulk is harmful also when it is an accumulated
   bulk with head-only steps between (M2, +0.07, level from step 540). The cliff is therefore not from mixing an
   old bulk with a fresh head on every step. M5 repeats G2 (+0.113 against +0.111).
3. **Every mode with head-only steps drifts up**, and faster with fewer bulk steps: about +0.002 per 10 steps
   at every 2nd step (M1, J3), +0.003 to +0.005 per 10 steps at every 4th step (J4, M3). Not level anywhere by
   step 600, so the 541–600 means understate the cost of running this mode for long. Working explanation
   (untested): Muon gives every direction the same step, so directions outside the head move only on bulk
   steps, i.e. at 1/k of the learning rate. Test: scale the non-head part of the step on a bulk step
   ("catch-up", brief L5).

## Step 8 (2026-12-25, night): catch-up step for the directions outside the head

Brief `BRIEF_L5_catch_up.md` (H13, H14), worker record: section "Brief L5" of `L1_link_emulator.md`, WORKLOG §47.
Built: `XDC_CODEC_LINK_CATCHUP=<c>|auto|auto:<max>` (only with `XDC_CODEC_LINK_GAP=head`): on a step with an
applied bulk the update is −lr·[H + c·(O − H)], H = P_U O P_V as in the head-only step; `auto` = number of coded
steps since the previous bulk step (first bulk step of a run: 1). No knob or c = 1 is bitwise the old path. Unit
test 5713741 ALL PASSED (3,572 checks; first submission 5713738 failed on a shifted CSV column, fixed). Snapshot
`src-c19bea695fdc` (not `src-51736af57673`).

Packed job 5713834 (10 × 0:28): N1 `per:2+lag:1` c 2, N2 the same c 1.5, N3 `per:4+lag:1` c 4, N4 the same c 2,
N5 `rand:0.5` c `auto:4`; all with head-only steps. Compare N1/N2 to M1, N3/N4 to M3, N5 to J2.

### 8.1 Results (pack 5713834, COMPLETED 27 min; steps 501–600, gap to the reference over 541–600)

All five: loss at 501 equal to the control, mismatch flags 0, no skipped or nan iterations.

| id | bulk | catch-up c | bits | gap 541–600 | without catch-up | 10-step blocks |
|---|---|---|---|---|---|---|
| N1 | every 2nd step, one step late | 2 | 0.812 | +0.0489 ± 0.0009 (to 588) | M1 −0.0032 | +0.024 at 501–510, +0.063 at 521, falling to +0.046 |
| N2 | every 2nd step, one step late | 1.5 | 0.799 | +0.0196 ± 0.0004 | M1 −0.0032 | +0.020 from 511, level |
| N3 | every 4th step, one step late | 4 | 0.540 | +0.2509 ± 0.0037 (to 595) | M3 +0.0115 | +0.31 at 511, falling to +0.23 |
| N4 | every 4th step, one step late | 2 | 0.482 | +0.0596 ± 0.0020 | M3 +0.0115 | +0.046 at 511, rising to +0.068 |
| N5 | lost at random, half the steps | auto:4 (mean 1.88) | 0.856 | +0.1492 ± 0.0144 | J2 −0.0107 | +0.08 to +0.21, irregular |

Reading:

1. **H13 fails, H14 holds.** A larger step for the directions outside the head raises the loss within the first
   10–20 steps, by an amount that grows with the factor (c 1.5: +0.02; c 2: +0.05 to +0.06; c 4: +0.25 to +0.3)
   and hardly depends on how often it is taken (c 2 on every 2nd step N1 and on every 4th step N4 cost the
   same). The rule an adaptive codec would have used on an irregular link (N5) is the worst case of the kind.
2. **After the jump, the every-2nd-step runs no longer drift up**: N2 is level at +0.020, N1 falls slowly
   (+0.063 → +0.046), where M1 rises by +0.002 per 10 steps. N4 still rises. So the catch-up trades the drift
   for a step cost; at the drift of M1 the two would cross about 100 steps after the window, if the drift
   continues. The 100-step window cannot say which is better in the long run.
3. Caveat on the measure: over 100 steps the train-loss gap reacts at once to the step size itself (smaller
   steps: the early dip, M1 at −0.010 in 531–540; larger steps: the jump). The jump is therefore not proof of
   lasting damage and the dip not a gain. Not tested: catch-up without lag (the scaled bulk here is one step old).

Long runs to decide: M1 (5713729, no catch-up) and N2 (catch-up 1.5, job 5713908, snapshot `src-c19bea695fdc`),
both 501–1000 with gapstop. Cancel N2 from the queue if M1's drift turns out to level off below +0.02.

## Step 9 (2026-12-25, night): explanation instead of rules

The user asked for the reasons behind the link results. `THEORY_link.md` (lead's note): the project's hop theory
(THEORY.md of 2026-12-08, signal-consistency of 2026-12-14) applied to the link. Confirmed on the real runs: the
catch-up runs follow gap = (c² − 1) E_b with E_b = 0.016–0.018 nats in all four. Toy (`scripts/link_toy.py`,
`scripts/scalar_delay.py`, `scripts/two_replica_toy.py`; `data/link_toy.md`, `data/two_replica_toy.txt`): the
ordering of all fourteen screens is reproduced untuned, sizes within ~2.5× with one scale, except the one-step lag
of the bulk (toy 7× too high; not explained). User's question "use a prediction instead of the late part":
THEORY_link.md §6, "own gradient now, difference late" (toy only so far). Literature survey: §4.

Brief `BRIEF_L6_delay_theory_tests.md`, worker record: section "Brief L6" of `L1_link_emulator.md`, WORKLOG §48.
Built: `alllag:<d>` (whole message late), `headlag:<d>` (head late, bulk on time), `XDC_CODEC_LINK_CATCHUP` for any
c > 0 and without gap head. Unit test 5714241 ALL PASSED (3,726 checks). Snapshot `src-8f2d4a940ec5`.
Packed job 5714258 (10 × 0:28): Q1 `alllag:1`, Q2 `alllag:2`, Q3 `headlag:1`, Q4 `per:1` with bulk factor 0.5,
Q5 `lag:2` with bulk factor 0.5. Predictions written before the runs: THEORY_link.md §5.

Brief `BRIEF_L7_own_gradient.md` (H15, H16; the user's question "use a prediction instead of the late part"), worker
record: section "Brief L7" of `L1_link_emulator.md`, WORKLOG §49. Built: `XDC_CODEC_LINK=<h>:acc:own:<d>|own:inf`:
applied gradient a_n + ½(b̂_{n−d} − a_{n−d}), a = datacenter A's own uncoded gradient, b̂ = B's decoded message;
one weight set (A's view; the divergence of two weight sets is not emulated). Unit test 5714270 ALL PASSED (3,838
checks). Snapshot `src-cc2b24f50346`. Packed job (10 × 0:28; id in `tmp-work/pack/pack9.log` and WORKLOG): R1
`own:1`, R2 `own:2`, R3 `own:4`, R4 `own:8`, R5 `own:inf`.

### 9.1 Results of packs Q (5714258) and R (5714281) (2026-12-26, 00:00–00:30)

Table and reading in `THEORY_link.md` §8. In short: whole message one / two steps late +0.274 / +0.790; head one
step late with the bulk on time +0.077; bulk step × 0.5: −0.033 (the c² law predicted −0.013); bulk two steps late
at half step +0.032. Own gradient now, the other's part d steps late: −0.006 (1), −0.004 (2), +0.004 (4), +0.020
(8), never corrected +0.064 and rising. H15 and H16 hold.

`REF-fast8` (5715147; the reference configuration on 8 nodes in one debug job, 28 min): 381 steps (501–881) at
2.7 s per step, and its loss pairs with the 2-node reference 5598743 within ±0.0004 per 10-step block over
501–600. So one debug job gives a 380-step horizon that can be compared with the 2-node control and reference.

Brief L8 (`BRIEF_L8_two_weight_sets.md`): the worker built `own2:<d>` and `XDC_CODEC_LINK_AVG=<R>`, the unit test
5714538 passed (ALL PASSED, both files), snapshot `src-32fb76e50eb0`, ids S1–S5 in `launch_l3.sh`; then the worker's
session ended on an expired login of the Opus account (00:56) before it wrote its records. Semantics from the
module's own documentation (patch 0001, "Two weight sets"): G^X_n = x_n − x_{n−d} + ĝ_{n−d} per datacenter, own
Muon weights and momenta for the coded matrices, common clip factor, shared shadow proxy for basis and bins (on
time: emulation shortcut), weights averaged every R coded steps (momenta not), diagnostics `xdc_w_r<rank>.csv`
(wdist, wmove). No worker record or WORKLOG section exists for L8; this paragraph stands in for them.

### 9.2 Two weight sets (pack S 5717607), the 444-step run of own:2 (5717657) and the offline replay (2026-12-26 morning)

`THEORY_link.md` §9 (offline replay: open-loop error does not explain the delay results; linear loop-margin
hypothesis with predictions for pack U 5717871) and §10 (two weight sets: +0.007 at 1 step late, +0.011 to +0.013
at 2, rising; distance between the weight sets 0.95 of a step after one step; forced per-step consensus rejected in
the toy). `own:2` with one weight set stays within ±0.004 of the reference over steps 501–944. Lead's additions to
`scripts/`: `submit_retry.sh`, ids U1–U5 and `REF`, mode `-fast8` in `launch_l3.sh`, `TO=`/`BLOCK=` in
`screen_trace.py`, `two_replica_pc_toy.py`. Sub-agent's: `offline_replay*.py`, `OFFLINE_replay.md`.
