# Adaptive link codec: what is known (state of 2026-12-27, 08:30)

Consolidated from `THEORY_link.md` (§1–18; later sections override earlier ones), `README.md` (Steps 1–9),
`SIM3_report.md`, `data/link_sim3.md`, `OFFLINE_replay.md` and `data/screens.md`. Section and run ids are given so
that every number can be checked. Results and predictions are kept apart.

## 1. Summary

1. **No rate-adaptive codec is needed on backbone-like links.** What is needed is a fixed schedule with a
   deadline per part of the gradient, and a fallback for outages.
2. **The time between optimizer steps can be used.** Everything outside the top 5% of the singular directions,
   and the Adam part, can cross during the next step's compute. Cost: +0.004 in training loss, constant over 444
   steps.
3. **This rule is derived, not only measured.** A part that is one step late runs on on-time heavy-ball momentum.
   It loses Nesterov's look-ahead and nothing else. A run with no lateness in it (heavy ball for the bulk) costs
   the same +0.004.
4. **The head cannot be late at all.** Measured: +0.077 for the head alone one step late, +0.163 two late, +0.224
   four late; +0.274 for the whole message one late. The head directions hop, their step is decided by feedback
   that must be current, and every step of delay enlarges the cycle (relay picture: right in sign and growth, not
   in size). A derivation by the sign of the late input was tested and is wrong (section 5).
5. **From the second step on, every rank band pays a real delay cost** (about +0.03 per band at two steps). This
   is measured, not derived. Later deadlines for low ranks are therefore not a design option.
6. **The head can come from the datacenter's own gradient**, so that nothing crosses before the step. With two
   real weight sets this costs about +0.012 at step 900 and is still rising slowly.
7. **How to adapt:** by one ratio, ρ = what the link carries in one step time / traffic of one step. ρ ≥ 1: head
   before the step, rest one step late (+0.8% to +3.3% step time). Outage: step on the own gradient, or hold the
   step. ρ < 1: no schedule helps, only fewer bits per step.
8. **Not explained:** the size of the late-head cost and why head and bulk lateness do not add; the cost of a real
   delay; why the boundary is at 5%; why the Adam part tolerates lateness. Four sets of predictions are not yet
   measured (section 6).

## 2. Setting and how results were measured

- Model: Qwen3.5-0.8B. Muon (Nesterov, μ = 0.95, the same step length for every singular direction) for the
  matrices; Adam for the tied embedding / output matrix (254M of 773M values, README Step 3).
- Two emulated datacenters, each with half of the batch. The exchange is coded with B:1.4 + EF (1.42 bits per
  value). Lateness, loss and outages are emulated inside the codec. There is no real network.
- Every run starts from one checkpoint at step 500.
- **Gap** = paired per-step training-loss difference to the reference 5598743 (same codec, perfect link), mean
  over steps 541–600. Positive is worse. A negative gap is not a gain: a smaller or noisier update lowers the
  training loss at once (the reference itself is 0.007 below the uncompressed control 5566130 in this window).
- **Screens**: 100 steps (501–600). **Long runs** (`-fast8`): about 444 steps (501–950), against the same
  reference (the 8-node reference pairs with it within ±0.0004 per 10-step block, README §9.1).
- **One weight set**: both datacenters apply the same update (emulated from datacenter A's view). **Two weight
  sets**: each datacenter updates its own copy of the weights (item 3.6).
- Step times come from a simulator with the 35B timing (no-link step 13.05 s, 50.9 Gbit per step and direction);
  the loss costs in it are the 0.8B measurements.

Terms. **Head**: the top 5% of the singular directions of each Muon matrix. **Bulk**: the rest. **Hop**: the
period-2 bounce of a direction around its optimum, because Muon's step has a fixed length. **Heavy ball**: the
momentum M_n = μ M_{n−1} + (1 − μ) G_n. **Nesterov look-ahead**: Muon's input N_n = μ M_n + (1 − μ) G_n, which adds
the fresh gradient once more. **Own gradient**: a datacenter's own half-batch gradient at the current weights.

## 3. What is established

### 3.1 A late whole gradient is very costly

| id (job) | what is late | gap |
|---|---|---|
| Q1 (5714258) | whole message, 1 step | +0.2738 ± 0.0073 |
| Q2 (5714258) | whole message, 2 steps | +0.7895 ± 0.0197 |
| Q3 (5714258) | head 1 step, bulk on time | +0.0769 ± 0.0008 |
| G1 (5713078) | bulk 1 step, head on time | +0.0041 ± 0.0003 |
| G2 (5713078), M5 (5713598) | bulk 2 steps | +0.1107 ± 0.0034, +0.1133 ± 0.0038 |

Reason: explained by an independent measurement as a closed-loop effect. In the open-loop replay of recorded
gradients the whole message one step late is the *smallest* error of the four delay variants, and the error-power
model gives +0.0036 (one step) and +0.0032 (two steps) for the bulk, against +0.004 and +0.111 measured
(`OFFLINE_replay.md` §1, §6). So the cost cannot be read from the size of the error. The sizes, and the fact that +0.077 and +0.004 do not add up to +0.274, are **not
explained** (candidate, untested: stale head information turns the bulk's step into high-curvature directions
through the polar factor, §12.1).

### 3.2 Exactly one step of lateness is free for the bulk

Statement: the bulk one step late costs +0.004, whatever its step size, and the cost does not grow.

Reason: **derived** (§14). If a part arrives one step late, its Muon input is
N̂_n = N_{n−1} = M_n + (1 − μ)(G_{n−1} − G_n). M_n is the on-time heavy-ball momentum. One step of lateness uses up
Nesterov's one-step look-ahead; it is a change of the momentum's form, not a delay. Two steps late is heavy-ball
momentum that is itself one step old: a real delay.

| measurement | gap |
|---|---|
| G1: bulk 1 late, 100 steps | +0.0041 ± 0.0003 |
| G1-fast8 (5718734): the same over 444 steps | +0.004 to +0.005 in every 40-step block |
| V1 (5718935): head from the own gradient, rest 1 late | +0.0038 ± 0.0003 |
| U5 − U4 (5717871): bulk 1 late at twice the bulk step | −0.005 (within ±0.007) |
| heavy ball for the bulk, **no lateness, no codec** (5709224 / 5709274; against the control) | +0.0043 ± 0.0003 |

The last row is the confirmation: the same number from an experiment without a link. The +0.004 is the price of
heavy ball instead of Nesterov for the bulk, and nothing on the link can remove it. A direct test confirms it (pack H4–H8
5721157, §14.3; prediction written before the run): with heavy ball for the bulk in the optimizer, the bulk one
step late costs +0.057 instead of +0.004 (its on-time control: +0.008), and two steps late +0.185. Without the
look-ahead the first step of lateness is a real delay.

### 3.3 The head cannot be one step late

Measurements (pack K 5721099 and Q3; head late, bulk on time, one weight set):

| head | 1 late | 2 late | 3 late | 4 late |
|---|---|---|---|---|
| top 5% | +0.077 (Q3) | +0.163 (K1) | +0.207 (K3) | +0.224 (K2) |
| top 1% | – | +0.037 (K5) | – | – |
| top 25% | – | +0.436 (K4) | – | – |

Reason: **explained in sign and growth, not in size** (§16.1). Heavy ball on time costs the head only +0.002
(heavy ball everywhere +0.0064 against +0.0043 for the bulk alone, §14), so the head does not need Nesterov's
extra weight on the fresh gradient; it needs the fresh gradient to be in the optimizer's input at all. The head
directions hop: the cycle is made by the feedback loop itself, and with the head's information late the loop
settles into a longer and larger cycle (the relay with delay, §2.3 of the note). An earlier derivation (§14, §16:
the late input of a period-2 signal has the opposite sign at one step and the right sign at two, so two steps
late would be harmless) treated the hop as a given signal. Its prediction was tested and is wrong: two steps late
costs twice one step late.

### 3.4 Two or more steps late: a real cost in every band

Head 5% from the own gradient, band between head and tail one step late, one weight set (packs W 5720225,
X 5720811; §14, §14.1):

| tail starts at rank | 2 late | 4 late | 8 late |
|---|---|---|---|
| 5% (whole bulk; head by message) | +0.111 (G2) | – | – |
| 10% | +0.064 (W3) | +0.215 (X2) | – |
| 25% | +0.031 (W1) | +0.089 (W2) | +0.117, rising (X1) |
| 50% | – | +0.027 (W4) | +0.024 (W5) |

- No band takes a second step for free. Only the bottom half saturates (about +0.025). Two weight sets add about
  +0.01 (X3 +0.045, X4 +0.107, X5 +0.031).
- The cost falls smoothly with the bulk's step size, without a threshold: two late at bulk step × 1 / × 0.5 /
  × 0.25 costs +0.111 / +0.065 (Q5 − Q4) / +0.037 (U2 − U1); three late at × 0.25 costs 1.7 times two late (§11).
- A packet resent one step later on an already late bulk is two steps old: 10% / 30% / 50% resent gives +0.0062
  (G3) / +0.0192 (G4) / +0.0456 (G5). On an on-time bulk, 30% resent costs nothing (P2 −0.0014).

Reason: **not explained**. Characterised (grows with lateness and share of ranks, about ∝ c^0.8 in the step
size), not derived. It is not proportional to curvature (§12.1).

### 3.5 Stepping on the own gradient

Scheme: A steps on a_n + ½(b_{n−d} − a_{n−d}); the other datacenter's part arrives d steps late.

| other's part late by | one weight set (pack R 5714281) | two weight sets (pack S 5717607) |
|---|---|---|
| 1 | −0.0064 (R1) | +0.0069, rising (S1) |
| 2 | −0.0040 (R2) | +0.0126 (S2); +0.0109 averaged every 25 steps (S3) |
| 4 | +0.0035 (R3) | +0.0264 (S4) |
| 8 | +0.0201 (R4) | +0.0460 (S5) |
| never corrected | +0.0635, rising (R5) | – |

Reason: **derived** (§6): the own gradient closes every direction's loop with zero delay; only batch noise is
late, and it enters as a high-pass error. **Explained by an independent measurement**: the four gaps lie on one
line in the open-loop error power (residuals ≤ 0.0006, `OFFLINE_replay.md` Q-C). With one weight set the scheme
stays within ±0.004 over 444 steps (R2-fast8 5717657). Two weight sets cost more because the two datacenters are
0.95 of a step apart after a single step, and the force that pulls them together has about a tenth of the normal
loop gain (derived, §10).

### 3.6 What the logged loss means with two weight sets

The logged loss is the mean of the two datacenters' losses at their own weights. The model one would keep is the
average of the two weight sets (§13). It is visible only on the step after an averaging:

| run | scheme | averaged weights, first → last probe | own weights, last probe | loss against the reference |
|---|---|---|---|---|
| S3-fast8 (5718307) | own gradient for everything, 2 late | −0.025 (527) → +0.008 (927) | +0.028 | 0.033 in 400 steps |
| V7-fast8 (5720814) | 25% own head, rest 1 late | −0.013 (552) → +0.014 (902) | +0.028 | 0.027 in 350 steps |
| V6-fast8 (5720378) | 5% own head, rest 1 late | +0.004 (552) → +0.012 (902) | +0.020 | 0.008 in 350 steps |

Single steps, ±0.003 each. A start below the reference is own noise that the average removes, not progress. The
real cost is the slower progress in the last column.

### 3.7 The hybrid: own gradient for the head only, and the head size

| id (pack V 5718935) | own head | rest | weight sets | gap |
|---|---|---|---|---|
| V1 | 5% | 1 late | one | +0.0038 |
| V2 | 5% | 1 late | two | +0.0096, level |
| V3 | 25% | 1 late | two | +0.0040, rising |
| V4 | 5% | 2 late | two | +0.095 |
| V5 | 25% | 2 late | two | +0.018 |

The own head brings the whole mean one step late from +0.274 to +0.004 (V1). Reason: **derived** from 3.3: the
head needs its fresh term on time, and the own gradient supplies it. The right size is 5%: the more of the step
comes from the own gradient, the more progress is lost (table 3.6). That ordering is measured at three sizes (5%,
25%, everything); the exact boundary is **not derived**. The two datacenters' heads hop out of phase with two
weight sets ("heads differ" 2.0 against 0.58 with one), and the scheme works anyway because each closes its own
loop (§12).

### 3.8 Timing of the Adam part (pack Z 5720975, one weight set, §15)

| id | Adam part | Muon side | gap |
|---|---|---|---|
| Z3 | 1-bit scheme, mean 1 step late | plain | +0.0001, level |
| Z1 | lossless, mean 4 steps late | plain | +0.0050, level |
| Z2 | 1-bit, own gradient now, swapped after 2 | plain | +0.0089, rising |
| Z5 | lossless, mean 1 late | own head, rest 1 late | +0.0072 |
| Z4 | lossless, own now, swapped after 1 | own head, rest 1 late | +0.0129, rising |

The Adam part may be late; it should not use the own gradient. Reason: **not derived**. The lead's reading
(untested): Adam has no hop and no look-ahead to lose. Pack Y is pending.

### 3.9 Step-size law for the bulk

Statement (§11): with the bulk step scaled by c on every step, the gap in the first 20–40 steps is (c² − 1) E_b
with E_b ≈ 0.035–0.047 nats over a factor 8 in c: c = 0.25 (U1) −0.033 to −0.035; c = 0.5 (Q4) the same; c = 2 (U4)
+0.125. Reason for the shape: **derived** (the hop amplitude is the step length, so the hop's excess loss goes
with c²). **Not explained**: the same factor taken only on every 2nd or 4th step costs about half; after 40 steps
the gaps move back toward zero from both sides.

### 3.10 Extrapolating a late part

Late bulk applied as B_{n−d} + κ(B_{n−d} − B_{n−d−1}) (packs E 5720976, F 5721039; §17, §17.1):

| id | late piece | κ | gap | without |
|---|---|---|---|---|
| E1 | bulk 1 late | 1 | +0.0070, rising | +0.0041 |
| E4 / E2 / E3 | bulk 2 late | 0.5 / 1 / 2 | +0.061 / +0.031 level / +0.029 rising | +0.111 |
| E5 / F5 | bulk 3 late | 2 / 3 | +0.083 / +0.081 | not run |
| F4 | bulk 4 late | 3 | +0.137 | not run |
| F1 | tail from 25%, 2 late | 1 | +0.022 | +0.031 |
| F2 | tail from 25%, 4 late | 3 | +0.083 | +0.089 |
| F3 | tail from 50%, 4 late | 3 | +0.064 | +0.027 |

The raw one-step difference helps at two steps late (+0.111 → +0.031 at κ = 1) and not beyond: it stays +0.027
above the heavy-ball level, and at κ = 3 the gain is gone (worse than nothing for the bottom half).

The low-noise version, P_n + κ_m (S_n − S_{n−1}) with S the momentum of the late pieces (brief L14, pack T 5721795,
§17.2), was predicted to do better and **does nothing**:

| id | bulk late | κ_m | gap | raw difference | no extrapolation |
|---|---|---|---|---|---|
| T5 | 1 | 1 | +0.0043 | +0.0070 | +0.0041 |
| T1 / T2 | 2 | 1 / 2 | +0.112 / +0.117 | +0.031 / +0.029 | +0.111 |
| T3 | 3 | 2 | +0.254 | +0.083 | – |
| T4 | 4 | 3 | +0.364 | +0.137 (κ = 3) | – |

(T3 and T4 therefore also give the plain cost of three and four steps of bulk lateness: about +0.25 and +0.36.)
Reason: **explained by this measurement, not derived.** The momentum's slope carries the slow part of the
gradient; restoring its timing changes nothing, so the slow part's lateness is not what a late bulk costs. What
the raw difference adds is a derivative term, i.e. lead for the fast part, which is what a delayed loop lacks,
at the price of noise. The earlier reading (the raw difference is a noisy estimate of the slope; κ = d − 1
restores heavy-ball timing) is withdrawn. There is no cheap multi-step budget for the Muon matrices: beyond one
step the options are the own-gradient fallback or the lead-compensated late bulk at two steps (+0.031).

## 4. The resulting design

ρ = link capacity × 13.05 s / 50.9 Gbit (40G: 10.3; 10G: 2.6; 2.5G: 0.64). Slowdowns from `data/link_sim3.md`
(1-bit Adam part), against no link.

| link condition | what to send when | slowdown | loss cost | status |
|---|---|---|---|---|
| ρ ≥ 5 (40G traces) | head before the step; bulk and Adam part during the next step | +0.8% to +1.0% | +0.004 | Muon side measured over 444 steps (G1-fast8); Adam part 1 late over 100 steps (Z3) |
| 1 ≤ ρ < 5 (10G backbone traces) | the same | +2.7% to +3.3% | +0.004 | as above |
| the same, if 2–6% of step time is worth 0.008 of loss | nothing before the step: own head, rest one late | 0.0% to +0.2% | +0.012, rising about +0.002 per 100 steps | measured at the averaged weights up to step 902 (V6-fast8), without the Adam part's lateness |
| ρ > 1 on average, minutes below 1 (assumed trace) | no clear winner: head first / own head / own gradient for everything | +11.7% / +8.7% / +2.4% | +0.004 / +0.012 / +0.02 ± 0.01 | steady states measured; a changing lateness is not |
| outage of about a minute (10G, 60 s every 30 min) | own gradient for everything if the stall matters | 0.0%, no stall (head first: +6.1%, 58 s stall) | +0.02 ± 0.01 (+0.004) | loss cost is the simulator's input (measured: +0.008 at the averaged weights at step 927, +0.028 on own weights, S3-fast8); switching policy in a run not measured |
| nothing arrives and no own-gradient mode | hold the optimizer step | time only | +0.012 (H1) against +0.056 when stepping on (O3) | 100 steps |
| ρ ≤ 0.9 (2.5G) | head first, and fewer bits per step | +56.0% for every schedule | +0.004 | slowdown simulated; a low-rate mode is measured over 100 steps only and drifts up (M1, J4) |
| any ρ, no loss cost accepted | everything before the step | +10.0% (40G), +39.1% (10G) | 0 | reference |

Whole system over 444 steps with nothing before the step (H1-fast8 5721785: Muon head from the own gradient, rest
one step late, Adam part 1-bit one step late; one weight set): flat at +0.008 from step 501 to 950 (§15.1). The
two-weight-set version is queued (H2-fast8).

What to monitor follows from the table: the slow level of ρ, outages, and which packets arrived. No bandwidth
prediction on the time scale of a step is needed; the deadlines do that work. The head needs zero-delay
feedback, from a message before the step or from the own gradient: the idea that it could be exactly two steps
late (§16) was tested and is wrong (pack K, section 3.3).

## 5. Tried and rejected

| idea | evidence |
|---|---|
| Catch-up: a larger bulk step after skipped bulks | N2 +0.020, N1 +0.049 against M1 −0.003; N3 +0.251 against M3 +0.012; the adaptive rule N5 +0.149 against J2 −0.011. Follows from the c² law (3.9); the first fit of that law (constant 0.016–0.018, "independent of how often the step is taken") was itself corrected in §11 |
| Later deadlines for low ranks | table 3.4; the simulator: slipping is nowhere the best choice (brownout trace +8.7% → +6.4% for +0.012 → +0.017) |
| Consensus of two weight sets forced every step | toy only: 2–25× the synchronous loss (predictor–corrector), 1.5–20× (mean of the provisional steps), against 0.9–1.4× when left alone (§10). Not built. Averaging every 25 steps changes little (S3 against S2) |
| The relay toy as a predictor of sizes | whole message one late predicted +0.010 to +0.015, measured +0.274; the toy's sizes change with its configuration (§7). It is evidence for orderings, not sizes |
| Parity: a hopping head exactly two steps late is harmless (§16), and the sign-flip derivation of the head's cost (§14) | predicted near 0 to +0.02, measured +0.163 (K1); three late +0.207, four late +0.224: no parity (§16.1). Consequently the combined mode of brief L13 (head two late, rest one late) was not run |
| Loop-margin hypothesis (a stability threshold, §9) | needed U2 − U1 < +0.005, measured +0.036 to +0.039; needed U5 − U4 ≥ +0.03, measured −0.005 (§11) |
| Graded tolerance by rank (lower ranks may be later) | pack W: no band takes a second step for free (§14) |
| Reading the logged loss of two weight sets as the model's loss ("+0.028") | it is each datacenter's own weights; the averaged model is at +0.008 (§13) |
| Own gradient for the Adam part | Z2, Z4 worse than simply late, and rising (3.8) |
| Extrapolating a part that is one step late | E1 +0.0070 rising against +0.0041: there was no delay to repair |
| Stepping through a total outage | O3: about +0.1 per dark step, +0.51 at the fifth |

## 6. Open questions and limits

- **Scope.** One model size (0.8B), one checkpoint (step 500). Horizons ≤ 444 steps; most numbers are 100-step
  screens, which show harm but cannot rank small effects.
- **Emulation shortcuts.** One weight set is datacenter A's view. The two-weight-set emulation shares the basis
  proxy on time and a common clip factor. No real transport. The simulator applies 0.8B loss costs to 35B timing,
  adds costs (an assumption), and has no cost memory; the whole system with nothing before the step measured
  +0.007 (Z5) where its rule gives +0.004.
- **Not explained.** Sizes and non-additivity of the late-head cost (3.1); the cost of a real delay (3.4); the
  dependence of E_b on how often the step is taken (3.9); the 5% boundary (3.7); the Adam part's tolerance (3.8);
  the long-run trend of the averaged weights (3.6); Adam's second moment is 40–70% off below two bits (README
  §3.3), long runs pending.
- **Predictions and their outcomes (all measured on 2026-12-26 evening).** §14.2, pack H4–H8: the identity's
  prediction holds (3.2). §16, pack K: the head two steps late is not harmless (3.3). Brief L13 (head two late
  with bulk one late): withdrawn, its premise failed. Brief L14 (momentum-slope extrapolation): no effect (3.10).
  Still untested: an optimizer input that looks two steps ahead (§14).
- **Queued:** nothing. Everything submitted has finished; the last results are in section 7.

## 7. Results of the night of 26/27 December (`THEORY_link.md` §19)

**The Adam part.** Lossless, timing alone (pack Y 5721857): mean one step late +0.0007, two late +0.0021, four
late +0.0050 (Z1); from the own gradient +0.009 to +0.010 whether corrected after 1 or 4 steps or never. Lateness
costs it about +0.001 per step; the own gradient is the wrong tool for it. Over 500 steps with validation (steps
501–1000; control: validation 2.4311):

| run | Muon side | Adam part | train gap to the control, 901–1000 | validation at 1000 |
|---|---|---|---|---|
| 5712400 | exact | 4 bits | +0.0005 | 2.4318 |
| 5712401 | exact | 1 bit (S + EF) | −0.0013 | 2.4294 |
| 5713394 | B:1.4 + EF | 1 bit (S + EF) | +0.0009 | 2.4321 |

The 1-bit Adam part costs nothing measurable over 500 steps, alone or with the Muon codec (reference with a bf16
Adam part: train +0.0023, validation 2.4350). Differences of this size are not gains.

**The whole system over 444 steps** (gap to the reference; Adam part 1 bit and one step late in all three):

| run | Muon | weight sets | steps 501–540 | steps 901–940 |
|---|---|---|---|---|
| H3-fast8 5721888 | head before the step, bulk one late | one | +0.009 | +0.008 |
| H1-fast8 5721785 | head from the own gradient, rest one late | one | +0.009 | +0.008 |
| H2-fast8 5721913 | as H1 | two, own weights | +0.014 | +0.022 |
| H2-fast8, at the averaged weights | | two | +0.010 (step 552) | +0.016 (step 902) |

With one weight set the whole system is flat at +0.008, and it makes no difference whether the head crosses
before the step or comes from the own gradient. Two real weight sets add +0.002 at first and +0.008 by step 900
for the averaged model, still rising slowly.

**The rate-reducing mode** (M1-fast8 5721953: bulk on every second step, one step late, head-only steps between;
0.79 bits): −0.007 at 501–540, +0.022 at 701–740, +0.038 at 901–940 and still rising. It does not level off. The
two-clock mode of 22–24 December at the same rate (bulk on every second step on time, hold between) ended at
+0.0040; that is the low-rate mode to build on for links below one step's traffic per step.

