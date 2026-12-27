# Why late and missing gradient parts cost what they cost under Muon (2026-12-25, night)

Lead's note, written after the user's request to explain the link results instead of collecting rules. It builds on
the project's own theory (`analysis/2026-12-08-pingpong-scaling/THEORY.md`, `analysis/2026-12-14-signal-consistency`,
`analysis/MEETING_MUON_GRADIENTS.md`), which the link design of Steps 1–8 had not used. Status of every statement is
marked: **derived**, **confirmed on the real runs**, **toy only**, **not explained**.

## 1. Model

One direction with curvature h, distance x to its optimum, gradient g = h x + noise. Muon moves every singular
direction by the same length cη per step (`adapt:0:1`), in the direction sign(N), N = Nesterov momentum of g.
Known from THEORY.md: the only stationary state is the period-2 hop x = δ ± cη/2 with gradient amplitude h cη/2
and excess loss h (cη)²/8 (C1, C6: the "h c² law"), reached where ρ = hη/σ ≳ 10; at 0.8B after warmup 99–100% of
the top 10% of directions, 96% of 10–25%, 88% of 25–50% hop, and under the hop the deep bins carry a slow
component that keeps its sign for 10–20 steps (the river).

Two consequences that the link design needs, both **derived**:

- **Rank order is curvature order.** In the hop state the gradient amplitude along direction i is h_i cη/2, so
  sorting directions by gradient size sorts them by curvature. Muon gives all of them the same step, but the loss
  a wrong step costs is ½ h_i (Δx)², proportional to curvature. "Head" (top ranks) = the directions where an
  error in position costs most. This is the sense, and the only sense, in which they matter more.
- **The link is inside a feedback loop.** Weights move, the gradient answers. A late gradient part is a delay in
  the loop of those directions; a step taken without fresh information is a relay step without feedback. Both
  change the limit cycle of a hopping direction. A direction that is not hopping but in transit (far from its
  optimum on the scale of cη, its gradient keeping its sign) does not care.

## 2. What follows for the link, with the checks

### 2.1 A larger step on the bulk: excess ∝ c² − 1 (**confirmed on the real runs**)

The hop amplitude is the step length, so a factor c on the step of a hopping direction multiplies its excess loss
by c², whether the step is taken every step or every k-th step. With E_b = the hop excess of the directions
outside the head, the prediction for the catch-up runs is gap = (c² − 1) E_b, independent of k:

| run | c | k | measured gap to the same link without catch-up | / (c² − 1) |
|---|---|---|---|---|
| N2 − M1 | 1.5 | 2 | 0.0228 | 0.0182 |
| N1 − M1 | 2 | 2 | 0.0521 | 0.0174 |
| N4 − M3 | 2 | 4 | 0.0481 | 0.0160 |
| N3 − M3 | 4 | 4 | 0.2394 | 0.0160 |

Four runs give the same E_b = 0.016–0.018 nats (the ping-pong tax of the 95% of directions outside the head at
steps 541–600). No free parameter in the shape; the law was known (C6) before the runs, but I had not used it,
and it says the catch-up idea of Step 8 had to fail. It also explains the "early dip": steps without a bulk step
(head-only) lower the bulk's hop excess at once, which is not a gain in training progress.

### 2.2 Steps on stale information are harmful, head-only steps are not (**toy only**, ordering as measured)

A full step on a bulk that has not been renewed repeats the relay step without feedback (as a larger c); a
head-only step leaves the bulk directions where they are. Toy (below): `per:4` full step 3.7–5.3× the base loss,
head-only 0.5–1.2×; measured J5 +0.060 against J4 +0.002.

### 2.3 Delay: cost per hopping direction grows fast with the delay; transit directions are immune (**toy only**)

Scalar relay with Megatron's Nesterov filter, the gradient information d steps late (`scripts/scalar_delay.py`;
E[x²] in units of (cη)², ideal hop 0.25):

| ρ = hη/σ | d = 0 | d = 1 | d = 2 | d = 3 |
|---|---|---|---|---|
| 100 | 0.43 | 5.3 | 21.5 | 39.4 |
| 10 | 0.46 | 5.6 | 21.7 | 39.4 |
| 3 | 0.62 | 5.9 | 22.0 | 40.2 |
| 1 | 1.42 | 6.6 | 22.2 | 40.3 |
| 0.2 | 8.95 | 14.8 | 25.9 | 42.3 |

So for a hopping direction the excess is about 12× at one step of delay and 50× at two, and the cost in loss is
that times ½ h (cη)²: again proportional to curvature. In the matrix toy with a strong drift (all directions in
transit) every lag up to 3 steps costs exactly nothing. Design rule that follows: what must not be late is the
information of the high-curvature hopping directions; what may be late is whatever is in transit.

### 2.4 The matrix toy against the measured screens

`scripts/link_toy.py`: the landscape of THEORY.md C7 (256 × 128 or 128 × 64, spectra i⁻¹, Muon with exact polar
or NS5, μ = 0.95), the emulator's head/bulk split (L-shaped top 5% in the basis of the causal proxy), no
quantisation. Nothing was tuned to the link results. Loss relative to the undisturbed run, 128 × 64, σ = 1e−5
(front at ≤ 2%, the bulk noisy as in the real runs), no drift, steps +41…100; real gaps for comparison. "Toy in
nats" uses the bulk share of the toy's base loss (0.51, from the ×0.5 run) and E_b = 0.017 from 2.1, i.e. one
scale taken from the catch-up runs only.

| case | toy loss / base | toy in nats | measured | |
|---|---|---|---|---|
| bulk 1 step late | 1.92 | +0.031 | G1 +0.004 | toy 7× too high |
| bulk 2 steps late | 5.40 | +0.15 | G2 +0.111 | ok |
| bulk every 2nd step, full step | 1.21 | +0.007 | R0 −0.002 | ok |
| bulk every 4th step, full step | 5.31 | +0.14 | J5 +0.060 | 2.4× |
| every 2nd, head-only | 0.58 | −0.014 | J3 +0.004 | sign of the dip, see 2.1 |
| every 4th, head-only | 0.54 | −0.015 | J4 +0.002 | same |
| every 2nd, 1 late, head-only | 0.89 | −0.004 | M1 −0.003 | ok |
| every 2nd, 2 late, head-only | 2.31 | +0.044 | M2 +0.070 | 1.6× low |
| every 4th, 1 late, head-only | 1.07 | +0.002 | M3 +0.012 | drift not in the toy without a river |
| every 2nd, 1 late, full step | 3.25 | +0.075 | M4 +0.042 | 1.8× |
| + catch-up 1.5 / 2 (every 2nd) | 1.43 / 2.00 | +0.014 / +0.033 | N2 +0.020 / N1 +0.049 | ok / 1.5× low |
| + catch-up 2 / 4 (every 4th) | 1.85 / 4.27 | +0.028 / +0.109 | N4 +0.060 / N3 +0.251 | 2× low |

The ordering of all fourteen cases is reproduced (which is harmful, which is harmless, which is worse), and with
one scale the sizes agree within a factor of about 2.5, except one.

## 3. What is not explained

**The one-step lag of the bulk is almost free in the real runs (+0.004), and the theory says it should cost about
a fifth to a quarter of the two-step lag (+0.02 to +0.03).** Neither the scalar relay nor the matrix toy (exact
polar or NS5, three noise levels, with or without drift) has a regime where one step is free and two steps are
costly: the toy's growth with the delay is steep but smooth (ratio 4–6 from one to two steps, measured 28). So
"one step of age is the limit" remains a measurement. Candidates, none tested: the real bulk's update direction
is set by the slow component and only its period-2 part is corrupted by a one-step lag; directions that turn
over between steps (the 7-step reversal of THEORY.md Part 4); curvature that adapts. An independent report of
the same fact for Muon, also without a mechanism, is in the literature list (Zmushko et al.).

Also open: "why 5% and not 1%" now has a quantitative form that can be checked but has not been: the cost of a
late bulk should be proportional to Σ h_i over the directions outside the head, with h_i from the monitor's step
response per rank bin.

## 4. Literature (survey by a sub-agent, 2026-12-25; I have not read the 2026 preprints myself)

- Delay shrinks the stable step: for x_{t+1} = x_t − ηa x_{t−τ} the edge is ηa = 2 sin(π/(4τ+2)), i.e. 2, 1, 0.62,
  0.45 for τ = 0…3 (Giladi, Nacson, Hoffer, Soudry, ICLR 2020, arXiv 1909.12340, Eq. 6); with momentum the edge
  collapses faster and has no closed form.
- Every delay-aware rule shrinks the step with staleness, none enlarges it: α/τ (Zhang et al., IJCAI 2016),
  1/(4Lτ) (Koloskova, Stich, Jaggi, NeurIPS 2022; Mishchenko et al., 2022). Compensation by a curvature term:
  DC-ASGD (Zheng et al., ICML 2017). Stale gradients reused where the gradient changes little: LAG (Chen et al.,
  NeurIPS 2018), whose criterion is the curvature-weighted movement, as in section 1.
- The oscillating top directions dominate the gradient but not the progress: Song, Ahn, Yun (ICLR 2025);
  Cohen et al., central flows (ICLR 2025). Muon's 2-cycle on quadratics: Gonon, Muşat, Boumal (arXiv 2602.11948).
- Polar factor derivative (F_ij − F_ji)/(σ_i + σ_j): Gawlik & Leok (arXiv 1608.04491).
- Reported by the survey, unread by me: Zmushko et al., "One-step gradient delay is not a barrier…" (one-step
  delay benign for Muon, no mechanism, no two-step experiments); Wu et al., "Spectral allocation" (a "volatile
  head" and a "tolerant bulk" of the momentum, called empirical by its authors).
- The survey found no work that gives different deadlines to different spectral parts.

## 5. Predictions stated before the next runs (brief L6)

E_b = 0.017 nats; toy ratios from the 128 × 64, σ = 1e−5 runs; reference for the gap: B:1.4 + EF 5598743.

| id | run | prediction | what it decides |
|---|---|---|---|
| Q1 | whole message one step late | theory/toy: 2.5–3.5× the cost of the bulk alone (toy alllag:1 against lag:1), i.e. about +0.010 to +0.015 if scaled to G1; my earlier claim "the head must be current" says ≥ +0.05; Zmushko et al. say benign | whether the head has to be sent before the step at all |
| Q2 | whole message two steps late | above G2 (+0.11); toy 2.5–3× G2 | the same at two steps |
| Q3 | head one step late, bulk on time | toy: 2–2.5× the cost of the bulk one step late; > Q1 − G1 would mean the two interact | isolates the head |
| Q4 | bulk step × 0.5 on every step, no lag | (0.25 − 1) E_b = −0.013 at once (the h c² law for c < 1), then drifting up as the bulk learns more slowly | the c² law below 1; size of the early dip |
| Q5 | bulk two steps late with the bulk step × 0.5 | toy: excess of G2 roughly halved (+0.04 to +0.06); literature's staleness rule (step ∝ 1/τ) says the same direction | whether a step matched to the age of the information is the right adaptive rule |

## 6. Using a prediction instead of the late or missing part (user's question, 2026-12-25 night)

**From the past** (previous gradient, momentum): this is what the tested cases already are. `lag:d` puts the
previous bulk in place of the current one; a full step with a missing bulk steps on the momentum, which is the
running prediction of the gradient. The theory says why this fails beyond one step for hopping directions: a
prediction from the past is not a function of the current weights, so the loop of those directions stays open or
delayed (2.2, 2.3).

**From the present: the datacenter's own gradient.** Both datacenters compute their gradient at the same weights
on different batches, so a_t and b_t have the same expectation; they differ by batch noise only. Datacenter A's
own a_t is therefore an unbiased, zero-delay estimate of the mean gradient. Scheme ("own now, difference late"):

    A steps on   a_t + ½ (b_{t−d} − a_{t−d}),      B steps on   b_t + ½ (a_{t−d} − b_{t−d})

Each direction's loop is closed at once by the own gradient (no delay in the signal, so no growth of the hop),
and the link carries only the difference of the two gradients, which is noise, d steps late. In the momentum the
noise of step s enters as a_s's and is corrected to the mean d steps later: the extra error is ½(a_s − b_s)
injected at s and removed at s + d, a (1 − z^−d)-shaped, high-pass error of the kind the momentum filters (the
same argument as for error feedback). Nothing has to cross before the step.

Toy checks (**toy only**; 128 × 64; loss relative to the synchronous run):

| σ | whole gradient late by 1 / 2 | own now, difference late by 1 / 2 / 3 / 8 (one weight set, `link_toy.py --two-dc`) | two weight sets, averaged every 50 steps, difference late by 1 / 2 / 4 / 8 (`two_replica_toy.py`, steps +501…600) |
|---|---|---|---|
| 1e−6 (clean hops everywhere) | 15 / 47–69 | 1.00 / 1.03 / 1.06 / 1.18 | 1.84 / 1.48 / 3.2 / 11.6 (never averaged: 1.14 / 1.38 / 3.3 / 12.2) |
| 1e−5 (front ≤ 2%, as the real bulk) | 4.4 / 14–18 | 0.89 / 0.91 / 0.94 / 1.13 | 0.96 / 1.02 / 1.57 / 3.5 |
| 1e−4 (noise-dominated) | 1.3 / 2.3 | 0.87 / 0.85 / 0.85 / 0.87 | 0.86 / 0.84 / 0.85 / 0.99 |

Never corrected at all (each datacenter on its own half batch, one weight set): 1.10 / 1.39 / 1.35.

Reading: with the signal taken from the own gradient the delay of the exchanged part matters 10–50× less than a
late gradient; up to two steps it is within ±5% of synchronous at realistic noise. The caveat is real and
specific: the two datacenters take different steps, so their weights separate (2–8 steps' worth of movement in
the toy), slowly without bound if never reconciled; averaging the weights every 50 steps holds the distance, and
in the cleanest regime the averaging itself disturbs the hops (1.84 against 1.14). Values below 1 are the dip
of 2.1 again (extra high-frequency noise shortens the hops), not a gain. Related published schemes that take
local steps while older information is in flight: Overlap Local-SGD (Wang, Liang, Joshi 2020), CoCoD-SGD (Shen
et al. 2019), delayed averaging (Zhu et al. 2020); cited from memory, not re-read.

Not known: whether this holds on the real model; how to reconcile the weights cheaply (each side can compute the
other's step exactly once the late message has arrived, if the messages are exact; with quantised messages a
small drift remains); the Adam part.

## 7. Correction to 2.4 (23:20): the toy's sizes depend on its configuration

The full-size run (256 × 128, σ = 1e−5, `data/link_toy.md`) finished after 2.4 was written, and it does not give
the same sizes as the 128 × 64 run used there (bulk share of the base loss 0.52; nats with E_b = 0.017):

| case | 128 × 64 | 256 × 128 | measured |
|---|---|---|---|
| bulk 1 step late | +0.031 | +0.005 | +0.004 |
| bulk 2 steps late | +0.15 | +0.021 | +0.111 |
| bulk every 4th step, full step | +0.14 | +0.012 | +0.060 |
| every 2nd, 2 late, head-only | +0.044 | −0.005 | +0.070 |
| every 2nd, 1 late, full step | +0.075 | +0.011 | +0.042 |
| catch-up 2 on every 2nd (against the same without) | +0.037 | +0.015 | +0.052 |

So "within a factor of 2.5 with one scale" holds for one configuration only. What is robust across the
configurations run (two sizes, three noise levels, with and without drift, exact polar and NS5): the ordering
(late bulk worse with every step of delay; head late worse than bulk late; stale full steps worse than head-only
steps; a larger bulk step worse at once, a smaller one lower at once), with one exception: bulk every 2nd step and
two steps late with head-only steps is harmful in the small toy and in the real run but not in the large toy. The
ratio between two steps and one step of bulk delay is 4–6 in every configuration, against 28 measured. The toy
is evidence for the mechanism and for orderings, not a calibrated predictor; the predictions of section 5 that
quote toy ratios carry that uncertainty (a factor of several).

## 8. Outcome of the predictions of section 5 and of brief L7 (packs 5714258 and 5714281, 2026-12-26 night)

All ten runs: loss at 501 equal to the control, mismatch flags 0, no skipped or nan iterations. Gap to the
reference over 541–600; traces with `scripts/screen_trace.py`.

| id | run | measured | predicted | verdict |
|---|---|---|---|---|
| Q1 | whole message 1 step late | **+0.274** (+0.31 at 511–540, falling to +0.25) | toy-scaled +0.010 to +0.015; "head must be current" ≥ +0.05; literature: benign | the toy-scaled number is wrong by 20×; the head does have to be current |
| Q2 | whole message 2 steps late | **+0.790** | above G2 (+0.111) | yes, 7× G2 |
| Q3 | head 1 step late, bulk on time | **+0.077**, level | toy: 2–2.5× the bulk alone (+0.01) | direction right, size 8× too low |
| Q4 | bulk step × 0.5, no lag | **−0.033** (−0.035 → −0.031) | −0.013 from (c² − 1) E_b | sign right, size 2.6× off: the c² law with one E_b does not hold below 1 (E_b would be 0.044 here, 0.017 from c > 1) |
| Q5 | bulk 2 steps late, bulk step × 0.5 | **+0.032**, still rising slowly | +0.04 to +0.06 | better than predicted against the reference; against Q4 (the same step without lag) the two-step lag still costs +0.065, i.e. 0.6× its cost at the full step |
| R1 | own gradient, other's part 1 late | **−0.006**, level | H15: below +0.01 | holds |
| R2 | 2 late | **−0.004**, level | H15 | holds |
| R3 | 4 late | **+0.004**, level | H16: slow growth | holds |
| R4 | 8 late | **+0.020**, level | H16 | holds |
| R5 | own gradient, never corrected | **+0.064**, rising (+0.071 at 591–600) | H16: larger than with the correction | holds |

What this settles and what it does not:

1. **The signal of the head directions must not be late.** One step of delay in the top 5% alone costs +0.077;
   with the bulk late as well, +0.274. The two are far from additive (+0.077 and +0.004 separately), so the bulk
   is only harmless one step late while the head is current. This is the relay picture of section 2.3 in sign,
   and the reason the head has to be closed at once. In size the toy was wrong by an order of magnitude in the
   safe direction for nobody: section 7's warning applies.
2. **"Own gradient now" removes the problem instead of managing it.** With the step on the datacenter's own
   gradient the loop of every direction is closed with zero delay, and the exchange can be 1–4 steps late at no
   measurable cost (−0.006 to +0.004), 8 steps at +0.020. Compare the same lateness of the gradient itself:
   +0.274 and +0.790. The late correction is needed: never corrected is +0.064 and rising. Negative values are
   not gains (half of the applied sum is exact instead of quantised, and the dip of 2.1).
3. **The step-size law needs repair.** (c² − 1) E_b fits c = 1.5, 2, 4 with E_b = 0.017 and fails at c = 0.5.
   A reading that fits both sides is not available yet; the head-only runs (bulk steps removed entirely on half
   of the steps) dip by 0.01 at most, less than Q4, so "less bulk step lowers the loss at once" is not one law
   either.
4. Still not explained: why the bulk one step late is free while the head is current (+0.004), and costly two
   steps late (+0.111).

Limit of R1–R5: one weight set, datacenter A's view. The two-weight-set emulation (`own2:<d>`, brief L8) is built
and unit-tested; screens S1–S5 pending.

## 9. A candidate for the unexplained cliff: the loop margin of a direction that responds linearly (2026-12-26)

Source: the offline replay (`OFFLINE_replay.md`, sub-agent; tables `data/offline_replay_*.md`). Its main findings:

- **Open-loop error does not explain the delay results.** Replaying the recorded gradients of 5553596 through the
  link variants (weights not responding), the low-frequency update-error power of the bulk two steps late is 2.0–2.4×
  that of one step late (measured loss ratio 28), and the head late or the whole message late come out *smaller*
  than the bulk one step late (measured 19× and 69× larger). The project's error-power model gives +0.0036 for the
  bulk one step late (measured +0.004: it costs what an outside error of its size costs, no delay penalty) and
  +0.0032 for two steps (measured +0.111). So the cost of a late signal is a closed-loop effect, as section 1 says,
  and cannot be read from the size of the error it makes.
- **For the own-gradient family the open-loop metric does work**: the gaps of own:1/2/4/8 lie on one line in the
  error power X (gap = −0.0136 + 0.0173 X, residuals ≤ 0.0006; two parameters, four points). Consistent with
  section 6: there only noise is late, and noise is an outside error.
- The bulk's own statistics point the other way from the cliff: cos(bulk_t, bulk_{t−1}) = −0.22 (signal −0.50),
  cos(bulk_t, bulk_{t−2}) = +0.18 (signal +0.42): the two-step-old bulk is the better estimate of the current one.

**Hypothesis (linear loop margin).** For one direction whose update responds *linearly* to its momentum input with
normalised gain k (THEORY.md C4's k: the boundary-layer gain, stable for k < 1.345 without delay), the largest
stable gain under Megatron's Nesterov filter with the gradient d steps late is
(`scripts/offline_replay_loop_margin.py`, a calculation, no data):

| delay d | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| largest stable k | 1.345 | 0.1875 | 0.0441 | 0.0239 | 0.0164 |
| period of the marginal mode (steps) | 2 | 13 | 29 | 41 | 50 |

Growth per step at d = 2: k = 0.05: 1.004; k = 0.1: 1.038; at d = 1: k = 0.1: 0.981 (stable), k = 0.3: 1.047.
A direction with k between about 0.08 and 0.19 is stable one step late and blows up within 20–40 steps two
steps late: a threshold, unlike the relay's smooth growth. Head directions are saturated (relay, effective gain
far above 1.345), so any delay costs them; that fits Q3. Whether the bulk's gain is in that window is not
measured. Rough size from the polar factor's sensitivity: k ≈ (1 − μ) hη / (σ_i + σ_j) with the bulk singular
values of N at the random-matrix scale 0.174 σ_g √m ≈ 5.6 σ_g (m = 1024) gives k ≈ 0.0045 ρ, i.e. 0.045–0.18 for
ρ = hη/σ_g = 10–40 (the monitor's deep-bin values are 5–12). The right order of magnitude, nothing more.

**Predictions (pack U, written before the runs).** The bulk step factor c multiplies k.

| id | run | if the bulk is linear with k in 0.08–0.19 | if the cost scales smoothly with c (relay toy, Q5) |
|---|---|---|---|
| U1 | no lag, bulk step × 0.25 | (baseline for U2, U3) | (baseline) |
| U2 | bulk 2 steps late, × 0.25 | k → 0.02–0.05: stable; U2 − U1 below +0.005 | U2 − U1 ≈ 0.25–0.3 × 0.111 = +0.03 (Q5 − Q4 at × 0.5: +0.065) |
| U3 | bulk 3 steps late, × 0.25 | k up to 0.05 against the edge 0.024: partly unstable; U3 − U1 clearly above U2 − U1 | grows with the delay as well; not discriminating alone |
| U4 | no lag, bulk step × 2 | (baseline for U5; (c² − 1) E_b says +0.05) | (baseline) |
| U5 | bulk 1 step late, × 2 | k → 0.16–0.38, over the edge 0.19 for part: U5 − U4 ≥ +0.03 | U5 − U4 ≈ 2 × 0.004 = +0.008 |

## 10. Two weight sets: what the own-gradient scheme really costs (pack S 5717607, R2-fast8 5717657; 2026-12-26)

One weight set, long horizon (`R2-fast8`, own:2, 8 nodes, steps 501–944, against the 2-node reference; 40-step
blocks): −0.002, −0.004, −0.004, −0.002, −0.002, 0.000, +0.001, 0.000, +0.001, +0.001, +0.002 (901–940). Level
within ±0.004 over 444 steps (the reference itself ends +0.0023 above the control).

Two weight sets (`own2:<d>`, each datacenter its own Muon weights; logged loss = mean of the two; 541–600):

| id | other's part | weights averaged | gap | 10-step blocks 541 → 591 | distance between the weight sets, in steps of movement |
|---|---|---|---|---|---|
| S1 | 1 step late | never | +0.0069 | +0.002 … +0.010, rising | 0.95 after one step, 2.2 at 25, 3.9 at 100, still growing |
| S2 | 2 late | never | +0.0126 | +0.010 … +0.016 | 1.6 after two steps, 2.8 at 25, 4.4 at 100 |
| S3 | 2 late | every 25 steps | +0.0109 | +0.010 … +0.014 | back to 2.3 within 10 steps of an averaging, 2.8–3.2 before the next |
| S4 | 4 late | every 25 | +0.0264 | +0.026 … +0.035 | 4.4–5.0 |
| S5 | 8 late | every 25 | +0.0460 | +0.030 … +0.065 | 7.8–8.2 |

Reading:

1. **The one-weight-set emulation was optimistic.** With two weight sets the scheme costs +0.007 (1 late) and
   +0.011 to +0.013 (2 late) in 100 steps and is rising by about +0.001 per 10 steps, against −0.006 / −0.004
   and level with one weight set. Still 20–60× below a late gradient (+0.274 / +0.790), but above the earlier
   operating point "head before the step, bulk during the next step" (+0.004, level, one weight set by
   construction).
2. **Where the distance comes from.** After a single step the two datacenters are already 0.95 of a step apart:
   Muon's update from one half batch and from the other differ almost as much as two unrelated updates
   (cos ≈ 0.55; the update noise d_noise is 0.52 of |O| for the full batch). The distance then settles near d
   steps' worth plus a slow growth. Averaging every 25 steps removes the slow part for ~10 steps and changes
   the loss little (S3 against S2), so the cost in this window is mostly the structural part: each datacenter
   sits about d/2 steps of noise away from the common point when it computes its gradient.
3. **Why the difference grows slowly without averaging** (derived): once the own gradient x_s is swapped for the
   mean, the difference of the two momenta contains only the last d steps of a_s − b_s. The restoring force on
   the difference of the weights therefore has the weight of d recent steps (0.0975 for d = 1) instead of the
   whole momentum (1): about a tenth of the normal loop gain.
4. **Consensus forced every step makes it worse (toy only;** `scripts/two_replica_pc_toy.py`,
   `data/two_replica_pc_toy.txt`, `data/two_replica_davg_toy.txt`). Replacing the provisional step by the
   consensus step when the other's gradient arrives (predictor–corrector on the weights) bounds the distance and
   costs 2–25× the synchronous loss; replacing it by the mean of the two provisional steps costs 1.5–20×;
   leaving the weights alone costs 0.9–1.4× at d ≤ 2. Undoing a step after its gradient response has been seen
   breaks the feedback the scheme was built on. Not built.

Open: whether the rise of S1–S3 levels off (S1-fast8, S3-fast8: 444 steps, two weight sets), and whether a
cheaper noise in the provisional step (e.g. the provisional step restricted to the head directions, the bulk
waiting for the mean as in the earlier design) keeps the zero-delay loop where it is needed and avoids the
0.95-step separation where it is not.

## 11. Outcome of pack U (5717871): the loop-margin hypothesis of section 9 is rejected

All five clean (loss at 501 = control, flags 0). Gap to the reference, 10-step blocks:

| id | run | 541–600 | blocks 511 → 591 |
|---|---|---|---|
| U1 | no lag, bulk step × 0.25 | −0.030 | −0.027 −0.033 −0.035 −0.035 −0.033 −0.032 −0.029 −0.027 −0.024 |
| U2 | bulk 2 late, × 0.25 | +0.007 | −0.008 −0.009 −0.007 −0.003 +0.002 +0.005 +0.009 +0.012 +0.015 |
| U3 | bulk 3 late, × 0.25 | +0.031 | 0.000 +0.002 +0.009 +0.018 +0.025 +0.030 +0.035 +0.038 +0.042 |
| U4 | no lag, × 2 | +0.093 | +0.125 +0.126 +0.119 +0.113 +0.105 +0.099 +0.087 +0.079 +0.075 |
| U5 | bulk 1 late, × 2 | +0.088 | +0.131 +0.124 +0.114 +0.107 +0.099 +0.092 +0.083 +0.076 +0.072 |

- **U2 − U1 = +0.036 to +0.039** (saturating by step 580), where the hypothesis needed < +0.005. The cost of the
  two-step lag falls smoothly with the bulk step: +0.111 at × 1 (G2), +0.065 at × 0.5 (Q5 − Q4), +0.037 at × 0.25,
  about ∝ c^0.8. No threshold.
- **U5 − U4 = −0.005** (within ±0.007), where the hypothesis needed ≥ +0.03: the bulk one step late is free also
  at twice the bulk step.
- U3 − U1 = +0.065: three steps late costs 1.7× two steps late at the same step.

So the cost of a late bulk is: nothing at one step whatever the bulk's step size, and from two steps on an
amount that grows with the delay and roughly in proportion to the bulk's step. A stability threshold does not
produce that pattern, and neither does the relay toy (which charges the first step of delay too). **The
one-step exemption is still unexplained**; two candidate explanations have now been tested and rejected (toy
relay scaling: section 8; linear loop margin: this section).

**The step-size law, corrected.** For the bulk step scaled on *every* step, the gap in the first 20–40 steps
follows (c² − 1) E_b with one constant over a factor 8 in c: c = 0.25: −0.033 to −0.035 → E_b 0.035–0.037;
c = 0.5 (Q4): −0.033 to −0.035 → 0.044–0.047; c = 2: +0.125 → 0.042. So E_b ≈ 0.035–0.047 nats. Section 2.1's
value 0.017 came from runs that take the scaled step on every 2nd or 4th step only, and its statement
"independent of how often the step is taken" is wrong: taken every step, the same factor costs about twice as
much. Section 8's "the c² law fails below 1" is withdrawn with it: Q4 fits the every-step constant. After the
first 40 steps the gaps move back toward zero from both sides (U1 rising, U4 falling), which the law does not
describe.

### 10.1 The two-weight-set runs over 444 steps (S1-fast8 5718265, S3-fast8 5718307; 8 nodes, steps 501–950)

Gap to the 2-node reference, 40-step blocks from 501:

| run | 501 | 541 | 581 | 621 | 661 | 701 | 741 | 781 | 821 | 861 | 901 | 941 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| own2:1, never averaged | +0.004 | +0.006 | +0.011 | +0.015 | +0.019 | +0.022 | +0.024 | +0.025 | +0.026 | +0.027 | +0.028 | +0.029 |
| own2:2, averaged every 25 | +0.009 | +0.009 | +0.014 | +0.016 | +0.020 | +0.021 | +0.023 | +0.025 | +0.024 | +0.026 | +0.026 | +0.028 |
| own:2, one weight set | −0.002 | −0.004 | −0.004 | −0.002 | −0.002 | 0.000 | +0.001 | 0.000 | +0.001 | +0.001 | +0.002 | +0.003 |

The rise of the 100-step screens does level off, at about +0.027 to +0.029 by step 940 (the reference's own gap to
the control there is +0.002). At the control's slope of 0.04–0.05 per 100 steps that is 55–70 steps of training,
ten times the codec's own cost. So "own gradient for everything" is a working fallback when nothing can cross
before the step, not the operating point. Averaging every 25 steps with the other's part two steps late ends
where never averaging with one step late ends: the averaging is not the lever. The lever tested next is to use
the own gradient only where it is clean (brief L9) and the long-run cost of the earlier operating point (bulk one
step late, `G1-fast8`) for comparison.

### 10.2 The earlier operating point over 444 steps (G1-fast8 5718734: head on time, bulk one step late)

Gap to the reference, 40-step blocks 501 → 941: +0.005 +0.005 +0.004 +0.004 +0.004 +0.004 +0.005 +0.004 +0.004
+0.004 +0.004 +0.004. Constant at +0.004 through step 950 (the 100-step screen G1 gave +0.0041). This is the
baseline: one weight set by construction, the head exchanged before the step, the bulk during the next step's
compute. Against it, own gradient for everything with two weight sets ends at +0.028.

## 12. Own gradient for the head only (pack V 5718935; brief L9)

All five clean. Gap to the reference over 541–600; "heads differ" = |H(a) − H(b)| / |H(ĝ)| (mean over the run).

| id | head (own gradient, now) | everything else | weight sets | gap | blocks 541 → 591 | distance between weight sets | heads differ |
|---|---|---|---|---|---|---|---|
| V1 | top 5% | mean, 1 step late | one | **+0.0038** | +0.005 +0.004 +0.004 +0.003 +0.003 +0.004 | – | 0.58 |
| V2 | top 5% | 1 late | two | **+0.0096** | +0.010 +0.010 +0.010 +0.009 +0.009 +0.011 | 2.0 steps, growing | 2.0 |
| V3 | top 25% | 1 late | two | **+0.0040** | +0.002 +0.003 +0.004 +0.003 +0.005 +0.007 | 3.2 steps, growing | 2.4 |
| V4 | top 5% | 2 late | two | **+0.095** | +0.111 falling to +0.082 | 2.2 steps | 1.9 |
| V5 | top 25% | 2 late | two | **+0.018** | +0.017 … +0.019, level | 3.3 steps | 2.4 |

1. **H19 holds.** The whole decoded mean one step late costs +0.274; adding the own gradient's head now brings it
   to +0.004, the level of "bulk one step late with the head exchanged on time" (G1). So the head's loop can be
   closed by the own gradient instead of by a message before the step: nothing has to cross the link before the
   step.
2. **H20 holds narrowly, and its premise was wrong.** With two weight sets and a 5% head the gap is +0.0096 and
   level in the window (own gradient for everything: +0.007 and rising to +0.028). But the two datacenters' heads
   do not "nearly agree": with one weight set they differ by 0.58 of the mean head (noise share ≈ 8.5% of the
   energy, as known), with two weight sets by 2.0. A ratio of 2 means the two own heads are about opposite and
   the mean is small against them: the two datacenters hop out of phase in the head directions, each on its own
   side of the valley. The scheme works anyway, because each closes its own loop.
3. **H21 holds: the cliff at two steps is a matter of which directions get fresh feedback.** With everything
   outside the head two steps late, a 5% head costs +0.095 (the bulk two late was +0.111), a 25% head +0.018.
   So the directions between 5% and 25% of the ranks are the ones that tolerate one step of delay but not two,
   and the 75% below them tolerate two. Read together with pack U (the cost of a late part falls smoothly with
   its step size), this is a graded picture, not a head/bulk dichotomy: the tolerable delay of a direction falls
   with its rank (curvature), about 0 steps for the top 5%, 1 step down to 25%, 2 or more below. The split at 5%
   was the place where "one step late" happens to work. This is the curvature ordering of section 1; why the
   5–25% band's limit lies exactly between one and two steps is not derived.
4. A larger head costs more own-gradient noise in the step: the distance between the weight sets grows from 2.0
   to 3.2 steps of movement, and V3's gap is rising slowly within the window.

Long runs queued: V3-fast8 and V2-fast8 (444 steps, two weight sets).

### 12.1 Is the graded tolerance just curvature? A check against the per-bin measurements (no new runs)

From `analysis/2026-12-14-perbin-snr` table 1 at step 500: ρ_m = hη/σ per rank bin is 45.9 (rank 1), 22.4 (2–5%),
20.1 (5–10%), 16.0 (10–25%), 12.3 (25–50%), 7.7 (50–100%); the signal's energy share per bin (∝ Σ h² in the hop
state) gives per-direction curvatures in the ratio 29 : 0.49 : 0.19 : 0.075 : 0.030 : 0.012 and curvature sums
Σ h per band of about 61% (top 5%), 23% (5–25%), 15% (below 25%) (the 1–2% bin interpolated).

If every direction were an independent relay (section 2.3: cost ∝ h · [Φ(d) − Φ(0)], Φ = 0.43, 5.3, 21.5), the
costs would be additive over bands and proportional to these sums. Scaled to the whole message one step late
(+0.274), that law gives: head one late +0.17 (measured +0.077), whole message two late +1.17 (+0.790), bulk two
late +0.45 (+0.111), tail below 25% two late +0.17 (V5: +0.018, with the middle band from the own gradient), bulk
one late +0.105 (+0.004). It overestimates more the lower the band (2×, 4×, 10×, 26×), and the measured costs are
not additive (head late +0.077 and bulk late +0.004 separately, +0.274 together). So the tolerance to delay is
graded by rank but **not** in proportion to curvature, and the bands interact: a late bulk is harmless only
while the head is current. A candidate for the interaction, untested: the update is the polar factor of the
whole matrix, so stale head information turns the bulk's step partly into the head's high-curvature directions
(the 1/(σ_i + σ_j) sensitivity acts on the pairs that mix a head and a bulk direction), while stale bulk
information with a current head stays inside the low-curvature subspace. Brief L10 measures the tail's tolerance
directly; a test of the interaction would be the cost of a late bulk as a function of how late the head is.

## 13. What the logged loss measures with two weight sets (2026-12-26, 13:10) — correction to 10.1

`V3-fast8` (5719452; 25% head from the own gradient, the rest one step late, two weight sets, never averaged):
gap to the reference in 40-step blocks +0.001, +0.003, +0.007, +0.010, +0.014, +0.017, +0.021, +0.024, +0.026,
+0.029, +0.030 (901–940). No better than own gradient for everything (+0.028).

But with two weight sets the logged training loss is the mean of the two datacenters' losses at their own
weights, not the loss of a model. `S3-fast8` averages the weights every 25 steps, so the step right after an
averaging is evaluated at the averaged weights, on the same batch as the reference:

| step | 527 | 577 | 627 | 677 | 727 | 777 | 827 | 877 | 927 |
|---|---|---|---|---|---|---|---|---|---|
| gap at the averaged weights | −0.025 | −0.017 | −0.011 | −0.005 | −0.001 | +0.003 | +0.004 | +0.006 | +0.008 |
| gap of the 10 steps before (own weights) | +0.014 | +0.012 | +0.015 | +0.022 | +0.024 | +0.025 | +0.027 | +0.026 | +0.028 |

(own2:2; the same at 527 in the 100-step screens: −0.025 / −0.028 / −0.029 for the other's part 2 / 4 / 8 late.)

1. The averaged weights are 0.02–0.04 better than either datacenter's own. Each datacenter sits about 1.7 steps
   of its own noise away from the mean, and in the head directions the two hop out of phase (section 12), so the
   mean has neither. After an averaging the two are back to their usual distance within about 5 steps.
2. The averaged weights start 0.025 *below* the reference and lose 0.033 against it over 400 steps, still
   worsening at the end by about +0.004 per 100 steps. The first number is not a gain in training (the reference
   is evaluated with its hop, the average without); the second is the real cost: progress is slower with two
   weight sets.
3. So 10.1's "+0.027 to +0.029, ten times the codec's cost" describes each datacenter's own weights. For the
   model one would keep (the average) the cost at step 927 is +0.008 and its trend is the open point. The
   never-averaged runs (S1, V2, V3) cannot show the averaged weights at all.

Queued to measure the averaged weights without disturbing the run much (averaging every 50 steps as a probe;
`-fast8`, 444 steps): V6 = 5% own head + rest one late, V7 = 25% own head, V8 = own gradient for everything, one
late. A cleaner probe would evaluate the mean of the two weight sets without replacing them (not built).

## 14. Why exactly one step of lateness is free: it is not a delay (2026-12-26, 14:10) — **derived, and confirmed by an earlier measurement**

**Identity.** Megatron's Nesterov Muon forms M_n = μ M_{n−1} + (1 − μ) G_n and N_n = μ M_n + (1 − μ) G_n. If a part
of the gradient reaches the optimizer one step late (Ĝ_n = G_{n−1} for that part), then for that part
M̂_n = M_{n−1} and

    N̂_n = μ M_{n−1} + (1 − μ) G_{n−1} = N_{n−1} = M_n + (1 − μ)(G_{n−1} − G_n).

M_n is the *on-time heavy-ball* momentum. So a part that is one step late is not delayed in the loop: it runs on
on-time heavy-ball momentum, plus a small term in which Nesterov's fresh gradient is the previous one instead of
the current one. Nesterov's input looks one step ahead; one step of lateness uses up exactly that look-ahead.
Two steps late is N_{n−2} = M_{n−1} + (1 − μ)(G_{n−2} − G_{n−1}): heavy-ball momentum that is itself one step old.
The first step of lateness changes the *form* of the momentum; only from the second step on is the feedback
late. That is the cliff.

**Confirmation without any link.** `MUON_SPECTRAL=nesthead:0.05` (analysis/2026-12-22-wan-link-model, brief S3;
runs 5709224 / 5709274, 24 Dec, no codec, against the control) removes Nesterov's fresh term outside the top 5%
of directions, i.e. heavy ball for the bulk, on time. Measured: **+0.0043 ± 0.0003**, level. The bulk one step
late with the head on time: **+0.0041 ± 0.0003** (G1), +0.004 flat over 444 steps (G1-fast8), +0.0038 (V1, head from
the own gradient). Same number, from an experiment that has no lateness in it. So the +0.004 of the operating
point is the price of heavy ball instead of Nesterov for the bulk, and it cannot be removed by anything on the
link. (`nesthead:0`, heavy ball everywhere: +0.0064.)

**Why the head cannot be even one step late.** For a hopping direction the gradient alternates, G_n = A(−1)^n.
Then M_n = A(−1)^n (1 − μ)/(1 + μ) and

    N̂_n = N_{n−1} = −A(−1)^n (1 − μ)(1 + 2μ)/(1 + μ) = −0.0744 · A(−1)^n = −H(−1) · G_n.

On time the Muon input of such a direction is +0.0744 G_n; one step late it is exactly the same size with the
opposite sign. Where the period-2 part decides the direction of the step (the hopping head), the step then goes
with the hop instead of against it. Heavy ball on time would be harmless there too (+0.0064 − 0.0043 = +0.002 for
the head); it is the sign flip of the stale fresh term that costs (+0.077 head alone, +0.274 with the bulk). In
the bulk the same flipped term is there but does not decide the step, which is why the open-loop replay saw a
large alternating error for the bulk one step late (§9) and the training did not care.

**What this replaces.** Section 3's open question, the relay scaling of 2.3 for the first step, and the "graded
tolerance" of section 12 point 3, which pack W corrects:

| id | head 5% own, middle band 1 late, tail | gap 541–600 |
|---|---|---|
| V1 | no later tail (everything 1 late) | +0.004 |
| W1 | from 25%, 2 late | +0.031 |
| W2 | from 25%, 4 late | +0.089 |
| W3 | from 10%, 2 late | +0.064 |
| W4 | from 50%, 4 late | +0.027 |
| W5 | from 50%, 8 late | +0.024 |

(pack 5720225, one weight set, all clean; with everything outside the head 2 late: +0.095 to +0.111.) H22 and
H23 fail: no band takes a second step for free. Two steps late costs about +0.03 for each of the bands 5–10%,
10–25% and 25–100%; four steps for the lower 75% costs +0.089; the bottom half saturates near +0.025 at four and
eight steps. So there is one free step for everything outside the head, for the reason above, and beyond it a
real delay cost in every band. The cost of that real delay (smooth in the step size, pack U; growing with the
delay; saturating for the deep tail) is characterised but not derived.

**Consequences for the design.**
1. The operating point is fixed by the optimizer, not by the link: the head needs its fresh term on time (from a
   message before the step, or from the own gradient), everything else may use the whole compute time of the next
   step, at the price of heavy ball for it (+0.004).
2. A link too slow to deliver everything within one step cannot be helped by later deadlines for low ranks at
   small cost (+0.03 per band and step); it needs fewer bits within the one-step window, or the fallback of
   stepping on the own gradient.
3. The same identity says what a *two*-step budget would need: an optimizer whose input for the late part looks
   two steps ahead. Not tested.

### 13.1 The averaged weights of the hybrid (V6-fast8 5720378: 5% own head, rest one late, two weight sets, averaging every 50 steps as a probe)

| step after averaging | 552 | 602 | 652 | 702 | 752 | 802 | 852 | 902 |
|---|---|---|---|---|---|---|---|---|
| gap at the averaged weights | +0.004 | +0.002 | +0.005 | +0.008 | +0.011 | +0.008 | +0.011 | +0.012 |
| gap of the 10 steps before (own weights) | +0.010 | +0.011 | +0.012 | +0.015 | +0.019 | +0.018 | +0.020 | +0.020 |

Single steps, so ±0.003 each. The averaged model starts at the baseline's level (+0.004, the heavy-ball price of
§14) and drifts to about +0.012 by step 900, roughly +0.002 per 100 steps; each datacenter's own weights are
about 0.008 worse. Without the −0.025 start of own-gradient-for-everything (there the bulk's own noise is what
the average removes; here the bulk is common). So "nothing before the step" with two real weight sets costs, by
step 900, about +0.008 more than exchanging the head before the step (+0.004 flat), and that difference is still
growing slowly.

### 14.1 Pack X (5720811): the rest of the rank-deadline table

Head 5% from the own gradient, middle band one step late, tail later. Gap to the reference over 541–600.

| tail from | 2 late | 4 late | 8 late |
|---|---|---|---|
| 10% | +0.064 (W3) | +0.215 (X2) | – |
| 25% | +0.031 (W1); two weight sets +0.045 (X3) | +0.089 (W2); two weight sets +0.107 (X4) | +0.117, rising to +0.133 (X1) |
| 50% | – | +0.027 (W4) | +0.024 (W5); two weight sets +0.031 (X5) |

The cost of a late tail grows fast with how much of the ranks it holds and with its lateness, except for the
bottom half, which costs about +0.025 whether four or eight steps late. Two weight sets add about +0.01 on top
(the hybrid's own cost, §12). Without extrapolation (brief L12) only the bottom half has a usable deadline
beyond one step, and at a price six times that of the one-step window.

### 13.2 The averaged weights with a 25% own head (V7-fast8 5720814; averaging every 50 steps as a probe)

| step after averaging | 552 | 602 | 652 | 702 | 752 | 802 | 852 | 902 |
|---|---|---|---|---|---|---|---|---|
| gap at the averaged weights | −0.013 | −0.008 | −0.002 | +0.004 | +0.008 | +0.008 | +0.013 | +0.014 |
| gap of the 10 steps before (own weights) | +0.002 | +0.009 | +0.013 | +0.023 | +0.024 | +0.025 | +0.028 | +0.028 |

Loss of the averaged model against the reference over 350 steps: +0.027 with a 25% own head, +0.008 with a 5% own
head (13.1), +0.033 over 400 steps with the own gradient for everything (13). The more of the step comes from
the own gradient, the more progress is lost; the early advantage of the average (−0.013 here, −0.025 for
everything, none for 5%) is the own noise that averaging removes, not progress. The 5% head is the right size
for the own-gradient part.

## 15. Timing of the Adam part (brief L11; pack Z 5720975, pack Y pending)

The Adam part is the tied embedding / output matrix, a third of the traffic. Muon side plain B:1.4 + EF unless
noted; one weight set; gap to the reference over 541–600; all clean.

| id | Adam part | Muon side | gap | blocks 541 → 591 |
|---|---|---|---|---|
| Z3 | 1-bit scheme (S + EF), mean 1 step late | plain | **+0.0001** | level at 0.000 |
| Z1 | lossless, mean 4 steps late | plain | **+0.0050** | +0.005, level |
| Z2 | 1-bit scheme, own gradient now, swapped after 2 | plain | +0.0089 | +0.005 rising to +0.012 |
| Z5 | lossless, mean 1 late | head from own gradient, rest 1 late (`ownhead:1`) | **+0.0072** | +0.008 falling to +0.006 |
| Z4 | lossless, own now, swapped after 1 | `ownhead:1` | +0.0129 | +0.010 rising to +0.016 |

1. The Adam part is tolerant of lateness in a way the Muon matrices are not: one step late costs nothing with
   the 1-bit scheme, and four steps late +0.005. Adam has no hop and no look-ahead to lose; its per-coordinate
   normalisation makes a late gradient a small change.
2. The own gradient is the wrong tool for the Adam part: it is worse than simply being late, and rising (the own
   half batch is noisy there, and the embedding rows are sparse in a batch).
3. The whole system with nothing crossing before the step (Muon head from the own gradient, everything else of
   Muon one step late, the Adam part one step late): +0.007 in 100 steps with one weight set.

### 14.2 A test of the identity, written before the run (pack H4–H8)

If the bulk already runs on heavy ball (`MUON_SPECTRAL=nesthead:0.05`: Nesterov's fresh term only in the top 5%),
its Muon input is M_n, and a bulk one step late gives M_{n−1}: there is no look-ahead to use up. §14 then predicts:

| id | optimizer | link | prediction |
|---|---|---|---|
| H4 | heavy ball for the bulk | codec on time | the heavy-ball price, about +0.004 (5709224 without codec: +0.0043 against the control) |
| H5 | heavy ball for the bulk | bulk 1 late | a real delay of one step: near the Nesterov runs' two-step cost (+0.11), far above G1's +0.004 |
| H8 | heavy ball for the bulk | bulk 2 late | a real delay of two steps: above H5 (three late under Nesterov is not measured at full step; +0.065 at a quarter step) |
| H6 | heavy ball for the bulk | bulk 1 late, extrapolated κ = 1 | back near H4 (momentum extrapolated one step), plus noise |
| H7 | heavy ball for the bulk | bulk 2 late, κ = 2 | back near H4, with more noise |

If H5 comes out near +0.004, the identity is not the reason for the free step and §14 is wrong.

## 16. Parity: a hopping head may be exactly two steps late (prediction written before pack K)

§14 applied to a late head. With the head d steps late its Muon input is N_{n−d}. For the period-2 part
G_n = A(−1)^n of a hopping direction, N_k = H(−1) A (−1)^k, so N_{n−d} = (−1)^d · N_n: wrong sign for odd d (the
+0.077 of the head one step late), and for even d **exactly the on-time input**. What an even lateness does delay
is the slow part of the head directions, and the head's signal is almost all period-2 (lag-1 signal cosine
−0.82, rank 1 flips on 99–100% of the steps; signal-consistency §5: "zero persistence" in the top bins).

Predictions for the existing `headlag:<d>` mode (head d late, bulk on time, one weight set, no own gradient):

| id | head | lateness | prediction |
|---|---|---|---|
| K1 | top 5% | 2 | far below the head one late (+0.077): near 0 to +0.02 |
| K2 | top 5% | 4 | as K1 if the hop's phase holds over four steps; worse if it slips |
| K3 | top 5% | 3 | wrong phase: as bad as or worse than one late |
| K4 | top 25% | 2 | worse than K1: the 5–25% band is only half period-2 (signal cosine at lag 2 about +0.4) and gets a real delay |
| K5 | top 1% | 2 | at most K1 |

If K1 holds, the design needs neither a message before the step nor the own gradient: head two steps late and
everything else one step late, both from the common decoded mean, one weight set, no divergence. That
combination (head 2 late with bulk 1 late) is not built yet; the measured non-additivity of head and bulk
lateness (§8) says it has to be tested, not assumed.

## 17. Extrapolating the late bulk (pack E 5720976; brief L12)

Late bulk applied as B_{n−d} + κ (B_{n−d} − B_{n−d−1}); head on time; one weight set; all clean.

| id | bulk late | κ | timing by the derivation | gap 541–600 | blocks 541 → 591 | without extrapolation |
|---|---|---|---|---|---|---|
| E1 | 1 | 1 | Nesterov's | +0.0070 | +0.005 rising to +0.011 | +0.0041 |
| E4 | 2 | 0.5 | between | +0.061 | +0.068 falling to +0.056 | +0.111 |
| E2 | 2 | 1 | heavy ball's | **+0.031** | level | +0.111 |
| E3 | 2 | 2 | Nesterov's | +0.029 | +0.020 rising to +0.038 | +0.111 |
| E5 | 3 | 2 | heavy ball's | +0.083 | level | not run at the full step (1.7× two late at a quarter step) |

- **H26 holds in direction, not in size.** The two-step-late bulk falls from +0.111 to +0.031 at the κ the
  derivation names for heavy-ball timing (κ = d − 1), and half of that κ gives about half of the gain. But the
  result stays +0.027 above the heavy-ball level (+0.004).
- **H27 fails.** Extrapolating a bulk that is only one step late makes it worse (+0.007 and rising, against
  +0.004): there was no delay to repair, only noise to add.
- **H28 holds:** too little leaves delay (E4), too much adds noise that grows (E3).

Why the size is off (derived, to be tested): the one-step difference of raw gradients is a very noisy estimate
of the slope. It multiplies the fresh term's batch noise by √5 at κ = 1 and the bulk's period-2 part by 3; by
the step-size law of §11 a tripled alternating fresh term is not free. The slope of the slow part is available
with far less noise from the momentum itself: for a steady slope s, M_k − M_{k−1} = s, with noise (1 − μ)σ = 0.05σ
instead of √2 σ, and almost no period-2 content (0.05 of it). So the extrapolation should be
B_{n−d} + κ_m (S_n − S_{n−1}) with S the momentum (EMA with μ) of the late pieces themselves; κ_m = d − 1 for
heavy-ball timing, d for Nesterov's. Brief L14.

## 18. What the measured costs mean in step time (`scripts/link_sim3.py`, `SIM3_report.md`; sub-agent, 35B timing model)

ρ = what the link carries in one no-link step time (13.05 s) divided by the traffic of one step (50.9 Gbit per
direction with the 1-bit Adam part): 40G: 10.3; 10G: 2.6; 2.5G: 0.64. Slowdown against no link / loss cost:

| link | everything before the step | head before the step, rest one late | nothing before the step (own head, two weight sets) | own gradient for everything |
|---|---|---|---|---|
| 40G steady | +10.0% / 0 | +0.8% / +0.004 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G steady | +39.1% / 0 | +2.7% / +0.004 | 0.0% / +0.012 | 0.0% / +0.02 |
| 10G ±60% with brownouts (assumed trace) | +60.5% / 0 | +11.7% / +0.004 | +8.7% / +0.012 | +2.4% / +0.02 |
| 10G, 60 s outage every 30 min | +43.7% / 0 | +6.1% / +0.004 (58 s stall) | +2.9% / +0.012 (52 s) | 0.0% / +0.02 (no stall) |
| 2.5G steady | +156% / 0 | +56.0% / +0.004 | +56.0% / +0.012 | +55.5% / +0.02 |

1. Above ρ = 1 only what must cross before the step costs time. The earlier operating point (head first) is
   already within 1–3% of no-link speed on backbone-like links; "nothing before the step" buys those 1–3% for
   about +0.008 of loss with two weight sets (or for nothing if §16's parity design holds, which needs no own
   gradient).
2. Below ρ = 1 lateness moves traffic but does not remove it: every policy runs at one message per link-limited
   step. Only fewer bits per step help there (a lower-rate codec, or the bulk on fewer steps).
3. Slipping parts beyond one step is never the best choice with the measured costs. The own-gradient fallback is
   what removes stalls in outages and brownouts.

The simulator's assumptions and limits are in `SIM3_report.md` (one direction, goodput = capacity, additive
costs, no cost memory, 0.8B costs applied to 35B timing).

### 17.1 Pack F (5721039): the raw-difference extrapolation at larger factors

| id | late piece | κ | gap 541–600 | without extrapolation |
|---|---|---|---|---|
| F1 | tail from 25%, 2 late | 1 | +0.022 | +0.031 (W1) |
| F2 | tail from 25%, 4 late | 3 | +0.083 | +0.089 (W2) |
| F3 | tail from 50%, 4 late | 3 | +0.064 | +0.027 (W4) |
| F4 | bulk 4 late | 3 | +0.137 | not run |
| F5 | bulk 3 late | 3 | +0.081 | κ = 2: +0.083 (E5) |

The raw difference does not scale: at κ = 3 its noise (√25 times the piece's batch noise) eats the gain, and for
the bottom half, which is mostly noise, it makes things worse than no extrapolation. This is what §17 expects of
a noisy slope and the reason for the momentum-slope version (brief L14).

### 16.1 Outcome of pack K (5721099): the parity prediction is wrong, and §14's paragraph on the head with it

All five clean. Head late, bulk on time, one weight set, gap to the reference over 541–600:

| id | head | late by | gap | predicted |
|---|---|---|---|---|
| Q3 | top 5% | 1 | +0.077 | – |
| K1 | top 5% | 2 | **+0.163** | near 0 to +0.02 |
| K3 | top 5% | 3 | +0.207 | as bad as one late or worse |
| K2 | top 5% | 4 | +0.224 | as K1 |
| K5 | top 1% | 2 | +0.037 | at most K1 |
| K4 | top 25% | 2 | +0.436 | worse than K1 |

There is no parity: the cost of a late head grows with every step (+0.077, +0.163, +0.207, +0.224), fastest at
first, and with the size of the head (1%: +0.037; 5%: +0.163; 25%: +0.436 at two steps).

What was wrong in the argument: §16, and the paragraph "Why the head cannot be even one step late" of §14, treat
the alternating gradient of a hopping direction as a given signal and ask what the optimizer's input looks like
when that signal arrives late. But the hop is made by the feedback loop itself. With the head's information d
steps late the loop does not keep its period-2 cycle and show it to the optimizer with a shifted phase; it
settles into a longer and larger cycle (the relay with delay of §2.3). The open-loop replay already showed that
an argument from the recorded signal mispredicts late signals (§9). So:

- **Stands (derived and confirmed):** the identity N_{n−1} = M_n + (1 − μ)(G_{n−1} − G_n), and with it the reason why
  everything outside the head may be one step late: such a part runs on on-time heavy ball, and heavy ball for
  the bulk costs +0.004 whether it comes from lateness (G1) or from the optimizer (`nesthead:0.05`).
- **Withdrawn:** the sign-flip derivation as the reason for the head's cost, and the corollary that an even
  lateness is harmless. What the measurements say about the head: heavy ball on time costs it only +0.002
  (`nesthead:0` against `nesthead:0.05`), i.e. it does not need Nesterov's extra weight on the fresh gradient; it
  needs the fresh gradient to be *in* the input at all. The head directions hop, their step is decided by
  feedback that is one step old at most, and every step of delay enlarges the cycle. This is the relay picture,
  right in sign and in its growth with the delay, not in size (§7).
- **Design:** the head needs zero-delay feedback, by a message before the step or from the own gradient. "Head
  two steps late, the rest one late" is dead; packs L and P (brief L13) are not run.

### 14.3 Outcome of pack H4–H8 (5721157): the identity's prediction holds

Heavy ball for the bulk (`nesthead:0.05`) with the codec; gap to the (Nesterov) reference over 541–600; all clean.

| id | bulk | gap | against H4 | predicted (§14.2) |
|---|---|---|---|---|
| H4 | on time | +0.0080, level | – | the heavy-ball price (about +0.004) |
| H5 | 1 step late | **+0.057** | +0.049 | a real delay: far above G1's +0.004, near the two-step cost under Nesterov (+0.11) |
| H8 | 2 steps late | +0.185 | +0.177 | above H5 |
| H6 | 1 late, extrapolated κ = 1 | +0.018 | +0.010 | back near H4, plus noise |
| H7 | 2 late, extrapolated κ = 2 | +0.091 | +0.083 | back near H4, with more noise |

With Nesterov the bulk one step late costs +0.004; with heavy ball for the bulk the same lateness costs +0.057,
fourteen times more, and two steps late +0.185. So the free step is Nesterov's look-ahead being used up, as the
identity says: take the look-ahead away in the optimizer and the first step of lateness is a real delay. The
sizes are about half of the Nesterov runs' costs one step further out (+0.111 two late, against +0.057 here),
so the leftover term (1 − μ)(G_{n−2} − G_{n−1}) is not negligible at that level. Extrapolating by one step repairs
the one-step case to within +0.010 of its control (H6); by two steps only half (H7), the raw difference's noise
again. H4 is +0.008 against the codec reference, where the uncoded pair gave +0.0043: heavy ball for the bulk and
the codec's error cost slightly more together than apart.

### 15.1 The whole system over 444 steps, one weight set (H1-fast8 5721785)

Muon: head from the own gradient, the rest one step late (`ownhead:1`). Adam part: 1-bit scheme (S + EF), one step
late. Nothing crosses before the step. Gap to the reference, 40-step blocks 501 → 941: +0.009 +0.008 +0.007 +0.008
+0.008 +0.008 +0.009 +0.009 +0.008 +0.009 +0.008 +0.009. Flat at +0.008 through step 950 (the Muon side alone
with the head on time: +0.004 flat, G1-fast8; the 100-step screen Z5 with a lossless Adam part: +0.007). One
weight set; the two-weight-set version with the averaging probe is H2-fast8 (queued).

### 17.2 Outcome of pack T (5721795): the momentum-slope extrapolation does nothing; §17's diagnosis was wrong

Late bulk applied as P_n + κ_m (S_n − S_{n−1}), S the momentum of the late pieces; head on time; all clean.

| id | bulk late | κ_m | gap 541–600 | predicted | raw difference | no extrapolation |
|---|---|---|---|---|---|---|
| T5 | 1 | 1 | +0.0043 | ≤ +0.004 | +0.0070 | +0.0041 |
| T1 | 2 | 1 | **+0.112** | < +0.015 | +0.031 | +0.111 |
| T2 | 2 | 2 | +0.117 | – | +0.029 | +0.111 |
| T3 | 3 | 2 | +0.254 | < +0.03 | +0.083 | – |
| T4 | 4 | 3 | +0.364 | < +0.03 | +0.137 (κ = 3) | – |

H31 and H32 fail completely: with the low-noise slope the result is that of no extrapolation at all (T1 = G2).
(As a by-product T3 and T4 give the unextrapolated cost of three and four steps of bulk lateness: about +0.25
and +0.36, since the correction is negligible.) H33 holds trivially.

What this says: the slow part's timing is not what a late bulk costs. The momentum's slope carries exactly the
slow part (and 5% of everything else), and restoring it changes nothing. What helped in pack E was the other
content of the raw one-step difference: the fast part, which the raw difference amplifies (the period-2 part by
1 + 2κ, with the right sign at two steps late). In control terms the raw difference is a derivative term, i.e.
phase lead at high frequency, and that is what a delayed loop lacks; the momentum slope is a low-passed
derivative with no lead where it matters. So the "real delay" cost of the bulk is a fast-loop effect, like the
head's, only weaker, and it can be bought back partly with lead at the price of noise (+0.031 at two steps at
best so far), not with a prediction of the slow drift. §17's claim that the raw difference was merely a noisy
estimate of the slope is withdrawn; so is "the slow part is on time again" as the mechanism.

Design consequence: no cheap multi-step budget for the Muon matrices. Beyond one step the options are the
own-gradient fallback (flat cost whatever the lateness up to 8 steps) or the lead-compensated late bulk at two
steps (+0.031). The remaining screens of brief L14 (R6–R10) are not run.

## 19. Results of the night of 26/27 December (packs and long runs queued on the 26th)

**Adam part, lossless, timing alone (pack Y 5721857; Muon side plain; 541–600):** mean one step late +0.0007; two
late +0.0021 (four late: +0.0050, Z1); own gradient now with the swap after 1 / after 4 / never: +0.0089 /
+0.0093 / +0.0101. The own gradient costs the Adam part about +0.009 whether it is corrected or not, so the
correction is not what is missing there: the half batch itself is (the embedding rows are sparse in a batch).
Lateness costs the Adam part about +0.001 per step.

**The Adam-part compressors over 500 steps (normal queue; steps 501–1000, Muon side as stated; gap of the last 100
steps and validation loss at step 1000; control 5566130: validation 2.4311, reference B:1.4 + EF 5598743: train
+0.0023, validation 2.4350):**

| run | Muon side | Adam part | train gap to the control, 901–1000 | validation at 1000 |
|---|---|---|---|---|
| 5712400 | exact | 4 bits (`Q:4:g128`) | +0.0005 | 2.4318 (+0.0007) |
| 5712401 | exact | 1 bit (`S` + EF) | −0.0013 | 2.4294 (−0.0017) |
| 5713394 (C2) | B:1.4 + EF | 1 bit (`S` + EF) | +0.0009 | 2.4321 (+0.0010) |

The 1-bit Adam part costs nothing measurable over 500 steps, on the training loss or on validation, alone or
together with the Muon codec (C2 is at the control's level and below the Muon codec alone; differences of this
size are not gains). The whole exchange is then about 1.0 Gbit per step and direction at 0.8B against 12.4 in
bf16.

**Whole system over 444 steps (8 nodes; gap to the reference, 40-step blocks 501 → 941):**

| run | Muon | Adam part | weight sets | blocks |
|---|---|---|---|---|
| H3-fast8 5721888 | head before the step, bulk one late | 1 bit, one late | one | +0.009 +0.008 +0.007 +0.008 +0.007 +0.007 +0.008 +0.008 +0.008 +0.008 +0.008 +0.008 |
| H1-fast8 5721785 | head from the own gradient, rest one late | 1 bit, one late | one | +0.009 +0.008 +0.007 +0.008 +0.008 +0.008 +0.009 +0.009 +0.008 +0.009 +0.008 +0.009 |
| H2-fast8 5721913 | as H1 | 1 bit, one late | two (own weights) | +0.014 +0.015 +0.015 +0.016 +0.018 +0.019 +0.021 +0.021 +0.022 +0.022 +0.022 +0.024 |
| H2-fast8, averaged weights (probe every 50 steps) | | | | 552: +0.010, 602: +0.008, 652: +0.011, 702: +0.013, 752: +0.013, 802: +0.013, 852: +0.016, 902: +0.016 |

With one weight set the whole system is flat at +0.008 whether the head is exchanged before the step or taken
from the own gradient. With two real weight sets the averaged model goes from +0.010 to +0.016 (each datacenter's
own weights +0.014 to +0.024): the second weight set costs +0.002 at first and +0.008 by step 900, still rising
slowly, as in §13.1.

**The rate-reducing mode over 444 steps (M1-fast8 5721953: bulk on every second step, one late, head-only steps
between; 0.79 bits):** −0.007, −0.005, +0.002, +0.011, +0.017, +0.022, +0.027, +0.031, +0.034, +0.036, +0.038
(901–940), still rising. The drift of the 100-step screen does not level off in 440 steps. The two-clock mode
`2:5:hold` of 22–24 December (0.77 bits, bulk on every second step on time, hold between) ended at +0.0040 over
901–1000; the head-only step with a late bulk is the worse way to halve the rate.
