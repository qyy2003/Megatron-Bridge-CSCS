# Experiment programme for the ICML 2027 paper (written 2026-12-24)

Budget: 300 node-h. Planned: 200. Reserve: 100 (failures, queue losses, a third round).
Deadlines: abstract 2027-01-14, paper 2027-01-22 (AoE). No new experiment after **2027-01-10**.
The queue is the bottleneck (the last full runs waited 44 h), so submit early and chain with `afterok`.

The paper's single claim: under Muon, gradient energy, training progress and the update's sensitivity
are anti-aligned across the spectrum; precision must follow the noise level, not the energy.
Each package below closes one weakness a reviewer would name.

## Packages

| ID | What it settles | Runs | node-h (est.) | Code change |
|---|---|---|---:|---|
| P1a | Sensitivity leg, measured in loss units: equal noise energy per spectral band | 7 × 500 steps, 0.8B | 19 | new scheme `N` |
| P1b | Progress leg: drop a band from the update | 3 × 500 steps, 0.8B | 8 | none |
| P2 | Seeds: 2 new model seeds, control + 3 codecs each | 8 runs, 0.8B | 29 | none |
| P3 | Horizon: steps 1,000 → 3,000 | 4 runs, 0.8B | 39 | none |
| P4 | External baselines in the same loop | 4 × 500 steps, 0.8B | 15 | new schemes `S`, `K`, `R` |
| P5 | Second scale: codecs on 9B | 3 × 500 steps, 9B | 55 | lean-memory mode |
| P6 | Two-clock map (k, head) and the failing settings at full length | 8 runs, 0.8B | 13 | head sizes 2, 10, 25, 50% |
| P7 | AdamW contrast: the three profiles under AdamW | 1 run + bench, 0.8B | 8 | trace mode for `ADAMSTAT` |
| P8 | Learning-rate decay probe | 1 run, 0.8B | 8 | none |
| P9 | Benches on existing data (rate law, noise through the polar factor) | login node / 1 short job | 6 | scripts only |
| | **Total** | | **200** | |

Estimates come from earlier jobs: 0.8B 2.6–3.6 node-h per 500 steps (2 nodes), 5 node-h per 1,000
uncoded steps; 9B 13.6 node-h per 500 steps (4 nodes); a 15-step smoke 0.28 node-h.

## Rounds

- **Round 1, submit at once (no code change):** brief A = P3, P2 (controls, codec runs chained), P1b,
  and the two full-length failing two-clock runs of P6.
- **Round 1b, after a patch (one worker):** brief B = P1a, P4, the rest of P6, plus two accounting
  additions that need no run of their own.
- **Round 2:** brief C = P5 (needs B's lean mode and per-bin log); brief D = P7, P8; brief E = P9.
- **Round 3:** decided after rounds 1–2 from the reserve. Candidates: a third seed, band noise on 9B,
  steps 3,000 → 5,000.

Every brief is self-contained for a fresh worker session. The rules in `CLAUDE.md` apply (Slurm
only, static checks and `SUBMIT=0` before every submission, smallest job first, hand back after
submitting, WORKLOG row per job). Common facts:

- 0.8B control: job 5566130 (`MODEL=0.8b MBS=2 MAX_STEPS=1000 EVAL_INTERVAL=500 SAVE_INTERVAL=500
  OPTIMIZER=muon-zero1 GLOBAL_DP=2 MUON_SPECTRAL=adapt:0:1 MAX_RESUBMITS=0 ./launch.sh train 2 1T`),
  validation 2.4311 at step 1,000. Codec reference: 5598743 (B:1.4 + EF). Two clocks: 5690936. Uniform
  + EF: 5690625. Commands and EXTRA overrides: `analysis/2026-12-09-xdc-gradient-codec/README.md`
  ("Runs") and `analysis/2026-12-22-codec-two-clock/README.md`.
- Judge every run by the **paired train-loss gap** against its control on the same batches
  (`analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py`), with Newey-West s.e. Validation
  compares only between runs with the same `MAX_STEPS` and evaluation history.
- Check in every run: gap exactly 0 at the first step, `mom_mismatch` 0, no skipped or nan iteration.
- Before anything: stage 0 as in WORKLOG §31 (checkpoints, traces and tokenized data still present;
  iopsstor OST state). If an input is missing, stop and report.

---

## Brief A: horizon, seeds, band drop (no code change)

Goal: three results from existing options. Budget 80 node-h worst case. New folder
`analysis/2026-12-24-horizon-seeds/`.

**A1 Horizon (P3).** Continue four runs from their own step-1,000 checkpoints to step 3,000, all with
`MAX_STEPS=3000`, the same `EVAL_INTERVAL` (500) and `SAVE_INTERVAL=500`, in new run directories:
- control, from 5566130's checkpoint 1,000;
- B:1.4 + EF, from 5598743's;
- B:1.4 + EF + `XDC_CODEC_CLOCK=2:5:hold`, from 5690936's;
- E:1.89 + EF, from 5690625's, to step 2,000 only (`MAX_STEPS=3000`, stop with the exit timer or
  `SAVE_STEPS`; say which).
The codec state is not checkpointed: the first step is exact. Check that the gap of each codec run at
its first step equals its own gap at step 1,000 of the earlier segment to the printed digits, or
explain the difference. If a checkpoint is gone, rerun that codec from step 500 to 3,000 instead and
say so. Report per 500 steps: paired gap, slope, bits, shadow e_O, f, and validation at 2,000 and
3,000. Question to answer: does each gap stay flat, saturate or grow?

**A2 Seeds (P2).** Two new model seeds (how a second seed was set: `grep -n -i "seed" WORKLOG.md`,
§14b). Per seed: a control 0 → 1,000 with the command of 5566130 (plus `GRADSTAT=norms
GRADSTAT_LAGS=1,2,4,8` if that combination runs with the monitor; if not, without it), then from
its step-500 checkpoint B:1.4 + EF, E:1.89 + EF and two clocks `2:5:hold` to 1,000, chained with
`DEPENDENCY=afterok`. Report, per seed and as mean ± range over the three seeds (the existing runs
are seed 0): the three paired gaps over 901–1,000, validation gaps, bits; and from the controls the
step at which the whole lag-1 cosine first turns negative, lag-1 and lag-2 at 401–500 and 901–1,000,
and the front (deepest bin with uphill ≥ 0.9) at 490 and 990.

**A3 Band drop (P1b).** From 5566130's step-500 checkpoint, 500 steps each, paired against 5566130:
- `MUON_SPECTRAL=damp:0.01:0` (no step along the top 1% of the directions; if a factor of 0 is not
  accepted use the smallest accepted value and report it);
- `MUON_SPECTRAL=top:0.5` (the bottom half of the directions dropped);
- `MUON_SPECTRAL=top:0.1`.
The control ran with the monitor `adapt:0:1`; verify with a 15-step smoke that a run without the
monitor reproduces the control's loss at steps 501–515 closely enough (report the largest
difference). Report the paired gap per 100 steps and validation at 1,000. Also run the two failing
two-clock settings at full length, `2:1:hold` and `4:5:hold` (501 → 1,000); stop a run by hand
(`scancel --signal=USR1`) once its 50-step mean gap exceeds +0.05 and report where.

Done when all jobs are submitted, each has its WORKLOG row, and the job IDs are handed back.

---

## Brief B: band noise, baselines, clock map (patch `xdc-codec`)

Goal: extend `patches/optional/xdc-codec` and `tests/test_xdc_codec.py`, then run P1a, P4 and the
rest of P6. Budget 55 node-h worst case. New folder `analysis/2026-12-24-band-noise-baselines/`.
Read first: "What the emulation does" in `analysis/2026-12-09-xdc-gradient-codec/README.md`.

**B1 Scheme `N:<group>:<lambda>` (band noise, no quantization, no EF).** Each datacenter's message is
its exact gradient plus zero-mean uniform noise on the coefficients of one group of rank bins in
the shared basis, independent between datacenters and steps (seed from step, matrix, part,
datacenter, as the dither). The noise energy per part is `lambda` × |G_X|² of that part, whatever
the group. Groups: `T` = bins 0–1 (top 1%), `U` = bins 2–4 (1–10%), `M` = bins 5–6 (10–50%),
`L` = bin 7 (50–100%), `W` = all coefficients (white). Log per step what the other schemes log
(e_G, one-step and shadow e_O, f), plus the injected energy. Unit tests: the injected energy equals
lambda × |G_X|² within 1%; the noise is zero outside the group; `lambda = 0` reproduces the exact
exchange bitwise; momenta stay identical across datacenters.
Runs (501 → 1,000 from 5566130's checkpoint): T, U, M, L and W at lambda = 0.05; T and L also at
lambda = 0.2. Report the paired gap over 901–1,000 per run, the gap per unit of injected energy,
and the prediction of the two-term loss model for each. This is the paper's direct test: the same
energy should cost least in T and most in L.

**B2 Baselines, each with error feedback, in the same emulation.**
- `S` scaled sign: message = mean|X| · sign(X) per part, X = gradient + residual (1 bit per value +
  one scalar).
- `K:<frac>` top-k: the `frac` largest entries of X by magnitude, values in natural compression
  (sign and power of two), positions entropy coded; runs at frac 0.05 and 0.15.
- `R:<frac>` rank-r: X projected on its top r = frac × min(m, n) singular directions (power iteration
  warm-started from the previous step), factors in bf16; one run at the frac that gives about
  1.4 bits per value.
Count bits as the other schemes do. Unit tests: telescoping of the residual, identical momenta,
bit accounting on a synthetic part. Runs: 501 → 1,000 each. Report bits, paired gap, validation.
If a faithful SignMuon (signs of each datacenter's local polar factor, averaged) fits in a day of
work, add it; otherwise say so and stop there.

**B3 Accounting additions (no extra run).** (a) Log the entropy of the symbols conditional on the
shared dither (16 buckets of the dither phase) beside the marginal entropy, per rank bin. (b) On
one part per rank and every 50th step, encode the symbols with a real range coder and log the
stream size against the entropy. (c) Log bits, noise share, cap share and Newton-Schulz gain per
rank bin in a CSV, in training (needed for 9B). (d) A lean mode that drops the shadow momentum and
the bias sums (16 B per value) for models where memory is short.

**B4 Clock map.** Extend `XDC_CODEC_CLOCK` head sizes to 2, 10, 25 and 50% (bins 0–2, 0–4, 0–5, 0–6).
Runs of 200 steps from step 500: k = 2 with h = 2 and 10; k = 4 with h = 10, 25, 50; k = 8 with
h = 50. Report the mean paired gap over steps 601–700 and the bits. Question: does a clock of k
steps pass once the head covers the directions that hop (the front is at 25–50% here)?

Order: unit tests (debug) → 15-step smokes → full runs. Hand back after submitting.

---

## Brief C: codecs on 9B (after brief B)

Goal: the three headline codec results at a second scale. Budget 60 node-h worst case. Folder
`analysis/2026-12-24-codec-9b/`. Control: 5594477 (9B, 500 → 1,000, fixed base, 4 nodes); use its
command and its step-500 checkpoint.

1. Memory first: a 15-step smoke of B:1.4 + EF in lean mode; report peak memory per GPU (the
   control peaked at 69 GB of 96). If it does not fit, stop and report.
2. From that smoke's rate, choose the uniform step for equal bits (bits are linear in ln alpha;
   one more 15-step smoke).
3. Full runs 501 → 1,000: B:1.4 + EF, E:<alpha> + EF, B:1.4 + EF + `2:5:hold`.
Report as in the 0.8B table (bits, paired gap 901–1,000, slope, validation gap, shadow e_O, f), the
per-bin CSV of B3(c) (bits, noise share, gain per rank bin at 9B), and the step time against the
control's.

---

## Brief D: AdamW contrast and decay probe

Budget 20 node-h worst case. Folder `analysis/2026-12-24-adam-profiles-decay/`.

**D1 AdamW profiles (P7).** Question: are energy, persistence and sensitivity also anti-aligned
under AdamW, or is this specific to Muon? Extend `ADAMSTAT` with trace windows (both half-batch
gradients of every Muon-sized matrix, first and second moments at the window edges), run AdamW on
0.8B to step 1,050 with windows 450:48 and 1,000:48 on the batches of the Muon runs, and compute per
rank bin of the first moment's singular basis: share of gradient energy; noise share; share of the
signal with the same sign 9–12 steps later (as `analysis/2026-12-14-signal-consistency`, §5); and
the relative gain of AdamW's update for a noise-level perturbation confined to the bin (the update
is the first moment divided by the root of the second: perturb the gradient, recompute). Report
the same table as figure 1 of the paper, AdamW beside Muon.

**D2 Decay probe (P8).** Question: what happens to the bounce when the learning rate falls? From the
control's latest checkpoint of brief A (step 2,000 or 3,000), 500 steps with the learning rate
falling linearly to 10%, monitor and `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8` on. If a schedule cannot
be changed on restart (the optimizer state is keyed by the peak rate), run a short schedule from
scratch instead (warmup 500, constant to 1,000, linear decay to 10% at 1,500) and say so. Report
lag-1 and lag-2 cosines, the alternating share, |G|² and the front per 100 steps against the
learning rate.

---

## Brief E: benches on existing data

Budget 6 node-h. Mostly login node.

1. **Rate law.** At the noise cap the step is √12 × the band's noise, so step / rms = √(12 × noise
   share) and the rate of a dithered uniform quantizer depends on the noise share alone. From the
   replay CSVs of `analysis/2026-12-22-codec-two-clock/data/raw` (R0) compute, per rank bin and
   matrix kind, the measured bits against the Gaussian prediction (marginal and conditional on the
   dither). Desk values: 1.31 / 1.12 bits at noise share 0.45; the replay measured 1.28–1.29.
2. **Noise through the polar factor.** For white noise of variance ν² per entry, the exact polar
   factor gives E|δO|² = ν² [Σ_{i<j≤m} 4/(σ_i+σ_j)² + (n−m) Σ_i 1/σ_i²]. Compare this share per rank
   bin with the measured share of d_noise² in `analysis/2026-12-09-xdc-gradient-codec/data`, with
   and without the measured Newton-Schulz / polar ratio.
3. **Per kind and over training.** The three profiles of the paper's figure 1 per matrix kind and for
   the windows 104, 494, 1,002 and 1,900, from the existing CSVs.

---

# Status and changes (2026-12-25, after the smokes and the benches)

No full run has started: 37 runs wait in `normal` (about 2,700 jobs ahead on 2026-12-25 00:00). What exists
are 15-step smokes, unit tests and brief E. Sources: WORKLOG §34–§37 and the five `2026-12-24-*` folders.

| ID | State | What the smoke or bench says (15 steps unless noted) |
|---|---|---|
| P1a band noise | 7 runs queued | `N:T:0.05` mechanics pass, mean gap −0.0025 |
| P1b band drop | 3 runs queued | all three **below** the control: top 1% dropped −0.025, bottom half −0.004, bottom 90% −0.013 |
| P2 seeds | 8 runs queued | seeds 4321, 8765; same batches as seed 1234 |
| P3 horizon | 4 runs queued | – |
| P4 baselines | 4 runs queued | scaled sign 1.00 bits, −0.0007; top-k 5% 0.39 bits, −0.0009; rank-r 1.42 bits, **+0.018 and rising** (+0.042 at step 515). SignMuon not added |
| P5 9B | B:1.4 + EF and E:1.95 + EF queued | memory fits only in lean mode after five attempts; **two clocks dropped**; no validation; B adds 55% to a step (35 against 22.5 s), E 21% |
| P6 clock map | 6 short + 2 full runs queued | `4:25:hold` 0.68 bits, +0.0016 (against +0.025 for `4:5:hold`) |
| P7 AdamW | run queued | analysis script not written |
| P8 decay | not started | needs the horizon control's step-2,000 checkpoint |
| P9 benches | **done**, 0 node-h | see below |

Spend: about 9 node-h used. Queued at their limits: A 79, B 80, C 44, D1 5 → 217 of 300 in the worst case,
about 175 expected.

## What the benches changed (all three corrected a statement of mine)

1. **Rate law.** It holds in the bulk: ranks 10–100% (88% of the values) are within 0.03–0.04 bits of the
   Gaussian rate at their own step / rms, in every kind. My desk numbers were wrong in two ways: the noise
   share of the *coded* bins is 0.28–0.35, not 0.45 (0.45 is the raw gradient's), and "1.28–1.29 measured"
   was the one-step bench without error feedback; with it the bulk costs 1.36–1.46 bits. The top 2% is not
   Gaussian (0.3–1.1 bits below the prediction).
2. **Conditional entropy.** Measured, not only computed: 1.414 → 1.259 bits per value (−11%) for 0.005 bits
   of extra tables, over steps 502–512. The arithmetic coder's stream is the entropy term + 0–2 bits.
3. **White noise through the polar factor.** The formula is right and does not describe the data: batch
   noise is 295 × the matrix mean per coefficient at rank 1 and 0.2 × in the bottom half. With the measured
   noise per bin the exact polar factor puts 63% of the update noise in the bottom half; with the measured
   Newton-Schulz / polar ratio it gives 37% against 39% measured.
4. **Per kind.** The anti-alignment holds in all ten kinds at step 1,000. One failing cell elsewhere:
   attention value matrices at 450–497, persistence −0.15 in the bottom half.

## Changes to the plan

1. **Band drop is judged by pace, not level.** Any shortening lowers the loss at first (a shorter hop has
   less excess loss), and the 15-step smokes show it for all three bands. Report the gap over 901–1,000
   **and** its slope over 801–1,000. If a slope is still clearly non-zero at 1,000, continue that run to
   1,500 from its checkpoint (reserve, ≤ 10 node-h).
2. **Keep the rank-r full run** (5707602), on the watchdog's stop list at +0.05. The paper needs the curve of
   a failing baseline, and a fast failure costs under 1 node-h.
3. **If `4:25:hold` passes its 200 steps** (mean gap 601–700 ≤ +0.005), run it 501 → 1,000 at full length
   (3.4 node-h): at 0.68 bits it would replace `2:5:hold` (0.77) as the headline.
4. **9B:** two results only (B and uniform, paired train gap). Evaluate the step-1,000 checkpoints for a
   validation gap only if the reserve allows at the end (6–8 node-h).
5. **Accounting on:** `XDC_CODEC_BINS_EVERY=10` in every new scheme-B run from now on.
6. **P8 decay** starts when the horizon control reaches step 2,000.
7. **If the queue has not moved by 2026-12-28**, priorities for whatever slots open: (1) seeds B / E / two
   clocks, (2) band noise, (3) scaled sign and top-k, (4) horizon, (5) 9B, (6) band drop, (7) clock map,
   (8) AdamW. Runs without codec state (band noise, band drop, controls) can be cut into 30-minute debug
   segments with checkpoints; runs with error feedback cannot (the residual is lost at a restart).

## Predictions before the results (2026-12-25)

Written down now so that the paper can say what was predicted. Each follows from the claim.

| Run | Prediction | If it fails |
|---|---|---|
| Band noise, λ = 0.05 | gap over 901–1,000 ordered L > M > U > T; T within ±0.002; W between M and L | the sensitivity leg is not causal in training; §4.3 becomes a negative result |
| Scaled sign + EF, 1.0 bit | fails like uniform + EF: gap > +0.010 and still rising at 1,000 (its step follows the signal's size) | if ≤ +0.005, "energy-scaled steps fail under error feedback" is wrong as stated and §5 must be rebuilt around what sign does |
| Top-k + EF | gap > +0.02 at both rates | as above, for magnitude selection |
| Rank-r + EF, 1.42 bits | fails (already +0.042 after 14 steps) | – |
| Drop the top 1% | below the control, slope ≤ +0.001 per 100 steps | the top band carries pace after all |
| Drop the bottom half / 90% | early dip, then a positive slope; above the control before step 1,000 for the 90% drop | the progress leg stays unproven; say so |
| Clock map | k = 4 passes with a 25% or 50% head and fails with 10%; k = 2 passes with 10% | "the head must cover the directions that hop" is dropped |
| Seeds | uniform / B gap ratio ≥ 5 on both seeds; two clocks ≤ +0.006 | report the spread; soften the headline |
| Horizon | B and two clocks ≤ +0.008 at 3,000, slopes ≤ +0.0005 per 100; uniform > +0.03 at 2,000 | report the growth; the codec section claims 1,000 steps only |
| 9B | uniform's gap ≥ 3 × B's | the claim is stated for 0.8B only |
| AdamW | sensitivity roughly flat across bins (no division by singular values); persistence unknown | if AdamW shows the same inversion, the claim is about the gradient, not about Muon: retitle |

---

# Results so far and brief F (2026-12-27)

## Where the predictions of 12-25 stand

| Prediction | Outcome | Source |
|---|---|---|
| Band noise ordered L > M > U > T | holds: +0.0351 > +0.0307 > +0.0186 > +0.0077; L / T = 4.6 | band-noise README |
| T within ±0.002 | **fails**: +0.0077 | same |
| Drop the top 1%: below the control, flat | **fails**: above the control from step 778, +0.0343 at 1,401–1,500, still rising | WORKLOG §51, §52 |
| Drop the bottom half / 90%: dip, then above | holds: +0.0368 (levels off) / +0.1948 at 1,401–1,500 | same |
| Scaled sign + EF > +0.010 and rising | in between: +0.0073 at 1.00 bit, rising | band-noise README |
| Top-k + EF > +0.02 at both rates | holds at 0.39 bits (+0.0381), fails at 0.95 bits (+0.0094) | same |
| Rank-r + EF fails | holds: stopped at step 552, +0.129 | same |
| Clock: k = 4 passes with a 25% or 50% head | holds for 50% only; `4:25:hold` +0.0175 | same |
| Bounce on new seeds | holds: first negative lag-1 at 57 / 55 / 58 | horizon-seeds README |

**Consequence for the paper.** "The loud part does not matter" is refuted by the top-1% drop: its step is as
necessary as the bottom half's. The claim that survives is about what each part of the spectrum needs:
the top tolerates noise and must arrive on time; the bulk is fragile to noise and tolerates one step of
lateness. The timing side is measured in `analysis/2026-12-25-adaptive-link-codec/THEORY_link.md`
(§14: the bulk one step late +0.0041, equal to heavy ball for the bulk with nothing late, +0.0043;
§16.1: the top 5% late by 1 / 2 / 3 / 4 steps +0.077 / +0.163 / +0.207 / +0.224).

## Brief F: four additions (about 50 node-h, 60 worst case)

Folder `analysis/2026-12-27-programme-additions/`. Common facts and checks as for briefs A–E (paired
train-loss gap against the run's own control, gap 0 at the first step, `mom_mismatch` 0, static checks
and `SUBMIT=0` before every submission, WORKLOG row per job, hand back after submitting). Stage 0 first.
Order: F1 now (no code change), F3 after its look-up, F2 after its unit test, F4 after its memory smoke.

**F1 Band noise: a second seed and more energies (6 runs, ≈ 17 node-h).** No code change.
- Seed 4321, from its control 5708350's step-500 checkpoint, paired against 5708350: `XDC_CODEC=N:T:0.05`
  and `N:L:0.05`, 501 → 1,000.
- Seed 0, from 5566130's step 500: `N:T` and `N:L` at λ = 0.0125 and at λ = 0.8, 501 → 1,000. Put the two
  λ = 0.8 runs on the watchdog's stop list at a 50-step mean gap of +0.25.
Report: gap over 901–1,000 and slope per run; L / T per seed at λ = 0.05; for each band the exponent of
the gap against λ over the four energies of seed 0 (0.0125, 0.05, 0.2, 0.8; the two middle ones exist:
5707434, 5707439, 5707437, 5707440), as a least-squares fit in log-log with its residuals.

**F2 The same quantizer in two bases (1 run, ≈ 4 node-h).** Extend `xdc-codec` with scheme `SB`: scaled
sign per rank bin in codec B's shared basis. With C = the coefficients of X = gradient + residual in the
basis, the message coefficient is mean|C_b| · sign(C_b) with one scale per rank bin b (8 scales per part
as side information); error feedback as for `S`; bits = entropy of the signs + tables + side, as `S`
counts them. Unit tests: with one bin and the identity basis `SB` equals `S` bitwise; telescoping of the
residual; identical momenta; the bit count on a synthetic part. Then a 15-step smoke and the full run
501 → 1,000 from 5566130's step 500. Report against `S` (5707572: 1.002 bits, +0.0073) and B:1.4 + EF.
Question: at a fixed quantizer and rate, does the spectral basis lower the gap?

**F3 Timing at full length (≤ 2 runs, ≈ 4 node-h).** First look up what exists: THEORY_link.md §8, §14, §19
and WORKLOG §39–§57 for runs of at least 400 steps on the 2-node protocol with (a) the bulk one step late
and the head on time, (b) the top 5% one step late and the bulk on time. Run only what is missing, 501 →
1,000 from 5566130's step 500 with B:1.4 + EF: (a) `XDC_CODEC_LINK=5:acc:lag:1`, (b)
`XDC_CODEC_LINK=5:acc:headlag:1` on the stop list at +0.15. Report both against B:1.4 + EF (5598743) and
against `MUON_SPECTRAL=nesthead:0.05` (5709224 / 5709274), per 100 steps.

**F4 Band noise on 9B (2 runs of 300 steps, ≈ 26 node-h).** Control 5594477 and its step-500 checkpoint, as
brief C. Scheme `N` needs only the shared basis; use lean mode if `N` accepts it, and say so if not.
1. Memory smoke: `N:L:0.05`, 15 steps, 4 nodes on debug. Margin rule of brief C: lifetime peak allocated
   plus memory outside PyTorch, at least 8 GiB left of 95 on every logged rank. At most three attempts;
   if it does not fit, stop and report.
2. Full runs 501 → 800 (`train.exit_interval=800`, checkpoint at 800): `N:T:0.05` and `N:L:0.05`.
Report the paired gap over 701–800 against 5594477, L / T, and beside it L / T of the 0.8B runs over the
same window (from 5707434 and 5707437); step time against the control's 22.5 s.

## Predictions for brief F (written before the runs)

| Run | Prediction | If it fails |
|---|---|---|
| F1 seed 4321 | L / T between 3.5 and 6 (seed 0: 4.6) | report the spread; the factor is stated as a range |
| F1 energies | exponent of the gap against λ between 0.4 and 0.6 in both bands (two-point values now: 0.50 and 0.57) | no law is stated; the figure shows the points only |
| F2 `SB` | gap ≤ +0.005 at 1.0 bit, below `S`'s +0.0073 | the basis is not what helps at 1 bit; the paper's basis claim rests on the uniform quantizer alone and is weakened |
| F3 bulk one late | level, +0.002 to +0.006 above B:1.4 + EF | the one-step identity of THEORY_link §14 does not carry to 500 steps |
| F3 head one late | above +0.05 within 100 steps | the head is less urgent than the screens say; restate the timing claim |
| F4 9B | L / T ≥ 3 | the sensitivity claim is stated for 0.8B only |

---

# Brief G: closing the holes an outside review found (2026-12-28)

An outside review of the rewritten draft (WORKLOG §67) named experiments the paper's claims need. The text
is already changed where text could answer it; this brief is the rest. The user lifted the node-hour cap
on 2026-12-28 ("more node hours is not a big deal"), so the brief covers every hole, in order of what
the paper needs most. Estimates are mine, from the step times of the runs so far (0.8B: about 3 node-h per
500 steps on 2 nodes; 9B: about 19 node-h per 500 steps on 4 nodes). **Total ≈ 220 node-h** (programme so
far ≈ 227 of the original 300). No new experiment after 2027-01-10: if the queue is slow, drop from the
end of the list, not from the start.

Folder `analysis/2026-12-28-review-holes/`. Common facts and checks as for briefs A–F: paired train-loss
gap against the run's own control on the same batches, gap 0 at the first step for runs from a shared
checkpoint, mismatch flags 0, static checks and `SUBMIT=0` before every submission, W&B key count 0,
smallest job first, one WORKLOG row per job, hand back after submitting. Report gaps per 100 steps, the
slope over the last 200 steps and the validation gap. For single runs do not print a Newey-West ± as the
uncertainty of the gap: the seed spread (0.0008) is the resolution.

Reference runs: seed-0 control 5566130 (checkpoints 500, 1,000) and its continuation 5707219 (2,000, 2,500,
3,000); seed controls 5708350 (4321) and 5708354 (8765); decay run 5710664 and its constant-rate twin
5710665 (both from 5707219's step 2,000); 9B control 5594477; B:1.4 + EF 5598743; `S` + EF 5707572; `SB` + EF
5726057 (checkpoint at 1,000; code in the F2 worktree, `analysis/2026-12-27-programme-additions/f2_sb.patch`,
not merged).

## Round 1 (the paper cannot be submitted without these; ≈ 95 node-h)

**G0 The early dip (analysis of existing logs first, ≤ 2 node-h).** Every codec run and the top-1% removal
start below the control (−0.004 to −0.027 over 501–600) and rise. The paper now says "we believe an error
in the head disturbs the hop, which removes part of its excess loss; not measured". Measure it. For
5598743 (B), 5690625 (E), 5707572 (S), 5726057 (SB), 5708349 (`damp:0.01:0`) against 5566130 over 501–700,
per 20-step block: |G|² of the Muon part, lag-1 and lag-2 cosines, uphill share of the bins rank 1, ≤ 1%,
1–2%, 2–5%, and the paired gap. If these runs did not record gradient norms and lags, rerun `SB` and B for
200 steps (501 → 700) with `GRADSTAT=norms GRADSTAT_LAGS=1,2` and the control's monitor. Question: does the
size of the dip follow a weakening of the oscillation (smaller |G|², lag-1 closer to 0, lower uphill
share at the top)?

**G1 Delays on exact gradients (≈ 25 node-h).** The paper's headline timing numbers (top 5% one step late
+0.049, the other 95% +0.004) were measured inside B:1.4 + EF. They must be measured with no quantization.
1. Frame. A pass-through codec: the message is the exact gradient, the shared basis is built as for scheme
   `N`, the link emulator is active. If `N:<group>:0` with `XDC_CODEC_LINK` is accepted and injects nothing,
   use it; otherwise add a scheme `X` (identity message). Unit test and 15-step smoke: with nothing late the
   losses equal the control's (bitwise, or within the repeat difference of scheme `N`, about 1e-4 per step;
   say which).
2. Runs, seed 0, 501 → 1,000 from 5566130's step 500, paired against 5566130: `5:acc:headlag:1` (stop list
   at +0.20) and `5:acc:lag:1`.
3. The same two runs on seeds 4321 and 8765 (from 5708350 / 5708354).
4. 100-step screens on exact gradients: head late by 2, bulk late by 2.
5. `MUON_SPECTRAL=nesthead:0.05` (heavy ball in the bulk, no codec) 501 → 1,000: the existing run 5709224
   has 120 steps.
Report: both gaps per 100 steps and their ratio per seed, beside the in-codec numbers (+0.0486, +0.0036
over B); (5) beside the exact bulk-late run of (2).

**G2 Band-wise sign as the main codec, part 1 (≈ 30 node-h).** `SB` is the simplest codec and has the best
result, on one seed and 500 steps. First merge `SB` into the main tree (reconcile `f2_sb.patch` with the
other session's edits of the same patch file; all unit tests; `SUBMIT=0` diff of an existing `S` and `B`
script before / after: only the time stamp).
1. Seeds 4321 and 8765: `SB` + EF and `S` + EF, 501 → 1,000 from each seed's control (4 runs).
2. Horizon: `SB` from 5726057's step-1,000 checkpoint to 3,000, paired against 5707219 (as brief A's horizon
   runs; the codec state restarts at 1,001); `S` from 5707572's step-1,000 checkpoint to 2,000.
3. Per-band error: for `S` and `SB`, the relative error of N per rank bin (the quantity of two-clock
   summary S.5), from the per-bin CSV if the full runs wrote it, else from a 15-step smoke with
   `XDC_CODEC_BINS_EVERY=5`. Beside B's and E's (0.18–0.79 and 0.034–2.5).
Report: `SB` − `S` and `SB` − B paired per seed; the horizon table per 500 steps; the per-band table.

**G3 Both rules while the learning rate decays (≈ 32 node-h).** From 5707219's step-2,000 checkpoint with the
schedule of 5710664 (linear to 10% over 500 steps), options as 5710664 so that step 2,001 is exact,
2,001 → 2,500, paired against 5710664:
1. `N:T:0.05` and `N:L:0.05`.
2. Head one step late and bulk one step late, in G1's exact frame.
3. `SB` + EF and `S` + EF.
The same six at constant rate from the same checkpoint (paired against 5707219), because step 2,000 is not
step 500 (the front is at 25%, not 50%).
Report per 100 steps beside the learning rate and the lag-1 cosine of 5710664: L / T, head / bulk and
`SB` − `S`, under decay and at constant rate.

## Round 2 (answers the next questions a reviewer asks; ≈ 70 node-h)

**G2 part 2 (≈ 45 node-h).**
4. `SB` + EF and `S` + EF on 9B, lean mode, 501 → 1,000 from 5594477's step 500, after a memory smoke with
   brief C's margin rule (at most three attempts).
5. `SB` with two clocks. Extend the code: head (top 5%) coded with `SB` every step; each worker accumulates
   its bulk coefficients and codes the sum with `SB` every second step; the decoded sum is applied in two
   equal parts (`2:5:hold`). Unit tests as for the existing clock; smoke; seed 0, 501 → 1,000; seeds 4321
   and 8765 only if seed 0 ends below +0.006.

**G4 How often the basis must be recomputed (≈ 10 node-h).** New option `XDC_CODEC_BASIS_EVERY=<K>`: the
shared SVD is recomputed every K-th step and kept in between, on both sides. Unit test: K = 1 equals the
current code bitwise. `SB` + EF with K = 10 and K = 50, 501 → 1,000, seed 0 (K = 1 is 5726057). Report the
gap and the codec's time per step at K = 1, 10, 50 at 0.8B, and from a 15-step smoke at 9B.

**G5a Learning-rate sweep (≈ 34 node-h).** 0.8B from scratch, 1 → 1,000, peak rate 1.5e-4 and 6e-4 (warmup
and everything else unchanged), with the monitor and `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8`. Then from each
control's step 500: `N:T:0.05`, `N:L:0.05`, head late and bulk late (G1's frame). Report per rate: the
step of the flip, lag-1 / lag-2, the energy share of the top 1%, the front, validation at 1,000, L / T and
head / bulk.

## Round 3 (generality; ≈ 55 node-h)

**G5b A plain Transformer (≈ 25 node-h, or stop).** Stage 0, login node only: is there a full-attention
dense recipe of 0.5–1B parameters in the pinned Megatron-Bridge that trains on the existing tokenized data
(same tokenizer) with `OPTIMIZER=muon-zero1 GLOBAL_DP=2`? If it needs re-tokenization or more than a day of
set-up, stop and report. Otherwise: control 1 → 1,000 with monitor and recorder, then from step 500
`N:T:0.05`, `N:L:0.05`, head late, bulk late. Report as G5a.

**G5c Codec from initialization (≈ 12 node-h).** `SB` + EF and B:1.4 + EF from step 1 (not from a
checkpoint), 1 → 1,000, seed 0, paired against 5566130. Report the gap per 100 steps, and at which step the
codec's basis first has a stable head.

**G6 Band noise under AdamW (≈ 15 node-h).** The paper's AdamW contrast is a one-step gain in AdamW's own
basis on an untuned run. First check whether scheme `N` can run on the AdamW path (`tests/test_xdc_adam.py`
exists for the codec's Adam part). If yes: from the AdamW run 5709399's step 500 (rerun to 500 with a
checkpoint if none was kept), noise of λ = 0.05 in the top 1% and in the bottom half of the bands of the
first moment's SVD, 501 → 1,000. Also one AdamW control at twice and half its learning rate to 1,000, to
see whether 2.655 is a tuning artefact. If scheme `N` cannot run there without a new code path of more
than a day, report that and stop.

## What I expect (written before the runs, for our own use)

| Part | Expectation | If not |
|---|---|---|
| G0 | the dip is larger where |G|² falls more in the first 100 steps | the dip stays unexplained in the paper; say so |
| G1 | exact: bulk late +0.002 to +0.006, level; head late above +0.04 at 901–1,000; ratio ≥ 8 on all seeds | the timing rule is a property of the codec, and §5 is rewritten |
| G2.1 | `SB` − `S` ≤ −0.005 on both new seeds | the sign pair is a one-seed result; the noise-level pair carries §6 |
| G2.2 | `SB` at 2,501–3,000 ≤ +0.006 and not rising | the dip masked a slow loss; report the growth |
| G3 | L / T stays ≥ 3 under decay; head / bulk falls towards 1 as lag-1 goes to 0 | precision rule also depends on the oscillation, or the timing rule does not |
| G4 | K = 10 within 0.001 of K = 1; K = 50 unknown | the basis must be fresh; the cost stays a limitation |
| G5a | at 1.5e-4 the flip comes later and the top-1% share is lower; L / T ≥ 3 at both rates | the rules need a rate near 3e-4 |
| G5b | unknown | – |
| G6 | under AdamW the two bands cost within a factor of 2 of each other at equal energy | the precision inversion is not specific to orthogonalization |
