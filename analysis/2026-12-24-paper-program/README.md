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
