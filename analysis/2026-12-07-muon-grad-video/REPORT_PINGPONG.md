# Which directions of Muon's step ping-pong, and can the step be corrected during training?

Qwen3.5-0.8B, Muon with ZeRO-1, two simulated datacenters (`GLOBAL_DP=2`), night of 2026-12-07 to
2026-12-08. Jobs and commands are in `WORKLOG.md` §15. This report continues
`REPORT_OVERSHOOT.md` (same folder), which established that the gradient reverses its sign from
step to step because Muon's step lands beyond the optimum along the momentum's largest
directions. Every number below is in `data/` or in the job logs.

**The questions (user, 2026-12-07).** At step 1,000 the top 10% probably ping-pong too: test
shortening the top 10% and the top 25%. Is there a better way to find the ping-ponging directions
than guessing? Why does halving the whole step work better than quartering the top 1%, is it
because half the step also helps many directions that already ping-pong? How many ping-pong, and
how can this be fixed during training?

## Answer in short

1. **There is a direct measurement, and it says: at step 1,000 nearly all directions ping-pong.**
   For every singular direction of Muon's step, the next step's gradient gives the slope of the
   loss after the step. At step 1,000, 99–100% of the directions in the top 10% are uphill after
   the step, 96% in the 10–25% bin, 88% in 25–50% and 74% in the bottom half. At step 60 it is
   only the top 2–5%.
2. **Your explanation for "half of everything beats a quarter of the top 1%" holds for the
   immediate gain.** The loss that shortening releases is spread over all ranks: the top 1% holds
   22% of it, ranks 1–10% 24%, 10–25% 17% and the bottom three quarters 37%. Shortening the top
   10% and the top 25% to a quarter gives −0.026 and −0.035 at step 1,200, between the top 1%
   (−0.013) and the half step (−0.037), as these shares predict.
3. **But the ping-pong of the top ranks and of the lower ranks are two different things, and only
   the first is free to remove.** In the top 1% the slope the step follows is real (66–88% of
   it is confirmed by the other datacenter's gradient): a systematic hop. In the bottom half 94%
   of that slope is the fit to the step's own batch; in between the real part falls steadily
   (46% to 13% for ranks 1–25%). Measured over 1,000 steps as a head start
   ("how many steps later does the baseline reach the same training loss"):
   - top 25% × 0.25: 132 steps ahead at step 1,300, 142–145 from step 1,500 to 2,000. It keeps
     its gain.
   - whole step × 0.5: 134 steps ahead at 1,300, 99 at 2,000. It gains as much at first and then
     advances at about 94% of the baseline's pace.
4. **A controller that shortens each rank bin while its step lands beyond the optimum works as
   built, gives the lowest loss of all runs up to step 2,400, and is losing its lead.** Training
   loss on the same batches against the baseline: −0.049 at steps 1,251–1,300, −0.026 at
   1,901–2,000, −0.012 at 2,301–2,400. Its head start peaks at 253 steps around step 1,650 and
   is 186 at step 2,150; on that course the lead is gone near step 2,700. The reason is in
   point 6. It costs no measurable time (8.00 s per step against 8.09 s).
5. **Ping-pong cannot be switched off; only its size can be chosen.** Muon moves every direction
   the same distance per step, so a direction that has reached its optimum keeps stepping across
   it at any step length. Measured: 900 steps after the step was halved, the run reverses as
   symmetrically as the baseline (slope after / before −1.02 … −0.82, baseline −0.98 … −0.87),
   only with a smaller amplitude, and its gradient norm has climbed back from 47% to 91% of the
   control's.
6. **The controller has no resting point, so it over-shortens.** Its rule is "shorten while the
   step lands beyond the optimum". For the top ranks that stays true down to the floor of 0.1. In
   the lower ranks the net slope stays slightly negative and the factors drift down without end
   (bottom half 0.89 at step 1,100, 0.75 at 1,300, 0.38 at 2,000, 0.26 at 2,400), which is the
   costly kind of shortening of point 3. **Switched on from step 0 it fails outright**: the top
   10% are below 0.2 within 250 steps and still reverse, the gradient norm grows to ten times the
   baseline's, and validation at step 500 is 3.146 against 2.916.
7. **What I would do next** (not run): let the controller act only where the hop is systematic,
   which means the top quarter of the ranks, or better a test on the agreement of the two
   datacenters' gradients, which the setup provides for free; keep the lower ranks at full
   length; never switch it on before the lower ranks reverse too (about step 450 here). And
   compare it against a plain learning-rate decay over a full schedule, because that collects the
   same kind of gain at its end (section 8).

Three corrections to what I reported before, all found during this work:

- **The absolute slopes in `REPORT_OVERSHOOT.md` §6 and `REPORT.md` were 29–46 times too small**
  (a wrong scale factor, stated there as an unchecked assumption). Signs, ratios and all
  conclusions stand; the tables are corrected. Section 10.
- **A prediction of mine failed.** A linear model fitted to four runs predicted −0.055 for the
  whole step × 0.25; the run gave −0.043 at its best and −0.035 at step 1,300. Section 4.
- **Validation losses of restarted runs do not compare with the baseline's after step 1,300**
  (every evaluation reads the next slice of the validation data). I noticed this morning and
  moved all long comparisons to the training loss on identical batches. Section 5.

Limits that apply to all of it: one seed, one model size, constant learning rate from step 500,
runs of 300–1,400 steps from one checkpoint.

## 1. Setup and terms

- **Runs.** Baseline: 2,000 steps, continued to 2,400 for this report; peak learning rate 3e-4
  reached at step 500 and constant afterwards (2.99993e-4 at step 2,000). All test runs restart
  from the baseline's step-1,000 checkpoint and see the same batches, so their training losses
  are compared step by step ("paired"). A control restarted the same way reproduces the baseline.
- **Muon's step.** Momentum M_t = 0.95 M_{t−1} + 0.05 g_t; the step is taken along the
  orthogonalized Nesterov momentum N_t = 0.0975 g_t + 0.9025 M_{t−1}. Orthogonalizing sets all
  singular values of N_t to about 1: **every singular direction of N_t moves the same distance**,
  whatever its share of the gradient.
- **Direction, rank, bin.** A direction is one singular pair (u_i, v_i) of N_t, for every Muon
  matrix (attention Q, K, V: every separately orthogonalized part). Directions are ordered by
  singular value (rank 1 is the largest) and grouped in bins: rank 1, up to 1%, 1–2%, 2–5%,
  5–10%, 10–25%, 25–50%, 50–100% of the matrix's directions.
- **Slope before, slope after.** The slope of the loss along a direction is u_i^T G v_i with G a
  gradient: *before* from the gradient at the weights before the step, *after* from the next
  step's gradient (a fresh batch at the new weights). Positive: the step still goes downhill.
  Slopes are in 1e-4 loss per step (slope × learning rate × Muon's scale factor).
- **After / before.** +1: the slope did not change (far from the optimum). 0: the step landed on
  the optimum. −1: it landed as far beyond the optimum as it started before it, a symmetric hop
  with no net gain. **Uphill share**: the share of a bin's directions whose slope after the step
  is negative; 50% is what pure noise gives.
- **Step factor.** A number between a floor and 1 by which the step along a bin's directions is
  multiplied.

## 2. Measuring it instead of guessing

**Offline** (`scripts/trace_rank.py`, on the recorded gradient traces). Each trace window is
replayed from the saved momentum; every fourth step, each matrix's N_t is decomposed and the
slopes before and after are computed per direction and summed per bin.

The slope before the step must not come from the batch that defined the direction, because the
direction partly fits that batch's noise. The script therefore builds the directions from one
datacenter's gradient and takes "before" from the other datacenter's gradient of the same step
(**cross-fit**; both assignments averaged). The value from the direction's own batch
(**in-sample**) is kept for comparison. "After" needs no such care: the next batch is new.

**Online** (patch set `muon-spectral`, mode `adapt`). The same slope after the step is available
during training at almost no cost: the optimizer keeps the previous step's directions and
projects the new gradient on them. This is what the controller of section 6 uses, and its log is
a second, independent measurement of every step of a run.

**Checks.**

- Offline and online agree on the same steps (controlled run, steps 1,280–1,292, slope after /
  in-sample slope before): −0.103 against −0.122 for rank 1, −0.0008 against −0.0009 for the
  bottom half. This comparison is also how the units error of the earlier reports was found.
- The onset agrees: the controller's log shows rank 1 turning negative at step 57, the step at
  which `REPORT_OVERSHOOT.md` found the gradient's sign flip to start.
- The two datacenters compute the controller's statistics separately; their logs are identical
  byte for byte.

**What it cannot see.** A direction of N_t is not a fixed direction of the loss surface: it is
recomputed every step, and when the gradient along the hopping directions gets small, noise
decides more of the ranking. Sums over a bin are dominated by its largest slopes. The parameters
Adam updates (embeddings, norms) are not measured.

## 3. How many directions ping-pong

Baseline run, all matrices, 12 analysed steps per window (`data/rank/rank_summary.txt`).

![per rank](figures/pingpong_rank.png)

**Slope after the step / slope before it (cross-fit)**

| Bin | Share of directions | Step 60 | Step 450 | Step 1,000 | Step 1,900 |
|---|---:|---:|---:|---:|---:|
| rank 1 | 0.1% | −0.85 | −0.89 | −0.95 | −0.98 |
| to 1% | 0.9% | −0.84 | −0.95 | −0.96 | −0.99 |
| 1–2% | 1.0% | −0.57 | −0.94 | −0.96 | −0.99 |
| 2–5% | 3.0% | −0.22 | −0.91 | −0.95 | −0.98 |
| 5–10% | 5.0% | +0.15 | −0.89 | −0.94 | −0.97 |
| 10–25% | 15% | +0.34 | −0.85 | −0.91 | −0.96 |
| 25–50% | 25% | +0.45 | −0.78 | −0.85 | −0.93 |
| 50–100% | 50% | +0.52 | −0.70 | −0.76 | −0.87 |

**Share of directions uphill after the step**

| Bin | Step 60 | Step 450 | Step 1,000 | Step 1,900 |
|---|---:|---:|---:|---:|
| rank 1 | 0.89 | 0.99 | 1.00 | 1.00 |
| to 1% | 0.79 | 1.00 | 1.00 | 1.00 |
| 1–2% | 0.67 | 1.00 | 1.00 | 0.99 |
| 2–5% | 0.51 | 1.00 | 0.99 | 0.99 |
| 5–10% | 0.31 | 1.00 | 0.99 | 0.98 |
| 10–25% | 0.17 | 0.99 | 0.96 | 0.94 |
| 25–50% | 0.09 | 0.94 | 0.88 | 0.85 |
| 50–100% | 0.07 | 0.82 | 0.74 | 0.72 |

- **Step 60: the top 2% ping-pong, the top 5% are past the optimum on average, the lower 90% are
  still descending** after each step (ratio +0.15 to +0.52, 7–31% uphill).
- **Step 450 and later: every bin lands beyond the optimum**, the top 10% almost symmetrically.
  The bottom half is the least affected, and still 72–82% of its directions are uphill after a
  step.
- **Your reading of step 1,000 was right**: the top 10% (ratio −0.94 to −0.96, 99–100% uphill)
  ping-pong as cleanly as the top 1%, and the top 25% nearly so.
- **By kind of matrix** (step 1,000, `data/rank/rank_summary.csv`): the top 1% has a ratio of
  −0.93 to −1.02 in every kind. The bottom half differs: MLP first layer −0.81 (93% uphill), MLP
  second layer −0.76, attention Q/K/V −0.68, `eh_proj` −0.53, the multi-token-prediction layer's
  matrices −0.20 to −0.53. At step 60 the multi-token-prediction layer and `eh_proj` do not hop
  at all (ratio +1.0 in every bin, no direction uphill).
- **The slope before the step is mostly noise in the lower ranks.** Cross-fit slope / in-sample
  slope at step 1,000: 88% (rank 1), 66%, 46%, 33%, 21%, 13%, 8%, 6% (bottom half). At step 60:
  99% down to 43%. So in the bottom half, 94% of what the step "sees" as slope is the fit to its
  own batch.

## 4. Fixed shortenings from step 1,000

Six runs, each changing one thing from the step-1,000 checkpoint (`MUON_SPECTRAL=damp:<f>:0.25`
for a quarter step along the top f of the directions; `optimizer.muon_extra_scale_factor` for
the whole step).

![runs](figures/pingpong_runs.png)

**Validation loss minus the control's** (control: 2.3811, 2.3482, 2.3198 at steps 1,100, 1,200,
1,300; all seven runs evaluate on the same validation batches at these steps)

| Run | 1,100 | 1,200 | 1,300 |
|---|---:|---:|---:|
| Top 1% × 0.25 | −0.013 | −0.013 | −0.013 |
| Top 10% × 0.25 | −0.027 | −0.026 | −0.024 |
| Top 25% × 0.25 | −0.036 | −0.035 | −0.032 |
| Whole step × 0.5 | −0.038 | −0.037 | −0.033 |
| Whole step × 0.25 | −0.043 | −0.041 | −0.035 |
| Online control (section 6) | −0.043 | −0.049 | −0.049 |

**Training loss minus the baseline's on the same batches** (mean over the steps; the measure
for everything after step 1,300, see the note on validation in section 5;
`data/to2000/headstart.md`)

| Steps | Top 1% × 0.25 | Top 10% × 0.25 | Top 25% × 0.25 | Whole step × 0.5 | Whole step × 0.25 | Online control |
|---|---:|---:|---:|---:|---:|---:|
| 1,001–1,050 | −0.010 | −0.018 | −0.023 | −0.023 | −0.025 | −0.021 |
| 1,101–1,150 | −0.013 | −0.026 | −0.036 | −0.037 | −0.043 | −0.045 |
| 1,251–1,300 | −0.012 | −0.024 | −0.032 | −0.033 | −0.036 | −0.049 |
| 1,401–1,500 | | | −0.028 | −0.026 | | −0.045 |
| 1,601–1,700 | | | −0.023 | −0.019 | | −0.038 |
| 1,901–2,000 | | | −0.017 | −0.012 | | −0.026 |
| 2,101–2,200 | | | | | | −0.019 |
| 2,301–2,400 | | | | | | −0.012 |

### Why half of everything beats a quarter of the top 1%

Because by step 1,000 the loss that a shorter step releases sits in all ranks, as you guessed.
A simple model makes this quantitative: each group of ranks holds an amount of releasable loss,
and a step factor c releases the share (1 − c) of it. Fitted to the four runs' paired training
loss at steps 1,101–1,200 (0.0124, 0.0257, 0.0350, 0.0368):

| Ranks | Share of directions | Releasable loss | Share |
|---|---:|---:|---:|
| top 1% | 1% | 0.0165 | 22% |
| 1–10% | 9% | 0.0177 | 24% |
| 10–25% | 15% | 0.0124 | 17% |
| 25–100% | 75% | 0.0269 | 37% |
| all | | 0.0736 | |

A quarter step on the top 1% releases 0.75 × 0.0165 = 0.012; half a step everywhere releases
0.5 × 0.0736 = 0.037. Per direction the top 1% is still by far the most expensive (22% of the
loss in 1% of the directions), which is why shortening it alone is the most efficient change,
and why it is not the largest.

Two observations about these shares:

- They equal the bins' shares of the **in-sample** slope at step 1,000 (22 / 23 / 18 / 38%), not
  their shares of the cross-fit slope (58 / 25 / 8 / 9%). The in-sample slope includes the part
  of the step that fits the batch's own noise. So most of the releasable loss in the lower ranks
  appears to come from steps along noise, not from systematic hops across an optimum.
- The total (0.0736) is ten times what a row of independent symmetric hops would hold
  ((before − after) / 8 summed over all directions = 0.0075). I have no derivation for the
  factor; the picture of independent one-dimensional hops is too simple for the lower ranks.

### Where the model holds and where it fails

- **Holds** for a run not used in the fit: with the controlled run's mean factors it gives 0.0455
  for steps 1,101–1,200 (measured 0.0462) and 0.0496 for 1,201–1,300 (measured 0.0487).
- **Fails for the whole step × 0.25.** Written down before the run: 0.75 × 0.0736 = 0.055.
  Measured: 0.043 at its best (paired training loss, steps 1,101–1,150), 0.036 by 1,251–1,300;
  validation −0.043, −0.041, −0.035. The per-rank measurement of that run shows why: at step
  1,280 its bottom half no longer reaches the optimum (slope after / before +0.11, 48% uphill).
  A quarter step is shorter than what the bottom half needs, so releasable loss is not linear in
  the factor down to 0.25 there.

### What happens after the step is shortened

![after](figures/pingpong_after.png)

- **The reversal comes back at the new step length.** Half-step run, slope after / before per
  bin at steps 1,900–1,911: −1.02, −1.02, −1.02, −1.00, −1.00, −0.98, −0.93, −0.82 (baseline:
  −0.98 … −0.87). It was already −0.96 in the top 5% at step 1,280. The top-25% run: −1.03 to
  −0.85.
- **The amplitude is smaller, and it grows back.** Gradient norm of the half-step run: 0.059 in
  steps 1,001–1,050 (47% of the control's 0.126), 0.081 in 1,251–1,300, 0.107 in 1,901–2,000 (91%
  of the control's 0.118). Top-25% run: 0.051 → 0.060 → 0.120, the control's level. The step
  length did not change in that time, so the slope changes more per unit of step than before:
  within the half-step run, (slope before − slope after) of rank 1 rose by 39% between steps
  1,280 and 1,900 while the control's rose by 6%. I read this as the curvature along the hopping
  directions rising after the step is shortened.
- **The lead in loss shrinks**: paired training loss of the half-step run −0.037 (steps
  1,101–1,150), −0.030 (1,301–1,400), −0.019 (1,601–1,700), −0.012 (1,901–2,000); top 25%:
  −0.036, −0.030, −0.023, −0.017.

## 5. What the gain is worth over time

The loss difference to the baseline shrinks after step 1,300 in every run. The baseline's own
curve flattens in the same time (its smoothed training loss falls by 0.035 per 100 steps at step
1,100, 0.020 at 1,500, 0.012 at 2,000 and 0.010 at 2,300), so the same difference in loss is
worth more steps later. The measure that accounts for this is the **head start: how many steps
later does the baseline reach the training loss the run has now?** (`scripts/headstart.py`: the
paired lead of a 50- or 100-step range, converted with a smooth fit of the baseline's training
loss over steps 900–2,400. The baseline was continued from 2,000 to 2,400 for this.)

![head start](figures/pingpong_headstart.png)

| Steps | Top 1% × 0.25 | Top 10% × 0.25 | Top 25% × 0.25 | Whole step × 0.5 | Whole step × 0.25 | Online control |
|---|---:|---:|---:|---:|---:|---:|
| 1,001–1,050 | 25 | 46 | 59 | 61 | 66 | 53 |
| 1,101–1,150 | 38 | 82 | 115 | 122 | 140 | 149 |
| 1,251–1,300 | 47 | 96 | 132 | 134 | 148 | 208 |
| 1,401–1,500 | | | 141 | 133 | | 243 |
| 1,601–1,700 | | | 145 | 123 | | 253 |
| 1,801–1,900 | | | 144 | 107 | | 240 |
| 1,901–2,000 | | | 142 | 99 | | 225 |
| 2,001–2,100 | | | | | | 207 |
| 2,101–2,200 | | | | | | 186 |

(After step 2,200 the controlled run's loss is below anything the baseline reaches by 2,400, so
its head start cannot be read off; its lead in loss keeps falling at the same rate, section 4.)

- **Every run collects most of its head start within 150 steps.** After that the runs differ.
- **Top 25% × 0.25 keeps it**: 141–145 steps from step 1,400 to 2,000. This run advances at the
  baseline's pace from a lower level.
- **Whole step × 0.5 loses it slowly**: 135 steps at 1,350, 99 at 1,950, a loss of 6 steps per 100.
  The run advances at about 94% of the baseline's pace. The whole step × 0.25 turns earlier
  (150 at 1,225, 148 at 1,275).
- **The controlled run gains for longer and then loses faster**: its head start grows to 253
  steps around step 1,650 while the controller is still shortening, and falls by about 20 steps
  per 100 from step 1,900 on (about 80% of the baseline's pace). By then its step is about a
  quarter of Muon's on average over all directions.
- **So what separates the runs is where the step was shortened.** Shortening the top quarter of
  the ranks costs no pace over 1,000 steps. Shortening the lower three quarters gives a further
  quick gain (17–37% of the releasable loss sits there) and then costs pace: 6% at half length,
  about 20% at a quarter.
- **How little pace a long step buys** is itself a result: a full-length step is only 6% faster
  than a half-length one at this stage of training.

**Note on validation losses.** Every evaluation reads the next 16 batches of the validation
data, and the position is saved in the checkpoint (`train_state.consumed_valid_samples`). So an
evaluation's data depend on how many evaluations the run and the run it restarted from have made.
The six runs from step 1,000 and their control share their slices at 1,100, 1,200 and 1,300 (the
table in section 4). Later evaluations of the continued runs are on other slices than the
baseline's, and from the disagreement with the paired training loss the slice alone moves a
validation loss by about ±0.005. Example: the controlled run's validation at 2,000 is 0.033 below
the baseline's, and at 2,100 it is 0.016 below the continued baseline's, while the paired
training loss gives 0.024 and 0.021. The validation losses are listed in
`data/to2000/headstart.md`; I do not use them after step 1,300.

## 6. A controller in the training loop

### Design

`MUON_SPECTRAL=adapt:<gain>:<floor>` (`SpectralStepAdapter` in the patch). Per matrix part and
rank bin it keeps one step factor c, starting at 1.

1. After the gradient of step t+1 arrives, project it on the directions of step t's update: one
   slope after the step per direction.
2. Per bin, sum the slopes (A) and their absolute values (D), each averaged over time with a
   decay of 0.9. r = A / D lies between −1 (all directions uphill after the step) and +1 (all
   still descending).
3. log c ← log c + gain × r, clamped to [floor, 1]. With gain 0.05 a bin that is uphill
   throughout halves its factor in 14 steps.
4. The next update is Muon's Newton-Schulz update with its component along each bin's directions
   multiplied by c.

The extra work per matrix and step is one eigendecomposition of the smaller Gram matrix of N_t.
No extra gradient, no extra communication between datacenters: each datacenter computes the same
factors from the synced gradient.

### Verification before the first training run

- **Unit tests** (`tests/test_muon_spectral.py`, 101 checks, all passed on 4 GPUs): bins and
  slopes against a direct SVD, gain 0 leaves the update unchanged, factors under all-uphill and
  all-downhill slopes, floor and ceiling, state save and restart, log format.
- **Closed-loop toy** (a quadratic with one stiff direction, Muon-like equal steps): loss 0.204
  with plain steps, 0.100 with every step halved, 0.036 with the controller. With a moving
  optimum: 0.224 plain, 0.535 with a quarter step (it cannot follow), 0.182 with the controller.
- **A variant that failed and was removed.** Deciding per direction and per step, without memory,
  whether to shorten ("gate") gave 1.08 on the toy against 0.20 plain: once the hop is damped,
  the momentum builds up along the stiff direction and overshoots further.

### From step 1,000: `adapt:0.05:0.1`

![factors](figures/pingpong_factors.png)

- **Loss.** Paired training loss against the control: −0.021 (steps 1,001–1,050), −0.039, −0.045,
  −0.048, −0.049, −0.049 (1,251–1,300), then −0.045 (1,401–1,500), −0.038 (1,601–1,700), −0.026
  (1,901–2,000), −0.019 (2,101–2,200), −0.012 (2,301–2,400). The lowest loss of all runs in
  every range from step 1,101 on, and from step 1,500 on a lead that falls by 0.0035 per 100
  steps. Validation at 1,200 and 1,300 (section 4): −0.049, against −0.041 and −0.035 for the
  whole step × 0.25.
- **Gradient norm** 0.047–0.060 throughout (control 0.117–0.126): unlike the fixed runs it does
  not climb back, because the controller keeps shortening.
- **The factors it chose** (mean over all matrices):

| Bin | Step 1,100 | 1,300 | 1,500 | 2,000 | 2,400 |
|---|---:|---:|---:|---:|---:|
| rank 1 | 0.10 | 0.10 | 0.10 | 0.10 | 0.10 |
| to 1% | 0.12 | 0.10 | 0.10 | 0.10 | 0.10 |
| 1–2% | 0.14 | 0.11 | 0.10 | 0.10 | 0.10 |
| 2–5% | 0.16 | 0.12 | 0.11 | 0.11 | 0.11 |
| 5–10% | 0.23 | 0.14 | 0.13 | 0.12 | 0.11 |
| 10–25% | 0.39 | 0.21 | 0.16 | 0.13 | 0.12 |
| 25–50% | 0.63 | 0.42 | 0.31 | 0.18 | 0.14 |
| 50–100% | 0.89 | 0.75 | 0.62 | 0.38 | 0.26 |

- **By matrix** (step 2,000, `data/adapt/to2000/adapt_summary.txt`): the MLP's two layers are
  shortened most (bottom half 0.24 and 0.20, every other bin at 0.10–0.12); the two
  2,048 × 1,024 parts of the attention matrix least (bottom half 0.74–0.81, 25–50% bin
  0.44–0.49).
- **Per-rank test of the controlled run** (steps 1,900–1,911): rank 1 still reverses (−0.97,
  at a twentieth of the baseline's slope); the lower bins no longer do: −0.79, −0.73, −0.61,
  −0.58, −0.42, −0.28, −0.16, with 51–72% of the directions uphill (noise gives 50%). The summed
  systematic slope before the step is 11 times smaller than the baseline's.

### It has no resting point

In the lower bins r is small but stays negative (bottom half −0.01 at step 1,100, −0.03 at 1,300,
−0.04 at 2,000, −0.06 at 2,400; 25–50% bin −0.06 to −0.14), and it becomes more negative over
time although the factors fall. An integrating rule turns a small steady r into a steady decline:
the bottom half's factor halves about every 700 steps. Extrapolated, every bin reaches the
floor, and the controller ends as "whole step × 0.1".

The head start of section 5 says this decline is a mistake from about step 1,600 on: that is
where the controlled run stops gaining on the baseline and starts to lose (the bottom half's
factor is 0.56 there, the 25–50% bin's 0.27).

Why r stays negative in the lower bins although shortening them does not pay, as I read it: in
these bins the step mostly follows the noise of its own batch (section 3). The next batch does
not share that noise, the curvature pulls back, and the slope after the step comes out negative
on average. The rule cannot tell this from a systematic hop across an optimum. It sees "the step
went too far" in both cases, and for the noise case that stays true at any length. The
measurement that can tell them apart exists (the cross-fit slope of section 2, from the two
datacenters' separate gradients) but the controller does not use it yet.

## 7. From step 0 it fails

![early](figures/pingpong_early.png)

![factors from 0](figures/pingpong_scratch.png)

`adapt:0.05:0.1` from an untrained model, 505 steps (stopped by me after the validation at 500).

- Steps 1–56: identical to the baseline (every bin still descending, all factors 1).
- Step 57: rank 1 turns, the controller starts shortening. Steps 101–150: 0.089 ahead of the
  baseline.
- Steps 150–250: the top bins reach factors of 0.15–0.3 and still reverse fully (r = −1). The
  lead is gone at step 200. The gradient norm, which falls from 1.3 to 0.7 in the baseline,
  rises to 2.2.
- Steps 300–500: all bins at or near the floor, r = −1.00 to −0.94 in every bin. Training loss
  0.23–0.25 above the baseline; **validation at 500: 3.146 against 2.916**. Gradient norm 2.5–3.0
  against 0.28–0.50.
- Per rank at step 450: the run reverses like the baseline (slope after / before −0.94 to −0.59,
  baseline −0.95 to −0.70) with slopes 4 to 11 times larger, at step factors of 0.10–0.11 in the
  top 10% and 0.31 in the bottom half. The change of slope per unit of step along rank 1 is
  about 100 times the baseline's.

So early in training, shortening the reversing directions does not make them stop reversing. The
loss surface becomes sharper along them until the short step hops as before, and the run has paid
with slower progress. The baseline shows the same adaptation in the other direction: between
the windows at steps 60 and 450 its learning rate grows about sixfold, and the top 1%'s
(before − after) stays the same (839 and 939 in 1e-4 loss per step). At a fixed curvature it
would have grown with the square of the step, so the curvature along these directions fell
30- to 45-fold while the step grew.

**Lengthening instead** (factors allowed between 1 and 2, same rule, 400 steps): every factor is
at 2 by step 14. The run is 0.94 ahead of the baseline at steps 31–40 (loss 10.1 against 11.0),
0.39 at 61–100, 0.18 at 151–200, 0.013 at 351–400. The first bins turn at steps 41–60, as in the
baseline. A head start in the first 100 steps that is gone by step 400.

## 8. What I think is going on, and what I would do

This section is interpretation. The measurements are in sections 3–7.

**The picture.** Muon gives every direction the same step length. That has two consequences that
both show up as "uphill after the step":

- **Systematic hops, in the top ranks.** A direction that has reached its optimum cannot stand
  still: it steps across, and back. Both datacenters' gradients agree on these directions. The
  hop costs loss in proportion to the step length and buys nothing, and shortening it is free
  (top-25% run). Shortened hops do not stop: the surface sharpens along them until the shorter
  step hops as before, with a smaller amplitude.
- **Steps along batch noise, in the lower ranks.** There the step mostly follows what is
  particular to its own batch, and a small systematic part underneath carries the progress. A
  shorter step lowers the loss at once, like any reduction of the learning rate, and slows the
  systematic part too. The pace it costs is small (6% for half the length), which says that at
  this stage most of the full step's length in these ranks is not buying progress either, but it
  is not free.

Seen this way, removing ping-pong is a learning-rate decay. In the top ranks it can be applied
early without cost. In the lower ranks it is the usual trade of loss now against pace later, and
the usual place for that trade is the end of the schedule.

**What I would do.**

1. **Shorten only where the hop is systematic.** Simplest form: the controller as it is, acting
   on the top 25% of the ranks only, the rest at full length. Expected from the runs here: a head
   start of 145 steps or more that holds. Better form: decide per bin from the agreement of the
   two datacenters' gradients (the cross-fit slope), which separates the two cases directly and
   costs nothing extra in this setup. That needs a change of the patch: the controller sees only
   the synced gradient today.
2. **Not from step 0**, and not before the top ranks have settled. In the baseline the top 2%
   reverse from step 57, and the run from step 0 shows that shortening them then is harmful.
   What marks the point from which it is safe is not established; step 1,000 was safe, and at
   step 450 the pattern already looks like step 1,000 (section 3).
3. **Use the measurement as a monitor even without control** (`adapt:0:<any>` only logs): the
   uphill share and the slopes per bin and matrix kind, at the cost of one eigendecomposition per
   matrix and step.

**What decides whether this is worth having, and was not run.**

1. **Controller on the top 25% only**, steps 1,000 to 2,400, against the runs here (about 6
   node-hours).
2. **Against a plain learning-rate decay over a full schedule.** All runs here have a constant
   learning rate. A schedule that decays the whole step collects the same kind of gain at its
   end. The question is whether shortening the top ranks early ends lower than the usual
   schedule at the same step count.
3. **Does the head start survive a release?** Set the factors back to 1 at step 2,000. If the
   loss returns to the baseline's curve, the gain was only the hop's cost held back.
4. **Seeds.** Every statement here is from one seed.

## 9. Limits

- One seed, one model (0.8B), one data order, constant learning rate after step 500.
- The fixed-shortening runs to 1,300 are 300 steps long; three runs go to 2,000, the controlled
  run and the baseline to 2,400.
- The head start depends on a smooth fit of the baseline's training loss (a cubic in log step;
  residual standard deviation 0.026 per step). Its slope enters every head start; I estimate
  ±10% on the values, less on their changes over time within one run. The paired loss
  differences themselves do not depend on the fit.
- "Top 25% keeps its head start, the lower ranks cost pace" rests on three runs (top 25%, half
  step, controlled) with one seed each. The split at 25% is where the runs happened to be, not a
  measured boundary.
- Rank bins are recomputed every step from the run's own momentum, so "the same bin" in two runs
  is not the same set of directions. Comparisons of slopes between runs are therefore indicative;
  comparisons of losses are not affected.
- The controller was run with one setting (gain 0.05, floor 0.1, decay 0.9).
- The releasable-loss model is a fit of four numbers to four runs; its one independent check
  held and its one extrapolation failed.

## 10. Corrections to earlier statements

- **Units of the slopes** (`REPORT_OVERSHOOT.md` §6, `REPORT.md` "Where the update goes"). The
  scripts multiplied by sqrt(max(1, rows / columns)) of the whole matrix. The optimizer library's
  factor (scale mode `spectral`) is sqrt(max(rows, columns)) of each separately orthogonalized
  part: 32 for a 1,024 × 1,024 matrix, 91 for 8,224 × 1,024. Absolute slopes were 29–46 times too
  small. Found by cross-checking the controller's log against `trace_rank.py`. Scripts fixed, all
  summaries regenerated, both reports' tables and the sentences quoting them corrected, with a
  dated note in `REPORT_OVERSHOOT.md` §6. Unchanged: every sign, ratio, cosine, optimum position
  and conclusion. Changed: with the right units the first-order budget of the Muon matrices at
  steps 60–99 is about half of the observed loss decrease, not a few percent.
- **Validation losses across different evaluation histories** (section 5). Affected: the
  validation numbers at steps 1,400–2,000 that I logged during the night in `WORKLOG.md` §15
  against the baseline's 1,500 and 2,000, and a first draft of this report. Not affected: every
  validation number in `REPORT.md` and `REPORT_OVERSHOOT.md` (all at 1,100–1,300 between runs
  with the same history), and the comparison at step 500 in section 7.
- **"Why the hop returns is not tested"** (`REPORT_OVERSHOOT.md` §7): now measured, sections 4 and
  7 here.
- **"Halving the step buys loss now and costs speed later"** (`REPORT_OVERSHOOT.md`, answer 3) is
  now quantified: a head start of about 134 steps, then 94% of the baseline's pace.

## 11. Reproduce

```bash
# per-direction measurement of a trace window (1 node, 1.5 min)
TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=$MBCSCS_CAP/runs/<run>/logs/gradstat \
  OUT=analysis/2026-12-07-muon-grad-video/data/<tag> WINDOW=<first step> NPROC=4 \
  TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_rank.py SNAP=<code snapshot> \
  sbatch --partition=normal --time=00:15:00 --job-name=mbcscs-gradrank tests/run_dion_tests.sbatch
python3.11 analysis/2026-12-07-muon-grad-video/scripts/trace_rank.py --summarize <OUT>

# runs from the step-1,000 checkpoint (run directory prepared from iter_0001000, WORKLOG §15)
COMMON='MODEL=0.8b MBS=2 GLOBAL_DP=2 MAX_STEPS=1300 EVAL_INTERVAL=100 SAVE_INTERVAL=10000
        WALLTIME=01:30:00 MAX_RESUBMITS=0 OPTIMIZER=muon-zero1 GRADSTAT=1 GRADSTAT_TRACE=1280:16'
env $COMMON MUON_SPECTRAL=damp:0.25:0.25 EXP_SUFFIX=from1000 ./launch.sh train 2 1T   # top 25% x 0.25
env $COMMON MUON_SPECTRAL=adapt:0.05:0.1 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=from1000 \
    ./launch.sh train 2 1T                                                            # online control
env $COMMON EXP_SUFFIX=from1000-muonx0.25 EXTRA="optimizer.muon_extra_scale_factor=0.25" \
    ./launch.sh train 2 1T                                                            # whole step x 0.25

# long comparison on identical batches, head start in baseline steps
python3.11 analysis/2026-12-07-muon-grad-video/scripts/headstart.py --logs logs \
    --csv analysis/2026-12-07-muon-grad-video/data/to2000/headstart.csv \
    > analysis/2026-12-07-muon-grad-video/data/to2000/headstart.md

# controller log of a run -> tables; figures
python3.11 analysis/2026-12-07-muon-grad-video/scripts/adapt_summary.py \
    <run>/logs/spectral_adapt --out analysis/2026-12-07-muon-grad-video/data/adapt/<tag>
<venv with matplotlib>/bin/python analysis/2026-12-07-muon-grad-video/scripts/make_adapt_figures.py --logs logs
```

| What | Job | Data |
|---|---|---|
| Top 10% and top 25% × 0.25, steps 1,000–1,300 | 5560520, 5560521 | `data/from1000/damp10`, `damp25` |
| Half step and top 25% continued to 2,000 | 5561209, 5561210 | `data/to2000/half`, `damp25` |
| Online control, 1,000–1,300 and continued to 2,000 | 5561453, 5562123 | `data/adapt/from1000`, `data/adapt/to2000`, `data/from1000/adapt`, `data/to2000/adapt` |
| Whole step × 0.25, 1,000–1,300 | 5562128 | `data/from1000/quarter` |
| Online control from step 0 (cancelled after step 505) | 5561610 | `data/adapt/scratch`, `data/scratch450` |
| Lengthen only (factors 1–2) from step 0, 400 steps | 5562342 | `data/adapt/lengthen` |
| Baseline and online control continued 2,000–2,400 | 5564347, 5564348 | `data/adapt/to2400`, `data/to2000/headstart.md` |
| Per-direction analysis jobs | 5560524–27, 5560603–05, 5561178–79, 5562124, 5564342–46 | `data/rank` and the folders above |
| Unit tests of the controller | 5561389, 5562224 | `tests/test_muon_spectral.py` |

**Node-hours.** 26.4 since the grant of 2026-12-07 evening ("around 20 extra, max 40"; `sacct`):
continuations of the half-step and top-25% runs 8.2, online control 1,000–1,300 2.0 and
1,300–2,000 4.0, online control from step 0 2.8, whole step × 0.25 2.1, lengthen-only 2.0,
baseline and online control 2,000–2,400 5.0, analysis and unit-test jobs 0.3. The last pair of
runs is what took the total past 20: without the baseline beyond step 2,000 the head start of
the controlled run could not be measured.
