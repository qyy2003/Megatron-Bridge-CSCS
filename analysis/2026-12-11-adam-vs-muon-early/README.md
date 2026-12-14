# Why AdamW beats Muon in the first ~50–70 steps (2026-12-11, logs only, no job)

The question: in the October 35B-A3B comparison (`analysis/2026-10-21-adam-muon-gdp2/REPORT.md` §1), Adam
leads Muon until step ~62 in LM loss and until step ~131 in MTP loss. Why, and does the crossover line up with
the step at which Muon's top singular directions reach their optimum (the ping-pong monitor's onset)?

All numbers come from existing job logs and from the ping-pong monitor's logs (`spectral_adapt`). No job was
run. The settings are the same in every run: Muon is Kimi-K2 style (`muon_scale_mode=spectral`, NS5,
momentum 0.95, Nesterov, Adam for the non-matrix parameters). The LR is 6e-7 × step (warmup to 3e-4 over
500 steps). The batch is GBS 512 × 4,096 for all 300 steps.

## 1. Run pairs

| Model | Adam | Muon (main) | Further Muon runs on the same batches |
|---|---|---|---|
| 0.8B | **5596507** (exit-signal test 2, 1 node, 120 steps), 5597271 (test 3, 109 steps) | **5553596** (muon-zero1 GDP2, gradstat) | 5566130 (ppmon K=1), 3797996 (Oct. A); spectral variants 3798001 power:0.5, 3812935 top:0.25, 3798002 polar |
| 9B | **none**: no Adam run with real data exists (the 3789407 dense test ran out of memory; the 3789441 sweep used mock data) | **3789784** | 5567307 (ppmon K=4) |
| 35B-A3B | **3705060** (production run, ZeRO-1, 1,008 steps) | **3706874** (Muon, no ZeRO) | 3708048 (zero1 + GDP2), 5567432 (ppmon K=24) |

The logs are `logs/mbcscs-train-*-<job>.log`, and the full names are in `scripts/extract_early.py`. Same
batches: at 0.8B, step 1 and step 3 have identical loss in Adam and every Muon run (12.618), and the two
Adam runs agree within 0.011 over 109 steps. The Muon repeats agree within 0.03–0.04 of each other
(`data/crossover.md`, "Same-optimizer checks").

## 2. Crossover (gap = Muon − Adam; > 0 means Adam is ahead)

| Model | Loss | Largest Adam lead (step) | First step Muon ahead / last step Adam ahead | LR there | Muon rank-1 after<0 onset, all kinds (range over kinds) | to 1% onset | rank-1 clean-hop onset |
|---|---|---|---|---|---|---|---|
| 0.8B | LM | +1.05 (24) | **50 / 51** | 3.0e-5 | **53** (50–67) | 63 | 84 |
| 0.8B | MTP | +2.49 (83) | > 120 (end of the Adam data; gap +1.0 at 120, closing ~0.05–0.08 per step → roughly 135–145) | – | | | |
| 9B | LM / MTP | no Adam run | – | – | 55 (54–68; attn gate 320, eh_proj 113) | 50 | 75 |
| 35B-A3B | LM | +2.29 (26) | **62 / 72** (the curves touch at 62, 67, 69–71, and Muon stays ahead from 73) | 3.7e-5 – 4.3e-5 | **51** (48–62) | 59 | 107 |
| 35B-A3B | MTP | +2.93 (50) | **131 / 130** | 7.9e-5 | | | |

The onset columns are the smoothed onsets of the ping-pong monitor
(`analysis/2026-12-08-pingpong-scaling/data/{0.8b,9b,35b}/front_onset.csv` and `data/cross_model.md`).

- **The prediction holds for LM loss.** The crossover comes when Muon's top directions reach their
  optimum. At 0.8B it coincides with the rank-1 after<0 onset (crossover 50–51, onset 52 raw / 53
  smoothed). At 35B it comes 11–21 steps after the rank-1 onset (51), at about the onsets of the to-1% bin (59)
  and the 1–2% bin (69).
- **MTP crosses later**, after the rank-1 clean-hop onset (35B: 131 vs 107). The MTP head learns from the
  trunk, so it lags it.
- **The largest Adam lead comes much earlier, at step 24–26 in both models**, while Muon's top
  directions are still clearly descending (rank-1 r = +0.96 … +1.00 in the windows up to step 48,
  `data/muon_descent_share.md`). From step ~25 to the crossover the gap shrinks.

## 3. Grad norm (`data/gnorm_fall.md`; "fall" = 5-step mean below ½ of its maximum over steps 1–40)

| Run | Steps 1–10 | Peak (step) | Falls below ½ | Falls below ¼ |
|---|---|---|---|---|
| 35B Adam | 16.4 | 16.8 (1) | **18** | **22** |
| 35B Muon (3 runs) | 16.2 | 19–20 (13) | **41** | **46** |
| 9B Muon | 5.7 | 8.1 (13) | 41 | 111 |
| 0.8B Adam | 2.38 | 4.2 (17) | 43 | 100–112 |
| 0.8B Muon | 2.36 | 3.8 (34) | 53 | 149 |
| 0.8B Muon power:0.5 | 2.37 | 7.4 (33) | 37 | 57 |
| 0.8B Muon top:0.25 | 2.34 | 3.9 (30) | 43 | 112 |

- **35B: Muon's plateau ends ~23 steps after Adam's fall.** Muon stays at 15–16 until step ~37 and then
  drops: 10.6 at 40, 5.3 at 45. Adam falls from 18.3 at step 15 to 6.5 at 18 and 2.4 at 25.
- **The largest LM gap (step 26) comes right after Adam's fall.** Muon's fall (41–46) precedes its rank-1
  after<0 onset (51) by 5–10 steps, and the LM crossover (62–72) by about 20.
- **This fits a global grad norm that is dominated by the top directions.** Its fall marks the step at which
  an optimizer has reached the optimum along them: Adam ~25 steps earlier than Muon.
- **0.8B is less clear.** The grad norm starts at only 2.4 and is noisy, but the order is the same: Adam 43,
  Muon 53. Concentrating Muon's step (power:0.5) moves the fall to 37.
- **Both Muon and Adam show a second bump at 35B**, at steps 50–70 (Muon 7–9) and step 50 (Adam 3.9). This is
  the overshoot phase.

## 4. Muon's descent profile in the first steps (from the monitor's logs; `data/muon_descent_share.md`)

I ran `pingpong_front.py` again with 24-step windows centred on 12, 24, … 144 (`data/front-fine/`).

`before_in` = Σ_i ⟨g_t, the update's part along u_i v_i^T⟩, over the Nesterov momentum's singular
directions. It is the first-order loss decrease the step buys in each rank bin, computed in-sample. This is a
nuclear-norm-like (L1) measure, and NS5 damps the tiny singular values, so it does not give the gradient's
energy share. All matrices pooled:

| Window | 0.8B: top 1% share of descent / bulk 25–100% | 9B | 35B | rank-1 r (0.8B / 9B / 35B) |
|---|---|---|---|---|
| 1–24 | 0.08 / 0.57 | 0.06 / 0.57 | 0.04 / 0.60 | +1.00 / +1.00 / +0.96 |
| 13–36 | 0.15 / 0.52 | 0.09 / 0.56 | 0.04 / 0.60 | +1.00 / +1.00 / +0.99 |
| 25–48 | 0.26 / 0.40 | 0.13 / 0.50 | 0.10 / 0.55 | +0.98 / +1.00 / +1.00 |
| 37–60 | 0.29 / 0.30 | 0.17 / 0.44 | 0.18 / 0.48 | +0.57 / +0.60 / +0.36 |
| 49–72 | 0.31 / 0.28 | 0.40 / 0.28 | 0.57 / 0.19 | −0.74 / −0.64 / −0.93 |
| 61–84 | 0.48 / 0.21 | 0.59 / 0.15 | 0.60 / 0.15 | −0.90 / −0.96 / −0.93 |
| 289–312 | 0.29 / 0.28 | 0.26 / 0.31 | 0.23 / 0.33 | −1.00 / −1.00 / −1.00 |

The top 1% bins hold 1.0–1.1% of the directions, and so about 1% of Muon's squared step length. The bulk bins
hold 75%.

- **On Muon's own path, steps 1–36 are the least top-heavy part of the run.** The top 1% of directions
  gives 4–15% of Muon's first-order descent, and the bulk gives 52–60%. The per-direction ratio rank-1 /
  50–100% is 13–119 at steps 1–24 and 24–235 at 13–36.
- **The concentration peaks at steps 60–96**, right after the onset: top 1% 53–60%, ratio 1,800–5,500. It then
  relaxes slowly.
- **So the October premise, as worded, is not what the monitor sees.** That premise was "early gradients are
  low-rank, later higher-rank", illustrated with a toy in which 99% of the energy sits in rank 4. The early
  phase is not special by rank.
- **What is special early is that every direction, the top ones included, is still far from its optimum.**
  Up to step 48, r > 0 in every bin. At 0.8B and 9B it is ≈ +1 in all bins; at 35B it is ≈ +1 in the top
  bins and +0.15 … +0.4 in the bulk.

## 5. The intervention already exists: 0.8B spectral weighting (October, `analysis/2026-10-30-spectral-weighting/`)

These runs use the same batches as the Adam run (identical loss at steps 1–3). The variants use an exact
SVD and are rescaled to Muon's update RMS.

| 0.8B run | Largest Adam lead, LM (step) | LM crossover | MTP crossover | LM at 25 / 50 / 100 | Val 500 |
|---|---|---|---|---|---|
| Adam 5596507 | – | – | – | 11.00 / 9.62 / 7.01 | – (120 steps) |
| Muon NS 5553596 | +1.05 (24) | 50 | > 120 | 11.97 / 9.60 / 6.91 | 2.916 (Oct. A 3797996: 2.924) |
| exact polar 3798002 | +1.04 (24) | 50 | > 120 | 11.97 / 9.58 / 6.89 | – |
| top:0.25 3812935 | +0.90 (24) | 36 | 109 | 11.81 / 9.25 / 6.81 | 3.122 |
| **power:0.5 3798001** | **none (≤ 0.000)** | **ahead from step 3** | **ahead from step 3** | **10.89 / 9.28 / 6.66** | 2.986 |

- **Exact polar = NS5**, so Newton–Schulz's approximation plays no part.
- **Weighting the step by √σ removes Adam's early lead completely.** The update RMS is unchanged, and the
  run leads Adam by up to −0.43 LM (step 64) and −0.43 MTP (step 43).
- **Dropping the bottom 75% of the directions** (top:0.25) moves the crossover from 50 to 36.
- **Both lose later.** At step 500 power:0.5 is +0.061 behind Muon and top:0.25 +0.19 (October report).
  The extra length on the top directions turns into overshoot once those directions reach their optimum
  (~step 50).

## 6. Reading

The mechanism is direction, not step size, as the October report says. The rank picture needs a correction.

1. **Early on, the descent per unit of step length is much larger along the top singular directions.** All
   directions are still descending (r ≈ +1). A σ-weighted step (power:0.5; plausibly Adam's sign step, not
   measured) puts more of its fixed RMS where the slope is and gains first-order descent. Muon's equal length
   per direction gives that up.
2. **The Adam lead peaks when Adam's dominant directions saturate** (35B: grad-norm fall at 18–22, largest
   gap at 26). From there Adam gains little along them, while Muon still descends along its own.
3. **The crossover comes when Muon's top directions reach their optimum:** grad-norm fall at 41–46, rank-1
   after<0 onset at 51–53, LM crossover at 50 (0.8B) and 62–72 (35B). From then on, equal length per direction
   is the better rule, and σ-weighting overshoots (power:0.5 and top:0.25 fall behind Muon by step 200–500).

This suggests a Muon whose spectrum is σ-weighted early and flattens once the top directions start to hop.
power:p could be annealed from 0.5 to 0 around the after<0 onset, or the adapt controller could get a ceiling
above 1 (`MUON_ADAPT_CEIL`) for still-descending bins. Such a Muon should keep both the early and the late gain.
This is untested.

## 7. What is missing (for the planned 150-step instrumented run)

**Nothing exists on Adam's per-direction behaviour.** The scalar job-log lines (loss, MTP, LR, grad norm)
are all there is. Every instrument is Muon-only:

- `GRADSTAT` and `GRADSTAT_TRACE` are refused unless `OPTIMIZER=muon-zero1` with `GLOBAL_DP>1`
  (launch.sh:293–298).
- The ping-pong monitor `MUON_SPECTRAL=adapt:0:1` needs muon or muon-zero1 (launch.sh:274).
- There is no Adam gradient trace, no Adam update trace and no Adam gradstat file. No 9B Adam run exists at
  all.

Existing data that a GPU analysis job could use without training:

- Raw Muon gradients of every matrix, both datacenters, bf16, in `$MBCSCS_CAP/traces/`. The 0.8B smoke run
  5553358 covers steps 6–10 and 20–23 (29 GB). 5553596 covers steps 60–107, and the adapt run covers steps
  60–76.
- At steps 6–10 the two optimizers' weights are still nearly the same (LM differs by ≤ 0.05). The true
  gradient energy share per rank bin at 6–10, 20–23 and 60–107 can therefore be computed now, with one fp64
  eigh of the Gram matrix per matrix. That gives the first item of the plan for the early gradient,
  approximately for Adam too.

What a 150-step instrumented run needs:

1. **An Adam hook, which is a new optional patch.** The simplest set-up is 0.8B Adam with
   `use_distributed_optimizer=false` (full gradients on every rank; 0.8B fits), measured on the same set of
   hidden 2-D matrices that Muon handles. Per step t:
   - eigh of g_t's Gram matrix (fp64), giving σ_i, u_i, v_i;
   - a copy of θ_t, and the update Δ_t = θ_{t+1} − θ_t + lr·wd·θ_t (without weight decay); the fused Adam
     never materialises the update;
   - per rank bin: Σσ_i² and ‖g‖² (energy share); Σ(u_iᵀΔv_i)² and ‖Δ‖² (step length along g's top
     directions); Σσ_i·u_iᵀΔv_i (before, in-sample);
   - on step t+1: Σ⟨g_{t+1}, (u_iᵀΔ_t v_i) u_i v_iᵀ⟩ (after) and the uphill count.

   It should write the adapt-log CSV columns, so that `pingpong_front.py` (which reads columns by name) runs
   unchanged.
2. **Muon side.** Add the same two columns (energy and step length² per bin) to `SpectralStepAdapter`
   (`_slopes` / `_acc`; columns appended at the end, as `dirs_after` was). Decide on the basis: the monitor
   uses the Nesterov momentum's directions, while Adam's natural basis is g_t's (or m_t's). For a like-for-like
   comparison, log both optimizers in g_t's basis, which costs one extra eigh for Muon.
3. **The power:p intervention.** The `MUON_SPECTRAL=power:<p>` loss answer already exists (3798001, §5).
   The new information would be the monitor on such a run: does the rank-1 after<0 onset move earlier than 53?
   But MUON_SPECTRAL takes a single mode, so power cannot run with the adapt monitor yet. The patch needs a
   measure-only adapter (gain 0) applied after the power-weighted update. Exact SVD adds ~0.4 s per step at
   0.8B.
4. **Baselines and cost.** A 150-step 0.8B Adam baseline beyond 120 steps is needed for the MTP crossover
   (~135–145, extrapolated), so run Adam to ≥ 200. A 9B crossover needs a first 9B Adam run with real data
   (GBS 512; memory not verified, and 2 nodes with GLOBAL_DP=2 ran out of memory in 3789407). Use the same
   batches as 5566130; GBS 512 suffices, since 1 node and 2 nodes gave identical step-1 losses. At 0.8B:
   ~7.5 s per step + ~0.4–0.8 s for the eighs, so 150–200 steps ≈ 25–30 min plus startup.

## 8. Gradient spectrum (GPU analysis job 5606497)

Is the early gradient low-rank in its own energy spectrum? Section 4 measures descent only in Muon's
equal-step frame. `scripts/grad_spectrum.py` reads the raw traces (0.8B: smoke 5553358 at steps 6–10 and
20–23, 5553596 at 60–107; both datacenters' gradients a, b per Muon matrix, QKV split into q / gate / k / v
as Muon does it) and computes per step and matrix part:

- spectra of the global gradient g = (a+b)/2, of the noise d = (a−b)/2, of the **signal** (eigenvalues of the
  cross-Gram (aᵀb+bᵀa)/2 = gᵀg − dᵀd, which is unbiased for the signal's Gram when the halves' noises are
  independent; its negative eigenvalues measure the noise fringe) and of Muon's Nesterov momentum (replayed
  from the saved momentum; checked against the momentum saved after each window): energy share of the top
  1 direction and 1 / 2 / 5 / 10 / 25 %, effective rank exp(H(σ²/E)) and participation ratio;
- the step along g's top direction for updates at RMS 1: sign(g) (Adam's first step), NS5(g)·√max(m,n)
  (Muon), exact polar, power:0.5, NS5(N) (Muon's real step); descent share of the top 1 / 10 %; the rank-1
  reference ‖u₁‖₁‖v₁‖₁ / (gain·√max) (≈ (2/π)√min(m,n)/0.978 ≈ 21 for min = 1024 if u, v were Gaussian) and
  the Gaussian-linear prediction √(2/π · e₁ · min(m,n)) / gain.

Output `data/spectrum/spec_w{6,20,60}_p*.csv` (one row per matrix part and step), `replay_p*.txt`;
summary: `python3 scripts/grad_spectrum.py --summarize data/spectrum` → `data/spectrum/summary.{md,csv}`.

**Job checks.** SELFTEST PASS; all 4 processes DONE (3.7 min); replayed vs saved momentum: relative error
4e-4–9e-4 (windows 6–10, 20–23), 8e-4–5e-3 (60–107). Two defects, handled in the summary:
- **Wrong Newton–Schulz coefficients.** The job ran Keller Jordan's single tuple (3.4445, −4.775, 2.0315) five
  times. The runs use emerging_optimizers' `quintic` schedule (five tuples, printed in the log; Megatron's
  default `muon_coefficient_type`, not overridden in `launch.sh`). Its gain is 0.98–1.03 for σ/‖g‖ ≥ 0.01,
  while the single tuple gives 0.70 at σ/‖g‖ = 1 and oscillates between 0.68 and 1.13. Because NS acts on
  singular values, Muon's step along g's top direction is exactly f(√e₁)·√max. The summary takes it from the
  quintic map; the recorded values match the single-tuple map to a median of 2e-6 (max 3e-4). The recorded
  A/M is up to 1.4× too high, for example attn_proj 27.8 against 19.8. Muon's descent shares below use the
  exact polar (= quintic NS5 within 3 % wherever σ/‖g‖ ≥ 0.01). The single-tuple NS5 values are within 0.01–0.1 of it
  (`summary.csv`). The coefficient correction for NS5(N) is approximate (column `A/M(N)~`).
  `grad_spectrum.py` now uses `quintic` for future jobs.
- **QKV unsplit at 6–23.** The smoke traces carry no split metadata, so QKV was analysed whole there
  (`attn_qkv`, 1.3–3 % of the descent weight). Tables use "all-noQKV", which drops all QKV parts.

All gradients come from the **Muon** trajectory, and sign(g) stands in for Adam (exact at Adam's first step
only). GBS is 512 at every traced step. All three runs use the same LR (3.6e-6 at step 6, 1.38e-5 at 23,
3.6e-5 at 60).

**Energy spectrum** (means over matrix parts and steps; min(m,n) = 1024 for most parts; r1 / 1% / 10% =
share of the top direction / top 1 % / top 10 %; erank = exp entropy; PR = participation ratio):

| steps | kind | noise | g r1 / 1% / 10% | g erank / PR | signal r1 / 1% / 10% | signal erank / PR | sig neg |
|---|---|---|---|---|---|---|---|
| 6–10 | all-noQKV | 0.41 | 0.30 / 0.39 / 0.55 | 388 / 189 | 0.40 / 0.53 / 0.84 | 220 / 96 | −0.33 |
| 6–10 | gdn_in | 0.79 | 0.01 / 0.07 / 0.29 | 787 / 585 | 0.04 / 0.17 / 0.82 | 385 / 267 | −0.76 |
| 6–10 | gdn_out | 0.55 | 0.31 / 0.36 / 0.55 | 276 / 105 | 0.56 / 0.65 / 1.10 | 126 / 53 | −0.70 |
| 6–10 | fc1 | 0.31 | 0.05 / 0.14 / 0.35 | 625 / 214 | 0.08 / 0.20 / 0.47 | 453 / 131 | −0.05 |
| 6–10 | fc2 | 0.29 | 0.52 / 0.63 / 0.73 | 111 / 17 | 0.67 / 0.83 / 0.96 | 34 / 6.2 | −0.15 |
| 6–10 | attn_proj | 0.015 | 0.97 / 0.99 / 1.00 | 1.3 / 1.1 | 0.98 / 1.00 / 1.00 | 1.2 / 1.1 | −0.01 |
| 6–10 | mtp | 0.010 | 0.60 / 0.93 / 0.98 | 8.3 / 3.5 | 0.61 / 0.93 / 0.99 | 7.9 / 3.5 | −0.00 |
| 20–23 | all-noQKV | 0.39 | 0.49 / 0.60 / 0.70 | 153 / 43 | 0.61 / 0.75 / 0.99 | 78 / 22 | −0.37 |
| 20–23 | gdn_in | 0.77 | 0.27 / 0.33 / 0.48 | 360 / 129 | 0.42 / 0.57 / 1.09 | 171 / 58 | −0.86 |
| 20–23 | gdn_out | 0.55 | 0.44 / 0.53 / 0.66 | 169 / 61 | 0.70 / 0.82 / 1.24 | 93 / 34 | −0.85 |
| 20–23 | fc1 | 0.29 | 0.37 / 0.49 / 0.62 | 158 / 21 | 0.41 / 0.55 / 0.72 | 91 / 11 | −0.05 |
| 20–23 | fc2 | 0.25 | 0.65 / 0.78 / 0.84 | 48 / 6.4 | 0.77 / 0.93 / 1.01 | 17 / 3.4 | −0.12 |
| 20–23 | attn_proj | 0.048 | 0.96 / 1.00 / 1.00 | 1.2 / 1.1 | 1.00 / 1.00 / 1.00 | 1.1 / 1.0 | −0.00 |
| 20–23 | mtp | 0.010 | 0.64 / 0.94 / 0.99 | 7.2 / 3.2 | 0.65 / 0.95 / 0.99 | 6.8 / 3.1 | −0.00 |
| 60–107 | all-noQKV | 0.040 | 0.83 / 0.95 / 0.98 | 10 / 2.8 | 0.85 / 0.97 / 1.00 | 5.3 / 2.1 | −0.02 |
| 60–107 | gdn_in | 0.077 | 0.82 / 0.93 / 0.96 | 17 / 3.7 | 0.85 / 0.97 / 1.00 | 6.0 / 2.3 | −0.02 |
| 60–107 | gdn_out | 0.075 | 0.75 / 0.91 / 0.96 | 21 / 5.0 | 0.78 / 0.96 / 1.01 | 11 / 3.2 | −0.05 |
| 60–107 | fc1 | 0.027 | 0.83 / 0.95 / 0.98 | 8.9 / 2.8 | 0.83 / 0.96 / 0.99 | 5.6 / 2.2 | −0.00 |
| 60–107 | fc2 | 0.020 | 0.85 / 0.97 / 0.99 | 2.8 / 1.5 | 0.87 / 0.99 / 1.01 | 2.4 / 1.4 | −0.01 |
| 60–107 | attn_proj | 0.010 | 0.97 / 1.00 / 1.00 | 1.2 / 1.1 | 0.98 / 1.01 / 1.01 | 1.2 / 1.1 | −0.01 |
| 60–107 | mtp | 0.0007 | 0.92 / 1.00 / 1.00 | 1.6 / 1.3 | 0.92 / 1.00 / 1.00 | 1.6 / 1.3 | −0.00 |

Attention q / gate / k / v at 60–107: noise 0.009–0.022, g r1 0.57 (k) to 0.96 (v), erank 1.3–4.7.
- "Signal" shares are fractions of trace(S) = ‖g‖² − ‖d‖². Where the noise fringe is large they exceed 1, and
  "sig neg" is then strongly negative. At 6–23 this holds for **GDN** (sig neg −0.70 to −0.86). There the
  signal's erank and top-10 % are inflated by noise, and its top-1 share is the usable number. fc1, fc2,
  attention and MTP have |sig neg| ≤ 0.15.

**Step along g's top direction at RMS 1** (medians; Muon = quintic NS5(g)·√max):

| steps | sign / Muon (A/M) | power:0.5 / Muon | sign / power:0.5 | rank-1 prediction | √(2/π·e₁·min) prediction | A/M as recorded (single tuple) |
|---|---|---|---|---|---|---|
| 6–10 | **6.6** (gdn_in 2.3, fc1 4.7, gdn_out 11.6, fc2 15.2, attn_proj 19.8) | 3.2 | 1.71 | 19.6 | 7.2 | 7.5 |
| 20–23 | **10.8** (gdn_in 6.3, fc1 10.1, fc2 16.8, attn_proj 20.6) | 6.1 | 1.76 | 18.0 | 17.6 | 11.6 |
| 60–107 | **13.0** (gdn_in 7.5, gdn_out 8.6, fc2 13.6, attn_proj 19.4) | 17.5 | 0.76 | 15.2 | 24.1 | 17.4 |

- **6–10:** the sign step follows the Gaussian-linear prediction (6.6 against 7.2), not the rank-1 one (19.6).
  sign(g) acts like g/τ plus quantisation noise, so its top-direction length grows like √e₁.
- **60–107:** the gradient is close to rank 1, and the sign step approaches the rank-1 prediction (13.0
  against 15.2), which is below the linear one. Rank-1 attention matches it exactly (attn_proj 19.8 against
  20.8 at 6–10).
- Muon's real NS5(N) step gives similar ratios: 6.8, 11.6 and 15.3 (approximate).

**First-order descent ⟨g, X⟩ at RMS 1.** The share from the top 1 % / 10 % of g's directions is a mean over
parts. The total is Σ over parts of ‖g‖·√(mn)·cos(g, X), which is the loss decrease at equal LR and RMS.

| steps | top 1 % / 10 %: sign | Muon (polar) | power:0.5 | Σ⟨g,X⟩ sign / Muon | power:0.5 / Muon | power:0.5 / sign | LM Adam / Muon / power:0.5 |
|---|---|---|---|---|---|---|---|
| 6–10 | 0.36 / 0.52 | 0.10 / 0.27 | 0.23 / 0.41 | **1.02** | **1.20** | 1.17 | 12.485 / 12.536 / 12.467 (step 10) |
| 20–23 | 0.52 / 0.63 | 0.15 / 0.30 | 0.35 / 0.49 | **1.30** | **1.51** | 1.16 | 11.049 / 12.042 / 10.906 (step 23) |
| 60–107 | 0.91 / 0.97 | 0.53 / 0.76 | 0.86 / 0.94 | **3.9** | **5.7** | 1.45 | 9.166 / 9.039 / 8.805 (60); 6.870 / 6.700 / 6.475 (107) |

- fc2 carries 44–47 % of the weight in every window, attn_proj 6–14 %.
- Weighted mean cosines over the windows: sign 0.75 → 0.69 → 0.51, Muon 0.74 → 0.53 → 0.13, power:0.5 0.88 → 0.80 →
  0.74.
- At 6–10 sign has the lower cosine on the diffuse fc1 / GDN parts (0.76–0.77 against Muon's 0.85–0.89) and the
  higher one on fc2 / attention.
- Losses: Adam 5596507, Muon 5553596, power:0.5 3798001.

**Verdict.**
- **The early gradient is not low-rank; it becomes low-rank.** At 6–10 noise is 41 % of ‖g‖², and the
  signal's top 1 % holds about half its energy (erank 220, PR 96 of 1024). fc1 and GDN are diffuse; only
  attention and MTP are rank ≈ 1. The signal concentrates as training goes on: top-1 0.61 and PR 22 at
  20–23, then top-1 0.85, erank 5, PR 2 and noise 4 % at 60–107.
- **Early, the ordering power:0.5 > Adam > Muon has the right sign, but the margins are too small.**
  sign(g) goes 6.6× (6–10) and 11× (20–23) further than Muon along the top direction, power:0.5 3.2× and
  6×. Their first-order descent beats Muon's by only 1.02× and 1.30× (sign) and 1.20× and 1.51×
  (power:0.5). Yet by step 10 Adam has lowered the loss 1.6× as much as Muon and power:0.5 1.8× as much,
  and by step 23 Adam 2.7×. power:0.5 beats sign with a 1.7× shorter top step because it stays in g's
  basis (cosine 0.88 against 0.75).
- **The longer top-direction step does not explain where Adam's lead ends.** At 60–107 the same measure
  favours sign 3.9× and power:0.5 5.7× over Muon, more than early on. Yet Adam is behind Muon from step 50,
  while power:0.5 is still ahead at 107 and falls behind only by step 200–500 (§5). The end of the lead must
  come from what first-order descent cannot see. One candidate is the top directions reaching their
  optimum (~53), after which their extra length is overshoot. The other is Adam's real m/√v step
  departing from sign(g). The next test is a curvature or line-search probe along the top directions.

## 9. One-step lookahead (jobs submitted 2026-12-11, WORKLOG §23c)

**Question.** Section 8 shows that first-order descent along the current gradient does not explain Adam's early lead
(sign(g) gives only 1.02–1.30× Muon's first-order descent, while Adam's loss drop is 1.6× by step 10 and 2.7× by step
23) nor its end (at 60–107 the first-order advantage is 3.9×, yet Adam is behind from step 50). Two hypotheses:
(a) curvature: Muon's equal steps on many noise directions pay a second-order cost; (b) once Muon's top directions
reach their optimum (~53), Adam's ~13× longer step along them overshoots, and its per-step gain collapses.
The test: take one step from a real training state with each candidate update at several step sizes and measure the
actual loss change against its first-order prediction. Second order = actual − first order.

**Runs.** Two 0.8B runs, 1 node each, steps 1–102, on the same data, schedule, GBS 512 and LR (6e-7 × step) as the
references. AdamW is 5596507's command. Muon is `muon-zero1` with GLOBAL_DP=1 on 1 node rather than 5553596 /
5566130's GDP2 on 2 nodes. That changes only the order of the bf16 gradient reduction. The Muon repeats already differ
by 0.03–0.04, and step 1–102 losses are checked against 5553596. Checkpoints are saved at 10, 25, 60 and 100
(`SAVE_STEPS`, `checkpoint.most_recent_k=-1`).

**In the run, not a separate job (deviation from the brief, for the budget).** The measurement runs inside each
training run (`LOOKAHEAD=10,25,60,100`, `train/lookahead.py`) at the end of step S+1, from θ_S. Training then
continues unchanged. A separate job would load each checkpoint again and pay a second startup per optimizer
(~2 × 8 min) plus data skipping, ~0.3 node-h more than the 1.5 budget allows. The checkpoints still make a separate
rerun possible: resume a run from checkpoint S with `LOOKAHEAD=S MAX_STEPS=S+2 EXTRA="checkpoint.load=<run>/checkpoints
checkpoint.ckpt_step=S …"`. That uses the same code path.

**Measurement at step S** (all ranks hold whole tensors; TP = PP = 1):
- θ_S = the optimizer's fp32 main weights, gathered at the start of step S+1. Every candidate is applied as
  bf16(θ_S − α·lr·u), as the optimizer does. Applying it to the bf16 weights would lose it: at lr ~1e-5 a step is
  far below bf16 resolution.
- A = training batch S+1. Its microbatches are recorded as training consumes them. A′ = the first 128 sequences of A.
  B′ = the first 128 sequences of batch S+2: held out, seen neither by θ_S nor by the update. They are pulled from the
  training iterator and served back to step S+2, so the data order is unchanged.
- G_A = training's own reduced gradient of step S+1 (all of A, LM + MTP, before clipping), all-gathered from the
  ZeRO-1 shards. G_LM(A′) and G_LM(B′) = LM-loss gradients at θ_S on exactly the evaluated subsets (MTP weight 0),
  so the first-order term −α·lr·⟨G_LM, u⟩ is exact for the measured loss.
- Candidates u (step = α·lr·u, lr = the LR of step S+1, α ∈ {0.5, 1, 2, 4}):
  - `real`: the optimizer's real step of S+1, u = −(θ_{S+1} − θ_S)/lr, including weight decay: Adam's bias-corrected
    m/√v at the Adam checkpoint, Muon's NS(Nesterov momentum)·scale at the Muon checkpoint.
  - `sign`: sign(G_A), Adam's first step, RMS 1.
  - `ns_g`: NS5 quintic of G_A · √max(m, n) per QKV part (Muon without momentum).
  - `pow_g`: U diag(σ^0.5) Vᵀ of G_A, scaled per part to ns_g's norm.
  - The other optimizer's update from the available state: at the Adam checkpoint `ns_m` = NS((1−β1)·c·G_A + β1·m′);
    at the Muon checkpoint `sign_m` = sign((1−μ)·c·G_A + μ·M′), with c = the clip factor. There is no Adam v at a
    Muon checkpoint and no Muon momentum at an Adam checkpoint.
- Scopes: all Muon matrices (2-D, not embedding or output); one kind at a time, fc2 / attn (qkv + proj) / gdn
  (in_proj + out_proj), at α ∈ {1, 4}; and `real_all` = θ_{S+1} itself (all parameters). Embeddings and norms stay
  at θ_S in the other scopes.
- Cost: about 93 forward passes of 128 sequences and 2 backward passes per step S, ≈ 3 min.

**Checks in the job log (`[lookahead]` lines, `checks.csv`).**
- Smoke: the loss of θ_S on all of batch A must equal training's logged loss of step S+1 (|Δ| < 0.01, eval vs train
  mode). This also checks that the gathered θ_S equals the model.
- bf16(θ_{S+1}) must equal the model weights exactly (0 mismatches).
- The gathered gradient norm must equal Bridge's grad norm.
- The real update must match the update recomputed from the gathered optimizer state (cos ≈ 1, norm ratio ≈ 1 per
  kind). This validates the momentum and clip factor, the NS coefficients and the √max scale used for ns_g, and the
  QKV split.
- A synthetic self-test runs at the first use: power_half singular values, QKV split.
- Afterwards, the losses of steps 1–102 should match 5553596 (Muon) and 5596507 (Adam) within the repeat spread.
  Steps 11/12, 26/27, 61/62 and 101/102 must show no jump. Steps 12, 27, 62 and 102 are where the pulled-ahead
  microbatches are served.

**Output** (`<run>/logs/lookahead/`, rank 0): `lookahead.csv` has one row per (ckpt_step, cand, scope, α), with
columns lr, rms_u, cos_gA, loss_A, loss_B, dA, dB (actual change), fo_A, fo_B (first order), so_A, so_B (= actual −
first order), fo_A_total (first order with the training gradient, LM + MTP) and eval_seqs. `checks.csv` holds the
checks above, the timings and the peak memory.

**How to read it.** (a) holds if, at S = 10 and 25 at equal α, Muon's `real` / `ns_g` show a larger positive so_B
relative to fo_B than `sign` / `pow_g`. The per-kind rows show where. (b) holds if, at S = 60 and 100, `sign` and
Adam's `real` turn from net descent at α = 0.5–1 to ascent at α = 2–4 (so ≫ |fo|) while Muon's stay descending,
concentrated in the kinds whose top directions converged first. The Adam-checkpoint rows test the same thing from
Adam's own state.

**Jobs.** See WORKLOG §23c for IDs, logs and run directories. Each job is 1 node × 0:52 (deadline at Slurm end
− 4 min). Worst case 2 × 0.87 = 1.73 node-h; expected ≈ 2 × 0.78 ≈ 1.55: startup ~8 min, 102 steps at ~15 s, 4 saves
and 4 lookaheads at ~3 min each.

### 9.1 Results (5607974 Muon / 5607975 Adam, both COMPLETED, 0:41 each = 1.37 node-h; all checks PASS)

`scripts/lookahead_summary.py` → `data/lookahead/summary.md` (all tables; per kind at α = 1 and 4; losses) and
`data/lookahead/all.csv`. Every number is the held-out B′ (128 sequences), on all Muon matrices, at α = 1 unless
stated. so = actual − first order. "gain" = −dB per unit RMS step (step = α·lr·rms_u), ×1e3.

**Validity.** Smoke |Δ| ≤ 1e-6, bf16(θ_{S+1}) mismatches 0, real-vs-recomputed cos = 1 for every kind, at every S.
Losses of 1–102: Muon GDP1 vs 5553596 (GDP2, 2 nodes) agree to < 1e-3 through step 68 and to ≤ 0.008 after
(mean +0.0009). Adam vs 5596507: max |Δ| 0.013, the same as the repeat spread (5596507 vs 5597271: 0.011). There is no
jump at 11/12, 26/27, 61/62 or 101/102. GDP1 is therefore a valid stand-in for the 2-node Muon run.

| S | ckpt | real dB (fo, so) | rms real | sign | ns_g | pow_g | other (ns_m / sign_m) | real_all | best α: real / sign / ns_g / pow_g |
|---|---|---|---|---|---|---|---|---|---|
| 10 | Adam | −0.040 (−0.046, +0.005) | 0.60 | −0.045 (−0.052, +0.007) | −0.021 (−0.029, +0.008) | −0.036 (−0.046, +0.010) | ns_m −0.024 | −0.041 | 4 / 4 / 4 / 4 |
| 10 | Muon | −0.023 (−0.024, +0.001) | 0.99 | −0.036 (−0.039, +0.003) | −0.020 (−0.024, +0.004) | −0.032 (−0.037, +0.005) | sign_m −0.043 | −0.023 | 4 / 4 / 4 / 4 |
| 25 | Adam | −0.028 (−0.034, +0.006) | 0.48 | −0.049 (−0.098, +0.049) | −0.019 (−0.019, +0.000) | −0.053 (−0.076, +0.023) | ns_m −0.012 | −0.044 | 4 / **1** / 4 / 2 |
| 25 | Muon | −0.063 (−0.063, −0.000) | 0.98 | **−0.252 (−0.215, −0.037)** | −0.049 (−0.051, +0.002) | −0.166 (−0.150, −0.016) | sign_m −0.251 | −0.067 | 4 / 4 (−0.889) / 4 / 4 (−0.772) |
| 60 | Adam | −0.022 (−0.042, +0.020) | 0.36 | +1.525 (−0.205, +1.730) | −0.003 (−0.064, +0.061) | +1.178 (−0.177, +1.356) | ns_m −0.042 | −0.060 | 1 / 0.5 (+0.60) / 0.5 / 0.5 (+0.32) |
| 60 | Muon | −0.028 (−0.047, +0.019) | 0.92 | +1.235 (−0.327, +1.562) | +0.013 (−0.064, +0.077) | +0.942 (−0.251, +1.193) | sign_m +0.452 | −0.060 | 1 (α 2: −0.022) / 0.5 (+0.68) / 0.5 / 0.5 (+0.44) |
| 100 | Adam | +0.003 (−0.029, +0.032) | 0.24 | +1.014 (−0.256, +1.271) | +0.031 (−0.069, +0.101) | +0.817 (−0.228, +1.045) | ns_m −0.007 | −0.025 | 0.5 / 0.5 (+0.35) / 0.5 / 0.5 (+0.25) |
| 100 | Muon | −0.010 (−0.104, +0.094) | 0.88 | +1.386 (−0.638, +2.024) | +0.042 (−0.137, +0.179) | +1.055 (−0.524, +1.578) | sign_m +0.758 | −0.042 | 0.5 / 0.5 (+0.58) / 0.5 / 0.5 (+0.37) |

At S = 60 and 100, sign and pow_g still ascend at α = 0.5. Their best α is below the grid.

**Training loss** (3-step means; the crossover is at step 50 in both pairs):

| window | 2–10 | 10–25 | 25–40 | 40–50 | 50–60 | 60–80 | 80–101 |
|---|---|---|---|---|---|---|---|
| Adam drop | 0.138 | **1.529** | 0.714 | 0.551 | 0.539 | 1.189 | 0.890 |
| Muon drop | 0.084 | 0.580 | **1.378** | 0.881 | 0.685 | 1.107 | 0.936 |
| Adam / Muon | 1.64 | 2.64 | 0.52 | 0.63 | 0.79 | 1.07 | 0.95 |

**Q1. Early lead (S = 10, 25): first order, not curvature.** At S = 10 every |so| ≤ 0.010. At α = 4 the loss is still
linear (Adam real: dB −0.186 vs fo −0.184), and Muon's real step has the smallest so of all (+0.001). In the same
state, sign / pow_g give 1.6–1.8× ns_g's first-order descent (Adam state: −0.052 / −0.046 vs −0.029). Adam's real step
gets 1.9× Muon's fo at 0.6× its RMS (gain 11.2 vs 3.8). By kind at S = 10:
- fc2 carries most of it (Adam state: sign fo −0.027 vs ns_g −0.012; Muon state: −0.021 vs −0.010);
- attention: ns_g ≈ 0 (−0.001 / −0.000) vs sign −0.009 / −0.005;
- GDN: ≈ equal (−0.008 vs −0.007).

Hypothesis (a), Muon paying curvature, is rejected. ns_g has a higher so/|fo| (0.17–0.28 vs 0.08–0.14), but in
absolute terms that is ≤ 0.008, a fifth of the fo gap.

At **S = 25 in Muon's state**, the sign direction descends −0.252 (fo −0.215) and pow_g −0.166, against ns_g −0.049
and real −0.063. so is negative (−0.037; fc2 −0.009, attn −0.004), and the gain grows to −0.889 at α = 4. The extra is
in fc2 (sign fo −0.113 vs ns_g −0.024) and attention (−0.062 vs −0.004), not in GDN (−0.013 vs −0.005). So at step 25
Muon is still on the plateau that Adam left in steps 15–20 (Adam drop 12.18 → 11.38). Its gradient spectrum is steep:
pow_g's fo is 3.6× ns_g's in fc2 (−0.087 vs −0.024) and 6× in attention. NS spreads the step equally over all
singular directions, so the top ones get little of it. In Adam's state at S = 25 the same sign step already pays so/|fo| = 0.5 and turns to ascent at
α = 4 (+0.078): Adam has fitted those directions.

**Q2. Later (S = 60, 100): Adam's real step avoids the overshoot by shrinking.**
- **Step size.** Adam's real RMS goes 0.60 → 0.48 → 0.36 → 0.24 (S = 10 → 100). Its m/√v falls with the
  per-coordinate signal-to-noise ratio; β2 = 0.95. Muon's stays at 0.99 → 0.88. The applied RMS step is
  3.6e-6 / 7.2e-6 / 1.3e-5 / 1.5e-5 for Adam (it grows 4× while lr grows 10×) and 5.9e-6 / 1.5e-5 / 3.3e-5 / 5.3e-5
  for Muon. Gain per unit step: Adam 11.2 / 3.9 / 1.7 / −0.2, Muon 3.8 / 4.3 / 0.8 / 0.2.
- **Overshoot.** From the same state as Adam's real step (−0.022 at S = 60), sign overshoots +1.53 even at α = 0.5
  (RMS 0.5) and pow_g +1.18. Most of it is in fc2 (sign +0.52 / +0.73 in Adam's / Muon's state), then attention, with
  GDN least.
- **Best α.** Both real steps sit near their optimum: best α = 1 at S = 60 and 0.5 at S = 100. At S = 60 Adam's
  α = 2 gives ≈ 0 (+0.007) while Muon's still gives −0.022, at a 2.6× larger step. Curvature per unit RMS² (from α = 2)
  is 0.14 for Adam's real direction vs 0.016 for Muon's at S = 60, and 0.15 vs 0.030 at S = 100. Adam's step lies in
  directions 5–9× sharper.
- **Answer.** The optimal step for Adam-like directions has collapsed by S = 60 (best α of sign / pow_g < 0.5).
  Adam's real step stays stable only because v shrinks it. Muon's real step tolerates ~1–2× because its direction is
  flat.

**Q3. Crossover at ~50.** It is mainly a delay, not Adam stalling.
- Adam fits the low-rank top directions in steps 10–25 (drop 1.53 vs Muon 0.58).
- Muon fits the same directions about 15 steps later, in 25–40 (1.38 vs 0.71). Muon's state at S = 25 still offers
  −0.25 along sign; at S = 60 it overshoots like Adam's (+1.24). That fits Muon's top directions reaching their
  optimum at ~53.
- During 25–50, Adam's step has already shrunk (RMS 0.48 → 0.36, gain/step 11 → 4 → 1.7), so it gains 0.051 per step
  against Muon's 0.090. The lookahead agrees: real_all at S = 25 is −0.044 (Adam) vs −0.067 (Muon).
- After 60 the per-step gains are about equal: training 60–101 Adam / Muon = 1.07 / 0.95; real_all −0.060 / −0.060
  at S = 60 and −0.025 / −0.042 at S = 100.

So "Adam's useful step shrinks after its top directions are fitted" holds. "Muon keeps gaining in the bulk while
Adam stalls" is only weakly supported, at S = 100 on one batch. Muon's lead at 50–60 comes from finishing the top
directions with a step that has not shrunk.

**Q4. Caveats.**
- GDP1 vs GDP2: none (above).
- Single batch per S: B′ is 128 sequences, and the scale of fo/so noise is ~0.005–0.01 (|so| at S = 10, the
  non-monotone so in α). Differences below ~0.01 (e.g. real at S = 60, −0.022 vs −0.028) are not resolved.
- bf16 application: a step at α = 0.5 is near bf16 resolution, so so(α = 0.5) contains rounding noise. Curvatures
  are therefore taken from α = 2.
- The candidates other than `real` are single-batch G_A without momentum. Their overshoot partly reflects the
  missing noise averaging.
- One seed per optimizer, and one model size (0.8B).

## Files

- `scripts/extract_early.py`: steps 1–300 of all runs → `data/steps.csv` (LR, LM, MTP, grad norm, GBS)
  and `data/crossover.md` (crossover table, same-optimizer checks, curves at selected steps).
- `scripts/gnorm_fall.py` → `data/gnorm_fall.md`.
- `data/front-fine/{0.8b,9b,35b}/`: `pingpong_front.py` output (24-step windows centred on 12…144, 200, 300)
  for the ppmon runs 5566130 (to 500), 5567307 and 5567432. The command is in WORKLOG §23.
- `scripts/muon_descent_share.py` → `data/muon_descent_share.md`.
- `scripts/grad_spectrum.py`: GPU part (job 5606497) → `data/spectrum/spec_w*_p*.csv`, `replay_p*.txt`;
  `--summarize data/spectrum` (stdlib) → `data/spectrum/summary.{md,csv}` (§8).
- `train/lookahead.py` (repo, used by `LOOKAHEAD=`) → `<run>/logs/lookahead/{lookahead,checks}.csv` (§9).
- `scripts/lookahead_summary.py` (stdlib; imports `extract_early.read`) → `data/lookahead/{summary.md,all.csv}` (§9.1).
- Standard library Python only (`python3 -I`). `pingpong_front.py` needs `python3.11`.
