# Does Dion keep applying the same subspace?

Experiment of 2026-11-21 on Qwen3.5-0.8B, the first on account `d135` (vCluster Daint). Jobs are in
`WORKLOG.md` §13, and the W&B runs in project `qwen35-0.8b-cscs` (`dion/*` charts). `scripts/analyze.py`
builds the CSVs and figures from the run directories and Slurm logs, without W&B.

**The question.** The momentum changes little from step to step. So the rank-r subspace that Dion's
power iteration finds may be nearly the same every step, and the rest of the spectrum may wait.
Is that why Dion r=1/4 trails Muon (+0.165 at step 500 on 0.8B; see
`../2026-10-30-spectral-weighting/REPORT.md`)?

## Answer in short

1. **The subspace is sticky, as suspected.**
   - In C′ (Dion r=1/4 at Muon's step size), 95–98% of each step's subspace was already applied
     in the step before (overlap 0.946–0.978 over the whole run).
   - The stickiness comes from the error feedback itself. `M = B − (1−μ) P Rᵀ` leaves 95% of what
     was applied in the buffer. In the unit test the overlap reaches 0.945 by step 30 even with
     independent random gradients every step.
2. **But it is not stuck.**
   - Only 33–39% of the subspace survives 25 steps. The subspace drifts by ~5% per step
     (0.955²⁵ ≈ 0.32), the momentum's own time scale (1/(1−μ) = 20 steps).
   - The power iteration finds nearly the best rank-r subspace of the buffer: 92–98% of the most
     any rank-r subspace could capture.
3. **Making the subspace change faster, at the same rank and traffic, does not help.**
   - **Random 1/2** spends half the rank on fresh random directions every step. The overlap with
     the previous step falls from 0.95 to 0.59, but the loss is the same: validation 3.041 vs
     3.033, train loss +0.010 at step 500.
   - **Draining** removes 50% or 100% of the applied part from the buffer, instead of 5%. That is
     far worse: +0.30 and +0.85 at step 500.
   - Draining also removes the momentum on the applied directions. The step then follows the top
     directions of the current gradient: 86–93% of the buffer fits in rank r. These two runs
     measure what momentum is worth, not what turnover is worth.
4. **What limits Dion is the rank, not a frozen subspace.**
   - The share of the buffer that *any* rank-1/4 subspace can hold falls from 0.79 (step 25) to
     0.53 (step 500).
   - In the MLP it is down to 0.44–0.46. MLP fc2 also has the fastest drift: only 17% of its
     subspace survives 25 steps.
   - The rest of the spectrum is reached, slowly. There is simply more of it than r directions
     per step can carry.
   - This is the October conclusion ("most of Dion's gap is the rank"), now with a direct
     measurement behind it.
5. **The Daint rerun reproduces the October run.**
   - C′ vs C: validation 3.0325 vs 3.0305, train loss within 0.002 throughout.
   - Same seed and data order. So differences of ~0.01 between runs here are real, not noise from
     the cluster or reruns. The spread across seeds is still unmeasured.

## The runs

All runs use the October run C setup: 0.8B, 2 nodes, GLOBAL_DP=2, MBS 2, GBS 512, rank 1/4,
`DION_SCALE=2` (Muon's update size), 500 steps of LR warmup, validation at 250 and 500. Every run has
diagnostics every 25 steps (`DION_DIAG=25`). They are measured on the global buffer, which is
summed across the two instances on those steps only.

| Run | Change (patch `dion/0002`) | Overlap with the previous step | What it tests |
|---|---|---|---|
| C′ | none (the Daint rerun of C) | 0.95 | the baseline and the measurement |
| random 1/2 | `DION_RANDOM=0.5`: r/2 power-iteration directions + r/2 fresh random directions (same seed on both instances) | 0.59 | more coverage of the rest of the buffer, with momentum kept |
| drain 0.5 | `DION_DRAIN=0.5`: `M = B − 0.5 P Rᵀ` | 0.67 | faster turnover by removing what was applied |
| drain 1.0 | `DION_DRAIN=1.0`: `M = B − P Rᵀ` | 0.69 | the extreme |

The diagnostics are means over the Dion matrices. Each is one fp64 computation per matrix, the same
on both instances. They leave the update bitwise unchanged (unit test).

| Diagnostic | Definition |
|---|---|
| overlap with the previous step | ‖orth(Q_{t−1})ᵀ orth(R_t)‖²/r: share of this step's right subspace that the previous step applied |
| overlap with 25 steps earlier | the same against the subspace at the previous diagnostic step |
| served | ‖R‖²/‖B‖²: share of the buffer that the step's subspace holds |
| top-r | sum of the r largest σ² of B / ‖B‖²: the most any rank-r subspace could hold (served ≤ top-r) |

## Results

![Loss vs Muon](figures/loss_vs_muon.png)

![Loss vs C′](figures/loss_gap.png)

| Run | Val 250 | Val 500 (gap to A) | Train LM gap to A at step 50 / 200 / 500 | MTP loss at 500 | Median step |
|---|---|---|---|---|---|
| A Muon (October) | 4.206 | 2.924 | – | 3.283 | 7.47 s |
| B Dion r=1 (October) | 4.049 | 2.862 (−0.063) | −0.05 / −0.09 / −0.065 | 3.220 | 7.52 s |
| **C′ Dion r=1/4 ×2** | 4.343 | **3.033 (+0.108)** | −0.39 / +0.16 / +0.106 | 3.401 | 7.49 s |
| C Dion r=1/4 ×2 (October) | 4.340 | 3.031 (+0.106) | −0.39 / +0.16 / +0.104 | 3.400 | 7.56 s |
| random 1/2 | 4.399 | 3.041 (+0.116) | −0.32 / +0.20 / +0.115 | 3.410 | 7.54 s |
| drain 0.5 | 4.538 | 3.335 (+0.410) | −0.45 / +0.26 / +0.395 | 3.677 | 7.43 s |
| drain 1.0 | 5.089 | 3.883 (+0.958) | −0.26 / +0.70 / +0.956 | 4.162 | 7.52 s |
| G Dion r=1/4 (October) | 4.586 | 3.089 (+0.165) | +0.61 / +0.40 / +0.165 | 3.538 | 7.51 s |

Train loss and MTP loss are 10-step means. MTP acceptance is in W&B only and not tabulated.

![Diagnostics](figures/diagnostics.png)

| Run, step 500 | Overlap with the previous step | Overlap with 25 steps earlier | Served | Top-r |
|---|---|---|---|---|
| C′ | 0.945 | 0.328 | 0.487 | 0.526 |
| random 1/2 | 0.590 | 0.332 | 0.488 | 0.562 |
| drain 0.5 | 0.672 | 0.419 | 0.821 | 0.861 |
| drain 1.0 | 0.690 | 0.532 | 0.908 | 0.927 |

- **Random directions change the step but not what it covers.**
  - The step-to-step overlap drops to 0.59.
  - The 25-step overlap and the served share are the same as C′ (0.332 vs 0.328, 0.488 vs 0.487).
  - The random half lands mostly on the strongest directions outside the tracked half. The
    sketch B·Ω is weighted by the singular values, so the step covers about what the tracked
    directions would have covered anyway.
  - The tracked rank is halved, and random 1/2 trails C′ by 0.05–0.07 from step ~50 to ~300. The
    difference shrinks to +0.010 at step 500.
- **Draining concentrates the buffer instead of spreading the step.**
  - With the applied part removed, the buffer is mostly the latest gradient. Its top-r share rises
    to 0.86–0.93.
  - The step follows the gradient's dominant directions with little averaging, like run D of
    October (top 1/4 of the directions, no error feedback).
  - drain 0.5 is ahead of C′ around step 50, then falls behind for good. This is the same early
    lead and crossover as D, E and C in October.
- **Step times are unchanged** (7.43–7.54 s). The random columns and the diagnostics cost nothing
  measurable at an interval of 25.

**By module (C′).** Matrix shapes map to modules: the MTP layer's matrices share the shapes of the
main layers.

![Diagnostics by module](figures/diag_by_module.png)

| Module (shape), step 500 | Overlap with the previous step | Overlap with 25 steps earlier | Served | Top-r |
|---|---|---|---|---|
| MLP fc1 (7168×1024) | 0.965 | 0.408 | 0.416 | 0.458 |
| MLP fc2 (1024×3584) | 0.924 | **0.167** | **0.390** | **0.442** |
| GDN in_proj (8224×1024) | 0.961 | 0.397 | 0.495 | 0.531 |
| attention QKV+gate (5120×1024) | 0.951 | 0.436 | 0.675 | 0.699 |
| out projections, GDN + attention (1024×2048) | 0.936 | 0.330 | 0.592 | 0.627 |

- **The MLP has the widest buffer.** At step 500 only ~45% of it fits in rank 1/4.
- **Attention QKV is the most concentrated.** It held ~100% up to step 150 and 70% at step 500.
- **This ordering matches October:** the largest backlogs were in fc1/fc2, and the loss gap was
  largest in the MTP head's MLP.
- **The spectrum widens throughout warmup.** The top-r share falls in every module from step ~50
  on. So the rank needed grows during training, at least at this scale.

## Caveats

- **One seed per run.** The rerun matches C to 0.002, but that is the same seed and data order. A
  difference of 0.01 (random 1/2) is small enough that another seed could reverse it. The
  conclusion rests on the 25-step overlap and the served share being unchanged, not on that
  number.
- **All 500 steps are LR warmup.** This is the same limitation as in October.
- **Drain is confounded with momentum.** It changes the turnover and the momentum on the applied
  directions together. The random arm is the clean turnover test.
- **The overlaps use the right subspace only** (Q, R), not the left one (P).
- **A gradient-norm spike at step 347** (0.74 vs ~0.18) concentrated C′'s buffer for a moment. That
  is the bump in served and top-r at step 350. There was no loss spike.
- **Data stalls were short.** The longest data wait was 29–87 s per run (iopsstor), with no
  multi-minute stalls this time.
- **Cost.** 4 runs × 2 nodes × 1.39–1.41 h = 11.2 node-hours, plus 0.8 for the smokes and the unit
  test. That is 12.0 of the day's 23-node-hour budget.

## Recommendations

1. **Drop subspace-turnover tricks**: random directions, or more drain. Neither recovers any of
   the rank gap, and drain costs the momentum. The §11 proposal ("r/2 power + r/2 random") is
   answered.
2. **Spend rank where the buffer is wide.**
   - This needs a per-module rank: MLP fc1/fc2 (and the MTP MLP) 1/2, attention QKV 1/8.
     Cross-datacenter traffic stays about the same, since (m + n)·r changes little overall.
   - It needs a small `dion/0003` option (rank fraction per name pattern).
   - Test it on 0.8B against C′: one run of ~2.8 node-hours.
3. **Measure rank need past warmup.** The top-r share is still falling at step 500. One C′ run to
   ~2,000 steps, with the diagnostics on, would show whether it settles (~11 node-hours on 2
   nodes).
4. **Keep `DION_DIAG=25` on in future Dion runs.** It costs no measurable step time and makes rank
   decisions checkable.

## Files

- `data/summary.csv`: one row per run (validation, train loss at steps 25–500, MTP, step time,
  maximum data wait, diagnostics at 500).
- `data/runs.csv`: per-step LM and MTP loss of the four new runs.
- `data/diag.csv`: diagnostics per run, step and shape (`all` = mean over matrices).
- `scripts/analyze.py`: rebuilds all of the above from the run directories, the Slurm logs and the
  October CSVs.
