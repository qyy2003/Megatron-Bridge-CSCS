# A sliding-mode boundary layer for Muon (`MUON_SPECTRAL=bl:<k>`), 2026-12-09

**Hypothesis (lead's brief).** Muon moves every singular direction of its Nesterov momentum N by the same
length, like a relay (sign) controller, so directions near their optimum chatter (ping-pong: the step
overshoots and the next gradient along it flips sign; on 0.8B by step 500 the top 50% of ranks hop with
≥ 90% of directions uphill, run 5566130, `analysis/2026-12-08-pingpong-scaling/`). A sliding-mode
**boundary layer** replaces the sign by a saturation inside a layer whose width is set by the curvature.
We measure what that does to the loss. Budget about 10 node-hours. WORKLOG §18.

**Note (2026-12-10, user decision):** BL is optional and had no lasting gain, so it must not affect other runs. Its
code moved out of `muon-spectral` into the optional set `muon-boundary-layer`
(`patches/optional/muon-boundary-layer/megatron-lm/0001-muon-boundary-layer.patch`, on top of `muon-spectral`, which
is back to the monitor runs' version). `launch.sh` adds the set only for `MUON_SPECTRAL=bl:<k>`; the tests of
section (f) are now `tests/test_muon_boundary_layer.py`. `muon-spectral` + the new set give the same two files as the
snapshot of the runs below (`…_p-aa83e8f809c2`), byte for byte (WORKLOG §18, last rows). Where this README says
"patch set `muon-spectral`" or "section (f) of `tests/test_muon_spectral.py`", read the new set and file.

Code (2026-12-09): patch set `muon-spectral` (`patches/optional/muon-spectral/megatron-lm/0001-muon-spectral.patch`),
class `BoundaryLayerAdapter` (a subclass of the gain-0 monitor `SpectralStepAdapter`, same rank bins,
same log file and columns plus eight), `launch.sh MUON_SPECTRAL=bl:<k>` (run name `-spec-bl<k>`).
Unit tests: section (f) of `tests/test_muon_spectral.py`. The numpy simulations used to derive κ, the
estimator and the test parameters are in `scripts/` (CPU only, seconds).

## 1. The rule

Per separately orthogonalized matrix part (Q, K, V are separate parts) and step, from the
eigendecomposition of N's Gram matrix on the smaller side (as the monitor already does):
N = Σ σ_i u_i v_iᵀ, e_i = u_i v_iᵀ, sorted by σ and binned by rank (largest; to 1, 2, 5, 10, 25, 50, 100%).
Muon's update is O = NS5(N) · c_m (c_m = Muon's scale √max(m, n) here); its part along e_i is
o_i = ⟨O, e_i⟩ (Newton-Schulz keeps the singular vectors; o_i ≈ 0.7–1.2 · c_m), so Muon's step length
along e_i is lr · o_i. The applied update is O V diag(f) Vᵀ (one-sided on the smaller side, exactly as
the adapt factors), i.e. o_i → f_i o_i, with

    f_i = min(1, k κ σ_i / (H_b lr o_i)),   κ = 1 / (1 − μ),

that is min(Muon's step, k × the deadbeat step κ σ_i / H_b) divided by Muon's step. f = 1 (plain Muon
along e_i) where the bin has no curvature estimate yet or H_b ≤ 0. If every f is 1 the update tensor is
returned untouched (bit-identical to Muon; tested with k = 1e30).

**Units.** σ_i is in gradient units (loss/weight), H_b in loss/weight², κ dimensionless, so κσ/H is a
length in weight units, as is lr · o_i (lr multiplies the dimensionless update in `p -= lr · O`).

### κ (flaw in the brief, fixed)

The brief suggested κ = 1 − μ "if the buffer is M ← μM + G". Megatron's Muon (emerging_optimizers
`OrthogonalizedOptimizer.step`) uses an **EMA** buffer: `M.lerp_(G, 1 − μ)`, i.e. M ← μM + (1 − μ)G, and
Nesterov N = (1 − μ)G + μM. N has DC gain 1: σ_i is already a slope (the slope-conversion κ would be 1
here). But the deadbeat and stability claims of the brief need a different κ. Inside the layer the loop
along one direction of curvature h is linear: x' = x − (a/h) N with a = kκ. In the state (x, y = M_prev/h):

    [x']   [1 − a(1 − μ²)   −a μ²] [x]
    [y'] = [1 − μ              μ ] [y]       trace = (1 + μ)(1 − b),  det = μ (1 − b),  b = a (1 − μ).

- b = 1: trace = det = 0, the matrix is nilpotent: **deadbeat**, any state reaches the optimum after
  **two** steps (from rest: x → −μx → 0; the first step overshoots by design).
- Jury: stable for 0 < b < 2(1 + μ)/(1 + 2μ) = **1.345** at μ = 0.95 (and |det| < 1 always there).

So **κ = 1/(1 − μ) = 20** makes b = k: k = 1 deadbeat, stable for k < 1.345, as the brief states. (In the
sum convention M ← μM + G this is κ = 1.) With κ = 1 ("σ is the slope") the loop would be b = 0.05k:
at k = 1 eigenvalues of modulus 0.95, an oscillation decaying by 5% per step. Checked numerically
(`scripts/bl_scalar.py`: κ = 20 gives |x| = 0.95, 0, 0 …; k = 1.3 converges, 1.35 diverges) and in the
unit test (f2) with the real Newton-Schulz and adapter on a 64×128 matrix: after step 1 |x|/|x₀| = μ,
after step 2 < 1e-4; k = 0.5 follows the scalar recursion (0.025, 0.4506, 0.4512) to 1e-4.

A pure period-2 hop of amplitude A = h·lr/2 has |N| = (1 − μ)(1 + 2μ)/(1 + μ) · A = 0.074 A, so
f = 0.74 k: **every hopping direction is inside the layer at k = 1** (whatever its curvature), and Muon's
relay limit cycle is not a fixed point of the BL loop.

### Curvature H_b: out-of-sample secant, instrumental variable (flaw in the brief, fixed)

The directions S_{t−1} of N_{t−1} (larger-side vectors U, fp32, m·n·4 bytes, and smaller-side V, k²·4)
are kept two steps. On step t: slopes s_i = ⟨G_t, e_i⟩; displacement during step t
p_i = −lr_t ⟨O_t^applied, e_i⟩ − d⟨W_t, e_i⟩ (sign: the weights move by −lr·O; the second term is
decoupled weight decay, W ← (1 − d)W with d = lr·wd, applied before `orthogonalize`; W_t is recovered
from the decayed weights); the momentum before G_t, z_i = ⟨M_{t−1}, e_i⟩ = (⟨N_t, e_i⟩ − (1 − μ²)s_i)/μ².
On step t + 1: dg_i = ⟨G_{t+1}, e_i⟩ − s_i. Neither G_t nor G_{t+1} chose the directions. Per part and
bin, sums over the bin's directions are averaged over steps (β = 0.9):

    OLS = EMA(Σ dg p) / EMA(Σ p²)        (the brief's estimator)
    IV  = EMA(Σ dg z) / EMA(Σ p z)
    H_b = min(IV, OLS) where IV > 0, else OLS.

**Why not OLS alone.** G_t's noise enters s_i and, through N_t (weight 1 − μ² = 0.0975, times κ inside
the layer), p_i: errors in variables, E[dg p] = h E[p²] + κk(1 − μ²)σ²/H. In the scalar loop with exact H
in pure noise OLS reads 1.15 h at k = 1 and 1.65 h at k = 0.5; with H in the loop 1.3–3 h
(`scripts/bl_scalar2-4.py`, 10 directions pooled). The instrument z is fixed before G_t and G_{t+1},
so IV is unbiased (pooled: 1.00–1.08 h). OLS's bias is one-sided, so an IV above OLS is weak-instrument
noise: the cap. (A side effect worth knowing: OLS's upward bias lowers the effective gain, which in the
scalar loop gave a *lower* loss than the unbiased IV, e.g. k = 0.5: 0.55 vs 1.3 in units σ²/h², because
for stationary noise the best gain is below deadbeat. The k = 1 vs 0.5 runs probe exactly this.)

### Known limits of the design (not fixed; read the logs with them in mind)

1. **Curvature coupling between rotating directions.** The per-bin secant is exact when the curvature is
   isotropic in the subspace the step moves in (unit test f3: OLS = IV = h to 1e-3 through
   TensorParallelMuon with weight decay and QKV parts; noisy isotropic toy: within 2%). When the
   curvature is anisotropic *and* the momentum's directions rotate between steps (hopping, low noise),
   displacement outside a bin's directions changes the slopes along them: in numpy toys with curvature
   10 on 7 rank-1 directions and 1 elsewhere, bin estimates were 0.4–2× the truth and sometimes
   negative (`scripts/rank1_toy.py`); a 100× stiff block made the bulk bins read 0.4–0.7× (stiff leak plus
   the in-sample orientation of the bulk directions). The unit test prints this case as INFO.
2. **The worst case is not plain Muon.** f ≤ 1 caps the step at Muon's, but an overestimated H_b makes the
   step along that bin shorter than the deadbeat step (slower learning there); an underestimate (or a
   k_eff > 1.345) saturates at Muon's step.
3. **The uphill share is not a chatter measure for this controller.** The deadbeat path overshoots once
   by design (x → −μx → 0), and the monitor scores the largest-momentum directions, so in the noisy
   isotropic toy the uphill share *rises* (Muon 0.84–0.92 → BL k = 1 ≈ 1.0) while the loss falls 7–28×
   and the slope magnitude after the step (`abs_after`, the chatter amplitude) falls 2.7–5.5× (k = 0.5:
   8–16×). Compare runs on loss, validation and `abs_after`; uphill only alongside.
4. Directions are kept as fp32 U (m×n) and V (k×k) for two sets per part: about twice to three times the
   monitor's memory (0.8B monitor: 0.59–0.68 GB per GPU, 28 GB free). Time: the k×k eigendecomposition
   (already in the monitor) dominates; BL adds about six fp64 m·n·k products per part (timing rows
   "NS5+bl" in the unit-test log).

## 2. Tests (`tests/test_muon_spectral.py` section f; 1 node debug, job 5574626)

| Check | What it pins down |
|---|---|
| f1: factors against a direct SVD (96×64, 64×96), μ = 0.9 | formula, κ = 1/(1 − μ), o_i, sides of the one-sided product |
| f1: no estimate yet → the update tensor itself | f = 1 fallback |
| f2: k = 1 deadbeat (|x| → μ|x₀| → < 1e-4), k = 0.5 = scalar recursion | κ, units, sign |
| f3: TensorParallelMuon, noiseless isotropic quadratic, wd 0.1, QKV split | secant, lr from the group, weight-decay term, QKV weights |
| f4: k = 1e30 through TensorParallelMuon → weights bit-identical to plain Muon; log header and counts; no Nesterov refused | "k huge = Muon", log |
| f5: noisy isotropic quadratic (h = 1 and 4, noise 1e-4·√h, lr 0.01 where Muon hops): H within 10% in every bin (Muon and BL); BL k = 1 loss < 0.5×, `abs_after` < 0.6× Muon's | estimator, effect |
| f6: state (H sums) saved at step 50 and loaded | restart |
| INFO: uphill shares, OLS bias, k = 0.5, anisotropic toy, timing per shape | documentation |

Plus the 124 checks that existed (spectral, damp, adapt, stagger).

Results (5574626): factors = direct SVD to 2.5e-7; deadbeat 0.950000 → 2.4e-6; secant through
TensorParallelMuon exact to 4.4e-7; k = 1e30 bit-identical. Noisy isotropic toy:

| h | Controller | loss (last 200) | `abs_after` | uphill | H/h per bin |
|---|---|---:|---:|---:|---|
| 1 | Muon | 1.56e-3 | 64.3 | 0.925 | 0.998–1.000 |
| 1 | BL k = 1 | 1.93e-4 | 24.4 | 1.000 | 0.998–1.002 |
| 1 | BL k = 0.5 | 5.8e-5 | 8.4 | 0.992 | 0.97–1.07 (OLS up to 1.29) |
| 4 | Muon | 6.33e-3 | 259.7 | 0.828 | 1.000–1.001 |
| 4 | BL k = 1 | 1.93e-4 | 48.8 | 1.000 | 0.998–1.002 |

Anisotropic toy (INFO, curvature 10 on 7 rank-1 directions): Muon reads H 12.5–12.7 in the stiff bins,
BL k = 1 3.1–11.1; loss 4.51e-3 vs 4.80e-3. Time per part (BL vs gain-0 monitor): 7168×1024 15.6 vs
12.8 ms, 1024×3584 13.6 vs 12.0, 2048×1024 12.8 vs 11.9 ms.

## 3. Runs (all `MAX_RESUBMITS=0`, Requeue off at submission, chained with `--dependency=afterok`)

Code snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2` (patch sets muon-zero1, muon-spectral).
Production command = 5566130's (`analysis/2026-12-08-pingpong-scaling/RUNS.md`) with only
`MUON_SPECTRAL` changed: `OPTIMIZER=muon-zero1 GLOBAL_DP=2 MUON_SPECTRAL=bl:<k> MAX_RESUBMITS=0
EXP_SUFFIX=ppmon EXTRA="dist.distributed_timeout_minutes=90" MODEL=0.8b MBS=2 MAX_STEPS=1000
EVAL_INTERVAL=500 SAVE_INTERVAL=500 WALLTIME=03:00:00 ./launch.sh train 2 1T`; the generated training
arguments differ from 5566130's only in the spectral overrides and the run paths.

| # | Job | What | Nodes × time | Worst case (node-h) | Status |
|---|---|---|---|---:|---|
| 1 | 5574626 | unit tests (debug) | 1 × 0:15 | 0.25 | **ALL PASSED**, 142 checks (124 + 18 bl), 2:18 (0.04 node-h) |
| 2 | 5574627 | 0.8B smoke `bl:1`, 30 steps (debug), afterok 1; compare losses with 5566130 / 5565994 | 2 × 0:15 | 0.50 | COMPLETED 10:53 (0.36 node-h); step 30 loss 11.5694 vs 11.5692 |
| 3 | 5574628 | 0.8B `bl:1`, 1,000 steps, afterok 2 | 2 × 3:00 | 6.00 | COMPLETED 2:28:13 (4.94 node-h); val 2.8961 / 2.4313 at 500 / 1,000 |
| 4 | 5574629 | 0.8B `bl:0.5`, 1,000 steps, afterok 2 | 2 × 3:00 | 6.00 | COMPLETED 2:26:14 (4.87 node-h); val 2.8956 / 2.4338 |
| | | **total** | | **12.75** | **10.22 actual** (sacct) |

**Results: `RESULTS.md`** (paired loss per block, controller activity, chatter, interpretation, node-hours).

Runs: `train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-bl{1,0.5}-gdp2-max1000-ppmon` (smoke:
`…-spec-bl1-gdp2-max30-ppmon-smoke`) under `/capstor/scratch/cscs/yqin/mbcscs/runs/`; logs
`logs/mbcscs-<run>-<job>.log`, per-step BL log `<run dir>/logs/spectral_adapt/adapt_r<rank>.csv`.

**WALLTIME 3:00, not the brief's 2:50.** `launch.sh` sets `train.exit_duration_in_mins = WALLTIME − 15`;
2:50 leaves 2:35, against 5566130's 2:29 elapsed before BL's extra time. 3:00 is also what 5566130 used.

**Baselines.** 5566130 (same command, gain-0 monitor = plain Muon): validation 2.9114 at 500, 2.4311 at
1,000. Smoke reference 5565994 (30 steps, same seed and data).

**Isolation of the queued 35B continuation (5574242).** A job runs `train/`, `tools/`, `conf/` and
`patches/` from the read-only content-addressed copy `src-<hash>` made by `launch.sh` at submission
(5574242: `src-72800ad22c8b`), and builds its Megatron snapshot from that copy's patches
(`…_p-<hash of the patches>`); Slurm keeps its own copy of the batch script. Editing the working tree's
patch therefore cannot change 5574242 (5574241 had already completed).

## 4. Reading the results

Per step, shape group and bin, `adapt_r<rank>.csv` has the monitor's columns (`after`, `abs_after`,
`before_in`, `uphill`, `dirs_after` … as in 5566130, so `scripts/pingpong_front.py` of the 2026-12-08
campaign reads it), `sum_c` / `min_c` = sum / minimum of f, and: `f_lt1` (directions with f < 1),
`hhat` (sum over the group's parts of H_b, parts with an estimate: `hhat_parts`), `sec_dirs` and this
step's secant sums `dg_p`, `p_p`, `dg_z`, `p_z` (OLS vs IV per group can be recomputed from them).
To compare: validation at 500 / 1,000 against 5566130; `abs_after / dirs_after` and `uphill / dirs_after`
per bin against 5566130's; share of f < 1 per bin over training; H_b per bin and its OLS/IV ratio.
