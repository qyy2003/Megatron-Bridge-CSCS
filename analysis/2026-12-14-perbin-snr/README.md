# Why does the 0.8B clean-hop front recede at constant LR? Per-bin SNR, step response and basis persistence (2026-12-14)

WORKLOG §25. Code: `train/perbin.py` (measurement, in the training run), `tests/test_perbin.py` (unit tests),
`scripts/perbin_summary.py` (tables). launch.sh knob `PERBIN=<first>:<count>`.

## Question

At constant LR (3e-4, GBS 512) the Muon ping-pong front of 0.8B (deepest rank bin whose uphill share is ≥ 0.9 in the
measure-only monitor `MUON_SPECTRAL=adapt:0:1`) recedes: the 25–50% bin falls from 0.946 to 0.883 uphill between
steps 1,000 and 1,566 and the front moves from 50% to 25% after ~1,100 (run 5566130 → 5592285;
`analysis/2026-12-09-moe-pingpong-noise/README.md` "0.8B long horizon"). On 9B and 35B the whole-model gradient
noise scale B_simple / B explains the front; on 0.8B it is flat (0.134–0.142). The toy theory
(`analysis/2026-12-08-pingpong-scaling/THEORY.md`) needs ρ = hη/σ ≈ 10 per direction for a clean hop. Which
per-direction ingredient falls in the deep bins?

- **H-a signal concentration**: per-bin SNR falls in the deep bins (the signal collapses onto the top directions)
  while the whole-model ratio stays flat.
- **H-b curvature flattening**: the per-bin deterministic gradient response to the step (∝ h·η) falls in the deep bins.
- **H-c basis instability**: the singular directions of the deep bins rotate faster between steps, so the hop cannot
  build up.

## Method

Three 2-node jobs (GLOBAL_DP = 2, as the source runs; the layer-wise Muon checkpoint is fixed-DP), each loading one
checkpoint of the series and training 17 steps with the original schedule, monitor on (K = 1), no checkpoint saved.
The first 16 iterations after the load are measured; the 17th only closes the monitor line and the next-batch
projection of the last measured step.

Per Muon matrix (attention QKV split into Q / gate / K / V as Muon orthogonalizes it), at the end of each measured
iteration t, in the singular basis U S Vᵀ of the Nesterov momentum N_t = μ M_t + (1 − μ) g_t (g_t = the clipped
gradient the optimizer used; the monitor's basis and bins: rank 1, to 1, 2, 5, 10, 25, 50, 100%), per direction i:

| quantity | definition | what it tests |
|---|---|---|
| s_i | u_iᵀ G v_i, G = reduced gradient of step t (both instances' halves, pre-clip) | signal + full-batch noise |
| n_i | u_iᵀ (G_own − G) v_i, G_own = this instance's half-batch gradient (xdc-gradstat copy); n_i = (G_a − G_b)/2, E n_i² = σ_i² (full-batch noise) | noise |
| SNR (bin) | (Σ s² − Σ n²) / Σ n² (bias-corrected); signal / noise share = the bin's share of Σ(s² − n²) / Σ n² | H-a |
| d_i | u_iᵀ (G(θ_t; B_t) − G(θ_{t−1}; B_t)) v_i: the same microbatches re-evaluated (forward + backward, training's loss and gradient sync) after the actual step | H-b |
| ρ (bin) | √(Σ d² / Σ n²) = RMS response / RMS noise; also ρ_m = −mean d / rms σ (signed), ρ_x = other-batch estimate from the next step's gradient (√((Σ(s_next − s)² − 2Σσ²)/Σσ²)), dnoise = batch-noise share of d² | H-b, compare with ≈ 10 |
| overlap(t, t+L) | Σ_{i ∈ bin at t} Σ_{j ∈ bin at t+L} (u_i·u_j)² / k (same for V; L = 1, 5); "c" = with all j up to the bin's upper edge (an upward rank move counts as kept); rand = random subspaces of the same size | H-c |
| up_same | share of u_iᵀ G(θ_t; B_t) v_i < 0 (two-sided, same batch) | the hop itself |
| up_next | share of u_{t}ᵀ G(θ_t; B_{t+1}) v_t < 0 (two-sided version of the monitor) | check against the monitor |
| mon_up | the monitor's uphill share (one-sided, next batch), lines t + 1 | the front |

Checks inside the run: a self-test of the math at setup; on the first measured step a smoke test (weights back to
θ_{t−1}, the same batch re-evaluated must reproduce training's loss within 5e-3 and the reduced and own gradients with
cos ≥ 0.99 and norm ratio within 2%; otherwise the run stops on all ranks, so the dependent jobs never start); per
step the whole-model |G′ − G| / |G|, cos(G′, G), noise / signal and the same-batch loss change (`steps.csv`). The two
instances split the matrices (matrix j of a rank on instance j % 2). The matrices, the instance id and the Muon
state come from the inner `LayerWiseDistributedOptimizer` (the training loop holds Mcore's outer `ChainedOptimizer`;
job 5630448 read the outer one and found none). The setup stops the run unless it finds > 0 Muon matrices, measures
each exactly once, and finds exactly the spectral monitor's parts (101 matrices = 122 parts per instance in 5632166).
The self-test's limits allow TF32 matmuls, which training enables (s, n, d < 1e-2, overlap < 1e-3 · r; 5632166
failed the old 1e-3 limits at 1.6e-4 / 1.1e-4 / 1e-5 / 2e-3); TF32 rounding projects to ~2e-4 of the entry scale,
negligible here. At exit each process checks that every step of the window it trained through was measured, else
exit code 3 (also after a clean wall-time exit). Unit tests (`tests/test_perbin.py`): bins = the monitor's, the basis, exact s / n / d / dn on
synthetic gradients U diag(·) Vᵀ + off-diagonal parts (2 and 4 instances), the bias-corrected SNR and σ² over many
draws (600 draws of a fixed, noise-free N, so bins = the true index and this tests the estimator, not the ranking;
tolerance 5 sd of the ratio estimator, sd = √((4 SNR + 2 + 2(1 + SNR)²)/K) over K = directions × draws, checked by
simulation in `scripts/unit_tolerance_check.py`; the first version counted the draws twice and failed ~80% of
correct runs, job 5629338), overlaps (identity, rotation inside bins, Givens rotation across bins, rank shift, random bases), Muon's QKV
split, the kind names.

Outputs per job: `<run>/logs/perbin/perbin_r<rank>.csv` (sums per step, matrix part and bin; columns in
`train/perbin.py` COLS), `<run>/logs/perbin/steps.csv` (rank 0), the monitor `<run>/logs/spectral_adapt/`, the
gradstat statistics `<run>/logs/gradstat/` (whole-model B_simple at the same steps).

Bin membership comes from the observed spectrum of N_t, as in the monitor: a bin's values are averages over the
directions as Muon ranks them at step t, not over a fixed "true" ranking. N_t contains this step's gradient g_t, so
(i) where singular values are close (the deep bins) directions are re-ordered across bin edges from step to step and
neighbouring bins mix; (ii) the ranking partly selects on this step's noise: a direction whose noise happens to
add to its momentum ranks higher, so s² is biased slightly up in the upper bins and down in the lower ones. n²
is not affected (n = (G_a − G_b)/2 is uncorrelated with the noise in G for equal halves, independent if Gaussian), so
the bias-corrected SNR
carries this selection bias at the size of g_t's share in N_t. Read the bins as "the directions Muon treats as
rank b at step t". **Measured afterwards (Results §1): in the bins ≥ 5% the bias is not slight but dominant.**
B_t's noise along u_t is 12–21 σ there, so SNR, sig_sh, up_same and rho_x of basis t are unusable in those bins. The
summary adds selection-free columns from the basis of step t − 1 (SNR_x, r_x, sig_sh_x).

Caveats: the re-evaluation adds one forward-backward per measured step (the logged step time and throughput of
these steps include it; the MTP loss log and the FLOP counters are restored); with GRADSTAT=1 the run name carries
"-gradstat". The monitor's shape groups mix GDN out_proj, attention proj and eh_proj (one shape), and the MTP layer
shares the main layers' shapes, so its per-kind uphill is per shape group.

## Jobs (second rerun 2026-12-14 15:21 after the discovery and self-test fixes; snapshot `src-c2b812dcfbeb`, code `…_p-a64571f0c40c` = muon-zero1, muon-spectral, xdc-gradstat)

| job | what | partition | nodes × walltime | worst case node-h | dependency | status |
|---|---|---|---|---|---|---|
| 5632623 | debug: 5566130's `iter_0001000`, measured 1,001–1,002, stop 1,002 (fails unless setup counts > 0 and = monitor's, selftest ok, smoke PASS, both steps measured) | debug | 2 × 0:13 | 0.43 | – | COMPLETED (7:24, 0.25 node-h): setup, selftest, smoke PASS, 2 steps |
| 5632627 | time point 1,000: 5566130's `iter_0001000`, measured 1,001–1,016, stop 1,017 | debug | 2 × 0:23 | 0.77 | afterok:5632623 | COMPLETED (18:06, 0.60 node-h), 16 steps |
| 5632628 | time point 500: 5566130's `iter_0000500`, measured 501–516, stop 517 | normal | 2 × 0:23 | 0.77 | afterok:5632623 | COMPLETED (17:02, 0.57 node-h), 16 steps |
| 5632629 | time point 1,500: 5592285's `iter_0001500`, measured 1,501–1,516, stop 1,517 | normal | 2 × 0:23 | 0.77 | afterok:5632623 | COMPLETED (17:23, 0.58 node-h), 16 steps |
| | **total (new worst case)** | | | **2.73** | | |
| 5632166 | debug by an interrupted worker session (discovery fixed), measured 1,001–1,003 | debug | 2 × 0:15 | used 0.24 | – | FAILED: selftest limits too tight for TF32 |
| 5630446 | unit tests (fixed SNR tolerance) | debug | 1 × 0:10 | used 0.02 | – | COMPLETED, ALL PASSED |
| 5630448 | time point 1,000 (first rerun) | debug | 2 × 0:28 | used 0.24 | afterok:5630446 | FAILED: perbin found 0 Muon matrices (read the outer optimizer chain) |
| 5630449 / 5630450 | time points 500 / 1,500 (first rerun) | normal | | 0 | afterok:5630448 | CANCELLED, never ran |
| 5629338 | first unit test run | debug | 1 × 0:10 | used 0.02 | – | FAILED: two SNR checks, test bug (tolerance counted the draws twice) |
| 5629339 / 5629340 / 5629341 | first chain of the three time points | | | 0 | afterok | CANCELLED, never ran |

Used 0.52 node-h; §25 worst case in total 0.52 + 2.73 = 3.26 ≤ 3.3 node-h. **Actual (sacct elapsed × nodes): 2.52 node-h
for §25** (measurement chain 5632623/27/28/29 2.00; failed attempts 0.52; cancelled jobs 0).

Logs: `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2-max1002-perbin-from1000-debug-5632623.log`, `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2-max{1017,517,1517}-perbin-from{1000,500,1500}-{5632627,5632628,5632629}.log`.

No checkpoint of the series exists before 500 (5566130 saved 500 and 1,000; 5592285 1,500 and 1,566), so there is
no early point. Expected time per job ≈ 7 min to the end of the first step (5632166) + 16 measured steps × ~20–30 s;
the exit deadline (Slurm end − 2 min, USR1 at − 90 s) stops a slow job cleanly, every measured step is flushed, and
an incomplete measurement exits with code 3.

Command (time point 1,000; the debug job has `PERBIN=1001:2 MAX_STEPS=1002 WALLTIME=00:13:00 EXP_SUFFIX=perbin-from1000-debug` and no dependency; the others differ in `MUON_ADAPT_STEP0`, `PERBIN`, `MAX_STEPS`, `EXP_SUFFIX`, the load
directory and step, `PARTITION=normal` and `DEPENDENCY`):

```
SBATCH_NO_REQUEUE=1 DEPENDENCY=afterok:5632623 MODEL=0.8b MBS=2 GLOBAL_DP=2 OPTIMIZER=muon-zero1 \
MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_STEP0=1000 GRADSTAT=1 PERBIN=1001:16 MAX_STEPS=1017 NETLOG=0 EVAL_INTERVAL=2000 \
FINAL_EVAL=0 SAVE_INTERVAL=100000 MAX_RESUBMITS=0 CRASH_RETRIES=0 PARTITION=debug WALLTIME=00:23:00 \
EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=90 WANDB_MODE=offline EXP_SUFFIX=perbin-from1000 \
EXTRA="dist.distributed_timeout_minutes=60 checkpoint.load=<5566130 run dir>/checkpoints checkpoint.ckpt_step=1000 \
checkpoint.exit_on_missing_checkpoint=true checkpoint.save=null train.exit_duration_in_mins=0" ./launch.sh train 2 1T
```

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2-max{517,1017,1517}-perbin-from{500,1000,1500}`.

## Summary command (after the jobs)

```
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2
python3.11 analysis/2026-12-14-perbin-snr/scripts/perbin_summary.py \
    --point 500=$R-max517-perbin-from500 --point 1000=$R-max1017-perbin-from1000 --point 1500=$R-max1517-perbin-from1500
```

Writes `data/summary.md`, `data/table1_bins.csv` (per bin × time point: SNR, signal share, noise share, ρ, ρ_m, ρ_x,
dnoise, overlap(t, t+1) and (t, t+5) with cumulative and random versions, up_same, up_next, monitor uphill) and
`data/table2_kinds.csv` (the same per matrix kind for bins 10–25 / 25–50 / 50–100%), plus the run checks per time
point and a compact pivot of the edge bin 25–50%.

How to read it: H-a predicts the deep bins' SNR and signal share to fall from 500 → 1,500 at a flat whole-model
noise / signal; H-b predicts ρ (and ρ_m) of the deep bins to fall with SNR flat; H-c predicts overlap(t, t+1) and
(t, t+5) of the deep bins to fall toward `rand`. up_same and up_next tie ρ to the uphill share: a clean hop
(uphill ≥ 0.9) should need ρ ≈ 10 in the toy.

## Results (2026-12-14; time points 500 / 1,000 / 1,500 = jobs 5632628 / 5632627 / 5632629)

All four jobs COMPLETED. Each measured 16 steps (`[perbin] complete: measured 16 steps`) and passed the smoke test
(loss diff ≤ 1e-6, cos 0.99999, norm ratio 1.0000, own cos ≥ 0.99998). LR was 3.0e-4 at all three points, so d ∝ h.
§25 used **2.52 node-h**. The summary command above runs with `python3.11` (stdlib only, login node). The jobs
showed a selection bias (§1), so `scripts/perbin_summary.py` was extended afterwards. It now adds selection-free
columns (basis t − 1), absolute units (table 3) and the ratios between time points (table 4). Everything is in
`data/summary.md`, `data/table1_bins.csv` and `data/table2_kinds.csv`.

**Run checks** (means over the 16 steps, Muon matrix parts)

| time | loss | same-batch loss change | \|G′−G\|/\|G\| | cos(G′, G) | noise/signal | diagonal share |
|---|---|---|---|---|---|---|
| 500 | 2.885 | −0.086 | 2.02 | −0.76 | 0.071 | 0.86 |
| 1,000 | 2.401 | −0.068 | 2.02 | −0.74 | 0.121 | 0.86 |
| 1,500 | 2.265 | −0.059 | 2.00 | −0.73 | 0.133 | 0.85 |

- Noise/signal at 1,000 / 1,500 is 0.12–0.13, as expected. At 500 it is 0.071, against the ≈ 0.05 expected.
  `2026-12-14-signal-consistency` measured 0.054 at 450–497 and a rise to 0.12 by ~1,100; this run uses 16 steps and
  Muon parts only. The difference is acceptable.
- On the same batch the gradient reverses after the step (cos −0.74, |G′ − G| ≈ 2|G|). This is the whole-model hop,
  and rank 1 dominates it: it holds 86–94% of the selection-free diagonal signal.

### 1. Selection: the deep bins' basis follows this step's noise

N_t = μM_t + (1 − μ)g_t (μ = 0.95) holds g_t with weight 0.0975. That is 31% of the noise variance in N_t
(0.0975² against 0.0475² Σ_k 0.9025^k). Suppose N_t's singular directions were pure noise. Gaussian conditioning then
gives B_t's noise along u_t as E[u_iᵀε_t v_i] = (0.0975 / 0.0304) sv_i = 3.21 sv_i.

| bin | time | σ (1e-6) | s̄/σ | 3.21·sv/σ (noise-only prediction) | a/σ (selection-free deterministic) | SNR, basis t | SNR_x, basis t−1 |
|---|---|---|---|---|---|---|---|
| 2–5% | 500 / 1,000 / 1,500 | 19 / 7.3 / 5.5 | 16.5 / 18.8 / 19.1 | 8.9 / 12.0 / 13.0 | 18.3 / 11.2 / 8.9 | 394 / 462 / 454 | 336 / 125 / 80 |
| 10–25% | | 4.7 / 2.3 / 1.9 | 20.6 / 23.3 / 22.9 | 15.9 / 19.5 / 19.7 | 9.1 / 4.7 / 3.7 | 599 / 681 / 640 | 84 / 22 / 14 |
| 25–50% | | 2.5 / 1.4 / 1.2 | 21.4 / 23.4 / 23.1 | 18.7 / 21.2 / 21.2 | 6.2 / 3.0 / 2.3 | 682 / 706 / 667 | 39 / 8.8 / 5.2 |
| 50–100% | | 1.5 / 0.89 / 0.76 | 17.5 / 19.5 / 19.3 | 16.5 / 18.4 / 18.4 | 3.9 / 1.7 / 1.3 | 531 / 547 / 518 | 16 / 2.9 / 1.7 |

- **In the bins ≥ 10%, most of s̄ is B_t's own noise:** 56–93% as (s̄ − a)/s̄, 77–95% by the noise-only
  prediction. That prediction plus a gives s̄ within 2–21%; it overestimates at 500, where the bulk of N holds more
  signal. The ranking of the bulk of N_t is noise-dominated: its mean singular value is 5–6.6 σ.
- **The selection-biased columns fail there.** The original per-bin SNR (500–700, flat in time) overstates the
  selection-free SNR_x by 7× (10–25% at 500) to 300× (50–100% at 1,500). sig_sh is biased the same way. up_same
  is ≈ 0 in all deep bins at all times, because post = a + e and e ≫ |a| (§3). rho_x (25–35) contains e too.
- **The Method's "slightly biased" was wrong for these bins.**
- **These quantities stay usable:**
  - d: ρ and ρ_m. d is a same-batch difference, and batch noise is only 0.1–0.6% of d² (dnoise).
  - σ, which is unbiased (n = (G_a − G_b)/2).
  - The basis-t−1 columns SNR_x, r_x and sig_sh_x, the same construction as signal-consistency §5.
  - up_next and the monitor's uphill.
  - The overlaps.
- **Overlap against the random baseline.** In 25–50%, ov1 is 0.45 against rand 0.165: (ov − rand)/(1 − rand) =
  0.32–0.34, so two thirds of the deep subspace is replaced every step. This fits a subspace that the noise sets.
  The bias is the same at all three times, so it does not affect the comparison over time.

### 2. Table 1: per bin × time point (all Muon parts)

r_x = σ²/signal² in basis t − 1. sig_sh_x is the share of the diagonal signal. noise_sh is the share of Σσ². ρ_m =
−d̄/σ (the toy's hη/σ), ρ = rms d/σ, and 2/√r_x is signal-consistency §5's inferred ρ. ov is the overlap with lag 1 /
5, with the random baseline in brackets.

| bin | time | r_x (SNR_x) | sig_sh_x | noise_sh | ρ_m | ρ rms | 2/√r_x | ov1 / ov5 (rand) | up_same | up_next | mon_up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| rank 1 | 500 | 0.001 (1935) | 0.86 | 0.31 | 45.9 | 68.0 | 88.0 | 0.65 / 0.45 (0.00) | 0.995 | 0.994 | 0.994 |
| rank 1 | 1000 | 0.002 (523) | 0.91 | 0.81 | 32.1 | 46.5 | 45.7 | 0.70 / 0.50 (0.00) | 0.999 | 0.999 | 0.999 |
| rank 1 | 1500 | 0.001 (1031) | 0.94 | 0.77 | 51.1 | 71.4 | 64.2 | 0.70 / 0.55 (0.00) | 0.999 | 1.000 | 1.000 |
| 2-5% | 500 | 0.003 (336) | 0.0072 | 0.015 | 22.4 | 29.2 | 36.7 | 0.32 / 0.29 (0.02) | 0.885 | 0.998 | 0.998 |
| 2-5% | 1000 | 0.008 (125) | 0.0023 | 0.010 | 16.5 | 21.7 | 22.3 | 0.36 / 0.29 (0.02) | 0.184 | 0.997 | 0.997 |
| 2-5% | 1500 | 0.013 (80) | 0.0012 | 0.018 | 14.0 | 17.9 | 17.9 | 0.37 / 0.29 (0.02) | 0.078 | 0.995 | 0.995 |
| 5-10% | 500 | 0.006 (166) | 0.0018 | 0.0058 | 20.1 | 25.5 | 25.8 | 0.31 / 0.26 (0.03) | 0.446 | 0.997 | 0.997 |
| 5-10% | 1000 | 0.018 (54) | 0.00056 | 0.0049 | 13.3 | 16.6 | 14.7 | 0.34 / 0.26 (0.03) | 0.021 | 0.993 | 0.993 |
| 5-10% | 1500 | 0.030 (34) | 0.00030 | 0.0094 | 10.8 | 13.2 | 11.6 | 0.36 / 0.26 (0.03) | 0.005 | 0.988 | 0.988 |
| 10-25% | 500 | 0.012 (84) | 0.00086 | 0.0046 | 16.0 | 21.0 | 18.3 | 0.42 / 0.35 (0.10) | 0.108 | 0.989 | 0.989 |
| 10-25% | 1000 | 0.045 (22) | 0.00027 | 0.0051 | 9.7 | 12.3 | 9.5 | 0.45 / 0.34 (0.10) | 0.001 | 0.972 | 0.972 |
| 10-25% | 1500 | 0.073 (14) | 0.00014 | 0.011 | 7.7 | 9.5 | 7.4 | 0.45 / 0.34 (0.10) | 0.000 | 0.959 | 0.959 |
| 25-50% | 500 | 0.026 (39) | 0.00022 | 0.0022 | 12.3 | 16.8 | 12.5 | 0.43 / 0.35 (0.16) | 0.012 | 0.956 | 0.955 |
| 25-50% | 1000 | 0.114 (8.8) | 6.6e-05 | 0.0031 | 6.9 | 8.9 | 5.9 | 0.45 / 0.34 (0.16) | 0.000 | 0.912 | 0.911 |
| 25-50% | 1500 | 0.191 (5.2) | 3.7e-05 | 0.0068 | 5.5 | 6.8 | 4.6 | 0.45 / 0.34 (0.16) | 0.000 | 0.888 | 0.887 |
| 50-100% | 500 | 0.064 (16) | 6.9e-05 | 0.0016 | 7.7 | 12.0 | 7.9 | 0.61 / 0.54 (0.33) | 0.002 | 0.846 | 0.844 |
| 50-100% | 1000 | 0.344 (2.9) | 1.8e-05 | 0.0025 | 4.3 | 6.0 | 3.4 | 0.62 / 0.53 (0.33) | 0.000 | 0.778 | 0.777 |
| 50-100% | 1500 | 0.597 (1.7) | 1.0e-05 | 0.0056 | 3.5 | 4.6 | 2.6 | 0.63 / 0.53 (0.33) | 0.000 | 0.752 | 0.751 |

- **Fronts.** The monitor's front is 25–50% at 500 and 1,000 and 10–25% at 1,500, and up_next gives the same. Over
  the 16 steps (per-step SE; the steps are autocorrelated, so the true SE may be ~2× larger):
  - ρ_m of 25–50%: 12.4 ± 0.4 / 6.93 ± 0.14 / 5.53 ± 0.11.
  - ρ_m of 50–100%: 7.74 ± 0.27 / 4.33 ± 0.13 / 3.50 ± 0.08.
  - r_x of 25–50%: 0.028 ± 0.002 / 0.116 ± 0.004 / 0.195 ± 0.007.

**Ingredients over time.** Ratios later / earlier. σ is in gradient units and d ∝ hη at constant η (table 4 in
`data/summary.md` has all bins).

| bin | span | σ | \|d̄\| | d rms | a rms | ρ_m | r_x | Δ uphill (monitor) |
|---|---|---|---|---|---|---|---|---|
| rank 1 | 500→1000 / 1000→1500 | 0.76 / 0.56 | 0.53 / 0.89 | 0.52 / 0.86 | 0.53 / 0.87 | 0.70 / 1.59 | 3.7 / 0.51 | +0.005 / +0.001 |
| 1–2% | | 0.30 / 0.78 | 0.30 / 0.65 | 0.31 / 0.64 | 0.32 / 0.63 | 1.02 / 0.84 | 1.9 / 1.7 | −0.001 / −0.001 |
| 2–5% | | 0.39 / 0.75 | 0.28 / 0.64 | 0.29 / 0.62 | 0.29 / 0.62 | 0.74 / 0.85 | 2.7 / 1.6 | −0.001 / −0.002 |
| 5–10% | | 0.43 / 0.80 | 0.29 / 0.65 | 0.28 / 0.63 | 0.28 / 0.63 | 0.66 / 0.82 | 3.1 / 1.6 | −0.005 / −0.005 |
| 10–25% | | 0.49 / 0.83 | 0.30 / 0.66 | 0.29 / 0.64 | 0.29 / 0.63 | 0.61 / 0.79 | 3.7 / 1.6 | −0.017 / −0.013 |
| 25–50% | | 0.56 / 0.85 | 0.31 / 0.67 | 0.29 / 0.65 | 0.28 / 0.64 | 0.56 / 0.80 | 4.4 / 1.7 | −0.044 / −0.024 |
| 50–100% | | 0.58 / 0.86 | 0.33 / 0.69 | 0.29 / 0.66 | 0.27 / 0.64 | 0.56 / 0.81 | 5.3 / 1.7 | −0.068 / −0.026 |

### Verdict

- **H-b: supported, and the measured driver.** At constant η the per-direction same-batch response d (∝ hη) falls
  in every bin from 1% to 100%: ×0.28–0.33 from 500 to 1,000 and ×0.64–0.69 from 1,000 to 1,500 (rank 1: ×0.53,
  ×0.89).
  - The noise σ along the same directions also falls, but less the deeper the bin: ×0.49–0.58 and then ×0.83–0.86
    in the bins ≥ 10%, against ×0.30–0.43 and then ×0.75–0.80 in 1–10%.
  - So ρ_m = hη/σ halves in the deep bins: 25–50% goes 12.3 → 6.9 → 5.5 and 50–100% goes 7.7 → 4.3 → 3.5. In the
    bins ≤ 5% it stays ≥ 14.
  - Between 1,000 and 1,500, while the front recedes, ρ_m falls by about the same factor (0.79–0.85) in every bin
    from 1% down. The 25–50% bin recedes because it sits at the threshold, not because its ρ falls faster. Before
    1,000 the fall does grow with depth (×1.02 at 1–2% to ×0.56 at 25–100%).
- **H-a: the phenomenon is measured, but it is not a separate cause.**
  - Selection-free, the deep bins' noise/signal grows while the whole-model value is flat after 1,000. In 25–50%,
    r_x goes 0.026 → 0.114 → 0.191 (×1.68 over 1,000 → 1,500), against a whole-model ×1.10. The deep bins' share
    of the diagonal signal falls ×0.15–0.17, and rank 1's rises from 0.86 to 0.94.
  - In these hopping bins the signal amplitude follows the response. a rms falls ×0.28 / ×0.64, alongside d rms
    ×0.29 / ×0.65. 2a/d_rms stays constant per bin (0.66 / 0.64 / 0.63 in 25–50%; 0.61 / 0.56 / 0.54 in 50–100%).
    2/√r_x matches ρ_m within ×0.74–1.14 in the bins ≥ 10%.
  - The falling signal is therefore the hop residue of a smaller response. Nothing beyond d is needed.
  - The original SNR column is flat only because of the selection bias (§1), so it does not reject H-a.
- **H-c: rejected.** The deep-bin overlaps are flat. In 25–50%, ov1 goes 0.43 → 0.45 → 0.45 and ov5 goes 0.35 →
  0.34 → 0.34 (rand 0.165). In 50–100%, ov5 goes 0.54 → 0.53 → 0.53 (rand 0.33). The excess over random does not
  change. Per kind, ov5 changes by at most 0.08: attention V and proj fall 0.06–0.08 from 500 to 1,000
  (rand 0.11) and are flat after.

**Threshold.**
- **Against the toy's ρ ≈ 10:**
  - In 25–50% the uphill is ≥ 0.9 at ρ_m 6.9 / ρ rms 8.9 (0.912) and 0.888 at ρ_m 5.5 / ρ 6.8.
  - 10–25% keeps 0.96 at ρ_m 7.7 / ρ 9.5.
  - 50–100% stays below 0.9 even at ρ_m 7.7 / ρ 12.0 (at 500).
  - So, measured with d, the clean-hop threshold is ρ_rms ≈ 7–9 in the 10–50% bins, close to the toy's ≈ 10. The
    bulk bin needs more.
- **Against signal-consistency §5's uphill vs 2/√r**, as (2/√r_x, uphill):
  - Inside §5's range: (18.3, 0.989), (9.5, 0.972), (7.4, 0.959), (5.9, 0.912), (4.6, 0.888) and (2.6, 0.752).
  - Below it: 25–50% at 500 (12.5, 0.956), 50–100% at 500 (7.9, 0.846) and at 1,000 (3.4, 0.778). §5's own
    450–497 point for 50–100% was also below its range.

### 3. Same batch vs next batch: is the hop buried by noise or fading?

**up_same cannot answer this.** The same-batch gradient after the step projects onto u_t as a + e, where e is B_t's
selected noise (16–21 σ) and a is the deterministic post-step gradient (1.3–9 σ in the bins ≥ 10%). So up_same ≈ 0 in
those bins at all three times, even at 500, when the monitor's uphill is 0.96. In the bins 2–10% it falls from
0.45–0.89 to 0.005–0.08 as ρ_m sinks below s̄/σ ≈ 17–22. A noise-free deterministic hop share needs a basis that is
independent of B_t, or several fresh batches at θ_t (σ/√K). Neither was measured.

**What the fresh-batch data say.** a (basis t − 1, gradient of step t) and B_t's noise along u_{t−1} are independent,
and the noise is symmetric. This gives three readings:
- A rigorous bound: deterministic hop share ≥ 2·up_next − 1.
- A model in which every direction hops, with half-normal amplitudes of rms a: uphill = 1/2 + arctan(a/σ)/π.
- The same model with a constant amplitude: Φ(a/σ). This is the upper bound for any amplitude distribution.

| bin | 500: observed / half-normal / constant / bound | 1,000 | 1,500 |
|---|---|---|---|
| 10–25% | 0.989 / 0.965 / 1.000 / ≥ 0.98 | 0.972 / 0.934 / 1.000 / ≥ 0.94 | 0.959 / 0.916 / 1.000 / ≥ 0.92 |
| 25–50% | 0.956 / 0.949 / 1.000 / ≥ 0.91 | 0.912 / 0.896 / 0.998 / ≥ 0.82 | 0.888 / 0.869 / 0.989 / ≥ 0.78 |
| 50–100% | 0.846 / 0.921 / 1.000 / ≥ 0.69 | 0.778 / 0.831 / 0.956 / ≥ 0.56 | 0.752 / 0.791 / 0.902 / ≥ 0.50 |

- **10–50%: the hop is buried, not fading.** The observed uphill lies between the two all-hop models at all three
  times. This is consistent with a deterministic hop that is still complete, whose amplitude shrinks against the
  fresh-batch noise (25–50%: a/σ 6.2 → 3.0 → 2.3). The step response also stays coherent: −d̄/d_rms rises from
  0.73 to 0.81 in 25–50%.
- **50–100%: part of the bin does not hop.** The uphill is 0.04–0.08 below the half-normal all-hop model, which fits
  the persistent "river" part of signal-consistency §5. The shortfall shrinks (0.075 → 0.053 → 0.039), so there is
  no sign of the hop itself fading.
- This reading is inferred and depends on the amplitude distribution. Only the bound is model-free.

### 4. Per matrix kind (table 2; bins 10–25 / 25–50 / 50–100%)

All kinds show the same pattern. The numbers below are ρ_m and the per-kind up_next of 25–50% at 500 / 1,000 / 1,500.

| kind | ρ_m | up_next |
|---|---|---|
| fc1 | 28.7 / 13.4 / 9.9 | 1.00 / 1.00 / 0.99 |
| fc2 | 13.4 / 6.8 / 5.3 | 0.99 / 0.96 / 0.92 |
| attn K | 10.1 / 5.7 / 4.2 | 0.99 / 0.94 / 0.89 |
| GDN in | 8.3 / 6.7 / 5.8 | 0.99 / 0.92 / 0.90 |
| attn V | 9.0 / 5.5 / 4.5 | 0.92 / 0.89 / 0.86 |
| GDN out | 8.8 / 5.2 / 4.3 | 0.98 / 0.89 / 0.85 |
| attn gate | 7.7 / 4.6 / 3.8 | 0.93 / 0.83 / 0.79 |
| attn Q | 5.2 / 3.4 / 2.7 | 0.83 / 0.73 / 0.69 |

- **The response falls everywhere.** From 500 to 1,000, |d̄| falls ×0.27–0.60 in every main kind, then ×0.61–0.85.
- **σ falls in every kind except the attention gate**, by ×0.35–0.87 from 500 to 1,000. In the gate σ is flat
  (×0.88–1.05, then ×1.00–1.03), so the gate's fall in ρ comes entirely from the response.
- **GDN in_proj** has the steepest fall of σ (×0.35–0.38), so its ρ_m falls least (50–100%: 5.2 → 4.6 → 4.1).
- **fc1** keeps its front at 100% (50–100%: ρ_m 17.9 → 8.4 → 6.4, up_next 0.99 → 0.96 → 0.93), as fc1 does in
  signal-consistency §5.
- **Attention Q** is lowest everywhere (50–100%: ρ_m 3.2 → 2.0 → 1.6, uphill ~0.6).
- **2/√r_x ≈ ρ_m holds where the hop is clean** (fc1, fc2, K, V). Where uphill is low (Q, gate, proj), 2/√r_x is
  0.45–0.7 of ρ_m.
- **MTP parts are noisy.** There is one layer each, and mon_up is the main layers' shape group. In MTP attn Q and K,
  d rises from 1,000 to 1,500.

### 5. Comparison with `2026-12-14-signal-consistency` §5 (traces, basis N_{t−1})

**Agreements.**
- **r per bin**, here (500 / 1,000 / 1,500) against §5 (450 / 1,000 / 1,900):
  - 50–100%: 0.064 / 0.344 / 0.597 against 0.047 / 0.379 / 0.725.
  - 25–50%: 0.026 / 0.114 / 0.191 against 0.019 / 0.127 / 0.231.
  - 10–25%: 0.012 / 0.045 / 0.073 against 0.009 / 0.049 / 0.087.

  These agree within the time offsets. Only the basis-t−1 version agrees; the basis-t SNR does not, which is the
  selection that §5 avoided by construction.
- **Uphill** agrees within 0.01: 0.989 / 0.955 / 0.844 here against §5's 0.99 / 0.95 / 0.84 at 450, and so on.
- **Signal concentration.** §5's top-bin share of |g|² grows 0.58 → 0.68 → 0.71. Here the share of the diagonal
  signal grows 0.86 → 0.91 → 0.94. The normalization differs, but the trend is the same.
- **Top-bin turnover.** Rank-1 ov5 rises 0.45 → 0.50 → 0.55, so about half of the top direction is renewed in 5
  steps. This matches §5's top-bin turnover, whose S_2/S_0 also rises.

**Different, but no contradiction.** §5's deep-bin persistence (same-sign signal 9–12 steps later) rises 0.24 → 0.66
→ 0.79, while the deep-bin basis overlap here is flat. The persistence measures the signal along fixed directions;
the overlap measures a subspace that is noise-dominated (§1). The river under the bounce can grow without the basis
becoming more stable.

**New.** d removes §5's circularity, where the hop sets the signal amplitude. 2/√r_x is inferred from the signal and
ρ_m is measured from the response, and the two agree: 12.5 / 12.3, 5.9 / 6.9 and 4.6 / 5.5 in 25–50%; 7.9 / 7.7,
3.4 / 4.3 and 2.6 / 3.5 in 50–100%.

### 6. What the data cannot separate, and caveats

- **d/η is a secant curvature along the actual step.** It includes the coupling to all other directions' steps (ρ rms
  > ρ_m; −d̄/d_rms 0.62–0.82) and weight decay. It is "h" only in the quadratic sense.
- **The deep bins are noise-chosen directions (§1).** So "h falls in the deep bins" means the curvature along the
  bulk of directions that Muon steps in falls ×5 from 500 to 1,500 (×0.2 in d at constant η). The data cannot say
  whether the landscape flattens along fixed directions or the bulk drifts to flatter directions.
- **In a hopping bin the signal is the hop residue** (2a ≈ 0.54–0.73 d_rms, flat). "Signal falls" and "response
  falls" are therefore one statement there. d is the independent measurement.
- **σ falls too.** Why it falls less in the deep bins than in the top bins (×0.47–0.50 against ×0.14–0.29 over
  500 → 1,500 in to-1% … 2–5%) is not addressed.
- **Same-batch deterministic hop share:** not measurable with this design (§3).
- **Sampling.** 16 steps per point, one seed, 0.8B only. There is no point before 500: the series has checkpoints
  at 500, 1,000, 1,500 and 1,566 only. The 1,500 point comes from the continuation run 5592285, which has the same
  schedule.
- **Pooling.** Bin values are sums over matrix parts, so matrices with large gradients weigh more. The basis-t−1
  quantities pair the bins of step t − 1 with the gradient of step t.
