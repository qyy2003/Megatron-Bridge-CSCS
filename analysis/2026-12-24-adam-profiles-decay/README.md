# Brief D: AdamW contrast (D1) and decay probe (D2) (2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief D". D1 (P7): jobs and results in WORKLOG §37. D2 (P8): section "D2 decay probe" at the end of this file, submitted
2026-12-25 behind the horizon control, WORKLOG §39.

## D1 question

Are energy, persistence and sensitivity also anti-aligned across the spectrum under AdamW, or is this specific to
Muon? Wanted: per rank bin of the first moment's singular basis, (1) share of gradient energy, (2) noise share,
(3) share of the signal with the same sign 9–12 steps later (as `analysis/2026-12-14-signal-consistency` §5), (4) the
relative gain of AdamW's update for a noise-level perturbation confined to the bin; the table of the paper's figure 1,
AdamW beside Muon (Muon: windows 450–497 and 1,000–1,047 of the traces, §5 there, and the 2026-12-09 bench).

## Instrument: `ADAMSTAT_TRACE` (trace windows of the AdamW recorder)

`train/adamstat.py` (module docstring), `train/pretrain.py --adamstat-trace / --adamstat-trace-dir`, `launch.sh
ADAMSTAT_TRACE=first:steps[,...]` (needs `ADAMSTAT=1`; off by default, and then nothing changes). In each window step:
both half-batch mean gradients a (data-parallel ranks 0–1) and b (ranks 2–3) of all 101 hidden matrices (Muon's set),
bf16, with lr, wd, Adam's step, clip factor c, grad norm and the skipped flag; at the window edges Adam's exp_avg and
exp_avg_sq (float32) before the first step and after the last. Files in `$MBCSCS_CAP/traces/<run name>/`:
`g_s<t>_i<0|1>_r<rank>.pt`, `mv_s<t>_<pre|post>_r<rank>.pt`. Readers in the module: `read_moments` (whole matrices;
refuses missing ranks, segments or a wrong step), `adam_moments` (one step of m, v on c·G), `adam_direction`
(m̂ / (√v̂ + ε)). A replay of m, v over a window from G = (a + b)/2 must reproduce the saved post moments (check of the
trace on real data).

Volume at 0.8B (518.1 M matrix elements): 2 × 2 B × 518.1 M = **2.07 GB per traced step**, 4.14 GB per window edge;
windows 450:48 and 1000:48 → 96 steps × 2.07 + 4 × 4.14 = **215 GB** on capstor (146 TB free). Muon's traces were
2.6 GB per step for two datacenters.

## D1 run: choice of start and batches

- **Existing AdamW 0.8B runs with checkpoints**: the lookahead run 5607975 (`…-max102-lookahead`: iterations 10, 25,
  60, 100) and the ADAMSTAT run 5639391 (`…-max500-adamstat`: 500). Window 450:48 needs a start at or before step 449:
  from 5639391's step 500 only the second window could be traced, and a second job from step 100 to 497 for the first
  window plus a job 500 → 1,050 costs 950 steps against 1,050 from scratch (−0.4 node-h) for two jobs and two
  trajectories. **Chosen: one run from scratch to 1,050** (1 node, 4 ranks, the configuration of 5639391 with
  MAX_STEPS 1,050, validation at 500 and 1,000, a checkpoint at 1,050, trace windows 450:48 and 1000:48). Steps 1–500
  then repeat 5639391 (a reproducibility check of the recorder), and both windows come from one trajectory.
- **Same batches as the Muon runs** (checked with the smoke 5709276, which has the full run's configuration and built
  its 1,050-step training index `ce0497fba022…`): lm loss at steps 1–3 12.6184 / 12.6211 / 12.6180 = the Muon control
  5566130's 12.61837 / 12.62105 / 12.61800 (common start, weights barely moved at lr ≤ 1.2e-6). The sample comparison of
  §16 (`analysis/2026-12-08-pingpong-scaling/scripts/compare_dataset_samples.py`) gives the same token spans as
  5566130's index `c53cfa762f0c…` in all 5,120 samples of steps 1–10, 24,576 of steps 450–497 and 25,600 of steps
  951–1,000, and as the 2,000-step index `a959407ca53a…` (equal to c53cfa on its range) in all 26,112 samples of steps
  1,000–1,050. The validation index is 5566130's (`0636fdbc9cbd…`, loaded, not built), so the validation loss at 1,000
  is comparable with its 2.4311.
- **Run**: job 5709399 (normal, 1 node, 5:20), snapshot `src-0290c88a8b39` (HEAD ff11cd8 + the ADAMSTAT trace code
  only), no optional patch set; WORKLOG §37.

## D1 analysis (after the run; a Slurm job: SVDs of 101 matrices × 96 steps; not written yet)

Per window, replay m_t, v_t from the pre moments with G_t = (a_t + b_t)/2 and c_t and check against the post moments
(`scripts/trace_check.py` does this and the file checks; run on the smoke first). Then, with the Muon side's
conventions so that the two columns of the table are comparable:
- basis = SVD of the first moment m_{t−1} (U Σ Vᵀ, completed to n × n; AdamW's analogue of Muon's N_{t−1}); rank bins
  rank 1, to 1 %, 1–2, 2–5, 5–10, 10–25, 25–50, 50–100 % of min(m, n);
- energy share, noise share, relative gain: L-shaped bins of the full basis (coefficient (i, j) in the bin of
  min(i, j)), as the 2026-12-09 bench: energy = |Uᵀ G V|² per bin / total (Muon's column uses one datacenter's G_X;
  here G_X = a or b), noise share = |Uᵀ d V|² / |Uᵀ a V|² per bin with d = (a − b)/2 (= the bench's |G_X − G|² / |G_X|²,
  since G_X − G = (G_A − G_B)/2; average of the a and b versions); relative gain =
  (|δu| / |u|) / (|δG| / |G|) for a white δG of the bin's noise level confined to the bin's coefficients, u = m̂ / (√v̂ + ε)
  after step t with G_t + δG entering both moments (c_t δG, as the clipped gradient), median over matrices and steps;
- persistence: §5's estimator on the rank-1 directions u_i v_iᵀ of the basis of step t−1, with d_s = (a_s − b_s)/2:
  X_k = Σ c(G_t) c(G_{t+k}), S_0 = Σ [c(G_t)² − c(d_t)²] over the bin's directions, persist10 = mean over k = 9..12 of
  Σ_t X_k / Σ_t S_0 (`analysis/2026-12-14-signal-consistency/scripts/trace_consistency.py`, lines 1–40 and 380–400).

## D1 analysis script (tested on the smoke)

`scripts/adam_profiles.py` (torch for `run` and `selftest`, standard library for `merge`) and its job
`scripts/adam_profiles.sbatch` (1 node, one process per GPU; the container and environment of the trace check
5709400). Per window the job runs the self-test, then `run` (4 processes, the matrices split by size) and `merge`:

    TRACE_DIR=<trace dir> WINDOWS="450:48 1000:48" OUT=$PWD/analysis/2026-12-24-adam-profiles-decay/data/<name> \
      sbatch [--partition=.. --time=..] analysis/2026-12-24-adam-profiles-decay/scripts/adam_profiles.sbatch

A window is `<first>:<steps>[@<lags>]`; `@<lags>` sets the lags averaged into the persistence column (default
9,10,11,12 = persist10; the smoke used `3:2@1 8:3@1,2`). Output per window in `OUT`: `raw_w<first>-<last>_p<i>.csv`
(one row per step, part and bin), `meta_…json` (replay errors, time, memory), `profiles_w<first>-<last>.csv` (one row
per matrix kind and bin, per-lag persistence, Muon columns) and `profiles_w<first>-<last>.md` (the four tables, AdamW
beside Muon, linearity of the gain, per-lag persistence, steps, time and memory).

**Conventions** (the script's docstring has the full list): the definitions of "D1 analysis" above, and
- parts = the 101 matrices with QKV split per query group as on the Muon side (q, gate, k, v), each oriented wide;
  kinds as `analysis/2026-12-24-benches/scripts/profiles_kind.py`, "all" pools them;
- m, v are replayed in float32 from the pre moments (as `trace_check.py`) and checked against the post moments at the
  end of the window (pooled < 1e-2, per matrix < 5e-2; `merge` exits 1 otherwise); the basis is computed in fp64;
- energy, noise share and gain use the bench's cuts (round(f·m)), persistence the trace script's (ceil(f·m));
- gain: white Gaussian δG on the bin's coefficients, |δG|² = the bin's noise energy E_b(d_t) of that step, at sizes
  s = 1 and s = 1/2; the tables give gain(1), gain(1/2)/gain(1) and the pooled |δu₁ − 2 δu_½| / |δu₁| (0 = linear);
- persistence reference steps are first … last (m_{first−1} is in the trace); a lag k needs t + k ≤ last;
- Muon columns are read from `analysis/2026-12-24-benches/data/e3_profiles.csv`, not recomputed, and stay empty when
  that file has no bench window inside the AdamW window or no trace window equal to it;
- `run` refuses (exit 2, nothing written) an incomplete window (a missing or duplicated halves file, missing pre or
  post moments, a matrix set or shape that differs, an Adam step count that does not advance by one per non-skipped
  step); `merge` refuses unless every process wrote its files and the rows cover every (step, part, bin) once.

**Self-test** (`adam_profiles.py selftest`, seconds, first step of every job; exit 1 on a failure): the per-part
function on a random 64 × 48 problem against dense fp64 references from a full SVD: bin energies of a, b, d and the
noise share; sum of the bin energies = |X|²; a bin's perturbation has no energy outside the bin; the gain at s = 1/2
against the analytic linearisation and gain(1/2) = gain(1) for a small perturbation; X_k and S_0 of the persistence
for every lag over 6 steps with lmax 3 and one skipped step (lag columns present exactly when t + k ≤ last, at most
lmax bases kept, no gain on the skipped step, moments unchanged by it).

<!-- d1-script-test-results -->
**Job over all 101 matrices: 5721771 (debug, 1 node, COMPLETED 18:58–19:00, 2:29, 0.04 node-h).** Submitted by a
retry loop at 18:3x with the command below; outputs in `data/smoke/` (`profiles_w3-4.md`, `profiles_w8-10.md`, CSVs,
`meta_*.json`), log `logs/mbcscs-adam-profiles-5721771.log`. Self-test: 20 checks passed on cpu and on cuda. Both
windows: 122 of 122 parts (101 matrices, QKV split), replay PASS (3–4: m 1.57e-3, v 2.83e-3; 8–10: m 1.20e-3,
v 1.72e-3, worst matrix 2.26e-3), energy sums within 6.5e-10 of 1, no nan in any table, lag 1 present for 3–4 and
lags 1–2 for 8–10. Pooled rows of window 8–10 (rank 1, to 1%, 1–2, 2–5, 5–10, 10–25, 25–50, 50–100%): energy 0.087 /
0.061 / 0.027 / 0.059 / 0.081 / 0.193 / 0.227 / 0.266; noise share 0.028 / 0.228 / 0.344 / 0.358 / 0.384 / 0.423 /
0.467 / 0.480; relative gain 0.34 / 0.37 / 0.37 / 0.37 / 0.37 / 0.37 / 0.38 / 0.39; persistence (lags 1–2) 1.10 /
0.98 / 0.56 / 0.42 / 0.44 / 0.58 / 0.86 / 0.97. These are steps 8–10 of training (learning rate ≤ 3e-6): a test of
the instrument, not a result. **Gain linearity at these steps:** gain(1/2) / gain(1) = 1.001–1.021 (median), but the
pooled |δu₁ − 2δu_½| / |δu₁| is 0.13–0.20, so the perturbed update is not a linear function of the perturbation
at noise level here; to be re-read on the windows at 450 and 1,000. **Time and memory:** per process 26–27 s to open
a window, 6.2 s of file reading and 1.1 s of computing per step (4 processes side by side), GPU 1.8 GiB, host
11–12 GiB per process. From that, a 48-step window with 12 lags is about 27 + 48 × (6.2 + 1.1 × 1.5 to 3) s = 7 to 8.5
min; both windows about 17 min. **For the full run's traces: one job, 1 node, `--time=01:00:00` (3 × margin)**; a
30-min debug job per window also fits by the same numbers but with a margin of 3.5 × only on one window. Not tested:
lags above 2, 12 kept bases per part, a skipped step on real data, the Muon columns (no Muon window at steps 3–10).

The paragraph below is the state before that job ran, kept for the record.

**Test on the smoke traces (2026-12-26): only one matrix so far, on the login node; the job over all 101 matrices
has not run** (sbatch was refused 14 times between 17:53 and 18:24, `QOSMaxSubmitJobPerUserLimit`: the debug
partition's two job slots of this user were held by other jobs). To submit it from the repository root:

    TRACE_DIR=/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-max1050-adamtrace-smoke \
      WINDOWS="3:2@1 8:3@1,2" OUT=$PWD/analysis/2026-12-24-adam-profiles-decay/data/smoke \
      sbatch analysis/2026-12-24-adam-profiles-decay/scripts/adam_profiles.sbatch

What ran, with a CPU build of torch 2.16 in a temporary venv
(`/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/d1-selftest-venv`, 4 threads):
- `selftest`: ALL PASSED, 20 checks, 3 s. Bin energies vs dense 5e-16 of the total, noise share 6e-14 (relative),
  sum of the bin energies vs |X|² 2e-15, perturbation energy outside its bin 0, gain vs the analytic linearisation
  1.8e-5 and gain(1/2)/gain(1) − 1 = 1.8e-5 at a noise of 1e-3 |G|, X_k and S_0 vs dense 4e-13; a synthetic gradient
  with lag-1 correlation 0.7 gives a pooled persistence of 0.67 / 0.43 / 0.32 at lags 1 / 2 / 3 (0.7^k = 0.70 / 0.49 /
  0.34).
- `run --window 3:2 --max-matrices 1 --device cpu` and `merge --allow-partial --lags 1` on the smoke's first window:
  one matrix (`decoder.layers.0.self_attention.in_proj.weight`, 8,224 × 1,024, kind gdn_in, 1 of 122 parts), 16 rows,
  no nan. Replay vs the post moments: m 1.8e-3, v 3.0e-3 (PASS; `trace_check.py` had 1.6e-3 / 2.8e-3 pooled over all
  matrices). Sum of the bin energies vs |X|²: 3.9e-16 in the run, 2.2e-10 after the CSV's 10 digits.

  | bin | rank 1 | to 1 % | 1–2 % | 2–5 % | 5–10 % | 10–25 % | 25–50 % | 50–100 % |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | energy share (sums to 1.000) | 0.037 | 0.179 | 0.087 | 0.117 | 0.111 | 0.170 | 0.139 | 0.159 |
  | noise share | 0.336 | 0.418 | 0.380 | 0.345 | 0.386 | 0.451 | 0.494 | 0.497 |
  | relative gain, s = 1 (median of steps 3, 4) | 0.79 | 0.73 | 0.79 | 0.78 | 0.78 | 0.75 | 0.76 | 0.76 |
  | gain(1/2) / gain(1) | 1.10 | 1.12 | 1.10 | 1.10 | 1.11 | 1.12 | 1.12 | 1.13 |
  | persistence, lag 1 (step 3 → 4) | 0.90 | 1.00 | 0.97 | 0.97 | 0.98 | 0.98 | 1.02 | 1.15 |

  The gain is not linear at the noise level here (|δu₁ − 2 δu_½| / |δu₁| = 0.32–0.39): at Adam steps 3–4 a
  noise-sized δG changes v̂ as much as m̂. The full run's tables carry the same two linearity rows, to be read before
  the gain column is compared with Muon's.
- Time and memory of that run: 26 s to check and open the window's files (every process reads the pre and post
  moments of all 101 matrices: 12.3 GiB host memory per process, so about 50 GiB for 4 processes), 5.7 s per step
  for this matrix on 4 CPU threads (its 8.4 M elements are the mean matrix size). No GPU timing exists yet. The job's
  log and the `.md` give seconds per step; with them, time limit per 48-step window ≈ 3 × (48 × 1.5 × the smoke's
  seconds per step + 5 min), where 1.5 allows for 12 lags instead of 2. Until then: 1 node (4 GPUs), `normal`
  partition, both windows in one job, `--time=01:30:00` (a guess of 10–20 min per window from the CPU time).

**What the smoke cannot test:** lags above 2 and persist10 on trace data (windows of 2 and 3 steps; the self-test
covers the lag bookkeeping on a synthetic part only); the memory of 12 kept bases per part and the run time of 48
steps (extrapolated from the smoke's time per step); a skipped step in a real window; the Muon columns (no Muon
window overlaps steps 3–10); AdamW at steps 3–10 is in warm-up with almost unmoved weights, so the smoke's numbers
say nothing about the D1 question.

## D2 decay probe (P8; submitted 2026-12-25, waits for the horizon control)

Question: what happens to the bounce when the learning rate falls?

**Runs** (`scripts/launch_d2.sh <name>`; 0.8B, 2 nodes, monitor `adapt:0:1`, `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8`,
snapshot `src-8f8a7c7111ae`, `MAX_STEPS=3000` as the horizon control, stop at 2,500 by `train.exit_interval`):

| Job | Name | What | Limit | State |
|---|---|---|---|---|
| 5710628 | decay-smoke | 15 steps from 5566130's step 1,000, rate falling linearly from step 1,000 to 10% at 1,500 | debug 2 × 0:30 | COMPLETED 8:39. Printed rate 2.9946e-4 at step 1,001 … 2.9190e-4 at 1,015 = 3e-5 + 2.7e-4 (1 − (s − 1000)/500) to all seven digits; 0 skipped / nan steps; 8 gradient-norm files |
| 5710664 | decay | from the horizon control's (5707219) step-2,000 checkpoint, steps 2,001–2,500, rate 3e-4 → 3e-5 linearly | 2 × 2:30, `afterok:5707219` | COMPLETED 12-27 13:16–14:33 (1:16:57, 2.57 node-h): steps 2,001–2,500, skipped / nan 0, srun exit 0 |
| 5710665 | const | the same with the schedule untouched (3e-4) | 2 × 2:30, `afterok:5707219` | COMPLETED 12-27 13:16–14:33 (1:16:27, 2.55 node-h): steps 2,001–2,500, skipped / nan 0, srun exit 0 |

**The schedule can be changed on restart**, so the brief's fallback (a short schedule from scratch) is not used. The
recipe sets `override_opt_param_scheduler`: at a restart the scheduler takes the command line's schedule and only the
sample count from the checkpoint (the job logs print "overriding … value"). The peak rate and the minimum (3e-5 = 10%)
are unchanged; only the shape is. The scheduler counts samples and the launcher gives its lengths in units of the
final batch size 2,560, while the batch size is 512 until step 3,577. `scheduler.lr_decay_style=linear
scheduler.lr_warmup_iters=400 scheduler.lr_decay_iters=500` therefore puts the end of the "warmup" at step 2,000
(rate = peak there) and the end of the linear decay at step 2,500.

**Why step 2,000 and not 3,000:** the horizon control itself covers 2,001–2,500 at the constant rate on the same
batches, so the loss of the decay run has a paired control. The recipe keeps the three latest checkpoints; when the
horizon control ends at 3,000 these are 2,000, 2,500 and 3,000.

**Why a second run (`const`), which the brief does not ask for:** the horizon control runs without the gradient-norm
recorder, so it has no lag cosines. Without `const` the cosines of the decay run could only be compared with its
own first steps, and a drift of the cosines with training could not be told from the effect of the rate. Cost:
one more run of 500 steps (about 3 node-h expected, 5 at the limit). `const` also checks the restart: its loss
should follow the horizon control's 2,001–2,500 within the spread of two runs of the same code.

**To report** (per 100 steps, decay beside const, against the learning rate): lag-1 and lag-2 cosines, the
alternating share, |G|² and the front (deepest bin with uphill ≥ 0.9); the paired train-loss gap of the decay run
against the horizon control. Validation at 2,500 exists in all three runs (same `MAX_STEPS`), but the decay runs
start their evaluation history at 2,000 and the horizon control at 1,000; compare decay with const only.

**Not checked by the smoke:** a restart from a checkpoint of the horizon control (it does not exist yet), and the
rate below 2.9e-4.

**How to run the table** (`scripts/decay_table.py`; python3.11, login node, seconds; standard library only, the
definitions are imported from `analysis/2026-12-24-horizon-seeds/scripts/seed_table.py`):

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
D=analysis/2026-12-24-adam-profiles-decay/scripts/decay_table.py
python3.11 -B $D decay=5710664 const=5710665      # defaults: --ctl 5707219 --range 2001-2500 --block 100 --lr-check decay=2000 --val-at 2500
python3.11 -B $D decay=5710628 --range 1001-1010 --block 5 --width 5 --lr-check decay=1000   # the smoke
```

Per block: the printed rate, lag-1 / lag-2 cosines, alternating share, |G|², the fronts of the windows of width
`--width` (default 20) that tile the block, and the uphill shares of the two deepest bins; then the paired loss
against `--ctl`, the validation at `--val-at` and the check of the printed rate against the D2 formula. A block, a
front window, a control or a validation the runs do not cover is refused ("NOT COVERED: …" in the cell, the list
on stderr, exit status 1); nothing is filled. Tested on the smoke only (2026-12-26): the recorder's files there hold
1,001–1,010 of the 15 steps, so 1,011–1,015 is refused for the lags; the rate matches the formula at
all 15 steps (largest relative deviation 2e-16).

## D1 run done, analysis submitted (2026-12-27 13:00)

Job 5709399 COMPLETED 08:13–12:52 (1 node, 4:38:49, 4.65 node-h): steps 1–1,050, skipped / nan 0, no traceback,
srun exit 0, key count 0. Validation 3.3770 at 500 and **2.6551 at 1,000** (Muon control 5566130: 2.9114 / 2.4311;
same validation index). Traces: halves for steps 450–497 and 1,000–1,047 (192 files), pre / post moments (16 files),
201 GB.

Submitted: trace check 5726380 (normal, 1 node, 0:15; the command of 5709400 on the run's trace and adamstat
directories) and the profile job 5726379 (normal, 1 node, 1:00; `WINDOWS="450:48 1000:48"`, output in `data/full/`).

## D1 result (2026-12-27): AdamW beside Muon, per rank bin

Trace check 5726380 (1 node, 0:03:19): all 9 checks pass on both windows; replay of m, v against the post moments
pooled 5.5e-3 / 1.7e-3 (450–497) and 4.1e-3 / 1.3e-3 (1,000–1,047), worst matrix 1.2e-2. Profile job 5726379
(normal, 1 node, 0:27:31, 0.46 node-h): self-test passed, both windows complete (122 parts × 48 steps), replay
PASS, energy shares sum to 1 within 8e-10, no nan. Full tables per matrix kind: `data/full/profiles_w450-497.md`
and `data/full/profiles_w1000-1047.md` (the raw per-step CSVs beside them are 45 MB).

All kinds pooled; bins = rank 1, to 1%, 1–2%, 2–5%, 5–10%, 10–25%, 25–50%, 50–100%. Muon's numbers are read from
`analysis/2026-12-24-benches/data/e3_profiles.csv` (bench windows 494 and 1,002), not recomputed. The two
optimizers are two different trajectories, and each uses its own basis (AdamW: SVD of its first moment).

| window | quantity | optimizer | rank 1 | to 1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 450–497 | relative gain | AdamW | 0.99 | 1.05 | 1.07 | 1.08 | 1.09 | 1.10 | 1.12 | 1.14 |
| | | Muon | 0.42 | 0.93 | 1.21 | 1.45 | 1.71 | 2.15 | 2.73 | 3.78 |
| 1,000–1,047 | relative gain | AdamW | 0.75 | 0.80 | 0.82 | 0.82 | 0.83 | 0.85 | 0.87 | 0.90 |
| | | Muon | 0.31 | 0.78 | 1.02 | 1.21 | 1.41 | 1.74 | 2.23 | 3.01 |
| 450–497 | energy share | AdamW | 0.314 | 0.233 | 0.071 | 0.090 | 0.061 | 0.084 | 0.072 | 0.076 |
| | | Muon | 0.719 | 0.154 | 0.029 | 0.030 | 0.018 | 0.021 | 0.015 | 0.013 |
| 1,000–1,047 | energy share | AdamW | 0.269 | 0.168 | 0.061 | 0.090 | 0.076 | 0.120 | 0.106 | 0.110 |
| | | Muon | 0.758 | 0.114 | 0.021 | 0.024 | 0.018 | 0.026 | 0.020 | 0.019 |
| 450–497 | noise share | AdamW | 0.011 | 0.047 | 0.110 | 0.177 | 0.247 | 0.312 | 0.358 | 0.381 |
| | | Muon | 0.011 | 0.059 | 0.124 | 0.190 | 0.278 | 0.345 | 0.393 | 0.421 |
| 1,000–1,047 | noise share | AdamW | 0.038 | 0.133 | 0.230 | 0.295 | 0.354 | 0.398 | 0.427 | 0.442 |
| | | Muon | 0.047 | 0.132 | 0.242 | 0.321 | 0.388 | 0.426 | 0.450 | 0.463 |
| 450–497 | persistence (lags 9–12) | AdamW | −0.00 | 0.00 | 0.02 | 0.04 | 0.09 | 0.18 | 0.29 | 0.36 |
| | | Muon | −0.00 | 0.01 | 0.02 | 0.05 | 0.09 | 0.14 | 0.19 | 0.24 |
| 1,000–1,047 | persistence (lags 9–12) | AdamW | 0.00 | 0.02 | 0.06 | 0.12 | 0.22 | 0.38 | 0.61 | 0.74 |
| | | Muon | 0.01 | 0.02 | 0.08 | 0.14 | 0.26 | 0.39 | 0.52 | 0.66 |

Reading.
- **Gain.** AdamW's relative gain is nearly flat over the rank bins: bottom half / rank 1 = 1.15 (450) and 1.20
  (1,000). Muon's rises 9.0 and 9.7 times from rank 1 to the bottom half. The prediction "AdamW sensitivity
  roughly flat" holds.
- **Noise share and persistence** have the same shape under both optimizers (noise share from 0.01–0.05 at rank 1 to
  0.38–0.46 in the bottom half; persistence from 0 to 0.36 / 0.74 against Muon's 0.24 / 0.66).
- **Energy.** AdamW's gradient has 31% / 27% of its energy in its rank-1 direction and 7.6% / 11% in the bottom half;
  Muon's 72% / 76% and 1.3% / 1.9%. The bases differ, so this is a comparison of shapes, not of the same directions.
- **Linearity of the gain** (re-read at 450 and 1,000 as announced): the size of the update change scales
  linearly, gain(1/2) / gain(1) = 1.001–1.003 (450) and 1.003–1.007 (1,000) in every bin, but the pooled
  nonlinearity |δu₁ − 2 δu_½| / |δu₁| is 0.14–0.18 (450) and 0.12–0.16 (1,000). So the non-linearity seen at
  steps 3–10 (0.13–0.20) is not a start-up effect. Not explained here: a perturbation of the noise level changes
  the update's direction non-proportionally while its size stays proportional.

## D2 result (2026-12-27): the bounce goes away as the learning rate falls

`scripts/decay_table.py decay=5710664 const=5710665 --lr-check decay=2000 --ctl 5707219` → `data/decay_table.md`.
Per 100 steps; lag-1 / lag-2 = cosine of the whole Muon gradient with the gradient 1 / 2 steps earlier; front =
largest rank fraction that is uphill in at least 0.9 of a 20-step window (five windows per block).

| steps | run | learning rate, first → last | lag-1 / lag-2 | alternating share | mean \|G\|² (Muon part) | fronts of the five windows | paired loss − control |
|---|---|---|---|---|---|---|---|
| 2,001–2,100 | decay | 2.99e-4 → 2.46e-4 | −0.790 / +0.695 | 0.744 | 0.00634 | 25% 25% 25% 25% 10% | −0.0048 ± 0.0011 |
| | const | 3.00e-4 | −0.816 / +0.715 | 0.765 | 0.00766 | 25% × 5 | +0.0000 |
| 2,101–2,200 | decay | 2.45e-4 → 1.92e-4 | −0.707 / +0.614 | 0.662 | 0.00435 | 10% 10% 10% 10% 5% | −0.0175 ± 0.0013 |
| | const | 3.00e-4 | −0.815 / +0.713 | 0.763 | 0.00780 | 25% × 5 | −0.0000 |
| 2,201–2,300 | decay | 1.91e-4 → 1.38e-4 | −0.532 / +0.425 | 0.480 | 0.00274 | 5% 5% 2% 2% 1% | −0.0302 ± 0.0010 |
| | const | 3.00e-4 | −0.817 / +0.715 | 0.766 | 0.00790 | 25% × 5 | +0.0000 |
| 2,301–2,400 | decay | 1.37e-4 → 8.4e-5 | −0.233 / +0.122 | 0.178 | 0.00170 | 1% 1% rank 1 rank 1 rank 1 | −0.0410 ± 0.0009 |
| | const | 3.00e-4 | −0.822 / +0.724 | 0.773 | 0.00809 | 25% × 5 | +0.0000 |
| 2,401–2,500 | decay | 8.3e-5 → 3.0e-5 | **−0.009 / −0.016** | −0.004 | 0.00130 | rank 1 rank 1 rank 1 none none | −0.0491 ± 0.0005 |
| | const | 3.00e-4 | −0.822 / +0.720 | 0.770 | 0.00827 | 25% × 5 | +0.0000 |

Validation at 2,500 (the two runs share `MAX_STEPS` and evaluation history): decay 2.0966, const 2.1491,
difference **−0.0525**.

Answer. With the rate constant the bounce stays as it was (lag-1 −0.82, lag-2 +0.72, front at 25%, |G|² slowly
rising). With the rate falling linearly to 10% it fades in step with the rate: lag-1 −0.79 → −0.71 → −0.53 → −0.23
→ −0.01, the alternating share 0.74 → 0.00, the front retreats from 25% of the ranks to rank 1 and then to nothing,
and |G|² of the Muon part falls 6.4 times (0.0083 → 0.0013). Over the last 100 steps (rate 28% → 10% of the peak)
successive gradients are uncorrelated. The train loss falls 0.049 below the control's and the validation loss
0.0525 below the constant-rate run's in these 500 steps.

Checks. Both runs: loss at step 2,001 equal to the horizon control's to every printed digit, steps 2,001–2,500,
skipped / nan 0, no traceback, srun exit 0, key count 0. The printed rate of `decay` equals 3e-5 + 2.7e-4 (1 − (s
− 2000)/500) at every step (largest relative deviation 4e-16). `const` follows the control 5707219 on 2,001–2,500
in the mean (block means within ±0.00002) but **not digit for digit**: single steps differ by up to 0.0019 (step
2,217). The two runs differ in the gradient-norm recorder only (on in `const`); the 15-step smoke of 12-25 had
found the recorder leaves the losses unchanged, so over 500 steps that does not hold to the last digit. Not looked
into further. Node-hours 2.57 + 2.55 = 5.11.

