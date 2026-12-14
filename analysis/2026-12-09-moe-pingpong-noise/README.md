# Why does the ping-pong front recede on 35B-A3B? Batch-size dial on 0.8B (2026-12-09)

WORKLOG §20. Budget ≤ 8 node-hours (nodes × WALLTIME of every submitted job).

## Question

The ping-pong front (share of the top singular directions of Muon's step that hop cleanly, uphill
≥ 0.9) spreads down the ranks and holds at constant LR on 0.8B and 9B. On 35B-A3B at constant LR
it recedes: routed experts lose it even at rank 1 by step ~575, dense matrices recede from 10% to
1% by step 1,500 (`../2026-12-08-pingpong-scaling/RUNS.md` "Verdict", `data/35b-constlr-1500/`).
Is the cause the batch size per matrix? With 256 experts and top-8 routing, each expert sees ~1/32
of the tokens (~65k of 2.1M per step).

- **H1 (noise).** Clean hopping needs ρ = h·η/σ ≈ 10 (hop slope swing over the std of the
  gradient noise; toy in `../2026-12-08-pingpong-scaling/THEORY.md`). A toy front does not recede
  at constant η, so a receding front needs the effective ρ to fall (~3× for 35B rank 1). An expert's
  noise std is ~√32 larger. The gradient noise scale grows as the loss falls, so a fixed batch
  drops below it: experts first, then the dense matrices.
- **H2 (moving optimum).** Routing drift moves each expert's optimum.

Prediction under H1: at GBS 16 the 0.8B front stays near rank 1 and recedes like the 35B
experts; GBS 64 lies in between; GBS 512 (5566130) is the reference.

Caveat for the analysis: the monitor scores each step with the next step's gradient. At GBS 16
that gradient comes from 16 sequences, so the uphill share is noisier as a *measurement*. The
same holds for a 35B expert (~1/32 of the tokens). The dial tests H1 as a whole and cannot by
itself separate "noise stops the hopping" from "noise hides the hopping". The gradstat numbers
below give σ per matrix kind, so a toy run at the measured ρ can separate the two.

## Runs

(B) 0.8B batch dial: the command of 5566130 (`OPTIMIZER=muon-zero1 GLOBAL_DP=2
MUON_SPECTRAL=adapt:0:1`, K = 1, 2 nodes, 1,000 steps) on 5566130's code snapshot
(`SRC_SNAPSHOT=src-7b1b311112f7`), plus `GRADSTAT=1` (patch set xdc-gradstat, which only reads;
combined with the adapter before in 5561453). Changes:

| | 5566130 (reference) | GBS 16 | GBS 64 |
|---|---|---|---|
| batch | ramp schedule, 512 for steps 1–1,000 | constant 16 (`GBS_RAMP=none`) | constant 64 |
| microbatches per rank (MBS 2, DP 8) | 32 | 1 | 4 |
| LR schedule | warmup 100 × 2560 samples, decay 95,368 × 2560 | warmup 500 iterations, decay 476,840 (budget argument; MAX_STEPS sets `lr_decay_iters`) | same |
| LR at step 1 / 500 / 1,000 | 6e-7 / 3e-4 / 2.999993e-4 | identical per step (all lengths scale by GBS/512) | identical |
| evaluation | at 500 and 1,000, 16 × 512 sequences | at 1,000 only, 32 × 16 = 512 sequences | 8 × 64 = 512 sequences |
| checkpoint | 500, 1,000 | 1,000 | 1,000 |

Command (G = 16 or 64): `MODEL=0.8b MBS=2 GLOBAL_DP=2 OPTIMIZER=muon-zero1
MUON_SPECTRAL=adapt:0:1 GRADSTAT=1 GBS_RAMP=none GBS=$G WARMUP=500 MAX_STEPS=1000
EVAL_INTERVAL=1000 EVAL_ITERS=$((512/G)) SAVE_INTERVAL=1000 WALLTIME=01:15:00 MAX_RESUBMITS=0
SRC_SNAPSHOT=src-7b1b311112f7 EXP_SUFFIX=ppnoise EXTRA="dist.distributed_timeout_minutes=90"
./launch.sh train 2 476840`. Slurm requeue is switched off (`scontrol update … Requeue=0`). The
smoke uses the GBS-16 command with `MAX_STEPS=60 EVAL_INTERVAL=2000 SAVE_INTERVAL=0
WALLTIME=00:15:00 PARTITION=debug EXP_SUFFIX=ppnoise-smoke` and `train.exit_duration_in_mins=0`
in EXTRA.

| Job | What | Nodes × WALLTIME | Worst case | Estimate | Status |
|---|---|---|---:|---|---|
| 5586056 | smoke, GBS 16, 60 steps, no save (debug) | 2 × 0:15 | 0.50 | ~12 min | submitted 15:10 |
| 5586057 | GBS 16, 1,000 steps (`afterok:5586056`) | 2 × 1:15 | 2.50 | ~1.0–1.5 s per step: ~35 min | submitted 15:10 |
| 5586058 | GBS 64, 1,000 steps (`afterok:5586056`) | 2 × 1:15 | 2.50 | ~1.7–2.2 s per step: ~45 min | submitted 15:10 |
| | **Sum** | | **5.50** | ~2.6 node-h | |

Step-time estimate: 5566130 ran 7.9 s per step with 32 microbatches. The fixed part per step
(adapter ~0.34 s, Newton-Schulz, gradient reduce-scatter, cross-datacenter all-reduce,
all-gather, gradstat) is probably ~0.7–1.2 s, and one microbatch takes ≤ 0.23 s. Exit at 60 min
(WALLTIME − 15), after ~9 min of start-up, so up to ~3 s per step still reaches step 1,000. The
smoke measures the real step time.

Run directories (`/capstor/scratch/cscs/yqin/mbcscs/runs/`):
`train-q35-0.8b-gbs16-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2-max1000-ppnoise`,
`train-q35-0.8b-gbs64-…-max1000-ppnoise`, smoke `train-q35-0.8b-gbs16-…-max60-ppnoise-smoke`.
Job logs: `logs/<job name>-<job id>.log`. The monitor writes to `<run dir>/logs/spectral_adapt/`,
gradstat to `<run dir>/logs/gradstat/`.

(A) Gradient noise scale per kind of matrix.

- **0.8B: existing data, no job.** The 5553596 run (§15: plain Muon, GBS 512, the same schedule,
  steps 1–2,000) has gradstat for every step:
  `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat/`
  (160 files `stats_r<rank>_s<step>.npz`: per matrix `aa, bb, ab, gg, …`). The two runs above add
  the same numbers at GBS 16 and 64.
- **35B-A3B: not submitted. The xdc-gradstat patch does not fit with the experts.**
  Structurally it would cover them: Megatron gives the expert bucket groups the inter-instance
  all-reduce (`distributed_data_parallel.py` lines 292–300), and the recorder walks
  `expert_parallel_bucket_groups`. Memory rules it out. On instance 0 the patch keeps, per Muon
  matrix, the last 8 reduced gradients (`MatrixState.hist`, `LAGS = (1, 2, 4, 8)`, bf16 clones), a
  per-element EMA of the squares (fp32), and a copy of the local shard before the all-reduce
  (bf16). On a stage-0 GPU of the 35B (EP 4, expert-DP 2 inside a datacenter) the local shard holds
  21 layers × 64 experts × 3.15M / 2 ≈ 2.1B expert values. That is 33.8 GB of history, 8.5 GB of
  EMA and 4.2 GB of copy, ≈ 47 GB, against ~5 GB free on the fullest GPU (smoke 5566224: 5.10 GB,
  of which the monitor holds 0.5 GB). More nodes do not fix this: with 16 nodes the history alone
  is ~17 GB.
- **What the 35B needs (not written, as the brief says).** A norm-only mode with no copy and no
  history. Before the inter-instance all-reduce, each instance writes the squared norm of its own
  gradient per matrix (one segment sum per bucket over the parameters' offsets in the shard).
  After it, instance 0 writes |g|². With two instances, ⟨a,b⟩ = 2|g|² − (|a|² + |b|²)/2. This
  costs a few kB of memory, ~40–60 lines in the patch, a unit test against the full gradstat on
  0.8B, then one 8-node job of ~10 steps from each of the checkpoints at 1,000 and 1,500 (8 ×
  0:25 = 3.3 node-hours worst case each). **Written and submitted: next section.**

(C) 35B-A3B at 8× batch (GBS 4096) from 5577149's step 1,500: smoke 5592267, production 5593867 (K = 24; it replaces
5592270, cancelled before it started for memory); section "Run: 35B-A3B
at 8× batch" at the end.

## Norm-only gradstat (`GRADSTAT=norms`) and the 35B noise scale (2026-12-09 evening)

**Patch** (`patches/optional/xdc-gradstat/megatron-lm/0001-xdc-gradstat.patch`, same set, header
updated): `ddp.record_pre_inter_instance_sqnorms` makes `start_grad_sync` compute, right before the
cross-datacenter all-reduce, the squared norm of every parameter's part of the rank's gradient shard
(`local_param_segments` from `bucket.param_to_index`, `segment_sqnorms` = `torch._foreach_norm` in
fp32, stored as float64; one float per segment, no copy). Before the optimizer step
`xdc_gradstat._NormRecorder` computes the same segments' norms of the reduced gradient and writes,
on **every** datacenter and rank, `<run>/logs/gradnorms/norms_r<rank>_s<first step>.npz`: `data`
[T, P, 2] = (aa = |own|², gg = |reduced|²), `names` (local), `gids` (global layer number and
`.e<global expert>` for routed experts: the same matrix has the same id on every pipeline / expert
rank), `segs` (start, end in the flattened parameter, numel), `expert` (expert-parallel bucket),
and `tokens` [T, routers, 256] = tokens routed to each expert in the global batch of the step,
summed over microbatches (the router's `global_tokens_per_expert`, kept in
`last_global_tokens_per_expert` by `reset_global_aux_loss_tracker` before zeroing; both
datacenters, so ≈ 2× one datacenter's). It covers every parameter, not only Muon matrices
(router, norms, biases, embeddings → kinds `router`, `other`, `embed_out`). Squared norms add over
segments and ranks; the analysis sums per gid. Shared expert = `shared_experts` in the name
(dense bucket); routed experts = `.experts.`. Caveat: word embeddings and output layer get the
pipeline-stage / MTP all-reduce after the exchange, so their gg is not the average of the two aa:
excluded from the estimates. Flush every 10 steps and at the end. `launch.sh`: `GRADSTAT=norms`
(run name `-gnorms`), `GRADSTAT=both` (full + norms, for validation); `train/pretrain.py
--gradstat-norms-dir`. Unit test `tests/test_xdc_gradnorms.py` (norms vs float64 torch norms,
segments cover every element once over ranks, global ids, recorder files, router counts; then the
full-mode tests of `tests/test_xdc_gradstat.py`).

**Estimator** (`scripts/noise_scale.py`, numpy, login node). Half-batches A, B (one per
datacenter) of b = GBS/2 sequences each, G = (G_A + G_B)/2 (the reduced gradient; checked in §15:
the mean of the two own gradients is the reduced one). With E|G_A|² = |g|² + tr Σ / b and
E|G|² = |g|² + tr Σ / (2b):

    tr Σ / (2b) = mean(|G_A|², |G_B|²) − |G|²        |g|² = 2|G|² − mean(|G_A|², |G_B|²)
    B_simple = tr Σ / |g|²  (sequences)

estimated per kind as a ratio of sums over the kind's matrices and the steps (the same as
(B/4)·Σ|a − b|² / Σ⟨a, b⟩ above). Per routed expert matrix `--experts out.csv` adds B_simple and the
expert's tokens per step, so experts can be compared by their token count.

- `noise_scale.py norms <run>/logs/gradnorms --gbs 512 [--steps a:b] [--experts f.csv]`
- `noise_scale.py full <run>/logs/gradstat --gbs 512 [--steps a:b]` (full mode, datacenter 0)
- `noise_scale.py validate <run>/logs/gradnorms <run>/logs/gradstat` (one `GRADSTAT=both` run:
  DC 0's aa = full aa, DC 1's aa = full bb (full mode rebuilds it as 2g − a from the bf16 average,
  so ~1e-3), gg = full gg, DC 1's gg = DC 0's)

**Reference, 5553596 (full gradstat, GBS 512, plain Muon), steps 1,001–1,020** (`noise_scale.py
full … --gbs 512 --steps 1001:1020`; also the self-test of the script):

| kind | matrices × steps | B_simple (sequences) | noise share of \|G\|² |
|---|---:|---:|---:|
| attention | 240 | 26.9 | 0.050 |
| GDN | 720 | 89.3 | 0.148 |
| MLP | 960 | 139.9 | 0.215 |
| MTP | 100 | 45.6 | 0.082 |

**Runs** (code snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-821b8735e383`, scripts `src-64a3a13ea59f`;
requeue off; dependencies set with `scontrol update … Dependency=afterok:…`, because
`SBATCH_DEPENDENCY` in launch.sh's environment was ignored):

| Job | What | Nodes × WALLTIME | Worst case | Estimate |
|---|---|---|---:|---|
| 5591048 | unit test `SNAP=<snapshot> TEST=tests/test_xdc_gradnorms.py NPROC=1 sbatch --job-name=mbcscs-gnorms-unit tests/run_dion_tests.sbatch` (debug) | 1 × 0:15 | 0.25 | ~3 min |
| 5591050 | 0.8B validation, `GRADSTAT=both`, steps 1,001–1,020 from 5566130's checkpoint 1,000, no save (debug; afterok:5591048) | 2 × 0:20 | 0.67 | ~10–12 min |
| 5591051 | 35B-A3B `GRADSTAT=norms`, steps 1,001–1,012 from 5575983's checkpoint 1,000 (normal; afterok:5591050) | 8 × 0:25 | 3.33 | ~16–18 min (5574241: 8 steps after a load in 14:08) |
| 5591052 | 35B-A3B `GRADSTAT=norms`, steps 1,501–1,512 from 5577149's checkpoint 1,500 (normal; afterok:5591050) | 8 × 0:25 | 3.33 | ~16–18 min |
| | **Sum** | | **7.58** | ~5 node-h |

0.8B command: `MODEL=0.8b MBS=2 GLOBAL_DP=2 OPTIMIZER=muon-zero1 GRADSTAT=both MAX_STEPS=1020
EVAL_INTERVAL=2000 FINAL_EVAL=0 SAVE_INTERVAL=0 WALLTIME=00:20:00 PARTITION=debug MAX_RESUBMITS=0
EXP_SUFFIX=gnorms-val EXTRA="dist.distributed_timeout_minutes=90 train.exit_duration_in_mins=0
checkpoint.load=<5566130 run dir>/checkpoints checkpoint.exit_on_missing_checkpoint=true"
./launch.sh train 2 1T` (5566130's schedule: GBS 512, LR ≈ 3e-4; monitor off, which does not change
training at gain 0). 35B command: `OPTIMIZER=muon-zero1 GLOBAL_DP=2 GRADSTAT=norms MAX_STEPS=1012|1512
EVAL_INTERVAL=2000 FINAL_EVAL=0 SAVE_INTERVAL=0 WALLTIME=00:25:00 PARTITION=normal MAX_RESUBMITS=0
EXP_SUFFIX=gnorms-from1000|gnorms-from1500 EXTRA="dist.distributed_timeout_minutes=90
train.exit_duration_in_mins=0 checkpoint.load=<5575983|5577149 run dir>/checkpoints
checkpoint.exit_on_missing_checkpoint=true" ./launch.sh train 8 1T`; `SUBMIT=0` diff of the
arguments against 5575983: monitor off, `ddp.record_pre_inter_instance_sqnorms=true`,
`--gradstat-norms-dir`, train_iters, save_interval 0, exit timer 0, load dir; nothing else.

Run directories (`/capstor/scratch/cscs/yqin/mbcscs/runs/`):
`train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gnorms-gdp2-max1020-gnorms-val`,
`train-q35a3b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max1012-gnorms-from1000`,
`train-q35a3b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max1512-gnorms-from1500`; norms in
`<run>/logs/gradnorms/`, job logs `logs/<job name>-<job id>.log` (unit test
`logs/mbcscs-gnorms-unit-5591048.log`).

Checks for the analysis task: unit log ends "ALL PASSED"; 0.8B log has "xdc_gradstat (norms): rank …
records … segments"; `validate` prints VALID; 0.8B B_simple close to the reference table; 35B logs
load iteration 1,000 / 1,500, lm loss ≈ 2.14 / 1.99, peak memory unchanged against 5575983 (the
mode adds no buffers), 12 steps written by all 32 ranks with `tokens`.

## Analysis plan (later)

Per kind of matrix (0.8B: GDN, attention Q/K/V/gate/proj, MLP; 35B: routed experts, shared
expert, attention, GDN, router) and per window of steps, from the two datacenters' gradients a, b
(each from B/2 sequences): |G|² ≈ ⟨a,b⟩, tr Σ ≈ (B/4)·|a − b|², and B_simple = tr Σ / |G|² =
(B/4)·Σ|a − b|² / Σ⟨a,b⟩ (sums over the matrices of the kind and the steps of the window). Then
compare B_simple with the batch actually used (512, 64, 16; for an expert, ~B/32 in tokens). Then
put the front of the GBS-16/64 runs next to 5566130's, using
`../2026-12-08-pingpong-scaling/scripts/pingpong_front.py`.

## Results: 0.8B batch dial (2026-12-09 evening, login node, no job)

Runs 5586057 (GBS 16, val 3.633 at 1,000) and 5586058 (GBS 64, val 2.974), both COMPLETED; GBS-512
references 5566130 (monitor) and 5553596 (gradstat). Outputs in `data/`: `gbs{16,64,512}/front_*.{txt,csv}`
(pingpong_front.py, 20-step windows tiling steps 1–1,000), `front_dial_blocks.csv` (per run, kind, 100-step
block and bin: uphill, r, after/before_in, mean after, mean |after|, mean before_in, fronts), `noise_blocks.{csv,md}`
(B_simple per run, kind and block). Commands at the end.

**Front per 100-step block, all matrices** (front ≥ 0.9 deepest / shallowest of the five windows; uphill share of
the top four bins rank 1, to 1%, 1–2%, 2–5%). 35B experts from `../2026-12-08-pingpong-scaling/data/35b-constlr-1500/front_blocks.md`
(24-step windows).

| block | GBS 16 | GBS 64 | GBS 512 (5566130) | 35B routed experts |
|---|---|---|---|---|
| 101–200 | none / none · .78 .64 .56 .48 | 1% / none · .90 .87 .83 .76 | 10% / 2% · .94 .94 .93 .92 | rank 1 · .94 .85 .75 .64 |
| 201–300 | none / none · .81 .76 .71 .63 | 2% / 1% · .95 .94 .92 .87 | 25% / 10% · .99 .99 .98 .96 | rank 1 · .97 .86 .78 .70 |
| 301–400 | none / none · .83 .78 .73 .66 | 5% / 2% · .96 .97 .95 .91 | 50% / 25% · .99 1.0 1.0 .99 | rank 1 · .96 .85 .77 .70 |
| 401–500 | rank 1 / none · .84 .79 .73 .65 | 5% / 5% · .97 .97 .96 .92 | 50% / 50% · .99 1.0 1.0 1.0 | rank 1 · .94 .80 .73 .66 |
| 501–600 | none / none · .87 .78 .70 .63 | 5% / 2% · .97 .97 .95 .90 | 50% / 50% · 1.0 | rank 1 / none · .90 .74 .67 .62 |
| 601–700 | none / none · .85 .74 .67 .60 | 2% / 2% · .98 .95 .92 .86 | 50% / 50% · 1.0 | none · .87 .69 .63 .59 |
| 701–800 | none / none · .85 .69 .63 .57 | 2% / 1% · .98 .93 .90 .83 | 50% / 50% · 1.0 | none · .85 .66 .61 .57 |
| 801–900 | none / none · .84 .68 .61 .56 | 1% / 1% · .98 .91 .87 .80 | 50% / 50% · 1.0 | none · .82 .64 .59 .56 |
| 901–1000 | none / none · .79 .63 .58 .54 | 1% / rank 1 · .99 .91 .85 .79 | 50% / 50% · 1.0 | none · .81 .63 .59 .56 |
| loss 901–1000 | 3.63 | 2.97 | 2.43 | |

Per kind (block 301–400 → 901–1000, deepest / shallowest): GBS 64 MLP fc1 25%/10% → 5%/5%, fc2 10%/5% → 2%/1%,
GDN in_proj 5%/5% → rank 1/rank 1, attn K 2%/2% → 1%/rank 1, attn V 2%/2% → 2%/1%, attn Q rank 1 throughout; GBS 16:
every kind none or rank 1 in single windows (MLP fc1 reaches 2% in one window of 301–400, rank-1 uphill ≤ 0.93);
GBS 512: 10%–100% held to 1,000 in every kind except attn gate (none until 500, then 25%).

Onsets, all matrices (bins rank 1 / to 1% / 1–2% / 2–5% / 5–10% / 10–25% / 25–50% / 50–100%):

| | after < 0 stays | uphill ≥ 0.9 stays (first reached) |
|---|---|---|
| GBS 16 | 65 / 118 / 123 / 192 / 981 / – / – / – | never (rank 1 first 394, not held) |
| GBS 64 | 57 / 71 / 78 / 88 / 106 / 126 / 162 / 202 | 180 / – / – / – (first 155 / 166 / 213 / 302, lost again) |
| GBS 512 | 53 / 63 / 70 / 77 / 86 / 95 / 105 / 112 | 84 / 94 / 104 / 117 / 145 / 248 / 963 / – |

**B_simple** (sequences; ratio of sums over the kind's matrices and the block's steps) **and B_simple / GBS**:

| block | all 16 / 64 / 512 | attention 16 / 64 / 512 | GDN 16 / 64 / 512 | MLP 16 / 64 / 512 | B_simple/GBS (all) 16 / 64 / 512 | noise share of \|G\|² 16 / 64 / 512 |
|---|---|---|---|---|---|---|
| 101–200 | 27 / 35 / 22 | 7 / 7 / 5 | 62 / 100 / 73 | 24 / 29 / 18 | 1.7 / 0.55 / 0.04 | 0.63 / 0.36 / 0.04 |
| 301–400 | 87 / 29 / 25 | 22 / 10 / 8 | 128 / 56 / 55 | 80 / 29 / 28 | 5.4 / 0.46 / 0.05 | 0.84 / 0.31 / 0.05 |
| 501–600 | 30 / 28 / 36 | 19 / 15 / 14 | 35 / 39 / 50 | 34 / 41 / 54 | 1.9 / 0.44 / 0.07 | 0.65 / 0.31 / 0.07 |
| 701–800 | 32 / 43 / 53 | 21 / 23 / 22 | 34 / 55 / 59 | 44 / 76 / 102 | 2.0 / 0.68 / 0.10 | 0.67 / 0.40 / 0.09 |
| 901–1000 | 48 / 61 / 66 | 31 / 32 / 26 | 50 / 72 / 80 | 71 / 119 / 133 | 3.0 / 0.95 / 0.13 | 0.75 / 0.49 / 0.11 |

(5553596 at 901–1000 agrees with the 1,001–1,020 reference above: attention 26, GDN 80, MLP 133.) B_simple is a
property of the training state, nearly the same at the three batch sizes (at GBS 64 and 512 it grows 2–2.6× from step 300
to 1,000; GBS 16 has a bump at 301–500 and ends lower, at a higher loss); the dial moves B_simple/GBS by 32×. All blocks and sub-kinds in `data/noise_blocks.md`.

**Front vs noise.** The front tracks B_simple/B across the dial and inside each run: GBS 512 (B_simple/B ≤ 0.13)
spreads to 50% and holds; GBS 64 grows to 5% while B_simple/B falls 0.55 → 0.34 (101–500), then recedes to 1% / rank 1
as it rises 0.44 → 0.95 (501–1,000), at a constant LR; GBS 16 (B_simple/B 1.7–5.4) never holds even rank 1, and its
rank-1 uphill peaks (0.87) in 501–600, where B_simple/B is lowest after step 200 (1.9). Across kinds it does not: MLP has the largest
B_simple and the deepest front (ρ = hη/σ per direction also depends on h and on σ along the top directions, which
the whole-matrix B_simple does not see). The 35B routed experts (~1/32 of 512 sequences = 16) sit between GBS 64
and GBS 16 until ~500 (rank 1 clean, lower bins like GBS 16) and match GBS 16 from ~800: 901–1000 uphill
.81 .63 .59 .56 vs .79 .63 .58 .54.

**Q3: noise stops the clean hop, it does not only hide it.** Per direction, top four bins, all matrices
(`front_dial_blocks.csv`; m = |mean after| / std of after, from r and, independently, from the uphill share
assuming Gaussian after; they agree to ±0.2 where m < 1.5):

| block, bin | mean after 16 / 64 / 512 | after/before_in 16 / 64 / 512 | m 16 / 64 / 512 |
|---|---|---|---|
| 401–500 rank 1 | −0.153 / −0.501 / −0.659 | −0.27 / −0.72 / −0.84 | 1.0–1.2 / 1.9–2.4 / ≥ 2.4 |
| 401–500 2–5% | −0.0021 / −0.0052 / −0.0149 | −0.05 / −0.18 / −0.59 | 0.4 / 1.4–1.5 / ≥ 3 |
| 901–1000 rank 1 | −0.044 / −0.125 / −0.290 | −0.15 / −0.50 / −0.87 | 0.7–0.8 / 2.2–2.5 / ≥ 3 |
| 901–1000 2–5% | −0.00019 / −0.00076 / −0.0033 | −0.01 / −0.06 / −0.36 | 0.1 / 0.8 / ≥ 2.6 |

- The overshoot is still there on average at GBS 16: mean after < 0 in each of the top four bins in every block from
  201 on, and the after < 0 onsets reach the 2–5% bin (192). But it is 4–7× (rank 1) to 7–18× (2–5%) smaller than at
  GBS 512 at the same η, and after/before_in falls from −0.83…−0.87 to −0.15…−0.34 (rank 1) and to −0.01…−0.06
  (2–5%). If noise only hid an unchanged hop, mean after (unbiased by the next step's noise) would stay at the
  GBS-512 value and only |after| would grow. Even after subtracting the toy's in-sample bias (≈ 0.5 s) from
  before_in, the GBS-16 ratio is −0.01…−0.43, far from the −1 that THEORY C3 requires for any stationary hop at
  any noise: the top directions at GBS 16 are mostly still descending, not orbiting an optimum.
- The monitor cannot hide a clean hop here: the update and the score use gradients of the same batch, so the
  measurement noise is the dynamics' noise. A clean hop needs ρ ≈ 10 (toy); its mean after −hcη/2 is then ≥ 5 noise
  std and the uphill share would read Φ(ρ/2) ≈ 1. Measurement alone pushes uphill below 0.9 only for ρ < 2.6, where
  the toy no longer hops cleanly. The measured m at GBS 16 (0.1–1.2) means ρ ≤ 2m ≈ 0.2–2.4 even if the step still
  hopped symmetrically: deep in the toy's noise regime (uphill 0.51–0.60 at ρ 0.1–1.8; rank 1 here reads 0.79–0.87,
  the top direction keeps more signal than the toy's scalar). GBS 64 sits at m ≈ 0.8–2.5 (ρ ≲ 2–5), GBS 512 at m ≥ 2.4.

**Verdict.** H1 (noise) is sufficient: a smaller batch alone, with the same per-step LR and no routing, (1) makes the
front shallower in order 512 > 64 > 16, (2) makes it recede at constant LR as B_simple grows with training (GBS 64:
5% → rank 1 from 500 to 1,000, the window where the 35B experts lose rank 1), and (3) reproduces the 35B experts'
late uphill profile at 16 sequences per step, the experts' token share. H2 (routing drift) is not needed for the
0.8B result and is not excluded as an extra factor for the MoE; the 35B norm runs decide it (prediction below).
Matched loss does not rescue the small batches (GBS 512 at loss 3.4, steps 301–400: 50% / 25%; GBS 64 at 3.5,
501–600: 5% / 2%; GBS 16 at 3.6–3.7: none), although GBS 512 was then at a lower LR.

**Prediction for 5591051 / 5591052 (35B norm-only, steps 1,001–1,012 and 1,501–1,512) if H1 holds.** The norms
estimator gives B_simple in sequences of the global batch (b = 256 per datacenter).
- Routed experts: B_simple ≈ 32× the shared expert's, i.e. ≳ 1,000–5,000 sequences, B_simple / 512 ≳ 2–5 (noise
  share of |G|² ≳ 0.65–0.85, the GBS-16 regime); per expert B_simple ∝ 1 / tokens routed to it (B_simple × tokens
  roughly constant over experts; the least-loaded experts noisiest).
- Shared expert (all tokens): B_simple ~ 50–250 like the 0.8B MLP, B_simple / 512 ≲ 0.5 (share ≲ 0.3).
- Dense (attention, GDN): B_simple a few tens to ~200; since the 35B dense front recedes 10% → 2% by 1,500, H1
  needs their share to rise from 1,000 to 1,500 and to lie above the 0.8B GBS-512 level (≳ 0.2–0.3, the 0.8B GBS-64
  level while its front was at 2–5%).
- Falsifiers: routed-expert B_simple ≲ 3× the shared expert's or not ∝ 1/tokens → H1 fails for the experts, H2
  favoured; dense share ≤ 0.12 (0.8B GBS-512 level) → the dense recession is not noise.

Commands (login node; python3.11 has no numpy, python3 = 3.6 has):

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS; D=analysis/2026-12-09-moe-pingpong-noise; P=analysis/2026-12-08-pingpong-scaling/scripts
RR=/capstor/scratch/cscs/yqin/mbcscs/runs; N=train-q35-0.8b-gbs{G}-sl4096-muon-zero1-spec-adapt0x1-gradstat-gdp2-max1000-ppnoise
python3.11 $P/pingpong_front.py --run gbs16:0.8b:$RR/${N/\{G\}/16}/logs/spectral_adapt --joblog gbs16:logs/mbcscs-${N/\{G\}/16}-5586057.log \
  --run gbs64:0.8b:$RR/${N/\{G\}/64}/logs/spectral_adapt --joblog gbs64:logs/mbcscs-${N/\{G\}/64}-5586058.log \
  --run gbs512:0.8b:$RR/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon/logs/spectral_adapt \
  --joblog gbs512:logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log \
  --windows $(seq -s, 10 20 990) --width 20 --max-step 1000 --out $D/data                      # 7 s
python3.11 $D/scripts/front_dial.py --data $D/data --labels gbs16,gbs64,gbs512 --kinds all      # writes front_dial_blocks.csv
python3 $D/scripts/noise_blocks.py --run gbs16:16:$RR/${N/\{G\}/16}/logs/gradstat --run gbs64:64:$RR/${N/\{G\}/64}/logs/gradstat \
  --run gbs512:512:$RR/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
  --out $D/data/noise_blocks.csv > $D/data/noise_blocks.md                                      # 4 min
```

## Results: 35B-A3B noise scale from the norm runs (2026-12-10, login node, no job)

**Checks.** 5591048 ALL PASSED. 5591050 (0.8B, `GRADSTAT=both`): `validate` → **VALID** (2,020 matrix × step
pairs; worst relative difference aa 2.4e-7, gg 2.5e-7, bb 3.6e-4, gg DC 1 = DC 0 exactly); norm and full mode give
identical B_simple (attention 23.4, GDN 78.4, MLP 132.1; reference 5553596 at 1,001–1,020: 26.9 / 89.3 / 139.9).
5591051 / 5591052 loaded iteration 1,000 / 1,500, lm loss 2.10 / 1.99 at the last step, peak memory 73.95 / 73.85 GB
(5575983: 73.84), 32 ranks × 2 files each, `tokens` sum per router and step = 512 × 4,096 × 8 (the whole global batch;
mean 65,536 per expert = 16 sequences' worth; load 7 … 663,552, up to 10× the mean).

**Artifact on pipeline stage 1 (layers 21–39): not trusted.** The MoE parameters of stage 1 give unphysical values:
routed-expert B_simple 257 / 272 with per-matrix 10–90% quantiles 261–332 (1,000) and 282–337 (1,500), the same for
experts with < 1% of the mean load (< 650 tokens per step) as for the busiest; per-layer routers flat at 1,040–1,160
(1,000) / 1,120–1,260 (1,500); shared expert halves at the boundary (layer 20: 583 → layer 21: 266). Every stage-1 rank
reads aa/gg ≈ 1.33 on its expert segments (stage 0: 1.76), i.e. the two datacenters' own expert gradients look
correlated by ρ ≈ 0.5 whatever the load. Attention and GDN continue smoothly across the boundary. The measurement order
is right on both stages (with two optimizer instances Megatron runs the reduce-scatter and the inter-instance
all-reduce synchronously on the communication stream; the norm reads the reduce-scattered shard before the exchange,
`param_and_grad_buffer.py` 674–752), and gg is identical on both datacenters. Cause (found later; see "The stage-1
artifact: cause found" below): Megatron reduces the gradients of every stage after the first twice per step when there
are 2 optimizer instances, and the norm hook records the second, mixed shard. The 0.8B validation had no pipeline
stages. A real cross-datacenter coupling of stage-1 expert gradients would also matter for the xdc
codec work, so it needs a check (below). Stage 0 (layers 0–20) behaves physically: B_simple falls with the expert's
load. **All expert conclusions below use stage 0**; the pooled 40-layer numbers are listed but contaminated.

**B_simple per kind** (`scripts/noise_35b.py`; sequences; noise share of \|G\|² = B/(B + 512); word embeddings / output
layer and MTP apart; `dense` = attention + GDN; first / second half of the 12 steps in `data/35b_norms/summary_*.md`):

| kind | B_simple 1,001–1,012 | B/512 | share | B_simple 1,501–1,512 | B/512 | share |
|---|---:|---:|---:|---:|---:|---:|
| routed experts, stage 0 (layers 0–20) | 1,331 | 2.60 | 0.72 | 1,995 | 3.90 | 0.80 |
| routed experts, stage 1 (artifact) | 257 | 0.50 | 0.33 | 272 | 0.53 | 0.35 |
| routed experts, all 40 layers (contaminated) | 1,214 | 2.37 | 0.70 | 1,732 | 3.38 | 0.77 |
| shared expert fc1 + fc2, stage 0 | 287 | 0.56 | 0.36 | 364 | 0.71 | 0.42 |
| shared expert, stage 1 (suspect) | 84 | 0.16 | 0.14 | 93 | 0.18 | 0.15 |
| shared expert, all layers | 98 | 0.19 | 0.16 | 108 | 0.21 | 0.18 |
| router (stage 1 suspect) | 735 | 1.44 | 0.59 | 1,272 | 2.48 | 0.71 |
| attention | 81 | 0.16 | 0.14 | 135 | 0.26 | 0.21 |
| GDN | 161 | 0.31 | 0.24 | 197 | 0.38 | 0.28 |
| dense (attention + GDN) | 108 | 0.21 | 0.18 | 157 | 0.31 | 0.24 |
| other (norms, conv1d, A_log, dt_bias, shared gate) | 68 | 0.13 | 0.12 | 76 | 0.15 | 0.13 |
| MTP (all its parameters) | 29 | 0.06 | 0.05 | 27 | 0.05 | 0.05 |
| embeddings / output layer (not trusted) | 81 | – | – | 88 | – | – |

Per layer: `data/35b_norms/layers_from{1000,1500}.csv` (attention rises with depth, 52 → 101 over stage 0 at 1,000; GDN
61–405; layers 0–2 are erratic, small \|g\|²).

**Stage-0 routed experts by relative load l** (tokens per step / 65,536; ratio of sums within the bin; `B·l/32` is the
shared expert's B_simple if every token carried the same signal-to-noise in both):

| l bin | experts | B 1,000 | B·l/32 | B 1,500 | B·l/32 |
|---|---:|---:|---:|---:|---:|
| < 0.25 | ~1,000 | 1,219 | 4 | 6,378 | 22 |
| 0.25–0.5 | ~900 | 1,939 | 22 | 5,372 | 63 |
| 0.5–1 | ~1,400 | 2,274 | 52 | 3,726 | 86 |
| 1–2 | ~1,450 | 1,432 | 63 | 2,364 | 103 |
| 2–4 | ~550 | 865 | 71 | 1,082 | 88 |
| > 4 | ~80 | 841 | 145 | 957 | 144 |

B falls with load as l^−0.3…−0.7 (bins above l = 0.25; per expert −0.46 / −0.49), not l^−1. B·l/32 at average load (60–100)
is 3–5× below the shared expert's 290–360: per token the routed experts' gradients are cleaner than the shared expert's,
which recovers part of the 32× token dilution.

**Predictions and falsifiers.**

| test | expected (H1) | measured (stage 0) | |
|---|---|---|---|
| routed ≈ 32× shared | ~32× | 4.6× (1,000), 5.5× (1,500); all layers 12.4× / 16.0× (contaminated) | not met: ~6× less noise than predicted |
| falsifier: routed < 3× shared | – | 4.6× / 5.5× | not triggered |
| routed B ∝ 1/tokens | slope −1 | −0.3…−0.7 | partly (falls with load, but weaker) |
| routed in the GBS-16 regime (B/512 ≳ 2) | ≳ 2–5 | 2.6 / 3.9, share 0.72 / 0.80 | met |
| shared ≤ ~250 | ≤ 250 | 287 / 364 (all layers 98 / 108) | slightly above |
| dense share rises 1,000 → 1,500 | rising | 0.18 → 0.24 (attention 0.14 → 0.21, GDN 0.24 → 0.28) | met |
| falsifier: dense share ≤ 0.12 | – | 0.18 / 0.24 | not triggered |

**Verdict.** H1 (noise) for the routed experts: at GBS 512 their B_simple is 2.6–3.9× the batch (noise share 0.72–0.80),
the 0.8B GBS-16 regime where no front holds, and it grows 1.5× from 1,000 to 1,500 as the front recedes; H2 is not
needed. But the "1/32 of the tokens" model overstates the noise ~6× (routed/shared 5×, not 32×; load exponent ~−0.5,
not −1): routing gives each expert cleaner per-token gradients. Dense: the noise share rises and is above the falsifier,
but the level (B/512 = 0.21 → 0.31) puts the dense front at ~25% → ~10% on the 0.8B all-matrix mapping, against the
observed 5% → 2%: noise explains the direction of the dense recession, not all of its depth.

**Batch needed for clean hopping** (`scripts/predict_batch.py`, output `data/35b_norms/predict_batch.md`). 0.8B dial
(all matrices, steps 301–1,000) as a map B_simple/GBS → uphill of the top four bins (≤ 0.13: 1.0; 0.45: .97 .97 .95 .91;
0.68: .98 .93 .90 .83; 0.95: .99 .91 .85 .79; 1.9–3.0: .87–.79 / .78–.63 / .70–.58 / .63–.54), piecewise linear in log,
applied either to the pooled stage-0 B_simple or to every expert matrix and averaged (each matrix counts alike in the
front, and B_simple spreads 20–40× over the experts: 10–90% 1,178–26,906 at 1,000, 1,739–69,526 at 1,500). At ×1 both
give .80 .65 .60 .55 (observed 35B experts 901–1,000: .81 .63 .59 .56).

| batch | pooled B/GBS 1,000 / 1,500 | front, pooled map 1,000 / 1,500 | front, per-matrix average 1,000 / 1,500 |
|---|---|---|---|
| ×1 (512) | 2.60 / 3.90 | none / none | none / none |
| ×4 (2,048) | 0.65 / 0.97 | 2% / 1% | none / none |
| **×8 (4,096)** | 0.33 / 0.49 | **5% / 2%** (.97 .98 .96 .93 / .97 .96 .94 .89) | **rank 1 / none** (.90 .82 .77 .72 / .87 .76 .72 .67) |
| ×16 (8,192) | 0.16 / 0.24 | 5% / 5% | rank 1 / rank 1 |
| ×32 | 0.08 / 0.12 | 5% / 5% | 2% / rank 1 |
| ×64 | | | 5% / 2% |
| ×128 | | | 5% / 5% |

- **Clean hopping down to the top 5%: ~8× (1,000) to ~16× (1,500) the batch on the pooled B_simple, ~64–128× for most
  expert matrices** (≥ 256× with B_simple 1.3× higher for the faster-falling loss). B_simple grows with training, so the
  multiplier grows too.
- **8× (GBS 4,096), same per-step LR:** expert uphill clearly above GBS 512 in every bin. Pooled map: front 5% around
  1,000, receding to 2% by 1,500, like 0.8B GBS 64 at 301–600 (top four ≈ .97 .97 .95 .90). Per-matrix map: rank 1 only
  (≈ .90 .82 .77 .72 → .87 .76 .72 .67). The run tells the two apart. The dense front should go deep (B/GBS 0.03–0.04,
  the 0.8B GBS-512 regime: 25–50%). Falsifier: expert uphill unchanged at ≈ .80 .64 .59 .55 → H1 fails, H2.

**The stage-1 artifact: cause found (2026-12-10, desk + data; WORKLOG §20). It is a Megatron bug, and it changes the
training gradients too, not only the measurement.** On every pipeline stage after the first, the gradients are reduced
twice per step when there are several optimizer instances:
- With `overlap_grad_reduce` and `align_grad_reduce` (the default), the 1F1B schedule runs the last backward of those
  stages under `no_sync` (`schedules.py` 2399, 2426). So `register_grad_ready` never counts, and the bucket groups
  never leave `is_first_batch`.
- Every step the schedule's `grad_sync_func` calls `start_grad_sync` (2443–2446). Then `finalize_model_grads` →
  `finish_grad_sync` calls it again, because `is_first_batch` is still set (`param_and_grad_buffer.py` 809).
- The guard against that second call (603) tests `grad_reduce_handle`. With 2 instances the collectives run
  synchronously and leave that handle None, so the guard never fires. The second call scales the buffer again, then
  reduce-scatters and all-reduces it. At that point each rank's own shard already holds the reduced g, and the
  other shards still hold stale local gradients. The norm hook records this second, mixed shard.
- With one instance the handle is set and the guard works. Stage 0 never gets the extra call.

Per stage-1 shard, for the routed experts (intra-instance expert DP 2, scaling s = 4/16), the optimizer gets
s²·(mean of 4 + mean of the two intra partners)/2. That predicts noise-limit ρ = 12/28 = 0.43, aa/gg = 1.4 and
B_simple ≤ 0.67·B = 341. With stage 0's ρ0 ≈ 0.15 it predicts ρ = 0.52 and aa/gg = 1.31.

| check | predicted | measured (5591051 / 5591052) |
|---|---|---|
| routed ρ, every step | 0.52 | 0.48–0.54 |
| routed aa/gg | 1.31 | 1.33 |
| zero own norms (stage 1 / stage 0) | none on stage 1 | 0 / 282 |
| routed \|g\|² per element, layer 20 → 21 | 13–16× drop (from s²) | 21× drop in both runs, flat within each stage; dense params show no step |

For dense parameters on stage 1 the gradient becomes g + (2g − l_k − l_k')/16: the same mean, +11% noise variance.
The norms gain a spurious ρ ≈ 0.12·(1 − ρ). That halves B_simple for the noisy shared expert and router, and barely
moves attention / GDN.

Training impact on all GLOBAL_DP=2, PP=2 runs (35B-A3B; 9B dense):
- Stage-1 expert gradients are ×0.25. Muon is scale-invariant, and the grad norm (0.09) stays far below the clip
  (1.0), so the scale has no effect.
- Stage-1 experts get ~+25% noise variance (≈ 20% smaller effective batch); stage-1 dense parameters ~+11% (35B,
  8 ranks per instance). 9B stage 1 (dense, DP 8, 4 ranks per instance): g + (2g − l_k − l_k')/8, +19%.

Not affected: PP=1 (the 0.8B gradstat, norm validation and codec runs and traces) and GLOBAL_DP=1.

The xdc-codec hook sits in the same `start_grad_sync`. On 35B it would code twice per step on stage 1: the second
message is the mixed shard, not what a datacenter sends, and the EF residual and state are updated twice.

**Fix:** `patches/megatron-lm/0002-ddp-instances-no-double-grad-sync.patch` (a `grad_reduce_dispatched` flag). Its test,
`tests/test_ddp_instance_grad_sync.py`: job 5593888 verified the fix but failed on the old-code checks; rerun 5594028
(below). Stage-1 numbers from 5591051/52 stay untrusted; a norms rerun with the fix would give them. Scripts:
`scripts/stage1_{rho,load,bystep,jump}.py <gradnorms dir>`.

**Why 5593888 failed on the old code (2026-12-10).** The emulation (clearing `grad_reduce_dispatched`) and the setup
(dense buffer with s forced to 0.25, 2 ranks per instance = the 35B expert layout) were right. The test's formula,
and the analysis above, assume that the two `start_grad_sync` calls run one after the other. a0f793d does not order
them. The second call runs `grad_data *= s` on the compute stream (`param_and_grad_buffer.py` 658–661) before it
switches to `communication_stream`. Nothing makes the compute stream wait for the first call's reduce-scatter and
all-reduce on that stream; `finish_grad_sync` waits only after the second call (813–814). In the test's 5 KB buffer,
NCCL pushes a rank's whole chunk into the peer's FIFO before a late peer arrives (rank 0, which prints, is late). So
the scaling lands mid-collective and some contributions carry s instead of s²: \|got\|/\|correct\| was 0.41–0.44,
where the formula gives about 0.25–0.28.

Old-code result when the two calls are ordered. Notation: n ranks per instance, I instances, N = nI, ḡ the mean of
all N local gradients, S_k the sum of the I local gradients whose intra-instance rank owns the shard:

  shard = s²·[ḡ + (I·ḡ − S_k)/N] = s²·(ḡ + (n − 1)·mean of the partners)/n

Relative to the correct s·ḡ, that is a scale of ×s and a noise variance of ×[1 + (n − 1)(n + 1)²]/n³ (i.i.d. noise per
rank). Both orderings give it: the extra scaling entirely after the first collectives, or entirely before them.

In training:
- Dense parameters have s = 1, so there is no scaling kernel and nothing to race: the formula is exact.
- Stage-1 experts sit in one bucket of several GB, because bucketing is off on pp_rank > 0
  (`distributed_data_parallel.py` 105). The scaling sweeps it at HBM speed (ms), while the network reads it in about
  10² ms. Only a front region of ≲ 1% per step can mix; the formula holds for the rest.

| stage-1 params | n | s | gradient scale | noise variance |
|---|---|---|---|---|
| 35B routed experts | 2 | 0.25 | ×0.25 | +25% |
| 35B dense | 8 | 1 | ×1 | +11% |
| 9B dense | 4 | 1 | ×1 | +19% |

The 35B numbers are unchanged, so the ρ / aa/gg match above still holds. The 21× vs 13–16× norm drop stays open; a ≲ 1%
race region cannot explain it.

The rerun (5594028, ALL PASSED) checks the formula on the old code in three cases: s = 1 as it runs; s = 0.25
with a synchronize between the calls; s = 0.25 with the communication stream held by a sleep. It holds in all
three: shard rel err ≤ 4.3e-8, own norms ≤ 1.1e-7, \|got\|/\|correct\| 0.248–0.254. The unordered s = 0.25 case
is only reported: 0.43–0.57, changing from step to step, as a race would.

Commands (login node, python3 = 3.6 with numpy):

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS; D=analysis/2026-12-09-moe-pingpong-noise; RR=/capstor/scratch/cscs/yqin/mbcscs/runs
V=$RR/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gnorms-gdp2-max1020-gnorms-val
python3 $D/scripts/noise_scale.py validate $V/logs/gradnorms $V/logs/gradstat                    # VALID, 2 s
for s in 1000 1500; do R=$RR/train-q35a3b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max$((s+12))-gnorms-from$s
  python3 $D/scripts/noise_scale.py norms $R/logs/gradnorms --gbs 512 --experts $D/data/35b_norms/experts_from$s.csv > $D/data/35b_norms/kinds_from$s.md
  python3 $D/scripts/noise_35b.py $R/logs/gradnorms --gbs 512 --label from$s --out-dir $D/data/35b_norms > $D/data/35b_norms/summary_from$s.md; done
python3 $D/scripts/predict_batch.py $D/data/35b_norms/experts_from{1000,1500}.csv > $D/data/35b_norms/predict_batch.md
```

## Run: 35B-A3B at 8× batch (GBS 4096), steps 1,501–1,600 (submitted 2026-12-10 01:34)

Test of the GBS-4096 forecast (`data/35b_norms/predict_batch.md`): continue 5577149 from its step-1,500
checkpoint (read-only) with 8× the batch and nothing else changed. If H1 holds for the routed experts the expert
front should reach ~5% (pooled forecast: top four bins ≈ .97 .97 .95 .90) or at least rank 1 (per-matrix forecast:
≈ .90 .82 .77 .72); dense front 25–50%. H1 is wrong for experts if the expert uphill stays at the GBS-512 values
≈ .80 .64 .59 .55.

| | 5577149 (GBS 512, reference) | this run |
|---|---|---|
| batch | 512 (ramp schedule, first stage) | constant 4,096 (`GBS_RAMP=none`); 256 microbatches per rank instead of 32 (MBS 1, DP 16; same layout TP 1, PP 2, EP 4, 2 instances, 8 nodes) |
| LR schedule (Bridge counts it in samples) | warmup 100 × 2,560, decay 95,368 × 2,560 = 244,142,080 samples, cosine 3e-4 → 3e-5 | decay 59,605 × 4,096 = 244,142,080 (budget argument 59605 + MAX_STEPS sets `lr_decay_iters`), warmup 62 × 4,096 = 253,952 (256,000 is not a multiple of 4,096; ≤ 1e-10 on the LR after the warmup) |
| LR per step (formula; logged values to be checked) | 2.99997e-4 at 1,501, 2.99996e-4 at 1,600 | 2.99997e-4 at 1,501, 2.99994e-4 at 1,550, 2.99990e-4 at 1,600: constant 3e-4 to 2e-5 relative |
| monitor | `adapt:0:1`, K = 24 | `adapt:0:1`, **K = 12** (step0 1,500) |
| data | consumed 768,000 at 1,500 | from sample 768,000 on; index for 1,600 × 4,096 = 6.55 M samples (the tightest shard holds 6.78 M: still one epoch) |
| evaluation / checkpoint | none / 1,500 | none / 1,600, or at the exit timer (save ≈ 35 s) |

**K = 12.** The adapter holds 0.47–0.61 GB per GPU at K = 24 (5577149, `[spectral-adapt] … holds`), so ~0.94–1.22 GB at
K = 12. Lowest free HBM in 5577149 (steps 1,001–1,500, from the netlog step records): 2.20 GB (step 1,006, stage-1
node), so ~1.6 GB should remain; from the lead's 1.21 GB (5567432, step 63) it would be ~0.6 GB. K = 8 would leave
≤ 1.0 GB and was not taken. Unknown at GBS 4096: TE CUDA graphs are captured per microbatch with PP > 1 (Megatron's
`TECudaGraphHelper` uses `get_num_microbatches()`), so step 4 of the process captures 8× more graphs (10.9 s at 32
microbatches in 5577149) with input/output buffer reuse; the smoke runs through that step.

**Smoke 5592267** (debug, 8 × 0:30, 4.0 node-h worst case): the production's exact arguments (train_iters 1,600, so it also
builds and caches the production's data index) plus `checkpoint.save=null train.exit_interval=1505
train.exit_duration_in_mins=21` (stops after step 1,505, or earlier if steps are slow, always with exit 0 so the
dependency fires). Estimate ~24–26 min: 14.3 min to the end of the first step in 5591052, + ~1.7 min for 8× microbatches,
~2 min per step, + ~1.5 min for the graph capture at step 1,504. **Check**: "successfully loaded checkpoint … at iteration
1500", global batch size 4096, LR ≈ 2.99997e-4 at 1,501, lm loss ≈ 1.99, `muon_spectral … every 12` and holds ≈ 1.0–1.2 GB,
free HBM (`gpu_hbm_min_free` in `<run>/netlogs/job_5592267/steps/*.jsonl`) after step 1,504 ≥ ~1 GB, step time.
**If free HBM < ~1 GB or an out-of-memory error**: cancel 5592270 and resubmit with `MUON_ADAPT_EVERY=24` (same command).

**Production 5592270** (normal, 8 × 3:15 = 26.0 node-h worst case, afterok:5592267, requeue off, MAX_RESUBMITS 0): step time
estimate 101–117 s (8 × 14.4 s at most; the pipeline bubble falls from 1/32 to 1/256 and the optimizer step is paid once per
step) plus ~1 s for the monitor; 100 steps ≈ 2.8–3.25 h + ~16 min start. `train.exit_duration_in_mins=185` stops it in time
with a checkpoint: all 100 steps at ≤ ~100 s per step, ≥ ~87 at 117 s (≥ 72 = 3 cycles of K = 24 = 6 of K = 12 needed).
**Total worst case 30.0 node-h** (smoke 4.0 + production 26.0); expected ~28.

Command (production; the smoke differs as above, `PARTITION=debug WALLTIME=00:30:00 SAVE_INTERVAL=0
EXP_SUFFIX=ppmon-gbs4096-smoke`, no dependency):

```
SBATCH_NO_REQUEUE=1 DEPENDENCY=afterok:5592267 SRC_SNAPSHOT=src-72800ad22c8b OPTIMIZER=muon-zero1 GLOBAL_DP=2 \
  MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=12 MUON_ADAPT_STEP0=1500 GBS_RAMP=none GBS=4096 WARMUP=62 MAX_STEPS=1600 \
  SAVE_INTERVAL=100 EVAL_INTERVAL=2000 FINAL_EVAL=0 WALLTIME=03:15:00 PARTITION=normal MAX_RESUBMITS=0 \
  EXP_SUFFIX=ppmon-gbs4096-from1500 EXTRA="dist.distributed_timeout_minutes=90 checkpoint.load=<5577149 run dir>/checkpoints \
  checkpoint.exit_on_missing_checkpoint=true train.exit_duration_in_mins=185" ./launch.sh train 8 59605
```

`SUBMIT=0` checks: `bash -n` ok; W&B key count 0 in both scripts and in Slurm's copies (`scontrol write batch_script`,
identical to the checked scripts); job body identical to 5577149's (same snapshot); TRAIN_ARGS differ from 5577149's
only in the batch schedule (removed), `train.global_batch_size` 2560 → 4096, `lr_decay_iters` 95368 → 59605,
`lr_warmup_iters` 100 → 62, `train_iters` 1600, `muon_spectral_every` 24 → 12, `muon_spectral_step0` 1500, save
interval 100, exit timer 185, run paths, load dir. Slurm: Requeue=0 for both, Dependency=afterok:5592267 set by
launch.sh's `DEPENDENCY` (no scontrol needed).

**Smoke result and resubmission (2026-12-10 05:58).** Smoke 5592267 passed functionally: it loaded checkpoint 1,500, GBS
4096, LR 2.99997e-4, loss 2.02–2.03, 96–126 s per step, and the monitor at K = 12 holds ~0.95–1.12 GB per GPU. But after the
step-1,504 CUDA-graph capture NVML showed only **0.01–0.22 GB free** on nid006550/51/58/59 (3–3.8 GB on the other nodes).
So 5592270 (K = 12) was cancelled before it started. It was resubmitted as **5593867** with `MUON_ADAPT_EVERY=24`, which
frees ~0.5 GB per GPU (holds 0.47–0.61 GB in 5577149), with no dependency. Everything else is the same command: walltime
3:15, exit timer 185, train_iters 1,600, MAX_RESUBMITS 0, Requeue=0 (verified with scontrol).
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` was already set by the job body (`train/job_body.sh` 67) in all these runs,
so nothing changed there. `SUBMIT=0` diff against 5592270's script: only `muon_spectral_every` 12 → 24 and the names/paths
(`ev12` → `ev24`). W&B key count 0 in the script and in Slurm's copy. Run `…-ev24-gdp2-max1600-ppmon-gbs4096-from1500`.
**Windows for the front must be multiples of 24.** At K = 24, 100 steps give 4 monitor cycles (≥ ~87 steps → 3).

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35a3b-gbs4096-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-gbs4096-from1500`
(production 5593867; the cancelled K = 12 run would have been `…-ev12-…-from1500`;
smoke `…-ev12-…-max1600-ppmon-gbs4096-smoke`); monitor log `<run>/logs/spectral_adapt/`; job logs
`logs/mbcscs-<run name>-<job id>.log`. Windows for the front must be multiples of 24 (5593867).

**Resubmitted with the grad-sync fix, plus a GBS-512 control (2026-12-10 09:30).** 5593867 still used the old code, which
carries the Megatron double grad-sync on stage 1 (WORKLOG §20). It was cancelled at 09:16 while still pending (0 node-h). New
code snapshot `src-85ec336c93ab` = `src-72800ad22c8b` + base patch `patches/megatron-lm/0002-ddp-instances-no-double-grad-sync.patch`
and nothing else (`diff -r`: only that file; the old muon-spectral patch stays). Megatron snapshot `_p-1640504d936d`: its
sources differ from `_p-2213b1e4c837` only in `param_and_grad_buffer.py`, by exactly 0002's lines.

- **Control 5594474** (8 × 1:00 normal, 8.0 node-h worst case, est. start 13:16): GBS 512 on the original schedule, i.e. 5577149's
  command with the new snapshot. It loads 5577149's checkpoint 1,500 and runs steps 1,501–1,600 with monitor `adapt:0:1`,
  K = 24, no eval, and saves at 1,600. Run `train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-constlr-fix-from1500`.
  Against 5577149's 1,001–1,500 it isolates the fix's own effect on the front: the fix removes ~25% extra noise variance from
  the stage-1 experts. It is also the smoke for the 8× run.
- **8× batch 5594476** (8 × 3:15, 26.0 node-h worst case, `afterok:5594474`): 5593867's command with the new snapshot. The
  token diff against 5593867's script shows only the snapshot, the names and the timestamp. Run
  `train-q35a3b-gbs4096-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-gbs4096-fix-from1500`. With the
  dependency it can start no earlier than ~40 min after the control starts.

Compare the 8× front with the control (same code), not with 5577149 (old code, with the bug).

**Shared-expert label: not added.** The adapter groups its log by (rows, cols, part), so the shared expert (same shape as a
routed expert) stays pooled into "MoE expert fc1/fc2 (+ shared)". Labelling it needs a flag from the parameter names
(`_muon_config_to_kwargs` sees the model chunks) in the muon-spectral patch, a fresh code snapshot (the working tree's
muon-spectral patch has diverged from `src-72800ad22c8b` by ~670 lines, `bl`, never run on 35B with the monitor), a unit
test job and changes to the front tools: more than a small change within the node-hour cap. The shared expert is one of
257 same-shape matrices per layer and kind (256 routed experts, 64 per expert-parallel rank), so it moves the pooled
expert uphill by ≲ 1/65 on any rank.

### Results (2026-12-10, analysis on the login node, no job)

Jobs: 8× **5594476** COMPLETED, steps 1,501–1,600 (2:57:40, 23.7 node-h); control **5594474** COMPLETED, but its exit
timer (45 min) stopped it at step 1,555 (0:50:10, 6.7 node-h). In both runs the first scored step after the resume is
1,502 (1,501's line has `dirs_after` = 0). Windows of 24 line steps from 1,502: 1,502–1,525, 1,526–1,549, 1,550–1,573,
1,574–1,597. The control has two complete windows; its 1,550–1,555 part covers 6/24 of the parts and is left out.
Bug era: 5577149's logs, same windows from 1,002. Experts = shape groups 1024×2048 + 2048×512 (routed + the shared
expert); dense = every other group. Stages by rank file: ranks 0–15 = stage 0 (layers 0–20), 16–31 = stage 1 (layers
21–39 + MTP).
Scripts: `pingpong_front.py` (outputs `data/35b_gbs4096/35b-gbs{4096,512}-fix/`), new `scripts/front_8x.py`
(dense/expert/stage split → `data/35b_gbs4096/front_split.{csv,txt}`) and `scripts/settle_loss_8x.py` (moving
windows, loss → `data/35b_gbs4096/settle_loss.txt`).

**Front: uphill share of the top four bins (rank 1, to 1%, 1–2%, 2–5%), hop front (uphill ≥ 0.9), rank-1 after/before**

| run (GBS) | window | whole | dense | front | experts | front | a/b r1 experts / dense |
|---|---|---|---|---|---|---|---|
| 8× 5594476 (4096) | 1502–1525 | .88 .70 .62 .56 | .98 .98 .98 .97 | 25% | .88 .69 .61 .55 | none | −0.77 / −0.95 |
| | 1526–1549 | .94 .82 .75 .69 | .98 .99 .99 .99 | 50% | .94 .82 .75 .68 | 0.1% | −0.81 / −0.95 |
| | 1550–1573 | .95 .84 .79 .73 | .97 .99 .99 .99 | 50% | .95 .84 .78 .72 | 0.1% | −0.79 / −0.93 |
| | 1574–1597 | .95 .85 .80 .74 | .97 .99 .99 .99 | 50% | .95 .85 .80 .74 | 0.1% | −0.81 / −0.94 |
| control 5594474 (512, fix) | 1502–1525 | .76 .59 .56 .54 | .96 .95 .91 .85 | 2% | .76 .58 .55 .54 | none | −0.28 / −0.76 |
| | 1526–1549 | .77 .60 .57 .55 | .95 .96 .92 .87 | 2% | .76 .60 .57 .55 | none | −0.27 / −0.78 |
| bug era 5577149 (512) | 1453–1476 | .75 .59 .56 .54 | .94 .94 .90 .83 | 1% | .75 .59 .56 .54 | none | −0.27 / −0.75 |
| | 1477–1500 | .74 .59 .56 .54 | .97 .95 .90 .83 | 1% | .74 .59 .56 .54 | none | −0.28 / −0.72 |

The dense bins of the 8× run further down: 5–10% .99, 10–25% .98, 25–50% .93, 50–100% .78 (1,574–1,597).
The control's dense bins: .77 .67 .59 .53.

**By pipeline stage** (top four bins; a/b = rank-1 after/before; the control and bug-era cells give their two windows):

| | 8× 1574–1597 | control 1502–1549 (fix) | bug era 1453–1500 |
|---|---|---|---|
| stage-0 experts | .93 .85 .81 .77, a/b −0.79 | .76/.75 .61 .58 .56/.55, −0.23/−0.22 | .74 .60 .56/.57 .54, −0.21/−0.21 |
| stage-1 experts | .97 .85 .78 .70, a/b −0.83 | .75/.77 .56/.59 .53/.56 .51/.54, −0.32/−0.33 | .76/.74 .57 .55 .53, −0.45/−0.50 |
| stage-0 dense | .95 .98 .98 .98, front 50% | .96/.93 .93/.95 .91/.93 .85/.89, 2% | .91/.95 .92/.93 .91 .85, 2% |
| stage-1 dense | 1.00 1.00 1.00 1.00, front 50% | .97 .97 .92/.91 .85, 2% | .98/.99 .96 .89/.88 .81/.80, 1% |

**Which forecast held** (the forecast covers the stage-0 experts, layers ≤ 20; settled values 1,550–1,597:
.93 .85 .81 .77, hop front rank 1):
- The **pooled-noise forecast failed**. It predicted a front at 2–5% with top four ≈ .97 .97 .95 .90. Bins 2–4 came out
  .10–.13 lower, and the front reached rank 1 only.
- The **matrix-by-matrix forecast held** (rank 1 only, ≈ .90 .82 .77 .72 in the from-1,000 table); the measured values are
  .03–.05 higher. The from-1,500 table (.87 .76 .72 .67, front none) is .06–.10 too low.
- **Falsifier not triggered**: the stage-0 experts sit +.17–.24 above the control (.76 .61 .58 .55).
- **Dense forecast held at its upper end**: the front is 25% in the first window and 50% from the second (control: 2%).
- **H1** (the front recedes because of gradient noise) **holds for the routed experts and the dense matrices**. For the
  experts, the size of the move follows the per-matrix noise scale (B_simple spreads 20–40× with load), not the pooled one.

**How the front responds.** Rank 1 jumps within the first window (.76 → .88). The top four bins of the stage-0 experts
settle by the window centred at ~1,549–1,561, about 50–60 steps after the switch. The stage-1 experts' 2–5% bin settles
by ~1,573 (~70 steps). The deep expert bins still rise at 1,597 (stage 0, 10–25%: .55 → .60 → .63 → .65). The dense
front settles within ~30 steps. That is comparable to the toy's ~80 steps, or faster.

Transient in the first window: the deep bins' uphill falls below 0.5 (stage-1 experts 10–25% .33, whole 50–100% .44),
so the deep directions descend consistently right after the batch jump. Whole-model front<0 drops to 50% in that window,
then returns to 100%.

**Fix effect** (control against bug era, both GBS 512):
- **Stage-1 experts: uphill Δ ≈ 0 ± 0.02 in every top bin.** The stage-0 experts, which the bug did not touch, moved by
  +0.01, the same amount.
- **Expected effect, scaled from the 8× response:** 8× = 3 doublings moved stage-0 rank 1 by +.18, ≈ .06 per doubling.
  −25% noise variance = 1.25× effective batch = 0.32 doublings → ≈ +.02, which is the window-to-window scatter. So the
  fix's effect on the uphill shares is ≤ 0.02 and cannot be resolved.
- **Dense:** stage 1 moved +.03–.05 in bins 1–2% and 2–5%, but stage 0 moved +.01–.04 too, so the net change is ≲ .02.
- **The one clear signature: stage-1 experts' rank-1 after/before, −0.45…−0.50 (bug) → −0.32/−0.33 (fix).** Stage 0
  stays at −0.21…−0.23. This is **not explained** by the +25% noise variance: more noise makes |after/before| smaller
  (8× −0.8 vs control −0.27), but the noisier bug era shows the larger value. Open. Candidates are the unordered scaling
  race of the old code (WORKLOG §20) or the shape of the bug's gradient (half global mean, half one partner's local
  gradient).

**Loss** (`settle_loss.txt`). Per step the runs are not comparable (8× the tokens).
- **Equal tokens, ≤ 56 GBS-512 steps** (the control's length): same within ±0.01 (5-step means: 8× 2.019 / 2.016 against
  control 2.017 / 2.025 at k = 5 / 6 8×-steps).
- **Linear rates, per 100 steps:**

  | run | steps | rate | per GBS-512-step tokens |
  |---|---|---:|---:|
  | GBS 512 (5577149) | 1,001–1,500 | −0.0263 ± 0.0008 | −0.0263 |
  | GBS 512 (5577149) | 1,251–1,500 | −0.0237 ± 0.0021 | −0.0237 |
  | 8× | 1,501–1,550 | −0.204 | −0.0255 |
  | 8× | 1,551–1,600 | −0.094 | −0.0117 |

  The first half's per-token parity includes the one-time drop of the constant-LR noise excess.
- **Sustained:** per token the 8× run is about 0.45–0.5× as efficient; per step it is 3.6–3.9× faster.
- **Critical batch.** With S ∝ 1 + B_crit/B, a speed-up of 3.55–3.95 gives B_crit ≈ 2,350–2,900 sequences. That is
  close to the norm runs' pooled stage-0 expert B_simple of 1,995 (2,594 with ×1.3 growth), so GBS 4096 is above the
  critical batch.
- **At step 1,600:** the 8× run is at 1.886 (10-step mean). GBS 512 at equal tokens (800 steps) would be ~1.81–1.83 on a
  linear extrapolation, which is optimistic because the rate slows. LR 3e-4 was not re-tuned for the larger batch.

## 0.8B long horizon: does the GBS-512 front recede as B_noise grows? (2026-12-10, login node, no job)

Run 5592285 continued 5566130 from its step-1,000 checkpoint with the original schedule (constant LR 3.0e-4, GBS 512,
monitor `adapt:0:1`, K = 1). It stopped at step 1,566 on its exit timer (COMPLETED 2:44:13, 5.47 node-h, checkpoints
1,500 and 1,566; 15.3 s per step against ~8.7 in 5566130, iopsstor stalls). Its losses equal 5553596's (gradstat run,
the same schedule) to ≤ 1e-3 at steps 1,100–1,560 (2.3626 / 2.3626 at 1,100, 2.2669 / 2.2660 at 1,560), so 5553596's
B_simple applies. The adapter state restarts at 1,001 (line 1,001 has no `after`), and the first block, 1,001–1,100,
reproduces 901–1,000 in every bin to ±0.01. Outputs in `data/0.8b-long/`: `c1000/front_*` (pingpong_front.py, 20-step
windows 1,001–1,560), `joined/front_windows.csv` (5566130's `data/gbs512` + `c1000`), `front_dial_blocks.csv` and
`front_dial_joined.md` (front_dial.py, 100-step blocks 1–1,600, every kind), `front_long.md` (`scripts/front_long.py`),
`noise_blocks_1-2000.{csv,md}` (noise_blocks.py on 5553596). The last block holds 3 windows (1,501–1,560).

**Front per 100-step block, all matrices** (deepest / shallowest front_hop of the windows; uphill share per bin):

| block | front | rank 1 | to 1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
|---|---|---|---|---|---|---|---|---|---|
| 101–200 | 10% / 2% | 0.94 | 0.94 | 0.93 | 0.92 | 0.87 | 0.73 | 0.53 | 0.37 |
| 201–300 | 25% / 10% | 0.99 | 0.99 | 0.98 | 0.96 | 0.94 | 0.90 | 0.80 | 0.64 |
| 301–400 | 50% / 25% | 0.99 | 1.00 | 1.00 | 0.99 | 0.98 | 0.95 | 0.89 | 0.76 |
| 401–500 | 50% / 50% | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.94 | 0.83 |
| 501–600 | 50% / 50% | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 | 0.83 |
| 601–700 | 50% / 50% | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.94 | 0.81 |
| 701–800 | 50% / 50% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 0.92 | 0.79 |
| 801–900 | 50% / 50% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.92 | 0.78 |
| 901–1000 | 50% / 50% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.91 | 0.77 |
| 1001–1100 | 50% / 50% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.91 | 0.77 |
| 1101–1200 | 50% / 25% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.90 | 0.76 |
| 1201–1300 | 50% / 25% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 | 0.89 | 0.76 |
| 1301–1400 | 50% / 25% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 | 0.89 | 0.76 |
| 1401–1500 | 25% / 25% | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.96 | 0.88 | 0.75 |
| 1501–1560 | 25% / 25% | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.96 | 0.88 | 0.75 |

Windows at 50%: 5 of 5 per block up to 1,001–1,100, then 2 / 1 / 1 of 5, then 0 of 5 and 0 of 3.

**Per kind** (front deepest / shallowest · uphill of the 10–25% | 25–50% | 50–100% bins; rank 1 is ≥ 0.99 in every kind
from 701 on):

| block | GDN in_proj | GDN out + attn proj | MLP fc1 | MLP fc2 | attn K | attn Q | attn V | attn gate |
|---|---|---|---|---|---|---|---|---|
| 501–600 | 50/50 · .99 .98 .84 | 50/50 · .98 .91 .75 | 100/100 · 1.0 1.0 .98 | 50/50 · 1.0 .98 .88 | 50/50 · 1.0 .98 .88 | 25/10 · .91 .77 .59 | 50/25 · .98 .91 .70 | 25/25 · .99 .88 .64 |
| 901–1000 | 50/50 · .97 .92 .75 | 25/25 · .95 .85 .69 | 100/100 · 1.0 1.0 .95 | 50/50 · .99 .95 .80 | 50/50 · .98 .93 .79 | 10/10 · .85 .71 .58 | 25/25 · .98 .89 .69 | 25/25 · .95 .82 .63 |
| 1001–1100 | 50/50 · .97 .91 .75 | 25/25 · .95 .85 .68 | 100/100 · 1.0 1.0 .95 | 50/50 · .99 .94 .79 | 50/50 · .98 .93 .79 | 10/10 · .85 .71 .58 | 25/25 · .98 .89 .70 | 25/25 · .95 .82 .64 |
| 1101–1200 | 50/50 · .97 .91 .74 | 25/25 · .95 .84 .68 | 100/100 · 1.0 1.0 .94 | 50/50 · .99 .93 .78 | 50/50 · .98 .92 .78 | 10/10 · .84 .71 .58 | 25/25 · .98 .88 .69 | 25/25 · .94 .81 .63 |
| 1201–1300 | 50/25 · .97 .90 .73 | 25/25 · .94 .84 .67 | 100/100 · 1.0 1.0 .94 | 50/50 · .99 .93 .77 | 50/25 · .97 .91 .76 | 10/10 · .83 .70 .58 | 25/25 · .98 .88 .69 | 25/25 · .94 .80 .63 |
| 1301–1400 | 50/25 · .97 .90 .74 | 25/25 · .94 .83 .67 | 100/100 · 1.0 .99 .94 | 50/50 · .99 .92 .77 | 50/25 · .97 .91 .77 | 10/10 · .84 .71 .59 | 25/25 · .97 .88 .69 | 25/25 · .93 .80 .63 |
| 1401–1500 | 25/25 · .96 .89 .72 | 25/25 · .93 .82 .67 | 100/100 · 1.0 .99 .93 | 50/50 · .98 .91 .76 | 25/25 · .96 .89 .75 | 10/10 · .83 .70 .58 | 25/25 · .97 .87 .69 | 25/25 · .92 .79 .63 |
| 1501–1560 | 50/25 · .96 .89 .72 | 25/25 · .93 .82 .67 | 100/100 · 1.0 .99 .93 | 50/25 · .98 .91 .76 | 50/25 · .96 .89 .75 | 10/10 · .83 .70 .58 | 25/25 · .97 .86 .68 | 25/25 · .92 .79 .63 |

Earlier steps of a kind's step to the next bin: GDN out + attn proj 50% → 25% at 601–700, attn Q 25% → 10% at
701–800, attn V 50% → 25% at 901–1,000 (all blocks in `front_long.md`). attn Q's 5–10% bin, the edge of its 10%
front, is at 0.94 → 0.92 (901–1,000 → 1,501–1,560).

**B_simple / GBS at GBS 512, 5553596, steps 1–2,000** (ratio of sums per kind and block; `noise_blocks_1-2000.md` has
B_simple in sequences and the noise share):

| block | all | attention | attn qkv | attn proj | GDN | GDN in_proj | GDN out_proj | MLP | MLP fc1 | MLP fc2 |
|---|---|---|---|---|---|---|---|---|---|---|
| 101–200 | 0.043 | 0.009 | 0.012 | 0.009 | 0.142 | 0.054 | 0.175 | 0.034 | 0.046 | 0.034 |
| 301–400 | 0.050 | 0.015 | 0.014 | 0.017 | 0.107 | 0.094 | 0.115 | 0.055 | 0.078 | 0.048 |
| 501–600 | 0.070 | 0.027 | 0.026 | 0.030 | 0.097 | 0.096 | 0.098 | 0.105 | 0.159 | 0.076 |
| 701–800 | 0.103 | 0.042 | 0.040 | 0.050 | 0.115 | 0.097 | 0.146 | 0.198 | 0.273 | 0.140 |
| 901–1000 | 0.129 | 0.050 | 0.046 | 0.064 | 0.156 | 0.136 | 0.190 | 0.260 | 0.324 | 0.192 |
| 1001–1100 | 0.134 | 0.052 | 0.048 | 0.068 | 0.163 | 0.142 | 0.198 | 0.273 | 0.333 | 0.202 |
| 1101–1200 | 0.134 | 0.053 | 0.049 | 0.070 | 0.159 | 0.138 | 0.203 | 0.279 | 0.335 | 0.209 |
| 1201–1300 | 0.142 | 0.059 | 0.054 | 0.075 | 0.165 | 0.144 | 0.213 | 0.289 | 0.339 | 0.220 |
| 1301–1400 | 0.138 | 0.058 | 0.053 | 0.076 | 0.153 | 0.138 | 0.193 | 0.290 | 0.337 | 0.221 |
| 1401–1500 | 0.138 | 0.060 | 0.055 | 0.077 | 0.151 | 0.142 | 0.178 | 0.281 | 0.322 | 0.216 |
| 1501–1600 | 0.138 | 0.061 | 0.057 | 0.078 | 0.141 | 0.132 | 0.168 | 0.290 | 0.329 | 0.224 |
| 1601–1700 | 0.136 | 0.062 | 0.058 | 0.078 | 0.143 | 0.135 | 0.167 | 0.273 | 0.311 | 0.209 |
| 1701–1800 | 0.136 | 0.062 | 0.058 | 0.078 | 0.141 | 0.135 | 0.158 | 0.274 | 0.311 | 0.207 |
| 1801–1900 | 0.139 | 0.065 | 0.061 | 0.081 | 0.137 | 0.132 | 0.153 | 0.278 | 0.313 | 0.211 |
| 1901–2000 | 0.135 | 0.066 | 0.063 | 0.079 | 0.128 | 0.123 | 0.144 | 0.263 | 0.299 | 0.195 |

(All blocks of 1–2,000 in the csv; 901–1,000 equals the batch-dial table's 0.13.) **B_simple/B stops growing at
~900**: all matrices 0.129 → 0.134–0.142 → 0.135 from 901 to 2,000 while the loss falls 2.43 → 2.19 (5553596 at 2,000).
1,001–1,100 → 1,501–1,600 per kind: attention × 1.17 (to 0.066 at 2,000), MLP × 1.06 (fc2 × 1.11, fc1 × 0.99),
GDN × 0.87 (in_proj × 0.93). The brief's premise (B_noise rising as the loss falls, 0.04 → 0.13 over 150–950) holds
only up to ~900.

**Signal and noise in the edge bin** (25–50%, all matrices). A is the mean after per direction, unbiased by the next
step's noise. m = Φ⁻¹(uphill) is the edge bin's |A| / std of after for a common Gaussian, so ρ ≈ 2m. m_pred
= m(501–600) · √(B/B(501–600) / B/B), the toy's B_noise/B ∝ 1/ρ²:

| block | uphill | A | m | std ≈ \|A\| / m | B_simple/B | m_pred |
|---|---|---|---|---|---|---|
| 501–600 | 0.946 | −5.15e−4 | 1.61 | 3.2e−4 | 0.070 | 1.61 |
| 701–800 | 0.923 | −2.68e−4 | 1.43 | 1.9e−4 | 0.103 | 1.33 |
| 901–1000 | 0.907 | −1.96e−4 | 1.32 | 1.5e−4 | 0.129 | 1.19 |
| 1001–1100 | 0.906 | −1.79e−4 | 1.31 | 1.4e−4 | 0.134 | 1.16 |
| 1201–1300 | 0.893 | −1.47e−4 | 1.24 | 1.2e−4 | 0.142 | 1.13 |
| 1501–1560 | 0.883 | −1.24e−4 | 1.19 | 1.0e−4 | 0.138 | 1.15 |

Both the signal and the noise along the edge directions shrink at constant LR, the signal faster. The 10–25% bin
does the same: A goes −4.78e−4 → −3.24e−4 (× 0.68) over 1,001–1,560.

Edge-bin uphill against B_simple/B per kind (25–50% bin / B_simple/B of the kind):

| block | GDN in_proj (gdn in_proj) | attn K (attn qkv) |
|---|---|---|
| 401–500 | 0.990 / 0.095 | 0.974 / 0.019 |
| 501–600 | 0.975 / 0.096 | 0.980 / 0.026 |
| 601–700 | 0.957 / 0.105 | 0.969 / 0.034 |
| 701–800 | 0.939 / 0.097 | 0.953 / 0.040 |
| 901–1000 | 0.916 / 0.136 | 0.929 / 0.046 |
| 1201–1300 | 0.898 / 0.144 | 0.907 / 0.054 |
| 1501–1560 | 0.891 / 0.132 | 0.892 / 0.057 |

**Verdict.**
- **The front recedes, by one bin and slowly.**
  - All matrices go from 50% to 25%: windows at 50% are 5/5 per block up to 1,100, then 2, 1, 1, 0 of 5, then 0 of 3.
  - GDN in_proj and attn K do the same from ~1,200, and MLP fc2 in the last block. MLP fc1 holds 100%, and the top
    five bins stay ≥ 0.96.
  - It is not a jump: the edge bin (25–50%) erodes from 0.946 at 501–600 to 0.883 at 1,501–1,560 and crosses 0.9
    at ~1,100–1,400.
- **The erosion does not follow whole-matrix B_simple/B in time.**
  - The edge bin falls −0.0096 per 100 steps over 501–1,000, while B_simple/B rises × 1.9. Over 1,001–1,560, with
    B_simple/B flat (× 1.03), it falls −0.0046 per 100 steps.
  - So the rate halves when the noise stops growing, but it does not stop.
  - GDN in_proj lost 0.975 → 0.939 over 501–800 at flat B_simple/B (0.096 → 0.097), and kept eroding over
    1,001–1,560 while its B_simple/B went × 0.93.
  - Cumulatively from 501–600 the edge bin's m moved about as the toy's ρ ∝ (B_noise/B)^−½ predicts (1.61 → 1.19
    against m_pred 1.15). That match depends on the reference block: from 401–500 the prediction is 0.98. Along the
    way m lags and then keeps falling where the prediction is flat.
- **Against the batch dial and the toy.**
  - As a static map it fits: 25% at 0.138 lies between 50% at ≤ 0.13 and 5–10% at 0.44–0.55. A × 2 rise from
    501–600 to 1,401–1,560 moved the front one bin, the toy's p = 1 rate in its gradual part.
  - The timing does not fit. The toy at fixed σ and a fixed landscape drifts ≤ 0.022 per bin over 800 steps. Here
    the drift is 0.023 over 560 steps at flat B_simple/B, as large as the toy's σ² × 2.2 run (2–5% bin 0.91 → 0.87
    over 800 steps).
  - What falls is ρ along the lower bins (m 1.31 → 1.19 over 1,001–1,560, as from a ~1.2× rise of σ² there). The
    curvature along those directions shrinks faster than their noise, and the whole-matrix proxy does not see it,
    because |g|² is dominated by the top bins.
  - So ρ stays the variable (THEORY d: "only ρ matters"). But B_simple/B is not a sufficient proxy for it at the
    front's lower edge: a slow, decelerating, noise-independent drift adds to it.
  - This is THEORY's falsifier ("a recession at constant B_simple/B") in a weak form only: one bin, at a front that
    sits at the threshold.
- **The brief's premise holds only to ~900.** At 0.8B, B_noise does not keep growing as the loss falls: B_simple/B is
  0.134–0.142 over 1,001–2,000 while the loss falls 2.38 → 2.19. A fixed-batch test of "rising noise makes the dense
  front recede" is therefore not available at 0.8B beyond step ~900.
- **For 35B.**
  - The 0.8B drift at flat noise is about one bin per ~1,000 steps, too slow for the 35B dense 10% → 1% by 1,500.
  - That recession came with B_simple/B rising 0.21 → 0.31 (THEORY d) and remains consistent with H1.
  - The routed experts' collapse sits at B_simple/B 2.6–3.9, the GBS-16 regime.

**Continuation 1,566 → 2,000: not needed for the main conclusion, useful only to split the residual erosion.**
- Already decided by the data on disk:
  - B_simple/B for 1,566–2,000 is measured on the same trajectory (5553596, losses equal to ≤ 1e−3): flat at
    0.135–0.139, and still falling for GDN (in_proj 0.132 → 0.123, out_proj 0.168 → 0.144). So no growing-noise test
    is left to run at GBS 512.
  - The front recedes anyway, slowly, and GDN in_proj also eroded at flat noise in 501–800.
- Open question: is the late erosion a lagged response to the noise rise of 400–900 (H1 with a lag), or a
  noise-independent drift? The continuation can tell these apart in the 1,901–2,000 block. The linear fits over
  1,001–1,560 have residuals ≤ 0.0045 per block.
  - **GDN in_proj edge bin** (its B_simple/B falls × 0.93):
    - ≥ 0.89 (holds or recovers): H1;
    - ≤ 0.875 (the linear drift gives 0.870): noise-independent drift.
  - **All-matrices edge bin:**
    - ≥ 0.875 and flat (m settling at m_pred ≈ 1.15): lag;
    - ≈ 0.863 (linear, −0.0046 per 100 steps): drift.
  - **attn K** (B_simple/B × 1.1): erodes under both readings (H1 ~0.875, linear 0.855), so it is not a
    discriminator.
- The all-matrices front stays at 25% in every case: the extrapolated 10–25% bin is 0.947 and the 50–100% bin 0.726.
- Per kind, two edges may cross by 2,000:
  - attn Q's 5–10% bin (extrapolated 0.907);
  - attn gate's 10–25% bin (0.897).
- Cost: 434 steps at today's 15.3 s per step ≈ 1.85 h, plus 5–26 min of index load, so ~4.0–4.6 node-h on 2 nodes.
  It is 2.3–3 node-h at the unstalled ~8.7 s per step.
- Recommendation: run it at low priority, when iopsstor reads are back to ~1 min, if the lead wants THEORY's
  falsifier settled. It does not bear on the 35B question.
- A batch step from the 1,566 checkpoint (GBS 1,024 or 2,048) would only re-test the static map. With the update and
  the score on the same batch, a larger batch raises uphill through less measurement noise under either reading.

Commands (login node, ~3 min in total):

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS; D=analysis/2026-12-09-moe-pingpong-noise; RR=/capstor/scratch/cscs/yqin/mbcscs/runs
N=train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max2000-ppmon-from1000
python3.11 analysis/2026-12-08-pingpong-scaling/scripts/pingpong_front.py --run c1000:0.8b:$RR/$N/logs/spectral_adapt:1 \
  --joblog c1000:logs/mbcscs-$N-5592285.log --windows $(seq -s, 1010 20 1550) --width 20 --out $D/data/0.8b-long   # 2 s
mkdir -p $D/data/0.8b-long/joined
(cat $D/data/gbs512/front_windows.csv; tail -n +2 $D/data/0.8b-long/c1000/front_windows.csv) > $D/data/0.8b-long/joined/front_windows.csv
python3.11 $D/scripts/front_dial.py --data $D/data/0.8b-long --labels joined --blocks 1:1600:100 --kinds all-kinds > $D/data/0.8b-long/front_dial_joined.md
python3.11 $D/scripts/front_long.py $D/data/0.8b-long/front_dial_blocks.csv > $D/data/0.8b-long/front_long.md
python3 $D/scripts/noise_blocks.py --run gbs512:512:$RR/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
  --blocks 1:2000:100 --out $D/data/0.8b-long/noise_blocks_1-2000.csv > $D/data/0.8b-long/noise_blocks_1-2000.md   # 3 min
```

## 9B noise scale at the start and end of the front's recession (2026-12-11, done; results below)

**Why.** At constant LR the 9B front recedes from the bottom: 25% in every window to ~560, then 10% to 1,000
(`analysis/2026-12-08-pingpong-scaling/data/9b-1000/tables.md`). Under H1 the front follows B_simple/B, which grows as
the loss falls. 9B's B_simple was never measured. Two short norm-only runs measure it at 500 (front still at 25%) and
at 1,000 (front at 10%).

**Runs** (lead's brief, user-approved, ≤ 4.5 node-h). `GRADSTAT=norms` (patch set `xdc-gradstat`), 9B layout of
5594477 (4 nodes, PP=2, MBS=1, GBS 512, the original schedule: LR ≈ 3e-4 constant, ramp not reached),
`checkpoint.fully_parallel_load=false` (the parallel load OOMed on 9B, WORKLOG §16), monitor off (plain Muon; the
monitor runs had gain 0, so training is unchanged), no save (`checkpoint.save=null`), 20 steps. Current code: fresh
snapshot `src-71c408435ef1` (base patch 0002 = grad-sync fix, so the stage-1 norms are valid; relaxed no-save guard;
exit deadline + USR1), patched tree `mb-c0e164ed2a_mlm-a0f793dfa4_p-55419bcbda63` (muon-zero1 + xdc-gradstat + 0002;
the same tree as the fix's unit test 5593888). No boundary layer. Debug partition: last night's newest log
(5598743) loaded in normal time; 5594477 took 10.6 min from start to the loop (6 min of index loading), then
254 s for the first step and 23.5 s per step. So ~16–23 min per run.
Exit nets: deadline = Slurm end − 3 min, USR1 at end − 120 s. Neither should fire. If one does,
the run exits without saving, and the rows not yet flushed are lost (flush every 10 rows; `sys.exit`
skips `on_train_end`). The 10 rows of 501–510 / 1,001–1,010 stay.

| Job | What | Nodes × WALLTIME | Worst case | Run dir (`/capstor/scratch/cscs/yqin/mbcscs/runs/`) |
|---|---|---|---:|---|
| 5604231 | a) steps 501–520 from 5567307's checkpoint 500 (debug; started 09:26) | 4 × 0:30 | 2.0 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max520-gnorms-from500` |
| 5604242 | b) steps 1,001–1,020 from 5594477's checkpoint 1,000 (debug; afterok:5604231, which doubles as its load / memory test) | 4 × 0:30 | 2.0 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2-max1020-gnorms-from1000` |
| | **Sum** | | **4.0** | |

Requeue=0 and the W&B key count is 0 in both of Slurm's script copies. MAX_RESUBMITS=0. If a fails, b stays
pending (`DependencyNeverSatisfied`): cancel it. Job logs: `logs/mbcscs-<run name>-<job id>.log`. Norms:
`<run dir>/logs/gradnorms/norms_r<rank>_s<first step>.npz`.

Command (b: `MAX_STEPS=1020 EXP_SUFFIX=gnorms-from1000 DEPENDENCY=afterok:5604231`, load
`…-ev4-gdp2-max1000-ppmon-fix-from500/checkpoints`):

```bash
MODEL=9b PP=2 MBS=1 OPTIMIZER=muon-zero1 GLOBAL_DP=2 GRADSTAT=norms MAX_STEPS=520 EVAL_INTERVAL=2000 FINAL_EVAL=0 \
SAVE_INTERVAL=0 WALLTIME=00:30:00 PARTITION=debug MAX_RESUBMITS=0 EXIT_MARGIN_MINS=3 EXIT_SIGNAL_SECS=120 \
SBATCH_NO_REQUEUE=1 EXP_SUFFIX=gnorms-from500 EXTRA="dist.distributed_timeout_minutes=90 train.exit_duration_in_mins=0 \
checkpoint.load=$RR/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon/checkpoints \
checkpoint.exit_on_missing_checkpoint=true checkpoint.fully_parallel_load=false checkpoint.save=null" ./launch.sh train 4 1T
```

`SUBMIT=0` argument diff against 5594477: monitor arguments gone, `ddp.record_pre_inter_instance_sqnorms=true`,
`--gradstat-norms-dir`, train_iters 520 / 1,020, `checkpoint.save=null`, save_interval 0, exit timer 0 (lowered by
the deadline), names, snapshot. Load path and `fully_parallel_load=false` are unchanged.

**Checks for the analysis task.**
- Each log shows "successfully loaded … at iteration 500 / 1000".
- lm loss ≈ 2.59 at 501–520 (5594477: 2.585 mean over 501–520) and ≈ 2.18 at 1,001+ (2.177 at 1,000).
- Last-stage `memory (GB)` at the first steps ≤ 5594477's.
- "xdc_gradstat (norms)" appears, and 16 ranks × 20 rows are written.
- "[resubmit] MAX_RESUBMITS reached", srun exit 0.

**Analysis (later, login node).**
- `noise_scale.py norms <run>/logs/gradnorms --gbs 512` and `noise_35b.py` (dense: no expert kinds).
  Set `--split` to 9B's first stage-1 layer and check it against the gids.
- Output: B_simple and B_simple/B per kind (attention, GDN, MLP fc1/fc2, MTP) and per pipeline stage, at 501–520 and
  1,001–1,020, plus the growth ratio. Also split by step halves, to see how stable the estimate is over 20 steps.
- Compare with 0.8B: B_simple/B ≤ 0.13–0.14 at GBS 512 over 901–1,000 (front still ≥ 50%).
- Read the measured 9B values on the 0.8B batch-dial map (`predict_batch.py`, B_simple/GBS → uphill of the top
  bins; ≤ 0.13 → 1.0, 0.45 → .97 .97 .95 .91).
- Under H1 the recession 25% → 10% needs B_simple/B to rise between 500 and 1,000, to the level where the map
  puts the 10–25% bin below ~0.9. Per kind: fc2 and GDN in_proj recede most (50→10%, 25→10%), attn K least.
  The rise should be largest for them.

### Results (2026-12-11, login node, no job)

**Runs.** 5604231 COMPLETED 09:26–09:48 (1.45 node-h), 5604242 COMPLETED 09:48–10:06 (1.18 node-h); srun exit 0 and
"MAX_RESUBMITS reached" in both, neither exit net fired. Loaded at 500 / 1,000; lm loss 2.631 → 2.566 over 501–520
(mean 2.585, = 5594477's 2.585) and 2.213 → 2.221 over 1,001–1,020 (mean 2.19; 5594477: 2.177 at 1,000). Memory
after the first step is the same in both runs (rank 0: 36.6 GB allocated, rank 8: 45.8 GB).

**Validity.** Both runs: 32 files, 16 ranks × 20 steps, every rank has every step once; for each of the 133 matrices
the shards cover numel in both instances at every step; the reduced |G|² is identical in both instances; no zero
own-norm shard; no step with pooled |g|² ≤ 0. Per-layer B_simple runs smoothly across the stage boundary (layer 15 →
16 at 1,000: fc2 1,349 → 1,573, fc1 535 → 609; at 500: 412 → 428, 314 → 342). The 35B artifact (B halving at the
boundary) does not recur. The norm files hold element-range shard norms, so the fused attn qkv (Q, K, V, gate) can't
be split.

```bash
cd analysis/2026-12-09-moe-pingpong-noise; R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-gnorms-gdp2
python3 scripts/noise_9b.py --run from500:$R-max520-gnorms-from500/logs/gradnorms \
    --run from1000:$R-max1020-gnorms-from1000/logs/gradnorms --gbs 512 --split 16 --out-dir data/9b_norms > data/9b_norms/noise_9b.md
python3 scripts/h1_9b.py ../2026-12-08-pingpong-scaling/data/9b-1000/front_blocks.md data/9b_norms/kinds.csv > data/9b_norms/h1_9b.md
```

Matrix weights only (as in the 0.8B full-gradstat numbers), ratio of sums over matrices and steps, GBS 512 (b = 256),
90% CI from a step bootstrap. Stage 0 = layers 0–15, stage 1 = 16–31 + MTP.

| kind | B/GBS 501–520 (CI) | s0 / s1 | B/GBS 1,001–1,020 (CI) | s0 / s1 | growth (CI) | s0 / s1 | median per-matrix growth |
|---|---:|---|---:|---|---:|---|---:|
| **all** | **0.176** (.16–.19) | .172 / .197 | **0.223** (.21–.23) | .191 / .516 | **1.26** (1.15–1.39) | 1.11 / 2.62 | 2.46 (94% grow) |
| attn qkv (Q K V gate) | 0.056 | .052 / .092 | 0.094 | .082 / .322 | 1.67 (1.44–1.92) | 1.58 / 3.48 | 2.46 |
| attn proj | 0.081 | .075 / .188 | 0.133 | .125 / .488 | 1.65 (1.51–1.79) | 1.67 / 2.60 | 1.84 |
| GDN in_proj | 0.132 (.10–.16) | .127 / .191 | 0.161 | .152 / .256 | 1.22 (0.99–1.54) | 1.20 / 1.34 | 1.77 |
| GDN out_proj | 0.153 | .151 / .179 | 0.172 | .164 / .351 | 1.12 (1.04–1.21) | 1.09 / 1.96 | 2.43 |
| MLP fc1 | 0.516 | .634 / .338 | 0.815 | .730 / 1.097 | 1.58 (1.48–1.69) | 1.15 / 3.25 | 1.94 |
| MLP fc2 | 0.349 | .450 / .226 | 1.034 | 1.789 / .696 | **2.97** (2.76–3.20) | 3.97 / 3.08 | 3.97 |
| MTP (eh_proj / layer) | 0.077 (.095 / .070) | – / .077 | 0.183 (.241 / .166) | – / .183 | 2.39 (eh_proj 2.53) | – | – |

Step halves agree within ~10% except GDN in_proj at 500 (81 / 58 sequences, layer 0 dominates). The ratio of sums is
weighted by |g|². Stage 1's 2.6× comes mostly from layers 27–31, whose B was small at 500 (fc2 39–133). Per matrix the
growth is broad: median 2.0× on stage 0, 2.7× on stage 1, and 94% of matrices grow. Per layer: `data/9b_norms/layers.csv`.

**On the 0.8B batch dial (whole model, ratio of sums, pooled front).** 0.8B: B/GBS ≤ 0.13 → 50% front; 0.134–0.142
(GBS 512, 1,101–1,600) → 25%, with the 10–25 / 25–50% bins at .96 / .88; 0.35–0.45 (GBS 64) → 5%. 9B lies in the
gap. Log-linear interpolation between 0.138 (.99 .96 .88 .75 in 5–10 / 10–25 / 25–50 / 50–100%) and 0.351 (.84 .73
.60 .50):

| point | B/GBS | map predicts (5–10 / 10–25 / 25–50 / 50–100%) | front | 9B measured | front |
|---|---:|---|---|---|---|
| 0.8B GBS 512, 901–1,000 | 0.129 | (measured) .99 .97 .91 .77 | 50% | – | – |
| 9B 501–520 vs 501–600 | 0.176 | .95 .90 .81 .68 | 25% (edge) | .97 .91 .81 .66 | 25% |
| 9B 1,001–1,020 vs 901–1,000 | 0.223 | .91 .84 .74 .62 | 10% | .92 .82 .70 .59 | 10% |

At 500 the 9B is already above the highest 0.8B GBS-512 value (0.14). The rise to 0.22 moves it to 10% on the
map, within 0.01–0.04 of the measured bins.

**H1 per kind and stage: not supported.** Growth does not order the recession (`data/9b_norms/h1_9b.md`; mean
uphill change in the 5–50% bins, 501–600 → 901–1,000). Over 9 kinds, Spearman with log growth is −0.17 for the ratio
of sums and −0.22 for the per-matrix median; over 17 kind × stage pairs it is +0.21. H1 expects a clearly negative
value.
- fc2: largest growth (×3.0) and recedes 50% → 10%. Consistent.
- GDN in_proj: smallest growth (×1.2, CI to 0.99), yet its 10–25% bin falls as much as any kind (−0.12; attn gate −0.14;
  25% → 10% already at ~501). Against H1.
- attn V vs K / Q / gate: one fused qkv noise number (×1.67), yet V holds at 25% (−0.03) while K (−0.08), Q (−0.08) and
  gate (−0.12) recede. Not explained by noise growth. The noise can't be split, so this is untested rather than failed.
- Stages: stage 0 grows ×1.1 (median ×2.0) and its front goes 25% → 10%; stage 1 grows ×2.6 (median ×2.7) and stays
  at 10%. Both lose about −0.08 uphill. Against H1.
- Level check at matched B/GBS against 0.8B GBS 512 (`data/9b_norms/kind_level_vs_08b.md`): GDN in_proj at 0.13 →
  0.8B 50% front, 9B 10%. GDN out_proj at 0.15–0.19 → 0.8B 25%, 9B 10% → 5%. MLP and attention line up roughly
  (0.8B fc2 at 0.19 → 50%, 9B fc2 at 0.35 → 50%, 1.03 → 10%; attn qkv 0.046 / 0.056: K 50%, V 25%, Q 10% / 5%).
  For a given noise, GDN fronts in 9B sit 1–2 bins shallower.

**Verdict.**
- Whole model: H1 holds. 9B's B_simple/GBS rises 0.176 → 0.223 (×1.26, CI 1.15–1.39) as the loss falls from 2.59 to
  2.19. On the 0.8B dial that rise predicts 25% → 10% and the measured bin uphills.
- Per kind and per stage: noise growth does not predict which kinds recede. GDN in_proj recedes most with the least
  growth, stage 0 recedes with ×1.1, and GDN fronts are shallower than 0.8B's at the same noise. Noise is a
  whole-model scale; some other per-matrix property sets the per-kind depth.
