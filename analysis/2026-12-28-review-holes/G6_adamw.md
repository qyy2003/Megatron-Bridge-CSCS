# G6: band noise under AdamW: stage 0 and the AdamW learning-rate controls (2026-12-28)

Brief: `analysis/2026-12-24-paper-program/README.md` lines 468-474. Launcher: `scripts/launch_g6.sh`. Login node only for
stage 0. No shared file edited.

## Stage 0 (a): can scheme `N` run on the AdamW path? No, not today. The port is a new code path of more than a day.

AdamW run 5709399 = `OPTIMIZER=adam` (launch.sh default: Megatron's DistributedOptimizer, ZeRO-1 byte shards), `GLOBAL_DP=1`
(1 node, 4 ranks, no datacenter split), `PATCHES=''`. Code read: launch.sh at HEAD 83980c6 (the working tree differs only
in XDC_CODEC SB/X checks) and the xdc-codec set of snapshot `src-24fb4ec5fecd`. The modules were extracted from the patches,
blob hashes b86660c / 9dd9f43 = the index lines. Module line = patch line − 217 (0001) / − 88 (0002).

| what | where | finding |
|---|---|---|
| launch gate | launch.sh:668 (HEAD; working tree :690) | `XDC_CODEC` needs `OPTIMIZER=muon-zero1` and `GLOBAL_DP=2`: refused with `adam` |
| Adam-part gate | launch.sh:693 (HEAD; :715) | `XDC_ADAM` also needs `muon-zero1` |
| recorder | launch.sh:730 | `ADAMSTAT=1` needs `GLOBAL_DP=1`, so a two-datacenter AdamW run has no recorder |
| two datacenters | launch.sh:915; 0001 patch l. 167-177 | `GLOBAL_DP=2` sets `ddp.num_distributed_optimizer_instances=2` for any optimizer. The codec's grad-sync hook sits before the inter-instance all-reduce, which AdamW also has. So the exchange point exists on the AdamW path, but AdamW has never trained with `GLOBAL_DP=2` here (only throughput tests) |
| optimizer hooks | 0001 patch l. 201 (layer_wise_optimizer.py) vs 0002 patch l. 74 (distrib_optimizer.py) | `xdc_codec.before_step/after_step` (the codec's registration, basis and state) are called only from `LayerWiseDistributedOptimizer` (Muon). AdamW's `DistributedOptimizer` calls only `xdc_adam`'s hooks |
| registration | xdc_codec.py:2429-2434, 2440-2453 | takes only chained children with `float16_groups` whose torch optimizer has `orthogonalize` (Muon), and needs each matrix whole in the rank's shard (muon-zero1's shard-aligned buffers), else RuntimeError. AdamW's byte shards cut matrices |
| basis | xdc_codec.py:1724-1727, 1806, 2830 | N's basis = SVD of mu²·M + (1−mu²)·g with M = Muon's `momentum_buffer`. Diagnostics use Newton-Schulz (`ns`, :2681). No Adam `exp_avg` basis exists |
| encoder | xdc_codec.py:958-966 (`encode_n`) | optimizer-agnostic given a basis: reusable |
| Adam module | xdc_adam.py:139 (`parse_scheme`), 651-742 (`register`) | per-piece schemes on byte shards (Q, QS, E, S, K, KR, V, X), per row, no SVD basis. It owns the right hooks for AdamW but lacks scheme N and whole matrices |

So with `OPTIMIZER=adam` scheme N would use no basis at all (it is refused). If the gate were lifted, `xdc_codec` would never
register (no Muon child, no `before_step` call) and every step would stay in the warm-up copy: a silent no-op.

**Smallest change** (for the code worker; not written): scheme `N:<group>:<lambda>` in `xdc_adam.py` for `OPTIMIZER=adam GLOBAL_DP=2`:
(1) `parse_scheme` N (~10 lines). (2) Coded set = the 101 2-D hidden matrices (the ADAMSTAT set, not embedding / output).
(3) Whole matrices: per step, an intra-instance all-reduce of each rank's `exp_avg` pieces into full-size fp32 matrices (2 GB per
rank), `Basis.build(m_{t-1})` per matrix in `after_step` (bitwise equal on both instances because m is), basis-mismatch check.
(4) Encode: |A|² of the instance's whole matrix (a scalar all-reduce of piece norms), the full Z seeded by (step, name,
instance), each rank adds its slice of `inv(Z)` (~40 lines). (5) CSV columns (eA2, bits 0).
In total ~150 module lines, ~10 in launch.sh (gate, regex, run tag), and a new 4-process test in `tests/test_xdc_adam.py`:
2 instances × 2 ranks, a matrix cut by the shard boundary. Checks: noise only in the group's coefficients, E|Z|² = λ|A|² over
seeds, slices = one full noise, m / v / basis bitwise equal on both instances, λ = 0 bitwise the exact exchange; ~200 lines.
The existing harness has 1 rank per datacenter. Also unverified: loading a `GLOBAL_DP=1` checkpoint into `GLOBAL_DP=2`.
**Estimate 1.5–2 days** including the debug-queue cycles: over the brief's one-day line, so the noise runs stop here, as
G6 says. The rerun of 5709399's setting was therefore not submitted (entry `ctl` exists, SUBMIT=1 needs `G6_CTL_OK=1`).

## Stage 0 (b): no step-500 checkpoint of 5709399

`/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max1050-adamtrace/checkpoints`:
`latest_checkpointed_iteration.txt` = 1050, only `iter_0001050` (11 GB apparent; `--save-steps 1050`). The ADAMSTAT run
5639391 (same setting, `…-max500-adamstat`) has `iter_0000500`, latest 500, 11 GB. That is its own trajectory: validation at
500 is 3.3848 vs 5709399's 3.3770.

Rerun that keeps 500 (and 1,000): `analysis/2026-12-28-review-holes/scripts/launch_g6.sh ctl` (as 5709399 without traces,
`SAVE_STEPS=500,1000 train.exit_interval=1000`; 1 × 5:15). Would it repeat 5709399? The loss at step 1 would, to every printed
digit. After that, no, not to the paper's resolution. Measured on the pair 5639391 / 5709399 (same seed, batches and setting):
- steps 2-10: |Δ| ≤ 3e-5;
- per-100-step mean Δ +0.0004 / +0.0064 / +0.0006 / −0.0040 / +0.0078 (steps 11-100 … 401-500), max |Δ| per step 0.052;
- validation Δ 0.0078 at 500, ten times the Muon seed spread 0.0008.

AdamW noise runs would need their own exact control from the same checkpoint. 5639391's step 500 could be that start; no
rerun is needed.

## Learning-rate controls (no new code)

How the rate is set: `LR=` → `optimizer.lr` (the peak) only. 5709399: lr 3e-4, min_lr 3e-5, warmup 256,000 samples (= steps
1-500 at batch 512; `scheduler.lr_warmup_iters=100` in units of the final batch 2,560), cosine over `lr_decay_iters` 95,368,
weight decay 0.033 from the scheduler (start = end, constant; it overwrites optimizer.weight_decay 0.1), seed 1234.
Unchanged in the controls: min_lr, warmup length, decay length, the weight-decay coefficient. What follows from the peak:
- the warmup slope;
- lr exactly ×2 / ×0.5 at every step 1-500, since lr = peak · samples / 256,000;
- after step 500, min_lr is not scaled, so the factor is 1.999997 / 0.500001 at step 1,000 (5709399: 2.999993e-4);
- AdamW's decoupled decay per step, lr × 0.033.

Batches: `MAX_STEPS=1050` (the same 1,050-step index as 5709399, loaded), stop at 1,000 by `train.exit_interval`. Checkpoint
1,000 comes from `--save-steps 500,1000` (Bridge's exit path saves only if not saved).

| job | entry | launch line | snapshot | limit | status |
|---|---|---|---|---|---|
| 5735941 | lr2x | `launch_g6.sh lr2x` (LR=6e-4) | src-0290c88a8b39 | normal 1 × 5:15 | PENDING (submitted 16:23) |
| 5735942 | lrhalf | `launch_g6.sh lrhalf` (LR=1.5e-4) | src-0290c88a8b39 | normal 1 × 5:15 | PENDING (submitted 16:23) |
| 5736702 | lr2x-smoke | `launch_g6.sh lr2x-smoke` (15 steps, `checkpoint.save=null`) | src-0290c88a8b39 | debug 1 × 0:20 | COMPLETED 0:0, 9:11, nid006547 (submitted 16:47, try 8 on the debug QoS limit) |

All jobs: requeue off (Requeue=0), MAX_RESUBMITS=0, launch.sh's flaky list + nid006554 in ExcNodeList, in `watchdog.jobs`.
Each submitted copy `logs/<name>-<id>.sbatch` = the reviewed `SUBMIT=0` script, apart from the timestamp. Run dirs
`/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max1050-{lr2x-g6,lrhalf-g6,lr2x-g6smoke}` (new).
Expected per control: ~6 min start-up + 1,000 × 14.9 s + 2 evaluations + 2 saves ≈ 4.4 h. Worst case 5.25 node-h each.

**Script diff vs `logs/*-5709399.sbatch`** (all entries; token diff of TRAIN_ARGS; the job body is identical):
- `#SBATCH --time` 5:20 → 5:15 (smoke: partition debug, 0:20);
- job name, `SCRIPT_PATH`, `EXP_NAME`, `RUN_DIR`, tensorboard / checkpoint save / load / adamstat dirs: the new run name;
- the generation timestamp;
- `optimizer.lr=6e-4` / `1.5e-4` added (`ctl`: none);
- `train.exit_duration_in_mins` 305 → 300 / 5 (launch.sh's walltime − 15). It is overridden later in the same arguments by
  `train.exit_duration_in_mins=0`, as in 5709399;
- `train.exit_interval=1000` added (smoke: 15);
- `--save-steps 1050` → `500,1000` (smoke: no `--save-steps`, `checkpoint.save=null` added; pretrain.py refuses save-steps
  without a save);
- `--adamstat-trace 450:48,1000:48 --adamstat-trace-dir …` removed (instrument only; 201 GB).

PATCHES='', TRAIN_ITERS=1050, MAX_RESUBMITS=0, seed, batch schedule, eval settings: unchanged. W&B key count 0 in all four
scripts.

## Smoke

5736702 (lr2x on debug, 15 steps, no save) **PASS**:
- lm loss at step 1 is 1.261838E+01, the same as 5709399 to every printed digit; step 2 is 1.262105E+01, also the same;
- the logged learning rate is exactly twice 5709399's at all 15 steps (1.200000E-06 vs 6.000000E-07 at step 1 … 1.800000E-05
  vs 9.000000E-06 at step 15);
- at step 15 the loss is 11.317 vs 12.185, which is expected at the higher rate;
- skipped / nan 0, no Traceback, srun exit 0;
- W&B key count 0 in log and script; submitted script = the reviewed one; nid006554 excluded; in `watchdog.jobs`.

Not checked by the smoke: the checkpoints at 500 / 1,000 and the stop at 1,000. These are the same `--save-steps` +
`exit_interval` path that Bridge runs elsewhere, checked from the code, not by a job.

## AdamW controls at half and double rate (2026-12-29)

Table: `data/g6_controls.md`. Script: `scripts/g6_table.py` (login node, stdlib; it reads `logs/*-<job>.log`). Jobs:
- 5735941 (6e-4): COMPLETED 4:30:39, exit 0:0.
- 5735942 (1.5e-4): COMPLETED 4:27:57, exit 0:0.
- 8.98 node-h for the two; G6 total 9.13 with the smoke.

**Checks** (both runs pass):
- steps 1-1,000 present; skipped 0, nan 0, Traceback lines 0;
- W&B key count 0 in log and script;
- steps 1-2 lm loss equal to 5709399's (12.6184 / 12.6211);
- checkpoints `iter_0000500` and `iter_0001000` complete (4 distcp + metadata.json + train_state.pt, 11 GB each), latest 1000.

The printed rate is exactly 2× / 0.5× 5709399's at every step up to 597 / 641. It is not exactly 2× / 0.5× at 240 / 211
later steps, with the largest relative deviation 3.3e-7 / 6.7e-7. This is expected:
- min_lr (3e-5) is not scaled, which moves the ratio by at most 1.4e-7 / 2.7e-7 by step 1,000;
- the 7-digit print rounds at 1.7e-7 / 6.7e-7 relative.

**Train loss per 100 steps (901-1,000) and validation**:

| | AdamW 1.5e-4 | AdamW 3e-4 | AdamW 6e-4 | Muon 1.5e-4 | Muon 3e-4 | Muon 6e-4 |
|---|---|---|---|---|---|---|
| train 901-1,000 | 2.9561 | 2.6692 | 2.5039 | 2.5588 | 2.4305 | 2.3692 |
| val 500 | 4.0181 | 3.3770 | 3.0312 | 3.1885 | 2.9114 | 2.7539 |
| val 1,000 | 2.9311 | 2.6551 | 2.4972 | 2.5531 | 2.4311 | 2.3727 |
| AdamW − Muon, val 1,000 | +0.3780 | +0.2240 | +0.1245 | | | |

The AdamW 3e-4 numbers are 5709399's (val 2.6551 = the earlier 2.655). Gap to 3e-4 per 100 steps, train:
- 6e-4: −0.787 … −0.165;
- 1.5e-4: +0.717 … +0.287.

These equal the lead's figures to 4 decimals.

- Both optimizers are best at 6e-4 at 1,000 steps (train and validation), the top edge of the range. **Neither optimum is
  bracketed**: a run at 1.2e-3 would be needed to locate it.
- AdamW minus Muon: +0.224 in validation (+0.239 train 901-1,000) when both run at 3e-4, and +0.125 (+0.135) when each runs
  at its best tested rate (6e-4 for both).
  - So 3e-4 overstated Muon's lead by about 45%. The rest is still 30× the Muon seed scale (0.004); no AdamW seed spread exists.
  - Doubling the rate gains AdamW 0.158 and Muon 0.058 in validation. With neither optimum bracketed, the gap at the true
    optima can be smaller than 0.125.
  - The AdamW figure of 2.655 is partly a tuning artefact.
- G6's other part, band noise under AdamW, was not run: the port is about 1.5-2 days, so it stopped under the brief's
  one-day rule.

**AdamW at 1.2e-3 (2026-12-29)**: job 5748776, `launch_g6.sh lr4x` (LR=1.2e-3, src-0290c88a8b39, normal 1 × 5:00, 1-1,000, checkpoints 500 / 1,000), to bracket AdamW's optimum (6e-4 was the top of the range tested).
Job-script diff vs 5735941 (names masked): only `--time` 5:15 → 5:00, the timestamp, `optimizer.lr` 6e-4 → 1.2e-3, and `train.exit_duration_in_mins` 300 → 285 (walltime − 15, overridden later by =0); key count 0, Requeue=0, nid006554 excluded, in `watchdog.jobs`.
No smoke (the rate override was checked by smoke 5736702 and controls 5735941 / 5735942). The run may diverge at this rate; that would be a result.

## AdamW at 1.2e-3: result (2027-01-01, lead; Task 5 of HANDOFF.md)

Checks on 5748776 (COMPLETED 0:0, 1 node, 4:52:24 = 4.9 node-h): 1,000 steps, skipped / nan 0, tracebacks 0, key count 0 in log and job script, `optimizer.lr=1.2e-3` in the job script, losses at steps 1-2 equal to 5709399's, learning rate 4 x 5709399's exactly up to step 410 and within 5e-7 relative after, checkpoints 500 and 1,000 saved. Table from `scripts/g6_table.py` (extended by the 1.2e-3 column for both optimizers: AdamW 5748776, Muon 5748784); the train mean 901-1,000 and both validation losses also read from the log by a second script of mine, equal.

| | 1.5e-4 | 3e-4 | 6e-4 | 1.2e-3 |
|---|---|---|---|---|
| AdamW, train 901-1,000 | 2.9561 | 2.6692 | 2.5039 | 2.4096 |
| AdamW, validation at 500 | 4.0181 | 3.3770 | 3.0312 | 2.8709 |
| AdamW, validation at 1,000 | 2.9311 | 2.6551 | 2.4972 | 2.4032 |
| Muon, train 901-1,000 | 2.5588 | 2.4305 | 2.3692 | 2.3465 |
| Muon, validation at 500 | 3.1885 | 2.9114 | 2.7539 | 2.6712 |
| Muon, validation at 1,000 | 2.5531 | 2.4311 | 2.3727 | 2.3507 |
| AdamW - Muon, train 901-1,000 | +0.3972 | +0.2387 | +0.1348 | +0.0631 |
| AdamW - Muon, validation at 1,000 | +0.3780 | +0.2240 | +0.1245 | +0.0524 |

Measured: **both optimizers are best at 1.2e-3**, again the top of the range tested, in the train loss of every 100-step window and at both validations; neither optimum is bracketed. AdamW minus Muon at each optimizer's best tested rate (1.2e-3 for both) is **+0.0524 in validation at 1,000** (+0.0631 in train 901-1,000). The difference has halved with each doubling of the rate: +0.378 / +0.224 / +0.125 / +0.052. From 6e-4 to 1.2e-3 AdamW gains 0.094 in validation and Muon 0.022 (from 3e-4 to 6e-4: 0.158 and 0.058). The AdamW run shows no instability in the log: skipped / nan 0, largest gradient norm over 301-1,000 0.590 (0.891 at 6e-4). +0.052 is about 13 times the Muon seed scale quoted in this record (0.004); no AdamW seed spread exists and all rates other than Muon 3e-4 are single runs. Reading: the lead of Muon over AdamW at 1,000 steps depends strongly on the rate, and these four rates do not say what it is at the two optima, or whether it has a fixed sign there.

Full table per 100 steps: `data/g6_controls.md`.
