# Brief G, round 1: the runs without code change (worker record, 2026-12-28)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief G" (G1.5, G2.1 `S`, G2.2 `S`, G3.1, G3.3 `S`). Launcher:
`scripts/launch_g.sh <name>[-smoke]` (all entries; `-smoke` = the first 15 steps after the checkpoint on debug, no save).
Every job is pinned with `SRC_SNAPSHOT` to an existing snapshot (another worker edits `launch.sh`, `train/`, `tests/`,
`patches/optional/xdc-codec` in the main tree; `launch.sh` was unmodified against HEAD 83980c6 at the dry runs and the
submissions up to 09:45, modified by that worker at the 09:54 ones, whose scripts still equal the dry runs). Common settings as `launch_a.sh` / `launch_b.sh` / `launch_d2.sh` / `launch_f.sh`: 0.8B, 2 nodes, two datacenters,
`OPTIMIZER=muon-zero1 GLOBAL_DP=2 MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 SBATCH_NO_REQUEUE=1 MAX_RESUBMITS=0`, monitor
`MUON_SPECTRAL=adapt:0:1` (except nesthead), `dist.distributed_timeout_minutes=90`. After each submission `nid006554` was
added to the job's `ExcNodeList` (`scontrol update`), and the job appended to
`/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-28-review-holes/watchdog.jobs` (no `gapstop`).

## Changes against the brief's list

1. **G1.5 (`nesthead:0.05` 501 -> 1,000) is not submitted: it exists.** Job **5709457** (S3 step 3, WORKLOG §922 / §934 /
   §936) is exactly this run: launcher `tmp-work/s3/launch500.sh 0.05` (= `launch_g.sh nesthead`), snapshot
   src-25f60b53a613, 501 -> 1,000 from 5566130's step 500, COMPLETED 2026-12-27 02:42 (1:16:08, 2.54 node-h), 500
   iteration lines, 0 skipped / nan, validation at 1,000, checkpoint `iter_0001000` kept in
   `runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-nesthead0.05-gdp2-max1000-from500/checkpoints`. The brief
   (and the F3 row of WORKLOG, "nesthead references 5709224 / 5709274 have 120 steps only") missed it. A new submission
   with the same command would also write into 5709457's run directory, so `launch_g.sh nesthead` refuses to submit
   while that directory holds checkpoints; `NEST_SUFFIX=from500-rep launch_g.sh nesthead` gives a repeat its own name.
   Result already in WORKLOG §936: 901-1,000 +0.0010 against 5566130, validation at 1,000 +0.0003.
2. **G3.1 (a) runs without 5710664's gradient-norm recorder.** `launch.sh` refuses `GRADSTAT` together with `XDC_CODEC`
   (`GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 SUBMIT=0 launch_g.sh NL0.05-decay-smoke` stops with "XDC_CODEC and GRADSTAT
   patch the same lines (patch sets xdc-codec, xdc-gradstat): use one"). The recorder does not enter the first step:
   the loss at 2,001 is 2.196528 / 2.509502 (lm / mtp) in 5707219, 5710664 and 5710665 alike; the smoke checks it and
   the learning rate per step against 5710664 (section "Smokes"). Same for G3.3 `S` under decay.
3. **Smokes: two** (scheme N under decay from 2,000; `S` + EF under decay from 2,000). The other combinations have run:
   `S` + EF from a step-500 checkpoint in snapshot src-0214db179734 (5707572), a codec from the seed controls'
   step-500 checkpoints with `rng.seed` (5708351-5708357), a codec from its own step-1,000 checkpoint with
   `MAX_STEPS=3000` (h-E 5707222), the decay and constant schedules from 5707219's step 2,000 (5710664 / 5710665). The
   const runs differ from the decay runs only by the three scheduler overrides (script diff below).

## Jobs

All 2 nodes, normal partition unless "debug"; launch line = `analysis/2026-12-28-review-holes/scripts/launch_g.sh <name>`
from the repo root; job script `logs/<job name>-<id>.sbatch` (each equal to its `SUBMIT=0` dry run except the
`# Generated` line). Every job has `nid006554` in its `ExcNodeList` (checked with `scontrol show job`).

| Brief | Job | Launch line | Snapshot | From (checkpoint) | Steps | Pair | Limit | State 10:00 |
|---|---|---|---|---|---|---|---|---|
| G3.1 smoke | 5733789 | `NL0.05-decay-smoke` | src-5a34f5648819 | 5707219 step 2,000 | 2,001-2,015, no save | 5710664 | debug 0:30 | COMPLETED 9:20, passed |
| G3.3 smoke | 5733790 | `S-decay-smoke` | src-0214db179734 | 5707219 step 2,000 | 2,001-2,015, no save | 5710664 | debug 0:30 | COMPLETED 8:43, passed |
| G1.5 | (5709457) | `nesthead` (not submitted, see above) | src-25f60b53a613 | 5566130 step 500 | 501-1,000 | 5566130 | 2:00 | COMPLETED 2026-12-27 |
| G2.1 | 5733791 | `s4321-S` | src-0214db179734 | 5708350 step 500, `rng.seed=4321` | 501-1,000 | 5708350 | 2:30 | running since 09:44 |
| G2.1 | 5733792 | `s8765-S` | src-0214db179734 | 5708354 step 500, `rng.seed=8765` | 501-1,000 | 5708354 | 2:30 | running since 09:44 |
| G3.1 (a) | 5733818 | `NT0.05-decay` | src-5a34f5648819 | 5707219 step 2,000 | 2,001-2,500 | 5710664 | 2:30 | running |
| G3.1 (a) | 5733820 | `NL0.05-decay` | src-5a34f5648819 | 5707219 step 2,000 | 2,001-2,500 | 5710664 | 2:30 | running |
| G3.1 (b) | 5733821 | `NT0.05-const` | src-5a34f5648819 | 5707219 step 2,000 | 2,001-2,500 | 5707219 | 2:30 | running |
| G3.1 (b) | 5733822 | `NL0.05-const` | src-5a34f5648819 | 5707219 step 2,000 | 2,001-2,500 | 5707219 | 2:30 | running |
| G3.3 | 5733849 | `S-decay` | src-0214db179734 | 5707219 step 2,000 | 2,001-2,500 | 5710664 | 2:30 | running since 10:04 |
| G3.3 | 5733850 | `S-const` | src-0214db179734 | 5707219 step 2,000 | 2,001-2,500 | 5707219 | 2:30 | pending |
| G2.2 | 5733851 | `h-S` | src-0214db179734 | 5707572 step 1,000 | 1,001-2,000 (`MAX_STEPS=3000`) | 5707219 | 4:00 | pending |

Submitted 09:35 (smokes, G2.1), 09:45 (G3.1, after smoke 5733789), 09:54 (G3.3 and G2.2, after smoke 5733790); order
1, 2, 4, 5, 3 of the brief with 1 left out. `launch.sh` and `train/pretrain.py` had uncommitted edits by the other
worker at the 09:54 submissions; the three scripts are still equal to the 09:34 dry runs except the time stamp (and
`train/` comes from the pinned snapshot). Checkpoints: the full runs save at 500-step multiples inside their range
(G2.1: 1,000; G2.2: 1,500 and 2,000; G3: 2,500).

## Static checks

`bash -n` of `launch_g.sh` and of all 12 generated scripts: OK (no shellcheck on the login node). `SUBMIT=0` for every
entry (10 full runs + 2 smokes): all generated, `SRC_SNAPSHOT: reusing ...` in each, layout nodes=2 DP=8 MBS=2 GBS=2560,
run directories new (none of the ten exists; nesthead's is 5709457's, hence the guard). W&B key count
(`grep -cF "$WANDB_API_KEY"`) 0 in all 12 dry runs. `SUBMIT=0` rewrote one existing file, `logs/...-nesthead0.05-gdp2-
max1000-from500.sbatch` (5709457's unnumbered copy; only the time stamp differed); restored from a backup (`cmp` equal).

## Script diffs (token diff of settings and TRAIN_ARGS; the job body after TRAIN_ARGS is identical in every pair)

"Run-name lines" = `#SBATCH --job-name`, `SCRIPT_PATH`, `EXP_NAME`, `RUN_DIR` and the four TRAIN_ARGS paths under the
run directory (`muon_spectral_log_dir`, `tensorboard_dir`, `checkpoint.save`, the first `checkpoint.load`) plus
`--xdc-codec-dir`: they follow from the run name. Every pair also differs in the `# Generated by launch.sh on` line.

- `nesthead` vs 5709457: **only the time stamp** (the launch line reproduces 5709457's script exactly).
- `nesthead` vs 5709224 (the 120-step run): partition debug -> normal, time 0:30 -> 2:00, `--signal=USR1@90` -> `@600`,
  `EXIT_MARGIN_MINS=2` -> 15, `train.exit_duration_in_mins` 15 -> 105, run-name lines (`-120steps-from500` -> `-from500`),
  and 5709224's last three tokens `checkpoint.save=null train.exit_interval=620 train.exit_duration_in_mins=0` are gone.
  These are exactly the 120-step / short-walltime settings; snapshot, options and checkpoint are the same.
- `s4321-S` vs 5708351 (`launch_a.sh s4321-B`): time 3:00 -> 2:30 (as 5707572; it took 1:18), snapshot
  src-8f8a7c7111ae -> src-0214db179734 (`SRC`, profile path), `--xdc-codec B:1.4` -> `S`, `exit_duration_in_mins`
  165 -> 135 (follows from the time), run-name lines (`xdcB1.4ef` -> `xdcSef`). Seed and checkpoint tokens equal.
- `s4321-S` vs 5707572 (`S` seed 0): adds `rng.seed=4321`, checkpoint.load 5566130's -> 5708350's
  (`...-gnorms-gdp2-max1000-ppmon-seed4321`), run-name lines (`-seed4321-from500`). Nothing else.
- `s8765-S` vs 5708351: as `s4321-S`, plus `rng.seed=8765` and 5708354's checkpoint directory.
- `h-S` vs 5707222 (`launch_a.sh h-E`): snapshot src-8f8a7c7111ae -> src-0214db179734, `--xdc-codec E:1.89` -> `S`,
  checkpoint.load `...-xdcE1.89ef-gdp2-max1000-ppmon-from500` -> `...-xdcSef-...` (step 1,000 of 5707572), run-name lines.
  Time 4:00, `MAX_STEPS=3000`, `muon_spectral_step0=1000`, `train.exit_interval=2000` equal.
- `NL0.05-decay` vs 5710664: snapshot src-8f8a7c7111ae -> src-5a34f5648819, `PATCHES` `...,xdc-gradstat` -> `...,xdc-codec`,
  recorder removed (`ddp.record_pre_inter_instance_sqnorms=true --gradstat-norms-dir ... --gradstat-norms-lags 1,2,4,8`),
  codec added (`--xdc-codec N:L:0.05 --xdc-codec-dir ... --xdc-codec-diag-every 5 --xdc-codec-gain-every 10`), run-name
  lines (`gnorms` -> `xdcNL0.05`). Decay overrides (`lr_decay_style=linear lr_warmup_iters=400 lr_decay_iters=500`),
  `train_iters=3000`, `muon_spectral_step0=2000`, checkpoint 5707219 step 2,000, `train.exit_interval=2500`, time 2:30 equal.
- `NL0.05-decay` vs 5707437 (`N:L:0.05` 501 -> 1,000): `TRAIN_ITERS` / `train_iters` 1000 -> 3000, `muon_spectral_step0`
  0 -> 2000, checkpoint 5566130 step 500 -> 5707219 step 2,000, adds the three decay overrides and `train.exit_interval=2500`,
  run-name lines. Snapshot, codec arguments, time equal.
- `NT0.05-decay` vs `NL0.05-decay`: `N:L:0.05` -> `N:T:0.05` and the run-name lines.
- `NL0.05-const` vs 5710665: the same lines as `NL0.05-decay` vs 5710664 (snapshot, PATCHES, recorder out, codec in, names).
  `NL0.05-const` vs `NL0.05-decay`: only the three decay overrides (and the names).
- `S-decay` vs 5710664, `S-const` vs 5710665: as the N pairs, with snapshot src-0214db179734 and codec
  `--xdc-codec S ... --xdc-codec-ef`.
- Smokes vs their full entry (`NL0.05-decay-smoke` vs `NL0.05-decay`, `S-decay-smoke` vs `S-decay`): partition debug,
  time 0:30, `exit_duration_in_mins` 135 -> 15, `train.exit_interval=2500` -> `checkpoint.save=null train.exit_interval=2015`,
  run-name lines (`ppmon-decay` -> `xdcsmoke-decay`).

## Smokes and first steps

`run_table.py --ctl <control log> LABEL=<job>` (`analysis/2026-12-24-band-noise-baselines/scripts/`), plus the printed
learning rate per step against the control's:

| Job | Run | Control | Steps | Gap at first step | Skipped / nan | Mismatch rows | Learning rate | Notes |
|---|---|---|---|---|---|---|---|---|
| 5733789 | smoke N:L:0.05 decay | 5710664 | 2,001-2,015 | 0 exact (2.196528 / 2.509502) | 0 / 0 | 0 of 372 | equal at all 15 steps (2.9946e-4 ... 2.919e-4) | injected lambda 0.0500, 14 coded steps, no traceback, exit at 2,015 |
| 5733790 | smoke S + EF decay | 5710664 | 2,001-2,015 | 0 exact | 0 / 0 | 0 of 186 | equal at all 15 steps | 1.005 bits/value, 14 coded steps, no traceback, exit at 2,015 |
| 5733791 | s4321-S (full, running) | 5708350 | 501-535 at 10:00 | 0 exact | 0 / 0 | 0 of 372 | - | 1.004 bits/value |
| 5733792 | s8765-S (full, running) | 5708354 | 501-530 at 10:00 | 0 exact | 0 / 0 | 0 of 372 | - | 1.004 bits/value |
| 5733818 | NT0.05-decay (full, running) | 5710664 | 2,001-2,016 at 10:00 | 0 exact | 0 / 0 | 0 of 248 | equal (2,001-2,016) | - |
| 5733820 | NL0.05-decay (full, running) | 5710664 | 2,001-2,007 at 10:00 | 0 exact | 0 / 0 | none yet | equal (2,001-2,007) | - |
| 5733821 | NT0.05-const (full, running) | 5707219 | 2,001-2,007 at 10:05 | 0 exact | 0 / 0 | none yet | equal to 5707219's (2,001-2,007) | - |

Not yet checked at hand-back (no step logged at 10:05): 5733822, 5733849 (running), 5733850, 5733851 (pending).

## G1.5: does the full-length command repeat 5709224's first 120 steps?

5709457 (the full-length run of 5709224's command) against 5709224 over 501-620: equal to every printed digit (lm and
mtp) **at step 501 only** (2.941169 / 3.318473, the shared checkpoint's forward pass). From 502 on they differ: 502
2.901299 against 2.901319; |difference| max 3.9e-5 over 501-515, max 0.0030 (mean 0.0009) over 516-560, max 0.0040 (mean
0.0012) over 561-620. Same as WORKLOG §937 (the nesthead runs are not bitwise repeatable; the 15-step smokes repeated to
8e-5). So the command reproduces the script exactly, not the losses beyond the first step.

## Cost

Used by this brief's jobs at 10:00 (`sacct -X`, elapsed x nodes): 2.22 node-h (smokes 0.31 + 0.29; the running runs
the rest). Estimate for the nine full runs, from the step times of their references: G2.1 2 x 2.6 (5707572: 2.62),
G3.1 4 x 2.8 (5707437: 2.81; 5710664: 2.56), G3.3 2 x 2.6, G2.2 5.0 (5707222: 4.95) = **about 26.6 node-h** (worst case
at the limits 48 node-h), of which about 25 still to run.
