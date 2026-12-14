# Ping-pong front by training step: 0.8B, 9B, 35B-A3B — runs

Started 2026-12-08. Question (user): as Muon training goes on, do more and more singular directions
of Muon's step ping-pong (the step lands beyond the direction's optimum, so the next gradient along
it has the opposite sign), first only the top ranks, then lower and lower ones? On 0.8B this was
seen offline at four windows (step 60: only the top 2–5%; steps 450 / 1,000 / 1,900: every rank bin;
`analysis/2026-12-07-muon-grad-video/REPORT_PINGPONG.md` §3). Here it is measured **at every step**
on three models with one instrument. Every step, submission and result is in `WORKLOG.md` §16.

## Instrument

`MUON_SPECTRAL=adapt:0:1`: the online controller of patch set `muon-spectral` with gain 0, so it only
measures and training is unchanged (the optimizer applies the very same update tensor; unit-tested
bit-identical to plain Muon). Per step, shape group of matrices and rank bin of the Nesterov
momentum's singular directions (rank 1, to 1%, 1–2%, 2–5%, 5–10%, 10–25%, 25–50%, 50–100%) it
writes to `<run>/logs/spectral_adapt/adapt_r<rank>.csv`:

- `after`, `abs_after`: slope of the loss along the previous measured step's directions from this
  step's gradient (negative: that step went beyond the optimum), and its absolute value;
- `uphill`: directions with a negative slope after the step; `dirs_after` / `mats_after`: how many
  directions / matrices were scored in the line;
- `before_in`: in-sample slope before the step along the line's own directions (`dirs`, `matrices`).

**Measurement stagger** `MUON_ADAPT_EVERY=K` (new, for 9B and 35B-A3B): each matrix part is measured
on every K-th step (part j on steps t with (t + j) % K == 0, scored on t + 1), so 1/K of the parts
per step and 1/K of the memory and time. Chosen so that the monitor adds ≤ 5% to the step time and
the fullest GPU keeps ≥ 5 GB free (smokes below).

## Runs

Common: `OPTIMIZER=muon-zero1 GLOBAL_DP=2 MUON_SPECTRAL=adapt:0:1 MAX_RESUBMITS=0 EXP_SUFFIX=ppmon
EXTRA="dist.distributed_timeout_minutes=90"`, W&B online, checkpoint at the end (a follow-up can
continue from it). Layouts are those of the October runs.

| Model | Command (plus the common part) | K | Steps | Nodes × WALLTIME | Worst case | Expected | Job |
|---|---|---|---|---|---|---|---|
| 0.8B | `MODEL=0.8b MBS=2 MAX_STEPS=1000 EVAL_INTERVAL=500 SAVE_INTERVAL=500 WALLTIME=03:00:00 ./launch.sh train 2 1T` | 1 | 1,000 | 2 × 3:00 | 6.0 | ~2.5 h (7.9 s per step + 2 validations) | 5566130 (COMPLETED 15:00, 2:28:54, 4.96 node-h; validation 2.9114 / 2.4311 at 500 / 1,000, not comparable with 5553596: different train_iters, see below) |
| 9B | `MODEL=9b PP=2 MBS=1 MUON_ADAPT_EVERY=4 MAX_STEPS=500 SAVE_INTERVAL=500 EVAL_INTERVAL=1000 FINAL_EVAL=0 WALLTIME=03:40:00 ./launch.sh train 4 1T` | 4 | 500 (may stop a few steps earlier at the 205-min exit) | 4 × 3:40 | 14.7 | ~3.4 h (22.85 s per step in the smoke) | 5567307 (COMPLETED 18:33, 3:24:05, 13.61 node-h; 500 steps, loss 2.5803 at 500; 23.3 s per step) |
| 35B-A3B | `MUON_ADAPT_EVERY=24 MAX_STEPS=500 SAVE_INTERVAL=500 EVAL_INTERVAL=1000 FINAL_EVAL=0 WALLTIME=02:30:00 ./launch.sh train 8 1T` | 24 | 500 (may stop earlier at the 135-min exit if October's stalls recur) | 8 × 2:30 | 20.0 | ~2.1 h (13.6 s per normal step in October + 3.7%, step 1 ~6 min) | 5567432 (submitted 14:05 on the lead's decision; COMPLETED 17:13, 2:04:06, 16.55 node-h; 500 steps, loss 2.5178 at 500; 13.3 s per step, no stalls) |
| 35B-A3B continuation 500->1000 | `MUON_ADAPT_EVERY=24 MUON_ADAPT_STEP0=500 GBS_RAMP=none GBS=512 WARMUP=500 MAX_STEPS=1000 SAVE_INTERVAL=500 EVAL_INTERVAL=2000 FINAL_EVAL=0 WALLTIME=02:45:00 EXP_SUFFIX=ppmon-cos1500-from500 ./launch.sh train 8 1500`, EXTRA adds `checkpoint.load=<5567432 run dir>/checkpoints checkpoint.exit_on_missing_checkpoint=true` | 24 | 501–1,000 of a 1,500-step cosine (LR 3e-4 at 501 → 1.65e-4 at 1,000; GBS 512); checkpoint at 1,000 | 8 × 2:45 | 22.0 | ~2.2 h (13.6 s per step + 15 min startup with the checkpoint load) | 5574242 (submitted 2026-12-09 00:06, `afterok` on smoke 5574241: 8 × 0:25 debug, 501–508, no save; both requeue off; smoke COMPLETED 0:14:08, 1.88 node-h; production COMPLETED 04:41, 2:11:54, 17.59 node-h; 14.10 s per step; loss 2.567 at 501 → 2.098 at 1,000; checkpoint at 1,000) |
| 35B-A3B segment 3, 1000->1500 | same as the continuation with `MUON_ADAPT_STEP0=1000 SAVE_INTERVAL=500 EXP_SUFFIX=ppmon-cos1500-from1000`, **no MAX_STEPS** (it must be < the run's steps), EXTRA loads `<5574242 run dir>/checkpoints` and adds `scheduler.lr_decay_iters=1500`; `./launch.sh train 8 1500`; script pinned to 5574242's code snapshot `src-72800ad22c8b` | 24 | 1,001–1,500 (LR 1.646e-4 at 1,001 → 3e-5 at 1,500); checkpoint at 1,500 | 8 × 2:45 | 22.0 | ~2.2 h (5574242: 2:11:54) | 5575913 (submitted 2026-12-09 05:01 because the top 5% did not reach uphill ≥ 0.9 by 1,000: `data/35b-1000/tables.md`; requeue off; **CANCELLED** 05:03 at start-up, 0:02:03, 0.27 node-h: the continuation's LR decay confounds the test, and this segment would only decay it further) |
| 35B-A3B constant-LR continuation 500->1000 | the 35B-A3B production command with `MUON_ADAPT_STEP0=500 MAX_STEPS=1000 EVAL_INTERVAL=2000 WALLTIME=02:45:00 EXP_SUFFIX=ppmon-constlr-from500`, EXTRA adds `checkpoint.load=<5567432 run dir>/checkpoints checkpoint.exit_on_missing_checkpoint=true`; `./launch.sh train 8 1T` (original GBS ramp and 1T-token cosine); script pinned to 5574242's code snapshot `src-72800ad22c8b` | 24 | 501–1,000 at LR ~3e-4 (3.000000e-4 at 501, 2.999993e-4 at 1,000, as in the 0.8B 5566130; GBS 512); same samples as 5574242; checkpoint at 1,000 | 8 × 2:45 | 22.0 | ~2.2 h (5574242: 2:11:54) | 5575983 (submitted 2026-12-09 05:06, started 05:06:41; requeue off; **COMPLETED** 07:17, 2:10:44, 17.43 node-h; 14.00 s per step; loss 2.567 at 501 → 2.1405 at 1,000; checkpoint at 1,000; top 5% not reached: `data/35b-constlr-1000/tables.md`) |
| 35B-A3B constant-LR 1000->1500 | as 5575983 with `MUON_ADAPT_STEP0=1000 MAX_STEPS=1500 EXP_SUFFIX=ppmon-constlr-from1000`, EXTRA loads `<5575983 run dir>/checkpoints` (exit_on_missing); `./launch.sh train 8 1T`; script pinned to `src-72800ad22c8b` | 24 | 1,001–1,500 at LR ~3e-4 (2.999993e-4 at 1,001, 2.99997e-4 at 1,500; GBS 512); checkpoint at 1,500 | 8 × 2:45 | 22.0 | ~2.2 h (5575983: 2:10:44) | 5577149 (submitted 2026-12-09 07:30, started 07:33:48; requeue off; **COMPLETED** 09:47, 2:13:34, 17.81 node-h; 14.41 s per step; loss 2.175 at 1,001 → 1.988 at 1,500; checkpoint at 1,500; front recedes, hypothesis not supported: `data/35b-constlr-1500/tables.md`; task 2 total 54.98 node-h) |
| 35B-A3B GBS 4096 1500->1600 (8× batch; WORKLOG §20) | `SRC_SNAPSHOT=src-72800ad22c8b OPTIMIZER=muon-zero1 GLOBAL_DP=2 MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=24 MUON_ADAPT_STEP0=1500 GBS_RAMP=none GBS=4096 WARMUP=62 MAX_STEPS=1600 SAVE_INTERVAL=100 EVAL_INTERVAL=2000 FINAL_EVAL=0 WALLTIME=03:15:00 MAX_RESUBMITS=0 SBATCH_NO_REQUEUE=1 EXP_SUFFIX=ppmon-gbs4096-from1500` (5592270 had `MUON_ADAPT_EVERY=12 DEPENDENCY=afterok:5592267`), EXTRA loads `<5577149 run dir>/checkpoints` (exit_on_missing) + `train.exit_duration_in_mins=185`; `./launch.sh train 8 59605` (59,605 × 4,096 = 244,142,080 samples = the 1T decay length, so the LR per sample is the original's); run `train-q35a3b-gbs4096-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-gbs4096-from1500` | 24 (12 in 5592270) | 1,501–1,600 (≥ ~87 if steps take 117 s; the exit timer stops it with a checkpoint) at LR 2.99997e-4 → 2.99990e-4 (GBS-512 run: → 2.99996e-4); GBS 4096 = 256 microbatches per rank; checkpoint at 1,600 or at the exit (~35 s) | 8 × 3:15 | 26.0 | ~3.1 h (8 × 14.4 s + monitor ≈ 101–117 s per step) **5594476** (with the grad-sync fix: `SRC_SNAPSHOT=src-85ec336c93ab` = `src-72800ad22c8b` + base patch 0002, `EXP_SUFFIX=ppmon-gbs4096-fix-from1500`, `DEPENDENCY=afterok:5594474` (the control, next row); submitted 2026-12-10 09:30, requeue off). 5593867 (K = 24, old snapshot = with the bug, run `…-ev24-…-from1500`; submitted 05:58) was **cancelled** 09:16 while pending (0 node-h; user: the queued jobs carry the bug). 5592270 (K = 12, submitted 01:34, afterok the smoke 5592267 (debug 8 × 0:30, 4.0 node-h, steps 1,501–1,505, no save)) was cancelled before it started: after the step-1,504 graph capture the smoke left only 0.01–0.22 GB of GPU memory free on nid006550/51/58/59 . **5594476 COMPLETED** 1,501–1,600 (2:57:40, 23.7 node-h); results in `analysis/2026-12-09-moe-pingpong-noise/README.md` "Run: 35B-A3B at 8× batch" → "Results" |
| 0.8B continuation 1000->2000 (H1 test: does a fixed batch fall below the growing noise scale so the front recedes at constant LR? WORKLOG §16) | 5566130's command with `SRC_SNAPSHOT=src-7b1b311112f7 MUON_ADAPT_STEP0=1000 MAX_STEPS=2000 EVAL_INTERVAL=1000 WALLTIME=02:50:00 EXP_SUFFIX=ppmon-from1000`, EXTRA adds `checkpoint.load=<5566130 run dir>/checkpoints checkpoint.exit_on_missing_checkpoint=true train.exit_duration_in_mins=160`; `SBATCH_NO_REQUEUE=1 ./launch.sh train 2 1T` (original GBS ramp and 1T cosine, SAVE_INTERVAL 500) | 1 | 1,001–2,000 at LR ~3e-4 (2.999993e-4 at 1,001 = 5566130's last logged LR, 2.999971e-4 at 1,501, 2.999934e-4 after 2,000; GBS 512 to step 3,576); checkpoints 1,500 and 2,000; validation at 2,000 only (validation build = 5566130's: train_iters / eval_interval = 2 in both) | 2 × 2:50 | 5.67 | ~2.5 h (5566130: 8.06 s per step, loop start ~5 min, step 1 127 s; + 4 min validation) | 5592285 (submitted 2026-12-10 01:40; requeue off) |
| 9B continuation 500->1000 (same question) | 5567307's command with `SRC_SNAPSHOT=src-7b1b311112f7 MUON_ADAPT_STEP0=500 MAX_STEPS=1000 EXP_SUFFIX=ppmon-from500` (SAVE_INTERVAL 500, EVAL_INTERVAL 2000, FINAL_EVAL 0: no validation), EXTRA adds `checkpoint.load=<5567307 run dir>/checkpoints checkpoint.exit_on_missing_checkpoint=true train.exit_duration_in_mins=210`; `SBATCH_NO_REQUEUE=1 ./launch.sh train 4 1T` | 4 | 501–1,000 at LR ~3e-4 (3.000000e-4 at 501 = 5567307's last logged LR, 2.999993e-4 after 1,000; GBS 512); checkpoint at 1,000 | 4 × 3:40 | 14.67 | ~3.45 h (5567307: loop start 4.5 min, step 1 252 s, 23.44 s per step over 2–500; + checkpoint load) | **5594477** (with the grad-sync fix: `SRC_SNAPSHOT=src-dfd2e0858f06` = `src-7b1b311112f7` + base patch 0002, `EXP_SUFFIX=ppmon-fix-from500`, + `checkpoint.fully_parallel_load=false`; afterok the load test **5594475** (debug 4 × 0:30, steps 501–510, no save, run `…-fix-from500-loadtest`); submitted 2026-12-10 09:30, requeue off; **COMPLETED** 13:57–17:20, 3:23:25, 13.56 node-h, lm loss 2.631 at 501 → 2.177 at 1,000; front: `data/9b-1000/tables.md`). 5592286 (submitted 01:40, old snapshot) **FAILED** 08:53 (1.18 node-h): CUDA OOM on the last stage in the first forward after the load (~20 GiB left over from the load; WORKLOG §16) |
| 35B-A3B control 1500->1600 at GBS 512 with the grad-sync fix (WORKLOG §20) | 5577149's command with `SRC_SNAPSHOT=src-85ec336c93ab MUON_ADAPT_STEP0=1500 MAX_STEPS=1600 SAVE_INTERVAL=100 WALLTIME=01:00:00 SBATCH_NO_REQUEUE=1 EXP_SUFFIX=ppmon-constlr-fix-from1500`, EXTRA loads `<5577149 run dir>/checkpoints` (exit_on_missing); `./launch.sh train 8 1T` | 24 | 1,501–1,600 at LR ~3e-4 on the original schedule (GBS 512); checkpoint at 1,600 | 8 × 1:00 | 8.0 | ~40 min (14.4 s per step + ~13 min start and save) | **5594474** (submitted 2026-12-10 09:30, est. start 13:16; requeue off). Isolates the fix's effect on the front against 5577149; smoke for 5594476 . **COMPLETED at step 1,555** (exit timer 45 min; 0:50:10, 6.7 node-h); results as in the 8× row |

Both continuations (2026-12-10): exit timer raised by EXTRA (the later override wins) because the
default WALLTIME − 15 would cut them short. The 9B needed 204 min from scratch in 5567307, and the load
adds a little, so 205 min would stop it a few steps before 1,000. The new margin is 10 min, as in 5592270
(a 9B save takes 11 s). The code snapshot is the originals' `src-7b1b311112f7`: its patches and conf are
identical to `src-72800ad22c8b` (the 35B constant-LR resumes), and its train/ differs only in
pretrain.py's memory-unit logging, so no smoke was run. Data: same blend; train size 2,000 × 2,560 =
5.12M samples (0.8B) is still one epoch per shard (margin 5.3 / 4 = 1.33×), so the runs see the samples
a 1T run would. The 9B's 1,000 × 2,560 index is the one 5575983 built.

The continuation loads the step-500 checkpoint read-only (Muon momentum, scheduler position, consumed
samples 256,000; the scheduler's lengths are overridden) and writes to its own run directory. Same
data order as 5567432 (all 964 shards one epoch: `data/continuation_checks.txt`). A segment to 1,500
would load its step-1,000 checkpoint with train_iters 1,500 and `scheduler.lr_decay_iters=1500`
(without MAX_STEPS launch.sh does not set it), `MUON_ADAPT_STEP0=1000`. WORKLOG §16.

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/<run name>`, the monitor's logs in
`<run dir>/logs/spectral_adapt/`, the job logs in the repository's `logs/` (`<job name>-<job id>.log`).

| Model | Run name (= job name without `mbcscs-`) |
|---|---|
| 0.8B | `train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon` |
| 9B | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon` |
| 35B-A3B | `train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max500-ppmon` |
| 35B-A3B 500->1000 | `train-q35a3b-gbs512-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1000-ppmon-cos1500-from500` (smoke: `…-max508-ppmon-cos1500-from500-smoke`) |
| 35B-A3B 1000->1500 | `train-q35a3b-gbs512-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-ppmon-cos1500-from1000` |
| 35B-A3B GBS 4096 1500->1600 | `train-q35a3b-gbs4096-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-gbs4096-fix-from1500` (job 5594476, with the grad-sync fix). Cancelled before start: `…-ev24-…-gbs4096-from1500` (5593867, K = 24, old snapshot); the K = 12 run `…-ev12-…-from1500`, 5592270, was cancelled before it started; smoke: `…-ev12-…-max1600-ppmon-gbs4096-smoke`, job 5592267) |
| 0.8B 1000->2000 | `train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max2000-ppmon-from1000` |
| 9B 500->1000 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max1000-ppmon-fix-from500` (job 5594477, with the grad-sync fix; load test `…-fix-from500-loadtest`, 5594475). Failed: `…-max1000-ppmon-from500` (5592286, OOM at step 501, no checkpoint) |
| 35B-A3B control GBS 512 1500->1600 | `train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-constlr-fix-from1500` (job 5594474, with the grad-sync fix) |

## Smokes

| Model | Job | Nodes × time | K | Step time with / without monitor | Adapter per GPU | Fullest GPU free | Losses | Result |
|---|---|---|---|---|---|---|---|---|
| 0.8B | 5565994 | 2 × 0:11 (debug) | 1 | 7.85 s / 7.51 s (5553596); 7.86 s in the no-monitor smoke 5553358; adapter's own time 0.34 s mean (4.3%) | 0.59–0.68 GB | 29.2 GB | = 5553596 to 4.6e-4 over 30 steps | pass |
| 9B | 5566135 | 4 × 0:13 (debug) | 4 | 22.85 s / 22.22 s (3789784), +2.8%; adapter ≤ 0.81 s per rank | 0.7–2.0 GB | 6.10 GB (5.68 GiB) | = 3789784 to 8e-5 over 10 steps | pass |
| 35B-A3B | 5566224 | 8 × 0:13 (debug) | 24 | 11.75 s / 11.33 s (3708048), +3.7%; adapter ≤ 0.51 s per rank | 0.49–0.56 GB | 5.10 GB (4.75 GiB; 4.98 as logged) | steps 1–2 identical, 3–8 within 8.4e-4 (MoE run-to-run noise: 4.3e-4 between two October runs) | borderline on memory (5 GB threshold); production submitted on the lead's decision |

All three production jobs have `MAX_RESUBMITS=0`, so a crash cannot resubmit them (`CRASH_RETRIES`
can only stop a resubmission). Slurm requeue after a node failure (`#SBATCH --requeue`,
`MaxBatchRequeue=5`) was switched off for all three (`scontrol update … Requeue=0`: 5567432 at
submission, 5566130 and 5567307 at ~14:09), so each had at most one attempt. Node-hours (sacct):
**38.06 actual of 47.08 worst case** (nodes × WALLTIME) for the seven campaign jobs (unit test,
three smokes, three productions), all COMPLETED, no requeue (WORKLOG §16 table).

Free GPU memory: lowest over the node's GPUs from the netlog step records, flat after the first 6–8
steps in every smoke. In the productions: 0.8B 28.4 GB (step 506); 9B 4.77 GB (step 41); 35B-A3B fell stepwise
at MoE routing-imbalance peaks to 1.21 GB (nid005853, step 63; nothing lower after). The campaign's
records were written as KiB / 1e6 (labelled GB, 2.4% low); `train/pretrain.py` writes GB (1e9 bytes)
and `"host_mem_unit"` since the fix of 2026-12-08, and `smoke_check.py` converts old records × 1.024.

Shape groups in the adapter logs (both mock datacenters, so twice the model's counts):

- 0.8B (8 groups): GDN in_proj 8224×1024 (36), MLP fc1 7168×1024 and fc2 1024×3584 (50 each),
  1024×2048 = GDN out_proj + attention proj + eh_proj (52), attention Q / gate 2048×1024 and K / V
  512×1024 (14 each).
- 9B (9 groups): GDN in_proj 12352×4096 (48), MLP fc1 24576×4096 and fc2 4096×12288 (66 each),
  4096×4096 = GDN out_proj + attention proj (66), attention Q / gate 4096×4096 and K / V 1024×4096
  (18 each), eh_proj 4096×8192 (2).
- 35B-A3B (smoke, 8 of 24 stagger slots): MoE expert fc1 1024×2048 and fc2 2048×512 (+ shared expert;
  ~21,100 each per 24-step cycle), router 256×2048, shared-expert gate 1×2048, 2048×4096 = GDN
  out_proj + attention proj + eh_proj, attention Q / gate 4096×2048 and K / V 512×2048; GDN in_proj
  12352×2048 is first armed in stagger slots the 8 smoke steps do not reach. 1,296–1,376 parts per
  rank, 54–57 armed per step.

## Summarize

```bash
D=analysis/2026-12-08-pingpong-scaling
R=/capstor/scratch/cscs/yqin/mbcscs/runs
W=25,50,75,100,125,150,200,250,300,400,490
python3.11 $D/scripts/pingpong_front.py --run 9b:9b:$R/<9B run>/logs/spectral_adapt \
    --joblog 9b:logs/<9B job log> --windows $W                       # -> $D/data/9b/
python3.11 $D/scripts/pingpong_front.py --run 35b:35b-a3b:$R/<35B run>/logs/spectral_adapt \
    --joblog 35b:logs/<35B job log> --windows $W                     # -> $D/data/35b/
python3.11 $D/scripts/pingpong_front.py --run 0.8b-500:0.8b:$R/<0.8B run>/logs/spectral_adapt \
    --joblog 0.8b-500:logs/<0.8B job log> --windows $W --max-step 500  # -> $D/data/0.8b-500/
bash $D/scripts/make_tables.sh   # tables.md per model (T1-T4, paired loss blocks), data/cross_model.md
```

35B-A3B steps 501–1,000 and the joined view 1–1,000 (whole model, dense, routed experts): commands and the
decision for segment 3 in `data/35b-1000/tables.md` (`scripts/join_segments.py`; windows of 24 steps ending every 25).
The same at the original LR (5575983) in `data/35b-constlr-1000/tables.md`, with constant vs decaying LR per
100-step block in `data/35b-constlr-1000/compare_lr.md` (`scripts/compare_lr.py`). Steps 1,001–1,500 (5577149),
the joined view 1–1,500 and the per-100-step-block fronts (`scripts/front_blocks.py`) in `data/35b-constlr-1500/tables.md`.

Each `pingpong_front.py` run writes `front_summary.txt`, `front_windows.csv`, `front_onset.csv`.
Windows of the smallest multiple of the run's K that is ≥ 20 steps (0.8B and 9B: 20, 35B-A3B: 24;
K read from the job log's "adapter created" lines, a `--run …:K` field or the adapter log; `--width`
overrides); `--max-step` cuts the log so that onsets "hold to the end" at the same step in every
model. Per window and bin: uphill share, r = Σ after / Σ |after|, after / before (in-sample), and two
fronts (the deepest rank share down to which every bin is past the optimum on average, and down to
which every bin has ≥ 90% of its directions uphill); per bin the onset steps; the same per kind of
matrix. `scripts/tables_model.py` turns them into the tables T1–T4 and compares training losses per
step with reference job logs; `scripts/cross_model.py` puts the three models side by side;
`scripts/smoke_check.py` compares a job log with a reference log (losses, step times, the monitor's
memory and time lines, free GPU memory). The complete 0.8B run (to step 1,000) is in `data/0.8b/`
(another session's analysis: `NOTES.md`, `tables.md`, `scripts/tables_0p8b.py`,
`scripts/compare_dataset_samples.py`).

## Results (2026-12-08)

| | 0.8B (K = 1) | 9B (K = 4) | 35B-A3B (K = 24) |
|---|---|---|---|
| Sign turn (after < 0), smoothed onset rank 1 → bottom half | 53 → 112 | 55 → 89 | 51 → 133 |
| Uphill ≥ 0.9, smoothed onsets reached | rank 1 84 … 25–50% 369 | rank 1 75 … 10–25% 332 | rank 1 107 only |
| front ≥ 0.9 at 100 / 150 / 250 / 400 / 490 | 1% / 10% / 25% / 50% / 50% | 2% / 5% / 10% / 25% / 25% | none / rank 1 / rank 1 / rank 1 / rank 1 |
| Bottom-half uphill share at 300 / 490 | 0.70 / 0.84 | 0.65 / 0.69 | 0.48 / 0.50 |
| Training loss, monitor − same-layout reference, 100-step block means | −0.0004 … +0.0026 over 1,000 steps (5553596) | −0.0047 … +0.0002 (3789784) | −0.0020 … +0.0010 (3708048, steps 1–461) |

The LR is 6e-7 × step in all three (warmup over the 500 steps), so a step is also a learning rate.
(P1) the onsets move down the ranks during warmup: yes for the sign turn in all three; for ≥ 90%
uphill in 0.8B, 9B and 35B's dense matrices, not in 35B's routed experts (98.7% of its directions),
which stay at rank 1. (P2) the routed experts reach clean hopping later than attention / GDN of the
same rank bin: yes below rank 1; at rank 1 attention gate (440) and K (197) come later than the
experts (107 / 108). Details and per-kind tables: `data/<model>/tables.md`, `data/cross_model.md`,
WORKLOG §16. Validation losses compare only between runs with the same train_iters and the same
evaluation history (the validation dataset's size depends on train_iters).

**Verdict (2026-12-09, 35B-A3B steps 1–1,500 at LR 3e-4 after the warmup: 5567432 + 5575983 + 5577149).** The
hypothesis "with more training, clean hopping (uphill ≥ 0.9) reaches at least the top 5%" is **not supported
for 35B-A3B**: at a constant LR the front recedes. Whole model (= routed experts): rank 1 until ~550, none in
all 38 windows from 552–575 to 1,500; rank-1 uphill per 100-step block 0.94 (401–500) → 0.81 (901–1,000) →
0.75 (1,401–1,500), top four 0.75 0.59 0.56 0.54 at the end (recession slowing, no block rising). Dense: 10% in
227–600, 5% to ~925, 2% from 952–975, 1% in 1,477–1,500 (2–5% bin 0.98 → 0.89 → 0.84). Rank-1 after/before
whole model −0.70 → −0.59 → −0.53, experts −0.55 → −0.34 → −0.29. 0.8B (50% front held at the constant LR to
1,000, top four ≥ 0.99) and 9B (25% at 400–490) do support it. Per-block tables: `data/35b-constlr-1500/`.

**Verdict, 9B (2026-12-10, steps 1–1,000: 5567307 + 5594477, constant LR 3e-4 from 500; the second segment
has the grad-sync fix).** The 9B front **recedes from the bottom at constant LR**: 25% in every 20-step window
401–560, 10% in every window from 561–580 to 1,000 (top 2% ≥ 0.99 throughout). 401–500 → 901–1,000 the 5–10% /
10–25% / 25–50% / 50–100% bins 0.97 0.92 0.82 0.68 → 0.92 0.82 0.70 0.59 (−0.09 to −0.12 below 10%), against the 0.8B (0.98 0.94 0.83 →
0.97 0.91 0.77 in 10–25% … 50–100%; 0.8B holds 50% to ~1,100). Every kind recedes (MLP fc1 50% → 25%, fc2 50% →
10%, GDN in_proj 25% → 10%); stage 0 recedes faster than stage 1 and the two converge. H1 (front follows the dense
noise scale, which grows as the loss falls; 9B reaches 2.22) is not supported in that form (9B B_simple not
measured). No step at 500 from the fix: stage 1 − stage 0 in the bottom bins +0.03 at 501, the size of the
warmup catch-up (+0.03 at 381), sign opposite to H1. Tables: `data/9b-1000/tables.md`.
