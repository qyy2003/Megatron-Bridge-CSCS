# Packed debug jobs: several 2-node screens in one debug job

2026-12-25. Tool: `scripts/pack_screens.sh` (this folder). History with job ids: `WORKLOG.md` §42.

## Why

The debug QOS gives a user 2 submitted / 1 running job of at most 30 min, and the wait per job was 50-70 min on
2026-12-25, so serial 100-step screens (2 nodes, ~22 min) gave one result per ~80 min. A debug job may have 10 nodes
(`MaxNodes=10`): five 2-node screens fit side by side in one job, each run exactly as it would run alone.

## How to call it

From the repository root; the tool waits for a free debug slot, for the job, and writes the table lines, so start it
detached:

```
A=analysis/2026-12-25-adaptive-link-codec
# link-emulator screens (defaults: launch_l1.sh, screen_line.py, data/screens.md)
SRC_SNAPSHOT=src-42a134a4f9ce nohup setsid $A/scripts/pack_screens.sh O2 A1 O4 R0 > /dev/null 2>&1 < /dev/null &
# another launcher: Adam-part screens
nohup setsid $A/scripts/pack_screens.sh --snapshot src-7d106578d777 --launcher $A/scripts/launch_a1.sh \
    --line-tool $A/scripts/screen_line_adam.py --out $A/data/screens_adam.md V E QS Q S > /dev/null 2>&1 < /dev/null &
# mixed: the options hold for the ids that follow them
nohup setsid $A/scripts/pack_screens.sh --snapshot src-42a134a4f9ce O2 A1 O4 R0 --snapshot src-7d106578d777 \
    --launcher $A/scripts/launch_a1.sh --line-tool $A/scripts/screen_line_adam.py --out $A/data/screens_adam.md K \
    > /dev/null 2>&1 < /dev/null &
```

- `--dry-run` generates the run scripts and the wrapper and prints the wrapper without submitting (do this first).
- `--finish <pack dir>` redoes only the last step (wait for the job, write the lines) if the tool process died.
- `--script ID=PATH` adds an already generated job script instead of calling a launcher; `--no-lines`, `--walltime`,
  `--name`, `--window`, `--suffix`: see the script header.
- A launcher must, when called as `SUBMIT=0 SRC_SNAPSHOT=<h> <launcher> <id><suffix>`, write a `launch.sh` job script and
  print `Generated: <path>.sbatch` and `  run dir: <dir>` (what `launch.sh` prints).
- Log: `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/pack/pack_screens.log` (`LOG=` to change; use another file for a
  second pack that runs at the same time).
- Files of a pack: `logs/packs/<pack name>-<time>/` (wrapper `pack.sbatch`, the run scripts as generated, `runs`,
  `linespec`, `jobid`); wrapper log `logs/<pack name>-<job>.log` (`[pack]` lines: node group, exit code and end time of
  every run); run logs `logs/<run's job name>-<pack job>.log`, the single jobs' naming; the run scripts are also copied to
  `logs/<run's job name>-<pack job>.sbatch`, as `launch.sh` does after a submission.

## What the wrapper does

One sbatch: sum of the runs' nodes, the per-node resources of the generated scripts (4 tasks, 4 GPUs, 72 CPUs per task),
`--time=00:28:00`, `--no-requeue`, `--no-kill`, the scripts' `--signal=USR1@60`. It splits the allocation into consecutive
node groups and starts every generated script unchanged as its own background process (`bash <script>`, stdout and stderr
into the run's log), waits for all, exits 1 if any run failed. What each script sees (decided line by line from
`train/job_body.sh`, `train/rank_wrapper.sh` and Megatron-Bridge's `utils/slurm_utils.py`):

| in the job body | inside a pack | why |
|---|---|---|
| `$SLURM_JOB_ID` (file names in the run dir, `srun`, `squeue -j`) | the pack's id | `srun` needs the real id; all per-job files (`sbatch-<id>.sh`, `edf-<id>.toml`, `netlogs/job_<id>`, `exit-request-<id>.0`, …) are in the run's own run dir, and the tool refuses two runs with one run dir or job name |
| `$SLURM_JOB_NODELIST`, `$SLURM_NODELIST` | the run's node pair | `srun` takes them as the allocation; the ranks inherit them, and Bridge sets MASTER_ADDR to the first node and MASTER_PORT from the job id: with the pack's list every run would rendezvous at the pack's first node on the same port |
| `$SLURM_NNODES`, `SLURM_JOB_NUM_NODES`, `SLURM_NTASKS`, `SLURM_NPROCS`, `SLURM_TASKS_PER_NODE`, `SLURM_JOB_CPUS_PER_NODE` | the run's own (2, 2, 8, 8, `4(x2)`, `288(x2)`) | the health pre-step uses `-N "$SLURM_NNODES"`, the training `srun` takes `-N` / `-n` from the environment |
| `SLURM_JOB_NAME` | the run's job name | goes into the W&B config |
| every `srun` | exported shell function: `srun --nodelist=<pair> "$@"`, the first node for a step that asks for one node (`-N1`) | pins the pre-step, the training and the summary step to the run's nodes |
| `sbatch` (resubmission, bad-node path) | exported shell function that refuses | a resubmitted script would inherit the pack's environment; the tool also only takes scripts with `MAX_RESUBMITS=0` |
| `squeue -j $SLURM_JOB_ID -o %l/%e/%L`, `SLURM_JOB_END_TIME` | unchanged | the pack's limit and end are the run's (exit deadline = end - `EXIT_MARGIN_MINS`) |
| `cp "$0" $RUN_DIR/logs/sbatch-<id>.sh` | works (`$0` is the pack's copy of the run script) | |
| pre-limit signal | `#SBATCH --signal=USR1@60` on the wrapper, no `B:` | Slurm signals every step of the job, i.e. all runs' rank wrappers, as in a single job; the wrapper forwards nothing |
| W&B key | as `launch.sh`: `config.sh` is sourced in the subshell that calls `sbatch`, the key is only in the job's environment | the tool checks that neither the run scripts nor the wrapper contain it |

## Verified

**Probe 5712142** (4 nodes x 0:05, two fake runs A and B with the body's srun pattern and EDF; state FAILED by design:
B's rank 7 exits 7 on purpose and the wrapper exits 1 when a run failed; used 4 x 0:03:55):

- both runs' steps at the same time on disjoint pairs (A nid[006545-006546], B nid[006548-006549]); the pre-step sees 4
  GPUs per node; the 8 ranks of a run have 72 CPUs each (0-71 … 216-287), world size 8, and resolve the master to their
  own run's first node (nid006545 / nid006548, port 17142 for both);
- B's failing rank cancelled B's step only (`--kill-on-bad-exit`), A's step ran on and ended with exit code 0;
- the pre-limit USR1 (limit - 60 s) reached all 8 ranks of A's step and of B's second step;
- the `-N1 -n1` step ran on each run's first node; the self-copy worked; `sbatch` was refused; no W&B key in the
  wrapper, the scripts or the logs (`grep -cF` = 0), while the key was in the job's environment.

**Pack 1 = 5712406** (10 nodes, COMPLETED in 0:22:24; singles: 0:22:09-0:22:47): L1 screens O2 A1 O4 R0
(src-42a134a4f9ce) and the Adam-part screen K (src-7d106578d777). **Pack 2 = 5712407** (10 nodes, COMPLETED in 0:19:35):
Adam-part screens V E QS Q S. From each run's own log (lm loss as printed; median of "elapsed time per iteration" over
503-600):

| pack | id | nodes | lm loss 501 | lm loss 502 | skipped / nan | mismatch (table line) | median ms/step | last step | exit |
|---|---|---|---|---|---|---|---|---|---|
| 5712406 | O2 | nid[006544-006545] | 2.941169 | 2.911197 | 0 / 0 | 0 / 0 | 9362 | 600 | 0 |
| 5712406 | A1 | nid[006546-006547] | 2.941169 | 2.911204 | 0 / 0 | 0 / 0 | 9690 | 600 | 0 |
| 5712406 | O4 | nid[006548-006549] | 2.941169 | 2.911198 | 0 / 0 | 0 / 0 | 9347 | 600 | 0 |
| 5712406 | R0 | nid[006553,006556] | 2.941169 | 2.911203 | 0 / 0 | 0 / 0 | 9728 | 600 | 0 |
| 5712406 | K | nid[006565-006566] | 2.941169 | 2.911211 | 0 / 0 | 0 | 7993 | 600 | 0 |
| 5712407 | V | nid[006544-006545] | 2.941169 | 2.911206 | 0 / 0 | 0 | 7980 | 600 | 0 |
| 5712407 | E | nid[006546-006547] | 2.941169 | 2.911198 | 0 / 0 | 0 | 7985 | 600 | 0 |
| 5712407 | QS | nid[006548-006549] | 2.941169 | 2.911210 | 0 / 0 | 0 | 7922 | 600 | 0 |
| 5712407 | Q | nid[006550-006551] | 2.941169 | 2.911183 | 0 / 0 | 0 | 8002 | 600 | 0 |
| 5712407 | S | nid[006553,006556] | 2.941169 | 2.911190 | 0 / 0 | 0 | 8023 | 600 | 0 |

- Step 501 equals the single screens' (5711506: 2.941169E+00) in all ten runs. Step 502 cannot be compared digit by
  digit with 5711506: the six single screens differ among themselves there (2.911186, 2.911195, 2.911204, 2.911211,
  2.911199, 2.911206 for P1 O1 P4 O3 P2 P3; O1 and O3 have the same outages and still differ from 502 on), and every
  packed run has another link spec or scheme. The packed values lie in the same range (2.911183-2.911211).
- Step time: O2 / O4 9362 / 9347 ms against the single outage screens O1 / O3 9344 / 9393 ms (table values 9367 / 9357):
  no slow-down from packing. A1 (rand:0.5) and R0 (per:2) 9690 / 9728 ms are 1.4-1.8 % above the slowest single
  (P1 9558 ms); no single run of these two specs exists, so spec and packing cannot be separated for them. Adam-part
  runs 7922-8023 ms against the Adam smokes' 7.91 s (steps 502-515 of 5711939 / 5712103).
- The first run of a pack (O2, V: its node also carries all run scripts and srun clients) is not slower than the others.
- Per run: 4 GPUs on both nodes in the pre-step, 16 (L1) / 8 (Adam part) codec CSVs in its own
  `<run dir>/logs/xdc_codec/`, its own `sbatch-<job>.sh`, `edf-<job>.toml` and `netlogs/job_<job>`; ten steps per job
  in `sacct`, two per pair; "time limit: 28:00" and the exit deadline from the pack's end; W&B on through the
  environment (no "key taken from config.sh" line); `grep -cF <key>` = 0 over all scripts and logs of both packs.
- Table lines: `data/screens.md` (O2 A1 O4 R0) and `data/screens_adam.md` (K V E QS Q S), written by the tool with the
  pack's job id.

A pack directory without a `jobid` file is a dry run (or a submission that never happened).

## Limits

- At most 10 nodes per debug job (five 2-node runs); all runs of a pack need the same per-node resources and signal.
- Only for runs that do not resubmit (`MAX_RESUBMITS=0`) and do not continue from their own checkpoints: the tool does
  not write `$RUN_DIR/layout` and `$RUN_DIR/nodes`, which `launch.sh` writes when it submits itself (they only guard later
  launches that resume from checkpoints in that run dir).
- The pack's time limit is one limit for all runs (0:28 against the screens' own 0:26): the slowest start decides.
- All runs share one job id: `sacct` shows one job with all steps (two per run, told apart by their node list), and
  the table lines of all runs carry the pack's job id. The job state is FAILED as soon as one run failed; the `[pack]`
  lines of the wrapper log give the exit code per run.
- All run scripts and their `srun` clients run on the pack's first node (in a single job: on the run's first node). For
  the screens this is negligible; a run with large post-processing after the training (the body gzips the NCCL-inspector
  logs with 32 processes: 29 MB for a screen, ~90 GB for a long run) would load the first run's node while that run may
  still train.
- A step that asks for one node in another spelling than `-N1`, `-N 1`, `--nodes=1`, `--nodes 1` gets the whole pair
  as `--nodelist` (srun then reduces the list itself, with an error message).
- Not tested: a node failure during a pack (`--no-kill` is set so that only the run on that node is lost; a requeue is
  off), a pre-limit signal during a real training (the probe showed that the signal reaches every rank wrapper of every
  run; the screens end on their own at step 600).
