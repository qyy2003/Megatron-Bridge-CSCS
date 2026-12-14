# Training inputs for the CarbonQuote thesis (E13–E15): Qwen3.5-35B-A3B on CSCS Alps

Collected 2026-11-19 by Claude Code, read only (Phase A). No job was submitted and no file outside
`qwen_inputs/` was changed. All values are in `qwen_inputs.json`. Every value names its source
there (`sources`), and `notes` lists caveats. A field that was not found is `null`.

## Where the numbers come from

- **Training runs**: Alps vCluster **Clariden** (GH200, Slingshot-11), project `prep23`, which
  expired on 2026-11-01. Megatron-Bridge 0.6.1 with Megatron-Core 0.19.1, NeMo 26.08.01 container.
- **This collection**: login node `daint-ln002` (vCluster **Daint**), reading these files:
  - the Slurm logs in `/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs/`;
  - the run directories in `/capstor/scratch/cscs/yqin/mbcscs/runs/` (local W&B files, per-node step
    timestamps, nsys reports);
  - the launcher (`launch.sh`), the GH200 profile (`conf/qwen35_35b_a3b_gh200.yaml`), the recipe
    sources in the pinned submodule, and the project's `WORKLOG.md`, `PRODUCTION_RUN.md` and
    `analysis/`.
- **Reference run**: production job **3705060**. It ran on 8 nodes with Adam on real data, from
  2026-10-20 06:01 to 10:30, and was stopped at step 1008, so only GBS 512 was ever trained.

## Values found

| Field | Value | Source (short; full list in the JSON) |
|---|---|---|
| `params_total` | 35,504,727,168 | config arithmetic, equal to Megatron's per-rank counts (below) |
| `params_expert` | 33,017,561,088 | 41 MoE layers × 256 experts × 3 × 2048 × 512 |
| `params_dense` | 2,487,166,080 | total − expert |
| `grad_reduce_in_fp32` | false (bf16 gradients, 2 bytes) | job 3705060 log :11753, override in :52, `launch.sh:374` |
| `use_distributed_optimizer` | true | log :1418, :1431, :16239 (reduce-scatter) |
| `overlap_grad_reduce` / `overlap_param_gather` | true / true | log :1428 / :1416, :1429; GH200 profile lines 25–30 (the recipe has false) |
| `mixed_precision` | `bf16_mixed` (fp8 off) | recipe `common.py:130`; log :1412, :1417, :1440 |
| `layout` | 8 nodes × 4 GH200 120GB; TP 1, PP 2 (split 21/19 layers), CP 1, EP 4, ETP 1, DP 16, expert-DP 4 | log :1, :1402–1404, :1449–1450, :1492, :1787, :1812 |
| `seq_len` | 4096 | log :1684 |
| `global_batch_schedule` | 512 → 1024 → 1536 → 2048 → 2560 at 0, 7.5, 15, 22.5, 30 B tokens = steps 1, 3578, 5366, 6558, 7453; 99,958 steps for 1 T tokens | log :1519, :1810; step ranges computed |
| `step_time_s` | GBS 512: median **11.73 s**, p10 11.43, p90 13.08 (988 steps, job 3705060) | Slurm log, see below |
| | GBS 1024: median **19.43 s**, p10 18.21, p90 20.83 (25 steps, job 3704885) | real data, production split |
| | GBS 2560: median **46.57 s** (job 3704356) and **49.87 s** (job 3702547), 3 steps each | **mock data**, other splits |

## Not found (null in the JSON)

| Field | Why |
|---|---|
| `phase_split_s` (all four) | The production run logged no phase timers (`timing_log_level 0`, log :1773). They were enabled only later, on 2026-10-28, and no later Adam run at 8 nodes exists. The nsys capture (job 3702414) has no Megatron phase ranges and slowed the captured steps by 60–75%. Related numbers from other configurations are in `notes`, not used as values |
| `node_power_w.training_mean` | No node power in any file. Energy accounting (`ConsumedEnergyRaw`) of the Clariden jobs cannot be read from Daint: `sacct -M clariden` is empty, and the same job IDs on Daint are other users' jobs. W&B has GPU power for one node, given separately in `gpu_power_w_nvml_wandb` (below) |
| `node_power_w.idle`, `.comm_only`, `.comm_only_1ch`, `.compute_phase`, `.sync_phase` | Need new measurements (Phase B) |
| `datacenter_pue` | Needs a citable number from the user |

## Parameter formulas

These numbers are Megatron-Bridge's model as built. They come from the HF text config of
`Qwen/Qwen3.5-35B-A3B-Base` and the padded vocabulary V = 248,192 (248,077 tokens + 115 padding,
log :4702). H = 2048, 256 experts with an intermediate size of 512, 40 layers. Gated DeltaNet and
full attention alternate 3:1, so there are 30 linear-attention and 10 full-attention layers. There
is one MTP layer (full attention + MoE) and the embeddings are untied.

```
expert params per MoE layer   = 256 · (2048·2·512 + 512·2048)                      =    805,306,368
params_expert                 = 41 MoE layers (40 + MTP) · 805,306,368             = 33,017,561,088

MoE dense part per layer      = router 256·2048 + shared expert (3·2048·512 + 2048 gate) + 2 norms·2048
                                                                                   =      3,676,160
Gated DeltaNet layer          = 2048·(2·2048 + 2·4096)  in_proj q,k,v,z
                              + 2048·64                 in_proj b,a
                              + 8192·4                  conv1d
                              + 64 + 128                dt_bias, A_log, norm
                              + 4096·2048               out_proj                   =     33,718,464
full-attention layer          = 2048·8192 (q + output gate) + 2·2048·512 (k, v) + 4096·2048 (o) + 512 (q/k norm)
                                                                                   =     27,263,488
dense, linear-attention layer = 33,718,464 + 3,676,160                             =     37,394,624
dense, full-attention layer   = 27,263,488 + 3,676,160                             =     30,939,648
MTP dense                     = 30,939,648 + eh_proj 2·2048·2048 + 3 norms·2048     =     39,334,400
params_dense                  = 30·37,394,624 + 10·30,939,648 + embedding V·2048 + output V·2048
                                + final norm 2048 + 39,334,400                     =  2,487,166,080
params_total                                                                       = 35,504,727,168
```

Check against Megatron's startup lines. With EP 4, each rank counts 1/4 of the routed experts. The
last stage also holds a replica of the embedding for the MTP layer.

- Stage 0, 21 layers + embedding: 5,489,167,872 computed = 5,489,167,872 logged (job 3705060, :11125).
- Stage 1, 19 layers + MTP + output + norm + embedding replica: 5,760,685,696 = 5,760,685,696 logged
  (:11054).
- Stage 0 of the 20/20 split (job 3702547): 5,250,446,656 = 5,250,446,656 logged.

`evidence/scripts/params_and_schedule.py` prints all of this.

**For the gradient-sync volume**, two scopes matter:
- Dense gradients are reduced over DP = 16 within each pipeline stage. That is 1,261,309,440
  parameters on stage 0 and 1,734,153,856 on stage 1 (the stage-1 count includes the embedding
  replica).
- Routed-expert gradients are reduced over expert-DP = 4 within each stage: 21 · 805,306,368 on stage
  0 and 20 · 805,306,368 on stage 1.

Gradients are bf16, 2 bytes per parameter (`grad_reduce_in_fp32 = false`). With the distributed
optimizer this is a reduce-scatter of gradients after the backward and an all-gather of bf16
parameters before the next forward.

## Step times: method

`evidence/scripts/step_times.py` reads rank 31's `elapsed time per iteration (ms)` lines. It
skips the first 20 steps after the start, after a restart and after each change of the global
batch size. It reports the median, p10 and p90 with linear interpolation. Per-step rows are in
`evidence/step_times_per_step.csv`.

- **GBS 512, job 3705060, production**: steps 21–1008.
  - The p90 includes filesystem data stalls: 27 steps took more than 20 s, up to 254.6 s.
  - Checkpoint saves are not inside the step intervals. Leaving out the steps after saves and
    evaluations changes only the p90, to 13.05 s.
- **GBS 1024, job 3704885**: a 45-step throughput test (no checkpoints, no evaluation) with real data
  and the production split, from random initialization.
  - Step times drift from 18 s to 21 s over steps 21–45.
  - The project log attributes this drift to the model's routing state (`PRODUCTION_RUN.md`).
- **GBS 2560**: the only 8-node measurements ran on **mock data** with other pipeline splits (23/17
  in 3704356, 20/20 in 3702547), for 8 steps.
  - The 20-step skip would leave nothing, so steps 6–8 are used (`skip_first: 5`).
  - Mock data routes tokens evenly and is faster than real data. At GBS 512, mock (20/20, job
    3702071) took 10.84 s vs 11.73 s for real data (21/19, job 3705060).
  - `PRODUCTION_RUN.md` reports real data at 1.1–1.3× the mock step time.
  - No 8-node measurement exists at GBS 1536 or 2048.

## GPU power from the local W&B file (`gpu_power_w_nvml_wandb`)

The W&B system monitor of the logging rank (rank 31 on node nid006646, pipeline stage 1) recorded
NVML `gpu.<i>.powerWatts` for the node's 4 GPUs every 15 s. The values were read from the local
`.wandb` file with a small parser (`evidence/scripts/wandb_stats.py`, no W&B API call) and aligned
with that node's step timestamps (`netlogs/job_3705060/steps/nid006646.jsonl`).

| Window (job 3705060, GBS 512) | Sum of 4 GPUs: mean / median | Samples |
|---|---|---|
| Training, steps 21–1008 (4.2 h, including stalls, saves, evaluations) | 1,407 / 1,674 W | 1,006 |
| Inside steady steps (≤ 1.5 × median step) | 1,589 / 1,694 W | 749 |
| Inside slow steps (mostly data stalls) | 716 / 560 W | 129 |
| Before the first step (startup, not idle) | 556 / 556 W | 13 |

Per-GPU means over the training window are 356, 356, 349 and 346 W, with an enforced limit of
900 W. These numbers are **not node power**: they leave out the Grace CPU (unless NVML counts the
module), memory, NIC and the node's other parts. They cover one node of eight. With 15 s between
samples they cannot separate the compute and sync phases of a 12 s step.
`evidence/gpu_power_wandb_3705060_nid006646.csv` has the raw samples.

## Environment checks (Phase A, step 3)

- **`/sys/cray/pm_counters/`** exists on the Daint login node. It has `power`, `energy`,
  `accel0–3_power`, `cpu0–3_power`, `freshness` and more. Compute nodes were not checked, because
  that needs a job.
- **`all_reduce_perf`** (nccl-tests 2.18.2) is in the training image
  `/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh` at `/usr/local/bin`.
  - It was used in job 3701550 on Clariden: 2 nodes reached 158 GB/s bus bandwidth for a 2 GiB
    all-reduce.
  - Nothing was built or installed.
- **Slurm on Daint**: the user has the associations `root` and `d135`. `prep23` no longer exists.
  Energy accounting on Daint uses `acct_gather_energy/pm_counters`.
- **Timer levels**: in this Megatron version the four phase timers are **level 1**, not 2.
  - With `overlap_param_gather = true` the `params-all-gather` timer is never started. The exposed
    part of the parameter all-gather is counted in the next `forward-backward`.
  - Code lines: `evidence/config_sources.txt`.

## Proposed Phase B (not approved, nothing submitted)

The following decisions are needed first:

- **Account.** `prep23` has expired. The only other association is `d135`, a group allocation shared
  with others.
- **Cluster.** Measurements would run on Daint, not on Clariden where the training ran. The node type
  is the same (4 × GH200).
- **PUE.** The user should provide a citable CSCS PUE, or leave it null.

| Job | Nodes × minutes (allocation) | Measures |
|---|---|---|
| 1. Idle | 1 × 5 (2 min sampling), debug | `node_power_w.idle` |
| 2. Communication only | 2 × 10, debug | `all_reduce_perf` with 1 GiB messages for ~60 s, then again with `NCCL_MAX_NCHANNELS=1`: `comm_only`, `comm_only_1ch` |
| 3. Training | 8 × ~40 (limit 50), normal | Production configuration at GBS 2560, real data, ~25 steps, timing level 1, throughput mode (no checkpoints), W&B offline, sampler on all 8 nodes: `phase_split_s`, `training_mean`, `compute_phase`, `sync_phase`, step time at GBS 2560 on real data |

The total is about 5.5 node-hours, almost all of it the training job. The model needs 8 nodes
(PP 2 × EP 4 × DP), and one step at GBS 2560 takes ~50 s. GBS 512 instead (~12 s steps) would
reduce job 3 to ~2.5 node-hours. Jobs 1 and 2 would run first, as the smallest checks.

Every output would go to `qwen_inputs/`:
- the job scripts (generated with `SUBMIT=0`, then copied, with `--output` and the run root pointed
  here and the sampler added) to `evidence/phaseB/`;
- the sampler logs, gzipped, to `power/`.

The job would reuse the existing code snapshot, container image, tokenized data and dataset-index
cache.

## Files

```
qwen_inputs.json                         the values
README.md                                this file
evidence/logs/3705060_excerpts.txt       production log lines cited (config dump, parameter counts, DDP config, saves)
evidence/logs/3704885_excerpts.txt, 3704356_excerpts.txt, 3702547_excerpts.txt
                                         command line, split, parameter count, every step line
evidence/logs/3701550_all_reduce_2node.txt                  2-node all_reduce_perf table (Clariden)
evidence/config_sources.txt              recipe, profile, launcher and Megatron timer lines
evidence/environment_checks.txt          pm_counters, Slurm clusters/accounts, energy plugin, nccl-tests, nsys files
evidence/params_and_schedule.txt         output of the parameter and batch-ramp arithmetic
evidence/step_times_summary.json, step_times_per_step.csv
evidence/gpu_power_wandb_3705060_summary.json, gpu_power_wandb_3705060_nid006646.csv
evidence/scripts/                        the scripts that produced all of the above (Python 3.11, standard library)
```

No API key or token is in these files. They were checked with the W&B key from `config.sh` and
with patterns for Hugging Face and generic keys.
