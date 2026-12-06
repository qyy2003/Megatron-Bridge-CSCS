# Handover: state on 2026-12-06 and how to restart

This file gives a person or a coding agent everything needed to continue the project, also on a
new account or cluster. Read it first. Then use the other documents for detail.

**Current state (2026-12-06).**
- Jobs run on account **`d135`, vCluster Daint** (`SBATCH_ACCOUNT` in `config.sh`). The project
  `prep23` (Clariden) expired on 2026-11-01. Daint has the same GH200 nodes, image and file systems,
  and measured the same step times. Its `debug` partition allows 30 min, 10 nodes and one running
  job per user.
- GPU time on `d135` is rationed by the user in node-hours per day. Cost runs at nodes × WALLTIME
  (the worst case), and report the spend.
- No experiment is in progress. The last one (coding Dion's cross-datacenter traffic, §4 and
  `analysis/2026-12-03-dion-codec/REPORT.md`) is finished and written up. Its first round is
  commit `75872d2`; the second round of 2026-12-04 (patch `dion/0006`, the coder in the training
  loop, WORKLOG §14b) is not committed yet.
- The project is backed up daily to the `d135` store (§2). The tokenized data on iopsstor is not:
  it was last read on 2026-12-04 (by 500-step runs, which touch only part of it) and files are
  deleted after 14 days without use.

| Document | What it holds |
|---|---|
| `README.md` | How to use everything: setup, data, every `launch.sh` mode and knob, logging, storage |
| `WORKLOG.md` | Every change, test and result, with Slurm job IDs, in order |
| `analysis/*/REPORT.md` | Write-ups of the experiment campaigns, with figures, data and scripts |
| `PRODUCTION_RUN.md` | The 35B-A3B production run (stopped; kept as the Adam baseline) |
| `CLAUDE.md` | Working rules for a coding agent (the user's conventions) |

## 1. What this repository is

The repository trains **Qwen3.5 from scratch** with **Megatron-Bridge v0.6.2** on CSCS Alps
(Clariden, GH200, Slingshot) on NVIDIA's **Nemotron 3.5 Lightning open-data blend**.

**Models**
- Qwen3.5-35B-A3B (MoE; the official `qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config` recipe).
- Qwen3.5 dense 0.8B / 2B / 4B / 9B (NVIDIA's 9B text recipe built from each size's config).

**Code changes** live as patches over the pinned submodules (`patches/`), with optional per-job
patch sets (`patches/optional/<set>`).

**What was built on top of the recipes**
- Batch-size ramp and job chaining with automatic resubmission.
- Network logging (NIC counters, NCCL inspector) and W&B logging: loss, perplexity, training time,
  data-wait, per-phase timers.
- Optimizers: Muon, ZeRO-1 Muon, and Dion (own implementation, Ahn et al. 2025).
- Simulated inter-datacenter training (`GLOBAL_DP`).
- Experimental Muon spectral modes (`MUON_SPECTRAL`).

## 2. Where things are (and what disappears with the account)

| What | Where | Survives account closure? | How to recreate |
|---|---|---|---|
| Code, docs, worklog, analysis data and figures | GitHub `qyy2003/Megatron-Bridge-CSCS`, branch `main` | yes | clone with `--recursive` |
| W&B runs (all losses, perplexity, timers, network metrics) | wandb.ai entity `yuyqin-eth-zurich`, projects `qwen35-35b-a3b-cscs`, `qwen35-9b-cscs`, `qwen35-0.8b-cscs` (one project per model) | yes (external) | n/a |
| Container image (31 GB squashfs) | `/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh` | **no** | `sbatch env/build_image.sbatch` (~1.5 h, 1 node) |
| Tokenized data (846B tokens, int32 ≈ 3.4 TB) + blends | `/iopsstor/scratch/cscs/yqin/mbcscs/data/{qwen35,blends}` | **no** | `data/tokenize.sbatch` + `data/build_blend.py` (README "Data"; ~3 node-hours per 0.5T tokens) |
| HF configs + tokenizers (no weights) | `/iopsstor/scratch/cscs/yqin/mbcscs/hf_home` | **no** | `./tools/prefetch_hf.sh` (login node; pins in `env/versions.env`) |
| Dataset index cache, code snapshots | `/iopsstor/scratch/cscs/yqin/mbcscs/{cache,code}` | **no** | rebuilt automatically by the first job |
| Run directories: checkpoints, `logs/train_time.jsonl`, network logs, TensorBoard | `/capstor/scratch/cscs/yqin/mbcscs/runs/<run name>` | **no** | rerun (commands in WORKLOG / below) |
| Slurm job logs (`logs/*.log`, git-ignored) | repo `logs/` | **no** | n/a. The key numbers are in WORKLOG and in `analysis/*/data` |

**Backup on the store (since 2026-11-04).** `tools/sync_to_store.sh` copies the project daily
(03:30, `scrontab`, `xfer` partition, account `d135`) to
`/capstor/store/cscs/userlab/d135/$USER/Megatron-Bridge-CSCS`, where nothing is cleaned up (~0.87 TB
of a 1 TB budget). It holds the repository, `analysis`, `hf_home`, the image, every run's logs,
network logs and TensorBoard/W&B files, and the latest checkpoint of the runs in `CKPT_RUNS`
(marked "store" below). Not copied: tokenized data, `cache`, `code`, other checkpoints. README
"Backup to the store" has the commands.

**Checkpoints that exist now** (none are irreplaceable):
- 35B-A3B Adam production run, iteration 1000 (`train-q35a3b-gbs512to2560-sl4096`, ~1.4 TB for 3
  kept on scratch). Store: iteration 1000 (503 GB).
- 35B Muon, 500 (`…-muon-max500`). Scratch only.
- 35B Muon ZeRO-1 + GDP2, 461 (`…-muon-zero1-gdp2-max500`). Scratch only.
- 9B Muon ZeRO-1 + GDP2, 500, and 9B Dion r=1/4 + GDP2, 500 (`train-q35-9b-…-max500`). Store.
- The seven 0.8B spectral-experiment runs (`train-q35-0.8b-…`; F at 278, the others at 500). Store.

The source parquet data is read from the Swiss AI mirror
`/capstor/store/cscs/swissai/infra01/datasets/nvidia` (`SOURCE_MIRROR` in `config.sh`). On another
account this path may not be readable. In that case download the Nemotron subsets listed in
`data/lightning35_sources.json` from Hugging Face. Nemotron-CC v2 and v2.1 are gated: accept their
licenses first.

## 3. Restart from zero (new account or cluster)

```bash
git clone --recursive git@github.com:qyy2003/Megatron-Bridge-CSCS.git && cd Megatron-Bridge-CSCS
cp config.sh.example config.sh   # set SBATCH_ACCOUNT, WANDB_API_KEY (+ WANDB_ENTITY), the storage paths
source config.sh
sbatch env/build_image.sbatch     # container (NeMo 26.08.01 + Alps network stack)
./tools/prefetch_hf.sh            # Qwen3.5 35B-A3B + dense configs/tokenizers (login node)
sbatch tools/test-infra.sbatch    # NCCL / inspector check, 2 nodes
sbatch data/tokenize.sbatch       # TARGET_TOKENS=45e9 gave the ~1T-token data used here
python3.11 data/build_blend.py --train-tokens 1e12
./launch.sh smoke                 # 2 nodes, debug partition, ~7 min: the whole pipeline
```

- **Never commit `config.sh`.** It is git-ignored and holds the W&B key, which generated job
  scripts never contain.
- **On another cluster:** account, partitions and the flaky-node list are Clariden-specific (README
  "Job lifecycle", `tools/flaky_nodes.sh`). Adapt `config.sh` and `env/` first.
- **Node count:** each model has an efficient size (§5).

## 4. Results so far (one line each; details in the reports)

**35B-A3B, 8 nodes, first 500 steps** (`analysis/2026-10-21-adam-muon-gdp2/REPORT.md`)
- Validation at step 500: Muon **2.536** vs Adam 2.820. Adam leads only in the first ~60 steps.
- Muon ZeRO-1 + GLOBAL_DP=2 trains like Muon.
- The cross-datacenter all-reduce costs ≤ 3.3% of a step.
- 93 min of stalls in one run came from the shared filesystem; a data-wait timer was added since.

**Dion for the cross-datacenter sync, 35B** (`analysis/2026-10-28-dion-xdc/REPORT.md`)
- Exact: weights identical across datacenters.
- Cross-datacenter bytes 3.0–4.8× lower at r=1/4 and 10–11× lower at r=1/16.
- Steps faster than Muon ZeRO-1.

**Dense models** (`analysis/2026-10-29-dense-parallelism/REPORT.md`)
- Best layouts: 0.8B and 2B at TP1 MBS 2; 4B at TP1 MBS 1; 9B at TP2 MBS 2 (or PP2 for Dion).
- The 248k-vocabulary logits limit the micro-batch size.
- 9B Dion r=1/4 vs Muon (GDP2, 4 nodes, 500 steps):

  | | Muon | Dion |
  |---|---|---|
  | Validation at step 500 | **2.617** | 2.641 |
  | MTP acceptance | 46.7% | 45.9% |
  | Cross-datacenter traffic | 1× | 2.3–2.4× lower |
  | Step time | 1× | 1.4% faster |

**Why Dion trails Muon: 0.8B spectral experiment** (`analysis/2026-10-30-spectral-weighting/REPORT.md`, WORKLOG §8)
- Seven 500-step runs with GLOBAL_DP=2, validation loss at step 500:

  | Run | Val 500 |
  |---|---|
  | Dion r=1 | **2.862** |
  | Muon | 2.924 |
  | Muon with s^0.5 | 2.986 |
  | Dion r=1/4 ×2 | 3.031 |
  | Dion r=1/4 | 3.089 |
  | Muon on the top 1/4 of directions only | 3.122 |

- Dion's gap is mostly the rank (0.169), then the step size (0.059).
- The weak singular directions matter after the first ~150 steps, although they hold only
  7–13% of the momentum's energy. Dropping them is ahead early and ~0.2 behind from step 350 on.
- Recommendation: Dion r=1/4 with `DION_SCALE=2` for the large runs, where the gap is smaller
  (9B: 0.024).

**Does Dion keep applying the same subspace? 0.8B turnover experiment**
(`analysis/2026-11-21-dion-turnover/REPORT.md`, WORKLOG §13)
- Yes, it is sticky: 95–98% of each step's subspace was applied in the step before. But only
  33–39% survives 25 steps, and the power iteration finds the best rank-r subspace (92–98%).
- More turnover at the same rank does not help: random 1/2 gives 3.041 vs 3.033. Draining costs
  momentum: +0.30 / +0.85.
- The limit is the rank. Rank 1/4 holds 0.53 of the buffer at step 500, and only 0.44–0.46 in the
  MLP.
- Next: a per-module rank (MLP 1/2, attention 1/8) and a run past warmup.
- The Daint rerun reproduced the October run C to 0.002.

**Coding Dion's cross-datacenter traffic like video: 0.8B trace, rounding and coder experiment**
(`analysis/2026-12-03-dion-codec/REPORT.md`, WORKLOG §14 and §14b)
- The loss does not see a rounding error of 7% of every column of the factors (+0.002 at step 500;
  reruns and a second model seed differ by 0.002–0.004); 14% costs 0.014, 29% costs 0.055. Only
  P = B_i Q needs the precision: R at 29% with P at 7% costs +0.006.
- The coder in the training loop (`DION_PREDICT=1`, patch `dion/0006`: prediction from the last
  step's decoded factors, rounded difference, drift rule; an emulation that measures the entropy of
  the symbols, no bit stream): **2.6 bits per value instead of bf16's 16 (6.1×) with both factors
  at 7%, validation 3.0314; 2.4 bits (6.6×) with R at 14%, validation 3.0351** (C′ 3.0325, C′ with
  another seed 3.0306).
- The trace analysis had said 0.7–1.8 bits. It used a step √2 coarser than the training runs (its
  7% is of the summed factor, theirs of each own factor), and its low end was a number of the
  first 90 steps: later at least a quarter of each B_i Q is this step's own gradient, which no
  receiver can predict.
- The datacenters' momenta drift apart: each factor is 3.3× its share of the sum after 250 steps
  without averaging. That does not change the loss at bf16 but costs ~1 bit per value for coarse
  codings.
- `DION_CONSENSUS=1` (patch `dion/0005`) removes the drift at no traffic and with the same update.
  Verified in training with the momenta averaged every 250 steps: ratio ≤ 1.02 instead of 3.5,
  validation 3.0314 (with 7% rounding 3.0324; C′ 3.0325). It needs the factors summed in fp32
  (`DION_COMM_DTYPE=fp32`).
- Next: coarser steps with the drift rule on (δ 0.35 for P; expected ~2 bits, loss untested),
  then 9B past warmup. Open: the prediction of B_i Q for attention QKV+gate is at times worse than
  none (REPORT §6).

## 5. Done: 0.8B subspace-turnover experiment (WORKLOG §13) and spectral experiment (WORKLOG §8)

The four turnover runs ran on 2026-11-21 (jobs 5415381, 5415382, 5415386, 5415387; 1.4 h each, no
stalls, 11.2 node-hours). Results are in §4 and the report. Commands:

```bash
source config.sh
COMMON="MODEL=0.8b MBS=2 GLOBAL_DP=2 MAX_STEPS=500 EVAL_INTERVAL=250 WALLTIME=02:30:00 MAX_RESUBMITS=0 OPTIMIZER=dion-zero1 DION_RANK_FRACTION=0.25 DION_SCALE=2 DION_SYNC_CHECK=100 DION_DIAG=25 EXP_SUFFIX=diag"
env $COMMON EXTRA="dist.distributed_timeout_minutes=90" ./launch.sh train 2 1T                   # C′ baseline
env $COMMON DION_RANDOM=0.5 EXTRA="dist.distributed_timeout_minutes=90" ./launch.sh train 2 1T   # random 1/2
env $COMMON DION_DRAIN=0.5 EXTRA="dist.distributed_timeout_minutes=90" ./launch.sh train 2 1T    # drain 0.5 (and 1.0)
```

The spectral experiment of October follows.

All seven runs ran on 2026-10-31 and 2026-11-01; results are in §4 and the report. D was rerun as
job 3812935. F (exact polar) stopped at step 278 by walltime. Its resume (3815609) was still queued
when the account expired and was cancelled, so F has only the step-250 validation.

Commands, for reproducing. Common setup for all seven: 2 nodes each, ~1.3 h without filesystem
stalls; add `EXTRA="dist.distributed_timeout_minutes=90"` against stalls.

```bash
source config.sh
COMMON="MODEL=0.8b MBS=2 GLOBAL_DP=2 MAX_STEPS=500 EVAL_INTERVAL=250 WALLTIME=03:00:00 MAX_RESUBMITS=0"
env $COMMON OPTIMIZER=muon-zero1 ./launch.sh train 2 1T                                       # A Muon (Newton-Schulz)    job 3797996
env $COMMON OPTIMIZER=dion-zero1 DION_RANK_FRACTION=0.25 DION_SYNC_CHECK=100 ./launch.sh train 2 1T   # G Dion r=1/4 (9B setting) 3797997
env $COMMON OPTIMIZER=dion-zero1 DION_RANK_FRACTION=1.0 DION_SYNC_CHECK=100 ./launch.sh train 2 1T    # B Dion full rank          3797998
env $COMMON OPTIMIZER=dion-zero1 DION_RANK_FRACTION=0.25 DION_SCALE=2 DION_SYNC_CHECK=100 ./launch.sh train 2 1T  # C Dion r=1/4, Muon's RMS 3797999
env $COMMON OPTIMIZER=muon-zero1 MUON_SPECTRAL=top:0.25 ./launch.sh train 2 1T                # D top-1/4 directions only  3798000
env $COMMON OPTIMIZER=muon-zero1 MUON_SPECTRAL=power:0.5 ./launch.sh train 2 1T               # E singular values ** 0.5   3798001
env $COMMON OPTIMIZER=muon-zero1 MUON_SPECTRAL=polar ./launch.sh train 2 1T                   # F exact polar (reference)  3798002
```

## 6. Open issues and known quirks

- **Muon ZeRO-1 + GLOBAL_DP: stage 1 sends ~2× the cross-datacenter bytes of stage 0.** Seen with
  35B and 9B. Pipeline stages after the first get a single gradient bucket; the cause of the 2× is
  not found. Dion does not show it.
- **Dion: the datacenters' momenta drift apart between two averagings** (they are averaged only
  when a checkpoint is saved; ratio 3.3 after 250 steps). Harmless for the loss at bf16;
  `DION_CONSENSUS=1 DION_COMM_DTYPE=fp32` removes it (§4).
- **Dion supports TP=1 only** (whole matrices per GPU). For 9B use PP 2.
- **The MTP loss's perplexity is not logged per step** (it is exp of W&B `mtp_1 loss`). The level-1
  timers reach W&B and TensorBoard only; console printing is suppressed by Bridge.
- **Stalls on the shared filesystem** (iopsstor) can cost tens of minutes.
  `time/data_wait_max_s` shows whether a rank waited for data. It caught every stall in the 0.8B
  runs: 50–123 min per run, up to 1,780 s in a single step on one rank. Fix it by staging the data
  off iopsstor.
- **9B at TP1 PP1 runs out of memory even on 8 nodes.** With GLOBAL_DP=2 the optimizer state is
  sharded over half as many GPUs: 9B needs ≥ 4 nodes (PP 2).
- **Flaky nodes:** on Clariden ~80 nodes kept dropping out. `tools/flaky_nodes.sh` reads the
  cluster's own node events and excludes them automatically; it works unchanged on Daint (25 nodes
  flagged on 2026-11-21). Clariden's normal partition capped all users together at 400 nodes. On
  Daint the four 2-node jobs started at once.
- **Harmless log noise:** `Failed to import Triton kernels ... triton_kernels.matmul_ogs` appears
  in every job (the image's Triton). It is not an error for this code.
- **Scratch cleanup:** files unused for 14 days on iopsstor and 30 days on capstor are deleted.

## 7. Code map

| File | Role |
|---|---|
| `launch.sh` | Every knob is documented in its header (MODEL, OPTIMIZER, GLOBAL_DP, DION_*, MUON_SPECTRAL, MAX_STEPS, FINAL_EVAL, PATCHES, NETLOG, …). Generates `logs/<job>.sbatch` from `train/job_body.sh`. `SUBMIT=0` writes the script without submitting |
| `train/job_body.sh` | Job lifecycle: code snapshot, container, restarts, resubmission, network monitors |
| `train/pretrain.py` | Recipe + profile + overrides. Callbacks: network/memory telemetry, batch-size steps, training time + perplexity, final-eval switch, data-wait timer, Dion subspace diagnostics (`--dion-diag-interval`), Dion trace windows (`--dion-trace`). Dense recipe wrapper `qwen35_text_dense:<size>` |
| `conf/qwen35_35b_a3b_gh200.yaml` | GH200 profile (also used for dense models) |
| `patches/{megatron-bridge,megatron-lm}` | Always-on patches |
| `patches/optional/` | Optional sets: `muon-zero1`, `dion`, `muon-spectral`; see `patches/optional/README.md` |
| `tools/` | Snapshot build, flaky-node list, HF prefetch, network summaries, `throughput_table.py` |
| `tests/` | Dion (incl. drain / random / diagnostics / trace / rounded factors / consensus / predictive coding; 61 checks) and Muon-spectral unit tests (`SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch`, 1 node; build a snapshot with `tools/build_code_snapshot.sh`) |
| `analysis/` | One folder per campaign: `REPORT.md`, `data/`, `figures/`, `scripts/` |
