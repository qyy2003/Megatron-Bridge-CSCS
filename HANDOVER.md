# Handover: state on 2026-12-10 and how to restart

This file gives a person or a coding agent everything needed to continue the project, also on a
new account or cluster. Read it first. Then use the other documents for detail.

**Current state (2026-12-10 07:25).**
- Jobs run on account **`d135`, vCluster Daint** (`SBATCH_ACCOUNT` in `config.sh`). The project
  `prep23` (Clariden) expired on 2026-11-01. Daint has the same GH200 nodes, image and file systems,
  and measured the same step times. Its `debug` partition allows 30 min, 10 nodes and one running
  job per user.
- GPU time on `d135` is rationed by the user in node-hours per day. Cost runs at nodes × WALLTIME
  (the worst case), and report the spend.
- **Read first: `analysis/OVERVIEW_2026-12-08_to_14.md`** (refreshed 2026-12-14 10:40; it supersedes the
  2026-12-10 state below). It covers all work since 2026-12-08, one entry per project: question, jobs, result,
  status and folder. It also has the node-hours (191.32 actual, nothing queued), the jobs since 2026-12-10 07:25,
  the open decisions and the known issues. Nothing since `69a1801` is committed.
- **Queued (all PENDING at 07:24), no job running:**
  - codec in-loop (WORKLOG §19): 5593873 (B:0.35, 888 → 1,000), 5593871 (E:0.71) and 5593872 (B:1.4 + EF), all
    0.8B from 5566130's step 500. 5592187 (B:0.35) stopped at step 887 at its exit timer because of data stalls.
    5593872 was killed at step 761 without a checkpoint (a worker had lowered its limit to 2:06 with scontrol); its
    continuation 5595680 was cancelled; a rerun of 501–1000 awaits the user's decision (§6, WORKLOG §19).
    Its preliminary training-loss gap to 5566130 is +0.015 at 851–887 and still growing.
  - 35B-A3B at GBS 4096, steps 1,501 → 1,600, K = 24, **with the grad-sync fix** (§20): control 5594474 (GBS 512,
    COMPLETED at 1,555, exit timer) and 8× batch 5594476 (COMPLETED 1,501–1,600), both analysed. The 8× batch moved the
    expert front to rank 1 (top four .95 .85 .80 .74) and the dense front to 50%. The matrix-by-matrix forecast held, the
    pooled one failed. The fix's own effect on the uphill shares is ≤ 0.02. README "Run: 35B-A3B at 8× batch" → "Results".
  - constant-LR continuations (§16): 5592285 (0.8B, 1,000 → 2,000; old code, PP=1, not affected by the bug)
    COMPLETED at step 1,566 (exit timer, iopsstor stalls); analysed in §20 / README "0.8B long horizon".
    9B 500 → 1,000 **with the fix**: load test 5594475 (debug, running since 09:30), then 5594477 (afterok). Snapshot
    `src-dfd2e0858f06` = `src-7b1b311112f7` + 0002, plus `checkpoint.fully_parallel_load=false`. **5592286 FAILED** at
    08:53 (1.18 node-h): CUDA OOM on the last stage in the first forward after loading checkpoint 500, with ~20 GiB
    left over from the load (WORKLOG §16 row). If 5594475 fails, 5594477 never starts: cancel it and diagnose the
    load memory.
- 2026-12-11: one-step lookahead, Adam vs Muon at 0.8B (WORKLOG §23c, `analysis/2026-12-11-adam-vs-muon-early/`
  README §9). 5607974 (Muon) and 5607975 (Adam) COMPLETED (1.37 node-h), all checks PASS; analysed in README §9.1.
  Adam's early lead is first order; it is not a curvature cost of Muon. Adam fits the top directions by ~20, then v
  shrinks its step. Muon fits them ~15 steps later and overtakes at 50. Checkpoints 10/25/60/100 are kept in the run
  dirs.
- 2026-12-15/16 (WORKLOG §27–28): `analysis/2026-12-15-adam-consistency/`: AdamW's gradient also reverses from ~step 57
  but does not bounce with period 2. `analysis/2026-12-15-codec-basis-predictor/` (2.13 node-h): no computable basis beats
  `cur`; EF is within ~30% of the filter floor; a 1.58× cap saves 12–17% bits for 29–37% more update error (needs in-loop).
- **Open decisions (user):**
  - MoE-aware Muon two-sided sign test with a control arm on the fixed base, ~30 node-h expected (§21);
  - stage-1 gradient-norm rerun with the fix, ~7 node-h;
  - codec next steps once the queued runs end;
  - three-part split stage 2, ~10 node-h;
  - milestone commit.
- **Known issues:**
  - the double grad sync on stages > 0 is a confound in all earlier GLOBAL_DP=2 + PP=2 runs (§6);
  - iopsstor data-loader stalls (§6);
  - thin 35B memory headroom: the GBS-4096 smoke had 0.01–0.22 GB free at K = 12.
- Done since 2026-12-08 (all in the overview):
  - ping-pong scaling 0.8B / 9B / 35B, with the 35B constant-LR test to 1,500 (§16);
  - boundary layer `bl:<k>` (§18); no lasting gain, so since 2026-12-10 in its own optional set
    `muon-boundary-layer` (added only by `bl:<k>`); `muon-spectral` is back to the monitor runs' version;
  - three-part split, stage 1;
  - codec bench (§19);
  - toy and `THEORY.md` Parts 1–4;
  - MoE noise: batch dial and 35B norms (§20);
  - MoE-aware Muon design (§21);
  - grad-sync base patch 0002;
  - W&B backfill, the W&B guard and `SRC_SNAPSHOT`.
- 2026-12-07: §15 measured how similar the gradient that Muon syncs between datacenters is across steps and
  datacenters, and which coding techniques pay (§4, `analysis/2026-12-07-muon-grad-video/REPORT.md`). It is written
  up but not committed.
- The one before (coding Dion's cross-datacenter traffic, §4 and
  `analysis/2026-12-03-dion-codec/REPORT.md`) is finished and written up. Commits `75872d2` and
  `69a1801`; the two coarser-step runs of 2026-12-06 (WORKLOG §14b, last rows) and their write-up
  are not committed yet. Nothing is pushed.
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
- **Don't hand-edit or hand-submit generated scripts.** The key reaches the job only through the environment `launch.sh` passes to sbatch. Pin old code with `SRC_SNAPSHOT=src-<hash>`. Scripts generated since 2026-12-09 fall back to `config.sh` (`WANDB_ON=1`). Recover unlogged runs with `tools/wandb_backfill.py` (WORKLOG §16).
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
- Coarser steps do not pay: P at 10% (δ 0.35) gives 2.2–2.3 bits but validation is 0.005 worse
  (3.0373, 3.0376) and the training loss 0.01–0.03 worse during the run. The operating point is
  P at 7% (δ 1/4), R at 7–14%.
- Next: 9B past warmup (does the 7% tolerance hold, and how large is the unpredictable part of
  B_i Q there?). Open: the prediction of B_i Q for attention QKV+gate is at times worse than
  none (REPORT §6).

**Muon's cross-datacenter gradient: similarity across steps and datacenters, coding bench**
(`analysis/2026-12-07-muon-grad-video/REPORT.md`, and `REPORT_OVERSHOOT.md` in the same folder for
the sign flip and the overshoot tests in full; WORKLOG §15; one 2,000-step 0.8B run with
`GRADSTAT=1`, job 5553596, validation 2.916 / 2.424 / 2.276 / 2.202 at 500 / 1,000 / 1,500 / 2,000)
- The two datacenters' gradients of the same step have cosine 0.20 in the first 10 steps, 0.91 for
  steps 51–500 and 0.78 for steps 1,001–2,000.
- From step 57 on the synced gradient is the previous step's with the opposite sign: cosine −0.80
  one step back, +0.71 two, +0.47 four, +0.09 eight. The momentum's energy is 0.3% of the
  gradient's.
- One singular direction per matrix holds 60–84% of the gradient's energy, flips sign in 99–100%
  of matrix-steps, and has nearly the same input-side vector in all 50 matrices that read the
  residual stream. The remainder is mostly fresh noise (cosine 0.31 across datacenters at the end).
  The flip does not come from the batch (two datacenters' batches one step apart give the same
  cosine) and is as strong at 14% of the peak learning rate as at the peak.
- Three 300-step runs from the step-1,000 checkpoint (jobs 5558939, 5558940, 5559069): Muon's step
  × 0.25 along the top 1% of the momentum's directions (`MUON_SPECTRAL=damp:0.01:0.25`, new mode
  of patch set `muon-spectral`) lowers validation by 0.013 at 1,100, 1,200 and 1,300; Muon's whole
  step × 0.5 (`optimizer.muon_extra_scale_factor=0.5`) by 0.038 / 0.036 / 0.033. In both the flip
  and half of the gradient norm disappear at once and return within 300 steps. The step-to-step
  alternation of the training loss is the same in all three runs: it comes from the order of the
  batches, not from the flip. A changed `LR=`
  cannot restart from a checkpoint (the optimizer state is keyed by the peak learning rate).
  A new run directory restarts from another run's checkpoint when it holds a copy of
  `iter_<N>`, `latest_train_state.pt` (= that checkpoint's `train_state.pt`),
  `latest_checkpointed_iteration.txt`, `layout` and `nodes`.
- Which directions hop, and a controller for it (night of 2026-12-07/08,
  `analysis/2026-12-07-muon-grad-video/REPORT_PINGPONG.md`). Per singular direction of Muon's
  step, the next gradient gives the slope after the step (`scripts/trace_rank.py` offline; mode
  `MUON_SPECTRAL=adapt:<gain>:<floor>` online). At step 1,000 nearly all directions land beyond
  their optimum (99–100% of the top 10%, 74% of the bottom half); at step 60 only the top 2–5%.
  Fixed shortenings from step 1,000 (validation against the control at 1,200): top 1% × 0.25
  −0.013, top 10% −0.026, top 25% −0.035, whole step × 0.5 −0.037, × 0.25 −0.041. Online control
  `adapt:0.05:0.1` from step 1,000: validation −0.049 at 1,300; training loss on the same batches
  −0.049 at 1,251–1,300, −0.026 at 1,901–2,000, −0.012 at 2,301–2,400: the lowest loss of all
  runs, but a lead that is being lost. In baseline steps ("head start") it peaks at 253 near step
  1,650 and is 186 at 2,150, because the controller keeps shortening the lower ranks (bottom
  half 0.26 at 2,400). Top 25% × 0.25 keeps a head start of about 143 steps to step 2,000; the
  half step falls from 134 to 99. Next step proposed in the report: control on the top quarter
  of the ranks only. **From step 0 the controller fails** (validation at 500: 3.146 against
  2.916). A restart of an `adapt` run also needs `logs/spectral_adapt/state_r*.pt` and
  `adapt_r*.csv` copied into the new run directory.
- **Validation losses compare only between runs with the same `train_iters` and the same
  evaluation history**: every evaluation reads the next 16 batches of the validation data, and the
  position is saved in the checkpoint (`train_state.consumed_valid_samples`). Runs restarted from
  the same checkpoint with the same `EVAL_INTERVAL` are comparable; a restarted run against the
  baseline at the same step is not (differences of about 0.005 from the slice alone). For
  restarted runs use the training loss on the same batches
  (`analysis/2026-12-07-muon-grad-video/scripts/headstart.py`). **Correction 2026-12-08**:
  `train_iters` (`MAX_STEPS`) sets the validation dataset's size, and with it the shuffle of each
  small per-source validation split: 0.8B runs with 1,000 and 2,000 iterations (5566130, 5553596)
  share only ~1,900 of the 8,192 samples of an evaluation, while their training batches are
  identical (`analysis/2026-12-08-pingpong-scaling/scripts/compare_dataset_samples.py`; expected
  scatter from that alone ≈ 0.01). The §15 restart comparisons used controls with the same
  `train_iters`; the from-step-0 controller (3.146 vs 2.916) does not, but its gap is far larger.
- **How the ping-pong spreads down the ranks, 0.8B / 9B / 35B-A3B** (2026-12-08, WORKLOG §16,
  `analysis/2026-12-08-pingpong-scaling/RUNS.md` and `data/`; jobs 5566130, 5567307, 5567432;
  measure-only `MUON_SPECTRAL=adapt:0:1`, stagger `MUON_ADAPT_EVERY` K = 1 / 4 / 24; 38.06
  node-hours of 47.08 worst case). All 500 compared steps are warmup (LR = 6e-7 × step in all
  three; `lr_warmup_steps` 256,000 samples applies, not `lr_warmup_iters` 100). The sign turn
  (the step went past the optimum) moves from rank 1 to the bottom half within the warmup in every
  model: smoothed onsets 53 → 112 (0.8B), 55 → 89 (9B), 51 → 133 (35B-A3B). Clean hopping
  (≥ 90% of directions uphill) spreads slower: front at step 490 50% (0.8B), 25% (9B), rank 1 only
  (35B-A3B); bottom-half uphill share at 490 0.84 / 0.69 / 0.50. In 35B-A3B the routed experts
  (98.7% of the directions) stay at rank 1, while GDN, attention and router matrices reach the
  5–25% bins (P2 holds below rank 1). On 0.8B the spread stops at the end of the warmup and the
  lower bins recede at constant LR to step 1,000. The monitor leaves training unchanged within
  run-to-run scale (block means of the training-loss difference ≤ 0.005 against same-layout
  October runs; two equivalent October 35B runs differ by up to 0.014). The 35B-A3B run left
  1.2 GB free on its fullest GPU (dropless MoE routing peaks).
- **Units correction (2026-12-08)**: the absolute slopes of `trace_progress.py` in the reports of
  2026-12-07 were 29–46 times too small (Muon's scale factor is sqrt(max(rows, columns)) of each
  orthogonalized part). Scripts, summaries and report tables are corrected; ratios and signs were
  never affected.
- Coding bench on 4 × 48 recorded steps (bits are real range-coder stream sizes): quantizer +
  entropy coder 1.9 bits per value instead of 16 at 29% error; sizes from the previous step's rows
  × columns −0.18; the momentum's singular basis −0.50 more (1.2 bits); the largest direction sent
  separately −0.35; prediction from the previous step −0.05; cosine transform +0.23; blocks no use.
- Muon's update reacts more to evenly spread coding error than to sampling noise of the same size.
  Error feedback, steps shaped by the momentum's singular values, or a fixed 2–4 bit quantizer on
  row × column scaled values keep the update error below that of dropping half of the batch.
- Next (not granted): runs with an emulated coder in the sync, 5 node-hours per 1,000 steps;
  candidates in the report's last table. The traces (394 GB) are on capstor scratch
  (`$MBCSCS_CAP/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000`) and
  are deleted 30 days after their last use.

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

- **Exit before the Slurm limit (2026-12-10, WORKLOG §19).** Train jobs now stop at the first step end after
  (Slurm end − `EXIT_MARGIN_MINS` [15]), read from squeue at every launch, not WALLTIME − k counted from Megatron's
  start (3–30 min late; 5593872 was killed without a checkpoint). Second net: `#SBATCH --signal=USR1@EXIT_SIGNAL_SECS`
  [600], forwarded by `train/rank_wrapper.sh` to the trainer (Megatron exit-signal handler: save and exit). Save and
  stop a running job by hand: `scancel --signal=USR1 <job>`. Older snapshots (`SRC_SNAPSHOT`) get neither.
  **Status: the deadline is proven** (5596507 saved iter 120 and exited 5 min before the limit). **The signal is not
  yet**: in 5596507 the forwarded USR1 reached the Python trainer but Bridge's flag was never set (no flag missing; most
  likely a C library took over or blocked the handler after Bridge's start). Fix (`src-71c408435ef1` on):
  `ExitSignalGuard` in `train/pretrain.py` re-installs a handler that sets Bridge's flag after every step and logs what
  replaced it; `rank_wrapper.sh` also appends to `$RUN_DIR/logs/exit-request-<job>.<restart>`, which the guard checks
  every step. Unit test `tests/test_exit_signal_guard.py` OK; job test 5597271 submitted (expected lines in WORKLOG §19).
  The codec CSV is flushed at exit (atexit). **Never `scontrol update TimeLimit` a job**: users can only
  lower a limit and cannot undo it (a worker cut 5593872 from 2:10 to 2:06 that way). Read limits with
  `squeue -j <id> -o '%l %e'`; `logs/<job>.sbatch` is rewritten by every launch with the same name, each job's own
  script is `logs/<job>-<id>.sbatch` (or `$RUN_DIR/logs/sbatch-<id>.sh`).

- **Double grad sync on stages > 0 (GLOBAL_DP=2 + PP ≥ 2), fixed by base patch
  `patches/megatron-lm/0002-ddp-instances-no-double-grad-sync.patch`** (user's decision of 2026-12-10, WORKLOG
  §20). Jobs submitted before it (35B 5593867, 9B 5592286 and their earlier segments) have the bug. Later segments
  of those series are not bit-comparable with the earlier ones, so new experiments need controls on the fixed
  base. Probably also the cause of the 2× bytes below (not checked). Effect on stage 1 (ordered-call formula, WORKLOG
  §20, test 5594028): 35B experts ×0.25 gradient and +25% noise variance, 35B dense +11%, 9B dense +19%. The old
  code's second scaling is also unordered with the first collectives (a race); it matters only in tiny buffers.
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
  runs: 50–123 min per run, up to 1,780 s in a single step on one rank. On 2026-12-10, codec run
  5592187 waited ~8 s per step for data on every rank from step ~550 on (14–16 s per step instead of 9.4)
  and stopped at its exit timer at step 887. Fix it by staging the data off iopsstor.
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
| `launch.sh` | Every knob is documented in its header (MODEL, OPTIMIZER, GLOBAL_DP, DION_*, MUON_SPECTRAL, GRADSTAT, GRADSTAT_TRACE, MAX_STEPS, FINAL_EVAL, PATCHES, NETLOG, …). Generates `logs/<job>.sbatch` from `train/job_body.sh`. `SUBMIT=0` writes the script without submitting |
| `train/job_body.sh` | Job lifecycle: code snapshot, container, restarts, resubmission, network monitors |
| `train/pretrain.py` | Recipe + profile + overrides. Callbacks: network/memory telemetry, batch-size steps, training time + perplexity, final-eval switch, data-wait timer, Dion subspace diagnostics (`--dion-diag-interval`), Dion trace windows (`--dion-trace`). Dense recipe wrapper `qwen35_text_dense:<size>` |
| `conf/qwen35_35b_a3b_gh200.yaml` | GH200 profile (also used for dense models) |
| `patches/{megatron-bridge,megatron-lm}` | Always-on patches |
| `patches/optional/` | Optional sets: `muon-zero1`, `dion`, `muon-spectral`, `muon-boundary-layer` (mode `bl` only, on top of `muon-spectral`; tests `tests/test_muon_boundary_layer.py`), `xdc-gradstat` (statistics and traces of the gradients Muon syncs, `GRADSTAT=1`); see `patches/optional/README.md` |
| `tools/` | Snapshot build, flaky-node list, HF prefetch, network summaries, `throughput_table.py` |
| `tests/` | Dion (incl. drain / random / diagnostics / trace / rounded factors / consensus / predictive coding; 61 checks) and Muon-spectral unit tests (`SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch`, 1 node; build a snapshot with `tools/build_code_snapshot.sh`); `test_xdc_gradstat.py` (gradient statistics of `GRADSTAT=1`, 55 checks: `TEST=tests/test_xdc_gradstat.py NPROC=1`) |
| `analysis/` | One folder per campaign: `REPORT.md`, `data/`, `figures/`, `scripts/` |
