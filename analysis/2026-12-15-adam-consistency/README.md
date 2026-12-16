# Does the period-2 gradient flip also happen under AdamW? (2026-12-15)

**Question (user).** Under Muon the 0.8B gradient starts bouncing with period 2 at about step 57: whole lag-1 goes from
+0.85 (step 48) to −0.80 (step 65), and cos(g, M) from 0.7 to 0 to −0.47
(`analysis/2026-12-14-signal-consistency/README.md` §1). Does the same happen under AdamW? Every earlier instrument
(xdc-gradstat, perbin) is Muon-only. This folder holds the AdamW counterpart: an opt-in recorder (`ADAMSTAT=1`,
`train/adamstat.py`) for the 0.8B AdamW run, steps 1–500, with the same batches and schedule as the Muon table
(GBS 512, LR warm-up over 500 steps to 3e-4).

Status (2026-12-15): **done.** Stage 1 (unit test, smoke) and stage 2 (job 5639391: 500 steps, every check PASSED)
are complete. Results are in §6, extra analyses in `data/extra.md`, and the history in WORKLOG §27.

**Answer.** Partly. Under AdamW the gradient also turns against the previous step, at about the same time as under
Muon: the 5-step mean of whole lag-1 is first negative at step 57 and stays negative from 60 (Muon: 53–60 by layer).
But AdamW **does not bounce with period 2**:
- lag 2 is negative or zero: signal −0.19 at 101–150, −0.05 at 401–500 (Muon +0.72 / +0.59);
- lags 4 and 8 are ≈ 0;
- the one-step reversal is about half as strong as Muon's: signal lag-1 −0.38 / −0.39 (Muon −0.74 / −0.84).

The sequence looks like a first difference (MA(1), θ ≈ 0.45), not like a bounce. The top singular component of G
carries 65–80% of the lag-1 inner product. This anti-correlation is what shrinks Adam's update: update RMS / lr falls
from 0.73 to 0.14.

## 0. Existing evidence (lookahead 5607974 / 5607975)

The one-step lookahead of 2026-12-11 (`analysis/2026-12-11-adam-vs-muon-early`, README §9) measured, at four steps S,
the LM loss along the real update of step S+1 at α = 0.5, 1, 2, 4: the first order (fo) and second order (so). For a
quadratic along the step, the gradient along the step after it, divided by the gradient along it before it, is
(fo + 2 so)/fo = **1 − 2 so/|fo|**: +1 = flat (no curvature), 0 = the step lands at the minimum along its direction,
−1 = it lands at the mirror point (a pure period-2 bounce), < −1 = beyond it. Rows: cand `real` (scope `all` =
the hidden matrices) and `real_all` (all parameters), α = 1. A′ = the first 128 sequences of the step's own batch,
B′ = those of the next batch (held out).

| S | AdamW, matrices, held-out B′ | AdamW, matrices, batch A′ | AdamW, all params, B′ | Muon, matrices, B′ | Muon, matrices, A′ | Muon, all params, B′ |
|---|---|---|---|---|---|---|
| 10 | +0.76 | +0.76 | +0.76 | +0.90 | +0.87 | +0.90 |
| 25 | +0.63 | +0.67 | +0.78 | +1.00 | +0.94 | +1.03 |
| 60 | +0.06 | −0.03 | +0.51 | +0.20 | +0.29 | +0.54 |
| 100 | −1.20 | −0.89 | −0.13 | −0.81 | −0.50 | −0.38 |

Recomputed with `scripts/after_before_lookahead.py` (stdlib; output `data/after_before_lookahead.md`, unrounded values
there) from `analysis/2026-12-11-adam-vs-muon-early/data/lookahead/all.csv`. **Every entry of the lead's table is
confirmed; no corrections.** The closest call is Muon matrices A′ at S = 100 (−0.4995 → −0.50).

Reading: on the hidden matrices AdamW's step moves from a 24% loss of slope (S = 10) to landing at the minimum along
the step (S = 60), and then overshoots it (S = 100). On the held-out batch it overshoots further than Muon's step
(−1.20 vs −0.81, i.e. beyond the mirror point). This is a whole-step quantity at four steps and one 128-sequence
batch each (noise ~0.005–0.01 in dB, README §9.1 there). It suggests a bounce under AdamW too, but it does not show
the per-step sign of ⟨G_t, G_{t−1}⟩. The recorder below measures that directly.

## 1. Design

**Parameter set.** The 2-D hidden matrices that Muon handles (2-D, not embedding / output: 101 at 0.8B: gdn_in 18,
gdn_out 18, fc1 24, fc2 24, attn_proj 6, attn_qkv 6, MTP 5), the selection of `train/lookahead.py`. One CSV row per
step and matrix (whole matrices, no QKV split), with `kind` (lookahead's: MTP matrices are `mtp`), `module`
(fc1 / fc2 / attn_qkv / … also for MTP), and `layer` (decoder index; MTP layer i → 24 + i).

**Where the numbers come from** (no change to Megatron; everything is wrapped or read at run time from `train/`):

| Symbol | What | Where |
|---|---|---|
| G_t | the reduced training gradient, **before clipping** | the bf16 gradient buffer at the end of step t. Each rank owns a ZeRO-1 shard of it. The optimizer clips its own fp32 copy (`shard_model_grad.float()` is a new tensor when the buffer is bf16), so the buffer stays unclipped. This is the point xdc-gradstat uses (its `g`, "before gradient clipping"), and its norm over all parameters is Bridge's grad norm |
| q_r | rank r's own gradient before the data-parallel reduction | copied from `param.main_grad` by a run-time wrapper of each bucket group's `start_grad_sync`. The wrapper runs before the reduce-scatter, and before the 1/R pre-scaling if there is any. With `average_in_collective` (the recipe), G = mean_r q_r. Per-token loss normalisation is refused |
| a, b | mean of q_r over ranks 0–1 and over ranks 2–3 (two "datacenters" of 2 ranks) | all-reduce of the q_r copies (fp32) inside each half |
| m_{t−1} | Adam's `exp_avg` before step t's update: it holds no noise of step t | copied at the step start (the `on_train_step_start` callback) |
| D_t | θ_{t+1} − θ_t on the fp32 main weights. It **includes the decoupled weight decay** −lr·wd·θ_t | main shards; θ_t copied at the step start |

**Columns** of `<run>/logs/adamstat/adamstat.csv` (float32 products, float64 sums, as gradstat's `_dot64`; gradstat's
names where the quantity is the same):

| Column | Definition |
|---|---|
| `gg` | \|G_t\|² |
| `qq`, `qg` | mean_r \|q_r\|², mean_r ⟨q_r, G_t⟩ (identity: qg = gg) |
| `aa`, `bb`, `ag`, `bg`, `ab` | \|a\|², \|b\|², ⟨a,G⟩, ⟨b,G⟩, ⟨a,b⟩ = ag + bg − (aa+bb)/2 (exact when G = (a+b)/2, checked) |
| `gg_l1`, `gg_l2`, `gg_l4`, `gg_l8` | ⟨G_t, G_{t−k}⟩ (a ring of bf16 copies of each rank's shard; nan before step k+1) |
| `mm`, `gm` | \|m_{t−1}\|², ⟨G_t, m_{t−1}⟩ |
| `dd`, `gd`, `gd_prev`, `gth` | \|D_t\|², ⟨G_t, D_t⟩ ("before"), ⟨G_t, D_{t−1}⟩ ("after" of the previous update), ⟨G_t, θ_t⟩ |
| `s1sq`, `ov1` | σ₁(G_t)² and (u₁,t·u₁,t−1)(v₁,t·v₁,t−1) (optional item 6, on by default: `ADAMSTAT_SVD=1`) |
| `lr`, `wd` | of the step (read at the step start) |

`steps.csv` (one line per step): lr, Adam's step count, LM loss, Bridge's grad norm, clip factor c, the whole-model
sums (`gg_all` over all parameters, `gg_mat`, `qq_mat`, `noise_mat`, `gl1_mat`, `gm_mat`, `mm_mat`, `gd_mat`,
`gdp_mat`, `dd_mat`), every check value, `svd_n`, the seconds the recorder added (`secs`) and the peak memory.

**Choices.**
- *ZeRO-1 kept* rather than `use_distributed_optimizer=false`. Training then runs exactly the reference's code path
  and optimizer numerics, and the losses can be compared with 5607975. The lags, the Adam state and the update are
  needed only as inner products, so each rank multiplies its own shard and the per-matrix sums are all-reduced.
  q_r needs whole matrices: after the step the reduced gradient is all-gathered in place in the gradient buffer, as
  `train/lookahead.py` does (the buffer is zeroed at the next step start).
- *Clipping.* G is pre-clip. Adam consumes c·G (c = min(1, 1/‖G‖); at 0.8B ‖G‖ ≈ 2.4 at the start, so c ≈ 0.42).
  `steps.csv` records c. All cosines are independent of c.
- *Weight decay.* D is the real step. The decay part of ⟨G_t, D_t⟩ is −lr·wd·`gth`. The decay part of "after" is
  −lr_t·wd·(gth_{t+1} − gd_prev_{t+1}), because θ_t = θ_{t+1} − D_t. Both are ~0.4% of the step at 0.8B.
- *Step 1 has lr = 0.* The warm-up is counted in samples of the final GBS, so lr_t = (t−1)·6e-7 up to step 501. This
  makes D_1 = 0, and the update check starts at step 2.
- *SVD (item 6).* σ₁² and the top singular vectors in float64 by block power iteration (8 vectors, 30 iterations on
  the smaller Gram matrix, normalised by \|G\|²; no global RNG, no TF32), Rayleigh–Ritz. Matrix j is done on rank
  j % 4. If it fails, it switches itself off (`svd_n` = 0); items 1–5 go on. `ov1` is sign-free, and −1 means that
  the top singular direction of G flipped sign between two steps.

## 2. Estimators (as the Muon README; R = 4 ranks)

- noise **N = tr Σ/B = (qq − gg)/(R − 1)**; \|g\|² = gg − N. From the halves: \|g\|² = ab, tr Σ/B = (aa + bb − 2ab)/4.
  r = N/\|g\|², noise share r/(1+r).
- whole lag-k = gg_lk / √(gg_t gg_{t−k}); signal lag-k = gg_lk / √(\|g\|²_t \|g\|²_{t−k}) (the batches are
  independent, so step t's noise drops out of ⟨G_t, G_{t−k}⟩). As for Muon, the signal lag includes the true
  gradient's response to step t−k's noise kick.
- momentum: cos(G_t, m_{t−1}) = gm/√(gg·mm), cos(g_t, m_{t−1}) = gm/√(\|g\|²·mm).
- river / hill / rest from signal lags 1 and 2 (river = (sl₁+sl₂)/2, hill = (sl₂−sl₁)/2, rest = 1 − sl₂).
- whole-step ping-pong: **after/before of step t = gd_prev[t+1] / gd[t]**. "after" is unbiased, because G_{t+1}'s
  noise is fresh. "before" also contains the step's own noise: D_t depends on G_t through m_t, where c·G_t has
  weight 1 − β₁ = 0.1 before the normalisation by √v. The update RMS / lr = √(dd/numel)/lr.

## 3. Checks

**In-run, every step.** A failure stops the run on all ranks: the decision is taken on all-reduced numbers.
- identity mean_r⟨q_r, G⟩ = \|G\|²: < 2e-3 summed over the matrices, < 5e-2 per matrix. bf16 ring rounding gives
  ~7e-6 (unit test); a wrong capture point or normalisation gives O(1);
- halves (ag + bg)/2 = gg, < 2e-3;
- the recorder's \|G\| over all parameters (owned shards, all-reduced) = Bridge's grad norm, < 1e-3 relative;
- the real update D_t against Adam's update recomputed from the state after the step,
  −lr(m̂/(√v̂ + ε) + wd·θ_t), using Adam's own step count: 1 − cos < 1e-3, \|ratio − 1\| < 1e-2 (skipped while
  lr = 0). At step 2 (lr 6e-7, θ ~ 0.02 in fp32) the unit test gives 1 − cos 7.6e-7;
- m_t − β₁m_{t−1} = (1 − β₁)·c·G_t: 1 − cos < 1e-3, \|ratio/c − 1\| < 1e-2. This proves that m was taken before the
  update, that G is the pre-clip gradient, and that the clip factor is right;
- each matrix's q_r was captured exactly once per step.

At setup the recorder runs a self-test (dot64, shard tracker, identities, SVD). At exit, every process checks that
each step it trained was recorded, and otherwise exits with code 3.

**Unit test** `tests/test_adamstat.py` (`tests/run_dion_tests.sbatch`, NPROC=1). It simulates 4 ZeRO-1 ranks with
the recorder's own functions; only the Megatron plumbing is left out.
- exact: every column against float64 sums of whole matrices over 12 AdamW steps with clipping and the warm-up;
- negative cases: m taken after the update, q_r mis-scaled, G clipped, a wrong lr: each must fail a check;
- bf16 rounding of the identity;
- statistics (river \|r\|² = 1 + period-2 hill \|w\|² = 0.5 + noise N = 2, 300 trials, \|z\| < 5 with the sd from
  the simulated scatter): N, \|g\|² from q_r and from the halves, the halves' noise, lags 1/2/4/8 (truth
  0.5 / 1.5 / 1.5 / 1.5);
- after/before on a quadratic: exact without noise, and −1 together with lag-1 cos −1 for ηh = 2. With noise,
  "after" is unbiased;
- SVD against the exact one, including ov1 = −1 for a negated matrix;
- the `start_grad_sync` wrapper with a fake bucket group.

## 4. Jobs

| Job | What | Status |
|---|---|---|
| 5639287 | unit test (debug, 0:10) | FAILED 0:49: 25/26 PASS; test bug in the negative case `q_scaled` (G derived from the scaled q), fixed |
| 5639294 | unit test rerun (debug, 0:05) | COMPLETED: ALL PASSED |
| 5639288 | smoke: 12 steps, 1 node, debug 0:20, `ADAMSTAT=1` (5607975's command without SAVE_STEPS / LOOKAHEAD) | COMPLETED 0:0 in 16:35, but **6 of 12 steps**: the exit deadline stopped it. Every check PASSED on the 6 steps (identity ≤ 5.9e-6, per matrix ≤ 3.0e-5; update cos 1.000000, ratio 1.00000; \|G\| vs Bridge ≤ 9e-8; svd 101/101). LM losses 1–6 = 5607975's to ≤ 3e-5. Recorder 0.16 s per step (0.36 s at step 1), max memory 52.9 GiB. Lag 8 not reached on real data (lag 4 only at step 5). The steps were slow on nid006559 (229 / 47 / 46 / 93 / 96 / 27 s vs 14.5 s), and so was the startup before the recorder exists; W&B's iteration time follows forward-backward, while all-grads-sync stays flat: attributed to the node or filesystem, **not proven**. The exit save left an 11 GB checkpoint `iter_0000006` in the smoke's run dir (kept, for the user's cleanup) |
| 5639391 | **stage 2**: 500 steps, 1 node, normal 2:40, `ADAMSTAT=1`, validation and one checkpoint at 500 | COMPLETED in 2:15:48 (20:58–23:14), nid005722. 500/500 steps recorded, every step's check PASSED (§6.1). Validation LM loss at 500: 3.3848 (Muon 5553596: 2.9161). Checkpoint `iter_0000500` (11 GB) in the run dir |

Smoke command:
`OPTIMIZER=adam MODEL=0.8b MBS=2 NETLOG=0 MAX_STEPS=12 EVAL_INTERVAL=1000 SAVE_INTERVAL=0 ADAMSTAT=1 PARTITION=debug
WALLTIME=00:20:00 EXIT_MARGIN_MINS=4 EXIT_SIGNAL_SECS=180 MAX_RESUBMITS=0 SBATCH_NO_REQUEUE=1 EXP_SUFFIX=adamstat-smoke
EXTRA="checkpoint.most_recent_k=-1 train.exit_duration_in_mins=0 dist.distributed_timeout_minutes=30" ./launch.sh train 1 1T`

**Stage 2 (job 5639391; log `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat-5639391.log`; run dir
`/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat`).** 1 node, normal
partition, walltime 2:40, validation and one checkpoint at 500. The in-loop validation fires at step 500 (FINAL_EVAL is 0
with MAX_STEPS, so it is not repeated). If the deadline cuts the run short, the per-step CSV and the exit checkpoint are
the result (no resubmits).
`OPTIMIZER=adam MODEL=0.8b MBS=2 NETLOG=0 MAX_STEPS=500 EVAL_INTERVAL=500 SAVE_INTERVAL=1000 SAVE_STEPS=500 ADAMSTAT=1
WALLTIME=02:40:00 EXIT_MARGIN_MINS=4 EXIT_SIGNAL_SECS=180 MAX_RESUBMITS=0 SBATCH_NO_REQUEUE=1 EXP_SUFFIX=adamstat
EXTRA="checkpoint.most_recent_k=-1 train.exit_duration_in_mins=0 dist.distributed_timeout_minutes=30" ./launch.sh train 1 1T`

- **Cost:** 2.67 node-h worst case.
- **Expected overhead:** ~0.1–0.3 s per step (~1–2% of 14.6 s). Per rank this is ~15 GB of memory traffic over the
  shards and q_r, a few thousand small kernels, a 1.5 GB in-node all-gather, a 2 GB pair all-reduce, and ~25 fp64
  Gram matrices for the SVD. The smoke's `secs` column measures it.
- **Walltime:** 500 × ~14.9 s ≈ 124 min, plus ~8 min startup, the eval at 500 and one save ≈ 136 min. That leaves
  ~24 min for data-loader stalls before the exit deadline (which saves and stops cleanly).
- **Memory:** +4.7 GB per GPU persistent (ring 2.1, θ / m / D 1.6, q 1.0 GB) and +2 GB at the step end, on 50 GB
  peak: ~55–57 GB of 96.
- **Output size:** 50,500 CSV rows (~20 MB).

## 5. Summary script

`scripts/adam_consistency.py` (stdlib, login node) reads `<run>/logs/adamstat/{adamstat,steps}.csv`, the job log(s),
Muon's `analysis/2026-12-14-signal-consistency/data/gradstat_blocks.csv` (label `gbs512` = 5553596; the CSV source of
its `gradstat_tables.md`, read instead of the md) and Muon's log 5553596. It writes `tables.md` with:
- a. the whole model per block of the Muon table (2–5 … 401–500): LR, r, noise share, cos(G,g), whole and signal
  lags 1/2/4/8, the s.e. of signal lag-1 (per-step scatter), signal lags 1/2 and r from the halves, cos(G,m) and
  cos(g,m), river / hill / rest of \|g\|² and of \|G\|², after/before, update RMS / lr, clip factor, and the
  rank-1 share and the σ₁²-weighted rank-1 signed overlap;
- b. the same per kind;
- c. per step 30–120 (whole lag-1, signal lag-1 and lag-2, cos(g,m), after/before, loss), and the flip: the first
  step ≥ 21 with a centred 5-step mean of whole lag-1 < 0, and the start of 10 consecutive such steps, for the
  whole model, per kind and per layer;
- d. AdamW vs Muon for the common blocks;
- e. LM / MTP losses at 50 … 500 and the validation loss at 500.

It also writes `blocks.csv`, `steps.csv` (every step, scope = all / kind / layer), `flip.csv` and `losses.csv`. It
warns when the identity Σqg/Σgg − 1 exceeds 1e-3 in a block, or when steps or matrices are missing.

Tested on the smoke's 6 steps: output in `data/smoke/`, no warnings. At steps 2–5 AdamW and Muon must agree, because
the weights have hardly moved, and they do: r 1.761 (halves 1.749) vs 1.781, whole lag-1 0.36 vs 0.36, cos(G,m) /
cos(g,m) 0.43 / 0.72 vs 0.43 / 0.71. This also cross-checks the 4-rank noise estimate against the 2-datacenter one.

Run on 5639391's output (the files in `data/` were written at 23:16 on 2026-12-15):

    cd analysis/2026-12-15-adam-consistency
    python3.11 scripts/adam_consistency.py \
        --dir /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat/logs/adamstat \
        --adam-log ../../logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat-5639391.log --out data

## 6. Results (job 5639391)

Sources:
- `data/tables.md`, `blocks.csv`, `steps.csv`, `flip.csv` and `losses.csv` from `scripts/adam_consistency.py`;
- `data/extra.md` and `extra_{a,b,c}.csv` from `scripts/adam_extra.py` (checks, a, b, c).

The Muon reference is 5553596, from `analysis/2026-12-14-signal-consistency`.

### 6.1 Data checks (all measured)

- **Completeness.**
  - `adamstat.csv` has 50,500 rows: steps 1–500 with no gap, 101 matrices at every step, the same matrix set throughout.
  - Empty cells appear only where they must: lag k at steps ≤ k, and gd_prev and ov1 at step 1.
  - The job log has 500 step lines, all PASS, and the line "complete: recorded 500 steps from step 1".
- **In-run checks, worst value over the 500 steps:**

  | check | worst | tolerance |
  |---|---|---|
  | \|G\| vs Bridge | 1.5e-7 | 1e-3 |
  | identity | 1.4e-5 (per matrix 1.8e-4) | 2e-3 (per matrix 5e-2) |
  | halves | 1.4e-5 | 2e-3 |
  | update 1 − cos | 4.0e-7 | 1e-3 |
  | update \|ratio − 1\| | 1.7e-6 | 1e-2 |
  | m 1 − cos | 6e-9 | 1e-3 |
  | m \|ratio/c − 1\| | 3.2e-7 | 1e-2 |

  - The SVD ran on 101 of 101 matrices at every step.
  - The recorder took 0.172 s per step on average (0.374 s at most). Peak memory was 52.9 GiB.
  - No step was skipped. 191 steps were clipped (c < 1); the first unclipped step is 103.
- **m reconstruction.** |m_t|² rebuilt from step t's (mm, gm, gg, c) matches the mm recorded at step t+1 to 5.8e-7.
  This is the input of a.
- **Losses vs the AdamW reference 5607975 (steps 1–102).** These are identical runs, so they should agree up to the
  repeat spread of 0.011–0.013, and they do:
  - LM loss: max |Δ| = 0.0112 (step 101). It is ≤ 2.5e-4 up to step 50; the first |Δ| above 1e-3 is at step 81.
  - MTP loss: max |Δ| = 0.0050.
- **r from 4 ranks vs r from the two halves.**
  - Whole model: they agree to 0.3% in every block from 101 on.
  - Kinds from 101 on: within 0.5%, except attention (qkv +4%, proj +1.6%, at r = 0.013–0.019) and MTP (+3%).
  - Before step 51 they differ by up to 14% (whole model, 31–40), and by up to 85% for attention at r = 0.01–0.04,
    where the noise is small.
  - Signal lags 1 and 2 from the halves match the 4-rank values to ≤ 0.003 from step 51 on.

### 6.2 Whole model per block

Notes on the columns:
- r is from the 4 ranks, with the halves value in brackets.
- after/before uses D_t, which includes weight decay (wd 0.033).
- Rank-1 share is of |G|² (σ₁(G_t)², noise included).
- Overlap is the σ₁²-weighted (u·u′)(v·v′).

| steps | LR | r (halves) | noise share | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 | river / hill / rest (\|g\|²) | cos(G,m) / cos(g,m) | after/before | upd RMS / lr | clip c | rank-1 share / overlap |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2–5 | 1.5e-06 | 1.763 (1.750) | 0.64 | 0.36 / 0.36 / 0.35 / – | 0.99 / 1.00 / 1.00 / – | 1.00 / 0.01 / -0.00 | 0.43 / 0.72 | 0.72 | 0.731 | 0.42 | 0.10 / 0.93 |
| 6–10 | 4.2e-06 | 1.902 (1.894) | 0.66 | 0.32 / 0.29 / 0.24 / 0.16 | 0.95 / 0.85 / 0.67 / 0.44 | 0.90 / -0.05 / 0.15 | 0.39 / 0.67 | 0.78 | 0.643 | 0.42 | 0.13 / 0.94 |
| 11–20 | 8.7e-06 | 0.656 (0.668) | 0.40 | 0.57 / 0.52 / 0.38 / 0.22 | 0.96 / 0.91 / 0.78 / 0.49 | 0.94 / -0.02 / 0.09 | 0.57 / 0.74 | 0.88 | 0.580 | 0.28 | 0.62 / 0.71 |
| 21–30 | 1.5e-05 | 0.068 (0.071) | 0.06 | 0.80 / 0.69 / 0.41 / 0.08 | 0.91 / 0.78 / 0.47 / 0.10 | 0.85 / -0.06 / 0.22 | 0.42 / 0.44 | 0.63 | 0.488 | 0.39 | 0.79 / 0.88 |
| 31–40 | 2.1e-05 | 0.085 (0.075) | 0.08 | 0.37 / 0.53 / 0.15 / -0.03 | 0.40 / 0.57 / 0.16 / -0.03 | 0.48 / 0.09 / 0.43 | 0.20 / 0.21 | 0.59 | 0.400 | 0.44 | 0.68 / 0.14 |
| 41–50 | 2.7e-05 | 0.173 (0.181) | 0.15 | 0.34 / 0.09 / -0.01 / 0.05 | 0.40 / 0.10 / -0.01 / 0.06 | 0.25 / -0.15 / 0.90 | 0.26 / 0.28 | 0.59 | 0.380 | 0.51 | 0.56 / 0.18 |
| 51–60 | 3.3e-05 | 0.234 (0.234) | 0.19 | 0.07 / 0.19 / -0.12 / -0.11 | 0.08 / 0.23 / -0.15 / -0.13 | 0.16 / 0.07 / 0.77 | 0.15 / 0.17 | 0.44 | 0.359 | 0.57 | 0.54 / -0.28 |
| 61–70 | 3.9e-05 | 0.091 (0.092) | 0.08 | -0.29 / -0.28 / -0.32 / 0.07 | -0.32 / -0.31 / -0.35 / 0.08 | -0.31 / 0.00 / 1.31 | -0.06 / -0.07 | 0.04 | 0.337 | 0.57 | 0.75 / -0.55 |
| 71–80 | 4.5e-05 | 0.240 (0.238) | 0.19 | -0.18 / -0.22 / -0.13 / -0.07 | -0.22 / -0.26 / -0.15 / -0.09 | -0.24 / -0.02 / 1.26 | 0.01 / 0.01 | 0.16 | 0.313 | 0.73 | 0.54 / -0.43 |
| 81–100 | 5.4e-05 | 0.084 (0.086) | 0.08 | -0.40 / -0.10 / 0.08 / -0.01 | -0.43 / -0.11 / 0.08 / -0.01 | -0.27 / 0.16 / 1.11 | -0.22 / -0.23 | -0.38 | 0.262 | 0.79 | 0.62 / -0.56 |
| 101–150 | 7.5e-05 | 0.070 (0.071) | 0.07 | -0.35 / -0.18 / -0.03 / 0.02 | -0.38 / -0.19 / -0.03 / 0.02 | -0.28 / 0.09 / 1.19 | -0.33 / -0.35 | -0.55 | 0.199 | 0.92 | 0.57 / -0.54 |
| 151–200 | 1.0e-04 | 0.085 (0.085) | 0.08 | -0.35 / -0.16 / 0.04 / 0.02 | -0.38 / -0.18 / 0.04 / 0.02 | -0.28 / 0.10 / 1.18 | -0.38 / -0.40 | -0.63 | 0.155 | 0.94 | 0.50 / -0.52 |
| 201–300 | 1.5e-04 | 0.112 (0.112) | 0.10 | -0.35 / -0.11 / 0.02 / 0.03 | -0.39 / -0.12 / 0.03 / 0.03 | -0.26 / 0.13 / 1.12 | -0.38 / -0.40 | -0.64 | 0.137 | 0.97 | 0.43 / -0.56 |
| 301–400 | 2.1e-04 | 0.134 (0.134) | 0.12 | -0.33 / -0.07 / 0.01 / 0.00 | -0.38 / -0.08 / 0.01 / 0.00 | -0.23 / 0.15 / 1.08 | -0.35 / -0.37 | -0.60 | 0.136 | 1.00 | 0.42 / -0.56 |
| 401–500 | 2.7e-04 | 0.178 (0.177) | 0.15 | -0.33 / -0.04 / -0.01 / -0.01 | -0.39 / -0.05 / -0.01 / -0.02 | -0.22 / 0.17 / 1.05 | -0.33 / -0.36 | -0.56 | 0.139 | 1.00 | 0.43 / -0.53 |

**Read the river / hill / rest columns with care.** That decomposition assumes a river (lags 1 and 2 positive), a
period-2 hill and white noise. After step 60 it does not fit AdamW: the river comes out negative and the rest above 1.
The "hill" of 0.09–0.17 is (sl2 − sl1)/2 > 0 only because lag 2 is less negative than lag 1. It is **not** a period-2
energy share.

### 6.3 AdamW vs Muon (5553596), whole model

| steps | r A / M | noise share A / M | whole lag 1 A / M | signal lag 1 A / M | signal lag 2 A / M | river / hill / rest A | river / hill / rest M | cos(g,m) A / cos(g,M) M |
|---|---|---|---|---|---|---|---|---|
| 21–30 | 0.068 / 0.504 | 0.06 / 0.34 | 0.80 / 0.60 | 0.91 / 0.95 | 0.78 / 0.97 | 0.85 / -0.06 / 0.22 | 0.96 / 0.01 / 0.03 | 0.44 / 0.82 |
| 31–40 | 0.085 / 0.126 | 0.08 / 0.11 | 0.37 / 0.87 | 0.40 / 0.99 | 0.57 / 0.98 | 0.48 / 0.09 / 0.43 | 0.98 / -0.01 / 0.02 | 0.21 / 0.84 |
| 41–50 | 0.173 / 0.103 | 0.15 / 0.09 | 0.34 / 0.84 | 0.40 / 0.92 | 0.10 / 0.88 | 0.25 / -0.15 / 0.90 | 0.90 / -0.02 / 0.12 | 0.28 / 0.39 |
| 51–60 | 0.234 / 0.110 | 0.19 / 0.10 | 0.07 / -0.09 | 0.08 / -0.10 | 0.23 / 0.76 | 0.16 / 0.07 / 0.77 | 0.33 / 0.43 / 0.24 | 0.17 / -0.00 |
| 61–70 | 0.091 / 0.032 | 0.08 / 0.03 | -0.29 / -0.78 | -0.32 / -0.81 | -0.31 / 0.86 | -0.31 / 0.00 / 1.31 | 0.03 / 0.83 / 0.14 | -0.07 / -0.04 |
| 71–80 | 0.240 / 0.017 | 0.19 / 0.02 | -0.18 / -0.86 | -0.22 / -0.88 | -0.26 / 0.79 | -0.24 / -0.02 / 1.26 | -0.05 / 0.83 / 0.21 | 0.01 / -0.05 |
| 81–100 | 0.084 / 0.018 | 0.08 / 0.02 | -0.40 / -0.79 | -0.43 / -0.80 | -0.11 / 0.70 | -0.27 / 0.16 / 1.11 | -0.05 / 0.75 / 0.30 | -0.23 / 0.03 |
| 101–150 | 0.070 / 0.034 | 0.07 / 0.03 | -0.35 / -0.72 | -0.38 / -0.74 | -0.19 / 0.72 | -0.28 / 0.09 / 1.19 | -0.01 / 0.73 / 0.28 | -0.35 / 0.12 |
| 151–200 | 0.085 / 0.064 | 0.08 / 0.06 | -0.35 / -0.79 | -0.38 / -0.84 | -0.18 / 0.61 | -0.28 / 0.10 / 1.18 | -0.12 / 0.72 / 0.39 | -0.40 / -0.29 |
| 201–300 | 0.112 / 0.057 | 0.10 / 0.05 | -0.35 / -0.79 | -0.39 / -0.83 | -0.12 / 0.57 | -0.26 / 0.13 / 1.12 | -0.13 / 0.70 / 0.43 | -0.40 / -0.43 |
| 301–400 | 0.134 / 0.050 | 0.12 / 0.05 | -0.33 / -0.80 | -0.38 / -0.84 | -0.08 / 0.58 | -0.23 / 0.15 / 1.08 | -0.13 / 0.71 / 0.42 | -0.37 / -0.47 |
| 401–500 | 0.178 / 0.054 | 0.15 / 0.05 | -0.33 / -0.79 | -0.39 / -0.84 | -0.05 / 0.59 | -0.22 / 0.17 / 1.05 | -0.12 / 0.71 / 0.41 | -0.36 / -0.49 |

**Before the onset (steps ≤ 50).**
- At steps 2–30 the signal is the same river in both runs (signal lag-1 0.91–0.99).
- AdamW loses its signal consistency earlier: signal lag-1 is already 0.40 at 31–50, while Muon stays at 0.92–0.99.

**After the onset (from step 61).**
- Both runs reverse the gradient from one step to the next, but AdamW does so at about half of Muon's strength.
- AdamW has no positive lag 2:
  - Muon: lag 2 is +0.57 to +0.86;
  - AdamW: lag 2 is −0.31 to −0.05, approaching 0 as training goes on.
- The noise share grows in AdamW (0.07 → 0.15 over 101–500) and stays at 0.03–0.06 in Muon.
- cos(g,m) settles at −0.36 to −0.40 in AdamW (b1 = 0.9) and −0.43 to −0.49 in Muon (momentum 0.95, from step 201).

### 6.4 Per kind (blocks 101–150 and 401–500)

Onset is the first step ≥ 21 at which the centred 5-step mean of whole lag-1 is < 0, and the start of 10 consecutive
such steps (`flip.csv`). Muon's values come from `gradstat_blocks.csv`.

| kind | steps | whole lag 1 A | signal lag 1 A / M | signal lag 2 A / M | "hill" (\|g\|²) A / M | noise share A / M | after/before A | upd RMS / lr A | onset A: first / sustained |
|---|---|---|---|---|---|---|---|---|---|
| gdn_in | 101–150 | -0.43 | -0.46 / -0.84 | -0.07 / 0.65 | 0.19 / 0.74 | 0.06 / 0.04 | -0.39 | 0.214 | 61 / 63 |
|  | 401–500 | -0.40 | -0.44 / -0.78 | -0.05 / 0.49 | 0.19 / 0.63 | 0.09 / 0.09 | -0.52 | 0.157 |  |
| gdn_out | 101–150 | -0.25 | -0.30 / -0.83 | -0.21 / 0.66 | 0.05 / 0.75 | 0.18 / 0.11 | -0.28 | 0.228 | 64 / 80 |
|  | 401–500 | -0.25 | -0.32 / -0.73 | -0.09 / 0.49 | 0.11 / 0.61 | 0.21 / 0.08 | -0.44 | 0.153 |  |
| fc1 | 101–150 | -0.36 | -0.38 / -0.87 | -0.20 / 0.68 | 0.09 / 0.78 | 0.05 / 0.03 | -0.66 | 0.153 | 57 / 60 |
|  | 401–500 | -0.39 | -0.44 / -0.83 | -0.03 / 0.58 | 0.20 / 0.71 | 0.10 / 0.09 | -0.68 | 0.120 |  |
| fc2 | 101–150 | -0.34 | -0.36 / -0.88 | -0.22 / 0.70 | 0.07 / 0.79 | 0.05 / 0.03 | -0.63 | 0.161 | 57 / 63 |
|  | 401–500 | -0.27 | -0.34 / -0.86 | -0.07 / 0.61 | 0.13 / 0.74 | 0.21 / 0.05 | -0.51 | 0.139 |  |
| attn_qkv | 101–150 | -0.44 | -0.45 / -0.89 | -0.18 / 0.72 | 0.13 / 0.80 | 0.01 / 0.01 | -0.69 | 0.181 | 46 / 53 |
|  | 401–500 | -0.56 | -0.56 / -0.88 | 0.05 / 0.65 | 0.31 / 0.77 | 0.01 / 0.02 | -0.81 | 0.133 |  |
| attn_proj | 101–150 | -0.45 | -0.46 / -0.89 | -0.14 / 0.71 | 0.16 / 0.80 | 0.01 / 0.01 | -0.79 | 0.138 | 37 / 53 |
|  | 401–500 | -0.28 | -0.31 / -0.84 | -0.10 / 0.61 | 0.11 / 0.72 | 0.09 / 0.02 | -0.56 | 0.135 |  |
| mtp | 101–150 | 0.06 | 0.06 / 0.99 | -0.26 / 0.99 | -0.16 / 0.00 | 0.02 / 0.00 | 0.36 | 0.435 | 105 / 161 |
|  | 401–500 | -0.34 | -0.35 / -0.86 | -0.25 / 0.67 | 0.05 / 0.76 | 0.02 / 0.03 | -0.77 | 0.127 |  |

**Every kind behaves the same way.**
- From 101 on, every decoder kind reverses at about half of Muon's strength: signal lag-1 −0.30 to −0.56 (Muon −0.73
  to −0.89).
- Lag 2 is ≤ 0.05 everywhere (Muon +0.49 to +0.72).
- attn_qkv comes closest to Muon: lag-1 −0.56 and lag-2 +0.05 at 401–500. Its lag-1 is past the MA(1) bound of −0.5,
  so it is the only kind with a trace of a bounce.
- gdn_out and fc2 reverse least: whole lag-1 −0.25 to −0.27 at 401–500, where they also have the largest noise share
  (0.21).

**Onset by kind.**
- The two attention kinds settle first (sustained from 53).
- fc1 follows at 60, then fc2 and gdn_in at 63, gdn_out at 80 and MTP at 161.
- Muon: every kind flips at about 60 except MTP, which flips at 151–200.
- Attention's "first" values (37 and 46) are a transient (§6.5).
- AdamW's MTP turns earlier than Muon's: it hovers around 0 from 105 and is sustained from 161, against Muon's
  178 / 184.

### 6.5 Onset: per step (30–120) and per layer

**Whole model, per step** (`data/steps.csv`; s5 = centred 5-step mean).
- **Steps 30–35: river.** Whole lag-1 is 0.86–0.89 at 30–33 (s5 +0.83 at 32).
- **Steps 36–40: a first, transient dip.**
  - Per-step lag-1 is −0.04 to +0.10 at 37–39, but lag 2 stays at 0.74–0.83 (38–39). The rank-1 overlap turns
    negative at 37–38 (−0.29 / −0.34).
  - s5 falls only to +0.24 for the whole model. For attention it reaches −0.11 (attn_proj, 38–40) and +0.01 (qkv).
  - This dip is where attention's "first negative" steps 37 / 46 and layer 3's step 36 come from. It recovers to
    +0.25 by step 50.
- **Steps 54–62: lag-1 hovers around 0.** Per step it swings between −0.59 and +0.47 (55: −0.33, 57: +0.47, 59: −0.31,
  60: +0.29, 62: −0.59). s5 is between −0.06 and +0.16 at 54–59 (first negative at 57), and negative from 60 on
  (−0.05, −0.18, −0.01, −0.16).
- **From 63–64: clearly negative** (s5 −0.32 at 64).
  - Per step, 56 of 60 steps in 61–120 are negative, and 374 of 380 steps in 121–500.
  - The size varies widely: −0.6 to −0.7 at 62, 66, 84, 90 and 111, but ≈ 0 at 72, 78 and 81.
- **after/before** per step first turns negative at 61. It is negative at 6 of 26 steps in 55–80, 39 of 40 in 81–120
  and all steps from 121.
- **Muon's flip is abrupt by comparison:** +0.85 (48), +0.11 (56), −0.11 (57), then −0.78 at 61–70, within about
  8 steps.

**The strong-reversal steps are the clean, rank-1 steps** (measured correlation over steps):

| | 61–120 | 121–300 | 301–500 |
|---|---|---|---|
| corr(whole lag-1, log r) | +0.51 | +0.66 | +0.67 |
| corr(whole lag-1, rank-1 share) | −0.36 | −0.61 | −0.74 |

**Per layer** (AdamW whole lag-1 s5, first / sustained, from `flip.csv`; Muon from
`analysis/2026-12-14-signal-consistency/data/layer_flip.csv`, slot "all", where first = sustained):

| layers | AdamW first / sustained | Muon |
|---|---|---|
| 3, 7 (attention) | 36, 37 / 53, 53 | 53, 55 |
| 4 | 37 / 60 | 55 |
| 2, 5, 6, 8–11 (11 = attention) | 54–56 / 60 (layer 2: 63) | 55–56 |
| 12–21 (15, 19 = attention) | 60–64 / 63–64 | 57–58 |
| 22, 23 (23 = attention) | 67, 65 / 67 | 59 |
| 1 | 61 / 78 | 56 |
| 0 | 82 / 82 | 60 |
| 24 (MTP) | 105 / 161 | 178 / 184 |

**The depth wave has the same shape in both runs**:
- it starts at layer 3 (attention) at 53;
- it runs from the shallow-middle layers to the deep ones;
- layers 0–1 come last among the decoder layers;
- MTP comes after all of them.

Two differences:
- AdamW's wave is spread twice as wide: 53 → 67 over layers 2–23, against 53 → 59 for Muon.
- Layers 0–1 lag much more under AdamW: 78–82, against 56–60.

### 6.6 Losses

| step | LM loss A / M | MTP loss A / M |
|---|---|---|
| 50 | 9.621 / 9.597 | 10.531 / 12.258 |
| 100 | 7.001 / 6.912 | 7.815 / 9.987 |
| 200 | 5.389 / 4.840 | 6.100 / 5.828 |
| 300 | 4.469 / 3.692 | 5.265 / 4.564 |
| 400 | 3.734 / 3.122 | 4.729 / 3.611 |
| 500 | 3.344 / 2.884 | 4.369 / 3.256 |
| validation 500 | **3.3848 / 2.9161** | |

**LM loss.** AdamW falls behind after the onset. The gap grows from 0.09 at step 100 to 0.78 at step 300, then
shrinks to 0.46 at step 500 (0.47 on validation).

**MTP loss.** AdamW is ahead at 50–100, the steps where Muon's MTP layer is still a river (Muon MTP onset is 178), and
behind from 200 on.

### 6.7 Extra analyses (`data/extra.md`)

**a. Update size vs the lag structure (b1 = 0.9, b2 = 0.95).**

Theory. For a stationary sequence with lag correlations ρ_k,

  |m|² / E|cG|² = F = (1−b1)/(1+b1) · B,  where B = 1 + 2 Σ_k b1^k ρ_k,

so Adam's update RMS is about sqrt(F). White noise (B = 1) gives 0.229.

How each column is computed:
- **B_lag** uses the measured whole lags 1, 2, 4 and 8, plus:
  - ρ3 = (ρ2 + ρ4)/2;
  - ρ5–ρ7 linear between ρ4 and ρ8;
  - ρ_k = 0 for k > 8, with ρ_k = ρ8 for all k > 8 in brackets.
- **B_gm** measures Σ_k b1^k ρ_k over all lags at once, from the recorded ⟨G_t, m_{t−1}⟩.
- **P_lag,n** adds the finite history and Adam's bias correction (it equals 1 at t = 1).
- **F_n / E** compares the predicted raw |m_t|² / Ḡ_t with the measured one. E is exact from the recorded (mm, gm, gg, c),
  and Ḡ is the b1²-weighted |cG|². This tests the EMA part alone.
- **M** is the matrix-level |m̂| / sqrt(Σv̂). It is exact, with Σv̂ rebuilt from the recorded sums.
- **U** is the measured update RMS / lr, per coordinate.

| steps | whole lag 1/2/4/8 | B_lag (tail) | B_gm | P_lag,n | P_gm | F_n / E | M | U | U/M |
|---|---|---|---|---|---|---|---|---|---|
| 2–5 | .36/.36/.35/– | 4.61 (7.30) | – | 0.752 | – | .0525 / .0526 | 0.850 | 0.731 | 0.86 |
| 11–20 | .57/.52/.38/.22 | 5.18 (6.87) | – | 0.629 | – | .248 / .218 | 0.731 | 0.580 | 0.79 |
| 21–30 | .80/.69/.41/.08 | 5.76 (6.36) | 7.67 | 0.590 | 0.635 | .300 / .361 | 0.628 | 0.488 | 0.78 |
| 41–50 | .34/.09/−.01/.05 | 1.91 (2.31) | 3.12 | 0.320 | 0.405 | .100 / .165 | 0.380 | 0.380 | 1.00 |
| 61–70 | −.29/−.28/−.32/.07 | **−1.18** (−0.60) | 0.77 | – | 0.201 | <0 / .059 | 0.264 | 0.337 | 1.28 |
| 81–100 | −.40/−.10/.08/−.01 | 0.31 (0.25) | 0.41 | 0.127 | 0.147 | .016 / .025 | 0.184 | 0.262 | 1.42 |
| 101–150 | −.35/−.18/−.03/.02 | **−0.11** (0.06) | 0.27 | – | 0.120 | <0 / .015 | 0.143 | 0.199 | 1.39 |
| 151–200 | −.35/−.16/.04/.02 | 0.18 (0.31) | 0.23 | 0.098 | 0.111 | .0096 / .0125 | 0.113 | 0.155 | 1.37 |
| 201–300 | −.35/−.11/.02/.03 | 0.27 (0.48) | 0.24 | 0.119 | 0.112 | .0142 / .0125 | 0.106 | 0.137 | 1.30 |
| 301–400 | −.33/−.07/.01/.00 | 0.29 (0.31) | 0.26 | 0.124 | 0.117 | .0153 / .0135 | 0.109 | 0.136 | 1.25 |
| 401–500 | −.33/−.04/−.01/−.01 | 0.23 (0.13) | 0.27 | 0.111 | 0.120 | .0122 / .0145 | 0.113 | 0.139 | 1.22 |

(P_gm is a stationary formula and is left out before step 21, since b1^20 = 0.12. Per-kind rows are in
`data/extra.md`.)

What the table shows:
1. **B collapses.** The anti-correlated lags bring B from 5–8 (steps 11–30, positively correlated) down to 0.23–0.27
   (101–500).
   - Measured from ⟨G, m⟩, |m̂|/√v̂ falls to 0.11–0.12: half the white-noise value.
   - The matrix-level M matches P_gm to within 7% from step 151 on (0.106–0.113 vs 0.111–0.120), and to within 25%
     at 61–150.
2. **The EMA part holds.** E vs F_n agree to within 16% at 201–500 (30% at 151–200).
3. **The interpolated lags 1/2/4/8 are ill-conditioned.** B is a small difference (0.2–0.3) of O(1) terms.
   - It comes out negative at 61–80 and 101–150, which is impossible: the unmeasured lags 3 and 5–7 must be less
     negative than the interpolation.
   - Its P_lag lands within 6–12% of P_gm only at 151–500.
   - The first reading's lag-1/2 truncation gives 0.06–0.13: 0.13 only at 401–500 with whole lags, and 0.06–0.10 at
     101–300.
4. **The per-coordinate RMS adds a factor.** U is 1.22–1.48 × M after step 61, and 0.78–0.89 × M before step 41.
   - By kind: attn_qkv has the largest factor (1.57–1.77), while gdn_out, fc2 and attn_proj are at 1.06–1.10
     (401–500).
   - Inferred, not tested: after the onset, the cancellation in m is concentrated in the high-energy coordinates,
     consistent with c.

What the prediction ignores, with sizes:
- **Bias correction:** ≤ 1.00003 for m and ≤ 1.006 for v at t ≥ 100. It is in P_n and M.
- **Per-coordinate v with b2 = 0.95:** the matrix-level part is in M; the rest is U/M.
- **eps = 1e-8:** small against √v̂ ~ |G|/√numel ~ 3e-5 (estimate).
- **Weight decay:** the decoupled lr · 0.033 · θ, with θ RMS ≈ 0.02 assumed (not recorded), is ~7e-4 against 0.14,
  i.e. < 0.01% of U² (estimate).
- **Non-stationarity:** largest at 61–100, where E and F_gm = (1−b1)/(1+b1) · B_gm differ by up to 1.4×.
- **RMS of the ratio is not the ratio of norms:** RMS_i(m_i/√v_i) ≠ |m|/√Σv. This is U/M.

**Verdict a: mostly yes.**
- The lag structure explains the shrink of the matrix-level ratio, from 0.85 (2–5) to 0.11 (151–500): to within 25% in
  every block (P_lag,n before 51, P_gm after), and within 7% from step 151.
- The predicted 0.75 → 0.11–0.12 against the measured U of 0.73 → 0.136–0.139 leaves a 15–20% gap at the end. That gap
  is the per-coordinate factor U/M of 1.22–1.30, which the prediction does not contain.
- Only the all-lag measurement (B_gm) is reliable. The interpolated four lags are not.

**b. MA(1) or period-2 bounce?**

Signal lags 1/2/4/8 from step 101, compared with two models:
- **MA(1):** lag 1 = −θ/(1+θ²), zero beyond.
- **Fastest-decaying bounce:** AR(1) with φ = lag 1, so ρ_k = φ^k. Muon decays more slowly than this.

The distance is the RMS over lags 2, 4 and 8.

| scope | steps | AdamW signal lag 1/2/4/8 | θ MA(1) | bounce lag 2/4/8 | Muon signal lag 1/2/4/8 | distance MA(1) / bounce |
|---|---|---|---|---|---|---|
| all | 101–150 | −.38/−.19/−.03/.02 | 0.45 | .14/.02/.00 | −.74/.72/.32/.07 | 0.11 / 0.20 |
| all | 401–500 | −.39/−.05/−.01/−.02 | 0.48 | .15/.02/.00 | −.84/.59/.13/.01 | 0.03 / 0.12 |
| gdn_in | 401–500 | −.44/−.05/−.02/−.02 | 0.59 | .19/.04/.00 | −.78/.49/.15/−.04 | 0.03 / 0.14 |
| gdn_out | 401–500 | −.32/−.09/−.02/−.02 | 0.36 | .10/.01/.00 | −.73/.49/.08/.00 | 0.05 / 0.11 |
| fc1 | 401–500 | −.44/−.03/−.01/−.01 | 0.58 | .19/.04/.00 | −.83/.58/.10/.01 | 0.02 / 0.13 |
| fc2 | 401–500 | −.34/−.07/−.02/−.02 | 0.39 | .11/.01/.00 | −.86/.61/.11/.02 | 0.04 / 0.11 |
| attn_qkv | 401–500 | −.56/.05/−.01/−.01 | – (\|ρ1\| > ½) | .32/.10/.01 | −.88/.65/.17/.00 | 0.03 / 0.17 |
| attn_proj | 401–500 | −.31/−.10/−.01/−.01 | 0.35 | .10/.01/.00 | −.84/.61/.11/.00 | 0.06 / 0.11 |
| mtp | 401–500 | −.35/−.25/.03/.04 | 0.40 | .12/.01/.00 | −.86/.67/.26/.12 | 0.15 / 0.22 |

The 101–150 rows of every kind are in `data/extra.md`: all are closer to MA(1). MTP at 101–150 is a tie (0.17 / 0.17)
because it sits at its onset.

**Verdict b.** In every kind and both windows, AdamW's gradient is MA(1)-like (a one-step reversal, θ ≈ 0.35–0.6), not
a period-2 bounce.
- Lag 2 is ≤ 0, where a bounce needs at least ρ1² ≈ +0.15 and Muon has +0.5 to +0.7. Lags 4 and 8 are ≈ 0.
- At 101–150 there is an extra negative lag 2 (−0.19): the reversal is spread over two steps.
- MTP keeps lag 2 at −0.25 even at 401–500.

**c. Rank-1 component of G_t.**

Definitions:
- **share** = σ₁²/|G|².
- **rank-1 lag 1** = Σσ₁σ₁′ov / sqrt(Σσ₁² Σσ₁′²), where σ₁σ₁′ov = ⟨R1_t, R1_{t−1}⟩ exactly.
- **part** = Σσ₁σ₁′ov / Σ⟨G_t, G_{t−1}⟩.
- **rest lag 1** = everything else, including the cross terms.

| scope | steps | share | overlap | rank-1 lag 1 | whole lag 1 | part of ⟨G_t,G_{t−1}⟩ | rest lag 1 |
|---|---|---|---|---|---|---|---|
| all | 61–70 | 0.75 | −0.55 | −0.44 | −0.29 | 1.13 | +0.15 |
| all | 81–100 | 0.62 | −0.56 | −0.52 | −0.40 | 0.80 | −0.21 |
| all | 101–150 | 0.57 | −0.54 | −0.47 | −0.35 | 0.77 | −0.19 |
| all | 201–300 | 0.43 | −0.56 | −0.52 | −0.35 | 0.65 | −0.22 |
| all | 401–500 | 0.43 | −0.53 | −0.51 | −0.33 | 0.66 | −0.19 |
| gdn_in / gdn_out | 401–500 | 0.55 / 0.37 | −0.48 / −0.47 | −0.46 / −0.45 | −0.40 / −0.25 | 0.64 / 0.67 | −0.32 / −0.13 |
| fc1 / fc2 | 401–500 | 0.36 / 0.27 | −0.48 / −0.53 | −0.47 / −0.52 | −0.39 / −0.27 | 0.44 / 0.53 | −0.34 / −0.17 |
| attn_qkv / attn_proj | 401–500 | 0.81 / 0.51 | −0.61 / −0.39 | −0.60 / −0.39 | −0.56 / −0.28 | 0.87 / 0.70 | −0.39 / −0.17 |
| mtp | 401–500 | 0.77 | −0.44 | −0.41 | −0.34 | 0.92 | −0.12 |

**Verdict c.** The top singular component carries most of the reversal, but not all of it.
- From step 81 it holds 42–62% of |G|². Its lag-1 cosine is −0.47 to −0.53, and its rank-1 × rank-1 term is 65–80% of
  ⟨G_t, G_{t−1}⟩.
- The rest also reverses, but weakly: lag-1 −0.19 to −0.22.
- By kind at 401–500, rank 1 carries 44% (fc1) to 92% (MTP) of the lag-1 inner product.
- At 61–80 the rank-1 term exceeds the whole (part > 1): the rest is still positively correlated there.

**Comparison with Muon** (§5 of the Muon README). There rank 1 holds 45–71% of the signal energy, and its signal lag-1
is −0.97 at 450–497, with every bin ≤ −0.93. Muon's whole spectrum hops in lock-step; AdamW's top direction reverses at
half strength and the bulk barely does. The comparison is not like-for-like:
- AdamW: σ₁ of G_t itself, noise included, in a basis that changes every step;
- Muon: a fixed basis (the previous update N_{t−1}) and the signal |g|².

### 6.8 Measured vs inferred

**Measured** (exact sums of the recorded tensors, verified by the checks in §6.1):
- the inner products of G at lags 1, 2, 4 and 8, |q_r|², the halves;
- ⟨G, m⟩, |m|², ⟨G, D⟩ and |D|²;
- σ₁ and the rank-1 overlap;
- the losses;
- Σv̂ rebuilt exactly from them.

**Estimated** (unbiased in expectation but noisy; the s.e. of signal lag-1 per block is 0.012–0.022 from 101):
- |g|², N and r;
- signal lags and cos(g, m);
- river / hill / rest, which is a three-component model that does not fit AdamW after the onset (§6.2).

**Inferred** (not tested directly):
- "MA(1)-like", from four lags rather than a fit of the full autocorrelation;
- "the reversal sits in rank 1", from the top pairs of consecutive G, which may rotate;
- "the lag structure explains the update shrink", from a stationary EMA model, checked against the measured M and U;
- the reading of U/M.

### 6.9 Caveats

- **"before" is biased.** after/before = ⟨G_{t+1}, D_t⟩ / ⟨G_t, D_t⟩. D_t is built from G_t, so "before" contains step
  t's own noise. That inflates |before| and biases the ratio towards 0. D_t also includes weight decay.
- **The signal estimators differ.** AdamW's |g|² comes from 4 ranks (|G|² − N); Muon's from 2 datacenter halves
  (⟨a, b⟩).
  - AdamW's own halves agree from step 51 on: r within 2% (0.3% from 101) for the whole model, signal lags within
    0.003.
  - Before step 51, and for attention, where r is about 0.01, they differ by up to 14% and 85%.
- **One seed, one run, 500 steps, 0.8B only.** Nothing here says how this scales to 9B or 35B, or to constant LR.
- **The Muon reference ran with GLOBAL_DP=2 on 2 nodes; AdamW ran on 1 node with 4 ranks.** Global batch (512) and
  schedule are the same.
  - Muon's momentum is 0.95 (cos(g, M)); AdamW's is b1 = 0.9 (cos(g, m)).
  - The rank-1 statistics use different bases (6.7 c).
- **The runs diverge after the onset.** The LM loss gap reaches 0.5–0.8, so blocks after ~100 compare different points
  of the loss landscape.

### 6.10 Corrections to the first reading of `tables.md`

1. **Signal lag-1 from step 100.** "−0.38 to −0.43" should be **−0.38 / −0.39** in every block from 101. The −0.43
   belongs to 81–100.
2. **"Attention first (attn_proj 37, attn_qkv 46; layer 3 at 36)".**
   - These are first touches of a transient dip (s5 ≈ −0.1 to 0 at 36–40) that recovers to +0.25 by step 50.
   - The sustained onset is **53** for both attention kinds and for layers 3 and 7, the same step as Muon's layer 3.
   - Attention still leads, by about 7 steps (MLP and GDN-in at 60–63), not by 20.
3. **"MTP last (105)".** MTP hovers around 0 from 105 and is sustained only from **161**. Under Muon MTP flips later,
   at 178 / 184.
4. **"Decorrelates within two steps".** True at 401–500 (lag 2 −0.05). At 101–150 lag 2 is still −0.19 and lag 4 is
   −0.03: within about four steps.
5. **"river / hill / rest −0.22 / 0.17 / 1.05".** The numbers are right, but the decomposition is invalid here
   (river < 0, rest > 1). The 0.17 is not a period-2 share (§6.2).
6. **Back-of-envelope |m|/√v ≈ 0.13–0.15.**
   - The lag-1/2 truncation gives 0.13 only at 401–500 (whole lags; 0.11 with signal lags), 0.06–0.10 at 101–300, and
     0.15 nowhere.
   - The all-lag value is 0.11–0.12 and the matrix-level M is 0.11–0.14.
   - The measured per-coordinate RMS (0.136–0.139) is higher by the factor U/M (6.7 a).
7. **"Signed overlap of consecutive top components −0.53 to −0.56 from step 60".** It is −0.43 at 71–80 and −0.52 at
   151–200: **−0.52 to −0.56 from 81**.
8. **Whole lag-1 "negative at 57, sustained from 60".** Correct, but s5 hovers between −0.18 and +0.16 over 54–63 and
   is clearly negative only from 64 (−0.32). Muon's flip is abrupt.

All the other numbers check out:
- Muon −0.74 to −0.84 and +0.57 to +0.72;
- after/before −0.55 to −0.64;
- cos(g,m) −0.36 vs −0.49;
- noise share 0.15 vs 0.05;
- update RMS 0.73 → 0.14;
- rank-1 share 0.42–0.75.

## Files

- `train/adamstat.py`: the recorder. `train/pretrain.py`: `--adamstat-dir`, `--adamstat-svd`. `launch.sh`:
  `ADAMSTAT`, `ADAMSTAT_SVD`.
- `tests/test_adamstat.py`: the unit tests.
- `scripts/after_before_lookahead.py` → `data/after_before_lookahead.md`: §0.
- `scripts/adam_consistency.py` → `data/{tables.md,blocks.csv,steps.csv,flip.csv,losses.csv}` (§5; the smoke's in `data/smoke/`).
- `scripts/adam_extra.py` → `data/extra.md` and `data/extra_{a,b,c}.csv`: data checks (§6.1) and the extra analyses
  a, b, c (§6.7). Stdlib, login node, ~7 s: `python3.11 scripts/adam_extra.py` (defaults: the 5639391 run dir and log,
  the reference log 5607975).
- Run outputs: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat/`
  (`logs/adamstat/{adamstat,steps}.csv`, 19.3 MB + 0.15 MB; checkpoint `checkpoints/iter_0000500`, 11 GB).
