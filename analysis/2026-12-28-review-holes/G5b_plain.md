# G5b A plain Transformer (brief G, 2026-12-28)

Brief: `analysis/2026-12-24-paper-program/README.md` lines 458-462. Launcher `scripts/launch_g5b.sh` (`smoke`, `ctl`).
Paths below: MB = the code snapshot of the seed controls, `/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-f4cbba61a852`
(pinned Megatron-Bridge c0e164ed + Megatron-LM a0f793df + muon-zero1, muon-spectral, xdc-gradstat); SRC = `.../code/src-8f8a7c7111ae`.

## Stage 0 (login node)

**Answer: yes, with config overrides only. No new recipe file, no launch.sh or train/ change, no re-tokenization, set-up < 1 h.**
The plain model is the 0.8B recipe itself (`qwen35_text_dense:0.8B`: same tokenizer, data, sequence length 4096, init,
optimizer, schedule) with 10 `model.*` overrides in `EXTRA`, so the pinned snapshot src-8f8a7c7111ae runs it.

**1. The current 0.8B is not plain.** `SRC/train/pretrain.py:146-166` builds NVIDIA's GB200 Qwen3.5-9B text recipe
(`MB/src/megatron/bridge/recipes/qwen/gb200/qwen35.py:33-104`) from the HF config `Qwen/Qwen3.5-0.8B-Base` (HF_HOME; 24 layers,
hidden 1024, FFN 3584, vocab 248,320, `layer_types` 3 x linear + 1 x full, `head_dim` 256, 8 heads / 2 KV heads,
`partial_rotary_factor` 0.25, `rope_theta` 1e7, `mtp_num_hidden_layers` 1, tied embeddings). Its bridge
`MB/src/megatron/bridge/models/qwen/qwen35_bridge.py:50-76, 625-641` sets:
- `experimental_attention_variant="gated_delta_net"`, `linear_attention_freq=4`: 18 of 24 layers are Gated DeltaNet
  (linear attention, `in_proj` / `conv1d` / `out_proj`), only 6 have softmax attention;
- `attention_output_gate=True` (sigmoid gate on the attention output; doubles the Q rows of `linear_qkv`);
- `qk_layernorm=True`; `layernorm_zero_centered_gamma=True` (RMSNorm weight 1 + w);
- `rotary_percent=0.25` (RoPE on 64 of 256 head dims); MTP layer with loss weight 0.1 (`mtp_num_layers=1`).
Parameters (recorder metadata of 5708350, summed per name; equals the log line of 5566130): **772,714,816**, of which embedding
254,148,608 (padded vocabulary 248,192 x 1024), MTP 20,452,864; **101 Muon matrices, 518,062,080 values**.

**2. Plain recipe.** Megatron-Bridge's own 0.5-1B full-attention recipes (`qwen3_600m_pretrain_config`, Qwen2.5-0.5B,
Llama-3.2-1B in `recipes/qwen/h100/qwen3.py:32-43` etc.) all read an HF config that is not in HF_HOME (jobs run with
`HF_HUB_OFFLINE=1`) and carry another tokenizer (Qwen3: 151,936; Llama 3: 128,256), so they would need a download plus
tokenizer / vocabulary overrides and would also change optimizer / kernel settings of the recipe. The overrides route
keeps everything but the architecture:

| override | effect | evidence |
|---|---|---|
| `model.experimental_attention_variant=null model.linear_attention_freq=null` | all 24 layers standard TE softmax self-attention | MCore `models/gpt/experimental_attention_variant_module_specs.py:191-205, 421-423, 463-494`: pattern `[0]*num_layers` -> `_get_self_attention_module_spec` (= `get_gpt_layer_with_transformer_engine_spec`) |
| `model.attention_output_gate=false` | no output gate | |
| `model.qk_layernorm=false` | no QK norm (Llama-style) | |
| `model.layernorm_zero_centered_gamma=false` | plain RMSNorm weight | |
| `model.mtp_num_layers=null` | no MTP; loss = LM loss | |
| `model.num_attention_heads=16 model.num_query_groups=16 model.kv_channels=64` | multi-head attention, head dim 64 = hidden / heads | |
| `model.rotary_percent=1.0` | RoPE on the whole head; 64 rotary dims at base 1e7 = the same frequencies as 0.25 x 256 | |

Unchanged: 24 layers, hidden 1024, SwiGLU 3584, RMSNorm eps 1e-6, tied embeddings, init std 0.02, Qwen3.5 tokenizer
(`cfg.tokenizer.tokenizer_model`, qwen35.py:42), blend `lightning35_qwen35.json`, seq 4096, seed (recipe default, as 5566130).
Why overrides are safe: Bridge defers MCore's `__post_init__` to `finalize()` (`MB/src/megatron/bridge/models/transformer_config.py:160-180`,
called at `training/config.py:1280`), so derived fields (output-layer init, etc.) come from the overridden values; Hydra
`key=null` is the same path as the smokes' `checkpoint.save=null`; `check_override_keys` (SRC/train/pretrain.py:180) only needs
the fields to exist (they are TransformerConfig fields); MCore validation (`transformer_config.py:1332-1350`) needs
`linear_attention_freq` only with `gated_delta_net`.

**Parameter count (computed).** Per layer: `linear_qkv` 3072 x 1024 = 3,145,728; `linear_proj` 1,048,576; `linear_fc1`
7168 x 1024 = 7,340,032; `linear_fc2` 1024 x 3584 = 3,670,016; two fused norm weights 2,048 -> 15,206,400. 24 layers
364,953,600 + embedding 254,148,608 + final norm 1,024 = **619,103,232 (0.62B)**; non-embedding 365M (0.8B: 498M without MTP).
**96 Muon matrices, 364,904,448 values** (24 x qkv / proj / fc1 / fc2). Same depth and width as the 0.8B, so only the token mixer
differs; a parameter-matched variant would be `model.num_layers=32` (0.741B; launch.sh's MODEL_LAYERS is only used for PP checks).

**3. Launcher.** `launch.sh` takes `EXTRA` as overrides (line 1034 `OVERRIDES+=($EXTRA)`) and passes them after the recipe and
profile (lines 1309-1313). No new file in the source tree; pinned snapshots work.

**4. Name / shape assumptions.** None that the plain model breaks:
- Muon grouping (`MB/3rdparty/Megatron-LM/megatron/core/optimizer/emerging_optimizers.py:131-148`): fallback (Adam) = embedding /
  output or `len(shape) != 2`; every other 2-D weight goes to Muon. QKV split from the config (`num_attention_heads // num_query_groups
  * kv_channels`, gate only if `attention_output_gate`), `muon_split_qkv=True` (`optimizer_config.py:263`), parts concatenated over
  groups: plain Q, K, V = three 1024 x 1024 parts (0.8B: Q 2048, gate 2048, K 512, V 512 rows).
- Monitor (`muon-spectral` patch): per part through `_orthogonalize_part`, logs grouped by (m, n, label); no names.
- Recorder (`xdc-gradstat` patch, `muon_matrices` / `global_param_names` / `_NormRecorder`): 2-D params of the Muon groups,
  names from `named_parameters()`, QKV split from the optimizer.
- Codec (`src-24fb4ec5fecd` xdc-codec patch, for the four runs from step 500): per Muon matrix, `split_parts` / `_qkv_shapes` from the
  optimizer, rank bins from min(m, n); no names.
- Name-based kinds exist only in diagnostics not used here (`SRC/train/adamstat.py:83`, `lookahead.py:54-63`, `perbin.py:98`:
  `in_proj` / `out_proj` = GDN kinds would be empty). Analysis scripts that group by GDN names need the attention kinds only.

**5. Memory.** 0.8B at MBS 2: 51.3 GB max allocated, 57.7 GB reserved per GPU (5566130, step 2) of 96 GB. The plain model has
fewer parameters (0.62B vs 0.77B), no MTP (one LM head and cross entropy less) and flash attention: the smoke peaks at 32.9 GB allocated, 36.3 GB reserved per GPU (~60 GB left).
Recorder host history: 8 x ~91M values x 2 B = 1.5 GB per rank (0.8B: 2.0 GB).

## Jobs

| Job | What | Launch | State |
|---|---|---|---|
| 5735591 | smoke, 15 steps, debug, no save | `launch_g5b.sh smoke` | **passed**: 16:21-16:27, 5:29, 0.18 node-h |
| 5736051 | control 1 -> 1,000, monitor + recorder, checkpoints 500 / 1,000, validation every 500 (16 iterations), normal, 2 x 2:15, no requeue, MAX_RESUBMITS=0 | `launch_g5b.sh ctl` | submitted 16:29, pending |

## Script diff (control against 5708350's script)

`diff` of `logs/...-ppmon-plain.sbatch` with `logs/...-ppmon-seed4321-5708350.sbatch`: job body identical; differing lines:
`--time` 03:30 -> 02:15 and `train.exit_duration_in_mins` 195 -> 120 (walltime - 15; set after the smoke's 4.46 s/step: ~80 min needed); job name / `SCRIPT_PATH` / `EXP_NAME` /
`RUN_DIR` and the four paths under it (`muon_spectral_log_dir`, `tensorboard_dir`, `checkpoint.save` / `load`, `--gradstat-norms-dir`)
`-ppmon-seed4321` -> `-ppmon-plain`; `rng.seed=4321` removed (recipe default = 5566130's seed); the 10 `model.*` overrides added;
the generation date. W&B key count 0 in both generated scripts. Run directories did not exist.

## Smoke

5735591 (nid[006549,006561], srun exit 0, log `logs/mbcscs-train-...-ppmon-plain-smoke-5735591.log`): **passed**.
- Parameters in the log: `619103232` (= the hand count), "Total number of parameters in billions: 0.62"; no `mtp_1 loss` column.
- LM loss 12.631 (step 1) -> 12.540 (7) -> 11.930 (15), finite and falling; grad norm 11.4 -> 9.7; skipped 0, nan 0 at every step.
- Muon matrices: 17 + 24 + 23 + 32 = **96** per instance (recorder lines of ranks 0-3 and 4-7), as computed.
- Step time 4.42-4.47 s (step 1 17.2 s, step 4 7.8 s: CUDA-graph capture); the 0.8B: 7.84 s at step 20 of 5708350.
- Memory: 32.9 GB max allocated, 36.3 GB reserved per GPU of 96 GB.
- Recorder `logs/gradnorms/norms_r00{0..7}_s0000001.npz` (8 files, steps 1-10; the last 5 steps are not flushed with
  `train.exit_interval`, as known); monitor `logs/spectral_adapt/adapt_r00{0..7}.csv` (601 lines on rank 0).
- Log noise as in 5708350 (NCCL OFI "fi_open_ops for EFA" warnings, Triton import message); one c10d TCPStore recvValue
  warning on rank 7 after the planned exit at iteration 15. No Traceback.

## Estimates

Control: ~3.5 min start-up + 1,000 x 4.46 s + 2 evaluations and 2 saves ~ 80 min -> **~2.7 node-h**. The four runs from its
step 500 (`N:T:0.05`, `N:L:0.05`, head late, bulk late; 500 steps each, codec overhead scaled from the 0.8B's +1.7 s/step by
365M / 518M Muon values -> ~5.7 s/step): ~55 min each -> **~1.8 node-h each, ~7.5 node-h for four** (1:30 walltime each
would cover them). G5b total ~10.5 node-h (brief: 25). Used so far: 0.18 node-h.

Notes for the follow-up runs: load `checkpoint.load=<RUN_DIR of 5736051>/checkpoints checkpoint.ckpt_step=500` with the same
10 `model.*` overrides (the checkpoint has no GDN / MTP tensors; `hetereogenous_dist_checkpoint` stays the recipe's True,
consistent between save and load); codec snapshots as in G1 (src-5a34f5648819 for N, src-24fb4ec5fecd for X + link).
Analyses that split matrices into GDN / attention kinds will see only attention, `linear_qkv` parts Q, K, V (labels 0-2, no gate).

## Runs from the control's step 500 (2026-12-29)

Control 5736051 COMPLETED 07:16-08:39 (1:22:56); checkpoints `iter_0000500`, `iter_0001000` exist. `launch_g5b.sh` got the entries
`NT0.05`, `NL0.05`, `Xheadlag1`, `Xlag1` (+ `-smoke`): settings of the hybrid round-1 runs (launch_g.sh N, launch_g_code.sh
Xheadlag1 / Xlag1), snapshot src-24fb4ec5fecd (schemes N and X), monitor adapt:0:1, no recorder (launch.sh refuses GRADSTAT with
XDC_CODEC), load 5736051 step 500, the 10 model overrides, suffix `ppmon-plain-from500` (hybrid runs: `ppmon-from500`; run dirs new).
Script diff against hybrid 5734157 (`Xheadlag1`): only names / paths, `--time` 2:30 -> 1:25 (exit 135 -> 70 min), the 10 overrides and
the load path. W&B key count 0 in all generated scripts and in the smoke log.

| Job | What | Launch | State |
|---|---|---|---|
| 5743854 | smoke X + EF + 5:acc:headlag:1, 501-515, debug, no save | `launch_g5b.sh Xheadlag1-smoke` | **passed**, 09:52-09:57, 5:44 |
| 5743869 | N:T:0.05, 501-1,000 | `launch_g5b.sh NT0.05` | submitted 10:05, normal 2 x 1:25 |
| 5743870 | N:L:0.05, 501-1,000 | `launch_g5b.sh NL0.05` | submitted 10:05, normal 2 x 1:25 |
| 5743871 | X + EF + 5:acc:headlag:1 (head late), 501-1,000 | `launch_g5b.sh Xheadlag1` | submitted 10:05, normal 2 x 1:25 |
| 5743872 | X + EF + 5:acc:lag:1 (bulk late), 501-1,000 | `launch_g5b.sh Xlag1` | submitted 10:05, normal 2 x 1:25 |

Smoke 5743854 (nid[006559,006567], srun exit 0): step 501 lm loss 3.117120 = 5736051's (gap exactly 0); 502 +0.000011, then
+0.027 (503), +0.078 (505), +0.080 (515); mean gap 502-515 **+0.0602** (hybrid smoke 5733968: +0.0519). Skipped / nan 0. Codec:
96 matrices per instance (ranks 17 + 24 + 23 + 32), 144 parts (Q, K, V of 24 `linear_qkv`), 0 skipped, 4.2 GiB codec memory on rank 0;
CSVs 560 rows, mismatch rows 0, eA2 = 0 on every row, eps2 0, bits 0; "applied 1 coded step(s) late" in the log; no Traceback.
Step time 5.56-5.67 s on coded steps (control 4.46 s; hybrid codec runs 9.1 s against 7.84 s); 4.2 min from job start to step 501.
Wall time 1:25: 4.2 + 499 x 5.6 s + evaluation / save ~ 56 min, exit at 70 min.

## Analysis of the control and the five runs (2026-12-31, Task 4 of HANDOFF.md)

All numbers from job logs (and codec CSV flags / xdc_nb CSVs in the run directories). Tables: `data/g5b_tables.md`
(`python3.11 -B scripts/g5b_table.py`: checks, control loss, flip-step facts, gaps per 100 / 20 steps, L / T, head / bulk,
validation gaps), `data/g5b_run_table.md` (pairing with run_table.py; plain through the new wrapper
`scripts/g5b_run_table.py`), `data/g5b_controls_lags.md` (`seed_table.py controls`, same definitions as
`data/g5a_controls_lags.md`), `data/g5b_share.md` (`scripts/g5a_share.py`, unchanged). Hybrid = the 0.8B Qwen3.5 model at
3e-4 (control 5566130, runs 5707434 `N:T`, 5707437 `N:L` (run names `xdcNT0.05` / `xdcNL0.05` confirm), 5734157 / 5734158).

**Tool note.** `run_table.py` finds no step in the plain logs ("no step logged"): its iteration regex requires an
`mtp_1 loss` column, which the plain model (no MTP) does not print. `scripts/g5b_run_table.py` replaces only that regex
(mtp optional); on the four hybrid runs it prints the identical table (diff empty).

### Checks (all pass)

| job | what | steps | first-step gap vs 5736051 | skipped / nan | mismatch rows | tracebacks | srun / complete | key count (log + 2 scripts) |
|---|---|---|---|---|---|---|---|---|
| 5736051 | control | 1-1,000 | - (lr equal to 5566130's at every step) | 0 / 0 | - | 0 | 0 / yes | 0 |
| 5743869 | `N:T:0.05` | 501-1,000 | +0.000000 exact | 0 / 0 | 0 of 8,000 | 0 | 0 / yes | 0 |
| 5743870 | `N:L:0.05` | 501-1,000 | +0.000000 exact | 0 / 0 | 0 of 8,000 | 0 | 0 / yes | 0 |
| 5743871 | head late (X + EF, `5:acc:headlag:1`) | 501-1,000 | +0.000000 exact | 0 / 0 | 0 of 8,000 | 0 | 0 / yes | 0 |
| 5743872 | bulk late (X + EF, `5:acc:lag:1`) | 501-1,000 | +0.000000 exact | 0 / 0 | 0 of 8,000 | 0 | 0 / yes | 0 |
| 5745189 | share (X + EF, `5:acc:per:1`, nothing late) | 501-600 | +0.000000 exact | 0 / 0 | 0 of 1,600 flag cells (800 rows) | 0 | 0 / no save, by design | 0 |

Also: lr equal to the control's at every step in all five runs; 499 coded steps, bits 0 in all; injected lambda 0.0500
(mean) in both N runs; e_A 0.0000 in the three X runs; "applied 1 coded step(s) late" in the two late runs. sacct:
all COMPLETED 0:0 (control 1:22:56; runs 0:53:11-0:53:41; share 0:13:52 on debug). Median step time 4.49 s (control),
5.60-5.67 s (runs).

### Control facts (measured), beside the hybrid at 3e-4

| | plain 5736051 | hybrid 5566130 (lags 5553596) |
|---|---|---|
| flip step raw / 5-step / 10 in a row | **38 / 38 / 38** | 57 / 57 / 57 |
| cumulative lr at the flip (sum 1..flip) | 4.45e-4 | 9.92e-4 |
| lag-1 / lag-2, 21-40 | +0.839 / +0.847 | +0.757 / +0.741 |
| 41-60 | -0.808 / +0.773 | +0.554 / +0.761 |
| 101-200 | -0.815 / +0.627 | -0.743 / +0.655 |
| 401-500 | -0.821 / +0.558 | -0.793 / +0.561 |
| 501-600 | -0.829 / +0.597 | -0.778 / +0.578 |
| 801-900 | -0.745 / +0.581 | -0.791 / +0.665 |
| 901-1,000 | -0.820 / +0.634 | -0.796 / +0.680 |
| front at 90 / 190 / 290 / 390 / 490 / 590-990 | 2% / none / 10% / 25% / 25% / 25% | rank 1 / 10% / 25% / 50% / 50% / 50% |
| top-1% share of the exact gradient, 501-600 (551-600) | **0.978** (0.981) | 0.910 (0.913) |
| top-1% share of N*, 501-600 | 0.946 | 0.809 |
| train loss 901-1,000 | 2.5237 | 2.4305 |
| validation at 500 / 1,000 | 3.0887 / 2.5224 | 2.9114 / 2.4311 |

The share 0.978 is confirmed from 5745189's xdc_nb CSVs (10 sampled steps 502-592). The nothing-late share run is not
bitwise the control after step 501: gap 502-600 mean +0.00007, max per-step |gap| 0.0062 (hybrid 3e-4 share run 5745536:
-0.00004 / 0.0028).

### Runs from step 500: paired gaps (measured)

| steps | plain N:T | plain N:L | plain L/T | plain head late | plain bulk late | hybrid N:T | hybrid N:L | hybrid L/T | hybrid head late | hybrid bulk late | hybrid head/bulk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 501-600 | -0.0018 | +0.0088 | - | +0.0845 | +0.0003 | -0.0019 | +0.0044 | - | +0.0750 | +0.0043 | 17.6 |
| 601-700 | +0.0065 | +0.0368 | 5.7 | +0.0861 | -0.0032 | +0.0034 | +0.0215 | 6.4 | +0.0681 | +0.0025 | 27.7 |
| 701-800 | +0.0103 | +0.0510 | 4.9 | +0.0792 | -0.0028 | +0.0063 | +0.0288 | 4.6 | +0.0592 | +0.0026 | 22.7 |
| 801-900 | +0.0121 | +0.0621 | 5.1 | +0.0735 | -0.0031 | +0.0070 | +0.0325 | 4.7 | +0.0541 | +0.0023 | 23.1 |
| 901-1,000 | **+0.0135** | **+0.0697** | **5.2** | **+0.0686** | **-0.0032** | +0.0077 | +0.0351 | 4.6 | +0.0502 | +0.0024 | 21 |
| slope last 200, per 100 | +0.0016 | +0.0074 | | -0.0044 | -0.0001 | +0.0006 | +0.0025 | | -0.0037 | -0.0001 | |
| validation gap at 1,000 | +0.0159 | +0.0733 | 4.6 | +0.0677 | -0.0027 | +0.0077 | +0.0360 | 4.7 | +0.0496 | +0.0021 | 24 |

L / T = gap of `N:L` / gap of `N:T` in the same window (as G3's "L/T 500" column and band-noise README: 901-1,000);
head / bulk likewise. Plain head / bulk is not defined: the bulk-late gap is negative from 541 on (per 20 steps -0.0017
to -0.0040, `data/g5b_tables.md`). Per 20 steps over 501-560 both models show the N:T dip (-0.003 to -0.004) and plain
N:L is below 0 only in 501-520.

**Resolution.** No seed spread exists for the plain model. I use the hybrid's 0.0008 as an assumed resolution; it is an
assumption, not a measurement for this model (and the plain nothing-late run's per-step jitter, max 0.0062, is about
twice the hybrid's 0.0028). Below 0.0008: plain - hybrid N:T at 501-600 (0.0001), both bulk-late slopes, plain
bulk late at 501-600 (+0.0003). Everything in bold is several units above it, including bulk late -0.0032 (4 units).

### What is measured and what is a reading

Measured:
- The plain control flips at step 38 (hybrid 57), at a cumulative learning rate of 4.45e-4 (hybrid 9.92e-4, and
  9.4e-4-1.0e-3 at 1.5e-4 / 6e-4 on the hybrid). Same schedule: the lr is equal at every step.
- After the flip the oscillation is as strong as the hybrid's (lag-1 -0.75 to -0.88, lag-2 +0.55 to +0.67), but the
  uphill front stops at 25% from step 390 on (hybrid 50%).
- The gradient is far more concentrated: top 1% holds 0.978 of the exact gradient's energy (hybrid 0.91).
- L / T = 5.2 at 901-1,000 (4.9-5.7 from 601 on; 4.6 in validation); hybrid 4.6. Both noise gaps are about twice the
  hybrid's (N:T 1.75x, N:L 1.99x at 901-1,000), and both still rise (slopes +0.0016 / +0.0074).
- Head late costs +0.0686 at 901-1,000 (hybrid +0.0502), falling (slope -0.0044).
- Bulk late is below the control: -0.0032 at 901-1,000, level (hybrid +0.0024); validation -0.0027.

Readings (not measured):
- Precision rule (the same noise energy costs more in the bottom half than in the top 1%) carries over to the plain
  Transformer with a similar ratio; if the G5a criterion "L / T >= 3" is applied, it holds here.
- Timing rule: the head one step late costs more than in the hybrid; the bulk one step late costs nothing (it even
  helps). The bulk (other 95% of directions) carries a smaller energy share in the plain model (shares of the bands below the
  top 1%, U / M / L = 1-10% / 10-50% / 50-100%: 0.016 / 0.005 / 0.001 against 0.059 / 0.024 / 0.007; the 5% split itself
  is not in the xdc_nb groups), which may be why its delay costs less; this does not explain a
  negative sign.

### Unexplained / open

1. **Bulk late below the control** (-0.0032, level over 601-1,000; validation -0.0027). On the hybrid it costs +0.0024
   on three seeds. Only one plain run; no plain seed spread; not explained.
2. **The flip is at a different summed learning rate** (4.45e-4 vs about 1e-3 at three rates on the hybrid). So the
   "fixed summed rate" of G5a is not a constant across models; why, not known.
3. **The front recedes and stops at 25%**: 2% at 90, none at 190 (uphill 0.697 / 0.580 in the 25-50% / 50-100% bins),
   10% at 290, 25% from 390 to 990. Not looked at per bin.
4. Both noise gaps are twice the hybrid's at the same injected energy; the plain control is 0.093 higher in train loss
   at 901-1,000, a different model, so the absolute sizes are not comparable directly.
5. The brief's expectation for G5b is "unknown": nothing to hold or fail.
