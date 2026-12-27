# Brief A1 record: compressing the Adam part of the exchange with existing methods (2026-12-25)

Brief: `BRIEF_A1_adam_part.md` with its Amendment 1. WORKLOG §41 has every job with its worst case.

## 1. The Adam part: what it holds and where it crosses

`OPTIMIZER=muon-zero1` builds a chain of two optimizers per datacenter (`megatron/core/optimizer/__init__.py`,
`_get_megatron_emerging_optimizer`): a `LayerWiseDistributedOptimizer` (Muon; every 2-D hidden matrix, whole matrices
per rank) and a `DistributedOptimizer` with TransformerEngine's FusedAdam for everything else
(`is_managed_by_layer_wise_optimizer` is false for embedding / output parameters and for every tensor that is not 2-D).
The Adam parameters have their own gradient buffer with ZeRO-1 byte shards: each of the 4 ranks of a datacenter owns
one contiguous quarter of the flat buffer, i.e. a *piece* of the embedding matrix that starts and ends inside a row,
and holds Adam's m, v and the fp32 weights only for that piece.

The gradients cross in `_ParamAndGradBucketGroup.start_grad_sync`
(`megatron/core/distributed/param_and_grad_buffer.py`): reduce-scatter inside the datacenter, then an all-reduce of each
rank's shard with the same rank of the other datacenter, in the buffer's dtype (bf16, 16 bits per value). The Muon
codec's hook sits between the two; the Adam hook was put right after it.

### 0.8B (printed by the module at registration; bench smoke 5711888, `xdc_adam parameter kind …` lines of the job log)

772,714,816 parameters: 518,062,080 in the 101 Muon matrices, **254,652,736 in the Adam part (141 tensors)**. Optimizer:
FusedAdam, betas (0.9, 0.95), eps 1e-8, bias correction on, 500 steps taken at the restart.

| kind | shape | tensors | values | exchange |
|---|---|---|---|---|
| `embedding.word_embeddings` | 248,192 × 1,024 | 1 | 254,148,608 | **coded** |
| `self_attention.conv1d` | 6,144 × 1 × 4 | 18 | 442,368 | exact |
| `mlp.linear_fc1.layer_norm_weight` | 1,024 | 24 | 24,576 | exact |
| `self_attention.in_proj.layer_norm_weight` | 1,024 | 18 | 18,432 | exact |
| `self_attention.linear_qkv.layer_norm_weight` | 1,024 | 6 | 6,144 | exact |
| `self_attention.out_norm` | 128 | 18 | 2,304 | exact |
| `self_attention.q_layernorm`, `k_layernorm` | 256 | 6 + 6 | 3,072 | exact |
| `decoder.final_layernorm`, `final_layernorm`, `enorm`, `hnorm` | 1,024 | 4 | 4,096 | exact |
| `mtp_model_layer.*` (two layer-norm weights of 1,024, q / k layer norms of 256) | | 4 | 2,560 | exact |
| `self_attention.dt_bias`, `A_log` | 16 | 18 + 18 | 576 | exact |
| all | | 141 | 254,652,736 | 254,148,608 coded (99.80%), 504,128 exact |

**The output layer is tied to the embedding**: there is no `output_layer` weight among the parameters, and the totals
leave room for one 248,192 × 1,024 matrix only. So the one coded tensor carries both the input-embedding gradient (rows
of the tokens in the batch) and the output-softmax gradient (every row). Vocabulary 248,077 padded to 248,192.

Each of the 4 ranks of a datacenter owns 63.66M values of the buffer: rank 0 the 140 small tensors and the first 63.16M
values of the embedding, ranks 1–3 one piece of 63.66M values each (cut inside rows).

### 9B and 35B-A3B (derived from existing job logs, not printed by the module; pipeline stage 0 only)

Only rank 0 prints the Muon layout, so only the first pipeline stage can be derived (parameters on the stage − Muon
values on the stage); the embedding is 248,192 × hidden size there as well. The second stage's Adam part (the output
layer's copy of the tied matrix and the last norms) is not in the logs.

| model | hidden | stage 0 parameters | Muon on stage 0 | Adam part on stage 0 | of which embedding | small tensors |
|---|---|---|---|---|---|---|
| 9B (PP 2; log of 5709374) | 4,096 | 4,476,375,296 | 3,459,252,224 (64 matrices) | 1,017,123,072 | 1,016,594,432 | 528,640 |
| 35B-A3B (PP 2; log of 5594476) | 2,048 | 5,489,167,872 | 752,396,288 (126 dense) + 4,227,858,432 (2,688 expert) | 508,913,152 | 508,297,216 | 615,936 |

So at every size the coded tensor would be the embedding / output matrix alone (> 99.8% of the Adam part's values).

## 2. What was built

`XDC_ADAM=<scheme>` (patch set `xdc-codec`, new patch file `0002-xdc-adam.patch`; module
`megatron/core/optimizer/xdc_adam.py`, its docstring is the reference; `train/pretrain.py --xdc-adam`; run-name tag
`-xa<scheme>[ef]`). `0001-xdc-codec.patch` is untouched, so `xdc_codec.py` is byte-identical to brief L1's.

Contract as for the Muon codec: right before the cross-datacenter all-reduce each rank replaces its own gradient of
every coded piece by the encoded-then-decoded version; the all-reduce sums the two decoded messages; both datacenters
apply the same sum. First step after a start exact. Tensors under 65,536 values exact, counted at 16 bits per value.
A = own gradient in units of the global mean, before clipping. "Per row" = per row of the matrix (token); a piece cut
inside a row treats the part it owns as a row. "Per tensor" quantities (top-k, a single rms) are per piece (a quarter of
the matrix at 0.8B on 2 nodes).

| scheme | method | side information counted |
|---|---|---|
| `Q:<b>[:max]` | QSGD-style: 2^b − 1 levels incl. sign, scale = per-row max \|A\|, unbiased random rounding | 16 bits per row |
| `Q:<b>:g128` | the same with a max scale per group of 128 consecutive values of the row (SDP4Bit) | 16 bits per group |
| `Q:<b>:g128h` | g128 after an orthonormal 32 × 32 Hadamard rotation of consecutive blocks of 32 values | 16 bits per group |
| `Q:<b>:sig` | scale = c × per-row rms (about zero), c = 3 for b ≤ 3, 6 for b ≥ 4; values outside clipped, random rounding inside | 16 bits per row |
| `QS:<b>` | statistical quantization (MuLoCo / SparseLoCo): 2^b equal bins over row mean ± 6 σ, decoded to the mean of the bin's values, deterministic | 16 bits per centroid, 2^b per row |
| `E:<alpha>` | subtractive-dither uniform, step alpha × per-row rms, entropy coded | 16 bits per row |
| `S` | scaled sign: per-row mean\|X\| · sign(X) | 16 bits per row |
| `K:<frac>` | top-k over the piece, values as signed powers of two (natural compression; `xdc_codec.encode_k`) | 16 bits per piece |
| `KR:<frac>` | the frac rows of largest norm in bf16, the others not at all | 1 bit per row (mask) |
| `V:<alpha>` | subtractive-dither uniform with a step per coordinate, alpha × sqrt(v̂_i) (Adam's bias-corrected second moment before the step, shared state), floored at 1e-3 × the piece's rms of sqrt(v̂) | none |

`XDC_ADAM_EF=1`: a residual per datacenter and coded piece (code A + eps, eps ← A + eps − message as sent).
Bits = entropy of the symbols + 16 bits per used symbol of the frequency table + side information (as the Muon codec
counts); `bits_fixed` = the fixed-length count where the scheme has one.

Diagnostics: `<run>/logs/xdc_codec/xdc_adam_r<rank>.csv` (per step and tensor kind: values, exact, bits, bits_fixed,
eA2 / A2, eG2 / G2 (one more all-reduce of the exact shards), eps2; against a shadow Adam state m*, v* updated with the
exact average: eU2 / U2 for u = m̂ / (sqrt(v̂) + eps) and dV2 / V2 = |v − v*|² / |v*|²; every 5th coded step the one-step
update error eU1_2 / U1_2, d_noise² `dn2` and `adam_mismatch`, an integer checksum of exp_avg and exp_avg_sq compared
across the datacenters) and one `xdc_adam step N: …` line per step in the job log (with `|dv|/|v|`).

Bench mode `XDC_ADAM_BENCH=1`: nothing is coded and nothing else is exchanged. Every 5th step each rank codes its own
gradient A and the other datacenter's B = 2 G − A (known locally once the exact average G is there) with every candidate,
forms the decoded average as the bf16 buffer would, and writes per (step, kind, candidate) the bits of its own message,
eA2 / A2, the one-step update error² and d_noise² to `xdc_adam_bench_r<rank>.csv`; row statistics go to
`xdc_adam_stats_r<rank>.csv`.

Choices that the brief left open, and deviations:

1. **Pieces, not tensors.** Adam's state is sharded by bytes, so a rank codes the piece of the embedding it owns
   (63.5M of 254M values at 0.8B on 2 nodes). Per-row schemes are unaffected except for the two cut rows of a piece;
   `K` takes its top-k per piece, the per-tensor variants of `E` / `S` in the bench use one scale per piece, `KR` ranks
   the rows of a piece. A real codec would do the same per sender, so this is the natural unit.
2. **`V` without dither where v̂_i = 0.** The brief floors the step so that it is never 0 and dithers everywhere. On a
   coordinate that has never received a non-zero decoded gradient (v̂_i = 0) the dither would turn an exact 0 into a
   tiny non-zero value, and Adam, whose second moment is 0 there, would turn that into a full-size step. Such a
   coordinate is rounded to the nearest multiple of its (floor) step without dither: a 0 stays 0, the error bound
   step / 2 holds, everything with v̂_i > 0 is bitwise the dithered quantizer. If v̂ is 0 on the whole piece (no step
   can be formed) the values are sent exactly and counted at 16 bits. At 0.8B this did not come into play
   (no row of the embedding has an all-zero gradient, see section 4, and the bench's V rates show no 16-bit fallback).
3. **Bench without a second exchange.** In bench mode a rank knows its own gradient A and, after the exact all-reduce,
   the average G, hence the other datacenter's B = 2 G − A. It codes both (the other one with the other datacenter's
   dither seed), rounds both messages to bf16 and adds them in bf16 as the buffer would. So the bench's decoded average
   is what a coded step would have produced, and training stays bitwise the uncoded run. Both datacenters therefore
   evaluate the same pair; the table sums both (bits are the own message's).
4. **Bench candidates added to the brief's list:** the four Q scale variants at b = 8, 4, 3, 2 and QS at b = 2, 3, 4
   (Amendment 1); E (per row and per tensor) and V also at alpha 1.4 and 2.8, to interpolate the 1.5-bit point between
   closer neighbours. `R` (rank 3% and 10% of the columns, i.e. of the hidden size; `xdc_codec.encode_r`, cold start
   from a seeded Gaussian) was a few lines and is in the bench (matrices only).
5. **Details of the amendment's schemes.** `Q:<b>:sig`: sigma = the row's rms about zero (the row mean of a gradient
   row is not sent). `Q:<b>:g128`: groups of 128 consecutive values along the row (8 per row at hidden size 1,024);
   `g128h` rotates consecutive blocks of 32 values with the orthonormal 32 × 32 Hadamard matrix before grouping and
   back after decoding; its entropy is counted on the rotated symbols. `QS:<b>`: sigma about the row mean; the
   centroids are sent in bf16.
6. **`S` fixed length** = 1 bit per value + 16 per row; an exact 0 (which sign() sends as 0) has no code word there.
   The entropy count has all three symbols.
7. **Clip factor of the shadow:** per piece, c = ⟨clipped gradient, decoded sum⟩ / |decoded sum|² (as the Muon codec per
   matrix); a piece whose decoded sum is 0 takes the rank's.
8. **`adam_mismatch`** is computed after the Adam step, so the per-step log line is printed after the step.

## 3. Unit test

`tests/test_xdc_adam.py` (two processes = two datacenters, as `tests/test_xdc_codec.py`), job script
`tests/run_xdc_adam_tests.sbatch` (runs both tests in one job). Code snapshot `p-f399d0ea745d`.

| job | what | result |
|---|---|---|
| 5711819 | both tests | `test_xdc_codec.py` (the Muon codec's own, sections 1–11): **ALL PASSED** (68 s). `test_xdc_adam.py`: 622 PASS lines, 1 check failed on both ranks: "S (per tensor): \|X − X̂\|² = \|X\|² − n mean\|X\|²". The test's formula was wrong for a matrix with a row of exact zeros (sign() sends them as 0; with one scale for the tensor the identity is \|X\|² − s²(2n − nnz)); the module was right |
| 5711883 | `test_xdc_adam.py` after the test fix (same code) | **ALL PASSED** (7 s; 624 PASS lines over the two ranks, 0 FAIL) |

What the test establishes (brief's list):

- **Error bounds:** Q within scale / s per value for max, g128, g128h (in the rotated domain) and sig (inside the clip;
  outside decoded to ±scale); QS deterministic, each value decoded to the centroid of its own bin, row sums kept up to
  the bf16 centroids, and a piece cut inside a row codes the cut row from its own values only; E and V within step / 2;
  S = mean\|X\| sign(X); K keeps k values as signed powers of two within a factor 2 and drops nothing larger; KR keeps
  the k rows of largest norm in bf16; V with v̂ = 0 everywhere is exact at 16 bits, and a 0 where v̂_i = 0 stays 0.
- **Unbiased** (mean error and its projection on X over 200 seeds within 4 s.e. of 0): Q:2 / Q:4 with max, g128,
  g128h; E:1 per row and per tensor; V:1. E's error energy = step² / 12 per value within 5%.
- **Bits:** Q and QS fixed length = b per value + side (16 per row / per group / per centroid), S 1 per value + side,
  KR 16 × delivered values + 1 per row (also on a cut piece), every entropy count against an independent count; in the
  glue the CSV's fixed-length and KR counts are checked again on the first coded step.
- **Adam:** `adam_update` / `adam_hp` reproduce torch.optim.AdamW and TransformerEngine's FusedAdam (update, exp_avg,
  exp_avg_sq, step count) over 4 steps.
- **Glue** (fake DistributedOptimizer owning [100, 76,763) of a 300 × 256 "embedding", a 256-value norm gain, a
  70,000-value 1-D tensor; real Adam; 8 steps; one clipped step): for Q:4, Q:4:g128, Q:4:g128h, Q:2:sig, QS:2, E:1, S,
  K:0.05, KR:0.15, V:1 without and S, K:0.05, KR:0.15, E:1.5, V:1.5, QS:2, Q:4 with error feedback, and V:1 + EF with
  FusedAdam: decoded sums and **Adam's m and v bitwise identical on both datacenters at every step**, warm-up exact,
  the small tensor and everything outside the owned pieces untouched, the diagnostic exact sum = the exact
  all-reduce, residual update eps_t = A + eps_(t−1) − message bitwise, **telescoping** (summed message errors =
  −last residual, rel < 1e-4), `adam_mismatch` 0 in every row and 1 after one value of exp_avg was changed on one
  datacenter; E at alpha 1e-3 follows the shadow (e_U 4e-4, \|dv\|/\|v\| 2e-4).
- **Bench mode:** the hook leaves the buffer bitwise alone, and Adam's m, v and the weights after 6 steps are bitwise
  those of a run without the module; every candidate on every diagnostic step; the bench's numbers for E1, Q4max, S,
  K0.05, KR0.15, QS2, V1, Q4g128, Q4g128h, Q2sig equal the corresponding coded run's first coded step (bits within
  0.3%, e_A within 2.5%, d_noise identical, one-step update error within 1.4%).
- **Together with the Muon codec** (B:1.4 + EF and V:1.5 + EF on a group with a Muon bucket and an Adam bucket): each
  codec codes its own bucket, all sums / momenta / m / v identical on both datacenters, all mismatch flags 0.
- **`XDC_ADAM` unset:** `xdc_codec.py` byte-identical to brief L1's (sha256 b1c1b024…), the hooks are no-ops, and the
  Muon codec's own unit test passes unchanged on the new snapshot (5711819).

## 4. Bench smoke (steps 501–515, exchange exact)

Job **5711888** (`launch_a1.sh bench-smoke`, debug, 2 nodes, COMPLETED 8:34, 0 skipped / nan iterations, no
traceback). Bench steps 502, 507, 512 (every 5th step after the exact first one). Full output:
`data/bench_adam.md` (`scripts/bench_table.py --run-dir <run dir>`).

**Loss against the control.** Step 501: 2.941169 = the control's, gap 0. Steps 502–515 are *not* equal to the printed
digits: the paired gap is between −0.000128 and +0.000157 (mean +0.00003; 502: −0.000009, 507: +0.000061, 512:
+0.000157, 514: −0.000128). That is the size of the difference between two runs of the same code (WORKLOG §39: 1.1e-4
between two smokes of one setting over the same steps); the control is not bitwise reproducible from step 502 on, so
this check cannot come out as exact digits. That bench mode leaves the exchange and Adam's state bitwise alone is
shown by the unit test (hook leaves the buffer unchanged, m / v / weights equal to a run without the module).

**Cost.** A bench step takes +1.4 s (9.24 s against 7.90 s per step; 47 candidates × 2 datacenters' messages on
63.7M values per rank); other steps are unchanged. Extra memory 0.12 GiB per rank.

**The tensor** (the embedding / output matrix, both datacenters, all ranks):

| step | rows | rows with own gradient 0 | rows with average gradient 0 | energy in top 1% / 5% / 25% of rows | noise share \|A - B\|^2 / (\|A\|^2 + \|B\|^2) |
|---|---|---|---|---|---|
| 502 | 496388 | 0.0000 | 0.0000 | 0.950 / 0.975 / 0.995 | 0.0945 |
| 507 | 496388 | 0.0000 | 0.0000 | 0.944 / 0.972 / 0.995 | 0.1178 |
| 512 | 496388 | 0.0000 | 0.0000 | 0.971 / 0.985 / 0.997 | 0.0579 |
| all | 1489164 | 0.0000 | 0.0000 | 0.958 / 0.979 / 0.996 | 0.0828 |

- No row has an exactly zero gradient (the tied output layer gives every token a softmax gradient).
- **The energy is in very few rows: 1% of the rows hold 94–97% of the gradient energy, 5% hold 97–98.5%.**
- The two datacenters' gradients are close: noise share 0.06–0.12, i.e. the tensor is signal-dominated at this stage
  (the Muon matrices are noise-dominated). d_noise / \|u\| = 0.298: the update from one datacenter's own gradient
  differs from the exact update by 30% in norm.

**Bench table** (sum over the three bench steps, both datacenters, 254,148,608 values per datacenter and step; bits =
entropy coded incl. tables and side information; "fixed length" where the scheme has one; e_U / d_noise = one-step
update error of the decoded average against the update noise of one datacenter's own exact gradient; the last two
columns give the range over the three steps). Labels: `Q<b><scale>`, `QS<b>`, `E<alpha>` per row and `Et<alpha>` one
rms per piece, `S` per row and `St` per piece, `K<frac>`, `KR<frac>`, `V<alpha>`, `R<frac of the hidden size>`.

| candidate | bits/value | fixed length | e_A / \|A\| | e_U / d_noise | e_U / \|u\| | bits/value per step | e_U / d_noise per step |
|---|---|---|---|---|---|---|---|
| K0.01 | 0.107 | – | 0.3315 | 1.080 | 0.3217 | 0.106 – 0.107 | 1.060 – 1.090 |
| Et4 | 0.291 | – | 1.1547 | 5.756 | 1.7146 | 0.276 – 0.311 | 5.625 – 5.915 |
| Et2.8 | 0.376 | – | 0.8083 | 5.339 | 1.5907 | 0.357 – 0.401 | 5.219 – 5.466 |
| K0.05 | 0.435 | – | 0.3068 | 0.795 | 0.2367 | 0.429 – 0.438 | 0.766 – 0.840 |
| Et2 | 0.471 | – | 0.5774 | 4.940 | 1.4715 | 0.449 – 0.502 | 4.826 – 5.036 |
| R0.03 | 0.492 | 0.492 | 0.3093 | 1.224 | 0.3646 | 0.492 – 0.492 | 1.215 – 1.237 |
| Et1.4 | 0.589 | – | 0.4041 | 4.513 | 1.3446 | 0.564 – 0.626 | 4.403 – 4.580 |
| Et1 | 0.716 | – | 0.2887 | 4.114 | 1.2257 | 0.689 – 0.759 | 4.002 – 4.186 |
| KR0.05 | 0.801 | 0.801 | 0.1448 | 0.870 | 0.2593 | 0.801 – 0.801 | 0.837 – 0.910 |
| V4 | 0.821 | – | 1.0824 | 1.202 | 0.3581 | 0.677 – 1.054 | 1.155 – 1.280 |
| E4 | 0.944 | – | 1.1567 | 1.339 | 0.3990 | 0.943 – 0.947 | 1.337 – 1.342 |
| St | 1.003 | 1.000 | 0.9926 | 3.141 | 0.9358 | 1.003 – 1.004 | 2.981 – 3.274 |
| S | 1.019 | 1.016 | 0.5126 | 0.636 | 0.1894 | 1.018 – 1.019 | 0.635 – 0.637 |
| V2.8 | 1.031 | – | 0.7554 | 0.857 | 0.2552 | 0.862 – 1.303 | 0.823 – 0.912 |
| Et0.5 | 1.036 | – | 0.1443 | 3.316 | 0.9878 | 1.007 – 1.088 | 3.198 – 3.430 |
| QS2 | 1.077 | 2.063 | 0.5116 | 0.632 | 0.1883 | 1.075 – 1.078 | 0.631 – 0.633 |
| Q2max | 1.117 | 2.016 | 1.0907 | 1.220 | 0.3633 | 1.110 – 1.128 | 1.218 – 1.222 |
| K0.15 | 1.120 | – | 0.2917 | 0.558 | 0.1663 | 1.113 – 1.124 | 0.516 – 0.619 |
| Q2sig | 1.126 | 2.016 | 1.2568 | 1.180 | 0.3515 | 1.125 – 1.129 | 1.177 – 1.184 |
| E2.8 | 1.174 | – | 0.8066 | 1.014 | 0.3020 | 1.172 – 1.177 | 1.010 – 1.018 |
| V2 | 1.265 | – | 0.5439 | 0.617 | 0.1840 | 1.073 – 1.574 | 0.593 – 0.658 |
| Q2g128h | 1.272 | 2.125 | 1.1257 | 1.252 | 0.3729 | 1.267 – 1.282 | 1.248 – 1.254 |
| Q2g128 | 1.331 | 2.125 | 0.9637 | 1.123 | 0.3346 | 1.321 – 1.342 | 1.122 – 1.124 |
| E2 | 1.431 | – | 0.5774 | 0.764 | 0.2276 | 1.430 – 1.432 | 0.761 – 0.768 |
| V1.4 | 1.554 | – | 0.3789 | 0.435 | 0.1295 | 1.340 – 1.897 | 0.417 – 0.463 |
| R0.1 | 1.620 | 1.620 | 0.2302 | 1.037 | 0.3091 | 1.620 – 1.620 | 1.026 – 1.055 |
| QS3 | 1.707 | 3.125 | 0.3843 | 0.482 | 0.1436 | 1.704 – 1.709 | 0.479 – 0.485 |
| E1.4 | 1.780 | – | 0.4036 | 0.558 | 0.1662 | 1.780 – 1.781 | 0.556 – 0.561 |
| V1 | 1.865 | – | 0.2701 | 0.311 | 0.0927 | 1.633 – 2.230 | 0.299 – 0.332 |
| Q3max | 2.160 | 3.016 | 0.3491 | 0.591 | 0.1760 | 2.148 – 2.181 | 0.586 – 0.595 |
| Q3sig | 2.170 | 3.016 | 0.4101 | 0.545 | 0.1624 | 2.169 – 2.170 | 0.544 – 0.548 |
| E1 | 2.172 | – | 0.2895 | 0.411 | 0.1224 | 2.171 – 2.172 | 0.409 – 0.413 |
| Q4sig | 2.366 | 4.016 | 0.3510 | 0.477 | 0.1420 | 2.365 – 2.367 | 0.475 – 0.479 |
| Q3g128h | 2.370 | 3.125 | 0.3873 | 0.523 | 0.1558 | 2.361 – 2.387 | 0.520 – 0.526 |
| KR0.15 | 2.401 | 2.401 | 0.0910 | 0.643 | 0.1916 | 2.401 – 2.401 | 0.603 – 0.700 |
| Q3g128 | 2.463 | 3.125 | 0.3059 | 0.506 | 0.1508 | 2.446 – 2.478 | 0.504 – 0.509 |
| V0.5 | 2.598 | – | 0.1355 | 0.156 | 0.0465 | 2.338 – 2.992 | 0.150 – 0.166 |
| QS4 | 2.742 | 4.250 | 0.2080 | 0.279 | 0.0830 | 2.741 – 2.742 | 0.276 – 0.281 |
| E0.5 | 3.089 | – | 0.1440 | 0.216 | 0.0642 | 3.088 – 3.090 | 0.213 – 0.217 |
| Q4max | 3.290 | 4.016 | 0.1509 | 0.278 | 0.0827 | 3.277 – 3.313 | 0.277 – 0.279 |
| Q4g128h | 3.510 | 4.125 | 0.1676 | 0.241 | 0.0719 | 3.501 – 3.529 | 0.240 – 0.242 |
| Q4g128 | 3.612 | 4.125 | 0.1324 | 0.235 | 0.0700 | 3.594 – 3.629 | 0.234 – 0.236 |
| Q8sig | 6.462 | 8.016 | 0.0194 | 0.031 | 0.0092 | 6.461 – 6.463 | 0.030 – 0.032 |
| Q8max | 7.446 | 8.016 | 0.0084 | 0.017 | 0.0052 | 7.433 – 7.470 | 0.017 – 0.018 |
| Q8g128h | 7.648 | 8.125 | 0.0094 | 0.015 | 0.0045 | 7.638 – 7.666 | 0.014 – 0.016 |
| Q8g128 | 7.753 | 8.125 | 0.0075 | 0.015 | 0.0044 | 7.734 – 7.770 | 0.014 – 0.016 |
| KR0.5 | 8.001 | 8.001 | 0.0126 | 0.272 | 0.0811 | 8.001 – 8.001 | 0.183 – 0.379 |

Reading it (one-step numbers, no error feedback; the in-loop runs decide):

- **At about 1 bit, per-row sign-like schemes are the best: `QS2` (1.08 bits, e_U / d_noise 0.63) and `S` (1.02,
  0.64)**, ahead of `V2.8` (1.03, 0.86), `KR0.05` (0.80, 0.87) and `E2.8` (1.17, 1.01). `K0.05` reaches 0.80 with 0.44
  bits.
- **At about 1.5 bits `V` is clearly ahead: `V1.4` 1.55 bits, 0.44; `E2` 1.43 bits, 0.76; `QS3` 1.71, 0.48.** V's
  rate moves with the step (1.34–1.90 bits at alpha 1.4 over the three steps); the others are steady.
- **Scale matters as the literature says.** One scale per piece is useless here: `Et` and `St` have e_U / d_noise 3–6
  (the few energetic rows set the step and all other rows are lost), against 0.4–1.3 per row. For Q:4 the max scale
  per group of 128 is best (`Q4g128` 0.235, `Q4g128h` 0.241, `Q4max` 0.278, `Q4sig` 0.477); the Hadamard rotation does
  not help; clipping at 6 σ costs a factor 2 in error for 1 bit less entropy. At 2 bits all four linear variants are
  above d_noise (1.12–1.25) while `QS2` and `S` are at 0.63.
- Low rank does not fit this tensor: `R0.1` costs 1.62 bits for 1.04.
- `KR0.5` (half of the rows in bf16, 8 bits) still has 0.27: the energy is in few rows, but the update error is not
  (Adam normalizes every row).

**Choices for the runs** (`scripts/launch_a1.sh` defaults):

- `Q:4` → **`Q:4:g128`** (lowest one-step update error of the four scale variants: 0.235; 3.61 bits entropy coded,
  4.125 fixed length).
- **`E:1.87`**: 1.5 bits per value at alpha 1.865, interpolated in ln alpha between `E1.4` (1.780) and `E2` (1.431);
  expected e_U / d_noise about 0.72.
- **`V:1.5`**: 1.5 bits per value at alpha 1.497, interpolated between `V1.4` (1.554) and `V2` (1.265); expected
  e_U / d_noise about 0.47. The bench has no error feedback; with it V's input A + eps is larger at a fixed step, so the
  rate in the loop is somewhat higher (see the smoke).

## 5. Smokes of `V` + EF and `S` + EF

Both debug, 2 nodes × 0:14, steps 501–515, snapshot `src-7d106578d777`, both COMPLETED; 15 iterations, 0 skipped /
nan iterations, no traceback; loss at 501 = 2.941169 = the control's (gap 0). Per-step tables:
`data/smoke_S_ef_5711939.md`, `data/smoke_V1.5_ef_5712103.md` (`scripts/smoke_steps_adam.py`).

| | `S` + EF (5711939) | `V:1.5` + EF (5712103) |
|---|---|---|
| elapsed | 8:22 | 8:17 |
| gap vs control, 502–515 (range; mean) | −0.000325 … +0.000538; +0.00003 | −0.000026 … +0.000178; +0.00003 |
| `adam_mismatch` (steps 502, 507, 512; all ranks) | 0 | 0 |
| bits per value, coded tensor: step 502 (no residual yet) | 1.019 | 1.330 |
| … steps 503–515 (range; mean) | 1.018 – 1.022; 1.019 | 1.537 – 1.896; **1.70** |
| bench at the same setting (no error feedback) | 1.019 | 1.50 (alpha 1.497, three steps); 1.34 at step 502 for alpha 1.4 |
| bits per value, whole Adam part (small tensors at 16) | 1.049 | 1.683 (502–515) |
| e_A (message against own gradient) | 0.52 – 0.74 | 0.45 – 0.81 |
| \|eps\| / \|A\| | 0.39 – 0.60 | 0.36 – 0.58 |
| one-step e_U / d_noise at 502 / 507 / 512 | 0.637 / 1.012 / 1.033 | 0.496 / 0.637 / 0.659 |
| e_U(shadow) at 502 → 515 | 0.180 → 0.344 | 0.140 → 0.155 |
| **\|dv\| / \|v\|** at 502 / 507 / 512 / 515 | **0.038 / 0.213 / 0.316 / 0.377** | **0.030 / 0.134 / 0.185 / 0.206** |
| codec seconds per rank and step (hook + before the step) | 0.53 + 0.14 | 0.56 + 0.13 |
| step time (median, ms; 7,895 in the bench smoke's uncoded steps) | 7,918 | 7,908 |

- **Bits as the bench said** for `S` (1.019 both). For `V` the first coded step matches the bench (no residual yet),
  then the rate is about 0.2 bits higher: with error feedback the coded input is A + eps, and V's step does not grow
  with it (it comes from v̂). The bench has no error feedback, so it cannot show this.
- **The second moment drifts from the shadow's with error feedback, and has not levelled off after 14 coded steps**:
  \|v − v*\| / \|v*\| reaches 0.38 with `S` + EF and 0.21 with `V:1.5` + EF, still rising at 515 (per-step increments
  shrinking: `S` 0.01–0.03 per step at the end, `V` 0.005–0.008). This is the pitfall of Amendment 1 point 4 (the
  residual's energy enters v). In 15 steps it does not show in the loss (gaps at the level of two runs of the same
  code). Whether it saturates and what it costs is what the screens and the full runs show; both print it per step.
- The update error against the shadow stays flat for `V` + EF (0.14–0.155) and grows for `S` + EF (0.18 → 0.34).
- `adam_mismatch` 0: Adam's m and v are bitwise identical on both datacenters on every checked step.
- Cost: 0.7 s of codec work per rank and step, but the step time is unchanged within 25 ms (the hook runs on the
  communication stream beside the backward pass).

**Alpha of V for the full run: 2, not 1.5** (lead, 15:04: aim at about 1.5 bits *in the loop*). From the bench, V's
rate falls by 0.81 bits per unit of ln alpha (`V1.4` 1.554, `V2` 1.265), so 1.70 − 0.81 ln(2 / 1.5) = 1.47 bits are
expected at alpha 2. This is an extrapolation of the smoke with the bench's slope, not a measurement: the residual's
share of the coded input grows with alpha, so the slope in the loop may be flatter (rate somewhat above 1.47). The
screen of `V:2` + EF gives the measured rate. `V2` in the bench (one-step, no error feedback): 1.27 bits, e_U / d_noise
0.62. E stays at 1.87: its step follows the rms of the coded input, so the residual does not raise its rate in the same
way (no E smoke was in the brief; its screen shows the in-loop rate).

## 6. Full runs and screens

Snapshot for all of them: **`SRC_SNAPSHOT=src-7d106578d777`** (code `p-f399d0ea745d`).

**Full runs** 501 → 1,000 (normal, 2 nodes × 2:30, from the control 5566130's step-500 checkpoint, Muon exact, requeue
off, no resubmission, checkpoint at 1,000), submitted 2026-12-25 15:05, all pending; on the watchdog's `gapstop` list
(USR1 once the mean gap over the latest 50 steps exceeds +0.05):

| id | `XDC_ADAM` | error feedback | job | run-name tag |
|---|---|---|---|---|
| V | `V:2` | yes | **5712397** | `-xaV2ef` |
| E | `E:1.87` | yes | **5712398** | `-xaE1.87ef` |
| QS | `QS:2` | no | **5712399** | `-xaQS2` |
| Q | `Q:4:g128` | no | **5712400** | `-xaQ4g128` |
| S | `S` | yes | **5712401** | `-xaSef` |

Run dirs `$MBCSCS_CAP/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1<tag>-gdp2-max1000-ppmon-from500`,
job logs `logs/mbcscs-<run name>-<job>.log`. Reference: the control 5566130 itself.

**Screens** (501–600 on debug): not submitted by this brief. The lead moved them into a packed debug job
(`scripts/pack_screens.sh`, another worker), so no serial driver was started (`scripts/screen_driver_a1.sh` exists,
unused). The six screens still to run, pinned to the snapshot above:

    SRC_SNAPSHOT=src-7d106578d777 analysis/2026-12-25-adaptive-link-codec/scripts/launch_a1.sh <id>-screen    # id: V E QS Q S K

(V:2 + EF, E:1.87 + EF, QS:2, Q:4:g128, S + EF, and K:0.05 + EF as the negative control; 2 nodes, 0:26, exit at 600, no
save.) With `SUBMIT=0` the launcher prints `Generated: <path>.sbatch` and `  run dir: <dir>` like `launch_l1.sh`.
One line per screen: `scripts/screen_line_adam.py --id <id> --job <job> --log <job log> --run-dir <run dir> --window
541-600 --out analysis/2026-12-25-adaptive-link-codec/data/screens_adam.md` (id, job, scheme, bits per value of the Adam
part and of the coded tensor, gap against the control ± Newey-West s.e., gap at 501, `adam_mismatch` max, e_U(shadow),
e_U(shadow) / d_noise, one-step e_U / d_noise, \|dv\| / \|v\| over the window and at its last step, \|eps\| / \|A\|,
skipped / nan, ms / step, last step).

Afterwards, for the full runs: `analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py` (gap 901–1,000, slope,
validation) reads the loss; the Adam codec's numbers are in `xdc_adam_r<rank>.csv` (not `xdc_r<rank>.csv`), so use
`screen_line_adam.py --window 901-1000` for rate, \|dv\| / \|v\| and the update errors.

## Open points

- The bench smoke's losses equal the control's only at step 501; from 502 on they differ by up to 1.6e-4 (run-to-run
  spread). The brief's "equal to the printed digits" is not met and cannot be by any rerun of the control.
- `V:2` + EF's in-loop rate is an extrapolation (expected 1.47 bits); `E:1.87` + EF's in-loop rate is unmeasured.
- \|dv\| / \|v\| with error feedback was still rising at step 515 in both smokes.
- `K`, `KR` and the per-tensor scales act per rank piece (a quarter of the matrix), not on the whole tensor.
- 9B / 35B-A3B: only the first pipeline stage's Adam part could be derived from logs; `xdc_adam` itself has only run
  at 0.8B (PP 1, one bucket, 4 ranks per datacenter). Memory at 9B (1.0B coded values per stage; fp32 shadow m*, v*
  and the residual = 12 B per coded value, plus transients of several fp32 copies of a rank's piece) is not checked.
- Budget: 26.68 of 33 node-h worst case submitted (the six screens, 5.2 as single jobs, are not in it).

## 7. Scripts

- `scripts/launch_a1.sh`: every launch.sh call of this brief (`bench-smoke`, `Q QS S E V`, `K-screen`, `-smoke`, `-screen`).
- `scripts/bench_table.py`: the bench table, the row statistics and alpha at a target rate from a bench run.
- `scripts/smoke_steps_adam.py`: per-step table of a run from its job log.
- `scripts/screen_line_adam.py`: one markdown line per run (any window).
- `scripts/screen_driver_a1.sh`: a serial debug driver for the six screens (not used: the screens go into a packed job).
- `tests/test_xdc_adam.py`, `tests/run_xdc_adam_tests.sbatch`: the unit test and its job script.
