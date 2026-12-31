# N4c: GPU overhead of the SB codec per optimizer step (TINY shapes: pipeline test only)

Written by `scripts/n4c_sb_bench.py` (merge of `data/n4c/tiny_*.json`). GPU NVIDIA GH200 120GB, torch 2.13.0a0+8145d630e8.nv26.06, CUDA 13.3, fp32 matmuls without TF32 (as the codec: fp32 data and basis, fp64 basis build), batched calls of <= 268435456 values (fp64 basis calls <= 67108864), times summed over the chunks of a rank (the chunks of one rank run one after the other inside one synchronized phase). Random fp32 inputs with a decaying spectrum. One process per GPU, 4 GPUs, each rank's matrix set timed on one GPU.

Per rank = what one rank must do per step in a real deployment: it codes only the matrices it owns after the intra-DC reduce-scatter (whole matrices, Muon ZeRO-1); the ranks of a DC work in parallel, so the DC's step is delayed by its slowest rank: every ms below is the **maximum over the DC's ranks** (median over repeats of that rank, (min-max, n repeats)). Both DCs hold the same shapes (mirror ranks). Total per step = encode + 2 x decode (own message for the error-feedback residual + the other DC's message; two DCs) + basis / K, maximum over ranks of the per-rank sum. Not included: reduce-scatter, WAN transfer, the Adam-side parameters, elementwise error-feedback updates.

## ms per step (max over the DC's ranks)

| model | T_step (s) | ranks / DC | matrices (parts) / DC | values / DC (max rank) | encode ms | decode ms | basis rebuild ms | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8B | 8.0 | 4 | 101 (122) | 0.52 G (137 M) | 2.5 (2.5-2.7, n=3) | 1.5 (1.5-1.5, n=3) | 16 (16-16, n=2) | 15.9 | 1.6 | 0.3 | 21.3 | 7.0 | 5.7 |
| 9B | 36.8 | 8 | 133 (160) | 7.16 G (973 M) | 3.0 (2.9-3.0, n=3) | 1.9 (1.9-1.9, n=3) | 133 (133-134, n=2) | 133.1 | 13.3 | 2.7 | 140.0 | 20.2 | 9.5 |
| 35B-A3B | 94.7 | 16 | 21239 (21272) | 34.49 G (2239 M) | 3.0 (3.0-3.1, n=3) | 1.8 (1.7-1.8, n=3) | 28 (27-30, n=2) | 28.3 | 2.8 | 0.6 | 33.7 | 9.1 | 7.0 |

## % of the compute step time T_step

| model | encode | decode | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |
|---|---|---|---|---|---|---|---|---|
| 0.8B | 0.031 | 0.018 | 0.199 | 0.020 | 0.004 | 0.267 | 0.087 | 0.072 |
| 9B | 0.008 | 0.005 | 0.362 | 0.036 | 0.007 | 0.380 | 0.055 | 0.026 |
| 35B-A3B | 0.003 | 0.002 | 0.030 | 0.003 | 0.001 | 0.036 | 0.010 | 0.007 |

## Per DC, reference, throughput

| model | DC GPU-s / step K=1 | K=10 | K=50 | reference encode_sb loop ms (max rank) | fast encode + decode ms (max rank) | speed-up | encode TFLOP/s (max) | peak GiB |
|---|---|---|---|---|---|---|---|---|
| 0.8B | 0.07 | 0.02 | 0.02 | 25 | 3.9 | 6.3x | 0.2 | 0.6 |
| 9B | 0.81 | 0.12 | 0.05 | 24 | 4.9 | 4.8x | 12.1 | 0.5 |
| 35B-A3B | 0.46 | 0.13 | 0.10 | 19 | 4.8 | 3.9x | 0.9 | 0.6 |

DC GPU-s = sum over the DC's ranks of encode + 2 decode + basis/K (GPU time, not wall clock). Reference = the codec's per-part encode_sb (Basis.fwd with torch.ormqr, 8 masked float64 sums over a per-step int64 bin map, Basis.inv), looped over the rank's parts, same stored basis; it includes encode and one reconstruction.

## Per rank

| model | rank | parts | values (M) | encode ms | decode ms | basis ms | reference ms | peak GiB | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0.8B | 0 | 6 | 0.5 | 1.9 (1.9-2.0, n=3) | 1.1 (1.1-1.2, n=3) | 12 (12-12, n=2) | 9 (9-9, n=1) | 0.4 | - |
| 0.8B | 1 | 12 | 0.8 | 2.5 (2.5-2.7, n=3) | 1.5 (1.5-1.5, n=3) | 16 (16-16, n=2) | 20 (20-20, n=1) | 0.4 | - |
| 0.8B | 2 | 10 | 0.5 | 1.9 (1.9-2.0, n=3) | 1.1 (1.1-1.1, n=3) | 12 (12-12, n=2) | 19 (19-19, n=1) | 0.4 | - |
| 0.8B | 3 | 14 | 0.6 | 2.0 (2.0-2.0, n=3) | 1.2 (1.2-1.2, n=3) | 15 (15-15, n=2) | 25 (25-25, n=1) | 0.6 | - |
| 9B | 0 | 5 | 4.5 | 1.5 (1.5-1.5, n=3) | 1.1 (1.1-1.1, n=3) | 65 (63-67, n=2) | 7 (7-7, n=1) | 0.3 | - |
| 9B | 1 | 4 | 3.7 | 1.0 (1.0-1.0, n=3) | 0.8 (0.8-0.8, n=3) | 52 (52-53, n=2) | 5 (5-5, n=1) | 0.3 | - |
| 9B | 2 | 14 | 5.0 | 2.0 (1.9-2.0, n=3) | 1.2 (1.2-1.2, n=3) | 95 (94-97, n=2) | 19 (19-19, n=1) | 0.2 | - |
| 9B | 3 | 6 | 3.7 | 1.5 (1.5-1.5, n=3) | 0.9 (0.9-1.0, n=3) | 76 (76-76, n=2) | 7 (7-7, n=1) | 0.2 | - |
| 9B | 8 | 12 | 7.5 | 2.6 (2.5-2.6, n=3) | 1.7 (1.7-1.7, n=3) | 116 (111-121, n=2) | 16 (16-16, n=1) | 0.3 | - |
| 9B | 9 | 17 | 8.7 | 3.0 (2.9-3.0, n=3) | 1.9 (1.9-1.9, n=3) | 133 (133-134, n=2) | 24 (24-24, n=1) | 0.5 | - |
| 9B | 10 | 12 | 7.5 | 2.6 (2.5-2.6, n=3) | 1.7 (1.7-1.7, n=3) | 116 (111-121, n=2) | 16 (16-16, n=1) | 0.3 | - |
| 9B | 11 | 12 | 7.5 | 2.6 (2.5-2.6, n=3) | 1.7 (1.7-1.7, n=3) | 116 (111-121, n=2) | 16 (16-16, n=1) | 0.3 | - |
| 35B-A3B | 0 | 7 | 0.9 | 2.0 (2.0-2.1, n=3) | 1.2 (1.1-1.2, n=3) | 16 (16-16, n=2) | 9 (9-9, n=1) | 0.4 | - |
| 35B-A3B | 1 | 7 | 0.9 | 2.0 (2.0-2.1, n=3) | 1.2 (1.1-1.2, n=3) | 16 (16-16, n=2) | 9 (9-9, n=1) | 0.4 | - |
| 35B-A3B | 2 | 7 | 0.9 | 2.0 (2.0-2.1, n=3) | 1.2 (1.1-1.2, n=3) | 16 (16-16, n=2) | 9 (9-9, n=1) | 0.4 | - |
| 35B-A3B | 3 | 13 | 1.2 | 3.0 (3.0-3.1, n=3) | 1.7 (1.7-1.7, n=3) | 27 (27-27, n=2) | 14 (14-14, n=1) | 0.4 | - |
| 35B-A3B | 4 | 17 | 1.1 | 2.9 (2.9-3.0, n=3) | 1.8 (1.7-1.8, n=3) | 26 (26-27, n=2) | 16 (16-16, n=1) | 0.6 | - |
| 35B-A3B | 5 | 14 | 0.7 | 2.8 (2.7-2.9, n=3) | 1.6 (1.5-1.6, n=3) | 22 (20-23, n=2) | 15 (15-15, n=1) | 0.4 | - |
| 35B-A3B | 6 | 10 | 0.4 | 2.5 (2.5-2.6, n=3) | 1.4 (1.4-1.4, n=3) | 16 (16-16, n=2) | 10 (10-10, n=1) | 0.4 | - |
| 35B-A3B | 7 | 10 | 0.4 | 2.5 (2.5-2.6, n=3) | 1.4 (1.4-1.4, n=3) | 16 (16-16, n=2) | 10 (10-10, n=1) | 0.4 | - |
| 35B-A3B | 16 | 13 | 1.3 | 2.5 (2.5-2.6, n=3) | 1.5 (1.4-1.5, n=3) | 28 (27-30, n=2) | 15 (15-15, n=1) | 0.4 | - |
| 35B-A3B | 17 | 13 | 1.3 | 2.5 (2.5-2.6, n=3) | 1.5 (1.4-1.5, n=3) | 28 (27-30, n=2) | 15 (15-15, n=1) | 0.4 | - |
| 35B-A3B | 18 | 12 | 1.2 | 3.0 (3.0-3.1, n=3) | 1.7 (1.7-1.7, n=3) | 26 (26-26, n=2) | 12 (12-12, n=1) | 0.4 | - |
| 35B-A3B | 19 | 12 | 1.2 | 3.0 (3.0-3.1, n=3) | 1.7 (1.7-1.7, n=3) | 26 (26-26, n=2) | 12 (12-12, n=1) | 0.4 | - |
| 35B-A3B | 20 | 12 | 1.2 | 3.0 (3.0-3.1, n=3) | 1.7 (1.7-1.7, n=3) | 26 (26-26, n=2) | 12 (12-12, n=1) | 0.4 | - |
| 35B-A3B | 21 | 12 | 1.2 | 3.0 (3.0-3.1, n=3) | 1.7 (1.7-1.7, n=3) | 26 (26-26, n=2) | 12 (12-12, n=1) | 0.4 | - |
| 35B-A3B | 22 | 17 | 1.4 | 2.5 (2.5-2.5, n=3) | 1.5 (1.5-1.5, n=3) | 28 (28-29, n=2) | 19 (19-19, n=1) | 0.4 | - |
| 35B-A3B | 23 | 17 | 1.4 | 2.5 (2.5-2.5, n=3) | 1.5 (1.5-1.5, n=3) | 28 (28-29, n=2) | 19 (19-19, n=1) | 0.4 | - |

T_step sources: 0.8B: 0.8B, 2 nodes, GBS 512, control 5566130 (brief); 9B: 9B, 4 nodes, smoke 5726851 (brief); 35B-A3B: 35B-A3B, 8 nodes, GBS 4096, control 5594476: median of 100 steps 1501-1600 = 94.72 s (min 93.7)

Shape sources: 0.8B: spectral-adapter CSV of control 5566130 (copied into run 5740092), step 500; codec log of 5740092; 9B: spectral-adapter CSV of smoke 5739823 (adapt every 4: steps 502-505); codec CSV xdc_r*.csv of 5739823, step 502; 35B-A3B: spectral-adapter CSV of control 5594476 (adapt every 24: steps 1501-1524); no codec run on 35B-A3B
