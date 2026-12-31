# N4c: GPU overhead of the SB codec per optimizer step

Written by `scripts/n4c_sb_bench.py` (merge of `data/n4c/main_*.json`). GPU NVIDIA GH200 120GB, torch 2.13.0a0+8145d630e8.nv26.06, CUDA 13.3, fp32 matmuls without TF32 (as the codec: fp32 data and basis, fp64 basis build), batched calls of <= 268435456 values (fp64 basis calls <= 67108864), times summed over the chunks of a rank (the chunks of one rank run one after the other inside one synchronized phase). Random fp32 inputs with a decaying spectrum. One process per GPU, 4 GPUs, each rank's matrix set timed on one GPU.

Per rank = what one rank must do per step in a real deployment: it codes only the matrices it owns after the intra-DC reduce-scatter (whole matrices, Muon ZeRO-1); the ranks of a DC work in parallel, so the DC's step is delayed by its slowest rank: every ms below is the **maximum over the DC's ranks** (median over repeats of that rank, (min-max, n repeats)). Both DCs hold the same shapes (mirror ranks). Total per step = encode + 2 x decode (own message for the error-feedback residual + the other DC's message; two DCs) + basis / K, maximum over ranks of the per-rank sum. Not included: reduce-scatter, WAN transfer, the Adam-side parameters, elementwise error-feedback updates.

## ms per step (max over the DC's ranks)

| model | T_step (s) | ranks / DC | matrices (parts) / DC | values / DC (max rank) | encode ms | decode ms | basis rebuild ms | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.8B | 8.0 | 4 | 101 (122) | 0.52 G (137 M) | 22.1 (22.1-22.2, n=5) | 21.3 (21.3-21.4, n=5) | 651 (651-652, n=3) | 651.4 | 65.1 | 13.0 | 716.2 | 129.9 | 77.8 |
| 9B | 36.8 | 8 | 133 (160) | 7.16 G (973 M) | 562.8 (562.2-565.3, n=5) | 558.0 (557.0-559.0, n=5) | 4936 (4931-4938, n=3) | 4936.4 | 493.6 | 98.7 | 6393.5 | 2070.9 | 1757.2 |
| 35B-A3B | 94.7 | 16 | 21239 (21272) | 34.49 G (2239 M) | 343.1 (341.4-344.3, n=5) | 327.8 (326.6-328.2, n=5) | 12372 (12360-12408, n=3) | 12371.6 | 1237.2 | 247.4 | 13356.6 | 2229.9 | 1244.9 |

## % of the compute step time T_step

| model | encode | decode | basis/K K=1 | K=10 | K=50 | total K=1 | K=10 | K=50 |
|---|---|---|---|---|---|---|---|---|
| 0.8B | 0.277 | 0.266 | 8.142 | 0.814 | 0.163 | 8.952 | 1.624 | 0.973 |
| 9B | 1.529 | 1.516 | 13.414 | 1.341 | 0.268 | 17.374 | 5.628 | 4.775 |
| 35B-A3B | 0.362 | 0.346 | 13.064 | 1.306 | 0.261 | 14.104 | 2.355 | 1.315 |

## Per DC, reference, throughput

| model | DC GPU-s / step K=1 | K=10 | K=50 | reference encode_sb loop ms (max rank) | fast encode + decode ms (max rank) | speed-up | encode TFLOP/s (max) | peak GiB |
|---|---|---|---|---|---|---|---|---|
| 0.8B | 2.68 | 0.50 | 0.30 | 132 | 43.5 | 3.0x | 40.6 | 5.7 |
| 9B | 45.52 | 15.72 | 13.07 | 1279 | 1120.8 | 1.1x | 47.3 | 23.6 |
| 35B-A3B | 206.78 | 34.36 | 19.03 | 2916 | 670.8 | 4.3x | 41.0 | 37.0 |

DC GPU-s = sum over the DC's ranks of encode + 2 decode + basis/K (GPU time, not wall clock). Reference = the codec's per-part encode_sb (Basis.fwd with torch.ormqr, 8 masked float64 sums over a per-step int64 bin map, Basis.inv), looped over the rank's parts, same stored basis; it includes encode and one reconstruction.

## Per rank

| model | rank | parts | values (M) | encode ms | decode ms | basis ms | reference ms | peak GiB | notes |
|---|---|---|---|---|---|---|---|---|---|
| 0.8B | 0 | 26 | 137.2 | 22.1 (22.1-22.3, n=5) | 21.2 (21.1-21.3, n=5) | 565 (564-565, n=3) | 111 (111-112, n=2) | 5.4 | - |
| 0.8B | 1 | 24 | 122.9 | 21.9 (21.6-22.0, n=5) | 20.9 (20.6-21.1, n=5) | 570 (570-573, n=3) | 101 (100-101, n=2) | 4.8 | - |
| 0.8B | 2 | 28 | 125.8 | 21.4 (21.3-21.8, n=5) | 20.4 (20.2-20.7, n=5) | 635 (635-636, n=3) | 110 (110-111, n=2) | 5.7 | - |
| 0.8B | 3 | 44 | 132.1 | 22.1 (22.1-22.2, n=5) | 21.3 (21.3-21.4, n=5) | 651 (651-652, n=3) | 132 (132-132, n=2) | 5.1 | - |
| 9B | 0 | 16 | 973.3 | 562.8 (562.2-565.3, n=5) | 558.0 (557.0-559.0, n=5) | 3922 (3918-3942, n=3) | 1279 (1279-1280, n=2) | 23.5 | - |
| 9B | 1 | 12 | 872.4 | 488.4 (487.6-489.2, n=5) | 486.4 (485.9-487.5, n=5) | 3099 (3097-3100, n=3) | 1140 (1139-1140, n=2) | 22.0 | - |
| 9B | 2 | 31 | 823.9 | 489.2 (488.0-490.0, n=5) | 484.0 (482.7-484.6, n=5) | 4936 (4931-4938, n=3) | 1083 (1083-1083, n=2) | 19.3 | - |
| 9B | 3 | 17 | 789.6 | 473.6 (473.4-475.2, n=5) | 468.7 (467.1-470.3, n=5) | 3881 (3877-3882, n=3) | 1049 (1049-1050, n=2) | 17.3 | - |
| 9B | 8 | 20 | 931.7 | 543.2 (542.6-544.0, n=5) | 537.3 (536.7-537.6, n=5) | 4283 (4281-4293, n=3) | 1227 (1226-1228, n=2) | 23.5 | - |
| 9B | 9 | 23 | 923.8 | 533.5 (533.1-535.3, n=5) | 530.1 (528.9-530.8, n=5) | 4373 (4367-4382, n=3) | 1204 (1204-1205, n=2) | 23.6 | - |
| 9B | 10 | 21 | 931.9 | 542.0 (541.2-542.8, n=5) | 537.9 (537.4-538.3, n=5) | 4379 (4377-4388, n=3) | 1220 (1220-1221, n=2) | 23.6 | - |
| 9B | 11 | 20 | 915.1 | 526.7 (525.4-527.5, n=5) | 522.5 (522.2-524.6, n=5) | 4241 (4238-4241, n=3) | 1196 (1196-1197, n=2) | 23.4 | - |
| 35B-A3B | 0 | 1360 | 2238.7 | 343.1 (341.4-344.3, n=5) | 327.8 (326.6-328.2, n=5) | 12313 (12310-12323, n=3) | 2790 (2778-2801, n=2) | 37.0 | - |
| 35B-A3B | 1 | 1360 | 2238.7 | 343.1 (341.4-344.3, n=5) | 327.8 (326.6-328.2, n=5) | 12313 (12310-12323, n=3) | 2790 (2778-2801, n=2) | 37.0 | - |
| 35B-A3B | 2 | 1360 | 2238.7 | 343.1 (341.4-344.3, n=5) | 327.8 (326.6-328.2, n=5) | 12313 (12310-12323, n=3) | 2790 (2778-2801, n=2) | 37.0 | - |
| 35B-A3B | 3 | 1367 | 2234.4 | 338.7 (337.7-339.4, n=5) | 323.2 (322.2-323.4, n=5) | 12372 (12360-12408, n=3) | 2726 (2726-2726, n=2) | 37.0 | - |
| 35B-A3B | 4 | 1354 | 2178.6 | 327.8 (326.0-328.0, n=5) | 311.1 (311.0-311.3, n=5) | 12109 (12108-12121, n=3) | 2682 (2680-2684, n=2) | 36.3 | - |
| 35B-A3B | 5 | 1360 | 2178.9 | 326.7 (326.2-327.7, n=5) | 311.8 (310.8-312.6, n=5) | 12159 (12158-12160, n=3) | 2690 (2689-2692, n=2) | 36.4 | - |
| 35B-A3B | 6 | 1356 | 2178.4 | 331.9 (331.3-332.4, n=5) | 316.7 (315.6-316.9, n=5) | 12114 (12111-12128, n=3) | 2659 (2657-2660, n=2) | 36.3 | - |
| 35B-A3B | 7 | 1376 | 2177.4 | 327.1 (326.2-328.0, n=5) | 311.0 (310.4-311.5, n=5) | 12123 (12106-12123, n=3) | 2677 (2676-2678, n=2) | 36.3 | - |
| 35B-A3B | 16 | 1296 | 2103.2 | 315.8 (315.0-316.3, n=5) | 300.7 (300.0-301.5, n=5) | 11770 (11770-11771, n=3) | 2583 (2582-2585, n=2) | 35.2 | - |
| 35B-A3B | 17 | 1296 | 2103.2 | 315.8 (315.0-316.3, n=5) | 300.7 (300.0-301.5, n=5) | 11770 (11770-11771, n=3) | 2583 (2582-2585, n=2) | 35.2 | - |
| 35B-A3B | 18 | 1296 | 2102.7 | 318.8 (317.8-319.9, n=5) | 303.0 (302.8-303.5, n=5) | 11676 (11675-11678, n=3) | 2574 (2573-2576, n=2) | 35.2 | - |
| 35B-A3B | 19 | 1296 | 2102.7 | 318.8 (317.8-319.9, n=5) | 303.0 (302.8-303.5, n=5) | 11676 (11675-11678, n=3) | 2574 (2573-2576, n=2) | 35.2 | - |
| 35B-A3B | 20 | 1297 | 2102.7 | 321.9 (319.4-323.9, n=5) | 306.8 (305.1-308.0, n=5) | 11688 (11687-11689, n=3) | 2673 (2672-2675, n=2) | 35.2 | - |
| 35B-A3B | 21 | 1300 | 2102.7 | 318.1 (317.8-318.7, n=5) | 302.1 (301.1-302.5, n=5) | 11794 (11790-11808, n=3) | 2916 (2912-2920, n=2) | 35.2 | - |
| 35B-A3B | 22 | 1299 | 2103.1 | 320.0 (319.6-320.6, n=5) | 305.4 (304.3-306.4, n=5) | 11698 (11697-11698, n=3) | 2562 (2560-2563, n=2) | 35.3 | - |
| 35B-A3B | 23 | 1299 | 2103.1 | 320.0 (319.6-320.6, n=5) | 305.4 (304.3-306.4, n=5) | 11698 (11697-11698, n=3) | 2562 (2560-2563, n=2) | 35.3 | - |

T_step sources: 0.8B: 0.8B, 2 nodes, GBS 512, control 5566130 (brief); 9B: 9B, 4 nodes, smoke 5726851 (brief); 35B-A3B: 35B-A3B, 8 nodes, GBS 4096, control 5594476: median of 100 steps 1501-1600 = 94.72 s (min 93.7)

Shape sources: 0.8B: spectral-adapter CSV of control 5566130 (copied into run 5740092), step 500; codec log of 5740092; 9B: spectral-adapter CSV of smoke 5739823 (adapt every 4: steps 502-505); codec CSV xdc_r*.csv of 5739823, step 502; 35B-A3B: spectral-adapter CSV of control 5594476 (adapt every 24: steps 1501-1524); no codec run on 35B-A3B
