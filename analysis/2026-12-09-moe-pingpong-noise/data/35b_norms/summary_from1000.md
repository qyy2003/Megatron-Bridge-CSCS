## from1000: steps 1001-1012 (12), GBS 512, mean tokens per expert per step 65532

| kind | rows | B_simple (seq) | B_simple / GBS | noise share | B_simple steps 1st half / 2nd half |
|---|---:|---:|---:|---:|---|
| routed_expert | 245760 | 1214 | 2.37 | 0.703 | 1384 / 1079 |
| routed_expert@s0 | 129024 | 1331 | 2.60 | 0.722 | 1541 / 1168 |
| routed_expert@s1 | 116736 | 257 | 0.50 | 0.334 | 259 / 255 |
| shared_expert | 960 | 98 | 0.19 | 0.161 | 95 / 101 |
| shared_expert@s0 | 504 | 287 | 0.56 | 0.359 | 280 / 295 |
| shared_expert@s1 | 456 | 84 | 0.16 | 0.142 | 82 / 88 |
| router | 480 | 735 | 1.44 | 0.589 | 1079 / 555 |
| attention | 240 | 81 | 0.16 | 0.137 | 75 / 89 |
| gdn | 720 | 161 | 0.31 | 0.239 | 167 / 155 |
| dense | 960 | 108 | 0.21 | 0.175 | 104 / 113 |
| other | 3132 | 68 | 0.13 | 0.117 | 69 / 66 |
| mtp | 6312 | 29 | 0.06 | 0.054 | 29 / 30 |
| embed_out | 24 | 81 | 0.16 | 0.137 | 92 / 72 |

routed / shared = 12.4x

Routed experts, stage s0, by relative load l (per (layer, expert), fc1 + fc2; B_simple = ratio of sums in the bin)

| load bin | experts | mean l | B_simple (seq) | B x l | B x l / 32 | median per-expert B (g2>0) | share g2<=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-0.25 | 1049 | 0.11 | 1219 | 138 | 4 | 11163 | 0.11 |
| 0.25-0.5 | 937 | 0.37 | 1939 | 718 | 22 | 8210 | 0.03 |
| 0.5-1 | 1346 | 0.73 | 2274 | 1668 | 52 | 5143 | 0.01 |
| 1-2 | 1417 | 1.40 | 1432 | 2009 | 63 | 2695 | 0.00 |
| 2-4 | 526 | 2.62 | 865 | 2266 | 71 | 1512 | 0.00 |
| 4-inf | 101 | 5.51 | 841 | 4635 | 145 | 979 | 0.00 |

slope d log B / d log l: bins -0.16, per expert (g2>0, n=5223) -0.46 (H1: -1). Per-expert B_simple (g2>0) quantiles 10/25/50/75/90%: 1126 / 2106 / 4330 / 9131 / 18060; experts with g2<=0: 153 of 5376

Routed experts, stage s1, by relative load l (per (layer, expert), fc1 + fc2; B_simple = ratio of sums in the bin)

| load bin | experts | mean l | B_simple (seq) | B x l | B x l / 32 | median per-expert B (g2>0) | share g2<=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-0.25 | 247 | 0.18 | 299 | 53 | 2 | 325 | 0.00 |
| 0.25-0.5 | 939 | 0.38 | 311 | 119 | 4 | 323 | 0.00 |
| 0.5-1 | 1707 | 0.72 | 304 | 221 | 7 | 316 | 0.00 |
| 1-2 | 1567 | 1.40 | 282 | 396 | 12 | 298 | 0.00 |
| 2-4 | 392 | 2.46 | 217 | 535 | 17 | 265 | 0.00 |
| 4-inf | 12 | 4.91 | 38 | 185 | 6 | 95 | 0.00 |

slope d log B / d log l: bins -0.50, per expert (g2>0, n=4864) -0.08 (H1: -1). Per-expert B_simple (g2>0) quantiles 10/25/50/75/90%: 261 / 289 / 309 / 322 / 332; experts with g2<=0: 0 of 4864

per layer: analysis/2026-12-09-moe-pingpong-noise/data/35b_norms/layers_from1000.csv
