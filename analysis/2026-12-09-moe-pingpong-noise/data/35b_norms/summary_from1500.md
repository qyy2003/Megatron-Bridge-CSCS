## from1500: steps 1501-1512 (12), GBS 512, mean tokens per expert per step 65529

| kind | rows | B_simple (seq) | B_simple / GBS | noise share | B_simple steps 1st half / 2nd half |
|---|---:|---:|---:|---:|---|
| routed_expert | 245760 | 1732 | 3.38 | 0.772 | 1663 / 1805 |
| routed_expert@s0 | 129024 | 1995 | 3.90 | 0.796 | 1900 / 2100 |
| routed_expert@s1 | 116736 | 272 | 0.53 | 0.347 | 275 / 269 |
| shared_expert | 960 | 108 | 0.21 | 0.175 | 139 / 89 |
| shared_expert@s0 | 504 | 364 | 0.71 | 0.415 | 324 / 413 |
| shared_expert@s1 | 456 | 93 | 0.18 | 0.154 | 124 / 75 |
| router | 480 | 1272 | 2.48 | 0.713 | 1243 / 1301 |
| attention | 240 | 135 | 0.26 | 0.209 | 122 / 152 |
| gdn | 720 | 197 | 0.38 | 0.278 | 195 / 199 |
| dense | 960 | 157 | 0.31 | 0.235 | 146 / 170 |
| other | 3132 | 76 | 0.15 | 0.129 | 73 / 78 |
| mtp | 6312 | 27 | 0.05 | 0.050 | 25 / 29 |
| embed_out | 24 | 88 | 0.17 | 0.147 | 147 / 62 |

routed / shared = 16.0x

Routed experts, stage s0, by relative load l (per (layer, expert), fc1 + fc2; B_simple = ratio of sums in the bin)

| load bin | experts | mean l | B_simple (seq) | B x l | B x l / 32 | median per-expert B (g2>0) | share g2<=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-0.25 | 956 | 0.11 | 6378 | 717 | 22 | 15876 | 0.19 |
| 0.25-0.5 | 874 | 0.38 | 5372 | 2021 | 63 | 11664 | 0.06 |
| 0.5-1 | 1416 | 0.74 | 3726 | 2743 | 86 | 7185 | 0.04 |
| 1-2 | 1481 | 1.40 | 2364 | 3302 | 103 | 3982 | 0.02 |
| 2-4 | 584 | 2.59 | 1082 | 2806 | 88 | 1853 | 0.01 |
| 4-inf | 65 | 4.83 | 957 | 4620 | 144 | 1829 | 0.02 |

slope d log B / d log l: bins -0.56, per expert (g2>0, n=5060) -0.49 (H1: -1). Per-expert B_simple (g2>0) quantiles 10/25/50/75/90%: 1558 / 2925 / 6210 / 13463 / 28515; experts with g2<=0: 316 of 5376

Routed experts, stage s1, by relative load l (per (layer, expert), fc1 + fc2; B_simple = ratio of sums in the bin)

| load bin | experts | mean l | B_simple (seq) | B x l | B x l / 32 | median per-expert B (g2>0) | share g2<=0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0-0.25 | 396 | 0.17 | 323 | 56 | 2 | 330 | 0.00 |
| 0.25-0.5 | 1040 | 0.38 | 320 | 121 | 4 | 329 | 0.00 |
| 0.5-1 | 1468 | 0.72 | 316 | 228 | 7 | 324 | 0.00 |
| 1-2 | 1484 | 1.43 | 302 | 432 | 13 | 312 | 0.00 |
| 2-4 | 461 | 2.49 | 225 | 562 | 18 | 291 | 0.00 |
| 4-inf | 15 | 4.87 | 59 | 285 | 9 | 150 | 0.00 |

slope d log B / d log l: bins -0.41, per expert (g2>0, n=4864) -0.06 (H1: -1). Per-expert B_simple (g2>0) quantiles 10/25/50/75/90%: 282 / 305 / 319 / 329 / 337; experts with g2<=0: 0 of 4864

per layer: analysis/2026-12-09-moe-pingpong-noise/data/35b_norms/layers_from1500.csv
