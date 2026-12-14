
## from500: 32 files, 16 (rank, instance) pairs, steps 501-520 (20), 133 matrices of 319 gids, b = 256

- every rank has every step once: yes
- shard coverage = numel for every matrix x instance x step: yes
- reduced |G|^2 equal in both instances: max rel. diff 0.0e+00
- zero own-norm shards among matrices: 0

| kind | B_simple (seq) | 90% CI (step bootstrap) | B/GBS | noise share | halves | stage 0 B/GBS | stage 1 B/GBS | s1/s0 |
|---|---:|---|---:|---:|---|---:|---:|---:|
| all | 90 | 83-97 | 0.176 | 0.150 | 94 / 86 | 0.172 | 0.197 | 1.15 |
| decoder | 92 | 84-99 | 0.179 | 0.152 | 96 / 88 | 0.172 | 0.225 | 1.31 |
| attention | 33 | 30-36 | 0.064 | 0.060 | 33 / 33 | 0.060 | 0.111 | 1.87 |
| attn qkv | 29 | 26-33 | 0.056 | 0.053 | 29 / 29 | 0.052 | 0.092 | 1.78 |
| attn proj | 41 | 39-44 | 0.081 | 0.075 | 43 / 40 | 0.075 | 0.188 | 2.52 |
| gdn | 73 | 65-81 | 0.143 | 0.125 | 80 / 68 | 0.140 | 0.186 | 1.32 |
| gdn in_proj | 68 | 53-82 | 0.132 | 0.117 | 81 / 58 | 0.127 | 0.191 | 1.51 |
| gdn out_proj | 78 | 74-83 | 0.153 | 0.133 | 80 / 77 | 0.151 | 0.179 | 1.19 |
| gdn out_proj + attn proj | 71 | 67-75 | 0.140 | 0.122 | 73 / 70 | 0.137 | 0.181 | 1.32 |
| mlp | 218 | 209-229 | 0.427 | 0.299 | 214 / 223 | 0.541 | 0.274 | 0.51 |
| mlp fc1 | 264 | 253-277 | 0.516 | 0.341 | 260 / 268 | 0.634 | 0.338 | 0.53 |
| mlp fc2 | 178 | 171-187 | 0.349 | 0.258 | 175 / 183 | 0.450 | 0.226 | 0.50 |
| mtp | 39 | 38-41 | 0.077 | 0.071 | 41 / 37 | nan | 0.077 | nan |
| mtp eh_proj | 49 | 47-51 | 0.095 | 0.087 | 52 / 45 | nan | 0.095 | nan |
| mtp layer | 36 | 34-37 | 0.070 | 0.065 | 37 / 34 | nan | 0.070 | nan |

per-step B_simple (all): min 53, median 95, max 132, steps with |g|^2 <= 0: 0

## from1000: 32 files, 16 (rank, instance) pairs, steps 1001-1020 (20), 133 matrices of 319 gids, b = 256

- every rank has every step once: yes
- shard coverage = numel for every matrix x instance x step: yes
- reduced |G|^2 equal in both instances: max rel. diff 0.0e+00
- zero own-norm shards among matrices: 0

| kind | B_simple (seq) | 90% CI (step bootstrap) | B/GBS | noise share | halves | stage 0 B/GBS | stage 1 B/GBS | s1/s0 |
|---|---:|---|---:|---:|---|---:|---:|---:|
| all | 114 | 108-120 | 0.223 | 0.182 | 113 / 115 | 0.191 | 0.516 | 2.70 |
| decoder | 114 | 108-121 | 0.223 | 0.182 | 113 / 116 | 0.191 | 0.570 | 2.98 |
| attention | 54 | 51-58 | 0.106 | 0.096 | 52 / 56 | 0.095 | 0.351 | 3.70 |
| attn qkv | 48 | 45-51 | 0.094 | 0.086 | 46 / 51 | 0.082 | 0.322 | 3.93 |
| attn proj | 68 | 65-72 | 0.133 | 0.118 | 68 / 69 | 0.125 | 0.488 | 3.92 |
| gdn | 85 | 80-90 | 0.166 | 0.142 | 85 / 85 | 0.158 | 0.287 | 1.81 |
| gdn in_proj | 82 | 77-88 | 0.161 | 0.138 | 81 / 83 | 0.152 | 0.256 | 1.68 |
| gdn out_proj | 88 | 83-93 | 0.172 | 0.147 | 89 / 86 | 0.164 | 0.351 | 2.14 |
| gdn out_proj + attn proj | 83 | 78-87 | 0.161 | 0.139 | 83 / 82 | 0.153 | 0.377 | 2.45 |
| mlp | 442 | 422-463 | 0.862 | 0.463 | 451 / 433 | 0.837 | 0.915 | 1.09 |
| mlp fc1 | 417 | 398-437 | 0.815 | 0.449 | 421 / 413 | 0.730 | 1.097 | 1.50 |
| mlp fc2 | 530 | 503-559 | 1.034 | 0.508 | 559 / 503 | 1.789 | 0.696 | 0.39 |
| mtp | 93 | 89-99 | 0.183 | 0.154 | 97 / 90 | nan | 0.183 | nan |
| mtp eh_proj | 123 | 117-130 | 0.241 | 0.194 | 126 / 120 | nan | 0.241 | nan |
| mtp layer | 85 | 80-90 | 0.166 | 0.143 | 89 / 82 | nan | 0.166 | nan |

per-step B_simple (all): min 89, median 117, max 151, steps with |g|^2 <= 0: 0

## growth from500 -> from1000 (B_simple ratio; 90% CI from independent step bootstraps)

| kind | all | CI | stage 0 | stage 1 |
|---|---:|---|---:|---:|
| all | 1.26 | 1.15-1.39 | 1.11 | 2.62 |
| decoder | 1.24 | 1.13-1.37 | 1.11 | 2.53 |
| attention | 1.65 | 1.46-1.84 | 1.59 | 3.16 |
| attn qkv | 1.67 | 1.44-1.92 | 1.58 | 3.48 |
| attn proj | 1.65 | 1.51-1.79 | 1.67 | 2.60 |
| gdn | 1.16 | 1.03-1.32 | 1.13 | 1.55 |
| gdn in_proj | 1.22 | 0.99-1.54 | 1.20 | 1.34 |
| gdn out_proj | 1.12 | 1.04-1.21 | 1.09 | 1.96 |
| gdn out_proj + attn proj | 1.16 | 1.07-1.25 | 1.12 | 2.08 |
| mlp | 2.02 | 1.90-2.16 | 1.55 | 3.33 |
| mlp fc1 | 1.58 | 1.48-1.69 | 1.15 | 3.25 |
| mlp fc2 | 2.97 | 2.76-3.20 | 3.97 | 3.08 |
| mtp | 2.39 | 2.24-2.55 | nan | 2.39 |
| mtp eh_proj | 2.53 | 2.34-2.74 | nan | 2.53 |
| mtp layer | 2.39 | 2.24-2.55 | nan | 2.39 |

## per layer B_simple around the stage boundary (layers 12-19)

| layer | kind | from500 | from1000 |
|---|---|---:|---:|
| 12 | gdn in_proj | 48 | 58 |
| 12 | gdn out_proj | 50 | 114 |
| 12 | mlp fc1 | 253 | 314 |
| 12 | mlp fc2 | 368 | 1173 |
| 13 | gdn in_proj | 56 | 58 |
| 13 | gdn out_proj | 60 | 122 |
| 13 | mlp fc1 | 257 | 383 |
| 13 | mlp fc2 | 371 | 1215 |
| 14 | gdn in_proj | 78 | 43 |
| 14 | gdn out_proj | 55 | 101 |
| 14 | mlp fc1 | 260 | 416 |
| 14 | mlp fc2 | 352 | 1167 |
| 15 | attn proj | 123 | 157 |
| 15 | attn qkv | 55 | 77 |
| 15 | mlp fc1 | 314 | 535 |
| 15 | mlp fc2 | 412 | 1349 |
| 16 | gdn in_proj | 82 | 128 |
| 16 | gdn out_proj | 74 | 200 |
| 16 | mlp fc1 | 342 | 609 |
| 16 | mlp fc2 | 428 | 1573 |
| 17 | gdn in_proj | 67 | 71 |
| 17 | gdn out_proj | 73 | 154 |
| 17 | mlp fc1 | 348 | 686 |
| 17 | mlp fc2 | 433 | 1683 |
| 18 | gdn in_proj | 68 | 94 |
| 18 | gdn out_proj | 75 | 190 |
| 18 | mlp fc1 | 340 | 741 |
| 18 | mlp fc2 | 414 | 1666 |
| 19 | attn proj | 163 | 256 |
| 19 | attn qkv | 67 | 169 |
| 19 | mlp fc1 | 339 | 757 |
| 19 | mlp fc2 | 391 | 1569 |
