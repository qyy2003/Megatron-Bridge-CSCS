Per-matrix (decoder layer x kind) B/GBS medians and median growth (each matrix weighted alike; MTP excluded)

| kind | stage | n | median B/GBS 500 | median B/GBS 1000 | median per-matrix growth | share of matrices growing |
|---|---|---:|---:|---:|---:|---:|
| all | all | 128 | 0.288 | 0.641 | 2.46 | 0.94 |
| all | s0 | 64 | 0.335 | 0.532 | 1.98 | 0.89 |
| all | s1 | 64 | 0.278 | 0.690 | 2.71 | 0.98 |
| attn qkv | all | 8 | 0.067 | 0.141 | 2.46 | 1.00 |
| attn qkv | s0 | 4 | 0.052 | 0.088 | 1.67 | 1.00 |
| attn qkv | s1 | 4 | 0.101 | 0.323 | 3.64 | 1.00 |
| attn proj | all | 8 | 0.191 | 0.267 | 1.84 | 1.00 |
| attn proj | s0 | 4 | 0.138 | 0.183 | 1.35 | 1.00 |
| attn proj | s1 | 4 | 0.261 | 0.573 | 2.72 | 1.00 |
| gdn in_proj | all | 24 | 0.176 | 0.254 | 1.77 | 0.92 |
| gdn in_proj | s0 | 12 | 0.099 | 0.134 | 1.73 | 0.83 |
| gdn in_proj | s1 | 12 | 0.273 | 0.481 | 1.83 | 1.00 |
| gdn out_proj | all | 24 | 0.148 | 0.311 | 2.43 | 0.88 |
| gdn out_proj | s0 | 12 | 0.103 | 0.230 | 2.52 | 0.83 |
| gdn out_proj | s1 | 12 | 0.209 | 0.478 | 2.43 | 0.92 |
| gdn out_proj + attn proj | all | 32 | 0.152 | 0.304 | 2.27 | 0.91 |
| gdn out_proj + attn proj | s0 | 16 | 0.103 | 0.225 | 2.13 | 0.88 |
| gdn out_proj + attn proj | s1 | 16 | 0.209 | 0.507 | 2.43 | 0.94 |
| mlp fc1 | all | 32 | 0.505 | 0.966 | 1.94 | 0.91 |
| mlp fc1 | s0 | 16 | 0.498 | 0.734 | 1.57 | 0.81 |
| mlp fc1 | s1 | 16 | 0.591 | 1.545 | 3.11 | 1.00 |
| mlp fc2 | all | 32 | 0.546 | 2.122 | 3.97 | 1.00 |
| mlp fc2 | s0 | 16 | 0.546 | 2.043 | 3.42 | 1.00 |
| mlp fc2 | s1 | 16 | 0.522 | 2.421 | 4.45 | 1.00 |

kinds (median per-matrix growth vs mean d uphill 5-50%, 501-600 -> 901-1000): n = 9, Pearson -0.12, Spearman -0.22 (H1 expects < 0)
