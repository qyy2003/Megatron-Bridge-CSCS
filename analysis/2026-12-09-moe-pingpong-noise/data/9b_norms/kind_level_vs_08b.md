0.8B GBS 512, per kind: B/GBS (ratio of sums) and pooled front, uphill 5-10/10-25/25-50/50-100

| front kind | noise kind | block | B/GBS | front | uphill |
|---|---|---|---:|---|---|
| MLP fc1 | mlp fc1 | 501-600 | 0.159 | 100% | 1.00 1.00 1.00 0.98 |
| MLP fc1 | mlp fc1 | 901-1000 | 0.324 | 100% | 1.00 1.00 1.00 0.95 |
| MLP fc2 | mlp fc2 | 501-600 | 0.076 | 50% | 1.00 1.00 0.98 0.88 |
| MLP fc2 | mlp fc2 | 901-1000 | 0.192 | 50% | 1.00 0.99 0.95 0.80 |
| GDN in_proj | gdn in_proj | 501-600 | 0.096 | 50% | 0.99 0.99 0.98 0.84 |
| GDN in_proj | gdn in_proj | 901-1000 | 0.136 | 50% | 0.99 0.97 0.92 0.75 |
| GDN out_proj + attn proj + eh_proj | gdn out_proj | 501-600 | 0.098 | 50% | 0.99 0.98 0.91 0.75 |
| GDN out_proj + attn proj + eh_proj | gdn out_proj | 901-1000 | 0.190 | 25% | 0.99 0.95 0.85 0.69 |
| attn K | attn qkv | 501-600 | 0.026 | 50% | 1.00 1.00 0.98 0.88 |
| attn K | attn qkv | 901-1000 | 0.046 | 50% | 1.00 0.98 0.93 0.79 |
| attn V | attn qkv | 501-600 | 0.026 | 50% | 1.00 0.98 0.91 0.70 |
| attn V | attn qkv | 901-1000 | 0.046 | 25% | 1.00 0.98 0.89 0.69 |
| attn Q | attn qkv | 501-600 | 0.026 | 25% | 0.98 0.91 0.77 0.59 |
| attn Q | attn qkv | 901-1000 | 0.046 | 10% | 0.94 0.85 0.71 0.58 |
| attn gate | attn qkv | 501-600 | 0.026 | 25% | 1.00 0.99 0.88 0.64 |
| attn gate | attn qkv | 901-1000 | 0.046 | 25% | 1.00 0.95 0.82 0.63 |
