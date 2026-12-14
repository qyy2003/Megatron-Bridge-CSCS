64 files, steps 1001-1012 (12), 21469 matrix ids, b = 256

Per kind (ratio of sums over matrices and steps)

| kind | matrices x steps | tr(Sigma) | abs(g)^2 | B_simple (sequences) | noise share of abs(G)^2 |
|---|---:|---:|---:|---:|---:|
| routed_expert | 245760 | 0.3179 | 0.0002617 | 1214 | 0.703 |
| shared_expert | 1440 | 0.1295 | 0.001584 | 81.74 | 0.138 |
| router | 480 | 0.4465 | 0.0006076 | 734.9 | 0.589 |
| attention | 240 | 0.6659 | 0.008175 | 81.46 | 0.137 |
| gdn | 720 | 0.6692 | 0.00416 | 160.9 | 0.239 |
| mtp | 6312 | 0.04074 | 0.001383 | 29.46 | 0.054 |
| embed_out | 24 | 5.054 | 0.06237 | 81.04 | 0.137 |
| other | 2652 | 0.03227 | 0.00039 | 82.73 | 0.139 |

per routed expert matrix: analysis/2026-12-09-moe-pingpong-noise/data/35b_norms/experts_from1000.csv
