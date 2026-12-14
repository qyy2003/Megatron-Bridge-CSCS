64 files, steps 1501-1512 (12), 21469 matrix ids, b = 256

Per kind (ratio of sums over matrices and steps)

| kind | matrices x steps | tr(Sigma) | abs(g)^2 | B_simple (sequences) | noise share of abs(G)^2 |
|---|---:|---:|---:|---:|---:|
| routed_expert | 245760 | 0.2184 | 0.0001261 | 1732 | 0.772 |
| shared_expert | 1440 | 0.1353 | 0.001406 | 96.18 | 0.158 |
| router | 480 | 0.4414 | 0.0003471 | 1272 | 0.713 |
| attention | 240 | 0.5226 | 0.003861 | 135.4 | 0.209 |
| gdn | 720 | 0.4145 | 0.002106 | 196.8 | 0.278 |
| mtp | 6312 | 0.03184 | 0.001176 | 27.08 | 0.050 |
| embed_out | 24 | 5.099 | 0.05802 | 87.88 | 0.147 |
| other | 2652 | 0.03855 | 0.0005534 | 69.65 | 0.120 |

per routed expert matrix: analysis/2026-12-09-moe-pingpong-noise/data/35b_norms/experts_from1500.csv
