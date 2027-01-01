# Brief N screen lines, 2027-01-01 (screen_line.py; windows: 2-node runs 501-1000, fast8 runs 510-881)

Written by `scripts/screen_line.py` (one line per screen, appended by the driver `scripts/screen_driver.sh` when the job has left the queue). Gaps: mean paired per-step train lm-loss gap ± Newey-West (lag 10) s.e.

| id | job | link | bits/value | gap vs ref 5598743 | gap vs control 5566130 | gap 501 | mom / basis mismatch max | mean send | drop2/A2 | skipped / nan | ms/step | last step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D3-adam | 5756979 | `5:acc:lag:1` head snapshot 0.75:0.5 (k 24 of K 32; early bits/value 0.133, head error 0.64 x cap, partial batch 0.42 x cap) Adam S + EF, link lag:1 (bits/value 1.046, mismatch 0) | 1.489 | +0.0083 ± 0.0002 | +0.0068 ± 0.0004 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9752 | 1000 |
| D5-adam | 5756980 | `5:acc:lag:1` head snapshot 0.5:0.5 (k 16 of K 32; early bits/value 0.131, head error 0.95 x cap, partial batch 0.74 x cap) Adam S + EF, link lag:1 (bits/value 1.046, mismatch 0) | 1.465 | +0.0091 ± 0.0002 | +0.0075 ± 0.0005 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9737 | 1000 |
| D5-adam-fast8r | 5760345 | `5:acc:lag:1` head snapshot 0.5:0.5 (k 4 of K 8; early bits/value 0.131, head error 0.95 x cap, partial batch 0.74 x cap) Adam S + EF, link lag:1 (bits/value 1.046, mismatch 0) | 1.465 | +0.0093 ± 0.0002 | +0.0065 ± 0.0006 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 2862 | 925 |
| D3-fast8 | 5761462 | `5:acc:lag:1` head snapshot 0.75:0.5 (k 6 of K 8; early bits/value 0.133, head error 0.65 x cap, partial batch 0.43 x cap) | 1.488 | +0.0050 ± 0.0002 | +0.0023 ± 0.0005 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 2858 | 928 |
| D5-fast8 | 5762388 | `5:acc:lag:1` head snapshot 0.5:0.5 (k 4 of K 8; early bits/value 0.131, head error 0.96 x cap, partial batch 0.74 x cap) | 1.464 | +0.0055 ± 0.0001 | +0.0027 ± 0.0006 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 2838 | 937 |
| FC-fast8 | 5759080 | - | 1.148 | +0.0061 ± 0.0004 | +0.0034 ± 0.0008 | +0.000000 | 0 / 0 | 0.731 | 0.0000 | 0 | 2739 | 948 |
| BH-fast8 | 5761115 | - hold (20 held) | 1.389 | +0.0174 ± 0.0015 | +0.0147 ± 0.0016 | +0.000000 | 0 / 0 | 0.946 | 0.0000 | 0 | 2744 | 920 |
| BO-fast8 | 5761931 | - | 1.450 | +0.0061 ± 0.0002 | +0.0033 ± 0.0006 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 2740 | 938 |
