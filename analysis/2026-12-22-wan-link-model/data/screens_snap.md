# Brief L1 screens: 100 steps (501-600) on debug, window 541-600

Written by `scripts/screen_line.py` (one line per screen, appended by the driver `scripts/screen_driver.sh` when the job has left the queue). Gaps: mean paired per-step train lm-loss gap ± Newey-West (lag 10) s.e.

| id | job | link | bits/value | gap vs ref 5598743 | gap vs control 5566130 | gap 501 | mom / basis mismatch max | mean send | drop2/A2 | skipped / nan | ms/step | last step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D1 | 5726143 | `5:acc:per:1` head snapshot 0.875:0.5 (k 28 of K 32; early bits/value 0.136, head error 0.47 x cap, partial batch 0.23 x cap) | 1.481 | +0.0019 ± 0.0003 (n 57) | -0.0054 ± 0.0005 (n 57) | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9816 | 597 |
| D2 | 5726143 | `5:acc:lag:1` head snapshot 0.875:0.5 (k 28 of K 32; early bits/value 0.136, head error 0.46 x cap, partial batch 0.23 x cap) | 1.505 | +0.0052 ± 0.0004 (n 48) | -0.0025 ± 0.0002 (n 48) | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9791 | 588 |
| D3 | 5726143 | `5:acc:lag:1` head snapshot 0.75:0.5 (k 24 of K 32; early bits/value 0.135, head error 0.66 x cap, partial batch 0.43 x cap) | 1.495 | +0.0052 ± 0.0002 | -0.0022 ± 0.0002 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9755 | 600 |
| D4 | 5726143 | `5:acc:lag:1` head snapshot 0.875:1 (k 28 of K 32; early bits/value 0.098, head error 1.19 x cap, partial batch 0.26 x cap) | 1.446 | +0.0037 ± 0.0004 | -0.0036 ± 0.0002 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9734 | 600 |
| D5 | 5726143 | `5:acc:lag:1` head snapshot 0.5:0.5 (k 16 of K 32; early bits/value 0.133, head error 0.99 x cap, partial batch 0.77 x cap) | 1.471 | +0.0051 ± 0.0002 | -0.0022 ± 0.0003 | +0.000000 | 0 / 0 | 1.000 | 0.0000 | 0 | 9745 | 600 |
