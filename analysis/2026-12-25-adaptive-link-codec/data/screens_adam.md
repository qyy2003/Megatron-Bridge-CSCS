# Brief A1 screens: 100 steps (501-600) on debug, window 541-600

Written by `scripts/screen_line_adam.py` (one line per screen, appended by the driver `scripts/screen_driver_a1.sh` when the job has left the queue). Reference: the control 5566130 (Muon and Adam part exact). Gap: mean paired per-step train lm-loss gap ± Newey-West (lag 10) s.e.; bits per value: all coded steps; e_U, d_noise, |dv|/|v| (second moment against the shadow Adam state), |eps|/|A|: over the window (definitions: the script's docstring).

| id | job | scheme | bits/value Adam part | coded tensors | gap vs control 5566130 | gap 501 | adam_mismatch max | e_U(shadow) | e_U(shadow) / d_noise | e_U(1-step) / d_noise | \|dv\|/\|v\| window | last step | \|eps\|/\|A\| | skipped / nan | ms/step | last step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| K | 5712406 | `K:0.05 + EF` | 0.448 | 0.417 | +0.0034 ± 0.0003 | +0.000000 | 0 | 0.6334 | 2.018 | 1.049 | 0.2136 | 0.2036 | 0.475 | 0 | 8000 | 600 |
| V | 5712407 | `V:2 + EF` | 1.468 | 1.439 | +0.0032 ± 0.0004 | +0.000000 | 0 | 0.2662 | 0.998 | 1.022 | 0.6444 | 0.6591 | 0.718 | 0 | 7993 | 600 |
| E | 5712407 | `E:1.87 + EF` | 1.519 | 1.491 | +0.0051 ± 0.0006 | +0.000000 | 0 | 0.3718 | 1.496 | 1.214 | 0.3952 | 0.3809 | 0.640 | 0 | 7996 | 600 |
| QS | 5712407 | `QS:2` | 1.110 | 1.080 | +0.0052 ± 0.0004 | +0.000000 | 0 | 0.5304 | 1.645 | 0.630 | 0.6632 | 0.6981 | 0.000 | 0 | 7933 | 600 |
| Q | 5712407 | `Q:4:g128` | 3.622 | 3.598 | +0.0001 ± 0.0002 | +0.000000 | 0 | 0.1811 | 0.602 | 0.234 | 0.0314 | 0.0335 | 0.000 | 0 | 8013 | 600 |
| S | 5712407 | `S + EF` | 1.047 | 1.017 | -0.0008 ± 0.0002 | +0.000000 | 0 | 0.3968 | 1.381 | 1.064 | 0.6732 | 0.7099 | 0.525 | 0 | 8029 | 600 |
