# G5b top-1% share, plain Transformer (g5a_share.py, 2026-12-31)

Command: `python3.11 -B analysis/2026-12-28-review-holes/scripts/g5a_share.py plain=5745189:5736051 lr3e-4=5745536:5566130 --win 501-600,551-600,501-550`

plain (5745189 vs 5736051): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 800; tracebacks 0; gap 502-600 mean +0.00007, max |gap| 0.00619
lr3e-4 (5745536 vs 5566130): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 1240; tracebacks 0; gap 502-600 mean -0.00004, max |gap| 0.00278

| run | steps (sampled) | G share T / U / M / L | N* share T / U / M / L |
|---|---|---|---|
| plain | 501-600 (10) | 0.978 / 0.016 / 0.005 / 0.001 | 0.946 / 0.034 / 0.016 / 0.004 |
| plain | 551-600 (5) | 0.981 / 0.014 / 0.004 / 0.001 | 0.956 / 0.028 / 0.013 / 0.003 |
| plain | 501-550 (5) | 0.975 / 0.018 / 0.005 / 0.002 | 0.936 / 0.040 / 0.019 / 0.005 |
| lr3e-4 | 501-600 (10) | 0.910 / 0.059 / 0.024 / 0.007 | 0.809 / 0.104 / 0.068 / 0.019 |
| lr3e-4 | 551-600 (5) | 0.913 / 0.056 / 0.024 / 0.007 | 0.818 / 0.098 / 0.067 / 0.018 |
| lr3e-4 | 501-550 (5) | 0.908 / 0.062 / 0.024 / 0.007 | 0.802 / 0.110 / 0.070 / 0.019 |
