# G5a top-1% share: exact-gradient energy per band of N*'s basis (scripts/g5a_share.py; xdc_nb G2 / N2, X + EF nothing late, BINS_EVERY=10)

`python3.11 -B scripts/g5a_share.py lr1.5e-4=5744944:5735456 lr3e-4=5745536:5566130 lr6e-4=5744945:5735457 plain=5745189:5736051 B1.4ef-3e-4=5735469:5566130`

lr1.5e-4 (5744944 vs 5735456): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 1240; tracebacks 0; gap 502-600 mean +0.00029, max |gap| 0.00511
lr3e-4 (5745536 vs 5566130): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 1240; tracebacks 0; gap 502-600 mean -0.00004, max |gap| 0.00278
lr6e-4 (5744945 vs 5735457): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 1240; tracebacks 0; gap 502-600 mean -0.00009, max |gap| 0.00611
plain (5745189 vs 5736051): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.0000, max bits/value 0.000; mismatch rows 0 of 800; tracebacks 0; gap 502-600 mean +0.00007, max |gap| 0.00619
B1.4ef-3e-4 (5735469 vs 5566130): steps 501-600 (100); first-step lm gap +0.000000; lr equal at every step True; max skipped 0, nan 0; coded steps 99, max e_A 0.4395, max bits/value 1.488; mismatch rows 0 of 1240; tracebacks 0; gap 502-600 mean -0.00684, max |gap| 0.01179

| run | steps (sampled) | G share T / U / M / L | N* share T / U / M / L |
|---|---|---|---|
| lr1.5e-4 | 501-600 (10) | 0.915 / 0.055 / 0.023 / 0.007 | 0.809 / 0.101 / 0.070 / 0.020 |
| lr1.5e-4 | 551-600 (5) | 0.910 / 0.057 / 0.024 / 0.008 | 0.801 / 0.105 / 0.073 / 0.021 |
| lr3e-4 | 501-600 (10) | 0.910 / 0.059 / 0.024 / 0.007 | 0.809 / 0.104 / 0.068 / 0.019 |
| lr3e-4 | 551-600 (5) | 0.913 / 0.056 / 0.024 / 0.007 | 0.818 / 0.098 / 0.067 / 0.018 |
| lr6e-4 | 501-600 (10) | 0.908 / 0.059 / 0.026 / 0.007 | 0.792 / 0.111 / 0.077 / 0.020 |
| lr6e-4 | 551-600 (5) | 0.914 / 0.054 / 0.024 / 0.007 | 0.805 / 0.103 / 0.073 / 0.019 |
| plain | 501-600 (10) | 0.978 / 0.016 / 0.005 / 0.001 | 0.946 / 0.034 / 0.016 / 0.004 |
| plain | 551-600 (5) | 0.981 / 0.014 / 0.004 / 0.001 | 0.956 / 0.028 / 0.013 / 0.003 |
| B1.4ef-3e-4 | 501-600 (10) | 0.899 / 0.065 / 0.027 / 0.008 | 0.778 / 0.119 / 0.081 / 0.022 |
| B1.4ef-3e-4 | 551-600 (5) | 0.897 / 0.065 / 0.029 / 0.009 | 0.770 / 0.120 / 0.086 / 0.024 |
