# G5a runs from step 500 at 1.5e-4 / 6e-4 (and the 3e-4 reference), paired with each rate's control (run_table.py, 2026-12-31)

Gaps: mean paired lm-loss gap per 100 steps; the ± is run_table.py's Newey-West s.e., printed by the script, NOT the uncertainty (single runs: resolution = seed spread 0.0008 at 3e-4; none measured at 1.5e-4 / 6e-4).

## 1.5e-4 (control 5735456)

`python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gnorms-gdp2-max1000-ppmon-lr1.5e-4-5735456.log T=5744063 L=5744064 head=5744065 bulk=5744068`

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 5744063 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0020 ± 0.0006 | +0.0042 ± 0.0004 | +0.0068 ± 0.0004 | +0.0083 ± 0.0001 | +0.0090 ± 0.0001 | +0.0005 ± 0.0001 | 0.000 (0.000); 499 coded steps | 0.298 | 0.0500 | 1000: 2.5630 (+0.0099) |
| L | 5744064 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0080 ± 0.0025 | +0.0297 ± 0.0013 | +0.0382 ± 0.0006 | +0.0423 ± 0.0003 | +0.0445 ± 0.0002 | +0.0023 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.744 | 0.0500 | 1000: 2.6006 (+0.0475) |
| head | 5744065 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0738 ± 0.0036 | +0.0724 ± 0.0007 | +0.0639 ± 0.0007 | +0.0585 ± 0.0005 | +0.0536 ± 0.0003 | -0.0045 ± 0.0004 | 0.000 (0.000); 499 coded steps | 0.253 |  | 1000: 2.6075 (+0.0544) |
| bulk | 5744068 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0008 ± 0.0008 | -0.0006 ± 0.0002 | -0.0005 ± 0.0002 | +0.0005 ± 0.0001 | +0.0008 ± 0.0001 | +0.0002 ± 0.0001 | 0.000 (0.000); 499 coded steps | 0.691 |  | 1000: 2.5550 (+0.0019) |

## 6e-4 (control 5735457)

`python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gnorms-gdp2-max1000-ppmon-lr6e-4-5735457.log T=5744070 L=5744071 head=5744072 bulk=5744073`

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 5744070 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0018 ± 0.0006 | +0.0036 ± 0.0003 | +0.0059 ± 0.0002 | +0.0070 ± 0.0001 | +0.0074 ± 0.0001 | +0.0004 ± 0.0001 | 0.000 (0.000); 499 coded steps | 0.292 | 0.0500 | 1000: 2.3805 (+0.0078) |
| L | 5744071 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0030 ± 0.0017 | +0.0186 ± 0.0010 | +0.0257 ± 0.0004 | +0.0292 ± 0.0003 | +0.0318 ± 0.0002 | +0.0026 ± 0.0001 | 0.000 (0.000); 499 coded steps | 0.719 | 0.0500 | 1000: 2.4054 (+0.0327) |
| head | 5744072 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0712 ± 0.0033 | +0.0674 ± 0.0013 | +0.0596 ± 0.0008 | +0.0541 ± 0.0008 | +0.0507 ± 0.0004 | -0.0038 ± 0.0005 | 0.000 (0.000); 499 coded steps | 0.244 |  | 1000: 2.4199 (+0.0472) |
| bulk | 5744073 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0052 ± 0.0010 | +0.0036 ± 0.0002 | +0.0036 ± 0.0002 | +0.0028 ± 0.0002 | +0.0022 ± 0.0001 | -0.0006 ± 0.0001 | 0.000 (0.000); 499 coded steps | 0.690 |  | 1000: 2.3747 (+0.0019) |

## 3e-4 reference (control 5566130, the script's default)

`python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py T=5707434 L=5707437 head=5734157 bulk=5734158`

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T | 5707434 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0019 ± 0.0006 | +0.0034 ± 0.0003 | +0.0063 ± 0.0003 | +0.0070 ± 0.0002 | +0.0077 ± 0.0001 | +0.0006 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.291 | 0.0500 | 1000: 2.4388 (+0.0077) |
| L | 5707437 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0044 ± 0.0020 | +0.0215 ± 0.0011 | +0.0288 ± 0.0004 | +0.0325 ± 0.0003 | +0.0351 ± 0.0002 | +0.0025 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.720 | 0.0500 | 1000: 2.4671 (+0.0360) |
| head | 5734157 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0750 ± 0.0043 | +0.0681 ± 0.0013 | +0.0592 ± 0.0006 | +0.0541 ± 0.0006 | +0.0502 ± 0.0003 | -0.0037 ± 0.0005 | 0.000 (0.000); 499 coded steps | 0.248 |  | 1000: 2.4807 (+0.0496) |
| bulk | 5734158 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0043 ± 0.0008 | +0.0025 ± 0.0002 | +0.0026 ± 0.0001 | +0.0023 ± 0.0002 | +0.0024 ± 0.0001 | -0.0001 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.690 |  | 1000: 2.4332 (+0.0021) |

## Ratios per window (from the unrounded window means of the tables above; '-' = denominator <= 0)

| steps | L/T 1.5e-4 | L/T 3e-4 | L/T 6e-4 | head/bulk 1.5e-4 | head/bulk 3e-4 | head/bulk 6e-4 |
|---|---|---|---|---|---|---|
| 501-600 | - | - | - | 91.0 | 17.6 | 13.8 |
| 601-700 | 7.00 | 6.41 | 5.21 | - | 27.7 | 18.5 |
| 701-800 | 5.59 | 4.55 | 4.39 | - | 22.7 | 16.7 |
| 801-900 | 5.11 | 4.66 | 4.16 | 111.1 | 23.1 | 19.0 |
| 901-1000 | 4.97 | 4.55 | 4.29 | 63.6 | 21.1 | 22.8 |
| validation gap at 1,000 | 4.79 | 4.69 | 4.18 | 28.6 | 24.1 | 24.3 |
