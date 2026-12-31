<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log --win 100 B_lags=5740094 B_orig=5598743 SB_lags=5740095 SB_orig=5726057 -->

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_lags | 5740094 | 501-700 (200) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 4960 | -0.0069 ± 0.0005 | -0.0040 ± 0.0004 |  |  |  | +0.0025 ± 0.0007 | 1.423 (1.419); 199 coded steps | 0.568 |  |  |
| B_orig | 5598743 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0069 ± 0.0005 | -0.0038 ± 0.0004 | -0.0006 ± 0.0002 | +0.0011 ± 0.0002 | +0.0023 ± 0.0002 | +0.0011 ± 0.0002 | 1.417 (1.411); 499 coded steps | 0.571 |  | 1000: 2.4350 (+0.0039) |
| SB_lags | 5740095 | 501-700 (200) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 4960 | -0.0077 ± 0.0009 | -0.0063 ± 0.0004 |  |  |  | +0.0009 ± 0.0013 | 1.000 (1.000); 199 coded steps | 0.574 |  |  |
| SB_orig | 5726057 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0078 ± 0.0009 | -0.0062 ± 0.0004 | -0.0028 ± 0.0003 | -0.0013 ± 0.0002 | -0.0000 ± 0.0001 | +0.0011 ± 0.0002 | 1.000 (1.000); 499 coded steps | 0.574 |  | 1000: 2.4305 (-0.0006) |
