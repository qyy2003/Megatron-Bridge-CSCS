<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log --win 100 T_500=5707434 L_500=5707437 -->

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T_500 | 5707434 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0019 ± 0.0006 | +0.0034 ± 0.0003 | +0.0063 ± 0.0003 | +0.0070 ± 0.0002 | +0.0077 ± 0.0001 | +0.0006 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.291 | 0.0500 | 1000: 2.4388 (+0.0077) |
| L_500 | 5707437 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0044 ± 0.0020 | +0.0215 ± 0.0011 | +0.0288 ± 0.0004 | +0.0325 ± 0.0003 | +0.0351 ± 0.0002 | +0.0025 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.720 | 0.0500 | 1000: 2.4671 (+0.0360) |
