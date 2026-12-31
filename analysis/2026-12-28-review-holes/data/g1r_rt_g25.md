<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log --win 100 SB_2c=5740329 SB=5726057 B_2c=5690936 -->

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SB_2c | 5740329 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.1049 ± 0.0075 | +0.0961 ± 0.0012 | +0.0866 ± 0.0007 | +0.0806 ± 0.0005 | +0.0759 ± 0.0004 | -0.0048 ± 0.0001 | 0.530 (0.530); 499 coded steps | 0.704 |  | 1000: 2.5061 (+0.0750) |
| SB | 5726057 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0078 ± 0.0009 | -0.0062 ± 0.0004 | -0.0028 ± 0.0003 | -0.0013 ± 0.0002 | -0.0000 ± 0.0001 | +0.0011 ± 0.0002 | 1.000 (1.000); 499 coded steps | 0.574 |  | 1000: 2.4305 (-0.0006) |
| B_2c | 5690936 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0013 ± 0.0003 | +0.0003 ± 0.0002 | +0.0027 ± 0.0002 | +0.0034 ± 0.0002 | +0.0040 ± 0.0001 | +0.0005 ± 0.0002 | 0.772 (0.770); 499 coded steps | 0.687 |  | 1000: 2.4357 (+0.0046) |
