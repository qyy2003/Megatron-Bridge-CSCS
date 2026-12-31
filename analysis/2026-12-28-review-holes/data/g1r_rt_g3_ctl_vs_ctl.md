<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max3000-ppmon-from1000-5707219.log --win 100 decay_ctl=5710664 const_twin=5710665 -->

| run | job | steps | checks | gap 2001-2100 | gap 2101-2200 | gap 2201-2300 | gap 2301-2400 | gap 2401-2500 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| decay_ctl | 5710664 | 2001-2500 (500) | gap at 2001 +0.000000 (exact); skipped 0, nan 0; no codec CSV flags | -0.0048 ± 0.0011 | -0.0175 ± 0.0013 | -0.0302 ± 0.0010 | -0.0410 ± 0.0009 | -0.0491 ± 0.0005 | -0.0081 ± 0.0003 |  |  |  | 2500: 2.0966 (-0.0521) |
| const_twin | 5710665 | 2001-2500 (500) | gap at 2001 +0.000000 (exact); skipped 0, nan 0; no codec CSV flags | +0.0000 ± 0.0000 | -0.0000 ± 0.0001 | +0.0000 ± 0.0001 | +0.0000 ± 0.0001 | +0.0000 ± 0.0001 | +0.0000 ± 0.0001 |  |  |  | 2500: 2.1491 (+0.0004) |
