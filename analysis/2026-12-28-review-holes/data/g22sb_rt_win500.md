<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max3000-ppmon-from1000-5707219.log --win 500 S_h=5733851 SB_h=5734165 -->

| run | job | steps | checks | gap 1001-1500 | gap 1501-2000 | gap 2001-2500 | gap 2501-3000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S_h | 5733851 | 1001-2000 (1000) | gap at 1001 +0.008498 (NOT EXACT); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0109 ± 0.0001 | +0.0090 ± 0.0001 |  |  | -0.0004 ± 0.0001 | 1.001 (1.001); 999 coded steps | 0.780 |  | 1500: 2.2909 (+0.0100); 2000: 2.2129 (+0.0084) |
| SB_h | 5734165 | 1001-3000 (2000) | gap at 1001 -0.000174 (NOT EXACT); skipped 0, nan 0; mismatch rows 0 of 49600 | +0.0015 ± 0.0001 | +0.0020 ± 0.0001 | +0.0021 ± 0.0000 | +0.0019 ± 0.0000 | -0.0003 ± 0.0001 | 1.000 (1.000); 1999 coded steps | 0.586 |  | 1500: 2.2821 (+0.0012); 2000: 2.2070 (+0.0025); 2500: 2.1506 (+0.0019); 3000: 2.1160 (+0.0015) |
