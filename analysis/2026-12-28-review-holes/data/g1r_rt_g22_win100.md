<!-- python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max3000-ppmon-from1000-5707219.log --win 100 S_h=5733851 SB_h=5734165 -->

| run | job | steps | checks | gap 1001-1100 | gap 1101-1200 | gap 1201-1300 | gap 1301-1400 | gap 1401-1500 | gap 1501-1600 | gap 1601-1700 | gap 1701-1800 | gap 1801-1900 | gap 1901-2000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S_h | 5733851 | 1001-2000 (1000) | gap at 1001 +0.008498 (NOT EXACT); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0107 ± 0.0005 | +0.0115 ± 0.0001 | +0.0114 ± 0.0001 | +0.0107 ± 0.0001 | +0.0104 ± 0.0001 | +0.0098 ± 0.0001 | +0.0093 ± 0.0001 | +0.0087 ± 0.0001 | +0.0088 ± 0.0001 | +0.0084 ± 0.0001 | -0.0004 ± 0.0001 | 1.001 (1.001); 999 coded steps | 0.780 |  | 1500: 2.2909 (+0.0100); 2000: 2.2129 (+0.0084) |
| SB_h | 5734165 | no step logged | | | | | | | | | | | | | | | | |
