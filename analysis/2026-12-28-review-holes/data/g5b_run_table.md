# G5b plain Transformer: run_table pairing (2026-12-31)

Plain: `python3.11 -B analysis/2026-12-28-review-holes/scripts/g5b_run_table.py --ctl logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gnorms-gdp2-max1000-ppmon-plain-5736051.log NT0.05=5743869 NL0.05=5743870 headlate=5743871 bulklate=5743872` (run_table.py with the mtp column optional: the plain logs have no `mtp_1 loss`, and run_table.py itself reports "no step logged" on them). Hybrid 3e-4: `python3.11 -B analysis/2026-12-24-band-noise-baselines/scripts/run_table.py NT0.05=5707434 NL0.05=5707437 headlate=5734157 bulklate=5734158` (the wrapper gives the identical table on these). The ± are run_table.py's Newey-West s.e., printed by the script: they are NOT the uncertainty of a single run (brief G rule); no seed spread exists for the plain model.

## Plain (control 5736051)

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NT0.05 | 5743869 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 8000 | -0.0018 ± 0.0008 | +0.0065 ± 0.0005 | +0.0103 ± 0.0005 | +0.0121 ± 0.0003 | +0.0135 ± 0.0003 | +0.0016 ± 0.0003 | 0.000 (0.000); 499 coded steps | 0.349 | 0.0500 | 1000: 2.5382 (+0.0159) |
| NL0.05 | 5743870 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 8000 | +0.0088 ± 0.0029 | +0.0368 ± 0.0014 | +0.0510 ± 0.0015 | +0.0621 ± 0.0010 | +0.0697 ± 0.0004 | +0.0074 ± 0.0006 | 0.000 (0.000); 499 coded steps | 0.792 | 0.0500 | 1000: 2.5957 (+0.0733) |
| headlate | 5743871 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 8000 | +0.0845 ± 0.0039 | +0.0861 ± 0.0010 | +0.0792 ± 0.0007 | +0.0735 ± 0.0005 | +0.0686 ± 0.0008 | -0.0044 ± 0.0005 | 0.000 (0.000); 499 coded steps | 0.259 |  | 1000: 2.5900 (+0.0677) |
| bulklate | 5743872 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 8000 | +0.0003 ± 0.0012 | -0.0032 ± 0.0003 | -0.0028 ± 0.0002 | -0.0031 ± 0.0002 | -0.0032 ± 0.0001 | -0.0001 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.699 |  | 1000: 2.5197 (-0.0027) |

## Hybrid 3e-4 (control 5566130)

| run | job | steps | checks | gap 501-600 | gap 601-700 | gap 701-800 | gap 801-900 | gap 901-1000 | slope last 200 /100 steps | bits/value (last window) | e_O shadow rms | lambda | validation (vs control) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NT0.05 | 5707434 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | -0.0019 ± 0.0006 | +0.0034 ± 0.0003 | +0.0063 ± 0.0003 | +0.0070 ± 0.0002 | +0.0077 ± 0.0001 | +0.0006 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.291 | 0.0500 | 1000: 2.4388 (+0.0077) |
| NL0.05 | 5707437 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0044 ± 0.0020 | +0.0215 ± 0.0011 | +0.0288 ± 0.0004 | +0.0325 ± 0.0003 | +0.0351 ± 0.0002 | +0.0025 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.720 | 0.0500 | 1000: 2.4671 (+0.0360) |
| headlate | 5734157 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0750 ± 0.0043 | +0.0681 ± 0.0013 | +0.0592 ± 0.0006 | +0.0541 ± 0.0006 | +0.0502 ± 0.0003 | -0.0037 ± 0.0005 | 0.000 (0.000); 499 coded steps | 0.248 |  | 1000: 2.4807 (+0.0496) |
| bulklate | 5734158 | 501-1000 (500) | gap at 501 +0.000000 (exact); skipped 0, nan 0; mismatch rows 0 of 12400 | +0.0043 ± 0.0008 | +0.0025 ± 0.0002 | +0.0026 ± 0.0001 | +0.0023 ± 0.0002 | +0.0024 ± 0.0001 | -0.0001 ± 0.0002 | 0.000 (0.000); 499 coded steps | 0.690 |  | 1000: 2.4332 (+0.0021) |
