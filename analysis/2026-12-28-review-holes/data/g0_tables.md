### Sources and checks

- ctl (5566130): steps 1-1000 in the job log; first step 1 lm/mtp 1.261837E+01 / 1.261828E+01 vs control 1.261837E+01 / 1.261828E+01 (exact); skipped 0, nan 0
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon/logs/spectral_adapt K 1 offset 0 steps 1-1000
- B (5598743): steps 501-1000 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.011142 at 525
  codec CSV: {'files': 8, 'steps': '502-1000 (499)', 'rows/step': [31], 'parts/step': [122], 'values/step': [518062080], 'inst1 rel diff G2': 0.0, 'inst1 rel diff M2': 0.0}
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun/logs/spectral_adapt K 1 offset 500 steps 501-1000
- E (5690625): steps 501-1000 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.019898 at 526
  codec CSV: {'files': 8, 'steps': '502-1000 (499)', 'rows/step': [31], 'parts/step': [122], 'values/step': [518062080], 'inst1 rel diff G2': 0.0, 'inst1 rel diff M2': 0.0}
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcE1.89ef-gdp2-max1000-ppmon-from500/logs/spectral_adapt K 1 offset 500 steps 501-1000
- S (5707572): steps 501-1000 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.011311 at 503
  codec CSV: {'files': 8, 'steps': '502-1000 (499)', 'rows/step': [31], 'parts/step': [122], 'values/step': [518062080], 'inst1 rel diff G2': 0.0, 'inst1 rel diff M2': 0.0}
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcSef-gdp2-max1000-ppmon-from500/logs/spectral_adapt K 1 offset 500 steps 501-1000
- SB (5726057): steps 501-1000 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.012118 at 526
  codec CSV: {'files': 8, 'steps': '502-1000 (499)', 'rows/step': [31], 'parts/step': [122], 'values/step': [518062080], 'inst1 rel diff G2': 0.0, 'inst1 rel diff M2': 0.0}
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcSBef-gdp2-max1000-ppmon-from500/logs/spectral_adapt K 1 offset 500 steps 501-1000
- damp (5708349): steps 501-1000 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.033688 at 513
  ad: not available (no monitor log /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-damp0.01x0-gdp2-max1000-from500/logs/spectral_adapt/adapt_r*.csv)
- ctl-rerun (5733817): steps 501-700 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.004508 at 608
  recorder: {'files': 160, 'kind': 'norms', 'steps': '501-700 (200)', 'tracked': 101, 'dup': 0, 'lags': [1, 2], 'inst1_tracked': 101, 'inst_rel_diff_gg': 0.0, 'inst_rel_diff_l1': 0.0, 'mm_gm_matrices_per_step': [101]}
  monitor: /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gnorms-gdp2-max1000-ppmon-from500-g0/logs/spectral_adapt K 1 offset 500 steps 501-700
- damp-rerun (5733819): steps 501-700 in the job log; first step 501 lm/mtp 2.941169E+00 / 3.318473E+00 vs control 2.941169E+00 / 3.318473E+00 (exact); skipped 0, nan 0; 501-700: 200 common steps, 1 equal to every printed digit, largest |diff| -0.033665 at 513
  recorder: {'files': 160, 'kind': 'norms', 'steps': '501-700 (200)', 'tracked': 101, 'dup': 0, 'lags': [1, 2], 'inst1_tracked': 101, 'inst_rel_diff_gg': 0.0, 'inst_rel_diff_l1': 0.0, 'mm_gm_matrices_per_step': [101]}
  ad: not available (no monitor log /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-damp0.01x0-gnorms-gdp2-max1000-from500-g0/logs/spectral_adapt/adapt_r*.csv)
- ref (5553596): steps 1-2000 in the job log; first step 1 lm/mtp 1.261837E+01 / 1.261828E+01 vs control 1.261837E+01 / 1.261828E+01 (exact); skipped 0, nan 0; 501-700: 200 common steps, 0 equal to every printed digit, largest |diff| -0.006405 at 526
  recorder: {'files': 160, 'kind': 'stats', 'steps': '1-2000 (2000)', 'tracked': 101, 'dup': 0, 'lags': [1, 2, 4, 8], 'mm_gm_matrices_per_step': [0, 101]}
  ad: not available (no monitor log /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/spectral_adapt/adapt_r*.csv)
- damp-rerun against the original damp run 5708349: 200 common steps, 1 equal to every printed digit, largest |diff| +0.001392 at 643
- units at step 502 (same weights in every run up to run-to-run noise): control rerun recorder |G|^2 0.0396039, |M|^2 0.000116841; codec CSVs B G2 0.0396053 (1.0000), M2 0.000116843 (1.0000), E G2 0.0396136 (1.0002), M2 0.000116841 (1.0000), S G2 0.0395997 (0.9999), M2 0.000116844 (1.0000), SB G2 0.0395803 (0.9994), M2 0.000116844 (1.0000)

### Per 20-step block (indicators from step 502; |G|² and cos of the control from ctl-rerun 5733817)

| block | run | gap (run − ctl) | |G|² Muon | |G|² / ctl | cos(G_t, M_t−1) | Δcos vs ctl | lag-1 / lag-2 | uphill rank 1 / ≤1% / 1–2% / 2–5% |
|---|---|---|---|---|---|---|---|---|
| 501-520 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.04032 | 1.000 | -0.465 | +0.000 | -0.778 / +0.562 | 0.994 / 0.997 / 0.999 / 0.998 |
| 501-520 | B (5598743) | -0.0047 | 0.03739 | 0.928 | -0.457 | +0.008 | not recorded | 0.994 / 0.999 / 1.000 / 1.000 |
| 501-520 | E (5690625) | -0.0093 | 0.03395 | 0.842 | -0.440 | +0.025 | not recorded | 0.992 / 0.998 / 1.000 / 1.000 |
| 501-520 | S (5707572) | +0.0002 | 0.05941 | 1.474 | +0.480 | +0.945 | not recorded | 0.649 / 0.504 / 0.416 / 0.490 |
| 501-520 | SB (5726057) | -0.0023 | 0.01365 | 0.339 | -0.127 | +0.338 | not recorded | 0.907 / 0.916 / 0.927 / 0.921 |
| 501-520 | damp (5708349) | -0.0243 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 501-520 | ctl-rerun (5733817) | +0.0000 | 0.04032 | 1.000 | -0.465 | +0.000 | -0.778 / +0.562 | 0.994 / 0.997 / 0.999 / 0.998 |
| 501-520 | damp-rerun (5733819) | -0.0243 | 0.00455 | 0.113 | -0.025 | +0.440 | -0.103 / +0.076 | n/a (no monitor (no monitor log /capstor/scra) |
| 501-520 | ref (5553596) | +0.0014 | 0.04613 | 1.144 | -0.477 | -0.012 | -0.775 / +0.559 | n/a (no monitor (no monitor log /capstor/scra) |
| 521-540 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.03629 | 1.000 | -0.475 | +0.000 | -0.795 / +0.609 | 0.992 / 0.998 / 0.999 / 0.998 |
| 521-540 | B (5598743) | -0.0076 | 0.03397 | 0.936 | -0.471 | +0.004 | not recorded | 0.993 / 0.999 / 1.000 / 1.000 |
| 521-540 | E (5690625) | -0.0148 | 0.03078 | 0.848 | -0.453 | +0.021 | not recorded | 0.990 / 0.999 / 1.000 / 1.000 |
| 521-540 | S (5707572) | +0.0001 | 0.01372 | 0.378 | -0.072 | +0.402 | not recorded | 0.702 / 0.393 / 0.283 / 0.340 |
| 521-540 | SB (5726057) | -0.0095 | 0.00932 | 0.257 | -0.097 | +0.377 | not recorded | 0.923 / 0.940 / 0.934 / 0.923 |
| 521-540 | damp (5708349) | -0.0300 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 521-540 | ctl-rerun (5733817) | -0.0002 | 0.03629 | 1.000 | -0.475 | +0.000 | -0.795 / +0.609 | 0.993 / 0.998 / 0.999 / 0.998 |
| 521-540 | damp-rerun (5733819) | -0.0300 | 0.00612 | 0.169 | +0.003 | +0.478 | -0.424 / +0.413 | n/a (no monitor (no monitor log /capstor/scra) |
| 521-540 | ref (5553596) | -0.0014 | 0.03534 | 0.974 | -0.457 | +0.017 | -0.781 / +0.578 | n/a (no monitor (no monitor log /capstor/scra) |
| 541-560 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.03268 | 1.000 | -0.468 | +0.000 | -0.780 / +0.586 | 0.992 / 0.998 / 0.999 / 0.998 |
| 541-560 | B (5598743) | -0.0085 | 0.02924 | 0.895 | -0.457 | +0.010 | not recorded | 0.991 / 0.999 / 1.000 / 1.000 |
| 541-560 | E (5690625) | -0.0139 | 0.02745 | 0.840 | -0.447 | +0.021 | not recorded | 0.992 / 0.998 / 1.000 / 1.000 |
| 541-560 | S (5707572) | +0.0005 | 0.01162 | 0.356 | -0.059 | +0.409 | not recorded | 0.757 / 0.435 / 0.311 / 0.384 |
| 541-560 | SB (5726057) | -0.0099 | 0.01121 | 0.343 | -0.131 | +0.337 | not recorded | 0.933 / 0.944 / 0.950 / 0.940 |
| 541-560 | damp (5708349) | -0.0293 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 541-560 | ctl-rerun (5733817) | -0.0002 | 0.03268 | 1.000 | -0.468 | +0.000 | -0.780 / +0.586 | 0.991 / 0.998 / 0.998 / 0.998 |
| 541-560 | damp-rerun (5733819) | -0.0293 | 0.00674 | 0.206 | +0.015 | +0.483 | -0.440 / +0.407 | n/a (no monitor (no monitor log /capstor/scra) |
| 541-560 | ref (5553596) | -0.0008 | 0.03084 | 0.944 | -0.463 | +0.005 | -0.774 / +0.574 | n/a (no monitor (no monitor log /capstor/scra) |
| 561-580 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.02773 | 1.000 | -0.457 | +0.000 | -0.779 / +0.603 | 0.995 / 0.998 / 0.998 / 0.998 |
| 561-580 | B (5598743) | -0.0073 | 0.02636 | 0.951 | -0.457 | +0.000 | not recorded | 0.993 / 0.999 / 1.000 / 1.000 |
| 561-580 | E (5690625) | -0.0108 | 0.02388 | 0.861 | -0.434 | +0.023 | not recorded | 0.992 / 0.999 / 1.000 / 1.000 |
| 561-580 | S (5707572) | +0.0015 | 0.01064 | 0.384 | -0.147 | +0.310 | not recorded | 0.772 / 0.437 / 0.336 / 0.401 |
| 561-580 | SB (5726057) | -0.0091 | 0.01077 | 0.388 | -0.162 | +0.295 | not recorded | 0.930 / 0.951 / 0.955 / 0.948 |
| 561-580 | damp (5708349) | -0.0265 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 561-580 | ctl-rerun (5733817) | +0.0002 | 0.02773 | 1.000 | -0.457 | +0.000 | -0.779 / +0.603 | 0.994 / 0.998 / 0.998 / 0.998 |
| 561-580 | damp-rerun (5733819) | -0.0265 | 0.00829 | 0.299 | +0.004 | +0.461 | -0.506 / +0.470 | n/a (no monitor (no monitor log /capstor/scra) |
| 561-580 | ref (5553596) | +0.0004 | 0.02902 | 1.047 | -0.473 | -0.016 | -0.786 / +0.605 | n/a (no monitor (no monitor log /capstor/scra) |
| 581-600 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.02468 | 1.000 | -0.456 | +0.000 | -0.773 / +0.599 | 0.995 / 0.998 / 0.998 / 0.997 |
| 581-600 | B (5598743) | -0.0063 | 0.02266 | 0.918 | -0.443 | +0.013 | not recorded | 0.994 / 0.999 / 1.000 / 1.000 |
| 581-600 | E (5690625) | -0.0063 | 0.02482 | 1.005 | -0.444 | +0.012 | not recorded | 0.992 / 1.000 / 1.000 / 1.000 |
| 581-600 | S (5707572) | +0.0024 | 0.00953 | 0.386 | -0.210 | +0.245 | not recorded | 0.757 / 0.435 / 0.327 / 0.401 |
| 581-600 | SB (5726057) | -0.0079 | 0.01056 | 0.428 | -0.192 | +0.264 | not recorded | 0.939 / 0.956 / 0.959 / 0.952 |
| 581-600 | damp (5708349) | -0.0232 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 581-600 | ctl-rerun (5733817) | +0.0004 | 0.02468 | 1.000 | -0.456 | +0.000 | -0.773 / +0.599 | 0.994 / 0.998 / 0.998 / 0.997 |
| 581-600 | damp-rerun (5733819) | -0.0231 | 0.00877 | 0.355 | +0.016 | +0.472 | -0.518 / +0.479 | n/a (no monitor (no monitor log /capstor/scra) |
| 581-600 | ref (5553596) | +0.0002 | 0.02447 | 0.991 | -0.457 | -0.001 | -0.775 / +0.594 | n/a (no monitor (no monitor log /capstor/scra) |
| 601-620 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.02190 | 1.000 | -0.459 | +0.000 | -0.790 / +0.629 | 0.995 / 0.999 / 0.998 / 0.997 |
| 601-620 | B (5598743) | -0.0050 | 0.02291 | 1.046 | -0.462 | -0.003 | not recorded | 0.996 / 0.999 / 1.000 / 1.000 |
| 601-620 | E (5690625) | -0.0041 | 0.02127 | 0.971 | -0.432 | +0.027 | not recorded | 0.993 / 0.999 / 1.000 / 1.000 |
| 601-620 | S (5707572) | +0.0024 | 0.00894 | 0.408 | -0.248 | +0.212 | not recorded | 0.762 / 0.452 / 0.348 / 0.417 |
| 601-620 | SB (5726057) | -0.0075 | 0.01010 | 0.461 | -0.222 | +0.237 | not recorded | 0.937 / 0.955 / 0.963 / 0.953 |
| 601-620 | damp (5708349) | -0.0207 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 601-620 | ctl-rerun (5733817) | -0.0002 | 0.02190 | 1.000 | -0.459 | +0.000 | -0.790 / +0.629 | 0.996 / 0.999 / 0.998 / 0.997 |
| 601-620 | damp-rerun (5733819) | -0.0205 | 0.00994 | 0.454 | +0.004 | +0.464 | -0.556 / +0.511 | n/a (no monitor (no monitor log /capstor/scra) |
| 601-620 | ref (5553596) | +0.0002 | 0.02352 | 1.074 | -0.465 | -0.006 | -0.786 / +0.611 | n/a (no monitor (no monitor log /capstor/scra) |
| 621-640 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.02189 | 1.000 | -0.458 | +0.000 | -0.786 / +0.625 | 0.996 / 0.999 / 0.998 / 0.997 |
| 621-640 | B (5598743) | -0.0053 | 0.01970 | 0.900 | -0.441 | +0.017 | not recorded | 0.997 / 0.999 / 1.000 / 1.000 |
| 621-640 | E (5690625) | -0.0019 | 0.01984 | 0.906 | -0.427 | +0.031 | not recorded | 0.996 / 0.999 / 1.000 / 1.000 |
| 621-640 | S (5707572) | +0.0023 | 0.00838 | 0.383 | -0.261 | +0.197 | not recorded | 0.740 / 0.447 / 0.340 / 0.422 |
| 621-640 | SB (5726057) | -0.0074 | 0.00941 | 0.430 | -0.230 | +0.228 | not recorded | 0.942 / 0.950 / 0.958 / 0.949 |
| 621-640 | damp (5708349) | -0.0184 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 621-640 | ctl-rerun (5733817) | -0.0010 | 0.02189 | 1.000 | -0.458 | +0.000 | -0.786 / +0.625 | 0.996 / 0.999 / 0.998 / 0.997 |
| 621-640 | damp-rerun (5733819) | -0.0184 | 0.00990 | 0.452 | +0.022 | +0.480 | -0.507 / +0.469 | n/a (no monitor (no monitor log /capstor/scra) |
| 621-640 | ref (5553596) | -0.0008 | 0.02151 | 0.983 | -0.454 | +0.004 | -0.771 / +0.608 | n/a (no monitor (no monitor log /capstor/scra) |
| 641-660 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.02044 | 1.000 | -0.445 | +0.000 | -0.789 / +0.635 | 0.998 / 0.998 / 0.997 / 0.997 |
| 641-660 | B (5598743) | -0.0036 | 0.01926 | 0.942 | -0.446 | -0.001 | not recorded | 0.997 / 1.000 / 1.000 / 1.000 |
| 641-660 | E (5690625) | +0.0020 | 0.02046 | 1.001 | -0.436 | +0.009 | not recorded | 0.995 / 0.999 / 1.000 / 1.000 |
| 641-660 | S (5707572) | +0.0034 | 0.00835 | 0.408 | -0.276 | +0.169 | not recorded | 0.772 / 0.482 / 0.358 / 0.436 |
| 641-660 | SB (5726057) | -0.0060 | 0.00934 | 0.457 | -0.257 | +0.188 | not recorded | 0.943 / 0.955 / 0.966 / 0.954 |
| 641-660 | damp (5708349) | -0.0150 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 641-660 | ctl-rerun (5733817) | -0.0000 | 0.02044 | 1.000 | -0.445 | +0.000 | -0.789 / +0.635 | 0.995 / 0.998 / 0.998 / 0.997 |
| 641-660 | damp-rerun (5733819) | -0.0147 | 0.01118 | 0.547 | -0.016 | +0.429 | -0.609 / +0.559 | n/a (no monitor (no monitor log /capstor/scra) |
| 641-660 | ref (5553596) | -0.0012 | 0.01902 | 0.931 | -0.448 | -0.003 | -0.767 / +0.612 | n/a (no monitor (no monitor log /capstor/scra) |
| 661-680 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.01895 | 1.000 | -0.437 | +0.000 | -0.764 / +0.606 | 0.996 / 0.998 / 0.997 / 0.997 |
| 661-680 | B (5598743) | -0.0033 | 0.01812 | 0.956 | -0.435 | +0.003 | not recorded | 0.998 / 0.999 / 1.000 / 1.000 |
| 661-680 | E (5690625) | +0.0035 | 0.01747 | 0.922 | -0.416 | +0.022 | not recorded | 0.998 / 0.999 / 1.000 / 1.000 |
| 661-680 | S (5707572) | +0.0035 | 0.00763 | 0.403 | -0.265 | +0.172 | not recorded | 0.702 / 0.431 / 0.323 / 0.413 |
| 661-680 | SB (5726057) | -0.0056 | 0.00846 | 0.447 | -0.250 | +0.188 | not recorded | 0.940 / 0.948 / 0.954 / 0.944 |
| 661-680 | damp (5708349) | -0.0123 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 661-680 | ctl-rerun (5733817) | -0.0003 | 0.01895 | 1.000 | -0.437 | +0.000 | -0.764 / +0.606 | 0.997 / 0.998 / 0.997 / 0.997 |
| 661-680 | damp-rerun (5733819) | -0.0124 | 0.01046 | 0.552 | +0.011 | +0.448 | -0.563 / +0.514 | n/a (no monitor (no monitor log /capstor/scra) |
| 661-680 | ref (5553596) | -0.0012 | 0.01810 | 0.955 | -0.445 | -0.008 | -0.776 / +0.627 | n/a (no monitor (no monitor log /capstor/scra) |
| 681-700 | ctl (5566130) [ctl: loss, monitor; |G|², cos from ctl-rerun] | +0.0000 | 0.01678 | 1.000 | -0.437 | +0.000 | -0.742 / +0.595 | 0.997 / 0.998 / 0.997 / 0.997 |
| 681-700 | B (5598743) | -0.0018 | 0.01814 | 1.081 | -0.437 | -0.000 | not recorded | 0.998 / 0.999 / 1.000 / 1.000 |
| 681-700 | E (5690625) | +0.0068 | 0.01847 | 1.101 | -0.431 | +0.006 | not recorded | 0.998 / 0.999 / 1.000 / 1.000 |
| 681-700 | S (5707572) | +0.0043 | 0.00775 | 0.462 | -0.270 | +0.167 | not recorded | 0.714 / 0.443 / 0.336 / 0.423 |
| 681-700 | SB (5726057) | -0.0046 | 0.00803 | 0.478 | -0.258 | +0.179 | not recorded | 0.930 / 0.940 / 0.958 / 0.949 |
| 681-700 | damp (5708349) | -0.0092 | n/a (no |G|^2 source) | n/a | n/a | n/a | not recorded | n/a (no monitor (no monitor log /capstor/scra) |
| 681-700 | ctl-rerun (5733817) | -0.0003 | 0.01678 | 1.000 | -0.437 | +0.000 | -0.742 / +0.595 | 0.998 / 0.998 / 0.998 / 0.996 |
| 681-700 | damp-rerun (5733819) | -0.0094 | 0.01131 | 0.674 | +0.008 | +0.445 | -0.576 / +0.541 | n/a (no monitor (no monitor log /capstor/scra) |
| 681-700 | ref (5553596) | -0.0004 | 0.01707 | 1.018 | -0.444 | -0.007 | -0.766 / +0.599 | n/a (no monitor (no monitor log /capstor/scra) |

### Dip against the change of the oscillation measures (501-600; indicators pooled over 502-600, changes = run − control on the same steps; control |G|², cos from ctl-rerun)

| run | mean gap 501-600 | smallest block gap (block) | |G|² run / ctl − 1 | Δcos(G,M) | Δlag-1 / Δlag-2 | Δuphill rank 1 / ≤1% / 1–2% / 2–5% | codec e_G (rms) |
|---|---|---|---|---|---|---|---|
| control (|G|² 0.03226, cos -0.465, lag-1 / lag-2 -0.782 / +0.591; uphill 0.993 / 0.998 / 0.999 / 0.998) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B (5598743) | -0.0069 | -0.0085 (541-560) | -0.075 | +0.007 | not recorded | -0.000 / +0.001 / +0.001 / +0.002 | 0.270 |
| E (5690625) | -0.0110 | -0.0148 (521-540) | -0.128 | +0.021 | not recorded | -0.002 / +0.001 / +0.001 / +0.002 | 0.674 |
| S (5707572) | +0.0010 | +0.0001 (521-540) | -0.361 | +0.699 | not recorded | -0.265 / -0.558 / -0.665 / -0.596 | 1.027 |
| SB (5726057) | -0.0078 | -0.0099 (541-560) | -0.657 | +0.325 | not recorded | -0.067 / -0.056 / -0.054 / -0.061 | 0.988 |
| damp (5708349) | -0.0267 | -0.0300 (521-540) | -0.786 | +0.471 | +0.361 / -0.198 | n/a (no monitor) | n/a | ← |G|², cos from damp-rerun 5733819

Spearman rank correlation, across the runs that have the measure, of the dip size (−mean gap; −smallest block) with the measure's weakening (positive = the deeper dip goes with the weaker oscillation; with n = 4 or 5 runs only values near ±1 stand out):

- |G|² fall (−(run/ctl − 1)): n = 5: +0.50 (mean gap), +0.50 (smallest block); values B +0.075, E +0.128, S +0.361, SB +0.657, damp +0.786
- Δcos(G,M) (toward 0 = weaker): n = 5: -0.10 (mean gap), -0.10 (smallest block); values B +0.007, E +0.021, S +0.699, SB +0.325, damp +0.471
- Δlag-1 (toward 0 = weaker): n = 1 (damp), too few
- uphill drop rank 1 (−Δ): n = 4: -0.40 (mean gap), -0.40 (smallest block); values B +0.000, E +0.002, S +0.265, SB +0.067
- uphill drop ≤1% (−Δ): n = 4: -0.40 (mean gap), -0.40 (smallest block); values B -0.001, E -0.001, S +0.558, SB +0.056
- uphill drop 1–2% (−Δ): n = 4: -0.40 (mean gap), -0.40 (smallest block); values B -0.001, E -0.001, S +0.665, SB +0.054
- uphill drop 2–5% (−Δ): n = 4: -0.40 (mean gap), -0.40 (smallest block); values B -0.002, E -0.002, S +0.596, SB +0.061

Within each run over the 10 blocks 501-700: Pearson r of the block gap with the block's |G|² / ctl, Δcos(G,M), Δuphill (≤1%) and Δlag-1, all against the control on the same block (positive for |G|² / ctl and negative for the Δ of cos, lag-1 = the gap is lowest where the oscillation is weakest):

- B: |G|²/ctl +0.62, Δcos -0.37, Δuphill≤1% +0.29, Δlag-1 n/a (not recorded)
- E: |G|²/ctl +0.80, Δcos -0.44, Δuphill≤1% +0.38, Δlag-1 n/a (not recorded)
- S: |G|²/ctl -0.39, Δcos -0.74, Δuphill≤1% +0.08, Δlag-1 n/a (not recorded)
- SB: |G|²/ctl +0.34, Δcos -0.38, Δuphill≤1% -0.57, Δlag-1 n/a (not recorded)
- damp: |G|²/ctl n/a, Δcos n/a, Δuphill≤1% n/a, Δlag-1 n/a (not recorded)
- damp-rerun: |G|²/ctl +0.92, Δcos -0.62, Δuphill≤1% n/a, Δlag-1 -0.56

CSV: analysis/2026-12-28-review-holes/data/g0_blocks.csv
