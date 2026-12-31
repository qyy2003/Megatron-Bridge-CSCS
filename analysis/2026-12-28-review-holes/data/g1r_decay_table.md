<!-- python3.11 -B analysis/2026-12-24-adam-profiles-decay/scripts/decay_table.py decay=5710664 const=5710665 --ctl 5707219 --range 2001-2500 --block 100 -->

### D2 per 100-step block: learning rate, whole-gradient lags, alternating share, |G|², fronts

| block | run | lr first → last (job log) | lag-1 / lag-2 | alternating (hill) | |G|² Muon / all (mean per step) | fronts ≥ 0.9 of the windows | uphill 25-50% / 50-100% (block) |
|---|---|---|---|---|---|---|---|
| 2001-2100 | decay (5710664) | 2.9946e-04 → 2.4600e-04 | -0.790 / +0.695 [lag-1 from 2002; lag-2 from 2003] | 0.744 (0.742) | 0.006341 / 0.01181 | 25% 25% 25% 25% 10% | 0.826 / 0.693 |
| 2001-2100 | const (5710665) | 2.9999e-04 → 2.9999e-04 | -0.816 / +0.715 [lag-1 from 2002; lag-2 from 2003] | 0.765 (0.765) | 0.007664 / 0.01439 | 25% 25% 25% 25% 25% | 0.875 / 0.739 |
| 2101-2200 | decay (5710664) | 2.4546e-04 → 1.9200e-04 | -0.707 / +0.614 | 0.662 (0.660) | 0.004345 / 0.007860 | 10% 10% 10% 10% 5% | 0.737 / 0.622 |
| 2101-2200 | const (5710665) | 2.9999e-04 → 2.9999e-04 | -0.815 / +0.713 | 0.763 (0.764) | 0.007796 / 0.01467 | 25% 25% 25% 25% 25% | 0.870 / 0.736 |
| 2201-2300 | decay (5710664) | 1.9146e-04 → 1.3800e-04 | -0.532 / +0.425 | 0.480 (0.479) | 0.002739 / 0.004873 | 5% 5% 2% 2% 1% | 0.624 / 0.549 |
| 2201-2300 | const (5710665) | 2.9999e-04 → 2.9999e-04 | -0.817 / +0.715 | 0.766 (0.766) | 0.007904 / 0.01486 | 25% 25% 25% 25% 25% | 0.867 / 0.733 |
| 2301-2400 | decay (5710664) | 1.3746e-04 → 8.4000e-05 | -0.233 / +0.122 | 0.178 (0.177) | 0.001697 / 0.002960 | 1% 1% rank 1 rank 1 rank 1 | 0.516 / 0.486 |
| 2301-2400 | const (5710665) | 2.9999e-04 → 2.9999e-04 | -0.822 / +0.724 | 0.773 (0.773) | 0.008089 / 0.01511 | 25% 25% 25% 25% 25% | 0.868 / 0.734 |
| 2401-2500 | decay (5710664) | 8.3460e-05 → 3.0000e-05 | -0.009 / -0.016 | -0.004 (-0.004) | 0.001302 / 0.002244 | rank 1 rank 1 rank 1 none none | 0.420 / 0.427 |
| 2401-2500 | const (5710665) | 2.9999e-04 → 2.9999e-04 | -0.822 / +0.720 | 0.770 (0.771) | 0.008267 / 0.01548 | 25% 25% 25% 25% 25% | 0.869 / 0.734 |

Window width of the fronts: 20 steps, tiling the block.

### Paired train lm loss against the control (job 5707219), per 100-step block

| block | decay − ctl: mean ± s.e.; largest |diff| (step) | const − ctl: mean ± s.e.; largest |diff| (step) |
|---|---|---|
| 2001-2100 | -0.00478 ± 0.00107; -0.01087 (2100) | +0.00001 ± 0.00002; +0.00080 (2079) |
| 2101-2200 | -0.01753 ± 0.00125; -0.02386 (2194) | -0.00002 ± 0.00010; -0.00174 (2166) |
| 2201-2300 | -0.03016 ± 0.00104; -0.03613 (2298) | +0.00001 ± 0.00014; -0.00191 (2217) |
| 2301-2400 | -0.04099 ± 0.00087; -0.04645 (2399) | +0.00002 ± 0.00007; +0.00118 (2307) |
| 2401-2500 | -0.04914 ± 0.00054; -0.05231 (2496) | +0.00001 ± 0.00007; -0.00125 (2423) |

- decay: common steps 2001-2500 (all); first step 2001: lm 2.196528E+00 vs 2.196528E+00, mtp 2.509502E+00 vs 2.509502E+00 (exact); largest |diff| over them -0.052306 at step 2496; skipped 0, nan 0
- const: common steps 2001-2500 (all); first step 2001: lm 2.196528E+00 vs 2.196528E+00, mtp 2.509502E+00 vs 2.509502E+00 (exact); largest |diff| over them -0.001912 at step 2217; skipped 0, nan 0

### Validation lm loss at 2500 (decay against const only: same MAX_STEPS and evaluation history)

- decay: 2.0966
- const: 2.1491
- decay − const: -0.0525

### Learning-rate check: printed rate against 3e-5 + 2.7e-4 (1 − (s − S0)/500)

- decay (S0 = 2000): steps 2001-2500; at 2001 printed 2.994600e-04, formula 2.994600e-04; at 2500 printed 3.000000e-05, formula 3.000000e-05; largest relative deviation 4.3e-16 (7 printed digits: < 5e-7 expected)
