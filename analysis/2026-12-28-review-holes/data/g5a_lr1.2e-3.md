# G5a control at peak 1.2e-3 (5748784) beside 1.5e-4 / 3e-4 / 6e-4 (2026-12-31)

## Checks, loss per 100 steps, validation, cumulative LR at the flip (scripts/g5a_ctl.py, unchanged)

`python3.11 -B analysis/2026-12-28-review-holes/scripts/g5a_ctl.py 1.5e-4=5735456:0.5 6e-4=5735457:2 1.2e-3=5748784:4 --at 1.5e-4=81,3e-4=57,6e-4=39`; then `... g5a_ctl.py 1.2e-3=5748784:4 --at 1.2e-3=28` (and =29). The 'printed lr exactly ratio x ref' flag at step 411 is print rounding: 9.863999E-04 against 4 x 2.466000E-04.

```
1.5e-4 job 5735456: steps 1-1000 (1000); max skipped 0, max nan 0; lr/ref = 0.5 within 1e-6 rel at all steps: True (off: []); printed lr exactly ratio x ref in 1-500: True (off: []); lr at 500 / 501 / 1000: 1.500000E-04 / 1.500000E-04 / 1.499997E-04 (ref 3.000000E-04 / 2.999993E-04); lm and mtp equal to 5566130 at steps: [1, 2]
6e-4 job 5735457: steps 1-1000 (1000); max skipped 0, max nan 0; lr/ref = 2 within 1e-6 rel at all steps: True (off: []); printed lr exactly ratio x ref in 1-500: True (off: []); lr at 500 / 501 / 1000: 6.000000E-04 / 6.000000E-04 / 5.999985E-04 (ref 3.000000E-04 / 2.999993E-04); lm and mtp equal to 5566130 at steps: [1, 2]
1.2e-3 job 5748784: steps 1-1000 (1000); max skipped 0, max nan 0; lr/ref = 4 within 1e-6 rel at all steps: True (off: []); printed lr exactly ratio x ref in 1-500: False (off: [411]); lr at 500 / 501 / 1000: 1.200000E-03 / 1.200000E-03 / 1.199997E-03 (ref 3.000000E-04 / 2.999993E-04); lm and mtp equal to 5566130 at steps: [1, 2]

| steps | 3e-4 (5566130) | 1.5e-4 | 1.5e-4 - 3e-4 | 6e-4 | 6e-4 - 3e-4 | 1.2e-3 | 1.2e-3 - 3e-4 |
|---|---|---|---|---|---|---|---|
| 1-100 | 9.8955 | 10.7325 | +0.8370 | 9.0071 | -0.8885 | 8.1913 | -1.7042 |
| 101-200 | 5.6518 | 6.6441 | +0.9923 | 4.9797 | -0.6722 | 4.5013 | -1.1505 |
| 201-300 | 4.2021 | 4.8517 | +0.6496 | 3.7277 | -0.4744 | 3.3820 | -0.8201 |
| 301-400 | 3.4132 | 3.8912 | +0.4780 | 3.1133 | -0.3000 | 2.9291 | -0.4842 |
| 401-500 | 3.0266 | 3.3525 | +0.3260 | 2.8313 | -0.1953 | 2.7284 | -0.2982 |
| 501-600 | 2.8006 | 3.0456 | +0.2451 | 2.6647 | -0.1359 | 2.6029 | -0.1976 |
| 601-700 | 2.6518 | 2.8484 | +0.1966 | 2.5470 | -0.1048 | 2.5058 | -0.1460 |
| 701-800 | 2.5546 | 2.7208 | +0.1662 | 2.4699 | -0.0847 | 2.4381 | -0.1165 |
| 801-900 | 2.4864 | 2.6305 | +0.1441 | 2.4154 | -0.0710 | 2.3885 | -0.0979 |
| 901-1000 | 2.4305 | 2.5588 | +0.1283 | 2.3692 | -0.0613 | 2.3465 | -0.0840 |
| validation at 500 | 2.9114 | 3.1885 | +0.2771 | 2.7539 | -0.1575 | 2.6712 | -0.2403 |
| validation at 1000 | 2.4311 | 2.5531 | +0.1220 | 2.3727 | -0.0584 | 2.3507 | -0.0804 |

1.5e-4 at step 81: lr 2.430e-05, cumulative lr (sum 1..81) 9.9630e-04, lm loss 8.9027 (5-step mean 8.9866), grad norm 1.575
3e-4 at step 57: lr 3.420e-05, cumulative lr (sum 1..57) 9.9180e-04, lm loss 9.1130 (5-step mean 9.1772), grad norm 1.772
6e-4 at step 39: lr 4.680e-05, cumulative lr (sum 1..39) 9.3600e-04, lm loss 9.5281 (5-step mean 9.4781), grad norm 1.998
1.2e-3 at step 28: lr 6.720e-05, cumulative lr (sum 1..28) 9.7440e-04, lm loss 9.4963 (5-step mean 9.5906), grad norm 2.074
1.2e-3 at step 29: lr 6.960e-05, cumulative lr (sum 1..29) 1.0440e-03, lm loss 9.5537 (5-step mean 9.4850), grad norm 2.331
```

## Lags, flip, fronts per 100 steps

`python3.11 -B analysis/2026-12-24-horizon-seeds/scripts/seed_table.py controls lr3e-4=5566130:5553596 s4321=5708350 s8765=5708354 lr1.5e-4=5735456 lr6e-4=5735457 lr1.2e-3=5748784 --blocks 1-100,...,901-1000 --fronts 90,190,...,990` (mean row mixes rates and seeds: ignore it)

### Seed controls: whole-gradient lag cosines, flip step, fronts

| seed | first whole lag-1 < 0 from step 21: raw / 5-step / 10 in a row | 1-100: lag-1 / lag-2 / alternating (hill) | 101-200: lag-1 / lag-2 / alternating (hill) | 201-300: lag-1 / lag-2 / alternating (hill) | 301-400: lag-1 / lag-2 / alternating (hill) | 401-500: lag-1 / lag-2 / alternating (hill) | 501-600: lag-1 / lag-2 / alternating (hill) | 601-700: lag-1 / lag-2 / alternating (hill) | 701-800: lag-1 / lag-2 / alternating (hill) | 801-900: lag-1 / lag-2 / alternating (hill) | 901-1000: lag-1 / lag-2 / alternating (hill) | front ≥ 0.9 at 90 (81-100) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 190 (181-200) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 290 (281-300) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 390 (381-400) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 490 (481-500) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 590 (581-600) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 690 (681-700) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 790 (781-800) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 890 (881-900) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 990 (981-1000) (uphill 25-50% / 50-100%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lr3e-4 | 57 / 57 / 57 (crossing 56.1) | +0.115 / +0.635 / 0.263 (0.260) [lag-1 from 2; lag-2 from 3] | -0.743 / +0.655 / 0.710 (0.699) | -0.789 / +0.543 / 0.673 (0.666) | -0.803 / +0.557 / 0.684 (0.680) | -0.793 / +0.561 / 0.681 (0.677) | -0.778 / +0.578 / 0.682 (0.678) | -0.774 / +0.611 / 0.693 (0.693) | -0.797 / +0.668 / 0.735 (0.732) | -0.791 / +0.665 / 0.728 (0.728) | -0.796 / +0.680 / 0.739 (0.738) | rank 1 (0.132 / 0.112) | 10% (0.698 / 0.502) | 25% (0.844 / 0.691) | 50% (0.919 / 0.805) | 50% (0.952 / 0.838) | 50% (0.938 / 0.812) | 50% (0.931 / 0.800) | 50% (0.917 / 0.783) | 50% (0.921 / 0.788) | 50% (0.907 / 0.771) |
| s4321 | 55 / 55 / 55 (crossing 54.6) | +0.109 / +0.652 / 0.274 (0.271) [lag-1 from 2; lag-2 from 3] | -0.749 / +0.654 / 0.713 (0.702) | -0.793 / +0.547 / 0.672 (0.670) | -0.798 / +0.557 / 0.683 (0.678) | -0.806 / +0.580 / 0.697 (0.693) | -0.799 / +0.620 / 0.714 (0.709) | -0.818 / +0.667 / 0.744 (0.743) | -0.816 / +0.683 / 0.750 (0.750) | -0.818 / +0.698 / 0.759 (0.758) | -0.815 / +0.702 / 0.759 (0.759) | rank 1 (0.124 / 0.103) | 10% (0.693 / 0.498) | 25% (0.840 / 0.683) | 50% (0.920 / 0.801) | 50% (0.955 / 0.845) | 50% (0.938 / 0.812) | 50% (0.932 / 0.805) | 50% (0.926 / 0.795) | 50% (0.925 / 0.794) | 50% (0.913 / 0.779) |
| s8765 | 58 / 57 / 57 (crossing 56.1) | +0.126 / +0.636 / 0.258 (0.255) [lag-1 from 2; lag-2 from 3] | -0.751 / +0.647 / 0.707 (0.699) | -0.781 / +0.541 / 0.665 (0.661) | -0.786 / +0.541 / 0.667 (0.663) | -0.790 / +0.551 / 0.674 (0.671) | -0.795 / +0.599 / 0.703 (0.697) | -0.804 / +0.649 / 0.729 (0.726) | -0.800 / +0.666 / 0.734 (0.733) | -0.803 / +0.683 / 0.744 (0.743) | -0.696 / +0.597 / 0.647 (0.647) | rank 1 (0.120 / 0.098) | 10% (0.694 / 0.497) | 25% (0.842 / 0.690) | 50% (0.916 / 0.799) | 50% (0.956 / 0.847) | 50% (0.946 / 0.823) | 50% (0.937 / 0.810) | 50% (0.924 / 0.793) | 50% (0.924 / 0.792) | 50% (0.909 / 0.773) |
| lr1.5e-4 | 82 / 81 / 81 (crossing 80.9) | +0.446 / +0.631 / 0.092 (0.092) [lag-1 from 2; lag-2 from 3] | -0.793 / +0.767 / 0.788 (0.780) | -0.826 / +0.630 / 0.729 (0.728) | -0.835 / +0.611 / 0.728 (0.723) | -0.841 / +0.629 / 0.740 (0.735) | -0.845 / +0.664 / 0.760 (0.755) | -0.773 / +0.633 / 0.703 (0.703) | -0.839 / +0.713 / 0.779 (0.776) | -0.830 / +0.713 / 0.774 (0.772) | -0.823 / +0.712 / 0.768 (0.767) | none (0.001 / 0.014) | none (0.536 / 0.358) | 10% (0.765 / 0.590) | 25% (0.860 / 0.704) | 25% (0.894 / 0.768) | 50% (0.914 / 0.774) | 50% (0.922 / 0.778) | 50% (0.919 / 0.776) | 50% (0.909 / 0.767) | 50% (0.907 / 0.768) |
| lr6e-4 | 40 / 39 / 39 (crossing 38.7) | -0.034 / +0.589 / 0.317 (0.312) [lag-1 from 2; lag-2 from 3] | -0.759 / +0.500 / 0.642 (0.630) | -0.765 / +0.486 / 0.634 (0.626) | -0.796 / +0.539 / 0.671 (0.667) | -0.809 / +0.580 / 0.698 (0.694) | -0.822 / +0.633 / 0.730 (0.727) | -0.819 / +0.665 / 0.744 (0.742) | -0.804 / +0.677 / 0.743 (0.741) | -0.764 / +0.653 / 0.709 (0.708) | -0.819 / +0.705 / 0.763 (0.762) | 2% (0.378 / 0.266) | 25% (0.818 / 0.658) | 50% (0.905 / 0.783) | 50% (0.959 / 0.857) | 50% (0.967 / 0.872) | 50% (0.948 / 0.828) | 50% (0.932 / 0.803) | 50% (0.924 / 0.790) | 50% (0.913 / 0.775) | 50% (0.914 / 0.777) |
| lr1.2e-3 | 29 / 28 / 28 (crossing 27.7) | -0.152 / +0.493 / 0.329 (0.323) [lag-1 from 2; lag-2 from 3] | -0.736 / +0.444 / 0.597 (0.590) | -0.762 / +0.466 / 0.617 (0.614) | -0.762 / +0.507 / 0.640 (0.635) | -0.760 / +0.538 / 0.650 (0.649) | -0.537 / +0.413 / 0.476 (0.475) | -0.801 / +0.655 / 0.731 (0.728) | -0.807 / +0.679 / 0.744 (0.743) | -0.814 / +0.696 / 0.756 (0.755) | -0.812 / +0.700 / 0.757 (0.756) | 5% (0.553 / 0.366) | 25% (0.845 / 0.707) | 50% (0.946 / 0.839) | 50% (0.959 / 0.860) | 50% (0.962 / 0.863) | 50% (0.940 / 0.816) | 50% (0.929 / 0.799) | 50% (0.926 / 0.792) | 50% (0.911 / 0.772) | 50% (0.905 / 0.766) |
| mean [min, max] | 53.5 [29.0, 82.0] | +0.102 [-0.152, +0.446] / +0.606 [+0.493, +0.652] / 0.256 [0.092, 0.329] | -0.755 [-0.793, -0.736] / +0.611 [+0.444, +0.767] / 0.693 [0.597, 0.788] | -0.786 [-0.826, -0.762] / +0.536 [+0.466, +0.630] / 0.665 [0.617, 0.729] | -0.797 [-0.835, -0.762] / +0.552 [+0.507, +0.611] / 0.679 [0.640, 0.728] | -0.800 [-0.841, -0.760] / +0.573 [+0.538, +0.629] / 0.690 [0.650, 0.740] | -0.763 [-0.845, -0.537] / +0.584 [+0.413, +0.664] / 0.678 [0.476, 0.760] | -0.798 [-0.819, -0.773] / +0.647 [+0.611, +0.667] / 0.724 [0.693, 0.744] | -0.811 [-0.839, -0.797] / +0.681 [+0.666, +0.713] / 0.748 [0.734, 0.779] | -0.804 [-0.830, -0.764] / +0.685 [+0.653, +0.713] / 0.745 [0.709, 0.774] | -0.794 [-0.823, -0.696] / +0.683 [+0.597, +0.712] / 0.739 [0.647, 0.768] | values: rank 1, rank 1, rank 1, none, 2%, 5% | values: 10%, 10%, 10%, none, 25%, 25% | values: 25%, 25%, 25%, 10%, 50%, 50% | values: 50%, 50%, 50%, 25%, 50%, 50% | values: 50%, 50%, 50%, 25%, 50%, 50% | values: 50%, 50%, 50%, 50%, 50%, 50% | values: 50%, 50%, 50%, 50%, 50%, 50% | values: 50%, 50%, 50%, 50%, 50%, 50% | values: 50%, 50%, 50%, 50%, 50%, 50% | values: 50%, 50%, 50%, 50%, 50%, 50% |

Sources (lags; monitor):
- lr3e-4: lags 5553596 (full GRADSTAT; records 1-2000 (2000), 101 matrices); 160 files, lags [1, 2, 4, 8], duplicate keys 0; fronts 5566130 (monitor lines 1-1000, offset +0, K 1, width 20)
- s4321: lags 5708350 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5708350 (monitor lines 1-1000, offset +0, K 1, width 20)
- s8765: lags 5708354 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5708354 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr1.5e-4: lags 5735456 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735456 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr6e-4: lags 5735457 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735457 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr1.2e-3: lags 5748784 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5748784 (monitor lines 1-1000, offset +0, K 1, width 20)

Alternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).

## Per 20 steps around the flip

`... seed_table.py controls lr3e-4=5566130:5553596 lr1.5e-4=5735456 lr6e-4=5735457 lr1.2e-3=5748784 --blocks 2-20,21-40,41-60,61-80,81-100,101-120,121-140 --fronts 490`

### Seed controls: whole-gradient lag cosines, flip step, fronts

| seed | first whole lag-1 < 0 from step 21: raw / 5-step / 10 in a row | 2-20: lag-1 / lag-2 / alternating (hill) | 21-40: lag-1 / lag-2 / alternating (hill) | 41-60: lag-1 / lag-2 / alternating (hill) | 61-80: lag-1 / lag-2 / alternating (hill) | 81-100: lag-1 / lag-2 / alternating (hill) | 101-120: lag-1 / lag-2 / alternating (hill) | 121-140: lag-1 / lag-2 / alternating (hill) | front ≥ 0.9 at 490 (481-500) (uphill 25-50% / 50-100%) |
|---|---|---|---|---|---|---|---|---|---|
| lr3e-4 | 57 / 57 / 57 (crossing 56.1) | +0.243 / +0.233 / -0.003 (-0.005) [lag-2 from 3] | +0.757 / +0.741 / -0.009 (-0.008) | +0.554 / +0.761 / 0.127 (0.103) | -0.827 / +0.793 / 0.808 (0.810) | -0.786 / +0.691 / 0.745 (0.739) | -0.686 / +0.728 / 0.729 (0.707) | -0.735 / +0.666 / 0.708 (0.700) | 50% (0.952 / 0.838) |
| lr1.5e-4 | 82 / 81 / 81 (crossing 80.9) | +0.252 / +0.239 / -0.005 (-0.006) [lag-2 from 3] | +0.515 / +0.505 / -0.008 (-0.005) | +0.871 / +0.863 / 0.002 (-0.004) | +0.695 / +0.739 / 0.041 (0.022) | -0.779 / +0.823 / 0.761 (0.801) | -0.853 / +0.828 / 0.851 (0.840) | -0.798 / +0.776 / 0.790 (0.787) | 25% (0.894 / 0.768) |
| lr6e-4 | 40 / 39 / 39 (crossing 38.7) | +0.293 / +0.288 / -0.004 (-0.003) [lag-2 from 3] | +0.787 / +0.758 / -0.004 (-0.015) | -0.778 / +0.696 / 0.723 (0.737) | -0.712 / +0.595 / 0.694 (0.654) | -0.658 / +0.626 / 0.652 (0.642) | -0.768 / +0.509 / 0.664 (0.638) | -0.764 / +0.518 / 0.636 (0.641) | 50% (0.967 / 0.872) |
| lr1.2e-3 | 29 / 28 / 28 (crossing 27.7) | +0.467 / +0.453 / -0.014 (-0.007) [lag-2 from 3] | -0.395 / +0.550 / 0.478 (0.472) | -0.703 / +0.476 / 0.637 (0.590) | -0.619 / +0.416 / 0.530 (0.518) | -0.719 / +0.434 / 0.598 (0.576) | -0.750 / +0.471 / 0.616 (0.611) | -0.730 / +0.431 / 0.579 (0.580) | 50% (0.962 / 0.863) |
| mean [min, max] | 52.0 [29.0, 82.0] | +0.314 [+0.243, +0.467] / +0.303 [+0.233, +0.453] / -0.007 [-0.014, -0.003] | +0.416 [-0.395, +0.787] / +0.638 [+0.505, +0.758] / 0.114 [-0.009, 0.478] | -0.014 [-0.778, +0.871] / +0.699 [+0.476, +0.863] / 0.372 [0.002, 0.723] | -0.366 [-0.827, +0.695] / +0.636 [+0.416, +0.793] / 0.518 [0.041, 0.808] | -0.736 [-0.786, -0.658] / +0.643 [+0.434, +0.823] / 0.689 [0.598, 0.761] | -0.764 [-0.853, -0.686] / +0.634 [+0.471, +0.828] / 0.715 [0.616, 0.851] | -0.756 [-0.798, -0.730] / +0.598 [+0.431, +0.776] / 0.678 [0.579, 0.790] | values: 50%, 25%, 50%, 50% |

Sources (lags; monitor):
- lr3e-4: lags 5553596 (full GRADSTAT; records 1-2000 (2000), 101 matrices); 160 files, lags [1, 2, 4, 8], duplicate keys 0; fronts 5566130 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr1.5e-4: lags 5735456 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735456 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr6e-4: lags 5735457 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735457 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr1.2e-3: lags 5748784 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5748784 (monitor lines 1-1000, offset +0, K 1, width 20)

Alternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).

## Per 20 steps over 501-600 (1.2e-3 has grad-norm spikes at 511 / 553)

`... seed_table.py controls lr1.2e-3=5748784 lr6e-4=5735457 --blocks 501-520,521-540,541-560,561-580,581-600 --fronts 590`. (Do not pass overlapping blocks: a first call with 541-552 / 553-560 added printed 541-552 equal to 541-560.)

### Seed controls: whole-gradient lag cosines, flip step, fronts

| seed | first whole lag-1 < 0 from step 21: raw / 5-step / 10 in a row | 501-520: lag-1 / lag-2 / alternating (hill) | 521-540: lag-1 / lag-2 / alternating (hill) | 541-560: lag-1 / lag-2 / alternating (hill) | 561-580: lag-1 / lag-2 / alternating (hill) | 581-600: lag-1 / lag-2 / alternating (hill) | front ≥ 0.9 at 590 (581-600) (uphill 25-50% / 50-100%) |
|---|---|---|---|---|---|---|---|
| lr1.2e-3 | 29 / 28 / 28 (crossing 27.7) | -0.420 / +0.308 / 0.365 (0.364) | -0.764 / +0.585 / 0.682 (0.674) | -0.383 / +0.298 / 0.340 (0.340) | -0.625 / +0.495 / 0.563 (0.560) | -0.823 / +0.659 / 0.741 (0.741) | 50% (0.940 / 0.816) |
| lr6e-4 | 40 / 39 / 39 (crossing 38.7) | -0.821 / +0.615 / 0.723 (0.718) | -0.815 / +0.617 / 0.723 (0.716) | -0.821 / +0.632 / 0.721 (0.726) | -0.826 / +0.652 / 0.745 (0.739) | -0.827 / +0.664 / 0.748 (0.746) | 50% (0.948 / 0.828) |
| mean [min, max] | 34.5 [29.0, 40.0] | -0.621 [-0.821, -0.420] / +0.461 [+0.308, +0.615] / 0.544 [0.365, 0.723] | -0.789 [-0.815, -0.764] / +0.601 [+0.585, +0.617] / 0.702 [0.682, 0.723] | -0.602 [-0.821, -0.383] / +0.465 [+0.298, +0.632] / 0.530 [0.340, 0.721] | -0.726 [-0.826, -0.625] / +0.573 [+0.495, +0.652] / 0.654 [0.563, 0.745] | -0.825 [-0.827, -0.823] / +0.662 [+0.659, +0.664] / 0.744 [0.741, 0.748] | values: 50%, 50% |

Sources (lags; monitor):
- lr1.2e-3: lags 5748784 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5748784 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr6e-4: lags 5735457 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735457 (monitor lines 1-1000, offset +0, K 1, width 20)

Alternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).
