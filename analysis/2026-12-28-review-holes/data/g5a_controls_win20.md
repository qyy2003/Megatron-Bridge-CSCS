# G5a controls: lag-1 / lag-2 per 20 steps around the flip

Command: as g5a_controls_lags.md with `lr3e-4=5566130:5553596 lr1.5e-4=5735456 lr6e-4=5735457 --blocks 2-20,21-40,41-60,61-80,81-100,101-120,121-140 --fronts 490`.

### Seed controls: whole-gradient lag cosines, flip step, fronts

| seed | first whole lag-1 < 0 from step 21: raw / 5-step / 10 in a row | 2-20: lag-1 / lag-2 / alternating (hill) | 21-40: lag-1 / lag-2 / alternating (hill) | 41-60: lag-1 / lag-2 / alternating (hill) | 61-80: lag-1 / lag-2 / alternating (hill) | 81-100: lag-1 / lag-2 / alternating (hill) | 101-120: lag-1 / lag-2 / alternating (hill) | 121-140: lag-1 / lag-2 / alternating (hill) | front ≥ 0.9 at 490 (481-500) (uphill 25-50% / 50-100%) |
|---|---|---|---|---|---|---|---|---|---|
| lr3e-4 | 57 / 57 / 57 (crossing 56.1) | +0.243 / +0.233 / -0.003 (-0.005) [lag-2 from 3] | +0.757 / +0.741 / -0.009 (-0.008) | +0.554 / +0.761 / 0.127 (0.103) | -0.827 / +0.793 / 0.808 (0.810) | -0.786 / +0.691 / 0.745 (0.739) | -0.686 / +0.728 / 0.729 (0.707) | -0.735 / +0.666 / 0.708 (0.700) | 50% (0.952 / 0.838) |
| lr1.5e-4 | 82 / 81 / 81 (crossing 80.9) | +0.252 / +0.239 / -0.005 (-0.006) [lag-2 from 3] | +0.515 / +0.505 / -0.008 (-0.005) | +0.871 / +0.863 / 0.002 (-0.004) | +0.695 / +0.739 / 0.041 (0.022) | -0.779 / +0.823 / 0.761 (0.801) | -0.853 / +0.828 / 0.851 (0.840) | -0.798 / +0.776 / 0.790 (0.787) | 25% (0.894 / 0.768) |
| lr6e-4 | 40 / 39 / 39 (crossing 38.7) | +0.293 / +0.288 / -0.004 (-0.003) [lag-2 from 3] | +0.787 / +0.758 / -0.004 (-0.015) | -0.778 / +0.696 / 0.723 (0.737) | -0.712 / +0.595 / 0.694 (0.654) | -0.658 / +0.626 / 0.652 (0.642) | -0.768 / +0.509 / 0.664 (0.638) | -0.764 / +0.518 / 0.636 (0.641) | 50% (0.967 / 0.872) |
| mean [min, max] | 59.7 [40.0, 82.0] | +0.263 [+0.243, +0.293] / +0.253 [+0.233, +0.288] / -0.004 [-0.005, -0.003] | +0.686 [+0.515, +0.787] / +0.668 [+0.505, +0.758] / -0.007 [-0.009, -0.004] | +0.216 [-0.778, +0.871] / +0.773 [+0.696, +0.863] / 0.284 [0.002, 0.723] | -0.282 [-0.827, +0.695] / +0.709 [+0.595, +0.793] / 0.514 [0.041, 0.808] | -0.741 [-0.786, -0.658] / +0.713 [+0.626, +0.823] / 0.719 [0.652, 0.761] | -0.769 [-0.853, -0.686] / +0.688 [+0.509, +0.828] / 0.748 [0.664, 0.851] | -0.765 [-0.798, -0.735] / +0.654 [+0.518, +0.776] / 0.711 [0.636, 0.790] | values: 50%, 25%, 50% |

Sources (lags; monitor):
- lr3e-4: lags 5553596 (full GRADSTAT; records 1-2000 (2000), 101 matrices); 160 files, lags [1, 2, 4, 8], duplicate keys 0; fronts 5566130 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr1.5e-4: lags 5735456 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735456 (monitor lines 1-1000, offset +0, K 1, width 20)
- lr6e-4: lags 5735457 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5735457 (monitor lines 1-1000, offset +0, K 1, width 20)

Alternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).
