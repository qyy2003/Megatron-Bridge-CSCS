### Seed controls: whole-gradient lag cosines, flip step, fronts

| seed | first whole lag-1 < 0 from step 21: raw / 5-step / 10 in a row | 401-500: lag-1 / lag-2 / alternating (hill) | 901-1000: lag-1 / lag-2 / alternating (hill) | front ≥ 0.9 at 490 (481-500) (uphill 25-50% / 50-100%) | front ≥ 0.9 at 990 (981-1000) (uphill 25-50% / 50-100%) |
|---|---|---|---|---|---|
| s0 | 57 / 57 / 57 (crossing 56.1) | -0.793 / +0.561 / 0.681 (0.677) | -0.796 / +0.680 / 0.739 (0.738) | 50% (0.952 / 0.838) | 50% (0.907 / 0.771) |
| s4321 | 55 / 55 / 55 (crossing 54.6) | -0.806 / +0.580 / 0.697 (0.693) | -0.815 / +0.702 / 0.759 (0.759) | 50% (0.955 / 0.845) | 50% (0.913 / 0.779) |
| s8765 | 58 / 57 / 57 (crossing 56.1) | -0.790 / +0.551 / 0.674 (0.671) | -0.696 / +0.597 / 0.647 (0.647) | 50% (0.956 / 0.847) | 50% (0.909 / 0.773) |
| mean [min, max] | 56.7 [55.0, 58.0] | -0.797 [-0.806, -0.790] / +0.564 [+0.551, +0.580] / 0.684 [0.674, 0.697] | -0.769 [-0.815, -0.696] / +0.660 [+0.597, +0.702] / 0.715 [0.647, 0.759] | values: 50%, 50%, 50% | values: 50%, 50%, 50% |

Sources (lags; monitor):
- s0: lags 5553596 (full GRADSTAT; records 1-2000 (2000), 101 matrices); 160 files, lags [1, 2, 4, 8], duplicate keys 0; fronts 5566130 (monitor lines 1-1000, offset +0, K 1, width 20)
- s4321: lags 5708350 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5708350 (monitor lines 1-1000, offset +0, K 1, width 20)
- s8765: lags 5708354 (norm recorder + lags; records 1-1000 (1000), 101 matrices); 800 files, lags [1, 2, 4, 8], duplicate keys 0, instance 1: 101 matrices, largest rel. diff to instance 0 |G|^2 0.0e+00, lag-1 0.0e+00; fronts 5708354 (monitor lines 1-1000, offset +0, K 1, width 20)

Alternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).
