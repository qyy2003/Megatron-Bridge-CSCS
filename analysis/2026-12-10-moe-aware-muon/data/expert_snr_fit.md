# Per-expert noise scale vs load, 35B-A3B stage 0 (layers 0-20)

## window from 1000: 10752 expert matrices, g2 <= 0 in 338 (3.1%)

load l 10/50/90%: 0.111 / 0.74 / 2.13; min 0 max 10.2
B_simple (g2 > 0) 10/50/90%: 1.16e+03 / 5.02e+03 / 2.1e+04

| y | slope on log l | R^2 | residual std (factor) | n |
|---|---:|---:|---:|---:|
| log B_simple | -0.414 | 0.178 | x3.09 | 10414 |
| log tr_sigma | 0.707 | 0.395 | x3.20 | 10732 |
| log g2 | 1.104 | 0.412 | x5.33 | 10414 |
| log B, linear_fc1.weight only | -0.434 | 0.213 | x2.85 | 5141 |
| log B, linear_fc2.weight only | -0.384 | 0.177 | x2.90 | 5273 |

Rule multipliers (10/50/90%; mean):
- 1/sqrt(1+B/GBS) (one-step SNR): 0.154 / 0.304 / 0.554; mean 0.333
- 1/sqrt(1+|w|^2 B/GBS) (momentum SNR, static signal): 0.668 / 0.878 / 0.967; mean 0.841
- (l)^0.25 (token rule, measured exponent), clipped to [0.25, 2]: 0.607 / 0.938 / 1.21; mean 0.921
- (l)^0.5 (naive iid-token rule), clipped to [0.25, 2]: 0.368 / 0.879 / 1.47; mean 0.908

## window from 1500: 10752 expert matrices, g2 <= 0 in 656 (6.1%)

load l 10/50/90%: 0.136 / 0.781 / 2.17; min 0 max 8.18
B_simple (g2 > 0) 10/50/90%: 1.65e+03 / 7.88e+03 / 3.69e+04

| y | slope on log l | R^2 | residual std (factor) | n |
|---|---:|---:|---:|---:|
| log B_simple | -0.436 | 0.186 | x3.15 | 10096 |
| log tr_sigma | 0.628 | 0.235 | x4.90 | 10718 |
| log g2 | 1.013 | 0.285 | x7.53 | 10096 |
| log B, linear_fc1.weight only | -0.448 | 0.216 | x2.87 | 4958 |
| log B, linear_fc2.weight only | -0.412 | 0.218 | x2.72 | 5138 |

Rule multipliers (10/50/90%; mean):
- 1/sqrt(1+B/GBS) (one-step SNR): 0.117 / 0.247 / 0.486; mean 0.277
- 1/sqrt(1+|w|^2 B/GBS) (momentum SNR, static signal): 0.56 / 0.826 / 0.954; mean 0.787
- (l)^0.25 (token rule, measured exponent), clipped to [0.25, 2]: 0.64 / 0.952 / 1.22; mean 0.935
- (l)^0.5 (naive iid-token rule), clipped to [0.25, 2]: 0.41 / 0.906 / 1.48; mean 0.930

## Persistence 1,001-1,012 -> 1,501-1,512 (same matrix, n = 10752)

| quantity | Pearson r of logs | n |
|---|---:|---:|
| load | 0.725 | 10714 |
| tr_sigma | 0.924 | 9844 |
| g2 | 0.852 | 9844 |
| B_simple | 0.668 | 9844 |
| B_simple residual after load | 0.592 | 9844 |

expert matrices with load < 0.1 in both windows: 504 of 10752

## Floor and signal shares by load bin (stage 0; floor at equal step ~ sqrt(tr_sigma))

| window | l bin | matrices | share of sum sqrt(tr_sigma) | share of sum g2 (g2 > 0) | median B_simple |
|---|---|---:|---:|---:|---:|
| 1000 | 0-0.25 | 2098 | 0.093 | 0.049 | 11037 |
| 1000 | 0.25-0.5 | 1874 | 0.133 | 0.064 | 8742 |
| 1000 | 0.5-1 | 2692 | 0.250 | 0.131 | 5978 |
| 1000 | 1-2 | 2834 | 0.337 | 0.348 | 3201 |
| 1000 | 2-4 | 1052 | 0.162 | 0.356 | 1869 |
| 1000 | 4-inf | 202 | 0.025 | 0.052 | 1295 |
| 1500 | 0-0.25 | 1912 | 0.094 | 0.016 | 18215 |
| 1500 | 0.25-0.5 | 1748 | 0.131 | 0.034 | 14140 |
| 1500 | 0.5-1 | 2832 | 0.248 | 0.113 | 9189 |
| 1500 | 1-2 | 2962 | 0.334 | 0.307 | 5134 |
| 1500 | 2-4 | 1168 | 0.179 | 0.489 | 2758 |
| 1500 | 4-inf | 130 | 0.013 | 0.041 | 2475 |
