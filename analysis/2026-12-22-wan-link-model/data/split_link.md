# Ways 1 and 2 on a link

Written by `scripts/split_link.py`; do not edit. Bits per value of the Muon matrices, plain coder
(bucketed coder in brackets), from the split probe (0.8B, 8 measured steps per run). "Noise" = the full
batch's noise variance = the error today's codec is allowed.

## L.1 Way 1 without a bulk index

plain = the decoded snapshot is used as it is; shrunk = times the best factor per bin (the probe's
number). Below 1.00 the bulk has less error than with today's codec. 2 (K / k - 1) + r^2 is the
plain decoder's value if a partial batch's noise scales as K / k.

| run | k | ratio | dictionary | index, head only | bulk left / noise: shrunk | plain | 2 (K/k - 1) + r^2 | head left / noise without its index (plain) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 16 | 0.5 | 2.420 (2.383) | 0.069 (0.057) | 1.289 | 2.253 | 2.250 | 2.29 |
| 500 | 16 | 1 | 1.612 (1.501) | 0.074 (0.063) | 1.496 | 3.003 | 3.000 | 3.04 |
| 500 | 24 | 0.5 | 2.220 (2.171) | 0.055 (0.041) | 0.686 | 0.911 | 0.917 | 0.88 |
| 500 | 24 | 1 | 1.459 (1.324) | 0.066 (0.052) | 1.045 | 1.661 | 1.667 | 1.63 |
| 500 | 28 | 0.5 | 2.143 (2.089) | 0.048 (0.033) | 0.457 | 0.542 | 0.536 | 0.53 |
| 500 | 28 | 1 | 1.403 (1.258) | 0.063 (0.047) | 0.891 | 1.292 | 1.286 | 1.28 |
| 1000 | 16 | 0.5 | 2.374 (2.337) | 0.065 (0.053) | 1.155 | 2.247 | 2.250 | 2.25 |
| 1000 | 16 | 1 | 1.574 (1.459) | 0.069 (0.057) | 1.330 | 2.997 | 3.000 | 3.00 |
| 1000 | 24 | 0.5 | 2.140 (2.088) | 0.053 (0.039) | 0.658 | 0.910 | 0.917 | 0.90 |
| 1000 | 24 | 1 | 1.399 (1.253) | 0.063 (0.049) | 0.981 | 1.660 | 1.667 | 1.65 |
| 1000 | 28 | 0.5 | 2.056 (1.997) | 0.047 (0.032) | 0.436 | 0.533 | 0.536 | 0.53 |
| 1000 | 28 | 1 | 1.338 (1.180) | 0.061 (0.045) | 0.838 | 1.283 | 1.286 | 1.28 |
| 1500 | 16 | 0.5 | 2.362 (2.324) | 0.064 (0.052) | 1.139 | 2.251 | 2.250 | 2.25 |
| 1500 | 16 | 1 | 1.564 (1.446) | 0.069 (0.056) | 1.305 | 3.001 | 3.000 | 3.00 |
| 1500 | 24 | 0.5 | 2.127 (2.074) | 0.053 (0.039) | 0.655 | 0.916 | 0.917 | 0.91 |
| 1500 | 24 | 1 | 1.389 (1.240) | 0.063 (0.048) | 0.967 | 1.666 | 1.667 | 1.66 |
| 1500 | 28 | 0.5 | 2.041 (1.981) | 0.047 (0.032) | 0.436 | 0.537 | 0.536 | 0.53 |
| 1500 | 28 | 1 | 1.328 (1.166) | 0.060 (0.044) | 0.827 | 1.287 | 1.286 | 1.28 |

## L.2 Way 2: today's message split into head and bulk

| run | one message | head (before the step) | bulk (during the next step) | e_O / d_noise per unit of f | largest deviation from linear in f |
|---|---:|---:|---:|---:|---:|
| 500 | 1.360 (1.206) | 0.100 (0.094) | 1.260 (1.112) | 0.116 | 6% |
| 1000 | 1.289 (1.121) | 0.086 (0.079) | 1.203 (1.042) | 0.089 | 11% |
| 1500 | 1.279 (1.107) | 0.084 (0.076) | 1.195 (1.031) | 0.083 | 13% |

## L.3 On a link: 35B-A3B, run 1000's bits

35.0 G matrix values and an exact Adam part of 2.36 GB per direction; step
13.46 s, of which forward-backward 10.09 s; one intra-datacenter reduce-scatter 0.35 s.
Seconds added per step. Way 1: best (k, ratio) with bulk left <= 1 (plain decoder); "spill" = part of
the dictionary that does not fit into its window. Way 2: f = share of the next step that runs before
the bulk has arrived.

| Gbit/s | one message | way 1 | way 2 | way 2: f | way 2: e_O / d_noise | of which the exact Adam part | Adam part's share of way 2's window |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2.5 | 25.62 | 36.10 (k=28, 0.5; spill 27.89) | - | 1.7: the bulk does not fit into a step | - | 7.55 | 86% |
| 5 | 12.81 | 16.97 (k=24, 0.5; spill 12.82) | 4.38 | 0.83 | 0.075 | 3.78 | 86% |
| 10 | 6.40 | 7.40 (k=24, 0.5; spill 5.32) | 2.19 | 0.42 | 0.037 | 1.89 | 86% |
| 25 | 2.56 | 1.66 (k=24, 0.5; spill 0.83) | 0.88 | 0.17 | 0.015 | 0.76 | 86% |
| 40 | 1.60 | 0.52 (k=24, 0.5; spill 0.00) | 0.55 | 0.10 | 0.009 | 0.47 | 86% |
| 100 | 0.64 | 0.21 (k=28, 0.5; spill 0.00) | 0.22 | 0.04 | 0.004 | 0.19 | 86% |
| 400 | 0.16 | 0.05 (k=28, 0.5; spill 0.00) | 0.05 | 0.01 | 0.001 | 0.05 | 86% |

Without the Adam part way 2 would expose 3.0 Gbit per direction (0.30 s at 10 Gbit/s), way 1 1.6 to 2.4 Gbit.
