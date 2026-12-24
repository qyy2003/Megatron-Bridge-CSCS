# Two-phase exchange: forecast from the bench's measured moments

Written by `scripts/snapshot_forecast.py data/snapshot_raw data/snapshot_summary`; do not edit. One datacenter's own message, basis
`cur`, every bin at B's cap. Bits per value. "late" = windows from step 400 on.

## F.1 Today's message: measured against the model

Measured = the bench's dictionary arm at cf 1, ratio 1 (datacenter A's gradient, step sqrt(12) x the
full batch's noise rms), with table cost and 128 side bits per message. Model = both datacenters.

| window | plain coder: bits | entropy | model | bucketed coder: bits | entropy | model | bucketed saves | values left out (no noise) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 104 | 1.469 | 1.468 | 1.551 | 1.330 | 1.326 | 1.415 | 0.138 (9.4%) | 0.26% |
| 494 | 1.338 | 1.338 | 1.381 | 1.181 | 1.178 | 1.213 | 0.157 (11.8%) | 0.02% |
| 1004 | 1.272 | 1.272 | 1.299 | 1.101 | 1.099 | 1.112 | 0.172 (13.5%) | 0.01% |
| late | 1.305 | 1.305 | 1.340 | 1.141 | 1.139 | 1.162 | 0.164 (12.6%) | 0.02% |

## F.2 Snapshot after k of 32 micro-batches (model on the measured moments)

Cells: dictionary bits / index bits (plain coder) / index bits (bucketed coder). The decoded gradient
has today's error in every cell. The noise of a partial batch is assumed to scale as 32 / k.

**Window 104** (one message: model 1.55, bucketed 1.42)

| k \ snapshot step / final step | 0.25 | 0.5 | 1 | no index: dictionary bits |
|---|---:|---:|---:|---:|
| 16 | 3.57 / 1.10 / 0.87 | 2.61 / 1.12 / 0.89 | 1.77 / 1.18 / 0.96 | - |
| 20 | 3.46 / 0.99 / 0.73 | 2.51 / 1.02 / 0.77 | 1.69 / 1.11 / 0.88 | 2.63 (89% of the values) |
| 24 | 3.38 / 0.86 / 0.59 | 2.44 / 0.91 / 0.65 | 1.63 / 1.05 / 0.81 | 1.81 |
| 26 | 3.35 / 0.78 / 0.52 | 2.41 / 0.85 / 0.59 | 1.61 / 1.02 / 0.77 | 1.65 |
| 28 | 3.31 / 0.69 / 0.43 | 2.38 / 0.79 / 0.52 | 1.59 / 0.99 / 0.74 | 1.55 |
| 30 | 3.29 / 0.57 / 0.34 | 2.35 / 0.71 / 0.45 | 1.57 / 0.96 / 0.70 | 1.47 |

**Window 494** (one message: model 1.38, bucketed 1.21)

| k \ snapshot step / final step | 0.25 | 0.5 | 1 | no index: dictionary bits |
|---|---:|---:|---:|---:|
| 16 | 3.40 / 1.06 / 0.81 | 2.46 / 1.07 / 0.83 | 1.64 / 1.12 / 0.89 | - |
| 20 | 3.27 / 0.96 / 0.70 | 2.34 / 0.99 / 0.73 | 1.55 / 1.07 / 0.83 | 2.03 (97% of the values) |
| 24 | 3.17 / 0.84 / 0.58 | 2.24 / 0.89 / 0.63 | 1.48 / 1.02 / 0.77 | 1.51 |
| 26 | 3.12 / 0.77 / 0.51 | 2.20 / 0.84 / 0.57 | 1.45 / 0.99 / 0.74 | 1.39 |
| 28 | 3.08 / 0.68 / 0.43 | 2.17 / 0.77 / 0.51 | 1.42 / 0.96 / 0.71 | 1.31 |
| 30 | 3.05 / 0.56 / 0.33 | 2.13 / 0.70 / 0.45 | 1.40 / 0.94 / 0.68 | 1.25 |

**Window 1004** (one message: model 1.30, bucketed 1.11)

| k \ snapshot step / final step | 0.25 | 0.5 | 1 | no index: dictionary bits |
|---|---:|---:|---:|---:|
| 16 | 3.32 / 1.03 / 0.78 | 2.38 / 1.05 / 0.80 | 1.58 / 1.09 / 0.85 | - |
| 20 | 3.18 / 0.94 / 0.68 | 2.25 / 0.97 / 0.71 | 1.48 / 1.04 / 0.80 | 1.74 (99% of the values) |
| 24 | 3.06 / 0.83 / 0.57 | 2.14 / 0.88 / 0.61 | 1.41 / 1.00 / 0.74 | 1.35 |
| 26 | 3.01 / 0.76 / 0.50 | 2.10 / 0.83 / 0.56 | 1.37 / 0.97 / 0.71 | 1.26 |
| 28 | 2.96 / 0.67 / 0.42 | 2.06 / 0.76 / 0.50 | 1.35 / 0.95 / 0.69 | 1.19 |
| 30 | 2.92 / 0.56 / 0.33 | 2.02 / 0.69 / 0.44 | 1.32 / 0.92 / 0.66 | 1.13 |

**Window late** (one message: model 1.34, bucketed 1.16)

| k \ snapshot step / final step | 0.25 | 0.5 | 1 | no index: dictionary bits |
|---|---:|---:|---:|---:|
| 16 | 3.36 / 1.05 / 0.80 | 2.42 / 1.06 / 0.82 | 1.61 / 1.11 / 0.87 | - |
| 20 | 3.22 / 0.95 / 0.69 | 2.29 / 0.98 / 0.72 | 1.51 / 1.06 / 0.81 | 1.88 (98% of the values) |
| 24 | 3.11 / 0.84 / 0.57 | 2.19 / 0.89 / 0.62 | 1.44 / 1.01 / 0.75 | 1.43 |
| 26 | 3.07 / 0.76 / 0.50 | 2.15 / 0.83 / 0.57 | 1.41 / 0.98 / 0.72 | 1.33 |
| 28 | 3.02 / 0.68 / 0.43 | 2.11 / 0.77 / 0.51 | 1.39 / 0.96 / 0.70 | 1.25 |
| 30 | 2.98 / 0.56 / 0.33 | 2.08 / 0.70 / 0.44 | 1.36 / 0.93 / 0.67 | 1.19 |
