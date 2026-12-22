# WAN link model: generated tables

Written by `scripts/link_model.py`; do not edit. 35B-A3B, 8 nodes (4 per datacenter), GBS 512,
Muon ZeRO-1 + GLOBAL_DP=2. Capacity is per direction, for the whole datacenter pair.

## 0. Inputs

| input | value | source |
|---|---:|---:|
| median step, iterations 101-500 | 13.46 s | steps.csv (muon-zero1-gdp2) |
| cross-datacenter all-reduce on Slingshot | 0.39 s kernel time, 58 calls per rank | nccl csv |
| step without the exchange, T0 | 13.07 s | difference |
| share of the step with an idle NIC | 0.75 | nic_phase.csv (< 5% of the peak) |
| forward/backward time, T_fb | 10.09 s (32 micro-batches of 0.32 s) | idle share x step |
| tiny all-reduces over a stage's 16 GPUs | 662 per step | nccl csv |
| intra-datacenter reduce-scatter | 0.35 s kernel time | nccl csv |
| Adam part, exact, per direction | 2.4 GB (up to 4.1) | two-point fit of the Dion runs |
| Muon matrices, bf16, per direction | 70.0 GB = 35.0e9 values | per-GPU volumes, stage 1 halved |

## 1. Bytes per direction per step

| scheme | GB | mean Gbit/s | basis |
|---|---:|---:|---:|
| Muon bf16, as measured (stage 1 synced twice) | 108.0 | 66.1 | measured |
| Muon bf16, after patch 0002 | 72.4 | 44.3 | estimate |
| Dion r=1/4, bf16 factors | 27.1 | 16.6 | measured |
| Dion r=1/16, bf16 factors | 9.9 | 6.0 | measured |
| Muon codec B:1.4+EF (1.42 bits) + exact Adam part | 8.6 | 5.2 | estimate, bits from 0.8B |
| Dion r=1/4 + factor coder (2.6 bits) + exact Adam part | 6.1 | 3.7 | estimate, bits from 0.8B |

## 2. Exposed transfer time against capacity

The message exists only when the last backward ends, so its transfer adds to the step:
seconds = 8 x GB / capacity; in brackets the slowdown against T0.

| scheme \ Gbit/s | 1 | 2.5 | 10 | 25 | 40 | 100 | 200 | 400 | 800 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muon bf16, as measured (stage 1 synced twice) | 864 | 346 | 86.42 (661%) | 34.57 (264%) | 21.60 (165%) | 8.64 (66%) | 4.32 (33%) | 2.16 (17%) | 1.08 (8%) |
| Muon bf16, after patch 0002 | 579 | 232 | 57.92 (443%) | 23.17 (177%) | 14.48 (111%) | 5.79 (44%) | 2.90 (22%) | 1.45 (11%) | 0.72 (6%) |
| Dion r=1/4, bf16 factors | 217 | 86.63 (663%) | 21.66 (166%) | 8.66 (66%) | 5.41 (41%) | 2.17 (17%) | 1.08 (8%) | 0.54 (4%) | 0.27 (2%) |
| Dion r=1/16, bf16 factors | 78.85 (603%) | 31.54 (241%) | 7.88 (60%) | 3.15 (24%) | 1.97 (15%) | 0.79 (6%) | 0.39 (3%) | 0.20 (2%) | 0.10 (1%) |
| Muon codec B:1.4+EF (1.42 bits) + exact Adam part | 68.50 (524%) | 27.40 (210%) | 6.85 (52%) | 2.74 (21%) | 1.71 (13%) | 0.69 (5%) | 0.34 (3%) | 0.17 (1%) | 0.09 (1%) |
| Dion r=1/4 + factor coder (2.6 bits) + exact Adam part | 48.69 (373%) | 19.48 (149%) | 4.87 (37%) | 1.95 (15%) | 1.22 (9%) | 0.49 (4%) | 0.24 (2%) | 0.12 (1%) | 0.06 (0%) |

| scheme | Gbit/s for 5% slowdown | for 1% |
|---|---:|---:|
| Muon bf16, as measured (stage 1 synced twice) | 1322 | 6612 |
| Muon bf16, after patch 0002 | 886 | 4431 |
| Dion r=1/4, bf16 factors | 331 | 1657 |
| Dion r=1/16, bf16 factors | 121 | 603 |
| Muon codec B:1.4+EF (1.42 bits) + exact Adam part | 105 | 524 |
| Dion r=1/4 + factor coder (2.6 bits) + exact Adam part | 75 | 373 |

## 3. Capacity for a 5% slowdown against model size and step time

Gbit/s = values x bits / (0.05 x step). Matrix values only; 16 bits (bf16) / 1.42 bits (codec).

| values \ step | 13.5 s | 5 s | 2 s | 1 s |
|---|---:|---:|---:|---:|
| 35e9 | 830 / 73 | 2,240 / 198 | 5,600 / 496 | 11,200 / 992 |
| 100e9 | 2,370 / 210 | 6,400 / 567 | 16,000 / 1,417 | 32,000 / 2,834 |
| 400e9 | 9,481 / 840 | 25,600 / 2,267 | 64,000 / 5,668 | 128,000 / 11,336 |
| 1000e9 | 23,704 / 2,099 | 64,000 / 5,668 | 160,000 / 14,170 | 320,000 / 28,340 |

## 4. Latency: seconds per step from serial exchanges

One exchange in which both sides send at once costs one one-way delay (RTT / 2). Assumption for
the tiny all-reduces: one RTT each (a tree over the 16 GPUs crosses the boundary up and down; a
ring would cross it four times), serial, on the forward path.

| item \ RTT ms | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 662 tiny all-reduces x 1 RTT | 0.66 (5%) | 1.32 (10%) | 3.31 (25%) | 6.62 (51%) | 13.23 (101%) | 33.08 (253%) | 66.16 (506%) |
| Muon: 58 bucket calls x RTT/2, if serial | 0.03 (0%) | 0.06 (0%) | 0.14 (1%) | 0.29 (2%) | 0.58 (4%) | 1.45 (11%) | 2.90 (22%) |
| Dion r=1/4: 16 calls x RTT/2, if serial | 0.01 (0%) | 0.02 (0%) | 0.04 (0%) | 0.08 (1%) | 0.16 (1%) | 0.39 (3%) | 0.78 (6%) |
| one coded message per step x RTT/2 | 0.00 | 0.00 | 0.00 | 0.01 (0%) | 0.01 (0%) | 0.03 (0%) | 0.05 (0%) |

## 5. Two-phase exchange: dictionary during compute, index in the critical window

Model: per value, per-datacenter noise variance 1 and signal variance q from the bench's noise
share per rank bin; every bin at B's cap (final step sqrt(12) x full-batch noise rms, error
variance 1/2). Bits = entropy of the dithered quantizer's symbols for a Gaussian input.

| window | model, one message | bench (B at the cap) | difference | model, coder conditioned on the dither |
|---|---:|---:|---:|---:|
| 494 | 1.39 | 1.35 | +0.04 | 1.22 |
| 1002 | 1.31 | 1.29 | +0.02 | 1.12 |

Window 1002. phi = share of the 32 micro-batches in the snapshot. Cells: dictionary bits /
index bits (bench's coder) / index bits (dither-conditioned coder). The decoded gradient has the
one-message codec's error in every cell; only the timing of the bits changes.

| phi \ snapshot step / final step | 0.25 | 0.35 | 0.5 | 0.71 | 1 | no index: dictionary bits |
|---|---:|---:|---:|---:|---:|---:|
| 16/32 = 0.50 | 3.33 / 1.04 / 0.78 | 2.87 / 1.04 / 0.79 | 2.39 / 1.05 / 0.80 | 1.96 / 1.07 / 0.82 | 1.59 / 1.10 / 0.85 | - |
| 20/32 = 0.62 | 3.19 / 0.95 / 0.68 | 2.73 / 0.95 / 0.69 | 2.26 / 0.97 / 0.71 | 1.84 / 1.00 / 0.74 | 1.49 / 1.05 / 0.80 | - |
| 24/32 = 0.75 | 3.08 / 0.83 / 0.56 | 2.62 / 0.85 / 0.58 | 2.16 / 0.88 / 0.61 | 1.75 / 0.93 / 0.66 | 1.42 / 1.00 / 0.74 | 1.38 |
| 26/32 = 0.81 | 3.03 / 0.76 / 0.49 | 2.57 / 0.78 / 0.51 | 2.11 / 0.83 / 0.55 | 1.71 / 0.89 / 0.62 | 1.38 / 0.97 / 0.71 | 1.28 |
| 28/32 = 0.88 | 2.98 / 0.67 / 0.41 | 2.53 / 0.71 / 0.44 | 2.07 / 0.77 / 0.50 | 1.68 / 0.85 / 0.58 | 1.36 / 0.95 / 0.68 | 1.20 |
| 30/32 = 0.94 | 2.94 / 0.56 / 0.32 | 2.49 / 0.61 / 0.36 | 2.04 / 0.69 / 0.43 | 1.65 / 0.80 / 0.53 | 1.33 / 0.92 / 0.66 | 1.15 |

### What it leaves exposed on a link

Exposed seconds per step = index / capacity + whatever part of the dictionary does not fit into
the window (K - k) x micro-batch time - snapshot cost (one extra intra-datacenter
reduce-scatter, 0.35 s). The exact Adam part stays in the critical window.
Best (snapshot, step ratio) per capacity. 35B volumes, bits per value from the 0.8B model.

| Gbit/s | one message | two-phase | one message, cond. coder | two-phase, cond. coder | no index (+ error feedback) |
|---|---:|---:|---:|---:|---:|
| 1 | 64.73 | 97.61 (k=30, 1.0, 2.3 b) | 58.16 | 88.20 (k=30, 1.0, 2.0 b) | 58.75 (k=30, -, 1.1 b) |
| 2.5 | 25.89 | 38.88 (k=30, 1.0, 2.3 b) | 23.26 | 35.11 (k=30, 1.0, 2.0 b) | 23.33 (k=30, -, 1.1 b) |
| 10 | 6.47 | 6.59 (k=16, 1.0, 2.7 b) | 5.82 | 5.75 (k=16, 1.0, 2.4 b) | 4.53 (k=24, -, 1.4 b) |
| 25 | 2.59 | 2.12 (k=20, 0.5, 3.2 b) | 2.33 | 1.75 (k=20, 0.5, 3.0 b) | 0.76 (k=24, -, 1.4 b) |
| 40 | 1.62 | 1.24 (k=24, 0.5, 3.0 b) | 1.45 | 1.01 (k=24, 0.5, 2.8 b) | 0.47 (k=24, -, 1.4 b) |
| 100 | 0.65 | 0.44 (k=28, 0.35, 3.2 b) | 0.58 | 0.34 (k=28, 0.35, 3.0 b) | 0.19 (k=24, -, 1.4 b) |
| 200 | 0.32 | 0.21 (k=28, 0.25, 3.7 b) | 0.29 | 0.17 (k=28, 0.25, 3.4 b) | 0.09 (k=24, -, 1.4 b) |
| 400 | 0.16 | 0.10 (k=30, 0.25, 3.5 b) | 0.15 | 0.08 (k=30, 0.25, 3.3 b) | 0.05 (k=24, -, 1.4 b) |
| 800 | 0.08 | 0.05 (k=30, 0.25, 3.5 b) | 0.07 | 0.04 (k=30, 0.25, 3.3 b) | 0.02 (k=24, -, 1.4 b) |

(k = micro-batches in the snapshot, then snapshot step / final step, then total bits per value. One message: 1.31 bits, 1.12 with the conditioned coder.)
