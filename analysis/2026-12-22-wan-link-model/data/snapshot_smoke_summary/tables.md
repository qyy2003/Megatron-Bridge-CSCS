# Snapshot bench: summary

Written by `scripts/summarize_snapshot.py data/snapshot_smoke data/snapshot_smoke_summary`; do not edit. Source g = (G_A + G_B) / 2, snapshot
a = G_A (half of the batch, phi = 0.5), basis `cur`. cf = error variance / the source's noise variance.
Bits per value; "late" = windows from step 400 on.

## S.0 Data

| window | parts | (step, part) messages | values per step |
|---|---:|---:|---:|
| 494 | 8 | 32 | 43,057,152 |

## S.1 One message: measured against the model

| window | cf | plain: bits | entropy | model | entropy - model | bucketed: bits | entropy | model | error / (cf x noise) | noise share of g |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 494 | 0.5 | 1.382 | 1.382 | 1.429 | -0.047 | 1.229 | 1.227 | 1.269 | 0.999 | 0.069 |
| 494 | 1 | 1.108 | 1.108 | 1.156 | -0.048 | 0.903 | 0.901 | 0.933 | 1.000 | 0.069 |

## S.2 Two-phase: dictionary (early) and index (late)

Index share = index bits / the one message's bits at the same cf (plain coder, with overhead).

| window | cf | ratio | dictionary: bits | model | index: bits | entropy | model | index share | model share | index, bucketed: bits | model | residual / noise | model | error / (cf x noise) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 494 | 0.5 | 0.25 | 3.395 | 3.451 | 1.043 | 1.043 | 1.069 | 0.75 | 0.75 | 0.823 | 0.827 | 0.743 | 0.742 | 1.000 |
| 494 | 0.5 | 0.5 | 2.453 | 2.502 | 1.063 | 1.063 | 1.086 | 0.77 | 0.76 | 0.843 | 0.848 | 0.795 | 0.795 | 1.000 |
| 494 | 0.5 | 1 | 1.638 | 1.675 | 1.123 | 1.123 | 1.139 | 0.81 | 0.80 | 0.907 | 0.913 | 0.992 | 0.991 | 1.000 |
| 494 | 1 | 0.25 | 2.915 | 2.968 | 0.836 | 0.836 | 0.860 | 0.75 | 0.74 | 0.595 | 0.596 | 0.760 | 0.760 | 0.999 |
| 494 | 1 | 0.5 | 2.022 | 2.065 | 0.866 | 0.866 | 0.887 | 0.78 | 0.77 | 0.622 | 0.624 | 0.862 | 0.863 | 1.000 |
| 494 | 1 | 1 | 1.315 | 1.353 | 0.941 | 0.941 | 0.956 | 0.85 | 0.83 | 0.695 | 0.698 | 1.223 | 1.220 | 1.000 |

## S.3 Per rank bin (494, cf 0.5, ratio 0.5; entropies without overhead)

| bin | values | noise share of g | one: entropy | model | index: entropy | model | index, bucketed | model | residual / noise | share of the index bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.1% | 0.014 | 1.996 | 3.311 | 1.154 | 1.264 | 0.966 | 1.069 | 1.035 | 0% |
| to 1% | 1.0% | 0.086 | 1.727 | 2.515 | 1.134 | 1.236 | 0.946 | 1.034 | 0.940 | 1% |
| 1-2% | 1.2% | 0.204 | 1.659 | 2.025 | 1.123 | 1.191 | 0.928 | 0.978 | 0.798 | 1% |
| 2-5% | 3.6% | 0.303 | 1.578 | 1.781 | 1.114 | 1.164 | 0.912 | 0.944 | 0.786 | 4% |
| 5-10% | 5.8% | 0.459 | 1.489 | 1.575 | 1.095 | 1.129 | 0.884 | 0.900 | 0.719 | 6% |
| 10-25% | 16.9% | 0.587 | 1.417 | 1.459 | 1.075 | 1.100 | 0.858 | 0.864 | 0.665 | 17% |
| 25-50% | 26.2% | 0.688 | 1.365 | 1.386 | 1.061 | 1.079 | 0.837 | 0.839 | 0.627 | 26% |
| 50-100% | 45.1% | 0.745 | 1.331 | 1.349 | 1.048 | 1.067 | 0.823 | 0.824 | 0.608 | 44% |

## S.4 Checks

- All windows complete (4 eval steps per part, every (bin, cf, ratio) row present).
- The decoded two-phase gradient has the one-message error (error / (cf x noise) within 5% of 1).
