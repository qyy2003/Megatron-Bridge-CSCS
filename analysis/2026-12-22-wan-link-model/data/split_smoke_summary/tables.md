# Split bench: summary

Written by `scripts/summarize_split.py data/split_smoke data/split_smoke_summary`; do not edit. Basis `cur` in part W, `own` and `cur` in part K.
Coset sizes L: 2, 3, 4, 6, 8, 16, 32 (0 = plain message). "late" = windows from step 400 on.

## 0 Data

| window | parts | (step, part) pairs | values per step |
|---|---:|---:|---:|
| 494 | 8 | 32 | 43,057,152 |

## W.1 Coset coding per rank bin

Bits per value of the bin, one direction's message, pooled over parts, eval steps and both directions. message =
plain message (L = 0); coset = the cheapest L per (part, bin, direction, step), with 48 bits per wrong
symbol and 32 side bits per coset-coded bin. wrong / step = wrong symbols at the chosen L, summed over
parts and both directions, per eval step. L = the most frequent choice (share of the cells).

### Window 494

| bin | values | plain: message | coset | saving | wrong / step | L | bucketed: message | coset | saving | wrong / step | L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.1% | 1.776 | 1.703 | 0.073 (4.1%) | 83.8 | 6 (30%) | 1.762 | 1.689 | 0.072 (4.1%) | 92.2 | 6 (30%) |
| to 1% | 1.0% | 1.519 | 1.511 | 0.008 (0.5%) | 158.5 | 8 (33%) | 1.422 | 1.408 | 0.014 (1.0%) | 252.0 | 8 (48%) |
| 1-2% | 1.2% | 1.478 | 1.476 | 0.001 (0.1%) | 62.0 | 0 (44%) | 1.362 | 1.360 | 0.003 (0.2%) | 98.2 | 0 (48%) |
| 2-5% | 3.6% | 1.428 | 1.428 | 0.000 (0.0%) | 11.2 | 0 (50%) | 1.291 | 1.291 | 0.000 (0.0%) | 33.5 | 0 (58%) |
| 5-10% | 5.8% | 1.376 | 1.376 | 0.000 (0.0%) | 3.0 | 0 (78%) | 1.226 | 1.226 | 0.000 (0.0%) | 3.5 | 0 (77%) |
| 10-25% | 16.9% | 1.334 | 1.334 | 0.000 (0.0%) | 0.0 | 0 (100%) | 1.172 | 1.172 | 0.000 (0.0%) | 0.0 | 0 (100%) |
| 25-50% | 26.2% | 1.305 | 1.305 | 0.000 (0.0%) | 0.0 | 0 (98%) | 1.135 | 1.135 | 0.000 (0.0%) | 0.0 | 0 (100%) |
| 50-100% | 45.1% | 1.285 | 1.285 | 0.000 (0.0%) | 0.0 | 0 (100%) | 1.111 | 1.111 | 0.000 (0.0%) | 0.0 | 0 (100%) |

## W.2 Totals

Bits per value OF THE WHOLE MATRIX (the bits of the named bins over all values of the matrix), so the rows of a
window add up (bins 0-3 + bins 4-7 = all bins) and the saving of a row is what coset coding of only these bins
takes off the whole message.

| window | bins | values | plain: message | coset | saving | of the whole message | wrong / step | bucketed: message | coset | saving | of the whole message | wrong / step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 494 | all bins | 100.0% | 1.314 | 1.314 | 0.000 | 0.0% | 318.5 | 1.148 | 1.147 | 0.000 | 0.0% | 479.5 |
| 494 | head: bins 0-1 | 1.2% | 0.018 | 0.018 | 0.000 | 0.0% | 242.2 | 0.017 | 0.017 | 0.000 | 0.0% | 344.2 |
| 494 | head: bins 0-3 | 5.9% | 0.086 | 0.086 | 0.000 | 0.0% | 315.5 | 0.079 | 0.079 | 0.000 | 0.0% | 476.0 |
| 494 | bulk: bins 4-7 | 94.1% | 1.228 | 1.228 | 0.000 | 0.0% | 3.0 | 1.069 | 1.069 | 0.000 | 0.0% | 3.5 |

## K.1 gain^2 of the noise's parts per rank bin

gain^2 = sum dO2 / sum k^2 E2 over parts and eval steps. sym / skew = gain^2 of the symmetric part over the
antisymmetric part's (0 = the update does not see the symmetric part; 1 = no difference).

### Window 494

| basis | bin | sym | skew | rect | sym / skew |
|---|---:|---:|---:|---:|---:|
| own | rank 1 | 3.065e+05 | 7.41e+05 | 9.275e+05 | 0.4136 |
| own | to 1% | 8.432e+06 | 1.286e+07 | 9.164e+06 | 0.6557 |
| own | 1-2% | 2.601e+06 | 5.557e+07 | 3.174e+07 | 0.04681 |
| own | 2-5% | 2.884e+06 | 1.332e+08 | 7.01e+07 | 0.02166 |
| own | 5-10% | 4.056e+06 | 2.662e+08 | 1.411e+08 | 0.01523 |
| own | 10-25% | 8.839e+06 | 4.956e+08 | 2.768e+08 | 0.01783 |
| own | 25-50% | 2.964e+07 | 9.571e+08 | 5.176e+08 | 0.03097 |
| own | 50-100% | 2.279e+08 | 2.142e+09 | 1.313e+09 | 0.1064 |
| own | all bins | 3.263e+07 | 2.458e+08 | 4.986e+08 | 0.1327 |
| cur | rank 1 | 1.896e+07 | 2.122e+07 | 1.16e+07 | 0.8935 |
| cur | to 1% | 7.247e+07 | 7.061e+07 | 5.955e+07 | 1.026 |
| cur | 1-2% | 1.979e+08 | 1.872e+08 | 1.504e+08 | 1.057 |
| cur | 2-5% | 3.429e+08 | 3.484e+08 | 2.089e+08 | 0.9841 |
| cur | 5-10% | 4.687e+08 | 5.232e+08 | 3.057e+08 | 0.8957 |
| cur | 10-25% | 5.897e+08 | 7.307e+08 | 4.559e+08 | 0.8071 |
| cur | 25-50% | 8.275e+08 | 1.071e+09 | 6.773e+08 | 0.773 |
| cur | 50-100% | 1.311e+09 | 1.622e+09 | 1.053e+09 | 0.8083 |
| cur | all bins | 2.655e+08 | 3.006e+08 | 4.746e+08 | 0.8832 |

## K.2 Shares of the three parts (all bins)

values = share of the matrix's coefficients (half of the square block each for sym and skew, the columns beyond
it for rect); noise = share of the noise energy, E2 / E2 of the whole noise; update = dO2 / dO2 of the whole
noise (the three need not add up to 1: the update is not linear in the noise). Last column: gain^2 of the
whole noise.

| window | basis | sym: values | sym: noise | sym: update | skew: values | skew: noise | skew: update | rect: values | rect: noise | rect: update | gain^2, whole noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 494 | own | 9.7% | 34.6% | 4.1% | 9.7% | 25.9% | 23.2% | 80.5% | 39.5% | 71.7% | 2.747e+08 |
| 494 | cur | 9.7% | 30.4% | 29.4% | 9.7% | 29.1% | 31.9% | 80.5% | 40.4% | 69.9% | 2.747e+08 |

## Checks

- All windows complete (4 eval steps per part; every (bin, direction, L) and (basis, bin, type) row present).
- No nan or inf in the raw data; no wrong symbol at L = 0.
- Part K: the energies of the parts add up to the noise's (per type and per bin, within 0.1%).
