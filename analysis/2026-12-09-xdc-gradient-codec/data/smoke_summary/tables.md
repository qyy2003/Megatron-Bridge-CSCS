## Main table: bits per value (one datacenter's message; bf16 = 16) for e_O = q x d_noise

e_O = |O(G_hat) - O| / |O|, d_noise = |O(G_A) - O| / |O| (rms of both datacenters), pooled over all Muon matrix parts (weight max(m, n)) and the 4 eval steps of the window. n.r. = not reached on the grid; <= = reached already at the coarsest step; ~ = below the finest step, extrapolated with max(1, local slope) bits per halving of e_O.


**Window 494** (d_noise = 0.523 of |O|)

| scheme | 0.25 x d_noise | 0.5 x d_noise | 1.0 x d_noise | e_O/d_noise at finest step |
|---|---:|---:|---:|---:|
| E | 4.15 | 3.13 | 2.05 | 0.192 |
| A-P1 | 3.93 | 2.91 | 1.83 | 0.149 |
| A-P2 | 4.16 | 3.13 | 2.02 | 0.177 |
| A-P3 | 3.86 | 2.84 | 1.76 | 0.140 |
| B | 3.00 | 2.06 | <=1.33 | 0.193 |
| B-nocap | 3.00 | 2.06 | 1.23 | 0.193 |
| AB | 3.03 | 2.07 | <=1.33 | 0.140 |
| C16 | n.r. | n.r. | n.r. | 1.335 |
| C4 | n.r. | n.r. | n.r. | 1.194 |
| D | n.r. | n.r. | 1.18 | 0.901 |
| D-rel | n.r. | n.r. | 1.67 | 1.000 |

Zero-rate references, e_O / d_noise: Z0: 1.41, ZM: 2.23, ZP1: 1.56


**Window all** (d_noise = 0.523 of |O|)

| scheme | 0.25 x d_noise | 0.5 x d_noise | 1.0 x d_noise | e_O/d_noise at finest step |
|---|---:|---:|---:|---:|
| E | 4.15 | 3.13 | 2.05 | 0.192 |
| A-P1 | 3.93 | 2.91 | 1.83 | 0.149 |
| A-P2 | 4.16 | 3.13 | 2.02 | 0.177 |
| A-P3 | 3.86 | 2.84 | 1.76 | 0.140 |
| B | 3.00 | 2.06 | <=1.33 | 0.193 |
| B-nocap | 3.00 | 2.06 | 1.23 | 0.193 |
| AB | 3.03 | 2.07 | <=1.33 | 0.140 |
| C16 | n.r. | n.r. | n.r. | 1.335 |
| C4 | n.r. | n.r. | n.r. | 1.194 |
| D | n.r. | n.r. | 1.18 | 0.901 |
| D-rel | n.r. | n.r. | 1.67 | 1.000 |

Zero-rate references, e_O / d_noise: Z0: 1.41, ZM: 2.23, ZP1: 1.56


## Per matrix kind: bits per value for e_O = 0.5 x (the kind's own d_noise)

Pooled over the kind's parts and the window's 4 steps; all targets and schemes in kinds.csv. Z0 = e_O / d_noise when nothing is sent.


**Window 494**

| kind | values | d_noise | Z0 | E | A-P1 | A-P3 | B | AB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GDN in_proj | 0.391 | 0.522 | 1.26 | 2.80 | 2.82 | 2.75 | 2.00 | 1.98 |
| GDN out_proj | 0.097 | 0.575 | 1.31 | 2.97 | 2.90 | 2.83 | 2.33 | 2.39 |
| MLP fc1 | 0.341 | 0.498 | 1.62 | 3.20 | 2.79 | 2.75 | 1.97 | 1.97 |
| MLP fc2 | 0.170 | 0.541 | 1.44 | 3.60 | 2.87 | 2.79 | 1.98 | 1.97 |

## Sensitivity of Muon's update per rank bin (shared basis)

Relative gain = (|dO| / |O|) / (|dG| / |G|) for a white error dG restricted to the bin's coefficients (medians over parts and steps). noise-level: error of the batch noise's size in that bin; small: |k dG| = 1e-4 |N|; polar: first-order exact polar factor (1/(s_i+s_j), 1/s_i). Noise share = |G_X - G|^2 / |G_X|^2 in the bin. Share of d_noise^2 = linear prediction gain^2 x noise energy per bin (sum over bins vs measured d_noise^2 in the last line).


**Window 494**

| bin | values | G_X energy | rel. gain noise-level | small | polar | NS/polar | noise share | share of d_noise^2 | hop values (D / D-rel) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.0012 | 0.6748 | 0.406 | 0.785 | 0.0539 | 6.18 | 0.013 | 0.005 | 0.95 / 0.95 |
| to 1% | 0.0105 | 0.1929 | 0.717 | 1.17 | 0.291 | 2.72 | 0.079 | 0.035 | 0.82 / 0.91 |
| 1-2% | 0.0116 | 0.0281 | 0.994 | 1.31 | 0.517 | 2.35 | 0.170 | 0.028 | 0.91 / 1.00 |
| 2-5% | 0.0358 | 0.0271 | 1.18 | 1.4 | 0.817 | 1.92 | 0.232 | 0.066 | 0.98 / 1.00 |
| 5-10% | 0.0581 | 0.0166 | 1.48 | 1.64 | 1.13 | 1.60 | 0.315 | 0.078 | 0.95 / 1.00 |
| 10-25% | 0.1694 | 0.0216 | 1.88 | 2.06 | 1.52 | 1.31 | 0.370 | 0.166 | 1.00 / 1.00 |
| 25-50% | 0.2622 | 0.0186 | 2.6 | 2.88 | 2.38 | 1.11 | 0.408 | 0.221 | 0.95 / 1.00 |
| 50-100% | 0.4513 | 0.0203 | 3.79 | 4.38 | 4.65 | 0.81 | 0.427 | 0.401 | 0.51 / 1.00 |

Linearity: sum over bins of gain^2 x noise energy / measured d_noise^2 = 1.442


**Window all**

| bin | values | G_X energy | rel. gain noise-level | small | polar | NS/polar | noise share | share of d_noise^2 | hop values (D / D-rel) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.0012 | 0.6748 | 0.406 | 0.785 | 0.0539 | 6.18 | 0.013 | 0.005 | 0.95 / 0.95 |
| to 1% | 0.0105 | 0.1929 | 0.717 | 1.17 | 0.291 | 2.72 | 0.079 | 0.035 | 0.82 / 0.91 |
| 1-2% | 0.0116 | 0.0281 | 0.994 | 1.31 | 0.517 | 2.35 | 0.170 | 0.028 | 0.91 / 1.00 |
| 2-5% | 0.0358 | 0.0271 | 1.18 | 1.4 | 0.817 | 1.92 | 0.232 | 0.066 | 0.98 / 1.00 |
| 5-10% | 0.0581 | 0.0166 | 1.48 | 1.64 | 1.13 | 1.60 | 0.315 | 0.078 | 0.95 / 1.00 |
| 10-25% | 0.1694 | 0.0216 | 1.88 | 2.06 | 1.52 | 1.31 | 0.370 | 0.166 | 1.00 / 1.00 |
| 25-50% | 0.2622 | 0.0186 | 2.6 | 2.88 | 2.38 | 1.11 | 0.408 | 0.221 | 0.95 / 1.00 |
| 50-100% | 0.4513 | 0.0203 | 3.79 | 4.38 | 4.65 | 0.81 | 0.427 | 0.401 | 0.51 / 1.00 |

Linearity: sum over bins of gain^2 x noise energy / measured d_noise^2 = 1.442


## Predictability per rank bin: |G_X - P| / |G_X| (open loop, exact previous quantities)

P1 = beta G_{t-1}, P2 = beta M_t, P3 = per-bin fit on the previous step's directions (off-diagonal L-shape, slopes, step). noise = |G_X - G| / |G_X| (what no predictor from shared data can remove). Slopes: u_i^T G_X v_i along N_{t-1}'s directions, residual after a per-bin fit on the previous slope (persist) or on previous slope + step (ping-pong identity); fits are in-sample per part and bin, so rank 1 (one slope) is exact (nan) and is left out of 'all bins', and few-direction bins are optimistic.


**Window 494**

| bin | noise | P1 | P2 | P3 | slopes: persist | slopes: ping-pong |
|---|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.116 | 0.594 | 0.770 | 0.533 | nan | nan |
| to 1% | 0.281 | 0.828 | 0.913 | 0.784 | 0.303 | 0.292 |
| 1-2% | 0.412 | 0.856 | 0.999 | 0.822 | 0.144 | 0.125 |
| 2-5% | 0.482 | 0.927 | 1.112 | 0.882 | 0.145 | 0.119 |
| 5-10% | 0.561 | 1.021 | 1.253 | 0.946 | 0.148 | 0.122 |
| 10-25% | 0.608 | 1.074 | 1.361 | 0.975 | 0.176 | 0.138 |
| 25-50% | 0.639 | 1.099 | 1.398 | 0.989 | 0.195 | 0.181 |
| 50-100% | 0.653 | 1.095 | 1.346 | 0.995 | 0.269 | 0.261 |
| all bins | 0.255 | 0.709 | 0.873 | 0.651 | 0.284 | 0.273 |

**Window all**

| bin | noise | P1 | P2 | P3 | slopes: persist | slopes: ping-pong |
|---|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.116 | 0.594 | 0.770 | 0.533 | nan | nan |
| to 1% | 0.281 | 0.828 | 0.913 | 0.784 | 0.303 | 0.292 |
| 1-2% | 0.412 | 0.856 | 0.999 | 0.822 | 0.144 | 0.125 |
| 2-5% | 0.482 | 0.927 | 1.112 | 0.882 | 0.145 | 0.119 |
| 5-10% | 0.561 | 1.021 | 1.253 | 0.946 | 0.148 | 0.122 |
| 10-25% | 0.608 | 1.074 | 1.361 | 0.975 | 0.176 | 0.138 |
| 25-50% | 0.639 | 1.099 | 1.398 | 0.989 | 0.195 | 0.181 |
| 50-100% | 0.653 | 1.095 | 1.346 | 0.995 | 0.269 | 0.261 |
| all bins | 0.255 | 0.709 | 0.873 | 0.651 | 0.284 | 0.273 |

## Reference levels per window

| window | part-steps | d_noise / O | noise / G (|G_A - G| / |G|) | NS 'medium' vs fp32, / d_noise | NS vs exact polar, / O | clip c (median) | beta P1 / P2 (median) | bench s per part |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 494 | 32 | 0.5229 | 0.263 | 0.0017 | 0.044 | 1.000 | -0.697 / -5.83 | 12 |
| all | 32 | 0.5229 | 0.263 | 0.0017 | 0.044 | 1.000 | -0.697 / -5.83 | 12 |
