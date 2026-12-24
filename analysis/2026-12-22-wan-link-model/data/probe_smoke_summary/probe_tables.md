# Split probe: summary

Written by `scripts/summarize_probe.py`; do not edit. K = 32 microbatches per rank. Bits per value;
noise = the full batch's noise variance of a value; head = top 5% of the directions (bins 0-3).

## P.0 Data and controls

| run | steps | measured | parts | control: min cos | own cos | max loss diff | steps with way 2 | max fit residual | k | ratios |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | 1001-1003 | 3 | 122 | 0.99999 | 0.99998 | 1.0e-06 | 1 | 0.0311 | 16,24,28 | 0.5,1 |

## P.1 Way 1: does a partial batch's noise scale as K / k?

sum (e_k - x)^2 against (K / k - 1) x the instance's own noise (= N x the full batch's noise, N = 2
instances assumed). 1.00 = the assumption of the forecast. Above 1: a snapshot is worse than assumed.

| run | k | K/k - 1 | measured / assumed: all | head | bulk | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | 16 | 1.000 | 0.986 | 0.978 | 0.999 | 0.968 | 0.983 | 0.994 | 0.997 | 0.998 | 0.999 | 0.999 | 1.000 |
| smoke | 24 | 0.333 | 0.990 | 0.989 | 0.993 | 0.963 | 1.040 | 0.983 | 0.988 | 0.990 | 0.992 | 0.993 | 0.994 |
| smoke | 28 | 0.143 | 1.012 | 1.014 | 1.007 | 0.966 | 1.124 | 0.984 | 0.999 | 1.003 | 1.006 | 1.008 | 1.010 |

## P.2 Way 1: bits of dictionary and index, measured against the model

With table cost and side information (16 bits per step size and coefficient). Model = entropy of a
Gaussian with each row's own second moments. "Bulk left" = variance of what the index would have to
carry in the bulk, in units of the noise: below 1.00 the bulk needs no index at today's error.

| run | k | ratio | one message | model | one, bucketed | dictionary | model | index | model | index, bucketed | index, head only | head only, bucketed | bulk left / noise | all left / noise | model | decoded error / noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | 16 | 0.5 | 1.288 | 1.312 | 1.119 | 2.372 | 2.399 | 1.029 | 1.050 | 0.804 | 0.065 | 0.053 | 1.156 | 1.494 | 1.492 | 1.002 |
| smoke | 16 | 1 | 1.288 | 1.312 | 1.119 | 1.572 | 1.592 | 1.082 | 1.096 | 0.859 | 0.069 | 0.057 | 1.330 | 1.835 | 1.834 | 1.000 |
| smoke | 24 | 0.5 | 1.288 | 1.312 | 1.119 | 2.140 | 2.165 | 0.865 | 0.877 | 0.614 | 0.053 | 0.039 | 0.657 | 0.748 | 0.747 | 0.999 |
| smoke | 24 | 1 | 1.288 | 1.312 | 1.119 | 1.399 | 1.420 | 0.995 | 0.997 | 0.743 | 0.063 | 0.049 | 0.979 | 1.208 | 1.208 | 1.000 |
| smoke | 28 | 0.5 | 1.288 | 1.312 | 1.119 | 2.053 | 2.078 | 0.765 | 0.766 | 0.506 | 0.047 | 0.032 | 0.440 | 0.479 | 0.479 | 1.000 |
| smoke | 28 | 1 | 1.288 | 1.312 | 1.119 | 1.337 | 1.360 | 0.957 | 0.950 | 0.690 | 0.060 | 0.045 | 0.840 | 1.001 | 1.002 | 1.000 |

## P.3 Way 2: the gradient at provisional weights

dG = gradient with every instance at its provisional weights minus the control's, same microbatches.
A share f of a step's microbatches computed before the correction arrives adds f x dG to the gradient.

| run | values | |dG| / |G| | |dG|^2 / noise | cos(dG, G) | own |dG|^2 / reduced |dG|^2 |
|---|---:|---:|---:|---:|---:|
| smoke | all | 0.0575 | 0.0322 | -0.845 | 1.72 |
| smoke | head | 0.0573 | 0.0481 | -0.879 | 1.66 |
| smoke | bulk | 0.0617 | 0.0055 | -0.299 | 2.67 |

## P.4 Way 2: what it does to the next update, and to the loss

e_O(f) = |O(N(G + f dG)) - O(N(G))|, pooled over the parts, against d_noise (one instance's gradient in
place of the mean). For comparison: B:1.4 + EF has a one-step e_O / d_noise of 1.34, B:0.35 of 0.50.

| run | d_noise / |O| | e_O / d_noise at f = 0.05 | e_O / d_noise at f = 0.1 | e_O / d_noise at f = 0.25 | e_O / d_noise at f = 1 | loss at provisional weights - control | provisional step: |O_prov - O| / |O| | against one instance alone | weight shift / step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| smoke | 0.565 | 0.005 | 0.009 | 0.021 | 0.086 | -0.00061 | 0.551 | 0.977 | 0.535 |

## P.5 Checks

- Every run complete; the control reproduced training on every measured step (the probe stops otherwise).
- The decoded two-phase message has today's error (decoded error / noise within 5% of 1).
