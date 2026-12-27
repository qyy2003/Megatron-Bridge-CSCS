# Split probe: summary

Written by `scripts/summarize_probe.py`; do not edit. K = 32 microbatches per rank. Bits per value;
noise = the full batch's noise variance of a value; head = top 5% of the directions (bins 0-3).

## P.0 Data and controls

| run | steps | measured | parts | control: min cos | own cos | max loss diff | steps with way 2 | max fit residual | k | ratios |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h0 | 1001-1008 | 8 | 122 | 0.99999 | 0.99998 | 1.0e-06 | 6 | 0.0313 | 28 | 0.5,1 |
| h2 | 1001-1008 | 8 | 122 | 0.99999 | 0.99998 | 1.0e-06 | 6 | 0.0314 | 28 | 0.5,1 |
| h4 | 1001-1008 | 8 | 122 | 0.99999 | 0.99998 | 1.0e-06 | 6 | 0.0314 | 16,24,28 | 0.5,1 |
| h6 | 1001-1008 | 8 | 122 | 0.99999 | 0.99998 | 1.0e-06 | 6 | 0.0315 | 28 | 0.5,1 |

## P.1 Way 1: does a partial batch's noise scale as K / k?

sum (e_k - x)^2 against (K / k - 1) x the instance's own noise (= N x the full batch's noise, N = 2
instances assumed). 1.00 = the assumption of the forecast. Above 1: a snapshot is worse than assumed.

| run | k | K/k - 1 | measured / assumed: all | head | bulk | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h0 | 28 | 0.143 | 0.978 | 0.970 | 0.990 | 0.949 | 1.000 | 0.975 | 0.983 | 0.986 | 0.988 | 0.992 | 0.995 |
| h2 | 28 | 0.143 | 0.978 | 0.970 | 0.990 | 0.949 | 1.002 | 0.975 | 0.983 | 0.986 | 0.988 | 0.992 | 0.995 |
| h4 | 16 | 1.000 | 0.999 | 0.999 | 0.998 | 1.000 | 1.001 | 0.995 | 0.996 | 0.997 | 0.998 | 0.999 | 1.000 |
| h4 | 24 | 0.333 | 0.982 | 0.976 | 0.990 | 0.968 | 0.986 | 0.983 | 0.986 | 0.987 | 0.988 | 0.991 | 0.993 |
| h4 | 28 | 0.143 | 0.978 | 0.970 | 0.990 | 0.950 | 1.002 | 0.975 | 0.983 | 0.986 | 0.988 | 0.992 | 0.995 |
| h6 | 28 | 0.143 | 0.978 | 0.970 | 0.990 | 0.949 | 1.001 | 0.975 | 0.983 | 0.986 | 0.988 | 0.992 | 0.995 |

## P.2 Way 1: bits of dictionary and index, measured against the model

With table cost and side information (16 bits per step size and coefficient). Model = entropy of a
Gaussian with each row's own second moments. "Bulk left" = variance of what the index would have to
carry in the bulk, in units of the noise: below 1.00 the bulk needs no index at today's error.

| run | k | ratio | one message | model | one, bucketed | dictionary | model | index | model | index, bucketed | index, head only | head only, bucketed | bulk left / noise | all left / noise | model | decoded error / noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h0 | 28 | 0.5 | 1.289 | 1.314 | 1.121 | 2.056 | 2.081 | 0.764 | 0.765 | 0.505 | 0.047 | 0.032 | 0.436 | 0.465 | 0.465 | 1.000 |
| h0 | 28 | 1 | 1.289 | 1.314 | 1.121 | 1.338 | 1.362 | 0.957 | 0.950 | 0.689 | 0.061 | 0.045 | 0.838 | 0.990 | 0.990 | 1.000 |
| h2 | 28 | 0.5 | 1.290 | 1.314 | 1.121 | 2.056 | 2.081 | 0.764 | 0.765 | 0.505 | 0.047 | 0.032 | 0.436 | 0.466 | 0.466 | 1.000 |
| h2 | 28 | 1 | 1.290 | 1.314 | 1.121 | 1.338 | 1.362 | 0.957 | 0.950 | 0.689 | 0.061 | 0.045 | 0.838 | 0.990 | 0.990 | 1.000 |
| h4 | 16 | 0.5 | 1.289 | 1.314 | 1.121 | 2.374 | 2.401 | 1.029 | 1.050 | 0.804 | 0.065 | 0.053 | 1.155 | 1.486 | 1.486 | 1.001 |
| h4 | 16 | 1 | 1.289 | 1.314 | 1.121 | 1.574 | 1.594 | 1.082 | 1.096 | 0.860 | 0.069 | 0.057 | 1.330 | 1.827 | 1.826 | 1.000 |
| h4 | 24 | 0.5 | 1.289 | 1.314 | 1.121 | 2.140 | 2.166 | 0.866 | 0.878 | 0.616 | 0.053 | 0.039 | 0.658 | 0.741 | 0.741 | 1.000 |
| h4 | 24 | 1 | 1.289 | 1.314 | 1.121 | 1.399 | 1.421 | 0.996 | 0.998 | 0.745 | 0.063 | 0.049 | 0.981 | 1.208 | 1.208 | 1.000 |
| h4 | 28 | 0.5 | 1.289 | 1.314 | 1.121 | 2.056 | 2.081 | 0.764 | 0.765 | 0.505 | 0.047 | 0.032 | 0.436 | 0.466 | 0.466 | 1.000 |
| h4 | 28 | 1 | 1.289 | 1.314 | 1.121 | 1.338 | 1.362 | 0.957 | 0.950 | 0.689 | 0.061 | 0.045 | 0.838 | 0.990 | 0.991 | 1.000 |
| h6 | 28 | 0.5 | 1.290 | 1.314 | 1.121 | 2.056 | 2.081 | 0.764 | 0.765 | 0.505 | 0.047 | 0.032 | 0.436 | 0.465 | 0.465 | 1.000 |
| h6 | 28 | 1 | 1.290 | 1.314 | 1.121 | 1.338 | 1.362 | 0.957 | 0.950 | 0.689 | 0.061 | 0.045 | 0.838 | 0.990 | 0.990 | 1.000 |

## P.3 Way 2: the gradient at provisional weights

dG = gradient with every instance at its provisional weights minus the control's, same microbatches.
A share f of a step's microbatches computed before the correction arrives adds f x dG to the gradient.

| run | values | |dG| / |G| | |dG|^2 / noise | cos(dG, G) | own |dG|^2 / reduced |dG|^2 |
|---|---:|---:|---:|---:|---:|
| h0 | all | 0.1590 | 0.2519 | -0.821 | 2.02 |
| h0 | head | 0.1611 | 0.3968 | -0.842 | 2.00 |
| h0 | bulk | 0.1173 | 0.0199 | -0.382 | 2.89 |
| h2 | all | 0.0854 | 0.0728 | -0.859 | 1.76 |
| h2 | head | 0.0856 | 0.1123 | -0.888 | 1.71 |
| h2 | bulk | 0.0816 | 0.0096 | -0.351 | 2.71 |
| h4 | all | 0.0611 | 0.0373 | -0.839 | 1.67 |
| h4 | head | 0.0608 | 0.0567 | -0.873 | 1.61 |
| h4 | bulk | 0.0652 | 0.0062 | -0.315 | 2.59 |
| h6 | all | 0.0363 | 0.0132 | -0.792 | 1.51 |
| h6 | head | 0.0357 | 0.0194 | -0.835 | 1.44 |
| h6 | bulk | 0.0462 | 0.0031 | -0.251 | 2.21 |

## P.4 Way 2: what it does to the next update, and to the loss

e_O(f) = |O(N(G + f dG)) - O(N(G))|, pooled over the parts, against d_noise (one instance's gradient in
place of the mean). For comparison: B:1.4 + EF has a one-step e_O / d_noise of 1.34, B:0.35 of 0.50.

| run | d_noise / |O| | e_O / d_noise at f = 0.05 | e_O / d_noise at f = 0.1 | e_O / d_noise at f = 0.25 | e_O / d_noise at f = 1 | loss at provisional weights - control | provisional step: |O_prov - O| / |O| | against one instance alone | weight shift / step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h0 | 0.564 | 0.008 | 0.015 | 0.037 | 0.148 | -0.00109 | 0.564 | 1.000 | 0.548 |
| h2 | 0.564 | 0.006 | 0.011 | 0.027 | 0.108 | -0.00086 | 0.563 | 0.997 | 0.547 |
| h4 | 0.564 | 0.005 | 0.009 | 0.022 | 0.089 | -0.00067 | 0.551 | 0.977 | 0.536 |
| h6 | 0.564 | 0.004 | 0.007 | 0.017 | 0.068 | -0.00042 | 0.495 | 0.877 | 0.481 |

## P.5 Checks

- Every run complete; the control reproduced training on every measured step (the probe stops otherwise).
- The decoded two-phase message has today's error (decoded error / noise within 5% of 1).
