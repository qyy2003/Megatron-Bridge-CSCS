Window width 20 line steps (stagger K = 4); log to line step 500. '~' marks a window that runs past the log (fewer steps than the width; with K > 1 its parts are not weighted equally).

## T1. Uphill share per bin (all matrices), fronts

Uphill share = Σ uphill / Σ dirs_after over the window; front<0: deepest rank share down to which every bin has Σ after < 0; front≥0.9: every bin uphill share ≥ 0.9.

| centre | line steps | LR | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | front<0 | front≥0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 16–35 | 1.50e-05 | 0.016 | 0.023 | 0.011 | 0.020 | 0.031 | 0.051 | 0.077 | 0.152 | none | none |
| 50 | 41–60 | 3.00e-05 | 0.304 | 0.289 | 0.145 | 0.068 | 0.049 | 0.053 | 0.079 | 0.185 | none | none |
| 75 | 66–85 | 4.50e-05 | 0.904 | 0.864 | 0.772 | 0.654 | 0.509 | 0.382 | 0.321 | 0.351 | 10% | rank 1 |
| 100 | 91–110 | 6.00e-05 | 0.953 | 0.921 | 0.904 | 0.873 | 0.787 | 0.595 | 0.459 | 0.415 | 100% | 2% |
| 125 | 116–135 | 7.50e-05 | 0.995 | 0.958 | 0.937 | 0.922 | 0.875 | 0.727 | 0.554 | 0.450 | 100% | 5% |
| 150 | 141–160 | 9.00e-05 | 0.983 | 0.974 | 0.950 | 0.930 | 0.900 | 0.812 | 0.659 | 0.534 | 100% | 5% |
| 200 | 191–210 | 1.20e-04 | 0.976 | 0.986 | 0.969 | 0.952 | 0.923 | 0.855 | 0.740 | 0.616 | 100% | 10% |
| 250 | 241–260 | 1.50e-04 | 0.970 | 0.983 | 0.969 | 0.951 | 0.922 | 0.861 | 0.752 | 0.635 | 100% | 10% |
| 300 | 291–310 | 1.80e-04 | 0.970 | 0.985 | 0.976 | 0.958 | 0.931 | 0.875 | 0.770 | 0.649 | 100% | 10% |
| 400 | 391–410 | 2.40e-04 | 0.978 | 0.999 | 0.996 | 0.988 | 0.968 | 0.916 | 0.816 | 0.680 | 100% | 25% |
| 490 | 481–500 | 2.94e-04 | 0.989 | 0.999 | 0.998 | 0.993 | 0.977 | 0.925 | 0.828 | 0.688 | 100% | 25% |

## T2. r = Σ after / Σ |after| per bin (all matrices)

| centre | line steps | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 16–35 | +1.000 | +0.958 | +0.998 | +0.997 | +0.996 | +0.994 | +0.987 | +0.960 |
| 50 | 41–60 | +0.523 | -0.079 | +0.818 | +0.973 | +0.992 | +0.987 | +0.962 | +0.857 |
| 75 | 66–85 | -0.970 | -0.964 | -0.835 | -0.645 | -0.253 | +0.137 | +0.341 | +0.396 |
| 100 | 91–110 | -0.992 | -0.984 | -0.959 | -0.931 | -0.867 | -0.695 | -0.514 | -0.287 |
| 125 | 116–135 | -1.000 | -0.995 | -0.978 | -0.967 | -0.937 | -0.843 | -0.652 | -0.467 |
| 150 | 141–160 | -1.000 | -0.998 | -0.993 | -0.987 | -0.973 | -0.944 | -0.862 | -0.725 |
| 200 | 191–210 | -1.000 | -0.999 | -0.998 | -0.997 | -0.994 | -0.982 | -0.941 | -0.844 |
| 250 | 241–260 | -0.998 | -0.999 | -0.997 | -0.994 | -0.991 | -0.981 | -0.943 | -0.818 |
| 300 | 291–310 | -0.996 | -0.998 | -0.995 | -0.993 | -0.989 | -0.979 | -0.941 | -0.812 |
| 400 | 391–410 | -0.998 | -1.000 | -0.999 | -0.999 | -0.996 | -0.985 | -0.936 | -0.794 |
| 490 | 481–500 | -1.000 | -1.000 | -1.000 | -0.999 | -0.997 | -0.986 | -0.931 | -0.781 |

## T3. Onsets per bin (all matrices)

raw: first line step of 20 consecutive steps with the per-step value; smoothed: first step from which the 20-step centred moving value (complete windows) holds to the end of the log (the first step where it holds in brackets where it differs). LR from the job log at that line step.

| bin | after<0 raw | after<0 smoothed | LR raw | LR smoothed | uphill≥0.9 raw | uphill≥0.9 smoothed | LR raw | LR smoothed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 54 | 55 | 3.24e-05 | 3.30e-05 | 88 | 75 | 5.28e-05 | 4.50e-05 |
| to 1% | 50 | 50 | 3.00e-05 | 3.00e-05 | 103 | 86 | 6.18e-05 | 5.16e-05 |
| 1-2% | 63 | 62 | 3.78e-05 | 3.72e-05 | 128 | 99 | 7.68e-05 | 5.94e-05 |
| 2-5% | 70 | 67 | 4.20e-05 | 4.02e-05 | 156 | 111 | 9.36e-05 | 6.66e-05 |
| 5-10% | 77 | 73 | 4.62e-05 | 4.38e-05 | 312 | 151 (140) | 1.87e-04 | 9.06e-05 |
| 10-25% | 79 | 78 | 4.74e-05 | 4.68e-05 | – | 332 | – | 1.99e-04 |
| 25-50% | 86 | 83 | 5.16e-05 | 4.98e-05 | – | – | – | – |
| 50-100% | 98 | 89 | 5.88e-05 | 5.34e-05 | – | – | – | – |

## T4. Per kind of matrix: uphill ≥ 0.9 onset per bin (raw / smoothed), bottom-half uphill share

4096×4096 (whole) = GDN out_proj + attention proj together; eh_proj (4096×8192) is the MTP layer's input projection; the MTP layer's other matrices share the main layers' shapes and are counted with them. 'n/a': the kind has no directions in that bin; '–': not reached by the end of the log.

With K = 4 a kind's per-step value exists only on the steps that score at least one of its parts, and holds 1/K of them: for a kind with gaps (fewer parts per rank than K) the raw onset (20 consecutive steps) cannot be met, so a raw '–' there means 'not measurable', not 'not reached'; where raw onsets exist they rest on noisier per-step values than at K = 1 and so tend to come later. The smoothed onsets (20-step windows, each part scored once per 4 steps) are the ones to compare across models.

| kind | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | 50–100% @300 | 50–100% @490 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP fc1 | 119 / 62 | 131 / 63 | 139 / 67 | 151 / 71 | 191 / 74 | 219 / 79 | 315 / 119 | – / – | 0.889 | 0.898 |
| MLP fc2 | 54 / 62 | 77 / 68 | 78 / 79 | 93 / 85 | 107 / 103 | 178 / 150 | – / 340 | – / – | 0.683 | 0.766 |
| GDN in_proj | 77 / 63 | 80 / 77 | 102 / 86 | 121 / 88 | 126 / 101 | – / 483 | – / – | – / – | 0.571 | 0.564 |
| GDN out_proj + attn proj | 54 / 61 | 135 / 101 | 354 / 114 | 354 / 279 | 435 / 336 | – / – | – / – | – / – | 0.528 | 0.562 |
| attn Q | 107 / 181 | 312 / 308 | 371 / 336 | – / 398 | – / – | – / – | – / – | – / – | 0.444 | 0.504 |
| attn gate | 110 / – | 154 / 119 | 178 / 135 | 222 / 155 | 366 / 195 | – / – | – / – | – / – | 0.535 | 0.563 |
| attn K | 174 / 166 | 117 / 106 | 137 / 118 | 157 / 134 | 237 / 166 | 317 / 246 | 369 / 311 | – / – | 0.752 | 0.878 |
| attn V | 112 / 105 | 120 / 113 | 121 / 306 | 341 / 310 | 397 / 318 | – / 406 | – / – | – / – | 0.543 | 0.728 |
| eh_proj | – / 121 | – / 149 | – / 173 | – / 209 | – / 245 | – / 389 | – / – | – / – | 0.305 | 0.586 |

Same kinds, after < 0 onset per bin (raw / smoothed):

| kind | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP fc1 | 53 / 54 | 51 / 49 | 63 / 58 | 67 / 62 | 77 / 65 | 77 / 67 | 77 / 72 | 81 / 75 |
| MLP fc2 | 54 / 55 | 50 / 48 | 63 / 60 | 67 / 67 | 93 / 72 | 117 / 79 | 169 / 87 | 249 / 93 |
| GDN in_proj | 54 / 56 | 58 / 59 | 77 / 71 | 90 / 83 | 122 / 101 | 134 / 127 | 154 / 147 | 183 / 175 |
| GDN out_proj + attn proj | 54 / 55 | 53 / 53 | 77 / 65 | 80 / 71 | 93 / 75 | 121 / 78 | 149 / 79 | 169 / 75 |
| attn Q | 88 / 68 | 80 / 60 | 123 / 84 | 275 / 93 | 323 / 297 | 383 / 329 | 399 / 380 | – / 457 |
| attn gate | 54 / 320 | 51 / 49 | 70 / 64 | 102 / 72 | 130 / 82 | 206 / 92 | 314 / 136 | 398 / 144 |
| attn K | 88 / 67 | 70 / 63 | 77 / 62 | 82 / 65 | 90 / 87 | 156 / 89 | 245 / 127 | 265 / 183 |
| attn V | 56 / 57 | 77 / 57 | 77 / 65 | 77 / 62 | 77 / 62 | 84 / 75 | 96 / 90 | 399 / 320 |
| eh_proj | – / 113 | – / 121 | – / 149 | – / 169 | – / 197 | – / 237 | – / 329 | – / 393 |

## Training lm loss and grad norm, monitor 5567307 − October 3789784 (muon-zero1 + GDP2, same layout): 100-step blocks, paired per step

A = mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon-5567307.log, B = mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3789784.log; d = A − B over the steps both logged (500 of 500); SE = sd(d)/√n; ρ1 = lag-1 autocorrelation; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).

| steps | n | loss A | loss B | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–100 | 100 | 8.3871 | 8.3869 | +0.0002 | 0.0002 | +0.04 | 0.0002 | 0.0022 | 0.0197 | +0.0131 ± 0.0113 |
| 101–200 | 100 | 4.5788 | 4.5809 | -0.0020 | 0.0013 | -0.13 | 0.0011 | 0.0126 | 0.0403 | -0.0204 ± 0.0210 |
| 201–300 | 100 | 3.5554 | 3.5600 | -0.0047 | 0.0008 | +0.41 | 0.0012 | 0.0077 | 0.0218 | -0.0192 ± 0.0117 |
| 301–400 | 100 | 2.9473 | 2.9491 | -0.0018 | 0.0005 | +0.54 | 0.0009 | 0.0048 | 0.0140 | -0.0050 ± 0.0077 |
| 401–500 | 100 | 2.6782 | 2.6784 | -0.0002 | 0.0004 | +0.66 | 0.0008 | 0.0038 | 0.0078 | -0.0013 ± 0.0075 |

Mean of the 5 block means: d = -0.00170 ± 0.00087 (SE across blocks). All common steps: d = -0.00170, SE 0.00033, ρ1 +0.14, SE_AR1 0.00038. First step with d ≠ 0: 3. Learning rate identical at all common steps: True.
