Window width 24 line steps (stagger K = 24); log to line step 500. '~' marks a window that runs past the log (fewer steps than the width; with K > 1 its parts are not weighted equally).

## T1. Uphill share per bin (all matrices), fronts

Uphill share = Σ uphill / Σ dirs_after over the window; front<0: deepest rank share down to which every bin has Σ after < 0; front≥0.9: every bin uphill share ≥ 0.9.

| centre | line steps | LR | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | front<0 | front≥0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 14–37 | 1.50e-05 | 0.040 | 0.064 | 0.088 | 0.125 | 0.164 | 0.193 | 0.222 | 0.289 | none | none |
| 50 | 39–62 | 3.00e-05 | 0.479 | 0.207 | 0.152 | 0.173 | 0.210 | 0.256 | 0.307 | 0.374 | none | none |
| 75 | 64–87 | 4.50e-05 | 0.791 | 0.514 | 0.381 | 0.319 | 0.301 | 0.320 | 0.350 | 0.397 | 2% | none |
| 100 | 89–112 | 6.00e-05 | 0.873 | 0.746 | 0.612 | 0.480 | 0.372 | 0.322 | 0.331 | 0.377 | 25% | none |
| 125 | 114–137 | 7.50e-05 | 0.933 | 0.838 | 0.739 | 0.615 | 0.480 | 0.376 | 0.344 | 0.374 | 50% | rank 1 |
| 150 | 139–162 | 9.00e-05 | 0.949 | 0.864 | 0.777 | 0.674 | 0.550 | 0.439 | 0.390 | 0.401 | 100% | rank 1 |
| 200 | 189–212 | 1.20e-04 | 0.956 | 0.860 | 0.781 | 0.697 | 0.602 | 0.505 | 0.448 | 0.440 | 100% | rank 1 |
| 250 | 239–262 | 1.50e-04 | 0.966 | 0.866 | 0.788 | 0.707 | 0.622 | 0.536 | 0.482 | 0.467 | 100% | rank 1 |
| 300 | 289–312 | 1.80e-04 | 0.968 | 0.861 | 0.783 | 0.707 | 0.627 | 0.550 | 0.502 | 0.484 | 100% | rank 1 |
| 400 | 389–412 | 2.40e-04 | 0.956 | 0.833 | 0.758 | 0.690 | 0.623 | 0.560 | 0.519 | 0.499 | 100% | rank 1 |
| 490 | ~479–500 | 2.94e-04 | 0.937 | 0.794 | 0.718 | 0.659 | 0.602 | 0.551 | 0.518 | 0.501 | 100% | rank 1 |

## T2. r = Σ after / Σ |after| per bin (all matrices)

| centre | line steps | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 14–37 | +0.992 | +0.870 | +0.650 | +0.578 | +0.487 | +0.403 | +0.293 | +0.157 |
| 50 | 39–62 | +0.024 | +0.503 | +0.925 | +0.931 | +0.877 | +0.748 | +0.536 | +0.274 |
| 75 | 64–87 | -0.929 | -0.852 | -0.417 | +0.178 | +0.569 | +0.636 | +0.470 | +0.292 |
| 100 | 89–112 | -0.948 | -0.958 | -0.903 | -0.797 | -0.513 | -0.005 | +0.286 | +0.289 |
| 125 | 114–137 | -0.986 | -0.977 | -0.955 | -0.919 | -0.804 | -0.479 | -0.038 | +0.157 |
| 150 | 139–162 | -0.997 | -0.982 | -0.971 | -0.946 | -0.882 | -0.735 | -0.430 | -0.140 |
| 200 | 189–212 | -0.999 | -0.992 | -0.976 | -0.952 | -0.890 | -0.774 | -0.584 | -0.350 |
| 250 | 239–262 | -0.999 | -0.994 | -0.975 | -0.946 | -0.886 | -0.769 | -0.595 | -0.406 |
| 300 | 289–312 | -0.999 | -0.990 | -0.973 | -0.939 | -0.861 | -0.723 | -0.524 | -0.321 |
| 400 | 389–412 | -0.998 | -0.986 | -0.960 | -0.916 | -0.818 | -0.667 | -0.468 | -0.278 |
| 490 | ~479–500 | -0.998 | -0.976 | -0.931 | -0.869 | -0.758 | -0.598 | -0.420 | -0.245 |

## T3. Onsets per bin (all matrices)

raw: first line step of 24 consecutive steps with the per-step value; smoothed: first step from which the 24-step centred moving value (complete windows) holds to the end of the log (the first step where it holds in brackets where it differs). LR from the job log at that line step.

| bin | after<0 raw | after<0 smoothed | LR raw | LR smoothed | uphill≥0.9 raw | uphill≥0.9 smoothed | LR raw | LR smoothed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 50 | 51 | 3.00e-05 | 3.06e-05 | 108 | 107 | 6.48e-05 | 6.42e-05 |
| to 1% | 52 | 59 | 3.12e-05 | 3.54e-05 | – | – | – | – |
| 1-2% | 70 | 69 | 4.20e-05 | 4.14e-05 | – | – | – | – |
| 2-5% | 83 | 80 | 4.98e-05 | 4.80e-05 | – | – | – | – |
| 5-10% | 100 | 85 | 6.00e-05 | 5.10e-05 | – | – | – | – |
| 10-25% | 147 | 100 | 8.82e-05 | 6.00e-05 | – | – | – | – |
| 25-50% | 203 | 122 | 1.22e-04 | 7.32e-05 | – | – | – | – |
| 50-100% | 268 | 133 | 1.61e-04 | 7.98e-05 | – | – | – | – |

## T4. Per kind of matrix: uphill ≥ 0.9 onset per bin (raw / smoothed), bottom-half uphill share

Routed experts: fc1 1024×2048 and fc2 2048×512, 256 per layer; the shared expert has the same shapes (1 of 257 matrices per layer in these groups) and cannot be separated. 2048×4096 = GDN out_proj + attention proj + eh_proj (all the same shape). Router 256×2048 and shared-expert gate 1×2048 (one singular direction: rank 1 only). The MTP layer's matrices share the main layers' shapes and are counted with them. 'n/a': the kind has no directions in that bin; '–': not reached by the end of the log.

With K = 24 a kind's per-step value exists only on the steps that score at least one of its parts, and holds 1/K of them: for a kind with gaps (fewer parts per rank than K) the raw onset (24 consecutive steps) cannot be met, so a raw '–' there means 'not measurable', not 'not reached'; where raw onsets exist they rest on noisier per-step values than at K = 1 and so tend to come later. The smoothed onsets (24-step windows, each part scored once per 24 steps) are the ones to compare across models.

| kind | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | 50–100% @300 | 50–100% @490 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MoE expert fc1 (+ shared) | 114 / 108 | – / – | – / – | – / – | – / – | – / – | – / – | – / – | 0.489 | 0.499 |
| MoE expert fc2 (+ shared) | 107 / 107 | – / – | – / – | – / – | – / – | – / – | – / – | – / – | 0.469 | 0.502 |
| attn Q | – / 60 | – / 261 | – / 294 | – / – | – / – | – / – | – / – | – / – | 0.495 | 0.542 |
| attn gate | – / 440 | – / 102 | – / 100 | – / 123 | – / 238 | – / – | – / – | – / – | 0.567 | 0.600 |
| attn K | – / 197 | – / 124 | – / 106 | – / 148 | – / 213 | – / 268 | – / 429 | – / – | 0.802 | 0.788 |
| attn V | – / 68 | – / 140 | – / 148 | – / 174 | – / 188 | – / 474 | – / – | – / – | 0.611 | 0.628 |
| GDN in_proj | – / 61 | – / 81 | – / 85 | – / 96 | – / 101 | – / 467 | – / – | – / – | 0.696 | 0.661 |
| GDN out_proj + attn proj + eh_proj | – / 60 | – / 88 | – / 102 | – / 121 | – / 238 | – / – | – / – | – / – | 0.607 | 0.607 |
| router | – / 420 | – / 78 | – / 84 | – / 85 | – / 99 | – / 99 | – / 455 | – / – | 0.865 | 0.810 |
| shared-expert gate | – / 191 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

Same kinds, after < 0 onset per bin (raw / smoothed):

| kind | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MoE expert fc1 (+ shared) | 50 / 48 | 79 / 59 | 103 / 63 | 127 / 69 | 151 / 61 | 175 / 59 | 186 / 59 | 196 / 59 |
| MoE expert fc2 (+ shared) | 49 / 48 | 53 / 58 | 78 / 63 | 78 / 69 | 118 / 82 | 174 / 100 | 226 / 164 | 294 / 236 |
| attn Q | – / 53 | – / 60 | – / 78 | – / 84 | – / 237 | – / 276 | – / 294 | – / 348 |
| attn gate | – / 53 | – / 59 | – / 75 | – / 80 | – / 99 | – / 107 | – / 128 | – / 147 |
| attn K | – / 51 | – / 51 | – / 52 | – / 53 | – / 58 | – / 58 | – / 74 | – / 154 |
| attn V | – / 51 | – / 51 | – / 73 | – / 54 | – / 51 | – / 57 | – / 68 | – / 75 |
| GDN in_proj | – / 57 | – / 61 | – / 76 | – / 81 | – / 85 | – / 107 | – / 133 | – / 157 |
| GDN out_proj + attn proj + eh_proj | – / 53 | – / 60 | – / 72 | – / 84 | – / 85 | – / 106 | – / 112 | – / 109 |
| router | – / 55 | – / 57 | – / 57 | – / 65 | – / 74 | – / 80 | – / 84 | – / 105 |
| shared-expert gate | – / 62 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |

## Training lm loss and grad norm, monitor 5567432 − October 3708048 (muon-zero1 + GDP2, same layout): 100-step blocks, paired per step

A = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max500-ppmon-5567432.log, B = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3708048.log; d = A − B over the steps both logged (461 of 461); SE = sd(d)/√n; ρ1 = lag-1 autocorrelation; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).

| steps | n | loss A | loss B | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–100 | 100 | 9.3753 | 9.3773 | -0.0020 | 0.0010 | -0.50 | 0.0006 | 0.0104 | 0.0439 | -0.1176 ± 0.1140 |
| 101–200 | 100 | 4.9172 | 4.9188 | -0.0015 | 0.0008 | -0.01 | 0.0008 | 0.0077 | 0.0188 | -0.0300 ± 0.0213 |
| 201–300 | 100 | 3.4930 | 3.4924 | +0.0005 | 0.0006 | +0.39 | 0.0009 | 0.0061 | 0.0189 | -0.0150 ± 0.0086 |
| 301–400 | 100 | 2.8536 | 2.8526 | +0.0010 | 0.0003 | +0.47 | 0.0005 | 0.0032 | 0.0101 | -0.0053 ± 0.0041 |
| 401–500 | 61 | 2.6429 | 2.6418 | +0.0010 | 0.0003 | +0.28 | 0.0004 | 0.0023 | 0.0061 | +0.0214 ± 0.0176 |

Mean of the 5 block means: d = -0.00019 ± 0.00065 (SE across blocks). All common steps: d = -0.00029, SE 0.00032, ρ1 -0.11, SE_AR1 0.00029. First step with d ≠ 0: 3. Learning rate identical at all common steps: True.

## Training lm loss and grad norm, monitor 5567432 − October 3706874 (plain muon, no ZeRO-1 / GDP2, older patch set): 100-step blocks, paired per step

A = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max500-ppmon-5567432.log, B = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-max500-3706874.log; d = A − B over the steps both logged (500 of 500); SE = sd(d)/√n; ρ1 = lag-1 autocorrelation; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).

| steps | n | loss A | loss B | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–100 | 100 | 9.3753 | 9.3742 | +0.0011 | 0.0011 | -0.23 | 0.0008 | 0.0105 | 0.0351 | -0.0900 ± 0.0823 |
| 101–200 | 100 | 4.9172 | 4.9163 | +0.0009 | 0.0008 | -0.03 | 0.0008 | 0.0082 | 0.0252 | -0.0127 ± 0.0203 |
| 201–300 | 100 | 3.4930 | 3.4802 | +0.0128 | 0.0006 | +0.44 | 0.0010 | 0.0061 | 0.0267 | -0.0084 ± 0.0080 |
| 301–400 | 100 | 2.8536 | 2.8385 | +0.0151 | 0.0003 | +0.45 | 0.0005 | 0.0030 | 0.0217 | +0.0011 ± 0.0039 |
| 401–500 | 100 | 2.6098 | 2.5954 | +0.0144 | 0.0002 | +0.46 | 0.0004 | 0.0023 | 0.0204 | +0.0134 ± 0.0111 |

Mean of the 5 block means: d = +0.00885 ± 0.00322 (SE across blocks). All common steps: d = +0.00885, SE 0.00042, ρ1 +0.47, SE_AR1 0.00069. First step with d ≠ 0: 3. Learning rate identical at all common steps: True.

## Training lm loss and grad norm, noise reference: October 3706874 − 3708048: 100-step blocks, paired per step

A = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-max500-3706874.log, B = mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3708048.log; d = A − B over the steps both logged (461 of 461); SE = sd(d)/√n; ρ1 = lag-1 autocorrelation; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).

| steps | n | loss A | loss B | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–100 | 100 | 9.3742 | 9.3773 | -0.0031 | 0.0009 | -0.08 | 0.0008 | 0.0088 | 0.0218 | -0.0277 ± 0.1133 |
| 101–200 | 100 | 4.9163 | 4.9188 | -0.0025 | 0.0009 | -0.18 | 0.0008 | 0.0092 | 0.0245 | -0.0173 ± 0.0226 |
| 201–300 | 100 | 3.4802 | 3.4924 | -0.0122 | 0.0006 | +0.48 | 0.0011 | 0.0065 | 0.0284 | -0.0066 ± 0.0075 |
| 301–400 | 100 | 2.8385 | 2.8526 | -0.0141 | 0.0004 | +0.53 | 0.0007 | 0.0039 | 0.0241 | -0.0064 ± 0.0044 |
| 401–500 | 61 | 2.6284 | 2.6418 | -0.0134 | 0.0002 | +0.20 | 0.0003 | 0.0018 | 0.0171 | -0.0011 ± 0.0067 |

Mean of the 5 block means: d = -0.00906 ± 0.00259 (SE across blocks). All common steps: d = -0.00869, SE 0.00040, ρ1 +0.39, SE_AR1 0.00061. First step with d ≠ 0: 3. Learning rate identical at all common steps: True.
