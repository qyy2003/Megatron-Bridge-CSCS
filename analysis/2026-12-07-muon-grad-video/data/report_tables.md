## Similarity over training (all 101 matrices pooled, means over the steps; run of 2000 steps)

| steps | two datacenters, same step | signs agree | 1 step earlier | 2 steps | 4 steps | 8 steps | momentum |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2–10 | 0.20 | 0.64 | 0.32 | 0.30 | 0.23 | 0.13 | 0.39 |
| 11–50 | 0.57 | 0.72 | 0.62 | 0.61 | 0.51 | 0.35 | 0.52 |
| 51–200 | 0.91 | 0.83 | -0.72 | 0.67 | 0.28 | 0.03 | -0.07 |
| 201–500 | 0.91 | 0.75 | -0.80 | 0.56 | 0.10 | 0.01 | -0.45 |
| 501–1,000 | 0.83 | 0.66 | -0.79 | 0.64 | 0.30 | 0.01 | -0.45 |
| 1,001–1,500 | 0.78 | 0.64 | -0.80 | 0.70 | 0.44 | 0.05 | -0.44 |
| 1,501–2,000 | 0.78 | 0.64 | -0.81 | 0.71 | 0.47 | 0.09 | -0.44 |

## Sizes: persistence of the row and column energies, and how peaked the values are

| steps | rows, previous step | columns, previous step | rows, other datacenter | columns, other datacenter | excess kurtosis | after dividing by row × column scale | clip factor | momentum energy / gradient energy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2–10 | 0.96 | 0.88 | 0.95 | 0.82 | 7.33 | 0.82 | 0.43 | 0.024 |
| 11–50 | 0.89 | 0.88 | 0.91 | 0.89 | 49.91 | 3.17 | 0.34 | 0.267 |
| 51–200 | 0.84 | 0.94 | 0.96 | 0.99 | 228.58 | 1.76 | 0.75 | 0.052 |
| 201–500 | 0.83 | 0.84 | 0.96 | 0.98 | 118.94 | 0.38 | 1.00 | 0.003 |
| 501–1,000 | 0.84 | 0.93 | 0.89 | 0.97 | 213.43 | 0.51 | 1.00 | 0.003 |
| 1,001–1,500 | 0.80 | 0.97 | 0.82 | 0.97 | 183.53 | 0.88 | 1.00 | 0.003 |
| 1,501–2,000 | 0.78 | 0.98 | 0.79 | 0.98 | 264.54 | 1.38 | 1.00 | 0.003 |

## Bits per value an ideal Gaussian coder would save (energy-based bounds)

| steps | predict from the previous step | from the momentum | from the other datacenter | ceiling (all that is shared) | sizes from the previous step's rows × columns | sizes per element, running mean | sizes from own rows × columns (sent) | sizes from the other datacenter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2–10 | 0.08 | 0.07 | 0.03 | 0.16 | 0.37 | 0.11 | 0.23 | 0.33 |
| 11–50 | 0.57 | 0.27 | 0.46 | 0.78 | 0.78 | 0.70 | 0.66 | 0.75 |
| 51–200 | 0.67 | 0.03 | 1.42 | 1.89 | 1.15 | 1.15 | 1.30 | 1.25 |
| 201–500 | 0.74 | 0.16 | 1.26 | 1.73 | 0.82 | 0.87 | 0.98 | 0.88 |
| 501–1,000 | 0.70 | 0.15 | 0.85 | 1.28 | 0.73 | 0.75 | 0.78 | 0.68 |
| 1,001–1,500 | 0.74 | 0.13 | 0.69 | 1.11 | 0.73 | 0.76 | 0.76 | 0.65 |
| 1,501–2,000 | 0.77 | 0.14 | 0.69 | 1.11 | 0.75 | 0.80 | 0.78 | 0.66 |

## By kind of matrix, steps 1,001–2,000

| kind (matrices) | two datacenters | 1 step earlier | 2 steps | 4 steps | 8 steps |
|---|---:|---:|---:|---:|---:|
| all 101 matrices | 0.78 | -0.81 | 0.71 | 0.45 | 0.07 |
| attention Q,K,V (6) | 0.90 | -0.89 | 0.78 | 0.52 | 0.09 |
| attention output (6) | 0.87 | -0.86 | 0.73 | 0.44 | 0.01 |
| Gated DeltaNet input (18) | 0.78 | -0.80 | 0.69 | 0.44 | 0.05 |
| Gated DeltaNet output (18) | 0.74 | -0.74 | 0.63 | 0.38 | 0.01 |
| MLP first layer (24) | 0.61 | -0.66 | 0.59 | 0.38 | 0.06 |
| MLP second layer (24) | 0.70 | -0.75 | 0.66 | 0.43 | 0.09 |
| MTP input projection (1) | 0.80 | -0.80 | 0.75 | 0.55 | 0.22 |
| MTP attention Q,K,V (1) | 0.82 | -0.83 | 0.78 | 0.62 | 0.32 |
| MTP attention output (1) | 0.85 | -0.84 | 0.78 | 0.60 | 0.28 |
| MTP MLP first layer (1) | 0.88 | -0.88 | 0.82 | 0.68 | 0.41 |
| MTP MLP second layer (1) | 0.91 | -0.91 | 0.86 | 0.73 | 0.48 |

## What each technique saves: bits per value at the same error (step = 1 × rms, error 0.29 × rms of one gradient)

| coder | steps 68–107 | steps 458–497 | steps 1,008–1,047 | steps 1,908–1,947 |
|---|---:|---:|---:|---:|
| entropy coder, one table per matrix (reference) | 1.60 | 1.88 | 1.91 | 1.88 |
| + sizes from the previous step's row × column energies | 1.32 (-0.28) | 1.70 (-0.18) | 1.74 (-0.17) | 1.70 (-0.18) |
| + sizes per element, running mean of earlier steps | 1.33 (-0.27) | 1.70 (-0.19) | 1.74 (-0.17) | 1.70 (-0.19) |
| + sizes from the previous step's 16 × 16 blocks | 1.55 (-0.04) | 1.83 (-0.05) | 1.85 (-0.05) | 1.83 (-0.06) |
| + sizes from own row × column energies, sent along | 1.21 (-0.39) | 1.64 (-0.25) | 1.68 (-0.23) | 1.60 (-0.28) |
| + sizes from the other datacenter's gradient | 1.23 (-0.37) | 1.65 (-0.24) | 1.72 (-0.18) | 1.69 (-0.19) |
| rows × columns, + values predicted from the previous step | 1.20 (-0.12) | 1.56 (-0.15) | 1.67 (-0.07) | 1.65 (-0.05) |
| rows × columns, + values predicted from the momentum | 1.40 (+0.08) | 1.75 (+0.05) | 1.79 (+0.05) | 1.77 (+0.07) |
| rows × columns, + other datacenter's values known (bound) | 0.70 (-0.62) | 1.36 (-0.34) | 1.62 (-0.12) | 1.60 (-0.10) |
| rows × columns, + largest direction sent as factors | 0.91 (-0.41) | 1.45 (-0.25) | 1.49 (-0.25) | 1.36 (-0.35) |
| rows × columns, + 4 largest directions sent as factors | 0.78 (-0.54) | 1.40 (-0.31) | 1.46 (-0.28) | 1.34 (-0.37) |
| rows × columns, + momentum's singular basis | 0.55 (-0.77) | 1.20 (-0.50) | 1.30 (-0.44) | 1.21 (-0.50) |
| rows × columns, + cosine transform | 1.75 (+0.44) | 2.01 (+0.31) | 1.99 (+0.25) | 1.93 (+0.23) |

## Bits against errors (pooled over the 101 matrices): bits / error of the momentum / error of Muon's update

| coder | steps 68–107 | steps 458–497 | steps 1,008–1,047 | steps 1,908–1,947 |
|---|---:|---:|---:|---:|
| half of the batch dropped (yardstick, not a coder) | 8.00 / 0.12 / 0.38 | 8.00 / 0.71 / 0.79 | 8.00 / 1.01 / 0.82 | 8.00 / 1.01 / 0.82 |
| entropy coder, step 0.5 | 1.93 / 0.09 / 1.00 | 2.46 / 0.33 / 0.69 | 2.52 / 0.31 / 0.59 | 2.47 / 0.31 / 0.62 |
| entropy coder, step 1 | 1.32 / 0.17 / 1.17 | 1.70 / 0.66 / 0.90 | 1.74 / 0.62 / 0.81 | 1.70 / 0.63 / 0.84 |
| entropy coder, step 2 | 0.87 / 0.35 / 1.30 | 1.12 / 1.31 / 1.09 | 1.15 / 1.23 / 1.02 | 1.12 / 1.26 / 1.04 |
| + error feedback, step 0.5 | 2.09 / 0.03 / 0.87 | 2.54 / 0.11 / 0.56 | 2.59 / 0.10 / 0.47 | 2.54 / 0.10 / 0.49 |
| + error feedback, step 1 | 1.60 / 0.06 / 1.07 | 1.86 / 0.22 / 0.76 | 1.89 / 0.20 / 0.67 | 1.85 / 0.21 / 0.70 |
| + error feedback, step 2 | 1.30 / 0.13 / 1.23 | 1.41 / 0.43 / 0.97 | 1.41 / 0.41 / 0.89 | 1.40 / 0.41 / 0.91 |
| + error feedback, step 4 | 1.16 / 0.25 / 1.34 | 1.18 / 0.86 / 1.15 | 1.18 / 0.81 / 1.09 | 1.18 / 0.83 / 1.10 |
| largest direction as factors + error feedback, step 1 | 1.33 / 0.06 / 1.07 | 1.65 / 0.22 / 0.76 | 1.67 / 0.20 / 0.67 | 1.57 / 0.21 / 0.70 |
| largest direction as factors + error feedback, step 2 | 1.17 / 0.13 / 1.23 | 1.30 / 0.43 / 0.97 | 1.30 / 0.41 / 0.89 | 1.25 / 0.41 / 0.91 |
| momentum basis + error feedback, step 1 | 1.20 / 0.06 / 1.07 | 1.47 / 0.22 / 0.76 | 1.54 / 0.20 / 0.67 | 1.47 / 0.21 / 0.70 |
| momentum basis, shaped error, error feedback, step 1 | 1.33 / 0.06 / 0.66 | 1.73 / 0.22 / 0.56 | 1.79 / 0.20 / 0.50 | 1.73 / 0.21 / 0.51 |
| momentum basis, shaped error, error feedback, step 2 | 1.16 / 0.13 / 0.95 | 1.32 / 0.43 / 0.81 | 1.35 / 0.41 / 0.75 | 1.32 / 0.41 / 0.76 |
| momentum basis, shaped error, error feedback, step 4 | 1.09 / 0.25 / 1.19 | 1.14 / 0.86 / 1.05 | 1.16 / 0.81 / 1.00 | 1.15 / 0.83 / 1.00 |
| row × column shaped error, error feedback, step 1 | 2.04 / 0.06 / 0.91 | 2.15 / 0.22 / 0.67 | 2.18 / 0.20 / 0.58 | 2.20 / 0.21 / 0.60 |
| sign, error feedback | 1.00 / 0.28 / 1.16 | 1.00 / 0.62 / 0.91 | 1.00 / 0.58 / 0.83 | 1.00 / 0.58 / 0.84 |
| 2 bits, row × column scaled, error feedback | 2.02 / 0.09 / 0.94 | 2.02 / 0.27 / 0.70 | 2.02 / 0.25 / 0.63 | 2.02 / 0.26 / 0.65 |
| 3 bits, row × column scaled, error feedback | 3.02 / 0.07 / 0.79 | 3.02 / 0.15 / 0.52 | 3.02 / 0.16 / 0.46 | 3.02 / 0.18 / 0.49 |
| 4 bits, row × column scaled, error feedback | 4.02 / 0.03 / 0.60 | 4.02 / 0.09 / 0.37 | 4.02 / 0.09 / 0.32 | 4.02 / 0.09 / 0.35 |
| 4 bits, row × column scaled, no feedback | 4.02 / 0.11 / 0.77 | 4.02 / 0.27 / 0.51 | 4.02 / 0.25 / 0.43 | 4.02 / 0.26 / 0.47 |
| largest 10% of the values, error feedback | 2.07 / 0.17 / 1.07 | 2.07 / 0.43 / 0.92 | 2.07 / 0.43 / 0.87 | 2.07 / 0.44 / 0.89 |
| rank 1/16, error feedback | 1.20 / 0.08 / 0.52 | 1.20 / 0.38 / 1.01 | 1.20 / 0.46 / 1.01 | 1.20 / 0.41 / 1.00 |
| rank 1/4, error feedback | 4.82 / 0.03 / 0.27 | 4.82 / 0.17 / 0.65 | 4.82 / 0.21 / 0.66 | 4.82 / 0.19 / 0.66 |

## The largest singular direction of each matrix's gradient (means over the 101 matrices and the window's steps)

| steps | share of the energy | three largest | cosine of the two datacenters' largest parts | against 1 step earlier | 2 steps | 4 steps | 8 steps | share of matrix-steps with sign flip (< −0.5) | remainder: two datacenters | remainder: 1 step earlier | same input direction across the 50 reading matrices (mean abs. cosine of pairs) | same output direction across the 51 writing matrices |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60–107 | 0.84 | 0.90 | 0.97 | -0.77 | 0.76 | 0.43 | 0.03 | 0.93 | 0.83 | -0.47 | 0.78 | 0.66 |
| 450–497 | 0.60 | 0.71 | 0.96 | -0.81 | 0.62 | 0.18 | 0.06 | 0.99 | 0.63 | -0.60 | 0.77 | 0.61 |
| 1,000–1,047 | 0.60 | 0.69 | 0.88 | -0.85 | 0.74 | 0.46 | 0.09 | 0.99 | 0.36 | -0.41 | 0.80 | 0.56 |
| 1,900–1,947 | 0.68 | 0.75 | 0.86 | -0.85 | 0.76 | 0.54 | 0.18 | 1.00 | 0.31 | -0.36 | 0.82 | 0.53 |

## By band of the momentum's singular directions (left and right direction from the same band): share of the gradient's energy / cosine of the two datacenters / cosine with the previous step

| band | steps 60–107 | steps 450–497 | steps 1,000–1,047 | steps 1,900–1,947 |
|---|---:|---:|---:|---:|
| top 1% | 0.535 / 0.99 / -0.83 | 0.532 / 1.00 / -0.90 | 0.498 / 0.99 / -0.96 | 0.458 / 0.99 / -0.98 |
| 1-10% | 0.026 / 0.92 / -0.64 | 0.024 / 0.84 / -0.74 | 0.010 / 0.64 / -0.66 | 0.006 / 0.57 / -0.59 |
| 10-50% | 0.004 / 0.50 / -0.23 | 0.010 / 0.44 / -0.40 | 0.010 / 0.22 / -0.25 | 0.007 / 0.18 / -0.19 |
| 50-100% | 0.002 / 0.24 / -0.12 | 0.003 / 0.25 / -0.24 | 0.004 / 0.11 / -0.12 | 0.003 / 0.09 / -0.08 |

