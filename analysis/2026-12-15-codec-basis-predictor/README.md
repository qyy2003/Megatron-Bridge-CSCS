# How good is the codec's basis predictor? N_hat vs the Nesterov input (0.8B), 2026-12-15

WORKLOG §28. Background: `analysis/2026-12-09-xdc-gradient-codec/README.md` (codec, bench, scheme B).

## Question

The codec B:1.4+EF codes each datacenter's gradient in the singular basis of an estimate of Muon's Nesterov input,

    N_hat_t = mu^2 M_t + (1 - mu^2) c G_{t-1}         (what the codec uses)
    N_t     = mu^2 M_t + (1 - mu^2) c_t G_t           (what Newton-Schulz orthogonalizes)

How accurate is N_hat, and is G_{t-2} better than G_{t-1}? Under the ping-pong the gradient flips every step (whole lag-1
cosine about -0.8, lag-2 about +0.7 at 0.8B), so c G_{t-1} points roughly against c_t G_t. Part A answers this in
Frobenius norm over the whole run, exactly, from the recorded scalars. Part B (GPU bench) asks whether the basis,
which is what the codec actually uses, suffers as much, and what this costs in bits.

## Definitions and conventions

- M_t = Megatron's momentum buffer **before** step t (recorded as `mm`, `gm` by the gradstat recorder, patch
  `xdc-gradstat`: "M: the momentum buffer before the step"). M_1 = 0 (recorded as nan at step 1).
- G_t = reduced gradient (mean of the two datacenters) **before** clipping; c_t = clip factor of step t = sqrt(gc / gg);
  x_t = c_t G_t is what the optimizer uses. mu = 0.95.
- Megatron's EMA buffer: M_{t+1} = lerp(M_t, x_t, 1 - mu) = mu M_t + (1 - mu) x_t.
- Nesterov input: N_t = lerp(x_t, M_{t+1}, mu) = mu^2 M_t + (1 - mu^2) x_t; O_t = NS(N_t).
- Candidates N_hat(P) = mu^2 M_t + (1 - mu^2) P:

| name | P | note |
|---|---|---|
| `cur` | c_{t-1} G_{t-1} | the codec's choice (the bench writes c_t G_{t-1}: identical where c = 1, i.e. every step from ~150 on and all of windows 494, 1004, 1904; Part B adds `bench` = c_t G_{t-1} at window 104) |
| `t2` | c_{t-2} G_{t-2} | the user's proposal |
| `zero` | 0 | basis of M_t alone |
| `neg` | -c_{t-1} G_{t-1} | |
| `fit1` | beta x_{t-1}, beta = <x_{t-1}, x_{t-2}> / \|x_{t-2}\|^2 | causal: regress the previous step on the one before; Part A per matrix, Part B per part |
| `fit2` | b1 x_{t-1} + b2 x_{t-2}, (b1, b2) = least squares of x_{t-1} on (x_{t-2}, x_{t-3}) | causal, as fit1 |
| `is1`, `is2` | as fit1 / fit2 with one beta (pair) fitted **in-sample** over the block's matrices and steps | Part A only; the best any constant beta can do |
| `prevN` | the previous exact input N_{t-1} | N_{t-1} = mu M_t + (1 - mu) x_{t-1}, so mu N_{t-1} = N_hat(mu / (1 + mu) x_{t-1}) = N_hat(0.487 x_{t-1}): its basis is that of +0.487 x `cur`; Frobenius reported for mu N_{t-1} |
| `oracle` | x_t | N itself (not realisable): the bound |

## Part A: Frobenius accuracy over the whole run (login node, exact)

`scripts/nhat_frobenius.py` (numpy; reader adapted from `analysis/2026-12-14-signal-consistency/scripts/gradstat_consistency.py`,
its `kind()` imported). Data: GRADSTAT of 5553596 (steps 1-2,000) and its continuation 5564347 (2,001-2,400), 101 Muon
matrices, every step: gg, gc, mm, gm, gg_l1, gg_l2.

**Every needed product is exact; no bounds were needed.** With x_t = c_t G_t, the 4 x 4 Gram matrix of
(M_t, x_t, x_{t-1}, x_{t-2}) follows from the records:

    <M_t, x_t> = c_t gm_t,  <x_t, x_{t-k}> = c_t c_{t-k} gg_lk_t,  |x_t|^2 = gc_t,
    <M_t, x_{t-1}> = mu c_{t-1} gm_{t-1} + (1 - mu) gc_{t-1}
    <M_t, x_{t-2}> = mu <M_{t-1}, x_{t-2}> + (1 - mu) c_{t-1} c_{t-2} gg_l1_{t-1}

and |N_hat - N|^2, <N_hat, N>, |N_hat|^2 are quadratic forms of it for every candidate (fit2 needs <x_{t-1}, x_{t-3}> =
c c gg_l2_{t-1} as well). Tables are ratios of sums over matrices and steps; the steps used are those where every
candidate is defined (t >= 4, so block 2-5 is 4-5). Part B's self-test checks these closed forms against direct
Frobenius norms on a synthetic window.

Reproduce:

    R=$MBCSCS_CAP/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2
    python3 scripts/nhat_frobenius.py --run $R-max2000/logs/gradstat --run $R-max2400/logs/gradstat \
        --out data > data/partA_tables.md        # 75 s; also data/partA_{blocks,kinds,steps,windows}.csv

### Findings

1. **Conventions hold to rounding** (A.0): |M_{t+1}|^2 predicted from step t's records (mu = 0.95, lerp form, c inside,
   M before the step) agrees to 2.9e-9 pooled (max 5.8e-8) over 242,299 (step, matrix) pairs, also across the
   2,000 -> 2,001 restart (3.2e-8). The alternatives fail: no clip factor 0.25 pooled (max 13), mu = 0.9 0.14,
   heavy ball 19. The lag fields are the pre-clip <G_t, G_{t-k}>: <G_2, M_2> and <G_3, M_3> are reproduced from them
   to 1.8e-8.
2. **The current estimate is worse than no gradient term from step ~150 on.** Blocks 301-2,400: |N_hat - N| / |N| =
   2.10-2.16 and cos(N_hat, N) = -0.42 to -0.48 for `cur`, against 1.11-1.14 and -0.02 to +0.07 for `zero`. The codec's
   input estimate points away from N.
3. **Why: N is dominated by the current gradient.** |cG| / |M| = 18.5-20 (pooled; the median per matrix and step is 13),
   cos(cG, M) = -0.43 to -0.48. Shares of |N|^2: gradient term 1.22-1.30, cross term -0.53 to -0.58, momentum term
   0.28-0.31. Swapping x_t for x_{t-1}, with lag-1 cosine -0.80, then gives an error of about twice |N|.
4. **The user's G_{t-2} roughly halves the error**: `t2` 0.85-0.91 from 701 on (1.04-1.07 at 301-600, where lag 2 is
   only +0.56 to +0.58), cos +0.64 to +0.68 (+0.49 to +0.53). It beats `cur` and `zero` but loses to `neg` (0.69-0.76, cos
   +0.70 to +0.75).
5. **The best is a fitted coefficient on G_{t-1}**: `fit1` (causal, per matrix) 0.65-0.74, cos +0.68 to +0.76. That is
   within 0.03 of the in-sample optimum `is1`, so beta is stable over time: -0.78 to -0.81 (in-sample) from step 151 on,
   = the lag-1 cosine, and the causal per-matrix median is -0.65 to -0.77. A second lag adds 0.01-0.05 (`fit2`
   0.63-0.69); its in-sample pair is (-0.94, -0.18) at 401-500 and (-0.68, +0.16) late. About 0.65 |N| is unpredictable
   from the past (batch noise and the signal's own variation).
6. `prevN` (mu N_{t-1} = N_hat(+0.487 x_{t-1})) is bad for the same reason: 1.57-1.62, cos -0.30 to -0.37.
7. **Early phase.** Up to step 50, clipping is active (mean c 0.27-0.43), |x| / |M| falls from 8 to 1.4 and consecutive
   gradients are positively correlated (lag-1 +0.87 at 31-40), so `cur` is fine (0.08 at 31-50). The flip comes at
   51-70 (lag-1 -0.04 -> -0.80); `cur` degrades to 0.71 (61-70), 1.02 (81-100) and 1.75 (151-200).
8. **Per kind** (A.4): attention QKV has the strongest flip (lag-1 -0.86 to -0.90): there `cur` is worst (2.36-2.40,
   cos -0.69 to -0.74) and `neg` / `fit` are best (0.54-0.64). gdn_out and fc1 flip least at 401-1,000 (lag-1 -0.63 to -0.76):
   `cur` cos -0.05 to -0.39 there, and `t2` reaches `neg`'s cosine (fc1 +0.67 / +0.67 at 901-1,000) but not its error.
9. **The lead's rough estimate**, checked: it assumed |G| ~ 9.5 |M| and no G-M correlation. Exactly, at 901-1,000:
   |cG| / |M| = 18.7 pooled and cos(cG, M) = -0.44. The negative cross term makes |N| smaller, so every relative error
   is larger than estimated: `cur` 2.11 (estimate 1.8), `zero` 1.11 (0.95), `t2` 0.89 (0.76), `neg` 0.71 (0.60),
   cos(`cur`) -0.43 (-0.15). The ranking is as expected.

Part B then asks whether the basis suffers as much. A Frobenius error of 2 |N| does not by itself fix the basis: the
top singular directions can coincide while the singular values and the mixing with M differ. **Answer: the basis does
get worse, but the codec's rate does not.** All realisable candidates code within 0.01 bits per value of `cur` at the
late windows (0.03 at step 104), against an oracle headroom of 0.24 bits (Part B, "Results").

### Part A tables (from `data/partA_tables.md`; per-kind composition and the Part B windows there)

#### A.0 Convention check: |M_{t+1}|^2 predicted from step t's records

| convention | (t, matrix) pairs | pooled rel. error | median | max |
|---|---:|---:|---:|---:|
| assumed: lerp(M, c G, 1-mu), mu=0.95 | 242299 | 2.87e-09 | 7.20e-09 | 5.78e-08 |
| no clip factor (c = 1) | 242299 | 2.50e-01 | 7.76e-09 | 1.28e+01 |
| mu = 0.9 | 242299 | 1.38e-01 | 9.81e-01 | 8.60e+00 |
| heavy ball M' = mu M + c G | 242299 | 1.92e+01 | 1.80e+02 | 2.63e+03 |

Across the run boundary (2000 -> 2001, continuation 5564347): max rel. error 3.23e-08.
Exact lag check (M_1 = 0): <G_2, M_2> = (1-mu) c_1 gg_l1_2: max rel. error 1.80e-08 (pooled 1.75e-08); <G_3, M_3> = (1-mu)(c_2 gg_l1_3 + mu c_1 gg_l2_3): max 1.60e-08 (pooled 1.56e-08).

#### A.1 Relative error |N_hat - N| / |N| per step block (all 101 matrices)

is1 / is2: beta(s) fitted in-sample per block; fit1 / fit2: causal per matrix; prevN as mu N_{t-1}; oracle = 0 by construction.

| block | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-5 | 0.62 | 0.62 | 0.55 | 0.90 | 0.52 | 0.50 | 0.49 | 0.51 | 0.50 | 0.00 |
| 6-10 | 0.52 | 0.53 | 0.43 | 0.70 | 0.42 | 0.41 | 0.40 | 0.42 | 0.41 | 0.00 |
| 11-20 | 0.43 | 0.43 | 0.35 | 0.54 | 0.35 | 0.33 | 0.32 | 0.34 | 0.33 | 0.00 |
| 31-40 | 0.08 | 0.09 | 0.16 | 0.32 | 0.10 | 0.07 | 0.07 | 0.08 | 0.07 | 0.00 |
| 41-50 | 0.08 | 0.09 | 0.14 | 0.27 | 0.09 | 0.08 | 0.08 | 0.08 | 0.08 | 0.00 |
| 51-60 | 0.28 | 0.16 | 0.20 | 0.27 | 0.22 | 0.16 | 0.14 | 0.20 | 0.14 | 0.00 |
| 61-70 | 0.71 | 0.20 | 0.38 | 0.24 | 0.54 | 0.20 | 0.16 | 0.23 | 0.18 | 0.00 |
| 81-100 | 1.02 | 0.41 | 0.54 | 0.35 | 0.76 | 0.27 | 0.25 | 0.33 | 0.32 | 0.00 |
| 151-200 | 1.75 | 0.86 | 0.93 | 0.60 | 1.31 | 0.56 | 0.54 | 0.57 | 0.56 | 0.00 |
| 301-400 | 2.14 | 1.06 | 1.12 | 0.71 | 1.60 | 0.67 | 0.64 | 0.67 | 0.65 | 0.00 |
| 401-500 | 2.16 | 1.07 | 1.14 | 0.73 | 1.62 | 0.70 | 0.67 | 0.69 | 0.68 | 0.00 |
| 501-600 | 2.13 | 1.04 | 1.13 | 0.76 | 1.60 | 0.74 | 0.69 | 0.71 | 0.71 | 0.00 |
| 701-800 | 2.11 | 0.91 | 1.11 | 0.71 | 1.58 | 0.68 | 0.66 | 0.67 | 0.67 | 0.00 |
| 901-1000 | 2.11 | 0.89 | 1.11 | 0.71 | 1.58 | 0.66 | 0.65 | 0.67 | 0.67 | 0.00 |
| 1201-1300 | 2.10 | 0.87 | 1.11 | 0.70 | 1.57 | 0.65 | 0.64 | 0.67 | 0.66 | 0.00 |
| 1501-1600 | 2.11 | 0.85 | 1.11 | 0.69 | 1.58 | 0.65 | 0.63 | 0.65 | 0.65 | 0.00 |
| 1901-2000 | 2.13 | 0.85 | 1.12 | 0.69 | 1.59 | 0.65 | 0.64 | 0.65 | 0.65 | 0.00 |
| 2301-2400 | 2.15 | 0.85 | 1.13 | 0.69 | 1.61 | 0.67 | 0.66 | 0.66 | 0.65 | 0.00 |

#### A.2 cos(N_hat, N) per step block

| block | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-5 | +0.82 | +0.83 | +0.88 | +0.44 | +0.86 | +0.87 | +0.87 | +0.86 | +0.87 | +1.00 |
| 6-10 | +0.88 | +0.88 | +0.91 | +0.72 | +0.91 | +0.91 | +0.92 | +0.91 | +0.91 | +1.00 |
| 11-20 | +0.91 | +0.91 | +0.95 | +0.85 | +0.94 | +0.95 | +0.95 | +0.94 | +0.94 | +1.00 |
| 31-40 | +1.00 | +1.00 | +0.99 | +0.98 | +1.00 | +1.00 | +1.00 | +1.00 | +1.00 | +1.00 |
| 41-50 | +1.00 | +1.00 | +0.99 | +0.97 | +1.00 | +1.00 | +1.00 | +1.00 | +1.00 | +1.00 |
| 51-60 | +0.96 | +0.99 | +0.98 | +0.96 | +0.97 | +0.99 | +0.99 | +0.98 | +0.99 | +1.00 |
| 61-70 | +0.76 | +0.98 | +0.93 | +0.97 | +0.85 | +0.98 | +0.99 | +0.97 | +0.98 | +1.00 |
| 81-100 | +0.55 | +0.92 | +0.84 | +0.94 | +0.69 | +0.96 | +0.97 | +0.96 | +0.95 | +1.00 |
| 151-200 | -0.10 | +0.66 | +0.46 | +0.82 | +0.11 | +0.83 | +0.84 | +0.83 | +0.83 | +1.00 |
| 301-400 | -0.46 | +0.50 | +0.03 | +0.74 | -0.34 | +0.74 | +0.77 | +0.74 | +0.76 | +1.00 |
| 401-500 | -0.48 | +0.49 | -0.02 | +0.72 | -0.37 | +0.72 | +0.75 | +0.72 | +0.73 | +1.00 |
| 501-600 | -0.45 | +0.53 | +0.01 | +0.70 | -0.34 | +0.68 | +0.73 | +0.70 | +0.71 | +1.00 |
| 701-800 | -0.43 | +0.64 | +0.06 | +0.74 | -0.31 | +0.74 | +0.76 | +0.74 | +0.74 | +1.00 |
| 901-1000 | -0.43 | +0.65 | +0.06 | +0.74 | -0.31 | +0.75 | +0.76 | +0.74 | +0.75 | +1.00 |
| 1201-1300 | -0.42 | +0.67 | +0.07 | +0.74 | -0.30 | +0.76 | +0.77 | +0.75 | +0.75 | +1.00 |
| 1501-1600 | -0.44 | +0.68 | +0.06 | +0.75 | -0.31 | +0.76 | +0.77 | +0.76 | +0.76 | +1.00 |
| 1901-2000 | -0.45 | +0.68 | +0.04 | +0.75 | -0.33 | +0.76 | +0.77 | +0.76 | +0.76 | +1.00 |
| 2301-2400 | -0.47 | +0.68 | +0.01 | +0.75 | -0.36 | +0.74 | +0.76 | +0.75 | +0.76 | +1.00 |

#### A.3 Composition of |N|^2, |x| / |M|, lag cosines and fitted betas per block

| block | steps | mu^4 M^2 | cross | grad (1-mu^2)^2 x^2 | abs x / abs M | cos(x, M) | lag-1 cos | lag-2 cos | mean c | beta is1 | is2 (b1, b2) | fit1 median | fit2 median (b1, b2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| 2-5 | 4-5 | 0.380 | +0.320 | 0.300 | 8.23 | +0.473 | +0.351 | +0.356 | 0.423 | +0.351 | +0.256, +0.264 | +0.673 | +0.378, +0.400 |
| 6-10 | 6-10 | 0.584 | +0.228 | 0.189 | 5.26 | +0.343 | +0.291 | +0.260 | 0.433 | +0.291 | +0.234, +0.190 | +0.661 | +0.389, +0.367 |
| 11-20 | 11-20 | 0.691 | +0.190 | 0.119 | 3.85 | +0.331 | +0.217 | +0.221 | 0.363 | +0.217 | +0.176, +0.180 | +0.559 | +0.292, +0.276 |
| 31-40 | 31-40 | 0.747 | +0.226 | 0.027 | 1.76 | +0.794 | +0.873 | +0.856 | 0.271 | +0.863 | +0.518, +0.397 | +0.974 | +0.595, +0.332 |
| 41-50 | 41-50 | 0.889 | +0.091 | 0.020 | 1.38 | +0.346 | +0.827 | +0.788 | 0.398 | +0.804 | +0.546, +0.295 | +0.864 | +0.651, +0.240 |
| 51-60 | 51-60 | 0.961 | -0.001 | 0.040 | 1.89 | -0.002 | -0.037 | +0.678 | 0.517 | -0.038 | -0.143, +0.743 | +0.444 | +0.142, +0.562 |
| 61-70 | 61-70 | 0.882 | -0.026 | 0.144 | 3.74 | -0.036 | -0.799 | +0.854 | 0.428 | -0.812 | -0.335, +0.606 | -0.796 | -0.268, +0.658 |
| 81-100 | 81-100 | 0.679 | +0.031 | 0.290 | 6.05 | +0.035 | -0.788 | +0.706 | 0.474 | -0.789 | -0.618, +0.215 | -0.861 | -0.942, -0.088 |
| 151-200 | 151-200 | 0.522 | -0.378 | 0.856 | 11.86 | -0.283 | -0.792 | +0.572 | 0.995 | -0.791 | -0.906, -0.146 | -0.766 | -0.907, -0.170 |
| 301-400 | 301-400 | 0.293 | -0.557 | 1.265 | 19.25 | -0.458 | -0.803 | +0.557 | 1.000 | -0.800 | -0.998, -0.245 | -0.729 | -0.774, -0.048 |
| 401-500 | 401-500 | 0.277 | -0.577 | 1.300 | 20.07 | -0.481 | -0.793 | +0.561 | 1.000 | -0.790 | -0.936, -0.184 | -0.727 | -0.701, +0.032 |
| 501-600 | 501-600 | 0.286 | -0.563 | 1.277 | 19.57 | -0.466 | -0.778 | +0.578 | 1.000 | -0.775 | -0.828, -0.069 | -0.705 | -0.611, +0.126 |
| 701-800 | 701-800 | 0.302 | -0.537 | 1.235 | 18.70 | -0.440 | -0.797 | +0.668 | 1.000 | -0.795 | -0.725, +0.087 | -0.673 | -0.521, +0.209 |
| 901-1000 | 901-1000 | 0.301 | -0.535 | 1.233 | 18.72 | -0.438 | -0.796 | +0.680 | 1.000 | -0.796 | -0.695, +0.127 | -0.665 | -0.490, +0.247 |
| 1201-1300 | 1201-1300 | 0.305 | -0.528 | 1.223 | 18.52 | -0.432 | -0.798 | +0.694 | 1.000 | -0.798 | -0.672, +0.157 | -0.652 | -0.474, +0.262 |
| 1501-1600 | 1501-1600 | 0.300 | -0.535 | 1.235 | 18.77 | -0.439 | -0.808 | +0.708 | 1.000 | -0.809 | -0.679, +0.161 | -0.659 | -0.476, +0.266 |
| 1901-2000 | 1901-2000 | 0.294 | -0.544 | 1.250 | 19.08 | -0.449 | -0.811 | +0.714 | 1.000 | -0.810 | -0.675, +0.166 | -0.665 | -0.476, +0.266 |
| 2301-2400 | 2301-2400 | 0.284 | -0.557 | 1.272 | 19.58 | -0.463 | -0.813 | +0.716 | 1.000 | -0.814 | -0.681, +0.163 | -0.672 | -0.484, +0.269 |

#### A.4 Steps 401-500 per kind: relative error (is1/is2 fitted in-sample per kind)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 2.16 | 1.07 | 1.14 | 0.73 | 1.62 | 0.70 | 0.67 | 0.69 | 0.68 | 0.00 |
| attn_qkv | 2.36 | 1.04 | 1.22 | 0.64 | 1.76 | 0.62 | 0.57 | 0.62 | 0.57 | 0.00 |
| attn_proj | 2.21 | 1.04 | 1.15 | 0.68 | 1.65 | 0.65 | 0.59 | 0.65 | 0.62 | 0.00 |
| gdn_in | 2.00 | 1.14 | 1.08 | 0.82 | 1.50 | 0.78 | 0.74 | 0.76 | 0.75 | 0.00 |
| gdn_out | 1.96 | 1.13 | 1.07 | 0.87 | 1.47 | 0.80 | 0.81 | 0.79 | 0.79 | 0.00 |
| fc1 | 2.02 | 1.05 | 1.08 | 0.75 | 1.52 | 0.70 | 0.70 | 0.70 | 0.70 | 0.00 |
| fc2 | 2.22 | 1.07 | 1.16 | 0.70 | 1.66 | 0.67 | 0.63 | 0.66 | 0.64 | 0.00 |
| mtp | 2.25 | 0.98 | 1.17 | 0.67 | 1.68 | 0.64 | 0.63 | 0.64 | 0.63 | 0.00 |

Steps 401-500 per kind: cos(N_hat, N)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.48 | +0.49 | -0.02 | +0.72 | -0.37 | +0.72 | +0.75 | +0.72 | +0.73 | +1.00 |
| attn_qkv | -0.69 | +0.51 | -0.33 | +0.79 | -0.63 | +0.78 | +0.82 | +0.79 | +0.82 | +1.00 |
| attn_proj | -0.53 | +0.51 | -0.06 | +0.76 | -0.43 | +0.76 | +0.81 | +0.76 | +0.79 | +1.00 |
| gdn_in | -0.31 | +0.44 | +0.14 | +0.65 | -0.19 | +0.65 | +0.68 | +0.66 | +0.66 | +1.00 |
| gdn_out | -0.25 | +0.47 | +0.17 | +0.60 | -0.13 | +0.61 | +0.61 | +0.61 | +0.61 | +1.00 |
| fc1 | -0.34 | +0.52 | +0.15 | +0.70 | -0.20 | +0.71 | +0.72 | +0.71 | +0.71 | +1.00 |
| fc2 | -0.54 | +0.49 | -0.09 | +0.75 | -0.44 | +0.75 | +0.78 | +0.75 | +0.77 | +1.00 |
| mtp | -0.57 | +0.57 | -0.12 | +0.77 | -0.48 | +0.77 | +0.77 | +0.77 | +0.77 | +1.00 |

#### A.4 Steps 901-1000 per kind: relative error (is1/is2 fitted in-sample per kind)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 2.11 | 0.89 | 1.11 | 0.71 | 1.58 | 0.66 | 0.65 | 0.67 | 0.67 | 0.00 |
| attn_qkv | 2.40 | 0.81 | 1.23 | 0.56 | 1.79 | 0.54 | 0.54 | 0.54 | 0.54 | 0.00 |
| attn_proj | 2.31 | 0.89 | 1.20 | 0.63 | 1.73 | 0.61 | 0.60 | 0.61 | 0.61 | 0.00 |
| gdn_in | 2.11 | 0.92 | 1.11 | 0.73 | 1.58 | 0.69 | 0.68 | 0.69 | 0.68 | 0.00 |
| gdn_out | 1.94 | 1.07 | 1.07 | 0.93 | 1.46 | 0.81 | 0.83 | 0.83 | 0.82 | 0.00 |
| fc1 | 1.72 | 0.88 | 0.95 | 0.78 | 1.30 | 0.71 | 0.69 | 0.71 | 0.69 | 0.00 |
| fc2 | 1.94 | 0.87 | 1.04 | 0.72 | 1.46 | 0.66 | 0.65 | 0.67 | 0.66 | 0.00 |
| mtp | 2.23 | 0.76 | 1.16 | 0.62 | 1.67 | 0.60 | 0.58 | 0.60 | 0.59 | 0.00 |

Steps 901-1000 per kind: cos(N_hat, N)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.43 | +0.65 | +0.06 | +0.74 | -0.31 | +0.75 | +0.76 | +0.74 | +0.75 | +1.00 |
| attn_qkv | -0.74 | +0.69 | -0.39 | +0.84 | -0.69 | +0.84 | +0.84 | +0.84 | +0.84 | +1.00 |
| attn_proj | -0.65 | +0.64 | -0.24 | +0.79 | -0.57 | +0.79 | +0.80 | +0.79 | +0.79 | +1.00 |
| gdn_in | -0.43 | +0.62 | +0.05 | +0.72 | -0.31 | +0.73 | +0.74 | +0.73 | +0.73 | +1.00 |
| gdn_out | -0.23 | +0.53 | +0.16 | +0.55 | -0.12 | +0.59 | +0.59 | +0.56 | +0.58 | +1.00 |
| fc1 | -0.05 | +0.67 | +0.41 | +0.67 | +0.12 | +0.71 | +0.73 | +0.70 | +0.73 | +1.00 |
| fc2 | -0.27 | +0.66 | +0.24 | +0.73 | -0.12 | +0.75 | +0.76 | +0.74 | +0.75 | +1.00 |
| mtp | -0.57 | +0.74 | -0.09 | +0.80 | -0.47 | +0.80 | +0.81 | +0.80 | +0.81 | +1.00 |

#### A.4 Steps 1901-2000 per kind: relative error (is1/is2 fitted in-sample per kind)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 2.13 | 0.85 | 1.12 | 0.69 | 1.59 | 0.65 | 0.64 | 0.65 | 0.65 | 0.00 |
| attn_qkv | 2.38 | 0.83 | 1.23 | 0.60 | 1.78 | 0.58 | 0.58 | 0.58 | 0.58 | 0.00 |
| attn_proj | 2.33 | 0.89 | 1.21 | 0.65 | 1.74 | 0.63 | 0.63 | 0.63 | 0.63 | 0.00 |
| gdn_in | 2.18 | 0.84 | 1.14 | 0.69 | 1.63 | 0.68 | 0.66 | 0.66 | 0.65 | 0.00 |
| gdn_out | 2.07 | 0.87 | 1.09 | 0.70 | 1.55 | 0.67 | 0.66 | 0.66 | 0.65 | 0.00 |
| fc1 | 1.79 | 0.86 | 0.97 | 0.78 | 1.34 | 0.71 | 0.68 | 0.71 | 0.69 | 0.00 |
| fc2 | 1.97 | 0.82 | 1.05 | 0.70 | 1.48 | 0.64 | 0.63 | 0.66 | 0.65 | 0.00 |
| mtp | 2.25 | 0.70 | 1.17 | 0.61 | 1.68 | 0.59 | 0.56 | 0.59 | 0.56 | 0.00 |

Steps 1901-2000 per kind: cos(N_hat, N)

| kind | cur | t2 | zero | neg | prevN | fit1 | fit2 | is1 | is2 | oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | -0.45 | +0.68 | +0.04 | +0.75 | -0.33 | +0.76 | +0.77 | +0.76 | +0.76 | +1.00 |
| attn_qkv | -0.72 | +0.68 | -0.37 | +0.82 | -0.66 | +0.82 | +0.82 | +0.82 | +0.82 | +1.00 |
| attn_proj | -0.66 | +0.64 | -0.28 | +0.78 | -0.59 | +0.78 | +0.78 | +0.78 | +0.78 | +1.00 |
| gdn_in | -0.50 | +0.68 | -0.03 | +0.75 | -0.39 | +0.74 | +0.76 | +0.75 | +0.76 | +1.00 |
| gdn_out | -0.39 | +0.67 | +0.11 | +0.74 | -0.26 | +0.74 | +0.75 | +0.75 | +0.76 | +1.00 |
| fc1 | -0.11 | +0.68 | +0.36 | +0.67 | +0.05 | +0.71 | +0.73 | +0.70 | +0.73 | +1.00 |
| fc2 | -0.30 | +0.70 | +0.22 | +0.74 | -0.14 | +0.76 | +0.78 | +0.75 | +0.76 | +1.00 |
| mtp | -0.59 | +0.77 | -0.11 | +0.81 | -0.48 | +0.81 | +0.83 | +0.81 | +0.83 | +1.00 |

## Part B: what the estimate does to the basis and to the codec (GPU bench on the traces)

### Design

`scripts/basis_bench.py`, a sibling of the 2026-12-09 bench: it imports `xdc_codec_bench.py` unchanged (Newton-Schulz,
thin SVD, completed basis, quantizer, entropy, bins, trace reader) and copies scheme B's code path line for line.
Data: the traces of 5553596 (both datacenters' own gradients, bf16, all 101 Muon matrices = 122 parts, QKV split as Muon
splits them, every part oriented wide), with clip factors from its gradstat.

| window | eval steps | warm-up (gains) | loaded | momentum |
|---|---|---|---|---|
| 104 | 104-107 | 103 | 100-107 | saved at 108, replayed backwards |
| 494 | 494-497 | 493 | 490-497 | saved at 498, backwards |
| 1004 | 1004-1007 | 1003 | 1000-1007 | saved at 1000, forwards |
| 1904 | 1904-1907 | 1903 | 1900-1907 | saved at 1900, forwards (the fourth window) |

The bench's third window was 1002-1005. Its warm-up step 1001 would need G_998 for `fit2`, and the trace starts at
1,000, so the window moved by two steps. Its dither is keyed with eval0 = 1002, so its steps 1004 and 1005 are the
bench's own steps, bit for bit.

**Everything except the basis source is identical across candidates.** For candidate X and eval step t:

- basis: thin SVD of N_hat_t(X), V completed to n x n (as the bench);
- gains g_b: measured at step t-1 **around the exact N_{t-1}**, with a white perturbation at the noise level restricted
  to bin b of **X's basis of step t-1**, through Newton-Schulz (the bench's rule and random stream);
- caps: sqrt(12) x the rms of the previous step's noise (G_A - G_B)_{t-1} / 2 in bin b of **X's basis of step t**;
- step per bin alpha rms(G_X) gbar / g_b, capped; dither keyed by (scheme "B", alpha, eval0, t, part, datacenter), so
  every candidate gets the same random numbers;
- rate: per-bin empirical entropy + 16 bits per used symbol + 8 x 16 side bits. `fit1` / `fit2` need no side
  information: their betas come from shared history.

Under this rule `prevN` and `oracle` need no special choice. The oracle's basis at t is N_t's own, and its gains are
measured in N_{t-1}'s own basis around N_{t-1}. prevN's basis at t is N_{t-1}'s, and its gains are measured in N_{t-2}'s
basis around N_{t-1}. `bench` (c_t G_{t-1}, the 2026-12-09 expression) runs only where c varies inside the window,
i.e. at 104; elsewhere c = 1 exactly and `bench` = `cur`.

Measured per eval step, part and candidate:
(a) |N_hat - N|, <N_hat, N>, |N_hat|;
(b) subspace overlaps |U_r(N_hat)^T U_r(N)|_F^2 / r and the same for V at r = 1, 1, 2, 5, 10, 25, 50, 100% of m; the
diagonal energy sum_{i<r} (u_i^T N v_i)^2 / |N|^2 in N_hat's directions; rank 1 |u1.u1_hat| |v1.v1_hat| and
sigma1(N_hat) / sigma1(N); 8 x 8 bin-to-bin energy matrices E[b, b_hat] = <P_b X, P_hat_b_hat X> / |X|^2 (L-shape
projectors of N's and N_hat's bins) for X = N and X = the noise d = (G_A - G_B) / 2;
(c) |NS(N_hat) - O|;
(d) scheme B at alpha = 0.354, 0.5, 0.707, 1.0, 1.414, 2.0 (the bench's grid values).

Pooling is the bench's: e_O and (c) with s^2 = max(m, n), bits per value = sum of bits / sum of values. (a) and (b) use
unweighted ratios of sums (as Part A), the energy matrices the mean of per-part shares, rank 1 the median over parts and
steps.

**Self-tests** (both run first in every process and exit 1 on failure; all passed in all 4 processes of both jobs): the
bench's own self-test, plus 15 new checks:
- the `bench` candidate reproduces the bench's `run_part` scheme B bit for bit (0.0 difference) on a synthetic window
  with a varying clip factor;
- the Frobenius quantities equal Part A's closed forms (8e-8 of |N|^2);
- mu N_{t-1} = N_hat(mu/(1+mu) x_{t-1}) (6e-8);
- fit1 / fit2 recover AR(1) / AR(2) coefficients;
- oracle: overlaps 1, diagonal = sigma^2, exact rank 1, energy matrix diagonal (1e-16);
- energy matrices: they sum to |X|^2, their rows and columns equal the bench's L-shape projections (2e-9), and they do
  not depend on singular-vector signs;
- every candidate is exact at alpha = 1e-4 (3e-5 x d_noise);
- a coarser alpha gives fewer bits and a larger error.

### Jobs (account d135, snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2`, the bench's)

    export SNAP=$MBCSCS_IOPS/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2 \
      TRACE_DIR=$MBCSCS_CAP/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000 \
      STATS_DIR=$MBCSCS_CAP/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
      TEST=analysis/2026-12-15-codec-basis-predictor/scripts/basis_bench.py NPROC=4
    OUT=analysis/2026-12-15-codec-basis-predictor/data/smoke EVALS=494 MAX_MATRICES=2 \
      sbatch --job-name=mbcscs-basisbench-smoke --partition=debug --time=00:20:00 --no-requeue tests/run_dion_tests.sbatch
    OUT=analysis/2026-12-15-codec-basis-predictor/data/raw EVALS=494,1004,1904,104 MAX_MATRICES=0 \
      sbatch --job-name=mbcscs-basisbench --partition=normal --time=01:30:00 --no-requeue --dependency=afterok:<smoke> \
      tests/run_dion_tests.sbatch

| job | what | nodes x limit | result | node-h worst / actual |
|---|---|---|---|---:|
| 5640752 | smoke: self-tests + first 2 matrices per rank, window 494 (debug) | 1 x 0:20 | COMPLETED 1:18 | 0.33 / 0.02 |
| 5640755 | full: 4 windows x 122 parts x 4 steps, afterok smoke | 1 x 1:30 | COMPLETED 15:13 (20:55-21:11, nid005826); 4 processes DONE in 765-863 s; no warnings, no missing clip factors; 122 parts x 4 steps in every window | 1.50 / 0.25 |

Total 0.27 node-h actual (1.83 worst case). Logs: `logs/mbcscs-basisbench-smoke-5640752.log`, `logs/mbcscs-basisbench-5640755.log`.

Summarize (login node):

    cd analysis/2026-12-15-codec-basis-predictor
    python3 scripts/summarize_basis.py data/raw data/summary --bench ../2026-12-09-xdc-gradient-codec/data/raw \
        --partA data/partA_windows.csv      # data/summary/tables.md, energy.md, codec.csv, basis.csv
    python3 scripts/readme_tables.py data/raw > data/summary/condensed.md
    python3 scripts/test_summarize.py         # fabricated-CSV test of the summarizer

### Verification

1. **`cur` reproduces the 2026-12-09 bench bit for bit.** Matched (step, kind, alpha) rows of scheme B: 408 at 494 (all
   4 steps), 204 at 1004 (steps 1004-1005 = the bench's window 1002), 408 at 104 (`bench` candidate). The maximum
   relative difference in bits, e_O^2 and d_noise^2 is **0.0** everywhere. Pooled over the matched steps, alpha 0.354:
   494 2.05 bits at e_O = 0.56 x d_noise, 1004-1005 2.25 bits at 0.49 x (the README's 2.05-2.21 / 0.50-0.56 is over
   all of 494 and 1002-1005); alpha 1.414 / 2.0: 494 1.35 / 1.35 bits, 1004-1005 1.30 / 1.28 (README 1.29-1.35). The
   smoke equals the bench's smoke 5578135 the same way (96 rows, 0.0 difference).
2. **The bench's Frobenius errors equal Part A's** on the same steps (`data/partA_windows.csv`): for `cur`, `t2`,
   `zero`, `neg` and `prevN` in all four windows, |N|^2 agrees to 1.3e-5, the relative error to 6e-6 (relative) and
   the cosine to 9e-6. This also confirms the momentum replay and the bf16 traces. `fit1` / `fit2` differ by up to
   4e-3, as expected: they are fitted per QKV part here and per matrix in Part A.
3. `zero`'s update error is the bench's zero-rate reference Z0 (G_hat = 0): 1.45 x d_noise at 494 (bench 1.45),
   1.28 at 1004 (bench 1.29 at 1002).

### Results

**The basis source does not matter for the codec (except the oracle).** At the late windows all seven realisable
candidates give the same rate within 0.01-0.02 bits at equal error. The paired difference to `cur` over the 12 eval
steps is -0.004 to +0.011 bits at e_O = 0.75 x d_noise, below `cur`'s own step-to-step scatter (sd 0.045 bits; 0.11
at alpha 0.354). Only `zero` is consistently worse (+0.016 to +0.022 bits at fixed alpha, worse on 12 of 12 steps).
The user's G_{t-2} gains nothing: +0.002 +- 0.008 bits at 0.75 x. The oracle basis would save 0.24 +- 0.03 bits at
0.75 x (12 of 12 steps), about 0.32 at 0.5 x (extrapolated), and 0.10 at the cap floor, whose error it lowers from
0.86-0.88 to 0.81 x d_noise. That is about 15% of the rate, and no realisable predictor recovers any of it. At 104 (before
the flip has spread; c = 0.50-0.70), `neg`, `fit1` and `t2` save 0.02-0.03 bits (4 of 4 steps) and lower e_O by
0.012-0.019 x d_noise; `zero` costs 0.06.

#### (d) Bits at equal error, each candidate against `cur` and `oracle`

Bits per value at e_O = 0.5 x and 0.75 x d_noise and at the cap floor (alpha 2.0). e_O never reaches 1.0 x d_noise
within alpha <= 2: the noise cap floors it at 0.81-0.95 x, so the bench's "bits at 1.0 x" is this floor. 0.5 x is
reached at alpha 0.354 only at 1004 and is extrapolated ('~') elsewhere, so 0.75 x is the cleanest equal-error number.
In brackets: difference to `cur` / to `oracle`.

**Window late**

| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |
|---|---|---|---|
| cur | ~2.24 (+0.00 / +0.32) | 1.52 (+0.00 / +0.24) | 1.30 / 0.87 (+0.00 / +0.10) |
| t2 | ~2.25 (+0.00 / +0.33) | 1.52 (+0.00 / +0.24) | 1.31 / 0.87 (+0.00 / +0.11) |
| zero | ~2.26 (+0.01 / +0.34) | 1.53 (+0.01 / +0.25) | 1.32 / 0.86 (+0.02 / +0.12) |
| neg | ~2.25 (+0.01 / +0.33) | 1.53 (+0.01 / +0.24) | 1.30 / 0.87 (+0.00 / +0.10) |
| fit1 | ~2.25 (+0.01 / +0.33) | 1.53 (+0.01 / +0.24) | 1.31 / 0.87 (+0.01 / +0.11) |
| fit2 | ~2.25 (+0.00 / +0.33) | 1.52 (+0.00 / +0.24) | 1.31 / 0.86 (+0.00 / +0.11) |
| prevN | ~2.24 (-0.00 / +0.32) | 1.52 (-0.00 / +0.23) | 1.31 / 0.86 (+0.00 / +0.11) |
| oracle | ~1.92 (-0.32 / +0.00) | 1.28 (-0.24 / +0.00) | 1.20 / 0.81 (-0.10 / +0.00) |

**Window 494**

| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |
|---|---|---|---|
| cur | ~2.23 (+0.00 / +0.37) | 1.58 (+0.00 / +0.28) | 1.35 / 0.88 (+0.00 / +0.12) |
| t2 | ~2.25 (+0.02 / +0.38) | 1.59 (+0.01 / +0.29) | 1.37 / 0.88 (+0.01 / +0.14) |
| zero | ~2.27 (+0.04 / +0.41) | 1.61 (+0.03 / +0.31) | 1.38 / 0.88 (+0.03 / +0.16) |
| neg | ~2.23 (+0.00 / +0.37) | 1.58 (-0.00 / +0.27) | 1.36 / 0.88 (+0.00 / +0.13) |
| fit1 | ~2.24 (+0.01 / +0.38) | 1.59 (+0.01 / +0.28) | 1.37 / 0.87 (+0.01 / +0.14) |
| fit2 | ~2.24 (+0.01 / +0.38) | 1.59 (+0.01 / +0.28) | 1.37 / 0.87 (+0.01 / +0.14) |
| prevN | ~2.24 (+0.00 / +0.37) | 1.58 (+0.00 / +0.28) | 1.36 / 0.88 (+0.01 / +0.13) |
| oracle | ~1.87 (-0.37 / +0.00) | 1.30 (-0.28 / +0.00) | 1.23 / 0.81 (-0.12 / +0.00) |

**Window 1004**

| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |
|---|---|---|---|
| cur | 2.21 (+0.00 / +0.31) | 1.49 (+0.00 / +0.22) | 1.28 / 0.86 (+0.00 / +0.09) |
| t2 | 2.21 (-0.00 / +0.30) | 1.48 (-0.00 / +0.22) | 1.28 / 0.86 (-0.00 / +0.09) |
| zero | 2.21 (+0.00 / +0.31) | 1.49 (+0.00 / +0.22) | 1.29 / 0.86 (+0.01 / +0.10) |
| neg | 2.22 (+0.01 / +0.32) | 1.50 (+0.01 / +0.23) | 1.28 / 0.87 (-0.00 / +0.09) |
| fit1 | 2.22 (+0.01 / +0.31) | 1.49 (+0.00 / +0.23) | 1.28 / 0.86 (+0.00 / +0.10) |
| fit2 | 2.21 (-0.00 / +0.30) | 1.48 (-0.00 / +0.22) | 1.28 / 0.86 (-0.00 / +0.09) |
| prevN | 2.20 (-0.01 / +0.30) | 1.48 (-0.01 / +0.21) | 1.28 / 0.86 (+0.00 / +0.10) |
| oracle | 1.91 (-0.31 / +0.00) | 1.27 (-0.22 / +0.00) | 1.19 / 0.81 (-0.09 / +0.00) |

**Window 1904**

| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |
|---|---|---|---|
| cur | ~2.27 (+0.00 / +0.30) | 1.49 (+0.00 / +0.22) | 1.27 / 0.86 (+0.00 / +0.09) |
| t2 | ~2.27 (-0.00 / +0.30) | 1.49 (-0.00 / +0.22) | 1.27 / 0.86 (-0.00 / +0.09) |
| zero | ~2.27 (-0.00 / +0.30) | 1.49 (-0.00 / +0.22) | 1.28 / 0.86 (+0.01 / +0.10) |
| neg | ~2.28 (+0.01 / +0.32) | 1.50 (+0.01 / +0.23) | 1.27 / 0.87 (-0.00 / +0.09) |
| fit1 | ~2.28 (+0.01 / +0.31) | 1.50 (+0.01 / +0.23) | 1.28 / 0.86 (+0.00 / +0.09) |
| fit2 | ~2.27 (+0.00 / +0.30) | 1.49 (-0.00 / +0.22) | 1.27 / 0.86 (-0.00 / +0.09) |
| prevN | ~2.26 (-0.01 / +0.29) | 1.48 (-0.01 / +0.21) | 1.28 / 0.86 (+0.00 / +0.09) |
| oracle | ~1.97 (-0.30 / +0.00) | 1.27 (-0.22 / +0.00) | 1.18 / 0.81 (-0.09 / +0.00) |

**Window 104**

| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |
|---|---|---|---|
| cur | n.r. | n.r. | 1.54 / 0.94 (+0.00 / +0.21) |
| bench | n.r. | n.r. | 1.54 / 0.94 (+0.00 / +0.21) |
| t2 | n.r. | n.r. | 1.52 / 0.92 (-0.02 / +0.19) |
| zero | n.r. | n.r. | 1.60 / 0.95 (+0.06 / +0.27) |
| neg | n.r. | n.r. | 1.51 / 0.92 (-0.03 / +0.18) |
| fit1 | n.r. | n.r. | 1.52 / 0.92 (-0.02 / +0.19) |
| fit2 | n.r. | n.r. | 1.53 / 0.93 (-0.01 / +0.20) |
| prevN | n.r. | n.r. | 1.56 / 0.94 (+0.02 / +0.22) |
| oracle | n.r. | 1.40 (- / +0.00) | 1.33 / 0.81 (-0.21 / +0.00) |

#### (d) Bits / (e_O / d_noise) per alpha (the B.4 table of `data/summary/tables.md`)

**Window 104** (d_noise = 0.313 of |O|)

| cand | bits at 0.5 x | bits at 0.75 x | bits at 1.0 x | a=0.354 | a=0.5 | a=0.707 | a=1 | a=1.41 | a=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cur | n.r. | n.r. | <=1.54 | 1.66 / 0.85 | 1.61 / 0.88 | 1.58 / 0.90 | 1.55 / 0.92 | 1.54 / 0.94 | 1.54 / 0.94 |
| bench | n.r. | n.r. | <=1.54 | 1.66 / 0.85 | 1.62 / 0.88 | 1.58 / 0.90 | 1.55 / 0.92 | 1.54 / 0.94 | 1.54 / 0.94 |
| t2 | n.r. | n.r. | <=1.52 | 1.64 / 0.84 | 1.59 / 0.86 | 1.56 / 0.88 | 1.53 / 0.91 | 1.52 / 0.92 | 1.52 / 0.92 |
| zero | n.r. | n.r. | <=1.60 | 1.72 / 0.87 | 1.68 / 0.89 | 1.64 / 0.91 | 1.61 / 0.93 | 1.60 / 0.95 | 1.60 / 0.95 |
| neg | n.r. | n.r. | <=1.51 | 1.63 / 0.84 | 1.59 / 0.86 | 1.55 / 0.88 | 1.52 / 0.90 | 1.51 / 0.92 | 1.51 / 0.92 |
| fit1 | n.r. | n.r. | <=1.52 | 1.64 / 0.84 | 1.59 / 0.86 | 1.56 / 0.88 | 1.53 / 0.90 | 1.52 / 0.92 | 1.52 / 0.92 |
| fit2 | n.r. | n.r. | <=1.53 | 1.65 / 0.85 | 1.60 / 0.87 | 1.57 / 0.89 | 1.54 / 0.91 | 1.53 / 0.93 | 1.53 / 0.93 |
| prevN | n.r. | n.r. | <=1.56 | 1.68 / 0.85 | 1.63 / 0.88 | 1.59 / 0.90 | 1.57 / 0.92 | 1.56 / 0.93 | 1.56 / 0.94 |
| oracle | n.r. | 1.40 | <=1.33 | 1.44 / 0.73 | 1.40 / 0.75 | 1.36 / 0.77 | 1.34 / 0.79 | 1.33 / 0.81 | 1.33 / 0.81 |

**Window 494** (d_noise = 0.516 of |O|)

| cand | bits at 0.5 x | bits at 0.75 x | bits at 1.0 x | a=0.354 | a=0.5 | a=0.707 | a=1 | a=1.41 | a=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cur | ~2.23 | 1.58 | <=1.35 | 2.05 / 0.56 | 1.71 / 0.69 | 1.48 / 0.80 | 1.37 / 0.87 | 1.35 / 0.88 | 1.35 / 0.88 |
| t2 | ~2.25 | 1.59 | <=1.37 | 2.07 / 0.56 | 1.73 / 0.69 | 1.49 / 0.80 | 1.38 / 0.87 | 1.37 / 0.88 | 1.37 / 0.88 |
| zero | ~2.27 | 1.61 | <=1.38 | 2.09 / 0.56 | 1.75 / 0.69 | 1.51 / 0.80 | 1.40 / 0.87 | 1.39 / 0.88 | 1.38 / 0.88 |
| neg | ~2.23 | 1.58 | <=1.36 | 2.05 / 0.56 | 1.72 / 0.69 | 1.48 / 0.80 | 1.37 / 0.87 | 1.36 / 0.88 | 1.36 / 0.88 |
| fit1 | ~2.24 | 1.59 | <=1.37 | 2.07 / 0.56 | 1.73 / 0.69 | 1.49 / 0.80 | 1.38 / 0.87 | 1.37 / 0.87 | 1.37 / 0.87 |
| fit2 | ~2.24 | 1.59 | <=1.37 | 2.07 / 0.56 | 1.73 / 0.69 | 1.49 / 0.80 | 1.38 / 0.87 | 1.37 / 0.87 | 1.37 / 0.87 |
| prevN | ~2.24 | 1.58 | <=1.36 | 2.06 / 0.56 | 1.72 / 0.69 | 1.48 / 0.80 | 1.37 / 0.87 | 1.36 / 0.88 | 1.36 / 0.88 |
| oracle | ~1.87 | 1.30 | <=1.23 | 1.80 / 0.52 | 1.50 / 0.64 | 1.31 / 0.74 | 1.24 / 0.80 | 1.23 / 0.81 | 1.23 / 0.81 |

**Window 1004** (d_noise = 0.548 of |O|)

| cand | bits at 0.5 x | bits at 0.75 x | bits at 1.0 x | a=0.354 | a=0.5 | a=0.707 | a=1 | a=1.41 | a=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cur | 2.21 | 1.49 | <=1.28 | 2.26 / 0.49 | 1.90 / 0.60 | 1.61 / 0.70 | 1.40 / 0.79 | 1.30 / 0.85 | 1.28 / 0.86 |
| t2 | 2.21 | 1.48 | <=1.28 | 2.26 / 0.48 | 1.90 / 0.60 | 1.61 / 0.70 | 1.40 / 0.79 | 1.30 / 0.85 | 1.28 / 0.86 |
| zero | 2.21 | 1.49 | <=1.29 | 2.27 / 0.48 | 1.91 / 0.59 | 1.62 / 0.70 | 1.41 / 0.79 | 1.31 / 0.85 | 1.29 / 0.86 |
| neg | 2.22 | 1.50 | <=1.28 | 2.27 / 0.49 | 1.90 / 0.60 | 1.61 / 0.70 | 1.41 / 0.79 | 1.30 / 0.85 | 1.28 / 0.87 |
| fit1 | 2.22 | 1.49 | <=1.28 | 2.27 / 0.48 | 1.91 / 0.60 | 1.61 / 0.70 | 1.41 / 0.79 | 1.30 / 0.85 | 1.28 / 0.86 |
| fit2 | 2.21 | 1.48 | <=1.28 | 2.27 / 0.48 | 1.90 / 0.60 | 1.61 / 0.70 | 1.40 / 0.79 | 1.30 / 0.85 | 1.28 / 0.86 |
| prevN | 2.20 | 1.48 | <=1.28 | 2.26 / 0.48 | 1.90 / 0.59 | 1.61 / 0.70 | 1.40 / 0.79 | 1.30 / 0.85 | 1.28 / 0.86 |
| oracle | 1.91 | 1.27 | <=1.19 | 2.05 / 0.46 | 1.71 / 0.56 | 1.45 / 0.66 | 1.28 / 0.74 | 1.20 / 0.80 | 1.19 / 0.81 |

**Window 1904** (d_noise = 0.549 of |O|)

| cand | bits at 0.5 x | bits at 0.75 x | bits at 1.0 x | a=0.354 | a=0.5 | a=0.707 | a=1 | a=1.41 | a=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cur | ~2.27 | 1.49 | <=1.27 | 2.03 / 0.57 | 1.72 / 0.67 | 1.50 / 0.75 | 1.35 / 0.81 | 1.29 / 0.85 | 1.27 / 0.86 |
| t2 | ~2.27 | 1.49 | <=1.27 | 2.03 / 0.57 | 1.72 / 0.67 | 1.50 / 0.75 | 1.35 / 0.81 | 1.29 / 0.85 | 1.27 / 0.86 |
| zero | ~2.27 | 1.49 | <=1.28 | 2.04 / 0.56 | 1.73 / 0.66 | 1.51 / 0.74 | 1.36 / 0.81 | 1.29 / 0.85 | 1.28 / 0.86 |
| neg | ~2.28 | 1.50 | <=1.27 | 2.04 / 0.57 | 1.73 / 0.67 | 1.50 / 0.75 | 1.36 / 0.82 | 1.29 / 0.85 | 1.27 / 0.87 |
| fit1 | ~2.28 | 1.50 | <=1.28 | 2.04 / 0.57 | 1.73 / 0.67 | 1.50 / 0.75 | 1.36 / 0.81 | 1.29 / 0.85 | 1.28 / 0.86 |
| fit2 | ~2.27 | 1.49 | <=1.27 | 2.03 / 0.57 | 1.72 / 0.67 | 1.50 / 0.75 | 1.35 / 0.81 | 1.29 / 0.85 | 1.27 / 0.86 |
| prevN | ~2.26 | 1.48 | <=1.28 | 2.03 / 0.56 | 1.72 / 0.66 | 1.50 / 0.74 | 1.35 / 0.81 | 1.29 / 0.85 | 1.28 / 0.86 |
| oracle | ~1.97 | 1.27 | <=1.18 | 1.85 / 0.54 | 1.57 / 0.63 | 1.37 / 0.70 | 1.24 / 0.76 | 1.19 / 0.80 | 1.18 / 0.81 |

**Window late** (d_noise = 0.538 of |O|)

| cand | bits at 0.5 x | bits at 0.75 x | bits at 1.0 x | a=0.354 | a=0.5 | a=0.707 | a=1 | a=1.41 | a=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cur | ~2.24 | 1.52 | <=1.30 | 2.11 / 0.54 | 1.78 / 0.65 | 1.53 / 0.75 | 1.37 / 0.82 | 1.31 / 0.86 | 1.30 / 0.87 |
| t2 | ~2.25 | 1.52 | <=1.31 | 2.12 / 0.54 | 1.78 / 0.65 | 1.53 / 0.75 | 1.38 / 0.82 | 1.32 / 0.86 | 1.31 / 0.87 |
| zero | ~2.26 | 1.53 | <=1.32 | 2.14 / 0.54 | 1.80 / 0.65 | 1.54 / 0.74 | 1.39 / 0.82 | 1.33 / 0.86 | 1.32 / 0.86 |
| neg | ~2.25 | 1.53 | <=1.30 | 2.12 / 0.54 | 1.78 / 0.65 | 1.53 / 0.75 | 1.38 / 0.82 | 1.31 / 0.86 | 1.30 / 0.87 |
| fit1 | ~2.25 | 1.53 | <=1.31 | 2.13 / 0.54 | 1.79 / 0.65 | 1.54 / 0.75 | 1.38 / 0.82 | 1.32 / 0.86 | 1.31 / 0.87 |
| fit2 | ~2.25 | 1.52 | <=1.31 | 2.12 / 0.54 | 1.78 / 0.65 | 1.53 / 0.75 | 1.38 / 0.82 | 1.32 / 0.86 | 1.31 / 0.86 |
| prevN | ~2.24 | 1.52 | <=1.31 | 2.12 / 0.54 | 1.78 / 0.65 | 1.53 / 0.74 | 1.38 / 0.82 | 1.32 / 0.86 | 1.31 / 0.86 |
| oracle | ~1.92 | 1.28 | <=1.20 | 1.90 / 0.51 | 1.60 / 0.61 | 1.38 / 0.70 | 1.25 / 0.77 | 1.21 / 0.80 | 1.20 / 0.81 |

#### Scatter between eval steps (paired against `cur`)

Per eval step (pooled over its parts): bits at alpha 0.354 and 1.414, e_O / d_noise at those alphas, and bits at e_O = 0.75 x d_noise (interpolated per step). Rows: mean over the steps of the group of (candidate - cur), +- the standard deviation of that paired difference over steps, and in brackets how many steps the candidate is better (fewer bits / smaller error). Last line: the scatter (sd over steps) of `cur`'s own values.


**late (494, 1004, 1904: 12 steps)**

| cand | bits a=0.354 | e_O/d_n a=0.354 | bits a=1.414 | e_O/d_n a=1.414 | bits at 0.75 x |
|---|---|---|---|---|---|
| t2 | +0.008 +- 0.009 (0/12) | -0.002 +- 0.001 (12/12) | +0.004 +- 0.008 (7/12) | -0.002 +- 0.001 (11/12) | +0.002 +- 0.008 (8/12) |
| zero | +0.022 +- 0.017 (0/12) | -0.003 +- 0.001 (12/12) | +0.016 +- 0.012 (0/12) | -0.003 +- 0.001 (12/12) | +0.011 +- 0.017 (4/12) |
| neg | +0.007 +- 0.001 (0/12) | +0.000 +- 0.002 (4/12) | +0.000 +- 0.002 (8/12) | +0.001 +- 0.004 (4/12) | +0.006 +- 0.005 (3/12) |
| fit1 | +0.013 +- 0.006 (0/12) | -0.001 +- 0.001 (9/12) | +0.005 +- 0.006 (1/12) | -0.001 +- 0.003 (5/12) | +0.006 +- 0.003 (0/12) |
| fit2 | +0.008 +- 0.007 (0/12) | -0.001 +- 0.001 (10/12) | +0.004 +- 0.007 (7/12) | -0.003 +- 0.002 (10/12) | +0.001 +- 0.006 (7/12) |
| prevN | +0.002 +- 0.005 (7/12) | -0.002 +- 0.000 (12/12) | +0.003 +- 0.004 (0/12) | -0.004 +- 0.000 (12/12) | -0.004 +- 0.006 (8/12) |
| oracle | -0.213 +- 0.029 (12/12) | -0.032 +- 0.003 (12/12) | -0.105 +- 0.015 (12/12) | -0.060 +- 0.009 (12/12) | -0.239 +- 0.027 (12/12) |
| `cur` itself: mean, sd | 2.114, sd 0.114 | 0.538, sd 0.040 | 1.313, sd 0.034 | 0.860, sd 0.020 | 1.520, sd 0.045 |

Per step, `cur`: 494/494: 2.06 b, 0.55; 494/495: 2.10 b, 0.53; 494/496: 2.01 b, 0.58; 494/497: 2.02 b, 0.57; 1004/1004: 2.23 b, 0.50; 1004/1005: 2.28 b, 0.48; 1004/1006: 2.25 b, 0.49; 1004/1007: 2.29 b, 0.48; 1904/1904: 2.06 b, 0.56; 1904/1905: 2.04 b, 0.57; 1904/1906: 2.02 b, 0.57; 1904/1907: 2.00 b, 0.58 (alpha 0.354)


**104 (4 steps)**

| cand | bits a=0.354 | e_O/d_n a=0.354 | bits a=1.414 | e_O/d_n a=1.414 | bits at 0.75 x |
|---|---|---|---|---|---|
| bench | +0.002 +- 0.002 (1/4) | -0.001 +- 0.001 (3/4) | +0.002 +- 0.002 (1/4) | -0.001 +- 0.001 (3/4) |  |
| t2 | -0.020 +- 0.024 (4/4) | -0.012 +- 0.012 (3/4) | -0.020 +- 0.023 (4/4) | -0.015 +- 0.009 (4/4) |  |
| zero | +0.063 +- 0.024 (0/4) | +0.013 +- 0.011 (0/4) | +0.060 +- 0.024 (0/4) | +0.011 +- 0.009 (0/4) |  |
| neg | -0.029 +- 0.015 (4/4) | -0.014 +- 0.011 (3/4) | -0.028 +- 0.014 (4/4) | -0.019 +- 0.006 (4/4) |  |
| fit1 | -0.020 +- 0.018 (4/4) | -0.012 +- 0.012 (3/4) | -0.021 +- 0.017 (4/4) | -0.016 +- 0.009 (4/4) |  |
| fit2 | -0.010 +- 0.021 (2/4) | -0.007 +- 0.011 (3/4) | -0.010 +- 0.019 (3/4) | -0.011 +- 0.010 (4/4) |  |
| prevN | +0.017 +- 0.008 (0/4) | -0.001 +- 0.004 (3/4) | +0.017 +- 0.008 (0/4) | -0.002 +- 0.003 (3/4) |  |
| oracle | -0.222 +- 0.037 (4/4) | -0.123 +- 0.008 (4/4) | -0.207 +- 0.034 (4/4) | -0.127 +- 0.005 (4/4) |  |
| `cur` itself: mean, sd | 1.662, sd 0.038 | 0.852, sd 0.055 | 1.541, sd 0.055 | 0.932, sd 0.069 |  |

Per step, `cur`: 104/104: 1.71 b, 0.78; 104/105: 1.64 b, 0.90; 104/106: 1.68 b, 0.84; 104/107: 1.62 b, 0.89 (alpha 0.354)

#### Per matrix kind at alpha = 1.414 (cap regime): bits / (e_O / d_noise of the kind), late windows pooled (window 104 in `data/summary/tables.md` B.6)

| kind | cur | bench | t2 | zero | neg | fit1 | fit2 | prevN | oracle |
|---|---|---|---|---|---|---|---|---|---|
| eh_proj | 1.38 / 0.92 |  | 1.39 / 0.92 | 1.42 / 0.92 | 1.38 / 0.93 | 1.38 / 0.92 | 1.38 / 0.92 | 1.38 / 0.92 | 1.24 / 0.83 |
| mlp.linear_fc1 | 1.33 / 0.83 |  | 1.33 / 0.83 | 1.34 / 0.83 | 1.33 / 0.83 | 1.33 / 0.83 | 1.33 / 0.82 | 1.33 / 0.83 | 1.22 / 0.79 |
| mlp.linear_fc2 | 1.37 / 0.79 |  | 1.38 / 0.79 | 1.40 / 0.78 | 1.37 / 0.79 | 1.38 / 0.78 | 1.38 / 0.78 | 1.37 / 0.78 | 1.26 / 0.75 |
| mtp_model_layer.mlp.linear_fc1 | 1.37 / 0.86 |  | 1.38 / 0.86 | 1.40 / 0.87 | 1.37 / 0.86 | 1.38 / 0.86 | 1.38 / 0.86 | 1.38 / 0.86 | 1.24 / 0.80 |
| mtp_model_layer.mlp.linear_fc2 | 1.35 / 0.89 |  | 1.36 / 0.90 | 1.38 / 0.91 | 1.35 / 0.90 | 1.35 / 0.90 | 1.35 / 0.90 | 1.35 / 0.89 | 1.22 / 0.82 |
| mtp_model_layer.self_attention.linear_proj | 1.39 / 0.94 |  | 1.40 / 0.94 | 1.43 / 0.95 | 1.39 / 0.94 | 1.40 / 0.94 | 1.40 / 0.94 | 1.40 / 0.94 | 1.24 / 0.83 |
| mtp_model_layer.self_attention.linear_qkv | 1.35 / 0.97 |  | 1.35 / 0.97 | 1.37 / 0.97 | 1.34 / 0.98 | 1.35 / 0.97 | 1.35 / 0.97 | 1.35 / 0.97 | 1.23 / 0.87 |
| self_attention.in_proj | 1.25 / 0.88 |  | 1.25 / 0.87 | 1.26 / 0.87 | 1.25 / 0.88 | 1.25 / 0.88 | 1.25 / 0.88 | 1.25 / 0.87 | 1.15 / 0.81 |
| self_attention.linear_proj | 1.35 / 0.97 |  | 1.33 / 0.98 | 1.36 / 0.97 | 1.33 / 0.98 | 1.34 / 0.98 | 1.34 / 0.98 | 1.35 / 0.96 | 1.19 / 0.86 |
| self_attention.linear_qkv | 1.33 / 0.96 |  | 1.33 / 0.96 | 1.35 / 0.96 | 1.33 / 0.97 | 1.33 / 0.96 | 1.33 / 0.96 | 1.33 / 0.96 | 1.22 / 0.86 |
| self_attention.out_proj | 1.32 / 0.89 |  | 1.33 / 0.89 | 1.35 / 0.88 | 1.32 / 0.89 | 1.33 / 0.89 | 1.33 / 0.88 | 1.32 / 0.88 | 1.22 / 0.81 |


#### Why the codec does not care: (a)-(c) per window

Better Frobenius predictors do give better bases. Late windows, `cur` -> `neg` / `fit2`: V overlap at r = 1% 0.38 ->
0.59 / 0.61; diagonal share of |N|^2 0.45 -> 0.56 / 0.60; median rank-1 alignment 0.72 -> 0.80 / 0.77; sigma1 ratio
1.55 -> 0.97 / 0.74. But scheme B depends on the **bins**: which coefficients get which step. The share of N's energy
that lands in the same bin as in N's own basis moves only from 0.78 to 0.81-0.82 (oracle 1). For the noise it moves from
0.62 to 0.65-0.68. The energy per bin (column sums of the 8 x 8 matrices) of every candidate matches N's own within
0.015 per bin (`data/summary/tables.md` "(iii)", `energy.md`). Gains and caps are measured in each candidate's own
basis, so the step allocation follows whatever basis is used. The 20% of N's energy and 35% of the noise that sit in a
wrong bin are about the same for every realisable candidate: they are what the unpredictable part of G_t (about 0.65 |N|,
Part A) moves, and only the oracle knows it.

(c): no candidate predicts the update to within d_noise. `zero` (= O(G_hat = 0)) is the best zero-rate guess
(1.33 x d_noise late), `cur` 1.66, `neg` 1.70. The Frobenius ranking does not carry over to the update either.

ovU / ovV: subspace overlap |U_r(N_hat)^T U_r(N)|_F^2 / r at r = 1%, 10%, 50% of m; diag: share of |N|^2 on the diagonal in N_hat's top 1% / all directions (N's own top 1%: oracle row); rank 1: median |u1.u1_hat||v1.v1_hat| ; median sigma1(N_hat) / sigma1(N); same bin: share of N's / the noise's energy whose bin is the same in N_hat's basis as in N's; update: |NS(N_hat) - O| / |O| ; / d_noise.

**Window late**

| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |
|---|---|---|---|---|---|---|---|
| cur | 2.14 ; -0.47 | 0.61 / 0.61 / 0.78 | 0.38 / 0.39 / 0.52 | 0.40 / 0.45 | 0.72 ; 1.55 | 0.78 / 0.62 | 0.89 ; 1.66 |
| t2 | 0.99 ; +0.55 | 0.65 / 0.68 / 0.80 | 0.56 / 0.53 / 0.59 | 0.27 / 0.36 | 0.66 ; 1.11 | 0.81 / 0.66 | 0.80 ; 1.49 |
| zero | 1.14 ; -0.02 | 0.57 / 0.68 / 0.82 | 0.36 / 0.51 / 0.64 | 0.25 / 0.33 | 0.42 ; 0.43 | 0.75 / 0.63 | 0.72 ; 1.33 |
| neg | 0.73 ; +0.72 | 0.71 / 0.65 / 0.77 | 0.59 / 0.47 / 0.51 | 0.48 / 0.56 | 0.80 ; 0.97 | 0.81 / 0.65 | 0.91 ; 1.70 |
| fit1 | 0.70 ; +0.72 | 0.69 / 0.68 / 0.79 | 0.59 / 0.53 / 0.58 | 0.48 / 0.57 | 0.77 ; 0.68 | 0.81 / 0.67 | 0.81 ; 1.50 |
| fit2 | 0.68 ; +0.74 | 0.70 / 0.69 / 0.80 | 0.61 / 0.55 / 0.60 | 0.51 / 0.60 | 0.77 ; 0.74 | 0.82 / 0.68 | 0.79 ; 1.46 |
| prevN | 1.60 ; -0.36 | 0.62 / 0.65 / 0.80 | 0.38 / 0.44 / 0.59 | 0.37 / 0.44 | 0.68 ; 0.96 | 0.78 / 0.64 | 0.80 ; 1.48 |
| oracle | 0.00 ; +1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.81 / 1.00 | 1.00 ; 1.00 | 1.00 / 1.00 | 0.00 ; 0.00 |

**Window 494**

| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |
|---|---|---|---|---|---|---|---|
| cur | 2.13 ; -0.47 | 0.65 / 0.62 / 0.77 | 0.42 / 0.36 / 0.51 | 0.40 / 0.44 | 0.66 ; 1.56 | 0.77 / 0.57 | 0.95 ; 1.84 |
| t2 | 1.03 ; +0.51 | 0.64 / 0.69 / 0.80 | 0.53 / 0.53 / 0.59 | 0.23 / 0.31 | 0.55 ; 1.11 | 0.80 / 0.62 | 0.81 ; 1.57 |
| zero | 1.14 ; -0.03 | 0.59 / 0.68 / 0.82 | 0.34 / 0.47 / 0.63 | 0.25 / 0.32 | 0.36 ; 0.44 | 0.71 / 0.57 | 0.75 ; 1.45 |
| neg | 0.74 ; +0.71 | 0.75 / 0.69 / 0.78 | 0.63 / 0.52 / 0.54 | 0.46 / 0.54 | 0.77 ; 0.96 | 0.83 / 0.63 | 0.89 ; 1.73 |
| fit1 | 0.71 ; +0.71 | 0.72 / 0.71 / 0.80 | 0.62 / 0.55 / 0.59 | 0.47 / 0.56 | 0.75 ; 0.69 | 0.82 / 0.64 | 0.81 ; 1.57 |
| fit2 | 0.69 ; +0.73 | 0.73 / 0.71 / 0.80 | 0.62 / 0.55 / 0.59 | 0.50 / 0.59 | 0.74 ; 0.72 | 0.82 / 0.64 | 0.81 ; 1.57 |
| prevN | 1.60 ; -0.37 | 0.66 / 0.65 / 0.80 | 0.41 / 0.40 / 0.57 | 0.37 / 0.42 | 0.61 ; 0.96 | 0.77 / 0.58 | 0.85 ; 1.64 |
| oracle | 0.00 ; +1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.81 / 1.00 | 1.00 ; 1.00 | 1.00 / 1.00 | 0.00 ; 0.00 |

**Window 1004**

| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |
|---|---|---|---|---|---|---|---|
| cur | 2.14 ; -0.44 | 0.59 / 0.61 / 0.78 | 0.35 / 0.39 / 0.53 | 0.40 / 0.48 | 0.77 ; 1.60 | 0.75 / 0.62 | 0.87 ; 1.59 |
| t2 | 0.89 ; +0.67 | 0.66 / 0.68 / 0.80 | 0.58 / 0.53 / 0.58 | 0.36 / 0.47 | 0.70 ; 1.17 | 0.80 / 0.67 | 0.80 ; 1.46 |
| zero | 1.11 ; +0.06 | 0.56 / 0.68 / 0.82 | 0.36 / 0.52 / 0.65 | 0.25 / 0.37 | 0.44 ; 0.44 | 0.75 / 0.64 | 0.70 ; 1.28 |
| neg | 0.71 ; +0.75 | 0.69 / 0.63 / 0.76 | 0.57 / 0.45 / 0.50 | 0.49 / 0.57 | 0.85 ; 1.01 | 0.78 / 0.64 | 0.92 ; 1.68 |
| fit1 | 0.66 ; +0.76 | 0.68 / 0.67 / 0.79 | 0.57 / 0.52 / 0.58 | 0.49 / 0.60 | 0.79 ; 0.67 | 0.79 / 0.66 | 0.80 ; 1.46 |
| fit2 | 0.65 ; +0.77 | 0.69 / 0.69 / 0.80 | 0.61 / 0.55 / 0.61 | 0.50 / 0.61 | 0.78 ; 0.76 | 0.81 / 0.68 | 0.77 ; 1.40 |
| prevN | 1.60 ; -0.32 | 0.59 / 0.65 / 0.80 | 0.35 / 0.45 / 0.60 | 0.37 / 0.47 | 0.72 ; 0.98 | 0.76 / 0.64 | 0.78 ; 1.42 |
| oracle | 0.00 ; +1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.77 / 1.00 | 1.00 ; 1.00 | 1.00 / 1.00 | 0.00 ; 0.00 |

**Window 1904**

| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |
|---|---|---|---|---|---|---|---|
| cur | 2.18 ; -0.51 | 0.59 / 0.61 / 0.78 | 0.37 / 0.40 / 0.53 | 0.44 / 0.50 | 0.78 ; 1.50 | 0.81 / 0.67 | 0.86 ; 1.57 |
| t2 | 0.85 ; +0.67 | 0.66 / 0.67 / 0.79 | 0.58 / 0.53 / 0.58 | 0.40 / 0.47 | 0.66 ; 1.04 | 0.83 / 0.70 | 0.80 ; 1.46 |
| zero | 1.14 ; -0.03 | 0.56 / 0.68 / 0.82 | 0.37 / 0.53 / 0.65 | 0.27 / 0.35 | 0.53 ; 0.39 | 0.80 / 0.69 | 0.70 ; 1.27 |
| neg | 0.67 ; +0.77 | 0.69 / 0.62 / 0.76 | 0.58 / 0.44 / 0.49 | 0.55 / 0.61 | 0.82 ; 0.94 | 0.82 / 0.68 | 0.92 ; 1.68 |
| fit1 | 0.64 ; +0.77 | 0.68 / 0.66 / 0.79 | 0.57 / 0.51 / 0.57 | 0.55 / 0.62 | 0.79 ; 0.67 | 0.83 / 0.70 | 0.82 ; 1.49 |
| fit2 | 0.62 ; +0.79 | 0.69 / 0.67 / 0.80 | 0.61 / 0.54 / 0.59 | 0.56 / 0.63 | 0.78 ; 0.73 | 0.84 / 0.71 | 0.78 ; 1.43 |
| prevN | 1.63 ; -0.40 | 0.59 / 0.65 / 0.80 | 0.37 / 0.47 / 0.60 | 0.41 / 0.48 | 0.75 ; 0.93 | 0.82 / 0.69 | 0.77 ; 1.39 |
| oracle | 0.00 ; +1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.84 / 1.00 | 1.00 ; 1.00 | 1.00 / 1.00 | 0.00 ; 0.00 |

**Window 104**

| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |
|---|---|---|---|---|---|---|---|
| cur | 0.77 ; +0.73 | 0.67 / 0.76 / 0.86 | 0.48 / 0.61 / 0.74 | 0.90 / 0.91 | 0.59 ; 1.39 | 0.88 / 0.74 | 0.72 ; 2.31 |
| bench | 0.76 ; +0.73 | 0.67 / 0.76 / 0.86 | 0.48 / 0.61 / 0.74 | 0.90 / 0.91 | 0.58 ; 1.34 | 0.88 / 0.74 | 0.72 ; 2.29 |
| t2 | 0.32 ; +0.95 | 0.74 / 0.84 / 0.89 | 0.66 / 0.76 / 0.81 | 0.91 / 0.93 | 0.66 ; 1.01 | 0.91 / 0.79 | 0.55 ; 1.77 |
| zero | 0.42 ; +0.91 | 0.68 / 0.81 / 0.90 | 0.49 / 0.70 / 0.82 | 0.88 / 0.90 | 0.32 ; 0.59 | 0.84 / 0.73 | 0.58 ; 1.85 |
| neg | 0.34 ; +0.96 | 0.80 / 0.83 / 0.87 | 0.73 / 0.74 / 0.77 | 0.93 / 0.95 | 0.85 ; 0.93 | 0.93 / 0.82 | 0.62 ; 1.97 |
| fit1 | 0.21 ; +0.98 | 0.80 / 0.84 / 0.88 | 0.74 / 0.76 / 0.79 | 0.94 / 0.96 | 0.85 ; 0.86 | 0.94 / 0.82 | 0.58 ; 1.85 |
| fit2 | 0.21 ; +0.98 | 0.80 / 0.82 / 0.87 | 0.73 / 0.74 / 0.77 | 0.94 / 0.96 | 0.87 ; 0.90 | 0.93 / 0.82 | 0.63 ; 2.01 |
| prevN | 0.58 ; +0.82 | 0.68 / 0.79 / 0.88 | 0.48 / 0.65 / 0.78 | 0.89 / 0.91 | 0.49 ; 0.94 | 0.88 / 0.74 | 0.65 ; 2.06 |
| oracle | 0.00 ; +1.00 | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.97 / 1.00 | 1.00 ; 1.00 | 1.00 / 1.00 | 0.00 ; 0.00 |


### What the bench cannot say

- **No error feedback.** It measures one-step update errors of the coder alone. B:1.4+EF in the loop carries each
  step's error into the next. The basis decides which errors are carried, and the bench does not test that.
- **Exact previous-step state.** Bases, fits, gains and caps come from the exact G_{t-1}, G_{t-2} and the noise of the
  previous step. A coded run uses the decoded G_hat, so every candidate's N_hat is a little worse (by the coding error).
  M is the run's momentum, not the coded run's.
- 16 eval steps in 4 windows of one 0.8B run. The alpha grid 0.354-2.0 (as briefed) reaches 0.5 x d_noise only at 1004,
  so the 0.5 x column is extrapolated elsewhere.
- Part A is per matrix, Part B per part (QKV split): `fit1` / `fit2` differ by up to 4e-3 between the two.

### Conclusion and the in-loop question

The codec's N_hat is a poor estimate of N in Frobenius norm (error 2.1 |N|, cos -0.47 from step ~150 on). G_{t-2},
-G_{t-1} or a fitted coefficient each cut that error by a factor of 3. But **for scheme B the choice is worth at most
0.01 bits per value at the late windows and 0.03 at step 104**, less than the scatter between eval steps. The basis-limited
headroom is the oracle's 0.24 bits at 0.75 x d_noise, and none of the realisable candidates captures any of it. Keep
`cur`. An in-loop run with another basis source is not justified by these numbers.

If one is wanted anyway (the patch is `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch`, basis built in
`update_state()`, patch line ~510: `Nb = (mu * mu) * M_next + (1 - mu * mu) * g`, with g = c_{t-1} G_hat_{t-1} decoded):
- `neg` (best at 104): flip that sign; no new buffer, warm-up unchanged.
- `t2` / `fit1` / `fit2`: keep the previous one or two decoded clipped gradients per part (fp32 m x n, +4 B per value
  each). The betas come from <g_{t-1}, g_{t-2}> on both instances (bitwise equal: the inputs are).
- Today one exact warm-up step follows `configure` or a restart (the state is not checkpointed). These candidates would
  need 2-3 exact steps, or fall back to `cur` until the history exists.

## Three bases in detail (zero / cur / t2) and the momentum filter

**Question (user).** What changes in the gradient quantization, and in the new O, when the shared basis comes from
μ²M_t (`zero`, "M_{t-1}" in the user's indexing), μ²M_t + (1−μ²)c_{t−1}G_{t−1} (`cur`, today's codec) or
μ²M_t + (1−μ²)c_{t−2}G_{t−2} (`t2`), with the real coefficients? And does the codec take Muon's momentum filter into account?

**The filter, and what the codec knows about it (design-level answer, measured in Part 2).** A gradient error E_t enters
N_t with weight k = (1−μ²)c = 0.0975 at once. It then stays in M and re-enters N_{t+j} with weight μ²(1−μ)μ^{j−1}c. The
DC gain is 1, the period-2 amplitude gain 0.074, and the power gain for white errors k² + μ⁴(1−μ)²/(1−μ²) = 0.030. With EF
the error is high-passed (E_t = q_t − q_{t−1}): 0.012 of var(q). The codec's step rule is one-step: the gains g_b are
measured as |NS(N̂ + kE_b) − NS(N̂)|/|E_b| around the coded N̂ of the previous step. So it weighs each bin by its immediate
effect through Newton-Schulz. It does not model that the error persists in M, and it does not model that alternating errors
cancel there. The filter enters only through the basis (μ²M dominates N̂: |N̂_zero − N|/|N| = 1.1, cur 2.1, Part A) and
through EF, which shapes the error spectrum and so lets the filter work. Part 2 measures how much of the one-step error
survives the filter for each basis.

### Design (`scripts/codec_detail.py`, one job; summary `scripts/summarize_detail.py`)

**Part 1: one step inside the codec.** This is basis_bench's scheme-B code path, unchanged: the same bases, gains around
the exact N_{t−1}, caps from the previous step's (A−B)/2, and the same dither keys. The totals for zero/cur/t2/oracle at
α 0.354 and 1.414 must therefore equal job 5640755's. All 122 parts are pooled as in the bench.
- Windows: 494 and 1004 (dither key 1002), 4 eval steps each; also 104.
- Per rank bin of the candidate's own basis (coefficient (i, j) in the bin of min(i, j)):
  - shares of values and of |G_X|², and the noise share;
  - quantizer step over the bin rms;
  - how often the noise cap sets the step, and the measured NS gain;
  - bits per value and the bin's share of the bits;
  - per-datacenter quantization error over |G_X|² and over the noise, and the bin's share of the global error |Ĝ−G|².
- Update side:
  - e_O/|O|, e_O/d_noise, cos(Ô, O), ⟨Ô−O, O⟩/|O|² (shrink against rotation);
  - |Ô−O|² per rank bin of the TRUE N;
  - attribution by source bin: s²|O(G + err_b) − O|² for the global error restricted to bin b, with the linearity residual
    |Σ_b(O(G + err_b) − O) − (Ô − O)|².
- Across candidates at the same step and dither: |Ô_1 − Ô_2|/|O| and the cosine between the two update errors, for
  cur–t2, cur–zero and t2–zero.

**Part 2: many steps through the filter, as an open-loop replay.** The coded exchange runs along the RECORDED gradients of
the 48-step trace windows 1000–1047 and 450–497.
- **The weights do not react to the coding.** The gradients are the baseline run's. Only the momentum, and the shared state
  built from decoded data, evolve with the codec. A closed-loop effect (the model following the coded updates) is not in
  these numbers.
- Starting point: the momentum saved at the window start, then **two exact warm-up steps** for every candidate (t2 needs
  ĝ_{t−1}), then 46 coded steps.
- The coding is the **in-loop module itself**: `xdc_codec.py` from `patches/optional/xdc-codec`, loaded by path from
  snapshot `p-f5a3e8fb582d`, sha256 `f52ec80c…9261d`, checked equal to the patch content. It supplies `_Part.encode`
  (scheme B), the bf16 message, `Basis.build`, `noise_caps` (decoded messages, with the dither variance and, with EF, the
  previous steps' variance subtracted), `measure_gains` (every 10 coded steps, around the coded N̂) and the EF residual.
- Only the basis input of `update_state` is switched: zero μ²M̂_{t+1}; cur + (1−μ²)ĝ_t (the module's own); t2 + (1−μ²)ĝ_{t−1}.
- All shared state comes from decoded data. c is the recorded clip factor, exactly 1 in both windows.
- Configurations: {zero, cur, t2} × {α 1.414 + EF, α 1.414, α 0.354}.
- Per coded step:
  - bits, e_G, |ε|/|A|, |M̂−M*|/|M*|, |N̂−N*|/|N*|;
  - the shadow e_O against O* = NS(exact-momentum N*), over |O| and over d_noise;
  - the in-loop one-step e_O (coded momentum, exact gradient, as training logs it, with its d_noise), and the
    exact-momentum one-step e_O (this step's decoded gradient only);
  - the filter gain |N̂−N*|²/|c q|² (q = this step's quantization error), against the theory 0.030 / 0.012;
  - lag-1 and lag-2 correlations of E = Ĝ−G and of N̂−N* per rank bin of N*_t.
- The signal: the same lag products for G and N*, giving the persistent, alternating and rest shares before and after the
  filter, per bin.
- Per kind: totals over the steady state (coded step ≥ 20, μ⁴⁰ = 0.13), and the bias |Σ_t(Ô_t−O*_t)|/(T|O|) against
  e_O/√T.
- Sanity targets from training (cur):
  - α 1.414 + EF: one-step 0.71|O| (1.34× d_noise), shadow 0.57 (ratio 0.81), 1.42 bits;
  - α 0.354: one-step 0.25, shadow 0.47 (ratio 1.87), 2.15 bits.

  The replay differs from training: open loop, recorded c, bits averaged over both datacenters, and steps 1000–1047 /
  450–497 instead of training's.

**Self-tests** (each process, exit 1 on failure): the bench's and basis_bench's own tests, plus:
- Part 1 totals equal `run_part_basis` exactly; the per-bin bits, errors and |G_X|² add up to the totals; the attribution
  superposes at small α.
- `update_state_cand('cur')` matches the module's `update_state`.
- α = 1e-4 reproduces the exact replay.
- EF telescoping: Σ_t E_t = −(ε_A+ε_B)/2.
- Filter gain on dithered synthetic errors: 0.0282 without EF (theory 0.030 at steady state, with a 20-step prefix) and
  0.0123 with EF (0.012).
- The lag terms of an alternating sequence are −1 / +1.
- Module sha256.

### Jobs (account d135, container snapshot `p-aa83e8f809c2` as for Part B; in-loop module by path)

| Job | What | State |
|---|---|---|
| 5649888 | smoke (debug 1 × 0:20): self-tests, 2 matrices per rank, Part 1 at 494, Part 2 at 1000 (22 coded steps) | FAILED 0:52 in the self-test: the bitwise check `update_state_cand('cur')` = module `update_state` failed (all others passed). The check now reports per-tensor differences and whether the module reproduces itself bitwise, and accepts fp32 rounding (< 1e-5). Its full job 5649889 was cancelled before it started (dependency never satisfied) |
| 5649895 | smoke, same as 5649888 | COMPLETED 2:15, all self-tests passed. The bitwise mismatch was the module's own: `bin_mean_squares` (fp64 `index_add_`, CUDA atomics) gives nu2 to ~1e-15, so the module run twice differs too. Part 1 equals smoke 5640752 exactly (256 rows). Part 2 (8 matrices) close to the training targets: cur α1.4+EF one-step 0.77, shadow 0.62, ratio 0.805, 1.37 bits |
| 5649896 | full (normal 1 × 1:30, afterok 5649895): Part 2 at 1000, Part 1 at 494 and 1004, Part 2 at 450, Part 1 at 104 (in this order, each window written when done) | COMPLETED 0:46:20 (2026-12-16 01:18–02:04, nid006388, 0.77 node-h); all windows written, self-tests passed |

Summary: `python3 scripts/summarize_detail.py data/detail_raw data/detail_summary --ref data/raw` (the smoke:
`data/detail_smoke data/detail_smoke_summary --ref data/smoke`).

### Results (job 5649896)

**Verification.**
- Part 1 equals job 5640755 exactly for zero, cur, t2 and oracle at α 0.354 and 1.414: 2976 rows, 26784 values,
  0 difference (`data/detail_summary/tables.md`, P1.0). The per-bin sums add up to the totals: self-test, and the
  "all" rows of P1.2.
- The replay reproduces the training run's diagnostics (Table D.5).
- All self-tests passed in every process.

Tables D.1–D.7 were generated by `scripts/readme_detail_tables.py data/detail_raw` (`data/detail_summary/readme_tables.md`).
All tables per window are in `data/detail_summary/tables.md`; the replay per step is in `replay_traj.csv`.

#### One step inside the codec (exact state, no EF)

**Table D.1** Totals (one step, exact state; pooled over the 4 eval steps and 122 parts). Cells zero / cur / t2 / oracle.

| window | alpha | bits/value | e_O/\|O\| | e_O/d_noise | cos(O_hat, O) | e_G |
|---|---|---|---|---|---|---|
| 104 | 0.354 | 1.725 / 1.662 / 1.642 / 1.440 | 0.272 / 0.268 / 0.264 / 0.229 | 0.869 / 0.854 / 0.843 / 0.733 | 0.963 / 0.964 / 0.965 / 0.974 | 0.076 / 0.075 / 0.078 / 0.089 |
| 104 | 1.414 | 1.601 / 1.541 / 1.520 / 1.334 | 0.297 / 0.293 / 0.288 / 0.253 | 0.948 / 0.935 / 0.921 / 0.808 | 0.956 / 0.957 / 0.959 / 0.968 | 0.116 / 0.115 / 0.116 / 0.118 |
| 494 | 0.354 | 2.094 / 2.049 / 2.069 / 1.799 | 0.288 / 0.289 / 0.288 / 0.270 | 0.558 / 0.560 / 0.558 / 0.523 | 0.959 / 0.958 / 0.959 / 0.964 | 0.095 / 0.093 / 0.096 / 0.117 |
| 494 | 1.414 | 1.385 / 1.353 / 1.367 / 1.229 | 0.453 / 0.454 / 0.453 / 0.417 | 0.878 / 0.880 / 0.877 / 0.808 | 0.897 / 0.897 / 0.898 / 0.913 | 0.160 / 0.160 / 0.160 / 0.161 |
| 1004 | 0.354 | 2.275 / 2.263 / 2.265 / 2.055 | 0.265 / 0.267 / 0.266 / 0.251 | 0.483 / 0.486 / 0.484 / 0.457 | 0.965 / 0.964 / 0.965 / 0.969 | 0.117 / 0.116 / 0.120 / 0.137 |
| 1004 | 1.414 | 1.308 / 1.300 / 1.298 / 1.201 | 0.464 / 0.466 / 0.466 / 0.436 | 0.847 / 0.850 / 0.849 / 0.795 | 0.892 / 0.891 / 0.892 / 0.905 | 0.236 / 0.235 / 0.237 / 0.243 |

- **Late windows.** At equal α the three bases differ by 0.01–0.045 bits per value (1004: 1.298–1.308 at α 1.414,
  t2 and cur cheapest; 494: 1.353–1.385, cur cheapest; the largest gap is zero +0.045 at 494, α 0.354). Their update
  errors are equal to 0.003 |O|.
- **Window 104.** t2 < cur < zero by 0.02 and 0.06 bits, with errors 0.921 / 0.935 / 0.948 × d_noise at α 1.414.
- **Oracle.** It saves 0.10–0.25 bits and has a 6–15% lower e_O.
- **The error is a rotation.** |Ô| = |O| to 0.1% at the late windows (Ô 0.8% longer at 104). So ⟨Ô−O, O⟩/|O|² equals
  cos − 1: −0.109 at 1004, α 1.414 (oracle −0.095). There is no shrink.

**Table D.2** Per rank bin of each candidate's own basis, window 1004, alpha 1.414 (cells zero / cur / t2 / oracle). energy = share of |G_X|^2; noise = |G_X - G|^2 / |G_X|^2 in the bin; capped = value-weighted share of (part, bin, datacenter) steps set by the noise cap; err/noise = per-datacenter quantization error / bin noise.

| bin | values | energy | noise | step/rms | capped | bits/value | bit share | err/noise |
|---|---|---|---|---|---|---|---|---|
| rank 1 | 0.0012 | 0.746 / 0.755 / 0.746 / 0.760 | 5.6e-02 / 5.4e-02 / 5.4e-02 / 5.5e-02 | 0.76 / 0.76 / 0.76 / 0.78 | 0.24 / 0.26 / 0.30 / 0.64 | 2.26 / 1.95 / 2.15 / 1.41 | 2.11e-03 / 1.83e-03 / 2.02e-03 / 1.43e-03 | 0.86 / 0.88 / 0.90 / 0.92 |
| to 1% | 0.0107 | 0.109 / 0.108 / 0.114 / 0.105 | 0.13 / 0.14 / 0.14 / 0.14 | 1.16 / 1.17 / 1.19 / 1.27 | 0.39 / 0.37 / 0.43 / 0.71 | 1.72 / 1.61 / 1.66 / 1.28 | 0.014 / 0.013 / 0.014 / 0.011 | 0.85 / 0.82 / 0.83 / 0.98 |
| 1-2% | 0.0119 | 0.022 / 0.021 / 0.022 / 0.021 | 0.24 / 0.26 / 0.25 / 0.26 | 1.62 / 1.65 / 1.66 / 1.74 | 0.50 / 0.46 / 0.52 / 0.92 | 1.52 / 1.49 / 1.49 / 1.25 | 0.014 / 0.014 / 0.014 / 0.012 | 0.91 / 0.88 / 0.92 / 0.99 |
| 2-5% | 0.0367 | 0.027 / 0.026 / 0.027 / 0.026 | 0.31 / 0.33 / 0.32 / 0.33 | 1.89 / 1.92 / 1.92 / 1.98 | 0.66 / 0.59 / 0.65 / 0.98 | 1.41 / 1.39 / 1.40 / 1.22 | 0.039 / 0.039 / 0.039 / 0.037 | 0.96 / 0.93 / 0.96 / 1.00 |
| 5-10% | 0.0593 | 0.021 / 0.019 / 0.020 / 0.019 | 0.37 / 0.40 / 0.38 / 0.39 | 2.07 / 2.13 / 2.11 / 2.16 | 0.83 / 0.73 / 0.79 / 0.99 | 1.34 / 1.33 / 1.34 / 1.21 | 0.061 / 0.061 / 0.061 / 0.060 | 0.97 / 0.96 / 0.97 / 1.00 |
| 10-25% | 0.1725 | 0.030 / 0.028 / 0.029 / 0.028 | 0.41 / 0.43 / 0.42 / 0.43 | 2.18 / 2.23 / 2.21 / 2.28 | 0.90 / 0.87 / 0.88 / 0.99 | 1.31 / 1.30 / 1.30 / 1.20 | 0.173 / 0.172 / 0.173 / 0.172 | 0.98 / 0.96 / 0.98 / 1.01 |
| 25-50% | 0.2641 | 0.024 / 0.022 / 0.023 / 0.022 | 0.43 / 0.45 / 0.44 / 0.46 | 2.25 / 2.27 / 2.27 / 2.36 | 0.90 / 0.89 / 0.89 / 0.95 | 1.29 / 1.29 / 1.28 / 1.19 | 0.261 / 0.261 / 0.261 / 0.262 | 0.97 / 0.95 / 0.97 / 1.01 |
| 50-100% | 0.4436 | 0.021 / 0.020 / 0.021 / 0.019 | 0.45 / 0.46 / 0.46 / 0.50 | 2.24 / 2.27 / 2.28 / 2.36 | 0.86 / 0.88 / 0.87 / 0.83 | 1.29 / 1.28 / 1.28 / 1.20 | 0.436 / 0.438 / 0.436 / 0.444 | 0.93 / 0.92 / 0.95 / 0.94 |

The three bases quantize the gradient the same way, bin by bin.
- **The rank-1 L-shape** is 0.12% of the coefficients and carries 75% of |G_X|² in every basis. Its noise share is 5%,
  its step is 0.76 × that bin's rms, 24–30% of its steps are capped (oracle 64%), and it costs 1.95–2.26 bits per value
  but only 0.2% of the bits.
- **The bottom half (50–100%)** has 44% of the values and of the bits and 2% of the energy. Its noise share is 45–47%,
  its step is 2.24–2.28 × rms, 86–88% of its steps are set by the noise cap, and it is quantized at about the noise level
  (error / noise 0.92–0.95, 1.28–1.29 bits per value; oracle 1.20).
- **Between zero, cur and t2,** bits per value agree to 0.02 in every bin from 2–5% down (0.03 in 1–2%). Step / rms
  agrees to 3%. The capped share differs by up to 0.10 in the 2–10% bins, without effect on the bits.
- **Where the candidates differ** is only the top 1% (1.2% of the values, 1.5% of the bits). There cur is cheapest:
  1.95 against 2.15 / 2.26 bits per value in rank 1.
- **The oracle** caps 92–99% of the steps in the 1–50% bins and saves 0.08–0.24 bits per value in every bin below the
  top 1%. Its saving is in the bulk, not in the top bins.

**Table D.3** Where the update error lands: share of |O_hat - O|^2 per rank bin of the TRUE N (left), and the attribution by source bin of the candidate's basis, s^2|O(G + err_b) - O|^2 / e_O^2 (right), alpha 1.414.

| window | cand | N: top 1% | N: 1-10% | N: 10-25% | N: 25-50% | N: 50-100% | src: top 1% | src: 1-10% | src: 10-25% | src: 25-50% | src: 50-100% | src: sum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 104 | zero | 3.25e-03 | 0.070 | 0.150 | 0.262 | 0.516 | 0.092 | 0.218 | 0.182 | 0.215 | 0.330 | 1.037 |
| 104 | cur | 3.13e-03 | 0.063 | 0.144 | 0.261 | 0.529 | 0.115 | 0.274 | 0.186 | 0.195 | 0.271 | 1.041 |
| 104 | t2 | 3.82e-03 | 0.068 | 0.144 | 0.256 | 0.529 | 0.089 | 0.211 | 0.185 | 0.220 | 0.330 | 1.035 |
| 104 | oracle | 7.27e-03 | 0.083 | 0.167 | 0.259 | 0.485 | 0.023 | 0.098 | 0.170 | 0.256 | 0.464 | 1.011 |
| 494 | zero | 2.23e-03 | 0.045 | 0.095 | 0.196 | 0.662 | 0.039 | 0.171 | 0.173 | 0.238 | 0.461 | 1.082 |
| 494 | cur | 2.28e-03 | 0.040 | 0.089 | 0.193 | 0.675 | 0.041 | 0.197 | 0.195 | 0.244 | 0.413 | 1.091 |
| 494 | t2 | 2.65e-03 | 0.044 | 0.092 | 0.192 | 0.669 | 0.038 | 0.168 | 0.183 | 0.248 | 0.448 | 1.085 |
| 494 | oracle | 4.66e-03 | 0.062 | 0.114 | 0.205 | 0.613 | 0.011 | 0.078 | 0.125 | 0.215 | 0.598 | 1.027 |
| 1004 | zero | 3.62e-03 | 0.054 | 0.100 | 0.197 | 0.645 | 0.045 | 0.159 | 0.169 | 0.240 | 0.469 | 1.082 |
| 1004 | cur | 3.28e-03 | 0.048 | 0.095 | 0.194 | 0.659 | 0.045 | 0.183 | 0.185 | 0.246 | 0.432 | 1.091 |
| 1004 | t2 | 4.42e-03 | 0.052 | 0.095 | 0.193 | 0.655 | 0.040 | 0.164 | 0.181 | 0.250 | 0.453 | 1.087 |
| 1004 | oracle | 9.40e-03 | 0.074 | 0.118 | 0.208 | 0.590 | 0.021 | 0.093 | 0.129 | 0.218 | 0.572 | 1.033 |

- **Where the error lands.** At the late windows 64–68% of the update error lands in the bottom half of the true N's
  spectrum, 19–20% in 25–50%, and at most 0.5% in the top 1%. This holds for all three bases (oracle 59–61%). At 104 the
  error is less concentrated (52–53% in the bottom half).
- **Where it comes from (attribution by source bin).** The bottom half of the candidate's basis causes 41–47% of e_O²
  and 25–50% causes 24–25%. The top 1% causes 4–5%, although it carries half of the gradient error |Ĝ−G|² (the rank-1 bin
  alone 36%; P1.2): its absolute step is the largest, but Newton-Schulz barely passes an error along N's dominant directions (rms gain 2500 there
  against 22000 in the bottom half; P1.2).
- **The bin contributions nearly superpose.** Their sum is 1.08–1.09 × e_O² at the late windows, and the linearity
  residual is 0.04–0.05 e_O².

**Table D.4** Two candidates at the same step and dither (pairs cur-t2 / cur-zero / t2-zero).

| window | alpha | \|O_1 - O_2\|/\|O\| | e_O/\|O\| cur / t2 / zero | cos(err_1, err_2) | \|O_1-O_2\| / sqrt(e_1^2 + e_2^2) |
|---|---|---|---|---|---|
| 104 | 0.354 | 0.372 / 0.376 / 0.375 | 0.268 / 0.264 / 0.272 | 0.020 / 0.030 / 0.022 | 0.990 / 0.985 / 0.989 |
| 104 | 1.414 | 0.406 / 0.410 / 0.408 | 0.293 / 0.288 / 0.297 | 0.025 / 0.036 / 0.027 | 0.987 / 0.982 / 0.987 |
| 494 | 0.354 | 0.399 / 0.398 / 0.398 | 0.289 / 0.288 / 0.288 | 0.043 / 0.046 / 0.044 | 0.978 / 0.977 / 0.978 |
| 494 | 1.414 | 0.617 / 0.616 / 0.616 | 0.454 / 0.453 / 0.453 | 0.073 / 0.078 / 0.074 | 0.963 / 0.960 / 0.962 |
| 1004 | 0.354 | 0.368 / 0.367 / 0.366 | 0.267 / 0.266 / 0.265 | 0.046 / 0.049 / 0.046 | 0.977 / 0.975 / 0.976 |
| 1004 | 1.414 | 0.633 / 0.631 / 0.631 | 0.466 / 0.466 / 0.464 | 0.077 / 0.081 / 0.078 | 0.960 / 0.959 / 0.960 |

- **The update errors are nearly independent.** At the same step and dither, the update errors of two bases have
  cosine 0.02–0.08, and |Ô_1 − Ô_2| = 0.96–0.99 × sqrt(e_1² + e_2²).
- **So the basis choice reshuffles the error without changing its size.** cur, t2 and zero give three nearly
  independent update errors of the same magnitude.

**Per kind** (P1.4 and P2.5) the pooled picture holds: equal errors, and the same ordering in bits. Two departures:
- e_O/|O| ranges from 0.42 (MLP) to 0.60 (attention qkv, linear_proj), equally for all bases.
- zero costs 0.03–0.05 bits more than cur at 1004 in self_attention.linear_qkv#2/#3, the MTP layer's linear_qkv#2/#3
  and linear_proj, and eh_proj. In fc1 and in_proj, which dominate the pool, it costs the same as cur (pooled gap:
  +0.008 bits).

#### Many steps through the momentum filter (replay with the in-loop module, EF and decoded state as in training)

The replay is **open loop**: it runs along the baseline's recorded gradients, so the weights never react to the coding.

**Table D.5** Replay through the filter (steady state, coded steps >= 20; T = 46 coded steps; open loop). one-step = training's diagnostic (coded momentum, exact gradient) over |O1| and over its d_noise; shadow = against the exact-momentum update; gain = |N_hat - N*|^2 / |c q|^2; bias = |sum_t dO_t| / sqrt(sum_t |dO_t|^2), whole window.

| window | config | bits/value | e_G | one-step | one-step/d_noise | shadow | shadow/d_noise | shadow/one-step | gain | bias |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | zero:a1.4ef | 1.436 | 0.336 | 0.696 | 1.300 | 0.562 | 1.026 | 0.807 | 0.012 | 1.244 |
| 1000 | cur:a1.4ef | 1.406 | 0.336 | 0.717 | 1.343 | 0.578 | 1.054 | 0.806 | 0.012 | 1.284 |
| 1000 | t2:a1.4ef | 1.435 | 0.325 | 0.723 | 1.357 | 0.580 | 1.058 | 0.802 | 0.012 | 1.296 |
| 1000 | zero:a1.4 | 1.306 | 0.233 | 0.391 | 0.844 | 0.734 | 1.339 | 1.876 | 0.030 | 3.983 |
| 1000 | cur:a1.4 | 1.265 | 0.234 | 0.398 | 0.865 | 0.743 | 1.356 | 1.870 | 0.030 | 3.982 |
| 1000 | t2:a1.4 | 1.273 | 0.224 | 0.394 | 0.861 | 0.743 | 1.356 | 1.885 | 0.030 | 3.989 |
| 1000 | zero:a0.35 | 2.211 | 0.121 | 0.243 | 0.469 | 0.455 | 0.830 | 1.870 | 0.030 | 3.963 |
| 1000 | cur:a0.35 | 2.164 | 0.124 | 0.252 | 0.487 | 0.465 | 0.848 | 1.847 | 0.030 | 3.945 |
| 1000 | t2:a0.35 | 2.236 | 0.105 | 0.238 | 0.459 | 0.442 | 0.807 | 1.854 | 0.030 | 3.957 |
| 450 | zero:a1.4ef | 1.512 | 0.229 | 0.666 | 1.322 | 0.538 | 1.045 | 0.808 | 0.012 | 1.216 |
| 450 | cur:a1.4ef | 1.451 | 0.229 | 0.691 | 1.376 | 0.557 | 1.081 | 0.806 | 0.012 | 1.251 |
| 450 | t2:a1.4ef | 1.497 | 0.226 | 0.702 | 1.401 | 0.562 | 1.092 | 0.801 | 0.012 | 1.271 |
| 450 | zero:a1.4 | 1.394 | 0.161 | 0.382 | 0.877 | 0.721 | 1.400 | 1.888 | 0.030 | 4.002 |
| 450 | cur:a1.4 | 1.322 | 0.162 | 0.389 | 0.901 | 0.729 | 1.415 | 1.873 | 0.030 | 3.990 |
| 450 | t2:a1.4 | 1.340 | 0.159 | 0.386 | 0.901 | 0.735 | 1.428 | 1.903 | 0.031 | 4.006 |
| 450 | zero:a0.35 | 2.048 | 0.103 | 0.264 | 0.549 | 0.501 | 0.974 | 1.901 | 0.031 | 4.002 |
| 450 | cur:a0.35 | 1.959 | 0.110 | 0.275 | 0.576 | 0.516 | 1.002 | 1.874 | 0.031 | 3.977 |
| 450 | t2:a0.35 | 2.072 | 0.089 | 0.256 | 0.531 | 0.482 | 0.937 | 1.887 | 0.031 | 3.997 |

Training (in-loop, cur): B:1.4+EF 1.42 bits, one-step 0.71 (1.34 x d_noise), shadow 0.57, ratio 0.81; B:0.35 2.15 bits, one-step 0.25, shadow 0.47, ratio 1.87.

- **The replay reproduces the training run.**
  - cur at α 1.414 + EF: 1.406 bits (training 1.42), one-step 0.717 (0.71) at 1.343 × d_noise (1.34), shadow 0.578
    (0.57), ratio 0.806 (0.81).
  - cur at α 0.354 without EF: 2.164 bits (2.15), one-step 0.252 (0.25), shadow 0.465 (0.47), ratio 1.85 (1.87).
- **With EF, cur is the cheapest in bits:** zero +0.030 (window 1000) and +0.061 (450), t2 +0.029 and +0.046.
- **zero has the lowest update error:** shadow −2.8% and −3.4%, one-step −2.9% and −3.6% against cur. t2 is at
  +0.3% and +0.9%. The gradient error e_G is the same for zero and cur (t2 is 1–3% lower), so zero's lower update error is
  not a smaller gradient error.
- **Without EF**, cur is again the cheapest: at α 1.414 zero costs +0.04 / +0.07 bits and t2 +0.008 / +0.018. At
  α 0.354, t2 has a 5–7% lower error but costs 0.07–0.11 bits more.
- **Filter gain at steady state:** 0.012 with EF (theory 0.0123) and 0.030 without EF (theory 0.030). Over all coded
  steps it is 0.026, because the momentum takes about 20 steps to fill.
- **Accumulated error:** the bias ratio is 1.22–1.30 with EF and 3.95–4.01 without EF; a fully persistent error would
  give √46 = 6.8. The shadow error stays 0.81 × the one-step error with EF and grows to 1.87 × without EF.

**Table D.6** Lag structure (coded steps >= 2, pooled over the window; coefficients in N*_t's basis), cur. zero and t2: lags equal to +-0.005; N error share in rank 1 at 1000: 0.20 (zero) / 0.18 (t2), at 450: 0.09 / 0.08. Theory for the N error at steady state: lag-1 -0.40 (EF), +0.80 / lag-2 +0.76 (white).

| window | mode | E lag-1 | E lag-2 | N err lag-1 | N err lag-2 | N err share rank 1 | N err share 25-100% |
|---|---|---|---|---|---|---|---|
| 1000 | a1.4ef | -0.500 | -1.46e-04 | -0.403 | -6.14e-03 | 0.233 | 0.342 |
| 1000 | a1.4 | 2.72e-04 | 2.71e-04 | 0.768 | 0.720 | 0.212 | 0.335 |
| 1000 | a0.35 | -2.74e-04 | 2.35e-05 | 0.769 | 0.722 | 0.189 | 0.309 |
| 450 | a1.4ef | -0.500 | -3.57e-05 | -0.403 | -5.86e-03 | 0.109 | 0.389 |
| 450 | a1.4 | -8.21e-05 | -5.18e-05 | 0.769 | 0.722 | 0.102 | 0.376 |
| 450 | a0.35 | -2.10e-06 | 2.53e-06 | 0.771 | 0.725 | 0.101 | 0.338 |

- **The gradient error E = Ĝ − G.** With EF it has lag-1 −0.500 and lag-2 0, exactly first-order shaping
  (E_t = q_t − q_{t−1}). Without EF it is white.
- **The error in N.** With EF it alternates (lag-1 −0.40, theory −0.40). Without EF it persists (+0.77, theory +0.80
  at steady state).
- **Where the N error sits.** 23% of |N̂ − N*|² at window 1000 (11% at 450) is in N*'s rank-1 L-shape, 0.12% of the
  values. This follows from the gradient error: in the one-step bench 36% of |Ĝ − G|² sits in the rank-1 bin (P1.2).

**Table D.7** The signal before (G) and after (N*) the filter, per rank bin of N*_t, window 1000 (44 steps; window 450 in brackets for rank 1 and 50-100%). Shares from the lag products: persistent (x2 + x1)/2, alternating (x2 - x1)/2, rest 1 - x2 (a model: X_t = S + (-1)^t D + rest).

| X |  | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---|---|---|---|---|---|---|---|---|
| G | energy share | 0.80 (0.78) | 0.11 | 1.8e-02 | 2.0e-02 | 1.4e-02 | 1.8e-02 | 1.3e-02 | 1.1e-02 (6.6e-03) |
| G | persistent | -6.3e-02 (-0.12) | -4.4e-02 | -1.9e-02 | -2.1e-05 | 1.3e-02 | 1.0e-02 | -6.5e-03 | -4.7e-02 (-6.8e-02) |
| G | alternating | 0.80 (0.71) | 0.68 | 0.50 | 0.36 | 0.23 | 0.15 | 0.10 | 7.6e-02 (0.17) |
| G | rest | 0.26 (0.41) | 0.36 | 0.51 | 0.64 | 0.75 | 0.84 | 0.90 | 0.97 (0.90) |
| G | lag-1 | -0.87 (-0.84) | -0.71 | -0.52 | -0.36 | -0.22 | -0.14 | -0.11 | -0.11 (-0.22) |
| N* | energy share | 0.65 (0.66) | 0.12 | 3.0e-02 | 4.4e-02 | 3.7e-02 | 5.7e-02 | 4.2e-02 | 2.9e-02 (1.7e-02) |
| N* | persistent | 3.7e-02 (-4.2e-02) | 0.28 | 0.51 | 0.61 | 0.68 | 0.72 | 0.75 | 0.76 (0.75) |
| N* | alternating | 0.71 (0.64) | 0.43 | 0.19 | 8.9e-02 | 3.3e-02 | 7.3e-03 | -5.7e-03 | -1.2e-02 (9.3e-03) |
| N* | rest | 0.26 (0.40) | 0.29 | 0.30 | 0.30 | 0.28 | 0.27 | 0.26 | 0.25 (0.24) |
| N* | lag-1 | -0.67 (-0.70) | -0.15 | 0.32 | 0.53 | 0.66 | 0.71 | 0.73 | 0.69 (0.65) |

**Plain reading of D.7.**
- **Before the filter.** The gradient's top direction holds 80% of |G|² and flips sign every step (alternating share
  0.80, lag-1 −0.87). The alternation fades down the spectrum, and the bottom half is 97% "rest": nothing repeats within
  two steps.
- **The top direction keeps flipping.** After the filter, the top direction of N* still holds 65% of |N*|² and is still
  71% alternating (persistent 4%, lag-1 −0.67). The filter passes a period-2 component with amplitude gain 0.074 (the
  direct term 0.0975 minus 0.023 through M). But in that direction the gradient has no persistent component that could
  dominate it.
- **The bulk becomes persistent.** From the 1–2% bin down, N* is 51–76% persistent with almost no alternation: the
  filter turns a noise-like bulk into a slowly varying signal. Window 450 shows the same picture.
- **Cost of the alternation.** 97% of G's alternating energy sits in the top 1% of directions, which cost about 1.5% of
  the bits.
- **Caveat.** The persistent / alternating / rest split is a model. G's persistent share comes out slightly negative
  (−0.05 to −0.12): the lag-1 anticorrelation is stronger than its lag-2 repeat.

#### The filter in numbers (analytic; each number checked by summing the impulse response numerically)

An error E_t in the decoded gradient enters N_t = μ²M_t + (1−μ²)c G_t (c = 1) with weight k = 1 − μ² = **0.0975** at
once. It stays in M and re-enters N_{t+j} with weight μ²(1−μ)μ^{j−1} = **0.0451 μ^{j−1}**. Hence:
- DC gain 1;
- period-2 amplitude gain 0.074;
- relative-to-var(q) power gains |N error|² / |q|² for the error shapings E = q filtered by:

| shaping of the error E (q = white quantization error) | N-error power / var(q) |
|---|---|
| none, E = q (no EF) | **0.0304** |
| first-order EF, E_t = q_t − q_{t−1} | **0.0123** |
| EF with leak μ (ε ← μ(X − X̂)), E_t = q_t − μ q_{t−1} | **0.0118** (the momentum tail cancels exactly; only k q_t + (μ²(1−μ) − μk) q_{t−1} remains) |
| direct term alone, k² (floor for any causal shaping with E_t = q_t + …) | **0.0095** |
| second-order shaping, E_t = q_t − 2q_{t−1} + q_{t−2} | **0.0345** (worse than none) |

- First-order EF is 29% above the floor; the leak brings it to 24% above.
- The floor is reachable: the shaping (1 − 0.95z)/(1 − 0.487z) (z = one-step delay) cancels the whole momentum tail. It
  gives exactly 0.0095, at the price of 1.28 × var(q) in |E|². This is checked analytically only; nothing ran with it.
- The replay measures 0.012 (EF) and 0.030 (no EF), and the self-tests measured 0.0123 and 0.0117 for EF and leak on
  dithered synthetic errors (capscale smoke).

#### What this says

1. **The three bases quantize the gradient the same way, bin by bin** (D.2). Energy, noise share, step and bits per
   value agree to 0.02 bits from the 2–5% bin down (0.03 in 1–2%). They differ only in the top 1% of directions (1.2% of the values),
   where cur is cheapest.
2. **Their update errors are equal in size** (to 0.003 |O|) **and nearly independent** (cos 0.02–0.08, D.4). Each lands
   mostly in the bulk of the true N's spectrum, 64–68% in the bottom half (D.3).
3. **With EF and decoded state (replay, D.5), cur is the cheapest in bits, zero has the lowest error, and t2 is not
   better than cur.** A conversion, not a measurement: training's rate point B:0.7+EF 1.644 bits / shadow 0.482 against
   B:1.4+EF 1.417 / 0.571 gives 1.34 bits per unit of ln e_O along cur's own α curve. At equal shadow error this makes:
   - zero −0.008 (window 1000) and +0.015 (450) bits against cur;
   - t2 +0.034 and +0.058.

   So zero ≈ cur, and t2 is slightly worse. This corrects the lead's note "equal within ~0.03 bits": that holds for
   zero, but t2 at 450 is 0.06 bits worse.
4. **The filter.**
   - On the error side the replay matches the theory: gains 0.012 / 0.030, error lag-1 −0.50, N-error lag-1 −0.40.
   - On the signal side, the alternating part of the gradient stays in rank 1 after the filter (N*'s top direction is
     71% alternating), and the bulk becomes persistent (D.7).
5. **What the codec does not use.**
   - The step rule and the noise cap are one-step rules: NS gains around one step, and the cap is one step's batch
     noise. With EF the filter passes 0.012 / 0.030 = 0.4 of a white error's power, so a cap 1/√0.4 = 1.58 × higher
     would keep the accumulated quantization error at the accumulated batch noise. What that buys is measured in
     "Cap scale under error feedback" below: 12–17% fewer bits for 29–37% larger update errors.
   - Nor does the codec use a better error shaping than first-order EF: the floor is 23% lower, as above.

#### Does the codec account for Muon's low-pass filter?

Partly.
- **Error feedback: yes.** With EF the momentum filter passes 1.2% of the quantization error's power, against 3.0% for
  an unshaped error. That is within 25–30% of the floor of 0.95% set by the filter's direct term (EF 29% above it, the
  leak 24%), and the replay measures exactly this.
- **Step sizes and the noise cap: no.** Both are one-step rules: NS gains around one step, and a cap at one step's
  batch noise. A cap raised by the filter's factor 1.58 saves 12–17% of the bits for 29–37% larger update errors (see
  "Cap scale under error feedback"). Its loss cost is known only from a model.
- **The signal: no.** The gradient's alternating part is not filtered out of rank 1: N*'s top direction is 71%
  alternating. The codec spends about 1.5% of its bits on the top 1% of directions, where 97% of that alternating
  energy sits.

## Basis from the other datacenter's message (sequential exchange)

Part B showed that no basis built from past gradients beats `cur`, while the exact N_t (`oracle`) would save
0.24 +- 0.03 bits at 0.75 x d_noise. What is missing is the current step's gradient. One realisable source exists: the
other datacenter's message of the same step. If datacenter A sends first (coded in the `cur` basis), B can code its own
gradient in the basis of mu^2 M_t + (1 - mu^2) c G_hat_A, where G_hat_A is A's decoded message (G_A = G + noise, a noisy
copy of the true gradient). The exchange becomes sequential, so the idea is only worth it if it recovers a good part
of the 0.24 bits.

### Design (`scripts/peer_bench.py`, one job; summary `scripts/summarize_peer.py`)

The same bench as Part B: it imports `basis_bench.py` and `xdc_codec_bench.py` unchanged and copies `run_part_basis`'s
pieces line for line (gains, caps, quantizer, record). Windows 494, 1004 and 104 (in this order; 104 last because it is
the heaviest), all 122 parts, 4 eval steps, alpha 0.354 ... 2.0. Everything except the basis source is as for `cur`.
For the message of datacenter X (Y = the other datacenter), the basis is the thin SVD of N_hat = mu^2 M_t + (1 - mu^2) P with

| record | P (basis for X's message) | note |
|---|---|---|
| `cur` | c_{t-1} G_{t-1} (both messages) | regression: must equal 5640755 |
| `oracle` | c_t G_t, i.e. N_t (both messages) | regression |
| `peer` | c_t G_Y, Y's exact gradient | the bound for this idea |
| `peer-dec` | c_{t-1} G_hat_Y, Y's message decoded at the **same alpha**, Y coded in the `cur` basis | the realisable protocol |
| `peer-dec-ct` | c_t G_hat_Y | only where c varies in the window (104): how much c_{t-1} instead of c_t matters. At 494 and 1004 c = 1 on every step, so c_{t-1} = c_t exactly and the question does not arise |

The records `peer*` code **both** messages in a peer basis (A's from B's message, B's from A's). This is not realisable
at once, but it is the like-for-like comparison with `cur` and `oracle` (both messages in one kind of basis) and pools
the two directions. The protocol records are `proto@A` / `proto-dec@A` (/ `proto-dec-ct@A`): A first in `cur`, B in the
`peer` / `peer-dec` basis built from A's message. `@B` is the mirror image, and the summary pools the two orders. Bits
are the mean over the pair. As in the bench, e_O is computed for the decoded average G_hat = (G_hat_A + G_hat_B) / 2,
so "equal error" means equal total update error.

**Gains and caps for the new bases: the same rule as for `oracle`** (and every Part B candidate), with no reason to
differ:
- gains g_b are measured at step t-1 around the exact N_{t-1}, with a white noise-level perturbation in bin b of the
  candidate's basis at step t-1. For `peer` that basis is built from c_{t-1} G_{Y,t-1}. For `peer-dec` it is built
  from Y's `cur`-decoded message of step t-1 at the same alpha, so gains, caps and bases are per alpha. This is why
  `cur` is also coded at the warm-up step e0 - 1, with its gains measured at e0 - 2. That extra work does not change
  `cur`'s numbers at the eval steps: the generators are keyed per step.
- caps are sqrt(12) x the rms of (G_A - G_B)_{t-1} / 2 in bin b of the candidate's basis at step t.
- the dither is keyed as in basis_bench by (scheme "B", alpha, eval0 key, t, part, datacenter), so a given message
  gets the same random numbers in every basis.
- no error feedback (one-step errors, as Part B).

The rates of the peer bases need no side information beyond `cur`'s: B already holds A's decoded message.

Basis rows (`basis_e*_p*.csv`) carry basis_bench's fields plus `dir` (the coded datacenter). There is one row per
part, eval step, basis and direction, and `peer-dec` appears per alpha as `peer-dec:<alpha>`. Energy matrices are
the mean over parts and both directions.

**Self-test** (`selftest_peer`, run after the bench's and basis_bench's in every process, exits 1 on failure), on a
synthetic window with a clip factor that varies every step:
1. `cur` and `oracle` through the new code equal `basis_bench.run_part_basis`: curves bit for bit (all 9 fields),
   basis rows on every column, energy shares to 1e-12 (bincount atomics).
2. A protocol with `cur` for both messages equals `cur` bit for bit, and every order, step and alpha gets one record.
3. |N_hat - N|^2, <N_hat, N> and |N_hat|^2 of `peer`, `peer-dec` and `peer-dec-ct` equal the closed forms built from
   the OTHER datacenter's exact or decoded message. The same check with the own message must fail (> 1e-3 against
   a tolerance of 1e-5), because |N_hat - N| alone cannot tell the direction: G_A - G = -(G_B - G).
4. There are 2 directions x 4 steps of rows (x 6 alphas for peer-dec), and peer-dec's basis error grows with alpha.
5. With a constant c and alpha = 1e-4, peer-dec's N_hat matches peer's, and every record is exact.
6. A coarser alpha gives fewer bits and a larger error.

What is reported per window (`summarize_peer.py`):
- P.1: Frobenius error, cosine and the zero-rate update prediction.
- P.2: overlaps, diagonal share, and same-bin share of N and of the noise.
- P.3: bits per value and e_O / d_noise per alpha, and bits at 0.5 / 0.75 / 1.0 x d_noise.
- P.4: paired differences over the eval steps against `cur` and `oracle`, with their sd, plus the share of the
  oracle's saving recovered.
- P.5: the protocol's net bits over the pair at equal total update error.
- P.6: c_{t-1} against c_t at 104.
- P.0: the regression of `cur` and `oracle` against basis_bench (5640755; the smoke against 5640752).

### Jobs (account d135, snapshot `p-aa83e8f809c2`, environment as Part B)

    export SNAP=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2 \
      TRACE_DIR=/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000 \
      STATS_DIR=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
      TEST=analysis/2026-12-15-codec-basis-predictor/scripts/peer_bench.py NPROC=4
    OUT=analysis/2026-12-15-codec-basis-predictor/data/peer_smoke EVALS=494 MAX_MATRICES=2 \
      sbatch --job-name=mbcscs-peerbench-smoke --partition=debug --time=00:20:00 --no-requeue tests/run_dion_tests.sbatch
    OUT=analysis/2026-12-15-codec-basis-predictor/data/peer_raw EVALS=494,1004,104 MAX_MATRICES=0 \
      sbatch --job-name=mbcscs-peerbench --partition=normal --time=00:45:00 --no-requeue --dependency=afterok:<smoke> \
      tests/run_dion_tests.sbatch

| job | what | nodes x limit | state |
|---|---|---|---|
| 5649996 | smoke: self-tests + first 2 matrices per rank, window 494 (debug) | 1 x 0:20 | FAILED 0:54 in `selftest_peer` check 3: `NameError: name 'N' is not defined` (the true N of the step was never defined in the self-test; the 5 checks before it passed, among them `cur` / `oracle` = basis_bench bit for bit). Fixed: N defined as run_part_peer computes it; the file was scanned for undefined names (symtable check, no pyflakes on the login node): none left |
| 5649997 | full, afterok 5649996 | 1 x 0:45 | cancelled (dependency never satisfied), did not run |
| 5650002 | smoke, same command | 1 x 0:20 | COMPLETED 0:01:29 |
| 5650003 | full: windows 494, 1004, 104 x 122 parts x 4 steps, afterok 5650002 | 1 x 0:45 | COMPLETED 0:20:32 (2026-12-16 01:18–01:39, 0.34 node-h) |

Logs: `logs/mbcscs-peerbench-smoke-5650002.log`, `logs/mbcscs-peerbench-5650003.log` (failed smoke: `logs/mbcscs-peerbench-smoke-5649996.log`). Worst case 0.33 + 0.75 = 1.08 node-h. Expected: about 1.2 x Part B's cost per part at 494 / 1004 and about 2 x at 104
(peer-dec has 12 bases per step: 2 directions x 6 alphas), i.e. 15-25 min.

Summary (login node):

    cd analysis/2026-12-15-codec-basis-predictor
    python3 scripts/summarize_peer.py data/peer_raw data/peer_summary --ref data/raw     # tables.md (P.0-P.6), codec.csv, basis.csv
    python3 scripts/summarize_peer.py data/peer_smoke data/peer_smoke_summary --ref data/smoke
    python3 scripts/test_summarize_peer.py     # fabricated-CSV test of the summarizer (passes)

### Results (jobs 5650002 / 5650003)

**Jobs.**
- Smoke 5650002 COMPLETED in 0:01:29.
- Full 5650003 COMPLETED in 0:20:32 (2026-12-16 01:18:27–01:38:59, 0.34 node-h).
- `summarize_peer.py data/peer_raw data/peer_summary --ref data/raw` exits 0 and reproduces `tables.md` byte for byte.
  The exit code 1 the lead saw could not be reproduced (see the WORKLOG row). The script has no non-zero exit path, and
  its `tables.md` was not rewritten by that run (timestamp 02:07:39).

**Verification (P.0).** cur and oracle, rerun in this job, equal job 5640755:
- 1224 curve keys and 1464 basis rows each, 0 difference;
- energy shares 0 difference.

**Window 104 in P.3–P.5.** The many "n.r." cells there are correct, not missing data. At window 104, d_noise is only
0.31 |O|, and even the finest α (0.354) gives e_O/d_noise 0.85 for cur, so the 0.5× and 0.75× targets are outside the α
grid. At 104 the comparison is at equal α. The summarizer now has equal-α columns in P.4, explains the "n.r." cells, and
prints "n.r." instead of "nan".

**Accuracy of N̂ (P.1).** Cells: |N̂ − N|/|N| ; cos(N̂, N) ; zero-rate update error |NS(N̂) − O| / d_noise.

| basis | 104 | 494 | 1004 |
|---|---|---|---|
| cur | 0.768 ; +0.730 ; 2.31 | 2.126 ; −0.472 ; 1.84 | 2.143 ; −0.441 ; 1.59 |
| peer (other datacenter's exact gradient) | 0.072 ; +0.997 ; 1.00 | 0.263 ; +0.967 ; 1.00 | 0.390 ; +0.932 ; 1.00 |
| peer-dec, α 0.354 | 0.098 ; +0.995 ; 1.51 | 0.302 ; +0.957 ; 1.18 | 0.431 ; +0.918 ; 1.13 |
| peer-dec, α 1.414 | 0.112 ; +0.994 ; 1.57 | 0.368 ; +0.939 ; 1.39 | 0.537 ; +0.881 ; 1.35 |
| oracle | 0 ; 1 ; 0 | 0 ; 1 ; 0 | 0 ; 1 ; 0 |

- The other datacenter's message is an excellent estimate of N: cosine 0.93–0.97, and 0.88–0.96 after decoding, against
  cur's −0.44 to −0.47 at the late windows.
- peer's zero-rate update error is exactly 1 × d_noise by construction: it is NS of the other datacenter's Nesterov
  input.
- Basis quality, late windows (P.2): the same-bin share of N is 0.91 (peer) and 0.89 (peer-dec, α 1.414) against cur's
  0.76. For the noise it is 0.77 / 0.74 against 0.59.

**Bits for the message coded in the peer basis (P.4).** Late windows, 8 eval steps, paired per step against cur, at
0.75 × d_noise. The `peer*` records code both messages in a peer basis (not realisable at once); `proto*` is the
protocol, which codes the second message only in the peer basis.

| record | bits − cur | steps better | share of the oracle's saving |
|---|---|---|---|
| peer (exact other gradient) | −0.079 ± 0.024 | 8/8 | 0.31 ± 0.06 |
| peer-dec (decoded, realisable source) | −0.027 ± 0.025 | 8/8 | 0.10 ± 0.09 |
| proto (A in cur, B in peer) | −0.031 ± 0.013 | 8/8 | 0.12 ± 0.04 |
| proto-dec (A in cur, B in peer-dec) | −0.030 ± 0.012 | 8/8 | 0.12 ± 0.03 |
| oracle | −0.247 ± 0.031 | 8/8 | 1 |

cur's own step-to-step scatter at 0.75× is sd 0.051 (mean 1.533 bits per value).

**At equal α** (P.4): proto-dec saves half the bits of peer-dec (−0.021 against −0.041 at α 0.354) but lowers the
update error more (−0.008 / −0.012 × d_noise at α 0.354 / 1.414, against −0.006 / −0.005). At equal error the two end up
the same. This is observed, not explained.

**The protocol's net saving (P.5).** Pair average, equal total update error:

| window | cur at 0.75× | proto-dec | saving | share of oracle | saving at 0.5× (share) |
|---|---|---|---|---|---|
| 494 | 1.578 | 1.537 | −0.041 | 15% | −0.058 (16%) |
| 1004 | 1.488 | 1.469 | −0.019 | 9% | −0.035 (11%) |
| late, pooled | 1.537 | 1.508 | −0.029 | 12% (oracle 1.291) | −0.046 (14%) |

- The order (A first or B first) changes nothing: 0.001.
- **Window 104, at equal α** (P.4, 4/4 steps):
  - proto-dec saves 0.053–0.056 bits per value and also lowers e_O/d_noise by 0.038;
  - the oracle saves 0.21–0.22 bits and 0.12–0.13 × d_noise.
- **c_{t−1} against c_t in the peer-dec basis** (P.6, window 104, the only window where c varies): +0.004 ± 0.012 bits
  and −0.002 e_O/d_noise. Nothing: the realisable c_{t−1} costs nothing.

**Verdict.** The sequential exchange recovers 12% of the oracle's 0.25 bits (late windows; 0.12 ± 0.03 over 8 steps, all
8 better). That is 0.03 bits per value, about 2% of the bits. The price is serialising the exchange: the second
datacenter waits for the first message. **Not worth it.**

**Interpretation (the lead's; not tested separately).** Even a basis with cosine 0.96 to N (peer, the other datacenter's
exact gradient) recovers only a third of the oracle's saving. The oracle basis contains the very message being coded,
which no receiver can know: N uses G = (G_A + G_B)/2, so N̂_oracle − N̂_peer = (1−μ²)c (G_X − G_Y)/2, the coded message's
own deviation. The interpretation is that most of the 0.24 bits is this self-knowledge. What the bench shows is only
that the peer → oracle gap (0.17 bits) comes with exactly that difference in the basis input.

**Limits.**
- One step with the exact state for gains and caps (as in Part B), and no EF.
- Two datacenters.
- 8 late eval steps, plus window 104 at equal α only.
- Bits per value only: the latency cost of the sequential exchange is not estimated.
- The peer-dec basis uses the other message decoded at the same α in cur. A first message coded more finely would give a
  better basis, at its own cost in bits; that was not tested.

## Cap scale under error feedback

**Question.** With EF the momentum filter passes 1.2% of the error power, against 3.0% for a white error (above). So a noise cap 1/√0.4 = 1.58 × higher would keep the accumulated quantization error at the accumulated batch noise. What does a higher cap buy in bits, and what happens to the one-step and the accumulated (shadow) update error?

### Design (`scripts/capscale.py`, one job; summary `scripts/summarize_capscale.py`)

- **Replay.** As in "Three bases in detail", Part 2:
  - the in-loop module (`xdc_codec.py` from the snapshot, sha256 equal to the patch) is driven from outside;
  - state comes from decoded data, after 2 exact warm-up steps;
  - `cur` basis, windows 1000 and 450, all 122 parts, 46 replayed steps (coded steps 0–43).
- **Cap multiplier k.** It is applied to the noise cap only, from outside the module: after each gain/cap update,
  `p.cap.mul_(k)`. The step rule `min(α·rms·gbar/g_b, cap_b)` then sees k·√12·ν_b. The patch is unchanged.
- **11 configurations:**
  - α 1.414 + EF at k ∈ {1, 1.26, 1.58, 2, 2.5};
  - α 2 and α 2.83 + EF at k ∈ {1.58, 2};
  - EF with leak, ε ← μ(A + ε − Â) with μ = 0.95, at α 1.414 and k ∈ {1, 1.58}.
- **Metrics** per configuration, for all coded steps and the steady state (coded step ≥ 20):
  - bits per value, e_G, |ε|/|A|;
  - one-step and shadow e_O, each per |O| and per d_noise, and shadow/one-step;
  - filter gain |N̂ − N*|² / |c q|²;
  - bias ratio;
  - share of (part, bin) steps set by the cap, per rank bin (count and value-weighted);
  - per kind.
- **Self-tests** (the job exits non-zero on failure):
  1. k = 1, α 1.414, EF equals codec_detail's `cur:a1.4ef` bit for bit;
  2. the cap share is 0 at k = 10⁶ and 1 at k = 10⁻³;
  3. at α 2.83, k = 2.5 gives fewer bits and a larger e_G than k = 1;
  4. EF and leak telescope (Σ sent = Σ A − final residual, rel. < 10⁻³);
  5. the filter gains of EF and leak on dithered synthetic errors lie in (0.008, 0.017);
  6. all 11 configurations run.
- **Regression in the summary (C.0).** k = 1 must equal job 5649896's `cur:a1.4ef` rows (`data/detail_raw`), per file
  and per field. The window-1000 steady state there is 1.406 bits, shadow 0.578, one-step 0.717.

### Jobs (account d135, snapshot `p-aa83e8f809c2`, environment as Part B)

    A=analysis/2026-12-15-codec-basis-predictor
    export SNAP=... TRACE_DIR=... STATS_DIR=...   # as for peer_bench.py above
    export TEST=$A/scripts/capscale.py NPROC=8 WINDOWS=1000,450
    OUT=$PWD/$A/data/capscale_smoke MAX_MATRICES=2 REPLAY_STEPS=22 \
      sbatch --account=d135 --job-name=mbcscs-capscale-smoke --partition=debug --nodes=1 --time=00:20:00 --no-requeue tests/run_dion_tests.sbatch
    OUT=$PWD/$A/data/capscale_raw \
      sbatch --account=d135 --job-name=mbcscs-capscale --partition=normal --nodes=1 --time=00:40:00 --no-requeue \
      --dependency=afterok:<smoke> tests/run_dion_tests.sbatch

**Processes.** There are 8 processes: 2 windows × 4 rank slices of the 122 parts. Each GPU pairs a heavy slice of
window 1000 with a light slice of window 450.

| job | what | nodes x limit | state |
|---|---|---|---|
| 5650772 | smoke: self-tests + 2 matrices per process, 22 replayed steps (debug) | 1 x 0:20 | COMPLETED 0:02:35 (04:18–04:21, nid006555). All 6 self-tests pass: bitwise equal (722 values); cap share 0 / 1 (0.86 at k = 1); telescoping 2.6e-7 (EF) / 2.3e-7 (leak); gains 0.0123 (EF) / 0.0117 (leak). Regression against `data/detail_smoke`: 88 rows, 1672 values, all identical |
| 5650773 | full: 122 parts x 2 windows x 11 configurations, afterok 5650772 | 1 x 0:40 | COMPLETED 0:36:18 (2026-12-16 07:03–07:40, 0.61 node-h); all self-tests pass on 4 ranks, all 8 processes done (1738–2129 s) |

Logs: `logs/mbcscs-capscale-smoke-5650772.log`, `logs/mbcscs-capscale-5650773.log`. Worst case 0.33 + 0.67 = 1.0 node-h.

**Timing.**
- The smoke showed that 2 processes on one GPU give no throughput gain (77 s for a pair against 76 s back to back).
- The device mapping was therefore changed after the smoke, before the full job started (the job reads the script at
  start), to pair heavy and light slices.
- Estimated worst GPU: about 36 min of the 40. Measured: the job took 36:18, and its slowest process 2129 s.

Summary (login node):

    cd analysis/2026-12-15-codec-basis-predictor
    python3 scripts/summarize_capscale.py data/capscale_raw data/capscale_summary --ref data/detail_raw   # tables.md (C.0-C.4)
    python3 scripts/summarize_capscale.py data/capscale_smoke data/capscale_smoke_summary --ref data/detail_smoke
    python3 scripts/test_summarize_capscale.py     # fabricated-CSV test of the summarizer (passes)

### Results (job 5650773)

**Verification.**
- The job ran cleanly: all self-tests pass on 4 ranks, and all 8 processes finished (1738–2129 s each). The log has no
  errors and no warnings apart from the pynvml deprecation notice.
- C.0: k = 1, α 1.414, EF equals job 5649896's `cur:a1.4ef` in all 368 rows, all 6992 values identical.
- At k = 1 the replay's f over its 44 coded steps (bias ratio², the same definition as training's f) is 1.65 / 1.57
  at windows 1000 / 450. Training's f(50) is 1.59.

**Table C.1** (condensed; steady state, coded steps ≥ 20; cells window 1000 / 450):
- e_O columns are fractions of |O|.
- f(44) = |Σ_t dO_t|² / Σ_t |dO_t|² over all 44 coded steps.
- capped = share of (part, bin, datacenter) steps set by the cap: count (value-weighted).
- In every configuration the filter gain is 0.012 and shadow/one-step is 0.79–0.81.

| config | bits/value | e_G | \|ε\|/\|A\| | one-step e_O | shadow e_O | shadow / d_noise | f(44) | capped |
|---|---|---|---|---|---|---|---|---|
| α 1.414, k 1 (= B:1.4+EF) | 1.406 / 1.451 | 0.336 / 0.229 | 0.318 / 0.223 | 0.717 / 0.691 | 0.578 / 0.557 | 1.054 / 1.081 | 1.65 / 1.57 | 0.93 (0.92) / 0.99 (0.99) |
| α 1.414, k 1.26 | 1.293 / 1.305 | 0.410 / 0.288 | 0.388 / 0.280 | 0.836 / 0.829 | 0.672 / 0.666 | 1.226 / 1.293 | 2.22 / 2.17 | 0.83 (0.75) / 0.97 (0.95) |
| α 1.414, k 1.58 | 1.230 / 1.209 | 0.482 / 0.357 | 0.456 / 0.347 | 0.929 / 0.950 | 0.744 / 0.760 | 1.357 / 1.476 | 2.77 / 2.80 | 0.65 (0.55) / 0.92 (0.76) |
| α 1.414, k 2 | 1.182 / 1.117 | 0.634 / 0.570 | 0.600 / 0.555 | 1.037 / 1.122 | 0.828 / 0.894 | 1.510 / 1.737 | 3.53 / 3.78 | 0.21 (0.09) / 0.45 (0.15) |
| α 1.414, k 2.5 | 1.182 / 1.115 | 0.682 / 0.680 | 0.645 / 0.662 | 1.043 / 1.135 | 0.833 / 0.905 | 1.520 / 1.758 | 3.65 / 3.98 | 0.007 / 0.025 |
| α 2, k 1.58 | 1.167 / 1.187 | 0.537 / 0.370 | 0.508 / 0.360 | 0.993 / 0.975 | 0.794 / 0.780 | 1.449 / 1.514 | 2.98 / 2.90 | 0.91 (0.87) / 0.99 (0.98) |
| α 2, k 2 | 1.050 / 1.019 | 0.895 / 0.755 | 0.847 / 0.735 | 1.237 / 1.298 | 0.982 / 1.029 | 1.792 / 1.998 | 4.33 / 4.66 | 0.52 (0.27) / 0.73 (0.39) |
| α 2.83, k 1.58 | 1.152 / 1.186 | 0.562 / 0.374 | 0.532 / 0.364 | 1.013 / 0.977 | 0.809 / 0.781 | 1.477 / 1.517 | 3.05 / 2.91 | 0.99 (1.00) / 1.00 (1.00) |
| α 2.83, k 2 | 0.968 / 0.958 | 1.278 / 1.012 | 1.210 / 0.989 | 1.405 / 1.427 | 1.111 / 1.129 | 2.027 / 2.192 | 5.10 / 5.33 | 0.83 (0.60) / 0.89 (0.62) |
| leak, k 1 | 1.407 / 1.456 | 0.321 / 0.219 | 0.296 / 0.207 | 0.688 / 0.662 | 0.556 / 0.535 | 1.015 / 1.039 | 1.66 / 1.59 | 0.93 (0.92) / 0.99 (0.99) |
| leak, k 1.58 | 1.225 / 1.210 | 0.454 / 0.332 | 0.419 / 0.314 | 0.891 / 0.905 | 0.716 / 0.727 | 1.307 / 1.413 | 2.70 / 2.71 | 0.69 (0.59) / 0.93 (0.80) |

**Table C.2** Change against k = 1 (α 1.414 + EF, steady state; cells window 1000 / 450).

| config | bits/value | bits (rel.) | one-step e_O | shadow e_O | e_G | f(44) |
|---|---|---|---|---|---|---|
| k 1.26 | −0.112 / −0.146 | −8.0% / −10.1% | +16.7% / +20.0% | +16.3% / +19.5% | +22% / +25% | × 1.35 / 1.38 |
| k 1.58 | −0.176 / −0.242 | −12.5% / −16.7% | +29.6% / +37.5% | +28.7% / +36.5% | +43% / +56% | × 1.68 / 1.79 |
| k 2 | −0.223 / −0.334 | −15.9% / −23.0% | +44.6% / +62.5% | +43.3% / +60.6% | +88% / +148% | × 2.14 / 2.42 |
| k 2.5 | −0.224 / −0.337 | −15.9% / −23.2% | +45.5% / +64.3% | +44.2% / +62.6% | +103% / +196% | × 2.21 / 2.54 |
| α 2, k 1.58 | −0.239 / −0.264 | −17.0% / −18.2% | +38.6% / +41.2% | +37.5% / +40.0% | +60% / +61% | × 1.81 / 1.85 |
| α 2, k 2 | −0.355 / −0.432 | −25.3% / −29.8% | +72.6% / +87.9% | +70.0% / +84.8% | +166% / +229% | × 2.63 / 2.98 |
| α 2.83, k 1.58 | −0.254 / −0.266 | −18.1% / −18.3% | +41.3% / +41.5% | +40.1% / +40.3% | +67% / +63% | × 1.85 / 1.86 |
| α 2.83, k 2 | −0.438 / −0.493 | −31.2% / −34.0% | +96.0% / +106.6% | +92.3% / +102.7% | +280% / +341% | × 3.09 / 3.41 |
| leak, k 1 | +0.001 / +0.005 | +0.1% / +0.3% | −4.0% / −4.2% | −3.7% / −3.9% | −4.5% / −4.8% | × 1.01 / 1.02 |
| leak, k 1.58 | −0.180 / −0.241 | −12.8% / −16.6% | +24.3% / +31.1% | +24.0% / +30.6% | +35% / +45% | × 1.64 / 1.73 |

**Where the cap binds (C.3).**
- **At k = 1 the cap sets almost every step.**
  - Window 450: ≥ 99% in every bin down to 25–50%, and 96% in the bottom half.
  - Window 1000: ≥ 95% in every bin between rank 1 and the bottom half, but only 73% in rank 1 and in the bottom half.
  - So at α 1.414 the cap, not α, sets the step. α ≥ 1.4 is the same capped codec, as the 2026-12-09 rate point found.
- **Raising k releases rank 1 and the bottom half first.**
  - At k 1.58, window 1000: 52% / 31% capped, against 70–87% in the 1–25% bins.
  - At k 2: 0.3–39% (1000) and 1–60% (450).
  - At k 2.5: under 2.5% in every bin, except rank 1 at 450 (10%).
  - Above k ≈ 2, α sets the steps, and the bits stop falling. e_G still rises from k 2 to k 2.5 (+0.05 / +0.11 of
    |G|), through the top bins.
- **A larger α puts the cap back in charge.** α 2.83 at k 1.58 is capped in 95–100% of every bin, and its bits are
  within 0.015 / 0.001 of α 2's.

**The size of the error, not the filter, changes.**
- The filter treats the error the same in every configuration: gain 0.012, shadow/one-step 0.79–0.81. So a larger
  cap gives a proportionally larger accumulated error.
- Across steps, however, the error becomes more coherent. f(44) rises with the error: × 1.68 / 1.79 at k 1.58,
  × 3.1 / 3.4 at α 2.83, k 2.
- One candidate for this is NS's systematic shrink along O. It grows ∝ e_O², faster than the random part. It was not
  tested.

**Leak (μ = 0.95 on the EF residual).**
- At k = 1 it lowers every error by about 4%: shadow −3.7% / −3.9%, one-step −4.0% / −4.2%, e_G −4.5% / −4.8%. It
  costs +0.001 / +0.005 bits.
- At k = 1.58 it lands at the same bits as EF (−0.180 against −0.176, −0.241 against −0.242). There its shadow error
  is 3.8% / 4.3% lower (+24% / +31% instead of +29% / +37%).
- **Caveat on the mechanism.** The filter accounts for only part of the drop:
  - The filter theory gives −2.2% for the N error (power gain 0.0118 against 0.0123).
  - The message-error power (1 + μ²)/2 gives −2.5% for e_G.
  - The rest comes from the noise estimate. The replay's leak mode keeps the module's EF correction of the noise
    estimate: D = (Â − B̂)/2 is corrected by the current and the previous step's dither variance
    (`dvar += prev_st2 / 48`). With a leak only μ² of the previous one is still in D. So ν² is under-estimated, and
    where the cap binds the cap comes out lower, by 1 − (1 + 0.049 k²)^(−1/2): 2.3% at k = 1 and 5.6% at k = 1.58
    (derived, not measured).
  - e_G's −4.5% / −4.8% matches the product 0.977 × 0.975 = 0.953.
  - The bits barely rise because the leak also shrinks the residual that is sent (|ε|/|A| −7%).
- The comparison at equal bits (−4% at k 1.58) is what the replay measured. A leak with a corrected noise estimate
  (previous dither variance × μ²) was not run.
- **What a leak changes in principle.**
  - With EF the message error is E_t = q_t − q_{t−1} (q = the quantizer's own error). Σ_t E_t telescopes to −q_T:
    every quantization error is re-sent once, and nothing is lost.
  - With the leak, E_t = q_t − μ q_{t−1}. Its DC gain is 1 − μ = 0.05 instead of 0: 5% of every step's quantization
    error is never re-sent, so the message errors no longer telescope to zero.
  - For independent dithered errors the lost part grows like 0.05 √T σ_q. A systematic part leaks through at 5%
    permanently.
  - So the leak needs an in-loop check (and the corrected noise estimate) before use.

**Exchange rate (bits per unit of ln shadow e_O).**
- **Raising the cap from k = 1:**
  - 0.75 / 0.82 at k 1.26, 0.70 / 0.78 at k 1.58, 0.62 / 0.71 at k 2;
  - step by step it falls, from 0.75–0.82 (k 1 → 1.26) to 0.45–0.57 (k 1.58 → 2);
  - the leak at k 1.58 gives 0.85 / 0.90.
- **Along α at fixed k** (possible only once the cap is raised): 0.66–0.97.
- **Training's rate point** (a conversion, not a measurement): B:0.7+EF 1.644 bits / shadow 0.482 against B:1.4+EF
  1.417 / 0.571 gives 1.34.
  - That is at 1.42–1.64 bits. The cap moves are at 1.0–1.4 bits.
  - Every quantizer's bits-per-ln-error slope falls toward low rates (the high-rate limit is 1/ln 2 = 1.44). So most
    of the contrast between 1.34 and 0.70 comes from the rate point, not the knob.
- **At equal bits α and the cap trade alike, and combining them is slightly better.** At window 1000, α 2 + k 1.58
  has fewer bits and a lower error than α 1.414 + k 2: 1.167 bits / 0.794 against 1.182 / 0.828.
- Below about 1.4 bits the cap has to be raised first, because α alone cannot go there. After that, α works again.

**Loss estimate (a model estimate, not a measurement).**
- **The model.** The two-term fit of the in-loop gaps in `analysis/2026-12-09-xdc-gradient-codec/README.md`
  ("B:0.7+EF 5604116: rate point" and the section before it): g∞ = a·X + b·Y, with X = e_O,shadow²·f and
  Y = e_O,1-step².
  - a = 0.0025 and b = 0.0039 are fitted to B:0.35 and B:1.4+EF.
  - B:1.4+EF has X = 0.82 and Y = 0.50, which gives g∞ ≈ +0.004.
- **The scaling.** Here X and Y are scaled with the replay's error ratios against k = 1, each window against its own
  k = 1.
- **Three variants:**
  - "b, f fixed": f unchanged, as assumed in the brief;
  - "b, f scaled": f × the replay's f(44) ratio. The replay's f(44) at k = 1 reproduces training's f(50); whether
    training's f(499) = 2.51 scales the same way is not known;
  - "c": model c of that README, a·X + a constant EF floor (a = 0.0026, floor 0.0018), with f fixed. It fits the
    three in-loop runs as well as b.
- **Check on B:0.7+EF.** With its measured X = 0.53 and Y = 0.36, the b coefficients give +0.0027, against
  +0.0029–0.0033 measured. The 2× miss recorded for B:0.7+EF was the prediction made before the run (+0.001–0.0015),
  which assumed ≈ 1.8 bits and much smaller errors. The three runs cannot rank b against c, and they do not test how f
  grows.

| k (α 1.414 + EF) | window | bits saved | g∞, b, f fixed | g∞, b, f scaled | g∞, c |
|---|---|---|---|---|---|
| 1 | both | 0 | +0.0040 | +0.0040 | +0.0039 |
| 1.26 | 1000 | 0.112 (8.0%) | +0.0054 | +0.0064 | +0.0047 |
| 1.26 | 450 | 0.146 (10.1%) | +0.0057 | +0.0069 | +0.0048 |
| 1.58 | 1000 | 0.176 (12.5%) | +0.0067 | +0.0090 | +0.0053 |
| 1.58 | 450 | 0.242 (16.7%) | +0.0075 | +0.0105 | +0.0058 |
| 2 | 1000 | 0.223 (15.9%) | +0.0083 | +0.0131 | +0.0062 |
| 2 | 450 | 0.334 (23.0%) | +0.0104 | +0.0179 | +0.0073 |

- **At k 1.58 the models add** +0.0014–0.0019 (c), +0.0027–0.0035 (b, f fixed) or +0.0050–0.0065 (b, f scaled) to
  B:1.4+EF's +0.004.
- **In steps.** That README puts +0.004 at ≈ 8 steps at step 1000. On that conversion the extra cost is ≈ 3–4, 5–7 or
  10–13 steps.
- **For comparison, the other direction:** B:0.7+EF paid 16% more bits for −0.0007 ± 0.001 in validation.
- The leak at k 1.58 gives +0.0062 / +0.0068 (b, f fixed).

### Verdict

- **What a filter-aware cap buys.** Raising the noise cap by 1/√0.4 = 1.58 lowers the rate by 12–17%: from
  1.41 / 1.45 to 1.23 / 1.21 bits per value (windows 1000 / 450).
- **What it costs.**
  - The filter does not absorb the larger steps. Its gain stays 0.012, so the update error grows by about as much as
    the steps do: one-step and accumulated error alike +29% / +37%.
  - The error also becomes more coherent across steps.
- **The loss cost is not known.**
  - The two-term model puts it at +0.0014 to +0.0065 on top of B:1.4+EF's +0.004. The spread comes from the model and
    from f, not from the replay.
  - The replay settles the bits and the update errors. Only an in-loop run can settle the loss: k 1.58, α 1.414 + EF,
    against B:1.4+EF, judged after ≥ 400–500 coded steps as in the 2026-12-09 recommendation.
- **To go below about 1.4 bits**, raise the cap together with α rather than the cap alone (α 2 + k 1.58).
- **The leak** gives about 4% lower errors at equal bits in the replay. Part of that comes with a noise estimate that
  needs correcting, and the leak gives up EF's exact telescoping. It needs an in-loop check before use.

## Files

- `scripts/nhat_frobenius.py`: Part A (numpy; login node). Output `data/partA_tables.md`, `data/partA_{blocks,kinds,steps,windows}.csv`.
- `scripts/basis_bench.py`: Part B bench (torch; job), with its self-test. Output `data/raw/{curves,basis,energy}_e<window>_p<proc>.csv`
  (smoke: `data/smoke/`).
- `scripts/summarize_basis.py`: Part B summary (stdlib; imports the bench's `bits_at`). Output `data/summary/tables.md`
  (all tables per window, B.0-B.6), `energy.md` (full 8 x 8 matrices), `codec.csv`, `basis.csv`; smoke: `data/smoke_summary/`.
- `scripts/readme_tables.py`: the condensed per-window tables above, `data/summary/condensed.md`.
- `scripts/test_summarize.py`: fabricated-CSV test of the summarizer (regression match, pooling, sections).
- `scripts/codec_detail.py`: "Three bases in detail" (torch; job): Part 1 inside the codec, Part 2 replay with the in-loop
  module, self-tests. Output `data/detail_raw/{inside_tot,inside_cross}_e<window>_p<proc>.csv` and
  `{replay_steps,replay_signal,replay_kinds}_w<window>_p<proc>.csv` (smoke: `data/detail_smoke/`).
- `scripts/summarize_detail.py`: its summary (stdlib). Output `data/detail_summary/tables.md` (P1.0-P1.5, P2.1-P2.5) and
  `replay_traj.csv`; `scripts/test_summarize_detail.py`: fabricated-CSV test of it.
- `scripts/peer_bench.py`: "Basis from the other datacenter's message" (torch; job), with its self-test. Output
  `data/peer_raw/{curves,basis,energy}_e<window>_p<proc>.csv` (smoke: `data/peer_smoke/`).
- `scripts/summarize_peer.py`: its summary (stdlib). Output `data/peer_summary/tables.md` (P.0-P.6), `codec.csv`,
  `basis.csv`; `scripts/test_summarize_peer.py`: fabricated-CSV test of it.
- `scripts/readme_detail_tables.py`: the condensed tables D.1-D.7 of "Three bases in detail" from `data/detail_raw`,
  `data/detail_summary/readme_tables.md`.
- `scripts/capscale.py`: "Cap scale under error feedback" (torch; job), with its self-tests; imports `codec_detail.py`.
  Output `data/capscale_raw/{capscale_steps,capscale_kinds}_w<window>_p<slice>.csv` (smoke: `data/capscale_smoke/`).
- `scripts/summarize_capscale.py`: its summary (stdlib). Output `data/capscale_summary/tables.md` (C.0-C.4; smoke:
  `data/capscale_smoke_summary/`); `scripts/test_summarize_capscale.py`: fabricated-CSV test of it.
