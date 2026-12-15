# Noise/signal ratio and step-to-step consistency of the gradient along training (2026-12-14)

WORKLOG §26. Question (user): along the training steps, (1) the gradient noise-to-signal ratio and (2) the
consistency of the signal and of the whole minibatch gradient. Context: the river-valley picture of Wen et al. 2024
(arXiv 2410.05192). There, SGD noise drives the iterate to oscillate across sharp "hill" directions (loss gap ∝ ησ²)
while it progresses along a flat, consistent "river". The Muon monitor instead shows deterministic hops (uphill ≈ 1,
rank-1 after/before ≈ −1) where hη/σ ≳ 10.

## Data (found, no training job)

| source | what | steps | used for |
|---|---|---|---|
| 5553596 full GRADSTAT (`…-gradstat-gdp2-max2000/logs/gradstat`) | per step and Muon matrix (101): ⟨a,b⟩, \|a\|², \|b\|², \|G\|², \|M\|², ⟨G,M⟩, ⟨G_t,G_{t−k}⟩ k = 1, 2, 4, 8 | 1–2,000, GBS 512 | time series (§1–3) |
| 5564347 full GRADSTAT (`…-max2400`) | same | 2,001–2,400 | time series |
| batch dial 5586057 (GBS 16), 5586058 (GBS 64), full GRADSTAT | same | 1–1,000 | noise vs consistency (§3) |
| traces 5553596 (`$MBCSCS_CAP/traces/…-max2000`) | both datacenters' own gradients a, b of every Muon matrix, momentum at window edges | 60–107, 450–497, 1,000–1,047, 1,900–1,947 | lags to 20, slow component, rank bins (§4–5) |
| traces 5564347 (`…-max2400`), smoke 5553358 (`…-max30-smoke`) | same | 2,380–2,395; 6–10, 20–23 | same |
| 9B 5604231 / 5604242, 35B 5591051 / 5591052 norm-only (`noise-README` tables) | \|a\|², \|G\|² only (no cross-step products) | 9B 501–520, 1,001–1,020; 35B 1,001–1,012, 1,501–1,512 | r only (§6) |
| 9B 5633937 / 5633940, `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8` | \|a\|², \|G\|², \|M\|², ⟨G,M⟩, ⟨G_t,G_{t−k}⟩ k = 1, 2, 4, 8 per whole Muon matrix | 501–524, 1,001–1,024 | consistency (§9) |

5591050 (0.8B, `GRADSTAT=both`, 1,001–1,020) only validated the norm recorder against the full one; it is not
needed here. The 0.8B data above are the full recorder. The schedule of all 0.8B runs: LR = 6e-7·step to 3e-4 at
step 500, then constant (cosine over 99,958 steps), GBS 512 (batch dial: 16 / 64, same LR).
The per-bin runs of §25 (`analysis/2026-12-14-perbin-snr/`) have not produced data: 5630448 FAILED at its setup
check ("measured matrices 0.0 != Muon matrices per instance 0.0"), so 5630449 / 5630450 never start
(DependencyNeverSatisfied). Hook: their `perbin_summary.py` outputs (per-bin SNR, step response d, ρ) can be set
beside table 5 when they exist.

## Estimators

a, b = the two datacenters' half-batch gradients (B/2 sequences each), G = (a+b)/2 the reduced gradient, d = (a−b)/2
(pure noise, the same covariance as G's noise), g = the true gradient, M = Muon's EMA momentum before the step.
All values are ratios of sums over the matrices of a kind and the steps of a block (as the noise README's B_simple).

- |g|² ≈ ⟨a,b⟩ (independent halves), tr Σ/B = |d|² = |a−b|²/4; **r = tr Σ/(B|g|²) = B_simple/B**, noise share =
  r/(1+r), cos(G,g) = 1/√(1+r). Identity check: ⟨a,b⟩ + |d|² = |G|² exactly (`closure` column = 0).
- **whole lag-k** = ⟨G_t, G_{t+k}⟩ / (|G_t||G_{t+k}|).
- **signal lag-k** = ⟨G_t, G_{t+k}⟩ / √(⟨a,b⟩_t ⟨a,b⟩_{t+k}). The batches of different steps are independent, so
  the noise of step t+k is fresh and drops out. The noise of step t does not: it moved the weights and so g_{t+k}.
  The estimator therefore measures ⟨G_t, g_{t+k}⟩/(|g_t||g_{t+k}|): the signal autocorrelation **plus the true
  gradient's response to step t's noise kick**. For SGD on a quadratic hill in its stationary state this
  response makes it exactly −1 for any ηh (G_{t+1}'s mean = g_t − ηhG_t). For Muon the noise enters the step only
  through N (9.75% weight) and the orthogonalisation, and the GBS-16 run shows it is weak: there, with 70–85% noise,
  signal lag-1 is −0.1 … −0.4, not −1 (§3). The traces add a **placebo** ⟨d_t, G_{t+k}⟩/√(…). d_t is independent of
  the update, so the placebo has mean 0, and its size is the estimator's scatter.
- **momentum**: cos(G_t, M_{t−1}), cos(g_t, M_{t−1}) = ⟨G,M⟩/√(⟨a,b⟩|M|²). M_{t−1} does not contain step t's noise.
- **river / hill / rest** (shares of |g|²): model g_t = river (same sign at lags 1 and 2) + hill (alternates every
  step) + rest (decorrelates within a step). Then signal lag-1 = R − H and lag-2 = R + H, so **river = (sl₁+sl₂)/2,
  hill = (sl₂−sl₁)/2, rest = 1 − sl₂**. The same split of |G|² from the whole lags (rest then includes the noise).
  If the alternation's amplitude decorrelates within two steps, part of it lands in "rest" and river comes out
  slightly negative. The traces therefore add a lag profile cleaned of the alternation:
  smooth_k = (sl_{k−1}+2sl_k+sl_{k+1})/4, alt_k = (−1)^k(−sl_{k−1}+2sl_k−sl_{k+1})/4. They also add the slow
  component ḡ = mean of g over ±K steps: slow share = |ḡ|²/|g|² (unbiased: off-diagonal pairs ⟨G_s,G_s'⟩, diagonal
  ⟨a_s,b_s⟩). For river R, period-2 hill H and rest W this is R + H/(2K+1)² + W/(2K+1).
- **rank bins** (traces): basis = SVD of N_{t−1} = μM_{t−1} + (1−μ)c·G_{t−1}, whose orthogonalisation was the update
  of step t−1 (the monitor's basis and bins: rank 1, to 1, 2, 5, 10, 25, 50, 100%). Per bin, sums over its directions
  of c_i(x) = u_iᵀxv_i for x = G_s, d_s (s = t−1 … t+20). N_{t−1} holds no noise of steps ≥ t, so r, lags and placebo
  at s ≥ t are free of selection bias. "uphill" = share with c_i(G_t) < 0 (the step of t−1 went uphill along
  u_iv_iᵀ). "flip" = share with c_i(G_t)c_i(G_{t+1}) < 0. after/before = Σc(G_t)c(G_{t−1})/Σc(G_{t−1})² (biased:
  G_{t−1} is in N_{t−1}). **2/√r** = the hη/σ that a clean period-2 hop (gradient amplitude hcη/2, c ≈ 1) with this
  r would have. It is inferred, and comparable to the toy's ρ ≈ 10 for a clean hop.

## 1. Whole model, 0.8B GBS 512 (5553596, 5564347; `data/gradstat_tables.md`)

Per block (s.e. of signal lag-1 from the per-step scatter: ±0.003 or less from step 200, ±0.01 at 61–150).

| steps | LR | r | noise share | cos(G,g) | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 | cos(G,M) / cos(g,M) | river / hill / rest (of \|g\|²) | river / hill / rest (of \|G\|²) |
|---|---|---|---|---|---|---|---|---|---|
| 2–5 | 2e-6 | 1.78 | 0.64 | 0.60 | .36 / .36 / .34 / – | .99 / 1.00 / .98 / – | .43 / .71 | .99 / .00 / .00 | .36 / .00 / .64 |
| 6–10 | 5e-6 | 2.20 | 0.69 | 0.56 | .29 / .26 / .21 / .13 | .93 / .81 / .62 / .39 | .34 / .61 | .87 / −.06 / .19 | .28 / −.02 / .74 |
| 11–20 | 1e-5 | 3.11 | 0.76 | 0.49 | .20 / .20 / .16 / .13 | .79 / .81 / .67 / .50 | .31 / .64 | .80 / .01 / .19 | .20 / .00 / .80 |
| 31–40 | 2e-5 | 0.126 | 0.11 | 0.94 | .87 / .86 / .80 / .67 | .99 / .98 / .93 / .83 | .79 / .84 | .98 / −.01 / .02 | .86 / −.01 / .14 |
| 41–50 | 3e-5 | 0.103 | 0.09 | 0.95 | .84 / .80 / .60 / .30 | .92 / .88 / .66 / .33 | .37 / .39 | .90 / −.02 / .12 | .82 / −.02 / .20 |
| 51–60 | 3e-5 | 0.110 | 0.10 | 0.95 | −.09 / .67 / .35 / .01 | −.10 / .76 / .40 / .01 | .00 / .00 | .33 / .43 / .24 | .29 / .38 / .33 |
| 61–70 | 4e-5 | 0.032 | 0.03 | 0.98 | −.78 / .83 / .69 / .40 | −.81 / .86 / .71 / .43 | −.04 / −.04 | .03 / .83 / .14 | .02 / .80 / .17 |
| 81–100 | 5e-5 | 0.018 | 0.02 | 0.99 | −.79 / .69 / .32 / .01 | −.80 / .70 / .33 / .01 | .03 / .03 | −.05 / .75 / .30 | −.05 / .74 / .31 |
| 151–200 | 1e-4 | 0.064 | 0.06 | 0.97 | −.79 / .57 / .11 / −.02 | −.84 / .61 / .11 / −.02 | −.28 / −.29 | −.12 / .72 / .39 | −.11 / .68 / .43 |
| 301–400 | 2e-4 | 0.050 | 0.05 | 0.98 | −.80 / .56 / .09 / −.01 | −.84 / .58 / .09 / −.01 | −.46 / −.47 | −.13 / .71 / .42 | −.12 / .68 / .44 |
| 401–500 | 3e-4 | 0.054 | 0.05 | 0.97 | −.79 / .56 / .12 / .01 | −.84 / .59 / .13 / .01 | −.48 / −.49 | −.12 / .71 / .41 | −.12 / .68 / .44 |
| 501–600 | 3e-4 | 0.070 | 0.07 | 0.97 | −.78 / .58 / .18 / −.02 | −.83 / .62 / .19 / −.02 | −.47 / −.48 | −.11 / .73 / .38 | −.10 / .68 / .42 |
| 701–800 | 3e-4 | 0.103 | 0.09 | 0.95 | −.80 / .67 / .32 / .01 | −.88 / .74 / .35 / .02 | −.44 / −.46 | −.07 / .81 / .26 | −.06 / .73 / .33 |
| 901–1000 | 3e-4 | 0.129 | 0.11 | 0.94 | −.80 / .68 / .39 / .02 | −.90 / .77 / .44 / .02 | −.44 / −.47 | −.07 / .83 / .23 | −.06 / .74 / .32 |
| 1201–1300 | 3e-4 | 0.142 | 0.12 | 0.94 | −.80 / .69 / .43 / .04 | −.91 / .79 / .49 / .05 | −.43 / −.46 | −.06 / .85 / .21 | −.05 / .75 / .31 |
| 1501–1600 | 3e-4 | 0.138 | 0.12 | 0.94 | −.81 / .71 / .46 / .08 | −.92 / .81 / .52 / .09 | −.44 / −.47 | −.06 / .86 / .19 | −.05 / .76 / .29 |
| 1901–2000 | 3e-4 | 0.135 | 0.12 | 0.94 | −.81 / .71 / .48 / .10 | −.92 / .81 / .55 / .11 | −.45 / −.48 | −.05 / .87 / .19 | −.05 / .76 / .29 |
| 2301–2400 | 3e-4 | 0.131 | 0.12 | 0.94 | −.81 / .72 / .48 / .10 | −.92 / .81 / .55 / .11 | −.46 / −.49 | −.05 / .86 / .19 | −.05 / .76 / .28 |

Per step around the flip (whole model): whole lag-1 +0.85 (step 48), +0.59 (52), +0.11 (56), −0.11 (57), −0.35
(58), −0.71 (60), −0.80 (65); signal lag-2 stays at +0.64 … +0.90; cos(g, M) 0.70 (40) → 0.10 (48) → 0.00 (50) →
−0.03 … −0.06 (60–80). Cross-checks: r(1,901–2,000) = 0.135 = the noise table's 0.1352; whole lag-1 −0.80 at
1,001–1,100 = REPORT_OVERSHOOT's −0.79; onset at step 57 as reported there.

**Reading.**
- *Before the flip (steps ≤ 50):* the signal is consistent: signal lag-1 0.92–0.99, river 0.8–1.0, hill 0. In steps
  2–20 it is noise-dominated (r 1.8–3.1, cos(G,g) ≈ 0.5–0.6), so the whole gradient's lag-1 is only 0.2–0.36. The
  minibatch gradient fluctuates around a fixed direction: a pure river with noise.
- *The flip (51–60) is abrupt:* within ~8 steps the signal goes from river to hill (lag-1 +0.6 → −0.7) at a nearly
  constant r ≈ 0.1. The alternating component is signal, not noise: from step 61 the noise share is 0.02–0.05 while
  0.68–0.80 of |G|² alternates.
- *Warmup after the flip (61–500):* r stays 0.02–0.06. The hill share does not grow: it is 0.83 at 61–70 and
  settles at 0.70–0.72 at 150–500, with ~0.4 "rest" (the alternation decorrelates faster: lag 4 falls from 0.7 to
  0.1). cos(g, M) turns from 0 to −0.47 by step 300. The EMA momentum's inner product with the new gradient is
  dominated by the alternating part (its last sign is the previous step's), so this is the hop seen through M.
- *Constant LR (500–2,400):* the noise share grows from 0.05 to 0.12 (r 0.054 → 0.13–0.14; flat after ~1,100). The
  hill share grows too: 0.71 → 0.87 of |g|², 0.68 → 0.76 of |G|². The alternation also becomes more persistent
  (signal lag 4: 0.13 → 0.55; lag 8: 0.01 → 0.11), so the hop directions live longer. The river is not visible at
  lags ≤ 8 in the whole vector: river ≤ 0 within the bias noted above (−0.05 … −0.13).

## 2. Per kind, 0.8B GBS 512

r (noise/signal), whole lag-1, signal lag-1, hill share of |g|² (full tables: `data/gradstat_tables.md`; QKV unsplit
in the GRADSTAT).

| steps | qty | attn qkv | attn proj | gdn in | gdn out | fc1 | fc2 | mtp |
|---|---|---|---|---|---|---|---|---|
| 31–40 | r | .005 | .005 | 1.11 | 1.75 | .128 | .114 | .002 |
| | whole / signal lag-1 | .99 / .99 | .99 / .99 | .44 / .97 | .33 / .97 | .87 / .99 | .88 / .99 | 1.00 / 1.00 |
| 61–70 | r | .012 | .010 | .054 | .116 | .031 | .029 | .001 |
| | whole / signal lag-1, hill | −.85 / −.86, .85 | −.87 / −.88, .87 | −.78 / −.83, .86 | −.67 / −.75, .80 | −.80 / −.83, .84 | −.81 / −.83, .84 | .99 / .99, .00 |
| 401–500 | r | .019 | .020 | .095 | .087 | .102 | .053 | .027 |
| | whole / signal lag-1, hill | −.86 / −.88, .77 | −.83 / −.84, .72 | −.71 / −.78, .63 | −.67 / −.73, .61 | −.76 / −.83, .71 | −.82 / −.86, .74 | −.84 / −.86, .76 |
| 901–1000 | r | .046 | .064 | .136 | .190 | .324 | .192 | .076 |
| | whole / signal lag-1, hill | −.90 / −.94, .88 | −.86 / −.92, .84 | −.79 / −.89, .82 | −.63 / −.75, .67 | −.66 / −.87, .82 | −.76 / −.91, .84 | −.86 / −.92, .88 |
| 1901–2000 | r | .063 | .079 | .123 | .144 | .299 | .195 | .080 |
| | whole / signal lag-1, hill | −.88 / −.94, .88 | −.85 / −.92, .86 | −.82 / −.92, .87 | −.80 / −.91, .85 | −.68 / −.89, .84 | −.77 / −.92, .87 | −.86 / −.93, .91 |

All kinds flip together at step ~60 except the MTP layer, which stays a river (lag-1 +0.98) to step ~150 and flips at
151–200. At constant LR the noise grows most in the MLP (fc1 r 0.10 → 0.32). The MLP's whole lag-1 is therefore the
weakest (−0.66 … −0.68) while its signal still alternates (−0.87 … −0.89). The signal hill share converges to
0.84–0.91 in every kind.

## 3. Batch dial: the same schedule at GBS 16 / 64 / 512 (whole model)

| steps | GBS | r | whole lag-1 | signal lag-1 (± s.e.) | signal lag-2 | hill | rest |
|---|---|---|---|---|---|---|---|
| 31–40 | 16 / 64 / 512 | 7.3 / 1.38 / .126 | .11 / .39 / .87 | .94±.03 / .95±.01 / .99 | .80 / .93 / .98 | −.07 / −.01 / −.01 | .20 / .07 / .02 |
| 61–70 | 16 / 64 / 512 | .88 / .45 / .032 | .16 / −.16 / −.78 | .31±.49 / −.23±.07 / −.81±.01 | .03 / .26 / .86 | −.14 / .24 / .83 | .97 / .74 / .14 |
| 201–300 | 16 / 64 / 512 | 3.3 / .62 / .057 | −.09 / −.44 / −.79 | −.37±.05 / −.71±.01 / −.83 | .19 / .49 / .57 | .28 / .60 / .70 | .81 / .51 / .43 |
| 401–500 | 16 / 64 / 512 | 4.2 / .35 / .054 | −.08 / −.59 / −.79 | −.39±.03 / −.79±.01 / −.84 | .16 / .58 / .59 | .28 / .68 / .71 | .84 / .42 / .41 |
| 601–700 | 16 / 64 / 512 | 2.4 / .54 / .092 | −.06 / −.49 / −.77 | −.20±.03 / −.75±.01 / −.85 | .03 / .55 / .67 | .12 / .65 / .76 | .97 / .45 / .33 |
| 901–1000 | 16 / 64 / 512 | 3.0 / .95 / .129 | .01 / −.34 / −.80 | .04±.07 / −.67±.01 / −.90 | −.06 / .41 / .77 | −.05 / .54 / .83 | 1.06 / .59 / .23 |

Before the flip the signal is the same river at every batch size (signal lag-1 0.94–0.99), only the noise differs.
After it, the alternating part of the signal scales with the batch. At GBS 512 r ≤ 0.13 and hill 0.7–0.87. At GBS 64
r 0.35–0.95 and hill 0.54–0.68, falling as r grows at constant LR. At GBS 16 r 2.4–4.2, hill ≤ 0.28 and 0 by step
900: the signal decorrelates within a step (rest 0.8–1.06), and the minibatch gradient has no step-to-step structure
(whole lag-1 −0.09 … +0.01). The hop dissolves into noise where r is large, as the front does (noise README: the front
follows B_noise/B). Signal lag-1 at GBS 16 is far from −1, so the noise-kick response, which would push it to −1 in
an SGD hill, is weak for Muon.

## 4. Traces: lags to 20 and the slow component (job 5631716)

**Whole model (traces)**

| window | r | whole lag 1 / 2 / 5 / 10 / 20 | signal lag 1 / 2 / 5 / 10 / 20 | placebo 1 / 2 / 5 | slow share ±2 / ±5 | cos(G,M) / cos(g,M) |
|---|---|---|---|---|---|---|
| 6-10 | 2.195 | 0.28 / 0.24 /  /  /  | 0.92 / 0.79 /  /  /  | 0.01 / 0.02 /  | 0.86 /  | 0.34 / 0.61 |
| 20-23 | 1.419 | 0.38 / 0.39 /  /  /  | 0.86 / 0.94 /  /  /  | 0.01 / 0.01 /  |  /  | 0.47 / 0.73 |
| 60-107 | 0.022 | -0.80 / 0.75 / -0.20 / -0.05 / 0.12 | -0.82 / 0.76 / -0.21 / -0.05 / 0.13 | -0.00 / 0.00 / 0.00 | 0.07 / 0.04 | 0.00 / 0.00 |
| 450-497 | 0.055 | -0.79 / 0.56 / -0.04 / 0.02 / -0.00 | -0.83 / 0.59 / -0.04 / 0.02 / -0.00 | 0.00 / -0.00 / 0.00 | 0.03 / 0.01 | -0.48 / -0.50 |
| 1000-1047 | 0.135 | -0.79 / 0.68 / -0.29 / 0.01 / 0.06 | -0.90 / 0.77 / -0.33 / 0.01 / 0.07 | -0.00 / -0.00 / -0.00 | 0.03 / 0.01 | -0.44 / -0.47 |
| 1900-1947 | 0.134 | -0.81 / 0.71 / -0.37 / 0.05 / 0.07 | -0.92 / 0.81 / -0.42 / 0.06 / 0.08 | -0.00 / 0.00 / -0.00 | 0.03 / 0.00 | -0.45 / -0.48 |
| 2380-2395 | 0.129 | -0.81 / 0.71 / -0.32 / -0.01 /  | -0.92 / 0.80 / -0.36 / -0.02 /  | -0.00 / 0.00 / 0.00 | 0.03 / 0.00 | -0.47 / -0.49 |

Replay of the momentum against the saved one: relative error 4e-4 to 7e-3 in all 28 (window, rank) pairs. Whole-model
r, lags 1–2 and cos(g,M) agree with the GRADSTAT blocks of §1 (60–107: r 0.022 vs 0.018–0.034; lag-1 −0.80 vs
−0.78 … −0.79). The **placebo** ⟨d_t, G_{t+k}⟩ is ≤ 0.02 everywhere, so the estimator's own scatter is negligible.

**Reading.** Beyond lag 2 the whole signal's alternation decays: lag 5 is −0.2 … −0.42 and lags 10–20 are about 0
(≤ 0.13). The **slow component** (mean of g over ±5 steps) holds 0.86 of |g|² at steps 6–10 (all river), 0.04 at
60–107, 0.01 at 450–497 and 0.00–0.01 at constant LR. After step ~450, at most ~1% of the whole gradient's signal
persists with the same sign over 11 steps. The river is not visible in the whole vector. Section 5 shows where it
is.

## 5. Traces: hop directions vs the rest (rank bins of N_{t−1})

Basis = the SVD of N_{t−1} (the update of step t−1); "diag" = all its rank-1 directions u_iv_iᵀ (the span of
Muon's update); "offdiag" = the rest of the matrix (rotations of the singular vectors). Windows of 48 steps are split
in halves where it matters (60–83 / 84–107). The halves of the later windows agree within 0.01–0.05, except the
deep bins' r and persistence, which keep rising inside the window (r of 50–100%: 0.67 at 1,900–1,923, 0.79 at
1,924–1,947; `data/trace_tables.md`). All kinds pooled; per kind in `data/readme_tables.md`.

**Share of the signal energy \|g\|² along the bin's rank-1 directions u_iv_iᵀ**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 0.332 | 0.141 | 0.011 | 0.014 | 0.015 | 0.022 | 0.010 | 0.004 | 0.548 | 0.452 |
| 20-23 | 0.641 | 0.090 | 0.007 | 0.005 | 0.003 | 0.004 | 0.003 | 0.002 | 0.754 | 0.246 |
| 60-83 | 0.455 | 0.020 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.475 | 0.525 |
| 84-107 | 0.576 | 0.051 | 0.004 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.632 | 0.368 |
| 450-497 | 0.584 | 0.079 | 0.009 | 0.005 | 0.001 | 0.001 | 0.000 | 0.000 | 0.679 | 0.321 |
| 1000-1047 | 0.680 | 0.060 | 0.003 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.746 | 0.254 |
| 1900-1947 | 0.712 | 0.033 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.747 | 0.253 |
| 2380-2395 | 0.710 | 0.026 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.738 | 0.263 |

**Noise/signal r per bin**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 0.000 | 0.001 | 0.007 | 0.014 | 0.017 | 0.018 | 0.030 | 0.097 | 0.003 | 4.972 |
| 20-23 | 0.000 | 0.001 | 0.006 | 0.008 | 0.014 | 0.022 | 0.036 | 0.093 | 0.001 | 3.802 |
| 60-83 | 0.001 | 0.004 | 0.014 | 0.022 | 0.018 | 0.017 | 0.026 | 0.065 | 0.001 | 0.044 |
| 84-107 | 0.000 | 0.002 | 0.004 | 0.005 | 0.012 | 0.032 | 0.091 | 0.257 | 0.000 | 0.050 |
| 450-497 | 0.001 | 0.001 | 0.002 | 0.002 | 0.005 | 0.009 | 0.019 | 0.047 | 0.001 | 0.168 |
| 1000-1047 | 0.003 | 0.002 | 0.005 | 0.009 | 0.021 | 0.049 | 0.127 | 0.379 | 0.003 | 0.524 |
| 1900-1947 | 0.001 | 0.002 | 0.008 | 0.015 | 0.035 | 0.087 | 0.231 | 0.725 | 0.001 | 0.530 |
| 2380-2395 | 0.001 | 0.003 | 0.008 | 0.016 | 0.040 | 0.102 | 0.269 | 0.845 | 0.001 | 0.488 |

**Uphill share (the monitor's quantity, two-sided)**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 |  |  |
| 20-23 | 0.01 | 0.00 | 0.00 | 0.01 | 0.02 | 0.02 | 0.01 | 0.02 |  |  |
| 60-83 | 0.85 | 0.64 | 0.46 | 0.25 | 0.10 | 0.04 | 0.02 | 0.03 |  |  |
| 84-107 | 0.92 | 0.90 | 0.86 | 0.75 | 0.53 | 0.30 | 0.17 | 0.13 |  |  |
| 450-497 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.95 | 0.84 |  |  |
| 1000-1047 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.90 | 0.77 |  |  |
| 1900-1947 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.95 | 0.88 | 0.74 |  |  |
| 2380-2395 | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 | 0.94 | 0.87 | 0.73 |  |  |

**Signal lag-1 cosine**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 1.00 | 1.00 | 0.94 | 0.90 | 0.92 | 0.96 | 0.99 | 0.99 | 0.98 | 0.88 |
| 20-23 | 1.00 | 1.00 | 0.98 | 0.99 | 0.97 | 0.96 | 0.97 | 0.98 | 1.00 | 0.42 |
| 60-83 | -0.89 | -0.86 | -0.52 | 0.02 | 0.63 | 0.86 | 0.92 | 0.92 | -0.89 | -0.82 |
| 84-107 | -0.79 | -0.93 | -0.92 | -0.87 | -0.75 | -0.43 | -0.06 | 0.17 | -0.80 | -0.81 |
| 450-497 | -0.97 | -0.97 | -0.98 | -0.98 | -0.98 | -0.97 | -0.95 | -0.93 | -0.97 | -0.76 |
| 1000-1047 | -0.99 | -0.98 | -0.98 | -0.98 | -0.95 | -0.91 | -0.84 | -0.74 | -0.99 | -0.81 |
| 1900-1947 | -0.99 | -0.99 | -0.98 | -0.96 | -0.92 | -0.85 | -0.75 | -0.60 | -0.99 | -0.84 |
| 2380-2395 | -1.00 | -0.99 | -0.98 | -0.96 | -0.90 | -0.82 | -0.71 | -0.56 | -1.00 | -0.84 |

**Signal lag-2 cosine**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 1.00 | 0.98 | 0.70 | 0.34 | 0.41 | 0.74 | 0.97 | 0.99 | 0.95 | 0.72 |
| 20-23 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 0.84 |
| 60-83 | 0.95 | 0.90 | 0.80 | 0.82 | 0.90 | 0.97 | 0.99 | 0.98 | 0.95 | 0.73 |
| 84-107 | 0.95 | 0.94 | 0.90 | 0.88 | 0.88 | 0.89 | 0.90 | 0.90 | 0.95 | 0.65 |
| 450-497 | 0.90 | 0.91 | 0.95 | 0.95 | 0.96 | 0.96 | 0.96 | 0.95 | 0.90 | 0.56 |
| 1000-1047 | 0.98 | 0.97 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.95 | 0.98 | 0.62 |
| 1900-1947 | 0.98 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.96 | 0.94 | 0.98 | 0.64 |
| 2380-2395 | 0.99 | 0.98 | 0.98 | 0.98 | 0.98 | 0.97 | 0.96 | 0.93 | 0.99 | 0.63 |

**Persistent share X_k/S_0 at lags 9–12 (same-sign signal still there ~10 steps later)**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 |  |  |  |  |  |  |  |  |  |  |
| 20-23 |  |  |  |  |  |  |  |  |  |  |
| 60-83 | 0.05 | 0.03 | 0.06 | 0.04 | 0.09 | 0.16 | 0.22 | 0.24 | 0.05 | -0.01 |
| 84-107 | 0.06 | 0.01 | 0.03 | 0.06 | 0.11 | 0.27 | 0.42 | 0.39 | 0.06 | 0.02 |
| 450-497 | -0.00 | 0.01 | 0.02 | 0.05 | 0.09 | 0.14 | 0.19 | 0.24 | -0.00 | -0.01 |
| 1000-1047 | 0.01 | 0.02 | 0.08 | 0.14 | 0.26 | 0.39 | 0.52 | 0.66 | 0.01 | -0.04 |
| 1900-1947 | 0.01 | 0.02 | 0.09 | 0.19 | 0.34 | 0.50 | 0.65 | 0.79 | 0.01 | -0.05 |
| 2380-2395 | 0.01 | 0.03 | 0.11 | 0.22 | 0.39 | 0.58 | 0.73 | 0.85 | 0.01 | -0.05 |

**Retention S_2/S_0 (signal energy of G_{t+2} along the basis-t directions)**

| window | r1 | -1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | diag | offdiag |
|---|---|---|---|---|---|---|---|---|---|---|
| 6-10 | 1.00 | 0.88 | 0.33 | 0.21 | 0.18 | 0.23 | 0.62 | 0.85 | 0.86 | 1.48 |
| 20-23 | 1.28 | 1.10 | 1.04 | 0.93 | 0.84 | 0.81 | 0.85 | 0.87 | 1.24 | 1.53 |
| 60-83 | 0.52 | 0.76 | 0.85 | 0.76 | 0.58 | 0.56 | 0.62 | 0.65 | 0.53 | 1.54 |
| 84-107 | 0.37 | 0.43 | 0.45 | 0.49 | 0.55 | 0.65 | 0.77 | 0.88 | 0.37 | 1.73 |
| 450-497 | 0.23 | 0.27 | 0.26 | 0.27 | 0.30 | 0.33 | 0.37 | 0.40 | 0.23 | 2.62 |
| 1000-1047 | 0.52 | 0.59 | 0.65 | 0.71 | 0.82 | 0.95 | 1.09 | 1.26 | 0.53 | 2.35 |
| 1900-1947 | 0.59 | 0.67 | 0.78 | 0.88 | 1.02 | 1.17 | 1.33 | 1.51 | 0.59 | 2.16 |
| 2380-2395 | 0.57 | 0.66 | 0.78 | 0.89 | 1.02 | 1.18 | 1.36 | 1.54 | 0.58 | 2.29 |

**Uphill share against the per-bin 2/√r** (`scripts/uphill_vs_rho.py`; all kinds × bins of the windows 450–2,395,
320 points; direction-weighted):

| 2/√r | points | directions per step | uphill share (mean, min–max) |
|---|---|---|---|
| 0–2 | 25 | 115716 | 0.68 (0.56–0.76) |
| 2–3 | 20 | 60462 | 0.76 (0.61–0.83) |
| 3–4 | 16 | 63378 | 0.88 (0.83–0.92) |
| 4–5 | 15 | 39446 | 0.87 (0.49–0.95) |
| 5–6 | 10 | 17706 | 0.93 (0.78–0.98) |
| 6–8 | 27 | 68646 | 0.96 (0.92–0.99) |
| 8–10 | 13 | 11436 | 0.95 (0.76–1.00) |
| 10–14 | 27 | 33722 | 1.00 (0.97–1.00) |
| 14–20 | 31 | 15120 | 0.99 (0.94–1.00) |
| 20–40 | 57 | 33650 | 1.00 (0.99–1.00) |
| 40–∞ | 79 | 11774 | 1.00 (0.91–1.00) |

In warmup (84–107) the same relation does not hold: uphill is 0.1–0.3 even where 2/√r is 10–40
(`data/uphill_vs_rho.md`). There the front is limited by the time the hop needs to build up (THEORY: a transient of
~80 steps), not by noise.

**Reading.**
- *Energy.* The update's top direction (rank 1 of each matrix part) carries 33–71% of the signal energy |g|². Its
  share grows with training: 0.45 (60–83), 0.58 (450), 0.68 (1,000), 0.71 (1,900–2,395). The rest of the top 1%
  adds 2–14%. Every bin below 5% holds ≤ 0.1% of |g|² after the flip (2–4% before it). The off-diagonal part
  holds 25–52%.
- *Noise per bin.* r grows with depth. The top bins stay at r ≤ 0.004 at all times (2/√r 30–230). The deep bins
  grow at constant LR: 50–100% 0.047 (450) → 0.38 (1,000) → 0.72 (1,900) → 0.85 (2,380); 25–50% 0.019 → 0.13 →
  0.23 → 0.27. Over the same span the whole-model r is 0.054 → 0.135 → 0.134 → 0.129. **Between 1,000 and 2,380 the
  deep bins' noise/signal doubles while the whole-model value is flat.** That is §25's hypothesis H-a (signal
  concentration), measured from the existing traces. Per kind (1,900, 50–100%): attention Q 8.5, gate 3.1, proj
  2.4, GDN out 1.9, in 1.2, fc2 1.2, K 1.3, V 1.3, MTP 0.76, fc1 0.21. fc1 is the kind whose front reached 100% in
  the monitor.
- *Hill above the front, river below it.* Before the flip (6–23) every bin is a river (signal lag-1 0.90–1.00, uphill
  ≤ 0.02). At 60–83 the top bins hop (signal lag-1 −0.86 … −0.89, uphill 0.64–0.85), while the bins below 5% are
  still rivers (lag-1 +0.63 … +0.92, uphill ≤ 0.10). At 84–107 the front has reached 5–10% (lag-1 −0.75) and
  25–50% is turning (−0.06). From 450 on every bin alternates at lag 1 (−0.56 … −0.99) and agrees at lag 2
  (+0.93 … +0.99).
- *But the deep bins keep a river under the bounce.* The persistent share (same-sign signal still there ~10 steps
  later along the same directions) of the 50–100% bin is 0.24 (450), 0.66 (1,000), 0.79 (1,900), 0.85 (2,380); at
  lags 17–20 it is 0.15 → 0.59. The top bins have ≤ 0.03. So the bulk directions are a river with a one-step bounce
  on top. Their lag profile is −0.6 … −0.95 at lag 1, then +0.1 … +0.4 at lag 3 and a plateau of 0.7–0.8 from lag
  ~6. The top directions are a pure hill, and a short-lived one: the signal energy of G_{t+2} along the hop
  direction of N_{t−1} is 0.23 (450) to 0.59 (1,900) of G_t's, and 0.03–0.11 at lag 10. The dominant alternating
  direction is renewed every few steps; this is a basis turnover in the top bins, not in the deep ones.
- *Off-diagonal* (rotations): r 0.05 (60) → 0.17 (450) → 0.49–0.53 (1,000–2,395), hill 0.66–0.77, no persistence
  (≤ 0.02). It alternates with the hop and carries none of the river.
- *Circularity caveat.* In a hopping bin the hop itself sets the signal amplitude (≈ hcη/2), so r there *is* the
  hop's ρ⁻² up to the factor 4/c². The uphill-vs-2/√r relation therefore shows that the toy's description is
  self-consistent across kinds, bins and times. It does not separate h from σ; the step-response d of §25 (H-b)
  would.

## 6. 9B and 35B-A3B noise scale from the norm-only runs (35B: r only; 9B consistency: §9)

From the noise README tables (B_simple/GBS; GBS 512). 35B stage 1 is affected by the double grad-sync bug and is not
used. Noise share = r/(1+r), cos(G,g) = 1/√(1+r).

| model | steps | kind | r | noise share | cos(G,g) |
|---|---|---|---|---|---|
| 9B | 501–520 | all (stage 0) | 0.176 (0.172) | 0.15 | 0.92 |
| 9B | 501–520 | MLP | 0.43 | 0.30 | 0.84 |
| 9B | 1,001–1,020 | all (stage 0) | 0.223 (0.191) | 0.18 | 0.90 |
| 9B | 1,001–1,020 | MLP | 0.86 | 0.46 | 0.73 |
| 35B | 1,001–1,012 | routed experts, stage 0 | 2.60 | 0.72 | 0.53 |
| 35B | 1,001–1,012 | shared experts, stage 0 | 0.56 | 0.36 | 0.80 |
| 35B | 1,001–1,012 | attention / GDN (both stages) | 0.16 / 0.31 | 0.14 / 0.24 | 0.93 / 0.87 |
| 35B | 1,501–1,512 | routed experts, stage 0 | 3.90 | 0.80 | 0.45 |
| 35B | 1,501–1,512 | shared experts, stage 0 | 0.71 | 0.42 | 0.76 |
| 35B | 1,501–1,512 | attention / GDN (both stages) | 0.26 / 0.38 | 0.21 / 0.28 | 0.91 / 0.85 |

On the 0.8B batch-dial scale, 9B (r ≈ 0.2) sits next to 0.8B GBS 512 (0.13), the 35B dense parts next to it, and
the 35B routed experts (r 2.6–3.9) between GBS 64 and GBS 16. There, at 0.8B, the alternating signal share is
≤ 0.3 and the signal decorrelates within a step. That is a prediction for the experts, not a measurement: the
norm-only recorder stores no cross-step products. Measuring consistency at 9B / 35B needs `GRADSTAT=1` (full) or a
lag field in the norm recorder. The lag field exists now (`GRADSTAT_LAGS`), and **9B is measured in §9.1**. Its r
per kind reproduces this table within 1–4%, and its signal bounces like 0.8B (signal lag-1 −0.86 / −0.90, hill
0.75 / 0.82). *Caution for the expert prediction (inferred from §9.1):* 9B fc2 at r ≈ 1.0 still has signal lag-1
−0.85 and hill 0.81. A kind's own r therefore does not set its bounce the way the global batch does in the dial, so
the dial's ≤ 0.3 alternating share is a weaker guide for the 35B experts than it looked. 35B consistency is not
measured.

## 7. Relation to the river-valley picture and the ping-pong front

**What the river-valley picture says** (Wen et al. 2024). With noisy SGD at constant η the iterate sits at a
noise-driven distance from the valley floor in the sharp "hill" directions (excess loss ∝ ησ²), while it moves
along the flat "river". The decay phase of WSD removes the hill excess. For SGD on a quadratic hill h in the
stationary state, the true gradient's hill component has energy ηhσ²/(2−ηh) per direction and autocorrelation
1 − ηh. It alternates only for ηh > 1, and it outweighs the noise σ² only for ηh → 2 (the edge of stability, where
the oscillation stops being noise-driven).

**What we measure at 0.8B (GBS 512).**
1. *The oscillation is signal, not noise.* From step 61 on, 68–80% of |G|² alternates every step (hill of |G|²),
   while the noise is 2–12%. The alternating energy is 26× the noise at 61–70, 12–13× at 200–500 and 6× at
   1,000–2,400. In SGD's hill that would need ηh ≥ 1.7 in all hill directions. Muon's fixed-length step instead
   makes the deterministic period-2 hop x = δ ± cη/2 (THEORY C1). Its gradient alternates with amplitude hcη/2 and
   noise σ, so the per-bin r ≈ (2/ρ)²: r ≤ 0.004 in the top bins (2/√r 30–230). After the flip the rank-1
   bin alone holds 45–71% of |g|².
2. *Noise takes over only where r is large.* Across all kinds and bins after warmup, uphill ≥ 0.95 for 2/√r ≥ 6
   (r ≤ 0.11), 0.88 at 3–5 and 0.68–0.76 below 3 (table in §5). At GBS 16 (whole r 2–4) the alternation is gone
   (hill ≤ 0.3, then 0) and the signal decorrelates within a step (§3). There the hill is noise-dominated, closer to
   the river-valley regime (and the toy's small-ρ regime, THEORY C5). GBS 64 lies between.
3. *The river is in the bulk directions and small in energy.* Before the flip (steps ≤ 50) the whole gradient is a
   river (signal lag-1 0.92–0.99; slow share 0.86). This is the phase where Adam leads (README of
   2026-12-11-adam-vs-muon-early). After the flip the whole vector shows no river (slow share ≤ 0.01 from 450; river
   ≤ 0 at lags 1–2). Per bin, the river is there: the deep bins (≥ 5%) carry a same-sign component that persists
   10–20 steps (0.24 → 0.85 of their signal, growing at constant LR) under a one-step bounce. These bins hold
   ≤ 0.1% of |g|² along the update's own directions. Muon's step gives them the same length as the top directions,
   so this is where its displacement goes (consistent with §15's trace_progress: the other bands move steadily).
4. *Ping-pong front.* The front (uphill ≥ 0.9) is the depth at which the per-bin 2/√r falls to ~5–6. At constant LR
   the deep bins' r grows 2× while the whole-model r is flat, so the front recedes (50% → 25% after ~1,100). This is
   the signal concentration of §25 H-a: the top direction's share of |g|² grows 0.58 → 0.71, and the deep bins'
   signal falls relative to the isotropic noise. In warmup the front is limited by the hop's build-up, not by r.

**The predictions of the brief.**
- *"Lag-1 signal cosine negative in hop directions, positive in the slow component"*: **yes, per bin.** At 60–83 it
  is −0.86 … −0.89 above the front and +0.63 … +0.92 below it. After warmup every bin is negative at lag 1, but the
  deep bins keep a positive plateau of 0.7–0.8 from lag ~6 (persistent share up to 0.85); the top bins have none.
  The whole vector is negative (−0.8 … −0.92) from step 60, because the top direction dominates its energy.
- *"Hill share grows in warmup as the ping-pong spreads"*: **not in energy.** The whole-model hill share jumps
  from 0 to 0.83 at steps 51–70 (the top directions flip at once and carry most of |g|²) and then *falls* to
  0.70–0.72 at 150–500. The spread down the ranks in warmup is real per bin (60–83 → 84–107 → 450). It concerns
  bins with ≤ 0.1% of the energy each, so it barely moves the whole-model share.
- *"Noise share grows later at constant LR"*: **yes.** Whole-model noise share 0.05 → 0.12 (r 0.054 → 0.13–0.14)
  between steps 500 and ~1,100, flat after. Per bin it keeps growing in the deep bins to 2,380 (50–100%: 0.38 →
  0.85). The hill share of the signal grows too (0.71 → 0.87): the top hop gets cleaner and the bulk noisier.

**Measured vs inferred.** Measured: r, cosines, lag profiles, placebo, slow share, per-bin energy, r, uphill,
persistence and retention (0.8B, GBS 16/64/512, the trace windows). Inferred: "2/√r = hη/σ" (assumes a clean
period-2 hop with gradient amplitude hcη/2); "signal lag-k = signal autocorrelation" (assumes a negligible response
of g_{t+k} to step t's noise; supported by GBS 16, not proven); the SGD hill formulas (quadratic, stationary); 35B
consistency (no cross-step data, §6). 9B consistency is measured since 2026-12-14 (§9.1: lag cosines, r and
energies; no rank bins).

## 8. Per layer (depth profiles), 0.8B GBS 512 (5553596, 5564347; `data/layer_tables.md`)

Same data and estimators as §1–2, with the 101 Muon matrices grouped by layer. The hybrid has 24 decoder layers:
**attention (A) at layers 3, 7, 11, 15, 19, 23** (every 4th; linear_qkv, linear_proj) and **GDN (G, linear
attention) at the other 18** (in_proj [8224×1024], out_proj [1024×2048]); every layer has an MLP (fc1 [7168×1024],
fc2 [1024×3584]). The MTP layer is attention + MLP + eh_proj (5 matrices). Per cell (layer × kind, or the layer's
matrices pooled) the estimators are ratios of sums over the cell's matrices and the block's steps; noise share =
r/(1+r) (full tables). Share of \|g\|² / of noise = the cell's part of the whole model's Σ⟨a,b⟩ / Σ\|a−b\|²/4.
Pools "attn", "gdn", "model" reproduce §2's per-kind values (max relative difference 4e-5).

**Statistical error.** Jackknife of each ratio-of-sums estimator over 10 contiguous groups of the block's steps
(delete-one for the 5- and 10-step blocks). Per-step terms are correlated in time: in the 50- and 100-step blocks,
grouping gives 1.5–2.5× the delete-one s.e. So the s.e. of the short blocks (6–10, 31–40, 61–70) may be low by up
to ~2×. S.e., layers pooled: signal lag-1 ≤ 0.016 and r ≤ ±11% from step 401 on; at 61–70, ±0.02–0.07 and
r up to ±47%. "?" marks unreliable cells: s.e.(r) > max(0.25 r, 0.005), s.e. of a lag cosine > 0.1, or signal ≤ 0.
That flags 4 of 25 layers at 61–70 (layers 0, 1, 2, 4 and the model row), and 20 of 101 single matrices there. At
151–200 it flags the MTP layer, whose flip falls inside the block, so its block mean is not stationary. From 401 on
it flags 0–1 of 101. The full tables give ± s.e. for every cell. Figures: none (matplotlib is not installed on the
login node).

Table 8.1. Per layer, all matrices of the layer pooled. r and the energy shares at steps 31–40 / 61–70 / 401–500 / 1,901–2,000; the cosines and shares of \|g\|² at 61–70 / 401–500 / 1,901–2,000. "?" = unreliable cell.

| layer | type | r | whole lag-1 | signal lag-1 | signal lag-2 | river | hill | cos(g,M) | share of \|g\|² | share of noise |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | G | 1.347 / 0.465? / 0.082 / 0.126 | −.33? / −.70 / −.82 | −.51? / −.76 / −.92 | .79? / .47 / .81 | .14? / −.15 / −.05 | .65? / .61 / .86 | .05? / −.45 / −.47 | 0.067 / 0.032? / 0.224 / 0.124 | 0.710 / 0.465? / 0.344 / 0.116 |
| 1 | G | 0.818 / 0.092? / 0.089 / 0.285 | −.70? / −.78 / −.68 | −.78? / −.85 / −.88 | .82? / .59 / .72 | .02? / −.13 / −.08 | .80? / .72 / .80 | −.05? / −.45 / −.37 | 0.019 / 0.032? / 0.025 / 0.010 | 0.122 / 0.094? / 0.041 / 0.021 |
| 2 | G | 0.446 / 0.041? / 0.081 / 0.219 | −.79? / −.79 / −.72 | −.83? / −.86 / −.88 | .83? / .60 / .73 | −.00? / −.13 / −.08 | .83? / .73 / .80 | −.10? / −.48 / −.41 | 0.013 / 0.038? / 0.028 / 0.022 | 0.047 / 0.048? / 0.043 / 0.035 |
| 3 | A | 0.062 / 0.011 / 0.019 / 0.103 | −.88 / −.86 / −.83 | −.89 / −.87 / −.91 | .85 / .61 / .77 | −.02 / −.13 / −.07 | .87 / .74 / .84 | −.21 / −.69 / −.60 | 0.048 / 0.216 / 0.188 / 0.140 | 0.023 / 0.076 / 0.068 / 0.107 |
| 4 | G | 0.208 / 0.018? / 0.067 / 0.336 | −.85? / −.80 / −.64 | −.87? / −.86 / −.86 | .84? / .60 / .74 | −.01? / −.13 / −.06 | .86? / .73 / .80 | −.16? / −.51 / −.35 | 0.011 / 0.055? / 0.039 / 0.022 | 0.018 / 0.030? / 0.049 / 0.054 |
| 5 | G | 0.143 / 0.015 / 0.057 / 0.220 | −.86 / −.81 / −.73 | −.88 / −.86 / −.89 | .85 / .61 / .77 | −.01 / −.12 / −.06 | .86 / .73 / .83 | −.17 / −.51 / −.41 | 0.010 / 0.054 / 0.046 / 0.035 | 0.011 / 0.025 / 0.050 / 0.057 |
| 6 | G | 0.099 / 0.013 / 0.036 / 0.135 | −.86 / −.82 / −.80 | −.87 / −.85 / −.91 | .85 / .62 / .78 | −.01 / −.12 / −.07 | .86 / .74 / .84 | −.17 / −.53 / −.49 | 0.010 / 0.055 / 0.097 / 0.057 | 0.008 / 0.024 / 0.065 / 0.057 |
| 7 | A | 0.015 / 0.011 / 0.027 / 0.074 | −.88 / −.85 / −.87 | −.89 / −.87 / −.93 | .86 / .66 / .81 | −.02 / −.11 / −.06 | .88 / .76 / .87 | −.19 / −.54 / −.62 | 0.063 / 0.119 / 0.146 / 0.187 | 0.007 / 0.040 / 0.074 / 0.102 |
| 8 | G | 0.055 / 0.011 / 0.111 / 0.216 | −.87 / −.74 / −.74 | −.88 / −.82 / −.90 | .86 / .61 / .80 | −.01 / −.11 / −.05 | .87 / .72 / .85 | −.17 / −.37 / −.39 | 0.012 / 0.053 / 0.013 / 0.029 | 0.005 / 0.019 / 0.026 / 0.046 |
| 9 | G | 0.041 / 0.012 / 0.116 / 0.196 | −.87 / −.74 / −.76 | −.88 / −.82 / −.91 | .87 / .61 / .81 | −.00 / −.11 / −.05 | .87 / .72 / .86 | −.16 / −.36 / −.40 | 0.013 / 0.048 / 0.011 / 0.028 | 0.004 / 0.019 / 0.024 / 0.041 |
| 10 | G | 0.033 / 0.013 / 0.115 / 0.123 | −.86 / −.74 / −.82 | −.87 / −.82 / −.93 | .88 / .61 / .82 | .00 / −.10 / −.05 | .87 / .72 / .87 | −.14 / −.36 / −.49 | 0.014 / 0.040 / 0.011 / 0.050 | 0.004 / 0.017 / 0.023 / 0.046 |
| 11 | A | 0.008 / 0.012 / 0.029 / 0.070 | −.88 / −.83 / −.88 | −.89 / −.85 / −.94 | .88 / .64 / .84 | −.00 / −.11 / −.05 | .89 / .75 / .89 | −.14 / −.49 / −.60 | 0.087 / 0.058 / 0.070 / 0.116 | 0.005 / 0.022 / 0.038 / 0.060 |
| 12 | G | 0.021 / 0.014 / 0.171 / 0.355 | −.85 / −.68 / −.66 | −.86 / −.80 / −.89 | .88 / .60 / .82 | .01 / −.10 / −.04 | .87 / .70 / .85 | −.12 / −.30 / −.30 | 0.017 / 0.027 / 0.004 / 0.009 | 0.003 / 0.012 / 0.014 / 0.023 |
| 13 | G | 0.019 / 0.015 / 0.157 / 0.313 | −.83 / −.69 / −.68 | −.85 / −.80 / −.90 | .88 / .61 / .82 | .02 / −.10 / −.04 | .86 / .70 / .86 | −.11 / −.31 / −.32 | 0.017 / 0.026 / 0.005 / 0.010 | 0.003 / 0.012 / 0.014 / 0.022 |
| 14 | G | 0.017 / 0.016 / 0.121 / 0.180 | −.81 / −.71 / −.78 | −.82 / −.80 / −.93 | .89 / .61 / .84 | .03 / −.10 / −.04 | .85 / .70 / .88 | −.08 / −.34 / −.40 | 0.017 / 0.022 / 0.007 / 0.018 | 0.002 / 0.011 / 0.016 / 0.024 |
| 15 | A | 0.006 / 0.017 / 0.063 / 0.129 | −.81 / −.76 / −.83 | −.82 / −.81 / −.94 | .88 / .64 / .87 | .03 / −.08 / −.03 | .85 / .72 / .91 | −.09 / −.34 / −.47 | 0.104 / 0.025 / 0.011 / 0.037 | 0.005 / 0.014 / 0.013 / 0.035 |
| 16 | G | 0.011 / 0.019 / 0.168 / 0.425 | −.77 / −.67 / −.62 | −.78 / −.78 / −.88 | .88 / .60 / .82 | .05 / −.09 / −.03 | .83 / .69 / .85 | −.08 / −.31 / −.28 | 0.025 / 0.016 / 0.004 / 0.006 | 0.002 / 0.010 / 0.012 / 0.018 |
| 17 | G | 0.010 / 0.023 / 0.164 / 0.525 | −.72 / −.68 / −.57 | −.73 / −.79 / −.87 | .87 / .61 / .82 | .07 / −.09 / −.03 | .80 / .70 / .84 | −.06 / −.31 / −.25 | 0.025 / 0.012 / 0.004 / 0.004 | 0.002 / 0.008 / 0.011 / 0.016 |
| 18 | G | 0.009 / 0.025 / 0.137 / 0.483 | −.68 / −.70 / −.59 | −.70 / −.80 / −.88 | .87 / .61 / .82 | .09 / −.10 / −.03 | .79 / .70 / .85 | −.05 / −.34 / −.26 | 0.026 / 0.010 / 0.004 / 0.005 | 0.002 / 0.008 / 0.011 / 0.017 |
| 19 | A | 0.005 / 0.024 / 0.072 / 0.260 | −.66 / −.76 / −.73 | −.68 / −.81 / −.92 | .88 / .66 / .87 | .10 / −.08 / −.03 | .78 / .73 / .90 | −.08 / −.35 / −.35 | 0.138 / 0.015 / 0.007 / 0.011 | 0.005 / 0.011 / 0.010 / 0.021 |
| 20 | G | 0.007 / 0.030 / 0.129 / 0.612 | −.58 / −.72 / −.53 | −.60 / −.81 / −.85 | .87 / .63 / .81 | .14 / −.09 / −.02 | .74 / .72 / .83 | −.05 / −.35 / −.24 | 0.033 / 0.008 / 0.004 / 0.004 | 0.002 / 0.007 / 0.010 / 0.016 |
| 21 | G | 0.007 / 0.033 / 0.114 / 0.611 | −.52 / −.74 / −.53 | −.54 / −.83 / −.85 | .87 / .65 / .81 | .17 / −.09 / −.02 | .71 / .74 / .83 | −.05 / −.37 / −.24 | 0.037 / 0.008 / 0.005 / 0.003 | 0.002 / 0.008 / 0.010 / 0.015 |
| 22 | G | 0.006 / 0.035 / 0.091 / 0.283 | −.47 / −.77 / −.71 | −.49 / −.84 / −.91 | .87 / .67 / .86 | .19 / −.08 / −.03 | .68 / .75 / .89 | −.05 / −.40 / −.34 | 0.041 / 0.007 / 0.006 / 0.008 | 0.002 / 0.008 / 0.010 / 0.018 |
| 23 | A | 0.004 / 0.033 / 0.042 / 0.064 | −.42 / −.82 / −.90 | −.43 / −.86 / −.96 | .88 / .69 / .92 | .23 / −.08 / −.02 | .66 / .78 / .94 | −.08 / −.47 / −.59 | 0.151 / 0.009 / 0.012 / 0.049 | 0.005 / 0.010 / 0.009 / 0.023 |
| mtp | MTP | 0.002 / 0.001 / 0.027 / 0.080 | .99 / −.84 / −.86 | .99 / −.86 / −.93 | 1.00 / .67 / .88 | 1.00 / −.10 / −.02 | .00 / .76 / .91 | .98 / −.54 / −.54 | 0.002 / 0.017 / 0.029 / 0.018 | 0.000 / 0.001 / 0.015 / 0.010 |
| attn | A | 0.011 / 0.012 / 0.026 / 0.087 | −.85 / −.84 / −.86 | −.87 / −.87 / −.93 | .86 / .63 / .82 | −.00 / −.12 / −.06 | .86 / .75 / .88 | −.11 / −.56 / −.58 | 0.589 / 0.442 / 0.434 / 0.540 | 0.050 / 0.173 / 0.212 / 0.349 |
| gdn | G | 0.293 / 0.048 / 0.077 / 0.196 | −.77 / −.75 / −.76 | −.82 / −.81 / −.91 | .85 / .55 / .80 | .02 / −.13 / −.05 | .83 / .68 / .85 | −.07 / −.45 / −.41 | 0.409 / 0.542 / 0.537 / 0.443 | 0.949 / 0.826 / 0.773 / 0.641 |
| model |  | 0.126 / 0.032? / 0.054 / 0.135 | −.78? / −.79 / −.81 | −.81? / −.84 / −.92 | .86? / .59 / .81 | .03? / −.12 / −.05 | .83? / .71 / .87 | −.04? / −.49 / −.48 | 1.000 / 1.000? / 1.000 / 1.000 | 1.000 / 1.000? / 1.000 / 1.000 |

Table 8.2. Noise per matrix kind: r at 1,901–2,000 (in = qkv or GDN in_proj, out = proj or GDN out_proj), its growth r(1,901–2,000)/r(401–500) at constant LR, and the growth of the layer's noise energy N and signal energy S (r× = N×/S×).

| layer | type | r in / out / fc1 / fc2 | r× in / out / fc1 / fc2 | r× all | N× / S× all |
|---|---|---|---|---|---|
| 0 | G | 0.046? / 0.074 / 0.234 / 0.140 | .18? / .56 / 2.06 / 3.41 | 1.53 | .08 / .05 |
| 1 | G | 0.469 / 0.576 / 0.234 / 0.157 | 1.32 / 1.73? / 1.84 / 3.09 | 3.20 | .13 / .04 |
| 2 | G | 0.153 / 0.415 / 0.290 / 0.644 | .86 / 1.50 / 3.31 / 14.37 | 2.70 | .20 / .08 |
| 3 | A | 0.077 / 0.078 / 0.421 / 0.389 | 6.12 / 5.34 / 6.27 / 9.35 | 5.31 | .39 / .07 |
| 4 | G | 0.269 / 0.377 / 0.386 / 0.462 | 3.59 / 4.30 / 6.25 / 9.30 | 5.01 | .27 / .05 |
| 5 | G | 0.150 / 0.219 / 0.322 / 0.635 | 2.95 / 3.50 / 5.37 / 10.07 | 3.83 | .29 / .07 |
| 6 | G | 0.091 / 0.087 / 0.334 / 0.520 | 2.34 / 3.56 / 4.28 / 4.90 | 3.77 | .22 / .06 |
| 7 | A | 0.055 / 0.064 / 0.268 / 0.467 | 2.51 / 2.09 / 2.73 / 4.55 | 2.73 | .34 / .13 |
| 8 | G | 0.148 / 0.275 / 0.268 / 0.613 | 1.67 / 1.84 / 2.36 / 5.26 | 1.94 | .43 / .22 |
| 9 | G | 0.132 / 0.225 / 0.241 / 0.628 | 1.29 / 1.57 / 2.07 / 5.77 | 1.69 | .43 / .25 |
| 10 | G | 0.074 / 0.114 / 0.248 / 0.417 | .70 / .75 / 2.16 / 4.16 | 1.07 | .50 / .47 |
| 11 | A | 0.050 / 0.087 / 0.339 / 0.749 | 2.34 / 1.78 / 2.19 / 5.95 | 2.40 | .39 / .16 |
| 12 | G | 0.230 / 0.467 / 0.384 / 1.035 | 1.16 / 1.66 / 2.33 / 8.12 | 2.08 | .40 / .19 |
| 13 | G | 0.176 / 0.372 / 0.417 / 1.119 | 1.21 / 1.63 / 2.42 / 8.92 | 1.99 | .39 / .19 |
| 14 | G | 0.082 / 0.207 / 0.442 / 0.992 | .98 / 1.34 / 2.50 / 8.04 | 1.48 | .39 / .26 |
| 15 | A | 0.083 / 0.175 / 0.381 / 0.815 | 2.93 / 2.38 / 1.94 / 6.53 | 2.04 | .67 / .33 |
| 16 | G | 0.224 / 0.469 / 0.491 / 1.100 | 1.37 / 1.84 / 2.44 / 8.96 | 2.54 | .37 / .14 |
| 17 | G | 0.291 / 0.553 / 0.563 / 1.147 | 1.57 / 1.85 / 2.76 / 10.35 | 3.20 | .37 / .11 |
| 18 | G | 0.261 / 0.406 / 0.554 / 0.908 | 1.99 / 2.34 / 2.87 / 8.96 | 3.54 | .36 / .10 |
| 19 | A | 0.126 / 0.321 / 0.589 / 0.758 | 4.36 / 4.57 / 3.08 / 8.11 | 3.64 | .54 / .15 |
| 20 | G | 0.441 / 0.487 / 0.637 / 0.781 | 2.27 / 2.41 / 3.45 / 9.42 | 4.76 | .39 / .08 |
| 21 | G | 0.902 / 0.726 / 0.583 / 0.576 | 3.52 / 2.51 / 3.54 / 8.25 | 5.34 | .39 / .07 |
| 22 | G | 0.629 / 0.411 / 0.497 / 0.151 | 3.75 / 2.09 / 3.48 / 2.70 | 3.11 | .42 / .14 |
| 23 | A | 0.132 / 0.160 / 0.080 / 0.045 | 8.82 / 5.38 / .73 / 1.04 | 1.51 | .63 / .42 |
| mtp | MTP | 0.100 / 0.095 / 0.065 / 0.045 | 2.66 / 7.09 / 2.46 / 1.98 | 2.95 | .17 / .06 |
| attn | A | 0.063 / 0.079 / 0.258 / 0.118 | 3.25 / 3.93 / 2.72 / 1.92 | 3.34 | .41 / .12 |
| gdn | G | 0.123 / 0.144 / 0.316 / 0.236 | 1.30 / 1.65 / 3.03 / 4.58 | 2.54 | .21 / .08 |
| model |  | 0.084 / 0.105 / 0.292 / 0.188 | 2.09 / 1.91 / 2.88 / 3.59 | 2.52 | .25 / .10 |

Table 8.3. The flip: zero crossing of the 5-step-smoothed signal lag-1 (interpolated, at the start of the first run of 10 negative steps), per kind and pooled; smoothed signal lag-1 of the layer at steps 52 / 54 / 56 / 58 / 60 / 64.

| layer | type | crossing in / out / fc1 / fc2 | crossing all | signal lag-1, steps 52 / 54 / 56 / 58 / 60 / 64 |
|---|---|---|---|---|
| 0 | G | 68.8 / 64.3 / 62.2 / 58.0 | 59.3 | .75 / .67 / .47 / .16 / −.09 / −.40 |
| 1 | G | 68.8 / 60.5 / 58.3 / 55.5 | 55.7 | .56 / .31 / −.04 / −.41 / −.61 / −.77 |
| 2 | G | 61.4 / 56.8 / 56.3 / 54.4 | 54.5 | .43 / .11 / −.25 / −.58 / −.74 / −.85 |
| 3 | A | 52.3 / 52.5 / 54.4 / 54.2 | 53.0 | .19 / −.24 / −.55 / −.78 / −.88 / −.94 |
| 4 | G | 56.6 / 55.0 / 54.3 / 54.2 | 54.3 | .41 / .06 / −.32 / −.69 / −.82 / −.90 |
| 5 | G | 56.5 / 55.9 / 54.3 / 54.3 | 54.4 | .42 / .08 / −.33 / −.70 / −.83 / −.91 |
| 6 | G | 55.5 / 55.2 / 54.5 / 54.4 | 54.5 | .43 / .11 / −.31 / −.70 / −.83 / −.91 |
| 7 | A | 54.1 / 54.0 / 54.5 / 54.6 | 54.2 | .41 / .04 / −.39 / −.74 / −.86 / −.93 |
| 8 | G | 52.8 / 55.3 / 54.9 / 55.0 | 55.0 | .50 / .21 / −.27 / −.70 / −.83 / −.91 |
| 9 | G | 55.6 / 55.7 / 55.1 / 55.2 | 55.3 | .55 / .29 / −.20 / −.67 / −.82 / −.90 |
| 10 | G | 55.8 / 56.3 / 55.5 / 55.5 | 55.6 | .60 / .38 / −.12 / −.63 / −.79 / −.89 |
| 11 | A | 55.3 / 55.6 / 55.6 / 55.7 | 55.6 | .64 / .41 / −.12 / −.64 / −.81 / −.91 |
| 12 | G | 55.8 / 56.5 / 55.7 / 56.0 | 56.0 | .67 / .51 / .01 / −.56 / −.75 / −.87 |
| 13 | G | 55.3 / 56.4 / 56.2 / 56.2 | 56.2 | .70 / .56 / .09 / −.51 / −.72 / −.85 |
| 14 | G | 56.7 / 56.8 / 56.3 / 56.4 | 56.5 | .72 / .62 / .18 / −.41 / −.65 / −.82 |
| 15 | A | 56.2 / 56.4 / 56.3 / 56.6 | 56.5 | .74 / .63 / .17 / −.44 / −.67 / −.83 |
| 16 | G | 56.4 / 56.9 / 56.6 / 56.8 | 56.8 | .77 / .69 / .28 / −.34 / −.59 / −.77 |
| 17 | G | 57.0 / 57.6 / 56.8 / 56.9 | 57.1 | .79 / .73 / .37 / −.26 / −.53 / −.72 |
| 18 | G | 57.0 / 57.5 / 57.0 / 57.2 | 57.3 | .81 / .76 / .42 / −.20 / −.48 / −.68 |
| 19 | A | 56.9 / 57.3 / 57.2 / 57.5 | 57.4 | .81 / .75 / .42 / −.17 / −.45 / −.67 |
| 20 | G | 57.6 / 57.9 / 57.4 / 57.7 | 57.7 | .83 / .80 / .50 / −.08 / −.36 / −.57 |
| 21 | G | 57.4 / 58.2 / 57.7 / 57.9 | 58.0 | .85 / .82 / .55 / −.01 / −.30 / −.51 |
| 22 | G | 58.3 / 58.3 / 58.0 / 58.3 | 58.3 | .87 / .84 / .59 / .04 / −.24 / −.46 |
| 23 | A | 57.8 / 58.5 / 58.5 / 58.7 | 58.6 | .86 / .84 / .60 / .09 / −.18 / −.40 |
| mtp | MTP | 175.6 / 176.5 / 183.9 / 184.3 | 183.2 | 1.00 / 1.00 / 1.00 / 1.00 / 1.00 / .99 |
| attn | A | 54.8 / 54.9 / 56.0 / 56.0 | 55.3 | .60 / .30 / −.18 / −.62 / −.79 / −.90 |
| gdn | G | 57.1 / 57.0 / 56.2 / 56.0 | 56.2 | .68 / .50 / .07 / −.46 / −.68 / −.82 |
| model |  | 56.3 / 55.6 / 56.2 / 56.0 | 56.1 | .66 / .45 / .01 / −.49 / −.69 / −.82 |

The per-step data around both flips (steps ≤ 400, raw and 5-step-smoothed r, whole / signal lag-1 / lag-2,
cos(g,M), every cell) are in `data/layer_steps.csv`. The flip steps by four definitions (first negative from step 21,
sustained, below −0.5, raw) are in `data/layer_flip.csv`.

**Reading** (measured unless marked *inferred*).
- *Noise against depth early (≤ 70): the shallow GDN layers carry the noise.* At 6–10, r falls with depth from 3.2
  (layer 0) to 0.04 (layer 23). GDN in_proj is noise-dominated at every depth (r 2.6–5.2), while attention
  qkv/proj stay at r ≤ 0.09. By 31–40 the deep layers are clean (r ≤ 0.01 from layer 16), and **layer 0 alone holds
  71% of the model's noise energy at 6.7% of its signal**. At 61–70 that is still 47% of the noise (3% of the signal).
  In layers 0–2, GDN in/out keep r 0.4–2.5 to step ~70.
- *The flip is a wave, not simultaneous.* It starts at **layer 3, the first attention layer (zero crossing at step
  53.0)**, and spreads both ways. Upward it moves steadily: layers 4–7 at 54.2–54.5, 8–11 at 55.0–55.6, 12–19 at
  56.0–57.4, 20–23 at 57.7–58.6. That is about 0.28 step per layer, 5.6 steps from layer 3 to 23. Downward it is
  later the shallower the layer: layer 2 at 54.5, 1 at 55.7, 0 at 59.3. The noisy shallow GDN mixers are last
  (layer 0 out_proj 64.3; in_proj of layers 0 and 1 68.8). Attention layers 7–23 flip within 0.3 step of their GDN
  neighbours (7: 54.2 next to 6: 54.5 and 8: 55.0), so only layer 3 leads, by ~1.3 steps (its qkv/proj at
  52.3/52.5 are the first matrices to flip). Within layers 0–2 the order runs from the layer's output back to its
  input: fc2, fc1, out_proj, in_proj. *Precision (inferred):* from layer 7 to 23 the pooled crossings rise
  monotonically in steps of 0–0.5, so their noise is ≲ 0.3 step. Single kinds scatter more: GDN in_proj of layers
  4, 5 and 8 deviates from its layer by up to 2 steps. The MTP layer flips ~120 steps later
  (176–184). Before step ~27 the shallow GDN in_proj has r 5–13 and a signal lag-1 that wanders around 0. Its signal
  only becomes a river (sl1 0.9+) at steps 28–30.
- *The strength of the bounce reverses with depth over training.* At 61–70 the deep layers have the weakest
  alternation because they flipped last: signal lag-1 goes from −0.89 (layers 3, 7, 11) to −0.43 (layer 23), and
  layers 20–23 keep a river of 0.14–0.23. By 151–200 the profile is nearly flat (−0.77 … −0.87). At constant LR
  (1,901–2,000) the bounce is strongest in the attention layers and at the top. Attention layers have signal lag-1
  −0.91 … −0.96, hill 0.84–0.94 and cos(g,M) −0.35 … −0.62, against −0.85 … −0.93 in the GDN layers. Layer 23 is the
  highest (−0.96 / hill 0.94), then MTP (−0.93 / 0.91). The bounce is weakest in the shallow GDN layers 1, 2 and 4
  (hill 0.80, rest 0.26–0.28). In the whole gradient the noisy deep GDN layers 16–18 and 20–21 bounce least (whole
  lag-1 −0.53 … −0.62), though their signal still alternates at −0.85 … −0.88.
- *Where the noise sits at constant LR.* The noisiest layers are the deep GDN layers 16–18 and 20–21 (r 0.43–0.61).
  The noisiest kind is **fc2 in layers 12–18 (r 0.82–1.15; noise ≥ signal in layers 12, 13, 16, 17, and 0.99 in
  layer 14)**. The attention mixers are the cleanest (qkv/proj r 0.05–0.18, except layer 19's proj at 0.32). The top quiets down again: layer 23 r 0.064 (its MLP 0.045–0.08), MTP
  0.080. Signal energy is concentrated: the attention layers hold 54% of \|g\|² but only 35% of the noise, while
  layers 0, 3, 7, 11 together hold 57% of \|g\|². *Inferred:* the whole-model figures of §1–2 are energy-weighted
  toward these layers. Muon orthogonalises each matrix's update separately, so the deep GDN layers' noisy gradients
  get steps of similar size. The whole-model r = 0.135 therefore understates the noise in the updates of the deep
  GDN layers (r 0.4–0.6) and of the mid-depth fc2 (r ≈ 1).
- *Growth of r at constant LR (401–500 → 1,901–2,000; whole ×2.52 ± 0.08).* Absolute noise does not grow anywhere.
  The noise energy falls in every layer (N × 0.08–0.67, model × 0.25), but the signal energy falls faster
  (S × 0.04–0.47, model × 0.10). So r rises because the true gradient shrinks. The rise is largest in **fc2
  (×6.5–10.4 in layers 3–5 and 12–21, ×14 in layer 2)** and, pooled, in layers 3–5 (×3.8–5.3) and 19–21 (×3.6–5.3). It
  is smallest in layer 0 (×1.5; its GDN in/out r even falls, ×0.18 / ×0.56), layer 10 (×1.07) and layer 23 (×1.5,
  MLP flat ×0.7–1.0, attention qkv ×8.8). From 1,901–2,000 to 2,301–2,400 each layer's r changes by ≤ 0.045 (and by
  ≤ 17%), except layer 0 (0.126 → 0.100) and layer 22 (0.283 → 0.193). That matches the whole model's plateau after
  ~1,100.

## 9. 9B consistency (jobs 5633937, 5633940; unit test 5633936)

**Question** (lead's brief 2026-12-14). Does 9B (whole-model r ≈ 0.18–0.22, §6) show the 0.8B bounce (signal lag-1
≈ −0.9, hill 0.7–0.9 of |g|²), with weaker alternation in the noisier kinds (MLP r 0.43–0.86), and does the bounce
weaken from step 500 to 1,000, where the 9B front recedes from 25% to 10%? Read-out: signal lag-1 ≤ −0.8 and hill
≥ 0.7 at both points = the same bounce; MLP signal lag-1 / hill vs attention; hill(1,001–1,024) vs hill(501–524),
whole model and per kind, with jackknife s.e.

**Recorder: a lag field in the norm-only mode, not full GRADSTAT.** Full GRADSTAT keeps, per Muon matrix a rank owns,
8 past reduced gradients (the buffer's bf16) plus the current clone, a float32 per-element EMA, and a pre-all-reduce copy
of the whole shard. On 9B a rank owns ≤ 0.97 G Muon values (stage 1: 0.93 G) in a shard of 1.04–1.44 G values (norm
files of 5604231), so that is ≈ 9 × 1.9 + 3.7 + 2.9 ≈ 24 GB more GPU memory, plus float32 temporaries of the
largest matrix (fc1, 100 M values, 0.4 GB each). Stage 1 already peaks at 67.6 GB allocated / 72.5 GB reserved
(5604231; 69.2 GB with the monitor, 5594477), and a fresh 9B start left 4.4 GiB HBM free on the last stage
(5567307, WORKLOG §16). It does not fit. Instead `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8` (patch set xdc-gradstat,
`_NormRecorder`): for every segment that is a whole Muon matrix (2-D, in the Muon optimizer's float16 groups, on the
rank that owns it and its momentum) also mm = |M|², gm = ⟨G, M⟩ (M = momentum before the step) and gg_l1/2/4/8 =
⟨G_t, G_{t−k}⟩. The last 8 reduced gradients live in pinned host memory in the buffer's bf16 (an exact copy):
8 × ≤ 1.95 GB ≈ 16–17 GB per rank, ~70 GB of a node's 870 GB. GPU: chunks of 16 M elements (~0.25 GB transient);
~10 GB host ↔ device per step, < 1 s of a 22–23.5 s step. Unit test `tests/test_xdc_gradnorms.py`
(`test_norm_lags`, `test_dot64_chunks`: all fields against float64 sums, nan exactly where a field is unavailable:
no momentum, a skipped step, partial / non-Muon / 1-D segments; host history; status counts).

**Estimators** as in §1–2 and §8. a = instance 0's own half-batch gradient, b = instance 1's (each instance writes
its own |own|²), G = (a + b)/2: ⟨a, b⟩ = 2|G|² − (|a|² + |b|²)/2, |d|² = (|a|² + |b|²)/4 − ⟨a, b⟩/2. The cross-step
fields come from instance 0; instance 1 writes the same ones (a check). The closure S + N = Σ|G|² holds by
construction here. S.e.: jackknife over groups of 2 steps (one up and one down step of the alternation).

**Runs.** The recipe of 5604231 / 5604242 (same checkpoints: 5567307's 500 and 5594477's 1,000; original schedule,
LR ≈ 3e-4 constant; GBS 512; GLOBAL_DP 2; PP 2; MBS 1; `checkpoint.fully_parallel_load=false`; `checkpoint.save=null`,
save interval 0; exit deadline at Slurm end − 3 min, USR1 at −120 s; requeue off; MAX_RESUBMITS 0; debug, 4 × 0:30)
plus the monitor `MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500 / 1000` (gain 0: measures only,
as 5594477; 5604231 / 5604242 had it off) and `GRADSTAT_LAGS=1,2,4,8`; 24 steps each. Code: scripts snapshot
`src-ff76b6eae61c`, Megatron snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-f4cbba61a852` (muon-zero1, muon-spectral,
xdc-gradstat; base patch 0002 = the double grad-sync fix, so stage-1 values are valid). Chain: unit test → a → b
(afterok); if one fails, the later ones stay pending with DependencyNeverSatisfied: cancel them.

| Job | What | Nodes × WALLTIME | Worst case (node-h) | Run dir (`/capstor/scratch/cscs/yqin/mbcscs/runs/`) |
|---|---|---|---:|---|
| 5633936 | unit test `tests/test_xdc_gradnorms.py` (debug) | 1 × 0:10 | 0.17 | – (log `logs/mbcscs-gradnorms-lags-unit-5633936.log`) |
| 5633937 | a) steps 501–524 from 5567307's checkpoint 500 (afterok:5633936) | 4 × 0:30 | 2.0 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gnorms-gdp2-max524-glags-from500` |
| 5633940 | b) steps 1,001–1,024 from 5594477's checkpoint 1,000 (afterok:5633937) | 4 × 0:30 | 2.0 | `…-max1024-glags-from1000` |
| | **Sum** | | **4.17** | |

Command (a; b: `MUON_ADAPT_STEP0=1000 MAX_STEPS=1024 EXP_SUFFIX=glags-from1000 DEPENDENCY=afterok:5633937`, load
`…-ev4-gdp2-max1000-ppmon-fix-from500/checkpoints`):

```bash
RR=/capstor/scratch/cscs/yqin/mbcscs/runs
DEPENDENCY=afterok:5633936 MODEL=9b PP=2 MBS=1 OPTIMIZER=muon-zero1 GLOBAL_DP=2 GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 \
MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500 MAX_STEPS=524 EVAL_INTERVAL=2000 FINAL_EVAL=0 \
SAVE_INTERVAL=0 WALLTIME=00:30:00 PARTITION=debug MAX_RESUBMITS=0 EXIT_MARGIN_MINS=3 EXIT_SIGNAL_SECS=120 \
SBATCH_NO_REQUEUE=1 EXP_SUFFIX=glags-from500 EXTRA="dist.distributed_timeout_minutes=90 train.exit_duration_in_mins=0 \
checkpoint.load=$RR/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon/checkpoints \
checkpoint.exit_on_missing_checkpoint=true checkpoint.fully_parallel_load=false checkpoint.save=null" ./launch.sh train 4 1T
```

`SUBMIT=0` token diff against 5604231's script: `--gradstat-norms-lags 1,2,4,8`, the eight `optimizer.muon_spectral_*`
monitor overrides, `PATCHES=muon-zero1,muon-spectral,xdc-gradstat`, train_iters 524, names, snapshot; a vs b: load
path, step0, train_iters. W&B key count 0 in both. **Timing**: 5604231 finished step 501 14.2 min after the start
(480 s first step), then 22.4 s per step; 24 steps with the monitor (+~1 s per step) and the lag fields ≈ 24–25 min,
deadline at 27 min. If the deadline fires, only rows after the last flush (every 10 rows) are lost: ≥ 20 steps stay.
**Fail-fast**: at iterations first + 1, 2, 4, 8 (502, 503, 505, 509) all ranks sum the matrices with cross-step fields
and the missing lag values; none tracked or any missing → RuntimeError, job FAILED, the next job never starts. A
missing momentum field is only logged (WARNING).

**Checks for the analysis task.**
- Each log: "successfully loaded … at iteration 500 / 1000"; lm loss ≈ 2.59 over 501–524 (5594477: 2.585 over
  501–520), ≈ 2.19 at 1,001+; last-stage `mem-max-allocated` ≤ ~70 GB (5594477: 69.2).
- "xdc_gradstat (norms): rank … cross-step fields (lags 1,2,4,8) for N of N Muon matrices" on every rank (N summed over
  one instance's ranks = 133); "gradstat norms lag check at iteration 502 / 503 / 505 / 509 … 0 lag values missing,
  0 momentum values missing".
- 16 ranks × 3 files (`norms_r<rank>_s0000501/511/521.npz`), "MAX_RESUBMITS reached", srun exit 0.
- The analysis's validation line PASS (stderr): 133 matrices per instance and step, whole segments, one stage each,
  `--split 16` consistent, instance 1 = instance 0 for |G|² and the cross-step fields.
- r per kind should match the norm runs (noise README "9B noise scale": 0.176 at 501–520, 0.223 at 1,001–1,020).

**Analysis** (login node, numpy, `python3`; synthetic self-test at start, river 0.1 / hill 0.8 recovered):

```bash
cd analysis/2026-12-14-signal-consistency; mkdir -p data/9b
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gnorms-gdp2
python3 scripts/consistency_9b.py --run from500:$R-max524-glags-from500/logs/gradnorms \
    --run from1000:$R-max1024-glags-from1000/logs/gradnorms --pp 2 --split 16 \
    --csv data/9b/blocks.csv --steps-csv data/9b/steps.csv > data/9b/tables.md 2> data/9b/run.log
```

Tables in `data/9b/tables.md`: 1 = whole model per time point (each run's 24 steps and its thirds; §1 layout),
2 = per kind (§2 layout, plus signal lag-2 / 4, cos(g,M), shares), 3 = stage 0 vs stage 1 (all matrices and per kind),
4 = per layer (Table 8.1 layout, the two time points side by side). Compare with §1's 401–500 / 501–600 and
901–1,000 rows. The monitor's front at the same steps: `<run>/logs/spectral_adapt`.

### 9.1 Results (2026-12-14; `data/9b/tables.md`, `data/9b/extra.md`, validation `data/9b/run.log`)

**Runs and checks.** 5633937 COMPLETED 18:31–18:51 (19:57 × 4 nodes = 1.33 node-h), 5633940 COMPLETED 18:55–19:14
(18:53 × 4 = 1.26 node-h), unit test 5633936 1:16 (0.02 node-h): **2.61 node-h** of the 4.17 worst case. Both runs
loaded at iteration 500 / 1,000 and ran 24 steps with 0 skipped and 0 nan iterations. lm loss mean 2.583 over 501–524
(5594477: 2.585 over 501–520), 2.189 over 1,001–1,024; LR 3.0e-4; max allocated 69.24 GB (last stage); srun exit 0,
"MAX_RESUBMITS reached". All 16 ranks report cross-step fields for all their Muon matrices (sum 266 = 2 × 133; stage 0
64, stage 1 69 per instance). The in-run lag checks at 502 / 503 / 505 / 509 and 1,002 / 1,003 / 1,005 / 1,009 each
report 266 matrices, 0 lag values missing and 0 momentum values missing; neither log has a momentum warning. Job a's
log ends with c10d TCPStore heartbeat warnings ("recvValue failed … Connection was likely closed") after the W&B
sync: teardown after the last step, srun exit 0. Analysis validation PASS: 48 files per run, 133 matrices per
instance and step, no partial segment, one stage each, `--split 16` consistent, instance 1 = instance 0 for |G|²
and the cross-step fields (max relative difference 0), share closure 6e-16. `data/9b/*` are from the 19:38 run of
the command above; `scripts/consistency_9b_extra.py` adds `data/9b/extra.md` (halves, step 520, absolute energies,
s.e. against jackknife group size).

**Cross-check with the norm-only runs** (same checkpoints, monitor off). r over the same steps: 501–520 0.174
(stage 0 0.170, stage 1 0.196) against 0.176 (0.172 / 0.197); MLP 0.426 against 0.43 (fc1 .515 / .516, fc2 .348 /
.349); GDN in 0.127 against 0.132. 1,001–1,020: 0.223 (0.191 / 0.515) against 0.223 (0.191 / 0.516); MLP 0.862
against 0.86. The per-step |G|² of layer 0's GDN in_proj matches 5604231 to 5e-5 at step 501 and to ≤ 2% at
502–519. The monitor (gain 0) and the lag recorder leave the trajectory as it was, up to run-to-run nondeterminism.

**Restart.** The host history starts empty at the resumed step. A lag-k average therefore uses the pairs (t−k, t)
for t = first + k … last: lag 1 has 23 pairs (502–524, 1,002–1,024), lag 2 has 22, lag 4 has 20 and lag 8 has 16
(509–524, 1,009–1,024). The momentum comes from the checkpoint, so cos(·, M) has all 24 steps. No transient is
visible. At the first step cos(g,M) is −0.337 / −0.378, against block medians of −0.33 / −0.37. The first lag-1
pairs (−0.845 at 502, −0.909 at 1,002) lie inside the per-step spread. At 1,001–1,024 the two halves agree within
s.e. in every kind (model: r 0.218 / 0.221, signal lag-1 −.90 / −.90, hill .83 / .82, cos(g,M) −.37 / −.37). At
501–524 they agree in every kind except GDN in and the pools that contain it, and that difference comes from one
step.

**Step 520: a one-step common-mode spike in layer 0's GDN in_proj** (measured). Its signal energy ⟨a,b⟩ is 8.3e-3
at step 520, against 3.7e-5 to 1.3e-4 at the other 23 steps (≈ ×180 their median). Its noise |d|² stays the same
(8.8e-5; neighbours 8.6–9.2e-5). So both half-batches carry the same large component. A single outlier sequence
would show up as noise instead. The spike is unrelated to the alternation: GDN-in signal lag-1 is −0.33 / −0.34 for
the pairs (519, 520) and (520, 521) and −0.85 … −0.89 elsewhere; lag-2 is 0.22 for both (518, 520) and (520, 522).
Step 521 is normal again. The same spike appears in the norm-only run 5604231 at step 520 (6.4e-3 there, monitor
off; `data/9b/step520_layer0_in.txt`), so it belongs to step 520's batch and weights, not to the recorder or the monitor. Whole model at step 520:
\|g\|² = 1.86 × the run's median step, r 0.091, signal lag-1 −0.58 / −0.60 for the two pairs that contain it. The
loss (2.566) and the global grad norm (0.373; mostly non-Muon parameters) show no spike. The cause was not
determined. The spike biases the 501–524 block. "Without 520" below drops step 520's own terms and every lag pair
that contains it. It is also why layer 0 is flagged "?" at 501–524, and why the norm-only README saw unequal GDN
in_proj halves at 500.

Table 9.1. Whole model per time point, next to 0.8B GBS 512 (§1). ± = jackknife s.e. (12 groups of 2 steps).

| model, steps | LR | r | noise share | cos(G,g) | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 | cos(G,M) / cos(g,M) | river / hill / rest (of \|g\|²) | river / hill / rest (of \|G\|²) |
|---|---|---|---|---|---|---|---|---|---|
| 9B 501–524 | 3e-4 | 0.172 ± .008 | .15 | .92 | −.70 / .52 / .13 / .01 | −.83 ± .02 / .62 / .15 / .01 | −.30 / −.33 ± .01 | −.11 / .72 ± .02 / .38 | −.09 / .61 / .48 |
| 9B 501–524 without 520 | 3e-4 | 0.179 ± .006 | .15 | .92 | −.73 / – / – / – | −.86 ± .004 / .64 / .16 / – | – / −.33 | −.11 / .75 ± .01 / .36 | – |
| 9B 1,001–1,024 | 3e-4 | 0.220 ± .008 | .18 | .91 | −.73 / .61 / .36 / .02 | −.90 ± .003 / .75 / .43 / .03 | −.34 / −.37 ± .005 | −.07 / .82 ± .004 / .25 | −.06 / .67 / .39 |
| 0.8B 401–500 | 3e-4 | 0.054 | .05 | .97 | −.79 / .56 / .12 / .01 | −.84 / .59 / .13 / .01 | −.48 / −.49 | −.12 / .71 / .41 | −.12 / .68 / .44 |
| 0.8B 501–600 | 3e-4 | 0.070 | .07 | .97 | −.78 / .58 / .18 / −.02 | −.83 / .62 / .19 / −.02 | −.47 / −.48 | −.11 / .73 / .38 | −.10 / .68 / .42 |
| 0.8B 901–1000 | 3e-4 | 0.129 | .11 | .94 | −.80 / .68 / .39 / .02 | −.90 / .77 / .44 / .02 | −.44 / −.47 | −.07 / .83 / .23 | −.06 / .74 / .32 |

Thirds of the 24 steps (`tables.md` table 1): at 1,001–1,024 all three give signal lag-1 −.90 and hill .82–.83. At
501–524 the first two give −.85 / −.86 and hill .75, and the last third (517–524, with step 520) gives −.78 ± .06 /
.68 ± .05; without step 520 that third gives −.87 ± .01 / .76 ± .01.

Table 9.2. Per kind (§2 layout). QKV is one fused Muon matrix (Q, K, V, gate), so it can't be split. MTP = all 5
matrices of the MTP layer. In brackets: GDN in at 501–524 without step 520. The s.e. of signal lag-1 and hill is
≤ 0.01 in every cell except GDN in at 501–524 (± 0.08 with step 520).

| steps | qty | attn qkv | attn proj | gdn in | gdn out | fc1 | fc2 | mtp |
|---|---|---|---|---|---|---|---|---|
| 9B 501–524 | r | .058 ± .005 | .080 ± .003 | .128 ± .021 (.149 ± .007) | .148 ± .005 | .506 ± .012 | .343 ± .008 | .076 ± .002 |
| | whole / signal lag-1, hill | −.84 / −.89, .79 | −.79 / −.85, .73 | −.65 / −.73, .63 (−.75 / −.86, .74) | −.75 / −.86, .74 | −.55 / −.82, .73 | −.63 / −.85, .76 | −.83 / −.89, .83 |
| | signal lag-2 / 4, cos(g,M) | .69 / .25, −.54 | .60 / .08, −.45 | .53 / .09, −.31 (.63 / .11, −.34) | .62 / .09, −.36 | .64 / .21, −.22 | .67 / .26, −.25 | .77 / .47, −.46 |
| | share of \|g\|² / noise | .144 / .049 | .071 / .033 | .259 / .192 | .310 / .267 | .086 / .251 | .097 / .194 | .033 / .014 |
| 9B 1,001–1,024 | r | .095 ± .005 | .131 ± .005 | .157 ± .007 | .168 ± .007 | .802 ± .027 | 1.009 ± .042 | .176 ± .008 |
| | whole / signal lag-1, hill | −.84 / −.93, .86 | −.79 / −.89, .80 | −.78 / −.90, .83 | −.77 / −.90, .81 | −.46 / −.84, .79 | −.42 / −.85, .81 | −.76 / −.89, .85 |
| | signal lag-2 / 4, cos(g,M) | .79 / .49, −.56 | .72 / .36, −.51 | .76 / .46, −.46 | .72 / .37, −.43 | .74 / .43, −.19 | .77 / .49, −.18 | .81 / .53, −.39 |
| | share of \|g\|² / noise | .228 / .098 | .099 / .059 | .277 / .198 | .272 / .207 | .086 / .315 | .024 / .111 | .014 / .011 |
| 0.8B 401–500 | r | .019 | .020 | .095 | .087 | .102 | .053 | .027 |
| | whole / signal lag-1, hill | −.86 / −.88, .77 | −.83 / −.84, .72 | −.71 / −.78, .63 | −.67 / −.73, .61 | −.76 / −.83, .71 | −.82 / −.86, .74 | −.84 / −.86, .76 |
| 0.8B 901–1000 | r | .046 | .064 | .136 | .190 | .324 | .192 | .076 |
| | whole / signal lag-1, hill | −.90 / −.94, .88 | −.86 / −.92, .84 | −.79 / −.89, .82 | −.63 / −.75, .67 | −.66 / −.87, .82 | −.76 / −.91, .84 | −.86 / −.92, .88 |

Table 9.3. Stage 0 (layers 0–15) and stage 1 (layers 16–31 + MTP), fixed base (patch 0002).

| steps | stage (matrices) | r | whole lag-1 | signal lag 1 / 2 / 4 | river | hill | cos(g,M) | share of \|g\|² / noise |
|---|---|---|---|---|---|---|---|---|
| 501–524 | 0 (64) | .168 ± .010 | −.70 | −.82 ± .03 / .59 / .09 | −.11 | .70 ± .03 | −.33 | .830 / .808 |
| | 0 without 520 | .176 ± .008 | −.73 | −.86 ± .004 / .62 / .10 | −.12 | .74 ± .01 | −.33 | – |
| | 1 (69) | .195 ± .004 | −.73 | −.87 ± .004 / .74 / .42 | −.06 | .81 ± .01 | −.33 | .170 / .192 |
| 1,001–1,024 | 0 (64) | .189 ± .007 | −.76 | −.90 ± .004 / .75 / .42 | −.08 | .82 ± .004 | −.40 | .902 / .774 |
| | 1 (69) | .508 ± .019 | −.58 | −.88 ± .004 / .80 / .53 | −.04 | .84 ± .01 | −.25 | .098 / .226 |

The stages agree. The same kind on the two stages has signal lag-1 within 0.05, except GDN in at 500 (−.72 against
−.85, step 520). Stage 1's hill is higher by 0.04–0.11 at 500 (GDN in 0.16, step 520) and by 0.01–0.05 at 1,000, and its alternation lasts
longer (signal lag-4 .42 against .09 at 500). The noise differs: stage 1's r grows ×2.6 from 500 to 1,000 against
×1.12 on stage 0, as in the norm runs (2.62 / 1.11). At 1,000, r on stage 1 / stage 0 is ×3.8 for qkv, ×3.9 for proj,
×1.8 for GDN in, ×2.1 for GDN out and ×1.5 for fc1. fc2 goes the other way (×0.38): it is noisier on stage 0 (1.77
against 0.68). Signal lag-1 is continuous across the boundary (layers 14 / 15 / 16 / 17: −.92 / −.92 / −.88 / −.92 at
1,000). The 35B stage-1 artefact (double grad sync) does not recur.

Table 9.4. Per layer, compact (layers pooled per row; ranges over the layers of a row; full table: `data/9b/tables.md`
table 4). 9B has 32 decoder layers: attention (A) at 3, 7, …, 31 (every 4th), GDN (G) at the others. "?" =
unreliable (layer_profiles rule): only layer 0 at 501–524, because of step 520.

| layers | r 501–524 | r 1,001–1,024 | signal lag-1 (500 / 1,000) | hill (500 / 1,000) | whole lag-1 (500 / 1,000) | cos(g,M) (500 / 1,000) | share of \|g\|² (500 / 1,000) |
|---|---|---|---|---|---|---|---|
| 0 (G) | .341? | .295 | −.64? / −.89 | .54? / .80 | −.48? / −.68 | −.17? / −.31 | .164? / .101 |
| 1–2 (G) | .32–.37 | .10–.44 | −.84…−.85 / −.85…−.90 | .72 / .76–.82 | −.62…−.64 / −.59…−.82 | −.24…−.27 / −.27…−.58 | .041 / .134 |
| 3, 7, 11 (A) | .08–.11 | .11–.15 | −.87…−.89 / −.89…−.92 | .73–.80 / .80–.87 | −.78…−.83 / −.79…−.83 | −.41…−.50 / −.43…−.54 | .191 / .303 |
| 4–10 (G) | .08–.17 | .19–.39 | −.86 / −.85…−.90 | .73–.74 / .77–.82 | −.73…−.80 / −.61…−.75 | −.37…−.50 / −.30…−.41 | .343 / .244 |
| 12–19 (A 15, 19) | .14–.27 | .21–.59 | −.84…−.86 / −.88…−.92 | .74–.76 / .83–.88 | −.66…−.75 / −.55…−.77 | −.26…−.38 / −.23…−.36 | .126 / .152 |
| 20–28 (A 23, 27) | .21–.46 | .79–1.28 | −.81…−.87 / −.80…−.86 | .73–.82 / .77–.82 | −.55…−.72 / −.36…−.48 | −.22…−.32 / −.16…−.21 | .049 / .023 |
| 29–31 (A 31) | .08–.17 | .20–.51 | −.88…−.91 / −.86…−.91 | .83–.86 / .82–.86 | −.75…−.84 / −.57…−.75 | −.36…−.48 / −.25…−.38 | .053 / .028 |
| MTP | .076 | .176 | −.89 / −.89 | .83 / .85 | −.83 / −.76 | −.46 / −.39 | .033 / .014 |
| attention layers, pooled | .108 | .161 | −.88 / −.91 | .77 / .84 | −.79 / −.78 | −.42 / −.43 | .263 / .365 |
| GDN layers, pooled | .201 (.212 without 520) | .255 | −.81 (−.85) / −.89 | .70 (.74) / .81 | −.67 (−.70) / −.71 | −.30 / −.35 | .704 / .621 |

Depth (measured):
- *Noise.* r is low in layers 3–11 and at the top (29–31, MTP). It is high in layers 0–2 and highest in the deep GDN
  block 20–28. From 500 to 1,000 it grows most in layers 20–28 (×2.4–4.3, up to 1.28 in layer 22). Layer 1 is the
  exception: its r falls 0.365 → 0.099 while its share of \|g\|² rises 0.021 → 0.123.
- *Bounce.* The signal bounce is nearly flat with depth: signal lag-1 −.81 … −.91 at 500 (without layer 0) and
  −.80 … −.92 at 1,000. At 500 the hill share and signal lag-2 rise with depth (hill .72–.74 in the GDN layers 1–10 to
  .81–.86 in 27–31; lag-2 .59 → .82). At 1,000 the bounce is strongest in layers 11–15, 17 and 31 (hill .86–.88). It is
  weakest in the noisy deep GDN layers 21–28 (.77–.79) and in the shallow layers 2 and 4 (.76–.77). The
  whole-gradient lag-1 follows r: −.36 in layers 22, 25 and 26 at 1,000 (r ≈ 1.2), against −.83 in layer 7.
- *Attention against GDN.* Attention layers bounce a little more strongly than their GDN neighbours, with hill
  higher by 0.02–0.07 (layer 7 against 6 and 8, layer 11 against 10 and 12, at both points) and a more negative
  cos(g,M). Pooled: signal lag-1 −.88 against −.85 (without 520) and −.91 against −.89; hill .77 against .74 and
  .84 against .81. 0.8B has the same order (§8). In the deep noisy block, attention layers 19, 23 and 27 have the
  high r of their neighbours.
- *Where the signal is.* At 1,000, layers 0, 1, 3 and 7 hold 46% of \|g\|² and stage 0 holds 90%. Layers 20–28
  together hold 2.3%.

**Absolute energies** (`extra.md` §3; mean per step, ratio 1,000 / 500, s.e. by the delta method). Whole model:
\|g\|² 9.1e-3 → 2.8e-3 (**×0.31 ± 0.02**; ×0.32 without 520). tr Σ/B 1.58e-3 → 6.1e-4 (**×0.39 ± 0.01**). r ×1.27
± 0.08 (norm runs: 1.26). Per kind (S× / N×): qkv .48 / .79, proj .43 / .70, GDN in .33 / .40, GDN out .27 / .30,
fc1 .31 / .49, fc2 .08 / .22 (r ×2.9), MTP .13 / .30. Stage 0 .33 / .37 (r ×1.12), stage 1 .17 / .46 (r ×2.6).
0.8B over 401–500 → 901–1,000 (`layer_blocks.csv`): S ×0.14, N ×0.34, r ×2.4.

**S.e.** Jackknife over 12 groups of 2 steps (one up and one down step). Model s.e. with groups of 1, 2, 3, 4 and 6
steps (`extra.md` §4): at 1,000, r ± 0.006–0.010, signal lag-1 ± 0.0014–0.0028, hill ± 0.002–0.005; at 500 (with
step 520) signal lag-1 ± 0.018–0.035, hill ± 0.016–0.030. The group size changes the s.e. by up to ~2×. Per-step
terms are correlated in time, so these s.e. may be low by up to ~2× (§8). Unreliable cells: layer 0 at 501–524, the
last third 517–524, and every 501–524 cell that contains GDN in, unless "without 520" is used.

**Reading.**
- **9B shows the 0.8B deterministic bounce.** Signal lag-1 is −0.83 (−0.86 without step 520) at 500 and −0.90 at
  1,000; hill is 0.72 (0.75) and 0.82 of \|g\|². The read-out criteria (≤ −0.8, ≥ 0.7) are met at both points. The
  signal lag profile matches 0.8B at the same steps: −.83 / .62 / .15 at 501–524 against −.83 / .62 / .19 at 0.8B
  501–600, and −.90 / .75 / .43 at 1,001–1,024 against −.90 / .77 / .44 at 901–1,000. The alternating part is
  signal: 61% / 67% of \|G\|² alternates, against a noise share of 15% / 18%. That is 4.1× / 3.7× the noise energy,
  against 13.6× / 6.7× at 0.8B (401–500 / 901–1,000).
- **In the noisier kinds the signal bounce is only a little weaker, but the minibatch gradient's bounce is much
  weaker.** MLP r is 0.34–0.51 at 500 and 0.80–1.01 at 1,000. Its signal lag-1 is −.82 / −.85 and −.84 / −.85
  (fc1 / fc2), with hill .73 / .76 and .79 / .81. Attention qkv has −.89 / −.93 with hill .79 / .86. At 1,000,
  hill is .79–.86 across kinds whose r spans ×10 (.095–1.01). The MLP's whole lag-1, though, is −.55 / −.63 at
  500 and −.46 / −.42 at 1,000, against −.84 for qkv: in fc2 (r ≈ 1) the noise roughly halves the bounce visible
  in G. 0.8B fc1 at 901–1,000 behaves the same way (r .32, whole −.66, signal −.87). cos(g,M) follows r, from
  −.54 / −.56 (qkv) to −.18 … −.25 (fc1 / fc2).
- **The bounce gets stronger from 500 to 1,000.** Whole model: signal lag-1 −.86 → −.90 (without 520), hill .75 →
  .82, signal lag-4 .16 → .43 (the alternation lasts longer). Hill rises in every kind: qkv +.07, proj +.07,
  GDN in +.09 (without 520), GDN out +.07, fc1 +.06, fc2 +.05, MTP +.02. It also rises on both stages (.74 → .82,
  .81 → .84). The whole lag-1 stays at −.73 because the noise share rises from .15 to .18. 0.8B moves the same way
  over 401–500 → 901–1,000 (hill .71 → .83, lag-4 .13 → .44). So the 9B clean-hop front recedes from 25% to 10%
  while the signal alternation in the gradient gets stronger. *Inferred:* the recession comes from the noise
  relative to the hop amplitude in the monitor's bins (r ×1.27 whole, ×1.6–2.9 in the MLP, ×2.6 on stage 1), as
  H1 of the noise README says, not from a weaker bounce.
- **Signal energy falls faster than noise energy at 9B too, but by much less than at 0.8B:** S ×0.31 against N
  ×0.39 (r ×1.27), where 0.8B has S ×0.14 against N ×0.34 (r ×2.4). Both fall in every kind and on both stages,
  the signal faster. The gap is largest in fc2 (×0.08 / ×0.22) and on stage 1 (×0.17 / ×0.46), and smallest in
  GDN out (×0.27 / ×0.30) and on stage 0 (×0.33 / ×0.37). As at 0.8B, absolute noise falls everywhere: r rises
  because the true gradient shrinks.
- **cos(g,M) is weaker at 9B** (−.33 / −.37 against −.49 / −.47). *Inferred:* the larger noise share. M averages
  noise over many steps while the alternating signal largely cancels in it. The per-kind order (most negative where
  r is smallest) fits this.
- **Step 520** (above) is a one-off, common-mode signal spike in one matrix. It shows that a block mean over 24
  steps can be moved by a single step. Its removal changes the 500 numbers by ≤ 0.03 (whole model).

**Measured against inferred.** *Measured:* every r, lag cosine, cos(·,M), river / hill / rest share and absolute
energy above. Also measured: the step-520 spike (in both runs), the r agreement with the norm runs, and the absence
of a restart transient. *Inferred:* that the alternation is deterministic hop dynamics rather than noise-driven,
from its energy relative to the noise and by analogy with the 0.8B traces. 9B has no placebo and no rank bins,
because the norm recorder keeps no per-direction data, so hop directions and the rest are not separated. Also
inferred: that the front recession is noise-driven; the cause of step 520; and the reason cos(g,M) is weaker. As in
§1, the signal lag includes the true gradient's response to step t's noise kick. At noise shares of 0.15–0.18 that
term is assumed small (GBS-16 evidence, §3).

**Caveats.** 24 steps per point (23 / 22 / 20 / 16 pairs for lags 1 / 2 / 4 / 8), one seed and one data order, two
time points. The monitor ran (gain 0, measuring every 4 steps); the trajectory matches the monitor-off norm run to
≤ 2% (layer 0 in_proj \|G\|²). The 0.8B comparison is at matching steps, but the model differs and 0.8B's 401–500
is the end of its warmup. QKV is fused. The s.e. may be low by up to ~2×.

## Files

- `scripts/gradstat_consistency.py`: login node, numpy (`python3`). Input: full GRADSTAT directories. Output:
  `data/gradstat_tables.md` (whole model per run, per kind for each quantity), `data/gradstat_blocks.csv` (all
  blocks × kinds × runs), `data/gradstat_steps.csv` (per step). Command at the top of the script; run as
  `python3 scripts/gradstat_consistency.py --run gbs512:512:<5553596>/logs/gradstat --run gbs512-2400:512:<5564347>/…
  --run gbs64:64:<5586058>/… --run gbs16:16:<5586057>/… --csv data/gradstat_blocks.csv --steps-csv
  data/gradstat_steps.csv > data/gradstat_tables.md` (2.5 min).
- `scripts/trace_consistency.py`: GPU part (job 5631716, log `logs/mbcscs-sigcons-5631716.log`; self-test at
  start) → `data/trace/tc_w<first>_p<proc>.npz`. Summary on the login node: `python3 scripts/trace_consistency.py
  --summarize data/trace --csv-dir data > data/trace_tables.md` → `data/trace_whole.csv` (lags 1–20 whole / signal
  / placebo per window and kind), `data/trace_bins.csv` (per window, half-window, kind, bin; also the pseudo-bins
  diag / offdiag / whole), `data/trace_summary.log` (replay errors). `--summary-selftest` checks the summary on
  synthetic river + hill + noise data. The npz files (`data/trace/`, 117 MB) hold the per-part Gram matrices, so
  other window statistics need no GPU.
- `scripts/consistency_9b.py` (§9): login node, numpy (`python3`). Input: the norm files of both instances with the
  cross-step fields (`GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8`). Converts them to `gradstat_consistency`'s arrays and
  uses `layer_profiles`' estimators and jackknife; synthetic self-test at start (`--selftest` alone). Command in §9.
  Outputs `data/9b/tables.md` (tables 1–4), `blocks.csv`, `steps.csv`, `run.log` (validation).
- `scripts/consistency_9b_extra.py` (§9.1): login node, numpy, < 1 s. Uses `consistency_9b`'s reader and
  `layer_profiles`' estimators. Command: `python3 scripts/consistency_9b_extra.py --run from500:<a>/logs/gradnorms
  --run from1000:<b>/logs/gradnorms --pp 2 --event from500:520 > data/9b/extra.md 2> data/9b/extra_run.log`.
  `data/9b/extra.md`: steps per lag, first and second half (per kind, stage, layer type), step 520 (per-step S/median
  and lag-1 around it, block with and without the step), absolute S / N and their ratios, s.e. against jackknife
  group size.
- `scripts/step520_norms_check.py` (§9.1, step 520): per-step \|G\|², S, N of the matrices matching a regex in the
  norm-only run 5604231 and the lag run 5633937 (login node, numpy) → `data/9b/step520_layer0_in.txt` (layer 0
  GDN in_proj).
- `scripts/readme_tables.py`: the compact tables of §4–5 → `data/readme_tables.md` (also per kind).
- `scripts/uphill_vs_rho.py`: uphill share against the per-bin 2/√r → `data/uphill_vs_rho.md`.
- `scripts/layer_profiles.py` (§8): login node, numpy (`python3`, 1.3 min). It imports `load`/`pooled` from
  `gradstat_consistency.py` and runs a synthetic self-test at start (cell sums = `pooled`, jackknife = delta method).
  Command: `python3 scripts/layer_profiles.py --run <5553596>/logs/gradstat --run <5564347>/logs/gradstat --csv
  data/layer_blocks.csv --flip-csv data/layer_flip.csv --steps-csv data/layer_steps.csv --readme-md
  data/layer_readme_tables.md > data/layer_tables.md 2> data/layer_run.log`. Outputs:
  - `data/layer_tables.md`: per block, rows pooled and per kind with ± s.e.; r growth with its N/S split; flip steps;
    smoothed signal lag-1 around both flips.
  - `data/layer_blocks.csv`: every block × row × kind, with all estimators, s.e., the unreliable flag and the
    absolute per-step S, N.
  - `data/layer_flip.csv`, `data/layer_steps.csv` (per step ≤ 400, 5 MB), `data/layer_readme_tables.md` (the
    tables of §8).
  - `data/layer_run.log`: self-test, s.e. inflation by grouping, cross-check against `gradstat_blocks.csv`.
- Job 5631716: debug, 1 node, 7:03 elapsed (0.12 node-h), COMPLETED; GPU self-test PASS; momentum replay error
  4e-4 to 7e-3.
