# Why Muon's step ping-pongs: the theory, checked on a toy model

2026-12-09. Toy simulations: jobs 5584985 (`toy/data/`) and 5585106 (`toy/data_r2/`), 1 debug node each, CPU
numpy. Full check list and FAIL classification: `toy/LOG.md` (Parts 1–3). Figures: `toy/figures/F1`–`F7`, made
from the CSVs by `toy/scripts/make_toy_figures.py` on the login node. Measured models: `RUNS.md`,
`data/0.8b/NOTES.md`, `data/35b-constlr-1500/`, `../2026-12-09-muon-boundary-layer/RESULTS.md` (WORKLOG §18).

## Summary

**What holds.** In a fixed direction with local curvature h, Muon's sign step of length cη has one ideal end
state: the period-2 hop x = δ ± cη/2. Its excess loss h(cη)²/8 is a hard lower bound for any rule that takes
steps of fixed length. The momentum filter lets the hop exist only for centre offsets |δ| < H(−1)·cη/2 =
0.037 cη. The reversal lag μ²/(1−μ) = 18.05 steps and the first overshoot of 18.55 cη match the toy exactly.
The identity "slope after = slope before − c·h·η" holds to 0.2–0.4%. The boundary layer (stability limit
k < 1.345, deadbeat at k = 1), the small-ρ noise numbers, the sharpness penalty of the hop (h·c² law, y-gradient
formula) and the matrix rank fronts (they move down in warmup, hold at constant η, move up in the decay) are
all confirmed.

**What was corrected.**
- A hop that exists is not always reached. Heavy ball never reaches it. Nesterov's in-band starts mostly do,
  but other starts end in period 4–64 cycles.
- The transient is a sequence of shrinking swings, about 80 steps for Nesterov, not an e^(−t/20) decay.
- Measured along the update's own sign, after/before is exactly −1 in any stationary state. The predicted
  +0.9 at small ρ is refuted: the cross-fit monitor reads −0.22.
- A clean hop (uphill ≥ 0.9) needs ρ = hη/s ≈ 10, not 2–5.
- The residual-hop amplitude is amplified by the linear part of the rule.
- The boundary layer removes the chatter only in the top rank bins. Below them c ≈ 1, even with the true
  curvature.

**Part 4 (2026-12-10, "Part 4 results" below) narrowed the open items.**
- 7-step reversal: two candidates give ~7 on their own. Either the far side of the minimum is ~8× sharper
  (lag ≈ 18/√r), or the direction is young (momentum from ~0 about 10 cη before the crossing gives 6.6).
  Rotating bases give 10. NS5 gain < 1, weight decay and noise do not shorten the lag.
- Boundary layer on a re-sharpening landscape: **confirmed as a mechanism**. In a valley where Muon flattens the
  top row 20×, a fixed shortening c = 0.2 re-sharpens it 7.6× and leaves |after| at 1.39× Muon's (uphill 0.998,
  ratio −0.95, the 0.8B signature). The loss lead fades as in 0.8B. An adaptive BL stays below Muon.
- Why c = 1 below the top bins: the noise-edge hypothesis is **refuted**. With the noise removed from s, the
  blind zone stays. The cause is the slow offset of the hop centre, which the momentum passes at gain 1 instead
  of 0.074. The blind zone widens with matrix size.
- Batch size: the front follows B_noise/B, and only through ρ: h-fall ≡ σ-growth, and nothing recedes at fixed
  σ. The map depends on the curvature spectrum. It reproduces the collapse at B_noise/B of a few and the 35B
  experts' rank 1 → none at 2.6 → 3.9 (p = 0.5), but no single spectrum fits the 0.8B dial and 35B dense at
  once.

**What is open.**
- Which of the two 7-step mechanisms (asymmetry or young directions) holds in the real runs. Test: per-slot
  secant curvature before and after the crossing, and the age of the slot's sign.
- How deep Muon's flattening of the top directions is in 0.8B. The re-sharpening explanation needs D ≳ 10–20.
- The real curvature spectrum per matrix kind, which sets the map from B_noise/B to front depth.
- A BL estimator that sees the alternating part of the gradient (after − before) instead of s.

| Claim | Verdict | Toy numbers (class from `toy/LOG.md` Part 2) | Figure |
|---|---|---|---|
| C1 hop, band | existence **confirmed**, capture **modified** | bands exact; P2 share 0.0715 vs H(−1) = 0.0744 (Nest), HB 0/2000 from far (c) | F2, F1 b–d |
| C2 transient | lag/overshoot **confirmed**, settling **refuted** | lag 18.05, overshoot 18.55 / 19.50; final cycle after 80 (Nest) / 161 (HB) steps (c; old "20" a) | F1 |
| C3 identity | **confirmed**; +0.9 **refuted** | E[x sign N] = cη/2 to 0.2%; cross-fit ratio −0.22 at ρ = 1e−3 (a) | F3 a |
| C4 boundary layer | **confirmed**; residual hop **modified** | k* = 1.345; deadbeat; k_eff = k h/ĥ; amplitude αcη/(2(1−0.744(1−α)k)) exact (b) | F4 |
| C5 noise regimes | small ρ **confirmed**, thresholds **modified** | 0.306 / 0.383 / 1.218 / 2.721; clean hop from ρ ≈ 10 (c) | F3 |
| C6 sharpness penalty | **confirmed** (centred hop), **modified** (lattice) | h c² law to 0.02%; y-gradient error 1.7e−6; h·c ratio 0.88 / 0.59, not pinned (b, c) | F5 |
| C7 rank fronts | **confirmed**; BL **modified** | front down in warmup, still at constant η, up in decay; BL acts on top bins only (c, d) | F6, F7 |
| P4 open items | (a) narrowed; (b) **confirmed** as mechanism; (c) noise edge **refuted**; (d) front ∝ B_noise/B via ρ **confirmed**, map spectrum-dependent | lag 7.05 (r = 8) / 6.6 (x₀ = 10); \|after\| 1.39× at D = 20, c = 0.2; clean-s BL same blind zone; h-fall ≡ σ-growth, fixed σ holds | – |

## Model and notation

Scalar toy: x = distance to the optimum along one fixed direction, loss ½hx², gradient g = hx + ξ with
ξ ~ N(0, s²), update x ← x − cη·sign(N). Nesterov in Megatron's lerp form, μ = 0.95:
M_t = μM_{t−1} + (1−μ)g_t, N_t = (1−μ²)g_t + μ²M_{t−1}. Units h = cη = 1, so ρ = hη/s = 1/s. Two "datacenters"
draw independent noise. The update uses their mean. The monitor takes the direction sign(N^a) from one datacenter.
"Before" is the other datacenter's gradient along that direction, "after" the next synced gradient
(as in `trace_rank.py`). Uphill share = P(after < 0).

**Filter.** N = H(z)·g with

  H(z) = (1−μ)(1+μ−μz⁻¹)/(1−μz⁻¹): pole at μ, zero at μ/(1+μ).

- H(1) = 1: a constant gradient passes.
- H(−1) = (1−μ)(1+2μ)/(1+μ) = 0.0744: what passes of a signal that alternates every step. Heavy ball
  (N = M) has (1−μ)/(1+μ) = 0.0256; no momentum has 1.
- |Im H(i)| = 0.0237 (heavy ball 0.0250) sets the period-4 band.
- Lag behind a ramp (DC group delay): μ/(1−μ) from the pole minus μ from the zero = μ²/(1−μ) = 18.05 steps.
  Heavy ball μ/(1−μ) = 19, no momentum 0.

## C1. The hop and its band

**Math.**
- A period-2 orbit x = δ ± a with steps of ±cη needs 2a = cη.
- In the stationary state N = h·δ·H(1) ± h·a·H(−1). Its sign alternates with x iff H(−1) > 0 and
  |δ| < H(−1)·cη/2.
- Excess loss over the orbit: h(cη)²/8 · (1 + 4δ²/(cη)²).

**Lower bound.** Consecutive iterates differ by exactly cη, so x_t² + x_{t+1}² ≥ (cη)²/2. Equality holds only at
±cη/2. Hence the mean x² over any orbit is ≥ (cη)²/4. No momentum, filter or look-ahead can beat the centred
hop. Only a shorter step (smaller c) or a step that is not a pure sign can.

**Lattice (desk analysis, Part 1).** At constant η, x stays on x₀ + cη·ℤ, so the offset q = x₀ mod cη is
conserved. The hop centre is fixed by q (δ = q − ½), and the hop exists only for the share H(−1) of offsets. A
period-4 orbit (0, −cη, 0, +cη) + q exists for |q| < |Im H(i)| (Nesterov 0.0237).

**Toy verdict** (F2, `data/c1_lattice.csv`, 2,000 offsets × far/near start, s = 0).
- Existence is exact. No P2 or P4 lane ever lies outside its band, and the hop centre and loss match to 1e−15.
  Nesterov shares: P2 0.0715 (H(−1) = 0.0744), P4 0.0475 (2|Im H(i)| = 0.0474).
- **Capture is not guaranteed (class c).** Heavy ball from far reaches the hop in 0 of 52 in-band lanes; they end
  in period 14. Its loop phase stays within 1.5–9° of −180° for periods 4–20, so long swings barely decay.
  Nesterov stays ≥ 25° away and reaches the hop from 143 of 148 in-band offsets (the most centred 5 are caught
  by a period-6 orbit).
- Final periods (Nesterov far, 2,000 lanes): 2: 143, 4: 95, 6: 125, 8: 85, 10: 128, 12: 51, ≤ 64: 1,159,
  none: 214.

**Corrected statement.** The ±cη/2 hop is the optimal and the only period-2 end state, but at constant η it is
reached only from the share H(−1) of starting offsets. Elsewhere a noise-free Nesterov ends in longer cycles of
amplitude ≥ cη. Warmup helps only lanes already near the optimum during the ramp (P2 share 0.12–0.17 vs 0.076).
With noise the lattice is lost, and the relevant question becomes C5's.

## C2. Only a cycle and a transient

**Math.** Far away with ramp-steady momentum, N lags the gradient by τ = μ²/(1−μ) steps. After x crosses 0 the
step keeps its sign for τ more steps, so the first overshoot is τ + ½ cη (lattice offset). The prediction was
that the overshoot would then decay with a time constant ≈ 1/(1−μ) = 20 steps.

**Toy verdict** (F1, `data_r2/c2_*.csv`, s = 0).
- Lag 18.05 (Nesterov), 19.0 (heavy ball), 0 (no momentum). Overshoot 18.55 / 19.50 / 0.50 cη: exact.
- **No exponential settling (class c; the old "order 20" checks are class a).** The transient is a sequence of
  swings: Nesterov lane 0 has extremes 19, 10, 6, 4, … cη, each swing lasting ≈ 2A + τ steps.
- Nesterov enters its final cycle a median 80 steps after the first crossing (IQR 78–84, max 135, 64 lanes).
  The final period is 2 in only 5 of the 64 lanes; 54 end within 1.5 cη.
- Heavy ball: 161 steps, into period 10–36 cycles.
- **Warmup** shortens the lag only when the crossing happens during the ramp: Nesterov 14.5 (Tw = 100, crossing
  mid-ramp) … 17.9 (Tw = 1000, crossing at the end). The overshoot in units of η at the crossing is 16.8–18.4
  (vs 18.55).

**Real models.** The real step reversed ~7 steps after the gradient turned. That is 2–2.5× faster than any toy
variant. A single fixed direction with μ = 0.95 cannot produce 7 (it would need μ ≈ 0.88). This stays open.
Candidates are the directions turning (the real "direction" is a rank slot of N, not a fixed eigenvector) and
non-quadratic loss.

## C3. The measurement identity

**Math.** The noise of step t+1 is independent of N_t, so

  slope after = sign(N_t)·g_{t+1} = h·x_t·sign(N_t) − c·h·η + noise.

Its mean is h·d − c·h·η with d = E[x·sign N], and the cross-fit slope before has mean h·d. So
after/before = 1 − cη/d, and ping-pong (ratio < 0) ⟺ d < cη.

**New exact result (Part 1).** Stationarity of E[x²] gives E[x²] = E[x²] − 2cη·d + (cη)², so **d = cη/2 in every
stationary state, for any noise level and filter**. Along the update's own sign, after/before = −1 always.

**Toy verdict** (F3 a, `data/c5_regimes.csv`, `c3_*.csv`).
- E[x sign N] = cη/2 to 0.21% (none), 0.44% (HB), 0.21% (Nesterov) over ρ = 1e−3 … 100.
- The transient identity (Δ − (cη)²)/(Δ + (cη)²) and the drift identity (d − cη − vE[s])/d hold to 3e−11 and 1e−14.
- **The predicted +0.9 at small ρ is refuted (class a):** the cross-fit monitor reads −0.22 at ρ = 1e−3 and
  −0.98 at ρ = 100. The monitor's direction sign(N^a) is built from one datacenter's noise, so it decorrelates
  from the update's sign as noise grows. The reading moves from −1 toward 0, never above 0.

**Corrected statement.** A negative after/before is not by itself evidence of the deterministic hop. Any
stationary sign-descent gives −1 along its own sign. The cross-fit value maps to ρ through F3 a:
- −0.98 to −0.90 means ρ ≳ 18 (clean hop);
- −0.75 means ρ ≈ 5–6;
- −0.65 means ρ ≈ 3;
- −0.5 means ρ ≲ 1.

## C4. The boundary layer

**Math.** φ(n) = sat(n/w) with w = (1−μ)ĥη/k. In the linear zone the closed loop is
P(z) = z² − (1+μ)(1−k)z + μ(1−k), with k = (1−μ)hη/w. The Jury conditions are P(1) = k > 0,
P(−1) = 1 + (1+2μ)(1−k) > 0 and |μ(1−k)| < 1. Together they give 0 < k < 2(1+μ)/(1+2μ) = 1.345. At k = 1,
P = z²: deadbeat, x = 0 after two steps. A misestimate gives k_eff = k·h/ĥ.

Residual hop φ = (1−α)sat + α·sign. The linear part feeds the hop back with gain H(−1)/(2(1−μ))·k = 0.744k, so
the amplitude is

  a = αcη / (2(1 − 0.744(1−α)k)),

not αcη/2 (desk correction, Part 1).

**Sliding-mode reading.** The sign rule is a relay controller, and the hop is its chattering. The boundary layer
is the textbook cure: inside |n| < w the relay becomes a linear gain.

**Toy verdict** (F4).
- k scan: limit 1.345 (theory 1.3448). k = 1 is fastest, with |x₂|, |x₃| / |x₀| ≤ 7e−15.
- Convergence from small and far starts iff k_eff < 1.345 for ĥ/h ∈ 0.3–2. Above it the ±cη/2 hop returns.
- Excess loss equals the linear-zone theory at ρ ≥ 100. At s ≫ hη the layer saturates and is Muon (ratio
  0.998).
- Residual-hop amplitudes match the corrected formula to 6 digits (e.g. α = 0.25, k = 1: 0.283, not 0.125).
- Online curvature estimators (scalar): the cross-fit secant over φ·s^a is unbiased (ĥ/h = 0.98–1.00 at
  ρ ≥ 1). The in-sample secant is biased up (1.33 at ρ ≥ 10, 6.6 at ρ = 0.1). The naive cross-fit secant is
  biased down (0.91). The single-step secant reads ĥ ≤ 0 in 0% of steps at ρ ≥ 3, 13% at ρ = 0.3 and 34% at
  ρ = 0.1.

## C5. Noise regimes

**Toy verdict** (F3, ρ = 1e−3 … 100, 32 offsets × 2·10⁵ steps).

| Regime | Quantity | Predicted | Toy |
|---|---|---|---|
| small ρ, no momentum | excess / (cη s) | 0.313 | 0.306 |
| small ρ, no momentum | excess / in-sample | π/8 = 0.393 | 0.383 |
| small ρ, Nesterov | excess / (cη s) | ≈ 1.2 | 1.218 |
| small ρ, Nesterov | excess / in-sample | ≈ 2.7 | 2.721 |
| small ρ, Nesterov | cross-fit ratio | +0.9 | **−0.22** (C3) |
| large ρ | ratio / uphill / excess | −1 / → 1 / h(cη)²/8 | in-band offsets −1.00 / 1.00 / 0.125; all offsets −0.98 / 0.86 / 0.22 (lattice mix, class a) |
| clean hop (uphill ≥ 0.9) | onset ρ | 2 (none), 5 (Nesterov) | **≈ 10 for both** (class c) |

**Why ρ ≈ 10.** The hop's margin in N is H(−1)·h·cη/2 = 0.037 hcη, while N's noise has std ‖w‖₂·s = 0.174 s.
The sign SNR in N is therefore only 0.21ρ, and wrong signs drop below ~5% at ρ ≈ 8–10. Without momentum the
average includes hops with one point near x = 0, where the margin → 0.

**0.8B.** At step 1,000 the real excess / in-sample ratio was 0.66–0.72. On Nesterov's toy curve that is
ρ ≈ 0.95–1.25 (F3 d). Since it is a whole-model aggregate, it says the bulk of the directions are
noise-dominated (ρ ~ 1), while the top bins hop cleanly (ρ ≳ 10, uphill ≥ 0.9).

## C6. The hop is a sharpness penalty

**Math (Taylor over one hop).** With iterates θ̄ ± (cη/2)u:
- the mean of the two gradients is ∇L(θ̄) + (c²η²/8)·∇(uᵀ∇²L u);
- the mean of the two losses is L(θ̄) + (c²η²/8)·uᵀ∇²L u;
- momentum passes the constant part and blocks the alternating one.

So the slow coordinates descend L + (c²η²/8)·h. In the valley L = ½h₀e^(βy)x² + ½ay², the average
∂L/∂y = (c²η²/8)βh(1 + 4δ²/(cη)²) + a·y. The equilibrium is h·c² = (8a/(β²η²))·ln(h₀/h), on the flatter side.
For any orbit the general balance is a·y + (β/2)·E[h x²] = 0.

**Toy verdict** (F5; h₀ = 100, β = 1, η = 0.01, a chosen so that h* = h₀/e at c = 1; y by SGD + momentum,
lr 0.05, μ 0.9; c switched at step 40k).
- The y-gradient formula holds to 1.7e−6 (relative to a|y|).
- c = 1: h = 36.78 vs 36.79.
- Re-centred hop after the switch: h = 64.50 (c = ½, law 64.51) and 86.34 (c = ¼, law 86.35). **Shortening the
  step lets y move to sharper h**, as predicted.
- Without re-centring (class c), a dyadic shortening moves the lattice. The p2 lane lands at offset 0.02 →
  period 4, E[x²] = 0.5004(cη)², and h = 50.39 (c = ½), not 64.5. With that E[x²] the general balance holds to
  4 digits (h c² 12.61 vs 12.60).
- **h·c is not pinned.** (h·c) after/before = 0.877 (c = ½) and 0.587 (c = ¼) for the centred hop, as the law
  gives. The other lanes give 0.52–1.18, depending on which orbit the lattice lands on.

**Real models.** In the real runs the hop's gradient amplitude c·h·η/2 returned to the control's level within
~900 steps at c = ½ and ¼, so h·c was effectively pinned. In the valley, how far h compensates depends on the
restoring stiffness a and on β (h c² ∝ (a/β²)·ln(h₀/h)). Full compensation means a weak restoring force over the
range of h explored: the real landscape offers sharper regions more cheaply than this valley does. The direction
of the effect (shorter step → sharper) is confirmed; its size is a property of the landscape, not of the
optimizer.

## C7. Matrix toy: rank fronts

Setup: W 256×128, loss ½‖P^{1/2}(W−W*)Q^{1/2}‖², P, Q spectra i⁻¹ in random bases, i.i.d. Gaussian gradient
noise σ, two draws per step for the cross-fit, exact polar factor, η: 300 warmup / 600 constant / 600 decay to
10%. Start near the optimum (e0 = 1e−4). The far start (e0 = 0.1) only transits until step ~450 (class d,
Part 2). Monitor as in the real runs, in rank bins.

**Theory of the front.** Each direction hops cleanly once its own ρ_i = h_i·η/σ_i ≳ 10 (C5). The front is the
rank r* where h(r*)·η/σ ≈ 10. It moves down while η grows, stands still at constant η, and moves up while η
decays. With a power-law spectrum, r* ∝ (η/σ)^(1/p).

**Toy verdict** (F6; 100-step block means of the uphill share, `data_r2/c7_blocks.csv`).
- σ = 1e−6: front 5–10% at 101–200 → 25–50% at 201–300 (warmup). At constant η (301–900) the per-bin shares
  stay within ±0.02 (25–50% bin 0.92 → 0.90, 50–100% bin 0.89). Decay: 2–5% at 1201–1300, ≤ 2% at 1401–1500.
  The far start reaches the same shares by step ~600: the stationary front does not depend on history.
- σ = 1e−5: ≤ 2% from step ~150 to 1300 (2–5% bin 0.81–0.84 at constant η), rank 1 at the end.
- σ = 1e−7: every bin ≥ 0.9 by steps 50–100 (no room to move); the bottom bin drops to 0.91 at the end.
- Part 2 read "σ = 1e−6 recedes 50% → 25% at constant η". **That was the 0.9 threshold flickering**: the 25–50%
  bin sits at 0.90–0.92. The block shares show no recession at constant η.

**Real models.**
- **0.8B and 9B: consistent.** 0.8B fronts: 1% / 10% / 25% / 50% at 100 / 150 / 250 / 400. The 50% front
  holds at the constant LR to step 1,000 (top four bins ≥ 0.99). The bottom half moves 0.84 → 0.77, a small
  drift of the size the toy shows in the bin just below its front. 9B: 2% → 25% by step 400–490 (its data end
  at the end of warmup, so "holds at constant LR" is not measured for 9B).
- **35B-A3B: not reproduced by a fixed spectrum.** At a constant LR, rank-1 uphill per 100-step block goes
  0.94 → 0.81 → 0.75, the dense 2–5% bin 0.98 → 0.89 → 0.84, and rank-1 after/before −0.70 → −0.59 → −0.53
  (experts −0.55 → −0.29). The toy at fixed P, Q, σ holds every bin to ±0.02 at constant η, and recedes only
  when η falls.
  - Read through C3/C5, the 35B rank-1 numbers say the effective ρ = hη/σ of the top directions **fell by about
    3× over ~1,000 steps at constant η**: ratio −0.70 → −0.53 ≈ ρ 4 → ≲ 1, uphill 0.94 → 0.75 ≈ ρ 13 → 4.5 on
    the in-band curve. The two readings are rough scalar maps.
  - So the curvature of the top directions falls, or the gradient noise relative to the signal rises, as
    training proceeds. Both are plausible. The 0.8B boundary-layer controller saw its curvature scale H fall
    2.2× between steps 301–400 and 401–500, and C6 says the hop itself pushes toward flatter regions. Noise
    relative to signal rises as the loss falls, more so for routed experts with fewer tokens each.
  - Test: log the per-bin secant curvature and the cross-fit noise ‖g^a − g^b‖ along the monitored directions
    in 35B. Prediction: ĥη/σ in the top bins falls toward ≈ 10 where rank-1 uphill crosses 0.9, and the
    recession stops when ĥη/σ stops falling (RUNS.md: "recession slowing").

**Boundary layer in the matrix toy** (F6 d–f, F7; c_i = min(1, k·s_i/((1−μ)ĥ_iη)), s_i = singular value of N;
means over steps 400–900).
- σ = 1e−6, oracle ĥ:
  - Top-subspace loss is 0.038× Muon's (k = 1), 0.009× (k = ½) and 0.006× (k = ¼); total loss 0.53–0.58×.
  - In the top three bins c = 0.05–0.56 and |after| = 1–30% of Muon's. Uphill falls to 0.34–0.66 at k ≤ ½.
    At k = 1 it stays 0.87–0.95: the sign pattern survives while the amplitude collapses, so the uphill share
    alone does not show whether BL works.
- **From the 10–25% bin down (5–10% at k = 1), c ≈ 1 and BL is plain Muon**, with |after| 1.2–1.6× Muon's
  (class c).
- σ = 1e−5: top-subspace loss 0.41× / 0.23× / 0.14× of Muon's (k = 1 / ½ / ¼), total 0.95–0.97×. Only rank 1
  and ≤ 2% are shortened.
- Online cross-fit ĥ (closest to the real controller), σ = 1e−6: top-subspace loss 0.42×, total 0.76×. The top
  bins get c ≈ 0.5 and |after| 0.31–0.70×.
- ĥ under-estimated 2–3× (k_eff > 1.345) gives exactly Muon. ĥ over-estimated 2× is identical to k = ½.
- **Why c = 1 below the top bins (hypothesis; refuted in Part 4 (c): the blind zone survives a BL fed the
  noise-free s, and it is caused by the slow offset of the hop centre).** An ideal hop gives s_i/w_i = 0.744k, independent of
  h. But s_i is a singular value of the full N, and the noise part of N has singular values up to the
  random-matrix edge ≈ 0.174σ(√256 + √128) ≈ 4.7σ. That is √m-fold more than the noise along one direction,
  which is what decides the hop. So c_i = 1 whenever (1−μ)ĥ_iη/k < ~4.7σ, i.e. ρ_i ≲ 95k. Bins with
  10 ≲ ρ_i ≲ 95 hop cleanly yet are untouched. For real matrices (√m + √n ~ 100) the blind zone is wider still.

**0.8B boundary-layer runs (WORKLOG §18, RESULTS.md) compared with the toy.**

| | 0.8B, `bl:1` / `bl:0.5` | matrix toy, BL |
|---|---|---|
| where it acts | top ~2% (rank 1: f ≈ 0.13–0.28; 1% bin f ≈ 0.36–0.40); below, the secant reads curvature ≤ 0 → f = 1 | top 2–3 bins; below, c ≈ 1 even with the oracle ĥ |
| why not below | estimator: secant ≤ 0 "almost always" | s_i dominated by the noise edge (hypothesis); the scalar secant reads ≤ 0 in ≤ 34% of steps even at ρ = 0.1, so noise alone does not explain "almost always" |
| chatter in the shortened bins | not removed: uphill 1.00, ratio −0.89 vs −0.85, \|after\| 1.2–2.1× Muon's | removed in amplitude: \|after\| 1–30% (oracle), 31–70% (online); uphill < 0.9 at k ≤ ½ |
| loss | early lead (−0.08 at 250–275), gone after 700 (k = 1), behind at the end (k = ½) | top-subspace loss 0.006–0.4×, total 0.5–0.97×, held to the end (fixed landscape) |

Agreement: both act only on the top few percent, and the rest is plain Muon. Disagreement: in the toy the
shortened directions' |after| collapses, in 0.8B it grows. The toy's P and Q are fixed, so shortening cannot
make the landscape sharper. C6 says it can in a real network: the slow coordinates move toward sharper h until
the hop's slope recovers. Growth of |after| by 1.2–2.1× at f ≈ 0.13–0.28 would need h up 4–16×. That is more
than the valley gives (1.75× at c = ½), and the real rank bins are re-sorted every step, so this is a candidate,
not a demonstration. It would also explain why the lead fades: the controller shortens, the landscape
re-sharpens, and the hop store comes back.

## Part 4 results: the open items (2026-12-10)

Job 5593875 (1 debug node, 2 min 16 s; 161 tasks; 27 PASS, 0 FAIL, 62 INFO), `toy/scripts/pingpong_p4.py`, CSVs in
`toy/data_p4/` (`p4a_scalar.csv`, `p4a_matrix_lags.csv`, `p4_blocks.csv` per 100-step block and bin,
`p4_summary.csv`, `checks_p4.csv`), log `logs/mbcscs-pptoy-p4-5593875.log`. Details in `toy/LOG.md` "Part 4".
The matrix runs are the C7 toy (256×128, spectra i^−p, η 300 warmup then constant, start near the optimum)
unless stated.

### (a) The 7-step reversal: asymmetric curvature or a short approach

Lag = steps from x's zero crossing to the first flip of the update along x. Scalar: 64 lanes, ramp-steady
momentum from x₀ = 300 cη unless stated. Matrix: far start (e0 = 0.3), η constant, no noise, top 8×8
eigen-coordinates, 4 seeds.

| variant | lag (steps) |
|---|---|
| base quadratic (check: μ²/(1−μ) = 18.05) | 18.0 |
| power law g = sign(x)\|x\|^p, p = 0 / 0.25 / 0.5 / 2 | 12 / 13.6 / 15.0 / 23.9 |
| **asymmetric**: far side of the minimum r× sharper, r = 2 / 4 / **8** / 16 / 64 | 13.5 / 9.9 / **7.05** / 4.9 / 2.1 |
| r = 8 plus warmup (Tw = 100, crossing mid-ramp) | 5.5 |
| sharp well (r = 4–16) inside a broad basin, well width 5–20 cη | 12–17 |
| clipping of the own gradient at C = 5 / 20 | 12.2 / 15.1 |
| **short approach** from rest (M₀ = 0), x₀ = 5 / **10** / 20 / 40 / 80 cη | 3.6 / **6.6** / 10.6 / 14.8 / 17.5 |
| global gain ramping t/100 / t/300, from rest | 11.1 / 15.5 |
| NS5 gain < 1 near the crossing (\|N\|/F = 0.1 … 0.001) | 16.9 … 29.5 (longer) |
| weight decay ηλ = 1e−3, drift ±0.05 / ±0.2 cη per step | 18.2–18.3 (overshoot 14.9–22.1) |
| noise ρ = 30 … 0.1 (far approach) | 17.9–18.1 |
| matrix, exact polar: all coordinates, median (IQR) / rank-1 coordinate | 14 (0–26) / 13–22 |
| matrix, Hessian bases rotating 0.003 / 0.01 / **0.03** rad per step | 12 / 17 / **10** (4–16); rank-1 coordinate 6–18 |
| matrix, NS5 instead of the polar factor | 24 (13–41); rank-1 coordinate 26–33 |

- Two mechanisms reach ~7 steps on their own:
  - **The far side is ~8× sharper.** The lag scales as ≈ 18/√r: the gradient builds up faster after the
    crossing, so the filtered N turns sooner.
  - **The direction is young.** If the momentum along it started from ~0 only ~10 cη before the crossing, the
    lag is 6.6 (3.6 / 10.6 at x₀ = 5 / 20 cη). It saturates at 18 by x₀ ≈ 80.
- Rotating Hessian bases help but are not enough alone (10 at 0.03 rad per step).
- These lengthen the lag or leave it unchanged:
  - NS5 gain < 1: 17–30. It shortens the overshoot, not the lag.
  - Weight decay: it only moves the overshoot.
  - Noise on a far approach: no effect.
  - Power-law or well-shaped curvature: bottoms out at the sign-gradient limit of 12.
  - The exact polar coupling: the rank-1 coordinate lags like the scalar (13–22).
- **Test on real data:**
  - Secant curvature after vs before the crossing in the top slots (asymmetry predicts ≈ 8).
  - How long the slot's sign was steady before the crossing (a young direction predicts ≈ 10 steps).

### (b) The boundary layer on a landscape that re-sharpens: confirmed as a mechanism

Each row i of the matrix toy has curvature p_i e^{β y_i}. The slow coordinate y_i sits in a valley ½ a_i y_i²
(the C6 law), calibrated so that Muon flattens row 1 by D (measured y₁ = −1.00 for D = e, −2.99 for D = 20:
exact). σ = 1e−6, rank-1 bin, steps 601–1,200, each variant compared with Muon on the same landscape:

| landscape | variant | c | h of row 1 vs Muon (e^{Δy₁}) | \|after\| vs Muon | uphill | ratio | loss vs Muon, 101–200 → 1,101–1,200 |
|---|---|---|---|---|---|---|---|
| frozen | fixed c = 0.2 (top 6) | 0.2 | 1 | 0.042 | 0.70 | −0.28 | 0.71 → 0.62 |
| frozen | oracle BL, k = 1 | 0.17 | 1 | 0.027 | 0.80 | −0.27 | 0.75 → 0.58 |
| frozen | cross-fit BL, k = 1 | 0.51 | 1 | 0.32 | 0.80 | −0.59 | 0.85 → 0.76 |
| D = e | fixed c = 0.2 | 0.2 | 2.5 (C6: 2.5) | 0.24 | 0.90 | −0.67 | 0.75 → 0.83 |
| D = e | oracle, k = 1 | 0.20 | 2.5 | 0.10 | 0.90 | −0.35 | 0.80 → 0.81 |
| D = e | cross-fit, k = 1 | 0.52 | 1.6 | 0.51 | 0.81 | −0.58 | 0.89 → 0.93 |
| D = 20 | fixed c = 0.2 | 0.2 | **7.6** (C6: 7.8) | **1.39** | **0.998** | **−0.95** | 0.85 → 0.91 |
| D = 20 | oracle, k = 1 | 0.42 | 3.9 | 0.53 | 0.96 | −0.49 | 0.93 → 0.98 |
| D = 20 | cross-fit, k = 1 | 0.58 | 1.9 | 0.73 (1–2% bin: 1.05) | 0.84 | −0.61 | 0.96 → 0.99 |
| 0.8B `bl:1`/`bl:0.5`, measured | | f 0.13–0.28 | ? | 1.2–2.1 | 1.00 | −0.89 | −0.08 at 250–275, lead gone after 700 |

**Verdict.**
- Re-sharpening reproduces the 0.8B signature when two conditions hold:
  - the valley is deep: Muon holds the shortened directions ≳ 10–20× flatter than their own sharpness;
  - the shortening keeps the hop alive: a fixed or slow c.
- With a fixed c = 0.2, row-1 curvature rises 7.6×, as the C6 law predicts. |after| ends at 1.39× Muon's, with
  uphill 0.998 and ratio −0.95: the measured 1.2–2.1×, 1.00 and −0.89. The frozen landscape gives 0.04×.
- An adaptive controller damps the hop and with it the re-sharpening, and stays below Muon (oracle 0.53×,
  cross-fit 0.73×). The real controller's rank-1 chatter is intact (uphill 1.00), so it acts like the fixed
  shortening.
- The loss lead fades as in 0.8B: cross-fit BL 0.96 → 0.99–1.00 from step ~600 (oracle 0.93 → 0.98), while the
  frozen landscape keeps 0.58–0.78.
- A shallow valley (D = e) gives only 2.5× and |after| 0.24×.
- Caveats:
  - The loss excludes the valley term ½ a y².
  - σ = 1e−5 with D = 20 is degenerate: noise-driven fluctuations flatten the rows without limit (y₁ = −4.9,
    ρ ≈ 0.001), and every variant gives the same result.

### (c) Why BL's c stays 1 below the top bins: the noise-edge hypothesis is refuted

s/w = k·s_i/((1−μ)h_iη) per bin (c = min(1, s/w)), for Muon at σ = 1e−6. s is split into the noise part
(singular values of N − N_clean) and the clean part (|uᵀ N_clean v|). N_clean is the noise-free momentum along
the same, noisy, trajectory.

| size | bins | ρ | s/w | noise part / w | clean part / w |
|---|---|---|---|---|---|
| 256×128 | rank 1 … 2–5% | 590–10⁴ | 0.744–0.77 (ideal hop) | 0.01–0.20 | 0.744–0.76 |
| 256×128 | 5–10% / 10–25% / 25–50% / 50–100% | 66 / 3.1 / 2.8 / 3.0 | 9.8 / 25 / 20 / 10 | 9.7 / 26 / 22 / 12 | 6.3 / 15 / 12 / 6.1 |
| 512×256 | 2–5% … 50–100% | 56 … 1.1 | 54 … 40 (peak 103) | 52 … 42 | 22 … 16 (peak 41) |
| 64×32 | 25–50% / 50–100% | 57 / 16 | 1.05 / 1.2 | 0.66 / 1.1 | 0.95 / 0.92 |

- **Counterfactual.** An oracle BL fed the clean part, so that the noise edge cannot matter, keeps the same
  blind zone: c = 0.87 in 5–10% and 1.00 below, against 0.89 and 1 with the full s (256×128).
- So the instantaneous noise matrix is not the cause. Below the top bins, N along a direction carries a slow
  component, the offset δ of the hop's centre, which the momentum passes at gain 1 instead of H(−1) = 0.074.
  Then s/w ≈ 0.744k + 20k|δ|/(cη), and an offset of only 0.05 cη/k saturates c.
- The offset is itself noise-made: it is integrated displacement, not the noise in a single step.
- The blind zone widens with size much faster than √m + √n. At ρ ≈ 60, s/w is 1.05 / 9.8 / 54 for
  64×32 / 256×128 / 512×256, while √m + √n grows only 2× / 2.8×.
- The threshold is therefore not a fixed ρ (the old "ρ ≲ 95k" fails): 64×32 still shortens at ρ 16–24
  (c = 0.85), while 512×256 does not at ρ 56–80 (c = 0.94).
- The real matrices (√m + √n ~ 100) are in the 512×256 regime or beyond, consistent with "BL acts on the top
  ~2% only". A BL that should act lower must measure the alternating part of the gradient along a direction
  (e.g. after − before), not s.

### (d) Batch size in the matrix toy: the front follows B_noise/B, and only through ρ

- Batch enters as σ = σ₁/√B.
- B_noise/B = m·n·σ²/|∇L|² (true gradient), the toy analogue of B_simple/GBS.
- The checks:
  - **Fixed σ and fixed landscape hold every front** for 1,300 steps (12 runs, max |Δ uphill| ≤ 0.022 between
    401–500 and 1,201–1,300).
  - **h/√x ≡ σ·√x**: the polar factor is scale-free (|Δ uphill| ≤ 0.005, B_noise/B equal to 0.1%, 6 pairs).
    So "growing noise" and "shrinking signal" are the same thing for the dynamics and for B_noise/B.
  - At a fixed spectrum, B_noise/B ∝ σ² (×4.0–4.2 per doubling of σ while a front exists, faster once it is gone): |∇L|² is set by the hop itself (h·cη per
    hopping direction). So B_noise/B ∝ 1/ρ², a one-to-one proxy for ρ.

**Front (uphill ≥ 0.9, steps 601–900) against B_noise/B**, toy for three curvature spectra p, measured on 0.8B
(`../2026-12-09-moe-pingpong-noise/README.md`):

| front | toy p = 1 | toy p = 0.5 | toy p = 0.25 | 0.8B measured (all matrices) |
|---|---|---|---|---|
| 100% | ≤ 3e−4 | ≤ 0.67 | ≤ 1.2 | – |
| 50% | 1.2e−3 | – | – | ≤ 0.13 (GBS 512) |
| 5–10% | 0.005–0.02 | – | – | 0.44–0.55 (GBS 64, 301–600) |
| 2% | 0.07–0.30 | 1.18 | – | 0.68 (GBS 64, 701–800) |
| rank 1 | 1.3–5.9 | 2.0–3.2 | (1.6, flickers) | 0.95 (GBS 64, 901–1,000) |
| none | ≥ 49 | ≥ 4.7 | ≥ 2.0 | 1.7–5.4 (GBS 16) |

- **The toy reproduces the order and the collapse.**
  - Every spectrum loses its front once B_noise/B reaches a few: 4.7 for p = 0.5, 2 for p = 0.25; the measured
    GBS 16 at 1.7–5.4 has none.
  - The steepness of the map is set by the curvature spectrum: 5 decades of B_noise/B for p = 1, a cliff at ~1.5
    for p = 0.25.
  - The 0.8B dial (50% → none over ~15× in B_noise/B) is steeper than p = 1 (4·10⁴×) and more gradual than
    p = 0.5 (100% → none over 7×).
  - Its rank-1 to none collapse (~1–2) sits 2–3× below the p = 0.5 toy's (2–4.7).
- **35B.**
  - Routed experts (stage 0, B_noise/B 2.6 → 3.9, rank 1 → none): on the p = 0.5 map this is rank 1 (3.15,
    rank-1 uphill 0.99) → none (4.7, 0.65), a match.
  - Dense (0.21 → 0.31, observed 5% → 2%) matches p = 1 (2%), not p = 0.5 (100%).
  - So no single spectrum fits every kind.
  - With B_simple ∝ load^−0.5 the p = 0.5 map predicts per expert: load > 4 (B/512 ≈ 1.9 at step 1,500) rank 1
    to 2%; load < 1 (B/512 ≥ 7) none.

**Recession at fixed batch** (steps 401–500 → 1,201–1,300):

| run | B_noise/B | front, per 100-step block |
|---|---|---|
| p = 1, σ = 4e−6, fixed | 0.019 → 0.019 | 5% held (2% in the last block: threshold flicker) |
| same, σ² × 2.2 (≡ h / √2.2) | 0.019 → 0.041 | 5% → 2% in 5 of the last 7 blocks (2–5% bin 0.91 → 0.87; fixed run 0.91 → 0.89) |
| p = 1, σ = 2e−6, σ² × 2.2 | 0.0049 → 0.010 | 5–10% → 5% (5–10% bin 0.885 → 0.81) |
| p = 1, σ = 1e−6, σ² × 2.6 (GBS-512 ratio) | 0.0012 → 0.0030 | 50% → 10% |
| p = 1, σ = 4e−7, σ² × 2.6 | 0.0002 → 0.0005 | 100% held |
| p = 0.5, σ = 2.5e−5, σ² × 2.2 | 0.45 → 0.86 | 100% held (2–5% bin 0.995 → 0.94) |
| p = 0.5 and 0.25, deep, σ² × 2.6 | 0.003–0.05 → ×2.5 | 100% held |
| p = 1, σ = 4e−6 / 2e−6, slow valley (hop and noise flatten h) | 1.05 → 7.6 / 0.24 → 1.4 | 2% → rank 1 / 5% → 2% (h of rank 1 × 0.28 / × 0.41) |
| p = 0.5 and 0.25, slow valley | ×13 … ×650 | collapses to none |

- **Recession needs ρ to fall, and in the toy that always shows up as B_noise/B rising.**
  - At fixed σ and fixed landscape nothing recedes.
  - A ×2.2–2.6 rise moves a front sitting in the gradual part of the map by 1–2 bins (GBS 64: 5% → rank 1).
  - The same rise does nothing to a front far inside the plateau (GBS 512: 50% held at 0.05 → 0.13; toy p ≤ 0.5
    and the deep p = 1 run).
- **The endogenous route also raises B_noise/B.** The sharpness penalty of the fluctuations flattens the noisy
  rows: with fixed-length steps the penalty ∝ σ²/h grows as h falls, a positive feedback. The resulting
  recession is accompanied by B_noise/B rising ×6–650.
- **What it means for the real runs.**
  - A recession at constant B_simple/B would falsify the toy picture.
  - The measured cases (0.8B GBS 64: 0.44 → 0.95; 35B experts 2.6 → 3.9; 35B dense 0.21 → 0.31) all receded with
    B_simple/B rising.
  - Growing noise and a shrinking signal cannot be told apart from B_simple/B, and the toy says they need not
    be: only ρ matters.

## Limits

- **Fixed directions.** The scalar toy and the oracle BL assume eigen-directions that do not move. The real
  monitor bins directions by the rank of N's singular values, which turn over between steps (likely related to
  the 7-step reversal and the negative secants).
- **Local quadratic.** Curvature is constant in C1–C5 and C7. Only C6 lets it change, through one slow
  coordinate with a chosen stiffness. Recession at constant LR and h·c pinning both need a changing landscape.
- **Coupled matrices.** C7 couples directions only through the polar factor and the shared noise. Real layers
  also couple through the network (attention, MoE routing).
- **NS5 is not sign.** Newton–Schulz gives singular values in roughly [0.7, 1.2], not exactly 1. That is a mild
  built-in boundary layer for small singular values, which the toy does not model.
- **Noise model.** I.i.d. Gaussian at a fixed σ. Real gradient noise is heavy-tailed and its scale changes with
  the loss.
- **Lattice effects.** C1, C2 and the C6 dyadic switch rely on the exact lattice x₀ + cη·ℤ. Any noise or
  varying η destroys it, so in practice "capture" is a noise-assisted, not a deterministic, question.

## Files

- `toy/scripts/pingpong_toy.py` (simulations, subcommands `c1` … `c7`, `all`, `r2`), `toy/scripts/run_toy.sbatch`.
- `toy/scripts/pingpong_p4.py` (Part 4, subcommand `p4`, `--only a,b,c,d`, `--smoke`); `toy/data_p4/` (job 5593875).
  Run: `SCRIPT=pingpong_p4.py CMD=p4 OUT=$PWD/<toy>/data_p4 SMOKE_FIRST=1 WORKERS=144 sbatch <toy>/scripts/run_toy.sbatch`.
- `toy/data/` (job 5584985), `toy/data_r2/` (job 5585106; C2, C4 linear, C6, C7), checks `checks_all.csv`,
  `checks_r2.csv`.
- `toy/scripts/make_toy_figures.py` → `toy/figures/`:
  - `F1_hop.png`: C2 transient, final cycles, lag under warmup.
  - `F2_band.png`: C1 centres and periods vs offset.
  - `F3_regimes.png`: C3/C5 ratio, uphill, excess vs ρ.
  - `F4_boundary.png`: C4 k scan, threshold, noise, residual hop.
  - `F5_valley.png`: C6.
  - `F6_fronts.png`: C7 fronts and losses.
  - `F7_bl_bins.png`: C7 BL per bin.

  Run with `$MBCSCS_IOPS/venv-plots/bin/python toy/scripts/make_toy_figures.py` (7 s, login node, CSVs only).

![F1](toy/figures/F1_hop.png)
![F2](toy/figures/F2_band.png)
![F3](toy/figures/F3_regimes.png)
![F4](toy/figures/F4_boundary.png)
![F5](toy/figures/F5_valley.png)
![F6](toy/figures/F6_fronts.png)
![F7](toy/figures/F7_bl_bins.png)
