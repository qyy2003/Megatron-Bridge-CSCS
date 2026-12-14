# How far can Muon's cross-datacenter gradient exchange be compressed? (2026-12-09)

WORKLOG §19. Offline bench on existing traces; no training run.

## Idea

Muon (muon-zero1, GLOBAL_DP = 2, 0.8B) exchanges each datacenter's gradient every step. What matters
is the error in the **update**, not in the gradient. Megatron's buffer is an EMA,
M' = lerp(M, c g, 1 − μ), and with Nesterov (on in the run) Muon orthogonalizes

    N = lerp(c g, M', μ) = μ² M + (1 − μ²) c g,   μ = 0.95,   O = NS(N)

So the new global gradient G = (G_A + G_B) / 2 is **9.75%** of N (not 5%: Nesterov adds the second
μ). M is shared exactly by both datacenters. The yardstick is the batch noise of the update:
d_noise = |O(G_A) − O| / |O| (rms over both datacenters). A codec is good enough when its update
error e_O = |O(Ĝ) − O| / |O| is a fraction of d_noise.

Three reasons to expect large savings:

1. **Polar-factor sensitivity.** In N's singular basis an error E moves the polar factor by
   (E_ij − E_ji) / (σ_i + σ_j) (m × m block) and E_ij / σ_i (complement columns). The response of
   coefficient (i, j) is set by the larger singular value of the pair, so a direction i "owns" its
   L-shape {(i, j ≥ i)} ∪ {(j ≥ i, i)}. Errors in the top directions' L-shapes barely move O; errors
   matter in the small-σ directions, where the batch noise is large too. The diagonal (slopes
   u_iᵀ G v_i) has zero first-order effect on the exact polar factor. Newton-Schulz is not the exact
   polar factor (its gain per direction is 0.7–1.2 for most σ and bounded for tiny σ), so the bench
   **measures** the gain per rank bin.
2. **Prediction from shared data.** The previous global gradient and the momentum are known to both
   sides; only the unpredictable part needs sending.
3. **Ping-pong identity** (WORKLOG §16–18): along the previous step's directions,
   slope after = slope before − curvature × step, with the step dW = −lr·O_prev known to both.

## Data

Existing traces of the plain-Muon measurement run 5553596 (WORKLOG §15; same schedule as 5566130:
LR 6e-7·step to 3e-4 at step 500, GBS 512; 5566130's training loss equals it to ±3e-4), trace
windows 60–107, 450–497, 1000–1047 (every instance's own gradient of all 101 Muon matrices in bf16,
momentum at the window's first step and after its last step). Clip factors from the run's
statistics (`logs/gradstat`). No new trace job was needed.

| window (eval steps) | loaded steps | momentum |
|---|---|---|
| ~100: 104–107 | 102–107 | saved at 108, replayed backwards (M_t = (M_{t+1} − (1−μ) c_t g_t) / μ) |
| ~500: 494–497 | 492–497 | saved at 498, backwards |
| ~1000: 1002–1005 | 1000–1005 | saved at 1000, forwards |

(The 100-window is at 104–107 and the 500-window at 494–497 because the momentum is saved only at
the window edges.)

## Method (`scripts/xdc_codec_bench.py`)

Per eval step t and Muon matrix part (QKV parts separately, as Megatron orthogonalizes them; every
part oriented wide, m ≤ n): exact O = NS(N(G)) with the run's quintic Newton-Schulz (5 steps,
Frobenius normalization) in full fp32; O(G_A), O(G_B) for d_noise. Pooled over parts with the update
scale s² = max(m, n) and over the 4 eval steps of a window.

Each scheme gives each datacenter's reconstruction; Ĝ = mean; e_O, e_G pooled. Rate = bits per
value of one datacenter's message: empirical entropy of the quantized symbols (per part, per bin
where binned) + 16 bits per used symbol (frequency table) + 16 bits per side scalar. bf16 = 16.
Quantizer everywhere: subtractive dither with a shared seed (error uniform, independent of the
signal, so the two datacenters' errors are independent). Step sweep α = 0.125 … 16 (factor √2).

| scheme | what is sent |
|---|---|
| E | G_X quantized, step α·rms(G_X) per part |
| A-P1 | G_X − β·Ĝ_{t−1} (previous decoded global gradient, closed loop), β fitted per part (side info) |
| A-P2 | G_X − β·M_t |
| A-P3 | G_X − P3: per bin of N_{t−1}'s directions, fitted coefficients on (off-diagonal L-shape of Ĝ_{t−1}, its slopes, the previous update's slopes Ô_{t−1}) = persistence + ping-pong identity; 3 × 8 side scalars |
| B | coefficients in the shared basis (SVD of μ²M_t + (1−μ²)c·G_{t−1}, completed to n × n), step per bin ∝ 1 / measured gain (previous step), capped at √12 × the bin's noise rms (previous step's G_A − G_B), so the error in a bin never exceeds its batch noise |
| B-nocap | B without the cap |
| AB | G_X − P3 coded as in B |
| C16, C4 | one-sided rank-r projection U_rᵀ G_X onto the shared top-r left subspace, r = m/16, m/4, quantized as in E; one step, **no error feedback** (error feedback carries the dropped part into later steps and needs a longer window than 4 steps) |
| D, D-rel | B, but on the 1st and 3rd eval step the bins classified "hop" are not sent (zero); class from the previous step's slopes along N_{t−2}'s directions (after = u_iᵀ G_{t−1} v_i): uphill share ≥ 0.9 (D) or ≥ 0.6 (D-rel) and Σ after < 0 (thresholds of `analysis/2026-12-09-three-part-split/`, here from one step instead of 50) |
| Z0, ZM, ZP1 | zero-rate references: Ĝ = 0, β·M_t, β·G_{t−1} |

Closed loop: each scheme × step size runs through a warm-up step (t1 − 1, history = exact G_{t1−2})
and the 4 eval steps, with its own decoded Ĝ and Ô as history.

Also measured per part, step and rank bin (bins rank 1, to 1%, 1–2%, 2–5%, 5–10%, 10–25%, 25–50%,
50–100% of m; coefficient (i, j) in the bin of min(i, j)):

- **Sensitivity**: white perturbations restricted to the bin's coefficients of the shared basis, at
  two amplitudes (|kE| = 1e-4 |N|; and the bin's own noise level), through Newton-Schulz; and the
  first-order exact-polar prediction from N's singular values. Reported as relative gain
  (|dO|/|O|) / (|dG|/|G|), NS / polar ratio, and the share of d_noise² each bin causes (linear
  prediction; its sum is checked against the measured d_noise²).
- **Predictability**: |G_X − P| / |G_X| per bin for P1, P2, P3 (open loop, exact history) and the
  noise share |G_X − G| / |G_X| (what no shared predictor can remove); the ping-pong identity on the
  slopes alone (persistence vs persistence + step).
- Floors: Megatron's NS runs with `fp32_matmul_prec = medium`: |O_medium − O_fp32| / d_noise; and
  |NS − exact polar| / |O|.

Simplifications: bases, gains, caps and hop classes come from the exact previous-step state (a real
codec computes them from the decoded state; at the error levels of interest the difference is below
the coding error, not measured); M is the run's momentum (a coded run would have its own, still
shared, momentum); the bench measures one-step update errors, not their accumulation over training.
The marginal symbol entropy is used (a coder conditioned on the dither or on context would be a
little better at coarse steps).

**Self-test** (runs first in every process; the job exits 1 if it fails): thin SVD and completed
basis, Nesterov input = Megatron's lerp form, NS transpose-equivariance and comparison with
`emerging_optimizers.newton_schulz` (if importable), L-shape projections = coefficient masks,
dither error variance step²/12, entropy of a fine Gaussian, polar gain formula per bin against finite
differences of the exact polar factor, and on a synthetic 6-step window: every scheme reconstructs
exactly at α = 1e-4 (e_O / d_noise < 1e-3; D only on its "on" steps), C's error = its truncation
error, coarser steps give fewer bits and larger errors.

## Runs

| job | what | log |
|---|---|---|
| 5578135 | smoke (debug, 1 × 0:20): self-test + 2 matrices per rank, window 494. COMPLETED 1:31, self-test passed | `logs/mbcscs-xdccodec-smoke-5578135.log`, `data/smoke/`, `data/smoke_summary/tables.md` |
| 5578136 | full bench (normal, 1 × 1:30, afterok 5578135): windows 494, 1002, 104, all matrices. COMPLETED 21:17 (0.35 node-h), no errors | `logs/mbcscs-xdccodec-5578136.log`, `data/raw/` |

Node-hours: 0.38 in total (budget 3).

Summary after the bench: `python3 scripts/summarize.py data/raw data` (standard library) →
`data/tables.md` (main table, per matrix kind, sensitivity, predictability, reference levels),
`data/curves.csv`, `data/kinds.csv`, `data/sensitivity.csv`, `data/predictability.csv`.

## Results (full bench 5578136: all 101 Muon matrices = 122 parts, 4 eval steps per window)

`summarize.py` changes for the full data: a target below the finest step (α = 0.125) is
extrapolated with 1 bit per halving of e_O (the high-rate slope of a dithered quantizer; the local
slope at the fine end is 1.03 for E and below 1 elsewhere, so this is conservative), marked "~",
only when the error still falls ≥ 10% per √2 step and at most 2 halvings away (step 104 needs it);
a per-matrix-kind table; the G_X energy share per bin; the rank-1 slope fit is left out (one slope
per part and bin, so the in-sample fit was exactly 0 and faked predictability).

### Main table

Bits per value of one datacenter's message (bf16 = 16) for e_O = 0.25 / 0.5 / 1.0 × d_noise. "~"
extrapolated (above); "≤" B's cap already holds e_O below the target at the coarsest step (B's
minimum rate); n.r. not reached (floor = e_O / d_noise at the finest step).

| scheme | steps 104–107 (d_noise 0.31) | 494–497 (0.52) | 1002–1005 (0.55) |
|---|---|---|---|
| E | ~6.20 / ~5.17 / 4.15 | 4.55 / 3.49 / 2.28 | 4.39 / 3.31 / 2.04 |
| A-P1 | ~5.45 / ~4.45 / 3.46 | 4.06 / 3.04 / 1.95 | 3.95 / 2.91 / 1.78 |
| A-P2 | ~6.19 / ~5.16 / 4.13 | 4.45 / 3.41 / 2.22 | 4.28 / 3.22 / 1.99 |
| A-P3 | ~5.42 / 4.42 / 3.43 | 4.01 / 2.99 / 1.89 | 3.88 / 2.84 / 1.70 |
| B | ~3.32 / ~2.32 / ≤1.54 | 3.26 / 2.23 / ≤1.35 | 3.29 / 2.22 / ≤1.29 |
| B-nocap | ~3.48 / ~2.48 / 1.52 | 3.27 / 2.28 / 1.34 | 3.30 / 2.30 / 1.31 |
| AB | ~3.13 / 2.17 / ≤1.54 | 3.12 / 2.15 / ≤1.35 | 3.10 / 2.11 / ≤1.28 |
| C16 / C4 | n.r. (floors 1.52 / 1.34) | n.r. (1.36 / 1.21) | n.r. (1.23 / 1.12) |
| D | n.r. (floor 1.17) | n.r. / n.r. / 1.46 (floor 0.96) | n.r. / n.r. / 0.91 (floor 0.78) |
| D-rel | n.r. (floor 1.23) | n.r. (floor 1.03) | n.r. / n.r. / 0.95 (floor 0.91) |
| zero rate: Ĝ = 0 / β·M / β·G_{t−1} | 1.85 / 3.75 / 1.84 × d_noise | 1.45 / 2.05 / 1.57 | 1.29 / 1.73 / 1.47 |

Pooled over the three windows (`data/tables.md`, "all"; dominated by step 104 at fine steps):
0.5 × d_noise costs E 4.12, A-P3 3.45, B 2.19, AB 2.10 bits.

**What q means.** G_A − G = (G_A − G_B) / 2 has the variance of the global batch's own sampling
noise, so d_noise is the global batch's noise in the update. A codec error of q × d_noise that acts
like independent noise is then like a smaller batch, 512 / (1 + q²) = 482 / 410 / 256 sequences at
q = 0.25 / 0.5 / 1.0. This is a heuristic: it holds in the linear regime and for noise-shaped errors
(B's cap keeps each bin's error at or below its batch noise; E's white error is shaped differently).

Rate settings (step α; e_O / d_noise and bits at 494 / 1002): B α = 0.35 → 0.56 / 0.50 at
2.05 / 2.21 bits; B α = 0.125 → 0.23 / 0.21 at 3.36 / 3.55; B α ≥ 1.4 → cap-limited, 0.88 / 0.86 at
1.35 / 1.29. E α = 0.71 → 0.98 / 0.86 at 2.33 / 2.33.

### Per matrix kind

Bits at 0.5 × the kind's own d_noise, E / A-P3 / B / AB (all schemes and targets in `data/kinds.csv`):

| kind (share of values) | 104 | 494 | 1002 |
|---|---|---|---|
| GDN in_proj (29%) | ~4.59 / ~4.03 / ~2.30 / 2.14 | 3.06 / 2.75 / 2.14 / 2.05 | 3.11 / 2.84 / 2.15 / 2.08 |
| GDN out_proj (7%) | ~4.34 / 3.71 / ~2.41 / 2.29 | 3.06 / 2.67 / 2.27 / 2.22 | 2.98 / 2.62 / 2.15 / 2.08 |
| MLP fc1 (34%) | ~5.53 / 4.65 / ~2.38 / 2.24 | 3.34 / 2.89 / 2.06 / 2.00 | 3.09 / 2.78 / 2.00 / 1.95 |
| MLP fc2 (17%) | ~5.25 / 4.37 / ~2.29 / 2.19 | 3.19 / 2.55 / 2.03 / 1.96 | 2.54 / 2.13 / 1.92 / 1.85 |
| attention QKV, 4 parts (6%) | ~6.53 / ~5.46 / ~2.60 / ~2.25 | 4.43 / 3.69 / 2.45 / 2.31 | 4.24 / 3.31 / 2.49 / 2.21 |
| attention proj (2%) | n.r. / ~5.88 / n.r. / ~2.29 | 4.71 / 4.03 / 2.34 / 2.25 | 4.11 / 3.34 / 2.30 / 2.18 |
| MTP layer + eh_proj (4%) | n.r. / ~4.40 / n.r. / 1.56 | 4.39 / 3.67 / 2.20 / 2.19 | 3.89 / 2.99 / 2.08 / 2.04 |

B and AB cost 1.9–2.6 bits for every kind in every window. E costs 2.5–6.5 bits, most for the
attention and MTP matrices (smaller matrices) and for every kind at step 104. At step 104 the MTP
layer's update hardly depends on the batch (d_noise 0.035 of |O|; its gradient is small or aligned
with the momentum), so a target relative to its own d_noise is strict; it is 4% of the values.

### Sensitivity and predictability per rank bin

Windows 104 / 494 / 1002 (P3 residual 104 / 1002; full tables in `data/tables.md`). Rel. gain =
(|dO|/|O|) / (|dG|/|G|) for a noise-level white error in the bin (median); energy = share of
|G_X|²; noise = |G_X − G|² / |G_X|² in the bin; P3 = |G_X − P3| / |G_X|.

| bin | values | G_X energy | rel. gain | NS / polar (104 / 1002) | noise share | share of d_noise² | P3 residual |
|---|---:|---|---|---|---|---|---|
| rank 1 | 0.1% | .74 / .72 / .76 | 0.69 / 0.42 / 0.31 | 13.4 / 5.1 | .005 / .011 / .047 | .012 / .004 / .006 | 0.42 / 0.48 |
| to 1% | 1.1% | .16 / .15 / .11 | 1.88 / 0.93 / 0.78 | 4.7 / 2.4 | .03 / .06 / .13 | .07 / .03 / .03 | 0.55 / 0.71 |
| 1–2% | 1.2% | .028 / .029 / .021 | 2.70 / 1.21 / 1.02 | 3.6 / 2.2 | .07 / .12 / .24 | .05 / .03 / .03 | 0.73 / 0.87 |
| 2–5% | 3.7% | .023 / .030 / .024 | 3.49 / 1.45 / 1.21 | 2.4 / 1.8 | .13 / .19 / .32 | .10 / .07 / .06 | 0.84 / 0.94 |
| 5–10% | 5.9% | .011 / .018 / .018 | 4.49 / 1.71 / 1.41 | 1.7 / 1.5 | .23 / .28 / .39 | .09 / .08 / .08 | 0.93 / 0.98 |
| 10–25% | 17% | .012 / .021 / .026 | 6.44 / 2.15 / 1.74 | 1.26 / 1.28 | .33 / .34 / .43 | .18 / .18 / .17 | 0.98 / 0.99 |
| 25–50% | 26% | .010 / .015 / .020 | 9.94 / 2.73 / 2.23 | 1.05 / 1.10 | .39 / .39 / .45 | .20 / .23 / .23 | 0.99 / 1.00 |
| 50–100% | 44% | .011 / .013 / .019 | 13.8 / 3.78 / 3.01 | 0.57 / 0.78 | .41 / .42 / .46 | .29 / .38 / .39 | 0.99 / 1.00 |

- The update is sensitive where the gradient has almost no energy: rank 1 carries 72–76% of
  |G_X|² and is the least sensitive, while the bottom 70% of values hold 2–4% of the energy and
  cause 50–62% of d_noise². This is why E, whose step follows rms(G_X), wastes precision on the top
  and is too coarse in the bottom bins.
- Prediction removes energy only in the top bins (P3 residual 0.42–0.48 at rank 1, ≈ 1.0 in the
  bottom half). These are the insensitive bins, so it saves 0.34–0.78 bits for E and only
  0.08–0.19 on top of B. Overall residual: P1 0.51 / 0.62 / 0.62, P3 0.50 / 0.59 / 0.59, P2 (momentum)
  0.84 / 0.83 / 0.82; noise (irreducible) 0.17 / 0.22 / 0.32. Fitted β: P1 −0.91 / −0.74 / −0.69
  (consecutive gradients anti-correlated), P2 −8.0 / −5.1 / −4.2.
- The slopes (diagonal) are predictable: residual 0.15 / 0.18 / 0.14 with persistence and
  0.13 / 0.16 / 0.11 with the ping-pong identity, rank 1 excluded. But the diagonal has no
  first-order effect on the polar factor, so P3 gains only 0.03–0.08 bits over P1.
- Linearity: the per-bin linear prediction of d_noise² overshoots the measured value by 1.89 / 1.54 /
  1.46 (the response at the noise level is sublinear, or the noise is not white within a bin), so
  the share column is approximate.
- Reference levels: Megatron's `medium` NS precision gives 0.0016–0.0017 × d_noise (negligible);
  NS vs exact polar 0.39 / 0.068 / 0.058 |O|; clip factor c median 0.63 / 1.0 / 1.0.

### Change with training step

- d_noise grows 0.31 → 0.52 → 0.55 of |O| (gradient noise |G_A − G| / |G| 0.17 → 0.23 → 0.33).
- Step 104 is special: the bottom bins are 3.6–4.6× more sensitive than later (gain 13.8 vs
  3.8 / 3.0), and NS is far from the polar factor (0.39 |O|). Small singular directions are still
  unconverged, and white noise there is amplified. So E pays 1.7–1.9 bits more at 104 (A-P3 1.4–1.5), while B
  (step per bin from the measured gain, capped at the bin's noise) costs the same 2.2–2.3 bits at
  0.5 × in all three windows.
- B's saving over E at 0.5 × d_noise: 2.85 / 1.26 / 1.09 bits (104 / 494 / 1002).
- 494 and 1002 are nearly identical (within 0.1–0.2 bits for every scheme).

### Do the smoke's conclusions hold on all matrices?

- **B gives ~1 bit over E: yes**, 1.1–1.3 bits at 494 / 1002 (0.25 and 0.5 × d_noise), ≥ 0.75–0.93
  at 1.0 × (B cap-limited), and 2.6–2.9 bits at step 104. The cap is worth little at fine steps
  (B-nocap +0.01–0.08 bits at 0.25–0.5 × at 494 / 1002, +0.16 at 104).
- **Prediction adds little: on top of B, yes** (AB − B = 0.08–0.19 bits at 0.25–0.5 ×, 0 at the
  cap). On its own it is worth more than the smoke suggested: A-P3 − E = 0.34–0.54 bits at
  494 / 1002 and 0.72–0.78 at 104 (smoke 0.2–0.3). P1 does nearly all of it; P2 (momentum) ≤ 0.1.
- **C / D fail: yes for C** (one-step floors 1.1–1.5 × d_noise at every step; no error feedback).
  **D** never reaches 0.5 × d_noise. It reaches 1.0 × only at 494 (1.46 bits, worse than B) and at
  1002 (0.91 bits, below B's ≤ 1.29). That is only at the loose target where the update error
  equals the batch noise. The one-step hop class covers ≥ 93% / ≥ 82% of the values in every bin
  but the bottom one at 494 / 1002 (bottom bin 61% / 37%); at 104 it covers 7–46% of the bins
  below 5%.

### Recommendation for the in-loop test (0.8B, steps 500 → 1000 from 5566130's checkpoint, ~2.5 node-h each)

1. **B (with cap), α = 0.35**: 2.05–2.21 bits per value (7–8× less than bf16), e_O = 0.50–0.56 ×
   d_noise at 494 / 1002 (effective-batch heuristic ≈ 400 of 512).
2. **E, α = 0.71**, the matched-rate control: 2.33 bits, e_O = 0.86–0.98 × d_noise. The pair tests
   the bench's central claim at equal traffic: B should stay closer to 5566130's loss (identical runs
   agree to ±3e-4) than E.
3. Next, if both stay at the baseline: B at the cap (α ≥ 1.4: 1.29–1.35 bits, e_O ≈ 0.87 ×) with
   error feedback.

Not worth testing in-loop now: AB (0.1–0.2 bits for the closed-loop P3 machinery); A-P1 alone (cheap,
one β per part, but 0.7–0.8 bits worse than B at 494 / 1002 and 2.1 bits worse at 104); C / D (fail
one-step; they would need error feedback, which this bench cannot test).

Implementation notes: emulate inside one cluster (quantize, dequantize, count the entropy; no real
transport). Both datacenters must apply the same Ĝ = mean of the *decoded* messages, their own
included, so weights and momentum stay bitwise identical; checksum M across the DP groups. B's
shared state (basis = SVD of μ²M + (1−μ²)c·Ĝ_{t−1}, per-bin gains, noise caps) must come from
decoded data only. The caps can use Ĝ_A − Ĝ_B minus the known dither variance. The gains can use
the first-order formula times the measured NS / polar ratio per bin instead of 8 NS perturbations.
The complement of V needs no n × n matrix (Householder form, cost m²n). Measure the per-step cost
of the SVDs first.

### Accumulation effects to watch (one-step bench vs. training)

- **Momentum.** The bench measures the error in N from the current step's Ĝ with the exact shared
  M. In training the codec error also enters M (weight (1−μ)c, decay μ). For errors independent
  across steps (fresh dither seed per step), the N-error variance is
  (1−μ²)² + μ⁴(1−μ)²/(1−μ²) = 0.0095 + 0.0209 = 0.030 × the per-step error variance, 3.2× the
  one-step part. The batch noise accumulates the same way, so in the linear regime q is unchanged.
  Watch for (a) **bias**: NS turns zero-mean errors into a systematic change of O (for example,
  inflated small singular directions), which adds up over steps instead of averaging out; (b)
  errors correlated across steps; (c) shared state (bases, gains, caps, clip c) computed from
  decoded data drifting from the exact state.
- **Error feedback** (each datacenter carries ε_t = G_X + ε_{t−1} − Ĝ_X into the next step): the
  codec error becomes ε_{t−1} − ε_t (high-pass), and the momentum EMA nearly cancels it. N-error
  variance (1−μ²)² + ((1−μ²) − μ²(1−μ))² + μ⁴(1−μ)⁴/(1−μ²) = 0.0095 + 0.0027 + 0.0001 = 0.012,
  2.5× less than without EF (0.64× in amplitude, worth ≈ 0.65 bits at equal accumulated error). It
  costs one buffer per Muon matrix per datacenter. EF is optional for the unbiased, dithered B and
  required for any retest of C / D.
- **Diagnostics in the emulation** (the exact G is available there): keep a shadow exact momentum
  and log per step e_O with and without the momentum error, |M_coded − M_exact| / |M|, the running
  mean of O(Ĝ) − O (bias), the bits per value, and |ε| with EF.

### Smoke (superseded by the full bench)

8 matrices of layers 0–1, steps 494–497, d_noise = 0.52 of |O|. Bits per value for
e_O = 0.25 / 0.5 / 1.0 × d_noise:

| scheme | 0.25 | 0.5 | 1.0 |
|---|---:|---:|---:|
| E | 4.15 | 3.13 | 2.05 |
| A-P1 / A-P2 / A-P3 | 3.93 / 4.16 / 3.86 | 2.91 / 3.13 / 2.84 | 1.83 / 2.02 / 1.76 |
| B / B-nocap | 3.00 / 3.00 | 2.06 / 2.06 | ≤1.33 / 1.23 |
| AB | 3.03 | 2.07 | ≤1.33 |
| C16 / C4 | n.r. | n.r. | n.r. (best 1.34 / 1.19) |
| D / D-rel | n.r. | n.r. | 1.18 / 1.67 |

Sending nothing (Ĝ = 0) gives 1.41 × d_noise. Muon-aware precision (B) saves ~1.1 bits over E; the
predictors 0.2–0.3 bits (the previous gradient enters with β ≈ −0.7: consecutive gradients are
anti-correlated at peak LR); low-rank projection and hop skipping fail (the dropped parts carry
sensitive directions; at step 494 the single-step hop class covers almost all values). Per-bin relative
gain 0.41 (rank 1) … 3.8 (bottom half); Newton-Schulz is 6× more sensitive than the exact polar factor
in the top direction (top errors change |N|_F and hence every unconverged direction). Megatron's
`medium` NS precision: 0.0017 × d_noise (negligible).

## In-loop (training with the codec: 0.8B, steps 500 → 1000 from 5566130's checkpoint)

The bench measures one step with the exact shared state. Here the codec runs inside muon-zero1 with
GLOBAL_DP = 2 (two optimizer instances = two "datacenters", 4 GPUs each), so its errors also enter the
momentum, the shared state comes from decoded data, and errors can accumulate (see "Accumulation
effects" above). Patch set `patches/optional/xdc-codec/` (module
`megatron/core/optimizer/xdc_codec.py`, docstring = full description); unit test
`tests/test_xdc_codec.py`; summary `scripts/inloop_summary.py OUT RUN_DIR...`.

### What the emulation does

- **Where.** muon-zero1 reduce-scatters inside each instance, then all-reduces each rank's shard with
  the same rank of the other instance (`start_grad_sync`). Every Muon matrix lies whole in one
  rank's shard. Right before that all-reduce, the hook replaces, in the shard, each Muon matrix's
  gradient by this instance's encoded-then-decoded version (quantize, dequantize, count the entropy;
  no bit stream). The all-reduce then sums the two decoded messages: **both instances apply the same
  decoded average, so weights and momenta stay bitwise identical** (integer checksum of the momentum's
  fp32 bits compared across the instances every 5th step, logged as `mom_mismatch`). Everything else
  (embeddings, norms, the Adam parameters, which sit in separate buffers) is exchanged exactly.
- **Schemes**: as in the bench (B: shared singular basis of μ²M + (1−μ²)c·ĝ_{t−1}, 8 rank bins, step
  α·rms·ḡ/g_b capped at √12·ν_b, subtractive dither; E: dithered uniform, step α·rms). A = the
  instance's gradient in units of the global mean, per Muon part (QKV split as Muon does it).
- **Shared state, and why both datacenters can compute it**:
  - M_t, the momentum before the step: identical on both (same decoded updates since the start).
  - ĝ_{t−1} = c_{t−1}·Ĝ_{t−1}: the previous all-reduce result after clipping. The clip factor comes
    from the global gradient norm, which both compute from the same decoded sum.
  - The basis U, V_full: a deterministic function of the two above (`basis_mismatch` checks that
    the bits are equal).
  - The dither: seeded by (step, matrix, part, sending instance).
  - Step sizes (8 per part for B, 1 for E) are **side information** sent with the message (16 bits
    each, counted in the rate). So the gains and caps behind them need not match bitwise; they are
    computed from decoded data only.
  - ν_b² = per-bin mean square of D = (Â − B̂)/2 of the previous step (both messages are known to
    both after the exchange) in the new basis, minus the known dither variance
    (step_A² + step_B²)/48, floored at 0.25 × the mean square.
  - g_b from 8 white perturbations of amplitude ν_b in bin b through Newton-Schulz around the
    previous step's Nesterov input, every 10 coded steps.
- **Warm-up.** The first step after a (re)start is exchanged exactly and initializes the state. The
  codec state is not checkpointed, so a restart costs one exact step.
- **Error feedback (optional, `XDC_CODEC_EF=1`).**
  - Each instance keeps an fp32 residual ε per Muon matrix (zero after warm-up), codes A + ε, and
    keeps ε ← A + ε − Â (Â as actually sent, after the bf16 rounding of the message). The decoded
    sum is still the sum of the two messages.
  - Over T coded steps the message errors telescope: Σ_t (Â_t − A_t) = −ε_T (checked in the unit
    test) instead of growing like √T.
  - With EF, B's D also carries both instances' previous residuals. Their dither variance is
    subtracted as well, approximated per bin by the previous exchange's steps. Without this the
    caps drift up to √2× at the cap (fixed point of ν² = 1 + ν²/2).
- **Diagnostics per step and matrix kind** (CSV `<run>/logs/xdc_codec/xdc_r<rank>.csv`; rank 0
  prints one line per step, `xdc_codec step N: …`):
  - bits/value (entropy + tables + side info);
  - e_A, the message error against the own gradient;
  - e_G, the decoded average against the exact average (an extra, diagnostic all-reduce of the exact
    gradients);
  - e_O(shadow), the update O = NS(N̂) against a shadow update NS(N*) from an exact momentum M*
    kept in parallel (updated with the exact average and the coded run's clip factor);
  - |M̂ − M*|/|M*|;
  - the bias of the update error, |Σ_t (Ô − O*)|/|O*|/T, to compare with e_O/√T for independent
    errors;
  - every 5th step: the bench's one-step e_O and d_noise and the one-step bias;
  - with EF: |ε|/|A|;
  - seconds in the hook and in the optimizer hooks.
- **Memory** per GPU, per Muon value owned:
  - three bf16 shard copies (own, message, exact sum): 6 B;
  - int32 symbols: 4 B;
  - fp32 previous gradient, shadow momentum and two bias sums: 16 B;
  - B's basis: ~4.5 B;
  - total ≈ 30 B, ~3.9 GB per GPU here; EF adds 4 B (fp32 residual).

  5566130 peaked at ~52 GB of the 96 GB.
- **Cost** per part (1024 × 8224, TF32, unit test): basis 28 ms, B's state update 45 ms, gains 30 ms
  (every 10 steps), encode 5 ms, NS 1.1 ms. About 29 parts per rank → B adds ≈ 1–1.3 s per step
  (8.08 s in 5566130), E ≈ 0.3 s. Not optimized; the emulation measures accuracy, not speed.

### Deviations from 5566130 and from the bench

- **Code snapshot.** Same command, but the code snapshot differs: the muon-spectral patch has since
  gained the boundary-layer option (`bl`, off), `adapt:0:1` is unchanged, and the codec patch is
  added.
- **Shadow M\*** uses the coded run's clip factor, so it isolates the codec error from the clipping.
- **B's state** comes from decoded data with 1-step-old gains (re-measured every 10 coded steps).
  The bench used the exact state, so in-loop B rates on the same tensors are ~5% lower than the
  bench's (unit test: fc2 L22 1.852 vs 1.948, out_proj L1 2.744 vs 2.891 bits).
- **Precision.** The SVD Gram is in fp64; the coefficient transforms are fp32 (TF32 allowed by the
  run's matmul precision).
- **Warm-up step** at 501 is exact; 502–1000 are coded.

### Runs

Command: 5566130's (`MODEL=0.8b MBS=2 MAX_STEPS=1000 EVAL_INTERVAL=500 SAVE_INTERVAL=500
OPTIMIZER=muon-zero1 GLOBAL_DP=2 MUON_SPECTRAL=adapt:0:1 MAX_RESUBMITS=0 ./launch.sh train 2 1T`) plus
`XDC_CODEC=… [XDC_CODEC_EF=1] EXP_SUFFIX=ppmon-from500 SBATCH_NO_REQUEUE=1 DEPENDENCY=afterok:<smoke>`
and EXTRA `dist.distributed_timeout_minutes=90 checkpoint.load=<5566130>/checkpoints checkpoint.ckpt_step=500
checkpoint.exit_on_missing_checkpoint=true train.exit_duration_in_mins=<WALLTIME − 4>`. Validation at
1000 is comparable with 5566130's **2.4311** (identical runs agree to ±3e-4).

| job | what | nodes × limit | status | log / run dir |
|---|---|---|---|---|
| 5591167 | unit test v1 (debug) | 1 × 0:10 | COMPLETED, ALL PASSED (100 checks) | `logs/mbcscs-xdccodec-unit-5591167.log` |
| 5591168 | smoke B:0.35 (debug) | 2 × 0:20 | FAILED before training: pretrain.py refused the batch-size step marker without checkpoint.save (fixed; not the codec) | `logs/…-xdcB0.35-gdp2-max1000-xdcsmoke-from500-5591168.log` |
| 5592183 | unit test with EF (debug) | 1 × 0:08 | COMPLETED, ALL PASSED (190 checks) | `logs/mbcscs-xdccodec-unit-5592183.log` |
| 5592186 | smoke B:1.4 + EF, 15 steps 501–515, no save (debug) | 2 × 0:15 | COMPLETED (9:16; 9.25 s/step) | `logs/…-xdcB1.4ef-gdp2-max1000-xdcsmoke-from500-5592186.log` |
| 5592187 | **B α = 0.35** (bench: 2.05–2.21 bits, e_O 0.50–0.56 × d_noise) | 2 × 1:35 | COMPLETED: exit timer at step 887 with checkpoint (data stalls, below); codec CSV ends at 880 (flush every 10 steps, the planned exit skips the last flush) | `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB0.35-gdp2-max1000-ppmon-from500` |
| 5592188 | **E α = 0.71**, matched-rate control (2.33 bits, 0.86–0.98 ×) | 2 × 1:25 | cancelled while pending (walltime too short) → **5593871**, 2 × 2:00, exit timer 116: TIMEOUT 2:00:24, but the exit timer saved a checkpoint at **step 800** first (data stalls, ~18 s/step); 801–1000 need a continuation | `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcE0.71-gdp2-max1000-ppmon-from500` |
| 5592189 | **B at the cap (α = 1.4) + error feedback** (bench without EF: 1.29–1.35 bits, 0.86–0.88 ×) | 2 × 1:35 | cancelled while pending (walltime too short) → **5593872**, 2 × 2:10, exit timer 126: **TIMEOUT at step 761 without a checkpoint** (12:06:41, 4.21 node-h; Slurm limit 126 min instead of the 2:10 requested, because a worker ran `scontrol update TimeLimit=02:06:00` at 11:59, so the exit timer never fired; WORKLOG §19). Steps 501–761 exist only in the job log, `train_time.jsonl` and the codec CSV up to its last flush (760); continuation **5595680** cancelled. A rerun of 501–1000 from 5566130's step 500 (> 4 node-h) is pending the user's decision | `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB1.4ef-gdp2-max1000-ppmon-from500` |
| 5593873 | B α = 0.35, **continuation** of 5592187 from its exit checkpoint to 1000 (validation at 1000), `afterany:5592187` | 2 × 0:50, exit timer 46 | COMPLETED (45:55): steps 888 (exact) to 1000, validation at 1000 **2.4478** | same run dir as 5592187 (CSV / train_time append) |
| 5595680 | B α = 1.4 + EF, **continuation** of 5593872 from its exit checkpoint (~750) to 1000 (validation at 1000), `afterany:5593872` | 2 × 2:00, exit timer 112 | **cancelled** 12:14 while pending (5593872 left no checkpoint; it would only exit at the load), 0 node-h | same run dir as 5593872 (CSV / train_time append) |
| 5598743 | B α = 1.4 + EF, **rerun** 501 → 1000 from 5566130's step 500 (validation at 1000), fresh snapshot `src-71c408435ef1` (exit deadline end − 15 min, USR1 at end − 600 s, CSV flush at exit; xdc-codec patch identical to 5593872's, muon-spectral = monitor, no BL; WORKLOG §19) | 2 × 3:00 | **COMPLETED** 2026-12-11 00:18–02:01 (1:42:51, 3.43 node-h), step 1000 + validation 2.4350; see "B:1.4+EF rerun 5598743: final" | `…-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun` |
| 5604116 | **B α = 0.7 + EF** rate point (≈ 1.8 bits/value; two-term fit predicts g∞ ≈ +0.001–0.0015; see Recommendation), 501 → 1000 from 5566130's step 500 (validation at 1000), same snapshot `src-71c408435ef1` and code `p-f5a3e8fb582d` as 5598743, so the code is identical; the script differs from 5598743's only in α and the names/paths | 2 × 3:00 | **COMPLETED** 2026-12-12 01:31–03:20 (1:48:31, 3.62 node-h), step 1000 + validation 2.4343 (+0.0032); 1.64 bits/value (not 1.8: B's step cap); see "B:0.7+EF 5604116: rate point" | `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB0.7ef-gdp2-max1000-ppmon-from500` |

**Step time and walltime (2026-12-10 06:00).** 5592187 ran at 9.36–9.6 s/step for 501–550, then at 14–16 s.
The cause is **dataloader stalls**, not the codec. The data-wait timer in `<run>/logs/train_time.jsonl` read 0 s/step at
501–525, 1.25 at 526–550, 4.7 at 551–575 and ~8 from 576 on (first > 0.5 s at step 532, 05:32), on every rank of both
nodes, so the bottleneck is shared (most likely iopsstor reads). The codec cost is flat: `sec_opt` 1.03 s and `sec_hook`
0.16–0.27 s per step. The `sec_hook` spikes from step 556 on (1–3 s, alternating instances) are waits at the all-reduce
for the stalled other instance. 5566130 read the same samples with ~0 s of data wait (8.07 s/step). The rate plays no
part: the B:1.4+EF smoke ran at 9.25 s/step.
Estimates: clean E:0.71 ≈ 8.4–8.6 and B:1.4+EF ≈ 9.3–9.8 s/step; with the stall +~5 s. Startup takes 7 min to step 501,
and validation + save at 1000 ≈ 4.5 min. So E got 2:00 and B+EF 2:10: with validation they reach 1000 at up to ~13.0 /
~14.2 s/step, and they stop with a checkpoint at the exit timer otherwise. **Codec restart in 5593873**: the codec state is
not checkpointed, so the first step after the load is exchanged exactly and B's state (basis, caps, gains) is rebuilt from
decoded data. Count that step as exact in the summary. Extra cost of the fixes: **+4.0 node-h** worst case (E +1.17,
B+EF +1.17, continuation +1.67).

**Continuation 5595680 (B:1.4+EF, 2026-12-10 11:52).** Same command and run dir as 5593872 (`SRC_SNAPSHOT=src-808ccd15712a`), loads the latest
checkpoint of its own run dir (no `ckpt_step`), exit timer 112 min, 2 × 2:00 (4.0 node-h), `afterany:5593872`. **Codec restart**: as in
5593873, and the error-feedback residual also restarts from zero, so the first step after the load is exchanged exactly (count it as
exact) and the EF residual and B's state are rebuilt from there. Budget: startup 19–30 min (5593873 / 5593872), ~250 steps, validation +
save 4.3 min; it reaches 1000 at ≤ 22 s/step with a startup ≤ ~23 min, otherwise it stops some steps short with a checkpoint.
**Exit timer margin**: Megatron's timer starts 3–4.5 min after the job start, so the old rule (exit timer = WALLTIME − 4) fires at or
after the Slurm limit: 5593871's step-800 save finished 17 s after its limit (TIMEOUT), and 5593872's timer fires ≈ 20 s after its
limit (12:10:26), so its exit checkpoint may be killed. If it is lost, 5595680 exits at load (`exit_on_missing_checkpoint`), and B:1.4+EF
501–1000 needs a rerun from 5566130's step 500. Use WALLTIME − 8 from now on. **Outcome (12:14):** worse than feared: Slurm's limit for 5593872 was
126 min (sacct), not 2:10, so it was killed at 12:06:41 (step 761) 4 min before its exit timer, with no checkpoint; 5595680 cancelled.

**Done 2026-12-10 (working tree, jobs submitted from then on): `atexit.register(xdc_codec.finish)` in `XdcCodecCallback.__init__`; jobs on older snapshots still lose the rows (WORKLOG §19).** Was: **TODO (codec CSV at the exit timer).** The codec CSV is flushed every 10 steps and in `on_train_end`, which planned exits (exit timer,
batch-size step) skip through `sys.exit`, so the rows since the last flush are lost (B:0.35: 881–887; 5593872: those after its last
multiple of 10). One-line fix: `atexit.register(xdc_codec.finish)` in `XdcCodecCallback.__init__` (`train/pretrain.py`, next to
`xdc_codec.configure`), or `atexit.register(finish)` in `configure()` of the patch's `xdc_codec.py`; `finish()` only writes the
rank's own CSV (no collectives) and is a no-op when called twice. It does not help when Slurm kills the job. **Not applied**: 5595680
uses its snapshot `src-808ccd15712a`.

Job logs: `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdc<tag>-gdp2-max1000-ppmon-from500-<job>.log`.
After the runs: `python3 scripts/inloop_summary.py data/inloop <run dirs>` → `data/inloop/inloop_steps.csv`,
`inloop_kinds.csv`, `inloop.md`.

### In-loop results (2026-12-10; B:0.35 complete, E:0.71 to step 800, B:1.4+EF to step ~700: preliminary)

Scripts (login node, standard library): `scripts/inloop_summary.py` (per step / kind),
`scripts/inloop_gap.py` (paired train-loss gap against 5566130 from the job logs: same batches, same order),
`scripts/inloop_bias.py` (per kind: bits, errors, bias tests). Output in `data/inloop/`: `inloop_steps.csv`,
`inloop_kinds.csv`, `inloop.md`, `inloop_gap.csv`, `inloop_kind_bias_<run>.{csv,md}`.

**Loss.** The resume is bit-exact: the gap is 0.0000 at 501 and 502 (update 501 is exact), so the gap is caused
by the codec alone, from update 502 on. Paired train-loss gap (coded − 5566130), block means; the s.e. of a
50-step mean is ≤ 0.0004 (lag-1 autocorrelation of the per-step gap 0.3–0.8):

| steps | B:0.35 | E:0.71 | B:1.4+EF |
|---|---:|---:|---:|
| 501–550 | −0.0026 | −0.0017 | −0.0067 |
| 551–600 | +0.0026 | +0.0079 | −0.0072 |
| 601–650 | +0.0068 | +0.0155 | −0.0051 |
| 651–700 | +0.0096 | +0.0205 | −0.0037 (651–688) |
| 701–750 | +0.0115 | +0.0243 | |
| 751–800 | +0.0128 | +0.0264 | |
| 801–850 | +0.0135 | | |
| 851–900 | +0.0144 | | |
| 901–950 | +0.0152 | | |
| 951–1000 | +0.0156 | | |
| validation at 1000 | **2.4478 (+0.0167)** | | |

B:0.35 levels off. Its increments per 50 steps are 42, 28, 19, 13, 7, 9, 8, 4 × 1e-4. The fit
g∞·(1 − e^{−(t−550)/140}) gives g∞ = **+0.016**, which agrees with the validation gap. The slope over 801–1000
is still +0.0013 per 100 steps. All three codecs start with a dip below the baseline (step 503: −0.0009 /
−0.0011 / −0.0024). The per-step gap fluctuations (detrended over ±10 steps) are correlated across the three
runs, r = 0.33–0.59. So part of the weight deviation is common to every codec run. This is either the training
dynamics' generic response to a perturbation or a common systematic effect of the codec; the logs cannot tell
which.

**Rate (B:0.35).** Over the 491 logged coded steps the rate is **2.15 bits/value** (2.14 for 502–880, 2.17 for
889–1000). By 100-step window: 2.08 / 2.15 / 2.17 / 2.17 / 2.17. The bench gave 2.05–2.21. By kind
(502–880): fc2 2.59, fc1 2.27, out_proj 2.41, in_proj 1.86, attention linear_qkv / linear_proj 1.36–2.05,
MTP layer 1.40–1.93, eh_proj 1.65. E:0.71: 2.33. B:1.4+EF: 1.42.

**Errors (B:0.35; per 100-step window, all kinds pooled).**
- One-step e_O / d_noise: 0.53 / 0.50 / 0.49 / 0.49 / 0.49 (the bench gave 0.50–0.56). It does not get worse.
- d_noise: 0.50–0.51 of |O|. e_A: 0.155–0.162. e_G: 0.114–0.120.
- Momentum and basis checksums: 0 mismatches (99 checks each).
- The accumulated error against the shadow momentum, e_O(shadow), is **1.87× the one-step error** (3.5× in
  variance; the prediction was 3.2×). It is reached by step ~540 and stays flat at 0.46–0.475 up to 1000.
  |M̂ − M*|/|M*| is flat at 0.36.
- Per kind, the one-step e_O / d_noise is uneven under one global α: fc2 0.32, fc1 0.40, out_proj 0.44,
  in_proj 0.58, attention qkv / proj 0.58–1.07, MTP layer 0.60–0.95.

**Bias tests.**
- **One-step.** r₁ = |Σ_k (Ô − O1)_k| / √(n₁·mean|Ô − O1|²) over the diagnostic steps (5 apart) should be 1
  for zero-mean errors. Measured: **0.997** (76 steps, 502–877) and **0.987** (23 steps, 889–999); every kind
  0.98–1.06; E:0.71 0.989. A systematic one-step component b obeys b²/e² = (r₁² − 1)/n₁, so b ≲ 0.04 × the
  one-step error rms even in the worst kind.
- **Accumulated.** f = |Σ_t (Ô − O*)|² / (T·mean|Ô − O*|²). For zero-mean errors f levels off at the
  integrated autocorrelation time; a bias makes it grow ∝ T. B:0.35 gives f = 22.6 / 26.2 / 27.7 / 28.3 at
  T = 100 / 200 / 300 / 379, fit exactly by 30.3 − 774/T. The second segment gives the same curve (22.2 at
  T = 100), E:0.71 too (29.7 at T = 299), every kind 24–34.
- **Verdict.** The "running bias" |mean(Ô − O*)| (0.129 at T = 379, 5.3× the value for independent errors) is
  fully explained by the momentum's low-pass filtering of zero-mean errors. (1+μ)/(1−μ) = 39 for the
  momentum part, which is ~70% of the error variance, gives ≈ 28.
- **Not logged.** The bias per rank bin (top versus bottom directions) is not logged. The kind is the finest
  resolution, and no kind shows a bias.

**Cause of the growing gap.** The evidence for each candidate:
- **Newton-Schulz bias, and dither not unbiased after bf16 rounding:** rejected. Both would add a systematic
  per-step component (r₁ > 1, f growing ∝ T); neither is there. The bf16 rounding is also ~2⁻⁹ relative,
  ~1% of e_A.
- **Noise caps / basis one step behind:** rejected as a cause of growth. The one-step error and the rate stay
  flat over 500 steps, and the state matches bitwise.
- **Error accumulation:** yes, but as zero-mean noise. In the momentum it is as predicted and saturates
  (shadow error 1.87× the one-step error). The weights integrate it: the codec displacement
  D(T) = |Σ(Ô − O*)|/|O*| ≈ e_O·√(f·T) grows like a random walk with steps correlated over ~30 steps. That
  gives 49 updates at T = 379, against 9 for independent errors.
- **What the gap tracks.** It follows the low-frequency power of the update error, e_O²·f, not the one-step
  error:
  - B:0.35: 0.473² × 28.3 = 6.3.
  - E:0.71: 0.665² × 29.7 = 13.1. The ratio 2.07 matches the gap ratio 2.06–2.14 over 651–800.
  - B:1.4+EF: 0.568² × 2.3 = 0.74, 8.5× less than B:0.35. Error feedback makes the error high-pass (f ≈ 2),
    although its one-step error (1.35 × d_noise) and shadow error (0.57) are larger than B:0.35's. Its gap is
    the only one still below the baseline.
- **Reading.** The codec adds zero-mean gradient noise worth q² ≈ 0.25 of the batch-noise variance. That is like
  training with ~410 instead of 512 sequences per step at constant peak LR. The gap is the extra noise-floor
  loss, approached with τ ≈ 140 steps; "below the batch noise" is not free. The one-step criterion
  e_O/d_noise is the wrong yardstick for the loss; e_O²·f (or D(T)) is the right one.

**Open.**
- The early dip is unexplained. The candidates are a change of |Ô| / the spectrum of Ô under noise in N, or
  the generic divergence direction. Diagnostics to add: |Ô|²/|O*|² and ⟨Ô, O*⟩ per kind, and the bias per
  rank bin.
- The codec CSV loses the steps since the last flush at a planned exit (881–887 here).

**Recommendation before the next in-loop run.**
- **Error feedback by default.** It is the only lever that acts on the low-frequency error power. No changes are
  needed against Newton-Schulz bias, the dither or the state lag.
- **Rate the codecs in-loop by e_O²·f (or D(T)) per kind,** not by the one-step e_O/d_noise.
- **Add the diagnostics** above, and flush the CSV at the exit timer.

What settles it:
- **B:1.4+EF (5593872).** The model predicts an equilibrium codec cost of ≈ 0.016 / 8.5 ≈ +0.002 on top of the
  early dip. EF is confirmed at 1.42 bits if the paired gap over 901–1000 is ≤ +0.003, the slope over 801–1000
  is ≤ +0.001 per 100 steps, and validation is within +0.003 of 2.4311. If the gap instead keeps rising at
  ≈ +0.0035 per 100 steps (its 551–688 slope) to ≥ +0.008 at 1000, the low-frequency model is incomplete.
  Then the next suspect is the shared, systematic component (dip / divergence), and the diagnostics above plus
  a second dither seed are needed.
  This run needs a continuation: at ~22 s/step it stops near step 760.
- **E:0.71 (5593871, to 800).** Already consistent: its gap is 2.06–2.14× B:0.35's at equal steps, with an
  equal-ratio e_O²·f, so at equal traffic B beats E in-loop too. The model predicts g∞ ≈ +0.033. A continuation
  801–1000 (~2.7 node-h) is needed only for the validation number.

### B:1.4+EF rerun 5598743: final (2026-12-11)

501–1000 from 5566130's step 500, COMPLETED. Scripts: `scripts/inloop_gap.py`, `inloop_summary.py`,
`inloop_bias.py` as above, plus `scripts/inloop_rerun_check.py` (slope with Newey-West s.e., saturating fit,
rerun-vs-first, f(T), residual autocorrelation). Output in `data/inloop/rerun/` (`gap_blocks.md`, `check.md`,
`inloop.md`, `inloop_steps.csv`, `inloop_kind_bias_B1.4ef_rerun.csv`); 5593872 to 761 in `data/inloop/first/`.

**Loss.** Paired train-loss gap against 5566130, 100-step means, s.e. 0.0001–0.0002 (per 50 steps: −0.0066,
−0.0071, −0.0048, −0.0028, −0.0010, −0.0003, +0.0007, +0.0015, +0.0021, +0.0025):

| steps | B:0.35 | E:0.71 | B:1.4+EF rerun | B:1.4+EF first (5593872) |
|---|---:|---:|---:|---:|
| 501–600 | +0.0000 | +0.0031 | −0.0069 | −0.0069 |
| 601–700 | +0.0082 | +0.0180 | −0.0038 | −0.0042 |
| 701–800 | +0.0122 | +0.0254 | −0.0006 | −0.0009 (701–761) |
| 801–900 | +0.0140 | | +0.0011 | |
| 901–1000 | +0.0154 | | **+0.0023** | |
| slope 801–1000 / 100 steps | +0.0013 ± 0.0001 | | **+0.0011 ± 0.0002** | |
| slope 901–1000 / 100 steps | +0.0005 ± 0.0004 | | +0.0004 ± 0.0005 | |
| fit g∞ (τ) | +0.0161 (140) | | **+0.0038–0.0043 (190–230)** | |
| validation at 1000 | 2.4478 (+0.0167) | | **2.4350 (+0.0039)** | |

- **Reproducibility.** The rerun and 5593872 are not bitwise equal: the loss differs from step 502 on (by 2e-6;
  update 501 is within 1e-5 of 5566130 in all codec runs, not exactly 0). Their per-step difference grows to an s.d.
  of 0.0012–0.0019 per step (lag-1 ac 0.4–0.7), but the 50-step means agree to +0.0000 / +0.0001 / +0.0003 /
  +0.0005 / −0.0001 (501–761). The gap curve is reproduced within the block s.e.
- **Shape.** The gap rises from the dip (−0.0072 at 551–600) by +0.0095 to 901–1000, and decelerates
  (slope per 100 steps +0.0042, +0.0019, +0.0013, +0.0004). It does not keep rising at +0.0035 per 100 steps: the
  "model incomplete" branch is rejected. Equilibrium ≈ +0.004, 4× below B:0.35, at 0.66× its bits.
- **Validation noise.** eval_iters 16 × 512 sequences, the same for both runs, so the gap has no sampling noise of
  its own. What stays is the weight-state jitter, the slow (autocorrelated) part of the per-step gap: around a
  linear trend over 901–1000 its s.d. is 0.0008 (EF; lag-1 ac 0.59) and 0.0005 (B:0.35). Rerun vs first gives
  0.0006–0.0007 per run. So one validation gap carries σ ≈ 0.0006–0.0008, or ≈ 0.001 if the baseline's own
  realization counts too. The last train gaps of EF (996–1000: +0.0036 mean, +0.0039 at 1000) sit above the trend
  (+0.0028 at 1000) by about this much; validation does the same for both runs (EF +0.0011, B:0.35 +0.0007).
- **In steps.** 5566130 drops 0.050 per 100 steps near 1000, so +0.0023 is ≈ 5 steps and +0.004 ≈ 8 steps.

**Codec.** Rate **1.417 bits/value** over 502–1000 (per 100 steps 1.428 / 1.419 / 1.416 / 1.413 / 1.412).
- One-step e_O 0.71 of |O|, e_O / d_noise 1.34–1.35, flat.
- Shadow error e_O(shadow) 0.565–0.573, flat; that is 0.81 × the one-step error. EF makes the momentum error
  smaller than one step's (B:0.35: 1.87×).
- f(T) = 1.59 / 1.95 / 2.28 / 2.41 / 2.49 / 2.51 at T = 50 / 100 / 200 / 300 / 400 / 499. It levels off, with no
  ∝ T growth, so there is no bias. r₁ = 1.072 (100 diagnostic steps): b ≲ 0.04 × the one-step rms. EF couples
  diagnostic steps 5 apart through the residual, so r₁ can exceed 1 without a bias.
- e_O²·f = 0.571² × 2.51 = 0.82, 7.7× less than B:0.35 (6.3).
- **EF residual** ε = |r| / |A| is 0.266 / 0.286 / 0.307 / 0.317 / 0.323 per 100 steps. It saturates with
  τ ≈ 150–200 steps, as the gap does. e_A rises 0.368 → 0.454 and e_G 0.270 → 0.340 with it, at constant bits.

**Criteria.**

| criterion | measured | verdict |
|---|---|---|
| gap 901–1000 ≤ +0.003 | +0.0023 ± 0.0002 | pass |
| slope 801–1000 ≤ +0.001 / 100 | +0.0011 ± 0.0002 (901–1000: +0.0004 ± 0.0005) | at the limit (within 1 s.e.) |
| validation within +0.003 of 2.4311 | +0.0039; σ(single validation) ≈ 0.0006–0.001 | nominally fails by 0.0009 ≈ 1σ: not significant |

EF is confirmed qualitatively: the gap saturates and it is 4× below B:0.35. The quantitative prediction (+0.002 on
top of the dip; 0.016 × 0.82 / 6.3 = +0.0021) is low by about 2× (fit +0.004, validation +0.0039). The e_O²·f
term alone misses part of EF's cost. Two candidates, which the logs cannot separate:
- **A high-frequency term.** EF's one-step error power e_O² = 0.50 is 8× B:0.35's (0.064). Fitting
  g∞ = a·e_O²f + b·e_O,1²: B:0.35 g∞ 0.016, EF 0.004 give a = 0.0025, b = 0.0039. This term is ~half of EF's gap
  and ~2% of B:0.35's.
- **The delayed gradient in the residual.** ε grows with the gap's τ.

The dip is also deeper with EF: −0.0071 against −0.0026 for B:0.35 and −0.0017 for E:0.71. It is still unexplained.

**Recommendation.**
- **Default codec: B:1.4+EF.** It uses 1.42 bits/value, 11× below bf16, at an equilibrium cost of ≈ +0.004
  (≈ 8 steps at step 1000).
- **Next step: the 35B test, once the double-sync fix (base patch 0002) is in.** Start with a short smoke that
  checks three things: memory at the final batch with the EF residual buffer; which matrix kinds the codec covers
  (the experts); rate and e_O per kind. Then judge the 35B run by the paired gap against its own exact control.
- **E+EF control: not worth a run.** EF equalizes the e_O²·f term, and E's one-step error at equal bits is
  larger (0.36 at 2.33 bits against 0.25 at 2.15). So the two-term model predicts that E+EF loses too.
- **0.8B rate point, only if wanted while waiting for the fix: B:0.7+EF** (submitted 2026-12-11 as **5604116**, runs table). It costs ≈ 1.8 bits (−0.37 bits per
  doubling of α). [2026-12-12: measured 1.64 bits; B's step cap makes the rate flatten at α ≥ 1.4, see the B:0.7+EF section.] The two-term fit predicts g∞ ≈ +0.001–0.0015, so it tests the fit and whether EF reaches the
  baseline within noise below Dion's 2.4–2.6 bits.
- **No lower rate.** The same fit puts B:2.8+EF (≈ 1.05 bits) at ≈ +0.01–0.016, no better than B:0.35 without EF. [2026-12-12: wrong, B:2.8 is the same capped codec as B:1.4; see the B:0.7+EF section.]
- **Logs.** Add the diagnostics from "Open" (|Ô|²/|O*|², ⟨Ô, O*⟩, bias per rank bin) to explain the dip. EF's
  residual is not checkpointed: every restart begins with one exact step and an empty residual.

### B:0.7+EF 5604116: rate point (2026-12-12)

501–1000 from 5566130's step 500, COMPLETED 2026-12-12 01:31–03:20 (1:48:31, 3.62 node-h). Same snapshot and build
as 5598743; only α differs. The resume is exact: the gap is 0 at 501 and +9e-6 at 502. Script
`scripts/inloop_rate_point.py`: the three runs side by side, Newey-West slopes, single and dip+saturation fits, and
the model refit; it reuses the helpers of `inloop_rerun_check.py`. Output in `data/inloop/b07ef/` (`rate_point.md`,
`gap_blocks.md`, `inloop_gap.csv`, `inloop.md`, `inloop_steps.csv`, `inloop_kinds.csv`,
`inloop_kind_bias_B0.7ef.csv`).

**Loss.** Paired train-loss gap against 5566130, 100-step means (Newey-West s.e. ≤ 0.0005; for the difference
column 0.0002–0.0003):

| steps | B:0.35 | B:1.4+EF | B:0.7+EF | B:0.7+EF − B:1.4+EF |
|---|---:|---:|---:|---:|
| 501–600 | +0.0000 | −0.0069 | −0.0057 | +0.0012 |
| 601–700 | +0.0082 | −0.0038 | −0.0028 | +0.0010 |
| 701–800 | +0.0122 | −0.0006 | +0.0002 | +0.0008 |
| 801–900 | +0.0140 | +0.0011 | +0.0014 | +0.0002 |
| 901–1000 | +0.0154 | +0.0023 | **+0.0023** | −0.0000 ± 0.0002 |
| dip minimum (20-step mean, step) | −0.0035 (524) | −0.0088 (549) | −0.0076 (558) | |
| slope 801–1000 / 100 steps | +0.0013 ± 0.0001 | +0.0011 ± 0.0002 | +0.0008 ± 0.0001 | −0.0002 ± 0.0002 |
| slope 901–1000 / 100 steps | +0.0005 ± 0.0004 | +0.0004 ± 0.0005 | +0.0002 ± 0.0004 | |
| fit g∞ (τ), fits from 551 / 601 / 701 | +0.0161–0.0176 (140–230) | +0.0038–0.0043 (190–230) | +0.0029–0.0033 (140–180) | ≈ −0.001 |
| validation at 1000 | 2.4478 (+0.0167) | 2.4350 (+0.0039) | **2.4343 (+0.0032)** | −0.0007 (σ ≈ 0.001) |

- B:0.7+EF per 50 steps: −0.0056, −0.0057, −0.0038, −0.0018, −0.0004, +0.0009, +0.0012, +0.0016, +0.0023, +0.0023.
- The dip is shallower by ≈ 0.0012, and the gap crosses zero earlier (step 750 against 781). From ~850 on, the
  curve joins B:1.4+EF's, and the two are equal over 901–1000. The slope is lower by 0.0002 ± 0.0002 and the fitted
  end level by ≈ 0.0009.
- The noise at 901–1000 is like B:1.4+EF's: slow part s.d. 0.0007, 996–1000 mean +0.0034 against a trend of
  +0.0024. Validation sits ≈ +0.001 above the train trend in all three runs.
- The prediction was +0.001–0.0015. Measured: +0.0032 (validation) and +0.0029–0.0033 (fit). It missed.

**Codec.** The rate is 1.644 bits/value, not 1.8. Per 100 steps it is 1.593 / 1.634 / 1.658 / 1.664 / 1.673, so it
rises, while B:1.4+EF's stays flat. The reason is B's step cap at √12·ν_b. In the bench, α = 0.7 gives 1.48–1.58
bits without EF, and α = 1.4 / 2 / 2.8 all give 1.29–1.35 bits, the same to 0.015 bits. The "−0.37 bits per doubling
of α" in the recommendation above is the slope below α = 0.5, extrapolated into the cap. So this rate point is
**+0.23 bits (+16%)** over B:1.4+EF, not +0.4.

| | B:0.35 | B:1.4+EF | B:0.7+EF | ratio 0.7+EF / 1.4+EF |
|---|---:|---:|---:|---:|
| bits/value | 2.149 | 1.417 | **1.644** | +0.23 bits |
| one-step e_O (of \|O\|) | 0.253 | 0.707 | 0.596 | 0.84 |
| one-step e_O / d_noise | 0.50 | 1.34 | 1.12 (1.18 → 1.09) | 0.84 |
| e_O against the shadow momentum | 0.473 | 0.571 | 0.482 | 0.84 |
| f (T) | 28.3 (379) | 2.51 (499) | 2.27 (499) | 0.90 |
| X = e_O,shadow² · f | 6.33 | 0.82 | 0.53 | 0.64 |
| Y = e_O,1-step² | 0.064 | 0.50 | 0.36 | 0.71 |
| EF residual ε, 901–1000 | – | 0.323 | 0.256 (0.233 → 0.256) | 0.79 |
| r₁ (100 diagnostic steps) | 0.997 | 1.072 | 1.065 | |

- The extra 0.23 bits cut every error by 16%, which is what rate-distortion predicts (2^−0.23 = 0.85).
- f(T) is 1.52 / 1.76 / 2.16 / 2.26 / 2.29 / 2.27 at T = 50 / 100 / 200 / 300 / 400 / 499. It levels off, so there
  is no bias. Shadow over one-step error is 0.81, as with B:1.4+EF.
- One-step e_O / d_noise per kind: fc2 0.81, fc1 1.00, out_proj 1.01, in_proj 1.26, attention 1.23–1.75, MTP layer
  1.27–1.61.

**Does the gap scale with e_O²·f?** Not alone. With one coefficient a, fitted to B:0.35 (0.0025–0.0027), a·X gives
+0.0022 and +0.0014 for the two EF runs. Both lie below their measured end levels (validation +0.0039 / +0.0032;
fit +0.0038 / +0.0029) by the same amount, +0.0015–0.0018. Every two-parameter model fits all three runs within
noise. End level = validation gap; "fit" = the saturating-fit g∞ from 601:

| model | coefficients | fitted B:0.35 / 1.4+EF / 0.7+EF | rms resid (fit / validation) | B:0.35+EF (≈ 2.2 bits) |
|---|---|---|---:|---:|
| a: a·X | 0.0027 | +0.0171 / +0.0022 / +0.0014 | 0.0013 / 0.0014 | +0.0006 |
| b: a·X + b·Y | 0.0026, 0.0041 | +0.0167 / +0.0042 / +0.0028 | 0.0001 / 0.0003 | +0.0012–0.0013 |
| c: a·X + c_EF (EF floor) | 0.0026, 0.0018 | +0.0167 / +0.0040 / +0.0032 | 0.0001 / 0.0000 | +0.0022–0.0024 |
| d: a·X + k·ε² | 0.0026, 0.020 | +0.0167 / +0.0042 / +0.0027 | 0.0002 / 0.0004 | +0.0012–0.0013 |

- **The e_O²·f coefficient is stable.** a = 0.0026 ± 0.0001 in every model and for every target (train 901–1000,
  fit, validation). This term explains B:0.35, E:0.71 and about half of each EF run's end level.
- **The EF excess did not shrink measurably.** End level minus a·X is 0.0018 → 0.0018 (validation) and
  0.0017 → 0.0015 (fit) from α 1.4 to α 0.7. A term that scales with error² (models b, d) predicts −30 to −37%, to
  ≈ 0.0012. The difference, ≈ 0.0005, is about 0.5σ. So the three runs cannot rank models b, c and d. The models
  differ only when extrapolated.
- **Why +0.23 bits bought only ~0.0007.** There were few extra bits. +0.23 bits cut the errors by 16% and the
  error-power terms by 29–36%. Applied to B:1.4+EF's codec cost (≈ +0.004 at the end level), the models expect
  −0.0013 to −0.0015 (b, d) or −0.0007 to −0.0008 (c). Measured: −0.0007 (validation), −0.0009 (fit), and 0.0000
  (train 901–1000, where the shallower dip still masks the gain). That is about half of what b and d expect and all
  of what c expects; the shortfall against b and d, ≈ 0.0006, is about 0.5σ.
- **The early dip scales with the one-step error.** Its minimum is 0.0088 / 0.0076 / 0.0035 at e_O,1 = 0.71 / 0.60 /
  0.25. Between the EF runs the ratio is 1.16, against 1.19 for e_O,1. Linear scaling predicts 0.0031 for B:0.35;
  it measured 0.0035. The dip decays slowly: a joint fit of the two EF runs,
  −d·e^{−(t−501)/τ_d} + G·(1 − e^{−(t−501)/τ}), puts τ_d at 300–400. It leaves G undetermined: +0.004 to +0.007 for
  τ = 100–400, with equal rms. If the dip is a transient, ≈ 0.002 of it still hides in the gap at 1000. Then the EF
  equilibrium lies above the end levels above, and the "EF floor" may be part of the same effect.
- **A hypothesis for the dip (not testable from these logs).** Noise in M̂ shrinks the update's component along
  O*, which acts like a lower LR: the loss drops faster first and progresses more slowly later. Testing it needs
  ⟨Ô, O*⟩ and |Ô|/|O*|.

**Predictions for other rates.**
- **Higher rate with EF.** B:0.35+EF costs ≈ 2.2 bits (the bench gives +0.6 bits per halving of α below the cap)
  with errors × 0.70. The models predict +0.0012–0.0013 (b, d) or +0.0022–0.0024 (c). That saves at most
  0.0015–0.0027 against B:1.4+EF, for +0.8 bits (+55% traffic, close to Dion's 2.4–2.6 bits).
- **Lower rate.** Raising α cannot reach it, because α ≥ 1.4 is the same capped codec. So the earlier "B:2.8+EF
  ≈ 1.05 bits" line is wrong. A rate below ~1.4 bits needs a different quantizer, for example a coarser cap or
  skipping rank bins. Neither has been tested in-loop.

**Recommendation.**
- **Default: B:1.4+EF**, which is the same as the cap (1.42 bits). B:0.7+EF costs +16% traffic for −0.0007 ± 0.001
  in validation and an equal train gap over 901–1000. It is not worth it. The EF cost of ≈ +0.003–0.004 (6–8
  steps at step 1000) is the yardstick for the 35B test.
- **Judging the 35B test.** With EF the gap stays negative for the first ~250–280 coded steps and saturates with
  τ ≈ 150–230. So judge the 35B run by the paired gap level and slope after ≥ 400–500 coded steps, not by an early
  window.
- **0.8B before 35B.** Nothing more is needed for the rate decision. One cheap test is optional and needs no code
  change: the codec at near-zero error with EF (α = 1e-4, 501–650, ≈ 1 node-h). If that run still dips, the
  machinery causes the dip: update 501 differs by ≤ 1e-5, or the residual or state handling. If it does not dip,
  codec error causes it, and the ⟨Ô, O*⟩ and |Ô|/|O*| diagnostics (a patch change) can test the
  effective-LR reading.
