# MoE-aware Muon: should an expert's step depend on its tokens or its noise? (design, 2026-12-10)

WORKLOG §21. Writing and desk math only: no Slurm jobs. Two login-node scripts on existing data (< 1 s each):
- `scripts/expert_snr_fit.py` → `data/expert_snr_fit.md`: how far load explains the per-expert noise scale of
  35B-A3B (stage 0, norm runs 5591051 / 5591052), persistence 1,000 → 1,500, floor and signal shares per load bin.
- `scripts/momentum_floor.py` → `data/momentum_floor.md`: noise floor and tracking speed of a sign step behind
  Nesterov momentum, for μ = 0 … 0.99.

Background: `../2026-12-09-moe-pingpong-noise/README.md` (35B noise scale, stage-1 double-reduction bug),
`../2026-12-08-pingpong-scaling/THEORY.md` (C4, C5, Part 4), `../2026-12-09-muon-boundary-layer/RESULTS.md`.

## Short answer

- **Noise alone does not say "noisy experts should step shorter".** For a sign or polar step, the greedy step is
  η* = 0.21·z·d: the gradient SNR z of the direction times its distance d to the optimum (§1.3). A rare expert has a low z,
  but on 35B it also has a smaller absolute noise, a much smaller signal and, if curvature scales with tokens, a
  larger distance. With the measured load laws (tr Σ ∝ l^0.67, |g|² ∝ l^1.05, B_simple ∝ l^−0.43) the greedy step goes as
  **η* ∝ l^(0.76 − β)**, where β is the unmeasured load exponent of the expert's curvature. At β = 1 (curvature ∝
  tokens) rare experts should step *longer* (l^−0.24). Only if every expert is equally far from its optimum does the
  intuitive rule η ∝ SNR ∝ l^+0.21 hold.
- **If the experts sit at their noise floor (likely at constant LR), the greedy rule is a uniform halving** of the step
  for every expert (η* = η/2 whenever excess = floor). That is the annealing effect that 0.8B already showed (whole step
  × 0.5: −0.037 validation). It is not a redistribution between experts.
- **Longer momentum for noisy experts does not help.** In the noise regime a longer μ is equivalent to a longer step: the
  floor at a fixed tracking speed is 0.68 for every μ ≥ 0.9 (no momentum: 1.00). It only adds lag (18 → 38 steps at
  μ = 0.975) and weakens the sign of the hop. The model reproduces the toy's floor (1.216 against 1.218, C5).
- **Load explains only 18% of the per-expert noise scale** (R² of log B on log load 0.18 / 0.19; residual scatter ×3.1).
  The rest persists over 500 steps (r = 0.59), so a measured SNR targets better than token counts. But every SNR
  estimator built from the gradient or the momentum depends on the step itself, and with a positive exponent that is a
  positive feedback. Token counts are exogenous.
- **Proposal.** Muon with a per-expert step multiplier m_e = exp(γ·σ_m·ẑ_e), renormalized to mean 1 per layer: ẑ_e is the
  standardized log of the expert's smoothed token count (P2) or of its momentum SNR (P1, the matrix-level analogue of
  Adam's variance adaptation). γ = ±1 sets the direction and σ_m the strength. Free online: the router's global counts are
  already on every rank, and muon-zero1 keeps every expert matrix whole on one rank.
- **Cheapest decisive experiment: a two-sided sign test on 35B.** Two arms of 200 steps from checkpoint 1,000 (5575983,
  read-only), token rule with γ = +1 (rare experts shorter) and γ = −1 (rare experts longer), σ_m = 0.5. Control: the
  existing constant-LR continuation 5577149 on identical batches (5591051 matched it to ≤ 4e-4 in loss over 12 steps).
  **~21 node-h expected, 28.3 worst case** (unit test 0.25 + smoke 4.0 + 2 × 12.0). (Δ₊ − Δ₋)/2 measures the first-order
  effect, (Δ₊ + Δ₋)/2 the cost of the spread. Run on 5577149's code, **without** the double-reduction fix, so the control
  stays valid; anything that uses the datacenter half-batch norms needs the fix.
- **Superseded by the user's decision of 2026-12-10 (WORKLOG §20): patch 0002 stays a base patch**, so the arms
  run with the fix and 5577149 (bug) is no longer a paired control. The test needs a third arm, a control with the
  rule off on the fixed base, same batches (8 × 1:30, +12.0 node-h worst / ~8.5 expected): **~40 node-h worst, ~30
  expected** (cheaper 120-step variant ~32 / ~22). The smoke compares against that control, not against 5577149.

## 1. Math

### 1.1 What Muon does to an expert

Expert matrix e has load l_e = tokens per step / 65,536 (the mean; 10/50/90% of l = 0.11 / 0.74 / 2.13 at step 1,000),
true gradient g_e, per-step noise covariance Σ_e / GBS, and B_e = tr Σ_e / |g_e|² (B_simple, sequences). Muon steps by
η·scale·polar(N_e), where N is the Nesterov momentum (lerp form, μ = 0.95). The polar factor discards the magnitude of
N: an expert whose momentum is mostly noise takes the same spectral step as a clean one. Adam does not, because
|m̂/√v̂| < 1 when the noise dominates (§3). Along one singular direction (THEORY.md: loss ½hx², gradient hx + ξ with ξ
of std s, step −η·sign(N)) the relevant numbers are ρ = hη/s and the gradient SNR z = h|x|/s.

### 1.2 Noise floor and tracking speed (small ρ)

In the noise regime x drifts slowly against the filter. The drift is E[sign N | x] = √(2/π)·hx/(‖w‖s) (DC gain 1), and the
diffusion per step is η²D with D = 1 + 2Σ_k (2/π) arcsin(c_k), the sign autocorrelation of the filtered noise. Hence

    floor     F = ½h·Var x = η·s·‖w‖D / (4√(2/π))         (independent of h)
    speed     k = √(2/π)·ρ/‖w‖  per step (the excess relaxes at 2k)

(`data/momentum_floor.md`):

| μ | ‖w‖ | D | F / (η s) | k / ρ | floor at fixed speed ‖w‖²D | lag μ²/(1−μ) | H(−1) | hop-sign SNR / ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.000 | 1.0 | 0.313 | 0.80 | 1.000 | 0 | 1 | 0.500 |
| 0.9 | 0.266 | 9.6 | 0.802 | 3.00 | 0.681 | 8.1 | 0.147 | 0.277 |
| **0.95** | 0.174 | 22.3 | **1.216** | 4.58 | 0.677 | 18.0 | 0.074 | 0.213 |
| 0.975 | 0.118 | 49.0 | 1.809 | 6.77 | 0.680 | 38.0 | 0.037 | 0.158 |
| 0.99 | 0.072 | 131 | 2.973 | 11.0 | 0.686 | 98.0 | 0.015 | 0.104 |

Check: the toy (THEORY.md C5) measured 0.306 without momentum and 1.218 with Nesterov; this gives 0.313 and 1.216.
Valid while the relaxation time 1/k ≫ the lag (ρ ≲ 0.01 at μ = 0.95), i.e. for the bulk directions of a
noise-dominated matrix.

### 1.3 The greedy step

dE/dt = −2k(E − F) = −9.2·(hη/s)·(E − 1.216ηs). Maximizing the decrease over η gives

    η* = 0.41·E/s,   i.e. the excess is held at twice its own floor (E = 2F(η*));
    in observables:  η* = 0.21·z·d = 0.21·z²·s/h,   z = h|x|/s (SNR),  d = |x| (distance).

Above the floor (E > 2F) the step should be longer, at the floor (E = F) it should be **η/2**. This is the McCandlish
"greedy" step for a sign update. Like every greedy rule it has a short-horizon bias and comes out too small for a
whole run, so only *relative* use is safe: between experts, or as a ratio to the tuned schedule.

The same scaling comes from the alignment argument. In the noise-dominated limit polar(N) ≈ N/σ̄_noise, so
E⟨g, polar N⟩ ∝ SNR, while the second-order cost of the step does not depend on the noise. The greedy η therefore scales
as the SNR amplitude: for SGD the optimal LR goes as B/B_noise, for sign/polar updates as √(B/B_noise). That is
Li et al.'s small-batch √ regime (§3). A smooth version is A = (1 + R)^−1/2, with R the noise/signal power ratio of what
gets orthogonalized.

### 1.4 What this says per expert: an SNR factor and a distance factor

Measured load laws (stage 0, `data/expert_snr_fit.md`; ordinary least squares on log–log, all matrices with |g|² > 0):

| | 1,001–1,012 | 1,501–1,512 |
|---|---|---|
| B_simple 10/50/90% | 1,160 / 5,020 / 21,000 | 1,650 / 7,880 / 36,900 |
| \|g\|² ≤ 0 (no estimate) | 3.1% | 6.1% |
| slope of log B on log l (R²) | −0.41 (0.18) | −0.44 (0.19) |
| slope of log tr Σ (R²) | +0.71 (0.40) | +0.63 (0.24) |
| slope of log \|g\|² (R²) | +1.10 (0.41) | +1.01 (0.29) |
| residual scatter of B after load | ×3.1 | ×3.2 |

Persistence of the same matrices from 1,000 to 1,500 (Pearson r of logs): load 0.73, tr Σ 0.92, |g|² 0.85,
B 0.67, B residual after load 0.59.

With z² ∝ 1/B ∝ l^0.43, absolute noise s ∝ √tr Σ ∝ l^0.33 and curvature h ∝ l^β, the greedy rule gives
η* ∝ z²·s/h ∝ **l^(0.76 − β)**:

| assumption | η* vs load | rare experts |
|---|---|---|
| iid tokens (B ∝ 1/l, tr Σ ∝ l), β = 1 | l^+0.5 | shorter (the naive "√tokens" rule) |
| equal distance d across experts (SNR-only rule) | l^+0.21 | shorter |
| measured laws, β ≈ 0.76 (what stationarity at the floor implies, see below) | l^0 | same: uniform η/2 |
| measured laws, β = 1 (per-token curvature independent of load) | l^−0.24 | **longer** |

Why the naive rule fails: an expert with 1/κ of the tokens is not a κ-times-smaller batch of the same loss. Its
loss term has gradient and curvature both ∝ l, and only its noise goes as √l. On 35B the per-token mean gradient of busy
experts is also smaller (|g|² ∝ l^1.05, not l²): they are closer to converged. The low SNR of rare experts comes from a
tiny signal, not from a large noise.

**Stationarity.** At the floor z² = 2hE/s² = 2.43ρ, so h ∝ z²s/η ∝ l^0.76 and η* = 0.41F/s = η/2 for every expert.
At constant LR the bulk noise directions relax within 1/(9.2ρ) ≈ 10–100 steps (ρ = 0.01–0.001), so after 500 steps at
constant LR most of them sit at their floor, and what keeps an expert above it is a moving optimum (H2, routing drift).
With drift speed v the tracking optimum is η* ∝ (v²s/h)^1/3 ∝ l^((0.33−β)/3)·v^2/3. That is flat to slightly longer for
rare experts, and longer still if rare experts' token sets drift more.

**Where the floor sits** (equal step, floor ∝ √tr Σ; `data/expert_snr_fit.md`):

| load bin | share of matrices | share of the expert floor | share of signal \|g\|² (1,000 / 1,500) |
|---|---:|---:|---:|
| l < 0.5 | 34–37% | 23% | 11% / 5% |
| 0.5–1 | 25–26% | 25% | 13% / 11% |
| 1–4 | 36–38% | 50–51% | 70% / 80% |
| > 4 | 1–2% | 1–3% | 5% / 4% |

Halving the step of every expert with l < 0.5 releases at most ~11% of the experts' floor. The busy experts hold half
of the floor and most of the signal.

### 1.5 Momentum per expert

Nesterov momentum averages the descent (DC) signal at gain 1 and the noise at ‖w‖ = 0.174 (≈ 1/33 in variance). That
is the "average longer" knob. In the noise regime, however, a longer μ raises the speed k and the floor F by the same
factor: the floor at fixed speed, ‖w‖²D, is 0.68 for every μ ≥ 0.9. A longer μ at a fixed η is therefore a longer step
in disguise. It also costs lag (18 → 38 → 98 steps, and the toy's first overshoot scales with it) and makes the hop's sign
noisier (hop-sign SNR 0.21ρ → 0.10ρ). Malladi et al.'s SDE rule (batch/κ → η/√κ, 1−β ∝ κ, i.e. longer momentum in steps)
keeps the trajectory equivalent in sample time. It is not an optimality rule, and it treats a rare expert as a smaller
batch, which §1.4 shows it is not. **Keep μ uniform and use η_e as the knob.** Gradient accumulation (step every k steps
on the summed gradient) gives the same floor and speed as η/√k, but multiplies the lag in steps by k. Its only advantage
is traffic (P4).

### 1.6 Clean hopping and progress

- The clean hop needs ρ = hη/s ≈ 10. Its excess h(cη)²/8 against the noise floor 1.216ηs has the ratio ρ/9.7: above
  ρ ≈ 10 the hop dominates, below it the noise floor dominates. Both grow with η.
- Shortening a noisy expert lowers its ρ. Its front recedes further (uphill falls) while its loss improves. A bigger batch
  instead raises ρ. **So the front is not a success metric for any per-expert step rule. The loss is.**
- Hopping directions still do work: rank 1 does 12–33% of the cross-fit work on 0.8B
  (`../2026-12-09-three-part-split/README.md` §3.1), and the asymmetric hop tracks a moving optimum.
- The boundary layer's lead faded (RESULTS.md: −0.08 at 250–275, gone after 700) because the shortened *hopping*
  directions re-sharpened (THEORY Part 4 (b)), and the hop store ∝ h.
- In the noise regime the floor does not depend on h, so a gain from shortening noisy directions should not fade by
  re-sharpening. It can fade only through slower tracking, as the 0.8B half step did (−0.038 → −0.033 over 300 steps).
  The routed experts at 35B (no front since step ~575; B/GBS 2.6–3.9) are in this regime.

## 2. Estimators available online at no extra communication

| estimator | formula per expert matrix e | where the inputs are | cost | depends on the step? | bug-sensitive (stage 1, 2 instances) |
|---|---|---|---|---|---|
| tokens | l_e = EMA₀.₉(tokens_e,t)/mean | router `global_tokens_per_expert` (already all-reduced for `global_aux_loss`; the gradstat patch keeps it as `last_global_tokens_per_expert`) | 0 | **no (exogenous)** | no |
| one-step noise from the datacenter halves | Q̂_e = \|G_own\|² − \|G\|² estimates tr Σ_e/GBS (b = GBS/2: E\|G_A\|² − E\|G\|² = tr Σ/b − tr Σ/2b); \|ĝ\|² = \|G\|² − Q̂ | the norm hook of `xdc-gradstat` (`record_pre_inter_instance_sqnorms`): own and reduced norms are both local to the datacenter, and muon-zero1 keeps every Muon matrix whole in one rank's shard | 2 norms per matrix | yes (\|g\|² holds the floor's restoring force) | **yes**: the hook records the second, mixed shard → needs patch 0002 |
| momentum SNR (static signal) | r_e = \|N_e\|²/V̂_e with V̂ = bias-corrected EMA₀.₉₅(\|G_e\|²); R^M = w²(1−r)/(r−w²), w² = 0.0303; A_e = (1+R^M)^−½ | the owner rank has G_e (main grad) and N_e (Muon's input) | 2 norms + 1 float of state | yes | no: it measures the gradient the optimizer actually gets |
| momentum SNR with measured noise | R^M = w²Q̂/(\|N\|² − w²Q̂) (no static-signal assumption) | as above + Q̂ | as above | yes | yes (Q̂) |
| per direction | singular values of N against the noise edge τ(√m + √n), τ² = w²Q̂/(mn) (Marchenko–Pastur; assumes isotropic noise, which gradient noise is not) | the adapter's top-K SVD (`muon-spectral`) | the monitor's | yes | yes (Q̂) |
| curvature h_e (the missing factor) | secant ⟨G_{t+1} − G_t, U_t⟩/η along the step; cross-fit from the monitor's other-datacenter projections | owner rank; monitor | 1 inner product | – | – |

Static-signal multipliers on the step-1,000 noise data (`data/expert_snr_fit.md`): A from the momentum SNR, 10/50/90% =
0.67 / 0.88 / 0.97 (1,500: 0.56 / 0.83 / 0.95). A from the one-step SNR is 0.15 / 0.30 / 0.55. The token rule l^0.25 is
0.61 / 0.94 / 1.21. Between them sits the truth: how static each expert's signal is over ~20 steps, which
|N|²/V̂ measures directly.

**Feedback.** At the floor z² = 2.43ρ ∝ η, so every gradient- or momentum-based SNR falls when the step shrinks. With
γ > 0 (shrink the low-SNR experts) the loop "shorter → lower SNR → shorter" is positive and bounded only by the clip;
with γ < 0 it is stabilizing. Token counts are the only exogenous signal. Use them for the first test.

## 3. Relation to known methods

Verification status: **[v]** checked by a web search today (abstract or summary level); **[m]** from memory, not
re-checked; **[s]** seen only in a secondary summary.

- **Noise scale and batch size.** McCandlish et al. 2018, *An Empirical Model of Large-Batch Training*
  (arXiv:1812.06162) **[m]**: B_simple = tr Σ/|G|², SGD's ε_opt = ε_max/(1 + B_noise/B), critical batch ≈ B_noise. The
  estimator of `../2026-12-09-moe-pingpong-noise` is theirs, with two datacenters as the two batch sizes.
- **Sign/Adam updates.** Li et al. 2024, *Surge Phenomenon in Optimal Learning Rate and Batch Size Scaling* (NeurIPS,
  arXiv:2405.14578) **[v]**: for sign-based updates the optimal LR scales as √B at small batch, peaks at B = B_noise and
  levels off at large batch, and the peak moves to larger batches during training. That matches the √ regime of §1.3
  and the 1.5× growth of B_simple from 1,000 to 1,500.
- **SDE scaling rules.** Malladi et al. 2022, *On the SDEs and Scaling Rules for Adaptive Gradient Algorithms*
  (NeurIPS, arXiv:2205.10287) **[v]**: square-root LR rule for Adam/RMSprop when the batch changes, with the moment
  coefficients rescaled. Read per expert it would give η ∝ √tokens and longer momentum for rare experts. §1.4–1.5
  explain why an expert is not a smaller batch.
- **Adam's implicit per-parameter normalization.** Kingma & Ba 2015 (arXiv:1412.6980, §2.1) **[m]** call
  m̂/√v̂ an SNR and note the step shrinks as it falls ("automatic annealing"). Balles & Hennig 2018, *Dissecting Adam*
  (ICML, PMLR 80) **[v]**: Adam = sign of the momentum × a variance adaptation factor that shortens the update where the
  relative variance is high; SVAG transfers that factor to SGD. **P1 is this variance adaptation at matrix granularity on
  top of Muon's polar direction.** Muon has none: polar(N) has unit singular values whatever the SNR.
- **Muon variants with second moments.** NorMuon (Li et al. 2025, arXiv:2510.05491, ICML 2026) **[v]** keeps a per-row
  second moment *of the orthogonalized update* and normalizes rows. AdaMuon (Si et al. 2025, arXiv:2507.11005) **[v]**
  does the same element-wise, with RMS matching. My reading (not checked against their code): a noise-dominated polar
  factor has the same row norms as a clean one, so neither shortens low-SNR matrices. Megatron has both as
  `TensorParallelAdaptiveMuon` (`moment2_method` "adamuon" / "normuon", `emerging_optimizers.py` 330).
- **Muon on MoE.** Moonlight (Liu et al. 2025, *Muon is Scalable for LLM Training*, arXiv:2502.16982) **[v]** trains a
  16B-A3B MoE with Muon, attributing scalability to weight decay and per-matrix update-RMS matching
  (0.2·√max(A, B)). I found no per-expert scaling. One MoE recipe orthogonalizes each expert separately with a batched
  Newton–Schulz **[s]** (search summary; paper not identified). *Let's Scale Step by Step* (arXiv:2608.20061) **[s]**
  reportedly notes that top-k routing gives experts different effective batches, noise scales and possibly optimal
  update scales, and leaves per-expert LR adaptation to future work. *Hyperparameter Scaling Laws Across MoE Sparsity*
  (arXiv:2609.08690) **[s]**, seen only through a review page, links per-expert token counts to noise and lower optimal
  LR at higher sparsity. µP for MoE (arXiv:2508.09752) **[s]** scales with width and expert count, not per-expert load.
  **No published per-expert, load- or SNR-dependent Muon step was found.**
- **Muon's equal step as a feature.** Wang et al., *Muon Outperforms Adam in Tail-End Associative Memory Learning*
  (arXiv:2509.26030, ICLR 2026) **[v]**: Muon's isotropic spectrum learns rare (tail) classes in a balanced way where
  Adam does not, with FFNs as the main contributors. Rare experts are a kind of tail, which argues against shortening
  them (γ < 0 or 0).
- **Load balancing.** Aux-loss-free balancing with per-expert router biases (Wang et al. 2024, DeepSeek,
  arXiv:2408.15664) **[m]** is the router-side counterpart of the feedback risk in §4. This model uses
  `global_aux_loss` with coefficient 1e-3.
- **Short-horizon bias** of greedy LR rules: Wu et al. 2018, ICLR **[m]**.
- **Per-direction denoising** (P3): optimal singular-value shrinkage, Gavish & Donoho 2014/2017 **[m]**.

## 4. Proposals

Common form, applied only to routed-expert matrices (`.experts.`; shared expert, attention, GDN and router unchanged),
both projections of an expert sharing one multiplier:

    m_e = exp(γ·σ_m·clip(ẑ_e, −2.5, 2.5)),  then divided by its mean over the layer's 256 experts
    W_e ← W_e − lr·m_e·scale·polar(N_e)      (decoupled weight decay unchanged: lr·λ·W_e)

ẑ_e = (log x_e − mean)/std over the layer, where x_e is the estimator. Standardizing makes the strength σ_m independent of
the estimator's calibration. Mean 1 per layer separates redistribution from uniform annealing.

| | P1 SNR gate | P2 token rule | P3 per-direction shrinkage | P4 accumulate-and-skip |
|---|---|---|---|---|
| x_e | A_e (momentum SNR; with patch 0002 the Q̂ version) | EMA₀.₉ of the expert's global tokens per step (floor 1e-3·mean) | per singular direction f(σ_i(N)) against the noise edge | k_e = round(1/m_e²) steps between updates |
| knobs | γ, σ_m, EMA 0.95, clip, start step | γ, σ_m, EMA, l floor | edge factor, shrinkage shape | k_max |
| state / communication | 1 float per matrix (not in the checkpoint) / none | none / none | the monitor's | momentum held; the expert's cross-datacenter traffic falls by 1/k_e |
| expected effect | variance adaptation as in Adam; strongest if the signal is static | first test of the sign; weak targeting (load explains 18% of log B) | Muon minus the bulk noise, but 0.8B dense lost 0.20 with "top ¼ only" (HANDOVER) | same floor and speed as m_e = 1/√k_e, lag × k_e |
| main risk | positive feedback for γ > 0; hop components read as noise (filtered out of N, present in V) | load feedback (below) | kills bulk signal that is real in dense matrices | lag; only for experts at the floor |

**Expected effect.** First order in σ_m, with the sign set by β (§1.4): γ = −1 helps if β ≈ 1 or rare experts lag a moving
optimum, γ = +1 helps if distances are equal, and neither helps at the floor null (β ≈ 0.76). Order-of-magnitude guess:
the 0.8B half step gave −0.037. If the optimal log-step has a load slope of ~0.25 (log-load std ~1.3) and the experts
carry about half of the loss sensitivity to log η, then |Δ| ≈ σ_m × 0.3 × 0.027 ≈ **0.003–0.005 at σ_m = 0.5**.

**Risks.**
1. **Load feedback (γ = +1).** Shorter steps make a rare expert improve more slowly, so the router keeps it rare. The
   aux loss (1e-3) pulls back only weakly. 504 of 10,752 stage-0 expert matrices (~250 experts) are below l = 0.1 in
   both windows, and log load persists at r = 0.73 over 500 steps. Check: the share of experts with l < 0.1, the load
   entropy, and the Spearman correlation of m_e with the change in load, compared between the arms. γ = −1 has the
   opposite feedback (rare experts get stronger steps).
2. **Lengthened experts.** The arm with the larger steps for some experts (busy ones for γ = +1, rare ones for γ = −1)
   raises their hop store by m² where a front exists. The ẑ clip keeps m ≤ ~3.1.
3. **Estimator feedback** (P1, §2): use P2 first.
4. **Greedy bias.** Use the multiplier only relatively (mean 1) and keep the tuned schedule.
5. **The bug.** On stage 1 the experts get +25% noise variance in every arm. The momentum estimator sees it
   consistently; the half-batch estimator does not (§5).

## 5. Experiments

### 5.1 Cheapest decisive: the two-sided sign test on 35B (recommended)

- **Start**: checkpoint 1,000 of 5575983 (read-only, `checkpoint.load`, as 5591051 did). **Control**: the existing
  constant-LR continuation 5577149 (steps 1,001–1,500, GBS 512, LR 3e-4, gain-0 monitor). The gain-0 monitor is
  neutral: 5591051 (monitor off, MAX_STEPS 1,012) matched 5577149 over 1,001–1,012 on identical batches, Δ loss
  ≤ 2e-5 at 1,001–1,005 and ≤ 4e-4 at 1,012. So the batches do not depend on train_iters, and the paired noise is
  small. From checkpoint 1,500 there is no GBS-512 continuation, so it would need a new control (+~9 node-h).
- **Arms**: P2 token rule with σ_m = 0.5 (10–90% of m ≈ 0.47–1.7 after the mean-1 renormalization; the ẑ clip bounds m to ≈ 0.25–3.1), γ = +1 ("rare experts shorter") and γ = −1 ("rare
  experts longer"), steps 1,001–1,200, rule active from 1,001, monitor off, `GRADSTAT=norms`. That records tokens per
  expert and per-expert B on stage 0 at no memory cost (validated, 5591050).
- **Code**: 5577149's snapshot plus one new optional patch (e.g. `patches/optional/muon-moe-scale/`, flag
  `muon_expert_scale = off | tokens:<γ>:<σ_m> | snr:<γ>:<σ_m>`). The patch reads the router counts per (layer, global
  expert) through the gradstat ids and scales in `TensorParallelMuon.orthogonalize`. Off must be bitwise neutral.
  **No patch 0002.**
- **Bug decision.** The sign test runs without the fix, so that 5577149 stays the paired control. The fix shifts
  stage-1 expert noise by ~20% in variance, which would contaminate the difference. The token rule is bug-immune. The
  fix is needed for the Q̂-based estimators (P1 with Q̂, P3) and for any production use. Once it is in the base, every
  later comparison needs a fresh control on the fixed base. Pin the snapshot if the fix lands before submission.
- **Readout**: Δ± = arm − 5577149 training loss on the same batches, in 25-step means (`headstart.py`-style pairing).
  Report the first-order part (Δ₊ − Δ₋)/2 and the spread cost (Δ₊ + Δ₋)/2. Also: realized m distribution, load
  statistics (risk 1), per-expert B at the end against 5591051, grad norm, peak memory.

| outcome over steps 1,101–1,200 (4 blocks, same sign) | reading | next |
|---|---|---|
| Δ₊ ≤ −0.003, Δ₋ ≥ +0.002 | the SNR intuition holds (equal-distance regime) | P1 with patch 0002 + a uniform-expert control (×m̄), token vs SNR estimator |
| Δ₋ ≤ −0.003, Δ₊ ≥ +0.002 | rare experts are under-stepped (curvature ∝ tokens, or drift) | strength scan σ_m on γ = −1; consider exponent −0.25 directly |
| \|Δ₊ − Δ₋\|/2 < 0.001 | no load redistribution value: Muon's equal expert step is fine | only uniform expert annealing remains: experts × 0.5 vs 5577149 |
| 0.001 ≤ \|Δ₊ − Δ₋\|/2 < 0.003 | inconclusive | extend to 400 steps or σ_m = 1 |
| Δ₊, Δ₋ both ≥ +0.003 | uniform is a local optimum (floor null) | as row 3 |
| Δ₊, Δ₋ both ≤ −0.003 | implausible (no first-order mechanism): suspect the code path | compare the smoke's off-path steps with 5577149 |

**Jobs and cost** (35B needs 8 nodes; 5577149 ran 14.41 s per step, and 5591052 took 14.3 min to the end of its first step):

| job | partition | nodes × WALLTIME | worst case node-h | expected |
|---|---|---|---:|---|
| unit test of the patch (`tests/run_dion_tests.sbatch`, 1 GPU): m_e math, mean 1, clip, γ sign, ids → experts, off bitwise | debug | 1 × 0:15 | 0.25 | ~3 min |
| smoke: off-path for 1,001–1,005 (`start=1006`), rule 1,006–1,010, exit at 1,010; check loss 1,002–1,005 against 5577149 to ~1e-4, m statistics logged, memory | debug | 8 × 0:30 | 4.0 | ~22 min |
| arm γ = +1, 200 steps, `train.exit_duration_in_mins=80`, no save | normal | 8 × 1:30 | 12.0 | ~64 min (16 + 48) |
| arm γ = −1, same | normal | 8 × 1:30 | 12.0 | ~64 min |
| **total** | | | **28.25** | **~21** |

Cheaper variant: 120 steps per arm (8 × 1:10, 9.3 node-h worst case each; total ~23 worst / ~16 expected), with a
weaker test (3 blocks after a 45-step burn-in).

### 5.2 Second round (only if 5.1 shows a direction)

- Uniform-expert control (all routed experts × m̄): separates the redistribution from the generic annealing, which §1.4
  predicts to help at the floor.
- P1 (momentum SNR, Q̂ version on the fixed base) against P2 at the same σ_m: does targeting beyond load (82% of the log-B
  variance) pay?
- 1,500 → 1,600 continuation on the fixed base, with a fresh control.

### 5.3 Why not a small MoE proxy

The repo has no small MoE: 0.8B and 9B are dense, and 35B-A3B is the only MoE. A shrunken 35B (fewer layers or experts)
would need a new config, a from-scratch run to ~1,000 steps to reach an expert noise regime of B/GBS ≳ 2, and its own
noise check. That costs more node-hours and engineering than §5.1, and its warmup dynamics differ. The scalar or matrix
toy (CPU, 1 debug node) could check §1.2–1.4 directly, e.g. greedy η against z and d, and the γ > 0 feedback loop. It is
worth ~0.2 node-h before §5.1 if the lead wants the theory confirmed first.

## Open problems

- The curvature load exponent β is the quantity that decides the sign. No existing log measures it per expert: the
  35B monitor pools experts by shape. A per-expert secant (§2) in the norm mode would cost one inner product per matrix.
- Per-expert B from 12 steps is noisy (|g|² ≤ 0 for 3–6% of the matrices). Part of the ×3 residual scatter is estimator
  noise, though the persistence (r = 0.59) shows that most of it is real.
- Stage-1 expert numbers stay untrusted until the patch-0002 norms rerun.
- The outcome of 5593867 (GBS 4,096): if the expert front returns, that confirms noise as the cause. It does not say
  which step allocation is optimal (§1.6: a bigger batch raises ρ, a shorter step lowers it).
