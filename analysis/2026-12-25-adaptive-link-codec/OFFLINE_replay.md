# Open-loop replay of the link variants on recorded gradients (2026-12-25 / 26)

Offline, login node, CPU only. Recorded half-batch gradients of job 5553596 are fed through Muon's momentum
recursion under each link variant. The update O^v_t is compared with the undisturbed update O_t.
**Open loop: the weights, and so the gradients, do not respond to the changed updates.** Every number below comes
from `data/offline_replay_tables.md` (written by `scripts/offline_replay_summary.py`), except the real training
gaps, which are quoted.

## 1. Answers

**Q-A. No. The open-loop low-frequency error power of `lag:2` is 2.0–2.4 times that of `lag:1`, not 28 and not 4.**

- Window 450–497 (18 parts): P_38 = e_O² f / d_noise² is 0.340 for `lag:1` and 0.697 for `lag:2`, ratio 2.05
  (bootstrap over parts 1.97–2.13). The 16-step sum gives 2.44 (2.37–2.50). Window 1000–1047 (8 parts): 2.28 and
  2.61. Per kind the ratio is 1.7–2.2 (window 450). Per part it is 1.35–2.91.
- The one-step errors are about equal: e_O² / d_noise² = 2.27 (`lag:1`) and 2.07 (`lag:2`).
- Yes, the `lag:1` error alternates: lag-1 autocorrelation −0.52, lag-2 +0.18. Its 2-step sum has 0.48 of the power
  of two independent errors, its 16-step sum 0.20.
- The `lag:2` error does not alternate at lag 1 (+0.11). It is anti-correlated at lag 2 (−0.30), so it cancels
  too, only later: f = 1.11, 0.87, 0.70, 0.54, 0.34 for sums of 2, 4, 8, 16, 38 steps.
- Both errors are high-pass. Neither accumulates in the weights in open loop. In the project's metric
  X = e_O² f both are small: 0.091 and 0.187, below the B:1.4 + EF codec's own 0.82. With the codec README's
  coefficient 0.0026 per unit X this is +0.0002 and +0.0005. The measured +0.111 of `lag:2` is about 200 times that.
- The codec README's two-term gap model (0.0026 X + 0.0041 Y, Y = one-step error power; section 6, five parts)
  gives +0.0036 for `lag:1` and +0.0032 for `lag:2`. Measured: +0.004 and +0.111. So `lag:1` costs what an
  exogenous error of its size costs, and `lag:2` costs 35 times that.
- So the cost of the two-step lag is not the cost of an error of this size and spectrum. It can only come from
  the closed loop (the gradient answering the late update), which the replay does not contain.

**Q-B. Open loop ranks them the wrong way round.**

| | P_38 / P_38(`lag:1`), window 450 | window 1000 | real gap / real gap(`lag:1`) |
|---|---|---|---|
| `headlag:1` | 0.72 (0.68–0.75) | 0.59 | 19 (+0.077) |
| `alllag:1` | 0.54 (0.51–0.56) | 0.60 | 69 (+0.274) |
| `alllag:2` | 1.74 (1.65–1.82) | 2.00 | 198 (+0.790) |
| `lag:2` | 2.05 (1.97–2.13) | 2.28 | 28 (+0.111) |

In open loop a whole message one step late is the *smallest* error of the four: the update is the true update of
the step before, the sum of the errors telescopes, and f falls to 0.07. In training it is the second most costly.
None of the measured ratios of the delay family is reproduced, in size or in order.

**Q-C. The own-gradient family is the one the open-loop metric reproduces.**

- Open loop, window 450: X = 0.41, 0.59, 1.01, 1.94 for `own:1, 2, 4, 8` and 8.9 for `ownhalf` (still rising at
  T = 38). That is 4.5, 6.4, 11, 21 and 97 times `lag:1`, and 2.2, 3.1, 5.4, 10 and 47 times `lag:2`.
- Real gaps: −0.006, −0.004, +0.004, +0.020, and +0.064 (rising). The order is the same. The four finite delays
  lie on one line, gap = −0.0136 + 0.0173 X, to within 0.0006 (two parameters, four points; window 1000:
  −0.0149 + 0.0163 X). The same line gives +0.14 for `ownhalf`, twice the measured value, which is still rising.
- The slope is 6–7 times the codec README's 0.0026. I cannot explain that factor.
- The negative gaps at d = 1, 2 (the dip) are outside any open-loop measure.
- Against the lags: in open loop `own:1` has 4.5 times the low-frequency error of `lag:1` and 2.2 times that of
  `lag:2`; in training it is better than both. Again the delay family does not follow the metric, the own family
  does.

**Q-D. Nothing in the bulk's own statistics explains the asymmetry. They point the other way.**

- The bulk (outside the top 5%) holds 4.5% of |G|² and is noise-dominated (noise/signal 1.3 at 450, 2.9 at 1000).
- cos(bulk_t, bulk_{t−k}) for k = 1, 2, 3, each cut in its own step's basis: whole −0.22 / +0.18 / −0.08, signal
  −0.50 / +0.42 / −0.19 (window 450); whole −0.12 / +0.14 / −0.09, signal −0.46 / +0.54 / −0.34 (window 1000).
  Head: whole −0.80 / +0.51 / −0.26, signal −0.82 / +0.53 / −0.27 (window 450).
- So the bulk signal alternates like the head, more weakly. The two-step-old bulk is the *better* estimate of the
  current bulk: the gradient error |Ĝ − G|² is 2.32 (`lag:1`) against 1.54 (`lag:2`), in units of the batch noise.
- The one-step lag hands the bulk's alternating part over with the wrong sign. In open loop this is an error that
  alternates and cancels. Why the closed loop tolerates it, and does not tolerate two steps, the replay cannot say.

**Which measured ratios the open-loop metric reproduces.** Reproduced: the order and the spacing of `own:1, 2, 4, 8`
and the order of `ownhalf`. Not reproduced: `lag:2 / lag:1` (2.0–2.4 against 28), `headlag:1 / lag:1` (0.6–0.7
against 19), `alllag:1 / lag:1` (0.5–0.6 against 69), and every comparison between the own family and
the delay family. `alllag:2 / alllag:1` is 3.2–3.3 against a real 2.9, but both open-loop values are about 2,000
times below the real gaps on the codec scale, so this agreement means nothing. Reading: the open-loop error power describes variants whose **signal is on time**
(only noise is added). It says nothing about variants that **delay the signal**. Their cost is a loop effect.

## 2. Data

- Traces of job 5553596 (0.8B, GBS 512, Muon μ = 0.95, Nesterov), `$MBCSCS_CAP/traces/train-q35-0.8b-…-gradstat-gdp2-max2000`:
  both datacenters' own gradients a_t, b_t (bf16) of every Muon matrix, and the momentum (fp32) before the first
  and after the last step of a window. Windows 450–497 and 1000–1047 (48 steps each).
- The clip factor of the run (√(gc/gg) from the GRADSTAT statistics) is 1.0000 on every step and matrix used.
- Parts (QKV split as Muon does it, oriented tall, m ≥ k):
  - Window 450–497, 18 parts: fc1 of layers 0, 16, 23 (7168 × 1024); fc2 of 9, 17, 22 (3584 × 1024); gdn in_proj
    of 0, 12, 22 (8224 × 1024); gdn out_proj of 2, 10, 21 (2048 × 1024); attention linear_proj of 3, 19
    (2048 × 1024); attention QKV of layer 11: q, gate (2048 × 1024), k, v (1024 × 512).
  - Window 1000–1047, 8 parts: fc1 of 0, fc2 of 1, out_proj of 2, linear_proj of 3, QKV of 11 (q, gate, k, v).
  - Planned and missing: window 450: fc1 of 8, fc2 of 1. Window 1000: fc1 of 8, 16, 23; fc2 of 9, 17, 22;
    in_proj of 0, 12, 22; out_proj of 10, 21; linear_proj of 19. See section 8.
  - No MTP matrices (4% of the values).
- Statistics use steps 10–47 of each window (burn-in max(d) + 2 = 10 steps; 38 steps left).

## 3. Definitions

Muon as in the run: M_t = μ M_{t−1} + (1 − μ) Ĝ_t, N_t = μ² M_{t−1} + (1 − μ²) Ĝ_t, O_t = orthogonalised N_t.
State in fp32. G = (a + b)/2.

**Variants** (applied gradient Ĝ_t; each keeps its own momentum, started from the recorded momentum):

| variant | Ĝ_t |
|---|---|
| base | G_t |
| `lag:d`, d = 1, 2, 3 | head_t + bulk_{t−d} |
| `headlag:d`, d = 1, 2 | head_{t−d} + bulk_t |
| `alllag:d`, d = 1, 2 | G_{t−d} |
| `own:d`, d = 1, 2, 4, 8 | a_t − a_{t−d} + G_{t−d} (first d steps: a_t) |
| `ownhalf` | a_t |

- **Head / bulk.** Basis = singular vectors of the variant's own causal proxy N̂_t = μ² M^v_{t−1} + (1 − μ²) Ĝ_{t−1}
  (first step of the window: the momentum alone). c_h = ⌈5% of k⌉ (52 for k = 1024). Head = the L-shaped coefficient
  set min(i, j) < c_h: head(X) = P_U X + X P_V − P_U X P_V with the projectors on the top c_h left and right
  vectors. Bulk = X − head(X). bulk_{t−d} is the matrix cut at step t − d in that step's basis.
- **Start of a lag.** On the first d steps the part that has not arrived is replaced by the same part of the
  variant's own momentum. That leaves this part of the momentum unchanged, which is the state of a link that has
  always been late. For `alllag:d` it gives O^v_t = O_{t−d} exactly. The emulator starts differently (missing part
  = 0); see section 8.
- **Orthogonalisation.** One eigendecomposition of NᵀN in float64 gives the exact polar factor ("polar") and the
  run's 5-step quintic Newton–Schulz as a map of the singular values ("ns5run": the five coefficient triples of
  `xdc_codec_bench.py`, after division by the Frobenius norm). On five parts also the classic triple 3.4445,
  −4.7750, 2.0315 five times ("ns5kj").

**Measures** (E_t = O^v_t − O_t; sums over parts with the project's weight s² = max(m, n), and over steps):

- e_O² = Σ|E_t|² / Σ|O_t|².
- d_noise² = Σ(|O(a_t) − O_t|² + |O(b_t) − O_t|²)/2 / Σ|O_t|², with O(a_t) from the shared exact momentum and a_t
  in place of G_t (definition of `2026-12-09-xdc-gradient-codec`). Result: 0.519 of |O| at 460–497 (polar; NS5
  0.517) and 0.569 at 1010–1047. The codec bench gave 0.52 at 494–497 and 0.55 at 1002–1005 on all 122 parts.
- ρ_k = Σ⟨E_t, E_{t+k}⟩ / √(Σ|E_t|² Σ|E_{t+k}|²). ρ_{≥8} = mean ⟨E_t, E_t'⟩ over |t − t'| ≥ 8, divided by mean |E|².
- f_K = mean over start steps of |Σ_{s<K} E_{t+s}|² / (K · mean|E_t|²). This is the project's f at T = K. f_38 uses
  the whole window once.
- P_K = e_O² f_K / d_noise²: power per step of the K-step sum of the error, in units of d_noise². P_1 = e_O² / d_noise².
- X = e_O² f_38, in units of |O|² (the codec README's X, there with f at T = 379–499).
- Rank bins: coefficients UᵀEV in the basis of the undisturbed N at the start of a 16-step block (blocks start at
  steps 10, 21, 32 of the window), binned by min(i, j): rank 1, to 1, 2, 5, 10, 25, 50, 100%.
- "noiseA" in the tables is the reference O(a_t) − O_t itself, treated like a variant.

## 4. Checks

| check | window 450 | window 1000 |
|---|---|---|
| base through the lag code (`lag:0`): e_O / \|O\| (4 parts each) | ≤ 2.9e-6 | ≤ 1.5e-6 |
| `lag:2` with everything in the head: e_O / \|O\| (4 parts each) | ≤ 1.7e-5 | ≤ 1.1e-5 |
| `own:d`: Σ Ĝ against Σ G to step T − d plus the last d own gradients (relative) | ≤ 2.3e-11 | 0 |
| replayed momentum against the saved momentum after the window (relative) | 1.9e-3 … 9.2e-3 | 3.6e-3 … 9.9e-3 |
| (a + b)/2 against the saved reduced gradient (bf16) at the first step | 1.9e-3 | 1.9e-3 |
| cond(N), median over steps | 73 … 2,430 | 49 … 1,310 |

The momentum check has the size found in `2026-12-14-signal-consistency` (4e-4 to 7e-3; the run reduces in bf16).
Synthetic self-test (`offline_replay.py --selftest`): polar and NS5 against SVD and the matrix iteration 1e-7; head
part against an explicit mask 9e-7; `alllag:2` equals O_{t−2} − O_t to 2e-7; bin sums add up to the Gram entries.

## 5. Results

### 5.1 Update error per variant, window 450–497, polar, 18 parts (d_noise = 0.519 of |O|)

| variant | e_O / \|O\| | e_O² / d_noise² | ρ1 | ρ2 | ρ4 | ρ≥8 | f2 | f4 | f8 | f16 | f38 | P16 | P38 | X | P38 / `lag:1` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noiseA (reference) | 0.518 | 1.00 | 0.04 | 0.04 | 0.03 | 0.012 | 1.04 | 1.12 | 1.25 | 1.44 | 1.71 | 1.44 | 1.71 | 0.46 | 5.0 |
| `lag:1` | 0.782 | 2.27 | −0.52 | 0.18 | 0.04 | −0.001 | 0.48 | 0.35 | 0.26 | 0.20 | 0.15 | 0.46 | 0.34 | 0.091 | 1 |
| `lag:2` | 0.746 | 2.07 | 0.11 | −0.30 | −0.05 | −0.008 | 1.11 | 0.87 | 0.70 | 0.54 | 0.34 | 1.11 | 0.70 | 0.187 | 2.05 |
| `lag:3` | 0.855 | 2.72 | 0.08 | 0.23 | 0.04 | −0.013 | 1.08 | 1.18 | 1.04 | 0.84 | 0.54 | 2.27 | 1.46 | 0.392 | 4.28 |
| `headlag:1` | 0.342 | 0.44 | −0.50 | 0.30 | 0.08 | 0.003 | 0.50 | 0.48 | 0.49 | 0.52 | 0.56 | 0.23 | 0.24 | 0.066 | 0.72 |
| `headlag:2` | 0.317 | 0.38 | 0.07 | −0.13 | −0.07 | −0.006 | 1.07 | 1.00 | 0.94 | 0.88 | 0.74 | 0.33 | 0.28 | 0.074 | 0.81 |
| `alllag:1` | 0.833 | 2.58 | −0.57 | 0.23 | 0.05 | −0.001 | 0.43 | 0.30 | 0.20 | 0.13 | 0.07 | 0.34 | 0.18 | 0.049 | 0.54 |
| `alllag:2` | 0.769 | 2.20 | 0.09 | −0.30 | −0.06 | −0.008 | 1.09 | 0.84 | 0.65 | 0.48 | 0.27 | 1.05 | 0.59 | 0.159 | 1.74 |
| `own:1` | 0.576 | 1.23 | −0.24 | 0.05 | 0.04 | 0.014 | 0.76 | 0.70 | 0.78 | 0.96 | 1.25 | 1.19 | 1.54 | 0.413 | 4.51 |
| `own:2` | 0.616 | 1.41 | 0.17 | −0.19 | 0.04 | 0.012 | 1.17 | 1.09 | 1.15 | 1.30 | 1.54 | 1.84 | 2.18 | 0.585 | 6.40 |
| `own:4` | 0.678 | 1.71 | 0.33 | 0.24 | −0.15 | 0.003 | 1.33 | 1.79 | 1.96 | 2.11 | 2.20 | 3.60 | 3.76 | 1.010 | 11.0 |
| `own:8` | 0.755 | 2.12 | 0.48 | 0.41 | 0.25 | −0.036 | 1.48 | 2.29 | 3.30 | 3.69 | 3.40 | 7.82 | 7.21 | 1.938 | 21.2 |
| `ownhalf` | 0.774 | 2.23 | 0.68 | 0.66 | 0.57 | 0.271 | 1.68 | 2.98 | 5.29 | 8.96 | 14.84 | 19.96 | 33.05 | 8.886 | 97.1 |

- The update with a bulk one step late differs from the true update by 0.78 of |O| (cosine 0.69). That is 1.5 times
  the batch noise of the update. It is a large error with almost no low-frequency content.
- NS5 with the run's coefficients gives the same table within 1% (d_noise 0.517; P38 ratios to `lag:1`: `lag:2`
  2.05, `headlag:1` 0.71, `alllag:1` 0.54, `own:1` 4.51, `own:2` 6.40, `own:8` 21.2). With the classic triple (5 parts
  only: out_proj of 2, linear_proj of 3, q, gate, k of 11) the same ratios are 1.70, 0.85, 0.36, 3.8, 5.2, 15,
  against 1.74, 0.83, 0.39, 4.1, 5.6, 16 for the polar factor on the same five parts. The conclusions do not change.

### 5.2 Power of the K-step sum of the error (what the weights integrate), polar, window 450

P_K = mean |Σ_{s<K} E_{t+s}|² / (K d_noise² |O|²).

| variant | K = 1 | 2 | 4 | 8 | 16 | 32 | 38 | ratio to `lag:1`: K = 2 | 4 | 8 | 16 | 32 | 38 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `lag:1` | 2.27 | 1.09 | 0.79 | 0.59 | 0.46 | 0.36 | 0.34 | 1 | 1 | 1 | 1 | 1 | 1 |
| `lag:2` | 2.07 | 2.30 | 1.81 | 1.44 | 1.11 | 0.78 | 0.70 | 2.10 | 2.28 | 2.46 | 2.44 | 2.17 | 2.05 |
| `lag:3` | 2.72 | 2.94 | 3.21 | 2.82 | 2.27 | 1.62 | 1.46 | 2.69 | 4.05 | 4.80 | 4.98 | 4.52 | 4.28 |
| `headlag:1` | 0.44 | 0.22 | 0.21 | 0.21 | 0.23 | 0.24 | 0.24 | 0.20 | 0.26 | 0.36 | 0.49 | 0.67 | 0.72 |
| `alllag:1` | 2.58 | 1.10 | 0.77 | 0.52 | 0.34 | 0.21 | 0.18 | 1.01 | 0.97 | 0.88 | 0.75 | 0.58 | 0.54 |
| `alllag:2` | 2.20 | 2.40 | 1.85 | 1.43 | 1.05 | 0.68 | 0.59 | 2.19 | 2.33 | 2.43 | 2.30 | 1.89 | 1.74 |
| `own:1` | 1.23 | 0.93 | 0.87 | 0.96 | 1.19 | 1.47 | 1.54 | 0.85 | 1.09 | 1.64 | 2.60 | 4.10 | 4.51 |
| `own:2` | 1.41 | 1.66 | 1.54 | 1.62 | 1.84 | 2.12 | 2.18 | 1.51 | 1.94 | 2.75 | 4.03 | 5.91 | 6.40 |
| `own:4` | 1.71 | 2.27 | 3.06 | 3.34 | 3.60 | 3.76 | 3.76 | 2.08 | 3.86 | 5.68 | 7.89 | 10.5 | 11.0 |
| `own:8` | 2.12 | 3.13 | 4.86 | 7.01 | 7.82 | 7.51 | 7.21 | 2.86 | 6.13 | 11.9 | 17.1 | 20.9 | 21.2 |
| `ownhalf` | 2.23 | 3.74 | 6.64 | 11.8 | 20.0 | 30.6 | 33.0 | 3.42 | 8.38 | 20.0 | 43.8 | 85.3 | 97.1 |

The `lag:2 / lag:1` ratio is 2.1–2.5 at every K ≥ 2. No summation length gives 4, let alone 28.

### 5.3 Window 1000–1047, polar, 8 parts (d_noise = 0.569 of |O|)

| variant | e_O² / d_noise² | ρ1 | ρ2 | f16 | f38 | P38 | X | P38 / `lag:1` (bootstrap 16–84%) |
|---|---|---|---|---|---|---|---|---|
| `lag:1` | 1.83 | −0.47 | 0.12 | 0.21 | 0.15 | 0.27 | 0.087 | 1 |
| `lag:2` | 1.86 | 0.14 | −0.32 | 0.54 | 0.33 | 0.62 | 0.199 | 2.28 (2.17–2.38) |
| `lag:3` | 2.36 | 0.15 | 0.19 | 0.87 | 0.54 | 1.29 | 0.417 | 4.78 (4.48–5.06) |
| `headlag:1` | 0.31 | −0.48 | 0.30 | 0.50 | 0.51 | 0.16 | 0.051 | 0.59 (0.54–0.64) |
| `headlag:2` | 0.28 | 0.11 | −0.17 | 0.79 | 0.63 | 0.18 | 0.058 | 0.67 (0.57–0.80) |
| `alllag:1` | 2.05 | −0.52 | 0.17 | 0.15 | 0.08 | 0.16 | 0.052 | 0.60 (0.55–0.65) |
| `alllag:2` | 1.97 | 0.13 | −0.33 | 0.49 | 0.27 | 0.54 | 0.175 | 2.00 (1.82–2.18) |
| `own:1` | 1.21 | −0.22 | 0.06 | 1.04 | 1.30 | 1.57 | 0.509 | 5.83 (5.52–6.26) |
| `own:2` | 1.38 | 0.18 | −0.17 | 1.37 | 1.58 | 2.18 | 0.704 | 8.07 (7.64–8.62) |
| `own:4` | 1.64 | 0.33 | 0.23 | 2.13 | 2.19 | 3.59 | 1.162 | 13.3 (12.6–14.2) |
| `own:8` | 1.99 | 0.47 | 0.40 | 3.62 | 3.30 | 6.59 | 2.132 | 24.5 (23.0–26.0) |
| `ownhalf` | 2.08 | 0.66 | 0.63 | 8.56 | 13.92 | 28.9 | 9.363 | 107 (98–116) |

The same picture as at 450. This window has one fc1, one fc2 and no in_proj matrix.

### 5.4 Per kind, window 450, polar: ratios of P38 to `lag:1`

| kind | parts | d_noise | `lag:1` e_O²/d_n² | `lag:1` ρ1 | `lag:1` P38 | `lag:2` | `lag:3` | `headlag:1` | `alllag:1` | `alllag:2` | `own:1` | `own:2` | `own:8` | `ownhalf` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 18 | 0.519 | 2.27 | −0.52 | 0.340 | 2.05 | 4.28 | 0.72 | 0.54 | 1.74 | 4.51 | 6.40 | 21.2 | 97 |
| fc1 | 3 | 0.490 | 2.84 | −0.59 | 0.351 | 1.98 | 4.33 | 0.80 | 0.58 | 1.84 | 4.01 | 5.84 | 20.9 | 105 |
| fc2 | 3 | 0.512 | 2.26 | −0.50 | 0.323 | 2.23 | 4.56 | 0.60 | 0.59 | 1.90 | 4.61 | 6.57 | 22.0 | 103 |
| gdn in_proj | 3 | 0.515 | 1.98 | −0.48 | 0.313 | 2.24 | 4.77 | 0.61 | 0.59 | 1.99 | 5.21 | 7.45 | 24.8 | 113 |
| gdn out_proj | 3 | 0.575 | 2.06 | −0.49 | 0.328 | 1.92 | 3.78 | 0.70 | 0.46 | 1.47 | 4.68 | 6.35 | 18.9 | 80 |
| attn linear_proj | 2 | 0.548 | 2.11 | −0.48 | 0.417 | 1.76 | 3.45 | 0.89 | 0.37 | 1.18 | 3.80 | 5.25 | 16.3 | 66 |
| attn QKV | 4 | 0.568 | 2.07 | −0.49 | 0.402 | 1.73 | 3.41 | 0.85 | 0.37 | 1.16 | 3.99 | 5.38 | 15.7 | 61 |

Every kind tells the same story. Per part: `lag:2 / lag:1` from 1.35 to 2.91 (median 1.97, largest for in_proj of
layer 0); ρ1 of the `lag:1` error from −0.63 to −0.42.

### 5.5 Real training against the open-loop numbers (window 450, polar)

Real gaps: to the reference B:1.4 + EF on a perfect link, steps 541–600. `lag:1`, `lag:2` from README §4.3; the
others from the lead's message of 2026-12-26, not re-read by me in the logs.

| variant | real gap | real / `lag:1` | e_O² / d_noise² | P16 / `lag:1` | P38 / `lag:1` | X | 0.0026 X |
|---|---|---|---|---|---|---|---|
| `lag:1` | +0.004 | 1 | 2.27 | 1 | 1 | 0.091 | +0.0002 |
| `lag:2` | +0.111 | 28 | 2.07 | 2.44 | 2.05 | 0.187 | +0.0005 |
| `headlag:1` | +0.077 | 19 | 0.44 | 0.49 | 0.72 | 0.066 | +0.0002 |
| `alllag:1` | +0.274 | 69 | 2.58 | 0.75 | 0.54 | 0.049 | +0.0001 |
| `alllag:2` | +0.790 | 198 | 2.20 | 2.30 | 1.74 | 0.159 | +0.0004 |
| `own:1` | −0.006 | | 1.23 | 2.60 | 4.51 | 0.413 | +0.0011 |
| `own:2` | −0.004 | | 1.41 | 4.03 | 6.40 | 0.585 | +0.0015 |
| `own:4` | +0.004 | 1 | 1.71 | 7.89 | 11.0 | 1.010 | +0.0026 |
| `own:8` | +0.020 | 5 | 2.12 | 17.1 | 21.2 | 1.938 | +0.0050 |
| `ownhalf` | +0.064, rising | 16 | 2.23 | 43.8 | 97.1 | 8.886 | +0.0231 |

- Delay family: no open-loop column orders the five runs as training does. The real order is `lag:1` <
  `headlag:1` < `lag:2` < `alllag:1` < `alllag:2`. The low-frequency columns give `alllag:1` < `headlag:1` <
  `lag:1` < `alllag:2` < `lag:2`. The one-step column gives `headlag:1` first and the other four within 25%.
- Own family: gap = −0.0136 + 0.0173 X fits `own:1, 2, 4, 8` (fitted −0.0064, −0.0034, +0.0039, +0.0200). At
  `ownhalf`'s X the line gives +0.140 against a measured +0.064 that is still rising; X of `ownhalf` is itself still
  rising with T.
- The real head-late and bulk-late costs do not add: +0.077 and +0.004 against +0.274 for both. In open loop the
  one-step error powers do add (0.44 + 2.27 against 2.58).

### 5.6 Linear part of the chain, window 450 (pooled with s²)

Error of the applied gradient ΔG = Ĝ − G, in units of the batch noise of G, |d|² = |a − b|²/4 (0.085 of |G|² in
this pooling). Error of the Nesterov input ΔN, obtained from the Gram matrix of ΔG and the filter's impulse
response, in units of the one-step batch noise of N.

| variant | \|ΔG\|² | ΔG ρ1 | ΔG ρ2 | \|ΔN\|² | ΔN ρ1 | ΔN ρ2 | ΔN f16 | ΔN f38 | update error f38 (5.1) |
|---|---|---|---|---|---|---|---|---|---|
| `lag:1` | 2.32 | −0.67 | 0.28 | 1.44 | −0.59 | 0.26 | 0.14 | 0.08 | 0.15 |
| `lag:2` | 1.54 | −0.10 | −0.41 | 1.16 | 0.07 | −0.28 | 0.52 | 0.29 | 0.34 |
| `lag:3` | 2.06 | −0.32 | 0.29 | 1.65 | −0.02 | 0.31 | 0.79 | 0.45 | 0.54 |
| `headlag:1` | 36.5 | −0.81 | 0.45 | 21.7 | −0.80 | 0.44 | 0.04 | 0.02 | 0.56 |
| `alllag:1` | 39.2 | −0.80 | 0.45 | 23.4 | −0.79 | 0.43 | 0.05 | 0.03 | 0.07 |
| `alllag:2` | 15.7 | −0.42 | −0.30 | 10.1 | −0.34 | −0.28 | 0.15 | 0.07 | 0.27 |
| `own:1` | 2.00 | −0.50 | 0.00 | 1.29 | −0.40 | −0.01 | 0.19 | 0.10 | 1.25 |
| `own:2` | 2.01 | 0.00 | −0.50 | 1.55 | 0.16 | −0.35 | 0.52 | 0.29 | 1.54 |
| `own:8` | 2.03 | 0.00 | 0.00 | 2.82 | 0.53 | 0.43 | 3.27 | 1.88 | 3.40 |
| `ownhalf` | 1.00 | 0.00 | 0.00 | 3.02 | 0.79 | 0.74 | 10.6 | 18.0 | 14.84 |

- For `lag:d` and `alllag:d` the update error has roughly the autocorrelation of the N error: the polar factor passes
  the alternation through. For `headlag:1` it does not (f38 0.56 against 0.02): the N error is 22 noise units and the
  orthogonalisation is far from linear there.
- A late bulk is a gradient error of 1.5–2.3 batch-noise units, as large as the own-gradient error (2.0). A late
  head is 36 units, because the head holds 95.5% of |G|² and alternates (head lag-1 cosine −0.80).
- For `own:1` and `own:2` the N error has little low-frequency power (f38 = 0.10 and 0.29), but the update error has
  f38 = 1.25 and 1.54. The orthogonalisation is not linear at this error size (e_O is 1.1–1.2 times d_noise): a
  small part of the error keeps its direction for the whole window (ρ≥8 = 0.012–0.014, as for the plain half-batch
  noise reference), and this part dominates long sums. For the lags ρ≥8 is zero or slightly negative.

### 5.7 Per rank bin of the undisturbed update's basis, window 450, polar

Share of d_noise² per bin: rank 1 0.000, to 1% 0.004, 1–2% 0.006, 2–5% 0.021, 5–10% 0.038, 10–25% 0.119, 25–50% 0.217,
50–100% 0.594.

One-step e_O² of the bin / d_noise² of the same bin (at the block starts):

| variant | r1 | −1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
|---|---|---|---|---|---|---|---|---|
| `lag:1` | 0.13 | 0.42 | 1.03 | 2.66 | 3.80 | 3.24 | 2.54 | 1.92 |
| `lag:2` | 0.14 | 0.37 | 0.78 | 1.79 | 2.57 | 2.57 | 2.33 | 1.94 |
| `headlag:1` | 78.4 | 18.2 | 9.65 | 3.86 | 1.05 | 0.37 | 0.20 | 0.13 |
| `alllag:1` | 78.7 | 18.9 | 11.4 | 7.39 | 4.83 | 3.37 | 2.56 | 1.91 |
| `own:1` | 1.35 | 1.32 | 1.29 | 1.28 | 1.28 | 1.28 | 1.27 | 1.23 |
| `own:8` | 2.86 | 2.68 | 2.57 | 2.49 | 2.42 | 2.39 | 2.30 | 2.01 |

Lag-1 autocorrelation of the error per bin:

| variant | r1 | −1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
|---|---|---|---|---|---|---|---|---|
| `lag:1` | −0.16 | −0.25 | −0.30 | −0.47 | −0.58 | −0.56 | −0.52 | −0.50 |
| `lag:2` | 0.09 | 0.09 | 0.12 | 0.10 | 0.07 | 0.09 | 0.11 | 0.11 |
| `headlag:1` | −0.80 | −0.77 | −0.71 | −0.57 | −0.39 | −0.31 | −0.27 | −0.24 |
| `alllag:1` | −0.80 | −0.80 | −0.76 | −0.72 | −0.66 | −0.60 | −0.55 | −0.52 |
| `own:1` | −0.30 | −0.29 | −0.29 | −0.28 | −0.27 | −0.26 | −0.25 | −0.23 |

Power per step of the 16-step sum of the bin / d_noise² of the same bin:

| variant | r1 | −1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
|---|---|---|---|---|---|---|---|---|
| noiseA | 2.90 | 2.19 | 2.02 | 1.97 | 1.96 | 1.92 | 1.74 | 1.24 |
| `lag:1` | 2.10 | 1.36 | 1.45 | 1.27 | 0.85 | 0.69 | 0.54 | 0.33 |
| `lag:2` | 3.11 | 1.48 | 1.41 | 1.67 | 1.80 | 1.67 | 1.39 | 0.88 |
| `headlag:1` | 7.83 | 2.78 | 2.20 | 1.40 | 0.58 | 0.33 | 0.21 | 0.11 |
| `alllag:1` | 4.25 | 1.27 | 0.91 | 0.73 | 0.61 | 0.51 | 0.41 | 0.26 |
| `own:1` | 1.90 | 1.43 | 1.36 | 1.39 | 1.45 | 1.49 | 1.43 | 1.07 |
| `own:8` | 22.6 | 14.6 | 12.9 | 12.2 | 11.7 | 11.0 | 9.58 | 6.32 |

- The late bulk's error sits where the bulk is: beyond 2% of the ranks, with 50% of its power in the bottom half.
  Its alternation is strongest there (−0.50 to −0.58 beyond 5%).
- The `lag:2 / lag:1` excess of the summed error is in the bins beyond 5% (2.1–2.7 times), not in the head bins
  (1.0–1.5 times).
- The late head's one-step error is 78 times the batch noise in rank 1 and 18 times in the top 1%, and it
  alternates (−0.80): the head's update arrives with the wrong sign. Summed over 16 steps it is still 2.8–7.8 times
  the noise in the top 1%.
- The own-gradient error has the batch noise's shape in every bin (1.2–1.35 for `own:1`).
- Bin attribution at later steps of a block uses the block's first basis; the bottom bins are approximate there.

### 5.8 Head and bulk of the gradient in the undisturbed run's proxy basis

Lag cosines k = 1 / 2 / 3. "Own basis": each step's part cut in that step's basis (what `lag:d` mixes). "Fixed
basis": the projector of step t applied to steps t and t + k. "whole" = cosine of the mean gradients; "signal" =
same numerator over √(⟨x^a, x^b⟩_t ⟨x^a, x^b⟩_{t+k}) (signal-consistency README). Raw sums over parts and steps.

| window | part | share of \|G\|² | noise / signal | own basis, whole | own basis, signal | fixed basis, whole | fixed basis, signal |
|---|---|---|---|---|---|---|---|
| 450 | whole G | 1 | 0.053 | −0.78 / 0.50 / −0.26 | −0.82 / 0.53 / −0.27 | | |
| 450 | head | 0.955 | 0.027 | −0.80 / 0.51 / −0.26 | −0.82 / 0.53 / −0.27 | −0.80 / 0.51 / −0.26 | −0.82 / 0.53 / −0.27 |
| 450 | bulk | 0.045 | 1.32 | −0.22 / 0.18 / −0.08 | −0.50 / 0.42 / −0.19 | −0.29 / 0.24 / −0.13 | −0.66 / 0.52 / −0.28 |
| 1000 | whole G | 1 | 0.088 | −0.85 / 0.73 / −0.59 | −0.93 / 0.79 / −0.64 | | |
| 1000 | head | 0.955 | 0.053 | −0.88 / 0.75 / −0.61 | −0.93 / 0.79 / −0.64 | −0.88 / 0.76 / −0.61 | −0.93 / 0.80 / −0.64 |
| 1000 | bulk | 0.045 | 2.87 | −0.12 / 0.14 / −0.09 | −0.46 / 0.54 / −0.34 | −0.16 / 0.17 / −0.13 | −0.62 / 0.64 / −0.46 |

- Per kind (window 450) the bulk's own-basis signal cosines are −0.29 … −0.66 at lag 1 and +0.29 … +0.51 at lag 2.
  The bulk's share of |G|² ranges from 0.6% (attention linear_proj) to 19% (out_proj).
- The bulk signal alternates with period 2, about 60% as strongly as the head. Half or more of the bulk is batch
  noise, which is new on every step.
- In the fixed basis the bulk signal alternates more strongly (−0.66). Part of that is head energy of step t + k
  that the projector of step t does not catch. I did not separate the two.
- The in_proj group (3 parts) has whole-gradient cosines −0.32 / −0.31 / +0.35 in the raw sum, unlike every other
  kind. Not investigated; the raw sum is dominated by the matrix with the largest gradient.
- The "signal" estimator contains the gradient's response to the noise of step t (README caveat). It is not a
  clean autocorrelation of the true gradient.

## 6. One-step error and the codec README's gap model (5 parts of window 450)

The codec README fitted the equilibrium gap of three codecs with gap = 0.0026 X + 0.0041 Y (its model b), Y = the
one-step error power: the update from the exact momentum and the variant's applied gradient, against O_t, in units
of |O|². The codecs' errors are exogenous and zero-mean, and their f was measured at T = 379–499. Here f is f38.
`scripts/offline_replay_onestep.py` recomputes the variants and adds Y, on fc2 of layer 9, out_proj of 2,
linear_proj of 3, q and gate of 11. NS5 with the run's coefficients (d_noise² = 0.297 of |O|²):

| variant | e_O² (own momentum) | Y | f38 | X | 0.0026 X | 0.0041 Y | model b | real gap |
|---|---|---|---|---|---|---|---|---|
| `lag:1` | 0.639 | 0.814 | 0.17 | 0.108 | +0.0003 | +0.0033 | +0.0036 | +0.004 |
| `lag:2` | 0.590 | 0.653 | 0.34 | 0.203 | +0.0005 | +0.0027 | +0.0032 | +0.111 |
| `lag:3` | 0.758 | 0.768 | 0.54 | 0.410 | +0.0011 | +0.0031 | +0.0042 | not run |
| `headlag:1` | 0.143 | 0.192 | 0.57 | 0.081 | +0.0002 | +0.0008 | +0.0010 | +0.077 |
| `headlag:2` | 0.135 | 0.154 | 0.81 | 0.109 | +0.0003 | +0.0006 | +0.0009 | not run |
| `alllag:1` | 0.730 | 0.887 | 0.07 | 0.049 | +0.0001 | +0.0036 | +0.0038 | +0.274 |
| `alllag:2` | 0.630 | 0.699 | 0.25 | 0.156 | +0.0004 | +0.0029 | +0.0033 | +0.790 |
| `own:1` | 0.364 | 0.498 | 1.20 | 0.438 | +0.0011 | +0.0020 | +0.0032 | −0.006 |
| `own:2` | 0.416 | 0.497 | 1.46 | 0.609 | +0.0016 | +0.0020 | +0.0036 | −0.004 |
| `own:4` | 0.502 | 0.499 | 2.06 | 1.034 | +0.0027 | +0.0020 | +0.0047 | +0.004 |
| `own:8` | 0.621 | 0.501 | 3.16 | 1.960 | +0.0051 | +0.0021 | +0.0072 | +0.020 |
| `ownhalf` | 0.651 | 0.297 | 13.43 | 8.746 | +0.0227 | +0.0012 | +0.0240 | +0.064, rising |

- **`lag:1` costs what an exogenous error of its size and spectrum costs: +0.0036 predicted, +0.004 measured.** In
  this reading the one-step lag of the bulk is not free. It pays the high-frequency term of the codec model and
  nothing for the delay.
- Every other delay variant costs 35 to 240 times the model: `lag:2` 35, `headlag:1` 77, `alllag:1` 72,
  `alllag:2` 240. That excess is the loop.
- Own family: the model has the right size at d = 4 (+0.0047 against +0.004), is too high at d = 1, 2 (the dip is
  not in it) and 2.8 times too low at d = 8.
- The exact polar factor gives the same model column within 0.0002 (`ownhalf`: 0.0006); see
  `data/offline_replay_tables.md`.
- Cross-check: e_O² with the variant's own momentum agrees with `offline_replay.py` on the same parts to 7e-5.
- Limits: five parts, none of fc1 or in_proj; X with f38 instead of the README's long-T f; the model is a
  two-parameter fit to three codec runs.

## 7. A candidate mechanism the replay cannot test (calculation only)

This is not a result of the replay. It is a calculation that fits the pattern of the real runs and gives
predictions that can be checked.

One linear direction with small-signal gain k (step per unit of N times curvature, times 1 − μ; the units of
MEETING_MUON_GRADIENTS §4, where the limit without delay is 2(1 + μ)/(1 + 2μ) = 1.345) under Megatron's Nesterov
filter, with its gradient d steps late: characteristic polynomial z^d (z − 1)(z − μ) + κ(1 − μ)((1 + μ)z − μ),
κ = k/(1 − μ) (`scripts/offline_replay_loop_margin.py`, `data/offline_replay_loop_margin.md`).

| delay d | largest stable gain k_c | k_c / k_c(0) | period of the marginal oscillation (steps) |
|---|---|---|---|
| 0 | 1.3448 | 1 | 2.0 |
| 1 | 0.1875 | 0.139 | 13.0 |
| 2 | 0.0441 | 0.033 | 29.3 |
| 3 | 0.0239 | 0.018 | 40.7 |
| 4 | 0.0164 | 0.012 | 49.9 |

- With the momentum filter in the loop, one step of delay cuts the stable gain 7 times and two steps 30 times. A
  direction with 0.044 < k < 0.19 is stable with one step of delay and unstable with two. This is a threshold, not
  a smooth growth. The scalar relay and the matrix toy of THEORY_link §2.3 describe saturated (hopping)
  directions, where the growth is smooth.
- Hypothesis: the bulk's own loop is in the linear regime (its directions are below the noise level of N, where the
  orthogonalisation responds linearly), with gains mostly in that band. The bulk's alternating part (section 5.8)
  would then be driven by the head's hop through the curvature, not by a loop of its own, so handing it over one
  step late changes nothing that feeds back.
- What fits: the bulk one step late is free and two steps late costly (28 times); the whole message, which
  includes the saturated head, grows smoothly from one to two steps (+0.274 to +0.790, 2.9 times, the relay toy
  gives 4); the head alone one step late is already costly (+0.077).
- Checks it suggests. (1) Under `lag:2` the gap should build up as a slow oscillation with a period near 29 steps
  (near 41 for `lag:3`), visible in the per-step gap or in the lag-15 / lag-29 gradient correlations of the bulk.
  (2) A bulk step factor of 0.25 (k_c(2)/k_c(1) = 0.235) should bring `lag:2` back to the stability of `lag:1`;
  a factor 0.5 should not be enough. (3) The bulk's gain can be measured directly: add a known small probe to
  the bulk of the applied gradient and correlate it with the gradients of the next steps.
- Not shown: that the bulk's gains lie in the band. The traces cannot give the gain: both datacenters' noise entered
  the same update, so the gradient's response to it cannot be separated from the signal's own correlation.

## 8. Limits / what I could not verify

- **Open loop.** The weights do not respond. Every cost that comes from the gradient answering a changed update is
  absent. Section 1 shows that this is the whole cost of the delay variants.
- **Recorded gradients have period 2.** A two-step-old gradient looks like the current one in the recorded data
  (lag-2 cosine +0.5). In training the loop cannot keep that period with late feedback.
- **Short windows.** 38 steps after the burn-in. f is f at T ≤ 38; the codec README's f is at T = 379–499. For
  errors with a long memory (`ownhalf`, f38 = 14.8 and rising; the README finds 28 for white gradient errors) X is
  a lower bound. For the lags f has levelled off or is falling at 38.
- **Start of the lags.** The replay starts each lag in the always-late state. The emulator and the toy start with the
  missing part set to zero. The comparison runs with that start were queued and did not run. For `own:d` the first d
  steps use a_t; the noise history before the window is missing, which lowers the `own:8` error early in the window
  (not quantified).
- **Parts.** 18 of 122 parts at 450 and 8 at 1000. Window 1000 has no in_proj matrix and one matrix each of fc1,
  fc2, out_proj, linear_proj. The overnight run lost its processes: two were killed (most likely memory: the user
  cgroup limit is 171 GiB and eight processes of 18.6–21.4 GB peak each were running beside other work), the rest
  ended when the session stalled. The rerun (two processes, four threads each, 30 minutes) recovered six parts. Two
  parts were cut off by the 30-minute limit (fc1 of layer 8 at 450, in_proj of layer 0 at 1000). The login node
  also limits CPU time to 3,600 s per process; a 7168 × 1024 part needs 1,400–1,600 s.
- **Classic NS5 coefficients** on five parts only.
- **No quantisation.** The real runs carry the B:1.4 + EF codec on top of the link variant; the replay exchanges
  exactly.
- **Emulator details not reproduced**: the bf16 rounding of the messages, the clip factor (1 here), the emulator's
  Householder completion of the basis (the head projector used here does not depend on the completion).
- **Real gaps** other than `lag:1` and `lag:2` are taken from the lead's message, not from logs.
- The factor 6–7 between the own family's slope and the codec README's coefficient is not explained.

## 9. Files

- `scripts/offline_replay_ptread.py`: reads the torch trace files with numpy (no torch on the login node).
- `scripts/offline_replay.py`: the replay, one npz per part (`--selftest`, `--list`, `--window`, `--sel`).
- `scripts/offline_replay_onestep.py`: one-step error of the variants (section 6).
- `scripts/offline_replay_summary.py`: all tables.
- `scripts/offline_replay_loop_margin.py`: section 7.
- `data/offline_replay_tables.md`: every table, both windows, polar / ns5run / ns5kj, all rank bins, all kinds.
- `data/offline_replay_variants.csv` (per window, kind group, orthogonalisation, variant),
  `data/offline_replay_parts.csv` (per part), `data/offline_replay_bins.csv` (per rank bin),
  `data/offline_replay_loop_margin.md`.
- Per-part npz files (Gram matrices): `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/offline_replay/{w450,w1000,onestep}`.
