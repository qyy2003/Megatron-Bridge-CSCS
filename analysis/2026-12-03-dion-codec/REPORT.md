# Coding Dion's cross-datacenter traffic like video

Experiment of 2026-12-03 to 2026-12-06 on Qwen3.5-0.8B (account `d135`, vCluster Daint). Jobs and
every intermediate number are in `WORKLOG.md` §14 and §14b; W&B runs are in project `qwen35-0.8b-cscs`.

**The question.** Dion's applied subspace overlaps the previous step's by 0.945. Can the two factors
that cross between datacenters each step, B_i Q and B_i^T P (bf16 today), be coded like video:
key frames sent off the critical path, prediction from the last key frame and the last frame, a
better residual coder than plain quantization, a lossless entropy coder, and less precision where
it matters less?

**How it was answered.** One run recorded what Dion sends (a trace), so that every coding idea
could be tried offline. Six more runs rounded the factors during training, to find how much coding
error the loss tolerates. Two runs test a rule that removes the drift between the datacenters'
momenta. On 2026-12-04 the whole coder (prediction, rounding, drift rule) was put into the training
loop and its bits were measured in two runs; a third run repeats the baseline with another seed.
On 2026-12-06 two more coder runs used coarser steps.

**Correction of 2026-12-04.** The first version of this report said 0.7–1.8 bits per value at the
error the loss tolerates. Measured in training it is **2.4–2.6 bits** (section 6 explains the
difference). The loss results are unchanged.

## Answer in short

1. **The loss does not see a coding error of 7% of every column of every factor.**
   - Rounding both factors to steps of 1/4 of each column's rms (7.2% rms error) changes the
     validation loss at step 500 by +0.002. Runs without rounding differ by 0.002–0.004 (longer
     averaging interval; another model seed).
   - At 14% the loss is 0.014 worse, at 29% 0.055 worse (half of the Dion–Muon gap, 0.108).
   - Today's bf16 is an error of 0.23%.
2. **Only the first factor needs that precision.**
   - P = B_i Q at 29% with R = B_i^T P at 7% is as bad as both at 29% (+0.062).
   - R at 29% with P at 7% costs +0.006, at the edge of the rerun difference.
3. **At these errors the traffic needs about 2.5 bits per value instead of 16** (measured in
   training, section 6).
   - Both factors at 7%: 2.6 bits (6.1× less). P at 7% and R at 14%: 2.4 bits (6.6×).
   - The loss with the coder on: 3.0314 and 3.0351, against 3.0325 for the baseline and 3.0306 for
     the baseline with another seed.
   - **Coarser steps do not pay.** P at 10% gives 2.2–2.3 bits (7×), but the loss is 0.005 worse
     at step 500 and 0.01–0.03 worse during the run. So 7% for P is the edge.
   - This needs four things: uniform steps per column, prediction from the last step, an entropy
     coder, and the drift rule of point 6.
   - Without prediction the same rounding needs about 4 bits (4×).
   - The trace analysis had given 1.3–1.8 bits. That number was for a step √2 coarser than the one
     tested in training, and its low end holds only in the first 90 steps.
   - The bits are entropies of the quantizer's symbols. No bit stream was written.
4. **Prediction from the last step works, with a floor.**
   - P = B_i Q: the last step leaves 3% of the summed factor's energy at steps 40–89 and 13% from
     step 250 on. No receiver can do better: the rest is this step's own gradient.
   - R = B_i^T P is more predictable, because this step's P is already known when it is sent:
     1.4–2.6% left.
5. **A key frame is worth what the drift costs.**
   - The two datacenters' momenta drift apart: without averaging, each datacenter's factor is 3.3×
     larger than its share of the sum after 250 steps.
   - Under that drift a key frame saves 1.0 bit per value. Right after the momenta were averaged it
     saves 0.3.
   - The drift does not hurt the loss by itself: averaging every 250 steps instead of 100 gave
     3.0285 vs 3.0325.
6. **The drift can be removed without any traffic** (new, patch `dion/0005`).
   - After the two exchanges of a step each datacenter knows the mean momentum on the two exchanged
     subspaces, and can remove its own deviation there.
   - The update is unchanged (weights equal to 1.7e-6 in the unit test). Replayed on the trace, the
     factors stay at their share of the sum for the whole window (ratio 1.002–1.006 instead of
     growing to 1.43).
   - In training it holds: with the momenta averaged only every 250 steps the ratio stays below
     1.02 (3.5 without the rule) and the loss is unchanged (3.0314; with 7% rounding 3.0324).
7. **An entropy coder is needed, and one step per column is the right group.**
   - P's entries are heavy-tailed along the MLP's hidden units. Fixed-length codes need 2–4 bits
     more than an entropy-coded uniform step for the same error.
8. **What limits the coder is this step's own gradient, not the predictor** (section 6).
   - After the first ~75 steps at least a quarter of each datacenter's B_i Q is new in every
     step. No receiver can predict that part.
   - So prediction saves 1.3 bits on B_i Q and 1.6 on B_i^T P (against about 4 bits without it),
     less than the 2–2.5 of the first steps. Further savings must come from coarser steps.

## The runs

All runs use the setup of run C′ of 2026-11-21: 0.8B, 2 nodes, GLOBAL_DP=2, MBS 2, GBS 512, Dion
rank 1/4 with `DION_SCALE=2`, 500 steps (all LR warmup), validation at 250 and 500, the same seed
and data order, `DION_DIAG=25`.

| Run | What differs from C′ | Job |
|---|---|---|
| C′ | nothing (2026-11-21, momenta averaged every 100 steps) | 5415381 |
| trace run | `DION_TRACE=40:50,225:50,450:50`; momenta averaged every 250 steps (`SAVE_INTERVAL=250`) | 5523463 |
| δ 1/16, 1/4, 1 | `DION_QUANT=δ`: both factors rounded | 5523627, 5523629, 5523630 |
| δ 1/2 | `DION_QUANT=0.5` | 5525006 |
| P coarse | `DION_QUANT_P=1 DION_QUANT_R=0.25` | 5525007 |
| R coarse | `DION_QUANT_P=0.25 DION_QUANT_R=1` | 5525008 |
| consensus | `DION_CONSENSUS=1 DION_COMM_DTYPE=fp32` (factors summed in fp32), momenta averaged every 250 steps | 5525423 |
| consensus + δ 1/4 | the same with `DION_QUANT=0.25` | 5525424 |
| coder A | consensus + δ 1/4 with `DION_PREDICT=1`: prediction from the last step, bits measured | 5533173 |
| coder B | as A with `DION_QUANT_P=0.25 DION_QUANT_R=0.5` | 5533174 |
| C′, other seed | C′ with `rng.seed=4321` (model seed; same data order) | 5533175 |
| coder D | as A with `DION_QUANT=0.35` (both factors at 10%) | 5545219 |
| coder E | as A with `DION_QUANT_P=0.35 DION_QUANT_R=0.5` | 5545220 |

**Rounding in training (patch `dion/0004`).** Each datacenter rounds its own factor to steps of
δ × the column's rms before the sum, with a shared-seed dither. The rms error is δ/√12 of every
column: 1.8%, 7.2%, 14%, 29% for δ = 1/16, 1/4, 1/2, 1. This is the error of any coder with such
steps, whatever it predicts from. A predictor changes the bits, not the error.

**The trace (patch `dion/0003`).** In three windows of 50 steps, for 8 matrices (MLP fc1 ×2,
MLP fc2 ×2, output projection ×2, GDN in_proj, attention QKV+gate) on both datacenters: every
step's gradient, both factors in fp32 before rounding, the summed factors as received, and the
momentum and Q at the window start. `scripts/trace_codec.py` replays each matrix on both
datacenters in fp64 (it matches the traced factors to 3e-4) and measures predictors and codings.

**Reference for the percentages of sections 2 to 5: the summed factor.** The optimizer uses only the
sum of the datacenters' factors, so the trace analysis gives residuals and errors as a share of the
summed factor, not of each datacenter's own (which contains drift that cancels).

**The training runs round each datacenter's own factor.** Their "7.2%" is 7.2% of the own factor's
column. With two datacenters that agree, the own factor is half the sum and the two rounding errors
are independent, so this is 5.1% of the summed factor (7.2%/√2). With drift it is more: up to 10%
late in the runs without the drift rule.

## Results

### 1. What coding error the loss tolerates

![Loss against the rounding error](figures/loss_vs_error.png)

| Run | Error of each column | Val 250 | Val 500 (minus C′) | Train loss at 500 | MTP loss at 500 | Overlap with previous step at 500 |
|---|---|---|---|---|---|---|
| C′ | bf16 only | 4.343 | 3.0325 | 3.011 | 3.401 | 0.946 |
| trace run | bf16 only | 4.342 | 3.0285 (−0.004) | 3.010 | 3.399 | 0.944 |
| δ 1/16 | 1.8% | 4.354 | 3.0332 (+0.001) | 3.013 | 3.401 | 0.945 |
| δ 1/4 | 7.2% | 4.351 | 3.0350 (+0.002) | 3.014 | 3.407 | 0.927 |
| δ 1/2 | 14% | 4.366 | 3.0469 (+0.014) | 3.025 | 3.423 | 0.877 |
| δ 1 | 29% | 4.436 | 3.0874 (+0.055) | 3.069 | 3.469 | 0.731 |
| P coarse | P 29%, R 7% | 4.441 | 3.0944 (+0.062) | 3.073 | 3.466 | 0.853 |
| R coarse | P 7%, R 29% | 4.359 | 3.0382 (+0.006) | 3.016 | 3.413 | 0.786 |

Train and MTP losses are 10-step means.

![Training-loss traces](figures/loss_traces.png)

Training loss minus C′'s, mean over the steps given (same seed and data order, so the difference is
taken step by step):

| Run | 26–50 | 101–200 | 201–300 | 301–400 | 401–500 |
|---|---|---|---|---|---|
| trace run (no rounding) | +0.000 | +0.001 | +0.003 | +0.002 | −0.003 |
| δ 1/16 (1.8%) | −0.003 | +0.003 | +0.008 | +0.017 | +0.004 |
| δ 1/4 (7.2%) | −0.033 | +0.005 | +0.003 | +0.007 | +0.002 |
| δ 1/2 (14%) | −0.077 | +0.020 | +0.028 | +0.025 | +0.013 |
| δ 1 (29%) | −0.140 | +0.066 | +0.096 | +0.092 | +0.061 |
| P coarse | −0.166 | +0.059 | +0.105 | +0.098 | +0.067 |
| R coarse | −0.001 | +0.020 | +0.020 | +0.024 | +0.009 |
| consensus | −0.000 | +0.001 | +0.002 | +0.002 | −0.001 |
| consensus + δ 1/4 | −0.032 | +0.002 | +0.001 | +0.005 | +0.000 |

- **Rounded runs are ahead in the first ~60 steps** and behind afterwards, as every noisier update
  in §8 and §13 of the worklog was.
- **The gaps peak around step 300 and shrink towards step 500** (29%: 0.096 → 0.061).
- **R coarse is behind by about 0.02 for most of the run** and by 0.006–0.009 at the end. The value
  at step 500 flatters it.
- **The 1.8% run is 0.017 behind over steps 301–400** although the 7.2% run is not: differences of
  this size during a run are noise between runs.

- **Up to 7.2% the loss is unchanged.** Both gaps (+0.001, +0.002) are inside the 0.004 by which
  the trace run differs from C′.
- **Beyond that it grows smoothly:** +0.014 at 14%, +0.055 at 29% (visible from step 100 on: train
  loss 7.16 vs 7.13).
- **The damage is in P.** P coarse is as bad as both coarse; R coarse costs +0.006.
- **The two factors fail differently.** A coarse P makes the step cover less of the buffer (served
  0.43 instead of 0.49). A coarse R turns the subspace over faster (overlap 0.79) and covers
  slightly more (0.55).
- **The rounding noise turns the subspace over faster without changing what it covers.** At δ 1 the
  overlap with the previous step falls to 0.73, but the share of the buffer served stays 0.50.
- **Relative to the summed factor the error was 0.75–1.4× these values**, because the local factors
  drift apart between two averagings (section 4).

**Why P matters more (interpretation).** P decides which subspace the step uses: it is
orthonormalized, so its error changes the directions themselves. R is computed against whatever P
came out, and enters only as the directions of Q and the amount removed from the buffer.

### 2. What a receiver can predict

Share of the summed factor's energy that is left after each prediction (both datacenters
together; mean over the 8 matrices). "Nothing predicted" is the energy of the local factors
themselves: 0.5 when the datacenters agree.

| | Steps 40–89 | Steps 251–274 (momenta just averaged) | Steps 225–250 (225+ steps of drift) | Steps 450–499 (200+ steps of drift) |
|---|---|---|---|---|
| **P = B_i Q**: nothing predicted | 0.84 | 0.65 | 6.33 | 5.55 |
| last step's P as it is | 0.061 | 0.253 | 0.690 | 0.598 |
| last step's P in the new basis | 0.031 | 0.142 | 0.376 | 0.292 |
| + what last step's R says about other directions | 0.030 | 0.134 | 0.317 | 0.250 |
| + last step's prediction error (second order) | 0.024 | 0.125 | 0.259 | 0.235 |
| + key frame | 0.023 | 0.126 | 0.128 | 0.139 |
| floor: this step's own gradients | 0.020 | 0.123 | 0.124 | 0.126 |
| **R = B_i^T P**: nothing predicted | 0.75 | 0.61 | 8.65 | 4.51 |
| from this step's P alone | 0.199 | 0.049 | 6.74 | 2.95 |
| + last step's R | 0.014 | 0.026 | 0.367 | 0.177 |
| + key frame | 0.005 | 0.017 | 0.014 | 0.031 |

- **The last step predicts P down to its floor when there is no drift** (0.030 vs 0.020; 0.134 vs
  0.123). The floor is this step's own gradient projected on Q, which no receiver holds.
- **The floor rises during training:** 2% of the factor at steps 40–89, 12–13% from step 225 on.
  The buffer shrinks as the gradients decorrelate, so each new gradient is a larger part of it.
- **The basis change matters.** Using last step's P as it is leaves twice as much (0.061 vs 0.031).
  The change of basis is computed from Q, which both sides hold, so it costs no traffic.
- **R is mostly determined by what was just sent.** This step's P gives B_i on span(Q); last step's
  R covers the rest.
- **A key frame alone, without the last step, is useless after ~5 steps.** Q follows the recent
  gradients, and the key frame does not hold them.
- **Under drift the key frame removes what the last step cannot:** P 0.25–0.32 → 0.13–0.14, R
  0.18–0.37 → 0.01–0.03.
- **Second-order prediction helps early** (0.030 → 0.024 at steps 40–89) and little after step
  250 (0.134 → 0.125). Early gradients are consistent from step to step.
- **Attention QKV+gate is exactly rank ≤ r at steps 40–89:** its R is fully determined by its P.

### 3. Bits per value

Entropy of the symbols of a uniform quantizer, with one step per column, chosen so that every
column of the summed factor has the same relative error. Both factors are weighted by their sizes.

![Bits against the coding error](figures/bits_vs_error.png)

| Coding | Error 0.23% (today) | 1.8% | 7.2% | ≤ 29% |
|---|---|---|---|---|
| **Steps 251–274 (no drift)**: no prediction | 8.55 | 5.55 | 3.56 | 1.66 |
| last step | 6.66 | 3.67 | **1.76** | 0.23 |
| last step + key frame | 6.29 | 3.31 | 1.46 | 0.17 |
| **Steps 40–89**: no prediction | 8.72 | 5.72 | 3.74 | 1.86 |
| last step | 5.95 | 3.02 | **1.30** | 0.11 |
| last step + key frame | 5.32 | 2.40 | 0.76 | 0.03 |
| **Steps 450–499 (200+ steps of drift)**: no prediction | 10.04 | 7.04 | 5.04 | 3.07 |
| last step | 7.79 | 4.79 | 2.82 | 1.01 |
| last step + key frame | 6.72 | 3.73 | 1.82 | 0.28 |
| consensus rule + last step (replayed from the drifted state) | 7.41 | 4.42 | 2.46 | 0.70 |

Today's traffic is 16 bits per value.

- **Each halving of the step costs one bit**, as theory says, until the step is as large as the
  residual; then the bits fall to zero.
- **Prediction is worth about 2 bits per value** (1.8–2.8), at every error level.
- **Drift costs about 1 bit per value** with prediction (2.82 vs 1.76) and 1.5 bits without.
- **At 7.2% of the summed factor: 1.3–1.8 bits with the last step.** This is not the error that was
  tested in training. The tested rounding (7.2% of each own factor) is 5.1% of the sum, half a bit
  more: 1.8–2.3 bits. The black points in the figure are the bits measured in training at that
  error (section 6).

**Split precision: P at 7.2%, R at 29%** (the loss was +0.006 for this split):

| Coding | Steps 40–89 | Steps 251–274 | Steps 450–499 (drift) |
|---|---|---|---|
| no prediction | 2.91 | 2.75 | 4.20 |
| last step | **0.73** (22×) | **1.09** (15×) | 2.03 (7.9×) |
| last step + key frame | 0.47 | 0.93 | 1.16 |

### 4. The drift of the momenta, and a rule that removes it

![Drift](figures/drift.png)

Left: the trace run (averaged every 250 steps), the δ 1/16 run (every 100 steps) and the
consensus run. Right: the replay on the trace; the consensus line starts from the run's own
drifted momenta at the first step of each window, hence the drop at steps 225 and 450.

Every datacenter subtracts the same error-feedback term, so the difference of two momenta is the
running sum of the gradient differences and never decays. The ratio Σ‖B_i Q‖ / ‖Σ B_i Q‖ is 1 when
the datacenters agree.

| Step (trace run, momenta averaged at 250) | 50 | 100 | 150 | 200 | 250 | 275 | 400 | 500 |
|---|---|---|---|---|---|---|---|---|
| Ratio, all 101 matrices | 1.05 | 1.35 | 1.89 | 2.54 | 3.33 | 1.27 | 2.38 | 3.51 |

- **It grows faster later in training:** in the runs averaged every 100 steps it reached 1.3–1.4
  at step 100 and 1.9–2.3 at step 400.
- **It does not change the loss at bf16** (3.0285 vs 3.0325). The bf16 error of the summed factor
  grows from 0.23% to 0.45%, still far below what the loss sees.
- **It costs bits and accuracy for any coarser coding**, because each datacenter then sends mostly
  drift, which cancels in the sum.

**Consensus on the exchanged subspaces (patch `dion/0005`).** After the two exchanges, datacenter i
knows the mean of the momenta on span(Q) and span(P), and its own deviation there:
F_i = B_i Q − sum/N and E_i = B_i^T P − sum/N. It removes that deviation:

    M_i = B_i − [P E_i^T + (1 − P P^T) F_i Q^+] − (1 − μ) P R^T / N

The deviations sum to zero over the datacenters, so the summed momentum, P, Q and the weights are
unchanged. No traffic is added.

| Replayed on the trace, 8 matrices | Run's rule | Consensus |
|---|---|---|
| Ratio for P at step 89, both starting from 1.10 at step 40 | 1.43 | 1.005 |
| Ratio for P, 10 steps after starting from the drifted state of step 225 / 450 | 3.08 / 3.02 | 1.10 / 1.07 |
| Energy of the local factors relative to their sum, steps 450–499 | 5.55 | 0.56 |

- **Unit test:** after 60 steps the weights equal the default rule's to 1.7e-6 and the ratio is
  1.003 instead of 1.071.
- **The first training smoke found a defect, now fixed.** Where the buffer is nearly rank ≤ r
  (attention matrices early in training) Q's columns are nearly dependent, and the exact Q^+
  amplified the rounding noise of the factors: those buffers drifted more with the rule (ratio 2.55)
  than without (1.00). Q^+ is now regularized, (Q^T Q + 0.1)^-1 Q^T. The second smoke gave 1.11 for
  those matrices and 1.05 over all (1.06 without the rule, 1.27 with the first version).
- **Caveat with bf16 sums:** the deviation is taken against the all-reduce's sum, which is rounded
  once more. That rounding error then enters the momentum at full weight (weights differ by 4.4e-2
  from fp32 sums in the toy test, against 1.4e-2 without the rule). Use it with factors summed in
  fp32, as a real coder would.

**In training** (momenta averaged only at step 250; factors summed in fp32):

| Run | Val 250 | Val 500 (minus C′) | Largest ratio for P in the run | Ratio for the whole buffer at 250 / 500 |
|---|---|---|---|---|
| trace run: no rule, bf16 | 4.342 | 3.0285 (−0.004) | 3.51 | 3.75 / 3.67 |
| consensus | 4.346 | 3.0314 (−0.001) | 1.019 | 1.10 / 1.19 |
| δ 1/4, no rule, averaged every 100 steps | 4.351 | 3.0350 (+0.002) | 1.97 | – / 2.02 |
| consensus + δ 1/4 | 4.343 | 3.0324 (−0.000) | 1.020 | 1.28 / 1.18 |

- **The drift of the factors is gone:** the ratio stays below 1.02 for 250 steps without averaging.
- **The loss is unchanged**, with and without rounding. All four values are within 0.007 of each
  other, and reruns differ by 0.004.
- **The whole buffer still drifts a little** outside the exchanged subspaces (ratio 1.1–1.3 after
  250 steps instead of 3.7), more with rounded factors, as expected from their noise.
- **Step time is unchanged** (7.58 s and 7.53 s; C′ 7.49 s).
- **Local error feedback** (each datacenter subtracts its own R) was also replayed: it holds R's
  ratio at 1.1 but P's still grows to 1.29.

### 5. Groups and the entropy coder

Bits for an error of 1.8% of the summed factor:

| | Entropy-coded, step per column | Entropy-coded, one step per matrix | Fixed length, scale per column | Fixed length, row × column scale |
|---|---|---|---|---|
| P, no prediction | 5.6–7.0 | 5.0–7.0 | 8.7–9.7 | 7.4–8.5 |
| P, residual of the last step | 3.0–4.7 | 2.7–4.7 | 5.3–8.2 | 4.3–6.2 |
| R, residual | 2.6–4.6 | 2.7–5.3 | 3.7–7.1 | 3.5–6.2 |

Ranges are over the four trace segments.

- **P is heavy-tailed where its rows are the MLP's hidden units** (excess kurtosis 77 for fc1 at
  steps 40–89, 4–5 on average later; R: 1–2). A fixed-length code must clip or waste levels.
- **A row × column scale recovers 1–2 of the 2–4 bits** that fixed-length codes lose.
- **One step per matrix instead of per column saves 0.7–1.4 bits at steps 40–89 only**, and there
  it gives the weak columns an error of 23–48% instead of 1.9%. From step 225 on the columns have
  similar energy and there is nothing to save.

### 6. The coder inside the training loop (2026-12-04)

**What was built (patch `dion/0006`, `DION_PREDICT=1`).** Each datacenter sends, for both factors,
only the rounded difference to a prediction that the receiver can also compute:

- **B_i Q** is predicted from the last step's two decoded factors of the same datacenter, moved to
  this step's basis (Q changed), minus what the last step's error feedback and drift rule removed.
- **B_i^T P** is predicted from this step's decoded B_i Q on span(Q), and from the last step's
  factor outside it.
- **The step of a column** is δ × the rms of the predicted column, so the rounding error is the
  same share of every column as in the rounding runs.
- **The loop is closed:** predictions use the rounded factors, as a real receiver would.
- **The bits** are the entropy of the rounded symbols, measured in the run every 25 steps for all
  101 matrices. No bit stream is written.

![The coder in training](figures/coder_in_loop.png)

| Run | Val 250 | Val 500 (minus C′) | Bits per value, mean of steps 100–500 | B_i Q | B_i^T P | Against bf16 |
|---|---|---|---|---|---|---|
| C′ | 4.343 | 3.0325 | 16 | 16 | 16 | 1× |
| C′, other model seed | 4.347 | 3.0306 (−0.002) | 16 | 16 | 16 | 1× |
| consensus + δ 1/4, no prediction | 4.343 | 3.0324 (−0.000) | not measured (unit test: 4.05) | | | 4× |
| **coder A: both at 7.2%** | 4.356 | **3.0314 (−0.001)** | **2.63** | 2.73 | 2.42 | **6.1×** |
| **coder B: P 7.2%, R 14%** | 4.352 | **3.0351 (+0.003)** | **2.42** | 2.76 | 1.70 | **6.6×** |
| coder D: both at 10% | 4.358 | 3.0373 (+0.005) | 2.27 | 2.36 | 2.08 | 7.0× |
| coder E: P 10%, R 14% | 4.357 | 3.0376 (+0.005) | 2.19 | 2.40 | 1.74 | 7.3× |

The percentages are the rounding error of each datacenter's own factor (steps of 1/4, 0.35 and
1/2 of the column's rms give 7.2%, 10% and 14%). Of the summed factor they are 5.1%, 7.1% and 10%.

Training loss minus C′'s, mean over the steps given:

| Run | 26–50 | 101–200 | 201–300 | 301–400 | 401–500 |
|---|---|---|---|---|---|
| C′, other model seed | −0.032 | +0.004 | +0.003 | +0.002 | −0.003 |
| coder A | −0.024 | +0.007 | +0.007 | +0.007 | +0.001 |
| coder B | −0.015 | +0.007 | +0.006 | +0.015 | +0.004 |
| coder D | −0.037 | +0.011 | +0.013 | +0.026 | +0.009 |
| coder E | −0.030 | +0.014 | +0.019 | +0.016 | +0.007 |

- **The loss with the coder is the baseline's.** A is inside the seed-to-seed difference at every
  point of the run. B is at its edge (+0.015 over steps 301–400, +0.003 at the end).
- **At 10% the loss starts to move.** D and E are 0.011–0.026 behind from step 100 on and 0.005
  behind in validation at step 500. That is small, but outside the seed noise (0.002–0.004).
- **The coarser step buys little:** 0.36 bit from A to D, not the 0.5 that a step √2 larger gives
  at fine steps. The residual is already about as large as the step, and coarser factors make the
  next prediction worse.
- **A coarser B_i^T P is nearly free in loss but saves little:** 0.2 bit from A to B, 0.08 from D
  to E.
- **Seed noise, measured for the first time:** another model seed moves the training loss by
  0.002–0.004 from step 100 on, and by 0.03 in the first 50 steps. The early lead of the rounded
  runs in section 1 is therefore no larger than seed noise.
- **The bits rise during the first 100 steps and then stay flat:** A 2.14 (step 25), 2.60 (100),
  2.73 (250), 2.66 (500).
- **The drift rule holds with the coder on:** the ratio for P stays below 1.024 in all four runs.
- **Step time is unchanged** (7.46–7.61 s; C′ 7.49 s). The run emulates the coder; it does not
  measure a real coder's time.

**Why 2.6 bits and not 1.3–1.8.**

1. **The trace analysis used a coarser step than the training runs** (0.5 bit). Its "7.2%" is a
   share of the summed factor; the training runs' "7.2%" is a share of each own factor, which is
   5.1% of the sum. For the same step the trace gives 1.8 bits at steps 40–89 and 2.3 at steps
   251–274, against 2.2–2.4 and 2.5 measured.
2. **The low end was a number of the first 90 steps.** The part of B_i Q that no receiver can know
   is this step's own gradient. It is 4% of the own factor at steps 40–89 and 25% from step 225 on
   (the floor of section 2, there given as 2% and 12–13% of the sum).
3. **The closed loop costs 0.2–0.4 bit.** The run predicts from rounded factors, with a regularized
   inverse, and counts all 101 matrices.

Share of each own factor that the prediction leaves (run A):

| Shape | B_i Q, step 50 | B_i Q, step 250 | B_i Q, step 500 | B_i^T P, step 50 | B_i^T P, step 500 | Bits at 500 (B_i Q / B_i^T P) |
|---|---|---|---|---|---|---|
| MLP fc1 | 0.04 | 0.51 | 0.24 | 0.02 | 0.03 | 2.84 / 2.00 |
| MLP fc2 | 0.03 | 0.53 | 0.24 | 0.02 | 0.12 | 2.49 / 2.67 |
| GDN in_proj | 0.05 | 0.53 | 0.28 | 0.02 | 0.04 | 2.62 / 2.14 |
| attention QKV+gate | 0.04 | 1.17 | 0.66 | 0.06 | 0.04 | 2.93 / 2.33 |
| output projection | 0.03 | 0.43 | 0.33 | 0.05 | 0.08 | 2.86 / 2.52 |

- **B_i^T P stays predictable** (3–12% left), because this step's B_i Q was just sent.
- **B_i Q does not.** From step 100 on the prediction leaves 20–70% of it; the floor is 25%.
- **Attention QKV+gate is the weak case:** the prediction leaves 0.7–1.2 of the factor between
  steps 175 and 475, so it is at times worse than no prediction. The trace replay left 0.44 for the
  one such matrix that was traced. The cause is not known. It costs little (2.9 bits against 2.5–2.8
  for the other shapes).
- **Early in training B_i^T P of the nearly rank-deficient matrices costs up to 4.3 bits** (QKV at
  step 50): the weak columns get a small step and an unpredictable residual. It is gone by step 200.

**What is not verified.**

- **No real coder.** A real arithmetic coder needs a few percent more than the entropy; encoding
  and decoding time is not measured.
- **Rounding without prediction was not measured on real factors at this step.** The "about 4
  bits" is 4.05 from the unit test and 3.9–4.2 from the trace.
- **Whether the +0.005 of the 10% runs lasts.** The gaps of all rounded runs shrink towards step
  500; a longer run would say whether they close.
- **One seed per coder run, 500 steps, all LR warmup, 0.8B, two datacenters.**

## The five ideas, one by one

| Idea | Verdict | Evidence |
|---|---|---|
| 1. Key frames off the critical path | Useful, as the reset of the drift | 1.0 bit per value under 200+ steps of drift, 0.3 right after an averaging. A key frame is a full buffer: 3.5 steps of factor traffic for MLP fc1 |
| 2. Refer to the key frame and the last frame | Yes; the last frame does most of it | Last frame: 1.3–1.6 bits measured in training (about 2 on the trace). Key frame: adds for R, and for P under drift |
| 3. More than quantization; choose the group | One step per column; the transform is the basis change, which is free | Basis change halves P's residual; row × column scales help fixed-length codes only |
| 4. Lossless entropy coder | Needed | 2–4 bits against fixed-length codes on P |
| 5. Loss is tolerated; some parts matter more | Yes: P needs 7%, R can take 14% | P coarse +0.062, R at 29% +0.006 but 0.02 behind during the run, R at 14% +0.003. Between directions there is nothing to gain after step 225: all columns have similar energy |

## Caveats

- **No bit stream was written.** Bits are entropies of quantizer symbols; a real coder adds a little
  and must be fast. Coded streams cannot be summed by an all-reduce: the exchange becomes send,
  decode, sum.
- **The trace predictions (sections 2 and 3) are open loop:** they use the exact earlier factors.
  The coder runs of section 6 are closed loop; they needed 0.2–0.4 bit more than the trace at the
  same step.
- **The rounded training runs of section 1 did not predict.** They round the factor directly, with
  dither. The coder runs have the same error per column and the same loss.
- **One seed per run, 500 steps, all LR warmup, 0.8B, two datacenters, rank 1/4.** The floor of P
  rose from 2% to 13% within these 500 steps; where it settles later is unknown, and with it the
  value of prediction.
- **8 of 101 matrices were traced.** The diagnostics of all matrices agree with them on drift.
- **The key frame's own traffic is not counted** in the bits.
- **The consensus replay in the windows from 225 and 450** starts from buffers that had drifted
  for 200+ steps, so its bits there are an upper bound.
- **Cost:** 39.6 node-hours by elapsed time. First round 25.7 (budget 30): nine 500-step runs on
  2 nodes (23.9), four smokes (1.6), unit tests and analysis jobs (0.6). Second round 13.9 (budget
  15): five 500-step runs (13.3), one smoke (0.6).

## Recommendations

1. **Use the consensus rule** (`DION_CONSENSUS=1`, factors summed in fp32) whenever the factors are
   coded more coarsely than bf16. It costs nothing and was neutral for the loss.
2. **Done on 2026-12-04: the coder in the training loop** (section 6). 2.6 bits per value at an
   unchanged loss, not the 1 bit expected here.
3. **Done on 2026-12-06: coarser steps with the drift rule on** (runs D and E). 2.2–2.3 bits, but
   the loss moves (+0.005). Keep P at 7.2% of each own factor; R at 14% is optional (0.2 bit).
   The operating point is 2.4–2.6 bits, 6–6.6× below bf16.
4. **Then repeat on 9B, past warmup** (2,000 steps): does the 7% tolerance hold, and where does P's
   floor settle? The floor decides the bits.
5. **Leave key frames for last.** With consensus on, what remains for them is the drift outside the
   exchanged subspaces (ratio 1.1–1.3 after 250 steps). They cannot lower P's floor.
6. **Look at attention QKV+gate's B_i Q** (prediction at times worse than none) on the trace, with
   the loop's own predictor. A per-matrix switch between predicted and direct coding would cap the
   loss.

## Files

- `data/runs.csv`, `data/diag_runs.csv`: losses and diagnostics of the runs (`scripts/collect_runs.py`).
- `data/drift.csv`: per step, drift and cancellation under the run's rule, local error feedback and
  consensus; today's bf16 error.
- `data/predictors.csv`: per segment and module, energy left by every predictor.
- `data/rate.csv`, `data/layer_rate.csv`, `data/layer_rate_full.csv`: bits and errors of every coding.
- `data/summary.txt`: the full printed tables.
- `scripts/trace_codec.py` + `run_trace_codec.sbatch`: the offline replay (1 node, in the container).
- `scripts/summarize.py`, `scripts/make_figures.py`: tables and figures.
- Trace (73 GB, scratch, not backed up): `$MBCSCS_CAP/traces/train-q35-0.8b-…-max500-trace`.
- Patches: `patches/optional/dion/megatron-lm/0003-dion-trace.patch`,
  `0004-dion-quantized-factors.patch`, `0005-dion-consensus.patch`,
  `0006-dion-predictive-coding.patch`; unit tests `tests/test_dion.py` §7–10 (61 checks).
- Per-shape bits and prediction quality of the coder runs: `<run>/logs/dion_diag.jsonl`
  (`dion/bits_p`, `bits_r`, `rho_p`, `rho_r`); all matrices together in `data/diag_runs.csv`.
