# Does Muon overshoot? The sign flip of the gradient, where it sits and what it costs

Qwen3.5-0.8B, Muon with ZeRO-1, two simulated datacenters (`GLOBAL_DP=2`), 2026-12-07. Jobs and
commands are in `WORKLOG.md` §15. This report covers one thread of `REPORT.md` (same folder) in
full: the observation that the synced gradient reverses its sign from one step to the next, the
hypothesis that explains it, and the tests of that hypothesis. Every number is in `data/`; the
tables of the three test runs are in `data/from1000/compare.md`. Continued in
`REPORT_PINGPONG.md`: which directions hop (measured per direction), runs to step 2,000, and a
controller that shortens the step during training. Its section 10 lists what it corrects here.

**The hypothesis (user, 2026-12-07).** The gradient flips because Muon's step is too long along
the momentum's top singular directions: these directions are already at their optimum, and each
step jumps across it. The loss keeps falling because Muon moves the other directions with the same
step length.

## Answer in short

1. **The first half holds, in the recorded gradients and in training.** Along the top 1% of the
   momentum's singular directions, the slope of the loss after each step is the slope before it
   with the opposite sign: the optimum lies at 0.46–0.48 of the step from step 450 on. A run that
   shortens the step along these directions to a quarter, and changes nothing else, has a loss
   0.012 lower within 50 steps, and keeps exactly that lead for 250 more steps (validation −0.013
   at steps 1,100, 1,200 and 1,300).
2. **The second half holds for where the weights move, not for why the loss falls.** 99.7% of the
   update's energy goes to the other directions, and there the update keeps its direction from
   step to step (cosine +0.87 to +0.95). But from step 450 on these directions are past their
   optimum after a step as well, and halving Muon's whole step lowers the loss by 0.037, three
   times as much as shortening the top 1% alone. So the top directions are not the only ones that
   overshoot.
3. **Halving the step buys loss now and costs speed later.** Its lead shrinks from step 1,200 on
   (validation −0.038, −0.036, −0.033). Where it would be overtaken was not run.
4. **The flip returns.** In both changed runs the flip and more than half of the gradient norm are
   gone at the first changed step. 300 steps later the cosine with the previous step is back at
   −0.6 (control −0.8) and the norm at 0.07 (control 0.09). At that point the top band hops across
   its optimum again with the shortened step. Why is not tested.
5. **The flip is not noise and not a learning-rate threshold.** Two datacenters' batches one step
   apart give the same cosine as one datacenter's own two steps; the flip is as strong at 14% of
   the peak learning rate as at the peak. It starts at step 57, when the gradient stops being
   aligned with the momentum.
6. **One earlier statement is withdrawn.** The step-to-step alternation of the training loss is
   not a sign of the hop. It is identical in all three test runs, including the two without the
   flip, so it comes from the order of the batches.

Limits that apply to all of it: one seed, one model size, 2,000 steps; the training test is 300
steps from one checkpoint.

## 1. Setup and terms

- **Model and run.** Qwen3.5-0.8B (24 layers, residual width 1,024), 2 nodes with 8 GPUs, ranks
  0–3 are datacenter 0 and ranks 4–7 datacenter 1. Global batch 512 sequences of 4,096 tokens, so
  each datacenter computes its gradient from 256 sequences.
- **Optimizer.** Muon for the 101 weight matrices (518,062,080 values): momentum 0.95, Nesterov,
  5 Newton-Schulz steps, attention Q, K, V orthogonalized separately, update scaled by the
  matrix's shape. Adam for the embedding, norms and biases. Learning rate: linear warmup over 500
  steps to 3e-4 (the peak of the Adam schedule), then a cosine decay so slow that the rate is
  3.0e-4 for all of steps 500–2,000.
- **What crosses between datacenters.** Each step, every datacenter sends its own gradient of every
  Muon matrix, and both continue with the mean. This mean is the **synced gradient** g. The
  momentum is computed from g on both sides and is identical.
- **The recorder** (`GRADSTAT=1`) stores 28 numbers per matrix and step for all steps, and both
  datacenters' full gradients for four windows of 48 steps (from steps 60, 450, 1,000, 1,900)
  together with the momentum at each window's first step.
- **Baseline run** (job 5553596): 2,000 steps, validation loss 2.916 / 2.424 / 2.276 / 2.202 at
  steps 500 / 1,000 / 1,500 / 2,000.
- **Cosine of two matrices**: their inner product divided by both norms; pooled over matrices
  means the sums are taken over all matrices first. −1 is the same matrix with the opposite sign.
- **Muon's update, as used below.** With momentum M_t = 0.95 M_{t−1} + 0.05 g_t, Muon
  orthogonalizes the Nesterov combination N_t = 0.05 g_t + 0.95 M_t = 0.0975 g_t + 0.9025 M_{t−1}:
  if N_t = U S Vᵀ, the update direction is O_t = U Vᵀ (Newton-Schulz approximates it), and the
  weights move by −(learning rate × shape scale) × O_t. Every singular direction of N_t moves by
  the same distance, whatever its singular value.

## 2. The observation

### The synced gradient is the previous one with the sign reversed

Cosine of the synced gradient with earlier ones and with the momentum before the step, all 101
matrices pooled, means over the steps:

| Steps | 1 step earlier | 2 steps | 4 steps | 8 steps | Momentum | Momentum energy / gradient energy |
|---|---:|---:|---:|---:|---:|---:|
| 2–10 | +0.32 | +0.30 | +0.23 | +0.13 | +0.39 | 0.024 |
| 11–50 | +0.62 | +0.61 | +0.51 | +0.35 | +0.52 | 0.267 |
| 51–200 | −0.72 | +0.67 | +0.28 | +0.03 | −0.07 | 0.052 |
| 201–500 | −0.80 | +0.56 | +0.10 | +0.01 | −0.45 | 0.003 |
| 501–1,000 | −0.79 | +0.64 | +0.30 | +0.01 | −0.45 | 0.003 |
| 1,001–1,500 | −0.80 | +0.70 | +0.44 | +0.05 | −0.44 | 0.003 |
| 1,501–2,000 | −0.81 | +0.71 | +0.47 | +0.09 | −0.44 | 0.003 |

- From step 100 on the one-step cosine lies between −0.62 and −0.88 in every single step.
- Two steps back the gradient is similar again (+0.7), and the similarity fades over about eight
  steps. So the pattern is a reversal every step along a direction that itself drifts.
- The momentum holds 0.3% of one gradient's energy. Gradients unrelated across steps would leave
  2.6% ((1 − 0.95) / (1 + 0.95)), a gradient that reverses exactly every step 0.07% (2.6% squared).
- It holds for every kind of matrix (steps 1,001–2,000):

| Kind (number of matrices) | 1 step earlier | 2 steps | Two datacenters, same step |
|---|---:|---:|---:|
| attention Q, K, V (6) | −0.89 | +0.78 | 0.90 |
| attention output (6) | −0.86 | +0.73 | 0.87 |
| Gated DeltaNet input (18) | −0.80 | +0.69 | 0.78 |
| Gated DeltaNet output (18) | −0.74 | +0.63 | 0.74 |
| MLP first layer (24) | −0.66 | +0.59 | 0.61 |
| MLP second layer (24) | −0.75 | +0.66 | 0.70 |
| MTP layer (5 matrices) | −0.80 to −0.91 | +0.75 to +0.86 | 0.80 to 0.91 |

### When it starts

![onset](figures/overshoot_onset.png)

| Step | Learning rate | Cosine, 1 step earlier | 2 steps | Cosine with the momentum | Momentum energy / gradient energy |
|---|---:|---:|---:|---:|---:|
| 44 | 2.6e-5 | +0.85 | +0.76 | +0.50 | 0.57 |
| 48 | 2.9e-5 | +0.85 | +0.80 | +0.10 | 0.53 |
| 52 | 3.1e-5 | +0.59 | +0.57 | −0.03 | 0.45 |
| 56 | 3.4e-5 | +0.11 | +0.62 | +0.01 | 0.29 |
| 58 | 3.5e-5 | −0.35 | +0.61 | +0.01 | 0.17 |
| 60 | 3.6e-5 | −0.71 | +0.81 | −0.01 | 0.12 |
| 64 | 3.8e-5 | −0.82 | +0.91 | −0.03 | 0.08 |
| 80 | 4.8e-5 | −0.87 | +0.86 | −0.01 | 0.03 |

- Up to step 48 the gradient keeps its direction from step to step (+0.85) and agrees with the
  momentum, which grows to more than half of one gradient's energy: the weights travel in one
  direction.
- Around step 50 the gradient loses its agreement with the momentum (cosine 0.00). From step 57
  on, every step's gradient has a negative cosine with the previous one, and within four steps it
  is −0.7. The momentum's energy then falls by a factor of 20.
- This is what arriving at the bottom of a valley looks like: the direction that was downhill for
  40 steps is exhausted, and the next steps cross the bottom. The learning rate at that moment is
  3.4e-5, 11% of its peak.

## 3. What the flip is not

### Not the sampled batch

Each datacenter's own gradient is a batch of 256 sequences; the synced one is 512, at the same
weights. Cosine with the gradient one step earlier (`scripts/trace_batch.py`):

| Steps | One datacenter (256) | Synced (512) | Estimate for 1,024 | Estimate for a very large batch | Datacenter 0 now, datacenter 1 one step earlier |
|---|---:|---:|---:|---:|---:|
| 60–107 | −0.78 | −0.79 | −0.80 | −0.81 | −0.78 |
| 450–497 | −0.75 | −0.79 | −0.81 | −0.83 | −0.75 |
| 1,000–1,047 | −0.71 | −0.79 | −0.85 | −0.90 | −0.71 |
| 1,900–1,947 | −0.72 | −0.81 | −0.86 | −0.92 | −0.72 |

The last column pairs batches that share no sequence, and it equals the first to three digits. The
flipping part is a function of the weights; the batch adds unrelated noise on top. A larger batch
removes noise and shows the flip more clearly. (The two estimates use only products of one
datacenter's gradient with the other's, which batch noise does not enter. They hold at this run's
weights.)

### Not a learning rate that crossed a limit

| Steps | Learning rate (mean) | Cosine, 1 step earlier | Gradient norm of the Muon matrices | Training loss |
|---|---:|---:|---:|---:|
| 41–56 | 2.9e-5 | +0.67 | 1.56 | 9.82 |
| 57–80 | 4.1e-5 | −0.77 | 2.10 | 8.53 |
| 81–120 | 6.0e-5 | −0.74 | 1.62 | 7.02 |
| 121–200 | 9.6e-5 | −0.78 | 0.88 | 5.41 |
| 201–300 | 1.5e-4 | −0.80 | 0.60 | 4.20 |
| 401–500 | 2.7e-4 | −0.79 | 0.26 | 3.03 |
| 1,501–1,999 | 3.0e-4 | −0.81 | 0.085 | 2.22 |

The flip is as strong at a seventh of the peak rate as at the peak. Early and late training differ
in more than the rate, so this alone is not a clean test; the training test of section 6 is.

### Not the cause of the alternating training loss (correction)

`REPORT.md` listed "the training loss alternates too" as support for the hop. That was wrong.

- In steps 1,051–1,300 the one-step differences of the training loss have a standard deviation of
  0.0424 and the two-step differences 0.0329, in the control. The run without the flip in its top
  directions gives 0.0425 and 0.0329, the run with half the step 0.0423 and 0.0327.
- The loss difference between a changed run and the control, step by step on the same batches, is
  smooth: its scatter around a 9-step mean is 0.0004–0.0005, and it does not alternate.
- The same alternation was already present in steps 20–56, before the flip began.

So consecutive batches differ in difficulty in an alternating way, for a reason in the data order
that I did not look for. It says nothing about the optimizer.

## 4. Where the flip sits

### One direction per matrix

Largest singular direction of each matrix's synced gradient (`scripts/trace_top1.py`; means over
the 101 matrices and the steps of each window):

| Steps | Its share of the gradient's energy | Three largest | Cosine with itself 1 step earlier | 2 steps | 8 steps | Matrix-steps in which it flips | Cosine across the two datacenters | Remainder: across datacenters | Remainder: 1 step earlier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 60–107 | 0.84 | 0.90 | −0.77 | +0.76 | +0.03 | 93% | 0.97 | 0.83 | −0.47 |
| 450–497 | 0.60 | 0.71 | −0.81 | +0.62 | +0.06 | 99% | 0.96 | 0.63 | −0.60 |
| 1,000–1,047 | 0.60 | 0.69 | −0.85 | +0.74 | +0.09 | 99% | 0.88 | 0.36 | −0.41 |
| 1,900–1,947 | 0.68 | 0.75 | −0.85 | +0.76 | +0.18 | 100% | 0.86 | 0.31 | −0.36 |

- One rank-1 direction per matrix holds 60–84% of the gradient's energy and reverses in 99–100%
  of matrix-steps.
- Both datacenters find the same direction (0.86–0.97). What is left after removing it agrees much
  less across datacenters late in the run (0.31) and still leans against the previous step (−0.36).
- **It is shared across layers.** For the 50 matrices that read from the residual stream, the
  input-side vector of this direction is nearly the same: mean absolute cosine over all pairs
  0.77–0.82, where random 1,024-vectors give 0.025. For the 51 matrices that write to the stream
  the output-side vectors agree at 0.53–0.66. So the hop is along one direction of the residual
  stream, seen by every layer. What that direction is (for example the mean activation) was not
  examined.

### By band of the momentum's directions

Gradients rotated into the singular basis of the momentum before the step, directions grouped by
rank; left and right direction from the same band (`scripts/trace_similarity.py`). Per cell:
share of the gradient's energy / cosine of the two datacenters / cosine with the previous step.

| Band | Steps 60–107 | 450–497 | 1,000–1,047 | 1,900–1,947 |
|---|---:|---:|---:|---:|
| top 1% | 0.535 / 0.99 / −0.83 | 0.532 / 1.00 / −0.90 | 0.498 / 0.99 / −0.96 | 0.458 / 0.99 / −0.98 |
| 1–10% | 0.026 / 0.92 / −0.64 | 0.024 / 0.84 / −0.74 | 0.010 / 0.64 / −0.66 | 0.006 / 0.57 / −0.59 |
| 10–50% | 0.004 / 0.50 / −0.23 | 0.010 / 0.44 / −0.40 | 0.010 / 0.22 / −0.25 | 0.007 / 0.18 / −0.19 |
| 50–100% | 0.002 / 0.24 / −0.12 | 0.003 / 0.25 / −0.24 | 0.004 / 0.11 / −0.12 | 0.003 / 0.09 / −0.08 |

- The top band becomes a cleaner flip as training goes on (−0.83 → −0.98), which is what prompted
  the hypothesis.
- The lower bands look weakly flipped, but they are mostly batch noise (datacenters' cosine
  0.09–0.57). Scaled to the part both datacenters share (cosine × (1 + c) / 2c with c the
  datacenters' cosine; this assumes equal noise in both steps), the late window gives about −0.98,
  −0.8, −0.6 and −0.5 from the top band to the lower half. Where there is a shared signal, most of
  it reverses, in every band.
- 43–48% of the gradient's energy lies outside these four blocks (left and right direction from
  different bands).

## 5. Why Muon keeps hopping (reasoning, with the measurements that fit)

Take a direction along which the gradient reverses every step with size s.

- **In the momentum it nearly cancels.** The sum 0.05 × (s − 0.95 s + 0.95² s − …) is
  0.05 / 1.95 × s = 0.026 s, with the sign of the latest gradient. Measured: the momentum's energy
  is 0.3% of the gradient's, between perfect reversal (0.07%) and unrelated gradients (2.6%); the
  gradient has a cosine of −0.44 with the momentum before the step.
- **In the Nesterov combination it has the sign of the current gradient.** N_t holds
  0.0975 s from the current gradient and −0.9025 × 0.026 s = −0.023 s from the momentum before
  the step: +0.074 s in total.
- **Orthogonalizing restores the full step.** Whatever the size of that 0.074 s, the update moves
  this direction by the full step length, against the current gradient. If the optimum is closer
  than one step, the weights land on the other side, the gradient reverses, and the cycle repeats.
- **Other optimizers damp it.** With plain momentum the step along this direction would be
  proportional to 0.074 s and shrink as s shrinks. Adam with β₁ = 0.9 would step 0.053 of its usual
  length (the same cancellation, divided by the gradient's own size). Muon's equal step for every
  direction is what removes the damping. This comparison is arithmetic, not an experiment.
- **Measured consequence.** The top 1% band holds 0.3% of the update's energy (about its share of
  the directions) and 29% of the gradient's: the hop is a small part of where the weights go and
  most of what the gradient shows.

For one direction with curvature h, the slope before a step of length d is h·x (x: distance to the
optimum) and after it h·(x − d). The optimum therefore lies at the share
before / (before − after) of the step: 0.5 is a hop that lands as far beyond as it started before;
1 lands on the optimum; above 1 the step falls short.

## 6. Test on the recorded gradients: slopes before and after every step

**Method** (`scripts/trace_progress.py`, `data/progress/`). Each trace window is replayed from
the saved momentum (the replay reproduces the saved end-of-window momentum to 0.1–0.6%). For every
matrix (attention Q, K, V: every separately orthogonalized part) and step it computes Muon's
update direction O_t and, split by band:

- **before**: ⟨g_t, O_t⟩, the first-order loss decrease the step would give if the slope stayed as
  at its start. Measured on the batch the step was built from, this is too large, because the
  update partly fits that batch's noise (**in-sample**). The **cross-fit** value builds the update
  from one datacenter's gradient and scores it on the other's. It is free of that bias, but it
  belongs to a noisier update, so it is a lower bound for the real one.
- **after**: ⟨g_{t+1}, O_t⟩, the same slope at the new weights on the next step's fresh batch.
  Negative: the step went past the optimum along its own direction.
- the energy of the updates, the net move over 8 steps against the path, and the cosine of
  consecutive updates.

Bands are those of the momentum 0–7 steps before the step (the basis is refreshed every 8 steps,
so it never contains the batches it is scored on). Slopes are in units of 1e-4 loss per step:
slope × learning rate × Muon's scale factor, sqrt(max(rows, columns)) of each separately
orthogonalized part (scale mode `spectral` of the optimizer library). 40 steps per window.

> **Correction, 2026-12-08.** The first version of this section multiplied the slopes by
> sqrt(max(1, rows / columns)) of the whole matrix, an assumption it stated as unchecked. The
> library's factor is sqrt(max(rows, columns)) of each part (32 for a 1,024 × 1,024 matrix, 91 for
> 8,224 × 1,024). The three slope columns below are recomputed; they are 29 to 46 times the values
> first printed (per window almost one common factor: 44, 34, 32, 31). Energies, cosines, ratios
> and optimum positions are unchanged except where a matrix shape's weight in a sum moved them by
> a few percent. With the right units the first-order budget is of the size of the observed loss
> change at steps 60–99 (observed −499 per step; −(before + after) / 2 = −228 cross-fit, −317
> in-sample), which the first version missed by a factor of 40 without noticing.

![slopes](figures/overshoot_slopes.png)

**Steps 60–99** (learning rate 3.6e-5 to 5.9e-5; observed loss change −499 per step)

| Band | Update energy | Gradient energy | Cosine of consecutive updates | Net move / path (8 steps) | Before, cross-fit | Before, in-sample | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| top 1% | 1.1% | 44.0% | +0.95 | 0.99 | 125.4 | 126.4 | −85.3 |
| 1–10% | 10.6% | 3.0% | +0.98 | 0.99 | 83.3 | 87.6 | −19.5 |
| 10–50% | 42.6% | 0.4% | +0.99 | 0.99 | 64.7 | 73.6 | 33.9 |
| 50–100% | 33.5% | 0.2% | +0.98 | 0.99 | 28.6 | 40.6 | 16.1 |
| different bands | 12.3% | 52.6% | +0.53 | 0.76 | 504.7 | 656.5 | −295.7 |
| all |  |  | +0.93 | 0.97 | 806.7 | 984.6 | −350.5 |

**Steps 450–489** (2.7e-4 to 2.9e-4; observed −22.6 per step)

| Band | Update energy | Gradient energy | Cosine of consecutive updates | Net move / path | Before, cross-fit | Before, in-sample | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| top 1% | 0.4% | 20.2% | +0.77 | 0.93 | 59.6 | 61.1 | −63.9 |
| 1–10% | 3.8% | 2.5% | +0.89 | 0.95 | 27.8 | 40.3 | −63.4 |
| 10–50% | 21.2% | 0.9% | +0.89 | 0.94 | 26.1 | 86.9 | −59.9 |
| 50–100% | 21.4% | 0.2% | +0.85 | 0.91 | 12.9 | 67.0 | −19.7 |
| different bands | 53.2% | 76.2% | +0.40 | 0.69 | 982.9 | 1929.7 | −812.4 |
| all |  |  | +0.63 | 0.81 | 1109.3 | 2185.0 | −1019.4 |

**Steps 1,000–1,039** (3.0e-4; observed −3.3 per step)

| Band | Update energy | Gradient energy | Cosine of consecutive updates | Net move / path | Before, cross-fit | Before, in-sample | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| top 1% | 0.3% | 28.0% | +0.65 | 0.88 | 32.2 | 34.1 | −37.1 |
| 1–10% | 3.9% | 1.0% | +0.94 | 0.96 | −2.6 | 4.1 | −20.6 |
| 10–50% | 20.6% | 0.8% | +0.92 | 0.95 | −2.2 | 35.2 | −23.0 |
| 50–100% | 21.2% | 0.3% | +0.86 | 0.91 | 0.8 | 36.5 | −7.6 |
| different bands | 54.0% | 69.9% | +0.49 | 0.70 | 276.1 | 951.2 | −225.9 |
| all |  |  | +0.69 | 0.82 | 304.3 | 1061.1 | −314.1 |

**Steps 1,900–1,939** (3.0e-4; observed −0.76 per step)

| Band | Update energy | Gradient energy | Cosine of consecutive updates | Net move / path | Before, cross-fit | Before, in-sample | After |
|---|---:|---:|---:|---:|---:|---:|---:|
| top 1% | 0.3% | 29.4% | +0.66 | 0.88 | 30.6 | 32.4 | −35.8 |
| 1–10% | 4.0% | 0.6% | +0.95 | 0.96 | −3.0 | 1.8 | −13.9 |
| 10–50% | 20.7% | 0.5% | +0.93 | 0.95 | −3.0 | 25.1 | −15.3 |
| 50–100% | 21.3% | 0.2% | +0.87 | 0.91 | −0.1 | 27.7 | −5.1 |
| different bands | 53.8% | 69.3% | +0.50 | 0.71 | 187.9 | 720.8 | −153.5 |
| all |  |  | +0.70 | 0.82 | 212.5 | 807.8 | −223.6 |

(The top band's share of the gradient's energy is lower here than in section 4, because here the
basis is up to 7 steps old and the direction drifts.)

### What the tables say

- **The top band hops.** Its two estimates of "before" agree within 6% (the band is almost free
  of batch noise), and "after" is the same number with the opposite sign:

| Steps | Before | After | Optimum at this share of the step |
|---|---:|---:|---:|
| 60–99 | 125.4 | −85.3 | 0.60 |
| 450–489 | 59.6 | −63.9 | 0.48 |
| 1,000–1,039 | 32.2 | −37.1 | 0.46 |
| 1,900–1,939 | 30.6 | −35.8 | 0.46 |

  In steps 60–99 the band still gained (the optimum was beyond the middle of the step). From 450 on
  the step is twice as long as the distance to the optimum, and the band's net gain is zero.
- **By kind of matrix the same holds** (steps 1,900–1,939, top band, slope after / before,
  cross-fit): attention Q, K, V parts −1.08, −1.12, −1.06, −0.92; attention output −1.08; Gated
  DeltaNet input −1.21; Gated DeltaNet output −1.12; MLP second layer −1.10. The MLP first layer
  overshoots further (−1.72, optimum at 0.37 of the step).
- **The weights travel almost straight, even in the top band.** Consecutive updates have a
  cosine of +0.65 to +0.77 in the top band from step 450 on, although the gradient there has
  −0.85 to −0.96. In the update every direction has the same size, so the one or two hopping
  directions are a small part of the band's ten; in the gradient they are nearly all of it. In the
  other bands the updates' cosine is +0.85 to +0.95, and the net move over 8 steps is 0.91–0.96 of
  the path.
- **The lower 90% were still descending at step 60 and are not from step 450 on.** In steps 60–99
  the 10–50% and 50–100% bands are still downhill after a step (+33.9, +16.1). In the three later
  windows every band is uphill after its step, and in the 1–50% bands the unbiased slope before
  the step is about zero at steps 1,000 and 1,900 (−2.2 to −3.0, against 25 to 35 in-sample). A first-order gain from these
  bands is not measurable: cross-fit and in-sample values bracket zero.
- **Late in the run the whole step is close to a hop.** All bands together, cross-fit before /
  after: 806.7 / −350.5, 1,109.3 / −1,019.4, 304.3 / −314.1, 212.5 / −223.6. In the last window the
  loss falls by 0.76 per step, 0.4% of the slope at the start of the step. This must be so whenever the loss
  changes little per step; the point is how little is left.
- **What this test cannot say**: in which directions the remaining gain is made, and what a
  different step would do. The loss also falls through the parameters Adam updates, which the
  trace does not hold. In steps 60–99 the Muon matrices' first-order budget, −(before + after) / 2
  = 228 (cross-fit) to 317 (in-sample), is about half of the observed decrease (499).

## 7. Test in training: three runs from the step-1,000 checkpoint

**Design.** Three 300-step runs restart from the baseline's checkpoint of step 1,000 (same
weights, same momentum, same batches), with the recorder on and validation every 100 steps:

| Run | Change | Job |
|---|---|---|
| Control | none | 5558939 |
| Top 1% × 0.25 | Muon's update along the top 1% of the Nesterov combination's singular directions multiplied by 0.25; all other directions unchanged, no rescaling (`MUON_SPECTRAL=damp:0.01:0.25`) | 5558940 |
| Whole step × 0.5 | Muon's whole update multiplied by 0.5 (`optimizer.muon_extra_scale_factor=0.5`); the Adam-updated parameters keep 3e-4 | 5559069 |

- The control reproduces the baseline: step 1,001 is identical, and the mean training loss of
  steps 1,001–1,300 agrees to four digits (2.3532).
- The third run was planned as `LR=1.5e-4`. That cannot restart from a checkpoint (job 5558941
  failed at load: the optimizer state is keyed by the peak learning rate). The replacement halves
  Muon's step only, which is the narrower and cleaner test of Muon's step length.
- The new mode is in patch set `muon-spectral` (`damp_top_directions`); its unit test checks that
  the top directions are scaled by exactly 0.25 and the others change by less than 4e-9.

![runs](figures/overshoot_runs.png)

### Loss

| | Control | Top 1% × 0.25 | Whole step × 0.5 |
|---|---:|---:|---:|
| Validation loss, step 1,100 | 2.3811 | 2.3682 (−0.0129) | 2.3431 (−0.0380) |
| step 1,200 | 2.3482 | 2.3354 (−0.0128) | 2.3117 (−0.0365) |
| step 1,300 | 2.3198 | 2.3072 (−0.0126) | 2.2873 (−0.0325) |

Training loss minus the control's on the same batch, mean ± standard error:

| Steps | Top 1% × 0.25, LM loss | MTP loss | Whole step × 0.5, LM loss | MTP loss |
|---|---:|---:|---:|---:|
| 1,001–1,020 | −0.0081 ± 0.0005 | −0.0094 | −0.0147 ± 0.0013 | −0.0156 |
| 1,021–1,050 | −0.0109 ± 0.0001 | −0.0121 | −0.0289 ± 0.0005 | −0.0286 |
| 1,051–1,100 | −0.0121 ± 0.0001 | −0.0130 | −0.0358 ± 0.0002 | −0.0334 |
| 1,101–1,200 | −0.0124 ± 0.0001 | −0.0134 | −0.0368 ± 0.0001 | −0.0325 |
| 1,201–1,300 | −0.0123 ± 0.0000 | −0.0132 | −0.0338 ± 0.0001 | −0.0280 |

- **Shortening the step along 1% of the directions lowers the loss by 0.012 and costs nothing
  after that.** Two thirds of the gain is there after 20 steps, all of it after 50. From then on
  the difference to the control does not move by more than 0.0003 in 250 steps: the run descends
  exactly as fast as the control, from a lower level. The hop was a fixed surcharge on the loss.
- **Halving the whole step gains 0.037, three times as much.** So most of the loss that a shorter
  step recovers sits outside the top 1% of directions, in agreement with section 6.
- **That larger lead is temporary.** It peaks around steps 1,100–1,200 and then shrinks: −0.0368
  → −0.0338 in training loss, −0.0380 → −0.0325 in validation, faster in the MTP loss (−0.0334 →
  −0.0280). The shorter step makes slower progress, as after any learning-rate drop. If the
  validation lead kept shrinking at its last rate (0.004 per 100 steps) it would be gone around
  step 2,100; that is an extrapolation of two points, not a measurement.
- For scale: the control itself descends 0.061 in validation loss over the 200 steps from 1,100 to
  1,300. The top-1% gain equals about 40 steps of training at this point, the half-step gain
  about 120.

### Gradient

| | Control | Top 1% × 0.25 | Whole step × 0.5 |
|---|---:|---:|---:|
| Norm of the synced gradient (Muon matrices), steps 1,001–1,020 | 0.098 | 0.043 | 0.044 |
| 1,051–1,100 | 0.097 | 0.050 | 0.050 |
| 1,101–1,200 | 0.092 | 0.059 | 0.057 |
| 1,201–1,300 | 0.090 | 0.070 | 0.064 |
| Cosine with the previous step, steps 1,001–1,020 | −0.79 | −0.08 | −0.14 |
| 1,021–1,050 | −0.79 | −0.25 | −0.34 |
| 1,051–1,100 | −0.79 | −0.39 | −0.43 |
| 1,101–1,200 | −0.80 | −0.53 | −0.53 |
| 1,201–1,300 | −0.80 | −0.64 | −0.60 |
| Same for the part both datacenters share, 1,001–1,020 | −0.90 | −0.26 | −0.39 |
| 1,201–1,300 | −0.91 | −0.87 | −0.87 |
| Cosine two steps earlier, 1,001–1,020 | +0.68 | 0.00 | +0.04 |
| 1,201–1,300 | +0.69 | +0.56 | +0.53 |
| Cosine of the two datacenters' gradients, 1,001–1,020 | 0.78 | 0.22 | 0.25 |
| 1,201–1,300 | 0.78 | 0.58 | 0.54 |
| Cosine with the momentum, 1,001–1,020 | −0.44 | −0.13 | −0.13 |
| 1,201–1,300 | −0.43 | −0.30 | −0.26 |
| Momentum energy / gradient energy, 1,001–1,020 | 0.0029 | 0.0137 | 0.0135 |
| 1,201–1,300 | 0.0029 | 0.0051 | 0.0060 |

- **The flip is made by the step.** With the same batches, changing only the step removes it at
  once: the cosine with the previous step goes from −0.79 to −0.08, and the gradient loses 56% of
  its norm (81% of its energy) at the first changed step.
- **Most of the two datacenters' agreement was the hop.** Without it their gradients' cosine falls
  from 0.78 to 0.22: what remains of the gradient is mostly each datacenter's own batch noise.
- **Both changes give nearly the same gradient**, although one touches 1% of the directions and the
  other all of them, and although their losses differ by a factor of three. The gradient statistics
  are dominated by the few hopping directions; the loss is not.
- **The flip comes back.** Over 300 steps the cosine returns to −0.64 / −0.60 and the norm to
  0.070 / 0.064 (control 0.090). The shared part of the gradient reverses almost as completely as
  in the control (−0.87 against −0.91); what is still different is that this part is smaller
  relative to the noise.

By kind of matrix, steps 1,201–1,300 (control / top 1% × 0.25 / whole step × 0.5):

| Kind | Cosine with the previous step | Gradient norm | Cosine of the two datacenters |
|---|---:|---:|---:|
| attention Q, K, V | −0.89 / −0.79 / −0.79 | 0.054 / 0.038 / 0.036 | 0.90 / 0.76 / 0.75 |
| attention output | −0.86 / −0.73 / −0.69 | 0.028 / 0.021 / 0.019 | 0.87 / 0.71 / 0.66 |
| Gated DeltaNet input | −0.79 / −0.62 / −0.61 | 0.037 / 0.028 / 0.027 | 0.78 / 0.56 / 0.55 |
| Gated DeltaNet output | −0.69 / −0.62 / −0.49 | 0.025 / 0.026 / 0.018 | 0.71 / 0.59 / 0.46 |
| MLP first layer | −0.65 / −0.43 / −0.38 | 0.037 / 0.030 / 0.029 | 0.60 / 0.38 / 0.33 |
| MLP second layer | −0.74 / −0.53 / −0.45 | 0.030 / 0.023 / 0.021 | 0.69 / 0.47 / 0.38 |

The return is fastest in the attention matrices and slowest in the MLP. In the Gated DeltaNet
output matrices the gradient norm of the top-1% run is already back at the control's.

### The state at steps 1,280–1,295

Largest singular direction of each matrix's gradient (16-step trace of each run):

| | Control | Top 1% × 0.25 | Whole step × 0.5 |
|---|---:|---:|---:|
| Its share of the gradient's energy | 0.61 | 0.52 | 0.50 |
| Matrix-steps in which it flips | 99% | 86% | 92% |
| Cosine with itself 1 step earlier | −0.84 | −0.70 | −0.74 |
| 8 steps earlier | +0.08 | +0.27 | +0.34 |
| Cosine across the two datacenters | 0.86 | 0.68 | 0.72 |
| Remainder: across datacenters | 0.32 | 0.18 | 0.18 |
| Same input-side vector across the 50 reading matrices | 0.81 | 0.80 | 0.79 |

Slopes before and after a step in the top 1% band, steps 1,280–1,287 (one 8-step segment per run;
slope per full-length Muon step, not multiplied by the learning rate; in the first version's
units, see the correction in section 6: the ratios and optimum positions do not depend on it, and
`REPORT_PINGPONG.md` section 3 has the same windows per rank in corrected units):

| | Control | Top 1% × 0.25 | Whole step × 0.5 |
|---|---:|---:|---:|
| Before (cross-fit) / after | 0.290 / −0.331 | 0.156 / −0.222 | 0.113 / −0.209 |
| Optimum at this share of the (shortened) step | 0.47 | 0.41 | 0.35 |

- In both changed runs the top band hops across its optimum again, and with the shortened step it
  now lands further beyond the optimum than it started before it.
- The hopping direction is the same shared direction of the residual stream as before (0.79–0.80),
  and it drifts more slowly (cosine with itself 8 steps earlier +0.27 / +0.34 against +0.08).
- **Why the hop returns is not tested.** Three candidates:
  1. In the top-1% run, a direction whose gradient shrinks loses rank in the momentum, leaves the
     top 1%, and gets the full step again.
  2. The curvature along the hopping directions grows until the shorter step hops again (the
     behaviour known as training at the edge of stability). From the slopes above (change of the
     slope divided by the length of the step actually taken), the curvature along the band is
     about 2.4 times the control's in the top-1% run and about equal to the control's in the
     half-step run. One 8-step segment, with a band that does not coincide exactly with the
     shortened directions, is too thin to decide. (Measured later per rank, `REPORT_PINGPONG.md`
     section 4: in the half-step run the curvature along the step's largest directions is 1.3
     times the control's at step 1,280 and 1.7 times at step 1,900.)
  3. The optimum along this direction moves with the rest of the weights, and the rest moves on.

## 8. Verdict on the hypothesis, claim by claim

| Claim | Evidence | Status |
|---|---|---|
| The top directions of the momentum are where the gradient flips | Band table: −0.83 → −0.98; one direction per matrix holds 60–84% of the energy and flips in 99–100% of matrix-steps | holds |
| These directions are at their optimum; each step jumps across | Slope after = −slope before from step 450 on (optimum at 0.46–0.48 of the step); shortening their step removes the flip at once | holds |
| Jumping across is free | Shortening the step along them lowers the loss by 0.012 and keeps progress unchanged | does not hold: the hop costs 0.012 |
| Muon moves the other directions, and steadily | 99.7% of the update's energy; consecutive updates' cosine +0.87 to +0.95 | holds |
| The other directions are still far from their optimum and profit from the long step | From step 450 on every band is uphill after its step; halving the whole step gains 0.037, of which the top 1% explains 0.012 | does not hold as stated: they overshoot too |
| The long step is still worth it for progress | The half-step lead shrinks from step 1,200 on | plausible, not settled: the crossing was not run |
| The flip is batch noise, or needs the peak learning rate | Sections 3 and 7 | ruled out |

## 9. What this means for the gradient that crosses between datacenters

- Late in the run 60–68% of the synced gradient's energy, per matrix, is the hop along one
  direction, and the two datacenters' agreement (0.78) is mostly that direction. With the hop
  removed their gradients have a cosine of 0.22.
- A coder therefore spends its bits on two different things: one rank-1 direction per matrix that
  is predictable in everything but its size (it is the previous step's direction with the sign
  reversed), and a remainder that is mostly fresh noise. `REPORT.md` section 4 measured this:
  sending the largest direction separately saves 0.25–0.41 bits per value; predicting values from
  the previous step saves 0.05–0.15.
- Shortening the step does not remove this structure for long (section 7). Whether a run with a
  permanently shortened top-direction step settles at a lower share was not run to the end.
- Not measured: bits per value in the changed runs.

## 10. Related earlier result

The October spectral runs (`analysis/2026-10-30-spectral-weighting`, 0.8B, steps 1–500, all of
them learning-rate warmup) changed how Muon spreads its step over the singular directions.
Keeping only the top quarter of the directions ended 0.198 worse in validation than Muon, and
weighting directions by the square root of their singular value 0.062 worse. Both give more of the
step to the top directions; both lose. That fits the picture here, in which the top directions get
too long a step already, but those runs were not designed to test it.

## 11. Limits

- One run, one seed, one model size (0.8B), 2,000 steps, batch 512. The learning rate was never
  tuned for Muon in this project; 3e-4 is the Adam schedule's peak.
- The training test is 300 steps from one checkpoint (step 1,000). Validation uses 16 batches;
  the validation differences agree with the paired training differences, which have standard
  errors of 0.0001–0.0005.
- "Whole step × 0.5" halves Muon's update only. A halved learning rate for all parameters was not
  run.
- The slopes of section 6 are first-order quantities on 40 steps per window. The cross-fit
  "before" belongs to an update built from half of the batch; the in-sample one is biased upward.
  Between them the gain of the lower bands cannot be located. Loss units assume a shape scale that
  I did not verify.
- Bands are defined by the momentum 0–7 steps earlier; the hopping direction drifts over about 8
  steps, so some of it falls outside its band ("different bands" holds 53–76% of the gradient's
  energy).
- Section 5 is reasoning. It fits the measurements, and the training test confirms its central
  claim (the step makes the flip), but the comparison with other optimizers is arithmetic only.
- What the shared direction of the residual stream is, and why the hop returns, are open.

## 12. Open questions and the runs that would answer them

| Question | Run | Cost |
|---|---|---|
| Does the half-step lead vanish, and when? | Continue control and half-step run from step 1,300 to 2,300 (checkpoints exist) | about 5 node-hours each |
| Does the top-1% gain last, and does the flip settle below the control's? | Continue the top-1% run the same way | about 5 node-hours |
| Why does the hop return in the top-1% run? | Same restart with the top 5% shortened, or with factor 0; compare how fast the flip returns | about 2 node-hours each (300 steps) |
| Is 3e-4 too high for Muon here from the start? | Full 2,000-step runs with `LR=1.5e-4` and `LR=6e-4` from scratch | about 10 node-hours each |
| Is the hop specific to Nesterov momentum? | 300 steps from step 1,000 with `optimizer.muon_nesterov=false` | about 2 node-hours |
| What is the shared direction? | Compare its input-side vector with the mean residual-stream activation (needs a forward pass with hooks) | under 1 node-hour |

None of these is started.

## 13. Reproduce

```bash
# baseline (2 nodes, 5 h) and its statistics: see REPORT.md, "Reproduce"

# section 3: flip against batch size (per trace window W)
OUT=data/batch WINDOW=$W TEST=scripts/trace_batch.py NPROC=1 sbatch --time=00:10:00 tests/run_dion_tests.sbatch

# section 6: slopes before and after every step
OUT=data/progress WINDOW=$W TEST=scripts/trace_progress.py NPROC=4 sbatch tests/run_dion_tests.sbatch
python3 scripts/trace_progress.py --summarize data/progress

# section 7: three runs from step 1,000. Each run directory first gets a copy of the baseline's
# checkpoints/iter_0001000, latest_train_state.pt (= its train_state.pt),
# latest_checkpointed_iteration.txt (1000), layout and nodes.
COMMON="MODEL=0.8b MBS=2 GLOBAL_DP=2 MAX_STEPS=1300 EVAL_INTERVAL=100 SAVE_INTERVAL=10000 WALLTIME=01:15:00 \
  MAX_RESUBMITS=0 OPTIMIZER=muon-zero1 GRADSTAT=1 GRADSTAT_TRACE=1280:16"
env $COMMON EXP_SUFFIX=from1000-ctl EXTRA="dist.distributed_timeout_minutes=90" ./launch.sh train 2 1T
env $COMMON MUON_SPECTRAL=damp:0.01:0.25 EXP_SUFFIX=from1000 EXTRA="dist.distributed_timeout_minutes=90" ./launch.sh train 2 1T
env $COMMON EXP_SUFFIX=from1000-muonx0.5 \
  EXTRA="dist.distributed_timeout_minutes=90 optimizer.muon_extra_scale_factor=0.5" ./launch.sh train 2 1T

# per run: statistics, largest direction and slopes of its 16-step trace, then the comparison
$MBCSCS_IOPS/venv-plots/bin/python scripts/gradstat_summary.py <run>/logs/gradstat --out data/from1000/<ctl|damp|half>
OUT=data/from1000/<tag> WINDOW=1280 EVERY=4 TEST=scripts/trace_top1.py NPROC=1 sbatch --time=00:10:00 tests/run_dion_tests.sbatch
OUT=data/from1000/<tag> WINDOW=1280 TEST=scripts/trace_progress.py NPROC=4 sbatch --time=00:10:00 tests/run_dion_tests.sbatch
python3 scripts/compare_from1000.py --logs logs > data/from1000/compare.md

# figures
$MBCSCS_IOPS/venv-plots/bin/python scripts/make_overshoot_figures.py --logs logs
```

Jobs: baseline 5553596; batch test 5556763–5556766; slopes 5558754, 5558784–5558786; unit test of
the new mode 5558931; runs 5558939 (control), 5558940 (top 1% × 0.25), 5558941 (failed at load),
5559069 (whole step × 0.5); their trace analyses 5559304, 5559305, 5559334, 5559747–5559749.
Node-hours on 2026-12-07 for everything in this folder: 19.8, of which the baseline 9.9 and the
four training jobs of section 7 6.1.
