# What would a real WAN link do to the cross-datacenter gradient exchange? (2026-12-22)

WORKLOG §30. Desk model on existing logs, written on the local machine. No job, no new measurement.

## Question

The two "datacenters" of `GLOBAL_DP=2` share one Slingshot fabric: no capacity limit, no latency.
All work so far lowered the bits per value. What does a link with a given capacity and RTT add to the
step, and can part of the message move out of the critical window ("dictionary" during compute,
"index" before the optimizer step; the user's idea of 2026-12-22)?

## Method

`scripts/link_model.py` (standard library; `python3 scripts/link_model.py`) reads

- `analysis/2026-10-21-adam-muon-gdp2/data`: NCCL statistics, NIC phase profile and step times of the
  35B-A3B 8-node Muon ZeRO-1 + GDP2 run;
- `analysis/2026-10-28-dion-xdc/data`: the same for Dion r = 1/4 and r = 1/16;

and writes `data/link_model.md` (all tables) and five CSVs. Formulas:

- step on a link = T0 + 8 × GB / capacity + serial exchanges × delay, with T0 = 13.07 s (measured
  median 13.46 s minus the 0.39 s of the all-reduce on Slingshot);
- the message exists only when the last backward ends, so none of its transfer hides behind compute;
- two-phase: bits from the entropy of a dithered uniform quantizer for a Gaussian input, per rank
  bin, with the signal-to-noise ratio of the bench's "noise share" column
  (`analysis/2026-12-09-xdc-gradient-codec/README.md`).

**Assumptions that are not measurements**

- Stage 1 synced its gradients twice in the October runs (base patch 0002). The model halves stage
  1's volume: 108.0 GB measured → 72.4 GB per direction. The result, 35.0e9 matrix values, fits the
  model size.
- The Adam part (embeddings, output layer, norms; exchanged exactly) is a two-point fit of the two
  Dion runs: 2.4 GB per direction, or 4.1 GB if stage 1's Adam part was not doubled.
- Bits per value (1.42 for B:1.4+EF, 2.6 for Dion's factor coder) are 0.8B numbers applied to 35B.
- One RTT per tiny all-reduce (tree; a ring would be two), serial.
- Codec compute is left out (B's emulation adds 1–1.3 s to a 9.4 s step at 0.8B, not optimized).

## Results

### 1. Bytes and capacity (35B-A3B, 13.5 s steps)

| scheme | GB per direction per step | seconds added at 10 / 40 / 100 Gbit/s | Gbit/s for a 5% slowdown |
|---|---:|---|---:|
| Muon bf16, after patch 0002 | 72.4 | 57.9 / 14.5 / 5.8 | 886 |
| Dion r = 1/4, bf16 factors | 27.1 | 21.7 / 5.4 / 2.2 | 331 |
| Dion r = 1/16, bf16 factors | 9.9 | 7.9 / 2.0 / 0.8 | 121 |
| Muon codec B:1.4+EF + exact Adam part | 8.6 | 6.9 / 1.7 / 0.7 | 105 |
| Dion r = 1/4 + factor coder + exact Adam part | 6.1 | 4.9 / 1.2 / 0.5 | 75 |

- With the matrices at 1.42 bits, the uncoded Adam part is 28% of the bytes (40% at 4.1 GB). It is the
  next thing to code.
- The capacity for a fixed slowdown is values × bits / step time. At 1 s steps the codec needs
  992 Gbit/s for 35e9 values (bf16: 11,200); at 1e12 values and 5 s steps 5,668 (bf16: 64,000).

### 2. Latency

| item | seconds per step at RTT 1 / 10 / 50 ms |
|---|---|
| 662 tiny all-reduces over a stage's 16 GPUs (MoE load balancing), one RTT each | 0.66 / 6.6 / 33 |
| Muon's 58 bucket calls, half an RTT each if serial | 0.03 / 0.29 / 1.45 |
| one coded message per step | 0 / 0.01 / 0.03 |

At 100 Gbit/s the tiny all-reduces cost as much as the coded gradient (0.69 s) at 1 ms RTT and ten
times as much at 10 ms. They have to become local to a datacenter before any coding gain shows.

### 3. Two-phase exchange: dictionary early, index late

**The constraint.** Whatever is sent during compute cannot depend on the gradient that is still being
computed. Three sources remain:

| dictionary built from | needs sending? | what the data says |
|---|---|---|
| shared state (momentum, earlier decoded gradients) | no: both sides compute it | this is B's basis already; even the exact basis saves only 0.24 bits (2026-12-15), so a better basis cannot shrink the index |
| this step's partial gradient (the first k of 32 micro-batches) | yes, and the link is idle then | modelled below |
| earlier steps' leftover (error-feedback residual, the two-clock codec's bulk) | yes | that content reaches the update one step late; not modelled here |

**Check of the entropy model.** One message, every bin at B's cap: 1.39 / 1.31 bits at windows
494 / 1002, against 1.35 / 1.29 measured in the bench.

**Snapshot after k of 32 micro-batches (window 1002).** The snapshot is quantized and sent early. At
the end the residual against its prediction from the decoded snapshot is quantized with the final
step, so the decoded gradient has exactly the one-message codec's error. Bits per value:

| k | early (dictionary) | late (index) | late, coder conditioned on the dither |
|---:|---:|---:|---:|
| one message | – | 1.31 | 1.12 |
| 16 | 2.39 | 1.05 | 0.80 |
| 24 | 2.16 | 0.88 | 0.61 |
| 26 | 3.03 | 0.76 | 0.49 |
| 28 | 2.98 | 0.67 | 0.41 |
| 30 | 2.94 | 0.56 | 0.32 |

(k = 16, 24 with the snapshot step at 0.5 × the final step, k ≥ 26 at 0.25 ×; all combinations in
`data/two_phase_bits.csv`.)

- The index is smaller in amplitude, not in count: it is still one value per entry, because the last
  micro-batches add fresh noise to every entry. Halving the late bits costs 2–3× the total bits.
- **No index** is possible for k ≥ 24: the last micro-batches' own noise ((32 − k)/32 of the noise
  energy) is below the error the codec makes anyway. The snapshot then needs 1.38 / 1.28 / 1.20 bits
  at k = 24 / 26 / 28 for the same error variance. The price: the last micro-batches' noise-level
  content is not in this step's update; error feedback would carry it to the next step. The
  reconstruction is also shrunk (best linear prediction), unlike today's codec.
- A coder conditioned on the dither value, which both sides know, would save 0.19 bits (15%) on the
  one-message codec at the same error. Not tested.

**On a link** (35B volumes, seconds added per step):

| Gbit/s | one message | two-phase, index kept | no index + error feedback |
|---:|---:|---:|---:|
| 10 | 6.47 | 6.59 | 4.53 |
| 25 | 2.59 | 2.12 | 0.76 |
| 40 | 1.62 | 1.24 | 0.47 |
| 100 | 0.65 | 0.44 | 0.19 |
| 400 | 0.16 | 0.10 | 0.05 |

- With the index kept, the split saves 18–37% of the exposed time from 25 Gbit/s up (32% at 100).
  At 10 Gbit/s it saves nothing and below it loses: the dictionary no longer fits into the window.
- Without an index, what stays in the critical window is the exact Adam part alone.

## What the model cannot say

- The loss. Every "index kept" cell has the validated codec's error, so the loss should not change;
  the no-index variant changes the error's shape and needs a run.
- Whether the Gaussian model holds for partial gradients. No trace has per-micro-batch gradients.
- The cost of the snapshot: one more intra-datacenter reduce-scatter (0.35 s kernel time, assumed to
  overlap with compute) and a second encode.
- Runs without gradient accumulation (one micro-batch per step) have no snapshot to send.

## Bench on the existing traces (run 2026-12-22)

`scripts/snapshot_bench.py` tests the entropy model on real gradients without a new trace: the two
datacenters' gradients of one step are two halves of one batch, so the mean gradient is coded once
directly and once against one half as the snapshot (k = 16 of 32). `scripts/summarize_snapshot.py`
compares the measured bits with `scripts/qmodel.py`. Commands, checks and the model's forecast are in
`BRIEF_snapshot_bench.md`. Tested on the local machine on CPU first (self-tests and a synthetic
pipeline), then run on the cluster.

**Bench result** (jobs 5692578 smoke and 5692605 full, both on the debug partition, COMPLETED;
`data/snapshot_summary/tables.md`, raw CSVs in `data/snapshot_raw`). Every self-test passed on the
GPU in all four processes of both jobs. 122 parts and 488 (step, part) messages per window, 518.1 M
values per step. The decoded error is cf x noise within 0.3% in every row, in both arms. Entropies
below are bits per value without overhead, at cf 0.5; the tables' "bits" add at most 0.003.

| window | one message: entropy | model | forecast | index at ratio 0.25 / 0.5 / 1 | model | forecast | index share | forecast |
|---|---:|---:|---:|---|---|---|---|---|
| 494 | 1.425 | 1.479 | 1.49 | 1.053 / 1.075 / 1.141 | 1.084 / 1.102 / 1.158 | 1.09 / 1.11 / 1.16 | 0.74 / 0.75 / 0.80 | 0.73 / 0.74 / 0.78 |
| 1004 | 1.309 | 1.340 | 1.36 | 1.019 / 1.039 / 1.093 | 1.046 / 1.061 / 1.109 | 1.05 / 1.07 / 1.12 | 0.78 / 0.79 / 0.84 | 0.77 / 0.79 / 0.82 |
| 104 | 1.613 | 1.734 | – | 1.073 / 1.104 / 1.193 | 1.120 / 1.142 / 1.213 | – | 0.67 / 0.68 / 0.74 | – |

"model" is `qmodel.py` evaluated on each row's own second moments; "forecast" is the brief's table,
made from the per-bin summaries before the run.

1. **Does the Gaussian model hold on real gradients?** For the late windows yes, with a one-sided
   bias: the real gradient always costs fewer bits than the model. One message: −0.054 bits (494),
   −0.031 (1004), −0.043 pooled; index: −0.016 to −0.031. Window 104 is outside the ±0.05 band for
   the one message (−0.121; index −0.020 to −0.047). The gap is in the head: in the late windows the
   model gives 3.20 bits for rank 1 and 2.36 for the top 1% against 2.09 and 1.76 measured, and it is
   within 0.02–0.04 bits in the three bins below the top 10% (88% of the values; 0.07 in 5–10%). The index is closer
   to the model than the one message in every bin (largest gap 0.08 bits).
2. **Is the index share near the forecast 0.73–0.82?** Yes: 0.74–0.80 (494) and 0.78–0.84 (1004),
   at most 0.02 above the forecast, and only at ratio 1. Residual / noise equals the model's to three
   digits (0.781, 0.837, 1.048 at 494), but that follows from the second moments alone and does not
   test the Gaussian assumption. Window 104 has a lower share (0.67–0.74): the gradient carries more
   signal there (noise share of g 0.029 against 0.053 and 0.122).
3. **What does the bucketed coder save on the one message?** 0.142 bits at 494 (1.426 → 1.284,
   10.0%) and 0.163 at 1004 (1.309 → 1.146, 12.5%), with overhead; 0.118 at 104. This is below the
   forecast 0.17–0.19; the model on the measured moments gives 0.149 and 0.177. On the index it saves
   more: 0.21–0.22 bits (1.076 → 0.862 at 494, 1.039 → 0.816 at 1004, ratio 0.5). At cf 1 the one
   message saves 0.193 (494) and 0.214 (1004).

Not tested here, as before: snapshots later than half of the batch, and the previous step's noise
as the step size (the bench uses the same step's).

## Analysis of the bench (2026-12-22, local machine)

`scripts/snapshot_forecast.py data/snapshot_raw data/snapshot_summary` → `data/snapshot_summary/forecast.md`
(standard library, 3 s). It evaluates the model on the bench's measured second moments, per part, rank
bin, step and datacenter, for one datacenter's own message (the case the codec sends).

1. **The bench reproduces today's codec.** Its dictionary arm at cf 1, ratio 1 is datacenter A's
   gradient quantized with B's cap: 1.338 bits (494) and 1.272 (1004), against 1.35 and 1.29 in the
   bench of 2026-12-09. The model on the measured moments gives 1.381 and 1.299.
2. **The model holds at half of the batch, and errs on the safe side.** Measured bits are below the
   model in every pooled row: one message −0.03 to −0.05 bits (late windows), index −0.02 to −0.03.
   The index share is the forecast one (0.74–0.84).
3. **A coder conditioned on the dither saves 12–13% on today's message at the same error**: measured
   1.338 → 1.181 bits (494, −0.157) and 1.272 → 1.101 (1004, −0.172), table cost included. Only the
   entropy coder changes; the decoded values are identical, so the loss cannot change. The rate with
   error feedback in the loop is not measured yet.
4. **The earlier table for later snapshots stands.** From the measured moments instead of eight
   rounded noise shares (window 1004; dictionary / index / index with the conditioned coder):

   | k of 32 | snapshot step 0.5 × final | 0.25 × final | no index: dictionary bits |
   |---:|---|---|---:|
   | 16 | 2.38 / 1.05 / 0.80 | 3.32 / 1.03 / 0.78 | – |
   | 24 | 2.14 / 0.88 / 0.61 | 3.06 / 0.83 / 0.57 | 1.35 |
   | 28 | 2.06 / 0.76 / 0.50 | 2.96 / 0.67 / 0.42 | 1.19 |
   | 30 | 2.02 / 0.69 / 0.44 | 2.92 / 0.56 / 0.33 | 1.13 |

   Every cell is within 0.03 bits of the table in §3 above. Only k = 16 has a measurement: the bench's
   index, with the mean gradient as the source, is 1.019–1.039 bits against 1.03–1.05 here. The rows
   below it still rest on the noise of a partial batch scaling as 32 / k.

**What it means for the dictionary / index split.**

- With the index kept, a half-batch snapshot cuts the late bits by 21–26% (measured) for 2.4–3.4 early
  bits. The trade pays only where the link is idle during compute and the critical window is the
  bottleneck (about 25–400 Gbit/s for 35B at 13.5 s steps, §3).
- The large gain is the no-index variant from k = 24 on: the matrices leave the critical window. It is
  still a forecast, and it leaves the last micro-batches' noise-level content to the next step.
- The two-clock smokes of the same day (WORKLOG §31) are a warning for anything left to a later step:
  holding the bulk raised the loss within 15 steps unless the top 5% of directions stayed on the fast
  clock. The snapshot differs in one respect: its head comes from the same step, so no direction is
  sent with a stale sign. Whether that is enough needs the in-loop run.

## Other splits (2026-12-24)

The user judged the residual split above as working but weak, and asked for other ways. Numbers:
`scripts/split_numbers.py` → `data/snapshot_summary/split_numbers.txt` (datacenter A's message at B's
cap, from the bench's raw data).

**Why the residual split is weak.** For a value with signal-to-noise ratio q, a description with
today's error (half the datacenter's own noise) costs at least

    R = ½ log2(2 (1 + q)) = ½ + ½ log2(1 + q)

The second term is the information about the signal, the first the price of describing fresh noise.
Window 1004, bits per value of the matrix:

| part | values | bits today | signal information | bound |
|---|---:|---:|---:|---:|
| head (top 5% of the directions) | 6.1% | 0.082 | 0.024 | 0.054 |
| bulk | 93.9% | 1.191 | 0.064 | 0.534 |

No basis, predictor or dictionary from earlier steps lowers the half bit. Staying unbiased, the
bound for the bulk is ½ log2(1 + v/D) ≈ 0.84 bits per bulk value against 1.09 with the conditioned
coder: a better quantizer gives at most 23%. So a strong split sends the bulk at another time than
the head, and the head is the natural index: 0.07–0.09 bits, 13–15 times below today's message.

| way | dictionary | index | what is given up | test |
|---|---|---|---|---|
| 1 bulk before | snapshot after k of 32 microbatches | the head of the full batch | the last microbatches' bulk noise enters one step later (error feedback) | brief S2 |
| 2 bulk after | this step's bulk, sent during the next step | the head | a share f of the next step runs at weights without the other datacenter's bulk, then a correction to the exact update | brief S2 |
| 3 bulk as a tracked momentum | the receiver's copy of the sender's bulk momentum | sparse corrections; bound ½ log2(μ² + (1 − μ²)/ρ) = 0.07 bits at ρ 0.5 | Nesterov's fresh term in the bulk; slow tracking error | brief S3 |
| 4 the receiver's own gradient | none on the wire | coset index of the symbol | nothing (same decoded values); saves ½ log2((1 + q)² / (1 + 2q)) per value, 12–34% of the head index | brief S1 |
| 5 skew / symmetric | symmetric part of the square block | skew part and the rest | at most 11% here (the square block holds 22.6% of the values); weak where Newton-Schulz has not converged | brief S1 |

Ways 2 and 3 are bounded forms of the lateness the user rejected on 2026-12-22 (nothing is applied
late in way 2, but part of a step sees weights without the remote bulk).

**Tests prepared** (`BRIEF_split_tests.md`; nothing has run on the cluster):

- S1: `scripts/split_bench.py`, `scripts/summarize_split.py`: ways 4 and 5 on the existing traces. Its
  self-test already says something about way 5: the exact polar factor is blind to the symmetric part,
  but five Newton-Schulz steps are not (gain² 14 times below the skew part's on a well-conditioned
  spectrum), so that part could be coded more coarsely, not dropped.
- S2: `train/splitprobe.py` (`SPLITPROBE=first:count`), `tests/test_splitprobe.py`,
  `scripts/summarize_probe.py`: ways 1 and 2 inside training, from the checkpoints 500, 1,000, 1,500.
  Way 1 here uses real partial batches, so it also tests the forecast's assumption (noise of a partial
  batch = 32 / k × the batch's).
- S3: a brief for a new mode `MUON_SPECTRAL=nesthead:<frac>` and its control runs (way 3).

**Results of the split tests:** S1, S2, S3 and S4 done (below; S4 was added on 2026-12-25 and sits
after S3).

### S1: bench for ways 4 and 5 (2026-12-24)

Jobs 5708630 (smoke, 1:02) and 5708656 (full, 3:07), both on the debug partition, COMPLETED on the
first submission; 0.069 node-h. Every self-test passed on the GPU in all four processes of both jobs
(64 checks each, 0 failed). 122 parts and 488 (step, part) pairs per window, 518.1 M values per step;
the summarizer's three checks pass. Tables: `data/split_summary/tables.md`, raw CSVs in
`data/split_raw`.

**Way 4 (coset index against the receiver's own gradient): no saving.** Bits per value of the whole
matrix that coset coding takes off one direction's message, with 48 bits per wrong symbol and the
cheapest L per (part, bin, direction, step); plain / bucketed coder:

| window | message | head, bins 0–1 | head, bins 0–3 | all bins | wrong symbols per step (all bins) |
|---|---|---|---|---|---|
| 104 | 1.450 / 1.309 | 0.0004 / 0.0006 | 0.0007 / 0.0012 | 0.0009 / 0.0015 | 18,017 / 30,512 |
| 494 | 1.337 / 1.179 | 0.0003 / 0.0004 | 0.0004 / 0.0006 | 0.0004 / 0.0006 | 8,646 / 13,017 |
| 1004 | 1.271 / 1.099 | 0.00002 / 0.00002 | 0.00002 / 0.00002 | 0.00002 / 0.00002 | 1,328 / 1,104 |

The desk estimate was 0.010 (1004) to 0.032 bits (494) on the 5% head and 0.017 to 0.072 on the whole
message; the measured saving is 50 to 850 times smaller. Only rank 1 gains anything in its own bin
(0.13 bits of 2.1, 6%, at 104 and 494; 0.009 at 1004), and it holds 0.1% of the values. From the
5–10% bin down the cheapest choice is the plain message (L = 0) in 62–100% of the cells in the late
windows. The decoded values are today's by construction, so nothing else changes.

**Way 5 (skew / symmetric split): works only in N's own basis, which the two sides do not share.**
gain² = update error per unit of noise energy, symmetric part over skew part; shares over all bins:

| window | basis | sym / skew gain² (all bins) | in the bins from 1% to 50% | sym: values | sym: noise energy | sym: update error |
|---|---|---:|---|---:|---:|---:|
| 104 | own | 0.23 | 0.05–0.24 | 11.3% | 39.0% | 9.5% |
| 494 | own | 0.26 | 0.04–0.09 | 11.3% | 32.4% | 8.8% |
| 1004 | own | 0.25 | 0.03–0.07 | 11.3% | 33.6% | 9.3% |
| 104 | cur | 0.81 | 0.67–0.93 | 11.3% | 34.8% | 48.0% |
| 494 | cur | 0.89 | 0.82–0.99 | 11.3% | 30.0% | 38.1% |
| 1004 | cur | 0.81 | 0.81–1.03 | 11.3% | 30.8% | 35.2% |

- In N's own basis the symmetric part holds a third of the noise energy (three times its share of
  the values) but causes 9% of the update error: per unit of energy it moves the update 4 times less
  than the skew part over all bins, and 11–35 times less in the bins from 1% to 50% in the late
  windows. That is the expected "reduced, not vanishing" (the self-test's Newton-Schulz ratio is
  14). The ratio is weaker at both ends (late windows): 0.17–0.22 in the bottom half, 0.16–0.34 in the top 1%, and
  rank 1 at 1004 goes the other way (5.0).
- In the codec's shared basis `cur` the effect is nearly gone: 0.81–0.89 over all bins, and the
  symmetric part causes more than its energy share of the update error (35–48% against 30–35%).
  A codec that drops or coarsens the symmetric part in `cur` would therefore save little: the
  symmetry that matters is defined by N's singular vectors, and `cur` is not close enough to them.
- The update shares of the three parts do not add up to 1 (the update is not linear in the noise).

### S2: probe for ways 1 and 2 inside training (2026-12-24)

Jobs, all on the debug partition, all COMPLETED on the first submission: unit tests 5708903 (ALL
PASSED), smoke 5708960 (steps 1001–1003), then 8 measured steps each from 5566130's step 1000
(5709009), step 500 (5709024) and 5592285's step 1500 (5709055); 1.49 node-h. Tables:
`data/probe_summary/probe_tables.md`; CSVs in `data/probe_raw/<500|1000|1500>/`.

**P.0, the controls hold, so the numbers are valid.** On all 24 measured steps the control
reproduces training (loss difference ≤ 1e-6, gradient cos ≥ 0.99999), and the fit of the optimizer's
step has a residual of at most 0.036 / 0.031 / 0.030 (limit 0.05). Way 2 has 6 steps per run.

**P.1, a partial batch's noise is (K/k − 1) × the instance's noise.** Measured / assumed over all
values: 0.97–1.01 at step 500, 0.98–1.00 at 1000, 1.00 at 1500, for k = 16, 24, 28; no rank bin is
more than 8% off, and the deviations are mostly below 1. The microbatches of a rank are not
correlated, and the forecast's noise scaling stands.

**P.2, way 1: with a late snapshot the bulk needs no index.** "Bulk left / noise" is the variance the
index would have to carry in the bulk, in units of today's error:

| k of 32 | snapshot step ratio | bulk left / noise (500 / 1000 / 1500) | dictionary, bits (early) | index, head only, bits (late; plain / bucketed) |
|---|---:|---|---|---|
| 16 | 0.5 | 1.29 / 1.16 / 1.14 | 2.42 / 2.37 / 2.36 | 0.065–0.069 / 0.052–0.057 |
| 24 | 0.5 | 0.69 / 0.66 / 0.66 | 2.22 / 2.14 / 2.13 | 0.053–0.055 / 0.039–0.041 |
| 24 | 1 | 1.05 / 0.98 / 0.97 | 1.46 / 1.40 / 1.39 | 0.063–0.066 / 0.048–0.052 |
| 28 | 0.5 | 0.46 / 0.44 / 0.44 | 2.14 / 2.06 / 2.04 | 0.047–0.048 / 0.032–0.033 |
| 28 | 1 | 0.89 / 0.84 / 0.83 | 1.40 / 1.34 / 1.33 | 0.060–0.063 / 0.044–0.047 |

At k = 24 with the finer snapshot and at k = 28 with either one the bulk is below 1.00, so the late
message can be the head alone: 0.05–0.07 bits per value (forecast 0.07–0.09) against 1.28–1.36 for
today's one message. k = 24 at ratio 1 is at the limit (1.05 at step 500), and a half-batch snapshot
(k = 16) is not enough. The measured bits are 0.00–0.04 below the Gaussian model in every row, and
the decoded two-phase message has today's error (1.000–1.001).

**P.3 / P.4, way 2: the optimistic step barely changes the next gradient.** The provisional step is
far from the exact one (|O_prov − O| / |O| = 0.52–0.55, 98% of what one instance alone would give,
half a step in the weights), but the gradient taken there differs little:

| run | \|dG\| / \|G\| | \|dG\|² / noise | cos(dG, G) | e_O / d_noise at f = 0.05 | 0.1 | 0.25 | 1 | loss at provisional weights − control |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.060 | 0.048 | −0.82 | 0.006 | 0.012 | 0.029 | 0.116 | −0.0018 |
| 1000 | 0.061 | 0.037 | −0.84 | 0.005 | 0.009 | 0.022 | 0.089 | −0.0007 |
| 1500 | 0.056 | 0.028 | −0.82 | 0.005 | 0.009 | 0.021 | 0.083 | −0.0004 |

At the shares a link gives (f = 0.04 at 100 Gbit/s, 0.14–0.17 at 25 Gbit/s for 35B) the update error
is 0.5–2% of d_noise; B:1.4 + EF's one-step error is 1.34. Even a whole step at the provisional
weights (f = 1) stays at 0.08–0.12. dG is 82–84% anti-aligned with G (the curvature's response to
the extra shift) and sits in the head: |dG|² / noise is 0.04–0.08 there and 0.005–0.011 in the bulk.
The loss at the provisional weights is not above the control's.

What this does not show: both ways are measured open loop, one step at a time. Way 1 without a bulk
index changes the shape of the error (the last microbatches' bulk reaches the update only through
later steps), and way 2 repeated every step feeds its own correction back; the two-clock runs of
WORKLOG §31 showed that a 15-step closed loop can differ from an open-loop error. Either needs an
in-loop run before it counts.

### S3: way 3, Nesterov's fresh term in the head only (2026-12-24)

New mode `MUON_SPECTRAL=nesthead:<frac>` in `patches/optional/muon-spectral` (config: mode `ns` plus
the field `muon_spectral_nesthead`, default −1 = off; a new mode name would have broken the
`muon-boundary-layer` patch set). Unit test 5709005 (1 node, 1:39): 256 PASS, 0 FAIL; frac 1 = mode
`ns` bitwise, frac 0 = `nesterov=False` bitwise, momenta equal to plain Muon's.

Runs: 0.8B from the control 5566130's step-500 checkpoint with the control's command and
`MUON_SPECTRAL=nesthead:…` in place of `adapt:0:1`, debug partition, 2 nodes. All COMPLETED on the
first submission, no traceback, no skipped iteration; loss at step 501 equal to the control's in all
four.

| run | job | steps | elapsed | node-h |
|---|---|---|---:|---:|
| `nesthead:0.05` smoke | 5709012 | 501–515 | 8:18 | 0.28 |
| `nesthead:0` smoke | 5709056 | 501–515 | 7:58 | 0.27 |
| `nesthead:0.05` | 5709224 | 501–620 | 22:08 | 0.74 |
| `nesthead:0` | 5709274 | 501–620 | 21:04 | 0.70 |

With the unit test 2.01 node-h (brief's worst case 2.8). The 500-step runs were submitted afterwards
(5709457, 5709458; see the end of this section).

Paired lm-loss gap against 5566130 on the same batches (run − control; ± standard error with the
lag-1 correction; `scripts/nesthead_gaps.py` → `data/nesthead/gaps.md`, `gaps.csv`):

| steps | `nesthead:0.05` | steps above control | in control steps | `nesthead:0` | steps above control | in control steps |
|---|---:|---:|---:|---:|---:|---:|
| 502–515 | −0.0007 ± 0.0017 | 7 / 14 | −0.3 | +0.0020 ± 0.0013 | 13 / 14 | 1.0 |
| 516–560 | +0.0042 ± 0.0005 | 43 / 45 | 2.1 | +0.0078 ± 0.0004 | 45 / 45 | 3.9 |
| **561–620** | **+0.0043 ± 0.0003** | 60 / 60 | 2.8 | **+0.0064 ± 0.0004** | 60 / 60 | 4.1 |
| 561–590 | +0.0047 ± 0.0004 | 30 / 30 | 2.9 | +0.0067 ± 0.0003 | 30 / 30 | 4.1 |
| 591–620 | +0.0040 ± 0.0003 | 30 / 30 | 2.8 | +0.0060 ± 0.0006 | 30 / 30 | 4.3 |

"In control steps" = gap divided by the control's loss slope in that window (−0.0014 to −0.0021 per
step): how many steps the run is behind. Run-to-run level: the smoke and the 120-step run of the
same command differ by at most 8e-5 over 501–515. Gradient norm over 561–620: control 0.196,
`nesthead:0.05` 0.171, `nesthead:0` 0.120.

- **`nesthead:0.05`: the gap is not zero.** +0.0043 over 561–620, above the control on every one of
  the 60 steps and 14 standard errors (the run-to-run level of 8e-5 holds for the first 15 steps only;
  later it is larger, see the 500-step runs below). It is small (0.16% of the loss,
  2.8 control steps) and level from step ~520 on (+0.0042 over 516–560, +0.0047 and +0.0040 in the
  two halves of 561–620): a constant lag of about 3 steps, not a growing one.
- **`nesthead:0`: Nesterov matters here, by about 4 steps.** +0.0064 over 561–620, also level. The
  fresh term in the top 5% of the directions recovers a third of that (0.0020 ± 0.0003 of 0.0064);
  two thirds of what Nesterov gives comes from the fresh gradient in the bulk.
- Scale: over steps 901–1,000 the codec B:1.4 + EF is +0.0023 ± 0.0002 above the same control and
  the two-clock run I3 +0.0040 (WORKLOG §31). Those are other steps, so only the order of magnitude
  compares: way 3's control alone costs as much loss as I3's whole scheme, before any error of the
  tracked momentum is added.

By the brief's rule (gap ≈ 0 opens way 3, a clear gap closes it) the 120 steps were in between: the
gap is clear as a measurement and small as a cost, and 120 steps do not say whether the 3-step lag
stays, closes or widens by step 1,000. The user agreed to the 500-step runs on 2026-12-25.

**The 500-step runs (501 → 1,000; finished 2026-12-27).** Same command on the normal partition, 2
nodes: `nesthead:0.05` 5709457 (1:16:08), `nesthead:0` 5709458 (1:13:26); 4.99 node-h; submitted
2026-12-25 00:05, started 2026-12-27 01:26 / 01:31. Both COMPLETED on the first submission: 500
iteration lines, no traceback, no skipped or NaN iteration, loss at step 501 equal to the control's,
validation and checkpoint at step 1,000. Tables: `data/nesthead500/gaps.md`, `gaps.csv`.

| steps | `nesthead:0.05` | steps above control | in control steps | `nesthead:0` | steps above control | in control steps |
|---|---:|---:|---:|---:|---:|---:|
| 516–560 | +0.0046 ± 0.0005 | 45 / 45 | 2.3 | +0.0078 ± 0.0004 | 45 / 45 | 3.9 |
| 561–620 | +0.0043 ± 0.0004 | 59 / 60 | 2.8 | +0.0064 ± 0.0003 | 60 / 60 | 4.1 |
| 621–700 | +0.0027 ± 0.0003 | 78 / 80 | 2.3 | +0.0046 ± 0.0003 | 80 / 80 | 4.0 |
| 701–800 | +0.0019 ± 0.0001 | 96 / 100 | 2.5 | +0.0040 ± 0.0002 | 100 / 100 | 5.3 |
| 801–900 | +0.0012 ± 0.0002 | 86 / 100 | 1.9 | +0.0027 ± 0.0002 | 100 / 100 | 4.3 |
| **901–1,000** | **+0.0010 ± 0.0001** | 89 / 100 | 2.2 | **+0.0024 ± 0.0001** | 100 / 100 | 5.0 |

With the convention of WORKLOG §31's table (Newey-West s.e., lag 10): gap 901–1,000 +0.0010 ± 0.0001
and +0.0024 ± 0.0001; slope of the gap over 801–1,000 **−0.0004 ± 0.0002** and −0.0005 ± 0.0002 per
100 steps. Validation loss at step 1,000: control 2.431111, `nesthead:0.05` 2.431416 (**+0.0003**),
`nesthead:0` 2.432830 (**+0.0017**). Gradient norm over 901–1,000: 0.132, 0.116, 0.093.

- **The lag stays, the loss gap shrinks.** `nesthead:0.05` is 2–3 control steps behind in every window
  from 516 to 1,000, and `nesthead:0` 4–5 steps. The control's loss falls more slowly late in the run
  (−0.0016 per step over 561–620, −0.0005 over 901–1,000), so the same lag costs less loss: +0.0043
  becomes +0.0010, and +0.0064 becomes +0.0024. The gap does not grow in any window.
- **At step 1,000 the control of way 3 costs +0.0010 of training loss and +0.0003 of validation
  loss.** That is under half of what B:1.4 + EF costs on the same steps (+0.0023 ± 0.0002) and a
  quarter of I3 (+0.0040); I3's pass rule (gap ≤ +0.005, slope ≤ +0.001 per 100 steps) would be met.
  The comparison at 561–620 above (as much as I3's whole scheme) set the early gap against the
  others' late one and does not hold.
- **Nesterov is worth about 5 steps at step 1,000** (+0.0024, validation +0.0017), and the fresh term
  in the top 5% of the directions recovers 58% of it there (0.0014 ± 0.0001 of 0.0024; a third over
  561–620).
- **Run-to-run level.** The 120-step and the 500-step run of the same command agree within 5e-5 up
  to step 515, then drift apart: single steps differ by 0.0012 on average (largest 0.0040) for
  `nesthead:0.05` and by 0.0004 (0.0017) for `nesthead:0` over 561–620. The window means agree
  better: 561–620 within 0.0001 for both, 516–560 by 0.0003 for `nesthead:0.05` (+0.0042 and +0.0046
  in the two tables). So a window mean is reliable to about 0.0003, from two runs of each; the
  +0.0010 is three times that, the +0.0024 eight times. The control itself is one run.

By the brief's rule: the gap of `nesthead:0.05` is small and shrinking, not zero. This measures only
the optimizer control (Nesterov's fresh term kept in the head, the exact gradient everywhere). It
does not include any error of a tracked momentum in the bulk, which is what way 3 as a transport
would add. The table in "Reading of the split tests" below dropped way 3 on the +0.0043 of the first
120 steps; with +0.0010 at step 1,000 that reason is weaker, and the decision is open again for
whoever plans the next step.

The two runs' checkpoints at step 1,000 (8.2 GB each, under the run directories on capstor) are kept.

### S4: head-size control for way 2 (2026-12-25 / 26)

Question (brief S4): S2's provisional step shared the top 5% of the directions and the next gradient
barely moved. Is that because the head was shared?

Jobs, debug partition, 2 nodes, all COMPLETED on the first submission: h = 0 5709590 (10:33), h = 2
5717089 (10:35), h = 6 5717090 (10:32); 1.06 node-h. Each is S2's run from 5566130's step 1,000
(job 5709009, which is the h = 4 row) with `SPLITPROBE_HEAD_BINS=<h> SPLITPROBE_KS=28`, on the same
code snapshot. Tables: `data/probe_head_summary/probe_tables.md`; CSVs in `data/probe_raw/head<h>/`.

**The launcher change works.** The generated scripts hold `export SPLITPROBE_KS=28` and
`export SPLITPROBE_HEAD_BINS=<h>`, and the logs' setup lines show `KS (28,)` and `head = bins 0--1`,
`0-1`, `0-5`. For h = 0 the provisional step equals a step on the instance's own gradient on every
step (P.4 "against one instance alone" 1.000).

**P.0, the controls hold in all four runs.** The control reproduces training on all 8 steps (loss
difference ≤ 1e-6, gradient cos 0.99999); fit residual at most 0.0313–0.0315 (limit 0.05); 6 steps
with way 2 per run. The four jobs train the same steps: their training losses agree within 5e-5 and
the way-1 columns at k = 28 within 0.001.

**P.3 and P.4** (the "head" and "bulk" columns are always the top 5% and the rest, whatever was shared):

| h | shared before the step | bits per value | \|dG\| / \|G\| | \|dG\|² / noise: all | head | bulk | cos(dG, G) | e_O / d_noise, f = 0.25 | f = 1 | loss at prov. weights − control | \|O_prov − O\| / \|O\| | against one instance alone |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | nothing | 0 | 0.159 | **0.252** | 0.397 | 0.020 | −0.82 | 0.037 | **0.148** | −0.0011 | 0.564 | 1.000 |
| 2 | top 1% | 0.019 | 0.085 | **0.073** | 0.112 | 0.010 | −0.86 | 0.027 | **0.108** | −0.0009 | 0.563 | 0.997 |
| 4 | top 5% (S2) | 0.086 | 0.061 | **0.037** | 0.057 | 0.006 | −0.84 | 0.022 | **0.089** | −0.0007 | 0.551 | 0.977 |
| 6 | top 25% | 0.390 | 0.036 | **0.013** | 0.019 | 0.003 | −0.79 | 0.017 | **0.068** | −0.0004 | 0.495 | 0.877 |

Per step, \|dG\|² / noise is 0.18–0.35 (h = 0), 0.066–0.082 (2), 0.033–0.040 (4), 0.012–0.014 (6): the
ranges do not overlap, and the order holds on each of the 6 steps. e_O is linear in f in all four
(0.148 f, 0.108 f, 0.089 f, 0.068 f of d_noise).

- **The prediction holds: with nothing shared, dG is several times larger** (\|dG\|² 6.8 ×, \|dG\| 2.6 ×
  S2's). So the small dG of S2 does come from sharing the head. The first 1% of the directions
  (0.019 bits) takes away 71% of \|dG\|²; the top 5% take 85%, the top 25% take 95%.
- **It is the direction of the provisional step's error that counts, not its size.** The provisional
  step is about as far from the exact step in all of h = 0, 2, 4 (0.564, 0.563, 0.551 of \|O\|), while
  \|dG\|² falls by 6.8 ×. And in every run the response sits in the top 5% of the directions (0.40
  against 0.020 of the noise there at h = 0).
- **The next update moves less than dG does.** e_O / d_noise at f = 1 goes from 0.148 (nothing shared)
  to 0.089 (top 5%) and 0.068 (top 25%): a factor 1.7 for the index of 0.086 bits, 2.2 for 0.390
  bits. Even with nothing shared it is 9 × below the one-step error of B:1.4 + EF (1.34).
- The loss at the provisional weights is below the control's in all four runs, and more so the less
  is shared (−0.0011 to −0.0004). This extends the unexplained observation of S2; it scales with the
  part of the step that uses the instance's own gradient.

My reading, not tested: the brief's alternative ("if dG stays as small, the exchange before the step
is not needed for the matrices") does not apply as written, because dG does not stay small. In terms
of the update the exchange buys less than a factor 2, and the top 1% alone gets two thirds of that gain
(0.148 → 0.108) for a fifth of the bits. Whether 0.148 f is affordable cannot be read from one step:
dG is 79–86% anti-aligned with G in every run, so in a loop the error is systematic, not noise that
averages out.

What this does not show: one time point (step 1,000), 6 steps per head size, one step, open loop.
The bits per value are those of the brief's table (run from step 1,000, plain coder); with h = 0 the
head's 0.086 bits move into the message after the step, which raises f by about 7% at a given link.

## Reading of the split tests and the plan after them (2026-12-25, local machine)

Checked here: `summarize_probe.py` and `summarize_split.py`, run again on the committed raw CSVs,
give the cluster's tables exactly (one header line names another output folder). Bench, probe and
summarizers ran on the cluster as committed in ff11cd8, every job on its first submission. The job
logs are not in the repository, so the nesthead gaps were not recomputed here.

| way | measured | status |
|---|---|---|
| 1 bulk before | snapshot after 28 of 32 microbatches at half the final step: the bulk without an index has 0.53–0.54 of today's error, the late message is 0.047 bits (today 1.28–1.36). The dictionary is 2.04–2.14 bits and exists only in the last eighth of the forward-backward time | open: pays from 25 Gbit/s up |
| 2 bulk after | head 0.084–0.100 bits before the step, bulk 1.20–1.26 bits during the next one; update error (0.083–0.116) × f of d_noise | open: the strongest on a slow link |
| 3 tracked momentum | its optimizer control alone costs +0.0043 over 561–620 (2.8 control steps, level from step 520). Added 2026-12-27 from the 500-step runs: the lag stays at 2–3 steps and the cost falls to +0.0010 ± 0.0001 over 901–1,000 (validation +0.0003) | not pursued as a transport (decided on the +0.0043; see the end of section S3) |
| 4 coset index | saves 0.00002–0.0009 bits of 1.27–1.45 | closed |
| 5 skew / symmetric | per unit of noise energy the symmetric part causes 0.23–0.26 of the skew part's squared update error in N's own basis, 0.81–0.89 in the shared basis | closed for the codec |

**Why two desk estimates missed.**

- Way 4. The estimate (0.017–0.072 bits) was the saving of ideal binning over long blocks. A coset of
  one symbol saves only where the value spreads over many more quantizer steps than the receiver's
  uncertainty about it. Here the step is √12 × the noise, the two datacenters' noise difference has an
  rms of 0.58 steps, and the symbols carry 1.3–2.1 bits: they rarely leave the few cells a coset
  needs to stay decodable (the cheapest L is 6–32 where coding is used at all). Only rank 1 in the
  early windows has enough signal (6% of its own bits, 0.1% of the values). The bench's self-test had
  already put the break-even at a signal-to-noise ratio of 3.
- Way 5. N = μ²M + (1 − μ²)cG contains the fresh gradient, and in the bulk its noise decides N's
  singular vectors. The receiver knows that basis only after it has the message. In the basis both
  sides share, the symmetric part is no cheaper to get wrong (gain² ratio 0.81–0.89).

**Way 1 in plain terms.** P.1 makes the bulk's error without an index a formula. With the decoded
snapshot used as it is (no factor), one datacenter's bulk is off by

    2 (K / k − 1) + r²        in units of today's error (r = snapshot step / final step)

measured within 1% (`data/split_link.md`, L.1): 0.54 at k = 28, r = 0.5; 0.92 at k = 24, r = 0.5;
1.28 and more for every other tested pair. The probe's lower numbers (0.44, 0.66) use the best factor
per bin (0.79 at k = 28), which pulls the bulk towards zero; the plain decoder has no such bias and
still passes at r = 0.5. So "no bulk index" means: the bulk of both datacenters comes from the first k
microbatches (for the two replicas to stay identical, each side has to use the decoded value of its
own gradient too), and the last microbatches' bulk is not used in this step. With k = 28 the bulk's
noise is 27% above the exact gradient's, where today's codec adds 50% in every bin (one step, before
error feedback). The price is on the wire: 1.6 times today's whole message, in a window of 0.9 s
(k = 28) or 2.2 s (k = 24) at 35B.

**Way 2 in plain terms.** The update error is linear in f (within 6–13%): 0.116 f, 0.089 f, 0.083 f
of d_noise at steps 500, 1,000, 1,500 (today's codec: 1.34 in one step). The provisional weights are
half a step away from the exact ones, but in bulk directions, and the next gradient's response sits
in the head (|dG|² / noise 0.04–0.08 there, 0.005–0.011 in the bulk).

- My reading, not tested: the head is the part of the update the next gradient is sensitive to, so it
  is the part that has to be exchanged before the step. S2 cannot show it, because every run shared
  the same head. Brief S4 varies the head (nothing, top 1%, top 25%).
- An observation without an explanation yet: the loss at the provisional weights is below the
  control's in all three runs (−0.0018, −0.0007, −0.0004; around step 500 one step's progress is
  −0.0014 to −0.0021), and dG is 82–84% anti-aligned with G. With noise that is independent from step to step a noisier
  step should not lower the next loss. One candidate: an instance's gradient noise is correlated
  over consecutive steps (its data stream), so a step that leans on its own bulk helps its own next
  batch. The probe does not separate this from other causes.

**On a link** (`scripts/split_link.py` → `data/split_link.md`, L.3: 35B volumes, the bits of the run
from step 1,000, plain coder; seconds added per step and direction):

| Gbit/s | one message | way 1 (best k, r with no more bulk error than today) | way 2 | way 2: f | way 2: update error / d_noise | of which the exact Adam part |
|---:|---:|---|---:|---:|---:|---:|
| 5 | 12.81 | 16.97 (k = 24, 0.5; 12.82 of it dictionary that did not fit) | 4.38 | 0.83 | 0.075 | 3.78 |
| 10 | 6.40 | 7.40 (k = 24, 0.5; 5.32) | 2.19 | 0.42 | 0.037 | 1.89 |
| 25 | 2.56 | 1.66 (k = 24, 0.5; 0.83) | 0.88 | 0.17 | 0.015 | 0.76 |
| 40 | 1.60 | 0.52 (k = 24, 0.5; fits) | 0.55 | 0.10 | 0.009 | 0.47 |
| 100 | 0.64 | 0.21 (k = 28, 0.5; fits) | 0.22 | 0.04 | 0.004 | 0.19 |

- Way 2 leaves a third of today's added time at every capacity down to 4.2 Gbit/s, where the bulk
  (42 Gbit) no longer fits into one forward-backward time (10.1 s).
- Way 1 is worse than one message at 10 Gbit/s and below (the dictionary does not fit into its
  window) and equal to way 2 from 40 Gbit/s up.
- In both, 86% of what is left in the critical window is the exact Adam part. Without it way 2 would
  expose 3.0 Gbit per direction: 0.30 s at 10 Gbit/s, 21 times below today's 6.40 s.
- Not in this table: latency; the second orthogonalization per step that way 2 needs for the
  correction, and the change of weights in the middle of a step; the snapshot's coding time in way 1.
  f assumes the bulk transfer starts with the next step's first microbatch, which is conservative.

Both ways are still open-loop results (see "What this does not show" in S2).

## After S4, the 500-step runs and the adaptive-link campaign (2026-12-27, local machine)

Checked here: `summarize_probe.py` on `data/probe_raw/head0`, `head2`, `head6` and `1000` gives
`data/probe_head_summary` exactly. The window means of the 500-step gaps follow from
`data/nesthead500/gaps.csv`; the per-step losses in that file come from job logs that are not in the
repository.

**What S4 settles.** The prediction held: with nothing shared |dG|² is 6.8 times larger. What counts
is where the provisional step is wrong, not how far: it is equally far from the exact step with
nothing, the top 1% or the top 5% shared (0.55–0.56 of |O|). For the next update the head buys a
factor 1.7 (0.148 f → 0.089 f of d_noise), and the top 1% (0.019 bits) two thirds of that.

**The same conclusion as the campaign's, from another measurement.**
`analysis/2026-12-25-adaptive-link-codec` (another session, 25–27 December, runs in the loop; summary
`REPORT_adaptive_link.md`) found that the bulk and the Adam part may cross during the next step if
they are applied one step late (+0.004), and that the head may not be late at all (+0.077 one step
late). S4 is the open-loop picture of this: the next gradient responds to an error in the head
directions and hardly to one in the bulk. The campaign's schedule is way 2's schedule (head before
the step, bulk during the next step) with the bulk applied one step late instead of corrected. It
also settled the Adam part, item 3 of the plan of 2026-12-25: 1 bit per value costs nothing
measurable over 500 steps, and one step of lateness about +0.001 in its 100-step screens.

**The 500-step runs change a number the campaign relies on.** Its report (section 3.2) reads the
+0.004 of a bulk that is one step late as the price of heavy ball instead of Nesterov for the bulk,
"and nothing on the link can remove it", because `nesthead:0.05` (heavy ball for the bulk, on time,
no codec) cost the same +0.0043 over 561–620. The 500-step run shows that this price does not stay.
Gap in blocks of 40 steps:

| steps from | 501 | 541 | 581 | 621 | 661 | 701 | 741 | 781 | 821 | 861 | 901 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| heavy ball for the bulk, on time (`nesthead:0.05` 5709457, against the control) | +0.0028 | +0.0042 | +0.0044 | +0.0026 | +0.0028 | +0.0022 | +0.0017 | +0.0017 | +0.0012 | +0.0011 | +0.0013 |
| bulk one step late (G1-fast8 5718734, against the codec's reference; the campaign's THEORY §10.2) | +0.005 | +0.005 | +0.004 | +0.004 | +0.004 | +0.004 | +0.005 | +0.004 | +0.004 | +0.004 | +0.004 |

The two agree up to step 620 and differ by a factor 3 to 4 from step 800 on. If the two gaps are
comparable, about +0.003 of the late bulk's cost at step 900 is not the price of heavy ball, and a
bulk that is on time (way 1) or corrected within the step (way 2) could remove it. Limits: one run
each; different references (the uncompressed control, and B:1.4 + EF on a perfect link); the second
row has the codec and its error feedback in it; a window mean is reliable to about 0.0003.

**New from the probe's data: the head can go early too (way 1 for the head only).** The law
2 (K / k − 1) + r² holds in the head as in the bulk (`data/split_link.md`, L.4):

| snapshot | head sent early, bits per value | head left / today's error, no late message | for comparison: head of today's message, sent late |
|---|---:|---:|---:|
| after 28 of 32 microbatches, half the final step | 0.132–0.151 | 0.53 | 0.084–0.100 |
| after 24 of 32, half the final step | 0.136–0.153 | 0.88–0.91 | 0.084–0.100 |
| after 28 of 32, the final step | 0.087–0.102 | 1.28 | 0.084–0.100 |

The head's signal is 6 to 12 times one datacenter's noise there, so what the last four microbatches
add to it is noise-sized. At 35B the first row is 4.7 Gbit in the last 0.9 s of the forward-backward
phase. With the previous step's bulk and 1-bit Adam part (43.3 Gbit) ahead of it on the link, nothing
is left on the wire when the phase ends from 4.9 Gbit/s up. Against the campaign's two schedules:

| schedule | crosses before the step | added per step at 10 Gbit/s | weight sets | loss cost |
|---|---|---:|---|---|
| head first (campaign, G1-fast8) | the head of the full batch, 3.0 Gbit | 0.30 s | one | +0.004, level over 444 steps |
| own head (campaign, V6 / H2-fast8) | nothing | 0 | two | +0.012 and rising |
| head snapshot (this section) | nothing | 0 | one | not measured; the head is on time, from 7/8 of the batch |

The snapshot head is "on time" in the campaign's sense: this step's gradient at this step's weights,
the same decoded values in both datacenters. It is a desk result from open-loop data. In a run it
needs the partial-batch gradients at microbatch k inside the codec: a point where all ranks of a
datacenter have finished k microbatches, a projection on the head's basis and a small reduce-scatter
while the GPUs go on computing. The head of the last microbatches is not used, or goes into the
error feedback.

**Status of the five ways (replaces the column of 2026-12-25).**

| way | status |
|---|---|
| 1 bulk before | for the head alone: new candidate (above). For the whole bulk: unchanged, pays only from 25 Gbit/s up |
| 2 bulk after | its schedule is the campaign's design, with the bulk applied one step late (+0.004). The correction within the step has not run in a loop; it could gain at most that +0.004 and costs a second orthogonalization per step |
| 3 tracked momentum | its control costs +0.0010 at step 1,000, and the campaign's late bulk already gives up Nesterov's look-ahead in the bulk. What is left of way 3 is the rate: a tracked bulk momentum as the low-rate mode for links below one step's traffic per step |
| 4 coset index, 5 skew / symmetric | closed |

## Further steps

1. **Head snapshot in the loop (new; needs code in the codec's link emulator):** a 100-step screen
   from step 500 against the reference 5598743, as the campaign's screens: head from the first 28
   (and 24) microbatches at half the final step, the rest one step late. Passes if the gap is that of
   G1 (+0.004). Brief written 2026-12-27: `BRIEF_S5_head_snapshot.md` (a worker builds the mode and
   prepares five screens, D1–D5; the build costs at most 0.25 node-h, the pack of five screens 4.7
   node-h at most on debug, 0.9 per screen). Not started.
2. **Way 2's correction in the emulator** (the campaign's README lists it as open): head 5% before
   the step, f = 0.25, 0.5 and 1, against G1. Worth at most +0.004.
3. **Hand the 40-step comparison above to the campaign's session:** its statement that the link
   cannot remove the +0.004 rests on the first 120 steps.
4. **A low-rate mode from way 3** (tracked bulk momentum; bound 0.07 bits at half the momentum's
   noise): desk work first. The campaign has no mode that holds below one step's traffic per step
   except the two-clock codec (0.79 bits, +0.0040).
5. Dropped: the Adam part (done by the campaign), way 1 for the whole bulk in the loop, ways 4 and 5.
6. Unchanged: the conditioned coder's bits are counted by the paper programme's brief B3 (a).

## Files

- `scripts/link_model.py`, `scripts/qmodel.py` (entropy model; `python3 scripts/qmodel.py` checks it)
- `scripts/snapshot_bench.py`, `scripts/summarize_snapshot.py`, `BRIEF_snapshot_bench.md`
- `data/probe_summary/probe_tables.md` and `probe_pooled.csv` (S2 result), `data/probe_raw/` (99 CSVs),
  `data/probe_smoke_summary`
- `data/probe_head_summary/probe_tables.md` and `probe_pooled.csv` (S4 result; h4 = `data/probe_raw/1000`),
  `data/probe_raw/head0`, `head2`, `head6` (33 CSVs each)
- `scripts/nesthead_gaps.py` → `data/nesthead500/gaps.md`, `gaps.csv` (S3's 500-step runs) and
  `data/nesthead/gaps.md`, `gaps.csv` (S3 result; job logs in the repo's
  `logs/`, not committed)
- `data/split_summary/tables.md` and `pooled.csv` (S1 result), `data/split_raw` (36 CSVs, 24 MB),
  `data/split_smoke`, `data/split_smoke_summary`
- `scripts/snapshot_forecast.py` → `data/snapshot_summary/forecast.md`, `forecast.csv`
- `scripts/split_numbers.py` → `data/snapshot_summary/split_numbers.txt`
- `scripts/split_link.py` → `data/split_link.md`, `split_link.csv` (ways 1 and 2 on a link, from the probe's raw CSVs;
  L.4, added 2026-12-27: way 1 for the head only)
- `BRIEF_S5_head_snapshot.md` (the head-snapshot mode for the campaign's link emulator; not started)
- `scripts/split_bench.py`, `scripts/summarize_split.py`, `scripts/summarize_probe.py`, `BRIEF_split_tests.md`;
  outside this folder: `train/splitprobe.py`, `tests/test_splitprobe.py`
- `data/snapshot_summary/tables.md` and `pooled.csv` (bench result), `data/snapshot_raw` (36 CSVs, 14 MB),
  `data/snapshot_smoke`, `data/snapshot_smoke_summary`
- `data/link_model.md` (all tables), `bytes_per_step.csv`, `exposed_vs_capacity.csv`, `latency.csv`,
  `two_phase_bits.csv`, `two_phase_exposed.csv`
