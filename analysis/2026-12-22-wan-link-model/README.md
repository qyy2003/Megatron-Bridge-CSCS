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

## Further steps (not started)

1. Record partial gradients (after 24 and 28 of 32 micro-batches) in a short trace window.
2. In-loop emulation of the no-index variant with error feedback against B:1.4+EF.

## Files

- `scripts/link_model.py`, `scripts/qmodel.py` (entropy model; `python3 scripts/qmodel.py` checks it)
- `scripts/snapshot_bench.py`, `scripts/summarize_snapshot.py`, `BRIEF_snapshot_bench.md`
- `data/snapshot_summary/tables.md` and `pooled.csv` (bench result), `data/snapshot_raw` (36 CSVs, 14 MB),
  `data/snapshot_smoke`, `data/snapshot_smoke_summary`
- `data/link_model.md` (all tables), `bytes_per_step.csv`, `exposed_vs_capacity.csv`, `latency.csv`,
  `two_phase_bits.csv`, `two_phase_exposed.csv`
