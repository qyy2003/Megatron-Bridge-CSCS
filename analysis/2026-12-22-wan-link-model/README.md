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

## Bench on the existing traces (written, not run)

`scripts/snapshot_bench.py` tests the entropy model on real gradients without a new trace: the two
datacenters' gradients of one step are two halves of one batch, so the mean gradient is coded once
directly and once against one half as the snapshot (k = 16 of 32). `scripts/summarize_snapshot.py`
compares the measured bits with `scripts/qmodel.py`. Commands, checks and the model's forecast are in
`BRIEF_snapshot_bench.md`. Tested on the local machine on CPU only (self-tests and a synthetic
pipeline); it has not run on a GPU or on a trace.

**Bench result:** pending (cluster job).

## Further steps (not started)

1. Record partial gradients (after 24 and 28 of 32 micro-batches) in a short trace window.
2. In-loop emulation of the no-index variant with error feedback against B:1.4+EF.

## Files

- `scripts/link_model.py`, `scripts/qmodel.py` (entropy model; `python3 scripts/qmodel.py` checks it)
- `scripts/snapshot_bench.py`, `scripts/summarize_snapshot.py`, `BRIEF_snapshot_bench.md`
- `data/link_model.md` (all tables), `bytes_per_step.csv`, `exposed_vs_capacity.csv`, `latency.csv`,
  `two_phase_bits.csv`, `two_phase_exposed.csv`
