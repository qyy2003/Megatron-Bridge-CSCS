# Brief S5: the head from a snapshot of the first k microbatches (2026-12-27)

Brief of the WAN-link-model thread (`analysis/2026-12-22-wan-link-model`, WORKLOG §30). It adds one mode to
the link emulator of the adaptive-link campaign (`analysis/2026-12-25-adaptive-link-codec`), which another
session leads. You are a worker without either session's memory. Everything you need is in the repository.
Read first, in this order:

1. `CLAUDE.md` (project rules; they bind you).
2. `analysis/2026-12-22-wan-link-model/README.md`, section "After S4, the 500-step runs and the adaptive-link
   campaign" (why this brief exists), and `data/split_link.md`, table L.4 (the desk numbers).
3. `analysis/2026-12-25-adaptive-link-codec/REPORT_adaptive_link.md`, sections 1, 2, 3.2, 3.3 and 3.7 (what
   the emulator has measured and how a gap is defined), and `BRIEF_L9_own_head.md` (the closest earlier
   build: a head that comes from another source than the coded message).
4. The code you will change: `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` (the codec module
   `xdc_codec.py` as a patch: `on_grad_sync`, `_encode_link`, `_head_piece`, and the docstring paragraphs on
   `per:<k>`, `lag:<d>` and `ownhead:<d>`), `launch.sh` (the `XDC_CODEC_LINK*` knobs, their validation and
   run-name tags), `train/pretrain.py` (`--xdc-codec*`, and how the probes wrap `forward_step`),
   `tests/test_xdc_codec.py` (the newest sections), and the campaign's `scripts/launch_l3.sh`,
   `scripts/pack_screens.sh` (`PACK_debug_jobs.md`) and `scripts/screen_line.py`.
5. `WORKLOG.md`, the sections "49. Brief L7" and "52. Brief L9", for the exact commands of a unit-test job
   and of a source snapshot. Search the file with `grep -n`; do not read it whole (its section numbers are
   not unique).

Other sessions may have uncommitted changes in the same patch file. Look at `git status` and at the patch's
header before you edit, and build on what is there.

## Why

The campaign's result (0.8B, steps 501–600, gap to the reference 5598743): the bulk of the gradient may be
applied one step late (+0.004, level over 444 steps), the head (top 5% of the directions) may not (+0.077).
So the head is the one message that still has to cross after the last backward, 3.0 Gbit per step at 35B.
The campaign's way around it is the datacenter's own head, which needs two weight sets and costs +0.012,
rising.

The split probe of this folder measured another way (open loop, steps 500, 1,000 and 1,500): a datacenter's
gradient after the first k of its K microbatches differs from its full-batch gradient by noise of
(K / k − 1) times its own noise, in the head as in the bulk. With the snapshot quantized at r times the
codec's step, the head it gives is off by

    2 (K / k − 1) + r²        in units of the error today's codec is allowed (the cap)

which is 0.53 for k / K = 7/8, r = 0.5. The head's signal is 6 to 12 times one datacenter's noise there. The
snapshot exists before the last backward ends, so it can cross during the last microbatches. It is this
step's gradient at this step's weights: on time in the campaign's sense, from 7/8 of the batch. Both
datacenters use the same decoded values, so there is one weight set.

None of this has run in a loop. This brief builds the mode and prepares five screens.

## Predictions (written before any run)

- P1: head from the snapshot at 7/8, r = 0.5, bulk on time: gap to the reference within ±0.002 of zero.
- P2: the same with the bulk one step late: the gap of `lag:1` alone (G1: +0.0041 ± 0.0003), within ±0.002.
- P3: the gap grows with 2 (K / k − 1) + r² but slowly: 3/4 at r = 0.5 (0.92) and 7/8 at r = 1 (1.29) are
  not distinguishable from P2; 1/2 at r = 0.5 (2.25) is at most +0.005 above it.

If P1 fails, the open-loop error does not describe what a partial head does in the loop, and the mode is
closed.

## What to build

One knob for scheme B with error feedback (spelling suggested, yours to change):

`XDC_CODEC_SNAP=<phi>:<r>` with `XDC_CODEC_LINK=<h>:acc:per:1` or `<h>:acc:lag:<d>`.

phi = k / K, the share of the step's microbatches in the snapshot (0 < phi ≤ 1); r = snapshot step over the
codec's step. K is the number of microbatches per rank of that step (32 on 2 nodes, 8 on 8 nodes; a batch
schedule can change it). k = phi × K must be an integer on every coded step; if not, stop with a clear
message.

**The snapshot.** After the backward of microbatch k, every rank's gradient buffer holds its sum over the
first k microbatches. From these, form what `on_grad_sync` would see if the step ended there: the same
reduce-scatter inside the instance, the same scaling, on a copy, and times K / k. Call the result e (same
shape and units as the shard's own gradient A). The training gradient must not change: the buffers go on
accumulating, and the reduce-scatter at the end of the step is the usual one. Where the hook goes (a wrapper
around `forward_step` in `train/pretrain.py` that counts the step's microbatches, or the schedule loop in
the patch) is your choice; it must not fire in validation. Say what you did and what it costs in memory.

**The message.** For every coded Muon matrix, with X = A + eps as today and X_k = e + eps (eps = the residual
as it stands before this exchange; it is known when the snapshot is taken):

- everything outside the head piece: today's message, unchanged (same steps, dither, symbols, bits);
- the head piece (the set of `_head_piece`: coefficients with rank bin ≤ hb in the codec's basis of this
  step, hb from `<h>`): the coefficients of X_k in those bins, quantized with subtractive dither at
  step r × s_b, where s_b is the codec's step rule for the bin with rms(X_k) in place of rms(X) (the cap
  √12 ν_b comes from the previous exchange and is unchanged). The dither stream must differ from the
  message's own;
- eps becomes X − (the message as sent), as today. So what the last microbatches add to the head goes into
  the error feedback;
- with `lag:<d>` the head piece is on time and the rest d steps late, as today. `per:1` is the perfect link.

Everything else stays as it is: the basis, the bins, the noise estimates (they use both decoded messages as
sent), the all-reduce, one weight set. Not with `ownhead`, `own`, gap head, catch-up, hold or the two clocks.

**Bits and diagnostics.** Count the snapshot's head symbols with the codec's coder and log them apart from
the rest (a column such as `bits_snap`), so that "crosses early" and "crosses late" can be read off. If it
costs less than an hour: per part, |head piece as sent − H(X)|² over the cap's energy in the head bins; it
should reproduce 2 (K / k − 1) + r².

Without the knob everything must stay bitwise unchanged.

## Unit test

A new section in `tests/test_xdc_codec.py`; one debug job (1 node, 5 min, both test files, submitted as
WORKLOG §49 shows; at most three submissions):

- a toy with known gradients per microbatch: e equals K / k times the instance's reduced sum of the first
  k, to fp32 rounding, and the gradient training applies is bitwise the one without the knob at `per:1`
  outside the head piece;
- phi = 1, r = 1: the message equals today's to bf16 rounding (bitwise if you reuse the message's dither
  stream for this case; say which);
- 0 < phi < 1: outside the head piece the message is bitwise today's; the head piece equals the dequantized
  snapshot head against an independently kept copy; eps = X − message; over a run Σ messages + final eps
  = Σ A to rounding;
- with `lag:1` and `lag:2`: the head piece applied at step n is step n's snapshot head, the rest is step
  n − d's;
- both instances' weights and momenta are bitwise identical after several steps; uncoded and Adam
  parameters are untouched;
- K changing between two steps is followed; a phi with non-integer k stops the run;
- all earlier sections pass; `per:1` and `lag:1` without the knob are bitwise as before.

The debug QOS allows 2 submitted / 1 running job per user: retry every 60 s on
`QOSMaxSubmitJobPerUserLimit` or "Job violates accounting/QOS policy". Do not cancel or change anyone's jobs.

## Runs: screens only, not submitted by you

A new launcher `analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh`, in the frame of the campaign's
`launch_l3.sh` (0.8B, 2 nodes, two datacenters, from the control 5566130's step-500 checkpoint, B:1.4 + EF,
`XDC_CODEC_BINS_EVERY=5`, requeue off, no resubmission; modes `<id>-screen` and `<id>-fast8`). Do not change
the campaign's launchers.

| id | link | snapshot | 2 (K / k − 1) + r² | asks |
|---|---|---|---:|---|
| D1 | `5:acc:per:1` | 0.875:0.5 | 0.54 | P1: the snapshot head alone |
| D2 | `5:acc:lag:1` | 0.875:0.5 | 0.54 | P2: nothing after the last backward |
| D3 | `5:acc:lag:1` | 0.75:0.5 | 0.92 | P3 |
| D4 | `5:acc:lag:1` | 0.875:1 | 1.29 | P3, at 0.09 instead of 0.13 bits for the head |
| D5 | `5:acc:lag:1` | 0.5:0.5 | 2.25 | P3: where it starts to cost |

One source snapshot after your change. Check the five with
`SUBMIT=0 SRC_SNAPSHOT=<it> analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh <id>-screen` and D2 also
with `D2-fast8` (8 nodes: K = 8, so 0.875 is k = 7): nodes, time, `train_iters`, the checkpoint, the knobs in
the printed arguments, no W&B key. Then a dry run of the pack and stop:

    A=analysis/2026-12-25-adaptive-link-codec; W=analysis/2026-12-22-wan-link-model
    $A/scripts/pack_screens.sh --dry-run --snapshot <it> --launcher $W/scripts/launch_s5.sh \
        --suffix -screen --out $W/data/screens_snap.md D1 D2 D3 D4 D5

(check the tool's header for the exact options). `scripts/screen_line.py` must produce its table line for
these runs; if it needs a change for the new column, make it without changing its output for existing runs.
The pack (10 nodes, 28 min, 4.7 node-h at most) is submitted by whoever takes the next step, not by you.

## Budget, records, hand-back

Unit test at most 0.25 node-h in total; nothing else on the cluster.

Records: a new file `analysis/2026-12-22-wan-link-model/S5_head_snapshot.md` (what the mode does exactly:
where the snapshot is taken, the reduce-scatter, the step rule, the dither stream, the first coded steps,
memory; the unit-test job; the source snapshot; the `SUBMIT=0` checks), one entry in the patch's own header,
the knob's lines in `launch.sh`, and a new section at the very end of `WORKLOG.md` (re-read its end first). Do not edit the campaign's `README.md`, `THEORY_link.md`,
`REPORT_adaptive_link.md` or its briefs, nor this folder's `README.md`.

No commit, no push. The W&B key lives only in `config.sh`: never print it or write it into any file. Change
the submodules only through the patch files. Static checks (`bash -n`, `python -m py_compile`) and
`SUBMIT=0` before any submission.

If something blocks the build (for example the buffers cannot be read after microbatch k without changing
the step's own reduce-scatter, or the overlap options of the gradient sync are on), stop and hand back what
blocks it; do not work around it by changing what is measured.

Hand back: what changed (paths), the exact semantics, the unit-test job id and result, the source snapshot's
name, the ids checked, deviations from this brief, and what you could not verify.
