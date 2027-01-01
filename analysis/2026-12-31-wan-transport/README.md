# Brief T: real byte streams for the cross-datacenter exchange (2026-12-31)

Brief: `analysis/2026-12-31-two-paper-split/BRIEF_T_transport.md`. WORKLOG §84. Debug partition only.

**What this is and is not.** The coded Muon matrices now cross between the two datacenters as packed bytes over
TCP, are decoded on the other side, and the link can be limited in user space. Daint has one fabric and no
wide-area link: every number here is a real implementation on an emulated link. The delay is added in the
sender, so TCP's own round-trip time stays Daint's (40–60 µs); nothing here shows TCP on a long path with loss.

## 1. State

| stage | check | result |
|---|---|---|
| T0 sockets between compute nodes | connections allowed, numbers reported | **passed** (section 2) |
| T1 bytes on the wire, same arithmetic | unit tests; 15-step smoke on against off | **passed**: bitwise in the unit test and in-job; losses within the measured repeat difference (section 4) |
| T2 two classes with deadlines | 15-step smoke; 8-node run against G1-fast8 5718734 | **passed**: smoke bitwise in-job; 8-node run within ±0.0004 per 100 steps (section 5) |
| T3 limited link | shaper unit test; 15-step smoke with busy time = bytes / capacity within 5% | **passed**: 1.021–1.026 (section 6) |
| T4 measurement | step time against ρ, three policies | **done**; the expectations hold at ρ ≈ 10 and 2.5 for head first and fail elsewhere (section 7) |
| T5 Adam part, head snapshot | – | not started |

## 2. T0: sockets between compute nodes (job 5770785)

Two tasks on two nodes inside the training container (`scripts/t0_sockets.{py,sbatch}`, result in
`data/t0-5770785/t0_result.json`). TCP connections between compute nodes are allowed on every interface.

| interface | speed, MTU | round trip of 64 bytes, median (p99) | one stream, Gbit/s (up / down) | four streams, Gbit/s |
|---|---|---|---|---|
| `hsn0` | 200 Gbit/s, 9000 | 58 µs (66) | 30.6 / 22.9 | 104 / 105 |
| `hsn1` | 200 Gbit/s, 9000 | 50 µs (58) | 29.9 / 30.4 | 111 / 96 |
| `hsn2` | 200 Gbit/s, 9000 | 51 µs (60) | 30.2 / 30.6 | 118 / 119 |
| `hsn3` | 200 Gbit/s, 9000 | 39 µs (48) | 31.4 / 30.5 | 115 / 121 |
| `nmn0` (management) | 1 Gbit/s, 1500 | 86 µs (94) | 0.95 / 0.95 | 0.95 / 0.95 |

The transport uses `hsn0` (the high-speed network). One stream per rank pair carries a step's traffic of one
rank (about 80 MB at 2 nodes) in under 0.1 s, so the unlimited link is not a bottleneck.

## 3. What was built

All code is in the worktree `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-worktree` (detached at fa10766), as
patch files; the main tree has only this folder and WORKLOG §84. Build scripts: `tmp-work/t-scripts/`
(`edit_codec.py`, `edit_launch_pretrain.py`, `edit_tests.py`, `build_patch.sh`), products `tmp-work/t-build/`.

| file (worktree) | change |
|---|---|
| `patches/optional/xdc-codec/megatron-lm/0004-xdc-wire.patch` (new) | module `megatron/core/optimizer/xdc_wire.py`: packing, frames, connection, limited link |
| `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` | `xdc_codec.py`: option `wire` (docstring section "Wire"). 7 lines of the old module changed, each behind the option |
| `train/pretrain.py` | `--xdc-codec-wire {0,1,2}`, `--xdc-codec-wire-schedule <file>` |
| `launch.sh` | `XDC_CODEC_WIRE` (0 / 1 / 2), `XDC_CODEC_WIRE_SCHEDULE`; run-name tag `-wire[2][-ws<sha8>]` |
| `tests/test_xdc_wire.py` (new) | CPU tests: packing, frames, limited link |
| `tests/test_xdc_codec.py` | section `wire-glue`; `XDC_TEST_ONLY=<sections>` |

In this folder: `scripts/launch_t.sh` (launcher, debug only), `scripts/t_queue.sh` (one job at a time),
`scripts/t_summary.py` (wire table, loss comparison), `scripts/make_schedule.py`, `scripts/bin/sbatch`
(excludes nid006554).

**The exchange with `XDC_CODEC_WIRE=1`** (scheme B, with no link option or with `5:acc:lag:1`):

1. *Sender.* Per coded part, the quantizer symbols are packed per rank bin at a fixed width: per (part, bin)
   the lowest symbol (int32) and the width (uint8), then the symbols minus the lowest as fields of that width.
   Side information the receiver cannot derive: the 8 step sizes per part (fp32). No entropy coder.
2. *Transport.* One TCP connection per rank pair (rank r of datacenter A with rank r of B), addresses exchanged
   once through the existing process group. Frames in two classes, HEAD and BULK, are cut into chunks; a
   waiting HEAD chunk goes before the next BULK chunk. One sender and one receiver thread per rank handle CPU
   byte buffers only.
3. *Receiver.* It rebuilds the partner's decoded message from the bytes and shared state: its own copy of the
   basis, the partner's step sizes from the frame, the dither regenerated from its seed. It then forms the
   value the partner put in its buffer, reduces it with its own as the all-reduce would, and writes the result
   into its buffer.
4. *No link option (everything before the step):* all bins travel in the HEAD class; the main thread blocks
   until its frame is written and the partner's has arrived.
5. *`5:acc:lag:1` (head first):* HEAD = this step's symbols of the top 5% (rank bins 0–3), blocking as above.
   BULK = the other bins, handed to the sender thread when coded, received in the background, and needed at the
   next step's first exchange call; the main thread waits there if they have not arrived.

**Three things a reader should know.**

- *Megatron's all-reduce still runs on the buffer.* It carries the values that are not coded (they share the
  buffer). For the coded matrices both sides have already written the same reduced value, so the all-reduce
  returns it unchanged and carries no information about them. Its time is still in every step time.
- *The shared-state update moved.* With a late bulk, the codec's state update of step n (basis, caps, gains)
  needs the partner's bulk of step n. It therefore runs at step n + 1's first exchange call, before that
  step's encode, not right after step n's optimizer step. Inputs and seeds are the same, so the numbers are
  the emulator's. The same GPU work per step, at a different point of the step.
- *Diagnostics still use the fabric.* The exact sum of the own gradients (all error columns against G) and the
  checksum comparisons are all-reduces a real system would not have. They are in every step time below.

`XDC_CODEC_WIRE=2` adds, every step, the emulator's all-reduces on copies and counts the elements that differ
bitwise from what the wire formed (column `mism` of `xdc_wire_r<rank>.csv`).

## 4. T1: bytes on the wire, same arithmetic

**Unit tests.** CPU (`tests/test_xdc_wire.py`, login node): 14 of 14 pass. GPU, two processes
(`tests/test_xdc_codec.py`):

| job | what | result |
|---|---|---|
| 5770810 | whole suite, parts 1 and 2 | every existing section passes with the edited module; wire off = main's module bitwise. The new section stopped on a bug of the test |
| 5770825 | new section only | wire = emulator bitwise; 4 checks failed on a wrong expectation of the test |
| 5770840, 5770876 | new section only | **ALL PASSED** (70 checks per rank) |

The new section checks, for B:1.4 + EF and for `5:acc:lag:1`, 9 steps each: option off equals main's module
(decoded sums, momenta, weights, 48 CSV rows, buffer values and residuals); option on equals the emulator
(decoded sums, momenta, weights at every step, every CSV column but timings); with `wire=2`, 0 elements differ
from the all-reduces. The unit harness reduces with SUM; training reduces with AVG, which the first smoke
(5770846) found. AVG is covered by the in-job comparison of the smokes below, not by a unit test.

**Smokes** (15 steps, 2 nodes, from step 500, source snapshot src-d4a2e6474734, code p-634bf9e93ca3):

| job | run | result |
|---|---|---|
| 5770846 | wire + comparison | failed at the first coded step: reduce op AVG not handled. Fixed |
| 5770924 | wire + comparison (`P1c`) | completed. **0 elements differ from the all-reduce in all 14 coded steps on 8 ranks**; 0 non-finite decodes; momentum and basis flags 0 |
| 5770947 | emulator (`P1`) | completed |
| 5771028 | emulator again (`P1`, own run name) | completed |

Printed losses, steps 501–515:

| pair | identical | largest difference | mean difference |
|---|---|---|---|
| wire 5770924 − emulator 5770947 | step 501 | 2.0e-4 | +3.8e-5 |
| wire 5770924 − emulator 5771028 | step 501 | 5.8e-4 | +2.3e-5 |
| emulator 5770947 − emulator 5771028 (repeat difference) | steps 501, 503 | 6.0e-4 | −1.5e-5 |

**Check: passed, within the repeat difference, not to every printed digit.** The brief expected equality to
every printed digit. Two jobs of the same emulator code already differ from step 502 on (the step after the
exact warm-up step), by up to 6.0e-4. The wire run's difference from the emulator is smaller than that. The
evidence that the arithmetic is unchanged is the in-job comparison: on the same data, what the wire formed
equals the all-reduce bitwise in every step.

Wire against entropy count: 313 MB per direction and step = **4.83 wire bits per value against 1.44
entropy-counted**. Fixed width per bin costs 3.4 times the entropy count, because one outlier sets a bin's
width. Per step and rank: packing 0.6–0.7 s, decoding 0.13 s, blocked for the head 0.07 s (written) + 0.03 s
(partner's). Step time 9.91 s against the emulator's 9.30 s (2 nodes, with the comparison all-reduces).

## 5. T2: two classes with deadlines

**Smokes** (same frame, `5:acc:lag:1`):

| job | run | result |
|---|---|---|
| 5770975 | wire + comparison (`P2c`) | completed. **0 elements differ in all 14 coded steps** (buffer mean, pure messages' mean, step sizes); 0 non-finite; flags 0 |
| 5770991 | emulator (`P2`) | completed |

Losses, wire − emulator: identical at 501, largest difference 1.45e-4, mean +1.5e-5: inside the repeat
difference of section 4. Per direction and step: head 20 MB, bulk 220 MB (head share of the wire bits 8.3%;
3.72 wire bits per value, 1.46 entropy-counted). Head blocked 0.007 s + 0.013 s. The late bulk had always
arrived when it was needed (waited 0.000 s).

**8-node run against G1-fast8 5718734** (job 5771081, `P2w-fast8`, wire without the comparison, 8 nodes × 0:28):
completed, steps 501–804.

| steps | loss, wire 5771081 − emulator 5718734 (mean over the block) |
|---|---|
| 501–600 | −0.00009 |
| 601–700 | −0.00001 |
| 701–800 | −0.00007 |

**Check: passed** (limit ±0.0004 per 100 steps). Momentum and basis flags 0 on all 32 ranks, 0 non-finite
decodes. The largest single-step difference is 2.8e-3.

Cost of the real exchange on an unlimited link (8 nodes, medians from step 601):

| | wire 5771081 | emulator 5718734 |
|---|---|---|
| step time | 2.92–2.94 s (3.42 s over 510–600) | 2.73 s |
| steps reached in 0:28 | 804 | 946 |
| wire bits per step and direction | 1.84e9 (3.55 per value) | – |
| entropy-counted bits per value | 1.45 | 1.45 |
| blocked for the head | 0.002 s written + 0.006 s partner's | – |
| blocked for the late bulk | 0.000 s | – |

The wire run is about 7% slower per step than the emulator. The time is in packing and decoding on the GPU,
not in waiting: the blocked times are milliseconds. Why 510–600 ran at 3.42 s was not looked into.

## 6. T3: limited link

The limited link is in the sender (`xdc_wire.Shaper`): a token bucket of one chunk for the capacity, a delay
line for the one-way delay, and outage windows, set per training step by a schedule file
(`XDC_CODEC_WIRE_SCHEDULE`). The capacity is given for the datacenter pair per direction and is split between
the rank pairs in proportion to each rank's coded values. A chunk of n bytes at capacity C occupies the link
for n / C seconds and is written to the socket when its last byte has left, plus the delay. With no schedule
the link is unlimited and nothing of this runs.

Unit test (CPU, loopback, in `tests/test_xdc_wire.py`): 400 kB at 0.5 MB/s takes 0.811 s against 0.802 s
bytes / capacity, logged busy time 0.811 s (both within 5%); a head of 50 kB queued during a bulk arrives
0.10 s later; 200 ms of delay adds 0.20 s; an outage of 0.4 s adds 0.40 s.

**Smoke** (job 5771197, `P2w` with `data/schedules/t3_smoke.json`, 2 nodes, 15 steps): unlimited to step 503,
then 386 Mbit/s per direction, at which a step's traffic (1.92e9 bits) takes 5.0 s of a step of about 10 s.

| quantity, steps 505–514 | measured | expected |
|---|---|---|
| busy time / (bytes / capacity), per rank | 1.021 to 1.026 on the 8 ranks | 1 (within 5%) |
| busy time per step | 5.5 s | 5.0 s + 2% |
| blocked for the head (written) | 0.46 s | 20 MB at 386 Mbit/s = 0.41 s |
| blocked for the late bulk | 0.000 s | 0 (the bulk has the rest of the step) |
| loss − emulator smoke 5770991 | at most 2.4e-4 | inside the repeat difference (6.0e-4) |

**Check: passed.** Flags 0. The 2% above bytes / capacity is the sleep overshoot per chunk (the link is held a
little longer than the chunk needs). This job was slow as a whole (40 s per step at 502–503, still on the
unlimited link, then 18 → 10.4 s over 504–514), so its step times say nothing about the link.

## 7. T4: step time against link capacity

ρ = capacity × T0 / wire bits per step and direction. T0 is the median step time of the same job's unlimited
block and the wire bits are those logged in the block, so the ρ below are measured, not the nominal ones of the
schedule files (`data/schedules/t4_p*.json`, written from T2's numbers). One 8-node debug job per policy, the
link swept inside the job. **ρ counts the Muon matrices only: the Adam part (254M of 773M values) and all
uncoded values still cross in Megatron's all-reduce on the fabric.** Tables: `scripts/t_summary.py wire <run
dir> --blocks …`; the first step of each block is left out.

### 7.1 Policy 1: everything before the step (job 5771251, B:1.4 + EF, no link option)

Unlimited block (steps 511–545): step 2.816 s; 2.49e9 wire bits per step and direction (4.81 per value, 1.43
entropy-counted).

| steps | ρ | step time (median) | slowdown | expected 1 / ρ | blocked for the head, written / partner's | wire / entropy bits per value |
|---|---|---|---|---|---|---|
| 511–545 | unlimited | 2.816 s | – | – | 0.027 / 0.013 s | 4.81 / 1.43 |
| 547–590 | 9.32 | 3.194 s | **+13.4%** | +10.7% | 0.355 / 0.008 s | 4.76 / 1.43 |
| 592–635 | 2.33 | 4.390 s | **+55.9%** | +42.9% | 1.323 / 0.030 s | 4.75 / 1.42 |
| 637–680 | 1.035 | 6.449 s | **+129.0%** | +96.6% | 2.970 / 0.068 s | 4.71 / 1.42 |
| 682–725 | 0.603 | 9.080 s | **+222.4%** | +165.8% | 5.094 / 0.118 s | 4.70 / 1.42 |
| 727–741 | unlimited | 2.866 s | +1.8% | – | 0.024 / 0.011 s | 4.69 / 1.42 |

There is no late part, so the "blocked for the late bulk" column is 0 throughout. Loss − emulator REF-fast8
5715147: −0.00004 (501–600), +0.00000 (601–700), −0.00035 (701–742, 42 steps only); flags 0.

**Against the expectation (slowdown ≈ 1 / ρ): not met. The slowdown is 1.25 to 1.34 times 1 / ρ.** What else is
on the critical path, from the per-rank rows of the ρ = 0.60 block:

- *The exchange runs once per bucket group, 4 to 5 times per step.* Each call waits for its slowest rank
  pair, and the all-reduce after it makes every rank wait too. The waits of the calls add up: the exchange
  calls take 6.2 s more than on the unlimited link, while bits / capacity is 4.67 s.
- *The capacity is split between the rank pairs by coded values, but wire bits per value differ by rank*
  (4.2 to 5.1). The slowest pair needs 5.02 s for its bytes, the mean pair 4.65 s.
- The link is held 1–2% longer than bytes / capacity (sleep overshoot; 6–10% at ρ = 9.3, where chunks are
  short).

A system with one exchange per step and a link shared by demand would remove the first two. Neither is built.

### 7.2 Policy 2: head first (`5:acc:lag:1`)

Job 5771423. Unlimited block (steps 511–560): step 2.872 s; 1.87e9 wire bits per step and direction (3.62 per
value, 1.46 entropy-counted); the head class is 8.3% of the wire bits.

| steps | ρ | step time (median) | slowdown | expected | blocked for the head, written / partner's | blocked for the late bulk | wire / entropy bits per value |
|---|---|---|---|---|---|---|---|
| 511–560 | unlimited | 2.872 s | – | – | 0.003 / 0.007 s | 0.000 s | 3.62 / 1.46 |
| 562–620 | 9.67 | 2.906 s | **+1.2%** | +0.9% | 0.031 / 0.004 s | 0.000 s | 3.60 / 1.46 |
| 622–680 | 2.455 | 3.040 s | **+5.8%** | +3.4% | 0.122 / 0.009 s | 0.000 s | 3.55 / 1.45 |
| 682–740 | 1.081 | 3.459 s | **+20.4%** | +7.8% | 0.267 / 0.012 s | 0.329 s | 3.54 / 1.45 |
| 742–800 | 0.634 | 5.637 s | **+96.3%** | +57.7% (1 / ρ − 1) | 0.448 / 0.018 s | 2.279 s | 3.52 / 1.45 |
| 802–836 | unlimited | 2.906 s | +1.2% | – | 0.003 / 0.006 s | 0.000 s | 3.50 / 1.45 |

"Expected" for ρ ≥ 1 is head share × 100% / ρ. Loss − emulator G1-fast8 5718734: −0.00007 (501–600), −0.00001
(601–700), −0.00022 (701–800), −0.00006 (801–837): inside ±0.0004 in every block, also while the link is
limited. Flags 0; the basis comparison of the job's last diagnostic step is not made (its state update waits
for a bulk that only a next step would fetch).

**Against the expectation.** ρ ≈ 10 and 2.5: met (a few percent). **ρ = 1.08: not met (+20% against "a few
percent"). ρ = 0.63: not met (+96% against +58%).** The cause is the same in both, from the per-rank rows:

- At ρ = 0.63 the mean rank pair needs 4.63 s for a step's bytes (= T0 / ρ), the slowest pair 5.26 s. The
  capacity is split by coded values, and wire bits per value differ more between ranks here than in policy 1.
  Every rank waits for the slowest pair's bulk, so the step (5.64 s) follows the slowest pair, not the mean.
- At ρ = 1.08 the slowest pair needs 3.08 s, more than the unlimited step of 2.87 s, so for that pair the link
  is already too small and the step waits 0.33 s for its bulk.
- The bulk does not have the whole step: a bulk is queued at its own exchange call (4 to 5 per step) and is
  needed at the first call of the next step.

With the link shared by demand, the numbers to expect are the "expected" column; that is not measured.

Head first against everything before the step, same ρ: +1.2% against +13.4% (ρ ≈ 10), +5.8% against +55.9%
(ρ ≈ 2.4), +20.4% against +129% (ρ ≈ 1.05), +96% against +222% (ρ ≈ 0.6). The two jobs have different wire
bits per step (1.87e9 against 2.49e9), so equal ρ means a smaller capacity for head first.

### 7.3 Policy 3: head first with delay

Job 5771525, `data/schedules/t4_p3.json`: after 60 unlimited steps, four blocks at the same capacity with a
one-way delay of 0, 0.5, 5 and 50 ms. Unlimited block: step 2.884 s.

| steps | ρ | one-way delay | step time (median) | slowdown | added by the delay | blocked for the head (written) | blocked for the late bulk |
|---|---|---|---|---|---|---|---|
| 562–620 | 2.44 | 0 | 3.046 s | +5.6% | – | 0.123 s | 0.000 s |
| 622–680 | 2.44 | 0.5 ms | 3.062 s | +6.2% | 0.016 s | 0.126 s | 0.000 s |
| 682–740 | 2.47 | 5 ms | 3.102 s | +7.6% | 0.056 s | 0.142 s | 0.000 s |
| 742–800 | 2.48 | 50 ms | 3.322 s | +15.2% | 0.276 s | 0.363 s | 0.000 s |
| 802–883 | unlimited | 0 | 2.954 s | +2.5% | – | 0.003 s | 0.000 s |

Loss − G1-fast8 5718734: +0.00003, +0.00014, +0.00015 (501–800 by 100), +0.00029 (801–884); flags 0.

**Against the expectation (about two one-way delays per step, not more): not met at 50 ms, where the delay adds
5.5 one-way delays.** Round trips left on the critical path: the head is exchanged once per bucket group, 4.25
calls per step and rank on average, and each call waits one one-way delay (both directions travel at the same
time, so a call costs one delay, not two). That gives 0.21 s of the 0.28 s; the rest is not explained. The
additions at 0.5 and 5 ms (0.016 and 0.056 s) are no larger than the scatter between blocks: the two
unlimited blocks of this job differ by 0.07 s. They do not resolve a count.

This delay is injected in the sender. TCP's own round-trip time stays Daint's, so a real 50 ms path would also
slow TCP's window growth and loss recovery, which is not in these numbers.

### 7.4 Traffic recording

`scripts/t_traffic.py` writes one line per step, datacenter and class from the unlimited block: wire bytes,
ready time, deadline, compute time, all relative to the step's start (fields in the script's docstring).
Aggregated over the 16 ranks of a datacenter; sizes and times only.

| file | from | lines |
|---|---|---|
| `data/traffic_everything_before.jsonl` | 5771251, steps 511–545 | 70 |
| `data/traffic_head_first.jsonl` | 5771423, steps 511–560 | 200 |
| `data/traffic_head_first_run2.jsonl` | 5771525, steps 511–560 (a second recording of the same policy) | 200 |

## 8. Jobs and node-hours

All on the debug partition; nothing was submitted to `normal`. Node-hours = nodes × elapsed.

| job | what | size | state | node-h |
|---|---|---|---|---:|
| 5770785 | T0 sockets | 2 × 0:10 | COMPLETED 1:51 | 0.06 |
| 5770810 | unit tests, whole suite | 1 × 0:20 | FAILED 3:30 (test bug in the new section) | 0.06 |
| 5770825 | unit tests, new section | 1 × 0:10 | FAILED 1:16 (wrong expectation in the test) | 0.02 |
| 5770840 | unit tests, new section | 1 × 0:10 | COMPLETED 1:20, all passed | 0.02 |
| 5770846 | T1 wire smoke | 2 × 0:30 | FAILED 6:26 (reduce op AVG) | 0.21 |
| 5770876 | unit tests, new section, fixed module | 1 × 0:10 | COMPLETED 1:13, all passed | 0.02 |
| 5770924 | T1 wire smoke with comparison | 2 × 0:30 | COMPLETED 9:00 | 0.30 |
| 5770947 | T1 emulator smoke | 2 × 0:30 | COMPLETED 8:36 | 0.29 |
| 5770975 | T2 wire smoke with comparison | 2 × 0:30 | COMPLETED 8:48 | 0.29 |
| 5770991 | T2 emulator smoke | 2 × 0:30 | COMPLETED 14:56 | 0.50 |
| 5771028 | T1 emulator smoke, repeat | 2 × 0:30 | COMPLETED 12:00 | 0.40 |
| 5771081 | T2 head first, 8 nodes, unlimited | 8 × 0:28 | COMPLETED 26:51 | 3.58 |
| 5771197 | T3 limited-link smoke | 2 × 0:30 | COMPLETED 11:50 | 0.39 |
| 5771251 | T4 policy 1 | 8 × 0:28 | COMPLETED 27:02 | 3.60 |
| 5771423 | T4 policy 2 | 8 × 0:28 | COMPLETED 26:55 | 3.59 |
| 5771525 | T4 policy 3 | 8 × 0:28 | COMPLETED 27:09 | 3.62 |
| | **total used** | | | **16.96** |

Budget 30 node-h worst case. Nothing is queued. Logs: `logs/` of the worktree, which is the main tree's
`logs/`; run directories under `/capstor/scratch/cscs/yqin/mbcscs/runs/`, all with `-wire` or `-tsmoke` /
`-tfast8` in the name. Source snapshot of the runs src-d4a2e6474734, code snapshot p-634bf9e93ca3.

## 9. Open problems

1. **One exchange per bucket group.** The transport hooks the existing per-group call, so a step has 4 to 5
   blocking head exchanges. This is what puts the measured slowdowns above 1 / ρ in policy 1 and what makes a
   one-way delay count about five times per step. One exchange per step needs the frames of all groups
   collected before the first all-reduce; not built.
2. **Capacity split by coded values.** Wire bits per value differ by rank (4.2–5.1 in policy 1, more in
   policy 2), so the slowest rank pair sets the step time near and below ρ = 1. A split by each rank's wire
   bytes, or one shared queue, would give the mean pair's time. Not built, and the T4 tables are not rerun
   with it (two more 8-node jobs, 7.5 node-h; budget left 13).
3. **Fixed-width packing costs 3.5 to 4.8 wire bits per value against 1.45 entropy-counted.** One outlier sets
   a bin's width. ρ is defined on the wire bits as logged, so the tables are consistent, but a capacity in
   Mbit/s is 2.4 to 3.3 times what an entropy coder would need.
4. **The head-first wire run is 5–8% slower than the emulator on an unlimited link** (2.87–2.94 s against
   2.73 s of G1-fast8 at 8 nodes): packing and decoding on the GPU, and host copies. Not optimized. Policy 1
   was not compared (its unlimited step is 2.82 s; REF-fast8's step time was not read).
5. **AVG is not in a unit test.** The unit harness reduces with SUM. AVG rests on the in-job bitwise comparison
   of the two smokes (5770924, 5770975).
6. **Losses are not equal to every printed digit**, as the brief expected; two emulator jobs are not either.
7. **The basis comparison of a run's last diagnostic step is not made** in head-first wire runs.
8. **Still on the fabric, in every step time:** Megatron's all-reduce of the buffers (uncoded values), the
   Adam part, the exact-sum diagnostic all-reduce and the checksum comparisons.
9. **T5 not started** (Adam part through the transport; head from a partial batch). Until T5(a), every ρ here
   counts the Muon matrices only.
10. **Nothing is committed.** The code is in the worktree and as `data/t_worktree.diff` (1,352 lines against
    fa10766); build scripts in `scripts/build/`. The main tree's patches are unchanged.

---

# Round two (brief T2, 2027-01-01)

Brief: `BRIEF_T2.md`. Sections 1–9 above are round one and are unchanged. WORKLOG §88.

## 10. State of round two

| Stage | Check | Result |
|---|---|---|
| R1 link shared by demand | slowest pair within 3% of the mean pair; busy = bytes / capacity within 5% | **passed** with the final options: slowest / mean 1.001 (median), 1.006 (max); busy 1.018–1.021 (section 12) |
| R2 bulk frame awaited when its own matrices are coded again | arithmetic; bulk slack within 5% of the step | **passed**: 0 differing elements; slack 0.985 of a step (median) |
| R3 one wait for the head per step | arithmetic; one blocking wait per step and rank | **passed**: 0 differing elements; 1 wait (12–13 frames per step and rank at 2 nodes) |
| R4 Adam part on the wire | unit test; smoke with the comparison | **passed**: bitwise in the unit test, 0 differing elements in the smokes |
| R5 tighter packing | unit test; at most 2.5 wire bits per value in the bulk class | **passed**: 2.05 in the bulk class, 2.23 in the head class (entropy-counted 1.45) |
| R6 measurement | jobs 1–3 of the brief's table | **done**: head first ×2, everything before the step ×2, delay ×1 (section 13); against the expectations in section 14 |
| R6 job 4 (head first without R3) | only if budget is left | **left out**: the budget does not cover it (section 16) |

## 11. What was built in round two

All of it is in round one's worktree (`/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-worktree`, still at
fa10766; brief H's ES scheme, which main got after that commit, is not in it). Nothing is merged into the main
tree's patches. `data/t_worktree.diff` is refreshed; build scripts are in `scripts/build/`.

| What | Where |
|---|---|
| Options `XDC_CODEC_WIRE_OPTS=demand,group,once,esc` (`configure(..., wire_opts=...)`) | `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` (module `xdc_codec.py`) |
| Shares per class, escape packing, sign packing, frame log | `0004-xdc-wire.patch` (module `xdc_wire.py`) |
| `XDC_ADAM_WIRE=1 \| 2` (`xdc_adam.configure(..., wire=...)`) | new `0005-xdc-wire-adam.patch` (a diff of `xdc_adam.py`) |
| Pass-through and run-name tags (`-wo<letters>`, `-xaw[2]`) | `launch.sh`, `train/pretrain.py` |
| Tests | `tests/test_xdc_wire.py` (CPU, 6 new checks), `tests/test_xdc_codec.py` section wire2-glue (three bucket groups), `tests/test_xdc_adam.py` section wire-glue |
| Launcher, queue loop, analysis | `scripts/launch_t2.sh`, `scripts/t2_queue.sh`, `scripts/t2_summary.py` |

With every new option off the codec module gives round one's numbers and round one's wire bytes, bitwise
(unit test against round one's module file, sha256 87ffe314…). With `XDC_ADAM_WIRE` off the Adam module is the
one before this round, bitwise.

**R1, `demand`.** Each rank pair's share of the capacity is its share of the datacenter's queued wire bytes,
per class, over the last 4 coded steps. This needs one all-reduce of two numbers inside the datacenter at the
step's first exchange call (not between the datacenters). The first coded step uses the share of coded
values. I first used the previous step only; with one width per bin a pair's byte count changes by a few
percent from step to step and the slowest pair was 3.0% (median) to 5.8% (max) above the mean (job 5772352).
With 4 steps and escape packing it is 0.1% to 0.6% (job 5772367). What is not coordinated: the two classes of
different pairs. While one pair still sends bulk and another already sends head, the sum of their rates can
be above the capacity for that time.

**R2, `group`.** The late bulk of bucket group g of step n is awaited at group g's exchange call of step n + 1,
and the state update of step n runs there for that group's matrices only. State shared across groups: three
vectors that do not depend on the bulk (the dither variances per part of this and of the previous send step,
and the count of held steps). They are set at the step's first call; the per-matrix update reads them by part
index. So nothing forces an earlier wait. One thing had to move further: the basis comparison of a diagnostic
step is a collective over all ranks, and the ranks' last coded groups differ, so it now runs at the start of
the next step's `after_step`. The first smoke hung on exactly this (job 5772346, cancelled by me); the unit
test has one rank per datacenter and could not show it.

**R3, `once`.** Each group's frames are queued when they are coded and the call returns. The group's coded
matrices hold zeros during Megatron's all-reduce of the group (the own contribution is kept aside), so the
all-reduce moves nothing for them. At the rank's last coded group, before that group's all-reduce, the rank
blocks once until the partner's head frames of all groups have arrived, decodes them, and writes the reduced
value into every group's matrices: directly for the groups whose all-reduce has run, and as the value both
sides put for the last group. Nothing reads a gradient buffer in between: the groups' `start_grad_sync` calls
follow each other, and gradient clipping and the optimizers run after `finish_grad_sync`. Megatron's copy-back
for parameters with a separate `main_grad` is repeated after the write. Cost: one more copy of the coded
shard values per rank while the step's exchange is open.

**R4, Adam part.** `XDC_ADAM=S`, `XDC_ADAM_EF=1` over the codec's connections. Per piece the frame carries the
row scales (fp32), one sign bit per value and the positions of exact zeros in rows that have a scale; the
receiver rebuilds the partner's message bitwise. With `XDC_ADAM_LINK=lag:1` the frame goes in the bulk class
and is awaited at the same group's call of the next step (R2's rule). For the policy "everything before the
step" I added the on-time case (no `XDC_ADAM_LINK`): head class, awaited in the call; the brief did not ask
for it, but without it the Adam part of that policy would not be on the wire.

**R5, `esc`.** Per (part, bin) a window of 2^w − 1 consecutive symbols is sent at w bits; the code 2^w − 1
marks a symbol outside the window, and its value follows in a second list at the bin's full width. w (1 to 8)
and the window are chosen from the bin's histogram to minimize the bits; if one width for all symbols is not
longer, that is used. Packing and unpacking are vectorized GPU calls; widths 1, 2, 4, 8 pack whole bytes. No
entropy coder.

**What still crosses on the fabric in every step of this round:** Megatron's all-reduce of each bucket group
(the values that are not coded: norms, biases, Adam tensors under 65,536 values; zeros or equal values for
the coded ones), the exact-sum diagnostic all-reduces of the codec and of the Adam module, the checksum
comparisons on diagnostic steps, the gradient-norm reduction for clipping, and the all-reduce of two numbers
per datacenter for the shares. ρ counts the frames on the TCP connections: Muon matrices and the coded Adam
pieces, with frame headers.

## 12. Stage checks (2 nodes, 15 steps, from the control's step-500 checkpoint)

| job | run | options | link | differing elements | what it shows |
|---|---|---|---|---|---|
| 5772346 | head first, comparison | demand, group | 386 Mbit/s from 504 | – | hung at step 503 (basis comparison, see R2); cancelled by me |
| 5772352 | head first, comparison | demand, group | 386 Mbit/s from 504 | 0 in 14 steps | R1: busy 1.021–1.025 × bytes / capacity; slowest / mean pair 1.030 median, 1.058 max (shares from one step). R2: slack 0.985 of a step (min 0.911, max 1.122 over 1,300 frames), no frame waited for |
| 5772357 | head first, comparison | + once | unlimited | 0 | R3: 1 blocking wait per step and rank |
| 5772361 | head first, comparison | + Adam part | unlimited | 0 (Muon and Adam) | R4: Adam part 1.04 wire bits per value (1.02 entropy-counted), slack 1.00 of a step |
| 5772362 | head first, comparison | + esc | unlimited | 0 | R5: see below |
| 5772365 | everything before the step, comparison | demand, once, esc, Adam part on time | unlimited | 0 | 1 wait for the Muon frames per step and rank, plus the Adam frame's exchange (0.01 s) |
| 5772367 | head first, no comparison | all | 386 Mbit/s from 504 | not compared | R1 final: slowest / mean pair 1.001 median, 1.006 max; busy 1.018–1.021 |

Losses: 5772352 and 5772357 are within 1.4e-4 and 1.8e-4 of round one's emulator smoke 5770991 at every step
(repeat difference of two emulator jobs: 6.0e-4). There is no emulator smoke with the coded Adam part; the
three smokes with it agree with each other within 1.4e-4 per step, and the 8-node runs are paired with
H3-fast8 in section 13. Momentum and basis comparison flags are 0 at every diagnostic step.

Wire bits per value (frames with headers) and time per rank and step:

| | round one | this round, one width per bin | this round, escape packing |
|---|---|---|---|
| Muon head class | not separated | 5.13 | **2.23** |
| Muon bulk class | not separated | 3.66 | **2.05** |
| all Muon, head first (entropy-counted 1.45) | 3.55–3.72 | 3.75 | **2.06** |
| Adam part (entropy-counted 1.02) | not on the wire | 1.04 | 1.04 |
| packing, s (max over ranks, median over steps) | 0.6–0.7 | 0.49 | 0.54 (no comparison), 0.56 |
| decoding, s | 0.13 | 0.10 | 0.11 |
| wire bytes per step and direction | 240 MB (Muon only) | 271 MB | **166.5 MB** = 1.332e9 bits |
| head share of the bytes | 8.3% | 7.3% | **5.2%** |

The head class gains most because its bins have the widest symbol ranges. The packing time is below round
one's and a little above this round's one-width packing, because escape values go through the general
bit-field path.

## 13. R6: step time against link capacity (8 nodes, 32 ranks, 4 to 5 coded bucket groups per rank)

All runs: 0.8B, from the control's step-500 checkpoint, B:1.4 + EF, Adam part S + EF, every option of this round
on, no comparison (`XDC_CODEC_WIRE=1`). The link is changed inside the job by the schedule file. Per block the
first step is left out, and the first 10 steps of the job. ρ = capacity × T0 / wire bits per step and
direction, with the wire bits as logged (frames with headers, Muon matrices and Adam part).

Two baselines T0 are given, because the first one turned out to be fragile:

- **blocks around** (the brief's definition): the mean of the medians of the two unlimited blocks around the
  limited block;
- **pooled**: the median over all unlimited steps of the job.

In three of the fourteen unlimited blocks of the head-first jobs a stall of about ten steps falls into the
block (steps 571–579 and 770–782 of job 5772370, the start of 5772373), with single steps of 5 to 15 s. A
block of 21 steps then has a median of 3.4–3.6 s instead of 3.0–3.1 s, and the limited blocks next to it
come out 6–8% "faster" than unlimited. The stalls are on the unlimited link, on one rank at a time (its
packing call takes seconds); I did not find their cause. The limited blocks have none.

### 13.1 Head first (`5:acc:lag:1`; Adam part `lag:1` in the bulk class)

Jobs 5772370 (run 1, steps 501–790) and 5772373 (run 2, 501–759: it started training 1.6 min later and lost
the last 10 steps of the last limited block and the last unlimited block). Schedule `data/schedules/r6_p2.json`.
Wire bits per step and direction 1.327–1.334e9; head share of the bytes 5.2%; wire bits per value Muon head
2.18–2.25, Muon bulk 2.05–2.06, Adam part 1.03–1.04; entropy-counted 1.45–1.47 (Muon) and 1.02 (Adam part).
One blocking wait for the head per step and rank in every block.

Unlimited blocks, median step: run 1: 3.016, 3.555, 3.033, 3.052, 3.423 s (pooled 3.069); run 2: 3.429, 3.017,
3.098, 3.063 s (pooled 3.054).

| steps | Mbit/s | ρ (pooled T0) | step s, run 1 | run 2 | difference | slowdown, blocks around (run 1 / run 2) | slowdown, pooled T0 (run 1 / run 2) | simple model | head wait s | bulk wait s | Adam wait s | busy s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 523–567 | 4593 | 10.60 / 10.55 | 3.012 | 3.017 | +0.2% | -8.3% / -6.4% | -1.9% / -1.2% | +0.5% | 0.005 / 0.005 | 0.000 / 0.000 | 0.000 / 0.000 | 0.308 / 0.308 |
| 590–634 | 1148 | 2.65 / 2.64 | 3.066 | 3.078 | +0.4% | -6.9% / +0.7% | -0.1% / +0.8% | +2.0% | 0.022 / 0.022 | 0.000 / 0.000 | 0.000 / 0.000 | 1.179 / 1.179 |
| 657–701 | 505 | 1.17 / 1.16 | 3.119 | 3.118 | -0.0% | +2.5% / +1.2% | +1.6% / +2.1% | +4.4% | 0.044 / 0.044 | 0.000 / 0.000 | 0.000 / 0.000 | 2.700 / 2.715 |
| 724–768 | 294 | 0.68 / 0.68 | 4.597 | 4.598 (34 steps) | +0.0% | +42.0% / +50.1% | +49.8% / +50.5% | +47.1% | 0.073 / 0.073 | 0.539 / 0.950 | 0.603 / 0.599 | 4.692 / 4.604 |

- **The two runs agree within 0.4% of the step time in every limited block** (3.012 / 3.017, 3.066 / 3.078,
  3.119 / 3.118, 4.597 / 4.598 s). The unlimited blocks do not (3.555 against 3.017 s in 568–589), because of
  the stalls.
- **ρ ≈ 10.6 and 2.65:** the step is 3.01–3.08 s, inside the spread of the undisturbed unlimited blocks
  (3.02–3.10 s). The slowdown is between −2% and +1% with the pooled baseline; the model gives +0.5% and
  +2.0%. The measurement does not resolve the difference.
- **ρ ≈ 1.16:** +1.2% to +2.5% (model +4.4%); the late bulk is never waited for.
- **ρ ≈ 0.68:** 4.597 / 4.598 s, +50% with the pooled baseline (+42% / +50% with the blocks around;
  1 / ρ − 1 = +47%). The step time equals the link's busy time (4.60–4.69 s) and 1.02 × wire bits / capacity
  (4.51 s × 1.02 = 4.60 s): the link is in use all the time and nothing else waits. Blocked per step: head
  0.07 s, late bulk 0.54–0.95 s, Adam frame 0.60 s.
- **Bulk slack** (needed by the receiver − queued by the sender) / step time: median 0.943–0.961 per block at
  8 nodes (2 nodes: 0.985). A group's bulk frame is queued when the group is coded and needed when the same
  group's call starts in the next step, so the slack is the step minus the group's own coding time.
- **Loss against the emulator H3-fast8 (5721888), mean difference per 100 steps** (limit ±0.0004): run 1
  +0.00003, +0.00022, +0.00026 (701–790); run 2 +0.00003, +0.00014, +0.00026 (701–759). Momentum, basis and
  Adam-state comparison flags 0 at every diagnostic step.

### 13.2 Everything before the step (no link option; Adam part on time in the head class)

Jobs 5772377 (run 1, steps 501–713) and 5772384 (run 2, 501–725). Schedule `data/schedules/r6_p1.json`,
blocks of 15 unlimited / 30 limited steps (shortened after job 5772370 showed 8 min of start-up). Wire bits
per step and direction 1.330–1.339e9, all in the head class; Muon 2.06–2.08 wire bits per value (1.42–1.44
entropy-counted), Adam part 1.03–1.04. One blocking wait for the Muon frames per step and rank, plus the
exchange of the Adam frame.

Unlimited blocks, median step: run 1: 2.898, 2.919, 2.941, 2.950, 2.957 s (pooled 2.951); run 2: 2.903, 2.993,
2.936, 2.944, 2.963 s (pooled 2.962). No stall in these two jobs.

| steps | Mbit/s | ρ (pooled T0) | step s, run 1 | run 2 | difference | slowdown, blocks around (run 1 / run 2) | slowdown, pooled T0 (run 1 / run 2) | simple model | head wait s | bulk wait s | Adam wait s | busy s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 516–545 | 4300 | 9.50 / 9.54 | 3.091 | 3.086 | -0.1% | +6.3% / +4.7% | +4.7% / +4.2% | +10.5% | 0.080 / 0.080 | 0.000 / 0.000 | 0.069 / 0.069 | 0.328 / 0.328 |
| 561–590 | 1075 | 2.38 / 2.39 | 4.185 | 4.190 | +0.1% | +42.9% / +41.3% | +41.8% / +41.5% | +42.0% | 0.811 / 0.811 | 0.000 / 0.000 | 0.269 / 0.269 | 1.262 / 1.261 |
| 606–635 | 473 | 1.05 / 1.05 | 6.075 | 6.081 | +0.1% | +106.3% / +106.9% | +105.8% / +105.3% | +95.4% | 2.092 / 2.093 | 0.000 / 0.000 | 0.611 / 0.611 | 2.859 / 2.863 |
| 651–680 | 275 | 0.61 / 0.61 | 8.521 | 8.524 | +0.0% | +188.5% / +188.6% | +188.7% / +187.8% | +163.8% | 3.738 / 3.741 | 0.000 / 0.000 | 1.049 / 1.050 | 4.910 / 4.905 |

- **The two runs agree within 0.1% in every limited block.**
- **ρ ≈ 9.5:** +4% to +6%, below 1 / ρ (+10.5%). **ρ ≈ 2.4:** +41% to +43%, at 1 / ρ (+42%).
- **ρ ≈ 1.05 and 0.61:** +105% to +107% and +188% to +189%, above 1 / ρ (+95%, +164%) by a factor 1.11 and
  1.15 (round one: 1.25–1.34).
- **What is on the critical path at low ρ** (per-rank times of block 651–680, run 1): the link's busy time is
  4.90 s per step on every rank, equal to 1.02 × wire bits / capacity. The step is 8.52 s = T0 + 5.57 s. The
  0.67 s above the busy time come from the order of the waits. The ranks have 4 or 5 coded bucket groups. A
  rank with 4 blocks at its 4th group for 3.7 s. The ranks with 5 cannot code their 5th group before that,
  because the reduce-scatter of the 5th group inside the datacenter needs the blocked rank. Their 5th frame
  is queued only when the first wait is over, and it then travels at their own share of the capacity (0.2 to
  0.8 s) while the other pairs' shares are idle. Then the Adam frame (20% of the bytes) is exchanged, 0.8 to
  1.0 s. With the wait placed at the last group that is coded on any rank of the datacenter, all frames would
  be queued before anyone blocks. Not built.
- **Loss, mean difference per 100 steps.** Against REF-fast8 (5715147), as the brief names it: run 1 +0.00009,
  −0.00154, −0.00202 (701–713); run 2 −0.00026, −0.00168, −0.00182 (701–725). REF-fast8 does not code the Adam
  part, so this difference is the effect of S + EF on the Adam part, not of the transport. Against the 2-node
  emulator run with the same settings (5713394, B:1.4 + EF, Adam part S + EF, no link): run 1 +0.00059,
  +0.00029, 0.00000; run 2 +0.00025, +0.00015, +0.00028. Run 1's first block is outside ±0.0004; the two wire
  runs differ from each other by 0.00034 in that block. There is no 8-node emulator run with these settings,
  and the Adam part's pieces are cut at other rows with 32 ranks than with 8, so the 2-node run is not the
  same arithmetic. The transport itself is checked by the smoke 5772365 (0 differing elements).

### 13.3 Head first with a one-way delay (job 5772388, steps 501–797)

Schedule `data/schedules/r6_delay.json`: ρ ≈ 2.5 (1,089 Mbit/s) with 0, 5, 20, 50 ms, blocks of 18 unlimited /
40 limited steps. Unlimited blocks: 3.006, 3.007, 3.030, 3.039, 3.067 s (pooled 3.057); no stall.

| steps | Mbit/s | delay ms | ρ (pooled T0) | step s | slowdown, blocks around | slowdown, pooled T0 | simple model | head wait s | bulk wait s | Adam wait s | busy s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 519–558 | 1089 | 0 | 2.50 | 3.079 | +2.4% | +0.7% | +2.1% | 0.023 | 0.000 | 0.000 | 1.245 |
| 577–616 | 1089 | 5 | 2.51 | 3.066 | +1.6% | +0.3% | +2.1% | 0.027 | 0.000 | 0.000 | 1.243 |
| 635–674 | 1089 | 20 | 2.51 | 3.115 | +2.7% | +1.9% | +2.1% | 0.042 | 0.000 | 0.000 | 1.241 |
| 693–732 | 1089 | 50 | 2.51 | 3.186 | +4.3% | +4.2% | +2.1% | 0.072 | 0.000 | 0.000 | 1.241 |

- Against the 0 ms block: 5 ms −0.01 s, 20 ms +0.04 s, **50 ms +0.11 s per step** (round one: +0.28 s). That
  is about two one-way delays. The wait for the head grows by one delay (0.023 → 0.072 s). The second one has
  the cause of section 13.2: ranks whose last coded group is the 5th queue that group's head frame only after
  the ranks with 4 groups have finished their wait.
- Loss against H3-fast8: +0.00005, +0.00012, +0.00033 per 100 steps (701–797).

### 13.4 Unlimited link against the emulator

| | wire run, this round | emulator |
|---|---|---|
| head first, Adam part coded | 3.01–3.10 s in undisturbed blocks (pooled 3.05–3.07) | H3-fast8 5721888: 2.745 s |
| everything before the step, Adam part coded | 2.90–2.99 s (pooled 2.95–2.96) | REF-fast8 5715147 (Adam part not coded): 2.707 s |

The wire run is 10–12% slower than the emulator for head first and about 9% for everything before the step
(round one: 5–8%, Muon matrices only). I did not separate where the added time is (escape packing, the copy
of the own contribution for the single wait, the Adam frames).

### 13.5 Traffic recordings

`data/traffic_r2_head_first.jsonl` (job 5772370, unlimited block, steps 703–722) and
`data/traffic_r2_everything_before.jsonl` (job 5772377, steps 683–711), written by
`scripts/t2_summary.py traffic`. One line per step, datacenter and class, fields as in round one, with these
differences: classes are `head`, `bulk`, `adam_head`, `adam_bulk`; `frames` is new; `deadline_s` is when the
other side asked for the frames (byte-weighted mean; `deadline_min_s` the earliest), taken from the frame
log and no longer set equal to `ready_s` or to the next step's first call; `next_first_call_s` is kept as
its own field.

## 14. Against the brief's expectations

| Item | Expectation | Measured | Verdict |
|---|---|---|---|
| R1 | slowest and mean pair within 3% | 1.001 median, 1.006 max (final options); 1.030 / 1.058 with shares from one step and one width per bin | met |
| R2 | bulk slack within 5% of the step | 0.985 at 2 nodes; 0.943–0.961 at 8 nodes. No state forces an earlier wait; the missing part is the group's own coding time | met at 2 nodes; at 8 nodes at the limit (0.95), below it in some blocks |
| R3 | one blocking wait per step | 1 per step and rank in every run | met |
| R3 | 50 ms of one-way delay adds 0.05–0.10 s | +0.11 s, two delays | just above; the second delay comes from ranks with different last coded groups |
| R6 head first, ρ ≈ 10 and 2.5 | within 1 point of head share / ρ (+0.5%, +2.0%) | −2% to +1% (pooled baseline); step times inside the spread of the unlimited blocks | not resolved: the baseline's spread is ±1.5%, larger with a stall |
| R6 head first, ρ ≈ 1.1 | at most +10%; bulk wait 0 | +1.2% to +2.5% at ρ 1.16; bulk wait 0 | met |
| R6 head first, ρ ≈ 0.64 | +50% to +65% | +50% at ρ 0.68 (1 / ρ − 1 = +47%); step = 1.02 × bits / capacity | met (ρ came out at 0.68, not 0.64) |
| R6 everything before the step | at or below 1 / ρ at every ρ | below at ρ 9.5, at it at 2.4, 1.11 × at 1.05, 1.15 × at 0.61 | not met at ρ ≈ 1 and below; cause in section 13.2 |
| R6 repeats | within 2% in every block | limited blocks within 0.4% (head first) and 0.1% (everything before); unlimited blocks of the head-first runs up to 18% apart | met in the limited blocks, not in the unlimited ones |
| R4 | loss within ±0.0004 per 100 steps of H3-fast8 | +0.00003 to +0.00033 in three jobs | met |
| R5 | at most 2.5 wire bits per value in the bulk class; packing no slower | 2.05; 0.54 s against 0.6–0.7 s at 2 nodes | met |
| unlimited link | wire 5–8% slower than the emulator | 10–12% (head first), 9% (everything before) | slower than expected |

## 15. Jobs and node-hours of round two

All on the debug partition; nothing was submitted to `normal`. The accounting database did not answer from
about 03:26 on, so elapsed times are from the START and END lines of the job logs.

| job | what | size | state | node-h |
|---|---|---|---|---:|
| 5772343 | unit tests, three sections | 1 × 0:10 | COMPLETED, all passed | 0.03 |
| 5772345 | unit tests, Adam part on time | 1 × 0:05 | COMPLETED, all passed | 0.02 |
| 5772346 | R1 + R2 smoke | 2 × 0:20 | CANCELLED by me at 13:59 (hung at step 503) | 0.47 |
| 5772350 | unit tests, fixed module | 1 × 0:05 | COMPLETED, all passed | 0.03 |
| 5772352 | R1 + R2 smoke | 2 × 0:20 | COMPLETED 10:28 | 0.35 |
| 5772357 | R3 smoke | 2 × 0:15 | COMPLETED 10:21 | 0.35 |
| 5772360 | unit tests, final module | 1 × 0:05 | COMPLETED, all passed | 0.03 |
| 5772361 | R4 smoke | 2 × 0:15 | COMPLETED 10:43 | 0.36 |
| 5772362 | R5 smoke | 2 × 0:15 | COMPLETED 10:50 | 0.36 |
| 5772365 | smoke, everything before the step | 2 × 0:15 | COMPLETED 11:34 | 0.39 |
| 5772367 | smoke, limited link, final options | 2 × 0:20 | COMPLETED 11:38 | 0.39 |
| 5772370 | R6 head first, run 1 | 8 × 0:28 | COMPLETED 26:17 | 3.50 |
| 5772373 | R6 head first, run 2 | 8 × 0:28 | TIME LIMIT at 27:44 (data complete to step 758; see open problem 3) | 3.70 |
| 5772377 | R6 everything before the step, run 1 | 8 × 0:28 | COMPLETED 26:26 | 3.52 |
| 5772384 | R6 everything before the step, run 2 | 8 × 0:28 | COMPLETED 26:43 | 3.56 |
| 5772388 | R6 delay | 8 × 0:28 | COMPLETED 26:46 | 3.57 |
| | **total used** | | | **20.6** |

Worst case of what was submitted: 23.1 node-h of the 25. Job 4 of the brief's table (head first without R3,
3.73 node-h worst case) does not fit and was not submitted. Nothing is queued; the queue loop has ended.
Source snapshot of the R6 runs src-6b98a38d066e, code snapshot p-d4c0af4cd8cb (modules: codec sha256
da40fd69…, wire 5144d52f…, Adam 5c3db60c…). Run directories under
`/capstor/scratch/cscs/yqin/mbcscs/runs/`, names with `-wo…` and ending in `-t2smoke-from500`,
`-t2fast8-from500` or `-t2fast8b-from500`.

## 16. Open problems after round two

1. **The single wait is at each rank's own last coded group, and these differ (4th or 5th group).** This puts
   everything before the step 11–15% above 1 / ρ at ρ ≈ 1 and below, and makes a one-way delay count twice.
   The wait belongs at the last group coded on any rank of the datacenter. Not built; the two tables would
   need a rerun (7.5 node-h), and the budget has 1.9 left.
2. **Unlimited blocks are a fragile baseline.** Stalls of about ten steps fall into some of them; the cause is
   not found. Slowdowns of a few percent (head first at ρ ≥ 2.5) are below what this design resolves. The
   limited blocks repeat within 0.4%.
3. **A job that ends inside a limited block does not shut down in time.** 5772373 received its exit signal in
   the ρ ≈ 0.68 block and was still running at the time limit 87 s later (the connection is drained for up to
   30 s per rank at the end; I did not look further). Its rows up to step 758 are on disk. Schedules should
   end with an unlimited block that the job reaches.
4. **The wire run is 9–12% slower than the emulator on an unlimited link**, more than in round one. Not
   analysed.
5. **No 8-node emulator run exists for everything before the step with the coded Adam part**, so that policy's
   loss is paired with a 2-node run (within ±0.0006) and with REF-fast8, which differs by the Adam coding.
6. **The classes of different rank pairs are not coordinated** (section 11, R1): the sum of the pairs' rates can
   exceed the capacity while some pairs send bulk and others head.
7. **Job 4 (head first without R3) was not run**, so what the single wait buys is measured only against round
   one: a one-way delay of 50 ms adds 0.11 s instead of 0.28 s, and everything before the step is at
   1.0–1.15 × 1 / ρ instead of 1.25–1.34 ×; both comparisons also include R1 and R5.
8. **AVG is still not in a unit test**, and the unit tests have one rank per datacenter. The hang of 5772346
   was of exactly that kind. AVG and several ranks rest on the smokes' in-job comparison.
9. **Nothing is merged into the main tree's patches** (as the brief asks). The code is in the worktree and as
   `data/t_worktree.diff` (2,552 lines against fa10766; brief H's changes to `0001-xdc-codec.patch` on main
   are not in the worktree and will conflict when the two are joined).
