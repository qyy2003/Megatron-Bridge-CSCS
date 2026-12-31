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
