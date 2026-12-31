# Brief T: real byte streams for the cross-datacenter exchange, and measured step time on a limited link

Written 2026-12-31 on the local machine for the Claude Code session on the cluster (WORKLOG §83).

## Why

We are writing a SIGCOMM paper (deadline 2027-02-02) on the cross-datacenter gradient exchange for Muon. Its
main figure is step time against link capacity for three schedules. Today every number in that figure comes
from a simulator (`analysis/2026-12-25-adaptive-link-codec/SIM3_report.md`). The codec in the training loop
is an emulation: each rank codes its own gradient, writes the decoded message back into its shard, and
Megatron's all-reduce between the two optimizer instances carries that message in bf16
(`XdcCodec.on_grad_sync` in `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch`). No coded bytes
cross, nothing is decoded on the other side, and lateness is arithmetic inside the codec.

This brief replaces that all-reduce by real byte streams between the two node groups, adds a limited link in
user space, and measures step time. The loss arithmetic must not change: the existing emulator runs are the
reference.

**What this can and cannot show.** Daint has one fabric and no wide-area link. The result is a real
implementation on an emulated link: it measures step time with real encoding, bytes, decoding and threads,
under a capacity we set. It does not show how TCP behaves on a long path with loss, because a delay injected
in the sender leaves TCP's own round-trip time at Daint's. Say this in the README wherever a number depends
on it. A replay of the recorded traffic over a real path between two sites is planned for later (no second
site is available today); T4 writes the recording it needs.

## Hard rules

- **Debug partition only. Submit nothing to `normal`.** The user allowed debug runs for this brief and
  nothing else. Budget: 30 node-h worst case; stop submitting before you exceed it.
- The user has two debug submit slots, shared with brief N's and brief G's loops. Submit one job at a time
  (the pattern of `analysis/2026-12-30-nsdi-wan-systems/scripts/debug_queue.sh`). Never cancel or change a job
  you did not submit.
- Work in a fresh git worktree of the current `main`. Do not edit the main working tree except for your own
  new folder and your WORKLOG sections. Do not touch brief G's or brief N's jobs, checkpoints, run directories
  or worktrees.
- `CLAUDE.md` applies: Slurm only; `bash -n`, `py_compile`, unit tests and `SUBMIT=0` before every
  submission; W&B key count 0 in every generated script; requeue off, `MAX_RESUBMITS=0`; exclude `nid006554`;
  one WORKLOG row per job; hand back after submitting, do not poll.
- Start your WORKLOG sections at 84.
- Folder for everything you write: `analysis/2026-12-31-wan-transport/` (README, launcher, data).

## Frame

0.8B, two datacenters (`GLOBAL_DP=2`, `muon-zero1`), from the control 5566130's step-500 checkpoint, codec
B:1.4 + EF, as `analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n.sh`. Two sizes of job:

- 2 nodes × 0:30 for 15-step smokes;
- 8 nodes × 0:28 (the `-fast8` lane) for the measurements. References on that frame: REF-fast8 5715147
  (B:1.4 + EF), G1-fast8 5718734 (`5:acc:lag:1`), H3-fast8 5721888 (the same with the 1-bit Adam part one step
  late).

## Stages

Each stage ends with a check. Do not start a stage before the previous check passes. If a check fails and
you cannot explain it within the stage, stop and report.

**T0 Can the nodes talk? (1 job, 2 nodes, a few minutes).** A plain Python socket test between two compute
nodes inside one job: which interface and address to use (the high-speed network, not the management one),
whether TCP connections between compute nodes are allowed, raw throughput and round-trip time. Report the
numbers. If sockets between nodes are refused, stop and report; do not build on a fallback without asking.

**T1 Bytes on the wire, same arithmetic.** New option (suggested `XDC_CODEC_WIRE=1`, off by default; with it
off nothing changes, checked bitwise by the unit tests and by a `SUBMIT=0` diff of an existing script).
With it on, for every coded Muon matrix:

1. the sender turns its message into bytes: the quantizer symbols packed at a fixed width, plus the side
   information the receiver cannot derive from shared state;
2. each rank sends them to its partner rank in the other datacenter over a TCP connection and receives the
   partner's;
3. the receiver rebuilds the partner's decoded message from the bytes and the shared state (basis, steps,
   dither seed), and forms the same sum the all-reduce formed.

Fixed-width packing is enough: no entropy coder is asked for. Log both the wire bytes and the entropy-counted
bits the codec already reports. Unit tests: decode(encode(x)) equals the emulator's decoded message bitwise
for every scheme you support (B at least); option off equals the current module bitwise.
**Check:** a 15-step smoke with the option on against the same smoke with it off, same snapshot, same nodes
count. Say whether the losses are equal to every printed digit or within the repeat difference, and measure
that repeat difference if you rely on it. Mismatch flags 0.

**T2 Two classes with deadlines.** With `XDC_CODEC_LINK=5:acc:lag:1`:

- head class (the top 5% of the directions, this step's): sent and received before this step's optimizer
  step; the main thread blocks until it has arrived;
- bulk class (everything else, applied one step late by the existing arithmetic): handed to a background
  sender thread when it is coded, received by a background thread, and needed only before the next
  optimizer step. If it has not fully arrived by then, the main thread waits.

The threads handle CPU byte buffers only; all GPU work stays in the main thread.
**Check:** 15-step smoke equals the emulator's `5:acc:lag:1` smoke (same criterion as T1), and an 8-node
`-fast8` run pairs with G1-fast8 5718734 within its block-to-block scatter (±0.0004 per 100 steps).

**T3 A limited link in user space.** A shaper in the sender, the same in both directions, driven by a small
schedule file: capacity (token bucket), one-way delay, and outage windows, each as a function of the step
number. With no schedule the link is unlimited and T2's numbers are unchanged.
Per step and rank, log: wire bytes per class and direction, time the main thread was blocked for the head,
time it was blocked for the late bulk, time the link was busy, and the step time.
**Check:** unit test of the shaper (bytes over time against the schedule); a 15-step smoke at a capacity
that makes the bulk take about half a step, with the logged busy time matching bytes / capacity within 5%.

**T4 The measurement.** Define ρ = capacity × T0 / wire bits per step and direction, with T0 the step time
of the same job on an unlimited link, and the wire bits as logged. Because the arithmetic does not depend on
the link when the policy is "wait", one job can sweep the link: about 60 steps each at ρ = unlimited, 10,
2.5, 1.1 and 0.64, set by the schedule file. One `-fast8` job per policy:

1. **everything before the step**: no late part, all bytes in the head class (B:1.4 + EF, no link option);
2. **head first**: `5:acc:lag:1`;
3. **head first with delay**: as 2 at ρ = 2.5 with one-way delays of 0.5, 5 and 50 ms (one more job).

Report per policy and ρ: median step time and its slowdown against the unlimited block, the two blocked
times, wire bits and entropy-counted bits per value, and the paired loss gap against the emulator reference
of that policy over the whole run.

**Traffic recording (for the later replay over a real path).** From the unlimited block of each policy,
write one file per policy, `data/traffic_<policy>.jsonl`, one line per step, rank and class: wire bytes,
the time the bytes were ready to send, the time they were needed (their deadline), both relative to the
step's start, and the step's compute time without the exchange. Keep it small enough to commit (aggregate
over the ranks of a datacenter if it is not). No payload, only sizes and times.

**T5 Only if T4 is done and budget is left.** (a) The Adam part (`XDC_ADAM=S`, EF, `XDC_ADAM_LINK=lag:1`)
through the same transport in the bulk class, then policy 2 again as the whole system, paired with H3-fast8.
(b) The head from a partial batch (`XDC_CODEC_SNAP=0.75:0.5`): its bytes sent when the snapshot is taken,
so that nothing blocks before the step; paired with D3-adam-fast8 5756987. Until (a) is done, say in every
table that ρ counts the Muon matrices only and the Adam part still crosses in Megatron's all-reduce.

## What I expect (written before the runs; report against it)

| Stage | Expectation | If not |
|---|---|---|
| T1 | losses equal to the option-off smoke to every printed digit | report the difference per step and where it enters |
| T2 | pairs with G1-fast8 within ±0.0004 per 100 steps | the emulator's `lag:1` is not what a real late bulk does; stop and report |
| T4 policy 1 | slowdown ≈ 100% / ρ (+10% at ρ = 10, +40% at 2.5, +91% at 1.1) | report measured; say what else is on the critical path |
| T4 policy 2, ρ ≥ 1 | slowdown ≈ head share of the wire bits × 100% / ρ, a few percent at most | as above |
| T4 both, ρ = 0.64 | ≈ +56% for both policies (1 / ρ − 1) | as above |
| T4 policy 3 | delay adds about two one-way delays per step, not more | count the round trips left on the critical path |

## Hand back

Short report: what changed (paths), the unit-test and job IDs with states, the T0 numbers, the check of each
stage as passed / failed with the numbers, the T4 table as far as it exists, node-hours used and worst case
still queued, open problems. Results go in `analysis/2026-12-31-wan-transport/README.md`.
