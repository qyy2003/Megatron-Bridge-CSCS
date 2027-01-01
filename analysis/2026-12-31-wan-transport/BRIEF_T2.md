# Brief T2: second round of the wire transport (written 2027-01-01 on the local machine)

For the Claude Code session on the cluster. Continues `analysis/2026-12-31-two-paper-split/BRIEF_T_transport.md`;
round one's results are in this folder's `README.md` (sections 1–9) and WORKLOG §84. Local reading of them:
WORKLOG §85.

## Why

Round one showed that the transport works and leaves the loss unchanged. Its step times near the link's
limit are above the simple model, for three reasons that belong to the prototype and not to the schedule
(README 7.1, 7.2, 7.3, open problems 1 and 2):

1. the capacity is split between rank pairs by coded values, so the slowest pair sets the step;
2. every late bulk frame is needed at the next step's first exchange call, so the bulk has 2.17 s of a
   2.87 s step (recomputed from `data/traffic_head_first.jsonl`);
3. the head is waited for at every bucket group's call, 4 to 5 times per step, which also makes a one-way
   delay count about five times.

This round removes the three, puts the Adam part on the wire, and measures again with a design that can
resolve a few percent. The tables of this round are meant to become the paper's figure.

## Hard rules

- **Debug partition only. Submit nothing to `normal`.** Budget for this round: 25 node-h worst case (round
  one's 16.96 not counted). Stop submitting before you exceed it.
- One job at a time (`scripts/t_queue.sh`); the two debug submit slots are shared with other sessions' loops.
  Never cancel or change a job you did not submit.
- Continue in round one's worktree (`/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-worktree`). Do not merge
  the code into the main tree's patches. At the end refresh `data/t_worktree.diff`.
- With every new option off, the module equals round one's bitwise (unit test). With `XDC_CODEC_WIRE=2` the
  in-job comparison must still report 0 differing elements in every smoke of this round.
- `CLAUDE.md` applies as before (`SUBMIT=0`, static checks, W&B key count 0, requeue off, `nid006554`
  excluded, one WORKLOG row per job, hand back after submitting).
- Start your WORKLOG sections at 87. Results go into this folder's `README.md` as new sections from 10 on;
  do not rewrite sections 1–9.

## Stages

Each stage ends with a check on a 15-step, 2-node smoke with the comparison on (`XDC_CODEC_WIRE=2`), against
the emulator smokes of round one (5770947 / 5771028 for no link, 5770991 for `5:acc:lag:1`; the repeat
difference is 6.0e-4 per step). If a stage cannot keep the arithmetic, leave it out, say so, and go on with
the others: R1 and R2 are worth measuring without R3.

**R1 Share the link by demand.** Today each rank pair gets capacity in proportion to its coded values. Give
each pair capacity in proportion to the wire bytes it has to send, per class, so that all pairs of a
datacenter finish together. The shares of the previous step are good enough if that avoids a new collective
on the critical path; say which you used.
**Check:** limited-link smoke as round one's (5771197): the slowest pair's time for a step's bytes is within
3% of the mean pair's; busy time = bytes / capacity within 5% as before.

**R2 A bulk frame is needed only when its own matrices are coded again.** Today all bulk frames of step n are
awaited at step n + 1's first exchange call, because the shared-state update runs there for all parts. Make
the wait, and the state update, per bucket group: group g's bulk of step n is awaited at group g's call of
step n + 1. If some state is shared across groups and cannot be updated per group with the same numbers,
report which, and move the wait as late as that state allows.
**Check:** arithmetic as above; in the recording the bulk's slack (deadline − ready) is within 5% of the
step time.

**R3 Wait for the head once per step.** Send each group's head frames when they are coded, without waiting.
Block once, after the last group's call and before the buffer is first read for the step, until all of the
partner's head frames of the step have arrived; then decode and write. Megatron's all-reduce of each group
still runs in between on the uncoded values: find a way to keep the coded regions correct across it (for
example both sides hold zeros there until the write), and check that nothing reads the buffer before your
write.
**Check:** arithmetic as above; the log shows one blocking wait per step and rank.

**R4 The Adam part on the wire.** `XDC_ADAM=S`, `XDC_ADAM_EF=1`, `XDC_ADAM_LINK=lag:1`: packed sign bits and
scales in the BULK class, decoded on the other side, same deadline rule as R2. From then on ρ counts the
Muon matrices and the Adam part; say in every table what still crosses on the fabric.
**Check:** unit test (wire equals the emulator's Adam path bitwise); smoke with the comparison; an 8-node run
is part of R6 (pair H3-fast8 5721888).

**R5 Tighter packing (before R6, because it changes the head's share of the wire bits).** One outlier sets a
bin's width today (3.5–4.8 wire bits per value against 1.45 entropy-counted). Take the width from a high
quantile and send the outliers as an escape list, or another fixed scheme that packs and unpacks in
vectorized GPU calls. No entropy coder. Decoding stays bitwise. Time box: one working day. If it does not
reach the target in that time, keep what it reached, report it, and go on to R6.
**Check:** unit test; wire bits per value per class, with the packing and unpacking time per step beside
round one's (0.6–0.7 s and 0.13 s per rank at 2 nodes).

**R6 The measurement.** 8 nodes × 0:28, link swept inside the job. Design:

- Blocks: unlimited, ρ = 10, unlimited, 2.5, unlimited, 1.1, unlimited, 0.64, unlimited. At least 30 steps
  per limited block and 15 per unlimited block; size them from round one's step times so that the job ends
  inside its limit. Leave out the first 10 steps of the job and the first step of every block.
- The slowdown of a limited block is against the mean of the two unlimited blocks around it.
- ρ from the job's own unlimited step time and logged wire bits, as in round one.

Jobs, in this order (stop when the budget is reached):

| # | policy | runs |
|---|---|---|
| 1 | head first (`5:acc:lag:1`), Muon matrices and Adam part on the wire | 2 |
| 2 | everything before the step (no link option), the same traffic | 2 |
| 3 | head first at ρ = 2.5 with one-way delays of 0, 5, 20, 50 ms, unlimited blocks between | 1 |
| 4 | head first without R3, if R3 was built (shows what the single wait buys) | 1, only if budget is left |

Report per policy, run and ρ: median step time, slowdown, the blocked times, wire and entropy-counted bits
per value per class, the two runs side by side and their difference; the paired loss gap against the
emulator reference (G1-fast8 5718734 or H3-fast8 5721888 for head first, REF-fast8 5715147 for everything
before the step) per 100 steps. Write new traffic recordings (`data/traffic_r2_<policy>.jsonl`, same fields)
from an unlimited block of each policy.

## What I expect (written before the runs; report against it)

| Item | Expectation | If not |
|---|---|---|
| R1 | slowest and mean pair within 3% | say what still differs between pairs |
| R2 | bulk slack within 5% of the step time | report the state that forces an earlier wait |
| R3 | one blocking wait per step; 50 ms of one-way delay adds 0.05–0.10 s per step (round one: 0.28 s) | count the waits left and where |
| R6 head first, ρ ≈ 10 and 2.5 | slowdown within 1 point of head share / ρ | report; say what else waits |
| R6 head first, ρ ≈ 1.1 | at most +10% (round one: +20.4%); the bulk wait is 0 | the bulk still lacks a full step; report its slack |
| R6 head first, ρ ≈ 0.64 | +50% to +65% (1 / ρ − 1 = +56%; round one: +96%) | report per-pair times |
| R6 everything before the step | at or below 1 / ρ at every ρ (round one: 1.25–1.34 times 1 / ρ); below is possible because frames now leave while the backward still runs | report what is on the critical path |
| R6 repeats | two runs of a policy agree within 2% of the step time in every block | the resolution is what the two runs show; say so |
| R4 | loss within ±0.0004 per 100 steps of H3-fast8 | stop and report: the Adam path over the wire differs |
| R5 | at most 2.5 wire bits per value in the bulk class (entropy-counted 1.45); packing no slower than round one's | report the distribution of widths and escapes |
| unlimited link | the wire run stays 5–8% slower than the emulator (not a target of this round) | report the new number |

## Hand back

Short report: what changed (paths), unit-test and job IDs with states, each stage as passed / failed /
left out with its numbers, the R6 tables, node-hours used, open problems. Commit the results folder and your
WORKLOG sections as in round one.
