# Brief L2: the bulk arrives late (during the next step's compute); holding through a blackout (2026-12-25)

Lead's brief for the worker who built `XDC_CODEC_LINK` (brief L1). Read `README.md` §1.3, §2.1 and §3.2 of this
folder first; they hold what L1 and A1 found.

## Why

The user's question: "Could we also utilize the free time between optimization steps while each datacenter is
computing on its own?" The layered design (README §1.3) answers yes for the bulk: the head goes before the
optimizer step, the bulk of step n travels while step n+1 computes and is applied with step n+1's update. Brief
L1 measured lost and missing bulk; it never ran a bulk that is whole but one step late. That is this brief.

Second item: screen O3 showed that stepping through a total outage costs +0.1 loss per dark step (Muon keeps
taking full-size steps along old momentum). The reaction to test is the simple one: no optimizer step while
nothing arrives.

## Hypotheses

- H5: with the head on time, a bulk that is one step late costs no more than the bump of a 5-step bulk outage
  (O1: +0.005 over 541–600), i.e. the gap to the reference is below +0.005 in the 100-step screen. Two steps
  late costs more, but stays below +0.02.
- H6: late bulk and 10% packet loss with resend-later do not compound (gap of the combination ≤ the sum).
- H7: with "hold", a 5-step total outage in 50 costs about the progress of the held steps and nothing more:
  after the outage the gap to the reference returns to the level of a run that is 5 steps behind, without the
  +0.5 peak of O3.

## What to build (patch set `xdc-codec`, on top of the tree as it is now, which holds A1's `0002-xdc-adam.patch`)

1. Pattern `lag:<d>` for `XDC_CODEC_LINK` (`<h>:<mode>:lag:<d>`, d ≥ 1): the head of coded step n is delivered at
   step n; the bulk of coded step n is delivered whole at coded step n + d and applied then, together with that
   step's head. Sender side unchanged (the message is sent in full, so the accumulator / error feedback and the
   bits are those of the same run without lag); what changes is which decoded bulk enters the sum that both
   datacenters apply. Before coded step 1 + d there is no bulk to apply. The last d bulks of a run are never
   applied; say so in the docstring. Mode `acc` / `drop` makes no difference for a pure lag.
2. Lag together with packet loss, if it composes without restructuring (suggested spelling `lag:<d>+pkt:<p>`,
   your call): the bulk packets of step n that survive are applied at n + d; the lost ones stay in the sender's
   accumulator as in `pkt` + `acc`. If it does not compose cheaply, say so and leave it out.
3. Dark-step reaction `XDC_CODEC_LINK_DARK=hold` (default `step` = today's behaviour): in a step in which nothing
   arrives (`out` / `rand` with `+h`) no parameter changes at all: no Muon step, no Adam step, no momentum or
   second-moment update, no weight decay, on both datacenters. In mode `acc` the Muon gradient of a held step
   stays in the sender's accumulator as now; the Adam part's gradient of a held step is discarded (say so). The
   learning-rate schedule keeps counting iterations. Find the cleanest place for this (Megatron already skips
   the optimizer step for bad iterations; reuse that path if it fits, but the held steps must not be counted as
   "skipped iterations" in a way that trips an abort threshold; check). Log one line per held step and a `held`
   column or equivalent in the codec CSV.
4. `launch.sh` / `train/pretrain.py` plumbing as for the existing knobs (validation, run-name tag, snapshot check).

State in the docstring and in your record whether `5:acc:per:1` (head and bulk every step) gives decoded sums
bitwise equal to the same run without `XDC_CODEC_LINK`, i.e. whether the reference 5598743 is the exact control
for the lag runs, or whether the head / bulk split itself changes the message. If it is not bitwise the same, add
a control id `G0 = 5:acc:per:1` to the launcher.

## Unit test (new section in `tests/test_xdc_codec.py`, one debug job, 1 node, 5 min)

- lag d = 1, 2: the decoded sum applied at step n equals head_n + bulk_(n−d) of the same run without lag, bitwise,
  on both datacenters; sender residuals and bits bitwise those of the run without lag; nothing applied before
  step 1 + d except heads; mismatch flags 0.
- lag + pkt (if built): delivered packets appear d steps later, lost ones are in the accumulator; telescoping as
  in section 11.
- hold: over a held step every parameter, Muon momentum, Adam m / v and the step counters are bitwise unchanged
  on both datacenters; the step after the outage applies the accumulated message; `XDC_CODEC_LINK_DARK` unset is
  bitwise today's behaviour.
- All earlier sections still pass, and `tests/test_xdc_adam.py` passes on the new tree (run both in one job, as
  `tests/run_xdc_adam_tests.sbatch` does).

The debug QOS allows 2 submitted jobs per user and another worker is running packed screen jobs there; if your
submission is refused with `QOSMaxSubmitJobPerUserLimit`, retry every 60 s. Do not touch anyone's jobs.

## Runs: screens only, and you do not submit them

Write `scripts/launch_l2.sh <id>-screen` in the style of `launch_l1.sh` (same output with `SUBMIT=0`: the
`Generated: <path>.sbatch` and ` run dir: <dir>` lines), 100 steps 501–600, 2 nodes, 0:26, from the control
5566130's step-500 checkpoint, B:1.4 + EF, `XDC_CODEC_BINS_EVERY=5`:

| id | setting | asks |
|---|---|---|
| G1 | `5:acc:lag:1` | H5 |
| G2 | `5:acc:lag:2` | H5 |
| G3 | lag 1 + `pkt:0.1`, acc (if built; otherwise `5:acc:per:1` as control G0) | H6 |
| H1 | `5:acc:out:50:5+h` with `XDC_CODEC_LINK_DARK=hold` | H7 (compare O3 5711759) |
| C1 | no link faults; `XDC_CODEC=B:1.4` + EF together with `XDC_ADAM=V:2` + EF | both codecs at once: total bits on the wire and the gap |

Make one snapshot of the tree after your change, check all five with `SUBMIT=0` pinned to it, and stop there:
the lead has them run side by side in one packed debug job (`scripts/pack_screens.sh`). No smokes, no full runs.
`screen_line.py` must work for G1–H1 (extend it if a new column is needed); for C1 both `screen_line.py` and
`screen_line_adam.py` should give their line.

## Budget

Unit test: 1 node × 5 min, at most three submissions (0.25 node-h). Nothing else.

## Records

- Do not edit `README.md`, `A1_adam_part.md`, `PACK_debug_jobs.md` or the BRIEF files. Extend your own
  `L1_link_emulator.md` with a section "Brief L2" (what was built, semantics, test result, the five ids, the
  snapshot).
- WORKLOG.md: append a new section at the very end (re-read the end right before editing; §41 is the Adam part,
  the pack worker appends too; take the next free number).
- No commit, no push. The W&B key rule of CLAUDE.md applies.

## Hand-back

What changed (paths), the semantics you chose where the brief left room, the unit-test job and result, whether
`per:1` is bitwise the reference, the snapshot name, the five launcher ids checked with `SUBMIT=0`, deviations,
and what you could not verify.
