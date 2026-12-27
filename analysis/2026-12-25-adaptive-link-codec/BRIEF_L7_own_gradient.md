# Brief L7: own gradient now, the other datacenter's part late (2026-12-25, night)

Lead's brief for the worker of briefs L1–L6. Read `THEORY_link.md` §6 of this folder first.

## Why

The user asked whether a prediction can stand in for the late or missing part. A prediction from the past is what
`lag` and the stale full step already are, and it fails beyond one step. The prediction from the present is the
datacenter's own gradient: both compute at the same weights on different batches, so the own gradient is an
unbiased, zero-delay estimate of the mean. In the toy, "own gradient now, difference d steps late" costs within
±5% of synchronous up to d = 2 at realistic noise, where a late gradient costs 4× to 18×. If it holds on the real
model, nothing has to cross the link before the step, and the whole exchange fits into the compute time.

## Hypotheses

- H15: with the step taken on one datacenter's own gradient and the other's contribution arriving d steps late,
  the gap to the reference over 541–600 stays below +0.01 for d = 1 and d = 2 (whole gradient late by 1 / 2 is
  being measured in pack Q; bulk late by 2: +0.111).
- H16: the late correction matters: without it (own half batch only, for good) the gap is larger than with
  d ≤ 2, and with it the gap grows slowly with d (toy: about 1.0 / 1.0 / 1.3–1.6 / 1.5–3.5 × base at 1 / 2 / 4 / 8).

## What to build

A link mode (suggested `XDC_CODEC_LINK=<h>:acc:own:<d>`, your spelling) for the Muon matrices the codec codes.
Single-weight-set emulation of datacenter A's view (both emulated datacenters apply the same thing, as everything
else in the emulator; the divergence of two weight sets is NOT emulated and is the known limit of this test):

    applied gradient at coded step n  =  a_n + ½ ( b̂_{n−d} − a_{n−d} )          for n > d
                                      =  a_n                                     for n ≤ d

- a_n = datacenter A's own gradient of step n (the half-batch gradient it has locally, unquantised: it never
  crosses the link). If the uncoded own gradient is not available where the decoded sum is formed, say what you
  used instead (e.g. A's decoded message) and why.
- b̂_n = datacenter B's message of step n as the codec decodes it today (B:1.4 + EF, the same sender, residuals
  and bits as the plain codec; the whole message, head and bulk).
- After the correction the total applied for step s is ½(a_s + b̂_s), the synchronous mean with A's half exact.
- `own:inf` (or your spelling): never corrected, applied gradient = a_n for good (what the late part is worth).
- The basis, bins and noise estimates of the codec: keep them causal and identical on both emulated datacenters;
  state what the proxy basis uses (suggestion: what was applied at n − 1, as today).
- d = 0 would be ½(a_n + b̂_n); not needed as a mode, but use it in the unit test if convenient.
- Full Muon step every step (no gap head, no catch-up). Uncoded matrices and the Adam part as always.
- Bits: report the bits of B's messages per value as today (the link carries them, only later).

Everything that exists must stay bitwise unchanged.

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): the applied
sum at step n equals a_n + ½(b̂_{n−d} − a_{n−d}) bitwise or to rounding against independently kept copies, for
d = 1, 2, 8 and `inf`; the running total over all steps equals Σ ½(a_s + b̂_s) up to the last d steps in flight;
identical on both emulated datacenters; all earlier sections pass. Debug QOS: retry every 60 s on
`QOSMaxSubmitJobPerUserLimit`; do not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids unchanged):

| id | mode | asks |
|---|---|---|
| R1 | own, other's part 1 step late | H15 |
| R2 | own, 2 steps late | H15 |
| R3 | own, 4 steps late | H16 |
| R4 | own, 8 steps late | H16 |
| R5 | own, never corrected | H16: what the late part is worth |

One snapshot after your change; check the five with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen`;
stop there (the lead submits them as one packed job). `screen_line.py` must work for them.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L7" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before (W&B key only in `config.sh`, submodules only via patches, static checks and
`SUBMIT=0` before any submission). Hand back: what changed, the exact semantics (what a_n is in the code, the
basis, the first d steps, `inf`), unit-test job and result, the snapshot, the five ids checked, deviations, what
you could not verify.
