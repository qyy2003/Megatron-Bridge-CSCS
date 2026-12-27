# Brief L10: deadlines by rank: a later tail on top of the own head (2026-12-26)

Lead's brief for the worker of briefs L1–L9. Read `THEORY_link.md` §11 and §12 of this folder first.

## Why

Pack V showed that with the own gradient's head now and everything else one step late the cost is +0.004 (V1),
and that with everything else two steps late it is +0.095 for a 5% head but +0.018 for a 25% head. So the
tolerable delay falls with rank: the 5–25% band needs its mean within one step, the 75% below tolerate two. An
adaptive codec would use exactly this: the tail's bits can be spread over several compute windows. What is
missing is the curve: how late may the tail be, as a function of where it starts. In V5 the 5–25% band came from
the noisy own gradient; here it comes from the decoded mean one step late, which is the clean measurement.

## Hypotheses

- H22: head 5% from the own gradient, ranks 5–25% from the mean one step late, ranks below 25% from the mean two
  steps late: gap below +0.01 (V1 without a later tail: +0.004; everything outside the head two late: +0.095).
- H23: the tail's tolerable delay grows as the tail starts lower: for a tail from 50% the gap stays below +0.01
  at 4 and at 8 steps; for a tail from 10% it does not at 2 steps.

## What to build

An optional later tail for `ownhead:<d1>` and `ownhead2:<d1>` (spelling suggested:
`XDC_CODEC_LINK=<h>:acc:ownhead:<d1>+tail:<t>:<d2>`, likewise `ownhead2`; `<t>` ∈ {10, 25, 50} = the tail starts at
that percent of the ranks, with t > h; d2 > d1):

    G_n = H_n(x_n) − H_{n−d1}(x_{n−d1}) + [ ĝ_{n−d1} − T_{n−d1}(ĝ_{n−d1}) ] + T_{n−d2}(ĝ_{n−d2})

- H as in brief L9. T_s(·) = the tail piece of a matrix in the codec's basis of step s: the coefficients with
  min(i, j) ≥ c_t (c_t = the rank cut of `<t>`, the same cut function as the head's), as it was cut at step s.
- So the head comes from the own gradient now and is swapped for the mean after d1 steps; the middle band (ranks
  c_h … c_t, including its L-shaped strips) is the decoded mean d1 steps late; the tail is the decoded mean d2
  steps late. Steps before a piece can arrive apply nothing for that piece. Over a run the total is Σ ĝ_s except
  for the pieces in flight.
- Without `+tail` both modes must be bitwise brief L9's.
- Everything else as `ownhead` / `ownhead2` (basis, noise estimate, clip factor, refusals, CSVs).

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): the applied
gradient against independent copies for (d1, t, d2) = (1, 25, 2), (1, 25, 8), (1, 50, 4), in both modes; the run
total up to the pieces in flight; `ownhead:1`, `ownhead2:1` bitwise unchanged; all earlier sections pass. Debug QOS:
retry every 60 s on a refusal; do not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids and modes unchanged). All with h = 5, d1 = 1:

| id | mode | tail from | tail late by |
|---|---|---|---|
| W1 | `ownhead` (one weight set) | 25% | 2 |
| W2 | `ownhead` | 25% | 4 |
| W3 | `ownhead` | 10% | 2 |
| W4 | `ownhead` | 50% | 4 |
| W5 | `ownhead` | 50% | 8 |
| X1 | `ownhead` | 25% | 8 |
| X2 | `ownhead` | 10% | 4 |
| X3 | `ownhead2` (two weight sets) | 25% | 2 |
| X4 | `ownhead2` | 25% | 4 |
| X5 | `ownhead2` | 50% | 8 |

One snapshot after your change; check the ten with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen` and
W1 and X3 also with `-fast8`; stop there. `screen_line.py` must work for them and show the tail's parameters.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L10" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before. Hand back: what changed, the exact semantics, unit-test job and result, the
snapshot, the ids checked, deviations, what you could not verify.
