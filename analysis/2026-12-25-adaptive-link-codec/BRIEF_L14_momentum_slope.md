# Brief L14: extrapolate a late part with the slope of its own momentum (2026-12-26)

Lead's brief for the worker of briefs L1–L13. Do it after brief L13 is finished and recorded. Read
`THEORY_link.md` §17 first.

## Why

Pack E: extrapolating the two-step-late bulk with the difference of its last two raw pieces brings it from +0.111
to +0.031, at the κ the derivation names, but not to the heavy-ball level (+0.004), and a one-step-late bulk gets
worse. The raw one-step difference is a noisy slope: it multiplies the fresh term's batch noise by √5 and the
bulk's period-2 part by 3. The slow part's slope is available almost noise-free from the momentum of the late
pieces: for a steady slope s the momentum S of the pieces (EMA with Muon's μ) changes by exactly s per step, with
noise (1 − μ)σ instead of √2 σ and 5% of the period-2 content.

## Hypotheses (gap to the reference over 541–600)

- H31: bulk two steps late with the momentum-slope extrapolation at κ_m = 1 is below +0.015 (raw difference:
  +0.031; none: +0.111; the heavy-ball level: +0.004).
- H32: three and four steps late with κ_m = d − 1 stay below +0.03 (three late with the raw difference: +0.083).
- H33: one step late with κ_m = 1 (Nesterov's timing back) is at or below +0.004, unlike the raw difference
  (+0.007).

## What to build

A knob (suggested `XDC_CODEC_LINK_MEXTRAP=<κ_m>`, a number ≥ 0; 0 or unset = off; not together with
`XDC_CODEC_LINK_EXTRAP`) for the same late pieces as brief L12 (the bulk of `lag:<d>`, the tail of `…+tail:…`,
and the bulk piece of brief L13's `headlag:<dh>+lag:<db>`):

    S_n = μ S_{n−1} + (1 − μ) P_n          (P_n = the late piece applied at step n without extrapolation; μ = Muon's
                                             momentum coefficient; S starts at 0, or better at the piece-space
                                             part of Muon's momentum when the codec starts: say which)
    applied piece = P_n + κ_m (S_n − S_{n−1})

S is a shadow kept by the codec per coded matrix, in matrix space, built from the raw late pieces only (never
from the extrapolated ones, so there is no feedback). The clip factor and everything else as today.

Also add the two-step raw difference as a variant of brief L12's knob (suggested
`XDC_CODEC_LINK_EXTRAP=<κ>:2`): P_n + κ (P_n − P_{n−2}), which keeps a period-2 part unamplified (heavy-ball
timing at κ = (d − 1)/2).

Without the knobs everything is bitwise unchanged.

Unit test (new section; one debug job, 1 node × 5 min, `PARALLEL=1`; at most three submissions): the applied
gradient against independent copies for `lag:2` and `lag:4` with κ_m = 1 and 3, for `lag:2` with the `:2` variant
at κ = 0.5, and for `headlag:2+lag:2` with κ_m = 1; S equal to an independent EMA; bitwise-unchanged checks; all
earlier sections pass. The debug queue is long: the unit test may wait well over an hour; retry every 60 s; do
not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids and modes unchanged):

| id | link | extrapolation | asks |
|---|---|---|---|
| T1 | `5:acc:lag:2` | κ_m = 1 | H31 |
| T2 | `5:acc:lag:2` | κ_m = 2 | Nesterov's timing at two steps |
| T3 | `5:acc:lag:3` | κ_m = 2 | H32 |
| T4 | `5:acc:lag:4` | κ_m = 3 | H32 |
| T5 | `5:acc:lag:1` | κ_m = 1 | H33 |
| R6 | `5:acc:lag:8` | κ_m = 7 | how far the slope carries |
| R7 | `5:acc:lag:2` | raw two-step difference, κ = 0.5 | the `:2` variant |
| R8 | `5:acc:headlag:2+lag:2` | κ_m = 1 on the bulk | a two-step budget for everything, no own gradient |
| R9 | `5:acc:headlag:2+lag:4` | κ_m = 3 on the bulk | a four-step budget for the bulk |
| R10 | `5:acc:ownhead:1+tail:25:4` | κ_m = 3 on the tail | W2 was +0.089 |

One snapshot after your change (it must contain L10–L13); check the ten with
`SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen` and T1 also with `-fast8`; stop there.
`screen_line.py` must show the kind of extrapolation and its factor.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L14" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before. Hand back: what changed, the exact semantics (how S starts, memory), unit-test
job and result, the snapshot, the ids checked, deviations, what you could not verify.
