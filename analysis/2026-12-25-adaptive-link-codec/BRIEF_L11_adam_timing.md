# Brief L11: timing of the Adam part (2026-12-26)

Lead's brief for the worker of briefs L1–L10 (the Adam-part codec `xdc_adam.py`, patches 0002 / 0003, was built
under brief A1 by another worker; its record is `A1_adam_part.md` in this folder, WORKLOG §41). Do this brief
after brief L10 is finished and recorded.

## Why

Every link test so far exchanged the Adam part exactly and on time. It is one tensor, the tied embedding / output
matrix (248,192 × 1,024 = 254M values at 0.8B, 99.8% of the Adam-trained values), about a third of what crosses
the link. The design that has emerged for the Muon matrices needs nothing before the step (own gradient for the
head, the mean one step late for the rest). That only helps if the Adam part can also be late or be taken from
the own gradient. Adam is a different loop from Muon: per-coordinate normalisation by the second moment, no hop.
Nothing is known about its tolerance to a late gradient here.

## Hypotheses

- H24: the Adam part's mean gradient one step late costs less than +0.005 over 541–600 against the control of
  that comparison (the same Adam scheme on time).
- H25: with the datacenter's own gradient now and the mean swapped in d steps later, the Adam part tolerates
  d = 1, 2, 4 at less than +0.005 (one weight set, datacenter A's view; the divergence of two copies of the
  embedding is not emulated here).

## What to build

A link emulation for the Adam part's exchanged gradient (suggested knob `XDC_ADAM_LINK`, values `lag:<d>`,
`own:<d>`, `own:inf`; your spelling), for the tensors `xdc_adam` codes:

    lag:d    applied at step n: the decoded mean of step n − d (nothing for n ≤ d: say what Adam does on those steps)
    own:d    applied at step n: a_n + ½ (b̂_{n−d} − a_{n−d})   as brief L7's own:<d> (a = datacenter A's own
             uncoded gradient, b̂ = B's message as decoded); own:inf = a_n for good

- It must work with the Adam schemes in use (`XDC_ADAM=Q:4:g128`, `XDC_ADAM=S` with `XDC_ADAM_EF=1`), and with a
  lossless reference so that timing can be measured alone: if `xdc_adam` has no pass-through scheme, add one
  (suggested `XDC_ADAM=X`: the exact bf16 exchange through the same code path), or state which existing scheme is
  bitwise the exact exchange.
- Adam's moments and step are computed from the applied gradient as today; say explicitly what the second-moment
  estimate sees (the applied gradient) and whether the bias correction / step count needs care on the first d
  steps.
- Independent of the Muon side: the Muon matrices use whatever `XDC_CODEC` / `XDC_CODEC_LINK` says (plain
  B:1.4 + EF in the screens below, and one combined run).
- Without the knob everything is bitwise unchanged.

Unit test (extend `tests/test_xdc_adam.py`; one debug job, 1 node × 5 min, both test files; at most three
submissions): the applied Adam-part gradient against independent copies for lag:1, lag:2, own:1, own:4, own:inf;
totals up to what is in flight; bitwise-unchanged checks without the knob; all earlier sections pass.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids and modes unchanged). Muon side: plain B:1.4 + EF unless noted. Adam
scheme: the lossless one unless noted.

| id | Adam part | asks |
|---|---|---|
| Y1 | mean 1 step late | H24 |
| Y2 | mean 2 steps late | where the Adam part's limit is |
| Y3 | own now, swapped after 1 | H25 |
| Y4 | own now, swapped after 4 | H25 |
| Y5 | own now, never corrected | what the other datacenter's half is worth for the Adam part |
| Z1 | mean 4 steps late | the Adam part's limit |
| Z2 | own now, swapped after 2, Adam scheme `S` + EF (1 bit) | the low-rate scheme under the own-gradient timing |
| Z3 | mean 1 step late, Adam scheme `S` + EF | the low-rate scheme one step late |
| Z4 | Adam own:1 (lossless) together with Muon `5:acc:ownhead:1` | the whole system with nothing before the step, one weight set |
| Z5 | Adam mean 1 late (lossless) together with Muon `5:acc:ownhead:1` | the same with the Adam part late instead of own |

One snapshot after your change (it must contain brief L10's code too); check the ten with
`SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen` and Z4 also with `-fast8`; stop there. A screen-line
tool must produce a table line for them (`scripts/screen_line_adam.py` exists for the Adam-only runs and
`scripts/screen_line.py` for the link runs; say which one to use for which id, and extend one of them if needed so
that `pack_screens.sh --line-tool` can run a pack of these ids).

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L11" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before. If the Adam part's gradient cannot be intercepted the way the Muon matrices'
are, stop and hand back what blocks it. Hand back: what changed, the exact semantics (what the second moment
sees, the first d steps), unit-test job and result, the snapshot, the ids checked, which line tool for which id,
deviations, what you could not verify.
