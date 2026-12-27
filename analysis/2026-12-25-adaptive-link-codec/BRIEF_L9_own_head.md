# Brief L9: own gradient for the head only, the mean for the rest one step late (2026-12-26)

Lead's brief. The worker of briefs L1–L8 ran on another account whose login has expired; you are a new worker
without that session's memory. Everything you need is in the repository
`/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS`. Read first, in this order:

1. `CLAUDE.md` (project rules; they bind you).
2. `analysis/2026-12-25-adaptive-link-codec/THEORY_link.md` sections 6, 8 and 10 (why this brief exists).
3. `analysis/2026-12-25-adaptive-link-codec/L1_link_emulator.md`, sections "Brief L6" and "Brief L7" (how the
   previous worker recorded a build: semantics, unit test, snapshot, `SUBMIT=0` checks), and `WORKLOG.md` §48–§49
   (the exact commands it used for the unit-test job and the source snapshot).
4. The code you will change: `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` (the codec module
   `xdc_codec.py` as a patch; its module docstring documents every link mode: read the paragraphs on `lag:d`,
   `alllag:d`, `own:d` and "Two weight sets" = `own2:d`), `launch.sh` (the `XDC_CODEC_LINK*` knobs and their
   validation and run-name tags), `tests/test_xdc_codec.py` (sections 16–18 are the newest), and
   `analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh` (run ids) and `scripts/screen_line.py`.
   Brief L8's code (`own2:<d>`, `XDC_CODEC_LINK_AVG`) is in the tree and unit-tested (job 5714538) but its worker
   wrote no record; README §9.1 of the campaign folder has its semantics.

## Why

Measured on the real model (0.8B, steps 501–600, gap to the reference): the whole decoded mean one step late
costs +0.274 (`alllag:1`), the head alone one step late +0.077, the bulk alone one step late +0.004. Stepping on
the datacenter's own gradient at once and swapping it for the mean d steps later costs nothing with one weight set
(`own:1` −0.006), but with two weight sets +0.007 and rising (`own2:1`), because the two datacenters' updates from
their own half batches differ by 0.95 of a step after a single step: the own gradient is a noisy estimate in the
bulk directions. The head directions are the opposite case: they need a zero-delay loop, and there the gradient
is almost pure signal (noise 2–12% of the energy), so the two datacenters' head parts nearly agree. Hence: own
gradient now for the head only, and the decoded mean, one step late, for everything else.

## Hypotheses

- H19: "whole mean one step late + own head now" (`ownhead:1`, one weight set) is at the level of the bulk one
  step late (+0.004), i.e. the own head repairs `alllag:1` (+0.274).
- H20: with two weight sets (`ownhead2:1`) the gap stays below +0.01 and level, and the distance between the two
  weight sets after one step is far below `own2:1`'s 0.95 of a step.
- H21: a larger head (25% instead of 5%) makes two steps of lateness of everything else usable (`alllag:2` is
  +0.790, the bulk two steps late +0.111); if not, the cliff at two steps is not a matter of which directions are
  closed by the own gradient.

## What to build

Two link modes for the Muon matrices the codec codes (spellings suggested, yours to change):

`XDC_CODEC_LINK=<h>:acc:ownhead:<d>` — one weight set, datacenter A's view (as `own:<d>`: both emulated
datacenters apply the same thing):

    G_n = H_n(a_n) − H_{n−d}(a_{n−d}) + ĝ_{n−d}      for n > d,        G_n = H_n(a_n)      for n ≤ d

`XDC_CODEC_LINK=<h>:acc:ownhead2:<d>` — two weight sets (as `own2:<d>`: each datacenter X its own Muon weights
and momenta for the coded matrices, with `XDC_CODEC_LINK_AVG` usable as with `own2`):

    G^X_n = H_n(x_n) − H_{n−d}(x_{n−d}) + ĝ_{n−d}    for n > d,        G^X_n = H_n(x_n)    for n ≤ d

- x_n (a_n) = the datacenter's own uncoded gradient, as in `own:<d>` / `own2:<d>`.
- ĝ_n = the decoded mean of today's plain codec at step n (B:1.4 + EF; senders, residuals, bits unchanged).
- H_n(·) = the head piece of a matrix in the codec's basis of step n: the coefficients with min(i, j) < c_h (the
  L-shaped set `lag:d` already uses for "the head piece of every message"), c_h from `<h>` (5 = top 5%; the knob
  already takes 1, 2, 5, 10, 25, 50), applied to the uncoded own gradient. H_{n−d}(x_{n−d}) is the piece as it was
  cut at step n − d (keep it in a ring, as `own2` keeps ĝ − x).
- So what is applied at step n is the whole decoded mean of step n − d (as `alllag:d`) plus the own gradient's
  head of step n, minus the own head of step n − d that the mean now replaces. Over a run the total is Σ ĝ_s
  except for the last d own heads.
- Basis, bins, noise estimates: identical on both datacenters. For `ownhead2` use the shared shadow proxy of
  `own2`. For `ownhead` use what `own:<d>` uses. Say exactly what you used.
- Diagnostics: for `ownhead2` the `wdist` / `wmove` rows of `own2`. For both modes, if cheap, one extra CSV
  column: the relative difference of the two datacenters' own heads, |H_n(a_n) − H_n(b_n)| / |H_n(ĝ_n)| (tests the
  premise that the heads nearly agree); skip it if it needs more than an hour.
- Full Muon step every step. No gap head, catch-up or hold with these modes.

Everything that exists must stay bitwise unchanged (the unit test has checks of that kind for earlier modes; add
the same for `own:1`, `own2:1`, `alllag:1`).

Unit test (new section in `tests/test_xdc_codec.py`; one debug job, 1 node × 5 min, both test files, submitted the
way WORKLOG §49 shows; at most three submissions): per mode and d = 1, 2 the applied gradient equals the formula
to bf16 rounding against independently kept copies; the run total equals Σ ĝ up to the last d own heads; with
`<h>` = 50 … the head set is larger than with 5 (count of head coefficients as expected); `ownhead2`: the two
datacenters' weights differ after some steps and are bitwise equal right after an averaging step; uncoded and
Adam parameters stay bitwise equal across the datacenters; all earlier sections pass. The debug QOS allows 2
submitted / 1 running per user and other jobs of this user are queued there: retry every 60 s on
`QOSMaxSubmitJobPerUserLimit` or "Job violates accounting/QOS policy" (this can take an hour; that is fine). Do
not cancel or change anyone's jobs.

## Runs: screens only, not submitted by you

Extend `analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh` (existing ids and modes unchanged):

| id | link | weight sets | asks |
|---|---|---|---|
| V1 | `5:acc:ownhead:1` | one | H19 |
| V2 | `5:acc:ownhead2:1` | two, never averaged | H20 |
| V3 | `25:acc:ownhead2:1` | two | H20 with a larger head |
| V4 | `5:acc:ownhead2:2` | two | everything else two steps late: expected near the bulk two late (+0.111) |
| V5 | `25:acc:ownhead2:2` | two | H21 |

One source snapshot after your change (the way the previous worker made them: see WORKLOG §49 / `launch.sh`'s
`SRC_SNAPSHOT` handling); check the five with
`SUBMIT=0 SRC_SNAPSHOT=<it> analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh <id>-screen` and V2 also
with `<id>-fast8`; stop there (the lead submits them as one packed job with `scripts/pack_screens.sh`).
`scripts/screen_line.py` must produce its table line for them (it reads the run's CSVs; see how `own2` is
handled).

## Budget, records, hand-back

Unit test at most 0.25 node-h in total, nothing else on the cluster. Records: a section "Brief L9" in
`analysis/2026-12-25-adaptive-link-codec/L1_link_emulator.md` and a new section at the very end of `WORKLOG.md`
(re-read its end first; the lead has added addenda to §44 after §49). Do not edit `README.md`, `THEORY_link.md` or
the BRIEF files; no commit, no push; the W&B key lives only in `config.sh`: never print it or write it into any
file; change submodules only via the patch files; static checks (`bash -n`, `python -m py_compile` or the repo's
own checks) and `SUBMIT=0` before any submission. If something blocks the build (for example the own gradient's
head cannot be cut where the decoded sum is formed), stop and hand back what blocks it instead of working around
it. Hand back: what changed, the exact semantics (basis, first d steps, what is kept in memory), the unit-test job
id and result, the snapshot name, the ids checked, deviations from the brief, what you could not verify.
