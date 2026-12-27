# Brief L5: catch-up step for the directions outside the head (2026-12-25, night)

Lead's brief for the worker of briefs L1–L4. Read `README.md` §6.1 and §7.1 of this folder first.

## Why

The slow-link mode works in the 100-step window (M1 `per:2+lag:1` + gap head: −0.003; M3 `per:4+lag:1` + gap
head: +0.012), but every run with head-only steps drifts up and none is level by step 600: about +0.002 per 10
steps with the bulk on every 2nd step (M1, J3), +0.003 to +0.005 per 10 steps on every 4th (J4, M3). Working
explanation, untested: Muon gives every direction the same step (`adapt:0:1`), a head-only step moves only the
head directions, so the directions outside the head move on 1/k of the steps, i.e. at 1/k of the learning rate.
If that is the cause, a larger step for those directions on the steps where a bulk is applied should remove the
drift. If it makes things worse, those directions cannot take a larger step and the drift is the price of a slow
link.

## Hypotheses

- H13: with the non-head part of the step scaled by k on bulk steps, `per:k+lag:1` + gap head is level over
  541–600 (10-step block gaps rise by less than +0.001 per 10 steps) and its 541–600 mean is not above the run
  without scaling (M1 −0.0032, M3 +0.0115).
- H14 (the alternative): scaling by k is worse than no scaling at 541–600 for both k = 2 and k = 4; then the
  intermediate factor (N2, N4) tells whether any scaling helps.

## What to build

A catch-up factor for the steps at which a bulk is applied, only together with `XDC_CODEC_LINK_GAP=head`
(suggested knob `XDC_CODEC_LINK_CATCHUP=<c>`, `--xdc-codec-link-catchup`, launcher tag of your choice; refuse it
without gap head). On a step with an applied bulk, for every coded matrix and part:

    weight update = −lr · [ H + c · (O − H) ],   H = P_U O P_V

with O, P_U, P_V exactly as in the restricted step of brief L3 (same basis of that step, same head block, float64
projection). Head-only steps are unchanged (−lr · H). Momentum buffer, Nesterov input, weight decay, non-coded
matrices and the Adam part unchanged.

Values of `<c>`:
- a number ≥ 1 (e.g. `2`, `1.5`): that factor on every step with an applied bulk;
- `auto` or `auto:<max>`: c = the number of coded steps since the previous step with an applied bulk (1 when the
  previous step had one; for `per:k` this is k; for `rand` / `out` the run length + 1), capped at `<max>` if given.
  Decide what the first bulk step of a run gets and say so (suggestion: 1).

`c = 1` and no knob must be bitwise today's code path. With `c ≠ 1` the full Muon step is replaced by the formula
above on bulk steps; state the extra cost per step if you can see it.

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): on a bulk step
the applied update equals H + c (O − H) to float64 projection accuracy and equals O when c = 1 (bitwise the old
path); head-only steps unchanged; `auto` gives k for `per:k` (with and without lag) and the run length rule for a
`rand` pattern, with the cap; identical on both datacenters; all earlier sections pass. Debug QOS: retry every
60 s on `QOSMaxSubmitJobPerUserLimit`; do not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids unchanged; add the new knob to the unset line):

| id | link | gap head | catch-up | compare to |
|---|---|---|---|---|
| N1 | `5:acc:per:2+lag:1` | yes | 2 | M1 (H13) |
| N2 | `5:acc:per:2+lag:1` | yes | 1.5 | M1, N1 |
| N3 | `5:acc:per:4+lag:1` | yes | 4 | M3 (H13) |
| N4 | `5:acc:per:4+lag:1` | yes | 2 | M3, N3 |
| N5 | `5:acc:rand:0.5` | yes | `auto:4` | J2 (the rule an adaptive codec would use on an irregular link) |

One snapshot after your change; check the five with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen`;
stop there (the lead submits them as one packed job). `screen_line.py` must work for them; if it can, let the line
say the catch-up factor.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L5" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first; the lead has added addenda to §44 after your §46). Do not edit `README.md`
or the BRIEF files; no commit, no push; CLAUDE.md's rules as before (W&B key only in `config.sh`, submodules only
via patches, static checks and `SUBMIT=0` before any submission). Hand back: what changed, the exact semantics
(including the first bulk step under `auto`), unit-test job and result, the snapshot, the five ids checked,
deviations, what you could not verify.
