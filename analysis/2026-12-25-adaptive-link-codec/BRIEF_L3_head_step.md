# Brief L3: step only where fresh information arrived (2026-12-25, evening)

Lead's brief for the worker of briefs L1 and L2. Read `README.md` §2.3 and §4.3 of this folder first.

## Why

Muon gives every singular direction of the momentum the same step size. The screens show what that does when the
bulk (the 95% of the directions outside the head) does not arrive:

- no bulk for a run of steps, head arriving: the gap grows by 0.006–0.008 per step (O1, O2, O4, `rand:0.5`), three
  to four times what standing still costs (H1: +0.002 per held step);
- nothing arriving and Muon stepping on: +0.1 per step (O3); holding fixes it (H1).

Reading (hypothesis): in a step without bulk, the bulk directions are stepped at full size along momentum that
only decays, i.e. along stale information. If so, restricting the update of such a step to the head directions
should bring the cost of a run without bulk down to about the cost of standing still in the bulk, while the head
keeps making progress.

## Hypotheses

- H8: with the update restricted to the head directions in steps without bulk, a 20-step bulk outage
  (`out:100:20`, screen O4: +0.131 at step 600 and rising) ends below +0.05 at step 600, and `rand:0.5` (A1:
  +0.036 over 541–600) falls below +0.015.
- H9: the restriction does no harm where skipping was already free: `per:2` stays within ±0.003 of R0 (−0.0020).
- H10: with the restriction, bulk every fourth step (`per:4`; failed in the two-clock smokes with a 5% head,
  +0.025 and growing) stays below +0.01 over 541–600.

## What to build (patch set `xdc-codec`, on top of the tree as it is; snapshot of the last round `src-c3b548fd999c`)

`XDC_CODEC_LINK_GAP=head` (default `full` = today's behaviour, bitwise): in a coded step in which no bulk is
delivered (non-send steps of `per:k`, lost steps of `rand:p`, outage steps of `out:P:L`, all without `+h`; with
`lag:d` the steps before the first bulk), the Muon update of every coded matrix is restricted to the head
directions of the shared basis that the codec used for that step:

    ΔW = P_U · O · P_V,   O = Muon's update as computed today, P_U = U_h U_hᵀ, P_V = V_h V_hᵀ

with U_h, V_h the singular vectors of the head bins (the top h% of the directions). If the code has a more
natural equivalent (e.g. forming the update from the head part of the orthogonalised momentum directly), use it
and say exactly what is applied. The momentum buffer itself is updated as today. Weight decay as today. Both
datacenters must apply the same update (they share the basis and the delivery pattern). Matrices the codec does
not code, and the Adam part, are untouched. Steps in which a bulk arrives, fully or partly (`pkt`), are today's.
Log per step how many matrices were restricted, and add a CSV column for it (and the share of the update's
energy that the restriction removed, if cheap: ‖ΔW‖² / ‖O‖²).

Plumbing in `launch.sh` / `train/pretrain.py` as for the other knobs (validation, run-name tag `-gaphead`,
snapshot check).

## Unit test (new section in `tests/test_xdc_codec.py`; one debug job, 1 node × 5 min, both test files)

- `XDC_CODEC_LINK_GAP` unset or `full`: bitwise today's behaviour for per / rand / out / lag.
- `head`, on a non-delivery step: the applied update equals P_U O P_V computed independently; it is identical on
  both datacenters; its components outside the head subspace are zero to rounding; momentum equal to the `full`
  run's on that step. On a delivery step: bitwise the `full` code path given the same state.
- Mismatch flags 0; all earlier sections and `tests/test_xdc_adam.py` pass.

The debug QOS allows 2 submitted jobs per user and the lead's packed screen jobs use it; on
`QOSMaxSubmitJobPerUserLimit` retry every 60 s. Do not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend the lead's launcher `scripts/launch_l3.sh` (same frame; keep its existing ids unchanged) with:

| id | `XDC_CODEC_LINK` | with `XDC_CODEC_LINK_GAP=head` | compare |
|---|---|---|---|
| J1 | `5:acc:out:100:20` | yes | O4 (5712406) |
| J2 | `5:acc:rand:0.5` | yes | A1 (5712406) |
| J3 | `5:acc:per:2` | yes | R0 (5712406) |
| J4 | `5:acc:per:4` | yes | J5 |
| J5 | `5:acc:per:4` | no (today's code) | the control of J4 at 100 steps |

Make one snapshot of the tree after your change, check `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen`
for the five, and stop: the lead runs them as one packed job. `screen_line.py` must work for them (show the gap
mode in the link cell, as you did for hold).

## Budget

Unit test: at most three submissions of 1 node × 5 min (0.25 node-h). Nothing else.

## Records

Section "Brief L3" in `L1_link_emulator.md`; a new WORKLOG section at the very end (re-read the end first; §44 is
the lead's). Do not edit `README.md` or the BRIEF files. No commit, no push. CLAUDE.md's rules as before.

## Hand-back

What changed, exactly what update is applied in a restricted step, the unit-test job and result, the snapshot,
the five ids checked with `SUBMIT=0`, deviations, what you could not verify.
