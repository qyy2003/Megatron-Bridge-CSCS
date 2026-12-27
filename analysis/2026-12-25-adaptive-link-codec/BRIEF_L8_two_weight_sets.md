# Brief L8: own gradient now with two weight sets (2026-12-25, night)

Lead's brief for the worker of briefs L1–L7. Read `THEORY_link.md` §6 and your own section "Brief L7" first.

## Why

`own:<d>` (brief L7) emulates datacenter A's view with one weight set. In reality the two datacenters step on
different gradients, so their weights separate. In the toy (`scripts/two_replica_toy.py`, `data/two_replica_toy.txt`)
this is the scheme's only real cost: the distance grows slowly without bound if never reconciled, and averaging the
weights every 50 steps holds it. The scheme is only usable if that holds on the real model. This brief makes the
emulation honest: each emulated datacenter keeps its own Muon weights and optimizer state.

## Hypotheses

- H17: with two weight sets and the other's part d = 1 or 2 steps late, the gap to the reference over 541–600 is
  below +0.01, as (if) the one-weight-set screens R1 / R2 show.
- H18: the distance between the two weight sets stays small against the weights' own movement over 100 steps
  without averaging, and periodic averaging does not cost loss.

## What to build

A link mode (suggested `XDC_CODEC_LINK=<h>:acc:own2:<d>`, your spelling) for the Muon matrices the codec codes. Each
emulated datacenter X ∈ {A, B} with own uncoded gradient x_n applies

    G^X_n = x_n − x_{n−d} + ĝ_{n−d}      for n > d,        G^X_n = x_n      for n ≤ d

where ĝ_n is the decoded mean of today's plain codec at step n (both messages, B:1.4 + EF; the senders, residuals
and bits unchanged). So every datacenter steps on its own gradient at once and d steps later swaps it for the
agreed decoded mean; both end up having applied the same total Σ ĝ_s except for their last d own gradients. The
two datacenters' Muon weights and momenta of the coded matrices are then different, and must be allowed to be:
the optimizer state is per datacenter as it already is per rank; nothing may force them equal except the averaging
below.

- **Weight averaging** (suggested `XDC_CODEC_LINK_AVG=<R>`; 0 or unset = never): after the optimizer step of every
  R-th coded step, replace the coded matrices' weights on both datacenters by their mean. Momentum is not averaged
  (say if that is harder to leave than to do).
- **Everything else stays common**: uncoded matrices and the Adam part exchange exactly as today (their gradients
  are computed at each datacenter's own weights and averaged, so their weights stay identical).
- **Codec basis, bins, noise estimates**: they must be identical on both datacenters. Use a shared shadow of
  today's proxy built from the decoded means ĝ (as the plain codec would have it). In reality that shadow is d
  steps late; using it on time is an accepted emulation shortcut that affects the quantiser only. Say exactly what
  you used.
- **Diagnostics** (CSV columns): `wdist` = ‖W^A − W^B‖_F / ‖W^A‖_F over the coded matrices (after the step, before
  an averaging), and `wmove` = ‖W^A_n − W^A_{n−1}‖_F / ‖W^A_n‖_F, so the distance can be read in units of one step.
  The logged training loss is the usual mean over all ranks, i.e. the mean of the two datacenters' losses; if the
  log can cheaply show the two separately, add it, otherwise not.
- Full Muon step every step. No gap head, catch-up or hold with this mode.
- Must work for the screens (no checkpoint save). For a run that saves or evaluates, state what is saved or
  evaluated (which datacenter's weights); it is fine to refuse saving in this mode for now.

Everything that exists must stay bitwise unchanged.

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): per
datacenter the applied gradient equals x_n − x_{n−d} + ĝ_{n−d} (d = 1, 2, 8) to bf16 rounding against independent
copies; the two datacenters' applied totals agree up to the last d own gradients; the weights of the two do
differ after some steps (wdist > 0) and are bitwise equal right after an averaging step; uncoded and Adam
parameters stay bitwise equal across the datacenters; all earlier sections pass. Debug QOS: 2 submitted / 1
running per user and the lead has jobs queued there: retry every 60 s on `QOSMaxSubmitJobPerUserLimit`; do not
touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids, the `REF` id and the `-fast8` mode unchanged; the script now ends in
`./launch.sh train $NODES 1T`):

| id | mode | averaging | asks |
|---|---|---|---|
| S1 | own2, 1 step late | never | H17, H18 |
| S2 | own2, 2 steps late | never | H17, H18 |
| S3 | own2, 2 steps late | every 25 steps | what averaging does |
| S4 | own2, 4 steps late | every 25 steps | H18 at a longer delay |
| S5 | own2, 8 steps late | every 25 steps | the same |

One snapshot after your change; check the five with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen`
and S2 also with `<id>-fast8` (8 nodes, 32 ranks, 16 per datacenter: the mode must not assume 4 ranks per
datacenter); stop there. `screen_line.py` must work for them and should show the last `wdist` and the mean
`wmove`.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L8" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before (W&B key only in `config.sh`, submodules only via patches, static checks and
`SUBMIT=0` before any submission). If the two-weight-set emulation turns out not to be possible in this code
without a larger change (for example because something re-synchronises the parameters), stop and hand back what
blocks it instead of working around it. Hand back: what changed, the exact semantics (shadow basis, averaging,
what stays common), unit-test job and result, the snapshot, the ids checked, deviations, what you could not
verify.
