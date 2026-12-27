# Brief L6: tests of the delay theory: whole message late, head late, damped bulk (2026-12-25, night)

Lead's brief for the worker of briefs L1–L5. Read `THEORY_link.md` of this folder first (sections 2, 3 and 5; the
predictions for these runs are written down there before the runs).

## Why

The user asked for an explanation of the link results instead of rules. The project's hop theory explains most of
them (THEORY_link.md §2), and it makes predictions for cases the emulator cannot run yet: the head late, the
whole message late, and a bulk step smaller than 1. These decide whether the head has to be sent before the step
at all, and whether "step matched to the age of the information" is the right adaptive rule.

## What to build

1. **Whole message late**: `lag:<d>+h` (your spelling if `+h` is awkward; with `acc`): the complete decoded
   message of coded step n (head and bulk) is applied at coded step n + d; steps n ≤ d apply nothing from the
   codec for the coded matrices (state what the optimizer does on those steps: suggestion, as `lag` does for its
   first steps but for the whole message, i.e. Muon steps on its momentum alone; say if you choose otherwise).
2. **Head late, bulk on time**: `headlag:<d>` (your spelling): head piece of step n applied at n + d, bulk piece
   of step n applied at n.
3. **Bulk step factor below 1 and without gaps**: let `XDC_CODEC_LINK_CATCHUP=<c>` accept 0 < c < 1 as well, and
   make it usable when every step has an applied bulk (`lag:d`, and a link with no impairment, e.g. `per:1` if
   that is the cleanest carrier): update = −lr·[H + c·(O − H)] on every step with an applied bulk, H = P_U O P_V as
   today. Today it needs `XDC_CODEC_LINK_GAP=head`; keep that requirement if it is simplest (with `lag:d` or
   `per:1` plus gap head only the first d steps are head-only), or lift it; say which.

Everything that exists must stay bitwise unchanged (no knob / c = 1 / d = 0).

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): for 1 and 2 the
applied sum at step n against the run without lag, as in sections 12 and 14 (head_{n−d} + bulk_{n−d}; head_{n−d} +
bulk_n), identical on both datacenters; for 3 the update H + c(O − H) with c = 0.5 on every bulk step and bitwise
the old path at c = 1; all earlier sections pass. Debug QOS: retry every 60 s on `QOSMaxSubmitJobPerUserLimit`; do
not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids unchanged):

| id | link | step | asks |
|---|---|---|---|
| Q1 | whole message one step late | full | does the head have to be current? (G1: bulk alone late, +0.004) |
| Q2 | whole message two steps late | full | the same at two steps (G2: +0.111) |
| Q3 | head one step late, bulk on time | full | isolates the head |
| Q4 | no impairment (every step has an on-time bulk) | bulk factor 0.5 | the h c² law below 1: predicted −0.013 at once |
| Q5 | bulk two steps late (`lag:2`) | bulk factor 0.5 | does a damped step make an old bulk usable? (G2: +0.111) |

One snapshot after your change; check the five with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen`;
stop there (the lead submits them as one packed job). `screen_line.py` must work for them.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L6" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before (W&B key only in `config.sh`, submodules only via patches, static checks and
`SUBMIT=0` before any submission). Hand back: what changed, the exact semantics of the three additions (including
the first d steps), unit-test job and result, the snapshot, the five ids checked, deviations, what you could not
verify.
