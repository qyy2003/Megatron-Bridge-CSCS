# Brief L4: the slow-link mode: bulk every k-th step, one step late, head-only steps in between (2026-12-25)

Lead's brief for the worker of briefs L1–L3. Read `README.md` §4.3, §5.1 and §6.1 of this folder first.

## Why

What the screens have established: a bulk that is one step old when applied costs a constant +0.004 (G1); two
steps old is a cliff (G2 +0.11, and resent packets under lag in proportion, G4 / G5); steps without bulk are
harmless once the update is restricted to the head directions (J1, J2, J4). Codec B's rate cannot be lowered by
its parameter (the noise cap flattens it at 1.42 bits), so the only way to send fewer bulk bits on a slow link is
to send the bulk on fewer steps. The mode that would use the compute time on a link at half capacity is: the
bulk accumulated up to step n travels during the following compute window(s) and is applied late, with head-only
steps where none arrives. That combination has not run: `lag` and `per` do not compose in the emulator yet.

## Hypotheses

- H11: bulk every second step, applied one step late, head-only step in between (`per:2` + `lag:1` + gap head)
  stays below +0.01 over 541–600 (J3, the same without lag: +0.004; G1, lag alone: +0.004).
- H12: the same with the bulk applied two steps late is harmful (as G2), i.e. the one-step limit also holds for an
  accumulated bulk. If H12 fails (two steps late is fine when the steps in between are head-only), the cliff of G2
  comes from applying an old bulk next to a newer head every step, and a slow link has more room than we think.

## What to build

Let `per:k` compose with `lag:d` (suggested spelling `per:<k>+lag:<d>`, your call; with `acc`): the sender is
`per:k`'s (accumulate, send the bulk on every k-th coded step); the bulk sent on coded step n is applied at coded
step n + d instead of n; `XDC_CODEC_LINK_GAP=head` restricts every step at which no bulk is applied (so for
`per:2+lag:1` the bulk is applied on odd steps instead of even ones, and the even ones are head-only). Without
`XDC_CODEC_LINK_GAP=head` the same pattern must also run (today's full step on the steps without bulk).
Everything else as today; `d = 0` or no `lag` is bitwise today's `per:k`.

Unit test (new section; one debug job, 1 node × 5 min, both test files; at most three submissions): the applied
sum at step n is head_n + (bulk sent at n − d, if any), bitwise against the run without lag where that is
well-defined (as in section 12), identical on both datacenters; restricted steps are exactly those without an
applied bulk; `per:k` without lag bitwise unchanged; all earlier sections pass. The debug QOS: retry every 60 s on
`QOSMaxSubmitJobPerUserLimit`; do not touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids unchanged):

| id | link | gap head | asks |
|---|---|---|---|
| M1 | `per:2` + `lag:1` | yes | H11 |
| M2 | `per:2` + `lag:2` | yes | H12 |
| M3 | `per:4` + `lag:1` | yes | the same at a quarter of the bulk rate (J4 without lag: +0.002) |
| M4 | `per:2` + `lag:1` | no | what the head-only step is worth under lag |
| M5 | `lag:2` (every step, as G2) | yes | control for H12: does the restriction change G2? (it should not: every step has a bulk) |

If M5 is refused by your own validation (no step without bulk), make M5 `per:4` + `lag:2` with gap head instead and
say so. One snapshot after your change; check the five with `SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh
<id>-screen`; stop there. `screen_line.py` must work for them.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L4" in `L1_link_emulator.md`; a new WORKLOG section
at the very end (re-read the end first). Do not edit `README.md` or the BRIEF files; no commit, no push; CLAUDE.md's
rules as before. Hand back: what changed, the exact semantics, unit-test job and result, the snapshot, the five
ids checked, deviations, what you could not verify.
