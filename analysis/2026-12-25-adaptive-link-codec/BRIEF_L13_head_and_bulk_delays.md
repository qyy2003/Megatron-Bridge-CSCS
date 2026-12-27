# Brief L13: separate lateness for the head and for the rest (2026-12-26)

Lead's brief for the worker of briefs L1–L12. Read `THEORY_link.md` §14 and §16 of this folder first.

## Why

§14: a part one step late runs on on-time heavy-ball momentum, so the bulk may be one step late (+0.004). §16: for
a hopping direction the gradient alternates every step, so its Muon input d steps late is (−1)^d times the
on-time input: wrong sign at one step (+0.077), but exactly right at two. If the head tolerates an even lateness,
the design needs neither a message before the step nor the own gradient: head two steps late, everything else one
step late, both from the common decoded mean, one weight set, nothing diverges. `headlag:<d>` (head late, bulk on
time) exists and its screens are queued (pack K); what is missing is the head and the bulk late by different
amounts.

## Hypotheses (gap to the reference over 541–600)

- H29: head two steps late with the bulk one step late is below +0.02 (bulk one late alone: +0.004; whole message
  one late: +0.274; whole message two late: +0.790).
- H30: with an extrapolation of the head that respects the alternation the cost falls further (see the knob
  below); and with the Adam part one step late (1-bit) on top it stays where it is.

## What to build

A link pattern with separate lateness for the head and for the bulk of the decoded mean (suggested
`XDC_CODEC_LINK=<h>:acc:headlag:<dh>+lag:<db>`, dh ≥ 1, db ≥ 1; your spelling), one weight set, no own gradient:

    G_n = H_{n−dh}(ĝ_{n−dh}) + B_{n−db}(ĝ_{n−db})

with H and B the head and bulk pieces of the decoded mean as `lag` / `headlag` cut them (each in the basis of its
own step). A piece that cannot have arrived yet applies nothing. `headlag:<dh>` alone (bulk on time) and `lag:<db>`
alone (head on time) stay bitwise as they are; dh = db must equal `alllag` bitwise if that is cheap to guarantee,
otherwise say how it differs.

`XDC_CODEC_LINK_EXTRAP=<κ>` (brief L12) keeps applying to the bulk piece only. Add a second knob for the head
(suggested `XDC_CODEC_LINK_HEXTRAP=<κh>`): the head applied at step n is
H_{n−dh} + κh · (H_{n−dh} − H_{n−dh−2}), i.e. an extrapolation over two steps, which keeps the phase of a
period-2 signal (the one-step difference would amplify the alternation instead). 0 or unset = off.

The Adam-part link (`XDC_ADAM_LINK`) must combine with it as with the other patterns.

Unit test (new section; one debug job, 1 node × 5 min with your `PARALLEL=1` runner; at most three submissions):
the applied gradient against independent copies for (dh, db) = (2, 1), (2, 2), (4, 1), (3, 1), with and without
κh = 1; `headlag:2`, `lag:1`, `alllag:2` bitwise unchanged; all earlier sections pass. The debug queue holds many of
the lead's jobs: the unit test may wait well over an hour; retry every 60 s on a refusal; do not touch anyone's
jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids and modes unchanged; the lead added ids H1–H8 and K1–K5):

| id | head late | bulk late | extra | asks |
|---|---|---|---|---|
| L1 | 2 | 1 | – | H29 |
| L2 | 2 | 1 | Adam part 1-bit (S + EF), one step late | the whole system with nothing before the step, one weight set |
| L3 | 4 | 1 | – | does the phase hold over four steps |
| L4 | 3 | 1 | – | control: the wrong phase |
| L5 | 2 | 2 | bulk extrapolated κ = 1 | two-step budget for everything |
| P1 | 2 | 1 | head extrapolated κh = 1 | H30 |
| P2 | 2 | 1 | head 25% (`25:acc:…`) | a larger head two late |
| P3 | 2 | 1 | head 2% (`2:acc:…`) | a smaller head |
| P4 | 4 | 2 | bulk extrapolated κ = 1 | a slow link: nothing within two steps for the head's slot |
| P5 | 2 | 1 | bulk extrapolated κ = 1 | Nesterov's timing back for the bulk on top of L1 |

One snapshot after your change (it must contain L10–L12); check the ten with
`SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen` and L1 and L2 also with `-fast8`; stop there.
`screen_line.py` must work for them and show both latenesses.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L13" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before. Hand back: what changed, the exact semantics, unit-test job and result, the
snapshot, the ids checked, deviations, what you could not verify.
