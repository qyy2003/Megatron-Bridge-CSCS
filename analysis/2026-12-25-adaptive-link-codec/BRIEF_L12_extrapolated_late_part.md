# Brief L12: extrapolate a late part by its lateness (2026-12-26)

Lead's brief for the worker of briefs L1–L11. Read `THEORY_link.md` §14 of this folder first: it derives why one
step of lateness is free (the late part runs on on-time heavy-ball momentum) and why the second step is a real
delay.

## Why

The same algebra says how to buy more steps. Feed the optimizer, for a part that is d steps late, the linear
extrapolation

    x_n = b_{n−d} + κ · (b_{n−d} − b_{n−d−1})

instead of b_{n−d}. For a slowly changing gradient (slope s per step) the Muon input of that part then is
g_n − (18.05 + d − κ) s, against g_n − 18.05 s for on-time Nesterov and g_n − 19 s for on-time heavy ball. So
κ = d restores Nesterov's timing and κ = d − 1 gives heavy ball's (for d = 1, κ = 0: the identity of §14). The
price is noise: the fresh term's batch noise grows by √((1+κ)² + κ²), and the part's period-2 component is
multiplied by (1 + 2κ). Over a run the applied total is unchanged (the extra terms telescope). This is the
"predicted gradient" the user asked about, with a derivation.

## Hypotheses (gap to the reference over 541–600; measured so far: bulk 1 late +0.0041, 2 late +0.111, 3 late not
run at full step)

- H26: bulk 2 steps late with κ = 1 is near the heavy-ball level (+0.004 to +0.02) instead of +0.111.
- H27: bulk 1 step late with κ = 1 is below +0.0041 (Nesterov's timing back), unless the amplified noise or the
  tripled wrong-sign period-2 part of the bulk costs more than the timing gains.
- H28: κ = d − 1 or κ = d is the best extrapolation for lateness d; κ too small leaves a delay, κ too large adds
  noise.

## What to build

A knob (suggested `XDC_CODEC_LINK_EXTRAP=<κ>`, a number ≥ 0; 0 or unset = today) for the link modes with a late
piece of the decoded mean:

- `lag:<d>` (head on time, bulk d late): the bulk applied at step n is
  B_{n−d} + κ · (B_{n−d} − B_{n−d−1}), with B_s the bulk piece of step s as it is applied today (a matrix, cut in
  the basis of its own step). While B_{n−d−1} does not exist yet, κ acts as 0.
- `ownhead:<d1>+tail:<t>:<d2>` and `ownhead2:…+tail:…`: the same for the tail piece only,
  T_{n−d2} + κ · (T_{n−d2} − T_{n−d2−1}); the middle band and the head as today.
- The senders, residuals, bits, basis and noise estimates unchanged; the extrapolation is done where the late
  piece is applied. Keep one more slot in the ring.
- Without the knob everything is bitwise unchanged.

Unit test (new section; one debug job, 1 node × 5 min, use your `PARALLEL=1` runner if needed; at most three
submissions): the applied gradient against independent copies for `lag:1`, `lag:2`, `lag:3` with κ = 1 and 2 and
for `ownhead:1+tail:25:2` with κ = 1; the run total equals today's total plus κ times the last applied piece minus
κ times the first (the telescoped sum); κ = 0 bitwise today's; all earlier sections pass. Debug QOS: several of
the lead's jobs are queued, so the unit test may wait an hour or more; retry every 60 s on a refusal and do not
touch anyone's jobs.

## Runs: screens only, not submitted by you

Extend `scripts/launch_l3.sh` (existing ids and modes unchanged):

| id | link | κ | asks |
|---|---|---|---|
| E1 | `5:acc:lag:1` | 1 | H27 |
| E2 | `5:acc:lag:2` | 1 | H26 (heavy-ball timing) |
| E3 | `5:acc:lag:2` | 2 | Nesterov timing at two steps |
| E4 | `5:acc:lag:2` | 0.5 | H28 |
| E5 | `5:acc:lag:3` | 2 | heavy-ball timing at three steps |
| F1 | `5:acc:ownhead:1+tail:25:2` | 1 | W1 was +0.031 |
| F2 | `5:acc:ownhead:1+tail:25:4` | 3 | W2 was +0.089 |
| F3 | `5:acc:ownhead:1+tail:50:4` | 3 | W4 was +0.027 |
| F4 | `5:acc:lag:4` | 3 | four steps late |
| F5 | `5:acc:lag:3` | 3 | Nesterov timing at three steps |

One snapshot after your change (it must contain L10 and L11); check the ten with
`SUBMIT=0 SRC_SNAPSHOT=<it> scripts/launch_l3.sh <id>-screen` and E2 also with `-fast8`; stop there.
`screen_line.py` must show κ.

## Budget, records, hand-back

Unit test at most 0.25 node-h, nothing else. Section "Brief L12" in `L1_link_emulator.md`; a new WORKLOG section at
the very end (re-read the end first). Do not edit `README.md`, `THEORY_link.md` or the BRIEF files; no commit, no
push; CLAUDE.md's rules as before. Hand back: what changed, the exact semantics (first steps, what is kept in
memory), unit-test job and result, the snapshot, the ids checked, deviations, what you could not verify.
