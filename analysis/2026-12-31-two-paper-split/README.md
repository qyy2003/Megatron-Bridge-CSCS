# Two papers from one project: claim split and SIGCOMM experiment list (2026-12-31)

Desk document, written on the local machine. No job, no new measurement. WORKLOG §80, corrected in §81.

Purpose: the user proposed two complementary papers, an ICML paper on what Muon's gradient needs and a
SIGCOMM paper on a cross-datacenter exchange built on it. Section 0 is the state after the pull of
2026-12-31. Part 1 gives the rule that keeps the papers apart, Part 2 assigns every result to one paper,
Part 3 says what the systems paper still needs beyond brief N.

Deadlines: ICML abstract 2027-01-14, paper 2027-01-22. SIGCOMM paper 2027-02-02 (AoE, hard).
`BRIEF_N.md` names NSDI as the venue. The user confirmed on 2026-12-31 that the target is SIGCOMM.

## 0. State after the pull (2026-12-31 15:30)

The first version of this document (14:40) was written on commit `83980c6`, before brief G's results and
brief N were in the repository. Commit `bd49773` brought both. Parts 2 and 3 below are corrected for it.
Sources: `2026-12-28-review-holes/README.md`, `2026-12-30-nsdi-wan-systems/README.md` and `BRIEF_N.md`.
The cluster was not queried from this machine: "pending" means pending in the committed records.

### 0.1 Brief G is run; what came back

| part | result | consequence |
|---|---|---|
| G1 delays on exact gradients, 3 seeds | top 5% one step late +0.0502 / +0.0496 / +0.0497; other 95% +0.0024 / +0.0019 / +0.0019; ratio 21–26 | the timing rule no longer rests on runs inside a codec. Both papers can use it |
| G1.4 two steps of delay (100 steps) | head +0.144, bulk +0.100; ratio 1.3–1.6 | one step is the only slack |
| G3.2 delays from step 2,000, constant rate and under decay | ratio 12–13 at constant rate; under decay both costs fall with the rate and the ratio stays near 7–8 while lag-1 goes to 0 | the schedule holds under decay. The expectation that the ratio goes to 1 failed |
| G2.1 band-wise sign (`SB`) on 3 seeds | `SB` − `S` = −0.0073 / −0.0078 / −0.0078 | holds from step 500 |
| G3.3 `SB` from step 2,000 | `SB` is not below `S` at constant rate (+0.001 to +0.003 above) | the advantage does not last |
| G2.5 `SB` with two clocks | +0.076 at 901–1,000 at 0.53 bits (B with the same clocks: +0.004 at 0.77 bits). No code fault found | `SB` has no low-rate mode |
| G4 basis every K steps, `SB` | K = 10 ends +0.0041 above K = 1, K = 50 +0.0023; codec time 1.32 → 0.50 → 0.46 s per step | a kept basis costs `SB` its lead |
| G5c codec from step 1 | B stays within +0.013 and ends +0.0045. `SB` is +0.235 over steps 41–60, then ends −0.0086 | B is safe from initialization; `SB` has a burst before the flip |
| G0 early dip | not tied to the oscillation: B keeps lag-1, `SB` nearly removes it, both dip | the draft's explanation of the dip does not hold |
| G5a learning rate 1.5e-4 / 3e-4 / 6e-4 | the flip comes at the same summed learning rate (about 1e-3); 6e-4 is ahead of 3e-4 to step 1,000 | 3e-4 is not the optimum for Muon |
| G6 AdamW at three rates | both optimizers are best at 6e-4; AdamW − Muon in validation is +0.224 at 3e-4 and +0.125 at 6e-4 | the 3e-4 comparison overstates Muon's lead by about 44% |
| G5b plain Transformer | feasible with overrides; top 1% holds 0.98 of the energy; four runs from step 500 submitted | results not in the repository |
| G2.4 `SB` / `S` on 9B | memory smoke passed, runs queued | results not in the repository |
| G6 band noise under AdamW | not run (the port is 1.5–2 days) | – |

### 0.2 Brief N exists and is partly run

Budget 100–180 node-h. It covers most of the experiment list of this document's first version.

| part | what | state in the repository |
|---|---|---|
| N1 | whole system with nothing before the step: head from 6 of 8 microbatches, bulk one step late, 1-bit Adam part one step late | 8-node run to step 908: flat at +0.008 to +0.009 over B:1.4 + EF, 1.49 bits (Muon part), +0.12 s per step. 2-node pairs with validation and the continuation to 2,000 pending |
| N2a | 9B: bulk one step late against head one step late | both long runs queued (lean support for the late head was built) |
| N2b | 35B census of cross-datacenter calls and injected round-trip time | **done.** 797 calls per step on stage 0, 672 of them tiny router all-reduces. At 50 ms: +40.6 s per step; with those made local +6.3 s. At 10 ms: +8.1 s against +0.9 s. Local statistics cost about 1e-4 of loss after 11 steps |
| N4c | GPU time of `SB` with a kept basis | **done.** Share of the step at K = 1 / 10 / 50: 0.8B 9.0 / 1.6 / 1.0%, 9B 17.4 / 5.6 / 4.8%, 35B 14.1 / 2.4 / 1.3% |
| N3a | policy switch inside a run, blackouts, bursty loss | built, unit-tested; three runs queued |
| N4a | periodic averaging (Local-Muon, H = 10 / 30 / 100) | built; four runs queued |
| N4b | batch 128 and 2,048 against 512 | batch-2,048 smoke passed; long runs queued |

### 0.3 What this changes

1. **The codec for the system is open again.** The first version proposed `SB` because it is one bit and
   needs no entropy coder. It now fails in three places a system needs: two clocks, a kept basis, and the
   first 60 steps. B:1.4 + EF passes all three but costs 9.4 s per step on 9B in the training loop, and no
   fast implementation of B was measured (N4c measured `SB`).
2. **The head snapshot replaces the own head.** N1 gives "nothing crosses before the step" with one weight
   set at +0.0003 to +0.0014 over head-first. The own head with two weight sets (+0.012, rising) is left as
   an outage fallback only.
3. **Still missing after brief N:** bytes on a wire and a measured step time on a limited link. Every part
   of N runs in the emulator or is a census or a benchmark.
4. **For the ICML paper:** 3e-4 is below the best rate for both optimizers, and the dip's explanation is
   wrong. Both need text changes, not runs.

## 1. The rule that keeps the papers apart

**What SIGCOMM's pages say** (call for papers and submission page, read 2026-12-31):

- Forbidden: submitting "the same work simultaneously to multiple venues".
- arXiv and technical reports count neither as prior publication nor as concurrent submission.
- Double-blind. Own work is cited in the third person.
- The pages give no way to disclose one's own paper that is under review elsewhere.
- 12 pages of body, appendices unlimited, no author response.
- The core material must be understandable by most networking researchers.

ICML's dual-submission policy was not re-read today. **Check it before 2027-01-14.**

**The rule I derive from this** (my reading, not a statement of either venue):

1. No figure, table or run appears in both papers.
2. Each paper's contribution list stands if the other paper is deleted.
3. The SIGCOMM paper cites the ICML paper for the two rules, in the third person, and spends at most half a
   page restating them.
4. The ICML paper keeps its sentence "we do not claim a communication system" and adds nothing about links.

**How SIGCOMM can cite a paper that is under review.** Two ways:

| way | what it needs | risk |
|---|---|---|
| ICML paper on arXiv before 2027-02-02, cited by title | ICML must allow preprints (check) | reviewers of both papers can find the authors; SIGCOMM asks only for a "good-faith effort" |
| cite as "anonymous, under submission" and ask the SIGCOMM chairs how to supply it | a mail to the chairs' address on the submission page | the chairs may answer late or say no |

Recommendation: arXiv, if ICML's policy allows it. **The user's decision.**

**The risk the split does not remove.** A SIGCOMM reviewer who has read the ICML paper may say that the insight
is already published and the rest is engineering. The answer has to be in the evaluation: things the ICML
paper cannot show, namely measured step time on a shaped link, behaviour in outages, two real weight sets,
and a second or third model size.

## 2. Claim split

"Today" says what evidence exists. Folder names are under `analysis/`.

### 2.1 ICML only

| claim | today | where |
|---|---|---|
| The loud part is a period-2 oscillation from step ~57 | 0.8B, 9B, 3 seeds | draft §3; `2026-12-14-signal-consistency` |
| Precision rule: equal noise costs 4.6× more in the bottom half than in the top 1% | 2 seeds, 4 energies; 9B 3.1× | draft §4; `2026-12-27-programme-additions` F1, F4 |
| No band can be removed | single runs to 1,500 | draft §4.3; `2026-12-24-band-noise-baselines` |
| One step late: top 5% +0.050, other 95% +0.002 | exact gradients, 3 seeds (G1); from step 2,000 and under decay (G3.2) | draft §5 (still quotes the in-codec runs); `2026-12-28-review-holes` |
| The identity N_{t−1} = M_t + (1 − μ)(G_{t−1} − G_t), its heavy-ball check, no second step | 100–500 steps | draft §5; `THEORY_link.md` §14 |
| Relay toy; head late by 1 to 4 steps (+0.08 … +0.22) | 100-step screens | draft §5; pack K |
| Codec comparisons as a test of the rules: band-wise sign against entry-wise sign, noise-level against uniform, top-k, rank-r, seeds, horizon, 9B | 3 seeds for four codecs; `SB`'s lead is gone from step 2,000 (G3.3) | draft §6 |
| Clock map (which head size allows which bulk clock) | 200-step runs, two at full length | draft §5, table `tab:clock` |
| AdamW contrast, decay probe, scope | one run each | draft appendix; `2026-12-24-adam-profiles-decay` |

### 2.2 SIGCOMM only

None of these is in the ICML draft (checked by search on 2026-12-31: no mention of own gradient, outage, two
weight sets or the Adam part).

| claim | today | where |
|---|---|---|
| One ratio decides the step time: ρ = what the link carries in one step time / traffic of one step | simulator only | `SIM3_report.md` |
| Policy table: everything before the step, head first, own head, own gradient for everything | simulator for time; 0.8B emulator for loss | `REPORT_adaptive_link.md` §4 |
| Head from the datacenter's own gradient: nothing crosses before the step | +0.004 with one weight set; +0.012 and rising with two | packs V, H |
| Two real weight sets and what the logged loss means | 444 steps | `THEORY_link.md` §13 |
| Outage: own gradient for everything, or hold the step; never step through | 100-step screens | packs R, S, O |
| Partial delivery: a resent part on an on-time bulk costs nothing, on a late bulk it costs | 100-step screens | packs G, P |
| The Adam part (tied embedding, 254M of 773M values): 1 bit, one step late | 500 steps with validation | pack Y; 5712401, 5713394 |
| Rejected designs: later deadlines for low ranks, catch-up steps, extrapolating a late part | 100-step screens | `REPORT_adaptive_link.md` §5 |
| Head from a partial batch (6 of 8 microbatches): nothing before the step, one weight set | 8-node run to step 908, flat at +0.008 to +0.009 with the 1-bit late Adam part (N1) | `2026-12-30-nsdi-wan-systems` |
| Round trips per step: 672 tiny router all-reduces dominate; local statistics remove them | 35B, measured with injected delay (N2b) | same |
| What a WAN does: bytes per step, round trips per step, measured link behaviour | desk model and survey | `2026-12-22-wan-link-model`; campaign README §1.1 |
| Baseline: Dion's low-rank exchange (3–11× less traffic, trails Muon) | 35B, 9B, 0.8B | `2026-10-28-dion-xdc` |

### 2.3 Results both papers want

| result | recommendation | why |
|---|---|---|
| Two clocks (`2:5:hold`, 0.77 bits, +0.0040 on 3 seeds) | ICML keeps the runs. SIGCOMM uses the mode for ρ < 1, cites it, and measures only what is new: step time and switching into it | it is already in draft §5 and §6 with seeds and horizon |
| Bulk two steps late (+0.11) | ICML keeps this one number. The table by rank band (packs W, X) goes to SIGCOMM as a rejected design | ICML needs "no second step"; SIGCOMM needs "no deadline by rank" |
| How often the basis must be recomputed (G4 loss, N4c time) | SIGCOMM | it is a cost question. ICML keeps its limitation sentence |
| The codec itself | ICML compares codecs. SIGCOMM fixes one and reports its bytes and its time per step, no loss comparison between codecs. Which one is open (section 0.3) | avoids a shared table |
| 35B observations | ICML states its scope. SIGCOMM needs one 35B run of its own | – |

**The user's decision:** the first and third rows. The alternative for the first is to take two clocks out of
the ICML draft, which costs it a section that is already written.

### 2.4 One-sentence claims

- ICML (as the draft): under Muon, precision is needed where the gradient is quiet and promptness where it is
  loud.
- SIGCOMM (to be filled by measurement): a gradient exchange with two deadline classes keeps a WAN link off
  the training step's critical path. Step time stays within X% of a run without a link whenever the link
  carries one step's traffic per step, at a loss cost of Y, and training does not stall in an outage.

## 3. What the SIGCOMM paper needs beyond brief N

The first version listed a prototype P0–P5 and experiments E0–E9. Brief N already covers most of them:

| first version | covered by | left |
|---|---|---|
| E1 codec time per step | N4c (done, `SB` only) | the same for B, if B is the codec |
| E2b second model size | N2a (9B, loss only) | measured step time at 9B |
| E3 outage and policy switch | N3a | – |
| E4 loss and round-trip time | N3a part 3; N2b (done) | – |
| E6 periodic-averaging baseline | N4a | – |
| E9 head snapshot | N1 | – |
| E5 two weight sets to step 2,500 | superseded by the head snapshot (section 0.3) | only if own head stays as a mode |
| E0 prototype reproduces the emulator | **nothing** | all of it |
| E2 measured step time against link capacity | **nothing** (N4b varies the batch, not the link) | all of it |
| E7 ablations on the prototype | emulator screens exist | – |
| E8 timing rule at 35B | **nothing** (N2b is a census) | one run |

### 3.1 Is brief N's budget needed?

Yes, nearly all of it. It is the systems paper's evidence, and most is already submitted.

| part | node-h (brief) | verdict | why |
|---|---:|---|---|
| N1 | 18–22 | keep | the paper's headline loss number; needs the 2-node pair with validation and the run to 2,000 |
| N2a | 28–38 | keep | the only second scale for the timing rule |
| N3a | 12–15 | keep | the first policy switch inside a run |
| N4a | 10–12 | keep | the baseline a reviewer asks for first |
| N2b, N4c | 5 + 3 used | done | – |
| N4b batch 128 | about 5 | keep | cheap |
| N4b batch 2,048 | 21 worst case | first to cut if the queue is short | it shows how ρ moves with the batch, which the paper can state from step times alone |
| N2b `SB` smoke on 35B | part of 10–20 | drop | `SB` is no longer the likely codec |

### 3.2 What to add

| id | what | why | node-h (my estimate) |
|---|---|---|---:|
| A1 | Transport: the coded exchange as real byte streams over sockets between the two node groups, with a user-space shaper (rate, delay, loss, outage trace). First check: an unlimited link reproduces the emulator's losses | without it no step time in the paper is measured | 3 for the checks |
| A2 | Measured step time and loss against link capacity at 0.8B: everything before the step, head first, head snapshot; ρ = 10, 2.5, 1.1, 0.64 | the paper's main figure; today it is a simulator | 25–30 |
| A3 | The same at 9B for two policies and two links, 300 steps | a measured step time at a second size | about 46 |
| A4 | One 35B run of the schedule against its control, 100 steps, with the tiny collectives local | N2b shows the round trips, not the loss | about 40 |
| A5 | Codec decision: time per step of a fast B at the 9B and 35B shapes, or `SB` with a fix for its three failures | section 0.3 | about 5 |

A1 assumes kernel traffic shaping is not available to users on Daint: **not checked**.

**What A1–A3 can show (the user's question of 2026-12-31).** Daint has no wide-area link, so these are a real
implementation on an emulated link. They show that the system works end to end and give measured step times
under a set capacity. They do not show TCP's behaviour on a long path with loss, cross traffic or path
changes. To close that gap without GPUs:

| id | what | state |
|---|---|---|
| A6 | Replay over a real path: a stand-in for the trainer on two machines at different sites sleeps for the recorded compute time, sends the recorded bytes per class over real TCP and waits at the deadlines. Measures step time, deadline misses and stalls on a real path | the user: a second site may be available later, not on 2026-12-31. Brief T records the traffic the replay needs |

A1–A3 are written as a worker brief: `BRIEF_T_transport.md` (debug partition only, 30 node-h worst case).

### 3.3 What I expect from the additions (written before any run)

| id | expectation | if not |
|---|---|---|
| A1 | the transport matches the emulator within the repeat difference (about 1e-4 per step) | the emulator's loss costs must be re-measured on the transport |
| A2 | head first within 2 points of the simulator's slowdown (+0.8% at ρ = 10, +3.4% at ρ = 2); head snapshot within 1% of no link for ρ ≥ 1 | report the measured numbers; the simulator leaves the paper |
| A3 | the 9B loss costs are below the 0.8B ones, as for band noise (0.5 to 0.7 times) | the rule is stated per model size |
| A4 | unknown. The oscillation is weak in the routed experts at batch 512 | the claim is stated for dense models and large batches |
| A5 | a fast B costs under 5% of a 9B step with the basis kept for 10 steps | the codec is the bottleneck below ρ ≈ 2 |

### 3.4 Order

| by | what |
|---|---|
| 2027-01-07 | A1 built and checked; A5 measured; brief N's pending runs read |
| 2027-01-12 | **Decision point.** If A1 has not reproduced the emulator, the paper would rest on emulation: stop and decide with the user |
| 2027-01-14 | A2 submitted. ICML abstract |
| 2027-01-22 | A3 submitted. ICML paper |
| 2027-01-29 | A4 in; last run |
| 2027-02-02 | SIGCOMM paper |

### 3.5 Brief T is run (read 2027-01-01; `2026-12-31-wan-transport/README.md`, WORKLOG §84, §85)

T0–T4 done on the debug partition, 16.96 of 30 node-h; T5 (Adam part, head snapshot) not started. The code is
not committed (`2026-12-31-wan-transport/data/t_worktree.diff`).

- **The system works.** What the receiver decodes from the bytes equals the all-reduce bitwise (unit test, and
  0 differing elements in the in-job comparison). The 8-node head-first run is within ±0.0004 per 100 steps
  of the emulator's G1-fast8, also while the link is limited.
- **Measured slowdown against ρ (0.8B, 8 nodes, Muon matrices only):**

  | ρ (about) | everything before the step | head first | simple model, head first |
  |---|---|---|---|
  | 10 | +13.4% | +1.2% | +0.9% |
  | 2.4 | +55.9% | +5.8% | +3.4% |
  | 1.05 | +129% | +20.4% | +7.8% |
  | 0.6 | +222% | +96% | +58% |

- **Why the numbers are above the simple model** (properties of this prototype, not of the schedule): the
  exchange runs once per bucket group (4–5 blocking head exchanges per step); the capacity is split between
  rank pairs by coded values, so the slowest pair sets the step; the bulk is needed at the next step's first
  exchange call, so it has 2.17 s of a 2.87 s step (my recomputation from `data/traffic_head_first.jsonl`),
  not the whole step.
- **Delay:** 50 ms one-way adds 0.28 s per step, about 5.5 delays, for the same first reason.
- **Packing:** fixed width costs 3.5–4.8 wire bits per value against 1.45 entropy-counted. The ρ axis is
  consistent; a capacity in Mbit/s is 2.4–3.3 times what an entropy coder would need.
- **Cost on an unlimited link:** the wire run is 5–8% slower per step than the emulator (packing, decoding,
  host copies; not optimized).

Before these tables are a paper figure: the link shared by demand, each bulk frame awaited only when its own
matrices are coded again, one wait for the head per step, the Adam part on the wire, then both policies
again twice each with unlimited blocks between the limited ones. Written as a worker brief on 2027-01-01:
`2026-12-31-wan-transport/BRIEF_T2.md` (debug partition only, 25 node-h worst case; WORKLOG §86).

## 4. Open decisions for the user

1. arXiv for the ICML paper before 2027-02-02 (section 1).
2. Two clocks stay in ICML; the basis interval goes to SIGCOMM (section 2.3).
3. A second site for the replay (A6): the user said on 2026-12-31 that one may be available later.
4. The codec for the system: B:1.4 + EF, or `SB` (sections 0.3 and 3.2, A5).
5. Done 2026-12-31: the transport brief is written and pushed for the cluster session (`BRIEF_T_transport.md`).
