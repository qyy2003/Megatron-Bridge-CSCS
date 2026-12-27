# Brief L1: what does a bad link do to training? Link impairments inside the codec emulation (2026-12-25)

Budget: **60 node-h worst case** (nodes × walltime of everything submitted), of a 100 node-h grant for this
campaign. Folder: `analysis/2026-12-25-adaptive-link-codec/`. WORKLOG: new section §40. `CLAUDE.md` rules apply
(Slurm only, static checks and `SUBMIT=0` before every submission, smallest job first, WORKLOG row per job, hand
back after submitting, no commit).

## Why

The user's question: on a real WAN the bandwidth and latency change over time and packets get lost. Does the codec
have to adapt, and how? Before designing a controller we need the **tolerance surface**: how much of the message
may be late or lost, in which pattern, before training suffers. Known so far (two clocks,
`analysis/2026-12-22-codec-two-clock/README.md`): with the top 5% of the directions ("head") sent every step, the
rest ("bulk") can come every second step (`2:5:hold`, +0.0040 at 0.77 bits); every fourth step fails (+0.025
after 15 steps); a 1% head fails. All of that is periodic and loss-free. A real link gives random packet loss,
bursts (outages) and loss of the head too. This brief adds those patterns to the emulation and runs them.

Hypotheses (written before the runs):
- H1 random packet loss in the bulk, head intact, lost data resent later (error feedback): 10% costs nothing
  measurable (≤ +0.001 against B:1.4 + EF), 30% at most what `2:5` costs (≤ +0.003).
- H2 the same loss in the head as well costs clearly more than in the bulk alone (the head needs protection).
- H3 outages of the bulk (head still arriving) in bursts of 5 steps, 10% of the time: a bump after each burst that
  decays, mean cost ≤ +0.005. Total outages (head lost too, the step is taken on momentum alone) cost more.
- H4 dropping late bulk for good costs no more than resending it later (if true, the transport needs no
  retransmission; if false, error feedback across losses is essential).

## What to build: `XDC_CODEC_LINK` (patch set `xdc-codec`, module `megatron/core/optimizer/xdc_codec.py`)

Read first: the module docstring (sections "Error feedback" and "Two clocks"), `encode_two_clock`,
`two_clock_state`, `_Codec._send`, `_Codec._encode_clock`. Edit through `code_restore.sh` / `code_store.sh`
(`How_To_Edit.md`); the result is an updated `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch`.
Queued jobs are pinned to their own `SRC=` snapshots, so the patch may change.

New option `configure(..., link="<h>:<mode>:<pattern>")`, env `XDC_CODEC_LINK`, train arg `--xdc-codec-link`,
run-name tag `-lk<compact spec>`. Needs `XDC_CODEC=B:<alpha>` and `XDC_CODEC_EF=1`; not with `XDC_CODEC_CLOCK`.
It reuses the two-clock **burst** path (a message enters the gradient when it is sent; no hold).

- `<h>`: head size as for the clock (1, 2, 5, 10, 25, 50).
- `<mode>`: `acc` = what was not delivered stays with the sender and is sent later (today's accumulator / residual);
  `drop` = what was not delivered is discarded (not added to `acc`, not kept in `eps`); log its energy.
- `<pattern>`, a deterministic function of the coded-step index n (1 = first coded step), the part and the sending
  instance, seeded like the dither (`make_gen(device, "xdclink", ...)`), so both instances can compute every mask:
  - `per:<k>`: bulk delivered when (n + 1) % k == 0. With mode `acc` this must be **bitwise** the existing
    `XDC_CODEC_CLOCK=<k>:<h>:burst`.
  - `rand:<p>`: every coded step the whole bulk of the step is lost with probability p (one draw per step, the same
    for both instances and all parts: the link is down for that step's bulk).
  - `out:<P>:<L>`: outage. Within every window of P coded steps the last L steps deliver no bulk (head only).
  - `pkt:<p>`: packet loss. Every step is a send step; each bulk "packet" is lost independently with probability p,
    per sending instance. A packet = 32,768 consecutive coefficients of the part's coefficient matrix in row-major
    order (constant `LINK_PACKET`); head coefficients are never lost by this pattern. Mechanics on a send step with
    mask S (S = delivered coefficients, head ⊂ S): Y = X + acc, C = fwd(Y), C_hat = quantized C as today;
    message = inv(C_hat · S); undelivered = inv(C · ~S); `acc` ← undelivered (mode `acc`) or 0 (mode `drop`);
    eps ← Y − undelivered − message (as sent, after the bf16 rounding). With p = 0 this must be bitwise B + EF.
  - optional suffix `+h` on `rand`, `out`, `pkt` (e.g. `pkt:0.1+h`, `out:50:5+h`): the head is hit too. For
    `pkt…+h` head packets are lost like bulk packets. For `rand…+h` / `out…+h` nothing at all is delivered in a
    lost step: the message is 0 and the whole of X goes to `acc` (mode `acc`) or is discarded (mode `drop`); the
    optimizer then steps on its momentum alone, the same on both instances.
- **Step sizes / caps.** The bulk bins' noise estimate today assumes a fixed k (`fac = k / n`). Generalize it: keep
  the bulk bins' noise estimate per accumulated step and scale it at encode time by the number of steps the
  accumulator holds (for `pkt` use 1 / (1 − p)). Steps are side information, so this only moves rate against
  error; say in the docstring what you chose. `per:<k>` must stay bitwise equal to the clock, so branch if needed.
- **Bits.** Count only what is delivered (entropy terms of the delivered coefficients' symbols; for `pkt` it is
  enough to scale the bulk bins' bits by the delivered share of their coefficients) plus 1 bit per packet for the
  mask. Log per step: `send` = delivered share of the bulk coefficients, `acc2`, and a new column `drop2` =
  energy discarded in this step (0 in mode `acc`).
- Both instances must still apply the same decoded sum: `mom_mismatch` stays 0.

Unit tests (extend `tests/test_xdc_codec.py`; run as the existing unit job, debug, 1 node):
1. `link=5:acc:per:2` equals `clock=2:5:burst` bitwise over 6 coded steps (messages, eps, acc, bits);
   `link=5:acc:pkt:0` equals plain B + EF bitwise.
2. Telescoping in mode `acc` for `rand:0.5`, `out:6:3`, `pkt:0.3`, `pkt:0.3+h`, `out:6:3+h`:
   Σ_t (message_t − A_t) = −(eps_T + acc_T) within fp32 rounding.
3. Mode `drop`: Σ_t (message_t − A_t) = −(eps_T + Σ_t dropped_t); `drop2` equals |dropped_t|².
4. Patterns: `out:P:L` exact; `rand:p` and `pkt:p` delivered shares within 3 binomial s.e.; masks of the two
   instances differ for `pkt`, agree for `rand` / `out`; a lost `+h` step has message exactly 0.
5. Identical momenta across the two emulated instances in every mode.

## Runs

Setup as every in-loop codec run: 0.8B, 2 nodes, from the control 5566130's step-500 checkpoint, command of the
reference 5598743 (B:1.4 + EF; `analysis/2026-12-09-xdc-gradient-codec/README.md` "Runs") plus `XDC_CODEC_LINK`,
`XDC_CODEC_BINS_EVERY=10`. A launcher like `analysis/2026-12-24-band-noise-baselines/scripts/launch_b.sh` goes to
`analysis/2026-12-25-adaptive-link-codec/scripts/launch_l1.sh`. Build one code snapshot after the unit test passes
and pin every run of this brief to it with `SRC_SNAPSHOT`.

| id | `XDC_CODEC_LINK` | asks |
|---|---|---|
| R0 | `5:acc:per:2` | reference for burst (the full run that exists is `2:5:hold`) |
| P1 | `5:acc:pkt:0.1` | H1 |
| P2 | `5:acc:pkt:0.3` | H1 |
| P3 | `5:drop:pkt:0.3` | H4 |
| P4 | `5:acc:pkt:0.1+h` | H2 |
| A1 | `5:acc:rand:0.5` | random against periodic at the same bits (R0) |
| O1 | `5:acc:out:50:5` | H3 |
| O2 | `5:drop:out:50:5` | H4 for bursts |
| O3 | `5:acc:out:50:5+h` | H3, total outage |
| O4 | `5:acc:out:100:20` | long outage, 20% of the time |

Order:
1. Unit test (debug, 1 node). Fix until ALL PASSED.
2. One 15-step smoke (debug, 2 nodes, 501–515) of P4 (`pkt:0.1+h` exercises head masks, bulk masks and `acc`),
   then one of O3 with `out:6:3+h` in place of `out:50:5+h` (exercises lost steps within 15 steps). Checks: loss
   at 501 equal to the control's (2.941169), `mom_mismatch` and `basis_mismatch` 0 in every row, no nan or skipped
   iteration, `send` / `drop2` columns plausible, step time.
3. **Then submit all ten full runs (501 → 1,000) to `normal` at once**, 2 nodes × 2:30 each (50 node-h worst
   case; the queue wait is days, so they must enter it today). Add them to the watchdog list
   (`analysis/2026-12-24-horizon-seeds/scripts/watchdog.py`, pid 19989, see WORKLOG §39) with `gapstop`.
4. **Screens on debug**: the same ten configurations for 100 steps (501–600; debug, 2 nodes, 0:30, set up as the
   120-step runs of WORKLOG §30 row "S3 run step 2", with `train.exit_interval=600`). Debug allows one running
   and two queued jobs per user, so start a driver on the login node (as `tmp-work/s3/driver120.sh`) that submits
   the next screen whenever a debug slot is free, in the order P1, O1, P4, O3, P2, P3, O2, A1, O4, R0. The driver
   must also, after each screen, append one line to `analysis/2026-12-25-adaptive-link-codec/data/screens.md`:
   id, job, bits/value, mean paired lm-loss gap against the reference 5598743 **and** against the control 5566130
   over steps 541–600 with s.e. (reuse `analysis/2026-12-22-codec-two-clock/scripts/smoke_gaps.py` /
   `inloop_table.py` logic), `mom_mismatch` max, mean `send`, step time. No automatic cancelling: the lead decides.
5. Hand back: what changed (paths), snapshot id, job ids (unit, smokes, ten full runs), the driver's pid and log,
   the two smokes' numbers as a small table, node-h submitted (worst case) and anything that did not work.
   Do not wait for the screens or the queue.

If the patch turns out larger than a day's work, stop after the unit test of the part that works (`per`, `rand`,
`out` reuse existing paths; `pkt` and `+h` are the new mechanics), say so, and submit only the runs it supports.
