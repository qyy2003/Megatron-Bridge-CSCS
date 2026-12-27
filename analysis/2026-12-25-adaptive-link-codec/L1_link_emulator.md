# Brief L1 record: link impairments inside the codec emulation (2026-12-25)

Brief: `BRIEF_L1_link_emulator.md` (hypotheses H1-H4 there). WORKLOG §40 has every job with its worst case.

## What was built

`XDC_CODEC_LINK=<h>:<mode>:<pattern>` (patch set `xdc-codec`, module `megatron/core/optimizer/xdc_codec.py`, docstring
section "Link impairments"; `train/pretrain.py --xdc-codec-link`; run-name tag `-lk<h><a|d><pattern>`). B + EF only, on
the two clocks' burst path:

| pattern | what is delivered on coded step n (1 = first coded step = training step 502) |
|---|---|
| `per:k` | bulk on n % k == 0 (= clock `k:h:burst`; with `acc` bitwise the same code) |
| `rand:p` | the bulk of a step lost with probability p (one draw per step, both datacenters) |
| `out:P:L` | no bulk in the last L of every P coded steps |
| `pkt:p` | every step; packets of 32,768 coefficients (row-major, wide coefficient matrix) lost independently per datacenter |
| `+h` | head hit too (pkt: head packets lost like the others; rand / out: nothing arrives in a lost step, Muon steps on momentum) |

Mode `acc`: what was not delivered stays in the sender's accumulator and goes out later; `drop`: it is discarded (CSV
`drop2`). Per row of the codec CSV: `send` = delivered share of the bulk coefficients, `acc2`, `drop2`. Bits: what was
delivered + 1 bit per packet (pkt). Bulk noise caps: kept per accumulated step and rescaled to the steps a message holds
(pkt: 1 / (1 - p)); pkt's noise estimate uses only coefficients both datacenters delivered. Details and the remaining
choices: the module docstring.

Unit test: `tests/test_xdc_codec.py` section 11 (brief tests 1-5), ALL PASSED in 5711441.

## Runs (all from the control 5566130's step-500 checkpoint, B:1.4 + EF, `XDC_CODEC_BINS_EVERY=5`)

`scripts/launch_l1.sh <id>[-smoke|-screen]`, every job pinned to `SRC_SNAPSHOT=src-42a134a4f9ce` (code `p-3f57c5239cc3`).

| id | `XDC_CODEC_LINK` | asks | full run (normal, 2 × 2:30, 501-1000) | screen (debug, 2 × 0:26, 501-600) |
|---|---|---|---|---|
| R0 | `5:acc:per:2` | reference for burst | 5711505 (pending) | driver |
| P1 | `5:acc:pkt:0.1` | H1 | 5711496 (pending) | driver |
| P2 | `5:acc:pkt:0.3` | H1 | 5711500 (pending) | driver |
| P3 | `5:drop:pkt:0.3` | H4 | 5711501 (pending) | driver |
| P4 | `5:acc:pkt:0.1+h` | H2 | 5711498 (pending) | driver |
| A1 | `5:acc:rand:0.5` | random vs periodic (R0) | 5711503 (pending) | driver |
| O1 | `5:acc:out:50:5` | H3 | 5711497 (pending) | driver |
| O2 | `5:drop:out:50:5` | H4 for bursts | 5711502 (pending) | driver |
| O3 | `5:acc:out:50:5+h` | H3, total outage | 5711499 (pending) | driver |
| O4 | `5:acc:out:100:20` | long outage, 20% | 5711504 (pending) | driver |

Screens: `scripts/screen_driver.sh` on the login node submits them one by one in the order P1 O1 P4 O3 P2 P3 O2 A1 O4 R0
whenever this user has < 2 debug jobs and appends one line per finished screen to `data/screens.md`
(`scripts/screen_line.py`: bits/value, mean paired gap ± Newey-West s.e. over 541-600 against 5598743 and 5566130, gap at
501, mismatch flags, mean send, drop2/A2, step time). Driver log: `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/l1/screen_driver.log` (driver pid 40709, started 2026-12-25 09:24; first screens P1 5711506, O1 5711507).

Smokes (debug, 2 × 0:14, 501-515), both COMPLETED; loss at 501 = control, 0 skipped / nan, mismatch flags 0:

| smoke | job | bits/value | mean send | mean gap 502-515 vs control | vs ref 5598743 | ms/step |
|---|---|---|---|---|---|---|
| P4 `5:acc:pkt:0.1+h` | 5711451 | 1.284 | 0.900 | −0.0095 ± 0.0013 | −0.0052 ± 0.0006 | 9468 |
| O3 `5:acc:out:6:3+h` | 5711452 | 1.026 | 0.571 | +0.132 ± 0.056 | +0.137 ± 0.056 | 9324 |

O3's smoke loses everything on steps 505-507 and 511-513: the loss climbs during each total outage (Muon keeps stepping at
full size along the decaying momentum) and peaks at the burst after it (+0.25 at 508, +0.51 at 514).

## Scripts

- `scripts/launch_l1.sh`: every launch.sh call of this brief.
- `scripts/screen_line.py`: one markdown line per run (any window: `--window 502-515` for a smoke).
- `scripts/smoke_steps.py`: per-step table (gap, bits, send, |acc|, |drop|, flags).
- `scripts/screen_driver.sh`: the debug driver for the screens.

Full runs afterwards: `analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py` (gap 901-1000, slope, validation) as
for the earlier in-loop runs; `send` is a delivered share here, not a 0/1 flag, for the pkt runs.

## Brief L2: late bulk and holding through a blackout (2026-12-25)

Brief `BRIEF_L2_late_bulk.md` (H5-H7). WORKLOG §43. Nothing submitted but the unit test; the five screens are for the
lead's packed debug job.

### What was built (patch set `xdc-codec`)

- `0001-xdc-codec.patch` (module `xdc_codec.py`, docstring section "Late bulk and dark-step hold"; and the
  LayerWise hook): link pattern `lag:<d>` and `lag:<d>+pkt:<p>[+h]`; `configure(..., dark="hold")` with `hold_step()`;
  CSV column `held`. `LayerWiseDistributedOptimizer.step_with_ready_grads` skips its inner step (Muon) when
  `hold_step()` is true.
- `0003-xdc-link-hold-adam.patch` (new, after A1's 0002, which is unchanged): the same skip in
  `DistributedOptimizer.step_with_ready_grads` (the Adam-trained part, a sibling optimizer in the outer chain).
- `train/pretrain.py --xdc-codec-link-dark {step,hold}`; `launch.sh XDC_CODEC_LINK_DARK` (validation; tag `-hold` after
  the `-lk` tag; the `-lk` tag for lag: `5:acc:lag:1+pkt:0.1` → `-lk5alag1pkt0.1`, L1 tags unchanged; snapshot checks).
- `tests/test_xdc_codec.py` section 12 (and `run_link` extended: module, AdamW parameter, hold); section 8's field-list
  check now expects `drop2`, `held`. `tests/test_xdc_adam.py`: its check "xdc_codec.py byte-identical to the L1 snapshot"
  became "0002 does not modify xdc_codec.py" (the module changes in 0001 now; section 12 checks the new options off
  against the L1 module bitwise).
- `scripts/launch_l2.sh` (G1 G2 G3 H1 C1, `-screen` only); `scripts/screen_line.py` adds "hold (N held)" to the link
  cell of a hold run.

### Semantics (where the brief left room)

- **lag:d.** Every coded step sends head and bulk; the sender is `per:1`'s (message, residual, accumulator, bits). The
  message is split into a head piece (inv(C_hat H), rounded to bf16 as sent) and a bulk piece (message − head piece,
  fp32); the view of coded step n is head_n + bulk_(n−d) (head alone for n ≤ d); the last d bulks are never applied.
  acc / drop make no difference. The caps' noise estimate uses D = own message − mean of both full messages from an
  extra all-reduce of the pure messages (as the clocks' hold mode), so the sender's caps evolve as without lag; a real
  receiver would have the other's bulk_n only at n + d (caps are side information: rate against error only). The basis
  comes from the momentum and gradient actually applied, so beyond the first coded step a lag run's messages differ from
  a run without lag: "residuals and bits bitwise those of the run without lag" is tested as (a) first coded step bitwise
  = `per:1`, (b) every step the no-lag formulas bitwise (eps = A + eps_prev − message as sent; bits of all bins).
- **lag + pkt** composes without restructuring: packet loss as `pkt` (lost coefficients stay in acc / are dropped),
  head piece inv(C_hat S H), bulk piece applied d steps later.
- **`per:1` = plain B + EF bitwise** (messages, eps, decoded sums, momenta, weights, every CSV column incl. bits; unit
  test section 12): the head / bulk split itself changes nothing, so the reference 5598743 is the exact control of the
  lag screens (code-wise; runs agree to ±3e-4) and no G0 is needed.
- **hold.** Decided once per training step (`hold_now`, cached by step, so both optimizer hooks agree whatever their
  order): in a step of kind lost (rand / out with +h) the two optimizer hooks skip the inner step and return success:
  no Muon / Adam step, no momentum, m, v or step-count update, no weight decay; the param all-gathers move unchanged
  values. Megatron's bad-iteration path (`update_successful = False`) was not reused: Bridge's `train_step` would then
  neither step the learning-rate scheduler nor count the step (it would be a skipped iteration). With success returned,
  the scheduler counts the held step and the skipped-iteration counter stays 0. Muon gradient of a held step: in acc
  (as with `step`); the Adam part's gradient: discarded. The codec's exact shadow momentum and xdc_adam's shadow state
  still step (their diagnostics then include the held progress). One log line per held step, CSV `held` = 1.

### Unit test

Job 5713064 (debug, 1 node, 0:05; `tests/run_xdc_adam_tests.sbatch`, both test files): **ALL PASSED**, `test_xdc_adam.py` (7 s) and `test_xdc_codec.py` (87 s), 3112 checks, 0 failures. The first submission 5713023 found a real bug: the registration log message had no entry for the pattern `lag` (KeyError at the first lag run's registration, so G1 / G2 would have crashed at startup); every other check of that run had passed. Section 12 results: `per:1` = B1.4 + EF bitwise (messages, eps, decoded sums, momenta, weights, every CSV column incl. bits); lag 1 / 2: the bulk applied at n is the bulk piece of n − d bitwise (none before 1 + d), the view and its bf16 as sent bitwise, residual = A + eps_prev − message as sent without lag bitwise every step, first coded step = `per:1` bitwise, bits = all bins, applied views + bulks in flight = Σ messages (rel ≤ 6.6e-10); lag 1 + pkt 0.3: the same with the sender of pkt + acc (telescoping 1.5e-7, bits and send = own count from the masks); dark `step` / unset = the L1 module bitwise (out:6:3+h, pkt:0.3, drop:rand:0.5+h; every L1 CSV column); hold on out:6:3+h with an AdamW parameter: held exactly on the lost steps (104-106, 110-112) on both datacenters, weights, Muon momenta, Adam param / m / v / step count bitwise unchanged over a held step and changed on the others, `held` column and lines, the step after the outage sends the accumulated message; the real optimizer hooks skip their inner step and return success exactly when `hold_step()` is true. Toy rates in the glue: lag 1 1.912, lag 2 1.910, lag 1 + pkt 0.3 1.393 bits/value (toy gradients; not rate points).

### Screens (not submitted; checked with `SUBMIT=0` pinned to `src-c3b548fd999c`, code `p-3eac97ee0b62`)

| id | setting | run name tag | asks |
|---|---|---|---|
| G1 | `5:acc:lag:1` | `-xdcB1.4ef-lk5alag1` | H5 |
| G2 | `5:acc:lag:2` | `-xdcB1.4ef-lk5alag2` | H5 |
| G3 | `5:acc:lag:1+pkt:0.1` | `-xdcB1.4ef-lk5alag1pkt0.1` | H6 |
| H1 | `5:acc:out:50:5+h`, `XDC_CODEC_LINK_DARK=hold` | `-xdcB1.4ef-lk5aout50x5h-hold` | H7 (against O3 5711759) |
| C1 | B:1.4 + EF and `XDC_ADAM=V:2` + EF | `-xdcB1.4ef-xaV2ef` | both codecs |

All: debug, 2 nodes, 0:26, 501-600 (`train.exit_interval=600`, exit_duration 0, deadline end − 1 min, USR1 end − 60 s),
`checkpoint.save=null`, `ckpt_step=500`, resubmits 0, `XDC_CODEC_BINS_EVERY=5`, patch sets muon-zero1, muon-spectral,
xdc-codec (0001-0003), W&B key count 0. Pack: `pack_screens.sh --snapshot src-c3b548fd999c --launcher
$A/scripts/launch_l2.sh G1 G2 G3 H1 C1`; for C1 the Adam line also with `--line-tool $A/scripts/screen_line_adam.py`
(its xdc_adam CSVs sit next to the Muon ones; `screen_line.py` reads only `xdc_r*.csv`). C1's total bits on the wire
= Muon bits/value × Muon values + the Adam part's bits (the two lines give the two rates).

Not verified: the learning-rate counting on a held step in a real run (read from Bridge's `train_step`; H1's log will
show "number of skipped iterations: 0" and the held-step lines); hold with pipeline parallelism (the hooks are per
optimizer; every rank decides the same step: out is deterministic, rand draws from a seed all ranks share). The snapshot `src-8843d5e8b9af` of the first unit job holds the registration bug: do not use it.


## Brief L3: step only where fresh information arrived (2026-12-25, evening)

Brief `BRIEF_L3_head_step.md` (H8-H10). WORKLOG §45. Submitted: the unit test only; screens J1-J5 for the lead's pack.

### What was built

- `0001-xdc-codec.patch` (module `xdc_codec.py`, docstring section "Gap steps restricted to the head"; 0002 / 0003
  unchanged): `configure(..., gap="head")` (default `full`), `gap_now()`, a wrapper the codec puts on the Muon optimizer
  instance's `orthogonalize` at registration (only with gap head), the projection `_gap_project`, CSV columns `gapn`,
  `gapO2`, `gapP2`, one log line per gap step.
- `train/pretrain.py --xdc-codec-link-gap {full,head}`; `launch.sh XDC_CODEC_LINK_GAP` (head needs per:k with k ≥ 2,
  rand / out without +h, or lag; tag `-gaphead`; snapshot check).
- `tests/test_xdc_codec.py` section 13 (and `run_link` spies on Muon's update before / after the wrapper and the encode
  basis); the field-list checks of sections 8 and 12 now include the gap columns.
- The lead's `scripts/launch_l3.sh`: ids J1-J5 added (`XDC_CODEC_LINK_GAP` in its unset line; existing ids unchanged).
  `scripts/screen_line.py`: "gap head (N restricted)" in the link cell (the O3 and H1 lines come out unchanged).

### What a restricted step applies

A coded step is a gap step when it delivers no bulk: kind `head` (the non-send steps of `per:k`, the lost-bulk steps
of `rand` / `out` without `+h`), or with `lag:d` the coded steps n ≤ d. Decided once per training step, the same on both
datacenters. For every coded matrix, per separately orthogonalized part (wide orientation):

    weight update = −lr · P_U O P_V,  P_U = U_h U_hᵀ,  P_V = V_h V_hᵀ,

O = Muon's update exactly as `TensorParallelMuon.orthogonalize` returns it (Newton-Schulz of the Nesterov input with
its scale), U_h / V_h = the first c_h columns of the codec's encode basis of that step (U, V_full = Householder Q with
the sign fix), c_h = `cuts_of(m)[hb + 1]` = the rank bins of the head (top h%, h = 5 in J1-J4). Computed as
inv(fwd(O) · B) with B = 1 on the c_h × c_h block, in float64. The momentum buffer, the Nesterov input and the weight
decay are as with `full`. Non-coded matrices, the Adam part and every step with a bulk (send, pkt, lag after step d)
are today's code path. Note: the brief's formula keeps the c_h × c_h block only. The codec's head message carries the
wider L-shaped set min(i, j) < c_h. Its off-diagonal strips are dropped here; they are ≈ 0 when the basis is O's own
singular basis. In the glue the kept energy share was 1-4% (toy parts, 1-5 head directions).

### Unit test

Job 5713280 (debug, 1 node, 0:05, both test files): **ALL PASSED**, 3310 checks. The first submission 5713254 failed
the three precision checks of each gap run (applied update vs P_U O P_V 3.3e-4, outside the head subspace 6e-5):
`OrthogonalizedOptimizer.step` runs `orthogonalize` inside its own fp32 matmul precision context (Muon's default
"medium"), so the projection in the wrapper ran at reduced precision. The projection is now float64. Results: gap unset =
the L2 module bitwise for per:2, rand:0.5, out:6:3, lag:1 (every L2 CSV column). Gap head on per:2, out:6:3, rand:0.5,
lag:2, drop:out:6:3 against the same run with gap full: restricted exactly on the steps without bulk, on both
datacenters. Decoded sums, momenta and Muon's own O bitwise equal every step: the glue's gradients do not depend on the
weights, so only the weight updates differ. Applied update = P_U O P_V computed from the raw basis factors (not Basis.fwd /
inv), max rel 1.5e-7. Component outside the head subspace ≤ 7.5e-8 of |O|. Same on both datacenters. Steps with bulk
apply O bitwise. CSV gap columns = own count.

### Screens (not submitted; `SUBMIT=0` pinned to `src-97f9d64ce1de`, code `p-dd72c4b0fde9`)

| id | setting | run name tag | compare |
|---|---|---|---|
| J1 | `5:acc:out:100:20` + gap head | `-lk5aout100x20-gaphead` | O4 (5712406) |
| J2 | `5:acc:rand:0.5` + gap head | `-lk5arand0.5-gaphead` | A1 (5712406) |
| J3 | `5:acc:per:2` + gap head | `-lk5aper2-gaphead` | R0 (5712406) |
| J4 | `5:acc:per:4` + gap head | `-lk5aper4-gaphead` | J5 |
| J5 | `5:acc:per:4` | `-lk5aper4` | control of J4 |

All: debug, 2 nodes, 0:26, 501-600, save null, ckpt_step 500, resubmits 0, B:1.4 + EF, `XDC_CODEC_BINS_EVERY=5`, patch
sets muon-zero1, muon-spectral, xdc-codec, W&B key count 0. Do not use `src-e5dd97425e94` (the reduced-precision
projection of the first unit job).

Not verified: the restriction in a real run. The production path (`OrthogonalizedOptimizer.step` → `self.orthogonalize`
→ `p.add_(update, -lr)`) is the one the glue's real `TensorParallelMuon` takes. With `MUON_SPECTRAL=adapt:0:1` the
monitor sees the unrestricted update: its diagnostics on gap steps describe O, not what was applied. The cost per
restricted part (two float64 transforms) is unmeasured at 0.8B size. The log line's totals cover the datacenter's
ranks.


## Brief L4: the slow-link mode, per:k+lag:d (2026-12-25, evening)

Brief `BRIEF_L4_slow_link_mode.md` (H11, H12). WORKLOG §46. Submitted: the unit test only; screens M1-M5 for the
lead's pack.

### What was built

- `0001-xdc-codec.patch` (module docstring paragraph "Slow-link mode"; 0002 / 0003 unchanged): link pattern
  `per:<k>+lag:<d>` (kind per with lag d; tag `5aper2lag1`).
  - In the lag application, a head-only message is entirely head piece and queues no bulk.
  - The restriction rule of gap head under lag became "no bulk applied at this step". For `lag:d` and `lag:d+pkt:p`
    this is the old rule n ≤ d, so it is unchanged.
  - configure accepts gap head for `per:1+lag:d`.
- `launch.sh`: the spelling, tag `-lk5aper2lag1`, a snapshot check.
- `tests/test_xdc_codec.py` section 14.
- The lead's `scripts/launch_l3.sh`: ids M1-M5 (existing ids unchanged).
- `screen_line.py`: no change needed.

### Semantics

- **Sender:** exactly `per:k`'s. The bulk is accumulated in acc and sent with the head on the coded steps n % k == 0;
  the other steps send the head only. Messages, residuals, accumulator, steps and bits are those of `per:k` given the
  same state.
- **Application:** as `lag:d`. The head piece of every message is applied at once. The bulk piece of a send step n
  (message − head piece) is applied at n + d. A head-only step queues nothing.
- **View of coded step n:** head_n + bulk_(n−d) if step n − d ≥ 1 sent a bulk, else head_n. For `per:2+lag:1` the bulk
  lands on the odd steps from n = 3 on, and the even steps are head-only.
- **Noise estimate:** from the mean of both datacenters' pure messages (extra all-reduce), as `lag`.
- **With `XDC_CODEC_LINK_GAP=head`:** every step with no applied bulk is restricted to P_U O P_V. That is n ≤ d plus
  the steps whose step n − d sent none: for `per:2+lag:1` n = 1 and the even steps; for `per:2+lag:2` the odd steps and
  n = 2. Without it, those steps take today's full Muon step.
- **Without lag:** `per:k` is bitwise unchanged.
- **End of a run:** the last bulks sent within d steps of the end are never applied.
- **M5:** `lag:2` with gap head passes my validation (restricted only at n ≤ 2, otherwise every step has a bulk), so
  M5 is the brief's first choice. No fallback to `per:4+lag:2` was needed.

### Unit test

Job 5713590 (debug, 1 node, 0:05, both test files), first submission: **ALL PASSED**, 3476 checks.

- `per:2`, `per:4` + gap head, `lag:2` + gap head, and `lag:1+pkt:0.3` + gap head are bitwise the L3 module (code
  snapshot p-dd72c4b0fde9), every CSV column included.
- Tested on `per:2+lag:1` (with and without gap head), `per:2+lag:2`, `per:4+lag:1` (gap head) and `per:3+lag:2`:
  - the sender is `per:k`'s, and coded steps 1..k (same state) are bitwise the run without lag;
  - the bulk applied at n is bitwise the bulk piece sent at n − d (none otherwise), and the view and its bf16 as sent
    are bitwise;
  - applied views + bulks in flight = Σ messages (rel ≤ 4.6e-10); sender telescoping ≤ 1.4e-7;
  - CSV bits and send match `per:k`'s own count;
  - restricted steps are exactly those without an applied bulk, with P_U O P_V there (rel ≤ 1.7e-7) and O bitwise
    elsewhere;
  - identical on both datacenters, mismatch flags 0.
- Toy rates in the glue: `per:2+lag:1` 1.113, `per:2+lag:2` 1.043, `per:4+lag:1` 0.634, `per:3+lag:2` 0.797 bits/value.

### Screens (not submitted; `SUBMIT=0` pinned to `src-b53c6b021c8d`, code `p-42ff3364a411`)

| id | link | gap head | run name tag | asks |
|---|---|---|---|---|
| M1 | `5:acc:per:2+lag:1` | yes | `-lk5aper2lag1-gaphead` | H11 |
| M2 | `5:acc:per:2+lag:2` | yes | `-lk5aper2lag2-gaphead` | H12 |
| M3 | `5:acc:per:4+lag:1` | yes | `-lk5aper4lag1-gaphead` | quarter rate |
| M4 | `5:acc:per:2+lag:1` | no | `-lk5aper2lag1` | the head-only step under lag |
| M5 | `5:acc:lag:2` | yes | `-lk5alag2-gaphead` | control for H12 |

All run on debug: 2 nodes, 0:26, steps 501-600, save null, ckpt_step 500, resubmits 0, B:1.4 + EF,
`XDC_CODEC_BINS_EVERY=5`, patch sets muon-zero1, muon-spectral, xdc-codec, W&B key count 0.

Not verified: the mode in a real run. M2 restricts the odd steps and applies two-step-old bulks on the even ones;
whether that behaves like G2 is what the screen asks.


## Brief L5: catch-up step for the directions outside the head (2026-12-25, night)

Brief `BRIEF_L5_catch_up.md` (H13, H14). WORKLOG §47. Submitted: the unit test only; screens N1-N5 for the lead's pack.

### What was built

- `0001-xdc-codec.patch` (module docstring paragraph "Catch-up on bulk steps"; 0002 / 0003 unchanged):
  - `configure(..., catchup=c)`, parsed by `parse_catchup` (a number ≥ 1, `auto`, `auto:<max>` with max ≥ 1; refused
    without gap head);
  - `catchup_now()`, the factor of the training step;
  - `_gap_catchup`, which forms H + c (O − H) per part;
  - the shared float64 head projection `_head64`; the gap step's arithmetic is unchanged and checked bitwise against
    the L4 module;
  - the wrapper on Muon's `orthogonalize` calls `_gap_catchup` on bulk steps with c ≠ 1;
  - CSV column `catchup`.
- `train/pretrain.py --xdc-codec-link-catchup`; `launch.sh XDC_CODEC_LINK_CATCHUP` (validation, needs
  `XDC_CODEC_LINK_GAP=head`; tag `-cu<c>`: `-cu2`, `-cu1.5`, `-cuauto4`; snapshot check).
- `tests/test_xdc_codec.py` section 15, and the field-list checks of sections 8 and 12-14 extended by `catchup`.
- The lead's `scripts/launch_l3.sh`: N1-N5, and `XDC_CODEC_LINK_CATCHUP` in its unset line (existing ids unchanged).
- `scripts/screen_line.py`: the link cell adds "catch-up C (mean c M on N bulk steps)" from the new column (M1's line
  comes out unchanged).

### Semantics

- **When it applies:** only with `XDC_CODEC_LINK_GAP=head`. A bulk step is a coded step at which a bulk is applied,
  i.e. not a gap step: for `per:k` the send steps, for `per:k+lag:d` the steps n with n − d a send step, for `rand` /
  `out` the delivered steps.
- **Update on a bulk step**, for every coded matrix, per separately orthogonalized part: −lr · [H + c (O − H)],
  H = P_U O P_V.
  - O, U_h, V_h and c_h are exactly as on the gap step of brief L3: the encode basis of that step, the c_h × c_h head
    block.
  - H and the sum are computed in float64 and rounded to O's dtype; a non-finite entry falls back to O.
  - The head part moves as today; the part outside the head moves c times as far.
- **Gap steps:** −lr · H, unchanged.
- **No change from today (bitwise):** without the knob, and on steps with c = 1, the wrapper returns O itself, so the
  step is bitwise today's path.
- **Unchanged otherwise:** momentum buffer, Nesterov input, weight decay, non-coded matrices and the Adam part.
- **c:**
  - a number gives that factor on every bulk step;
  - `auto` gives the number of coded steps since the previous bulk step: k for `per:k` and `per:k+lag:d`, the run of
    gap steps + 1 for `rand` / `out`, 1 if the previous step was a bulk step;
  - `auto:<max>` caps that at max.
- **First bulk step under `auto`:** the first coded step with an applied bulk since the codec started gets c = 1, i.e.
  plain O. For `per:2+lag:1` the bulk steps are n = 3, 5, 7, … with c = 1, 2, 2, …; for `per:4+lag:1` n = 5, 9, …
  with 1, 4, ….
- **CSV `catchup`:** the c of a bulk step; 0 on gap steps and in runs without the knob.
- **Cost:** with c ≠ 1 every bulk step projects every coded matrix (two float64 transforms per part), as gap steps
  already do. A run with the knob therefore pays the projection on every coded step. The head-only runs paid about
  +5% step time for it on their gap steps (README §6.1); expect about that on all steps. Not measured.

### Unit test

- Job 5713741 (debug, 1 node, 0:05, both test files): **ALL PASSED**, 3572 checks.
- The first submission 5713738 found a bug of mine: the gap statistics were written into `row[-3:]`, i.e. one column
  off once `catchup` became the last column (gapO2, gapP2, catchup instead of gapn, gapO2, gapP2). It would have
  corrupted those columns in the CSVs of the screens. The columns are now addressed by name; the catch-up formula
  checks had already passed.
- Section 15, every check passed:
  - parse and refusals;
  - the per-step factor table: k for `per:k` with and without lag, the run rule for `rand`, the cap, 1 on the first
    bulk step;
  - `per:2+lag:1` gap head without the knob = the L4 module bitwise; catch-up 1 = no knob bitwise;
  - with catch-up 2, `auto`, `auto:2` and `auto:4` on `per:2+lag:1`, `per:2`, `per:4+lag:1`, `per:4` and `rand:0.5`:
    - the CSV `catchup` column is the expected factor every step;
    - bulk steps apply H + c (O − H) computed from the raw basis factors (rel ≤ 5.8e-8);
    - gap steps apply H (≤ 1.7e-7); c = 1 steps apply O bitwise;
    - the update is identical on both datacenters;
    - with catch-up 2 the decoded sums, momenta and O stay bitwise those of the run without it.

### Screens (not submitted; `SUBMIT=0` pinned to `src-c19bea695fdc`, code `p-23adf5abf58c`)

| id | link | gap head | catch-up | run name tag | compare |
|---|---|---|---|---|---|
| N1 | `5:acc:per:2+lag:1` | yes | 2 | `-lk5aper2lag1-gaphead-cu2` | M1 |
| N2 | `5:acc:per:2+lag:1` | yes | 1.5 | `-lk5aper2lag1-gaphead-cu1.5` | M1, N1 |
| N3 | `5:acc:per:4+lag:1` | yes | 4 | `-lk5aper4lag1-gaphead-cu4` | M3 |
| N4 | `5:acc:per:4+lag:1` | yes | 2 | `-lk5aper4lag1-gaphead-cu2` | M3, N3 |
| N5 | `5:acc:rand:0.5` | yes | `auto:4` | `-lk5arand0.5-gaphead-cuauto4` | J2 |

All run on debug: 2 nodes, 0:26, steps 501-600, save null, ckpt_step 500, resubmits 0, B:1.4 + EF,
`XDC_CODEC_BINS_EVERY=5`, patch sets muon-zero1, muon-spectral, xdc-codec, W&B key count 0. Do not use
`src-51736af57673` (the column bug).

Not verified:
- the catch-up step in a real run (the screens);
- the step-time cost;
- with `MUON_SPECTRAL=adapt:0:1` the spectral monitor sees O, not the catch-up update.


## Brief L6: delay-theory tests: whole message late, head late, damped bulk step (2026-12-25, night)

Brief `BRIEF_L6_delay_theory_tests.md` (predictions in `THEORY_link.md` §5). WORKLOG §48. Submitted: the unit test only;
screens Q1-Q5 for the lead's pack.

### What was built

- `0001-xdc-codec.patch` (module docstring paragraph "Delay tests"; 0002 / 0003 unchanged):
  - link patterns `alllag:<d>` and `headlag:<d>`, parsed as kind lag with a field `late` = all / head; `lag:d` keeps
    late = bulk;
  - the lag application queues the piece that `late` names;
  - the bulk-step rule moved into `_no_bulk_now`, shared by gap head and catch-up (for headlag the bulk is on time, so
    no step is without bulk);
  - catch-up: any c > 0, needs only a link pattern (`parse_catchup(spec, link)`); the wrapper on Muon's
    `orthogonalize` is installed with gap head or with catch-up;
  - gap head refused for headlag.
- `launch.sh`: the patterns and tags (`-lk5aalllag1`, `-lk5aheadlag1`); catch-up now needs `XDC_CODEC_LINK` instead of
  gap head, c > 0, auto cap ≥ 1; gap head refused for headlag; a snapshot check.
- `train/pretrain.py`: help text only.
- `tests/test_xdc_codec.py` section 16. Section 15's parse / refusal checks now follow the new catch-up rules.
- The lead's `scripts/launch_l3.sh`: Q1-Q5 (existing ids unchanged). `screen_line.py` needed no change.

### Semantics

- **Spelling.** `alllag:<d>` instead of the brief's `lag:<d>+h`. `+h` already means "head packets lossy" on
  `lag:d+pkt:p+h`, so reusing it would be ambiguous. The name is the toy's in `THEORY_link.md` §5.
- **Whole message late (`alllag:d`).**
  - The sender is lag's, i.e. `per:1`'s: the full message every coded step, the same residual, accumulator and bits.
  - The view of coded step n is the message of n − d (head + bulk as sent).
  - Steps 1..d apply nothing for the coded matrices. The decoded sum is 0, so Muon steps on its momentum alone (as a
    lost `+h` step under dark step), with the momentum decaying by μ = 0.95.
  - Non-coded matrices and the Adam part are exchanged as always.
  - The last d messages of a run are never applied.
- **Head late (`headlag:d`).**
  - The sender is as above.
  - The view of step n is head_(n−d) + bulk_n, with the head piece and bulk piece exactly those of lag:d. Steps 1..d
    apply the bulk alone.
  - The last d heads are never applied.
- **Noise estimate.** For both patterns it comes from the mean of both datacenters' pure messages (the extra
  all-reduce of lag).
- **Damped / catch-up bulk step.** Any c > 0 is accepted, and the requirement of gap head is lifted: a link pattern is
  enough.
  - On every step with an applied bulk the update is −lr · [H + c (O − H)], H = P_U O P_V as in brief L3 (float64).
  - Bulk steps are: every coded step for `per:1`, steps n > d for `lag:d` and `alllag:d`, every step for `headlag:d`.
  - Steps without a bulk take O without gap head and H with it; c = 1 and no knob give O bitwise.
  - The `auto` rules and the first-bulk-step value 1 are unchanged.
- **Carriers.** Q4's "no impairment" uses `per:1`, which is plain B + EF bitwise (section 12). Q5 is G2's setting
  (`lag:2`, full step) plus the damping.

### Unit test

Job 5714241 (debug, 1 node, 0:05, both test files), first submission: **ALL PASSED**, 3726 checks.

- alllag 1 / 2:
  - the message applied at n is bitwise that of n − d;
  - on steps 1..d the decoded sums are exactly 0 and the momenta are 0.95 × the previous (rel ≤ 3.2e-8).
- headlag 1 / 2: view = head_(n−d) + bulk_n, bitwise.
- Both:
  - views and their bf16 as sent are bitwise;
  - `per:1`'s residual formula holds bitwise, and the first coded step is bitwise `per:1`;
  - bits are all bins; applied views + pieces in flight = Σ messages;
  - identical on both datacenters, mismatch flags 0.
- Catch-up 0.5 on `per:1`: H + 0.5 (O − H) on every coded step (rel ≤ 5.6e-8); decoded sums, momenta and O are bitwise
  those of `per:1` without it; catch-up 1 = no knob bitwise.
- Catch-up 0.5 on `lag:2`: O bitwise on steps 1-2, H + 0.5 (O − H) from step 3.
- Existing paths are bitwise the L5 module (code snapshot p-23adf5abf58c): `lag:1`, `per:2+lag:1` gap head catch-up 2,
  `per:2` gap head catch-up auto, `lag:1+pkt:0.3+h`.
- Toy rates: alllag 1.91, headlag 1.94 bits/value.

### Screens (not submitted; `SUBMIT=0` pinned to `src-8f2d4a940ec5`, code `p-09fc15b2feeb`)

| id | link | catch-up | run name tag | asks |
|---|---|---|---|---|
| Q1 | `5:acc:alllag:1` | – | `-lk5aalllag1` | whole message one step late |
| Q2 | `5:acc:alllag:2` | – | `-lk5aalllag2` | two steps late |
| Q3 | `5:acc:headlag:1` | – | `-lk5aheadlag1` | head late, bulk on time |
| Q4 | `5:acc:per:1` | 0.5 | `-lk5aper1-cu0.5` | the c² law below 1 |
| Q5 | `5:acc:lag:2` | 0.5 | `-lk5alag2-cu0.5` | damped step on a two-step-old bulk |

All run on debug: 2 nodes, 0:26, steps 501-600, save null, ckpt_step 500, resubmits 0, B:1.4 + EF,
`XDC_CODEC_BINS_EVERY=5`, patch sets muon-zero1, muon-spectral, xdc-codec, W&B key count 0.

Not verified:
- the runs themselves;
- with `MUON_SPECTRAL=adapt:0:1` the spectral monitor sees O, not the damped update;
- for alllag the first d steps apply no Muon gradient. Over 100 steps that is a one-off cost of d momentum-only steps,
  which the gap of Q1 / Q2 includes.


## Brief L7: own gradient now, the other datacenter's part late (2026-12-25, night)

Brief `BRIEF_L7_own_gradient.md` (H15, H16; THEORY_link.md §6). WORKLOG §49. Submitted: the unit test only; screens R1-R5
for the lead's pack.

### What was built

- `0001-xdc-codec.patch` (module docstring paragraph "Own gradient now, the other datacenter's part late"; 0002 / 0003
  unchanged):
  - link pattern `own:<d>` (d ≥ 1) and `own:inf`, parsed as kind lag with late = own (lag = d; 0 for inf);
  - a block in `_encode_link` that writes each instance's contribution;
  - a ring of d slots per matrix in the buffer dtype;
  - the pure messages' extra all-reduce for the noise estimate (as lag);
  - gap head, catch-up and dark hold refused with own.
- `launch.sh`: pattern, tags `-lk5aown1` … `-lk5aowninf`, refusals, snapshot check.
- `train/pretrain.py`: help text.
- `tests/test_xdc_codec.py` section 17.
- The lead's `scripts/launch_l3.sh`: R1-R5 (existing ids unchanged). `screen_line.py` needed no change.

### Semantics

- **Single weight set, instance 0's view.** Instance 0 = A, instance 1 = B. Both emulated datacenters apply the same
  sum; the divergence of two weight sets is not emulated. Applied gradient of every coded matrix at coded step n:

      G_n = a_n + (b̂_(n−d) − a_(n−d)) / 2   (n > d),    G_n = a_n   (n ≤ d, and always with own:inf)

- **a_n** is A's own gradient as it sits in A's gradient buffer at the exchange: the codec's A (`rec.own` × scale, units
  of the global mean). It is uncoded and never crosses the link. Its precision is the buffer's (bf16), the same as in
  the exact exchange.
- **b̂_n** is B's message exactly as the plain codec decodes it today. Both instances run the unchanged sender of
  `per:1` = B:1.4 + EF: the same message, residual, accumulator and bits.
- **How the sum is formed.** The existing inter-instance all-reduce adds two contributions, each computed from the
  instance's own data:
  - A writes a_n − a_(n−d)/2, or a_n alone;
  - B writes b̂_(n−d)/2, or 0.
  The decoded sum is G_n up to the rounding of the two bf16 views. No other exchange is needed for the step.
- **Running total.** Over a run the applied total is Σ_s (a_s + b̂_s)/2, minus the corrections of the last d steps still
  in flight.
- **First d steps and `own:inf`.** On steps n ≤ d the step takes A's own gradient alone (B contributes 0). `own:inf`
  never corrects: G_n = a_n for good, so the decoded sum is exactly A's own gradient.
- **Late tensors.** A keeps a_s and B keeps b̂_s in a ring of d slots in the buffer dtype. This is lossless, since both
  are values of that dtype. It costs 2 B per value and delay step with bf16, about 2 GB per GPU for `own:8` at 0.8B.
- **Proxy basis and noise estimate.** Causal and identical on both instances.
  - The basis comes, as today, from the momentum and the gradient actually applied at the previous step (G).
  - The noise estimate uses the mean of both instances' pure messages from the extra all-reduce. It therefore sees b̂_n
    at step n, which a real A would have only at n + d. This affects only side information (rate against error), not
    the applied sum.
- **Optimizer.** Full Muon step every step. Uncoded matrices and the Adam part are exchanged exactly.
- **Bits.** CSV bits per value as today, per instance: B's messages, which the link carries later, and A's, which B's
  side would need.

### Unit test

Job 5714270 (debug, 1 node, 0:05, both test files), first submission: **ALL PASSED**, 3838 checks.

- On `own:1`, `own:2`, `own:8` (13 steps) and `own:inf`:
  - both instances' contributions are bitwise those computed from copies gathered from both ranks (A: a_n − a_(n−d)/2,
    or a_n before step 1 + d; B: b̂_(n−d)/2, or 0);
  - the decoded sum equals a_n + (b̂_(n−d) − a_(n−d))/2 to the bf16 buffer's rounding (rel ≤ 2.5e-3), and exactly a_n
    every step with `own:inf`;
  - the total over the run equals Σ (a + b̂)/2 up to the last d steps (rel ≤ 3e-3);
  - `per:1`'s residual formula holds bitwise, the first coded step is bitwise `per:1`, bits are all bins;
  - identical on both datacenters, mismatch flags 0.
- Existing paths (`lag:1`, `alllag:1`, `per:1` catch-up 0.5) are bitwise the L6 module, every CSV column included.
- Toy rates: 1.93-1.94 bits/value.

### Screens (not submitted; `SUBMIT=0` pinned to `src-cc2b24f50346`, code `p-c611ca2b34cb`)

| id | link | run name tag | asks |
|---|---|---|---|
| R1 | `5:acc:own:1` | `-lk5aown1` | H15 |
| R2 | `5:acc:own:2` | `-lk5aown2` | H15 |
| R3 | `5:acc:own:4` | `-lk5aown4` | H16 |
| R4 | `5:acc:own:8` | `-lk5aown8` | H16 |
| R5 | `5:acc:own:inf` | `-lk5aowninf` | H16: the late part's worth |

All run on debug: 2 nodes, 0:26, steps 501-600, save null, ckpt_step 500, resubmits 0, B:1.4 + EF,
`XDC_CODEC_BINS_EVERY=5`, patch sets muon-zero1, muon-spectral, xdc-codec, W&B key count 0.

Not verified:
- the runs;
- the GPU memory of `own:8` at 0.8B (≈ 2 GB more per GPU, estimated);
- what B's own view (b_n + (a_(n−d) − b_(n−d))/2) and the divergence of two weight sets would add. That is outside
  this single-weight-set emulation by design.

## Brief L8: own gradient now with two weight sets (2026-12-25 night; record written 2026-12-26)

Brief `BRIEF_L8_two_weight_sets.md` (H17, H18; THEORY_link.md §6). WORKLOG §51. Submitted: the unit test only. The
lead ran the screens S1-S5 from the snapshot below (THEORY_link.md §10, README §9.1). This record was written late:
the session's login expired at 00:56, after the test had passed and the snapshot existed.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Two weight sets (2026-12-25, brief L8)"; module 2862 → 3003 lines; 0002 /
  0003 unchanged):
  - link pattern `own2:<d>` (d ≥ 1), parsed as kind per with k = 1, so the exchange is exactly `per:1`'s;
  - `configure(..., avg=R)` (0 = never; only with own2);
  - `_own2_grads` before the optimizer step; a shared proxy momentum for the codec's state;
  - `_own2_weights` after the step;
  - new CSV `xdc_w_r<rank>.csv` (W_FIELDS: step, instance, kind, parts, values, w2, wd2, wm2, wdist, wmove, avg);
  - gap head, catch-up and dark hold refused.
- `train/pretrain.py`: `--xdc-codec-link-avg R`; refuses own2 when `checkpoint.save` is set.
- `launch.sh`:
  - `own2:<d>` (tag `-lk5aown2d<d>`; `own22` would read as `own:22`);
  - `XDC_CODEC_LINK_AVG=<R>` (integer ≥ 0, needs own2, tag `-avg<R>`);
  - refusals: gap head, catch-up, dark hold, and saving unless the overrides end with `checkpoint.save=null`;
  - snapshot check.
- `tests/test_xdc_codec.py` section 18 (`run_link` options `adam_avg`, `applied`; off by default).
- The lead's `scripts/launch_l3.sh`: S1-S5 (REF, `-fast8` and the existing ids unchanged).
- `scripts/screen_line.py`: for own2 the link cell adds `avg R`, `wdist L (last, max X), wmove M (mean), N averaged`
  (from `xdc_w_r*.csv`, instance 0's ranks, steps with rows from all of them).

### Semantics

- **Muon's input.** Instance 0 = A, 1 = B, each with its own weights and Muon momenta of the coded matrices. Muon's
  input (main_param.grad, overwritten after clipping) of every coded matrix at coded step n is

      c_n G^X_n,   G^X_n = x_n − x_(n−d) + ĝ_(n−d)   (n > d),   G^X_n = x_n   (n ≤ d)

  - x_n = the instance's own uncoded gradient at its own weights (the codec's A, units of the global mean);
  - ĝ_n = `per:1`'s decoded mean (main_grad);
  - c_n = the run's clip factor, from the global norm of ĝ and the Adam part, on time;
  - ĝ − x waits in a ring of d fp32 slots.
- **Common to both datacenters:** the exchange, clipping, the Adam part and all non-Muon gradient values (exact as
  without the codec, computed at each datacenter's own weights and averaged), the LR schedule.
- **Shadow basis.** The codec's state (basis, bins, caps, gains) comes from a shared proxy momentum
  M̃ ← lerp(M̃, c_n ĝ_n, 1 − mu), Muon's own op, starting as Muon's momentum after the exact warm-up step. Previous
  gradient = the clipped ĝ; D = own message − ĝ. This is exactly the plain codec's state on the same messages,
  used on time; a real datacenter has ĝ_n only at n + d. The shadow diagnostics and `mom_mismatch` use M̃.
- **Averaging** (every R-th coded step, after the optimizer step):
  - both instances' coded fp32 main params become S / 2, S = W^A + W^B from one inter-instance all-reduce (bitwise
    equal on both);
  - model params become their copy, before the intra-instance param all-gather;
  - momenta are not averaged.
- **Diagnostics** (every coded step, before an averaging):
  - wd2 = ‖2W − S‖² = ‖W^A − W^B‖², wm2 = ‖W_n − W_(n−1)‖² (W_(n−1) after the previous averaging), w2 = ‖W‖²;
  - per part kind in `xdc_w_r<rank>.csv`, and a line on rank 0.

  The main CSV is unchanged.
- **Logged loss.** Bridge reduces over `pg_collection.dp_cp` (all ranks of both instances), so it is the mean of the two
  datacenters' losses. Not shown separately.
- **Saving** is refused in `launch.sh` and `pretrain.py`; S1-S5 run only as `-screen` / `-fast8`.
- **Feasibility.** Nothing re-synchronises the instances' parameters: every parameter all-gather is intra-instance
  (LayerWise `dp_cp` = the intra-instance group under muon-zero1 0002), and Bridge asserts
  `check_weight_hash_across_dp_replicas_interval is None`.

### Unit test

Job 5714538 (debug, 1 node, 0:05, both test files), first submission (after 15 refusals by the QOS): **ALL PASSED**,
3778 checks, 0 failures, 4:11; `test_xdc_codec.py` 153 s.
- own2:1 / 2 / 8 against `per:1` on the same gradients:
  - exchange, messages, residuals and every main-CSV column bitwise `per:1`'s;
  - bases identical on both datacenters; proxy = `per:1`'s Muon momentum bitwise;
  - Muon's input = x_n − x_(n−d) + ĝ_(n−d) bitwise from independent copies (rel ≤ 3.1e-8 against float64);
  - each datacenter's momentum = lerp of its own input bitwise;
  - totals = Σ ĝ up to n − d plus the last d own gradients (rel ≤ 1.2e-8); the two totals differ by the last d own
    gradients;
  - `xdc_w` columns = own count (rel 0); weights and momenta differ;
  - an Adam parameter fed by each datacenter's own weights and averaged stays bitwise equal.
- own2:2 avg 3: weights bitwise equal on both exactly after steps 3, 6, 9, 12 (= the mean of the run without averaging
  at step 3); momenta = that run's; avg column; model params = averaged main params.
- `per:1`, `own:2`, `per:2+lag:1` gap head catch-up 2 = the L7 module bitwise (every CSV column, no `xdc_w` file).
- Log `logs/mbcscs-xdcl8-unit-5714538.log`.

### Snapshot and SUBMIT=0

- Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l8/mb-c0e164ed2a_mlm-a0f793dfa4_p-b26b3d14e72d` (its
  xdc_codec.py = the tested one). A failed first build attempt (relative path) left `….tmp.daint-ln004-179066` beside
  it, unused.
- Source snapshot `src-32fb76e50eb0`. Checked with `SUBMIT=0 SRC_SNAPSHOT=src-32fb76e50eb0 scripts/launch_l3.sh`:
  - S1-S5 `-screen`: debug, 2 nodes, 0:26, exit 600, save null last in the overrides, ckpt_step 500, resubmits 0, patch
    sets muon-zero1, muon-spectral, xdc-codec, key count 0;
  - S2 `-fast8`: 8 nodes, world 32, 0:28;
  - S1 full mode refused (saving);
  - refusals of gap head, catch-up, dark hold, avg without own2, own2:0, own2:2+h;
  - R1-screen regenerated identical to its L7 script (but the timestamp).

### Not verified

- The memory on the real model: +4(d + 2) B per coded value, +1.6 GB per GPU for own2:1 and +5.5 GB for own2:8 at 137M
  values on rank 0 (estimated; the screens ran).
- The extra time per step (one inter-instance all-reduce of the coded fp32 weights).
- That clipping with the common factor (instead of each datacenter's own norm) is immaterial.

## Brief L9: own head now, the mean for the rest late (2026-12-26)

Brief `BRIEF_L9_own_head.md` (H19-H21; THEORY_link.md §8, §10). WORKLOG §52. Submitted: the unit test only. Screens V1-V5
are for the lead.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Own head now, the mean for the rest late (2026-12-26, brief L9; …)";
  module 3003 → 3132 lines; 0002 / 0003 unchanged):
  - link patterns `ownhead:<d>` (parsed as kind lag, lag d, like `own:d`) and `ownhead2:<d>` (kind per, k 1, own2 = d,
    like `own2:d`), d ≥ 1;
  - `_head_piece` (the head cut);
  - the A contribution of `ownhead` in `_encode_link` (the `own:d` block, generalised);
  - `_own_heads` before the step (heads for `ownhead2`, agreement statistics for both);
  - `_own2_grads` takes the own head in place of x;
  - new CSV `xdc_h_r<rank>.csv` (H_FIELDS);
  - refusals (gap head, catch-up, dark hold; avg only with `ownhead2`).
- `launch.sh`, `train/pretrain.py`: the other worker's partial edits, reviewed and kept unchanged (see below).
- `tests/test_xdc_codec.py` section 19; `run_link` records the pure messages' mean (`psum32`).
- The lead's `scripts/launch_l3.sh`: V1-V5 (REF, U1-U5, S1-S5, `-fast8` and the other ids unchanged; the unknown-id
  message now lists U1-U5 and V1-V5).
- `scripts/screen_line.py`:
  - `ownhead2` gets `own2`'s weight cell;
  - both modes add `heads differ M (mean), head share S` from `xdc_h_r*.csv`.

### Semantics

- **Applied gradient** at coded step n, for both modes:

      G_n = H_n(x_n) − H_(n−d)(x_(n−d)) + ĝ_(n−d)   (n > d),    G_n = H_n(x_n)   (n ≤ d)

  - x_n = the own uncoded gradient (the codec's A, units of the global mean);
  - ĝ_n = the decoded mean of `per:1` (B:1.4 + EF senders, residuals and bits unchanged).
- **Basis for the head cut.** H_n(X) = inv(fwd(X) · [bin ≤ hb]) per part. It uses the codec's basis of coded step n,
  i.e. the basis that encodes step n's message, built after step n − 1 and identical on both instances. The head set
  is the L-shaped set min(i, j) < cuts_of(m)[hb + 1] that lag's head piece uses; h ∈ {1, 2, 5, 10, 25, 50} % of the
  rank. H_(n−d)(x_(n−d)) is the piece as cut at step n − d.
- **First d steps.** Only the own head is applied. The other directions get no gradient and step on momentum alone.
- **Run total.** Σ ĝ_s except for the last d own heads.
- **`ownhead:d` (one weight set, A's view, as `own:d`).** The existing inter-instance all-reduce forms G_n from two
  contributions:
  - A puts H_n(a_n) + (â_(n−d)/2 − H_(n−d)(a_(n−d))) (H_n(a_n) for n ≤ d);
  - B puts b̂_(n−d)/2 (0 for n ≤ d);
  - â, b̂ = the messages as sent. G is exact up to the bf16 rounding of the two views and of their sum.
  - Codec state as `own:d`: the basis from Muon's momentum and the gradient applied (G); the noise estimate from the
    pure messages' mean (the extra all-reduce). Clipping uses G's norm.
- **`ownhead2:d` (two weight sets).** This is `own2:d` with x replaced by H(x):
  - before the step, Muon's input becomes c_n (H_n(x_n) + (ĝ − H(x))_(n−d));
  - exchange, shared proxy momentum (built from the clipped ĝ), clip factor, `xdc_w` rows, averaging
    (`XDC_CODEC_LINK_AVG`) and the refusal of saving are all `own2`'s.
- **Kept in memory.**
  - `ownhead`: A keeps a ring of d fp32 slots (â/2 − H(a)), B a ring of d slots in the buffer dtype (b̂, as `own:d`),
    plus the pure messages' shard sum: about 4d B per value on A and 2d B on B, plus 2 B.
  - `ownhead2`: `own2`'s 4(d + 2) B per value (ring of ĝ − H(x), proxy, previous weights), plus one fp32 copy of H(x)
    per value during the step.
- **Head agreement** (`xdc_h_r<rank>.csv`, both modes, every coded step, one row per part kind):
  - columns: head_values, x2 = ‖x‖², hx2 = ‖H(x)‖², hd2 = ‖H(a) − H(b)‖², hg2 = ‖H(ĝ)‖², hdiff = √(hd2/hg2);
  - ĝ = the pure messages' mean for `ownhead`, main_grad for `ownhead2`;
  - one all-reduce of the head coefficients across the instances per step. Norms are taken on coefficients, since the
    basis is orthonormal;
  - rank 0 prints the totals over its instance (hdiff, head energy share, head share of the values).
- **Extra cost per step.**
  - `ownhead`: one fwd + inv per part on A at the exchange;
  - both: fwd(x) and fwd(ĝ) per part before the step, plus the head-coefficient all-reduce (about 6-10% of the values
    at h = 5, 30-44% at 25, depending on the aspect ratio);
  - `ownhead2`: also one inv per part and `own2`'s weight all-reduce.
- **Not allowed:** gap head, catch-up, dark hold; saving with `ownhead2`. The main CSV is unchanged.

### The other worker's partial edits

- `launch.sh`: pattern `ownhead2?:<d>`, tags `-lk<h>aownhead<d>` / `-lk<h>aownhead2d<d>` (= the module's `link_tag`),
  refusals (gap head, catch-up), `XDC_CODEC_LINK_AVG` and the saving refusal for `ownhead2`, docs, and a snapshot check
  (`Own head now, the mean for the rest late (2026-12-26, brief L9`, which my docstring carries, and `:ownhead2:` in
  pretrain.py). All correct; kept as they were.
- `train/pretrain.py` (help text, saving refused for `ownhead2`; not mentioned in the hand-over): correct, kept.
- `tests/test_xdc_codec.py`: two lines in `run_link` that read `xdc_h_r<rank>.csv` into `R["hrows"]`. I adopted that
  file name for the module's CSV and kept them.
- Its scratch copy (`tmp-work/l9`): byte-identical to the L8 module, nothing to take over.

### Unit test

Job 5718910 (debug, 1 node, 0:05, both test files), first submission: **ALL PASSED**, 3864 checks, 0 failures, 4:15;
`test_xdc_codec.py` 161 s, section 19 9.4 s.
- `ownhead:1` / `ownhead:2` (10 steps):
  - A's view = H_n(a_n) + â_(n−d)/2 − H_(n−d)(a_(n−d)), with H computed in float64 from the basis' raw factors (not
    Basis.fwd / inv): rel ≤ 4.3e-7; its head piece rel ≤ 4.3e-7;
  - B's view = b̂_(n−d)/2 bitwise; both bf16 views bitwise;
  - decoded sum = the formula, rel ≤ 2.2e-3 (bf16); total = Σ ĝ up to n − d + the last d heads, rel ≤ 2.4e-3;
  - `per:1`'s residual formula bitwise, first step = `per:1`, bits all bins;
  - sums, momenta and bases identical on both, flags 0.
- `ownhead2:1` / `ownhead2:2` against `per:1`:
  - exchange and main CSV bitwise; proxy = `per:1`'s momentum;
  - Muon's input = the formula, rel ≤ 4.3e-7;
  - momenta = lerp of the input, bitwise;
  - totals rel ≤ 7.4e-8; the two totals differ by the last d heads, rel ≤ 8.4e-7;
  - `xdc_w` = own count; weights and momenta differ; Adam parameter equal on both.
- `ownhead2:1` avg 3: weights bitwise equal on both exactly after steps 3, 6, 9 (= the mean of the run without
  averaging), momenta not averaged.
- `xdc_h` rows = own count (rel ≤ 2.1e-7). h = 50 has more head coefficients than h = 5 for every part kind, both = the
  L-shaped counts.
- `own:1`, `own2:1`, `alllag:1` = the L8 module bitwise (every CSV column, `xdc_w` rows, no `xdc_h` file).
- Log `logs/mbcscs-xdcl9-unit-5718910.log`.
- In the glue the two datacenters' synthetic gradients carry independent noise of the signal's size, so hdiff ≈ 1
  there. That says nothing about the real model.

### Screens (not submitted)

`SUBMIT=0`, pinned to `src-e34d6c0e56ea` (code `p-febaa92fa550`):

| id | link | run name tag |
|---|---|---|
| V1 | `5:acc:ownhead:1` | `-lk5aownhead1` |
| V2 | `5:acc:ownhead2:1` | `-lk5aownhead2d1` |
| V3 | `25:acc:ownhead2:1` | `-lk25aownhead2d1` |
| V4 | `5:acc:ownhead2:2` | `-lk5aownhead2d2` |
| V5 | `25:acc:ownhead2:2` | `-lk25aownhead2d2` |

- `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last in the overrides, resubmits 0, patch sets
  muon-zero1, muon-spectral, xdc-codec, key count 0. V2 `-fast8`: 8 nodes, 0:28.
- V2 full mode is refused (saving), as are `ownhead` with `XDC_CODEC_LINK_AVG`, gap head, catch-up, dark hold,
  `ownhead:0` and `ownhead2:1+h`.
- S2-screen regenerated on `src-32fb76e50eb0` is identical to its stored script but the timestamp.

### Not verified

- The runs.
- GPU memory and step time of the new modes on the real model (estimates above).
- Whether the real heads agree (the premise; the `xdc_h` column will tell).
- `ownhead` clips with G's norm, `ownhead2` with ĝ's norm (as `own:d` / `own2:d`); whether that matters.

## Brief L10: deadlines by rank, a later tail on top of the own head (2026-12-26)

Brief `BRIEF_L10_rank_deadlines.md` (H22, H23; THEORY_link.md §11, §12). WORKLOG §53. Submitted: the unit test only. The
screens W1-W5 and X1-X5 are for the lead.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Later tail by rank (2026-12-26, brief L10; …)"; module 3132 → 3203 lines;
  0002 / 0003 unchanged):
  - the link patterns `ownhead:<d1>` and `ownhead2:<d1>` take an optional `+tail:<t>:<d2>`, with t a head size
    (2, 5, 10, 25, 50) above h and d2 > d1;
  - `_tail_piece` (the tail cut);
  - a second ring (`tail_ring`, d2 slots) in `ownhead`'s contributions and in `ownhead2`'s Muon input;
  - tag `…tail<t>d<d2>`.
- `launch.sh`:
  - pattern `ownhead2?:<d1>+tail:(2|5|10|25|50):<d2>`, plus a check that t > h and d2 > d1;
  - tags `-lk5aownhead1tail25d2` and `-lk5aownhead2d1tail25d2`;
  - the gap-head refusal also covers the tail form;
  - a snapshot check for "Later tail by rank (2026-12-26, brief L10".
- `train/pretrain.py`: help text.
- `tests/test_xdc_codec.py`: section 20.
- The lead's `scripts/launch_l3.sh`: W1-W5 and X1-X5. Existing ids and modes are unchanged; the unknown-id message lists
  the new ids.
- `scripts/screen_line.py`: the link cell adds "tail from t% of the ranks d2 steps late". The head and weight cells
  work as for `ownhead` / `ownhead2`.

### Semantics

- **Applied gradient** at coded step n:

      G_n = H_n(x_n) − H_(n−d1)(x_(n−d1)) + [ĝ_(n−d1) − T_(n−d1)(ĝ_(n−d1))] + T_(n−d2)(ĝ_(n−d2))

- **The tail cut.** T_s(X) = inv(fwd(X) · [bin > tb]) in the codec's basis of coded step s, cut at step s. These are the
  coefficients with min(i, j) ≥ cuts_of(m)[tb + 1], where tb = CLOCK_HEAD_BINS[t] (the head's cut function; t = 25 →
  rank bins 6-7, t = 50 → bin 7). H is as in brief L9.
- **The three pieces.**
  - The head: the own gradient now, swapped for the mean d1 steps later.
  - The middle band (ranks c_h … c_t, with its L-shaped strips): the decoded mean d1 steps late.
  - The tail: the decoded mean d2 steps late.
- **Pieces that cannot have arrived contribute nothing.** For n ≤ d1 only H_n(x_n) is applied; for d1 < n ≤ d2 there is
  no tail.
- **Run total.** Σ ĝ_s up to n − d2, plus ĝ − T(ĝ) for the steps n − d2 < s ≤ n − d1, plus the last d1 own heads.
- **`ownhead` (one weight set).** Each instance cuts the tail of its own message at its step:
  - A puts H_n(a_n) + [â/2 − T(â)/2 − H(a)]_(n−d1) + [T(â)/2]_(n−d2);
  - B puts [b̂/2 − T(b̂)/2]_(n−d1) + [T(b̂)/2]_(n−d2).

  T is linear and both use the same basis, so the all-reduce forms the formula up to the bf16 rounding of the views and
  of their sum. Both rings are fp32: B's d1 ring is fp32 here, not the buffer dtype as without a tail.
  - Codec state as `ownhead`: basis from Muon's momentum and the applied G, noise from the mean of the pure messages,
    clipping from G's norm.
- **`ownhead2` (two weight sets).** Muon's input becomes c_n (H_n(x_n) + [ĝ − T(ĝ) − H(x)]_(n−d1) + [T(ĝ)]_(n−d2)).
  T(ĝ_n) is cut before the step, while the basis is still step n's. Proxy, clipping, `xdc_w`, averaging and the saving
  refusal are as for `own2` / `ownhead2`.
- **Memory.** +4·d2 B per coded value for the tail ring. In `ownhead`, B's d1 ring also grows from 2 to 4 B per slot.
- **Extra cost per step.**
  - `ownhead`: one fwd + inv per part on each instance at the exchange (the message's tail);
  - `ownhead2`: one fwd + inv per part before the step (ĝ's tail).
- **The CSVs** (`xdc_h`, `xdc_w`, main) are as without the tail; `xdc_h` still measures the head only.
- **Without `+tail`** both modes run the L9 code path (unit test: bitwise the L9 module).

### Unit test

Job 5720173 (debug, 1 node, 0:05, both test files), first submission: **ALL PASSED**, 3935 checks, 0 failures. The job
took 4:54, 6 s inside the limit, on a node about 20% slower than L9's; `test_xdc_codec.py` 198 s, section 20 11 s.
- (d1, t, d2) = (1, 25, 2), (1, 25, 8), (1, 50, 4), with H and T computed in float64 from the basis' raw factors (not
  Basis.fwd / inv):
  - `ownhead`: both views = the formula above (rel ≤ 6.1e-7; pieces not yet arrived contribute exactly nothing); both go
    out as their bf16 bitwise;
  - `ownhead`: decoded sum = the formula (rel ≤ 2.4e-3, bf16); total up to the pieces in flight (rel ≤ 2.6e-3);
    `per:1`'s residual formula, first step and bits; sums, momenta and bases identical on both, flags 0;
  - `ownhead2`: exchange and main CSV bitwise `per:1`'s; proxy = `per:1`'s momentum;
  - `ownhead2`: Muon's input = the formula (rel ≤ 6.6e-7); momenta = lerp of the input; totals rel ≤ 4.2e-7, their
    difference = the last d1 own heads (rel ≤ 9.0e-7);
  - `ownhead2`: weights differ, `xdc_w` rows every step, Adam parameter equal on both.
- Parse and tags of all L9 patterns = the L9 module's. Malformed tails are refused, as are gap head, catch-up and dark
  hold with a tail.
- `ownhead:1` and `ownhead2:1` = the L9 module bitwise (every CSV column, `xdc_w` and `xdc_h` rows). LOG_FIELDS,
  W_FIELDS and H_FIELDS are unchanged.
- Log `logs/mbcscs-xdcl10-unit-5720173.log`.

### Snapshot and screens (not submitted)

Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l10/mb-c0e164ed2a_mlm-a0f793dfa4_p-d3d51f0ec7df` (xdc_codec.py =
the tested one). Source snapshot **`src-afb086e1fc08`**. Checked with
`SUBMIT=0 SRC_SNAPSHOT=src-afb086e1fc08 scripts/launch_l3.sh <id>-screen`:

| id | link | run name tag |
|---|---|---|
| W1 | `5:acc:ownhead:1+tail:25:2` | `-lk5aownhead1tail25d2` |
| W2 | `5:acc:ownhead:1+tail:25:4` | `-lk5aownhead1tail25d4` |
| W3 | `5:acc:ownhead:1+tail:10:2` | `-lk5aownhead1tail10d2` |
| W4 | `5:acc:ownhead:1+tail:50:4` | `-lk5aownhead1tail50d4` |
| W5 | `5:acc:ownhead:1+tail:50:8` | `-lk5aownhead1tail50d8` |
| X1 | `5:acc:ownhead:1+tail:25:8` | `-lk5aownhead1tail25d8` |
| X2 | `5:acc:ownhead:1+tail:10:4` | `-lk5aownhead1tail10d4` |
| X3 | `5:acc:ownhead2:1+tail:25:2` | `-lk5aownhead2d1tail25d2` |
| X4 | `5:acc:ownhead2:1+tail:25:4` | `-lk5aownhead2d1tail25d4` |
| X5 | `5:acc:ownhead2:1+tail:50:8` | `-lk5aownhead2d1tail50d8` |

- All ten `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last in the overrides, resubmits 0, key
  count 0. W1 and X3 `-fast8`: 8 nodes, 0:28.
- Refused:
  - X3 in full mode (saving);
  - t ≤ h, t < h at h 25, d2 = d1, t = 30, `own2:1+tail`;
  - gap head and catch-up with a tail;
  - a tail id on the L9 snapshot (snapshot check).
- V2-screen regenerated on `src-e34d6c0e56ea` is identical to its stored script but the timestamp.

### Deviations

- t may be any head size above h (2, 5, 10, 25, 50), not only 10, 25, 50.

### Not verified

- The runs.
- Memory and step time of the tail on the real model (estimates above).
- That the unit-test job keeps fitting into 5 minutes: 4:54 on a slow node.

## Brief L11: timing of the Adam part (2026-12-26)

Brief `BRIEF_L11_adam_timing.md` (H24, H25). The Adam-part codec is A1's (`A1_adam_part.md`, WORKLOG §41). WORKLOG §54.
Submitted: the unit test only. The screens Y1-Y5 and Z1-Z5 are for the lead.

### What was built

- `0002-xdc-adam.patch` (A1's patch; its header gets an "L11" paragraph; `xdc_adam.py` 998 → 1094 lines; the other two
  files of 0002 and the patches 0001 / 0003 unchanged; 0003 still applies on top):
  - scheme `X` = no coding (the message is the own gradient as it sits in the buffer; 16 bits per value);
  - `parse_link` and `configure(..., link=)`: `lag:<d>`, `own:<d>`, `own:inf`;
  - `_Codec._link_view` (this instance's contribution) and a ring of d slots per coded piece;
  - a debug record of the messages as sent (tests only);
  - the registration line and the per-step log line name the link.
- `train/pretrain.py`: `--xdc-adam-link`, passed to `configure` only when set.
- `launch.sh`:
  - `XDC_ADAM=X` accepted;
  - `XDC_ADAM_LINK=lag:<d>|own:<d>|own:inf` (needs `XDC_ADAM`), tag `-xl<link>` after the `-xa` tag (own:2 → `-xlown2`);
  - snapshot check "Timing of the Adam part (2026-12-26, brief L11" plus `--xdc-adam-link` in pretrain.py.
- `tests/test_xdc_adam.py`: section 4 (`link-parse`, `link-glue`).
- `tests/run_xdc_adam_tests.sbatch` (A1's runner): opt-in `PARALLEL=1`. The test files run at the same time, each on its
  own NPROC GPUs, each into `logs/unit-<job>-<i>.log`, which is copied into the job log afterwards. The default, one
  after the other, is unchanged.
- The lead's `scripts/launch_l3.sh`: Y1-Y5 and Z1-Z5 (existing ids and modes unchanged; `XDC_ADAM_LINK` in the unset
  line).
- `scripts/screen_line.py`: with `--xdc-adam` in the command line the link cell adds
  `Adam <scheme>[ + EF][, link <spec>] (bits/value B, mismatch M)` from `xdc_adam_r*.csv`. Without a Muon link the cell
  starts with "-".

### Semantics

- **Where the gradient is intercepted.** The Adam part's gradient is intercepted where A1's codec replaces it: the
  owned pieces of the tensors with ≥ 65,536 values, before the inter-instance all-reduce. At 0.8B that is the tied
  embedding / output matrix. Smaller tensors (norm gains) stay exact and on time.
- **The sender is unchanged.** Message, error-feedback residual and bits are as without the link. Only the value put
  into the buffer changes:
  - `lag:<d>`: each instance puts its message of coded step n − d (ring of d slots in the buffer dtype, lossless), so
    the sum is the decoded mean of step n − d. For n ≤ d both put 0.
  - `own:<d>`: A (instance 0) puts a_n − a_(n−d)/2, B puts b̂_(n−d)/2. The sum is a_n + (b̂_(n−d) − a_(n−d))/2, brief
    L7's own:d for the Adam part and A's view, with one weight set. For n ≤ d, A puts a_n and B 0.
    - a = the own gradient in units of the global mean; b̂ = B's message as sent.
    - The rings hold A's own gradient and B's message, both in the buffer dtype.
  - `own:inf`: A puts a_n and B 0, for good: the applied gradient is exactly A's own.
- **What Adam sees.** Adam works on the applied gradient as without the knob: clipping (global norm over the applied
  gradients), m, v, step count, bias correction and weight decay.
  - The second moment sees the applied gradient. With `own:d` that includes A's own noise; the unit test checks
    v = β2 v + (1 − β2) g² of the applied gradient.
  - With `lag:d`, the first d coded steps apply 0 to the coded pieces. Adam then decays m by β1 and v by β2, counts
    the step, and still moves the weights on m (plus weight decay).
  - The bias correction needs no care here: the screens start from step 500, where 1 − β^t ≈ 1. Only a run that
    started with the link from step 1 would see v and m depressed by the zero steps.
- **State and diagnostics.** Both instances apply the same sum, so m, v and the weights stay identical and
  `adam_mismatch` stays 0. The CSV columns eG2 / G2 and the shadow columns (eU2, dV2) then measure the applied gradient
  against the exact, on-time average.
- **`X` is bitwise the exact exchange.** The unit test checks this on the decoded sums and on Adam's state and weights,
  against the same run without the module.
- **Memory.** d × 2 B per coded value for the ring. At 0.8B on 2 nodes an instance's 4 ranks share the 254M values,
  so that is about 127 MB per rank and step of delay.
- **Muon side.** Independent: it uses whatever `XDC_CODEC` / `XDC_CODEC_LINK` say.
- **Without the knob** every number is as before (unit test against A1's module).

### Unit test

Job 5720566 (debug, 1 node, 0:05, both test files, `PARALLEL=1`), first submission (after 49 QOS refusals): **ALL
PASSED**, 4132 checks, 0 failures, 4:21.
- Timing: `test_xdc_adam.py` ran on GPUs 0-1 (done after 61 s, tests 9 s), `test_xdc_codec.py` on GPUs 2-3 (234 s,
  tests 183 s). One after the other the job would have needed about 5:20: L10's sequential job already took 4:54.
- Section 4:
  - `X`: decoded sum = the exact all-reduce bitwise every step; Adam's m, v and weights = the run without the module
    bitwise; 16 bits per value.
  - Link runs: `X` with lag:1, lag:2, own:1, own:4, own:inf; S + EF with lag:1 and own:2; Q:4:g128 with own:1.
    - The views are bitwise the formula, built from copies of both instances' own gradients and messages gathered in
      the test.
    - Decoded sums and totals hold to bf16 rounding (rel ≤ 3.2e-3; own:inf exact).
    - Small tensors and the rest of the buffer are on time.
    - Adam's state is identical on both, `adam_mismatch` 0.
    - v = β2 v + (1 − β2) g² of the applied gradient (rel ≤ 4.5e-8).
    - The sender's CSV columns (bits, bits_fixed, eA2, A2, eps2) equal the run without the link.
  - Q:4:g128, S + EF and V:1 without a link = A1's module (sha256 checked) bitwise: sums, m, v, weights, every CSV
    column but timings.
- All earlier sections of both files passed. Logs: `logs/mbcscs-xdcl11-unit-5720566.log`, `logs/unit-5720566-0.log`
  (Adam), `logs/unit-5720566-1.log` (codec).

### Snapshot and screens (not submitted)

Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l11/mb-c0e164ed2a_mlm-a0f793dfa4_p-e7eeb24f39ff`. It holds 0001 of
brief L10 (xdc_codec.py = L10's) and the new 0002 (xdc_adam.py = the tested one). Source snapshot **`src-cbca05515208`**.
Checked with `SUBMIT=0 SRC_SNAPSHOT=src-cbca05515208 scripts/launch_l3.sh <id>-screen`:

| id | Adam part | Muon | run name tags |
|---|---|---|---|
| Y1 | X, lag:1 | B:1.4 + EF | `-xaX-xllag1` |
| Y2 | X, lag:2 | B:1.4 + EF | `-xaX-xllag2` |
| Y3 | X, own:1 | B:1.4 + EF | `-xaX-xlown1` |
| Y4 | X, own:4 | B:1.4 + EF | `-xaX-xlown4` |
| Y5 | X, own:inf | B:1.4 + EF | `-xaX-xlowninf` |
| Z1 | X, lag:4 | B:1.4 + EF | `-xaX-xllag4` |
| Z2 | S + EF, own:2 | B:1.4 + EF | `-xaSef-xlown2` |
| Z3 | S + EF, lag:1 | B:1.4 + EF | `-xaSef-xllag1` |
| Z4 | X, own:1 | `5:acc:ownhead:1` | `-lk5aownhead1-xaX-xlown1` |
| Z5 | X, lag:1 | `5:acc:ownhead:1` | `-lk5aownhead1-xaX-xllag1` |

- All ten `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last, resubmits 0, key count 0. Z4 `-fast8`:
  8 nodes, 0:28.
- Refused:
  - `XDC_ADAM_LINK` without `XDC_ADAM`, and with `XDC_ADAM_BENCH`;
  - malformed links;
  - `XDC_ADAM=X:1`;
  - a Y id on the L10 snapshot (snapshot check).
- Regenerated identical to their stored scripts but the timestamp: W1-screen (`src-afb086e1fc08`) and C2-screen (lead's
  Adam S + EF id, `src-c3b548fd999c`).

**Line tool.** `scripts/screen_line.py` for all ten (`pack_screens.sh --launcher scripts/launch_l3.sh --line-tool
scripts/screen_line.py`).
- Its gap "vs ref 5598743" (B:1.4 + EF, Adam exact) is the on-time control for the lossless Y1-Y5 and Z1, since `X` is
  bitwise the exact exchange.
- For Z2 / Z3 the on-time control is C2 (Adam S + EF without a link): subtract C2's gap.
- For Z4 / Z5 compare with V1 (Muon `ownhead:1`, Adam exact).
- `screen_line_adam.py` (A1's, gap against the control 5566130 only) is unchanged and not needed.

### Deviations

- The unit-test job uses the runner's new `PARALLEL=1`. It is the same job type (1 node × 5 min, both test files), but
  not the sequential submission of WORKLOG §49, which no longer fits into 5 minutes.
- The Adam link covers the coded pieces only (tensors ≥ 65,536 values: at 0.8B the embedding / output matrix, 99.8% of
  the Adam values). The norm gains stay exact and on time.

### Not verified

- The runs.
- What happens to the Adam part in a run that starts with `lag:d` from step 1 (bias correction after zero steps):
  stated, not tested.
- FusedAdam (the optimizer of the real runs) with the link: the unit test uses torch AdamW. The link only changes the
  gradient Adam receives.

## Brief L12: extrapolate a late part by its lateness (2026-12-26)

Brief `BRIEF_L12_extrapolated_late_part.md` (H26-H28; THEORY_link.md §14). WORKLOG §55. Submitted: the unit test only. The
screens E1-E5 and F1-F5 are for the lead.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Extrapolated late piece (2026-12-26, brief L12; …)"; module 3203 → 3258
  lines; 0002 = L11's, 0003 unchanged):
  - `configure(..., extrap=kappa)` (a number ≥ 0; 0 = off);
  - `_Codec._extrap`, applied where the late piece is applied: lag's bulk in `_encode_link`, `ownhead`'s tail in
    `_encode_link`, `ownhead2`'s tail in `_own2_grads`;
  - one more ring slot when the knob is on.
  - Refused: extrap without plain `lag:<d>` or a `+tail` link (per:k, own, own2, alllag, headlag, lag+pkt, per+lag and
    `ownhead` without tail are refused), with gap head or catch-up, and for non-finite or negative values.
- `train/pretrain.py`: `--xdc-codec-link-extrap`, passed only when nonzero.
- `launch.sh`: `XDC_CODEC_LINK_EXTRAP=<kappa>` with the same rules (0 = off: no tag, no argument), tag `-ex<kappa>` after
  the -lk tag, snapshot check.
- `tests/test_xdc_codec.py`: section 21.
- The lead's `scripts/launch_l3.sh`: E1-E5, F1-F5. V6-V8 and the other ids and modes are unchanged;
  `XDC_CODEC_LINK_EXTRAP` is in the unset line.
- `scripts/screen_line.py`: the link cell adds "late piece extrapolated, kappa K".

### Semantics

- **The applied late piece:** x_(n−d) + κ (x_(n−d) − x_(n−d−1)), with x being:
  - for plain `lag:<d>`: the bulk piece B_s of step s as lag applies it today (message − head piece, cut in the basis
    of its own step); the head stays on time;
  - for `ownhead:<d1>+tail:<t>:<d2>` and `ownhead2:…+tail:…`: the tail piece, with d = d2; head and middle band as
    before.
- **Who extrapolates what.** Each instance extrapolates its own pieces: lag's bulk of its own message, `ownhead`'s half
  tail of its own message, `ownhead2`'s T(ĝ). The operation is linear, so the all-reduce (lag, `ownhead`) or the common
  ĝ (`ownhead2`) yields the extrapolation of the decoded mean's piece.
- **First steps.**
  - n ≤ d: nothing for the piece, as without the knob.
  - n = d + 1: x_1 alone (κ acts as 0, since x_0 does not exist).
  - From n = d + 2 on: the formula.
- **Run total.** Today's total plus κ (x_last applied − x_first), from telescoping.
- **Memory.** The ring keeps d + 1 slots instead of d. This step's slot holds x_(n−d−1) and is read before it is
  overwritten. That costs one more fp32 copy per coded value (4 B; about 0.55 GB per GPU at 137M values on rank 0).
- **Unchanged.** Senders, residuals, bits, basis and noise estimates. lag's noise estimate still uses the mean of the pure
  messages. Without the knob, or with κ = 0, the existing code path runs: the unit test checks it bitwise against the
  L10 module.

### Unit test

Job 5720932 (debug, 1 node, 0:05, both test files, `PARALLEL=1`), first submission (after 38 QOS refusals): **ALL
PASSED**, 4311 checks, 0 failures, 4:54.
- Timing: `test_xdc_adam.py` 8 s of tests; `test_xdc_codec.py` 221 s of tests (section 21: 11 s), finished at 4:46 into
  the job on a slow node (nid006566, the same as L10's). The codec file alone now nearly fills the 5-minute limit even
  with the parallel runner (see Not verified).
- `lag:1`, `lag:2`, `lag:3` with κ = 1 and 2:
  - view = head_n + B_(n−d) + κ (B_(n−d) − B_(n−d−1)) bitwise from the recorded bulk pieces (B_(n−d) alone at n = d + 1,
    head alone before); as sent its bf16 / 2, bitwise;
  - decoded sum = the formula of both datacenters (rel ≤ 2.4e-3, bf16);
  - total = today's total + κ (B_last − B_first) (rel ≤ 5.5e-3);
  - the sender's residual bitwise per:1's; sums, momenta and bases identical on both, flags 0.
- `ownhead:1+tail:25:2` κ = 1:
  - both views with the late tail extrapolated, against H and T from the basis' raw factors in float64 (rel ≤ 6.1e-7);
  - decoded sum (rel ≤ 2.4e-3) and telescoped total (rel ≤ 4.0e-3).
- `ownhead2:1+tail:25:2` κ = 1: exchange and main CSV bitwise per:1's; Muon's input with the extrapolated tail (rel
  ≤ 6.6e-7).
- Configure refusals as listed above. `lag:2` extrap 0, `ownhead:1+tail:25:2` and `ownhead2:1+tail:25:2` extrap 0 = the
  L10 module bitwise (sums, momenta, weights, Adam, every CSV column, `xdc_w` / `xdc_h` rows).
- All earlier sections of both files passed. Logs: `logs/mbcscs-xdcl12-unit-5720932.log`, `logs/unit-5720932-0.log`,
  `logs/unit-5720932-1.log`.

### Snapshot and screens (not submitted)

Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l12/mb-c0e164ed2a_mlm-a0f793dfa4_p-b025a4ba8f50`. Its xdc_codec.py
is the tested one (L10 + L12); xdc_adam.py is L11's. Source snapshot **`src-7aa328e1834f`** (contains L10, L11, L12).
Checked with `SUBMIT=0 SRC_SNAPSHOT=src-7aa328e1834f scripts/launch_l3.sh <id>-screen`:

| id | link | κ | run name tags |
|---|---|---|---|
| E1 | `5:acc:lag:1` | 1 | `-lk5alag1-ex1` |
| E2 | `5:acc:lag:2` | 1 | `-lk5alag2-ex1` |
| E3 | `5:acc:lag:2` | 2 | `-lk5alag2-ex2` |
| E4 | `5:acc:lag:2` | 0.5 | `-lk5alag2-ex0.5` |
| E5 | `5:acc:lag:3` | 2 | `-lk5alag3-ex2` |
| F1 | `5:acc:ownhead:1+tail:25:2` | 1 | `-lk5aownhead1tail25d2-ex1` |
| F2 | `5:acc:ownhead:1+tail:25:4` | 3 | `-lk5aownhead1tail25d4-ex3` |
| F3 | `5:acc:ownhead:1+tail:50:4` | 3 | `-lk5aownhead1tail50d4-ex3` |
| F4 | `5:acc:lag:4` | 3 | `-lk5alag4-ex3` |
| F5 | `5:acc:lag:3` | 3 | `-lk5alag3-ex3` |

- All ten `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last, resubmits 0, key count 0. E2 `-fast8`:
  8 nodes, 0:28.
- Refused: extrap with per:1, `ownhead:1` (no tail), `lag:1+pkt:0.3`, gap head, without a link, a non-number; an E id on
  the L11 snapshot (snapshot check).
- κ = 0 gives no tag and no argument.
- W1-screen and Y1-screen regenerate identical to their stored scripts but the timestamp.
- Line tool `scripts/screen_line.py` (shows κ).

### Deviations

- None in the semantics. κ is a separate knob, not part of the link spec. extrap is refused with gap head and catch-up
  (the brief does not ask for those combinations).

### Not verified

- The runs.
- The memory of the extra slot on the real model (estimated).
- That the next unit-test job still fits into 5 minutes: `test_xdc_codec.py` alone took 4:46 of the job on a slow node.
  A further section needs either a split of that file into two test files (the parallel runner takes two at a time on
  4 GPUs, so the Adam file would have to join one of them) or trimmed older sections.

## Brief L13: separate lateness for the head and for the rest (2026-12-26)

Brief `BRIEF_L13_head_and_bulk_delays.md` (H29, H30; THEORY_link.md §14, §16). WORKLOG §56. Submitted: the unit test only.
The screens L1-L5 and P1-P5 are for the lead.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Head and bulk late by different amounts (2026-12-26, brief L13; …)"; module
  3258 → 3369 lines; 0002 = L11's, 0003 unchanged):
  - link pattern `headlag:<dh>+lag:<db>` (dh, db ≥ 1), parsed as kind lag, late "split", hlag dh, blag db, lag max(dh, db);
    tag `…headlag<dh>lag<db>`;
  - `configure(..., hextrap=kappa_h)`;
  - `_split_view` with a head ring and a bulk ring, and the helpers `_ring_late` / `_ring_put`;
  - `extrap` (brief L12) extended to the bulk of the new pattern;
  - the codec's `late_mode` routes dh = db without extrapolation through alllag's path;
  - refused: the new pattern with gap head or catch-up; hextrap without `headlag:<d>` / `headlag:<dh>+lag:<db>`, with gap
    head or catch-up, negative or non-finite; extrap on `headlag:<d>` (its bulk is on time).
- `train/pretrain.py`: `--xdc-codec-link-hextrap`, passed only when nonzero.
- `launch.sh`:
  - the pattern and its tag;
  - `XDC_CODEC_LINK_HEXTRAP=<kappa_h>` (0 = off), tag `-hx<kappa_h>` before `-ex`;
  - `XDC_CODEC_LINK_EXTRAP` accepted with the new pattern;
  - gap-head and catch-up refusals;
  - snapshot check.
- `tests/test_xdc_codec.py`:
  - section 22;
  - new `XDC_TEST_PART=1/2|2/2`: part 2 = the sections in `PART2` (gap, perlag, delay, bench, headdelay), part 1 = the
    others; output directory suffixed `-p1` / `-p2`; unset = all sections as before.
- `tests/run_xdc_adam_tests.sbatch` (`PARALLEL=1`):
  - entry i runs on GPU pair i mod (4 / NPROC), the entries of a pair one after the other;
  - an entry `<file>:<k>/<m>` runs the file with `XDC_TEST_PART=<k>/<m>` (also in the sequential mode);
  - two plain entries behave as before.
- The lead's `scripts/launch_l3.sh`: L1-L5, P1-P5. H1-H8, K1-K5 and all other ids and modes are unchanged;
  `XDC_CODEC_LINK_HEXTRAP` is in the unset line; the unknown-id message lists H, K, L, P.
- `scripts/screen_line.py`: the link cell adds "head dh late, bulk db late" and "head extrapolated over two steps,
  kappa_h K" (and κ as in L12).

### Semantics

- **The pattern.** One weight set, no own gradient. Each instance splits its message into the head piece and the bulk
  piece exactly as lag does: head = inv(Ĉ·H) in the encode basis of its step (rank bins 0..hb), bulk = message − head.
  It puts into the buffer

      H_(n−dh) + κh (H_(n−dh) − H_(n−dh−2))  +  B_(n−db) + κ (B_(n−db) − B_(n−db−1))

  (units of A, divided by the scale as lag does). The decoded sum is therefore the same pieces of the decoded mean.
- **Not arrived / no older piece.** A piece that has not arrived contributes nothing (n ≤ dh: no head; n ≤ db: no bulk;
  both: 0). An extrapolation whose older piece does not exist yet acts as κ = 0 (κh: n ≤ dh + 2; κ: n = db + 1).
- **Head extrapolation.** It spans two steps, so it keeps the phase of a period-2 signal.
- **κ and the Adam part.** κ is `XDC_CODEC_LINK_EXTRAP` (brief L12) and acts on the bulk only. `XDC_ADAM_LINK` combines as
  with every other pattern (it is independent; L2 uses it).
- **dh = db without extrapolation** takes alllag:d's path (the whole message of step n − d) and is bitwise `alllag:d`
  (unit test). With extrapolation, dh = db goes through the split path; there the sum head + bulk equals the message up
  to fp32 rounding.
- **κh on plain `headlag:<d>`.** It goes through the same split path with the bulk on time (B_n).
- **Unchanged.** `headlag:<d>`, `lag:<d>`, `alllag:<d>` without the knobs are unchanged (unit test against the L12
  module). The sender, residual, bits, basis and noise estimate are as lag's (noise from the mean of the pure messages,
  the extra all-reduce).
- **Memory.** fp32 rings: the head dh slots (+ 2 with κh), the bulk db slots (+ 1 with κ). Each slot is one fp32 copy per
  coded value (4 B, about 0.55 GB per GPU at 0.8B on 2 nodes): `headlag:2+lag:1` keeps 3 slots, P1 (κh 1) 5.

### Unit test

Job 5721128 (debug, 1 node, 0:05, `PARALLEL=1`, `TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py:1/2
tests/test_xdc_codec.py:2/2"`), first submission (after 17 QOS refusals): **ALL PASSED**, 4377 checks, 0 failures, 3:11.
- Timing:
  - GPUs 0-1: `test_xdc_adam.py` (tests 9 s, done 17:34:04), then part 2 of the codec file (72 s of tests, done 17:35:30);
  - GPUs 2-3: part 1 (110 s of tests, done 17:35:44).
  - The two parts ran 41 distinct sections between them, no section twice: L12's 39 plus the two new ones.
  - L12's job, one codec run, took 4:54.
- Section 22:
  - parse / tag / step for the new pattern; the other patterns parse as in L12;
  - refusals as listed above; the split path against alllag's path;
  - (dh, db) = (2, 1), (2, 2), (4, 1), (3, 1), each without and with κh = 1; (2, 1) with κh = 1 and κ = 1; `headlag:2`
    with κh = 1 (bulk on time):
    - the view is bitwise the formula, computed from the recorded head and bulk pieces of every step; as sent, its
      bf16 / 2, bitwise;
    - decoded sum = the formula of both datacenters (rel ≤ 2.4e-3, bf16), and the telescoped total (rel ≤ 4.7e-3);
    - the sender's residual bitwise per:1's; sums, momenta and bases identical on both, flags 0;
  - `headlag:2+lag:2` without κh = `alllag:2` bitwise (sums, momenta, weights, every CSV column);
  - `headlag:2`, `lag:1`, `alllag:2` = the L12 module bitwise.
- All earlier sections of both files passed.
- Logs: `logs/mbcscs-xdcl13-unit-5721128.log`, `logs/unit-5721128-{0,1,2}.log`.

### Snapshot and screens (not submitted)

Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l13/mb-c0e164ed2a_mlm-a0f793dfa4_p-a7c74e4388c8`. xdc_codec.py =
the tested one (L10-L13); xdc_adam.py = L11's. Source snapshot **`src-1ddd71a5e09c`**. Checked with
`SUBMIT=0 SRC_SNAPSHOT=src-1ddd71a5e09c scripts/launch_l3.sh <id>-screen`:

| id | link | extra | run name tags |
|---|---|---|---|
| L1 | `5:acc:headlag:2+lag:1` | – | `-lk5aheadlag2lag1` |
| L2 | `5:acc:headlag:2+lag:1` | Adam S + EF, `XDC_ADAM_LINK=lag:1` | `-lk5aheadlag2lag1-xaSef-xllag1` |
| L3 | `5:acc:headlag:4+lag:1` | – | `-lk5aheadlag4lag1` |
| L4 | `5:acc:headlag:3+lag:1` | – | `-lk5aheadlag3lag1` |
| L5 | `5:acc:headlag:2+lag:2` | κ 1 | `-lk5aheadlag2lag2-ex1` |
| P1 | `5:acc:headlag:2+lag:1` | κh 1 | `-lk5aheadlag2lag1-hx1` |
| P2 | `25:acc:headlag:2+lag:1` | – | `-lk25aheadlag2lag1` |
| P3 | `2:acc:headlag:2+lag:1` | – | `-lk2aheadlag2lag1` |
| P4 | `5:acc:headlag:4+lag:2` | κ 1 | `-lk5aheadlag4lag2-ex1` |
| P5 | `5:acc:headlag:2+lag:1` | κ 1 | `-lk5aheadlag2lag1-ex1` |

- All ten `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last, resubmits 0, key count 0. L1 and L2
  `-fast8`: 8 nodes, 0:28.
- Refused: the new pattern with gap head or catch-up, κh on `lag:1`, κ on `headlag:2`, `headlag:0+lag:1`, κh `x`, an L id
  on the L12 snapshot (snapshot check).
- Allowed: κh on `headlag:2` (tag `-lk5aheadlag2-hx1`); κh 0 = off (no tag).
- K1-screen and E2-screen regenerate identical to their stored scripts but the timestamp.
- Line tool `scripts/screen_line.py` (shows both latenesses, κh and κ; the Adam cell for L2).

### Deviations

- κh also acts on `headlag:<d>` (bulk on time). The brief defines it for the new pattern only; plain `headlag:d` without
  the knob is unchanged.
- The test harness splits the codec file into two parts, and the runner schedules more entries than GPU pairs. Both are
  opt-in; the defaults are unchanged.

### Not verified

- The runs.
- The memory of the rings on the real model (estimated above).

## Brief L14: extrapolate a late part with the slope of its own momentum (2026-12-26)

Brief `BRIEF_L14_momentum_slope.md` (H31-H33; THEORY_link.md §17). WORKLOG §57. Submitted: the unit test only. The screens
T1-T5 and R6-R10 are for the lead.

### What was built

- `0001-xdc-codec.patch` (docstring paragraph "Momentum-slope extrapolation (2026-12-26, brief L14; …)"; module 3369 → 3453
  lines; 0002 = L11's, 0003 unchanged):
  - `configure(..., mextrap=kappa_m)` and `configure(..., extrap_gap=2)`;
  - `_Codec._mx` (the EMA step and the extrapolation), with helpers `_mom_f` (Muon's momentum, fp32) and `_bulk_of`
    (X − H(X));
  - the knob is applied where the late piece is applied: lag's bulk in `_encode_link`, `ownhead`'s tail in
    `_encode_link`, the split path's bulk in `_split_view`, `ownhead2`'s tail in `_own2_grads`;
  - the rings of brief L12 / L13's extrapolation keep d + ex_gap slots (ex_gap 1 = as before);
  - refused: mextrap without `lag:<d>` / `headlag:<dh>+lag:<db>` / `+tail`, together with extrap, with gap head or
    catch-up, negative or non-finite; extrap_gap other than 1 / 2, or 2 without extrap;
  - `headlag:<d>+lag:<d>` with mextrap takes the split path, not alllag's.
- `train/pretrain.py`: `--xdc-codec-link-mextrap` and `--xdc-codec-link-extrap-gap`, passed only when set.
- `launch.sh`:
  - `XDC_CODEC_LINK_MEXTRAP=<kappa_m>` (0 = off), tag `-mx<kappa_m>`;
  - `XDC_CODEC_LINK_EXTRAP=<kappa>:2`, tag `-ex<kappa>g2`, argument `--xdc-codec-link-extrap-gap 2`;
  - refusals; snapshot check.
- `tests/test_xdc_codec.py`:
  - section 23, in part 2 of the split;
  - `run_link` records the module's S per step (`ms`).
- The lead's `scripts/launch_l3.sh`: T1-T5, R6-R10 (existing ids and modes unchanged; `XDC_CODEC_LINK_MEXTRAP` in the
  unset line).
- `scripts/screen_line.py`: "late piece extrapolated by its momentum slope, kappa_m K"; for the `:2` variant "late piece
  extrapolated (raw difference over 2 steps), kappa K".

### Semantics

- **The momentum slope.** For the late pieces of briefs L12 / L13 (the bulk of `lag:<d>`, the tail of `…+tail:…`, the bulk
  of `headlag:<dh>+lag:<db>`) the applied piece is

      P_n + κ_m (S_n − S_(n−1)),   S_n = torch.lerp(S_(n−1), P_n, 1 − μ)   (μ = Muon's momentum, 0.95)

  P_n is the raw late piece applied at step n without extrapolation. Each instance uses its own pieces: lag's and
  headlag+lag's bulk of its own message, `ownhead`'s half tail of its own message, `ownhead2`'s common T(ĝ). The operation
  is linear, so the all-reduce (or the common ĝ) gives the decoded mean's extrapolation.
- **S, the shadow.** One per coded matrix, in matrix space, fp32. It is updated only with raw pieces, never with
  extrapolated ones, and only on steps that have a piece. Before the first piece arrives (n ≤ d) nothing is applied for
  the piece and S stays unchanged.
- **How S starts.** At the codec's first coded step, at the matching piece of the momentum, cut in that step's encode
  basis:
  - lag / headlag+lag: the bulk of Muon's momentum, M − H(M);
  - `ownhead`: half the tail of Muon's momentum (each instance puts half the tail);
  - `ownhead2`: the tail of the shared proxy momentum.

  Muon's momentum there is the one after the exact warm-up step (with one weight set it is the same on both instances).
  This avoids the 20-step ramp that a start at 0 would put into the slope, a spurious term of size κ_m (1 − μ) P.
- **The raw difference over two steps** (`extrap_gap = 2`): x_(n−d) + κ (x_(n−d) − x_(n−d−2)) for the same pieces. κ acts
  as 0 while x_(n−d−2) does not exist. The rings keep d + 2 slots.
- **Memory.**
  - momentum slope: one fp32 copy per coded value (S; about 0.55 GB per GPU at 0.8B on 2 nodes); the rings stay at d slots;
  - `:2` variant: one more ring slot than brief L12's (d + 2 instead of d + 1).
- **Unchanged.** The sender, residual, bits, basis, noise estimate and clip factor. Without the knobs every number is the
  L13 module's (unit test).

### Unit test

Job 5721246 (debug, 1 node, 0:05, `PARALLEL=1`, `TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py:1/2
tests/test_xdc_codec.py:2/2"`), first submission (after 13 QOS refusals): **ALL PASSED**, 4501 checks, 0 failures, 3:20.
- Timing: part 1 117 s of tests; Adam 11 s, then part 2 87 s. The parts ran 43 distinct sections, none twice.
- Section 23:
  - refusals and acceptance as listed above;
  - `lag:2` and `lag:4` with κ_m = 1 and 3, `headlag:2+lag:2` with κ_m = 1:
    - view = head (on time, or H_(n−2)) + B_(n−d) + κ_m (S_n − S_(n−1)), bitwise from the recorded pieces and an EMA
      computed in the test from the module's starting S;
    - S bitwise that EMA on every step, unchanged on the steps without a piece;
    - S's start = the bulk of Muon's momentum after the warm-up step, in the basis of step 1, computed in float64 from
      the basis' raw factors (rel ≤ 2.2e-7);
    - decoded sum to bf16 rounding; the sender's residual bitwise per:1's;
  - `lag:2` and `headlag:2+lag:1` with extrap 0.5:2: the raw difference over two steps bitwise;
  - `ownhead:1+tail:25:2` κ_m = 1: start = half the tail of the momentum (rel 3.5e-7); views against H, T and the EMA in
    float64 (rel ≤ 6.1e-7);
  - `ownhead2:1+tail:25:2` κ_m = 1: exchange = per:1's bitwise; Muon's input with S started at the proxy's tail (rel
    ≤ 6.6e-7);
  - `lag:2`, `lag:2` extrap 1, `headlag:2+lag:1` extrap 1, `ownhead:1+tail:25:2` extrap 1 = the L13 module bitwise
    (sums, momenta, weights, Adam, every CSV column, `xdc_h` rows).
- All earlier sections of both files passed.
- Logs: `logs/mbcscs-xdcl14-unit-5721246.log`, `logs/unit-5721246-{0,1,2}.log`.

### Snapshot and screens (not submitted)

Code snapshot `/capstor/scratch/cscs/yqin/mbcscs/code-l14/mb-c0e164ed2a_mlm-a0f793dfa4_p-3cf1f31759dd`. xdc_codec.py =
the tested one (L10-L14); xdc_adam.py = L11's. Source snapshot **`src-65cdb3029d68`**. Checked with
`SUBMIT=0 SRC_SNAPSHOT=src-65cdb3029d68 scripts/launch_l3.sh <id>-screen`:

| id | link | extrapolation | run name tags |
|---|---|---|---|
| T1 | `5:acc:lag:2` | κ_m 1 | `-lk5alag2-mx1` |
| T2 | `5:acc:lag:2` | κ_m 2 | `-lk5alag2-mx2` |
| T3 | `5:acc:lag:3` | κ_m 2 | `-lk5alag3-mx2` |
| T4 | `5:acc:lag:4` | κ_m 3 | `-lk5alag4-mx3` |
| T5 | `5:acc:lag:1` | κ_m 1 | `-lk5alag1-mx1` |
| R6 | `5:acc:lag:8` | κ_m 7 | `-lk5alag8-mx7` |
| R7 | `5:acc:lag:2` | raw difference over 2 steps, κ 0.5 | `-lk5alag2-ex0.5g2` |
| R8 | `5:acc:headlag:2+lag:2` | κ_m 1 on the bulk | `-lk5aheadlag2lag2-mx1` |
| R9 | `5:acc:headlag:2+lag:4` | κ_m 3 on the bulk | `-lk5aheadlag2lag4-mx3` |
| R10 | `5:acc:ownhead:1+tail:25:4` | κ_m 3 on the tail | `-lk5aownhead1tail25d4-mx3` |

- All ten `-screen`: debug, 2 nodes, 0:26, exit 600, `checkpoint.save=null` last, resubmits 0, key count 0. T1 `-fast8`:
  8 nodes, 0:28.
- Refused:
  - mextrap with extrap, on per:1, on `headlag:2` (bulk on time), with gap head, a non-number;
  - `EXTRAP=1:3`;
  - a T id on the L13 snapshot (snapshot check).
- `EXTRAP=0:2` and `MEXTRAP=0` are off (no tag).
- E2-screen and L1-screen regenerate identical to their stored scripts but the timestamp.
- Line tool `scripts/screen_line.py` (shows the kind of extrapolation and its factor).

### Deviations

- S starts at the momentum's piece, not at 0 (the brief's "better" option), as described above.
- The `:2` variant is a separate argument (`--xdc-codec-link-extrap-gap 2`) behind the `<kappa>:2` spelling of the knob.

### Not verified

- The runs.
- The memory of S on the real model (estimated).
- Whether the momentum start matters in practice against a start at 0 (not compared).
