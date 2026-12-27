# Brief B: band noise, baselines, clock map (2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, section "Brief B" (P1a, P4, the rest of P6), plus the
lead's addition: a pure band drop in `muon-spectral` (replaces Brief A's `top:0.5` / `top:0.1` runs, whose mode
`top` rescales the kept part to the full update's norm). WORKLOG §35 has every job with its result.

All runs: 0.8B, 2 nodes (two datacenters, `GLOBAL_DP=2`, `muon-zero1`), from the control 5566130's step-500
checkpoint, judged by the **paired train-loss gap** against 5566130 on the same batches. Commands:
`scripts/launch_b.sh <name>[-smoke]` (from the repo root; `SUBMIT=0` writes the script only).

## Questions

- **Band drop** (`MUON_SPECTRAL=band:<lo>:<hi>:<a>`): what does the step along the bottom half / the bottom 90 % of
  the momentum's singular directions contribute, with Newton-Schulz and the step size otherwise unchanged?
  (`band:0.5:1:0`, `band:0.1:1:0`; Brief A's `damp:0.01:0` drops the top 1 %.)
- **B1 band noise** (`XDC_CODEC=N:<group>:<lambda>`): the exact gradient plus zero-mean noise of the same energy
  (lambda × |A|² per part) in one group of rank bins of codec B's shared basis. The paper's direct test: the same
  energy should cost least in T (top 1 %) and most in L (50–100 %).
- **B4 clock map** (`XDC_CODEC_CLOCK=<k>:<h>:hold`, head sizes h = 2, 10, 25, 50 % new): does a clock of k steps
  pass once the head covers the directions that hop (the front is at 25–50 %)?
- **B2 baselines** (stage 2): scaled sign, top-k, rank-r, each with error feedback, at their bits.
- **B3 accounting** (stage 2, no run): conditional entropy given the dither, a real arithmetic coder, per-bin CSV
  for 9B, a lean mode.

## What was added (stage 1)

- `patches/optional/muon-spectral/megatron-lm/0001-muon-spectral.patch`: `damp_band_directions(update, grad, lo,
  hi, factor)`: the update's projection on the momentum's singular directions of ranks ceil(lo k)+1 … ceil(hi k)
  (k = min(m, n); fp64 Gram eigendecomposition as `damp_top_directions`) scaled by `factor`, nothing else changed,
  no rescaling; lo = 0 uses the same slice and arithmetic as damp (bitwise equal). **Design choice:** band is
  mode `damp` with a lower edge (`OptimizerConfig.muon_spectral_lo`, `TensorParallelMuon(spectral_lo=)`, default
  0 = plain damp), not a new mode name: the set `muon-boundary-layer` patches the mode-list line of
  `muon-spectral` as context, so a new name there would break `bl`. launch.sh maps `band:<lo>:<hi>:<a>` to
  `optimizer.muon_spectral_mode=damp optimizer.muon_spectral_param=<hi> optimizer.muon_spectral_factor=<a>
  optimizer.muon_spectral_lo=<lo>`; run-name tag `-spec-band<lo>to<hi>x<a>`.
- `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` (`xdc_codec.py` only; hook diffs unchanged):
  - scheme **N** (`encode_n`): message = A + inv(Z), Z = (u − ½) · w on the coefficients of the group's rank bins in
    B's shared basis, w = √(12 λ |A|² / n_G) (variance λ|A|²/n_G per coefficient, expected energy λ|A|² whatever
    the group), u from the dither's seed (step, matrix, part, datacenter). Groups (`NOISE_GROUPS`): T = bins 0–1
    (top 1 %), U = 2–4 (1–10 %), M = 5–6 (10–50 %), L = 7 (50–100 %), W = all. Only the basis is shared state
    (`_Part.update_basis`); no steps, caps, gains, no error feedback, no clock. **Bits: 0** (no code). The CSV's
    `eA2` = |Â − A|² is the injected energy; the job log prints `injected lambda` = eA2 / A2 per step. No new CSV
    column.
  - clock heads `CLOCK_HEAD_BINS` = {1: bins 0–1, 2: 0–2, 5: 0–3, 10: 0–4, 25: 0–5, 50: 0–6}.
- `train/pretrain.py`: `--xdc-codec N:<group>:<lambda>`; `group=` reaches `configure` only for N, so B / E calls are
  unchanged and older snapshots keep working.
- `launch.sh`: the band parser, `XDC_CODEC=N:[TUMLW]:<lambda>` (no EF), tag `-xdcN<group><lambda>`, clock regex with
  the new heads, and `SRC_SNAPSHOT` guards (a snapshot whose patches lack the feature is refused). With every new
  option off the generated script is identical but the timestamp (checked against 5690936's script and for
  damp, top, ns, E + EF, B, 2:1:hold, bl).
- Tests: `tests/test_muon_spectral_band.py` (new), `tests/test_xdc_codec.py` sections 7 (new heads), 8 (new options
  off = the two-clock module bitwise; N; heads), `scripts/run_unit.sbatch` (one debug job for the band test, the
  existing `test_muon_spectral.py` and the codec test).

## What was added (stage 2)

- `xdc_codec.py`, baselines (brief B2; error feedback through the existing path; no shared state beyond the momentum):
  - **S** (`encode_s`): message = mean|X| · sign(X) per part (X = A + ε). Bits: empirical entropy of the sign
    symbols + TABLE per used symbol + SIDE for the scale (as scheme E): ≈ 1.004 bits/value in training.
  - **K:<frac>** (`encode_k`, `natural_round`): the k = round(frac · numel) entries of X largest in magnitude, each
    rounded to sign · 2^e by natural compression (unbiased random rounding between the neighbouring powers of two;
    one uniform per entry from the dither's seed, so the rounding does not depend on topk's order). Symbols: 0 where
    nothing is sent, else sign · (e − e_min + 1). **Bit choice**: one empirical entropy over these joint symbols
    counts the positions (entropy-coded zero / non-zero pattern, N h(k/N)) and the values together (chain rule,
    checked), + TABLE per used symbol + SIDE for e_min. Synthetic 256 × 1024 part: 0.40 bits/value at 5 %, 1.00 at
    15 %.
  - **R:<frac>** (`encode_r`): r = round(frac · min(m, n)); one power iteration per step warm-started from the
    previous step's right factor (P = orth(X Q), Q' = Xᵀ P; per datacenter, random start on the first coded step),
    message bf16(P) · bf16(Q')ᵀ = X projected on span(P). **Bit choice**: the factors are raw bf16 numbers, 16 bits
    per factor value, 16 r (m + n) per part, no entropy coding. **R:0.072** gives 1.417 bits/value on the 0.8B
    parts (r = 74 for m = 1024, 37 for 512), the same as the reference B:1.4 + EF.
  - **SignMuon not added**: a faithful version needs each datacenter's own momentum and Newton-Schulz and an
    exchange of sign(O_local) after `orthogonalize` (a new hook in `emerging_optimizers.py`, momenta no longer equal
    across datacenters, new shadow semantics); that does not fit in a day with tests.
- `xdc_codec.py`, accounting (brief B3; all off by default; with them off nothing changes, unit test):
  - (a) + (c) `bins_every` = K (scheme B, with or without clocks; `XDC_CODEC_BINS_EVERY`, `--xdc-codec-bins-every`):
    every K-th coded step `<run>/logs/xdc_codec/xdc_bins_r<rank>.csv`, one row per (step, kind, rank bin), additive
    over the kind's parts: `values`, `bits` (as counted: entropy term + TABLE per used symbol + SIDE; 0 for a bin
    not sent on a head-only step), `ent` (marginal entropy term) and `entc` (entropy conditional on the dither
    phase, 16 buckets of u + ½; the dither is regenerated from its seed), `used` / `usedc` (used symbols / (bucket,
    symbol) pairs: the table cost of each), `sig2` (energy of the quantized coefficients), `nu2n` (ν_b² n_b; noise
    share = nu2n / sig2), `capped` (values whose step is the cap; cap share = capped / values), `gain_n` (g_b n_b),
    `step2_n` (step_b² n_b), `sent`.
  - (b) `rc_every` = K (scheme B; `XDC_CODEC_RC_EVERY`): every K-th coded step the symbols of the rank's smallest part
    (bins in the message) go through a real arithmetic coder (`range_encode` / `range_decode`: static per-bin
    frequency tables, 32-bit integer range, Witten-Neal-Cleary renormalization; pure Python, ~0.8 µs per symbol,
    so ~0.4 s for a 512 × 1024 part); `xdc_rc_r<rank>.csv`: stream bits, entropy term, table bits, side bits,
    seconds. Unit test: exact round trip, stream = entropy term + ~1 bit.
  - (d) `lean` (`XDC_CODEC_LEAN=1`): no shadow momentum and no bias sums: **12 B per value, not 16**, because the
    fp32 previous gradient stays (B's basis needs it). Shadow e_O, |dM|, shadow and one-step bias columns are nan;
    e_G and the one-step error stay.
- `train/pretrain.py`: `--xdc-codec S | K:<f> | R:<f>`, `--xdc-codec-bins-every`, `--xdc-codec-rc-every`,
  `--xdc-codec-lean` (passed to `configure` only when set). `launch.sh`: `XDC_CODEC=S | K:<f> | R:<f>` (fraction in
  (0, 1]), the three accounting variables (no run-name tag), `SRC_SNAPSHOT` guards. Unchanged scripts for the
  existing and the stage-1 configurations (checked).
- Tests: `tests/test_xdc_codec.py` sections 9 (baselines) and 10 (accounting).

## Tests

| job | what | result |
|---|---|---|
| 5707340 | stage 1: band test, `test_muon_spectral.py`, codec test (debug, 1 node) | ALL PASSED: band 81 checks; spectral all; codec 796 + 798 checks, 0 FAIL (details WORKLOG §35) |
| 5707551 | stage 2: the same three files with sections 9, 10 (debug, 1 node) | ALL PASSED: codec 896 + 922 checks, 0 FAIL; new options off = the two-clock module bitwise again |

## Jobs

Stage-1 source snapshot `src-5a34f5648819`; code snapshots `p-2d2e801a7b72` (band) and `p-443eca37929e` (codec).
Stage-2 source snapshot `src-0214db179734`, code snapshot `p-94e0f5491eb4`.

| job | name | what | limit | status |
|---|---|---|---|---|
| 5707399 | band0.5-smoke | `band:0.5:1:0`, 501–515 | debug 2 × 0:30 | COMPLETED 8:18: gap 0 at 501, mean gap 502–515 −0.0044 |
| 5707404 | band0.5 | `band:0.5:1:0`, 501–1000 (`afterok:5707399`) | 2 × 2:30 | COMPLETED 12-26 (1:16:00); results below |
| 5707415 | band0.1-smoke | `band:0.1:1:0`, 501–515 | debug 2 × 0:30 | COMPLETED 8:11: gap 0 at 501, mean gap 502–515 −0.0133 |
| 5707416 | band0.1 | `band:0.1:1:0`, 501–1000 (`afterok:5707415`) | 2 × 2:30 | COMPLETED 12-26 (1:15:44) |
| 5707431 | NT0.05-smoke | `N:T:0.05`, 501–515 | debug 2 × 0:30 | COMPLETED 8:37: gap 0 at 501, injected λ 0.0500, flags 0, mean gap 502–515 −0.0025 |
| 5707434 | NT0.05 | `N:T:0.05`, 501–1000 (`afterok:5707431`, as all B1 runs) | 2 × 2:30 | COMPLETED 12-26 (1:25:51) |
| 5707435 | NU0.05 | `N:U:0.05` | 2 × 2:30 | COMPLETED 12-26 (1:25:35) |
| 5707436 | NM0.05 | `N:M:0.05` | 2 × 2:30 | COMPLETED 12-26 (1:25:56) |
| 5707437 | NL0.05 | `N:L:0.05` | 2 × 2:30 | COMPLETED 12-26 (1:24:20) |
| 5707438 | NW0.05 | `N:W:0.05` | 2 × 2:30 | COMPLETED 12-26 (1:24:59) |
| 5707439 | NT0.2 | `N:T:0.2` | 2 × 2:30 | COMPLETED 12-26 (1:25:00) |
| 5707440 | NL0.2 | `N:L:0.2` | 2 × 2:30 | COMPLETED 12-26 (1:25:00) |
| 5707453 | ck4h25-smoke | `B:1.4` + EF + clock `4:25:hold`, 501–515 | debug 2 × 0:30 | COMPLETED 8:44: gap 0 at 501, flags 0, 0.676 bits/value, mean gap 502–515 +0.0016 |
| 5707454 | ck2h2 | clock `2:2:hold`, 501–700 (`afterok:5707453`, as all B4 runs; exit at 700 with a checkpoint) | 2 × 1:15 | COMPLETED 12-26 (38:29); results below |
| 5707455 | ck2h10 | clock `2:10:hold` | 2 × 1:15 | COMPLETED 12-26 (38:41) |
| 5707456 | ck4h10 | clock `4:10:hold` | 2 × 1:15 | COMPLETED 12-26 (38:42) |
| 5707457 | ck4h25 | clock `4:25:hold` | 2 × 1:15 | COMPLETED 12-26 (39:08) |
| 5707458 | ck4h50 | clock `4:50:hold` | 2 × 1:15 | COMPLETED 12-26 (38:54) |
| 5707459 | ck8h50 | clock `8:50:hold` | 2 × 1:15 | COMPLETED 12-26 (39:07) |
| 5707571 | S-smoke | `S` + EF, 501–515 (stage-2 snapshot `src-0214db179734`, as all B2 jobs) | debug 2 × 0:30 | COMPLETED 8:39: gap 0 at 501, flags 0, 1.004 bits/value, mean gap 502–515 −0.0007 |
| 5707572 | S | `S` + EF, 501–1000 (`afterok:5707571`) | 2 × 2:30 | COMPLETED 12-26 23:14 – 12-27 00:33 (1:18:28); results below |
| 5707574 | K0.05-smoke | `K:0.05` + EF, 501–515 | debug 2 × 0:30 | COMPLETED: gap 0 at 501, flags 0, 0.385 bits/value, mean gap 502–515 −0.0009 |
| 5707578 | K0.05 | `K:0.05` + EF, 501–1000 (`afterok:5707574`) | 2 × 2:30 | COMPLETED 12-27 00:36 (1:18:53) |
| 5707581 | K0.15 | `K:0.15` + EF, 501–1000 (`afterok:5707574`) | 2 × 2:30 | COMPLETED 12-27 01:09 (1:18:00) |
| 5707601 | R0.072-smoke | `R:0.072` + EF, 501–515 | debug 2 × 0:30 | COMPLETED: gap 0 at 501, flags 0, 1.417 bits/value; **gap grows** to +0.042 at 515 (mean 502–515 +0.018) |
| 5707602 | R0.072 | `R:0.072` + EF, 501–1000 (`afterok:5707601`) | 2 × 2:30 | **stopped by the watchdog** 12-27 00:05 at step 552 (0:13:24, 0.45 node-h): 50-step mean +0.0694 over 501–550; kept on purpose (programme change 2) |
| 5710626 | ck4h25full-smoke | `4:25:hold` + `XDC_CODEC_BINS_EVERY=10`, 501–515, snapshot `src-0214db179734` | debug 2 × 0:30 | COMPLETED (12-25): gap 0 at 501, flags 0, mean gap 502–515 +0.0016, 0.676 bits/value. **With an interval of 10 no CSV row holds the bulk** (rows on 502 + 10 m, bulk sent on 505 + 4 j) |
| 5710663 | ck4h25full-smoke | the same with `XDC_CODEC_BINS_EVERY=5`, 501–520 | debug 2 × 0:30 | COMPLETED (12-25): row 517 is a send step (bulk 1.526, head 1.729 bits/value); flags 0; **gap rises**: +0.0019 (506–510), +0.0037 (511–515), +0.0094 (516–520) |
| 5710717 | ck4h25full | `4:25:hold` + EF, 501–1000, `XDC_CODEC_BINS_EVERY=5` (programme change 3 of 12-25) | 2 × 2:30 | **CANCELLED while pending (12-26 09:41, 0 node-h)**: 5707457's mean gap over 601–700 is +0.0175, above the condition's +0.005. It had been submitted before that result; WORKLOG §39, §50 |
| 5718504 | band0.5cont-smoke | `band:0.5:1:0` from the band run's own step 1,000, `MAX_STEPS=3000`, 1,001–1,015 | debug 2 × 0:30 | COMPLETED 12-26 (8:15, 0.28 node-h): resumes at 1,001 (consumed samples 512,512), 15 steps, loss 2.40–2.46 (the band run's 990–1,000: 2.39–2.50), learning rate 2.999993E-04 as at step 1,000, skipped / nan 0, exit 0. No gap yet: the pair 5707219 has not run |
| 5718505 | band0.5cont | the same, 1,001 → 1,500 (`train.exit_interval=1500`; programme change 1; `afterok:5718504`) | 2 × 2:00 | COMPLETED 12-27 05:10–06:27 (1:17:15); results in "Band-drop continuations" |
| 5718506 | band0.1cont | `band:0.1:1:0`, 1,001 → 1,500 (`afterok:5718504`) | 2 × 2:00 | COMPLETED 12-27 05:10–06:26 (1:16:22) |

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-<tag>` with tag
`spec-band<lo>to1x0-gdp2-max1000-from500`, `spec-adapt0x1-xdcN<G><λ>-gdp2-max1000-ppmon-from500` and
`spec-adapt0x1-xdcB1.4ef-ck<k>h<h>h-gdp2-max1000-ppmon-from500-to700`, `spec-adapt0x1-xdc{Sef,K0.05ef,K0.15ef,R0.072ef}-gdp2-max1000-ppmon-from500`;
job logs `logs/mbcscs-train-…-<job>.log`. Dry-run scripts `logs/*-tokcheck.sbatch` (12) are from the launch.sh checks, never submitted.

Node-hours used by brief B so far (`sacct`): 2.11 (2 unit tests, 7 smokes). Budget (worst case at the limits): band 2 × 5.0, B1 7 × 5.0, B4 6 × 2.5, B2 4 × 5.0 node-h = 80 node-h, against the
brief's 55 + ~6: the brief's 55 covers B1 + B2 at their limits (11 × 5.0) but not B4. Expected from the reference run
(1:43 for 500 steps; ~40 min for 200): about 2 × 3.4 + 7 × 3.4 + 6 × 1.4 + 4 × 3.4 ≈ 52 node-h, plus ~2 for smokes and
tests.

## Results of 2026-12-26: band drop, band noise (B1), clock map (B4)

17 runs ran on 12-26 08:59–10:26 after 44 h in the queue; all COMPLETED. Checks, every run: loss at 501 equal to
the control's to every printed digit (lm and mtp), no skipped / nan iteration, no traceback, `mom_mismatch` and
`basis_mismatch` 0 in every codec CSV row, W&B key count 0 in the job logs. Tables: `data/run_table_500.md`,
`data/run_table_clockmap.md`, `data/run_table_refs.md` (`scripts/run_table.py LABEL=JOBID …`: paired gap per 100
steps ± Newey-West s.e. lag 10, slope over the last 200 steps, bits, validation), and `data/inloop/inloop_table.md`
(`inloop_table.py`, with shadow e_O, f). Gaps are paired train-loss gaps against 5566130 on the same batches.
The S, K and R runs (B2) and Brief A's `damp` run had not started when this was written.

### Band drop (`band:<lo>:1:0`, no step along the directions below rank fraction lo)

| run | job | gap 501–600 | 601–700 | 701–800 | 801–900 | 901–1,000 | slope 801–1,000 per 100 steps | validation at 1,000 (Δ) |
|---|---|---|---|---|---|---|---|---|
| bottom half dropped (`band:0.5`) | 5707404 | −0.0009 ± 0.0014 | +0.0143 ± 0.0012 | +0.0238 ± 0.0007 | +0.0289 ± 0.0004 | **+0.0320 ± 0.0002** | **+0.0029 ± 0.0003** | 2.4637 (+0.0326) |
| bottom 90% dropped (`band:0.1`) | 5707416 | −0.0011 ± 0.0042 | +0.0519 ± 0.0046 | +0.0945 ± 0.0032 | +0.1236 ± 0.0023 | **+0.1448 ± 0.0016** | **+0.0212 ± 0.0006** | 2.5879 (+0.1568) |

- Both start below the control (lowest single step −0.0088 at 535 and −0.0202 at 514) and are above it for good
  from step 565 / 562. The prediction (early dip, then a positive slope; above the control before 1,000 for the
  90% drop) holds, and the half drop is above the control as well.
- Both slopes are still clearly non-zero at 1,000 (10 and 35 s.e.). By programme change 1 both runs continue to
  1,500 from their step-1,000 checkpoints: **5718505, 5718506** (after the smoke 5718504), with `MAX_STEPS=3000`
  so that their pair on the same batches is the horizon control 5707219 (queued). Worst case 2 × 2 × 2:00 =
  8 node-h of the reserve, expected about 5.2.

### B1 band noise (`N:<group>:<λ>`, exact gradient + noise of energy λ·|G_X|² in one group of rank bins)

| run | job | group | gap 901–1,000 | gap / λ | slope 801–1,000 per 100 | validation at 1,000 (Δ) | shadow e_O | one-step e_O | model | measured / model |
|---|---|---|---|---|---|---|---|---|---|---|
| NT0.05 | 5707434 | top 1% (bins 0–1) | +0.0077 ± 0.0001 | 0.154 | +0.0006 ± 0.0002 | 2.4388 (+0.0077) | 0.291 | 0.121 | +0.0063 | 1.21 |
| NU0.05 | 5707435 | 1–10% (bins 2–4) | +0.0186 ± 0.0001 | 0.372 | +0.0015 ± 0.0002 | 2.4512 (+0.0201) | 0.438 | 0.215 | +0.0140 | 1.33 |
| NM0.05 | 5707436 | 10–50% (bins 5–6) | +0.0307 ± 0.0002 | 0.614 | +0.0023 ± 0.0002 | 2.4636 (+0.0325) | 0.604 | 0.313 | +0.0280 | 1.10 |
| NL0.05 | 5707437 | 50–100% (bin 7) | +0.0351 ± 0.0002 | 0.702 | +0.0025 ± 0.0002 | 2.4671 (+0.0360) | 0.720 | 0.371 | +0.0426 | 0.82 |
| NW0.05 | 5707438 | all (white) | +0.0346 ± 0.0002 | 0.692 | +0.0025 ± 0.0002 | 2.4676 (+0.0365) | 0.695 | 0.369 | +0.0392 | 0.88 |
| NT0.2 | 5707439 | top 1% | +0.0155 ± 0.0001 | 0.077 | +0.0015 ± 0.0002 | 2.4465 (+0.0154) | 0.401 | 0.148 | +0.0135 | 1.15 |
| NL0.2 | 5707440 | 50–100% | +0.0775 ± 0.0004 | 0.387 | +0.0060 ± 0.0003 | 2.5115 (+0.0803) | 0.946 | 0.460 | +0.0830 | 0.93 |

Injected λ as logged: 0.0500 / 0.2000 on every step. "model" = 0.0025 · e_O²·f + 0.0039 · e_O,1² (the two-term fit
of 2026-12-09, WORKLOG §31) from each run's own shadow e_O, f (`data/inloop/inloop_table.md`) and the rms of the
logged one-step e_O (100 diagnostic steps per run).

- **The same energy costs least in the top 1% and most in the bottom half: L > M > U > T**, as predicted. Ratio
  L / T = 4.6 at λ 0.05 and 5.0 at λ 0.2. White noise is between M and L, as predicted, and within 0.0005 (2 s.e.)
  of L.
- **One part of the prediction fails: "T within ±0.002".** Noise of 5% of the energy in the top 1% of the
  directions costs +0.0077 ± 0.0001.
- The gap is not proportional to the energy: 4 × the energy gives 2.0 × (T) and 2.2 × (L) the gap.
- Every run is still rising at 1,000 (slopes +0.0006 to +0.0060 per 100 steps), so the 901–1,000 gaps are not
  final levels. The validation gaps agree with the train gaps (+0.0077 … +0.0803).
- The two-term model is within 0.82–1.33 × of the measured gap for the seven runs; it is too low for the top
  groups and too high for L and W.
- **f = 29–37 in all seven runs, and that is what independent noise gives** (first written here as unexplained;
  my expectation of f near 1 was wrong). f compares the norm of the time-averaged update error with e_O / √T,
  the value for update errors that are independent between steps. The injected noise is independent between
  steps, but the update is built from the momentum (0.95), which carries each step's noise for about 20 steps, so
  successive update errors are correlated. For an error that decays by 0.95 per step the ratio is
  (1 + μ)/(1 − μ) − 2μ(1 − μ^T)/(T(1 − μ)²) = 14.6, 25.0, 31.4, 35.2, 37.5 at T = 20, 50, 100, 200, 499. Measured
  (`data/inloop/<run>/inloop_steps.csv`): 5.9–8.6, 14.1–16.9, 21.9–24.7, 26.7–30.0, 28.9–36.8. Same rise, 0.4–0.98
  of the simple value (the update is not linear in the momentum, and the Nesterov term adds a part that is not
  carried over). This is a consistency check against a one-line model, not a derivation. What it means for the
  codec runs: on this scale no feedback is about 30–37, uniform + EF is 8.5, B:1.4 + EF is 2.5 and the two-clock
  runs are 0.5.

### B4 clock map (B:1.4 + EF + `XDC_CODEC_CLOCK=<k>:<h>:hold`, 200 steps)

| clock | job | gap 501–600 | **gap 601–700** | slope 501–700 per 100 | bits/value | shadow e_O | passes ≤ +0.005 |
|---|---|---|---|---|---|---|---|
| `2:2:hold` | 5707454 | +0.0065 ± 0.0005 | **+0.0050 ± 0.0002** (+0.00496) | −0.0013 ± 0.0006 | 0.746 | 0.690 | at the limit |
| `2:10:hold` | 5707455 | −0.0039 ± 0.0003 | **−0.0017 ± 0.0003** | +0.0021 ± 0.0002 | 0.819 | 0.678 | yes |
| `4:10:hold` | 5707456 | +0.0571 ± 0.0065 | **+0.0603 ± 0.0008** | +0.0084 ± 0.0073 | 0.537 | 0.755 | no |
| `4:25:hold` | 5707457 | +0.0135 ± 0.0017 | **+0.0175 ± 0.0002** | +0.0051 ± 0.0017 | 0.733 | 0.740 | **no** |
| `4:50:hold` | 5707458 | −0.0003 ± 0.0004 | **+0.0029 ± 0.0003** | +0.0032 ± 0.0002 | 1.014 | 0.689 | yes |
| `8:50:hold` | 5707459 | +0.0051 ± 0.0010 | **+0.0107 ± 0.0004** | +0.0061 ± 0.0006 | 0.939 | 0.774 | no |
| for comparison, same windows: `2:5:hold` | 5690936 | −0.0013 ± 0.0003 | +0.0003 ± 0.0002 | | 0.772 | 0.687 | (at 901–1,000: +0.0040) |
| B:1.4 + EF, every step | 5598743 | −0.0069 ± 0.0005 | −0.0038 ± 0.0004 | | 1.417 | 0.571 | (at 901–1,000: +0.0023) |

- **`4:25:hold` fails** (+0.0175, 3.5 × the limit), so the prediction "k = 4 passes with a 25% or 50% head" holds
  for 50% only. Its 15-step smoke (+0.0016 over 502–515) was too short to show it; the 20-step smoke already rose
  to +0.0094 over 516–520. The full-length run **5710717 was cancelled while pending** (0 node-h), as the plan
  runs it only on a pass. At 0.73 bits over 200 steps (0.68 in the smoke) it does not replace `2:5:hold`.
- The rest of the prediction holds: k = 4 fails with 10%, k = 2 passes with 10%. `2:2:hold` sits on the limit.
- **A pass at 601–700 is not a pass at 1,000.** The two reference runs rise by +0.0037 and +0.0061 between
  601–700 and 901–1,000, and `4:50:hold` and `2:10:hold` are rising at +0.0032 and +0.0021 per 100 steps. On
  that pace `4:50:hold` would be above +0.005 at 1,000 (an extrapolation, not a measurement). It also costs
  1.01 bits, more than `2:5:hold`'s 0.77.
- No setting of the map is both cheaper than `2:5:hold` and inside the limit: the cheaper ones are `4:10` (fails),
  `4:25` (fails) and `2:2` (0.746 bits, at the limit at 601–700 and falling: −0.0013 per 100 steps).

### The two failing two-clock settings at full length (Brief A3; record in `analysis/2026-12-24-horizon-seeds/`)

| clock | job | steps | gap per 100 steps | slope 801–1,000 | bits | validation at 1,000 (Δ) |
|---|---|---|---|---|---|---|
| `2:1:hold` | 5707228 | 501–1,000 | +0.0196, +0.0135, +0.0132, +0.0121, **+0.0114 ± 0.0002** | −0.0008 ± 0.0002 | 0.737 | 2.4430 (+0.0119) |
| `4:5:hold` | 5707229 | 501–557, stopped | +0.146 at 557 | | 0.484 | – |

`2:1:hold` never reached the stop rule (largest 50-step mean +0.0238, at 504–553); its gap falls slowly and is
2.3 × the limit at 901–1,000. `4:5:hold` was stopped by the watchdog at 09:14: 50-step mean +0.1073 over 507–556
(the first full window), checkpoint written at 557; 0.52 node-h. The two-term model gives +0.0029 for `2:1:hold`
against +0.0114 measured (3.9 × too low), as it was too low for `2:5:hold`.

Node-hours of these 17 runs (`sacct`): 36.3 (band 5.05, B1 19.87, B4 7.76, the two full-length clocks 3.56).

## Results of 2026-12-27: baselines with error feedback (B2)

Four runs started 12-26 23:14–23:52 (58 h after submission). Checks, every run: loss at 501 = the control's to every
printed digit, skipped / nan iterations 0, no traceback, `mom_mismatch` 0 in every codec CSV row, key count 0 in the
logs. Tables: `data/run_table_baselines.md`, `data/inloop_b2/inloop_table.md`.

| scheme | job | bits/value | gap 501–600 | 601–700 | 701–800 | 801–900 | **901–1,000** | slope 801–1,000 per 100 | validation at 1,000 (Δ) | shadow e_O | f | model | measured / model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scaled sign `S` + EF | 5707572 | 1.002 | +0.0010 | +0.0032 | +0.0058 | +0.0061 | **+0.0073 ± 0.0003** | +0.0010 ± 0.0002 | 2.4393 (+0.0082) | 0.782 | 4.5 | +0.0102 | 0.71 |
| top-k `K:0.05` + EF | 5707578 | 0.385 | +0.0129 | +0.0281 | +0.0340 | +0.0365 | **+0.0381 ± 0.0001** | +0.0015 ± 0.0002 | 2.4692 (+0.0381) | 0.925 | 4.2 | +0.0119 | 3.2 |
| top-k `K:0.15` + EF | 5707581 | 0.948 | −0.0073 | −0.0004 | +0.0052 | +0.0077 | **+0.0094 ± 0.0001** | +0.0017 ± 0.0002 | 2.4412 (+0.0101) | 0.785 | 4.0 | +0.0091 | 1.03 |
| rank-r `R:0.072` + EF | 5707602 | 1.417 | stopped at 552: 50-step mean +0.0694 over 501–550, +0.129 at 552 | | | | – | | – | 0.976 | | | |
| for comparison: B:1.4 + EF | 5598743 | 1.417 | −0.0069 | −0.0038 | −0.0006 | +0.0011 | +0.0023 ± 0.0002 | +0.0011 ± 0.0002 | 2.4350 (+0.0039) | 0.571 | 2.5 | +0.0040 | 0.58 |
| uniform E:1.89 + EF | 5690625 | 1.423 | −0.0110 | +0.0013 | +0.0114 | +0.0164 | +0.0199 ± 0.0002 | +0.0033 ± 0.0002 | 2.4515 (+0.0203) | 0.870 | 8.5 | +0.0208 | 0.96 |
| two clocks `2:5:hold` | 5690936 | 0.772 | −0.0013 | +0.0003 | +0.0027 | +0.0034 | +0.0040 ± 0.0001 | +0.0005 ± 0.0002 | 2.4357 (+0.0046) | 0.687 | 0.5 | +0.0029 | 1.4 |

"model" = 0.0025 · e_O²·f + 0.0039 · e_O,1², each run's own numbers (one-step e_O rms: S 0.933, K0.05 0.866,
K0.15 0.878).

Against the predictions written on 12-25:

- **Scaled sign + EF: the prediction "fails like uniform + EF, gap > +0.010 and still rising" holds in half.** At
  1.00 bit the gap is +0.0073 ± 0.0003: above the pass limit of +0.005, below the predicted +0.010, and a third of
  uniform + EF's +0.0199 at 1.42 bits. It is still rising, at +0.0010 per 100 steps, the pace of B:1.4 + EF
  (+0.0011). The plan's test for "energy-scaled steps fail under error feedback is wrong as stated" was a gap
  ≤ +0.005; this run is between the two outcomes the plan named.
- **Top-k + EF: "gap > +0.02 at both rates" holds at 0.385 bits (+0.0381) and fails at 0.948 bits (+0.0094).**
  `K:0.15` starts below the control (−0.0073 over 501–600) and is still rising at +0.0017 per 100 steps.
- **Rank-r + EF fails as predicted**, within 50 steps (the stop rule fired on the first full window).
- None of the three baselines passes the +0.005 limit. At about 1 bit, sign (+0.0073) and top-k 0.15 (+0.0094) are
  both worse than two clocks at 0.77 bits (+0.0040) and than B at 1.42 bits (+0.0023), and both better than uniform
  + EF at 1.42 bits.
- The two-term model is right for `K:0.15` and too low by 3.2 × for `K:0.05`; it is too high for sign and for B.

Node-hours of the four runs (`sacct`): 8.30.

## Results of 2026-12-27 (2): band-drop continuations to 1,500 (programme change 1)

Three runs 12-27 05:10–06:27, each from its own step-1,000 checkpoint with `MAX_STEPS=3000`, paired against the
horizon control 5707219 (from 5566130's step 1,000, same batches). No skipped / nan iteration, no traceback, exit
at 1,500 with a checkpoint, key count 0 in the logs. The first step of a continuation is not a shared checkpoint, so
there is no "gap 0 at the first step" check; the gaps at 1,001 (+0.0331, +0.1567, +0.0167) continue the levels at
1,000 (+0.0316, +0.1543, +0.0166). Table: `data/run_table_cont1500.md` (`run_table.py --ctl <5707219's log>`).

| run | job | gap 901–1,000 (first segment) | 1,001–1,100 | 1,101–1,200 | 1,201–1,300 | 1,301–1,400 | **1,401–1,500** | slope 801–1,000 → slope 1,301–1,500, per 100 steps | validation gap at 1,000 → 1,500 |
|---|---|---|---|---|---|---|---|---|---|
| bottom half dropped (`band:0.5`) | 5718505 | +0.0320 | +0.0336 | +0.0351 | +0.0358 | +0.0363 | **+0.0368 ± 0.0001** | +0.0029 ± 0.0003 → **+0.0004 ± 0.0001** | +0.0326 → +0.0369 |
| bottom 90% dropped (`band:0.1`) | 5718506 | +0.1448 | +0.1603 | +0.1723 | +0.1817 | +0.1887 | **+0.1948 ± 0.0004** | +0.0212 ± 0.0006 → **+0.0059 ± 0.0003** | +0.1568 → +0.1985 |
| top 1% dropped (`damp:0.01:0`, Brief A3) | 5722617 | +0.0144 | +0.0199 | +0.0247 | +0.0284 | +0.0315 | **+0.0343 ± 0.0002** | +0.0072 ± 0.0002 → **+0.0027 ± 0.0001** | +0.0169 → +0.0351 |

- **Bottom half dropped: the gap levels off** near +0.037 (slope +0.0004 per 100 steps at 1,500, a seventh of its
  value at 1,000).
- **Bottom 90% dropped: still growing**, at a quarter of its earlier pace.
- **Top 1% dropped: still growing** at +0.0027 per 100 steps; at 1,500 it has reached the bottom-half drop's level
  (+0.034 against +0.037) from below the control at step 777.
- The validation gaps follow the train gaps. Both sides have `MAX_STEPS=3000` and their first evaluation of the
  segment at 1,500; the first segments evaluated at different steps (control at 500 and 1,000, the drops at 1,000).

Node-hours (`sacct`): 7.65 for the three (the plan allows 10).

## How to analyse

- Smokes: `python3.11 analysis/2026-12-24-band-noise-baselines/scripts/smoke_check.py logs/<job log> …` (paired gap
  per step against 5566130, gap at the first step exact?, skipped / nan iterations, bits per value, injected λ,
  `mom_mismatch` / `basis_mismatch` from the codec CSV).
- Full runs: `analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py` (paired gap with Newey-West s.e.,
  slope, validation, shadow e_O, f, e_O²·f), as for the two-clock runs. B1: gap over 901–1,000 per run, gap per
  unit of injected energy (gap / mean injected λ), and the two-term model's prediction (0.0025 · e_O²·f + 0.0039 ·
  e_O,1², WORKLOG §31) from each run's own shadow e_O, f and one-step e_O. B4: mean gap over 601–700 and bits.
- B2: bits (`inloop_table.py`'s bits = total bits / total values over the coded steps), paired gap 901–1,000, slope,
  validation at 1,000 against B:1.4 + EF (5598743, 1.417 bits) and uniform + EF (5690625, 1.422 bits).
- B3: no run here; switch it on with `XDC_CODEC_BINS_EVERY=5 XDC_CODEC_RC_EVERY=50` (scheme B) in later runs (9B).
  Per bin: noise share = nu2n / sig2, cap share = capped / values, mean gain = gain_n / values, bits / values, and
  the conditional saving (ent − entc) / values against the extra tables TABLE (usedc − used) / values.
