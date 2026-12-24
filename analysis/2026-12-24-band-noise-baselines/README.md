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
| 5707404 | band0.5 | `band:0.5:1:0`, 501–1000 (`afterok:5707399`) | 2 × 2:30 | pending (eligible) |
| 5707415 | band0.1-smoke | `band:0.1:1:0`, 501–515 | debug 2 × 0:30 | COMPLETED 8:11: gap 0 at 501, mean gap 502–515 −0.0133 |
| 5707416 | band0.1 | `band:0.1:1:0`, 501–1000 (`afterok:5707415`) | 2 × 2:30 | pending (eligible) |
| 5707431 | NT0.05-smoke | `N:T:0.05`, 501–515 | debug 2 × 0:30 | COMPLETED 8:37: gap 0 at 501, injected λ 0.0500, flags 0, mean gap 502–515 −0.0025 |
| 5707434 | NT0.05 | `N:T:0.05`, 501–1000 (`afterok:5707431`, as all B1 runs) | 2 × 2:30 | pending |
| 5707435 | NU0.05 | `N:U:0.05` | 2 × 2:30 | pending |
| 5707436 | NM0.05 | `N:M:0.05` | 2 × 2:30 | pending |
| 5707437 | NL0.05 | `N:L:0.05` | 2 × 2:30 | pending |
| 5707438 | NW0.05 | `N:W:0.05` | 2 × 2:30 | pending |
| 5707439 | NT0.2 | `N:T:0.2` | 2 × 2:30 | pending |
| 5707440 | NL0.2 | `N:L:0.2` | 2 × 2:30 | pending |
| 5707453 | ck4h25-smoke | `B:1.4` + EF + clock `4:25:hold`, 501–515 | debug 2 × 0:30 | COMPLETED 8:44: gap 0 at 501, flags 0, 0.676 bits/value, mean gap 502–515 +0.0016 |
| 5707454 | ck2h2 | clock `2:2:hold`, 501–700 (`afterok:5707453`, as all B4 runs; exit at 700 with a checkpoint) | 2 × 1:15 | pending |
| 5707455 | ck2h10 | clock `2:10:hold` | 2 × 1:15 | pending |
| 5707456 | ck4h10 | clock `4:10:hold` | 2 × 1:15 | pending |
| 5707457 | ck4h25 | clock `4:25:hold` | 2 × 1:15 | pending |
| 5707458 | ck4h50 | clock `4:50:hold` | 2 × 1:15 | pending |
| 5707459 | ck8h50 | clock `8:50:hold` | 2 × 1:15 | pending |
| 5707571 | S-smoke | `S` + EF, 501–515 (stage-2 snapshot `src-0214db179734`, as all B2 jobs) | debug 2 × 0:30 | COMPLETED 8:39: gap 0 at 501, flags 0, 1.004 bits/value, mean gap 502–515 −0.0007 |
| 5707572 | S | `S` + EF, 501–1000 (`afterok:5707571`) | 2 × 2:30 | pending |
| 5707574 | K0.05-smoke | `K:0.05` + EF, 501–515 | debug 2 × 0:30 | COMPLETED: gap 0 at 501, flags 0, 0.385 bits/value, mean gap 502–515 −0.0009 |
| 5707578 | K0.05 | `K:0.05` + EF, 501–1000 (`afterok:5707574`) | 2 × 2:30 | pending |
| 5707581 | K0.15 | `K:0.15` + EF, 501–1000 (`afterok:5707574`) | 2 × 2:30 | pending |
| 5707601 | R0.072-smoke | `R:0.072` + EF, 501–515 | debug 2 × 0:30 | COMPLETED: gap 0 at 501, flags 0, 1.417 bits/value; **gap grows** to +0.042 at 515 (mean 502–515 +0.018) |
| 5707602 | R0.072 | `R:0.072` + EF, 501–1000 (`afterok:5707601`) | 2 × 2:30 | pending; the lead decides whether to keep it (smoke fails early) |

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-<tag>` with tag
`spec-band<lo>to1x0-gdp2-max1000-from500`, `spec-adapt0x1-xdcN<G><λ>-gdp2-max1000-ppmon-from500` and
`spec-adapt0x1-xdcB1.4ef-ck<k>h<h>h-gdp2-max1000-ppmon-from500-to700`, `spec-adapt0x1-xdc{Sef,K0.05ef,K0.15ef,R0.072ef}-gdp2-max1000-ppmon-from500`;
job logs `logs/mbcscs-train-…-<job>.log`. Dry-run scripts `logs/*-tokcheck.sbatch` (12) are from the launch.sh checks, never submitted.

Node-hours used by brief B so far (`sacct`): 2.11 (2 unit tests, 7 smokes). Budget (worst case at the limits): band 2 × 5.0, B1 7 × 5.0, B4 6 × 2.5, B2 4 × 5.0 node-h = 80 node-h, against the
brief's 55 + ~6: the brief's 55 covers B1 + B2 at their limits (11 × 5.0) but not B4. Expected from the reference run
(1:43 for 500 steps; ~40 min for 200): about 2 × 3.4 + 7 × 3.4 + 6 × 1.4 + 4 × 3.4 ≈ 52 node-h, plus ~2 for smokes and
tests.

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
