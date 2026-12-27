# Brief A1: compress the Adam part of the exchange with existing methods (2026-12-25)

Budget: **32 node-h worst case** (nodes × walltime of everything submitted). WORKLOG: new section §41. Folder:
`analysis/2026-12-25-adaptive-link-codec/` (record: `A1_adam_part.md`; do **not** touch `README.md`, it is the
lead's). `CLAUDE.md` rules apply (Slurm only, static checks and `SUBMIT=0` before every submission, smallest job
first, WORKLOG row per job, no commit). Do not cancel or change any queued job (51 are pending: the paper
programme and brief L1). A driver (pid 40709) is running 100-step screens on the debug partition and keeps one or
two debug jobs queued; your debug jobs will wait their turn behind them, which is fine.

## Why

With the Muon matrices coded at 1.42 bits per value, the part that is still exchanged exactly (bf16) dominates the
wire: at 35B it is 18.9 of 22 Gbit in the window the step waits for (`README.md` §1.2); at 0.8B the tied embedding /
output matrix alone is 254M of 773M values, i.e. about 85% of the bits. The user's instruction (2026-12-25): many
published methods exist for this; test them and use what works. So: no new theory, a fair test of known methods
inside our loop.

## What to build: `XDC_ADAM` (patch set `xdc-codec`; a new module beside `xdc_codec.py` is fine)

Read first: `megatron/core/optimizer/xdc_codec.py` in the snapshot `src-42a134a4f9ce` (docstring; `on_grad_sync`,
`_Codec.register`, `before_step`, `after_step`; building blocks `quantize`, `entropy_bits`, `encode_e`, `encode_s`,
`encode_k`, `encode_r`, `natural_round`, `make_gen`). Edit through `code_restore.sh` / `code_store.sh`
(`How_To_Edit.md`). Queued jobs are pinned to their own snapshots.

**First find out and write down** (in `A1_adam_part.md`): which parameters the Adam ("scalar") optimizer of
`OPTIMIZER=muon-zero1` holds at 0.8B (names, shapes, value counts; is the output layer tied to the embedding?), the
same list for 9B and 35B-A3B from their configs or logs if cheap, and where their gradients cross between the two
optimizer instances (the all-reduce that today exchanges them exactly).

**The emulation**, same contract as the Muon codec: right before the cross-instance all-reduce each instance
replaces its own gradient of every coded Adam tensor by its encoded-then-decoded version; the all-reduce sums the
two decoded messages; both instances apply the same sum, so Adam's m and v stay bitwise identical (check with an
integer checksum every 5th step, column `adam_mismatch`). First step after a start exact (warm-up). Tensors with
fewer than 65,536 values (norm gains, biases) are sent exactly and counted at 16 bits per value. A = the
instance's own gradient in units of the global mean, as in the Muon codec. For 2-D tensors "per row" means per
token (row of the embedding matrix); the per-row scale is side information (16 bits per row, counted).

Schemes (`XDC_ADAM=<scheme>`; each is a published method, name it in the docstring):
- `Q:<b>`: QSGD-style stochastic uniform quantization to b bits (2^b − 1 levels incl. sign), scale = per-row
  max |A|, unbiased random rounding. Bits: report both b + side (fixed length) and the entropy of the symbols.
- `E:<alpha>`: subtractive-dither uniform quantizer, step alpha × per-row rms, entropy coded (the Muon codec's E).
- `S`: scaled sign, per row mean|X| · sign(X) (EF-signSGD, Karimireddy et al. 2019; needs error feedback).
- `K:<frac>`: top-k by magnitude over the tensor, values in natural compression (existing `encode_k`).
- `KR:<frac>`: row top-k: the frac rows with the largest norm are sent in bf16, the rest not at all.
- `V:<alpha>`: step alpha × sqrt(v̂_i) per coordinate (Adam's second moment before the step, bias-corrected,
  identical on both instances; floor it at 1e-3 × the tensor's rms(sqrt(v̂)) so no step is 0), subtractive
  dither, entropy coded. This is quantization in the preconditioned units (the idea behind 1-bit Adam's frozen
  variance).
- `XDC_ADAM_EF=1`: per-instance error-feedback residual, as `XDC_CODEC_EF` (code A + eps, eps ← A + eps − message).
- `XDC_ADAM` must work alone (Muon matrices exchanged exactly) and together with `XDC_CODEC=B:…` (+ EF, + LINK);
  separate CSV `<run>/logs/xdc_codec/xdc_adam_r<rank>.csv`; run-name tag `-xa<scheme>[ef]`.

Diagnostics per step and tensor (additive sums, as the Muon codec's CSV): values, bits (entropy + tables + side),
fixed-length bits where defined, eA2 / A2 (message against own gradient), eG2 / G2 (decoded average against the exact
average: one more diagnostic all-reduce), eps2; and against a **shadow Adam** state (m*, v* updated with the exact
average, same hyper-parameters): eU2 / U2 for the update u = m̂ / (sqrt(v̂) + eps), |v − v*| / |v*|; every 5th
step the one-step update error (the coded run's state with the exact gradient) and d_noise² (the update from one
instance's own exact gradient against the exact average's). One line per step in the job log.

**Bench mode** `XDC_ADAM_BENCH=1` (no scheme applied; the exchange stays exact): every 5th step, on the real
gradients and the real Adam state, evaluate a list of candidates one-step (no error feedback) and write one CSV
row per (step, tensor, candidate): bits per value (entropy coded; fixed length where defined), eA2 / A2, one-step
update error² and d_noise². Candidates: Q 8, 4, 3, 2; E alpha 0.5, 1, 2, 4 (per-row rms) and the same with one rms
per tensor; S per row and per tensor; K 0.01, 0.05, 0.15; KR 0.05, 0.15, 0.5; V alpha 0.5, 1, 2, 4;
`R` rank 3% and 10% of the hidden size (existing `encode_r`, cold start). Also per step: the share of rows whose
gradient is exactly 0, the share of the energy in the top 1 / 5 / 25% of the rows by norm, and the noise share
|A − B|² / (|A|² + |B|²) of the tensor.

Unit tests (new file or section; debug, 1 node, as the existing unit job): every scheme decodes within its stated
error bound and is unbiased where it claims to be (Q, E, V: mean error over 200 seeds within 4 s.e. of 0);
error-feedback telescoping for S, K, KR, E, V; identical m, v across the two emulated instances for every scheme;
bits accounting on a synthetic tensor (Q: fixed length = b per value + side; KR: 16 bits × delivered values + row
mask); `XDC_ADAM` unset leaves the existing unit test bitwise unchanged; bench mode leaves the exchange bitwise
exact.

## Runs (0.8B, 2 nodes, from the control 5566130's step-500 checkpoint, the control's command; Muon exact)

One code snapshot after the unit test passes; pin every run to it. Launcher `scripts/launch_a1.sh`.

1. Unit test (debug, 1 node) until ALL PASSED.
2. **Bench smoke**: `XDC_ADAM_BENCH=1`, steps 501–515 (debug, 2 nodes). Check: loss at every step equal to the
   control's to the printed digits (the exchange is exact). Write the bench table (mean over the diagnostic steps:
   candidate, bits, eA/|A|, one-step update error / d_noise) into `A1_adam_part.md`, sorted by bits.
3. From the bench, choose alpha for E and for V so that each costs 1.5 ± 0.15 bits per value (bits are close to
   linear in ln alpha; interpolate, say what you chose). Then one 15-step smoke of `V:<alpha>` + EF (exercises the
   shared-state path) and one of `S` + EF. Checks: loss at 501 = control (2.941169), `adam_mismatch` 0 in every
   row, no nan / skipped iteration, bits as the bench said, step time.
4. **Then submit five full runs (501 → 1,000) to `normal` at once**, 2 nodes × 2:30 each (25 node-h worst case):
   `Q:4` (no EF), `S` + EF, `K:0.05` + EF, `E:<alpha>` + EF, `V:<alpha>` + EF. Add them to the watchdog list with
   `gapstop` (WORKLOG §39 / §40).
5. **Screens**: the same five for 100 steps (501–600) on debug, as brief L1's screens (WORKLOG §40;
   `scripts/screen_driver.sh`, `screen_line.py`): start a second driver that waits for debug slots like the first
   and appends one line per finished screen to `data/screens_adam.md` (id, job, bits per value of the Adam part,
   paired train-loss gap against the control 5566130 over 541–600 ± s.e., gap at 501, `adam_mismatch` max, shadow
   update error / d_noise, step time). The reference for Adam-only runs is the control itself (Muon exact).
6. Hand back: changed paths, snapshot id, the parameter list of the Adam part, the bench table, the two smokes'
   numbers, job ids, driver pid and log, node-h submitted (worst case, running total in WORKLOG §41), open
   problems. Do not wait for the screens or the queue.

If a scheme turns out to need more than a small amount of code (e.g. `R`), leave it out of the bench and say so.

## Amendment 1 (2026-12-25, after the literature check; sent to the worker while it was building)

1. Scale variants for `Q:<b>`, all in the bench: `:max` (per-row max), `:g128` (SDP4Bit, arXiv 2410.15526: groups of
   128 values, max scale per group; `:g128h` with a 32×32 Hadamard rotation if cheap), `:sig` (clip at ±c × per-row
   sigma, c = 3 for b ≤ 3, 6 for b ≥ 4). Reason: max-scaled linear quantizers collapse on embedding / LM-head
   gradients (Lion Cub, arXiv 2411.16462: 8-bit max-scaled 4.64 against 2.94).
2. New scheme `QS:<b>`: statistical quantization as MuLoCo / SparseLoCo (arXiv 2505.23725, 2508.15706): per row,
   centred, 2^b equal bins over ±6 sigma, decoded to the bins' centroids, no dither. Bench at b = 2, 3, 4.
3. Full runs: `Q:4` in the best scale variant of the bench, `QS:2` (no EF), `S` + EF, `E:<alpha>` + EF,
   `V:<alpha>` + EF. `K:0.05` + EF only as a 100-step screen (negative control: published work reports that top-k +
   error feedback under AdamW drifts or fails: Radius, SCAPE).
4. Watch |v − v*| / |v*|: error feedback can corrupt Adam's second moment (1-bit Adam, CD-Adam, SCAPE).
5. Budget 33 node-h worst case.
