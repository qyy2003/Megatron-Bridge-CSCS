# F2: scaled sign per rank bin in codec B's basis (`SB`), 2026-12-27

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief F", F2. Question: at a fixed quantizer and rate, does the
spectral basis lower the gap? `SB` = `S` (scaled sign + error feedback, 5707572) with the sign taken of the
coefficients in B's shared basis and one scale per rank bin.

## Where the code is

Developed in an isolated worktree of ebd4cfe, `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/f2-worktree` (detached;
`config.sh`, `logs/` and `Megatron-Bridge/` are symlinks to the main repo's), because the main tree holds another
session's uncommitted edits to the same files. Diff against ebd4cfe: `f2_sb.patch` in this folder (launch.sh,
train/pretrain.py, tests/test_xdc_codec.py, patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch); it applies to
ebd4cfe (`git apply --check`), not necessarily to the main tree's edited files. Nothing committed.

- `xdc_codec.py` (in the patch): `encode_sb(X, basis, bmap, nvals)`: C = basis.fwd(X); scale of bin b =
  `(where(bmap == b, |C| in float64, 0).sum() / nvals[b]).float()` (the same float64 sum and CPU-scalar division as
  `encode_s`, so one bin with the identity basis is `S` bitwise); message coefficient s_b sign(C); X_hat =
  basis.inv(s[bmap] sign(C)). `_Part.encode(scheme="SB")` keeps the symbols sign(C) and the 8 scales (in `steps`).
  Bits (`_Part.bits` / `bits_lowmem`): `entropy_bits(q)` = one empirical entropy of the sign symbols over the part
  + TABLE (16) per used symbol, + SIDE (16) per scale × 8, i.e. as `S` with 8 side scalars instead of 1. The basis is
  scheme B's (thin SVD of mu^2 M + (1 - mu^2) g_prev, `update_basis` in `after_step`, as scheme N); no steps, caps or
  gains; error feedback through the generic path; `basis_mismatch` checked as for N. configure accepts `SB` (alpha
  unused), refuses it with clock, link, bins_every, a noise group.
- `train/pretrain.py`: `--xdc-codec SB` (alpha = 1 as for S). `launch.sh`: `XDC_CODEC=SB` accepted, run-name tag
  `-xdcSBef`, `SRC_SNAPSHOT` guard (grep `encode_sb`). Every other scheme's path unchanged (unit test below; the
  generated scripts of S and SB differ only in `--xdc-codec S` → `SB`, paths and the timestamp).
- Launch lines: `scripts/launch_f2.sh SB[-smoke]` (runs the worktree's launch.sh).

## Jobs

Source snapshot `src-be7f6f520a42` (from the worktree), code snapshot
`mb-c0e164ed2a_mlm-a0f793dfa4_p-f63c145441cf` (muon-zero1, muon-spectral, xdc-codec; built on the login node beforehand,
the unit test mounted the same one).

| job | what | limit | result |
|---|---|---|---|
| 5725954 | unit test (debug, 1 node): `tests/test_xdc_adam.py`, `tests/test_xdc_codec.py` parts 1/2 and 2/2 (`PARALLEL=1`), section 24 new | 1 × 0:10 | COMPLETED 3:39: ALL PASSED in all three, 0 FAIL |
| 5726056 | `SB-smoke`, 501–515 | debug 2 × 0:30 | COMPLETED 9:56 (12-27 11:57): gap at 501 exactly 0 (lm 2.941169E+00 / mtp 3.318473E+00 = 5566130's), skipped / nan 0, no traceback, key count 0 in the log; `mom_mismatch` 0 and `basis_mismatch` 0 in all 186 + 186 rows; **1.000 bits/value** (CSV 1.00004; S-smoke 1.005); mean gap 502–515 −0.0015 (S-smoke 5707571: −0.0008 over 501–514 by run_table.py); e_O(shadow) rms 0.576 (S-smoke 0.780); \|eps\|/\|A\| bounded 0.9–3.1 (S-smoke rises to 13.8 at 514) |
| 5726057 | `SB`, 501–1000 (`afterok:5726056`) | 2 × 2:30 | submitted 12-27 11:50; dependency met, pending (Priority) |

Run directories: `/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcSBef-gdp2-max1000-{xdcsmoke,ppmon}-from500`.
Analysis: `python3.11 analysis/2026-12-24-band-noise-baselines/scripts/run_table.py S=5707572 SB=5726057 B1.4ef=5598743`
and `analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py` as for B2.

Node-hours (`sacct`, 12:10): unit test 0.061, smoke 0.331, total 0.392; the full run's limit is 5.0 (expected ~2.7 at S's
1:18 for 500 steps).
