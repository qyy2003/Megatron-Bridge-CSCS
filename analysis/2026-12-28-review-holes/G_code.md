# Brief G, code worker: merge of `SB`, the exact-gradient frame (G1.1), per-band error (G2.3) — 2026-12-28

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief G" (common rules, G1.1, G2 first paragraph, G2.3).
Launcher: `scripts/launch_g_code.sh <name>[-smoke]`. Working files (copies, specs, SUBMIT=0 scripts, diffs):
`/users/yqin/g-code-work/`, `/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-28-review-holes/g_code/`.
Nothing committed.

## Stage 1: code (main tree, uncommitted)

`git status --short` before the first edit and before copying the files in: only `WORKLOG.md` (another session), the
untracked folder and the submodule marker; the four files below were unchanged since 83980c6.

### Part 1: `SB` merged (brief G2)

Three-way merge (`git merge-file`, base = ebd4cfe, ours = HEAD 83980c6, theirs = the F2 worktree = ebd4cfe +
`f2_sb.patch`) of `launch.sh`, `train/pretrain.py`, `tests/test_xdc_codec.py` and of the module `xdc_codec.py`
(extracted from the three versions of `0001-xdc-codec.patch`): launch.sh, pretrain.py and the module merged without
conflict; the test file had two conflicts, both "both sides added": HEAD's sections 24 (snap, brief S5) and 25 (lean
lag) kept, F2's section 24 renumbered **26**. The patch file was regenerated as the README describes (HEAD's patch, F2's
header entry and a brief-G entry before `# Porting:`, the module's new-file hunk replaced, `index 0000000..a1c2ea8`,
3,755 → 3,881 lines). Checked in a temporary index of the Megatron-LM submodule (read-tree a0f793d): base patches +
muon-zero1 + muon-spectral + the new 0001 + 0002 + 0003 apply (also without muon-spectral); the module in the stack is
the new one byte for byte; the old stack applies as before.

The merged module was read where HEAD's changes touch scheme conditions (only lean + link, the link docstring); `SB`'s
paths (`_Part` basis, `encode`, `bits`, `bits_lowmem`, `after_step` basis-only branch, configure) are F2's text.

### Part 2: scheme `X`, the exact-gradient frame (brief G1.1)

`N:<group>:0` with `XDC_CODEC_LINK` is not accepted (configure: "the link impairments need scheme B and error
feedback"; scheme N "takes neither error feedback nor two clocks"), and the link path (`_encode_link` →
`_Part.encode_link` → `encode_link`) is B's quantizer in B's basis, so N would need wiring anyway. Added **scheme `X`**
(identity message):

- `XDC_CODEC=X` (pretrain `--xdc-codec X`, configure("X", 1)): message = the coded input itself, no quantization,
  bits 0 (as N), |A_hat − A|² = 0. The shared basis is built as for N (`after_step`'s basis-only branch:
  Basis.build(mu² M + (1 − mu²) g_hat), the formula B's link path uses as well).
- With `XDC_CODEC_EF=1` and `XDC_CODEC_LINK=<h>:acc:<p>`, `<p>` = `per:1` (link active, nothing late), `lag:d`,
  `headlag:d`, `alllag:d`, `headlag:dh+lag:db` (configure / launch.sh refuse every other pattern, mode drop, lean, gap
  head, catch-up, the extrapolations, snap, dark hold, avg): `encode_link_x` returns B's link dict with message = X as
  sent (X itself: a bf16 value, the buffer is bf16, `grad_reduce_in_fp32=false`), head = inv(fwd(X) H) rounded to bf16
  (B's head piece with C_hat = C), bulk = message − head; the rest of `_encode_link` (rings, views, residual) is B's
  code. eps = 0 at every step. Nothing late: the buffer gets each instance's own gradient back bitwise.
- Run-name tags: `-xdcXef-lk5aper1`, `-xdcXef-lk5aheadlag1`, `-xdcXef-lk5alag1` (launch.sh's existing tags).
- launch.sh: X accepted, its link patterns checked, `SRC_SNAPSHOT` guard (grep `encode_link_x`).

### Part 3: per-band error for `S` and `SB` (brief G2.3)

Two-clock summary S.5 (`analysis/2026-12-22-codec-two-clock/data/summary/tables.md`, `scripts/twoclock.py`):
|dN_b|/|N_b| = sqrt(Σ fwd(N_hat − N*)² / Σ fwd(N*)²) in rank bin b of the basis of the true N* of the step, from an
open-loop replay of recorded gradients (B = R0: 0.18–0.79; E:a2: 0.034–2.5). No run of `S` or `SB` recorded anything
per bin, so it cannot be done offline. Smallest in-loop change: with `bins_every = K` (now any scheme, not lean; launch.sh
`XDC_CODEC_BINS_EVERY`) `before_step` builds the basis of the shadow's Nesterov input N* (the exact-gradient shadow
momentum the module already keeps) every K-th coded step and writes `xdc_nb_r<rank>.csv` (step, instance, kind, bin,
values, dN2 = |fwd(N_hat − N*)|², N2 = |fwd(N*)|², dG2 = |fwd(g_hat − cG)|², G2 = |fwd(cG)|²; sums by boolean masks).
Scheme B's `xdc_bins` CSV is unchanged and still B only. The difference to S.5: in the loop against the shadow momentum,
not along recorded gradients of the control.

### Unit tests (new sections; `tests/test_xdc_codec.py` sha256 ee63e832…)

- 26 = F2's section 24 (configure now accepts `SB` with `bins_every`).
- 27 `x-pure` (part 1) / `x-glue` (part 2): configure acceptance and refusals; `encode_link_x` against B's
  `encode_link` with the quantizer replaced by the identity (head bitwise, message up to B's basis round trip in bf16);
  the glue: X, X + EF and X + EF + `5:acc:per:1` = the glue's loop without the codec, bitwise (sums, momenta, weights
  at every step); `lag:1`, `lag:2`, `headlag:1`, `headlag:2`, `alllag:1`: message = 2 × own and eps 0 bitwise, head =
  inv(fwd(X) H) in the step's encode basis bitwise (and within bf16 of a float64 projection), views head_n + bulk_(n−d)
  / head_(n−d) + bulk_n / message_(n−d) bitwise, conservation, encode basis = Basis.build of the previous step's
  momentum and g_hat bitwise, sums / momenta / bases identical on both datacenters, CSV bits 0; `lag:1` and `headlag:1`
  against B:1.4 + EF with the identity quantizer at the first coded step.
- 28 `nbins-glue` (part 2): `xdc_nb` for S, SB, B1.4, X + `lag:1`, X against an independent float64 count (full SVD
  of N*); B's `xdc_bins` still written, none for S / SB.

### `SUBMIT=0` before / after (brief G2)

| script | before | after | diff |
|---|---|---|---|
| `launch_b.sh S` (not pinned) | `src-3c5dd817ff11` | `src-4bd328f1ffa8` | time stamp; snapshot name in `SRC=` and the `--profile` path |
| `launch_a.sh s4321-B` (pinned `src-8f8a7c7111ae`) | | | time stamp only |

W&B key count 0 in all four; `logs/<name>.sbatch` of both restored from backups (cmp).

After the first unit test (5733845: one old check, "configure refuses bins_every with scheme E", failed because I had
opened bins_every to every scheme) bins_every was restricted to B, S, SB and X (E, N, K, R refused as before; the old
test unchanged) and the four files copied in again; the `SUBMIT=0` pair was rerun: `launch_b.sh S` → `src-24fb4ec5fecd`
(time stamp and snapshot name only; TRAIN_ARGS equal but the name), `launch_a.sh s4321-B` time stamp only.

Snapshots (final): source **`src-24fb4ec5fecd`** (the merged tree), code **`mb-c0e164ed2a_mlm-a0f793dfa4_p-7b3e662224cd`**
(muon-zero1, muon-spectral, xdc-codec; built on the login node from the source snapshot; its module = the new module,
cmp). The first build (`src-4bd328f1ffa8`, `p-b4d70b37d3fb`) is superseded. `launch_g_code.sh` pins `src-24fb4ec5fecd`.
Patch file sha256 of the final version: see `git diff`; module 3,883 lines, blob b86660c.

## Jobs

| job | what | limit | result |
|---|---|---|---|
| 5733845 | unit test 1 (debug, 1 node, `PARALLEL=1`, test_xdc_adam.py + test_xdc_codec.py 1/2, 2/2; `p-b4d70b37d3fb`) | 1 × 0:10 | FAILED 3:37: adam ALL PASSED; codec part 2 ALL PASSED; part 1 one FAIL ("configure refuses bins_every with scheme E", old section 10) → fixed (above) |
| 5733874 | `SB-smoke` (afterok:5733845) | debug 2 × 0:30 | cancelled by me while pending (dependency never satisfied) |
| 5733884 | unit test 2 (as 5733845, `p-7b3e662224cd`) | 1 × 0:10 | **COMPLETED 3:38, ALL PASSED** in all three (5,378 PASS lines, 0 FAIL); the 198 check lines of sections 26–28 all PASS (`/users/yqin/g-code-work/out/unit_new_checks.txt`) |
| 5733886 | (a) `SB-smoke` 501–515 from the merged tree | debug 2 × 0:30 | COMPLETED 8:58: gap at 501 exactly 0; skipped / nan 0; mismatch rows 0 of 372; 1.000 bits/value; e_O(shadow) rms 0.576 (= 5726056); no traceback; key count 0 (log, script). Against F2's smoke 5726056: **not identical** to the printed digits after step 501: max \|Δlm\| 0.000074, rms 0.000037, mean +0.000006 over 502–515 |
| 5733895 | (b) `Xper1-smoke` (X + EF + `5:acc:per:1`, nothing late) | debug 2 × 0:30 | COMPLETED 9:09: gap at 501 exactly 0; skipped / nan 0; mismatch rows 0 of 372; bits 0, e_A 0, **e_G 0, e_O(shadow) 0, \|eps\| 0 on every coded step**; key count 0. Against the control 5566130: **not bitwise**: max \|Δlm\| 0.000371 (step 515), rms 0.000135, mean +0.000017 over 502–515 |
| 5733968 | (c) `Xheadlag1-smoke` (X + EF + `5:acc:headlag:1`) | debug 2 × 0:30 | COMPLETED 9:48: gap at 501 exactly 0; skipped / nan 0; mismatch rows 0 of 372; bits 0, \|eps\| 0; log: "head applied 1 coded step(s) late", head = rank bins 0-3; no traceback; key count 0. Mean gap 502–515 **+0.0519** (in-codec F3 (b) 5725935 over the same steps +0.0488); e_G 1.06 and e_O(shadow) 0.28 at 515 |
| 5733969 | (d) `Xlag1-smoke` (X + EF + `5:acc:lag:1`) | debug 2 × 0:30 | COMPLETED 9:37: gap at 501 exactly 0; skipped / nan 0; mismatch rows 0 of 372; bits 0, \|eps\| 0; log: "bulk applied 1 coded step(s) late"; no traceback; key count 0. Mean gap 502–515 **+0.0024** (in-codec F3 (a) 5725934 −0.0021; B:1.4 + EF 5598743 −0.0043, so +0.0022 over B) |

All smokes: `launch_g_code.sh <name>-smoke`, `src-24fb4ec5fecd`, nid006554 excluded (scontrol update), listed in the
watchdog file.

### Is "nothing late" bitwise the control? Where the repeat difference comes from

No, and it cannot be in this configuration: training is not run-to-run reproducible after the first step. Step 501 is
the codec's warm-up (exact exchange: the hook only copies the shard; no codec number enters step 501's update), yet
every pair of restarts differs from step 502 on, also with identical code and options:

| pair (steps 502–515) | step 502 Δlm | max \|Δlm\| | rms |
|---|---|---|---|
| `SB` smoke 5733886 vs `SB` smoke 5726056 (same code path) | −0.000014 | 0.000074 | 0.000037 |
| `N:T:0.05` smoke 5707431 vs its full run 5707434 (brief F) | −0.000007 | 0.000159 | 0.000078 |
| recorder smoke 5733816 (G0 worker, no codec) vs 5566130 | | 0.000096 | 0.000043 |
| X per:1 smoke 5733895 vs 5566130 | −0.000004 | 0.000371 | 0.000135 |
| X per:1 smoke 5733895 vs recorder smoke 5733816 | | 0.000386 | 0.000158 |

So the ~1e-4 repeat difference of scheme N is **not** its noise draw on the GPU or its basis update (it is already there
at step 502, before either has any effect); it comes from the training step itself. Megatron-Bridge's deterministic
mode is off in these runs (`model.deterministic_mode` false: no `torch.use_deterministic_algorithms`, `NCCL_ALGO`
not pinned, attention / cross-entropy kernels free to use atomics). Inside the X run the exchange was exactly the plain
one at every coded step (e_G = |S − G| = 0, shadow error 0); the unit test shows X = the loop without the codec
bitwise. The X–control difference is the largest of the pairs (2.3 × the N repeat's maximum, at step 515; the
differences grow chaotically from step 502), its mean over 502–515 is +0.000017 (seed spread 0.0008). Statement for
the paper: "with nothing late the losses equal the control's within the run-to-run variation of the training itself
(no bitwise equality: the training is not deterministic)". A bitwise test would need deterministic mode (not tried).

14-step means are only a smoke's reading (seed spread 0.0008 over 100-step windows; the paired gaps of G1.2 are
the measurement).

Node-hours (`sacct`): unit tests 0.060 + 0.061, smokes 0.299 + 0.305 + 0.327 + 0.321, cancelled smoke 0;
**total 1.372 node-h**.

## Open / not verified

- "Nothing late" is not bitwise the control (above); a bitwise check would need deterministic mode.
- Per-band error of `S` / `SB` (G2.3): the code is in and unit-tested (section 28: xdc_nb = an independent float64
  count), but no `S` / `SB` numbers yet: neither full run (5707572, 5726057) wrote per-bin data. Entries
  `launch_g_code.sh S-bins-smoke` / `SB-bins-smoke` (XDC_CODEC_BINS_EVERY=5, 15 steps: rows at 502, 507, 512) are ready,
  not submitted. A 15-step smoke reads the error while the momentum error is still building up (1 / (1 − mu) = 20
  steps), and S.5's B / E numbers are from an open-loop replay at window 1,000: not the same conditions. Steady-state
  numbers would come from the stage-2 `SB` seed runs with XDC_CODEC_BINS_EVERY=10 (diagnostics only; the training
  numbers are not touched) or a 100-step smoke.
- X with lean, with head-only / lost / packet patterns, with the extrapolations: refused (not wired).
- The B:1.4 + EF in-loop per-bin N error (the in-loop counterpart of S.5's R0) is available with the same knob.

## Stage 2: the round-1 runs that need the new code (2026-12-28)

Launcher `scripts/launch_g_code.sh` extended (stage-1 entries generate the same scripts as before, time stamp only);
all jobs pinned to `src-24fb4ec5fecd`, normal partition unless noted, nid006554 excluded, in `watchdog.jobs`
(`gapstop=0.20` on 5734157 only). No `afterok`. The four code files untouched in this stage.

### Smokes (debug, 2 × 0:30)

| job | entry | result |
|---|---|---|
| 5734262 | `Xheadlag1-decay-smoke` (2,001–2,015 from 5707219's step 2,000, 5710664's schedule) | **passed**: step 2,001 lm / mtp = 5710664's (2.196528); learning rate equal at all 15 steps (2.9946e-4 … 2.9190e-4); mismatch rows 0 of 372; skipped / nan 0; key count 0 |
| 5734348 | `SB-bins-smoke` (SB + EF, bins every 5, 501–515) | **passed**: `xdc_nb` from all 8 ranks, rows on 502 / 507 / 512, bins 0–7, 248 rows per step and instance, all finite; losses vs 5733886: 501 exact, max \|Δ\| 0.000142, rms 0.000049 (within the repeat difference); median step 9.05 s vs 8.99 s; mismatch rows 0; key count 0 |

### Runs

| item | job | launch line (`launch_g_code.sh …`) | pair | limit | state (14:55) |
|---|---|---|---|---|---|
| G1.2 | 5734157 | `Xheadlag1` (X + EF + 5:acc:headlag:1, 501–1,000) | 5566130 | 2 × 2:30 | COMPLETED 1:26:15 (to 1,000; not stopped by the watchdog) |
| G1.2 | 5734158 | `Xlag1` | 5566130 | 2 × 2:30 | COMPLETED 1:26:27 |
| G1.3 | 5734159 / 5734160 | `s4321-Xheadlag1` / `s4321-Xlag1` | 5708350 | 2 × 2:30 | COMPLETED |
| G1.3 | 5734161 / 5734162 | `s8765-Xheadlag1` / `s8765-Xlag1` | 5708354 | 2 × 2:30 | COMPLETED |
| G2.1 | 5734163 / 5734164 | `s4321-SB` / `s8765-SB` | 5708350 / 5708354 | 2 × 2:30 | COMPLETED |
| G2.2 | 5734165 | `h-SB` (1,001–3,000 from 5726057's step 1,000, save every 500) | 5707219 | 2 × 7:00 | PENDING |
| G3.2 | 5735458 / 5735459 | `Xheadlag1-decay` / `Xheadlag1-const` (2,001–2,500) | 5710664 / 5707219 | 2 × 2:30 | PENDING |
| G3.2 | 5735460 / 5735462 | `Xlag1-decay` / `Xlag1-const` | 5710664 / 5707219 | 2 × 2:30 | PENDING |
| G3.3 | 5735463 / 5735464 | `SB-decay` / `SB-const` | 5710664 / 5707219 | 2 × 2:30 | PENDING |
| G1.4 | 5735465 / 5735466 | `Xheadlag2-screen` / `Xlag2-screen` (501–600, no save) | 5566130 | 2 × 0:50 | PENDING |
| G2.3 | 5735467 / 5735468 / 5735469 | `S-pb` / `SB-pb` / `B1.4-pb` (bins every 10, 501–600, no save) | 5566130 | 2 × 0:50 | PENDING |

Checks of the eight completed runs (`run_table.py --ctl <the seed's control>`): gap at 501 exactly 0, skipped / nan 0,
mismatch rows 0 of 12,400, last step 1,000, no traceback, key count 0 in log and script.

### Script diffs (`SUBMIT=0`, whitespace tokens, each script's own run name normalized)

- Delay runs vs their smokes 5733968 / 5733969: partition, limit, `exit_duration_in_mins` (from the limit), no
  `checkpoint.save=null` / `exit_interval=515`. Screens: the same, limit 0:50, `exit_interval=600`, link `:2`.
- Seed runs vs `launch_g.sh`'s 5733791 / 5733792: snapshot (`SRC=` and the profile path) and the codec string
  (`S` → `X --xdc-codec-link 5:acc:<p>:1` / `SB`). `s<seed>-SB` vs 5726057: worktree paths, snapshot, `rng.seed`, the seed
  control's checkpoint.
- `h-SB` vs 5733851: limit 4:00 → 7:00 (and its exit duration), checkpoint of 5726057 instead of 5707572, no
  `exit_interval=2000` (runs to 3,000), codec `SB`.
- Decay / const vs 5733849 / 5733850: snapshot and codec string only.
- Per-band runs vs 5733886: partition, limit, `exit_interval=600`, codec, `--xdc-codec-bins-every 10`.
- Every run directory new; W&B key count 0 in every generated script.

Table script for G2.3: `scripts/g2_perband.py LABEL=JOBID …` (standard library; `--selftest` passes; windows 502–550 and
551–600 by default; S.5's R0 and E rows beside; checked on the bins smoke 5734348). To run when 5735467–5735469 end.

Node-hours (`sacct`) of stage 2 so far: 23.66 (8 runs + 2 smokes); stage 1: 1.37. Queued: h-SB ≈ 11.6, G3.2 + G3.3 ≈ 17.3,
screens ≈ 1.6, per-band ≈ 2.4, i.e. ≈ 33 node-h more.

## Stage 3: round-2 code (G4 basis interval, G0 lag terms, G2.5 SB with two clocks), 2026-12-28 afternoon

Parts A (G4) and B (G0) were built together (one snapshot, one unit test); Part C on top of them.

### Code, Parts A + B (source `src-37a3a73a2a1b`, code `mb-c0e164ed2a_mlm-a0f793dfa4_p-15ad11023012`)

- **A, `XDC_CODEC_BASIS_EVERY=<K>`** (pretrain `--xdc-codec-basis-every`, configure `basis_every`; run-name tag `-bk<K>`):
  the shared basis is rebuilt only in every K-th state update (after_step) and kept in between, the same on both
  datacenters (the warm-up's update is the first, so the first coded step after a start has a fresh basis). Supported:
  B (caps, noise estimates and gains are still updated every step, in the kept basis), SB, N. Refused: with a clock,
  with a link, schemes S / E / K / R / X (X uses the basis only for the link's pieces). K = 1 = the code without the
  option.
  **Codec time per step:** main CSV `xdc_r<rank>.csv`, columns `sec_hook` (GPU events around the exchange hook) +
  `sec_opt` (before_step + after_step wall clock, `torch.cuda.synchronize()` at the end of after_step, where the SVD
  runs); one value per rank and step (repeated on the step's kind rows). The job-log line shows only hook and
  before-step (it is printed before after_step), so it does not contain the basis cost; no new timer needed.
- **B, `XDC_CODEC_LAGS=1`** (pretrain `--xdc-codec-lags`, configure `lags`; not lean; no run-name tag): CSV
  `xdc_g_r<rank>.csv`, one row per coded step and part kind: `step, instance, kind, parts, values, G2, gg1, gg2` with
  G2 = |G_t|², gg1 = ⟨G_t, G_t−1⟩, gg2 = ⟨G_t, G_t−2⟩ (float64), G = the exact sum of the instances (units of the main
  CSV's G2; the warm-up step's G is the plain exchange's sum, so gg1 exists from step 502, gg2 from 503). Two fp32
  copies of G per coded matrix. Lag cosines as the recorder's: gg1_t / sqrt(G2_t G2_t−1), pooled over kinds and ranks
  of instance 0 (both instances hold the same matrices).
- Without the options: the stage-2 module bitwise (section 29). `SUBMIT=0` before / after: `launch_b.sh S`
  (unpinned) only time stamp + snapshot name (`src-24fb4ec5fecd` → `src-37a3a73a2a1b`); `launch_g_code.sh s4321-SB`
  and `launch_a.sh s4321-B` (pinned) only the time stamp; key count 0.
- Tests: sections 29 (options off = stage-2 module p-7b3e662224cd bitwise for B1.4+EF, SB+EF, S+EF, B+clock 2:5:hold,
  N:T:0.05, X+lag:1; basis_every=1 = without it), 30 (basis_every: configure; SB and B1.4 with K 3: basis of every
  coded step = the last refresh's bitwise, each refresh = Basis.build of that step bitwise, first coded step from the
  warm-up, change at step 4, identical on both datacenters), 31 (lags: xdc_g = a direct float64 count from a probe's
  exact sums for B1.4, SB, X+lag:1; G2 = main CSV's; lean refused).

### Code, Part C (source `src-942d6857c5a9`, code `mb-c0e164ed2a_mlm-a0f793dfa4_p-6df1e7cce0a5`, on top of A + B)

- **`SB` with two clocks** (`XDC_CODEC=SB XDC_CODEC_EF=1 XDC_CODEC_CLOCK=<k>:<h>:<mode>`, tag `-ck2h5h`; not lean):
  `encode_two_clock_sb` replaces B's `encode_two_clock` per part (dispatch in `_Part.encode_clock`); everything
  else is the existing clock path (`_encode_clock`: accumulator, burst / hold views, residual; `_send`, `hold_left`).
  Non-send step: the head bins (≤ h% of the ranks; h = 5: bins 0–3) of fwd(X) coded as SB (one scale per head bin),
  the bulk inv(C ~H) added to the accumulator. Send step (every k-th): Y = X + acc coded as SB in all bins; hold
  applies head now and the bulk in k equal parts (k = 2: this step and the next). Bits as sent: head-only step = one
  entropy of the head signs + TABLE per used symbol + SIDE per head bin; send step = SB's count (all signs + 8 scales).
  The basis is SB's (after_step's basis-only branch; no caps / gains). k = 1 burst = SB + EF bitwise. The existing
  clock code was not tied to B's quantizer beyond the per-part encode and the head-only bit count, so no stop.
- Tests: section 32 (encode_two_clock_sb pure checks; bits = independent counts; configure; SB + EF + 1:5:burst = SB +
  EF bitwise; 2:5:hold, 2:5:burst, 4:5:hold through the clock template's checks). `run_glue` counts SB's bits on clock
  steps with SB's rule and skips the unclocked baselines' count when a clock is on.
- `SUBMIT=0` before (= A + B's after) / after: `launch_b.sh S` only time stamp + snapshot (`src-37a3a73a2a1b` →
  `src-942d6857c5a9`); the two pinned scripts only the time stamp; key count 0.

### Parts A + B: unit test, smokes, runs

- Unit test **5735498** (`p-15ad11023012`): COMPLETED 3:24, ALL PASSED in all three parts (5,686 PASS, 0 FAIL;
  sections 29–31 all pass, xdc_g = the direct count exactly).
- Smoke **5735923** (`SB-bk10-smoke`): 501 exact, skipped / nan 0, mismatch 0 of 372, key count 0; losses differ from
  the K = 1 smoke 5733886 by up to 0.0102 (rms 0.0051; the codec changed, not a repeat difference). Codec time per step
  (CSV `sec_hook + sec_opt`, max over ranks, median 502–515): **K = 10 0.35 s, K = 1 (5733886) 1.23 s**; refresh steps
  (502, 511) 0.7–1.2 s.
- Smoke **5736044** (`SB-lags-smoke`): 501 exact, skipped / nan 0, mismatch 0, key count 0; losses within 0.00014 of
  5733886 (repeat difference). Units check against the recorder run 5733817 at step 502 (the control's weights):
  G2 3.9613e-2 vs 3.9604e-2 (2.2e-4), ⟨G_t, G_t−1⟩ −3.3001e-2 vs −3.2996e-2 (1.7e-4): equal within the repeat difference.
  From 503 on the SB run's own trajectory (not a units comparison).
- 9B smoke **5739823** (`9b-SB-bk10-smoke`, 4 nodes): 501 exact against 5594477, mismatch 0 of 708, no OOM, key count 0;
  memory margin (brief C's rule, codec lines of ranks 0 / 15, steps 501–506) **16.67 / 11.86 GiB** (K = 1 smoke 5734146:
  16.68 / 11.88); step time median 506–515 **28.3 s** (5734146: 32.5 s on the same window); codec time per step
  **3.6 s (K = 10) vs 7.5 s (K = 1)**.

| part | job | launch line (`launch_g_code.sh …`) | pair | limit | watchdog |
|---|---|---|---|---|---|
| A | 5740092 | `SB-bk10` (SB + EF, basis every 10, 501 → 1,000) | 5566130 (K = 1: 5726057) | 2 × 2:30 | – |
| A | 5740093 | `SB-bk50` (basis every 50) | 5566130 | 2 × 2:30 | gapstop=0.20 |
| B | 5740094 | `B1.4-lags` (B:1.4 + EF, lags, 501 → 700, no save) | 5566130 | 2 × 1:15 | – |
| B | 5740095 | `SB-lags` (SB + EF, lags, 501 → 700, no save) | 5566130 | 2 × 1:15 | – |

Script diffs (`SUBMIT=0`, whitespace tokens, run name normalized): `SB-bk*` vs 5726057: worktree paths, snapshot,
`--xdc-codec-basis-every <K>`; `SB-lags` vs 5726057: the same, limit 1:15, `checkpoint.save=null`,
`train.exit_interval=700`, `--xdc-codec-lags`; `B1.4-lags` vs 5598743: snapshot, limit, save / exit, `--xdc-codec-lags`;
smokes vs 5733886 / 5734146: snapshot and the option. Key count 0, run directories new. The new lag terms: CSV
`<run>/logs/xdc_codec/xdc_g_r<rank>.csv`, columns `G2`, `gg1`, `gg2` (per step, instance, part kind; pool instance 0).

### Part C: unit test, smoke, run

- Unit test **5738653** (`p-6df1e7cce0a5`): FAILED 3:17 — 3 checks × 2 ranks in part 1, all in the tests: F2's section 26
  still expected "configure refuses SB with a clock" (accepted since G2.5), and section 32's scale checks divided by the
  mean of an empty rank bin (m = 96: bin "to 1%" has no coefficients; the module gives such a bin scale 0). Part 2 (the
  glue: 1:5:burst = SB + EF bitwise, 2:5:hold / 2:5:burst / 4:5:hold through the clock checks) passed. Tests fixed (old
  refusal dropped, scales compared on non-empty bins, empty / bulk bins must be 0); the module and both snapshots unchanged.
- Unit test **5740101** (same code snapshot, fixed tests): COMPLETED 3:39, **ALL PASSED** in all three parts (5,951 PASS,
  0 FAIL).
- Smoke **5740116** (`SB-ck2h5h-smoke`, 501–515, debug 2 × 0:30): COMPLETED 8:45 (21:17–21:26). Gap at 501 exactly 0,
  skipped / nan 0, mismatch rows 0 of 372, key count 0 in log and script, no traceback. Bits per value as expected:
  head-only steps (502, 504, …) **0.061** (the head bins hold ≈ 6 % of the coefficients at ≈ 1 bit), send steps (503,
  505, …) **1.000**, mean 0.530 (CSV = log). Losses: against the plain `SB` smoke 5733886 mean **+0.054** over 502–515
  (max +0.102); against the control 5566130 +0.02 at 503–505, +0.05 at 506–510, **+0.08 to +0.09 at 511–515, still
  rising** (plain `SB`: −0.0015 mean). |eps|/|A| 0.9–3.1 (as plain SB), e_O(shadow) 0.63–0.89. All listed checks pass;
  the loss trend looks like B's failing clocks (k = 4: +0.12 within 15 steps), so I expect the watchdog's 0.20 stop.
- Run **5740329**: `WALLTIME=01:50:00 analysis/2026-12-28-review-holes/scripts/launch_g_code.sh SB-ck2h5h` (SB + EF +
  2:5:hold, seed 0, 501 → 1,000, `src-942d6857c5a9`), pair 5566130, normal 2 × 1:50, watchdog `gapstop=0.20`,
  nid006554 excluded; submitted 21:28. The entry's limit is now overridable (`WALLTIME=${WALLTIME:-02:30:00}`); with
  1:50 the script's exit timer is 95 min (USR1 10 min before the end); today's 500-step runs took 1:19–1:29. Script =
  the checked 2:30 one except the limit and the exit timer; key count 0.

Node-hours of stage 3 (`sacct`): unit tests 0.057 + 0.055 + 0.061, smokes 0.276 + 0.279 + 0.292 (C), 9B smoke 1.041; **2.06**. Queued:
SB-bk10 / SB-bk50 ≈ 2.9 each, the two lag runs ≈ 1.3 each, the C run ≤ 3.7 (1:50 limit; less if the watchdog stops it).

### Part C follow-up (2026-12-29): is the two-clock arithmetic of `SB` right? Test section 33

**Intended arithmetic of 2:5:hold (k = 2, head h = 5 %: rank bins 0–3 of the shared basis), per datacenter and part.**
Non-send step n: X_n = A_n + eps_(n−1); C = fwd(X_n); the head bins are sign-coded with one scale per head bin,
s_b = mean |C_b| (float64 sum / count); the message ĥ_n = inv(s_b sign(C) H) is applied in full on step n; the bulk
inv(C ~H) goes into the accumulator acc; eps_n = head(X_n) − ĥ_n (the bulk is not in the residual, it is in acc).
Send step s: Y = X_s + acc (= the two-step bulk sum plus X_s's head); C_Y = fwd(Y) in the current basis; every bin is
sign-coded with its own scale s_b = mean |C_Y,b|; head_Y = inv(Ĉ H), bulk_Y = inv(Ĉ ~H) (both rounded to bf16);
applied on s: head_Y + bulk_Y / 2; on s+1: that step's own head ĥ_(s+1) + bulk_Y / 2 (so bulk_Y once in total); eps_s
= Y − (head_Y + bulk_Y); acc = 0.

**Test 5746873** (`p-6df1e7cce0a5`, the code of 5740329; tests only changed): COMPLETED 4:04, ALL PASSED in all three
parts (5,923 PASS, 0 FAIL). Section 33 runs SB + EF and B1.4 + EF with 2:5:hold over 8 steps (periods (1, 2, 3),
(3, 4, 5), (5, 6, 7)), with EF and with the residual zeroed before every exchange (no EF; configure refuses a clock
without EF, so the harness zeroes it), on the glue's synthetic gradients (rank-4 signal + noise), and checks from the
run's records against an independent reproduction: (a) the bulk is applied once in total (view_s + view_(s+1) = msg_s +
msg_(s+1)) and, for SB, equals bulk_Y / 2 on each of the two steps with bulk_Y = inv(s_b sign(C_Y) ~H) of the accumulated
Y, all bins' s_b = mean |C_Y,b| (rel < 1e-6); (b) SB: the head of every step is that step's own SB head, in full;
(c) the error of the applied two-step sum e_clock = |msg_n + msg_s − Z| / |Z| (Z = A_n + A_s + eps_(n−1), the exact
two-step input) = the reproduced arithmetic's error, and against Z coded in one go in the send step's basis (e_one; B:
with its state and dither of step s); (d) with EF eps_s = Z − (msg_n + msg_s). All pass, both ranks.

| codec | EF | e_clock | e_one | ratio |
|---|---|---|---|---|
| SB 2:5:hold | yes | 0.601 | 0.621 | 0.968 |
| SB 2:5:hold | no | 0.609 | 0.611 | 0.997 |
| B1.4 2:5:hold | yes | 0.373 | 0.377 | 0.989 |
| B1.4 2:5:hold | no | 0.375 | 0.366 | 1.024 |

**No fault.** The clock adds no coding error beyond SB's own coding of the two-step sum (ratio 0.97–1.00); the
two-step sum's relative error is SB's ≈ 0.6 (B1.4's on these synthetic gradients ≈ 0.37). What the clock changes is
when the pieces arrive (the bulk late by 0.5 step on average and its error fed back one period later), not their
accuracy. No new run (the codec is unchanged; 5740329 stands).
