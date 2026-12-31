# G0 — the early dip (brief G, `analysis/2026-12-24-paper-program/README.md`, G0)

Worker record (Opus, 2026-12-28). Scripts `scripts/g0_table.py` (all tables and checks) and `scripts/g0_compact.py`
(per-quantity tables from the CSV), both standard library on the login node; launcher `scripts/launch_g0.sh`. Output:
`data/g0_tables.md` (full output of g0_table.py), `data/g0_blocks.csv` (one row per run and 20-step block) and
`data/g0_compact.md`.

**Question.** Every codec run and the top-1% removal start below the control over 501–600 and rise. Does the size of
the dip follow a weakening of the oscillation (smaller |G|², lag-1 closer to 0, lower uphill share at the top)?
Expectation written before the result: "the dip is larger where |G|² falls more in the first 100 steps".

## Answer

**Partly, and not the way the paper's sentence puts it.**

- **B and E (the deepest codec dips) do not disturb the hop's shape.** Over 502–600 their uphill shares in all four top
  bins equal the control's within 0.002, and the momentum cosine cos(G_t, M_{t−1}) is within +0.02 of the control's
  −0.465. What falls is the hop's size: |G|² is 7.5% (B) and 12.8% (E) below the control. Their dips are −0.0069 and
  −0.0110 (mean gap 501–600). Within each of the two runs the block gap follows |G|² / control over the ten blocks
  501–700 (r = +0.62, +0.80). E's |G|² is 0.84–0.86 × the control's in 502–580, where its gap is deepest (−0.009
  to −0.015). From 581 on it is 0.91–1.10 ×, while its gap rises through 0 (positive from 641).
- **The two codecs that do disturb the hop dip least.** S breaks the hop: uphill at ≤ 1%, 1–2% and 2–5% falls from
  0.998 to 0.33–0.44, cos(G, M) rises by +0.70 and |G|² falls 36%. S has **no dip** over 20-step blocks: +0.0010 over
  501–600, a single step −0.011 at 503, every block +0.0001 to +0.0024. SB weakens the hop (uphill −0.06 in each top
  bin, cos +0.33, |G|² −66%) and dips about as much as B: −0.0078.
- **The top-1% removal has both the deepest dip and the strongest weakening.** Measured in its rerun 5733819, which
  reproduces 5708349's block gaps within 0.0003: dip −0.0267 (−0.0300 at 521–540), |G|² −79% (−89% in 502–520),
  lag-1 −0.42 against the control's −0.78 over 502–600, lag-2 +0.39 against +0.59. Its gap closes as |G|² and lag-1
  recover: r = +0.92 with |G|² / control, −0.56 with Δlag-1.
- **The expectation fails across schemes.** "The dip is larger where |G|² falls more in the first 100 steps" holds
  for the order B < E < top-1% removal and fails for S and SB. Spearman over the five runs is +0.50, over the four
  codec runs 0.00; with the momentum cosine it is −0.10, with the uphill drops −0.40 (four runs). The two runs that
  break the order are the two whose decoded gradient has an error as large as the gradient itself (rms e_G 1.03 for
  S, 0.99 for SB, against 0.27 for B and 0.67 for E). So the data fit "a smaller hop lowers the loss, unless the error
  that shrinks it costs as much". With five runs the data cannot decide more than that.
- **The sentence "an error in the head disturbs the hop" does not describe B or E**: their hop is not disturbed in
  shape, only lower in size (an inference: in the control the alternating part is about (lag-2 − lag-1)/2 ≈ 0.69 of
  |G|²).
- **Not measured:** the lag-1 / lag-2 cosines of the four codec runs. launch.sh refuses codec + recorder, see §2.
  The momentum cosine is measured in their place, exactly, from the codec CSVs.

## 1. What is on disk

| run | job | loss | monitor (uphill per rank bin) | \|G\|² of the Muon part | momentum terms | lag-1 / lag-2 |
|---|---|---|---|---|---|---|
| control | 5566130 | job log, every step | `logs/spectral_adapt`, every step (K = 1), all 8 bins incl. rank 1, ≤ 1%, 1–2%, 2–5% | **no** (no recorder, no codec) | no | **no** |
| B:1.4 + EF | 5598743 | every step 501–1,000 | yes, every step; line 501 scores nothing (monitor restarts with the job) | codec CSV `G2`, every coded step 502–1,000 | codec CSV `M2` = \|M*_{t−1}\|² | **no** |
| E:1.89 + EF | 5690625 | same | same | same | same | **no** |
| `S` + EF | 5707572 | same | same | same | same | **no** |
| `SB` + EF | 5726057 | same | same | same | same | **no** |
| `damp:0.01:0` | 5708349 | every step 501–1,000 | **no** (`damp` replaces the monitor; empty `logs/`) | **no** | no | **no** |
| uncoded reference | 5553596 | every step 1–2,000 | no | full recorder `gg`, every step | `mm`, `gm` | `gg_l1`, `gg_l2` (lags 1, 2, 4, 8) |

Details checked:
- Codec CSVs (`logs/xdc_codec/xdc_r*.csv`): 31 rows (kinds × ranks) per instance and step, 122 parts, 518,062,080
  values per instance = exactly the recorder's 101 Muon matrices (same count of values). `G2` = \|G_t\|² with G_t the
  exact (uncoded) sum of both instances' gradients at the coded run's weights (a diagnostic all-reduce), `M2` =
  \|M*_{t−1}\|² of the shadow momentum M* that is built from those exact gradients (`mstar ← lerp(mstar, c·G, 1 − μ)`,
  logged before the step's update). Instance 1 logs the same values (relative difference 0). Step 501 (the exact
  warm-up step) is not logged. No lag inner products and no ⟨G, M⟩ column.
- ⟨G_t, M*_{t−1}⟩ follows exactly from `M2` and `G2`: ⟨G_t, M*_{t−1}⟩ = (M2_{t+1} − β² M2_t − (1 − β)² c_t² G2_t) /
  (2β(1 − β) c_t), β = 0.95, c_t = clip factor = 1 (grad norm 0.063–0.235 < `clip_grad` 1.0 in 501–1,000). The same
  identity holds to 2·10⁻⁸ on 5553596's recorded `mm`, `gm`, `gg` (momentum before the step), so it gives the
  recorder's `gm` on the coded trajectory. From it: cos(G_t, M_{t−1}), the gradient against the momentum it meets
  (−0.46 in the control: the next gradient points against the momentum, the hop).
- Monitor: every step (`every 1`), uphill share = Σ uphill / Σ dirs_after per bin, pooled over the block
  (`pingpong_front.window_stats` through `seed_table.Adapt`). Runs from the checkpoint restart the monitor, so their
  line 501 scores nothing; every indicator column therefore starts at 502 for all runs (the gap's first block is
  501–520).
- 5553596 (same seed and batches, recorder, no monitor) is **not** the control's trajectory: its losses equal
  5566130's at steps 1–2 only (step 500: 2.884470 vs 2.883679). Its per-step \|G\|² differs by tens of percent from the
  codec runs' at the steps where their weights equal the control's (502: 0.0654 vs 0.0396), because the hop's phase has
  drifted since step 3. It can serve as a statistical uncoded reference, not as the paired control.
- Runs are not bitwise reproducible: B's first run 5593872 and its rerun 5598743 (same checkpoint, same scheme)
  agree at 501 and differ from 502 on (2·10⁻⁶ at 502, 3·10⁻⁴ at 760).

So lag cosines exist for no run of the five and not for the control's trajectory; \|G\|² and the momentum cosine
exist for the four codec runs; uphill shares exist for the control and the four codec runs; the top-1% removal has the
loss only.

## 2. Reruns

The brief's reruns (`SB` + EF and B:1.4 + EF with `GRADSTAT=norms GRADSTAT_LAGS=1,2`) **cannot be launched**:
`launch.sh` refuses `XDC_CODEC` together with `GRADSTAT` ("XDC_CODEC and GRADSTAT patch the same lines (patch sets
xdc-codec, xdc-gradstat): use one") — in the F2 worktree's launch.sh (snapshot src-be7f6f520a42) and in HEAD's. Making
them possible needs code (a combined patch, or lag terms ⟨G_t, G_{t−1}⟩, ⟨G_t, G_{t−2}⟩ in the codec's own
diagnostics, which already all-reduce the exact gradient), outside this brief's files.

Run instead (both accepted by launch.sh, no new code, existing snapshot src-be7f6f520a42 through the F2 worktree's
launch.sh with `SRC_SNAPSHOT`, so no working tree was snapshotted):
- **control rerun**, 501 → 700 from 5566130's step 500, `GRADSTAT=norms GRADSTAT_LAGS=1,2` + monitor `adapt:0:1`:
  \|G\|², lag-1 / lag-2 and cos(G, M) of the uncoded run on (nearly) the control's trajectory, and the units check of
  the codec CSVs (at step 502 every run has the control's weights after the exact step 501);
- **top-1% removal rerun**, the same with `MUON_SPECTRAL=damp:0.01:0` (5708349's setting; `damp` replaces the
  monitor, so still no uphill shares): \|G\|², lags and cos(G, M) for the run with the deepest dip.

Job script checks (`SUBMIT=0`, against 5726057's and 5708349's scripts): differences only the recorder (patch set
`xdc-gradstat`, `ddp.record_pre_inter_instance_sqnorms=true`, `--gradstat-norms-dir`, `--gradstat-norms-lags 1,2`) in
place of the codec arguments, `checkpoint.save=null`, `train.exit_interval=700` (515 for the smoke), walltime;
`train_iters=1000` as in the originals; `MAX_RESUBMITS=0`, `Requeue=0`; W&B key count 0. `xdc-gradstat`, `muon-zero1`
and the job body of src-be7f6f520a42 are byte-identical to src-8f8a7c7111ae's (the seed controls 5708350 / 5708354 ran
recorder + monitor with it; 5708349 ran `damp` with it); its muon-spectral patch only adds `band` / `nesthead`.

| job | what | partition × limit | state | node-h (sacct) | checks |
|---|---|---|---|---|---|
| 5733816 | smoke: control + recorder + monitor, 501–515 | debug 2 × 0:30 | COMPLETED 09:53–10:02 (9:12), srun 0 | 0.31 | see below |
| 5733817 | control rerun, 501–700 | normal 2 × 1:10, afterok 5733816 | COMPLETED 10:03–10:36 (33:25), srun 0 | 1.11 | see below |
| 5733819 | `damp:0.01:0` rerun, 501–700 | normal 2 × 1:10, afterok 5733816 | COMPLETED 10:10–10:43 (33:38), srun 0 | 1.12 | see below |
| | **total** | | | **2.54** (2.24 without the smoke) | |

Checks per job:
- **5733816 (smoke).**
  - Loss at 501 equal to 5566130's to every printed digit; 502–515 within 1·10⁻⁴.
  - Recorder: 101 matrices, lags 1, 2, mm / gm on all 101; the two instances equal. It wrote only 501–510: the norm
    recorder flushes every 10 steps (`NORM_FLUSH_EVERY`) and `train.exit_interval` skips the final flush, so
    200-step runs lose nothing.
  - Units at step 502, where every run has the control's weights: codec G2 / recorder gg = 1.0000 (B), 1.0002 (E),
    0.9999 (S), 0.9994 (SB); M2 / mm = 1.0000.
  - Uphill over 502–510 equal to 5566130's to 3–4 digits.
- **5733817 (control rerun).**
  - Loss at 501 exact; not bitwise after that: block gaps against 5566130 −0.0010 to +0.0004, largest single step
    −0.0045 at 608, +0.0005 at 700.
  - Recorder 501–700 complete (200 steps); the recorder's lag check raised nothing.
  - Uphill over 502–700 equal to 5566130's within 0.0003.
- **5733819 (damp rerun).** Loss at 501 exact; against 5708349 the block gaps agree within 0.0003, largest single
  step +0.0014 at 643; recorder 501–700 complete.

Skipped / nan iterations 0 in all three; the Triton import messages and rank 7's NCCL heartbeat trace after
`exiting program` are the usual shutdown noise.

All three: `nid006554` added to the excluded nodes after submission; listed in
`/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-28-review-holes/watchdog.jobs`.

## 3. Tables

Full output with all checks: `data/g0_tables.md` (`python3.11 -B scripts/g0_table.py --ctlrec 5733817 --damprec
5733819 --csv data/g0_blocks.csv`); the per-quantity tables below come from `scripts/g0_compact.py data/g0_blocks.csv`.
Sources:
- ctl: 5566130 for the gap and the uphill shares; its rerun 5733817 for |G|², cos and lags (block gaps against
  5566130 −0.0010 to +0.0004, uphill over 502–700 within 0.0003).
- B, E, S, SB: the original runs (codec CSV, monitor).
- damp: 5708349 for the gap; its rerun 5733819 for |G|², cos and lags.

Indicator blocks start at 502 (§1); the gap's first block is 501–520. Single runs: the seed spread of the gap (0.0008)
is the resolution; no Newey-West ± is given.

### 3.1 Dip against the change of each measure (501–600; measures pooled over 502–600, run − control)

| run | mean gap 501–600 | smallest 20-step block gap | \|G\|² run / ctl − 1 | Δcos(G_t, M_t−1) | Δlag-1 / Δlag-2 | Δuphill rank 1 / ≤ 1% / 1–2% / 2–5% | codec rms e_G |
|---|---|---|---|---|---|---|---|
| control (\|G\|² 0.03226, cos −0.465, lag-1 / lag-2 −0.782 / +0.591, uphill 0.993 / 0.998 / 0.999 / 0.998) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| B:1.4 + EF (5598743) | −0.0069 | −0.0085 (541–560) | −0.075 | +0.007 | not recorded | −0.000 / +0.001 / +0.001 / +0.002 | 0.270 |
| E:1.89 + EF (5690625) | −0.0110 | −0.0148 (521–540) | −0.128 | +0.021 | not recorded | −0.002 / +0.001 / +0.001 / +0.002 | 0.674 |
| `S` + EF (5707572) | +0.0010 | +0.0001 (521–540) | −0.361 | +0.699 | not recorded | −0.265 / −0.558 / −0.665 / −0.596 | 1.027 |
| `SB` + EF (5726057) | −0.0078 | −0.0099 (541–560) | −0.657 | +0.325 | not recorded | −0.067 / −0.056 / −0.054 / −0.061 | 0.988 |
| `damp:0.01:0` (5708349; measures from 5733819) | −0.0267 | −0.0300 (521–540) | −0.786 | +0.471 | +0.361 / −0.198 | no monitor | – |

rms e_G = sqrt(Σ eG2 / Σ G2) over 502–600: the error of the decoded average against the exact average (codec CSV).

Rank correlation (Spearman) of the dip size with the weakening of each measure, over the runs that have it: \|G\|²
fall +0.50 (n = 5; 0.00 over the four codec runs), Δcos −0.10 (n = 5), uphill drop −0.40 in each of the four top bins
(n = 4). Within each run over the ten blocks 501–700, Pearson r of the block gap with \|G\|² / ctl: B +0.62, E +0.80,
S −0.39, SB +0.34, damp +0.92; with Δcos: −0.37, −0.44, −0.74, −0.38, −0.62; with Δlag-1 (damp only): −0.56.

### 3.2 Per 20-step block, 501–700

**Paired gap, run − 5566130 (lm loss, block mean)**

| block | ctl | B | E | S | SB | damp |
|---|---|---|---|---|---|---|
| 501-520 | +0.0000 | -0.0047 | -0.0093 | +0.0002 | -0.0023 | -0.0243 |
| 521-540 | +0.0000 | -0.0076 | -0.0148 | +0.0001 | -0.0095 | -0.0300 |
| 541-560 | +0.0000 | -0.0085 | -0.0139 | +0.0005 | -0.0099 | -0.0293 |
| 561-580 | +0.0000 | -0.0073 | -0.0108 | +0.0015 | -0.0091 | -0.0265 |
| 581-600 | +0.0000 | -0.0063 | -0.0063 | +0.0024 | -0.0079 | -0.0232 |
| 601-620 | +0.0000 | -0.0050 | -0.0041 | +0.0024 | -0.0075 | -0.0207 |
| 621-640 | +0.0000 | -0.0053 | -0.0019 | +0.0023 | -0.0074 | -0.0184 |
| 641-660 | +0.0000 | -0.0036 | +0.0020 | +0.0034 | -0.0060 | -0.0150 |
| 661-680 | +0.0000 | -0.0033 | +0.0035 | +0.0035 | -0.0056 | -0.0123 |
| 681-700 | +0.0000 | -0.0018 | +0.0068 | +0.0043 | -0.0046 | -0.0092 |

**|G|² of the Muon part (mean per step)** (ctl: control rerun 5733817, recorder; codec runs: codec CSV; damp: rerun 5733819, recorder)

| block | ctl | B | E | S | SB | damp |
|---|---|---|---|---|---|---|
| 502-520 | 0.04032 | 0.03739 | 0.03395 | 0.05941 | 0.01365 | 0.00455 |
| 521-540 | 0.03629 | 0.03397 | 0.03078 | 0.01372 | 0.00932 | 0.00612 |
| 541-560 | 0.03268 | 0.02924 | 0.02745 | 0.01162 | 0.01121 | 0.00674 |
| 561-580 | 0.02773 | 0.02636 | 0.02388 | 0.01064 | 0.01077 | 0.00829 |
| 581-600 | 0.02468 | 0.02266 | 0.02482 | 0.00953 | 0.01056 | 0.00877 |
| 601-620 | 0.02190 | 0.02291 | 0.02127 | 0.00894 | 0.01010 | 0.00994 |
| 621-640 | 0.02189 | 0.01970 | 0.01984 | 0.00838 | 0.00941 | 0.00990 |
| 641-660 | 0.02044 | 0.01926 | 0.02046 | 0.00835 | 0.00934 | 0.01118 |
| 661-680 | 0.01895 | 0.01812 | 0.01747 | 0.00763 | 0.00846 | 0.01046 |
| 681-700 | 0.01678 | 0.01814 | 0.01847 | 0.00775 | 0.00803 | 0.01131 |

**|G|² run / control**

| block | B | E | S | SB | damp |
|---|---|---|---|---|---|
| 502-520 | 0.928 | 0.842 | 1.474 | 0.339 | 0.113 |
| 521-540 | 0.936 | 0.848 | 0.378 | 0.257 | 0.169 |
| 541-560 | 0.895 | 0.840 | 0.356 | 0.343 | 0.206 |
| 561-580 | 0.951 | 0.861 | 0.384 | 0.388 | 0.299 |
| 581-600 | 0.918 | 1.005 | 0.386 | 0.428 | 0.355 |
| 601-620 | 1.046 | 0.971 | 0.408 | 0.461 | 0.454 |
| 621-640 | 0.900 | 0.906 | 0.383 | 0.430 | 0.452 |
| 641-660 | 0.942 | 1.001 | 0.408 | 0.457 | 0.547 |
| 661-680 | 0.956 | 0.922 | 0.403 | 0.447 | 0.552 |
| 681-700 | 1.081 | 1.101 | 0.462 | 0.478 | 0.674 |

**cos(G_t, M_t−1)**

| block | ctl | B | E | S | SB | damp |
|---|---|---|---|---|---|---|
| 502-520 | -0.465 | -0.457 | -0.440 | +0.480 | -0.127 | -0.025 |
| 521-540 | -0.475 | -0.471 | -0.453 | -0.072 | -0.097 | +0.003 |
| 541-560 | -0.468 | -0.457 | -0.447 | -0.059 | -0.131 | +0.015 |
| 561-580 | -0.457 | -0.457 | -0.434 | -0.147 | -0.162 | +0.004 |
| 581-600 | -0.456 | -0.443 | -0.444 | -0.210 | -0.192 | +0.016 |
| 601-620 | -0.459 | -0.462 | -0.432 | -0.248 | -0.222 | +0.004 |
| 621-640 | -0.458 | -0.441 | -0.427 | -0.261 | -0.230 | +0.022 |
| 641-660 | -0.445 | -0.446 | -0.436 | -0.276 | -0.257 | -0.016 |
| 661-680 | -0.437 | -0.435 | -0.416 | -0.265 | -0.250 | +0.011 |
| 681-700 | -0.437 | -0.437 | -0.431 | -0.270 | -0.258 | +0.008 |

**Whole lag-1 cosine** (recorded only in the two reruns)

| block | ctl | damp |
|---|---|---|
| 502-520 | -0.778 | -0.103 |
| 521-540 | -0.795 | -0.424 |
| 541-560 | -0.780 | -0.440 |
| 561-580 | -0.779 | -0.506 |
| 581-600 | -0.773 | -0.518 |
| 601-620 | -0.790 | -0.556 |
| 621-640 | -0.786 | -0.507 |
| 641-660 | -0.789 | -0.609 |
| 661-680 | -0.764 | -0.563 |
| 681-700 | -0.742 | -0.576 |

**Whole lag-2 cosine**

| block | ctl | damp |
|---|---|---|
| 502-520 | +0.562 | +0.076 |
| 521-540 | +0.609 | +0.413 |
| 541-560 | +0.586 | +0.407 |
| 561-580 | +0.603 | +0.470 |
| 581-600 | +0.599 | +0.479 |
| 601-620 | +0.629 | +0.511 |
| 621-640 | +0.625 | +0.469 |
| 641-660 | +0.635 | +0.559 |
| 661-680 | +0.606 | +0.514 |
| 681-700 | +0.595 | +0.541 |

**Uphill share, bin rank 1** (monitor; none in the damp runs)

| block | ctl | B | E | S | SB |
|---|---|---|---|---|---|
| 502-520 | 0.994 | 0.994 | 0.992 | 0.649 | 0.907 |
| 521-540 | 0.992 | 0.993 | 0.990 | 0.702 | 0.923 |
| 541-560 | 0.992 | 0.991 | 0.992 | 0.757 | 0.933 |
| 561-580 | 0.995 | 0.993 | 0.992 | 0.772 | 0.930 |
| 581-600 | 0.995 | 0.994 | 0.992 | 0.757 | 0.939 |
| 601-620 | 0.995 | 0.996 | 0.993 | 0.762 | 0.937 |
| 621-640 | 0.996 | 0.997 | 0.996 | 0.740 | 0.942 |
| 641-660 | 0.998 | 0.997 | 0.995 | 0.772 | 0.943 |
| 661-680 | 0.996 | 0.998 | 0.998 | 0.702 | 0.940 |
| 681-700 | 0.997 | 0.998 | 0.998 | 0.714 | 0.930 |

**Uphill share, bin to 1%**

| block | ctl | B | E | S | SB |
|---|---|---|---|---|---|
| 502-520 | 0.997 | 0.999 | 0.998 | 0.504 | 0.916 |
| 521-540 | 0.998 | 0.999 | 0.999 | 0.393 | 0.940 |
| 541-560 | 0.998 | 0.999 | 0.998 | 0.435 | 0.944 |
| 561-580 | 0.998 | 0.999 | 0.999 | 0.437 | 0.951 |
| 581-600 | 0.998 | 0.999 | 1.000 | 0.435 | 0.956 |
| 601-620 | 0.999 | 0.999 | 0.999 | 0.452 | 0.955 |
| 621-640 | 0.999 | 0.999 | 0.999 | 0.447 | 0.950 |
| 641-660 | 0.998 | 1.000 | 0.999 | 0.482 | 0.955 |
| 661-680 | 0.998 | 0.999 | 0.999 | 0.431 | 0.948 |
| 681-700 | 0.998 | 0.999 | 0.999 | 0.443 | 0.940 |

**Uphill share, bin 1-2%**

| block | ctl | B | E | S | SB |
|---|---|---|---|---|---|
| 502-520 | 0.999 | 1.000 | 1.000 | 0.416 | 0.927 |
| 521-540 | 0.999 | 1.000 | 1.000 | 0.283 | 0.934 |
| 541-560 | 0.999 | 1.000 | 1.000 | 0.311 | 0.950 |
| 561-580 | 0.998 | 1.000 | 1.000 | 0.336 | 0.955 |
| 581-600 | 0.998 | 1.000 | 1.000 | 0.327 | 0.959 |
| 601-620 | 0.998 | 1.000 | 1.000 | 0.348 | 0.963 |
| 621-640 | 0.998 | 1.000 | 1.000 | 0.340 | 0.958 |
| 641-660 | 0.997 | 1.000 | 1.000 | 0.358 | 0.966 |
| 661-680 | 0.997 | 1.000 | 1.000 | 0.323 | 0.954 |
| 681-700 | 0.997 | 1.000 | 1.000 | 0.336 | 0.958 |

**Uphill share, bin 2-5%**

| block | ctl | B | E | S | SB |
|---|---|---|---|---|---|
| 502-520 | 0.998 | 1.000 | 1.000 | 0.490 | 0.921 |
| 521-540 | 0.998 | 1.000 | 1.000 | 0.340 | 0.923 |
| 541-560 | 0.998 | 1.000 | 1.000 | 0.384 | 0.940 |
| 561-580 | 0.998 | 1.000 | 1.000 | 0.401 | 0.948 |
| 581-600 | 0.997 | 1.000 | 1.000 | 0.401 | 0.952 |
| 601-620 | 0.997 | 1.000 | 1.000 | 0.417 | 0.953 |
| 621-640 | 0.997 | 1.000 | 1.000 | 0.422 | 0.949 |
| 641-660 | 0.997 | 1.000 | 1.000 | 0.436 | 0.954 |
| 661-680 | 0.997 | 1.000 | 1.000 | 0.413 | 0.944 |
| 681-700 | 0.997 | 1.000 | 1.000 | 0.423 | 0.949 |

Reading the momentum cosine. cos(G_t, M_{t−1}) = Σ_k (1 − β) β^{k−1} ⟨G_t, G_{t−k}⟩ / (|G_t| |M_{t−1}|), the
momentum-weighted sum of all lag cosines (about 20 steps at β = 0.95). It moves toward 0 when the alternation weakens
and also when a persistent component grows. In the top-1% removal it stays at ≈ 0 for all 200 steps while lag-1
recovers from −0.10 to −0.58: the gradient along the top directions, where no step is taken, does not alternate and
builds up in the momentum. For that run lag-1 and |G|² are the cleaner measures. In S the first block's +0.48 is a
transient: at 506–512 |G|² rises to 0.19 (about 5× the control) with cos ≈ +0.9 per step, i.e. no overshoot and a
drift along the momentum; from 521 on S sits at cos −0.06 to −0.28 with |G|² about 0.4 × the control.

## 4. The top-1% removal

5708349 replaced the monitor by `damp:0.01:0` and had no recorder and no codec CSV, so on its own it gives the loss
only. Its gap: −0.0243, −0.0300, −0.0293, −0.0265, −0.0232 per 20-step block over 501–600, rising to −0.0092 at
681–700. That is the deepest dip of the five runs.

Rerun 5733819 (same setting, recorder added, 501 → 700) reproduces it: 501 exact, block gaps equal to 5708349's
within 0.0003, largest single-step difference +0.0014 at 643. Its measures are therefore those of a trajectory
within run-to-run noise of 5708349's:
- |G|² 0.11 × the control in 502–520, rising to 0.67 × by 681–700 (−79% over 502–600);
- lag-1 −0.10 in 502–520 (control −0.78), then −0.42 to −0.61; lag-2 +0.08, then +0.41 to +0.56;
- the gap closes as |G|² and lag-1 recover (r = +0.92 and −0.56 over the ten blocks).

So removing the step along the top 1% weakens the alternation of the whole gradient strongly at once, and the loss
is lowest while it is weakest.

What cannot be said for it:
- uphill shares per bin: neither run has the monitor, because `damp` replaces it. Along the removed directions no
  step is taken, so the monitor's uphill share there would not be the same quantity anyway;
- whether 5708349's own trajectory had exactly these values: the rerun is not bitwise equal (§2), only equal to
  0.0003 per block in the gap;
- the momentum cosine is not a clean oscillation measure for this run (§3.2).

## 5. What could not be measured

- **Lag-1 / lag-2 of B, E, S, SB.** Not on disk, and the brief's rerun with `GRADSTAT=norms GRADSTAT_LAGS=1,2`
  cannot be launched: launch.sh refuses `XDC_CODEC` with `GRADSTAT`, because the two patch sets patch the same lines.
  Two ways to get them, both code changes, so a separate brief:
  1. add ⟨G_t, G_{t−1}⟩ and ⟨G_t, G_{t−2}⟩ of the exact average to the codec diagnostics. The codec already
     all-reduces the exact gradient for `eG2` / `G2`; this needs two kept copies per coded matrix, about 2 × 4 B ×
     518 M values over the 4 ranks of an instance, about 1 GB per rank;
  2. or make xdc-gradstat's norm hook run beside the codec.

  Then 200-step reruns of B and SB (≈ 1.1 node-h each, measured here) would answer the lag part. The momentum cosine
  measured here is the momentum-weighted sum of the same lag cosines; it cannot separate lag-1 from lag-2.
- **Uphill shares of the top-1% removal** (§4).
- **The per-bin split of |G|²** (the hop at the top against the bulk): neither the codec CSV nor the norm recorder
  splits |G|² by rank bin. The "smaller hop" in B and E is inferred from the total |G|² at an unchanged uphill share
  and momentum cosine.
- **The codec reruns' "losses equal to the original run's" check** of the brief: there were no codec reruns. For the
  reruns made, see the table in §2. Runs from the same checkpoint are not bitwise reproducible. B's own rerun pair
  5593872 / 5598743 differs from step 502 on, and so do 5733817 against 5566130 and 5733819 against 5708349.


## Lag terms of the codec runs (12-29)

**The runs.** Reruns with `XDC_CODEC_LAGS=1`: B:1.4 + EF 5740094 and `SB` + EF 5740095, steps 501–700 from 5566130's step 500. Each writes the CSV `xdc_g_r<rank>.csv` with G2 = |G_t|², gg1 = ⟨G_t, G_t−1⟩ and gg2 = ⟨G_t, G_t−2⟩.
- **What G is.** The exact (uncoded) gradient sum at the codec run's own weights. That is the quantity the recorder measures for the control; it is not the applied, decoded gradient.
- **How the cosines are pooled:** the same way as the recorder's, sum ⟨G_t, G_t−k⟩ / sqrt(sum |G_t|² · sum |G_t−k|²) over instance 0, all ranks and kinds.
- **Control values:** from 5733817's recorder through `seed_table.lag_block`.
- **Windows:** they start at 503, so both lags have their predecessors in both sources. The gaps are over the full window from 501.
- **Source:** generated by `scripts/g_round1.py` (function `g0_lags`) into `data/g0_lags.md`.

**Checks.** Both runs are exact at 501, with skipped / nan 0, mismatch rows 0 of 4,960, tracebacks 0 and key count 0. Their gaps against 5566130 equal the originals' within 0.0002 (501–600 / 601–700): B −0.0069 / −0.0040 against −0.0069 / −0.0038; `SB` −0.0077 / −0.0063 against −0.0078 / −0.0062.

| steps | control lag-1 / lag-2 | control |G|^2 (mean/step) | B gap | B lag-1 / lag-2 | B |G|^2 / ctl | SB gap | SB lag-1 / lag-2 | SB |G|^2 / ctl |
|---|---|---|---|---|---|---|---|---|
| 503-600 | -0.782 / +0.591 | 0.03218 | -0.0069 | -0.778 / +0.585 | 0.921 | -0.0077 | -0.041 / -0.016 | 0.341 |
| 601-700 | -0.776 / +0.619 | 0.01999 | -0.0040 | -0.771 / +0.600 | 0.978 | -0.0063 | -0.249 / -0.031 | 0.443 |
| 503-520 | -0.777 / +0.562 | 0.04036 | -0.0047 | -0.772 / +0.551 | 0.923 | -0.0023 | +0.427 / -0.002 | 0.301 |
| 521-540 | -0.795 / +0.609 | 0.03629 | -0.0076 | -0.793 / +0.608 | 0.932 | -0.0094 | -0.108 / +0.051 | 0.271 |
| 541-560 | -0.780 / +0.586 | 0.03268 | -0.0084 | -0.773 / +0.580 | 0.898 | -0.0099 | -0.149 / -0.047 | 0.348 |
| 561-580 | -0.779 / +0.603 | 0.02773 | -0.0075 | -0.774 / +0.588 | 0.924 | -0.0093 | -0.182 / -0.013 | 0.376 |
| 581-600 | -0.773 / +0.599 | 0.02468 | -0.0062 | -0.774 / +0.601 | 0.933 | -0.0077 | -0.232 / -0.056 | 0.454 |
| 601-620 | -0.790 / +0.629 | 0.02190 | -0.0059 | -0.775 / +0.591 | 1.003 | -0.0076 | -0.218 / -0.043 | 0.440 |
| 621-640 | -0.786 / +0.625 | 0.02189 | -0.0049 | -0.780 / +0.613 | 0.947 | -0.0074 | -0.239 / -0.040 | 0.430 |
| 641-660 | -0.789 / +0.635 | 0.02044 | -0.0035 | -0.763 / +0.588 | 0.979 | -0.0059 | -0.253 / -0.057 | 0.468 |
| 661-680 | -0.764 / +0.606 | 0.01895 | -0.0032 | -0.765 / +0.603 | 0.928 | -0.0058 | -0.240 / -0.013 | 0.401 |
| 681-700 | -0.742 / +0.595 | 0.01678 | -0.0026 | -0.768 / +0.605 | 1.041 | -0.0047 | -0.301 / +0.010 | 0.480 |

**B: only a smaller gradient norm.** B's dip (−0.0069 at 501–600) comes with an unchanged oscillation:
- lag-1 / lag-2 are −0.778 / +0.585 against the control's −0.782 / +0.591 over 503–600. Lag-1 is within 0.03 of the control's in every 20-step block.
- |G|² is 0.92 of the control's.

**`SB`: both a weaker anticorrelation and a smaller norm.** `SB`'s dip (−0.0077) comes with the hopping nearly gone:
- lag-1 −0.041 and lag-2 −0.016 over 503–600, against the control's −0.782 / +0.591.
- By block, lag-1 is +0.43 at 503–520, then −0.11 to −0.30, and −0.25 over 601–700.
- |G|² is 0.34 of the control's (0.44 over 601–700).

**What it shows:** two codecs reach a similar dip with very different gradient dynamics. B keeps the control's lag-1 anticorrelation; `SB` almost removes it.

**What it does not show:**
- What causes the dip. These are two runs on one seed.
- The lag cosines of the applied, decoded gradient. Those are not logged.
- The lags of `S` and E. They were not rerun.

