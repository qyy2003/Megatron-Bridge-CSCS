# Brief G5a controls and G5c: runs from initialization (worker record, 2026-12-28)

Brief: `analysis/2026-12-24-paper-program/README.md`, Brief G (common rules, G5a, G5c). Launcher:
`scripts/launch_g5.sh <name>[-smoke]` (from anywhere; `-smoke` = steps 1-15 on debug, `checkpoint.save=null`, own run
name `<run>-smoke`). Work files (dry runs, diffs, helper): `/users/yqin/g5-work/`. Nothing committed; WORKLOG rows handed
to the lead.

Common: 0.8B, 2 nodes, two datacenters, `OPTIMIZER=muon-zero1 GLOBAL_DP=2 MBS=2 MAX_STEPS=1000 EVAL_INTERVAL=500`,
`MUON_SPECTRAL=adapt:0:1`, `SBATCH_NO_REQUEUE=1 MAX_RESUBMITS=0`, `dist.distributed_timeout_minutes=90`, seed 0 (no
`rng.seed` override, as 5566130). Every job pinned with `SRC_SNAPSHOT`; nid006554 added to `ExcNodeList` after each
submission (`scontrol update`, checked); every job in `analysis-out/2026-12-28-review-holes/watchdog.jobs` (no gapstop).
The launcher refuses to submit into a run directory where a job has run (`logs/sbatch-*.sh` there).

## Peak learning rate (G5a)

Set by `optimizer.lr` (launch.sh `LR=`; recipe value 3e-4, 5566130's config print `lr: 0.0003`). Unchanged: `min_lr`
3e-5, `lr_decay_style` cosine, `lr_decay_iters` 95,368 (= `lr_decay_steps` 244,142,080 samples), `lr_warmup_iters` 100
(= `lr_warmup_steps` 256,000 samples = 500 steps at GBS 512), `lr_warmup_init` 0. So the LR is exactly LR / 3e-4 times
5566130's in warmup (1-500); after it the cosine has moved by 2.7e-6 of (peak - min) at step 1,000, i.e. the LR is
peak - 3.3e-10 (1.5e-4) / - 1.5e-9 (6e-4) at step 1,000. min_lr is 20% / 5% of the peak instead of 10% (no effect
before step 1,000).

## Jobs

| job | entry (launch line `launch_g5.sh <entry>`) | snapshot | pair | limit | state |
|---|---|---|---|---|---|
| 5734154 | `lr1.5e-4-smoke` | src-8f8a7c7111ae | 5566130 | debug 2 x 0:30 | COMPLETED 8:31 (submitted 10:58), passed (below) |
| 5735456 | `lr1.5e-4`: peak 1.5e-4, 1 -> 1,000, `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8`, ckpt 500 / 1,000 | src-8f8a7c7111ae | 5566130 | 2 x 3:30 | submitted 14:50 after the smoke passed |
| 5735457 | `lr6e-4`: peak 6e-4, otherwise as 5735456 | src-8f8a7c7111ae | 5566130 | 2 x 3:30 | submitted 14:50 |
| 5735461 | `SB-scratch-smoke` | src-24fb4ec5fecd | 5566130 | debug 2 x 0:30 | COMPLETED 8:21 (submitted 14:50, ran 16:06), passed (below) |
| 5735929 | `SB-scratch`: `XDC_CODEC=SB XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5` from step 1, ckpt 1,000 | src-24fb4ec5fecd | 5566130 | 2 x 3:30 | submitted 16:16 after the smoke passed |
| 5735930 | `B-scratch`: `XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5` from step 1, ckpt 1,000 | src-24fb4ec5fecd | 5566130 | 2 x 4:00 | submitted 16:16 (same smoke: same code path from step 1) |

Run directories (new; `runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-` +):
`gnorms-gdp2-max1000-ppmon-lr1.5e-4`, `gnorms-gdp2-max1000-ppmon-lr6e-4`, `xdcSBef-gdp2-max1000-ppmon-scratch`,
`xdcB1.4ef-gdp2-max1000-ppmon-scratch` (smokes: `-smoke` appended). None of 5566130 (`gdp2-max1000-ppmon`), the seed
controls (`gnorms-...-ppmon-seed<s>`), 5726057 (`xdcSBef-...-ppmon-from500`) or 5598743 (`xdcB1.4ef-...-from500-rerun`)
can be written: checkpoint save / load, tensorboard, monitor, recorder and codec CSV paths in the scripts all point to
the new directories; the codec runs have no `checkpoint.load` of another run.

Walltimes: controls as 5708350 (2:27 for the same 1,000 steps with recorder, + 15 min exit margin); SB 9.09 s/step
in 5726057 -> ~2:45 with start-up, two evaluations, a save and the accounting, + 15; B 10.2 s/step in 5598743 -> ~3:10,
+ 15.

## Script diffs (`SUBMIT=0`; TRAIN_ARGS compared token by token; job body identical in all)

- `lr1.5e-4` / `lr6e-4` vs 5708350 (seed-4321 control, same snapshot, same recorder): names and paths (job name,
  `SCRIPT_PATH`, `EXP_NAME`, `RUN_DIR`, monitor log dir, tensorboard, checkpoint save / load, gradnorms dir), the
  time stamp, **`+ optimizer.lr=1.5e-4` / `6e-4`**, **`- rng.seed=4321`** (seed 0 as 5566130). Nothing else
  (partition normal, 3:30, 2 nodes, `PATCHES=muon-zero1,muon-spectral,xdc-gradstat`, train_iters 1,000, save 500, exit
  195 min, eval 500 x 16, MAX_RESUBMITS 0). The submitted scripts `logs/<job>-5735456/7.sbatch` have the same diff; the submitted 5735929 / 5735930 scripts equal the 10:57 dry runs except the time stamp.
- `SB-scratch` vs 5726057: names and paths, time stamp, `--time` 2:30 -> 3:30 (`exit_duration_in_mins` 135 -> 195),
  `WORKDIR` / log paths (5726057 ran from the F2 worktree) and `SRC` src-be7f6f520a42 -> src-24fb4ec5fecd (also in the
  `--profile` path), `checkpoint.save_interval` 500 -> 1000, **removed `checkpoint.load=<5566130>/checkpoints
  checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true`** (the start), **`+ --xdc-codec-bins-every 5`**.
- `B-scratch` vs 5598743: the same kinds of lines: `--time` 3:00 -> 4:00 (exit 165 -> 225), `SRC` src-71c408435ef1 ->
  src-24fb4ec5fecd, save interval 500 -> 1000, the three load lines removed, `+ --xdc-codec-bins-every 5`.
- smokes vs their full runs: partition debug, 0:30, exit 15 min, `+ checkpoint.save=null train.exit_interval=15`, names.
- The 14:50 re-runs of `SUBMIT=0` for the codec entries equal the 10:57 dry runs except the time stamp (launch.sh is
  being edited by another worker).

W&B key count 0 in all eight generated scripts, the submitted copies and the smoke logs.

## Smokes

**5734154 (`lr1.5e-4-smoke`)**: COMPLETED 8:31, srun 0, no traceback. Against 5566130 steps 1-15: lm / mtp loss and
grad norm equal at step 1 (12.61837 / 12.61828 / 2.372) and step 2; `run_table.py`: gap at 1 +0.000000 (exact),
skipped 0, nan 0. Learning rate 3.000000E-07 x step, ratio to 5566130's 0.500000000 at all 15 steps. Recorder: 8 rank
files `logs/gradnorms/norms_r00<k>_s0000001.npz` with 10 steps (flush every 10; the 15-step stop skips the last flush,
as known). Monitor: `logs/spectral_adapt/adapt_r000..007.csv`, steps 1-15. Key count 0 (log, script).

**5735461 (`SB-scratch-smoke`)**: COMPLETED 8:21, srun 0, no traceback, key count 0 (log, script). `run_table.py`: gap at
1 +0.000000 (exact), skipped 0, nan 0, mismatch rows 0 of 372, 1.000 bits/value, 14 coded steps, e_O(shadow) rms 0.499.
lm / mtp loss equal to 5566130's to every printed digit at steps 1 **and 2** (step 1 is the exact warm-up exchange, so
the weights of step 2 are the control's), learning rate equal at all steps. **Steps 3-15 are not within the repeat
difference**: lm gap +0.00004 (3), +0.00037 (4), +0.0012 (5), +0.0049 (8), +0.0098 (10), +0.0147 (12), +0.0220 (15),
growing every step. This is the codec, not noise: from initialization SB's update error is e_O(shadow) 0.64 / 0.62
at steps 2 / 3 (the head of N* is still forming, below), and by step 15 the run has made 0.198 of the control's 0.220
loss decrease. Codec step 2 line: e_A 0.67, e_G 0.69, d_noise 0.63. `xdc_nb` CSV (first in-loop run of it): 8 rank
files, 1,488 rows at steps 2, 7, 12, no nan. e_head (top 1% of N*) / head energy share / error of the other bins:
0.713 / 0.222 / 0.562 (step 2), 0.657 / 0.381 / 0.391 (7), 0.566 / 0.522 / 0.351 (12).

## "Stable head" of the codec's basis (G5c)

What the codec records per step (`xdc_r<rank>.csv`): bits, |eA|, |eG|, update error against the shadow, |dM|, bias,
one-step error every 5, mismatch flags, times; all summed over the rank bins, so nothing per bin and nothing about the
basis itself. Per bin only the accounting: `xdc_bins` (B only: bits, entropy, signal energy per bin of the codec's own
basis, noise / cap shares) and, since G_code part 3, `xdc_nb` (B, S, SB, X: per rank bin of the basis of the shadow
N*, i.e. the exact Muon input, |dN_b|^2 = |fwd(N_hat - N*)|^2, |N_b|^2, |dg_b|^2, |g_b|^2). `XDC_CODEC_RC_EVERY`
(arithmetic coder, B only) says nothing about the basis. Switched on: `XDC_CODEC_BINS_EVERY=5` (rows at coded steps
0, 5, 10, ... = steps 2, 7, 12, ..., 997), the only per-bin record SB has; B gets `xdc_bins` on the same steps.

Proposed quantity: the head error of the coded Muon input in N*'s top 1% (bins "rank 1" and "to 1%"),
e_head(t) = sqrt(sum_kinds sum_{b=0,1} dN2 / sum N2). While the codec's basis (from the previous step's decoded
momentum and gradient) misses N*'s head, N*'s head coefficients fall into coarse codec bins (SB: one scale per bin; B:
the bulk bins' step) and e_head is large; once the codec's head is N*'s head, e_head drops to its late level.
"Stable head" = the first sampled step from which e_head stays below 1.25 x its median over 502-997 at every later
sampled step; reported with the head energy share sum N2_{0,1} / sum N2 (how concentrated N* is) and, for B, the
head bins' signal share in the codec's own basis (`xdc_bins` sig2). It is a proxy (dN also carries the momentum
error of earlier steps), not a basis overlap; an overlap would need new code.

Cost: a CSV step takes +1.2 s (steps 7 / 12: 10.27 / 10.26 s against 9.04 s for the other steps 3-15 of the smoke;
step 2 10.35 s), i.e. +0.24 s per step on average at K = 5 (2.7% of SB's step; about 4 min and 0.13 node-h per
1,000-step run). B's CSV steps also write `xdc_bins` (+1.2 s per CSV step measured in 2026-12-24's 5708393 / 5710663),
not yet measured together with `xdc_nb`; B's 4:00 limit leaves ~45 min beyond the ~3:00 expected.

## WORKLOG rows (for the lead)

| G5a/G5c launcher and smokes (`analysis/2026-12-28-review-holes/scripts/launch_g5.sh`, record `G5_scratch.md`): peak rate = `optimizer.lr` (LR=), min_lr 3e-5 / cosine / warmup 256,000 samples unchanged; dry runs diffed against 5708350 / 5726057 / 5598743, key 0. Smoke `lr1.5e-4-smoke` (src-8f8a7c7111ae): step 1 = 5566130 exactly, LR ratio 0.5000 at steps 1-15, recorder + monitor files written, skipped / nan 0. Smoke `SB-scratch-smoke` (src-24fb4ec5fecd, `XDC_CODEC_BINS_EVERY=5`): steps 1-2 = 5566130 exactly, mismatch 0 / 372, gap grows to +0.022 at step 15 (codec from initialization, not noise), xdc_nb rows OK, +1.2 s per CSV step | 5734154, 5735461 | passed |
| G5a controls from scratch, 1 -> 1,000, peak LR 1.5e-4 / 6e-4, monitor + `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8`, ckpt 500 / 1,000 (`launch_g5.sh lr1.5e-4` / `lr6e-4`, src-8f8a7c7111ae, 2 x 3:30), pair 5566130 | 5735456, 5735457 | submitted 14:50 |
| G5c `SB` + EF and B:1.4 + EF from step 1, 1 -> 1,000, `XDC_CODEC_BINS_EVERY=5` (xdc_nb for the stable-head step), ckpt 1,000 (`launch_g5.sh SB-scratch` / `B-scratch`, src-24fb4ec5fecd, 2 x 3:30 / 2 x 4:00), pair 5566130 | 5735929, 5735930 | submitted 16:16 |

## G5a from step 500 of each control (2026-12-29)

Entries `lr<rate>-NT0.05 | -NL0.05 | -headlag1 | -lag1` (rate 1.5e-4 / 6e-4): 501 -> 1,000 from the control's
`iter_0000500` (5735456 / 5735457; complete at 09:59 / before 10:12: tracker 500, `.metadata`, 8.2 GB as 5566130's,
"successfully saved" in the log; the launcher refuses before that), `LR` = the control's, checkpoint at 1,000, no
recorder (refused with a codec). All on src-24fb4ec5fecd (it has schemes N and X). 2 nodes, 2 x 1:50 (round-1 runs of
this kind 1:24-1:27: 5707434 / 5707437 / 5734157 / 5734158; + 15 min exit margin + ~9 min).
Diffs vs the 3e-4 runs (N: 5707434 / 5707437; X: 5734157 / 5734158): names and paths, `--time` 2:30 -> 1:50 (exit 135 ->
95 min), `+ optimizer.lr=<rate>`, `checkpoint.load` = the rate's control; N also `SRC` src-5a34f5648819 -> src-24fb4ec5fecd.
Smoke vs full: debug, 0:30, exit 15, `+ checkpoint.save=null train.exit_interval=515`. Key count 0 in all scripts and the
smoke log; launch.sh md5 unchanged between the dry runs and the submissions.

| job | entry | pair | limit | state |
|---|---|---|---|---|
| 5743874 | `lr1.5e-4-headlag1-smoke` (501-515) | 5735456 | debug 2 x 0:30 | COMPLETED 8:26, passed |
| 5744063 / 5744064 | `lr1.5e-4-NT0.05` / `lr1.5e-4-NL0.05` | 5735456 | 2 x 1:50 | submitted 10:12 |
| 5744065 / 5744068 | `lr1.5e-4-headlag1` / `lr1.5e-4-lag1` | 5735456 | 2 x 1:50 | submitted 10:12 |
| 5744070 / 5744071 | `lr6e-4-NT0.05` / `lr6e-4-NL0.05` | 5735457 | 2 x 1:50 | submitted 10:12 |
| 5744072 / 5744073 | `lr6e-4-headlag1` / `lr6e-4-lag1` | 5735457 | 2 x 1:50 | submitted 10:12 |

Smoke 5743874 (against the running control's log): step 501 lm 3.221148 = 5735456's (mtp equal too; `run_table.py
--ctl`: gap +0.000000 exact), learning rate equal at all 15 steps (1.500000E-04), skipped / nan 0, mismatch rows 0 of
372, bits 0.000 and e_A 0.0000 on all 14 coded steps (e_G 0.34-2.08: the late head), no traceback. Gap 502 -0.00002,
then +0.018 (503), +0.067 (505), +0.077 (509), +0.082 (515): the head one step late costs at 1.5e-4 within 10 steps.

## G5a controls (2026-12-29)

Controls 5735456 (peak 1.5e-4) and 5735457 (6e-4) against 5566130 (3e-4; lag cosines from 5553596, the same command
without the monitor, same seed and batches, as in brief A2). Tables: `data/g5a_controls_loss.md` (checks, loss,
validation; `scripts/g5a_ctl.py`), `data/g5a_controls_lags.md` (per 100 steps: lags, flip, fronts; A2's
`seed_table.py controls`, with the seed controls 5708350 / 5708354), `data/g5a_controls_win20.md` (per 20 steps).

**Checks (both pass).** 1,000 steps, skipped 0, nan 0, tracebacks 0, srun 0, "training complete"; key count 0 (log,
script, run copy). LR / 5566130's = 0.5 / 2 at every step (printed values exactly half / double in 1-500; after
warmup within 1e-6 relative, as the unchanged min_lr 3e-5 implies: 1.499997E-04 / 5.999985E-04 at 1,000). Expected
equal to 5566130: the loss at step 1 (initial weights) and step 2 (after a step of 3e-7 / 1.2e-6 instead of 6e-7, below
the printed digits): lm and mtp equal at steps 1 and 2 in both, different from step 3 on (expected). Checkpoints 500 and
1,000: 8 distcp files + `.metadata`, 8.2 GB each, tracker 1000. Recorder 800 files (8 ranks, steps 1-1,000), monitor
logs to step 1,000.

**Loss** (mean per 100 steps; difference to 3e-4; validation same train_iters and evaluation history, so comparable):

| steps | 1.5e-4 | 3e-4 | 6e-4 | 1.5e-4 - 3e-4 | 6e-4 - 3e-4 |
|---|---|---|---|---|---|
| 1-100 | 10.7325 | 9.8955 | 9.0071 | +0.8370 | -0.8885 |
| 201-300 | 4.8517 | 4.2021 | 3.7277 | +0.6496 | -0.4744 |
| 401-500 | 3.3525 | 3.0266 | 2.8313 | +0.3260 | -0.1953 |
| 601-700 | 2.8484 | 2.6518 | 2.5470 | +0.1966 | -0.1048 |
| 801-900 | 2.6305 | 2.4864 | 2.4154 | +0.1441 | -0.0710 |
| 901-1000 | 2.5588 | 2.4305 | 2.3692 | +0.1283 | -0.0613 |
| validation 500 | 3.1885 | 2.9114 | 2.7539 | +0.2771 | -0.1575 |
| validation 1,000 | 2.5531 | 2.4311 | 2.3727 | +0.1220 | -0.0584 |

(all ten windows in the data file; the lead's numbers reproduce to the digit.) Scale: no seed spread from step 1 exists
at other rates; at 3e-4 the seed controls differ from 5566130 by at most 0.012 per 100-step window before 500, 0.005
after, 0.004 in validation. The rate effects are 12-80 x that in every window. 6e-4 is ahead of 3e-4 in all ten windows
and at both validations; the gap shrinks by a factor 0.84-0.86 per 100 steps over 701-1,000. 1.5e-4 at 901-1,000 (2.559)
is where 3e-4 was at 701-800 (2.555).

**Lags, flip, fronts** (lag-1 / lag-2 whole-gradient cosines; flip = first step >= 21 with whole lag-1 < 0, raw / 5-step
centred / first of 10 negative 5-step values in a row, `seed_table.flip`; front = deepest bin down to which every bin
has uphill share >= 0.9 in the 20 steps ending at the step):

| | 1.5e-4 | 3e-4 (seeds 4321 / 8765) | 6e-4 |
|---|---|---|---|
| flip raw / 5-step / 10-in-a-row | 82 / 81 / 81 | 57 / 57 / 57 (55 / 55 / 55; 58 / 57 / 57) | 40 / 39 / 39 |
| lag-1 / lag-2, 21-40 | +0.515 / +0.505 | +0.757 / +0.741 | +0.787 / +0.758 |
| 41-60 | +0.871 / +0.863 | +0.554 / +0.761 | -0.778 / +0.696 |
| 61-80 | +0.695 / +0.739 | -0.827 / +0.793 | -0.712 / +0.595 |
| 81-100 | -0.779 / +0.823 | -0.786 / +0.691 | -0.658 / +0.626 |
| 101-200 | -0.793 / +0.767 | -0.743 / +0.655 (-0.749 / +0.654; -0.751 / +0.647) | -0.759 / +0.500 |
| 201-300 | -0.826 / +0.630 | -0.789 / +0.543 (-0.793 / +0.547; -0.781 / +0.541) | -0.765 / +0.486 |
| 401-500 | -0.841 / +0.629 | -0.793 / +0.561 (-0.806 / +0.580; -0.790 / +0.551) | -0.809 / +0.580 |
| 901-1000 | -0.823 / +0.712 | -0.796 / +0.680 (-0.815 / +0.702; -0.696 / +0.597) | -0.819 / +0.705 |
| front at 100 / 200 / 300 / 400 / 500 / 600 | none / none / 10% / 25% / 25% / 50% | rank 1 / 10% / 25% / 50% / 50% / 50% (seeds the same) | 2% / 25% / 50% / 50% / 50% / 50% |

- **Expectation "the flip comes later at 1.5e-4" holds** (81 against 57; seed range at 3e-4 55-58), and it is earlier
  at 6e-4 (39). The sign change is abrupt at every rate (lag-1 from about +0.7 to -0.8 within one 20-step block).
- **The flip follows the cumulative learning rate**, not the rate, the loss or the step: sum of the LR over steps 1..flip
  = 9.96e-4 (1.5e-4, step 81), 9.92e-4 (3e-4, 57; seeds 9.2e-4-1.03e-3), 9.36e-4 (6e-4, 39). In linear warmup that is
  flip ~ peak^(-1/2): 81 / 57 = 1.42, 57 / 39 = 1.46 (sqrt 2 = 1.41). Not the loss level (lm 8.90 / 9.11 / 9.53 at the
  flip), not the LR (2.4e-5 / 3.4e-5 / 4.7e-5). Reading: Muon's step has a fixed spectral size per unit of LR, so the
  cumulative LR is the path length the weights have moved; the hop starts after about the same path at every rate.
- The front deepens later at 1.5e-4 and earlier at 6e-4; at 100-step resolution the 50% front is reached in the same
  cumulative-LR interval (0.036-0.046) at all three rates (consistent, not resolved). From step 600 the fronts are equal
  (50%), and lag-1 / lag-2 over 501-1,000 lie within the 3e-4 seed range, except lag-2 in 101-300, which is lower the
  higher the rate (0.50 / 0.65 / 0.77 in 101-200; seeds 0.647-0.655).
- **Top-1% energy share: not measured.** The controls' records have no spectral energy: the monitor CSV has per-bin
  slopes and uphill counts, the norm recorder whole-matrix |G|^2 and lag terms. The pending eight runs do not record it
  either (no `XDC_CODEC_BINS_EVERY`; `xdc_nb` would give |N_b|^2 per bin of N*'s basis at +0.24 s/step). So the
  second half of the expectation ("top-1% share lower at 1.5e-4") is open.

**Unexplained / open.** (1) Is 3e-4 the tuned rate at this horizon? At 1,000 steps 6e-4 is ahead by 0.061 (train) /
0.058 (validation), still in every window; the shrinking gap says nothing about whether 3e-4 overtakes later (no run
past 1,000 at 6e-4). (2) Why the flip is set by the path length (cumulative LR) and the 50% front only roughly so. (3)
The top-1% share (above). The eight pending runs (from each control's step 500) add: L / T (N:L:0.05 against
N:T:0.05) per rate, the brief's "L / T >= 3 at both rates", and head-late / bulk-late gaps per rate (the timing rule at
half and double the rate), each paired with its own control.

## G5c from step 1 (2026-12-29)

`SB` + EF 5735929 (09:08-11:58, 2:49:27) and B:1.4 + EF 5735930 (10:36-13:33, 2:56:35), both from step 1 with
`XDC_CODEC_BINS_EVERY=5`, against 5566130. Tables: `data/g5c_tables.md` (`scripts/g5c_table.py`, `scripts/g5c_g2.py`),
`data/g5c_run_table.md` (`run_table.py`, also the from-500 runs 5726057 / 5598743).

**Checks (both pass).** 1,000 steps, skipped 0, nan 0, tracebacks 0, srun 0, checkpoint 1,000 saved, key count 0 (log,
script); mismatch rows 0 of 24,800 each; lm and mtp equal to 5566130 at steps 1-2 (step 1 is the exact warm-up exchange,
so step 2's weights are the control's), as required; SB also at step 3, where its smoke 5735461 differed by 4e-5 (the
first coded step's effect is below the printed digits or the repeat difference; not a check).

**Gap per 100 steps** (lead's numbers reproduce; validation same train_iters and history as 5566130):

| steps | SB from 1 | B from 1 | SB from 500 (5726057) | B from 500 (5598743) |
|---|---|---|---|---|
| 1-100 / 101-200 | +0.1162 / -0.0242 | -0.0044 / +0.0014 | | |
| 201-300 / 301-400 / 401-500 | -0.1018 / -0.0870 / -0.0512 | +0.0130 / +0.0111 / +0.0069 | | |
| 501-600 | -0.0311 | +0.0057 | -0.0078 | -0.0069 |
| 601-700 / 701-800 / 801-900 | -0.0206 / -0.0140 / -0.0108 | +0.0048 / +0.0048 / +0.0042 | -0.0062 / -0.0028 / -0.0013 | -0.0038 / -0.0006 / +0.0011 |
| 901-1000 | -0.0086 | +0.0045 | -0.0000 | +0.0023 |
| validation 500 / 1,000 | -0.0401 / -0.0069 | +0.0050 / +0.0040 | - / -0.0006 | - / +0.0039 |
| bits/value (all; 901-1,000) | 1.000; 1.000 | 1.467; 1.413 | 1.000 | 1.417 |
| e_G per 100 (1-100 ... 901-1,000) | 2.20, 1.44, 0.95, then 0.93-0.94 | 0.33, 0.21, 0.22 ... 0.35 (rising) | | |
| e_O(shadow) 901-1,000 | 0.594 | 0.571 | | |

Per 20 steps over 1-200 (gap; SB / B): 1-20 +0.013 / +0.003, 21-40 +0.109 / +0.011, 41-60 +0.235 / -0.005, 61-80
+0.210 / -0.013, 81-100 +0.014 / -0.018, 101-120 -0.038 / -0.016, 121-140 -0.013 / +0.001, 141-160 -0.010 / +0.004,
161-180 -0.024 / +0.008, 181-200 -0.036 / +0.010.

**Per-band error and energy (xdc_nb, 200 sampled steps 2, 7, ..., 997).** Relative error of the coded Muon input in
the bands of the shadow N*'s basis, e_T / e_U / e_M / e_L (T = top 1%): SB 0.63 / 0.46 / 0.40 / 0.58 (1-100), 0.98 / 0.71
/ 0.67 / 0.90 (201-300), 0.90 / 0.63 / 0.68 / 0.92 (901-1,000); B 0.03 / 0.16 / 0.25 / 0.35 (1-100), 0.08 / 0.25 / 0.40 /
0.61 (201-300), 0.19 / 0.38 / 0.50 / 0.76 (901-1,000). Energy share of the top 1% of N*: 0.48 / 0.51 (SB / B, 1-20),
0.85 / 0.89 (21-40), 0.93 (41-60), then 0.73-0.85 from 201 on; of the exact gradient in the same basis: 0.20 / 0.21
(1-20), 0.65 / 0.72 (21-40), 0.87 / 0.85 (41-60), 0.89-0.93 from 101 on.

**"Stable head": the planned proxy does not answer the question.** e_head = sqrt(dN2_T / N2_T). SB: 0.71 at step 2,
0.42-0.54 over 12-52, a spike at the control's flip (0.90 at 62, 1.32 at 72, back to 0.65 at 97), 0.44 at 122-132, then
up to its late level (median over 502-997 0.911); the rule (below 1.25 x median at every later sample) gives **192**.
B: 0.15 at 2, 0.01-0.04 over 27-110, then rising steadily to 0.19 (median 0.166); the rule gives 957, which only
marks the slow rise. The proxy is dominated by the accumulated momentum error of the coded run (B's e_O(shadow) rises
0.15 -> 0.57), not by the basis, so it cannot date the codec basis's head. What the data do show: a head exists early,
before the flip at 57: N*'s top 1% holds >= 0.85 of its energy from 21-40 on (0.5 over 1-20), the exact gradient's from
41-60 on. A direct measure (overlap of the head subspaces of successive codec bases, or of the codec basis with N*'s)
needs new code.

**Why SB from step 1 ends below the control.** What the data show: (1) SB falls behind from step 21 (peak +0.235 at
41-60, the control's flip is at 57); its decoded gradient is far off there (e_G 3.6 at 41-60) and its head error spikes
at 62-87. (2) The exact |G|^2 of SB's Muon matrices (CSV G2) is 1.38 x the control's at 41-60 and 0.14 / 0.35 / 0.46 x
at 61-80 / 81-100 / 101-120, where the control's |G|^2 rises again (2.7 -> 5.0 -> 3.9: the burst at the flip); SB
does not have that burst. (3) SB moves ahead at 101-120 (-0.038), leads most at 201-300 (-0.102), and the lead decays
by a factor 0.65-0.8 per 100 steps to -0.0086 at 901-1,000, while SB's |G|^2 is 0.9-1.2 x the control's from 141 on.
B from step 1 has none of this: |G|^2 0.92-1.09 x the control's throughout, gap within -0.018 to +0.013. What they do not
show: lag-1 / lag-2 (no gradient recorder with a codec), so whether the oscillation at the flip is weaker, later or
absent in SB cannot be read; whether the lead is a different path or a transient that is still decaying (it shrinks in
every window); the size of a same-seed repeat from step 1 (unknown; the seed controls differ from 5566130 by <= 0.005
per window after 500, different seeds); the control's |G|^2 comes from 5553596 (5566130's command without the monitor,
same seed and batches, a different trajectory from step 3 by run-to-run variation).

**For the reader.** The 6e-4 control is 0.061 below the 3e-4 control at 901-1,000 (G5a controls): at this horizon
"below the 3e-4 control" is not by itself evidence of a better method; SB's -0.0086 is a seventh of the rate effect.
From step 500 the codecs end at -0.0000 (SB) and +0.0023 (B) at 901-1,000, from step 1 at -0.0086 and +0.0045;
validation at 1,000 -0.0006 vs -0.0069 (SB), +0.0039 vs +0.0040 (B).

## G5a top-1% share (2026-12-29)

Pass-through runs (X + EF + `5:acc:per:1`, nothing late, exact gradients; `XDC_CODEC_BINS_EVERY=10`: xdc_nb at steps
502, 512, ..., 592), 501-600 from each control's step 500, no save, src-24fb4ec5fecd; launcher entries
`launch_g5.sh share-lr1.5e-4 | share-lr6e-4 | share-lr3e-4 | share-plain` (debug 2 x 0:30, `EXIT_MARGIN_MINS=1
EXIT_SIGNAL_SECS=60 train.exit_duration_in_mins=0`; PLAIN = launch_g5b.sh's ten overrides, copied; their launcher not
touched). Diffs: vs the X per:1 smoke 5733895 only `--signal` 600 -> 60 s, `EXIT_MARGIN_MINS` 15 -> 1, exit_interval
515 -> 600, `+ train.exit_duration_in_mins=0`, `+ --xdc-codec-bins-every 10`, names; the rates add `optimizer.lr` and
their load path, plain the ten `model.*` overrides and its load path. Key count 0 in all scripts and logs. Table:
`data/g5a_share.md`. Share of a group = sum G2 over its bins / sum G2 over all bins (exact gradient, rank bins of the
shadow N*'s basis; T = bins 0-1 top 1%, U = 2-4, M = 5-6, L = 7, the band-noise groups); N* share likewise with N2.

| run (job, control) | state | checks | G share T / U / M / L, 501-600 | 551-600 | N* share T, 501-600 |
|---|---|---|---|---|---|
| 1.5e-4 (5744944, 5735456) | debug, 21:21 | pass | 0.915 / 0.055 / 0.023 / 0.007 | 0.910 / 0.057 / 0.024 / 0.008 | 0.809 |
| 6e-4 (5744945, 5735457) | debug, 21:31 | pass | 0.908 / 0.059 / 0.026 / 0.007 | 0.914 / 0.054 / 0.024 / 0.007 | 0.792 |
| 3e-4 (5745536, 5566130) | debug, 21:28 | pass | 0.910 / 0.059 / 0.024 / 0.007 | 0.913 / 0.056 / 0.024 / 0.007 | 0.809 |
| plain Transformer (5745189, 5736051) | debug, 13:52 | pass | 0.978 / 0.016 / 0.005 / 0.001 | 0.981 / 0.014 / 0.004 / 0.001 | 0.946 |
| 3e-4 stand-in: B:1.4 + EF 5735469 (5566130) | done 12-28 | pass | 0.899 / 0.065 / 0.027 / 0.008 | 0.897 / 0.065 / 0.029 / 0.009 | 0.778 |

Checks per run: first-step lm gap +0.000000 against the control, learning rate equal at every step, skipped / nan 0,
e_A 0.0000 and 0 bits on all 99 coded steps, mismatch rows 0 (1,240; plain 800), tracebacks 0, srun 0. Nothing late
is not bitwise the control after the first step: gap 502-600 mean +0.0003 / -0.0000 / -0.0001 / +0.0001 (1.5e-4 / 3e-4 /
6e-4 / plain), max |gap| 0.003-0.006. 3e-4: share-lr3e-4 waited 30 min for a debug slot, went to normal as 5745180, was still pending
there after 65 min, so I cancelled it (mine) and resubmitted on debug as 5745536 (COMPLETED 14:32-14:54, checks pass). 5735469 (B:1.4 +
EF, same steps, BINS_EVERY=10) has the same G2-per-bin record but at B's weights (its run is coded, gap 502-600 -0.0068),
so it is a stand-in, not like for like; the G5c runs from step 1 give 0.922 (SB) / 0.896 (B) over 501-600, also coded.

- **"Lower at 1.5e-4" does not hold**: the exact gradient's top-1% share over 501-600 is 0.915 / 0.910 / 0.908 at
  1.5e-4 / 3e-4 / 6e-4 (551-600: 0.910 / 0.913 / 0.914). The rates differ by at most 0.007 (501-600) and 0.004 (551-600),
  no more than one run differs between the two windows (0.003-0.006), and the order reverses between the windows: no
  rate dependence is resolved; about 0.91 at all three rates (the coded 3e-4 stand-ins 0.896-0.922 agree). The N* share is 0.79-0.81 at all rates. The plain Transformer is far more concentrated (0.978; N*
  0.946).
- This is the share at steps 501-600, after warmup and well after the flips (39 / 57 / 81); it is not the share at the
  flip. The xdc_nb of the G5c runs (3e-4 only) shows the share rising from 0.2 (1-20) to 0.85 (41-60) around the flip;
  per-rate shares at the flip would need the same record from step 1 at 1.5e-4 / 6e-4.

G5a bracket (2026-12-29): control at peak 1.2e-3 (both optimizers were best at 6e-4, the top of the range), job **5748784**, `launch_g5.sh lr1.2e-3`, src-8f8a7c7111ae, normal 2 x 2:45, 1 -> 1,000, monitor + recorder, checkpoints 500 / 1,000; pair 5566130 / 5735457.
Script diff vs 5735457: `--time` 3:30 -> 2:45 (`train.exit_duration_in_mins` 195 -> 150, derived), `optimizer.lr` 6e-4 -> 1.2e-3, names / paths; key count 0; no smoke (rate override checked by 5734154 and the two controls).
No runs from its step 500. At this rate the run may diverge; that would be a result (the bracket's upper side).

## G5a from step 500 at 1.5e-4 / 6e-4, and the control at 1.2e-3 (2026-12-31)

Tables: `data/g5a_from500_run_table.md` (`run_table.py --ctl <rate's control log>`, three rates, and the ratios per
window), `data/g5a_lr1.2e-3.md` (`scripts/g5a_ctl.py` with 1.2e-3 added, `seed_table.py controls` per 100 / per 20
steps). No script changed. Run names / scripts: 5707434 is `xdcNT0.05` (`--xdc-codec N:T:0.05`), 5707437 `xdcNL0.05`
(`N:L:0.05`); all eight new scripts carry their scheme (`N:T:0.05` / `N:L:0.05` / `X` + `--xdc-codec-ef --xdc-codec-link`
with `5:acc:headlag:1` / `5:acc:lag:1`), `optimizer.lr` = the control's and `checkpoint.load` = the control's run, step 500.

**Checks (all nine pass).** 5744063-5744073 (eight jobs): COMPLETED 0:0, 1:25:46-1:27:28, srun exit 0, steps 501-1,000
(500), gap at 501 +0.000000 exact (lm and mtp equal to the control's), skipped 0, nan 0, mismatch rows 0 of 12,400,
tracebacks 0, printed learning rate equal to the control's at all 500 steps, checkpoint 1,000 written (tracker 1000).
5748784: COMPLETED 0:0, 2:29:26, srun 0, steps 1-1,000, skipped / nan 0, tracebacks 0, LR / 5566130's = 4 within 1e-6 at
every step (one printed value off the exact product, step 411: 9.863999E-04 against 4 x 2.466E-04, print rounding), lm /
mtp equal to 5566130 at steps 1-2, checkpoints 500 / 1,000, recorder 800 files 1-1,000, monitor 1-1,000. W&B key count 0
in all nine job scripts and logs.

**Gaps per 100 steps** (each run against its own rate's control; validation at 1,000 same history as the control):

| run | rate | 501-600 | 601-700 | 701-800 | 801-900 | 901-1,000 | slope last 200 /100 | validation 1,000 |
|---|---|---|---|---|---|---|---|---|
| `N:T:0.05` | 1.5e-4 (5744063) | -0.0020 | +0.0042 | +0.0068 | +0.0083 | +0.0090 | +0.0005 | +0.0099 |
| | 3e-4 (5707434) | -0.0019 | +0.0034 | +0.0063 | +0.0070 | +0.0077 | +0.0006 | +0.0077 |
| | 6e-4 (5744070) | -0.0018 | +0.0036 | +0.0059 | +0.0070 | +0.0074 | +0.0004 | +0.0078 |
| `N:L:0.05` | 1.5e-4 (5744064) | +0.0080 | +0.0297 | +0.0382 | +0.0423 | +0.0445 | +0.0023 | +0.0475 |
| | 3e-4 (5707437) | +0.0044 | +0.0215 | +0.0288 | +0.0325 | +0.0351 | +0.0025 | +0.0360 |
| | 6e-4 (5744071) | +0.0030 | +0.0186 | +0.0257 | +0.0292 | +0.0318 | +0.0026 | +0.0327 |
| head late | 1.5e-4 (5744065) | +0.0738 | +0.0724 | +0.0639 | +0.0585 | +0.0536 | -0.0045 | +0.0544 |
| | 3e-4 (5734157) | +0.0750 | +0.0681 | +0.0592 | +0.0541 | +0.0502 | -0.0037 | +0.0496 |
| | 6e-4 (5744072) | +0.0712 | +0.0674 | +0.0596 | +0.0541 | +0.0507 | -0.0038 | +0.0472 |
| bulk late | 1.5e-4 (5744068) | +0.0008 | -0.0006 | -0.0005 | +0.0005 | +0.0008 | +0.0002 | +0.0019 |
| | 3e-4 (5734158) | +0.0043 | +0.0025 | +0.0026 | +0.0023 | +0.0024 | -0.0001 | +0.0021 |
| | 6e-4 (5744073) | +0.0052 | +0.0036 | +0.0036 | +0.0028 | +0.0022 | -0.0006 | +0.0019 |
| **L/T** (901-1,000; validation) | 1.5e-4 / 3e-4 / 6e-4 | | | | | **4.97 / 4.55 / 4.29** | | 4.79 / 4.69 / 4.18 |
| **head/bulk** (901-1,000) | 1.5e-4 / 3e-4 / 6e-4 | | | | | not defined / 21.1 / 22.8 | | 28.6 / 24.1 / 24.3 |

L/T = gap of `N:L:0.05` / gap of `N:T:0.05` in the same 100-step window, as in `G_round1.md` (G3 table, "L/T 500"
column), headline window 901-1,000. Per window 601-700 / 701-800 / 801-900: 7.00 / 5.59 / 5.11 (1.5e-4), 6.41 / 4.55 /
4.66 (3e-4), 5.21 / 4.39 / 4.16 (6e-4); not defined at 501-600 (T gap negative, the dip).

**Expectation "L/T ≥ 3 at both rates": holds** (measured: 4.97 at 1.5e-4, 4.29 at 6e-4, 901-1,000; every window
601-1,000 ≥ 4.16 at both rates; validation 4.79 / 4.18). It survives one resolution unit on the T gap (0.0008: 4.5-5.5
and 3.9-4.8). The order 4.97 > 4.55 > 4.29 follows the rate but is within what one resolution unit on T allows (about
±10%): not resolved. Together with the earlier rows the G5a line reads: flip later at 1.5e-4 holds, top-1% share lower
at 1.5e-4 fails, L/T ≥ 3 holds.

**Against 3e-4, measured, with the resolution** (0.0008, the 3e-4 control's seed spread; no seed spread at 1.5e-4 / 6e-4,
and none for the N or X runs at any rate), at 901-1,000:
- `N:T`: 1.5e-4 +0.0013 (1.6 units), 6e-4 -0.0003 (below). `N:L`: 1.5e-4 +0.0094, 6e-4 -0.0033 (both above): the L cost
  falls with the rate, T barely moves.
- Head late: 1.5e-4 +0.0034 (above; 3e-4 seeds +0.0496 to +0.0502), 6e-4 +0.0005 (below). About +0.05 at every rate,
  falling at -0.004 to -0.0045 per 100 steps.
- Bulk late: 1.5e-4 -0.0016 (two units: the bulk one step late costs nothing measurable at 1.5e-4, every window within
  ±0.0008 of 0); 6e-4 -0.0002 (below) at 901-1,000, but 6e-4 starts higher (+0.0052 at 501-600, about +0.001 above 3e-4
  over 501-900) and falls (slope -0.0006). So head/bulk at 1.5e-4 has a denominator within the resolution of 0: the
  printed 63.6 means "bulk late costs below 0.0008", not a ratio. At 6e-4 the ratio (22.8) equals 3e-4's (21.1; seeds
  21-26) within its spread.

**Beside the control facts above** (flip 81 / 57 / 39, at a summed LR of 9.96e-4 / 9.92e-4 / 9.36e-4; lag-1 / lag-2 at
901-1,000 -0.823 / +0.712, -0.796 / +0.680, -0.819 / +0.705; front 50% from 600 / 400 / 300; top-1% share 0.915 / 0.910 /
0.908; validation at 1,000 2.5531 / 2.4311 / 2.3727): from step 500 the precision rule (L/T) and the head-late cost are
the same at all three rates within about one resolution unit of T / of the 3e-4 head seed range; the rates differ in the
L cost (higher at the lower rate) and in the bulk-late cost (0 at 1.5e-4).

*Reading, not measured:* the rules do not need a rate near 3e-4 over this factor-4 range. A larger L cost at 1.5e-4 could
be because the lower-rate control is further from its minimum at the same step (its loss at 901-1,000 is 0.128 above
3e-4's), but no run tests that.

### Control at peak 1.2e-3 (5748784)

| steps | 1.5e-4 | 3e-4 | 6e-4 | 1.2e-3 | 1.2e-3 - 6e-4 |
|---|---|---|---|---|---|
| 1-100 | 10.7325 | 9.8955 | 9.0071 | 8.1913 | -0.8158 |
| 401-500 | 3.3525 | 3.0266 | 2.8313 | 2.7284 | -0.1029 |
| 501-600 | 3.0456 | 2.8006 | 2.6647 | 2.6029 | -0.0618 |
| 601-700 | 2.8484 | 2.6518 | 2.5470 | 2.5058 | -0.0412 |
| 701-800 | 2.7208 | 2.5546 | 2.4699 | 2.4381 | -0.0318 |
| 801-900 | 2.6305 | 2.4864 | 2.4154 | 2.3885 | -0.0269 |
| 901-1,000 | 2.5588 | 2.4305 | 2.3692 | 2.3465 | -0.0227 |
| validation 500 | 3.1885 | 2.9114 | 2.7539 | 2.6712 | -0.0827 |
| validation 1,000 | 2.5531 | 2.4311 | 2.3727 | 2.3507 | -0.0220 |

- **6e-4 is no longer the best rate: 1.2e-3 is** (measured): below 6e-4 in all ten windows and at both validations,
  -0.0227 at 901-1,000 and -0.0220 in validation at 1,000 (28 resolution units; 4 x the largest seed-control window
  difference after step 500, 0.005; no seed spread at 1.2e-3). The lead shrinks by a factor 0.67 / 0.77 / 0.85 / 0.84 per
  100 steps over 601-1,000, and the step 6e-4 -> 1.2e-3 gains a third of the step 3e-4 -> 6e-4 (-0.0227 against -0.0613).
  The best rate is again at the top of the range tried; the bracket's upper side is not found (open decision 2).
- **Flip 29 / 28 / 28** (raw / 5-step / 10 in a row; crossing 27.7), at a summed LR (1..28) of **9.74e-4** (1..29:
  1.044e-3): it again falls at about 1e-3 (others 9.36e-4-9.96e-4). 39 / 28 = 1.39 (sqrt 2 = 1.41). LR at the flip
  6.7e-5, lm loss 9.50.
- Lag-1 / lag-2 (whole gradient): 2-20 +0.467 / +0.453, 21-40 -0.395 / +0.550, 101-200 -0.736 / +0.444, 401-500 -0.760 /
  +0.538, 901-1,000 -0.812 / +0.700 (6e-4: -0.819 / +0.705). Lag-2 in 101-500 is again lower the higher the rate (101-200:
  0.444 against 0.500 / 0.655 / 0.767). Front: 5% at 100 (6e-4 2%), 25% at 200, 50% from 300 (as 6e-4).
- **Grad-norm spikes at 1.2e-3, none at 6e-4** (measured, job log): grad norm 0.745 (450), 1.596 (511), 0.532 (531),
  1.633 (553), 0.525 (611), 0.408 (624) against a median of 0.147 over 501-600 (6e-4: max 0.215 over 501-600). No loss
  excursion: at 553-565 the run stays 0.052-0.070 below 6e-4, as before. The lag-1 cosine is weaker in the 20-step blocks
  with a spike: 501-520 -0.420, 541-560 -0.383 (6e-4: -0.82 in every block), and in 561-580 -0.625, which has no spike
  above 2.5 x the median; 100-step lag-1 at 501-600 -0.537 (6e-4 -0.822). From 601 on -0.80 to -0.81.
  *Reading:* the first sign of instability at this rate; not a divergence.

**Unexplained / open (2026-12-31).** (1) Bulk late costs nothing measurable at 1.5e-4 (|gap| ≤ 0.0008 in every window,
validation +0.0019) against +0.0024 at 3e-4 and a falling +0.0052 -> +0.0022 at 6e-4; the bulk-late validation gap
(+0.0019) is the same at all three rates while the train gaps differ. (2) The L cost falls with the rate (+0.0445 /
+0.0351 / +0.0318) while T stays at +0.0074-0.0090. (3) The lag-1 weakening at 561-580 at 1.2e-3 without a large spike.
(4) Whether 1.2e-3 stays ahead past 1,000, and where the best rate is (no run above 1.2e-3). (5) All rates other than 3e-4
are single runs with no seed spread of their own.
