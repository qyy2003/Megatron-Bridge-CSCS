# Horizon, seeds, band drop (brief A of the paper programme, 2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief A". Three questions, existing options only.

1. **Horizon (A1).** Do the codec loss gaps stay flat, saturate or grow between steps 1,000 and 3,000?
2. **Seeds (A2).** Do the three codec gaps and the control's ping-pong measures repeat on two more model seeds?
3. **Band drop (A3).** What does the loss do when a band of singular directions gets no step?
   Plus the two failing two-clock settings (`2:1:hold`, `4:5:hold`) at full length.

Status (2026-12-27 07:30): done: `2:1:hold`, `4:5:hold` (stopped), uniform horizon run (to 2,000), `damp` and its continuation to 1,500, both seed controls. Running since 06:12: horizon control 5707219, B 5707220, two clocks 5707221 (at about step 1,550 / 1,470 / 1,440). Queued: six seed codec runs (eligible since 05:24), decay probe 5710664 / 5710665 (behind the horizon control). Results: sections "Results of 2026-12-27" below and in `analysis/2026-12-24-band-noise-baselines/README.md`; WORKLOG §50–§52.

## Setup common to all runs

0.8B, 2 nodes, two emulated datacenters, command of the control 5566130
(`MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 OPTIMIZER=muon-zero1 GLOBAL_DP=2
MUON_SPECTRAL=adapt:0:1 MAX_RESUBMITS=0 ./launch.sh train 2 1T`), requeue off, source snapshot
`src-8f8a7c7111ae` (the one of the two-clock run 5690936). Every call is in `scripts/launch_a.sh <name>`
(`SUBMIT=0` writes the script only). Learning rate 3e-4 constant from step 500 (cosine over 95,368 steps:
2.99993e-4 after 2,000), global batch 512 sequences up to step 3,577.

`scripts/watchdog.py` (login node, pid in `…/analysis-out/2026-12-24-horizon-seeds/watchdog.log`) cancels a
running job that shows no step 45 min after its start or none for 40 min, and sends USR1 to the two
failing two-clock runs once their latest 50-step mean gap exceeds +0.05.

## Jobs

| name | job | what | limit | state |
|---|---|---|---|---|
| h-ctl | 5707219 | control 1,001 → 3,000 from 5566130's step 1,000 | 7:00 | queued 12:52 |
| h-B | 5707220 | B:1.4 + EF, 1,001 → 3,000 from 5598743's step 1,000 | 9:00 | queued |
| h-C | 5707221 | B:1.4 + EF + `2:5:hold`, 1,001 → 3,000 from 5690936's step 1,000 | 8:00 | queued |
| h-E | 5707222 | E:1.89 + EF, 1,001 → 2,000 from 5690625's step 1,000 (`MAX_STEPS=3000`, stops by `train.exit_interval=2000` after validation and save at 2,000) | 4:00 | COMPLETED 12-26 08:58–11:27 (2:28:35, 4.95 node-h): steps 1,001–2,000, stopped at 2,000 by `train.exit_interval`; skipped / nan 0, no traceback; `mom_mismatch` 0 in 12,400 rows; 1.423 / 1.422 bits per value and shadow e_O 0.856 / 0.872 over 1,001–1,500 / 1,501–2,000; validation 2.3046 at 1,500 and 2.2263 at 2,000; checkpoints 1,500 and 2,000; f 6.2 at step 1,500 and 7.0 at 2,000, counted from the restart at 1,001 (`data/inloop/hE/`; the first segment 501–1,000 had 8.5). **No gap yet**: its pair, the horizon control 5707219, has not run |
| ck21 | 5707228 | B:1.4 + EF + `2:1:hold`, 501 → 1,000 from 5566130's step 500; USR1 at 50-step gap > +0.05 | 2:30 | COMPLETED 12-26 08:59–10:30 (1:31:20, 3.04 node-h): gap at 501 exactly 0, flags 0; gap per 100 steps +0.0196 / +0.0135 / +0.0132 / +0.0121 / **+0.0114 ± 0.0002**, slope 801–1,000 −0.0008 ± 0.0002 per 100, 0.737 bits, validation 2.4430 (+0.0119); never reached +0.05 (largest 50-step mean +0.0238) |
| ck45 | 5707229 | B:1.4 + EF + `4:5:hold`, same | 2:30 | **stopped by the watchdog** 12-26 09:14 at step 557 (0.52 node-h): 50-step mean +0.1073 over 507–556, gap +0.146 at 557; gap at 501 exactly 0, flags 0, 0.484 bits; checkpoint at 557 |
| damp | 5708349 | `damp:0.01:0` (no step along the top 1%), 501 → 1,000 from 5566130's step 500 | 2:30 | COMPLETED 12-26 23:53 – 12-27 01:09 (1:16:34, 2.55 node-h): loss at 501 = the control's exactly, skipped / nan 0. Gap per 100 steps **−0.0267 / −0.0151 / −0.0020 / +0.0072 / +0.0144 ± 0.0006**; lowest step −0.0337 at 513; above the control for good from step 778; slope over 801–1,000 **+0.0072 ± 0.0002** per 100 steps; validation at 1,000 2.4480 (+0.0169). **The prediction (below the control, slope ≤ +0.001) fails.** Continuation to 1,500 submitted (programme change 1): smoke 5722616 (passed) → **5722617 COMPLETED 12-27 05:10–06:26**: gap against the horizon control per 100 steps +0.0199 / +0.0247 / +0.0284 / +0.0315 / **+0.0343 ± 0.0002**, slope over 1,301–1,500 +0.0027 ± 0.0001 per 100 (was +0.0072), validation at 1,500 +0.0351; table in `analysis/2026-12-24-band-noise-baselines/README.md`, "band-drop continuations" |
| s4321-ctl | 5708350 | seed 4321: control 0 → 1,000 with `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8` | 3:30 | COMPLETED 12-27 02:56–05:23 (2:26:53, 4.90 node-h): steps 1–1,000, skipped / nan 0, validation 2.9145 (500) / 2.4289 (1,000), checkpoints 500 and 1,000; table below |
| s4321-B / E / C | 5708351 / 5708352 / 5708353 | seed 4321: B:1.4 + EF, E:1.89 + EF, `2:5:hold`, 501 → 1,000 from that control's step 500 | 3:00 | `afterok:5708350` |
| s8765-ctl | 5708354 | seed 8765: control, as above | 3:30 | COMPLETED 12-27 02:56–05:21 (2:24:50, 4.83 node-h): steps 1–1,000, skipped / nan 0, validation 2.9088 (500) / 2.4273 (1,000), checkpoints 500 and 1,000 |
| s8765-B / E / C | 5708355 / 5708356 / 5708357 | seed 8765: the three codec runs | 3:00 | `afterok:5708354` |

Model seed = EXTRA `rng.seed=<seed>` (seed 0 of the paper is the default 1234); the data order is unchanged, so
all seeds train on the same batches.

## Smokes (debug, 2 nodes, 15 steps, all passed)

| name | job | what | result |
|---|---|---|---|
| nomon-smoke | 5707225 | `MUON_SPECTRAL=ns` (no monitor), 501–515 from 5566130's step 500 | largest difference to the control 0.00025 (step 515), mean 502–515 −0.000006 |
| gnorms-smoke | 5707267 | monitor + `GRADSTAT=norms` with lags, 501–515 | largest difference 0.00010, mean −0.000001 |
| damp-smoke | 5707226 | `damp:0.01:0`, 501–515 | below the control at every step: mean 502–515 **−0.0253**, 506–515 −0.0277 |
| s4321-smoke | 5707389 | seed 4321, steps 1–15 from scratch, monitor + gradient norms | `seed: 4321` in the config; loss differs from seed 0 at every step (12.61722 against 12.61837 at step 1); lag fields written |

Loss at 501 equals the control's (2.941169) in the three from-500 smokes. Runs of the same code are not
bitwise equal after the first step; 0.0001–0.00025 over 15 steps is that level.

In all four horizon runs the monitor log is labelled from step 1,000 (`MUON_ADAPT_STEP0=1000`). Validation
runs at 1,500, 2,000, 2,500 and 3,000 with `train_iters` 3,000 in all four, so these validation losses
compare with each other and not with the earlier ones at 1,000 (the validation set depends on `train_iters`).
The codec state is not checkpointed: step 1,001 is exchanged exactly and the error-feedback residual and
B's state start again there.

## Decisions that differ from the brief

- **E:1.89 + EF stops at 2,000 by `train.exit_interval=2000`**, not by the exit timer or `SAVE_STEPS`: it
  ends at a fixed step after the validation and the save of that step.
- **`top:0.5` and `top:0.1` are not submitted.** Mode `top` takes the exact polar factor of the kept
  directions and rescales it to the full update's norm (× √2 and × √10), so it changes the step length of
  what is kept together with the drop. The clean form (Newton-Schulz, a band multiplied by 0, nothing
  rescaled) exists only for the top band (`damp`). A mode `band:<lo>:<hi>:<a>` goes into the `muon-spectral`
  patch with brief B; the two runs follow as `band:0.5:1:0` and `band:0.1:1:0`. `damp:0.01:0` runs as briefed.
- **Time limits are generous** (control 8.1 s per step expected; under iopsstor stalls 15 s was seen). Billing
  is by the time used.

## Results of 2026-12-27: seed controls (A2, first half) and first steps of the horizon runs

**Seed controls** (`scripts/seed_table.py controls s0=5566130:5553596 s4321=5708350 s8765=5708354`, output
`data/seed_controls.md`). Seed 0's lag cosines come from 5553596 (full recorder, same command without the monitor);
its fronts from 5566130.

| seed | whole lag-1 cosine first negative (from step 21) | lag-1 / lag-2, 401–500 | lag-1 / lag-2, 901–1,000 | front at 490 (uphill 25–50% / 50–100%) | front at 990 | validation at 500 / 1,000 |
|---|---|---|---|---|---|---|
| 0 | 57 | −0.793 / +0.561 | −0.796 / +0.680 | 50% (0.952 / 0.838) | 50% (0.907 / 0.771) | 2.9114 / 2.4311 |
| 4321 | 55 | −0.806 / +0.580 | −0.815 / +0.702 | 50% (0.955 / 0.845) | 50% (0.913 / 0.779) | 2.9145 / 2.4289 |
| 8765 | 58 (57 on the 5-step mean) | −0.790 / +0.551 | **−0.696 / +0.597** | 50% (0.956 / 0.847) | 50% (0.909 / 0.773) | 2.9088 / 2.4273 |
| mean [min, max] | 56.7 [55, 58] | −0.797 [−0.806, −0.790] / +0.564 [+0.551, +0.580] | −0.769 [−0.815, −0.696] / +0.660 [+0.597, +0.702] | 50% in all | 50% in all | |

The turn of the lag-1 cosine, the cosines at 401–500 and the front are the same on the three seeds to within 3 steps,
0.016 and 0.01 of uphill share. At 901–1,000 seed 8765 is weaker (lag-1 −0.696 against −0.80 on the other two);
not looked into. The three losses at steps 1–3 differ between seeds from the first step (12.6172 / 12.6190 / 12.6184),
so the seed does change the initial weights; the batches are the same (seed 4321, 8765, 0 in that order). The six codec runs of the two new seeds became
eligible at 05:24 (their `afterok` was met then) and are queued, Slurm's estimate 13:45.

**Horizon runs, first step** (all four started; control 5707219, B 5707220, two clocks 5707221 on 12-27 from 06:12;
uniform 5707222 done on 12-26). The brief asks whether each codec run's gap at its first step equals its own gap at
step 1,000 of the earlier segment. It cannot be the same number: 1,001 is another batch, evaluated on the weights
after the update of step 1,000. The two are consistent:

| run | gap at 1,000 (earlier segment, against 5566130) | gap at 1,001 (against 5707219) | mean 991–1,000 | mean 1,001–1,010 |
|---|---|---|---|---|
| B:1.4 + EF | +0.0039 | +0.0037 | +0.0025 | +0.0028 |
| two clocks `2:5:hold` | +0.0048 | +0.0051 | +0.0040 | +0.0054 |
| uniform E:1.89 + EF | +0.0201 | +0.0202 | +0.0207 | +0.0209 |

The control's loss at 1,001 (2.427920) is the same number as the decay smoke's, which also restarted from 5566130's
step 1,000. The horizon table (per 500 steps) follows when the runs end.

## Analysis scripts

`scripts/seed_table.py` (python3.11, login node, seconds; standard library only; definitions in its docstring):

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
S=analysis/2026-12-24-horizon-seeds/scripts/seed_table.py
python3.11 -B $S controls s0=5566130:5553596 s4321=5708350 s8765=5708354
python3.11 -B $S codecs --seed s0=5566130 B=5598743 E=5690625 C=5690936 \
    --seed s4321=5708350 B=5708351 E=5708352 C=5708353 --seed s8765=5708354 B=5708355 E=5708356 C=5708357
```

`controls` prints, per seed, the first step from 21 with a negative whole-gradient lag-1 cosine, the lag-1 / lag-2
cosines and the alternating share of the blocks 401–500 and 901–1,000 (`--blocks`), and the front (deepest bin
with uphill share ≥ 0.9) at 490 and 990 (`--fronts`, `--width`). `LABEL=JOB:LAGJOB` takes the lags from another
job: seed 0's control 5566130 has no recorder, its lags come from 5553596 (full GRADSTAT, same seed and batches).
`codecs` prints the paired gap over 901–1,000, the validation gap at 1,000 and the bits per value of each codec
against its seed's control, then mean [min, max] over the seeds. A window a run does not cover is refused
("NOT COVERED: …" in the cell, the list on stderr, exit status 1); nothing is filled. Tested on seed 0 and on the
two smokes (5707267, 5707389) on 2026-12-26; the seed runs 5708350–5708357 had no job log then.
