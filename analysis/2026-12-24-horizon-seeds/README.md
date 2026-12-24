# Horizon, seeds, band drop (brief A of the paper programme, 2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief A". Three questions, existing options only.

1. **Horizon (A1).** Do the codec loss gaps stay flat, saturate or grow between steps 1,000 and 3,000?
2. **Seeds (A2).** Do the three codec gaps and the control's ping-pong measures repeat on two more model seeds?
3. **Band drop (A3).** What does the loss do when a band of singular directions gets no step?
   Plus the two failing two-clock settings (`2:1:hold`, `4:5:hold`) at full length.

Status (2026-12-25 00:50): **all jobs submitted; smokes done, no full run has started** (12 h in the queue). This file is the job record; results go in below when the runs end.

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
| h-E | 5707222 | E:1.89 + EF, 1,001 → 2,000 from 5690625's step 1,000 (`MAX_STEPS=3000`, stops by `train.exit_interval=2000` after validation and save at 2,000) | 4:00 | queued |
| ck21 | 5707228 | B:1.4 + EF + `2:1:hold`, 501 → 1,000 from 5566130's step 500; USR1 at 50-step gap > +0.05 | 2:30 | queued 12:54 |
| ck45 | 5707229 | B:1.4 + EF + `4:5:hold`, same | 2:30 | queued |
| damp | 5708349 | `damp:0.01:0` (no step along the top 1%), 501 → 1,000 from 5566130's step 500 | 2:30 | queued 17:05 |
| s4321-ctl | 5708350 | seed 4321: control 0 → 1,000 with `GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8` | 3:30 | queued 17:05 |
| s4321-B / E / C | 5708351 / 5708352 / 5708353 | seed 4321: B:1.4 + EF, E:1.89 + EF, `2:5:hold`, 501 → 1,000 from that control's step 500 | 3:00 | `afterok:5708350` |
| s8765-ctl | 5708354 | seed 8765: control, as above | 3:30 | queued 17:05 |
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
