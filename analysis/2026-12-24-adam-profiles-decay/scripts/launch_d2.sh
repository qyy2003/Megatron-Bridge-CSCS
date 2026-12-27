#!/bin/bash
# Brief D2 (analysis/2026-12-24-paper-program, P8): learning-rate decay probe. From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-24-adam-profiles-decay/scripts/launch_d2.sh <name>
# All runs: 0.8B, 2 nodes, two datacenters, monitor adapt:0:1, GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8, source snapshot
# src-8f8a7c7111ae (the horizon control's), requeue off, no resubmission, MAX_STEPS=3000 as the horizon control
# (same schedules and validation index), stop at step 2,500 by train.exit_interval.
#   decay        from the horizon control's (job 5707219) step-2,000 checkpoint, steps 2,001-2,500, learning rate
#                falling linearly from 3e-4 at step 2,000 to 3e-5 (10%) at step 2,500
#   const        the same run with the schedule untouched (3e-4): the baseline for the lag cosines at the same steps
#                (the horizon control itself runs without GRADSTAT=norms)
#   decay-smoke  the decay mechanics on debug, 15 steps from the control 5566130's step-1,000 checkpoint: the rate
#                falls linearly from step 1,000 to 10% at step 1,500 (no save)
# How the schedule is changed: the scheduler counts samples; launch.sh passes scheduler.lr_warmup_iters /
# lr_decay_iters in units of the final batch size 2,560, and the batch size is 512 until step 3,577. So a "warmup"
# ending at step S0 (iters = S0 * 512 / 2560) and a linear decay ending at step S1 give exactly max_lr at S0 and
# min_lr (3e-5, the recipe's) at S1. The recipe sets override_opt_param_scheduler, so the checkpoint's schedule
# does not have to match.
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
HCTL=$R-gdp2-max3000-ppmon-from1000                     # horizon control 5707219, checkpoints up to 3,000
export SBATCH_NO_REQUEUE=1 SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-8f8a7c7111ae} MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1 MAX_STEPS=3000
export GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8
X="dist.distributed_timeout_minutes=90"
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
decay() {   # decay <S0> <S1>: linear from max_lr at step S0 to min_lr at step S1 (both multiples of 5)
    echo "scheduler.lr_decay_style=linear scheduler.lr_warmup_iters=$(($1 * 512 / 2560)) scheduler.lr_decay_iters=$(($2 * 512 / 2560))"
}
n=$1
case $n in
    decay) export MUON_ADAPT_STEP0=2000 EXP_SUFFIX=ppmon-decay-from2000 WALLTIME=02:30:00
           X="$X $(from $HCTL 2000) $(decay 2000 2500) train.exit_interval=2500" ;;
    const) export MUON_ADAPT_STEP0=2000 EXP_SUFFIX=ppmon-const-from2000 WALLTIME=02:30:00
           X="$X $(from $HCTL 2000) train.exit_interval=2500" ;;
    decay-smoke) export MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-decay-smoke-from1000 PARTITION=debug WALLTIME=00:30:00
           X="$X $(from $CTL 1000) $(decay 1000 1500) checkpoint.save=null train.exit_interval=1015" ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
EXTRA="$X" exec ./launch.sh train 2 1T
