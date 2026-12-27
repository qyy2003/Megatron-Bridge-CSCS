#!/bin/bash
# Brief A (analysis/2026-12-24-paper-program): every launch.sh call of the horizon, seed and band-drop runs.
# Usage, from the repo root:  [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-24-horizon-seeds/scripts/launch_a.sh <name>
# SUBMIT=0 only writes logs/<job>.sbatch. Names: see the case below. All runs: 0.8B, 2 nodes, two datacenters,
# source snapshot src-8f8a7c7111ae (the one of the two-clock run 5690936), requeue off, no resubmission.
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-8f8a7c7111ae} MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90"
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
smoke() { export PARTITION=debug WALLTIME=00:30:00; X="$X checkpoint.save=null train.exit_interval=$1"; }
codec() {   # codec <B|E|C>: B:1.4 + EF, E:1.89 + EF, B:1.4 + EF + clock 2:5:hold
    export XDC_CODEC_EF=1
    case $1 in B) export XDC_CODEC=B:1.4 ;; E) export XDC_CODEC=E:1.89 ;; C) export XDC_CODEC=B:1.4 XDC_CODEC_CLOCK=2:5:hold ;;
        C21) export XDC_CODEC=B:1.4 XDC_CODEC_CLOCK=2:1:hold ;; C45) export XDC_CODEC=B:1.4 XDC_CODEC_CLOCK=4:5:hold ;; esac
}
n=$1
case $n in
    # A1 horizon: 1,000 -> 3,000 from each run's own step-1,000 checkpoint (E: stops at 2,000 by train.exit_interval)
    h-ctl) export MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-from1000 WALLTIME=07:00:00; X="$X $(from $CTL 1000)" ;;
    h-B)   export MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-from1000 WALLTIME=09:00:00; codec B
           X="$X $(from $R-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun 1000)" ;;
    h-C)   export MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-from1000 WALLTIME=08:00:00; codec C
           X="$X $(from $R-xdcB1.4ef-ck2h5h-gdp2-max1000-ppmon-from500 1000)" ;;
    h-E)   export MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-from1000 WALLTIME=04:00:00; codec E
           X="$X $(from $R-xdcE1.89ef-gdp2-max1000-ppmon-from500 1000) train.exit_interval=2000" ;;
    # A2 seeds: s<seed>-ctl = control 0 -> 1,000 with gradient norms and lags; s<seed>-{B,E,C} from its step 500
    s*-ctl) s=${n%-ctl}; s=${s#s}; export MAX_STEPS=1000 GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 EXP_SUFFIX=ppmon-seed$s WALLTIME=03:30:00
            X="$X rng.seed=$s" ;;
    s*-smoke) s=${n%-smoke}; s=${s#s}; export MAX_STEPS=1000 GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 EXP_SUFFIX=ppmon-seed$s-smoke
            smoke 15; X="$X rng.seed=$s" ;;
    s*-[BEC]) s=${n%-?}; s=${s#s}; export MAX_STEPS=1000 EXP_SUFFIX=ppmon-seed$s-from500 WALLTIME=03:00:00; codec ${n##*-}
            X="$X rng.seed=$s $(from $R-gnorms-gdp2-max1000-ppmon-seed$s 500)" ;;
    # seed 0, 501-515 with gradient norms and lags on: does the recorder leave the control's losses unchanged?
    gnorms-smoke) export MAX_STEPS=1000 GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 EXP_SUFFIX=gnsmoke-from500; smoke 515; X="$X $(from $CTL 500)" ;;
    # A3 band drop from the control's step 500 (the monitor mode is replaced by the tested mode)
    nomon-smoke) export MAX_STEPS=1000 MUON_SPECTRAL=ns EXP_SUFFIX=nomon-smoke-from500; smoke 515; X="$X $(from $CTL 500)" ;;
    damp-smoke)  export MAX_STEPS=1000 MUON_SPECTRAL=damp:0.01:0 EXP_SUFFIX=smoke-from500; smoke 515; X="$X $(from $CTL 500)" ;;
    top0.5-smoke) export MAX_STEPS=1000 MUON_SPECTRAL=top:0.5 EXP_SUFFIX=smoke-from500; smoke 515; X="$X $(from $CTL 500)" ;;
    damp)   export MAX_STEPS=1000 MUON_SPECTRAL=damp:0.01:0 EXP_SUFFIX=from500 WALLTIME=02:30:00; X="$X $(from $CTL 500)" ;;
    top0.5) export MAX_STEPS=1000 MUON_SPECTRAL=top:0.5 EXP_SUFFIX=from500 WALLTIME=02:30:00; X="$X $(from $CTL 500)" ;;
    top0.1) export MAX_STEPS=1000 MUON_SPECTRAL=top:0.1 EXP_SUFFIX=from500 WALLTIME=02:30:00; X="$X $(from $CTL 500)" ;;
    # programme change 1 of 2026-12-25: damp continued 1,001 -> 1,500 from its own step-1,000 checkpoint (its slope over
    # 801-1,000 is +0.0072 per 100 steps), MAX_STEPS=3000 as the horizon control h-ctl, which is its pair on the same batches
    damp-cont) export MAX_STEPS=3000 MUON_SPECTRAL=damp:0.01:0 EXP_SUFFIX=from1000-to1500 WALLTIME=02:00:00
            X="$X $(from ${R%-adapt0x1}-damp0.01x0-gdp2-max1000-from500 1000) train.exit_interval=1500" ;;
    damp-cont-smoke) export MAX_STEPS=3000 MUON_SPECTRAL=damp:0.01:0 EXP_SUFFIX=smoke-from1000; smoke 1015
            X="$X $(from ${R%-adapt0x1}-damp0.01x0-gdp2-max1000-from500 1000)" ;;
    # the two failing two-clock settings at full length (501 -> 1,000)
    ck21) export MAX_STEPS=1000 EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; codec C21; X="$X $(from $CTL 500)" ;;
    ck45) export MAX_STEPS=1000 EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; codec C45; X="$X $(from $CTL 500)" ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
EXTRA="$X" exec ./launch.sh train 2 1T
