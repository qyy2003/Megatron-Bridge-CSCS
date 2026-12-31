#!/bin/bash
# Brief G (analysis/2026-12-24-paper-program, "Brief G: closing the holes an outside review found"), round 1: the runs
# that need no code change. From the repo root:
#   [SUBMIT=0] analysis/2026-12-28-review-holes/scripts/launch_g.sh <name>[-smoke]
# <name>-smoke = the same configuration for the first 15 steps after its checkpoint, on debug (no save). All runs: 0.8B,
# 2 nodes, two datacenters, requeue off, no resubmission. Every job is pinned to an existing source snapshot
# (SRC_SNAPSHOT): another worker edits the main tree, so launch.sh must not snapshot the working tree.
#   G1.5 nesthead          MUON_SPECTRAL=nesthead:0.05 (heavy ball in the bulk, no codec), 501 -> 1,000 from the control
#                          5566130's step 500, checkpoint at 1,000; snapshot src-25f60b53a613; pair 5566130. The command
#                          of the 120-step run 5709224 at full length = S3's tmp-work/s3/launch500.sh = job 5709457
#                          (COMPLETED 2026-12-27, checkpoint 1,000 kept). Same run name and run directory as 5709457:
#                          a submission refuses while that directory holds checkpoints; NEST_SUFFIX=<suffix> gives a
#                          repeat its own name (e.g. NEST_SUFFIX=from500-rep).
#   G2.1 s4321-S, s8765-S  XDC_CODEC=S + EF, 501 -> 1,000 from the seed control's step 500 (5708350 / 5708354, as
#                          launch_a.sh s<seed>-B), rng.seed=<seed>; snapshot src-0214db179734 of the seed-0 S run 5707572;
#                          pair: the seed's control
#   G2.2 h-S               S + EF from 5707572's step-1,000 checkpoint, 1,001 -> 2,000 (MAX_STEPS=3000, stop at 2,000 by
#                          train.exit_interval, as launch_a.sh h-E; the codec state restarts at 1,001); snapshot
#                          src-0214db179734; pair: horizon control 5707219
#   G3.1 NT0.05-decay, NL0.05-decay, NT0.05-const, NL0.05-const
#                          XDC_CODEC=N:<group>:0.05 from the horizon control 5707219's step 2,000, 2,001 -> 2,500,
#                          MAX_STEPS=3000, MUON_ADAPT_STEP0=2000, stop at 2,500 (as launch_d2.sh); snapshot src-5a34f5648819
#                          (the one of the seed-0 noise runs 5707434-5707440). decay = 5710664's schedule (linear from 3e-4
#                          at step 2,000 to 3e-5 at 2,500), pair 5710664; const = the schedule untouched, as 5710665, pair
#                          5707219. Without 5710664's GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8: launch.sh refuses GRADSTAT
#                          together with XDC_CODEC (patch sets xdc-codec and xdc-gradstat patch the same lines). The
#                          recorder does not enter the loss at the first step: step 2,001 is 2.196528 in 5707219, 5710664
#                          and 5710665 alike; the smokes check the losses and the learning rates against 5710664.
#   G3.3 S-decay, S-const  S + EF, otherwise as G3.1; snapshot src-0214db179734; pairs 5710664 / 5707219
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
HCTL=$R-gdp2-max3000-ppmon-from1000                     # horizon control 5707219, checkpoints 2,000, 2,500, 3,000
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90"
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
decay() {   # as launch_d2.sh: linear from max_lr at step S0 to min_lr (3e-5) at step S1, in units of the final batch
    echo "scheduler.lr_decay_style=linear scheduler.lr_warmup_iters=$(($1 * 512 / 2560)) scheduler.lr_decay_iters=$(($2 * 512 / 2560))"
}
n=${1:?usage: launch_g.sh <name>[-smoke]}; smoke=0; LAST=
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    nesthead)
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-25f60b53a613} MAX_STEPS=1000 MUON_SPECTRAL=nesthead:0.05
        export EXP_SUFFIX=${NEST_SUFFIX:-from500} WALLTIME=02:00:00; SMOKE_SUFFIX=smoke-from500; FIRST=500
        X="$X $(from $CTL 500)"
        RD=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-nesthead0.05-gdp2-max1000-$EXP_SUFFIX
        if [ $smoke = 0 ] && [ "${SUBMIT:-1}" = 1 ] && [ -d "$RD/checkpoints" ]; then
            echo "nesthead: $RD has checkpoints (job 5709457 = this command, 501 -> 1,000); not submitting over it."
            echo "For a repeat give it its own name: NEST_SUFFIX=from500-rep $0 nesthead"; exit 1
        fi ;;
    s4321-S|s8765-S) s=${n%-S}; s=${s#s}
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-0214db179734} MAX_STEPS=1000 XDC_CODEC=S XDC_CODEC_EF=1
        export EXP_SUFFIX=ppmon-seed$s-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-seed$s-from500; FIRST=500
        X="$X rng.seed=$s $(from $R-gnorms-gdp2-max1000-ppmon-seed$s 500)" ;;
    h-S)
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-0214db179734} MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 XDC_CODEC=S XDC_CODEC_EF=1
        export EXP_SUFFIX=ppmon-from1000 WALLTIME=04:00:00; SMOKE_SUFFIX=xdcsmoke-from1000; FIRST=1000; LAST=2000
        X="$X $(from $R-xdcSef-gdp2-max1000-ppmon-from500 1000)" ;;
    NT0.05-decay|NL0.05-decay|NT0.05-const|NL0.05-const|S-decay|S-const)
        c=${n%-*}; sched=${n#*-}
        if [ $c = S ]; then export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-0214db179734} XDC_CODEC=S XDC_CODEC_EF=1
        else export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-5a34f5648819} XDC_CODEC=N:${c:1:1}:${c:2}; fi
        export MAX_STEPS=3000 MUON_ADAPT_STEP0=2000 EXP_SUFFIX=ppmon-$sched-from2000 WALLTIME=02:30:00
        SMOKE_SUFFIX=xdcsmoke-$sched-from2000; FIRST=2000; LAST=2500
        X="$X $(from $HCTL 2000)"
        if [ $sched = decay ]; then X="$X $(decay 2000 2500)"; fi ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$SMOKE_SUFFIX
    X="$X checkpoint.save=null train.exit_interval=$((FIRST + 15))"
elif [ -n "$LAST" ]; then
    X="$X train.exit_interval=$LAST"
fi
EXTRA="$X" exec ./launch.sh train 2 1T
