#!/bin/bash
# Brief G, code worker (analysis/2026-12-24-paper-program/README.md, "Brief G": G1.1-G1.4, G2 merge of SB / G2.1-G2.3,
# G3.2, G3.3). Record: analysis/2026-12-28-review-holes/G_code.md. From anywhere:
#   [SUBMIT=0] analysis/2026-12-28-review-holes/scripts/launch_g_code.sh <name>[-smoke]
# All runs: 0.8B, 2 nodes, two datacenters, requeue off, no resubmission; options as launch_f2.sh (seed 0, from the
# control 5566130's step 500) and, for the seeds, the step-2,000 starts and the decay schedule, exactly as
# scripts/launch_g.sh (s<seed>-S, S-decay / S-const, h-S). <name>-smoke = the first 15 steps after the checkpoint on
# debug (no save); suffix gsmoke-* (F2's smoke 5726056 owns xdcsmoke-from500 of SB).
# Code: the main tree after the merge of SB and the brief-G changes, pinned as source snapshot src-24fb4ec5fecd (code
# snapshot mb-c0e164ed2a_mlm-a0f793dfa4_p-7b3e662224cd), because other workers keep editing the main tree.
# Names (pair in brackets):
#   SB                    SB + EF; smoke only here (the seed-0 run is F2's 5726057)
#   X<link>               X (pass-through: the exact gradient) + EF + XDC_CODEC_LINK=5:acc:<link>, <link> = per1, headlag1,
#                         lag1, headlag2, lag2; 501 -> 1,000 from 5566130's step 500 (G1.2) [5566130]
#   s<seed>-X<link>       the same on seed 4321 / 8765, rng.seed, from the seed control's step 500 (G1.3) [5708350 / 5708354]
#   X<link>-screen        100-step screen 501 -> 600, no save (G1.4) [5566130]
#   s<seed>-SB            SB + EF on seed 4321 / 8765, 501 -> 1,000 (G2.1) [5708350 / 5708354]
#   h-SB                  SB + EF from 5726057's step-1,000 checkpoint to 3,000 (MAX_STEPS 3000, the codec restarts at
#                         1,001; checkpoints every 500 as brief A's horizon runs) (G2.2) [5707219]
#   X<link>-decay / -const, SB-decay / SB-const
#                         from the horizon control 5707219's step 2,000, 2,001 -> 2,500, MAX_STEPS 3000,
#                         MUON_ADAPT_STEP0=2000; decay = 5710664's schedule (linear 3e-4 -> 3e-5 over 2,000-2,500) [5710664],
#                         const = the schedule untouched [5707219] (G3.2, G3.3); no recorder (launch.sh refuses GRADSTAT
#                         with a codec)
#   S-pb, SB-pb, B1.4-pb  S + EF, SB + EF, B:1.4 + EF with XDC_CODEC_BINS_EVERY=10 (per-bin N error CSV xdc_nb), 501 -> 600,
#                         no save (G2.3) [5566130]
#   S-bins, SB-bins       S + EF / SB + EF with XDC_CODEC_BINS_EVERY=5; smoke only
# Stage 3 (round 2; source snapshot SRC3 below, brief G4 / G0):
#   SB-bk<K>              SB + EF with XDC_CODEC_BASIS_EVERY=<K> (K 10, 50), 501 -> 1,000 (G4) [5566130; K = 1 is 5726057]
#   9b-SB-bk10-smoke      9B SB + EF lean, K 10, 501-515 on debug 4 x 0:30 (settings of launch_g9b.sh 9b-SB-smoke)
#   SB-lags, B1.4-lags    SB + EF / B:1.4 + EF with XDC_CODEC_LAGS=1 (xdc_g CSV), 501 -> 700, no save (G0) [5566130]
#   SB-ck2h5h             SB + EF with XDC_CODEC_CLOCK=2:5:hold (head every step, accumulated bulk every 2nd, applied in two
#                         halves), 501 -> 1,000 (G2.5; source snapshot SRC4) [5566130]
# After each submission: scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
HCTL=$R-gdp2-max3000-ppmon-from1000                     # horizon control 5707219, checkpoints 2,000, 2,500, 3,000
export SBATCH_NO_REQUEUE=1 SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-24fb4ec5fecd} MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500
export MAX_STEPS=1000 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90"
SRC3=src-37a3a73a2a1b   # stage 3 (round 2: XDC_CODEC_BASIS_EVERY, XDC_CODEC_LAGS)
SRC4=src-942d6857c5a9   # stage 3 Part C (SB with two clocks), on top of SRC3
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
decay() {   # as launch_g.sh / launch_d2.sh: linear from max_lr at step S0 to min_lr (3e-5) at step S1, units of the final batch
    echo "scheduler.lr_decay_style=linear scheduler.lr_warmup_iters=$(($1 * 512 / 2560)) scheduler.lr_decay_iters=$(($2 * 512 / 2560))"
}
xlink() {   # X<pattern><d> -> scheme X + EF + 5:acc:<pattern>:<d>
    local l=${1#X}
    case $l in per1|headlag1|lag1|headlag2|lag2) ;; *) echo "unknown link $1"; exit 1 ;; esac
    export XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:${l%[0-9]}:${l: -1}
}
n=${1:?usage: launch_g_code.sh <name>[-smoke]}; smoke=0; FIRST=500; LAST=
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
SMOKE_SUFFIX=gsmoke-from500
case $n in
    SB) [ $smoke = 1 ] || { echo "SB: smoke only here (the seed-0 run is 5726057)"; exit 1; }
        export XDC_CODEC=SB XDC_CODEC_EF=1; X="$X $(from $CTL 500)" ;;
    Xper1|Xheadlag1|Xlag1|Xheadlag2|Xlag2)
        xlink $n; export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; X="$X $(from $CTL 500)" ;;
    s4321-X*|s8765-X*) s=${n%%-*}; s=${s#s}; xlink ${n#*-}
        export EXP_SUFFIX=ppmon-seed$s-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=gsmoke-seed$s-from500
        X="$X rng.seed=$s $(from $R-gnorms-gdp2-max1000-ppmon-seed$s 500)" ;;
    Xheadlag2-screen|Xlag2-screen)
        [ $smoke = 0 ] || { echo "$n: no smoke (a screen)"; exit 1; }
        xlink ${n%-screen}; export EXP_SUFFIX=screen-from500 WALLTIME=00:50:00; LAST=600
        X="$X $(from $CTL 500) checkpoint.save=null" ;;
    s4321-SB|s8765-SB) s=${n%-SB}; s=${s#s}
        export XDC_CODEC=SB XDC_CODEC_EF=1 EXP_SUFFIX=ppmon-seed$s-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=gsmoke-seed$s-from500
        X="$X rng.seed=$s $(from $R-gnorms-gdp2-max1000-ppmon-seed$s 500)" ;;
    h-SB)   # 2,000 steps at 9.1 s (5726057) = 5:03 + start-up, evaluations, saves and the 15-min exit margin: 07:00
        export XDC_CODEC=SB XDC_CODEC_EF=1 MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=ppmon-from1000 WALLTIME=07:00:00
        SMOKE_SUFFIX=gsmoke-from1000; FIRST=1000
        X="$X $(from $R-xdcSBef-gdp2-max1000-ppmon-from500 1000)" ;;
    Xheadlag1-decay|Xheadlag1-const|Xlag1-decay|Xlag1-const|SB-decay|SB-const)
        c=${n%-*}; sched=${n##*-}
        if [ $c = SB ]; then export XDC_CODEC=SB XDC_CODEC_EF=1; else xlink $c; fi
        export MAX_STEPS=3000 MUON_ADAPT_STEP0=2000 EXP_SUFFIX=ppmon-$sched-from2000 WALLTIME=02:30:00
        SMOKE_SUFFIX=gsmoke-$sched-from2000; FIRST=2000; LAST=2500
        X="$X $(from $HCTL 2000)"
        if [ $sched = decay ]; then X="$X $(decay 2000 2500)"; fi ;;
    S-pb|SB-pb|B1.4-pb)
        [ $smoke = 0 ] || { echo "$n: no smoke (SB-bins-smoke covers it)"; exit 1; }
        c=${n%-pb}; [ $c = B1.4 ] && c=B:1.4
        export XDC_CODEC=$c XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=10 EXP_SUFFIX=gbins10-from500 WALLTIME=00:50:00; LAST=600
        X="$X $(from $CTL 500) checkpoint.save=null" ;;
    S-bins|SB-bins)
        [ $smoke = 1 ] || { echo "$n: smoke only"; exit 1; }
        export XDC_CODEC=${n%-bins} XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5; SMOKE_SUFFIX=gbins5smoke-from500
        X="$X $(from $CTL 500)" ;;
    SB-bk10|SB-bk50)   # brief G4, stage 3
        export SRC_SNAPSHOT=$SRC3 XDC_CODEC=SB XDC_CODEC_EF=1 XDC_CODEC_BASIS_EVERY=${n#SB-bk} EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00
        X="$X $(from $CTL 500)" ;;
    9b-SB-bk10)   # brief G4, stage 3: launch_g9b.sh 9b-SB-smoke with K = 10 (launch_g9b.sh is pinned to src-24fb4ec5fecd)
        [ $smoke = 1 ] || { echo "$n: smoke only"; exit 1; }
        R9=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
        export SRC_SNAPSHOT=$SRC3 MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 EVAL_INTERVAL=2000 SAVE_INTERVAL=500 FINAL_EVAL=0
        export MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500 XDC_CODEC=SB XDC_CODEC_EF=1 XDC_CODEC_LEAN=1 XDC_CODEC_BASIS_EVERY=10
        export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=gsmoke-lean-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
        X="$X $(from $R9-gdp2-max500-ppmon 500) checkpoint.fully_parallel_load=false"
        cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
        EXTRA="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28" exec ./launch.sh train 4 1T ;;
    SB-lags|B1.4-lags)   # brief G0, stage 3
        c=${n%-lags}; [ $c = B1.4 ] && c=B:1.4
        export SRC_SNAPSHOT=$SRC3 XDC_CODEC=$c XDC_CODEC_EF=1 XDC_CODEC_LAGS=1 EXP_SUFFIX=glags-from500 WALLTIME=01:15:00
        SMOKE_SUFFIX=glagsmoke-from500; LAST=700
        X="$X $(from $CTL 500)"; [ $smoke = 1 ] || X="$X checkpoint.save=null" ;;
    SB-ck2h5h)   # brief G2.5, stage 3
        export SRC_SNAPSHOT=$SRC4 XDC_CODEC=SB XDC_CODEC_EF=1 XDC_CODEC_CLOCK=2:5:hold EXP_SUFFIX=ppmon-from500 WALLTIME=${WALLTIME:-02:30:00}
        X="$X $(from $CTL 500)" ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$SMOKE_SUFFIX
    X="$X checkpoint.save=null train.exit_interval=$((FIRST + 15))"
elif [ -n "$LAST" ]; then
    X="$X train.exit_interval=$LAST"
fi
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
EXTRA="$X" exec ./launch.sh train 2 1T
