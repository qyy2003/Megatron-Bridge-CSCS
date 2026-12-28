#!/bin/bash
# Brief F (analysis/2026-12-24-paper-program, "Brief F: four additions"): every launch.sh call. From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-27-programme-additions/scripts/launch_f.sh <name>[-smoke]
# <name>-smoke = the same configuration for steps 501-515 on debug (no save). All runs: 0.8B, 2 nodes, two datacenters,
# requeue off, no resubmission, 501 -> 1,000 from the step-500 checkpoint of the run's own control.
#   F1 band noise (no code change; snapshot src-5a34f5648819, the one of the seed-0 noise runs 5707434-5707440)
#     s4321-NT0.05, s4321-NL0.05   seed 4321 (rng.seed=4321), from the seed control 5708350's step 500; pair: 5708350
#     NT0.0125, NL0.0125, NT0.8, NL0.8   seed 0, from 5566130's step 500; pair: 5566130
#   F3 timing at full length (snapshot src-8f2d4a940ec5 of the link campaign, the one of the head-late screen Q3 in
#   pack 5714258; B:1.4 + EF, per-bin CSV every 10 coded steps as the programme's change 5), seed 0, pair 5566130:
#     lag1       XDC_CODEC_LINK=5:acc:lag:1      top 5% on time, the bulk one step late (the campaign's G1)
#     headlag1   XDC_CODEC_LINK=5:acc:headlag:1  top 5% one step late, the bulk on time (the campaign's Q3)
#   F4 band noise on 9B (4 nodes, PP 2, MBS 1; control 5594477, from 5567307's step 500; snapshot src-697cf3632dc7 of
#   the 9B codec runs; lean mode = no shadow momentum, and it prints the memory report the margin rule needs):
#     9b-NT0.05, 9b-NL0.05   501 -> 800 (train.exit_interval=800, checkpoint at 800); WALLTIME=<h:mm:ss> required
#     9b-NL0.05-smoke        memory smoke, steps 501-515 on debug (4 x 0:30, no save)
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90"
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    s4321-N[TL]0.05) c=${n#s4321-}
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-5a34f5648819} XDC_CODEC=N:${c:1:1}:${c:2}
        export EXP_SUFFIX=ppmon-seed4321-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-seed4321-from500
        X="$X rng.seed=4321 $(from $R-gnorms-gdp2-max1000-ppmon-seed4321 500)" ;;
    N[TL]0.0125|N[TL]0.8)
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-5a34f5648819} XDC_CODEC=N:${n:1:1}:${n:2}
        export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-from500
        X="$X $(from $R-gdp2-max1000-ppmon 500)" ;;
    NL0.05lean)   # smoke only: does lean mode leave scheme N's losses unchanged? Compare with 5707437's steps 501-515
        [ $smoke = 1 ] || { echo "$n: smoke only"; exit 1; }
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-697cf3632dc7} XDC_CODEC=N:L:0.05 XDC_CODEC_LEAN=1; SMOKE_SUFFIX=leansmoke-from500
        X="$X $(from $R-gdp2-max1000-ppmon 500)" ;;
    lag1|headlag1)
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-8f2d4a940ec5} XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=10
        export XDC_CODEC_LINK=5:acc:${n%1}:1 EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-from500
        X="$X $(from $R-gdp2-max1000-ppmon 500)" ;;
    9b-N[TL]0.05) c=${n#9b-}   # F4: brief C's 9B settings (launch_c.sh) with the noise scheme in lean mode
        R9=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-697cf3632dc7} MODEL=9b MBS=1 PP=2 EVAL_INTERVAL=2000 FINAL_EVAL=0
        export MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500 XDC_CODEC=N:${c:1:1}:${c:2} XDC_CODEC_LEAN=1
        X="$X checkpoint.load=$R9-gdp2-max500-ppmon/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
        if [ $smoke = 1 ]; then   # as launch_c.sh: 9B needs ~15 min to step 501
            export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=xdcsmoke-lean-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
            EXTRA="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28" exec ./launch.sh train 4 1T
        fi
        [ -n "${WALLTIME:-}" ] || { echo "full runs need WALLTIME (from the smoke's step time)"; exit 1; }
        export EXP_SUFFIX=ppmon-fix-from500-to800
        EXTRA="$X checkpoint.save_interval=800 train.exit_interval=800" exec ./launch.sh train 4 1T ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$SMOKE_SUFFIX
    X="$X checkpoint.save=null train.exit_interval=515"
fi
EXTRA="$X" exec ./launch.sh train 2 1T
