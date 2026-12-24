#!/bin/bash
# Brief C (analysis/2026-12-24-paper-program, "Brief C: codecs on 9B"): every launch.sh call. From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] SRC_SNAPSHOT=src-<hash> analysis/2026-12-24-codec-9b/scripts/launch_c.sh <name>
# Control 5594477 (9B, 501 -> 1,000 from 5567307's step 500, 4 nodes, PP 2, MBS 1, two instances, monitor adapt:0:1 with
# stagger 4, eval interval 2,000, checkpoint.fully_parallel_load=false). Every run here = its command plus the codec
# options; checkpoint.ckpt_step=500 added, train.exit_duration_in_mins replaced by launch.sh's exit deadline.
#   ctl-check                   the control's own command on its own snapshot (SUBMIT=0 only: token check)
#   <run>-smoke                 steps 501-515 on debug (4 x 0:30, no save; exit deadline end - 2 min if start-up is slow)
#   B / E<alpha> / C            B:1.4 + EF / E:<alpha> + EF / B:1.4 + EF + XDC_CODEC_CLOCK=2:5:hold, 501 -> 1,000
#   options: LEAN=1 (XDC_CODEC_LEAN=1), BINS=<K> (XDC_CODEC_BINS_EVERY=K, B runs), WALLTIME=<h:mm:ss> (full runs)
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
CK500=$R-gdp2-max500-ppmon                              # 5567307 (0 -> 500): the control's step-500 checkpoint
export SBATCH_NO_REQUEUE=1 MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 EVAL_INTERVAL=2000 SAVE_INTERVAL=500 FINAL_EVAL=0
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK500/checkpoints checkpoint.exit_on_missing_checkpoint=true"
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
FULL_WALLTIME=${WALLTIME:-}
case $n in
    ctl-check) [ "${SUBMIT:-1}" = 0 ] || { echo "ctl-check is SUBMIT=0 only"; exit 1; }
        export EXP_SUFFIX=ppmon-fix-from500-ctlcheck WALLTIME=03:40:00   # own name: never overwrite the control's logs/<name>.sbatch
        EXTRA="$X train.exit_duration_in_mins=210 checkpoint.fully_parallel_load=false" exec ./launch.sh train 4 1T ;;
    B) export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 ;;
    C) export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_CLOCK=2:5:hold ;;
    E[0-9]*) export XDC_CODEC=E:${n#E} XDC_CODEC_EF=1 ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
[ "${LEAN:-0}" = 0 ] || export XDC_CODEC_LEAN=1
[ -z "${BINS:-}" ] || export XDC_CODEC_BINS_EVERY=$BINS
X="$X checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
if [ $smoke = 1 ]; then
    # 9B needs ~15 min to step 501: the default exit deadline (end - 15 min) and USR1 (end - 600 s) would stop the smoke
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=xdcsmoke${LEAN:+-lean}-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
    # launch.sh sets train.exit_duration_in_mins = WALLTIME - 15 (= 15 here); the exit deadline only lowers it
    X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28"
else
    [ -n "$FULL_WALLTIME" ] || { echo "full runs need WALLTIME (from the smoke's step time)"; exit 1; }
    export WALLTIME=$FULL_WALLTIME EXP_SUFFIX=ppmon-fix-from500
fi
EXTRA="$X" exec ./launch.sh train 4 1T
