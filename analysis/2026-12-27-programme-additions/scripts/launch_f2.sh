#!/bin/bash
# Brief F2 (analysis/2026-12-24-paper-program, "Brief F", F2): scheme SB = scaled sign per rank bin in codec B's shared
# basis + error feedback, 501 -> 1,000 from the control 5566130's step-500 checkpoint, paired against 5566130. From anywhere:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-27-programme-additions/scripts/launch_f2.sh SB[-smoke]
# SB-smoke = steps 501-515 on debug (no save). Settings as launch_b.sh S / S-smoke (0.8B, 2 nodes, two datacenters,
# requeue off, no resubmission).
# The code is NOT the main tree's: SB lives in an isolated worktree of ebd4cfe (the main tree had another session's
# uncommitted xdc-codec edits), $WT below, with config.sh, logs/ and Megatron-Bridge/ symlinked to the main repo's. This
# script runs $WT/launch.sh, so the source snapshot src-<hash> is taken from the worktree; the diff of the worktree
# against ebd4cfe is analysis/2026-12-27-programme-additions/f2_sb.patch. After each submission (brief F2):
#   scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
set -euo pipefail
WT=${F2_WORKTREE:-/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/f2-worktree}
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    SB) export XDC_CODEC=SB XDC_CODEC_EF=1 EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-from500 ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$SMOKE_SUFFIX
    X="$X checkpoint.save=null train.exit_interval=515"
fi
cd "$WT"
EXTRA="$X" exec "$WT/launch.sh" train 2 1T
