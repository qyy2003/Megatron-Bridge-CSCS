#!/bin/bash
# Brief G0 (analysis/2026-12-24-paper-program/README.md, "Brief G", G0: the early dip). From anywhere:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-28-review-holes/scripts/launch_g0.sh ctl[-smoke]|damp
# ctl = the seed-0 control again for 200 steps, 501 -> 700 from 5566130's step-500 checkpoint, with the
# gradient-norm recorder and lags (GRADSTAT=norms GRADSTAT_LAGS=1,2: per Muon matrix |G_t|^2, <G_t, G_{t-1}>,
# <G_t, G_{t-2}>, |M|^2 and <G_t, M> with M the momentum before the step) and the control's monitor
# (MUON_SPECTRAL=adapt:0:1), no save, no requeue, no resubmission. ctl-smoke = steps 501-515 on debug.
# damp = the top-1% removal 5708349 again (MUON_SPECTRAL=damp:0.01:0, which replaces the monitor: no uphill shares)
# for 200 steps with the same recorder, so that its |G|^2, lags and cos(G, M) exist (it has neither monitor nor codec
# CSV); damp_top_directions is the same code in src-be7f6f520a42 as in 5708349's src-8f8a7c7111ae (only band /
# nesthead were added to muon-spectral since).
# Why no codec run: launch.sh refuses XDC_CODEC together with GRADSTAT (patch sets xdc-codec and
# xdc-gradstat patch the same lines), so the codec reruns of the brief (SB, B:1.4 with the recorder) cannot be
# launched without new code; the codec runs' |G|^2 and |M*|^2 come from their codec CSVs (G0_dip.md).
# Code: the existing snapshot src-be7f6f520a42 (F2, made from the worktree $WT; its xdc-gradstat, muon-zero1 and
# job body equal those of src-8f8a7c7111ae, which ran recorder + monitor in the seed controls 5708350 / 5708354),
# launched through $WT/launch.sh with SRC_SNAPSHOT so that no working tree is snapshotted (the main tree is being
# edited by another worker). After each submission:
#   scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
set -euo pipefail
WT=${F2_WORKTREE:-/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/f2-worktree}
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SRC_SNAPSHOT=src-be7f6f520a42
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1  # damp: replaced below
export GRADSTAT=norms GRADSTAT_LAGS=1,2
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true checkpoint.save=null"
case ${1:-} in
    ctl) export EXP_SUFFIX=ppmon-from500-g0 WALLTIME=01:10:00; X="$X train.exit_interval=700" ;;
    ctl-smoke) export EXP_SUFFIX=ppmon-from500-g0smoke PARTITION=debug WALLTIME=00:30:00; X="$X train.exit_interval=515" ;;
    damp) export MUON_SPECTRAL=damp:0.01:0 EXP_SUFFIX=from500-g0 WALLTIME=01:10:00; X="$X train.exit_interval=700" ;;
    *) echo "usage: $0 ctl|ctl-smoke|damp"; exit 1 ;;
esac
cd "$WT"
EXTRA="$X" exec "$WT/launch.sh" train 2 1T
