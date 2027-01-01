#!/bin/bash
# Brief H, Wave 2 (H5): scheme ES (E's one dithered step in B's shared basis) from the worktree
# /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/h-worktree (main HEAD 405134a + ES in 0001-xdc-codec.patch, launch.sh,
# tests/test_xdc_codec.py). Same 0.8B frame as launch_h.sh (two datacenters, MBS 2, GBS 512, monitor adapt:0:1, no save,
# no evaluation, requeue off, no resubmission), from 5566130's step 500, XDC_CODEC=ES:<alpha> + EF. nid006554 excluded
# by brief N's sbatch shim. From anywhere:
#   [SUBMIT=0] [SRC_SNAPSHOT=src-<hash>] analysis/2026-12-31-icml-debug-holes/scripts/launch_h2.sh ES<alpha>-smoke|ES<alpha>-fast8
#   ES<alpha>-smoke   2 nodes, 501 -> 515 (debug 0:30; packed four at a time by pack_screens.sh --dry-run)
#   ES<alpha>-fast8   8 nodes, 501 -> as far as it gets in debug 0:30 (~990)
# Source snapshot: src-6573c6283a43 (the worktree with ES; code snapshot built from it on the login node).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MAIN=$(cd "$HERE/../../.." && pwd)
W=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/h-worktree
export PATH=$MAIN/analysis/2026-12-30-nsdi-wan-systems/scripts/bin:$PATH   # sbatch shim: --exclude=...,nid006554
SNAP=${H2_SNAP:-src-6573c6283a43}   # worktree with ES (patch module blob b3246c5)
if [ -n "$SNAP" ]; then
    [ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = "$SNAP" ] || { echo "Wave 2 pins SRC_SNAPSHOT=$SNAP"; exit 1; }
    export SRC_SNAPSHOT=$SNAP
fi
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM \
      XDC_ADAM_EF XDC_ADAM_LINK GRADSTAT GRADSTAT_LAGS GRADSTAT_TRACE PERBIN GBS GBS_RAMP LR MIN_LR WARMUP EVAL_ITERS \
      MUON_ADAPT_STEP0 SAVE_STEPS
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
export EVAL_INTERVAL=100000 FINAL_EVAL=0 SAVE_INTERVAL=100000 MAX_STEPS=1000
export PARTITION=debug WALLTIME=00:30:00 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
n=${1:?usage: launch_h2.sh ES<alpha>-smoke|ES<alpha>-fast8}
X="dist.distributed_timeout_minutes=90 checkpoint.save=null train.exit_duration_in_mins=0"
X="$X checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
case $n in
    ES*-smoke) a=${n%-smoke}; a=${a#ES}; NODES=2; export EXP_SUFFIX=hsmoke-from500; X="$X train.exit_interval=515" ;;
    ES*-fast8) a=${n%-fast8}; a=${a#ES}; NODES=8; export EXP_SUFFIX=hfast8-from500 ;;
    *) echo "unknown id $n (ES<alpha>-smoke, ES<alpha>-fast8)"; exit 1 ;;
esac
[[ $a =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "bad alpha '$a'"; exit 1; }
export XDC_CODEC=ES:$a XDC_CODEC_EF=1
cd "$W"
EXTRA="$X" exec ./launch.sh train $NODES 1T
