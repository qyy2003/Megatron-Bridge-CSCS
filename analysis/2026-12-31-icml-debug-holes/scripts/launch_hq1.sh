#!/bin/bash
# Brief H-Q1 part 2: three lean 2-node runs on `normal` in control 5566130's exact frame (Table 1): 0.8B, 2 nodes,
# GLOBAL_DP=2, MBS=2, GBS=512, 501 -> 1,000 from 5566130's step-500 checkpoint, validation at 1,000 (EVAL_INTERVAL=500,
# EVAL_ITERS 16 as 5566130), no checkpoint save, error feedback on, WALLTIME 02:15:00 (~1.4-1.5 h expected), requeue
# off, no resubmission, nid006554 excluded by brief N's sbatch shim. From the repo root:
#   [SUBMIT=0] analysis/2026-12-31-icml-debug-holes/scripts/launch_hq1.sh ES1.08|E3.0|E1.1
#   ES1.08   ES:1.08 + EF (1.42 bits: smoke packs 5771535 / 5771860, unit test 5771452)   source snapshot src-6573c6283a43
#   E3.0     E:3.0 + EF (~1.0 bit)                                                         source snapshot src-24fb4ec5fecd
#   E1.1     E:1.1 + EF (~2.0 bits)                                                        source snapshot src-24fb4ec5fecd
# launch.sh is the main tree's (it knows ES since commit 9e68dc3); SRC_SNAPSHOT pins train / tools / conf / patches.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
export PATH=$ROOT/analysis/2026-12-30-nsdi-wan-systems/scripts/bin:$PATH   # sbatch shim: --exclude=...,nid006554
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM \
      XDC_ADAM_EF XDC_ADAM_LINK GRADSTAT GRADSTAT_LAGS GRADSTAT_TRACE PERBIN GBS GBS_RAMP LR MIN_LR WARMUP EVAL_ITERS \
      MUON_ADAPT_STEP0 SAVE_STEPS FINAL_EVAL EXIT_MARGIN_MINS EXIT_SIGNAL_SECS SRC_SNAPSHOT
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
export EVAL_INTERVAL=500 SAVE_INTERVAL=100000 MAX_STEPS=1000
export PARTITION=normal WALLTIME=02:15:00 EXP_SUFFIX=hq1n2-from500
X="dist.distributed_timeout_minutes=90 checkpoint.save=null"
X="$X checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=${1:?usage: launch_hq1.sh ES1.08|E3.0|E1.1}
case $n in
    ES1.08) export SRC_SNAPSHOT=src-6573c6283a43 XDC_CODEC=ES:1.08 XDC_CODEC_EF=1 ;;
    E3.0)   export SRC_SNAPSHOT=src-24fb4ec5fecd XDC_CODEC=E:3.0 XDC_CODEC_EF=1 ;;
    E1.1)   export SRC_SNAPSHOT=src-24fb4ec5fecd XDC_CODEC=E:1.1 XDC_CODEC_EF=1 ;;
    *) echo "unknown id $n (ES1.08 E3.0 E1.1)"; exit 1 ;;
esac
cd "$ROOT"
EXTRA="$X" exec ./launch.sh train 2 1T
