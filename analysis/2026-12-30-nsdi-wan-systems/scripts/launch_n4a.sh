#!/bin/bash
# Brief N, worker D (analysis/2026-12-30-nsdi-wan-systems/BRIEF_N.md): Phase 2 part N4a, DiLoCo-style Local-Muon at 0.8B.
# Frame of launch_n.sh (worker A): 0.8B, 2 nodes, two datacenters GLOBAL_DP=2, MBS 2, muon-zero1, adapt:0:1 monitor
# (gain 0), from the control 5566130's step-500 checkpoint, 501 -> 1,000 on its batches, requeue off, no resubmission,
# nid006554 excluded (scripts/bin/sbatch first in PATH). Runs the launch.sh of worker D's git worktree
# /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n4a-worktree (= commit 83980c6 + snapshot src-80979136496f's train / tools /
# conf / patches + the XDC_LOCAL knob, train/pretrain.py --xdc-local and patch xdc-codec/0004-xdc-local.patch), source
# snapshot pinned below (built from that worktree). From the main repo root or anywhere:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n4a.sh <id>[-smoke|-fast8]
#   id       XDC_LOCAL (H:eta_out:beta_out)                                            full run
#   L10      10:0.7:0.9  outer Nesterov every 10 steps (50 outer steps, last at 1,000)  501 -> 1,000, 2 x 1:55
#   L30      30:0.7:0.9  every 30 steps from 501 (530, ..., 980) and at 1,000 (round 20)  501 -> 1,000, 2 x 1:55
#   L100     100:0.7:0.9 every 100 steps (600, ..., 1,000)                               501 -> 1,000, 2 x 1:55
#   L30avg   30:1:0      plain weight averaging, the same sync points as L30            501 -> 1,000, 2 x 1:55
#   L5-smoke 5:0.7:0.9   steps 501-515 on debug (outer steps at 505, 510, 515), 2 x 0:20, no save
#   L30-fast8 30:0.7:0.9 debug fast lane as launch_n.sh -fast8: 8 nodes x 0:28 (16 ranks per datacenter, K = 8 per rank),
#                        501 -> as far as it gets (about 945), no save, no validation; the last outer step is the last
#                        multiple of 30 reached (the forced one at 1,000 is not reached)
# Limits (2026-12-30, 20 node-h cap incl. unit test, smoke and L30-fast8): 1:55 = exit at 100 min after Megatron's start,
# enough for start-up ~6 min + 500 steps + validation ~4 min up to ~10.8 s per step (control 5566130: 8.0 s).
# Every run: checkpoint.save=null (xdc_local refuses saving: the two instances' optimizer states differ); validation
# at 1,000 (EVAL_INTERVAL=500, 8,192 sequences as 5566130) runs after step 1,000's outer step, i.e. on the synchronised
# weights (xdc_local always ends a run with an outer step at its last step).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$HERE/bin:$PATH
WT=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n4a-worktree
SNAP=src-8340dd47342b
if [ "${N4A_NEW_SNAPSHOT:-0}" = 1 ]; then   # only to create the snapshot from the worktree (SUBMIT=0)
    [ "${SUBMIT:-1}" = 0 ] || { echo "N4A_NEW_SNAPSHOT=1 only with SUBMIT=0"; exit 1; }
    unset SRC_SNAPSHOT
else
    [ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = $SNAP ] || { echo "brief N4a runs pin SRC_SNAPSHOT=$SNAP"; exit 1; }
    export SRC_SNAPSHOT=$SNAP
fi
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP \
      XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP \
      XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK XDC_LOCAL GRADSTAT GBS GBS_RAMP \
      GBS_SCHEDULE LR MIN_LR WARMUP EVAL_ITERS MUON_ADAPT_STEP0 PARTITION WALLTIME EXP_SUFFIX EXIT_MARGIN_MINS \
      EXIT_SIGNAL_SECS SAVE_STEPS PATCHES
n=${1:?usage: launch_n4a.sh <id>[-smoke|-fast8]}; smoke=0; fast8=0; NODES=2
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; *-fast8) fast8=1; n=${n%-fast8} ;; esac
[ $fast8 = 0 ] || [ "$n" = L30 ] || { echo "-fast8 is for L30 only"; exit 1; }
case $n in
    L10)    export XDC_LOCAL=10:0.7:0.9 ;;
    L30)    export XDC_LOCAL=30:0.7:0.9 ;;
    L100)   export XDC_LOCAL=100:0.7:0.9 ;;
    L30avg) export XDC_LOCAL=30:1:0 ;;
    L5)     [ $smoke = 1 ] || { echo "L5 is the smoke only (L5-smoke)"; exit 1; }; export XDC_LOCAL=5:0.7:0.9 ;;
    *) echo "unknown run id $n (L10 L30 L100 L30avg, L5-smoke)"; exit 1 ;;
esac
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500"
X="$X checkpoint.exit_on_missing_checkpoint=true"
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:20:00 EXP_SUFFIX=smoke-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
    X="$X train.exit_interval=515 train.exit_duration_in_mins=0"
elif [ $fast8 = 1 ]; then
    NODES=8; export PARTITION=debug WALLTIME=00:28:00 EXP_SUFFIX=fast8-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
    X="$X train.exit_duration_in_mins=0"
else
    export EXP_SUFFIX=ppmon-from500 WALLTIME=01:55:00
fi
X="$X checkpoint.save=null"
cd "$WT"
EXTRA="$X" exec ./launch.sh train $NODES 1T
