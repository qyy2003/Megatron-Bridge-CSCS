#!/bin/bash
# Brief T (analysis/2026-12-31-two-paper-split/BRIEF_T_transport.md): the coded exchange as real bytes over TCP.
# Frame of analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n.sh (0.8B, two datacenters GLOBAL_DP=2, MBS 2,
# muon-zero1, adapt:0:1 monitor with gain 0, from the control 5566130's step-500 checkpoint, codec B:1.4 + EF with
# XDC_CODEC_BINS_EVERY=5, requeue off, no resubmission), but through the brief T worktree's launch.sh (its patches:
# 0001-xdc-codec with the wire option, 0004-xdc-wire), no pinned source snapshot. DEBUG PARTITION ONLY.
#   [SUBMIT=0] [XDC_CODEC_WIRE_SCHEDULE=<file>] analysis/2026-12-31-wan-transport/scripts/launch_t.sh <id>-<smoke|fast8>
#   id     what
#   P1     B:1.4 + EF, no link ("everything before the step"), emulator (wire off)
#   P1w    the same over the wire (XDC_CODEC_WIRE=1); P1c: with the bitwise comparison every step (XDC_CODEC_WIRE=2)
#   P2     B:1.4 + EF, 5:acc:lag:1 ("head first"), emulator
#   P2w    the same over the wire: head class blocking, bulk class late; P2c: with the bitwise comparison
#   -smoke2 = -smoke under its own run name (a repeat of the same job: the run-to-run difference of the printed losses)
#   -smoke  first 15 steps, 2 nodes x 0:30, no save;  -fast8  501 -> as far as it gets, 8 nodes x 0:28, no save
# Run names end in -t<mode>-from500 (own names: nothing of briefs G / N is touched). A schedule file adds
# "-ws<sha8>" to the name. Every job excludes nid006554 (scripts/bin/sbatch).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$HERE/bin:$PATH
WT=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-worktree
[ -z "${SRC_SNAPSHOT:-}" ] || { echo "brief T runs take no SRC_SNAPSHOT (the worktree's sources)"; exit 1; }
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoint 500
SCHED=${XDC_CODEC_WIRE_SCHEDULE:-}
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP \
      XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP \
      XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK GRADSTAT GBS GBS_RAMP GBS_SCHEDULE \
      LR MIN_LR WARMUP EVAL_ITERS MUON_ADAPT_STEP0 PARTITION WALLTIME EXP_SUFFIX EXIT_MARGIN_MINS EXIT_SIGNAL_SECS SAVE_STEPS \
      XDC_CODEC_WIRE XDC_CODEC_WIRE_SCHEDULE XDC_CODEC_BASIS_EVERY XDC_CODEC_LAGS XDC_CODEC_RC_EVERY
n=${1:?usage: launch_t.sh <id>-<smoke|fast8>}
case $n in
    *-smoke) mode=smoke; n=${n%-smoke} ;;
    *-smoke2) mode=smoke2; n=${n%-smoke2} ;;
    *-fast8) mode=fast8; n=${n%-fast8} ;;
    *) echo "mode must be -smoke, -smoke2 or -fast8"; exit 1 ;;
esac
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
case $n in
    P1)  ;;
    P1w) export XDC_CODEC_WIRE=1 ;;
    P1c) export XDC_CODEC_WIRE=2 ;;
    P2)  export XDC_CODEC_LINK=5:acc:lag:1 ;;
    P2w) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_WIRE=1 ;;
    P2c) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_WIRE=2 ;;
    *) echo "unknown run id $n (P1 P1w P1c P2 P2w P2c)"; exit 1 ;;
esac
if [ -n "$SCHED" ]; then
    [ -n "${XDC_CODEC_WIRE:-}" ] || { echo "a schedule needs a wire run"; exit 1; }
    export XDC_CODEC_WIRE_SCHEDULE=$SCHED
fi
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
X="$X checkpoint.save=null train.exit_duration_in_mins=0"
export PARTITION=debug EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 EXP_SUFFIX=t$mode-from500
case $mode in
    smoke|smoke2) NODES=2; export WALLTIME=00:30:00; X="$X train.exit_interval=515" ;;
    fast8) NODES=8; export WALLTIME=00:28:00 ;;
esac
[ "$PARTITION" = debug ] || { echo "brief T: debug partition only"; exit 1; }
cd "$WT"
EXTRA="$X" exec ./launch.sh train $NODES 1T
