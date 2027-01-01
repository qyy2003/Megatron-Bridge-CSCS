#!/bin/bash
# Brief T2 (analysis/2026-12-31-wan-transport/BRIEF_T2.md): second round of the wire transport. Frame of launch_t.sh
# (0.8B, two datacenters GLOBAL_DP=2, MBS 2, muon-zero1, adapt:0:1 monitor with gain 0, from the control 5566130's
# step-500 checkpoint, codec B:1.4 + EF with XDC_CODEC_BINS_EVERY=5, requeue off, no resubmission), through the brief T
# worktree's launch.sh (patches 0001 with the wire options, 0004, 0005). DEBUG PARTITION ONLY.
#   [SUBMIT=0] [XDC_CODEC_WIRE_SCHEDULE=<file>] analysis/2026-12-31-wan-transport/scripts/launch_t2.sh <id>-<mode>
#   id = <policy><wire>[.<opts>][+a]
#     policy  P1 = no link ("everything before the step"), P2 = 5:acc:lag:1 ("head first")
#     wire    w = over the wire (XDC_CODEC_WIRE=1), c = with the bitwise comparison every step (2), e = emulator (off)
#     opts    letters of XDC_CODEC_WIRE_OPTS in this order: d demand, g group, o once, e esc (none: round one's path)
#     +a      the Adam part coded, S + EF (P2: XDC_ADAM_LINK=lag:1; P1: on time); over the wire unless wire = e
#   mode    smoke = first 15 steps, 2 nodes x 0:15 (0:20 with a schedule), no save
#           fast8 / fast8b = 501 -> as far as it gets, 8 nodes x 0:28, no save (b: a repeat under its own run name)
# Run names end in -t2<mode>-from500 (own names). Every job excludes nid006554 (scripts/bin/sbatch).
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
      XDC_CODEC_WIRE XDC_CODEC_WIRE_SCHEDULE XDC_CODEC_BASIS_EVERY XDC_CODEC_LAGS XDC_CODEC_RC_EVERY XDC_CODEC_WIRE_OPTS \
      XDC_ADAM_WIRE
n=${1:?usage: launch_t2.sh <id>-<smoke|fast8|fast8b>}
mode=${n##*-}; n=${n%-*}
[[ $mode =~ ^(smoke|fast8|fast8b)$ ]] || { echo "mode must be -smoke, -fast8 or -fast8b"; exit 1; }
[[ $n =~ ^P([12])([wce])(\.([dgoe]+))?(\+a)?$ ]] || { echo "bad run id $n (P<1|2><w|c|e>[.<dgoe letters>][+a])"; exit 1; }
pol=${BASH_REMATCH[1]} wire=${BASH_REMATCH[2]} letters=${BASH_REMATCH[4]} adam=${BASH_REMATCH[5]}
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
[ "$pol" = 1 ] || export XDC_CODEC_LINK=5:acc:lag:1
case $wire in w) W=1 ;; c) W=2 ;; e) W=0 ;; esac
[ "$W" = 0 ] || export XDC_CODEC_WIRE=$W
if [ -n "$letters" ]; then
    [ "$W" != 0 ] || { echo "options need a wire run"; exit 1; }
    opts=
    for o in demand group once esc; do
        case $letters in *${o:0:1}*) opts+=${opts:+,}$o ;; esac
    done
    [ "$(tr -d , <<< "$opts" | wc -c)" -gt 1 ] && [ "${#letters}" = "$(tr ',' '\n' <<< "$opts" | wc -l)" ] \
        || { echo "option letters '$letters': each of d g o e at most once"; exit 1; }
    export XDC_CODEC_WIRE_OPTS=$opts
fi
if [ -n "$adam" ]; then
    export XDC_ADAM=S XDC_ADAM_EF=1
    [ "$pol" = 1 ] || export XDC_ADAM_LINK=lag:1
    [ "$W" = 0 ] || export XDC_ADAM_WIRE=$W
fi
if [ -n "$SCHED" ]; then
    [ "$W" != 0 ] || { echo "a schedule needs a wire run"; exit 1; }
    export XDC_CODEC_WIRE_SCHEDULE=$SCHED
fi
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
X="$X checkpoint.save=null train.exit_duration_in_mins=0"
export PARTITION=debug EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 EXP_SUFFIX=t2$mode-from500
case $mode in
    smoke) NODES=2; export WALLTIME=00:15:00; [ -z "$SCHED" ] || export WALLTIME=00:20:00; X="$X train.exit_interval=515" ;;
    fast8|fast8b) NODES=8; export WALLTIME=00:28:00 ;;
esac
[ "$PARTITION" = debug ] || { echo "brief T2: debug partition only"; exit 1; }
cd "$WT"
EXTRA="$X" exec ./launch.sh train $NODES 1T
