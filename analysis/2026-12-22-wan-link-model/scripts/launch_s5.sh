#!/bin/bash
# Brief S5 of analysis/2026-12-22-wan-link-model (BRIEF_S5_head_snapshot.md): the head piece of every coded message from a
# snapshot of the first k = phi K of the step's K microbatches (XDC_CODEC_SNAP=<phi>:<r>, r = snapshot step / the codec's
# step), the rest as the plain codec (per:1) or one step late (lag:1). Same frame as the campaign's
# analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh (0.8B, 2 nodes, two datacenters, from the control 5566130's
# step-500 checkpoint, B:1.4 + EF, XDC_CODEC_BINS_EVERY=5, requeue off, no resubmission). From the repo root:
#   [SUBMIT=0] SRC_SNAPSHOT=src-<hash> analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh <id>[-screen|-fast8]
# (a snapshot with brief S5 or later: launch.sh checks it). Packed screens:
#   analysis/2026-12-25-adaptive-link-codec/scripts/pack_screens.sh --snapshot src-<hash> \
#       --launcher analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh --suffix -screen \
#       --out analysis/2026-12-22-wan-link-model/data/screens_snap.md D1 D2 D3 D4 D5
#   id  link          snapshot phi:r   2 (K/k - 1) + r^2   asks
#   D1  5:acc:per:1   0.875:0.5        0.54                P1: the snapshot head alone (gap within +-0.002 of 0)
#   D2  5:acc:lag:1   0.875:0.5        0.54                P2: nothing after the last backward (gap of lag:1, G1 +0.0041)
#   D3  5:acc:lag:1   0.75:0.5         0.92                P3
#   D4  5:acc:lag:1   0.875:1          1.29                P3, at 0.09 instead of 0.13 bits for the head
#   D5  5:acc:lag:1   0.5:0.5          2.25                P3: where it starts to cost
#   K = microbatches per rank: 32 on 2 nodes (0.875 -> k 28, 0.75 -> 24, 0.5 -> 16), 8 on 8 nodes (0.875 -> k 7); a phi
#   whose k = phi K is not an integer stops the run at its first step (the codec checks every step; a batch schedule can
#   change K).
#   <id>          501 -> 1000 on normal, 2 nodes x 2:30, checkpoint at 1000
#   <id>-screen   501-600 on debug, 2 x 0:26, no save (for pack_screens.sh)
#   <id>-fast8    501 -> as far as it gets (at most 1000) on debug, 8 nodes x 0:28, no save
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP XDC_CODEC_SNAP XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=${1:?usage: launch_s5.sh <id>[-screen|-fast8]}; mode=full
case $n in *-screen) mode=screen; n=${n%-screen} ;; *-fast8) mode=fast8; n=${n%-fast8} ;; esac
NODES=2
case $n in
    D1) export XDC_CODEC_LINK=5:acc:per:1 XDC_CODEC_SNAP=0.875:0.5 ;;
    D2) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_SNAP=0.875:0.5 ;;
    D3) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_SNAP=0.75:0.5 ;;
    D4) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_SNAP=0.875:1 ;;
    D5) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_SNAP=0.5:0.5 ;;
    *) echo "unknown run id $n (D1 D2 D3 D4 D5)"; exit 1 ;;
esac
case $mode in
    full) export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00 ;;
    screen) export PARTITION=debug WALLTIME=00:26:00 EXP_SUFFIX=screen100-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
            X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0" ;;
    fast8) NODES=8; export PARTITION=debug WALLTIME=00:28:00 EXP_SUFFIX=fast8-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
           X="$X checkpoint.save=null train.exit_duration_in_mins=0" ;;
esac
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."   # the repo root (launch.sh, config.sh)
EXTRA="$X" exec ./launch.sh train $NODES 1T
