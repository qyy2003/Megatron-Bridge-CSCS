#!/bin/bash
# Brief N, worker E (analysis/2026-12-30-nsdi-wan-systems/BRIEF_N.md, Phase 2 part N3a): live WAN mode switching and
# outage recovery at 0.8B. Frame of scripts/launch_n.sh (0.8B, 2 nodes, two datacenters GLOBAL_DP=2, MBS 2, muon-zero1,
# adapt:0:1 monitor with gain 0, from the control 5566130's step-500 checkpoint, B:1.4 + EF, per-bin CSV every 5, requeue
# off, no resubmission, nid006554 excluded by scripts/bin/sbatch), but run by launch.sh of the N3a worktree
# /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n3a-worktree (= snapshot src-80979136496f + XDC_CODEC_LINK_SCHEDULE) with
# its own source snapshot (SRC_SNAPSHOT, pinned below). From anywhere:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n3a.sh <id>[-smoke]
# Coded step n = training step - 501 (501 = the warm-up step, exchanged exactly).
#   id     XDC_CODEC_LINK_SCHEDULE                                                                full run
#   FC     fibre cut: 501=5:acc:lag:1, 651=clock:2:5:hold (on time, bulk every 2nd step, held 1/2 + 1/2;
#          651 = n 150 is a send step), 851=5:acc:lag:1 (850 = n 349 left one step of bulk in acc)      501 -> 1,000, 2 x 2:15
#   BH     blackouts 547-551, 647-651, 747-751, 847-851, 947-951 (5 steps every 100) as 5:acc:out:50:5+h
#          segments, which lose exactly those steps (n = 46..50 mod 50, the steps O3 / H1 lose there),
#          XDC_CODEC_LINK_DARK=hold (no optimizer step while dark); 5:acc:lag:1 otherwise              501 -> 1,000, 2 x 2:15
#   BO     the same blackouts as 5:acc:own:5 segments: each step takes the own uncoded gradient of
#          datacenter A (one weight set), the other's message 5 steps late (= the first 5 steps after
#          the blackout), applied on top of lag:1                                                     501 -> 1,000, 2 x 2:15
#   FC-smoke  501=5:acc:lag:1,505=clock:2:5:hold,510=5:acc:lag:1 (switches at 505 and 510), 501-515 on debug, no save, 2 x 0:30
#   <id>-fast8  debug fast lane (user, 2026-12-30: the normal queue waits 12-36 h): 8 nodes x 0:28, 501 -> as far as it
#               gets (about 945), no save, as launch_n.sh's -fast8. Pairs on the same 8-node frame: G1-fast8 5718734
#               (5:acc:lag:1 the whole way, 501-950) and REF-fast8 5715147 (B:1.4 + EF, 501-881); no 8-node control.
#               The full 2-node runs (no suffix) were prepared but not submitted.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$HERE/bin:$PATH
WT=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n3a-worktree
SNAP=src-855587df9f44   # built 2026-12-30 10:10 from the worktree (code snapshot p-8929d6cc6f22)
[ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = "$SNAP" ] || { echo "N3a runs pin SRC_SNAPSHOT=$SNAP"; exit 1; }
export SRC_SNAPSHOT=$SNAP
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP \
      XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP \
      XDC_CODEC_LINK_EXTRAP_GAP XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_CODEC_LINK_SCHEDULE XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH \
      XDC_ADAM_LINK GRADSTAT GBS GBS_RAMP GBS_SCHEDULE LR MIN_LR WARMUP EVAL_ITERS MUON_ADAPT_STEP0 PARTITION WALLTIME \
      EXP_SUFFIX EXIT_MARGIN_MINS EXIT_SIGNAL_SECS SAVE_STEPS
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
blackouts() {  # 5:acc:lag:1 with the 5-step blackouts as segments of $1
    local s="501=5:acc:lag:1" b
    for b in 547 647 747 847 947; do s+=",$b=$1,$((b + 5))=5:acc:lag:1"; done
    echo "$s"
}
n=${1:?usage: launch_n3a.sh <id>[-smoke|-fast8] (FC BH BO)}; smoke=0 fast=0 NODES=2
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; *-fast8) fast=1; n=${n%-fast8} ;; esac
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
case $n in
    FC) S="501=5:acc:lag:1,651=clock:2:5:hold,851=5:acc:lag:1"
        [ $smoke = 0 ] || S="501=5:acc:lag:1,505=clock:2:5:hold,510=5:acc:lag:1" ;;
    BH) S=$(blackouts 5:acc:out:50:5+h); export XDC_CODEC_LINK_DARK=hold ;;
    BO) S=$(blackouts 5:acc:own:5) ;;
    *) echo "unknown run id $n (FC BH BO)"; exit 1 ;;
esac
export XDC_CODEC_LINK_SCHEDULE=$S
id=$(echo "$n" | tr '[:upper:]' '[:lower:]')
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=n3a$id-smoke-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
    X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=0"
elif [ $fast = 1 ]; then
    NODES=8; export PARTITION=debug WALLTIME=00:28:00 EXP_SUFFIX=n3a$id-fast8-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
    X="$X checkpoint.save=null train.exit_duration_in_mins=0"
else
    export WALLTIME=02:15:00 EXP_SUFFIX=n3a$id-from500
fi
cd "$WT"   # the worktree's launch.sh (config.sh, logs/ and Megatron-Bridge/ are links to the main tree's)
EXTRA="$X" exec ./launch.sh train $NODES 1T
