#!/bin/bash
# Brief N, worker A (analysis/2026-12-30-nsdi-wan-systems/BRIEF_N.md): Phase 1 parts N1 and N4b at 0.8B. Frame of
# analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh (0.8B, 2 nodes, two datacenters GLOBAL_DP=2, MBS 2, muon-zero1,
# adapt:0:1 monitor with gain 0, from the control 5566130's step-500 checkpoint, requeue off, no resubmission), source
# snapshot pinned to src-80979136496f (brief S5; has XDC_CODEC_SNAP and L11's XDC_ADAM_LINK). From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n.sh <id>[-smoke|-smoke2|-fast8|-fast8r]
# Every job excludes nid006554: scripts/bin/sbatch (put first in PATH here) appends it to launch.sh's --exclude list.
#   id            what                                                                     full run
#   D3            B:1.4 + EF, 5:acc:lag:1, XDC_CODEC_SNAP=0.75:0.5 (k 24 of K 32)           501 -> 1,000, 2 x 2:30
#   D5            the same with XDC_CODEC_SNAP=0.5:0.5 (k 16 of 32)                         501 -> 1,000, 2 x 2:30
#   D3-adam       D3 + Adam part XDC_ADAM=S + EF, XDC_ADAM_LINK=lag:1 (zero-barrier system)  501 -> 1,000, 2 x 2:30
#   D5-adam       D5 + the same Adam part                                                  501 -> 1,000, 2 x 2:30
#   D3-adam-cont  D3-adam from its own step-1,000 checkpoint, MAX_STEPS=3000 and
#                 MUON_ADAPT_STEP0=1000 as the horizon control 5707219 (its pair on the
#                 same batches), stop at 2,000 by train.exit_interval. The codec state
#                 (EF residuals, link ring, Adam EF) is not in the checkpoint: it restarts
#                 at 1,001 (first step exchanged exactly, EF from zero)                     1,001 -> 2,000, 2 x 4:00
#   G128-ctl      GBS 128 constant (GBS_RAMP=none), no codec                               501 -> 1,000, 2 x 1:10
#   G128-B        GBS 128, B:1.4 + EF, 5:acc:lag:1                                         501 -> 1,000, 2 x 1:10
#   G2048-ctl     GBS 2048 constant, no codec, checkpoints 750 and 1,000                   501 -> 1,000, 2 x 5:15
#   G2048-B       GBS 2048, B:1.4 + EF, 5:acc:lag:1, checkpoints 750 and 1,000             501 -> 1,000, 2 x 5:15
#   <id>-smoke    first 15 steps on debug, 2 x 0:30, no save (for a pack: pack_screens.sh --suffix -smoke)
#   <id>-smoke2   the same with its own run name (smoke2-from500; the first GBS smokes of pack 5756761 failed at load)
#   <id>-fast8r   the same as -fast8 with its own run name (fast8r-from500): a rerun after a failed -fast8 job, whose run
#                 directory holds partial codec CSVs (appended to) and adapter state (D5-adam-fast8 5758981, 2026-12-30)
#   <id>-fast8    D3 D5 D3-adam D5-adam only: 501 -> as far as it gets (at most 1,000, about 945) on debug, 8 nodes x
#                 0:28, no save, as launch_s5.sh's -fast8 (K = 8 per rank on 32 ranks: k 6 at phi 0.75, 4 at 0.5).
#                 8-node references on the same frame: REF-fast8 5715147 (B:1.4 + EF, pairs with the 2-node reference
#                 5598743 within +-0.0004, WORKLOG section 44) and G1-fast8 5718734 (5:acc:lag:1); no 8-node control.
# GBS runs: GBS_RAMP=none GBS=128|2048, WARMUP=100 iterations (100 x GBS samples <= the checkpoint's 256,000 samples: the
# scheduler restored from the step-500 checkpoint is past the warmup; Bridge counts the schedule in samples), LR and MIN_LR
# left at the recipe's 3e-4 / 3e-5 (they are part of the optimizer's param-group key: MIN_LR=3e-4 made the checkpoint's
# groups unmatched, pack 5756761). The cosine then runs over the same 1T-token span in samples as 5566130's, so the LR is
# 3.0e-4 to 5 digits over 501-1,000 (2.99987e-4 at GBS 2048's step 1,000; 5566130 2.999993e-4). 5566130 at 501-1,000:
# GBS 512, MBS 2, DP 8, K = 32 microbatches per rank (128 per datacenter). K = GBS / (MBS x DP): 8 at GBS 128 (32 per
# datacenter), 128 at GBS 2048 (512 per datacenter). Validation with 8,192 sequences as 5566130 (EVAL_ITERS = 8192 / GBS)
# at 1,000. MAX_STEPS=1000 for every 501-start run.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$HERE/bin:$PATH
SNAP=src-80979136496f
[ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = $SNAP ] || { echo "brief N worker A runs pin SRC_SNAPSHOT=$SNAP"; exit 1; }
export SRC_SNAPSHOT=$SNAP
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
D3ADAM=$R-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max1000-ppmon-from500   # D3-adam (checkpoint 1,000)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP \
      XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP \
      XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK GRADSTAT GBS GBS_RAMP GBS_SCHEDULE \
      LR MIN_LR WARMUP EVAL_ITERS MUON_ADAPT_STEP0 PARTITION WALLTIME EXP_SUFFIX EXIT_MARGIN_MINS EXIT_SIGNAL_SECS SAVE_STEPS
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
codec() { export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5 XDC_CODEC_LINK=5:acc:lag:1; }
adam() { export XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1; }
gbs() { export GBS_RAMP=none GBS=$1 WARMUP=100 EVAL_ITERS=$((8192 / $1)); }
n=${1:?usage: launch_n.sh <id>[-smoke|-smoke2|-fast8|-fast8r]}; mode=full FAST=fast8
case $n in
    *-smoke)  mode=smoke;  n=${n%-smoke} ;;
    *-smoke2) mode=smoke2; n=${n%-smoke2} ;;
    *-fast8)  mode=fast8;  n=${n%-fast8} ;;
    *-fast8r) mode=fast8;  n=${n%-fast8r}; FAST=fast8r ;;
esac
X="dist.distributed_timeout_minutes=90"
FIRST=500 LAST= NODES=2
case $n in
    D3)       codec; export XDC_CODEC_SNAP=0.75:0.5 WALLTIME=02:30:00 ;;
    D5)       codec; export XDC_CODEC_SNAP=0.5:0.5 WALLTIME=02:30:00 ;;
    D3-adam)  codec; adam; export XDC_CODEC_SNAP=0.75:0.5 WALLTIME=02:30:00 ;;
    D5-adam)  codec; adam; export XDC_CODEC_SNAP=0.5:0.5 WALLTIME=02:30:00 ;;
    D3-adam-cont) codec; adam; export XDC_CODEC_SNAP=0.75:0.5 MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 WALLTIME=04:00:00
              FIRST=1000 LAST=2000 ;;
    G128-ctl)  gbs 128; export WALLTIME=01:10:00 ;;
    G128-B)    gbs 128; codec; export WALLTIME=01:10:00 ;;
    G2048-ctl) gbs 2048; export SAVE_INTERVAL=250 WALLTIME=05:15:00 ;;
    G2048-B)   gbs 2048; codec; export SAVE_INTERVAL=250 WALLTIME=05:15:00 ;;
    *) echo "unknown run id $n (D3 D5 D3-adam D5-adam D3-adam-cont G128-ctl G128-B G2048-ctl G2048-B)"; exit 1 ;;
esac
if [ $FIRST = 500 ]; then X="$X $(from $CTL 500)"; else X="$X $(from $D3ADAM 1000)"; fi
case $mode in
    smoke|smoke2)
        export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$mode-from$FIRST EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
        X="$X checkpoint.save=null train.exit_interval=$((FIRST + 15)) train.exit_duration_in_mins=0" ;;
    fast8)
        case $n in D3|D5|D3-adam|D5-adam) ;; *) echo "-fast8 is for D3 D5 D3-adam D5-adam only"; exit 1 ;; esac
        NODES=8; export PARTITION=debug WALLTIME=00:28:00 EXP_SUFFIX=$FAST-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
        X="$X checkpoint.save=null train.exit_duration_in_mins=0" ;;
    full)
        export EXP_SUFFIX=ppmon-from$FIRST
        [ -z "$LAST" ] || X="$X train.exit_interval=$LAST" ;;
esac
cd "$HERE/../../.."   # the repo root (launch.sh, config.sh)
EXTRA="$X" exec ./launch.sh train $NODES 1T
