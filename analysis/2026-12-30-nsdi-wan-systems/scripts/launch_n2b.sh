#!/bin/bash
# Brief N, part N2b (analysis/2026-12-30-nsdi-wan-systems/README.md, section N2b): census of the collectives that cross
# the datacenter boundary on 35B-A3B and the step-time effect of a synthetic RTT per cross-datacenter launch, with the
# MoE aux-loss token counts (a) global as today and (b) datacenter-local. Runs launch.sh of the N2b worktree
# /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n2b-worktree (base 83980c6 = snapshot src-4c2f5639871b used at 35B by
# 5727350, except the unused muon-spectral patch; + train/xdcnet.py, three --xdcnet args in pretrain.py, three knobs
# in launch.sh) with its own pinned source snapshot. Requeue off, no resubmission, nid006554 excluded (scripts/bin/sbatch),
# no checkpoint save, CUDA graphs off (graph replays bypass the Python wrappers). From anywhere:
#   [SUBMIT=0] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n2b.sh <id>
#   unit  small MoE (launch.sh smoke: the 35B-A3B block shrunk to 4 layers, 32 experts, mock data), 2 nodes, PP 2,
#         EP 2, DP 4 = two datacenters of 2, GBS 32 (8 microbatches per rank), 20 steps, debug 2 x 0:20. RTT 0 for
#         steps 1-4, 1 ms 5-6, 10 ms 7-8, 50 ms 9-10, 0 from 11; local mode from 13, 50 ms again 15-16: checks the
#         census (labels, classes, DC table), the delay accounting and both code paths of local mode.
#   A     35B-A3B, variant (a) global: 8 nodes, frame of 5594474 (GBS 512 on the 1T ramp, train_iters 1,600, from
#         5577149's step-1,500 checkpoint, TP 1 PP 2 EP 4, two instances), plain muon-zero1 (no MUON_SPECTRAL),
#         steps 1501-1512 on debug (8 x 0:30): RTT 0 ms 1501-1503, 50 ms 1504-1505, 10 ms 1506-1507, 1 ms 1508-1510,
#         0 ms 1511-1512 (largest delays first, in case the start-up is slow).
#   B     the same with XDCNET_LOCAL=1501: the routers' global aux-loss token counts reduced within each datacenter.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PATH=$HERE/bin:$PATH
WT=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n2b-worktree
SNAP=${N2B_SNAP:-src-30e556030f04}   # built 2026-12-30 from the worktree (code snapshot p-8807cbe9ef83, set muon-zero1)
if [ "$SNAP" != src-PENDING ]; then
    [ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = "$SNAP" ] || { echo "N2b runs pin SRC_SNAPSHOT=$SNAP"; exit 1; }
    export SRC_SNAPSHOT=$SNAP
else
    [ "${SUBMIT:-1}" = 0 ] || { echo "no pinned snapshot yet: SUBMIT=0 only"; exit 1; }
    unset SRC_SNAPSHOT
fi
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP \
      XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP \
      XDC_CODEC_LINK_EXTRAP_GAP XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_CODEC_LINK_SCHEDULE XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH \
      XDC_ADAM_LINK GRADSTAT GBS GBS_RAMP GBS_SCHEDULE LR MIN_LR WARMUP EVAL_ITERS MUON_SPECTRAL MUON_ADAPT_EVERY \
      MUON_ADAPT_STEP0 PARTITION WALLTIME EXP_SUFFIX EXIT_MARGIN_MINS EXIT_SIGNAL_SECS SAVE_STEPS PP_LAYOUT VPP \
      XDCNET_RTT XDCNET_LOCAL EP PP NSYS
export SBATCH_NO_REQUEUE=1 MAX_RESUBMITS=0 OPTIMIZER=muon-zero1 GLOBAL_DP=2 CUDA_GRAPHS=0 XDCNET=1 MODEL=35b-a3b MBS=1
id=${1:?usage: launch_n2b.sh unit|A|B}
cd "$WT"   # the worktree's launch.sh (config.sh, logs/ and Megatron-Bridge/ are links to the main tree's)
case $id in
    unit)
        export EP=2 PP=2 NSYS=0 PARTITION=debug WALLTIME=00:20:00 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60 \
               EXP_SUFFIX=n2b-unit XDCNET_RTT=5:1,7:10,9:50,11:0,15:50,17:0 XDCNET_LOCAL=13
        EXTRA="checkpoint.save=null validation.eval_interval=null validation.eval_iters=0 train.exit_duration_in_mins=18" \
            exec ./launch.sh smoke 2 20 ;;
    A|B)
        CK=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1500-ppmon-constlr-from1000   # 5577149
        export MAX_STEPS=1600 SAVE_INTERVAL=100 EVAL_INTERVAL=2000 FINAL_EVAL=0 PARTITION=debug WALLTIME=00:30:00 \
               EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60 XDCNET_RTT=1501:0,1504:50,1506:10,1508:1,1511:0
        if [ "$id" = B ]; then export XDCNET_LOCAL=1501 EXP_SUFFIX=n2b-xnetB-gbs512-from1500
        else export EXP_SUFFIX=n2b-xnetA-gbs512-from1500; fi
        EXTRA="dist.distributed_timeout_minutes=90 checkpoint.load=$CK/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=1500 checkpoint.save=null train.exit_interval=1512 train.exit_duration_in_mins=28" \
            exec ./launch.sh train 8 1T ;;
    *) echo "unknown id $id (unit A B)"; exit 1 ;;
esac
