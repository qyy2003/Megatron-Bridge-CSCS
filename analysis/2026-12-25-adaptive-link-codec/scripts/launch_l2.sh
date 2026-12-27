#!/bin/bash
# Brief L2 (analysis/2026-12-25-adaptive-link-codec/BRIEF_L2_late_bulk.md): the launch.sh calls of the late-bulk and
# dark-step screens. From the repo root:
#   [SUBMIT=0] [SRC_SNAPSHOT=src-<hash>] analysis/2026-12-25-adaptive-link-codec/scripts/launch_l2.sh <id>-screen
# Screens only (501-600 on debug, 2 nodes x 0:26, no save, train.exit_interval=600), as launch_l1.sh's: 0.8B, two
# datacenters, from the control 5566130's step-500 checkpoint, B:1.4 + EF, XDC_CODEC_BINS_EVERY=5, requeue off, no
# resubmission; short-job exit settings train.exit_duration_in_mins=0, EXIT_MARGIN_MINS=1, EXIT_SIGNAL_SECS=60.
# With SUBMIT=0 launch.sh prints "Generated: <path>.sbatch" and "  run dir: <dir>" (scripts/pack_screens.sh uses them).
#   G1 5:acc:lag:1          the whole bulk one coded step late (head on time)              H5
#   G2 5:acc:lag:2          two steps late                                                 H5
#   G3 5:acc:lag:1+pkt:0.1  lag 1 and 10% packet loss, lost packets resent later           H6
#   H1 5:acc:out:50:5+h     total outage 5 of 50 steps, XDC_CODEC_LINK_DARK=hold (no step)  H7 (against O3 5711759)
#   C1 no link faults       XDC_CODEC=B:1.4 + EF together with XDC_ADAM=V:2 + EF (both codecs at once)
# No control G0: 5:acc:per:1 is plain B:1.4 + EF bitwise (tests/test_xdc_codec.py section 12), so the reference 5598743
# is the exact control of G1-G3.
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1
case $n in *-screen) n=${n%-screen} ;; *) echo "brief L2 runs screens only: <id>-screen"; exit 1 ;; esac
case $n in
    G1) export XDC_CODEC_LINK=5:acc:lag:1 ;;
    G2) export XDC_CODEC_LINK=5:acc:lag:2 ;;
    G3) export XDC_CODEC_LINK=5:acc:lag:1+pkt:0.1 ;;
    H1) export XDC_CODEC_LINK=5:acc:out:50:5+h XDC_CODEC_LINK_DARK=hold ;;
    C1) export XDC_ADAM=V:2 XDC_ADAM_EF=1 ;;
    *) echo "unknown run id $n (G1 G2 G3 H1 C1)"; exit 1 ;;
esac
export PARTITION=debug WALLTIME=00:26:00 EXP_SUFFIX=screen100-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0"
EXTRA="$X" exec ./launch.sh train 2 1T
