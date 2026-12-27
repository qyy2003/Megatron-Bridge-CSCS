#!/bin/bash
# Brief L1 (analysis/2026-12-25-adaptive-link-codec/BRIEF_L1_link_emulator.md): every launch.sh call of the link-impairment
# runs. From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] [SRC_SNAPSHOT=src-<hash>] analysis/2026-12-25-adaptive-link-codec/scripts/launch_l1.sh <id>[-smoke|-screen]
# All runs: 0.8B, 2 nodes, two datacenters, from the control 5566130's step-500 checkpoint with the reference 5598743's
# command (B:1.4 + EF) plus XDC_CODEC_LINK=<spec> and XDC_CODEC_BINS_EVERY=5 (5, not 10: with an even interval the per-bin
# rows (steps 502 + K m) never fall on a send step of per:2 nor inside an outage of out:50:5 / out:100:20; WORKLOG §39),
# requeue off, no resubmission. SRC_SNAPSHOT unset: launch.sh snapshots the working tree; set it to pin a batch.
#   R0 5:acc:per:2    P1 5:acc:pkt:0.1    P2 5:acc:pkt:0.3    P3 5:drop:pkt:0.3    P4 5:acc:pkt:0.1+h
#   A1 5:acc:rand:0.5 O1 5:acc:out:50:5   O2 5:drop:out:50:5  O3 5:acc:out:50:5+h  O4 5:acc:out:100:20
#   <id>          501 -> 1000 on normal, 2 nodes x 2:30 (exit deadline end - 15 min, USR1 at end - 600 s), checkpoint at 1000
#   <id>-smoke    501-515 on debug, 2 x 0:14, no save (O3-smoke: out:6:3+h, so that lost steps fall within 15 steps)
#   <id>-screen   501-600 on debug, 2 x 0:26, no save (train.exit_interval=600)
# Short debug jobs: train.exit_duration_in_mins=0 (launch.sh's default walltime - 15 counts from Megatron's start) and
# EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 (the train defaults 15 min / 600 s would stop a 0:14 / 0:26 job at once).
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1; mode=full
case $n in *-smoke) mode=smoke; n=${n%-smoke} ;; *-screen) mode=screen; n=${n%-screen} ;; esac
case $n in
    R0) spec=5:acc:per:2 ;;
    P1) spec=5:acc:pkt:0.1 ;;
    P2) spec=5:acc:pkt:0.3 ;;
    P3) spec=5:drop:pkt:0.3 ;;
    P4) spec=5:acc:pkt:0.1+h ;;
    A1) spec=5:acc:rand:0.5 ;;
    O1) spec=5:acc:out:50:5 ;;
    O2) spec=5:drop:out:50:5 ;;
    O3) spec=5:acc:out:50:5+h; [ $mode = smoke ] && spec=5:acc:out:6:3+h ;;
    O4) spec=5:acc:out:100:20 ;;
    *) echo "unknown run id $n (R0 P1 P2 P3 P4 A1 O1 O2 O3 O4)"; exit 1 ;;
esac
export XDC_CODEC_LINK=$spec
case $mode in
    full) export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00 ;;
    smoke) export PARTITION=debug WALLTIME=00:14:00 EXP_SUFFIX=xdcsmoke-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
           X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=0" ;;
    screen) export PARTITION=debug WALLTIME=00:26:00 EXP_SUFFIX=screen100-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
            X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0" ;;
esac
EXTRA="$X" exec ./launch.sh train 2 1T
