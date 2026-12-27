#!/bin/bash
# Brief A1 (analysis/2026-12-25-adaptive-link-codec/BRIEF_A1_adam_part.md + Amendment 1): every launch.sh call of the
# Adam-part runs. From the repo root:
#   [SUBMIT=0] [SRC_SNAPSHOT=src-<hash>] analysis/2026-12-25-adaptive-link-codec/scripts/launch_a1.sh <id>[-smoke|-screen]
# All runs: 0.8B, 2 nodes, two datacenters, from the control 5566130's step-500 checkpoint with the control's command
# (Muon matrices exchanged exactly: no XDC_CODEC) plus XDC_ADAM=<scheme> [XDC_ADAM_EF=1], requeue off, no resubmission.
# SRC_SNAPSHOT unset: launch.sh snapshots the working tree; set it to pin a batch.
#   bench  XDC_ADAM_BENCH=1 (nothing coded; candidates one-step every 5th step); only as bench-smoke
#   Q      Q:4:$A1_Q_VAR, no EF      QS     QS:2, no EF         S      S + EF
#   E      E:$A1_E_ALPHA + EF        V      V:$A1_V_ALPHA + EF  K      K:0.05 + EF (screen only: the negative control)
#   <id>          501 -> 1000 on normal, 2 nodes x 2:30 (exit deadline end - 15 min, USR1 at end - 600 s), checkpoint at 1000
#   <id>-smoke    501-515 on debug, 2 x 0:14 (bench: 0:15), no save
#   <id>-screen   501-600 on debug, 2 x 0:26, no save (train.exit_interval=600)
# Short debug jobs: train.exit_duration_in_mins=0 and EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 (as launch_l1.sh).
# Choices from the bench smoke 5711888 (A1_adam_part.md section 4, data/bench_adam.md): the Q:4 scale variant with the
# lowest one-step update error (g128: e_U / d_noise 0.235; g128h 0.241, max 0.278, sig 0.477), and the alphas at which E
# and V cost 1.5 bits per value of the coded tensor (interpolated in ln alpha: E 1.865, V 1.497).
# V after its smoke 5712103 (V:1.5 + EF): with the residual the rate in the loop is 1.70 bits (mean of 503-515; 1.33 at
# 502, before a residual exists), so alpha was raised to 2 for the full run and the screen: bench slope -0.81 bits per
# unit of ln alpha (V1.4 1.554, V2 1.265) -> 1.70 - 0.81 ln(2 / 1.5) = 1.47 bits expected in the loop.
A1_Q_VAR=${A1_Q_VAR:-g128}
A1_E_ALPHA=${A1_E_ALPHA:-1.87}
A1_V_ALPHA=${A1_V_ALPHA:-2}
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_BINS_EVERY XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1; mode=full
case $n in *-smoke) mode=smoke; n=${n%-smoke} ;; *-screen) mode=screen; n=${n%-screen} ;; esac
need() { [ -n "$1" ] || { echo "set $2 (alpha from the bench: 1.5 bits per value)"; exit 1; }; }
case $n in
    bench) [ $mode = smoke ] || { echo "bench runs only as bench-smoke"; exit 1; }; export XDC_ADAM_BENCH=1 ;;
    Q)  export XDC_ADAM=Q:4:$A1_Q_VAR ;;
    QS) export XDC_ADAM=QS:2 ;;
    S)  export XDC_ADAM=S XDC_ADAM_EF=1 ;;
    E)  need "$A1_E_ALPHA" A1_E_ALPHA; export XDC_ADAM=E:$A1_E_ALPHA XDC_ADAM_EF=1 ;;
    V)  need "$A1_V_ALPHA" A1_V_ALPHA; export XDC_ADAM=V:$A1_V_ALPHA XDC_ADAM_EF=1 ;;
    K)  [ $mode != full ] || { echo "K:0.05 + EF runs only as a smoke / screen (Amendment 1)"; exit 1; }
        export XDC_ADAM=K:0.05 XDC_ADAM_EF=1 ;;
    *) echo "unknown run id $n (bench Q QS S E V K)"; exit 1 ;;
esac
case $mode in
    full) export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00 ;;
    smoke) export PARTITION=debug WALLTIME=00:14:00 EXP_SUFFIX=xdcsmoke-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
           [ $n != bench ] || export WALLTIME=00:15:00
           X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=0" ;;
    screen) export PARTITION=debug WALLTIME=00:26:00 EXP_SUFFIX=screen100-from500 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
            X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0" ;;
esac
EXTRA="$X" exec ./launch.sh train 2 1T
