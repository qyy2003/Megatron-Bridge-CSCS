#!/bin/bash
# Brief H (ICML final hole-closing runs; analysis/2026-12-31-icml-debug-holes/README.md is the lead's, this worker's record
# is H_runs.md). Debug partition only: 8 nodes x 0:30, the 0.8B -fast8 frame of launch_n.sh / launch_s5.sh (two
# datacenters GLOBAL_DP=2, DP 32, MBS 2, GBS 512, monitor adapt:0:1 with gain 0, no save, no evaluation, requeue off, no
# resubmission). nid006554 excluded at submission by the brief-N sbatch shim (put first in PATH here). From anywhere:
#   [SUBMIT=0] [SRC_SNAPSHOT=src-24fb4ec5fecd] analysis/2026-12-31-icml-debug-holes/scripts/launch_h.sh <id>
# Source snapshot: src-24fb4ec5fecd (schemes B, E, K, N, S, SB, X; train/perbin.py) for every Wave 1 id.
#   id          what                                                                                    steps
#   H1          control: no codec, exact gradients, from 5566130's step 500 (same-frame 8-node control)  501 -> 1,000
#   H1r         H1 under its own run name (5771225 built its code snapshot in the job: 15 min, reached ~650)
#   H2          linear 10x decay control (= D2 5710664's schedule: 3e-4 at 2,000 -> 3e-5 at 2,500) from the
#               horizon control 5707219's step 2,000, GRADSTAT=1 (gradient copies) + PERBIN=2440:48;
#               stops after the window (train.exit_interval=2488)                                       2,001 -> 2,488
#   H3-K0.26    K:0.26 + EF (top-k, natural compression; ~1.42 bits by the K:0.15 = 0.95 bit accounting)  501 -> ~990
#   H3-E3.0     E:3.0 + EF (~1.0 bit; Laplace model calibrated on E:1.89 = 1.423 bits gives 1.03)        501 -> ~990
#   H3-E3.0r    H3-E3.0 under its own run name (5771723 slowed to ~33 s/step after step ~560, reached 633)
#   H3-E1.1     E:1.1 + EF (~2.0 bits; the same model gives 1.99)                                       501 -> ~990
#   H3-B0.4     B:0.4 + EF (~2.0 bits)                                                                  501 -> ~990
#   H4-ctl      seed 4321: decay control from 5708350's step 1,000, linear 3e-4 -> 3e-5 over 1,001-1,500  1,001 -> 1,500
#   H4-headlag  the same with X + EF + 5:acc:headlag:1 (head one step late, exact gradients)            1,001 -> ~1,480
#   H4-lag      the same with X + EF + 5:acc:lag:1 (bulk one step late, exact gradients)                1,001 -> ~1,480
# Decay as launch_d2.sh / launch_g_code.sh: scheduler lengths in units of the final batch 2,560 (the batch is 512 until step
# 3,577), MAX_STEPS=3000 (the horizon control's), MUON_ADAPT_STEP0 = the start step. Codec runs: 501 is the warm-up
# (exact exchange); the codec state is not in a checkpoint (restarts at the first step).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
export PATH=$ROOT/analysis/2026-12-30-nsdi-wan-systems/scripts/bin:$PATH   # sbatch shim: --exclude=...,nid006554
SNAP=src-24fb4ec5fecd
[ -z "${SRC_SNAPSHOT:-}" ] || [ "$SRC_SNAPSHOT" = $SNAP ] || { echo "Wave 1 pins SRC_SNAPSHOT=$SNAP"; exit 1; }
export SRC_SNAPSHOT=$SNAP
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0), checkpoints 500 and 1,000
HCTL=$R-gdp2-max3000-ppmon-from1000                     # horizon control 5707219, checkpoints 2,000, 2,500, 3,000
S4321=$R-gnorms-gdp2-max1000-ppmon-seed4321             # seed-4321 control 5708350, checkpoints 500 and 1,000
unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_SNAP XDC_CODEC_LEAN XDC_ADAM \
      XDC_ADAM_EF XDC_ADAM_LINK GRADSTAT GRADSTAT_LAGS GRADSTAT_TRACE PERBIN GBS GBS_RAMP LR MIN_LR WARMUP EVAL_ITERS \
      MUON_ADAPT_STEP0 SAVE_STEPS
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
export EVAL_INTERVAL=100000 FINAL_EVAL=0 SAVE_INTERVAL=100000 MAX_STEPS=1000
export PARTITION=debug WALLTIME=00:30:00 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
from() { echo "checkpoint.load=$1/checkpoints checkpoint.ckpt_step=$2 checkpoint.exit_on_missing_checkpoint=true"; }
decay() {   # decay <S0> <S1>: linear from max_lr at step S0 to min_lr (3e-5) at step S1 (launch_d2.sh)
    echo "scheduler.lr_decay_style=linear scheduler.lr_warmup_iters=$(($1 * 512 / 2560)) scheduler.lr_decay_iters=$(($2 * 512 / 2560))"
}
n=${1:?usage: launch_h.sh <id>}
X="dist.distributed_timeout_minutes=90 checkpoint.save=null train.exit_duration_in_mins=0"
case $n in
    H1)         export EXP_SUFFIX=hfast8-from500; X="$X $(from $CTL 500)" ;;
    H1r)        export EXP_SUFFIX=hfast8r-from500; X="$X $(from $CTL 500)" ;;   # H1 again: 5771225 lost 15 min to an in-job code build
    H2)         export GRADSTAT=1 PERBIN=2440:48 MAX_STEPS=3000 MUON_ADAPT_STEP0=2000 EXP_SUFFIX=hfast8-decay-from2000
                X="$X $(from $HCTL 2000) $(decay 2000 2500) train.exit_interval=2488" ;;
    H3-K0.26)   export XDC_CODEC=K:0.26 XDC_CODEC_EF=1 EXP_SUFFIX=hfast8-from500; X="$X $(from $CTL 500)" ;;
    H3-E3.0)    export XDC_CODEC=E:3.0 XDC_CODEC_EF=1 EXP_SUFFIX=hfast8-from500; X="$X $(from $CTL 500)" ;;
    H3-E3.0r)   export XDC_CODEC=E:3.0 XDC_CODEC_EF=1 EXP_SUFFIX=hfast8r-from500; X="$X $(from $CTL 500)" ;;   # E3.0 again: 5771723 slowed to ~33 s/step after ~560 (reached 633)
    H3-E1.1)    export XDC_CODEC=E:1.1 XDC_CODEC_EF=1 EXP_SUFFIX=hfast8-from500; X="$X $(from $CTL 500)" ;;
    H3-B0.4)    export XDC_CODEC=B:0.4 XDC_CODEC_EF=1 EXP_SUFFIX=hfast8-from500; X="$X $(from $CTL 500)" ;;
    H4-ctl|H4-headlag|H4-lag)
        case $n in
            H4-headlag) export XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:headlag:1 ;;
            H4-lag)     export XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:lag:1 ;;
        esac
        export MAX_STEPS=3000 MUON_ADAPT_STEP0=1000 EXP_SUFFIX=hfast8-decay-seed4321-from1000
        X="$X rng.seed=4321 $(from $S4321 1000) $(decay 1000 1500) train.exit_interval=1500" ;;
    *) echo "unknown id $n (H1 H1r H2 H3-K0.26 H3-E3.0 H3-E3.0r H3-E1.1 H3-B0.4 H4-ctl H4-headlag H4-lag)"; exit 1 ;;
esac
cd "$ROOT"
EXTRA="$X" exec ./launch.sh train 8 1T
