#!/bin/bash
# Brief B (analysis/2026-12-24-paper-program): every launch.sh call of the band-drop, band-noise (B1), clock-map (B4) and
# baseline (B2) runs. From the repo root:
#   [SUBMIT=0] [DEPENDENCY=afterok:<job>] [SRC_SNAPSHOT=src-<hash>] analysis/2026-12-24-band-noise-baselines/scripts/launch_b.sh <name>[-smoke]
# <name>-smoke = the same configuration for steps 501-515 on debug (no save). All runs: 0.8B, 2 nodes, two datacenters,
# from the control 5566130's step-500 checkpoint, requeue off, no resubmission. SRC_SNAPSHOT unset: launch.sh snapshots
# the working tree; set it to pin every job of a batch to one snapshot.
#   band0.5, band0.1           MUON_SPECTRAL=band:<lo>:1:0 (replaces the monitor, as Brief A's damp), 501-1000, 2:30
#   band0.5cont, band0.1cont   the same band drop continued 1,001-1,500 from the run's own step-1,000 checkpoint, with
#                              MAX_STEPS=3000 as the horizon control (5707219, its pair on the same batches) and
#                              train.exit_interval=1500; 2:00. Programme README, change 1 of 2026-12-25 (slope over
#                              801-1,000 still non-zero). Smoke: 1,001-1,015. Snapshot of the band runs: src-5a34f5648819
#   N<group><lambda>           XDC_CODEC=N:<group>:<lambda> (B1: NT0.05 NU0.05 NM0.05 NL0.05 NW0.05 NT0.2 NL0.2), 501-1000, 2:30
#   ck<k>h<h>                  B:1.4 + EF + XDC_CODEC_CLOCK=<k>:<h>:hold (B4: ck2h2 ck2h10 ck4h10 ck4h25 ck4h50 ck8h50),
#                              501-700 (train.exit_interval=700), 1:15
#   ck4h25full                 B:1.4 + EF + 4:25:hold + XDC_CODEC_BINS_EVERY=5, 501-1000, 2:30 (programme README, change 3 of
#                              2026-12-25; needs a snapshot with the B3 accounting: src-0214db179734 or later; its smoke
#                              runs to step 520 so that one CSV row, 517, falls on a step that sends the bulk)
#   S, K0.05, K0.15, R0.072    B2 baselines with error feedback: XDC_CODEC=S / K:<frac> / R:<frac> + XDC_CODEC_EF=1,
#                              501-1000, 2:30 (R:0.072 = 1.417 bits/value on the 0.8B parts, as B:1.4 + EF)
#   Bacct-smoke, Blean-smoke   B:1.4 + EF with the B3 accounting (XDC_CODEC_BINS_EVERY=5 XDC_CODEC_RC_EVERY=5) / lean mode
#                              (XDC_CODEC_LEAN=1), 501-515 only; own run names (the options have no run-name tag)
set -euo pipefail
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
CTL=$R-gdp2-max1000-ppmon                               # control 5566130 (seed 0)
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    band0.5|band0.1) export MUON_SPECTRAL=band:${n#band}:1:0 EXP_SUFFIX=from500 WALLTIME=02:30:00; SMOKE_SUFFIX=smoke-from500 ;;
    band0.5cont|band0.1cont) lo=${n#band}; lo=${lo%cont}
        export MUON_SPECTRAL=band:$lo:1:0 MAX_STEPS=3000 EXP_SUFFIX=from1000-to1500 WALLTIME=02:00:00
        SMOKE_SUFFIX=smoke-from1000; SMOKE_END=1015
        X="dist.distributed_timeout_minutes=90 checkpoint.load=${R%-adapt0x1}-band${lo}to1x0-gdp2-max1000-from500/checkpoints checkpoint.ckpt_step=1000 checkpoint.exit_on_missing_checkpoint=true"
        [ $smoke = 1 ] || X="$X train.exit_interval=1500" ;;
    N[TUMLW]0.05|N[TL]0.2) export XDC_CODEC=N:${n:1:1}:${n:2} EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=xdcsmoke-from500 ;;
    ck2h2|ck2h10|ck4h10|ck4h25|ck4h50|ck8h50)
        k=${n#ck}; h=${k#*h}; k=${k%h*}
        export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_CLOCK=$k:$h:hold EXP_SUFFIX=ppmon-from500-to700 WALLTIME=01:15:00
        SMOKE_SUFFIX=xdcsmoke-from500; [ $smoke = 1 ] || X="$X train.exit_interval=700" ;;
    ck4h25full)   # plan change 3 of 2026-12-25: 4:25:hold at full length (501-1000), per-bin CSV every 5 coded steps.
        # Every 5, not the programme's 10: the CSV rows fall on steps 502 + 5 m and the bulk is sent on 505 + 4 j, so with
        # an even interval no row ever holds the bulk (smoke 5710626); with 5 every fourth row does (517, 537, ...).
        export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_CLOCK=4:25:hold XDC_CODEC_BINS_EVERY=5
        export EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00; SMOKE_SUFFIX=acct5smoke-from500; SMOKE_END=520 ;;
    S|K0.05|K0.15|R0.072)
        c=${n:0:1}; f=${n:1}; export XDC_CODEC=$c${f:+:$f} XDC_CODEC_EF=1 EXP_SUFFIX=ppmon-from500 WALLTIME=02:30:00
        SMOKE_SUFFIX=xdcsmoke-from500 ;;
    Bacct|Blean)
        [ $smoke = 1 ] || { echo "$n: smoke only"; exit 1; }
        export XDC_CODEC=B:1.4 XDC_CODEC_EF=1
        if [ $n = Bacct ]; then export XDC_CODEC_BINS_EVERY=5 XDC_CODEC_RC_EVERY=5; SMOKE_SUFFIX=acctsmoke-from500
        else export XDC_CODEC_LEAN=1; SMOKE_SUFFIX=leansmoke-from500; fi ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$SMOKE_SUFFIX
    X="$X checkpoint.save=null train.exit_interval=${SMOKE_END:-515}"
fi
EXTRA="$X" exec ./launch.sh train 2 1T
