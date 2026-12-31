#!/bin/bash
# Brief G (analysis/2026-12-24-paper-program/README.md, "Brief G"), G5a and G5c: the runs that start from initialization.
# Record: analysis/2026-12-28-review-holes/G5_scratch.md. From anywhere:
#   [SUBMIT=0] analysis/2026-12-28-review-holes/scripts/launch_g5.sh <name>[-smoke]
# <name>-smoke = the same configuration for steps 1-15 on debug (no save, own run name). All runs: 0.8B, 2 nodes, two
# datacenters (OPTIMIZER=muon-zero1 GLOBAL_DP=2), seed 0, requeue off, no resubmission, monitor MUON_SPECTRAL=adapt:0:1,
# validation every 500 steps, everything else as the seed-0 control 5566130. Every job is pinned to an existing source
# snapshot (SRC_SNAPSHOT): other workers edit the main tree, so launch.sh must not snapshot the working tree.
#   G5a controls  lr1.5e-4, lr6e-4: from scratch, 1 -> 1,000, peak learning rate optimizer.lr (launch.sh LR=) 1.5e-4 /
#                 6e-4 instead of the recipe's 3e-4; min_lr 3e-5, cosine decay over 95,368 final-size batches
#                 (244,142,080 samples), warmup 256,000 samples (500 steps at GBS 512) from 0 unchanged. GRADSTAT=norms
#                 GRADSTAT_LAGS=1,2,4,8 (as the seed controls 5708350 / 5708354, launch_a.sh s<seed>-ctl), checkpoints
#                 at 500 and 1,000; snapshot src-8f8a7c7111ae (5708350's); pair 5566130 (same batches; the loss at step 1
#                 is 5566130's, the learning rate is exactly LR / 3e-4 times 5566130's during warmup)
#   G5c codec     SB-scratch, B-scratch: XDC_CODEC=SB / B:1.4 with XDC_CODEC_EF=1 from step 1 (no checkpoint), 1 -> 1,000,
#                 options as the seed-0 codec runs 5726057 (SB) / 5598743 (B:1.4) except the start, checkpoint at 1,000
#                 only (SAVE_INTERVAL=1000); accounting XDC_CODEC_BINS_EVERY=5: xdc_nb CSV (per rank bin of the shadow
#                 N*'s basis: |dN_b|^2, |N_b|^2, |dg_b|^2, |g_b|^2) every 5th coded step, for B also B3's xdc_bins
#                 (for the step at which the head becomes stable, G5_scratch.md); snapshot src-24fb4ec5fecd (the merged
#                 tree with SB, G_code.md); pair 5566130 (step 1 is the codec's exact warm-up exchange: loss = 5566130's)
#   G5a from 500  lr<rate>-NT0.05, lr<rate>-NL0.05 (XDC_CODEC=N:T:0.05 / N:L:0.05, as launch_g.sh / 5707434, 5707437),
#                 lr<rate>-headlag1, lr<rate>-lag1 (head late / bulk late on exact gradients: X + EF +
#                 XDC_CODEC_LINK=5:acc:headlag:1 / 5:acc:lag:1, G1's frame, as launch_g_code.sh Xheadlag1 / Xlag1 = 5734157,
#                 5734158), rate 1.5e-4 or 6e-4: 501 -> 1,000 from that control's step-500 checkpoint (5735456 / 5735457),
#                 LR = the control's, no recorder (launch.sh refuses GRADSTAT with XDC_CODEC), checkpoint at 1,000;
#                 snapshot src-24fb4ec5fecd (has schemes N and X); pair: the control of that rate. Refuses to submit before
#                 the control's iter_0000500 is complete (tracker >= 500 and .metadata written).
#   G5a top-1% share  share-lr1.5e-4, share-lr6e-4, share-lr3e-4, share-plain: X + EF + XDC_CODEC_LINK=5:acc:per:1
#                 (nothing late: exact gradients, as launch_g_code.sh Xper1) with XDC_CODEC_BINS_EVERY=10 (xdc_nb: |g_b|^2
#                 per rank bin of N*'s basis), steps 501-600 from the step-500 checkpoint of 5735456 / 5735457 / 5566130 /
#                 the plain-Transformer control 5736051 (PLAIN = launch_g5b.sh's ten model overrides), no save; debug 2 x
#                 0:30 (PARTITION=normal possible) with EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 train.exit_duration_in_mins=0
#                 (the train defaults would stop a 0:30 job before step 600); snapshot src-24fb4ec5fecd.
# Refuses to submit into a run directory where a job has run already (logs/sbatch-*.sh there).
# After each submission: scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
set -euo pipefail
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
export SBATCH_NO_REQUEUE=1 MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
X="dist.distributed_timeout_minutes=90"; FIRST=0
PLAIN="model.experimental_attention_variant=null model.linear_attention_freq=null model.attention_output_gate=false"
PLAIN="$PLAIN model.qk_layernorm=false model.layernorm_zero_centered_gamma=false model.mtp_num_layers=null"
PLAIN="$PLAIN model.num_attention_heads=16 model.num_query_groups=16 model.kv_channels=64 model.rotary_percent=1.0"
n=${1:?usage: launch_g5.sh <name>[-smoke]}; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    lr1.5e-4|lr6e-4|lr1.2e-3)   # lr1.2e-3 (2026-12-29): the bracket above 6e-4, as lr6e-4 but 2:45 (controls took 2:26-2:28)
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-8f8a7c7111ae} LR=${n#lr} GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8
        export EXP_SUFFIX=ppmon-$n WALLTIME=03:30:00; [ $n = lr1.2e-3 ] && export WALLTIME=02:45:00
        RD=$R-gnorms-gdp2-max1000-ppmon-$n ;;
    SB-scratch|B-scratch)
        c=${n%-scratch}; [ $c = B ] && c=B:1.4
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-24fb4ec5fecd} XDC_CODEC=$c XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=5
        export SAVE_INTERVAL=1000 EXP_SUFFIX=ppmon-scratch
        if [ $c = SB ]; then export WALLTIME=03:30:00; else export WALLTIME=04:00:00; fi
        RD=$R-xdc${c//:/}ef-gdp2-max1000-ppmon-scratch ;;
    lr1.5e-4-NT0.05|lr1.5e-4-NL0.05|lr1.5e-4-headlag1|lr1.5e-4-lag1|lr6e-4-NT0.05|lr6e-4-NL0.05|lr6e-4-headlag1|lr6e-4-lag1)
        case $n in lr1.5e-4-*) rate=1.5e-4 ;; *) rate=6e-4 ;; esac
        v=${n#lr$rate-}
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-24fb4ec5fecd} LR=$rate EXP_SUFFIX=ppmon-lr$rate-from500 WALLTIME=01:50:00
        case $v in
            NT0.05|NL0.05) export XDC_CODEC=N:${v:1:1}:${v:2}; tag=xdcN${v:1} ;;
            *) export XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:${v%1}:1; tag=xdcXef-lk5a$v ;;
        esac
        CK=$R-gnorms-gdp2-max1000-ppmon-lr$rate/checkpoints; FIRST=500
        X="$X checkpoint.load=$CK checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
        if [ "${SUBMIT:-1}" != 0 ] && { [ "$(cat "$CK/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0)" -lt 500 ] \
                || [ ! -f "$CK/iter_0000500/.metadata" ]; }; then
            echo "$n: $CK has no complete iter_0000500 yet"; exit 1
        fi
        RD=$R-$tag-gdp2-max1000-$EXP_SUFFIX ;;
    share-lr1.5e-4|share-lr6e-4|share-lr3e-4|share-plain)
        [ $smoke = 0 ] || { echo "$n: no smoke variant (it is a 100-step debug run)"; exit 1; }
        w=${n#share-}
        export SRC_SNAPSHOT=${SRC_SNAPSHOT:-src-24fb4ec5fecd} XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:per:1
        export XDC_CODEC_BINS_EVERY=10 PARTITION=${PARTITION:-debug} WALLTIME=00:30:00 EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60
        case $w in
            lr1.5e-4|lr6e-4) export LR=${w#lr} EXP_SUFFIX=ppmon-$w-share-from500; CK=$R-gnorms-gdp2-max1000-ppmon-$w/checkpoints ;;
            lr3e-4) export EXP_SUFFIX=ppmon-share-from500; CK=$R-gdp2-max1000-ppmon/checkpoints ;;
            plain) export EXP_SUFFIX=ppmon-plain-share-from500; CK=$R-gnorms-gdp2-max1000-ppmon-plain/checkpoints; X="$X $PLAIN" ;;
        esac
        X="$X checkpoint.load=$CK checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
        X="$X checkpoint.save=null train.exit_interval=600 train.exit_duration_in_mins=0"
        RD=$R-xdcXef-lk5aper1-gdp2-max1000-$EXP_SUFFIX ;;
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=$EXP_SUFFIX-smoke
    RD=$RD-smoke
    X="$X checkpoint.save=null train.exit_interval=$((FIRST + 15))"
fi
if [ "${SUBMIT:-1}" != 0 ] && ls "$RD"/logs/sbatch-*.sh >/dev/null 2>&1; then
    echo "$n: a job has run in $RD already; not submitting into it"; exit 1
fi
EXTRA="$X" exec ./launch.sh train 2 1T
