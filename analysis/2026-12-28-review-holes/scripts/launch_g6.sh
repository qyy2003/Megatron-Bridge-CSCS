#!/bin/bash
# Brief G6 (analysis/2026-12-24-paper-program/README.md, "Brief G", G6): AdamW learning-rate controls. From anywhere:
#   [SUBMIT=0] analysis/2026-12-28-review-holes/scripts/launch_g6.sh lr2x|lrhalf|lr4x|lr2x-smoke|ctl
# Every entry = the AdamW run 5709399 (job script logs/*-5709399.sbatch; D1, analysis/2026-12-24-adam-profiles-decay):
# 0.8B, 1 node / 4 ranks, OPTIMIZER=adam (distributed AdamW, ZeRO-1, GLOBAL_DP=1), MBS 2, the recipe's seed 1234,
# MAX_STEPS=1050 (so the same 1,050-step training index ce0497fba022... is loaded: the same batches), validation at
# 500 and 1,000, ADAMSTAT=1 (recorder; training unchanged), source snapshot src-0290c88a8b39, no optional patch set,
# requeue off, no resubmission. Not kept from 5709399: the trace windows (ADAMSTAT_TRACE, 201 GB of instrument data).
#   lr2x        LR=6e-4 (twice 5709399's peak 3e-4), steps 1-1,000 (train.exit_interval=1000), checkpoints 500, 1,000
#   lrhalf      LR=1.5e-4 (half), otherwise as lr2x
#   lr4x        LR=1.2e-3 (four times; 2026-12-29: 3e-4 and 6e-4 left the optimum unbracketed), as lr2x, wall time 5:00
#   lr2x-smoke  lr2x on debug for 15 steps, no checkpoint (checkpoint.save=null, so no SAVE_STEPS)
#   ctl         5709399's own rate (3e-4) with checkpoints 500, 1,000: the paired control of AdamW noise runs.
#               NOT submitted in G6 (scheme N cannot run on the AdamW path without > 1 day of code; G6_adamw.md):
#               SUBMIT=1 needs G6_CTL_OK=1.
# LR sets only optimizer.lr (the peak). Unchanged: optimizer.min_lr 3e-5, the warmup (256,000 samples = 500 steps at
# 512: scheduler.lr_warmup_iters=100 in units of the final batch 2,560), lr_decay_iters 95,368 (cosine), the
# scheduler's weight decay 0.033 (decoupled: the decay per step is lr x 0.033, so it scales with the rate).
# Distinct run names (EXP_SUFFIX *-g6*): nothing of 5709399 (…-max1050-adamtrace) is touched.
# After each submission: scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
set -euo pipefail
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
export SRC_SNAPSHOT=src-0290c88a8b39 OPTIMIZER=adam MODEL=0.8b MBS=2 NETLOG=0 MAX_STEPS=1050 EVAL_INTERVAL=500
export SAVE_INTERVAL=2000 ADAMSTAT=1 EXIT_MARGIN_MINS=4 EXIT_SIGNAL_SECS=180 MAX_RESUBMITS=0 SBATCH_NO_REQUEUE=1
X="checkpoint.most_recent_k=-1 train.exit_duration_in_mins=0 dist.distributed_timeout_minutes=30"
case ${1:-} in
    lr2x)   export LR=6e-4   EXP_SUFFIX=lr2x-g6   SAVE_STEPS=500,1000 PARTITION=normal WALLTIME=05:15:00; X="$X train.exit_interval=1000" ;;
    lr4x)   export LR=1.2e-3 EXP_SUFFIX=lr4x-g6   SAVE_STEPS=500,1000 PARTITION=normal WALLTIME=05:00:00; X="$X train.exit_interval=1000" ;;
    lrhalf) export LR=1.5e-4 EXP_SUFFIX=lrhalf-g6 SAVE_STEPS=500,1000 PARTITION=normal WALLTIME=05:15:00; X="$X train.exit_interval=1000" ;;
    lr2x-smoke) export LR=6e-4 EXP_SUFFIX=lr2x-g6smoke PARTITION=debug WALLTIME=00:20:00; X="$X checkpoint.save=null train.exit_interval=15" ;;
    ctl)    [ "${SUBMIT:-1}" = 0 ] || [ "${G6_CTL_OK:-0}" = 1 ] || { echo "ctl: not part of G6's submissions (set G6_CTL_OK=1)"; exit 1; }
            export EXP_SUFFIX=g6ctl SAVE_STEPS=500,1000 PARTITION=normal WALLTIME=05:15:00; X="$X train.exit_interval=1000" ;;
    *) echo "usage: $0 lr2x|lrhalf|lr4x|lr2x-smoke|ctl"; exit 1 ;;
esac
EXTRA="$X" exec ./launch.sh train 1 1T
