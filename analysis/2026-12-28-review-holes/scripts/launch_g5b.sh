#!/bin/bash
# Brief G5b (analysis/2026-12-24-paper-program/README.md, "Brief G", G5b: a plain Transformer). From the repo root:
#   [SUBMIT=0] analysis/2026-12-28-review-holes/scripts/launch_g5b.sh smoke|ctl
# Model: the 0.8B recipe (qwen35_text_dense:0.8B: same tokenizer, padded vocabulary 248,192, tied embeddings,
# 24 layers, hidden 1024, SwiGLU 3,584, RMSNorm, init, data, schedule, optimizer) with every layer a standard
# softmax self-attention layer, set by config overrides only (record: G5b_plain.md):
#   experimental_attention_variant=null + linear_attention_freq=null  no Gated DeltaNet layers: MCore's hybrid spec
#                                       builds the standard TE attention spec for all 24 layers
#   attention_output_gate=false         no sigmoid output gate
#   qk_layernorm=false                  no RMSNorm on queries and keys
#   layernorm_zero_centered_gamma=false plain RMSNorm weight (not 1 + w)
#   mtp_num_layers=null                 no multi-token-prediction layer (loss = LM loss only)
#   num_attention_heads=16 num_query_groups=16 kv_channels=64   multi-head attention, head dim 64 = hidden / heads
#   rotary_percent=1.0                  RoPE on the whole head (64 dims; base unchanged, 1e7: the same 64 rotary
#                                       dims and frequencies as the 0.8B's 0.25 x 256)
# Parameters 619,103,232 (embedding 254,148,608; 24 x 15,206,400; final norm 1,024); 96 Muon matrices,
# 364,904,448 values. The 0.8B: 772,714,816 and 101 Muon matrices (518,062,080 values).
# Runs: smoke = 15 steps on debug, no save; ctl = control 1 -> 1,000 (MAX_STEPS=1000 of the 0.8B schedule), seed as
# 5566130 (recipe default), monitor MUON_SPECTRAL=adapt:0:1, recorder GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8,
# checkpoints at 500 and 1,000, validation every 500 steps (16 iterations) as 5566130, no requeue, no resubmission.
# Code: the snapshot src-8f8a7c7111ae of the seed controls 5708350 / 5708354 (SRC_SNAPSHOT: launch.sh does not
# snapshot the working tree, which another worker edits). After each submission:
#   scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"
# Runs from the control's step 500 (2026-12-29), 501 -> 1,000, paired with 5736051, settings of the hybrid round-1 runs
# (launch_g.sh N runs, launch_g_code.sh Xheadlag1 / Xlag1) on snapshot src-24fb4ec5fecd (has schemes N and X), no recorder
# (launch.sh refuses GRADSTAT with XDC_CODEC): NT0.05 / NL0.05 = XDC_CODEC=N:T:0.05 / N:L:0.05; Xheadlag1 / Xlag1 =
# XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:headlag:1 / 5:acc:lag:1. <name>-smoke = 501-515 on debug, no save.
set -euo pipefail
CTL=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gnorms-gdp2-max1000-ppmon-plain
export SBATCH_NO_REQUEUE=1 SRC_SNAPSHOT=src-8f8a7c7111ae MODEL=0.8b MBS=2 EVAL_INTERVAL=500 SAVE_INTERVAL=500 MAX_STEPS=1000
export OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1
PLAIN="model.experimental_attention_variant=null model.linear_attention_freq=null model.attention_output_gate=false"
PLAIN="$PLAIN model.qk_layernorm=false model.layernorm_zero_centered_gamma=false model.mtp_num_layers=null"
PLAIN="$PLAIN model.num_attention_heads=16 model.num_query_groups=16 model.kv_channels=64 model.rotary_percent=1.0"
X="dist.distributed_timeout_minutes=90 $PLAIN"
n=${1:-}; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    smoke) export GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 EXP_SUFFIX=ppmon-plain-smoke PARTITION=debug WALLTIME=00:30:00
           X="$X checkpoint.save=null train.exit_interval=15" ;;
    ctl)   export GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 EXP_SUFFIX=ppmon-plain WALLTIME=${WALLTIME:-02:15:00} ;;
    NT0.05|NL0.05|Xheadlag1|Xlag1)
        export SRC_SNAPSHOT=src-24fb4ec5fecd
        if [[ $n == N* ]]; then export XDC_CODEC=N:${n:1:1}:${n:2}
        else l=${n#X}; export XDC_CODEC=X XDC_CODEC_EF=1 XDC_CODEC_LINK=5:acc:${l%[0-9]}:${l: -1}; fi
        X="$X checkpoint.load=$CTL/checkpoints checkpoint.ckpt_step=500 checkpoint.exit_on_missing_checkpoint=true"
        if [ $smoke = 1 ]; then
            export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=ppmon-plain-gsmoke-from500
            X="$X checkpoint.save=null train.exit_interval=515"
        else
            export EXP_SUFFIX=ppmon-plain-from500 WALLTIME=${WALLTIME:-01:25:00}
        fi ;;
    *) echo "usage: $0 smoke|ctl|NT0.05|NL0.05|Xheadlag1|Xlag1|<codec name>-smoke"; exit 1 ;;
esac
EXTRA="$X" exec ./launch.sh train 2 1T
