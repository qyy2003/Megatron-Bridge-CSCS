#!/bin/bash
# Nesthead look-ahead at 9B and 35B-A3B (WORKLOG 62; the 0.8B arms are launch_l3.sh REF / G1 / D1 / D2 [-fast8]). The four
# arms of WORKLOG 59 / 62 on each scale's codec frame (B:1.4 + EF): REF = perfect link, standard Nesterov; G1 = bulk one step
# late (XDC_CODEC_LINK=5:acc:lag:1); D1 = MUON_SPECTRAL=nesthead:0.05:2 (top 5% of buf's directions plain Nesterov, two-step
# look-ahead in the bulk), no lag; D2 = D1 + 5:acc:lag:1. From the repository root:
#   [SUBMIT=0] [FORCE=1] [WALLTIME=h:mm:ss] SRC_SNAPSHOT=src-<hash> analysis/2026-12-25-adaptive-link-codec/scripts/launch_nh.sh <scale>-<arm>[-smoke]
# scale 9B: brief C's frame (analysis/2026-12-24-codec-9b/scripts/launch_c.sh): control 5594477 (4 nodes, TP 1, PP 2, MBS 1,
#   two instances, GBS 512 on the ramp's first stage), from 5567307's step-500 checkpoint, codec in lean mode with the per-bin
#   CSV every 10 coded steps = REF 5709255 (B:1.4 + EF lean, 501 -> 1,000). REF and G1 keep the control's monitor adapt:0:1,
#   K = 4; the D arms replace it by nesthead (as launch_l3.sh's D arms replace adapt:0:1).
# scale 35B4096 / 35B512: 35B-A3B from 5577149's step-1,500 checkpoint (8 nodes, TP 1, PP 2, EP 4, ETP 1, MBS 1, two
#   instances): 35B4096 = 5594476's frame (GBS_RAMP=none GBS=4096 WARMUP=62, budget 59605 -> lr_decay 59,605 x 4,096 samples),
#   35B512 = 5594474's frame (GBS 512 on the 1T ramp). Which batch is right for 35B is not settled in the documents (WORKLOG
#   62), so both frames have ids. REF and G1 keep the controls' monitor adapt:0:1, K = 24.
# Lean mode: since 2026-12-27 (WORKLOG 62, part D) lean takes XDC_CODEC_LINK=<h>:acc:lag:<d> (no acc / D_send, late-bulk ring
#   in pinned host memory; unit test 5726806 ALL PASSED: lean + lag = non-lean bitwise), so 9B G1 and D2 run in lean mode on REF
#   5709255's 4-node frame. The 35B G1 / D2 ids still run without lean (35B not settled, WORKLOG 62) and stop before the
#   submission unless FORCE=1; SUBMIT=0 always writes the script.
# 9B-REF exists (5709255): SUBMIT=0 only (token check against its script). No 35B arm exists (the codec never ran on 35B-A3B).
# Codec-free arms on 35B4096 (2026-12-27, WORKLOG 63): the bulk one step late emulated in the optimizer
#   (MUON_SPECTRAL=nesthead:<frac>:<k>:1, no XDC_CODEC* at all), against the control 5594476 itself (adapt:0:1, K = 24):
#   OG1 = nesthead:0.05:1:1 (plain Nesterov, bulk 1 late), OD1 = nesthead:0.05:2 (look-ahead k 2 on time), OD2 =
#   nesthead:0.05:2:1 (k 2, bulk 1 late). Smoke as above (1501-1505); long = normal, 1501 -> 1,600 with train_iters 1,600
#   exactly as 5594476 (every step pairs with it), no save, WALLTIME default 3:15 (5594476: 2:57:40 for 100 steps).
# Codec-free arms with the head in the prev basis (2026-12-27, WORKLOG 64: head from mu^2 M_(n-1) + (1 - mu^2) G_(n-1)):
#   PG1 = nesthead:0.05:1:1:prev (plain Nesterov, bulk 1 late), PD2 = nesthead:0.05:2:1:prev (k 2, bulk 1 late); otherwise
#   as OG1 / OD2 (35B4096 only, 1501 -> 1,600, no save). Long runs submitted with WALLTIME=4:00:00 (smoke 5727350's step times).
# modes:
#   <id>-smoke   debug, ~15 steps (9B 501-515, 4 x 0:30; 35B4096 1501-1505, 35B512 1501-1515, 8 x 0:30), no save; train_iters
#                as the frame's control (9B 1,000, 35B 1,600), so the step-1/1501 loss pairs with 5594477 / 5594476 / 5594474
#   <id>         long run on normal: 9B 501 -> 1,000 (500 steps, REF's window, checkpoint at 1,000); 35B 1501 -> 1,950
#                (450 steps; train_iters 1,950 builds another data index than the controls', so the four 35B arms pair
#                with each other, not with 5594474 / 5594476). WALLTIME defaults from the smokes' step times (WORKLOG 62).
set -euo pipefail
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
scale=${n%-*}; arm=${n##*-}
case $arm in REF|G1|D1|D2|OG1|OD1|OD2|PG1|PD2) ;; *) echo "unknown arm in $1 (ids: {9B,35B4096,35B512}-{REF,G1,D1,D2}[-smoke], 35B4096-{OG1,OD1,OD2,PG1,PD2}[-smoke])"; exit 1 ;; esac
export SBATCH_NO_REQUEUE=1 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 EVAL_INTERVAL=2000 FINAL_EVAL=0
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP XDC_CODEC_SNAP XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK XDC_CODEC_RC_EVERY MUON_ADAPT_EVERY MUON_ADAPT_STEP0 GBS GBS_RAMP WARMUP
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=10
case $arm in G1|D2) export XDC_CODEC_LINK=5:acc:lag:1 XDC_CODEC_LEAN=0 ;; *) export XDC_CODEC_LEAN=1 ;; esac
[ $scale != 9B ] || export XDC_CODEC_LEAN=1   # 9B: lean in every arm (lag:1 in lean mode since 2026-12-27)
codec=1
case $arm in O*|PG1|PD2) codec=0   # codec-free arms (35B4096 only): no XDC_CODEC* at all
    [ "$n" = "35B4096-$arm" ] || { echo "$1: the codec-free arms OG1 / OD1 / OD2 / PG1 / PD2 are coded for 35B4096 only"; exit 1; }
    unset XDC_CODEC XDC_CODEC_EF XDC_CODEC_BINS_EVERY XDC_CODEC_LEAN XDC_CODEC_LINK ;;
esac
case $scale in
    9B)
        CK=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon   # 5567307
        export MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 SAVE_INTERVAL=500
        NODES=4; BUDGET=1T; FIRST=500; ADAPT_K=4; SMOKE_LAST=515; LONG_WALLTIME=05:15:00
        X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
        TAG=from500 ;;
    35B4096|35B512)
        CK=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1500-ppmon-constlr-from1000   # 5577149
        export MODEL=35b-a3b MBS=1
        NODES=8; FIRST=1500; ADAPT_K=24; LONG_WALLTIME=20:00:00
        X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=1500"
        if [ $scale = 35B4096 ]; then
            export GBS_RAMP=none GBS=4096 WARMUP=62; BUDGET=59605; SMOKE_LAST=1505; TAG=gbs4096-from1500
        else
            BUDGET=1T; SMOKE_LAST=1515; LONG_WALLTIME=05:30:00; TAG=gbs512-from1500
        fi
        if [ $smoke = 1 ] || [ $codec = 0 ]; then export MAX_STEPS=1600 SAVE_INTERVAL=100; else export MAX_STEPS=1950 SAVE_INTERVAL=150; fi
        [ $codec = 1 ] || LONG_WALLTIME=03:15:00 ;;
    *) echo "unknown scale in $1 (9B, 35B4096, 35B512)"; exit 1 ;;
esac
case $arm in
    REF|G1) export MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=$ADAPT_K MUON_ADAPT_STEP0=$FIRST ;;
    D1|D2) export MUON_SPECTRAL=nesthead:0.05:2 ;;
    OG1) export MUON_SPECTRAL=nesthead:0.05:1:1 ;;
    OD1) export MUON_SPECTRAL=nesthead:0.05:2 ;;
    OD2) export MUON_SPECTRAL=nesthead:0.05:2:1 ;;
    PG1) export MUON_SPECTRAL=nesthead:0.05:1:1:prev ;;
    PD2) export MUON_SPECTRAL=nesthead:0.05:2:1:prev ;;
esac
if [ $scale = 9B ] && [ $arm = REF ]; then   # exists: 5709255 (same codec arithmetic; lean = non-lean bitwise in training)
    [ "${SUBMIT:-1}" = 0 ] || { echo "9B-REF exists (5709255): SUBMIT=0 only"; exit 1; }
    export EXP_SUFFIX=ppmon-fix-from500-nhcheck WALLTIME=06:15:00   # own name: never overwrite 5709255's logs/<name>.sbatch
    EXTRA="$X" exec ./launch.sh train $NODES $BUDGET
fi
if [ "${XDC_CODEC_LEAN:-1}" = 0 ] && [ "${SUBMIT:-1}" != 0 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "$1: XDC_CODEC_LINK needs the codec without lean mode, which does not fit on the $scale frame (WORKLOG 62); FORCE=1 to submit anyway"; exit 1
fi
if [ $smoke = 1 ]; then
    # 9B / 35B need ~15 min to the first step: launch.sh's defaults (deadline end - 15 min, USR1 at end - 600 s, exit duration
    # WALLTIME - 15) would stop a smoke at once; the exit deadline (end - 2 min) only lowers the exit duration
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=nhsmoke-$TAG EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
    X="$X checkpoint.save=null train.exit_interval=$SMOKE_LAST train.exit_duration_in_mins=28"
else
    export PARTITION=normal WALLTIME=${WALLTIME:-$LONG_WALLTIME} EXP_SUFFIX=nh-$TAG
    [ $codec = 1 ] || X="$X checkpoint.save=null"   # codec-free long arms: 1501 -> 1,600, no save
fi
EXTRA="$X" exec ./launch.sh train $NODES $BUDGET
