#!/bin/bash
# Brief N, part N2a (worker B, 2026-12-30): 9B timing asymmetry, bulk one step late (lag:1) against the head one step
# late (headlag:1), on brief C's 9B frame. The environment is launch_nh.sh's 9B-G1 / 9B-G1-smoke
# (analysis/2026-12-25-adaptive-link-codec/scripts/launch_nh.sh, WORKLOG 62): control 5594477 (4 nodes, TP 1, PP 2, MBS 1,
# two instances, GBS 512 on the ramp's first stage, monitor adapt:0:1 K = 4), from 5567307's step-500 checkpoint, codec
# B:1.4 + EF in lean mode with the per-bin CSV every 10 coded steps (reference 5709255 = the same without a link).
# Differences to launch_nh.sh: own EXP_SUFFIX (n2a-from500 / n2asmoke-from500), so no record file logs/<job>.sbatch and no
# run directory of an earlier job is written (launch_nh.sh's SUBMIT=0 rewrites those of 5727304 / 5727305); the code is
# pinned to src-bf99a3b2578e (lean + lag:d, unit test 5726806 ALL PASSED, smoke 5726851); right after launch.sh's
# submission this script adds nid006554 to the job's ExcNodeList (launch.sh's flaky list kept; brief G's convention;
# sbatch 25.05 has no SBATCH_HOLD to close the second between the two) and checks it.
#   [SUBMIT=0] [WALLTIME=h:mm:ss] [DEPENDENCY=afterok:<id>] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n9b.sh <id>
# ids (from the repository root):
#   9B-G1[-smoke]        XDC_CODEC_LINK=5:acc:lag:1 (bulk one step late, head on time) = launch_nh.sh 9B-G1
#   9B-headlag1[-smoke]  XDC_CODEC_LINK=5:acc:headlag:1 (top 5% head one step late, bulk on time). src-bf99a3b2578e
#                        refuses it in lean mode (launch.sh "XDC_CODEC_LEAN=1 takes only XDC_CODEC_LINK=<h>:acc:lag:<d>"
#                        and the codec's configure, lean_link_ok); kept here for when lean support exists
#   -smoke  debug, 501-515, 4 x 0:30, no save; long: normal, 501 -> 1,000, checkpoint at 1,000, WALLTIME default 05:15:00
set -euo pipefail
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    9B-G1) LINK=5:acc:lag:1 ;;
    9B-headlag1) LINK=5:acc:headlag:1 ;;
    *) echo "unknown id $1 (9B-G1[-smoke], 9B-headlag1[-smoke])"; exit 1 ;;
esac
PIN=src-bf99a3b2578e
[ "${SRC_SNAPSHOT:-$PIN}" = $PIN ] || { echo "launch_n9b.sh is pinned to SRC_SNAPSHOT=$PIN, got $SRC_SNAPSHOT"; exit 1; }
export SRC_SNAPSHOT=$PIN
export SBATCH_NO_REQUEUE=1 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 EVAL_INTERVAL=2000 FINAL_EVAL=0
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP XDC_CODEC_SNAP XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK XDC_CODEC_RC_EVERY MUON_ADAPT_EVERY MUON_ADAPT_STEP0 GBS GBS_RAMP WARMUP
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=10 XDC_CODEC_LINK=$LINK XDC_CODEC_LEAN=1
CK=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon   # 5567307
export MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 SAVE_INTERVAL=500
export MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
if [ $smoke = 1 ]; then   # as launch_nh.sh: ~15 min to the first step, so exit deadline end - 2 min, USR1 at end - 60 s
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=n2asmoke-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
    X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28"
else
    export PARTITION=normal WALLTIME=${WALLTIME:-05:15:00} EXP_SUFFIX=n2a-from500
fi
if [ "${SUBMIT:-1}" = 0 ]; then EXTRA="$X" exec ./launch.sh train 4 1T; fi
OUT=$(EXTRA="$X" ./launch.sh train 4 1T) || { echo "$OUT"; exit 1; }
echo "$OUT"
JID=$(sed -n 's/^Submitted batch job \([0-9][0-9]*\)$/\1/p' <<< "$OUT")
[ -n "$JID" ] || { echo "no job id in launch.sh's output"; exit 1; }
EXC=$(scontrol show job "$JID" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
case $EXC in ""|"(null)") EXC=nid006554 ;; *) EXC="$EXC,nid006554" ;; esac
scontrol update JobId="$JID" ExcNodeList="$EXC" || { echo "job $JID: ExcNodeList update FAILED, exclude nid006554 by hand"; exit 1; }
NEW=$(scontrol show job "$JID" | sed -n 's/.*ExcNodeList=\([^ ]*\).*/\1/p')
scontrol show hostnames "$NEW" | grep -qx nid006554 || { echo "job $JID: nid006554 NOT in ExcNodeList ($NEW)"; exit 1; }
echo "job $JID: nid006554 excluded (ExcNodeList has $(scontrol show hostnames "$NEW" | wc -l) nodes)"
