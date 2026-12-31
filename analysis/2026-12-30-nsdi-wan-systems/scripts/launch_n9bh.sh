#!/bin/bash
# Brief N, part N2a, worker C (2026-12-30): 9B-headlag1 (XDC_CODEC_LINK=5:acc:headlag:1, the top-5% head one coded step
# late, the bulk on time) in lean mode. Runs the launch.sh of the git worktree
#   /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n-worktree   (detached at 83980c6; train/ tools/ conf/ patches/ =
#   src-bf99a3b2578e exactly, then lean + headlag:d added to the xdc-codec patch and launch.sh; config.sh, logs/ and
#   Megatron-Bridge/ are symlinks into the main tree)
# because the main tree's launch.sh / xdc-codec patch / tests hold another session's uncommitted edits (brief G). Job
# records and logs land in the main tree's logs/ (symlink), run directories under $MBCSCS_CAP/runs as usual.
# Environment = launch_n9b.sh's 9B-headlag1[-smoke] (= launch_nh.sh's 9B-G1 frame, brief C's 9B: 4 nodes, TP 1, PP 2,
# MBS 1, two instances, GBS 512, adapt:0:1 K 4 from 500, from 5567307's step 500, B:1.4 + EF lean, per-bin CSV every 10
# coded steps; pairs: control 5594477, reference 5709255). Code pinned to src-802054e07b82 (= src-bf99a3b2578e but the
# xdc-codec patch). After launch.sh's submission it appends nid006554 to the job's ExcNodeList and checks it (the jobs
# are submitted with a dependency, so they cannot start in between).
#   [SUBMIT=0] [WALLTIME=h:mm:ss] [DEPENDENCY=afterok:<id>] analysis/2026-12-30-nsdi-wan-systems/scripts/launch_n9bh.sh <id>
# ids:
#   9B-headlag1[-smoke]  -smoke: debug (SMOKE_PARTITION=normal possible), 501-515, 4 x 0:30, no save; long: normal,
#                        501 -> 1,000, checkpoint at 1,000, WALLTIME default 06:00:00
#   9B-G1-check          SUBMIT=0 only: launch_n9b.sh 9B-G1's environment through the worktree's launch.sh with
#                        src-bf99a3b2578e and EXP_SUFFIX n2acheck-from500 (no existing record is rewritten), to compare
#                        the script with 5756716's record
# NEW_SNAPSHOT=1 (with SUBMIT=0 only): no SRC_SNAPSHOT, so launch.sh makes src-<hash> from the worktree (once).
set -euo pipefail
W=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n-worktree
n=$1; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    9B-headlag1) LINK=5:acc:headlag:1; PIN=src-802054e07b82 ;;
    9B-G1-check) LINK=5:acc:lag:1; PIN=src-bf99a3b2578e
                 { [ "${SUBMIT:-1}" = 0 ] && [ $smoke = 0 ]; } || { echo "9B-G1-check: SUBMIT=0 only, no smoke"; exit 1; } ;;
    *) echo "unknown id $1 (9B-headlag1[-smoke], 9B-G1-check)"; exit 1 ;;
esac
if [ "${NEW_SNAPSHOT:-0}" = 1 ]; then
    [ "${SUBMIT:-1}" = 0 ] || { echo "NEW_SNAPSHOT=1 only with SUBMIT=0"; exit 1; }
    unset SRC_SNAPSHOT
else
    [ "${SRC_SNAPSHOT:-$PIN}" = $PIN ] || { echo "launch_n9bh.sh $n is pinned to SRC_SNAPSHOT=$PIN, got $SRC_SNAPSHOT"; exit 1; }
    export SRC_SNAPSHOT=$PIN
fi
export SBATCH_NO_REQUEUE=1 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 EVAL_INTERVAL=2000 FINAL_EVAL=0
unset XDC_CODEC_CLOCK XDC_CODEC_LINK XDC_CODEC_LINK_DARK XDC_CODEC_LINK_GAP XDC_CODEC_LINK_CATCHUP XDC_CODEC_LINK_AVG XDC_CODEC_LINK_EXTRAP XDC_CODEC_LINK_HEXTRAP XDC_CODEC_LINK_MEXTRAP XDC_CODEC_SNAP XDC_ADAM XDC_ADAM_EF XDC_ADAM_BENCH XDC_ADAM_LINK XDC_CODEC_RC_EVERY MUON_ADAPT_EVERY MUON_ADAPT_STEP0 GBS GBS_RAMP WARMUP
export XDC_CODEC=B:1.4 XDC_CODEC_EF=1 XDC_CODEC_BINS_EVERY=10 XDC_CODEC_LINK=$LINK XDC_CODEC_LEAN=1
CK=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon   # 5567307
export MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 SAVE_INTERVAL=500
export MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4 MUON_ADAPT_STEP0=500
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK/checkpoints checkpoint.exit_on_missing_checkpoint=true checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
if [ $smoke = 1 ]; then   # as launch_n9b.sh: ~15 min to the first step, so exit deadline end - 2 min, USR1 at end - 60 s
    # SMOKE_PARTITION=normal: the debug QOS takes 2 queued jobs per user (1 running); 12-30 09:50 one slot was another
    # session's job, the other the unit test 5756873, so the smoke went to normal (same 4 x 0:30)
    export PARTITION=${SMOKE_PARTITION:-debug} WALLTIME=00:30:00 EXP_SUFFIX=n2asmoke-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
    X="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28"
else
    export PARTITION=normal WALLTIME=${WALLTIME:-06:00:00} EXP_SUFFIX=n2a-from500
    [ $n = 9B-G1-check ] && export EXP_SUFFIX=n2acheck-from500
fi
cd "$W"
if [ "${SUBMIT:-1}" = 0 ]; then EXTRA="$X" exec ./launch.sh train 4 1T; fi
[ -n "${DEPENDENCY:-}" ] || { echo "launch_n9bh.sh submits only with DEPENDENCY=afterok:<id> (ExcNodeList is set after sbatch)"; exit 1; }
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
