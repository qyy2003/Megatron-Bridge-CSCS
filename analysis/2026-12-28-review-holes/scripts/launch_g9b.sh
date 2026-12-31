#!/bin/bash
# Brief G2.4 (analysis/2026-12-24-paper-program/README.md, "G2 part 2", item 4): `SB` + EF and `S` + EF on 9B in lean
# mode, 501 -> 1,000 from the 9B control 5594477's step-500 checkpoint (5567307's run), paired against 5594477.
# From the repo root:
#   [SUBMIT=0] [WALLTIME=<h:mm:ss>] analysis/2026-12-28-review-holes/scripts/launch_g9b.sh <name>[-smoke]
#   9b-SB, 9b-S              XDC_CODEC=SB / S, XDC_CODEC_EF=1, XDC_CODEC_LEAN=1, 501 -> 1,000 on 4 nodes, checkpoint at
#                            1,000 (as brief C's 5709255 / 5709455); WALLTIME=<h:mm:ss> required (from the smoke's step time)
#   9b-SB-smoke, 9b-S-smoke  memory smoke: the same, steps 501-515 on debug (4 x 0:30, no save), as brief C's 5709202
#                            and F4's 5725946
# Settings = brief C's 9B codec runs (launch_c.sh; 5709255 = B:1.4 + EF lean: 4 nodes, PP 2, MBS 1, two optimizer
# instances, monitor adapt:0:1 with stagger 4 from step 500, eval interval 2,000, no final evaluation, requeue off, no
# resubmission). One option of 5709255 is left out: XDC_CODEC_BINS_EVERY (launch.sh refuses it with lean for schemes
# other than B; the per-bin N error CSV xdc_nb is not written in lean mode, and B's per-bin CSV is scheme B only).
# Source snapshot pinned to src-24fb4ec5fecd (the merged tree with SB: G_code.md); any other SRC_SNAPSHOT is refused, so
# launch.sh never snapshots the working tree. nid006554 is excluded after submission (scontrol update ExcNodeList).
set -euo pipefail
SNAP=src-24fb4ec5fecd
[ "${SRC_SNAPSHOT:-$SNAP}" = "$SNAP" ] || { echo "launch_g9b.sh: SRC_SNAPSHOT is pinned to $SNAP, got $SRC_SNAPSHOT"; exit 1; }
[ -z "${XDC_CODEC_BINS_EVERY:-}${XDC_CODEC_RC_EVERY:-}${XDC_CODEC_CLOCK:-}${XDC_CODEC_LINK:-}${DEPENDENCY:-}" ] \
    || { echo "launch_g9b.sh: unset XDC_CODEC_BINS_EVERY / RC_EVERY / CLOCK / LINK and DEPENDENCY"; exit 1; }
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
CK500=$R-gdp2-max500-ppmon                              # 5567307 (0 -> 500): the control 5594477's step-500 checkpoint
export SRC_SNAPSHOT=$SNAP SBATCH_NO_REQUEUE=1 MODEL=9b MBS=1 PP=2 MAX_STEPS=1000 EVAL_INTERVAL=2000 SAVE_INTERVAL=500
export FINAL_EVAL=0 OPTIMIZER=muon-zero1 GLOBAL_DP=2 MAX_RESUBMITS=0 MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_EVERY=4
export MUON_ADAPT_STEP0=500 XDC_CODEC_EF=1 XDC_CODEC_LEAN=1
X="dist.distributed_timeout_minutes=90 checkpoint.load=$CK500/checkpoints checkpoint.exit_on_missing_checkpoint=true"
X="$X checkpoint.ckpt_step=500 checkpoint.fully_parallel_load=false"
n=${1:?usage: launch_g9b.sh 9b-SB|9b-S[-smoke]}; smoke=0
case $n in *-smoke) smoke=1; n=${n%-smoke} ;; esac
case $n in
    9b-SB) export XDC_CODEC=SB ;;   # scaled sign per rank bin in B's shared basis (brief F2)
    9b-S)  export XDC_CODEC=S ;;    # entry-wise scaled sign (brief B2)
    *) echo "unknown run name $n"; exit 1 ;;
esac
if [ $smoke = 1 ]; then
    # as launch_c.sh: 9B needs ~9-15 min to step 501; the default exit deadline (end - 15 min) and USR1 (end - 600 s)
    # would stop the smoke; launch.sh's train.exit_duration_in_mins (WALLTIME - 15) is replaced by 28
    export PARTITION=debug WALLTIME=00:30:00 EXP_SUFFIX=xdcsmoke-lean-from500 EXIT_MARGIN_MINS=2 EXIT_SIGNAL_SECS=60
    EXTRA="$X checkpoint.save=null train.exit_interval=515 train.exit_duration_in_mins=28" exec ./launch.sh train 4 1T
fi
[ -n "${WALLTIME:-}" ] || { echo "full runs need WALLTIME (from the smoke's step time)"; exit 1; }
export PARTITION=normal EXP_SUFFIX=ppmon-fix-from500
EXTRA="$X" exec ./launch.sh train 4 1T
