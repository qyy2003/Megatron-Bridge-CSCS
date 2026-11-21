#!/bin/bash
# Copy this project from the CSCS scratch filesystems to the permanent store, which has no cleanup
# (scratch deletes files not read or written for 14 days on iopsstor and 30 days on capstor).
#
# Copied to $SYNC_DEST:
#   repo/                      this git repository: submodules, .git and the git-ignored logs/.
#                              config.sh (W&B key) is copied with mode 600
#   mbcscs/analysis, hf_home   from $MBCSCS_IOPS
#   mbcscs/diag, images        from $MBCSCS_CAP (images = the 31 GB container squashfs)
#   mbcscs/runs/<run>/         every run's logs, netlogs, TensorBoard and W&B files; checkpoints only
#                              for the runs in CKPT_RUNS (latest iteration only):
#                              35B Adam production (iter 1000, 503 GB), both 9B (2 x 112 GB), the seven
#                              0.8B (7 x 8.8 GB). Not kept: the 35B Muon runs (360 + 366 GB), smoke tests
#   mbridge-setup/
# Size limit: the store copy stays below $SYNC_MAX_GB [1000] GB; a checkpoint that would exceed it is
# skipped and reported (exit 1). Total on 2026-11-04: 867 GB (808 GiB), 78 GB of it without checkpoints.
# Left on scratch only: the tokenized data ($MBCSCS_IOPS/data), the rebuildable dataset/compile cache
# and code snapshots ($MBCSCS_IOPS/cache, code), smoke-test and older checkpoints, and core dumps
# (core_<host>_<pid>, core.<pid>).
#
# Nothing is ever deleted on the store: files removed from scratch (by hand or by the cleanup) stay
# in the copy. Safe to rerun at any time (rsync copies only new or changed files); a lock file
# makes overlapping runs (e.g. the daily job while a one-off job is still copying) skip.
#
#   ./tools/sync_to_store.sh             copy now
#   DRY_RUN=1 ./tools/sync_to_store.sh   only report what would be copied
# As a Slurm job in the xfer partition (CSCS: copies between internal file systems belong there):
#   one-off:  sbatch tools/sync_to_store.sbatch
#   daily:    scrontab tools/sync_to_store.scrontab   (README "Backup to the store")
set -uo pipefail

USER=${USER:-$(id -un)}
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IOPS=${MBCSCS_IOPS:-/iopsstor/scratch/cscs/$USER/mbcscs}
CAP=${MBCSCS_CAP:-/capstor/scratch/cscs/$USER/mbcscs}
SETUP=${SYNC_SETUP_DIR:-$(dirname "$REPO")/mbridge-setup}
DEST=${SYNC_DEST:-/capstor/store/cscs/userlab/d135/$USER/Megatron-Bridge-CSCS}
DRY_RUN=${DRY_RUN:-0}
MAX_KB=$(( ${SYNC_MAX_GB:-1000} * 1000000000 / 1024 ))
# Runs whose latest checkpoint is kept (bash globs on the run directory name).
CKPT_RUNS=(
  train-q35a3b-gbs512to2560-sl4096
  train-q35-9b-gbs512to2560-sl4096-muon-zero1-gdp2-max500
  train-q35-9b-gbs512to2560-sl4096-dion-zero1-r0.25-gdp2-max500
  'train-q35-0.8b-gbs512to2560-sl4096-*-max500'
)

[[ -d $DEST ]] || { echo "destination $DEST does not exist" >&2; exit 1; }
exec 9>"$DEST/.sync.lock"
flock -n 9 || { echo "$(date '+%F %T') another sync is running, skipping"; exit 0; }

if [[ $DRY_RUN != 1 ]]; then
  mkdir -p "$DEST/sync-logs"
  exec > >(tee -a "$DEST/sync-logs/$(date +%Y-%m).log") 2>&1
fi

# -rlpt: recursive, symlinks as links, permissions, times; group from the store's setgid directory.
# --timeout: give up on a part after 30 min without progress (iopsstor reads sometimes stall), retry next day.
# No --partial: a local copy gains nothing from it, and an interrupted copy would leave a truncated
# file under its final name.
RSYNC=(rsync -rlpt --timeout=1800 --human-readable --stats
       --exclude='core_*-ln[0-9][0-9][0-9]_[0-9]*' --exclude='core_nid[0-9]*_[0-9]*' --exclude='core.[0-9]*')
[[ $DRY_RUN == 1 ]] && RSYNC+=(--dry-run)

FAILED=()
gb() { echo $(( $1 * 1024 / 1000000000 )); }  # KiB -> GB
sync_part() {  # sync_part <label> <rsync args...>
  local label=$1; shift
  echo "=== $label"
  # 9>&-: rsync must not inherit the lock; a child stuck in a filesystem read would hold it for days
  "${RSYNC[@]}" "$@" 9>&- | grep -E '^(Number of (regular )?files( transferred)?|Total transferred file size|rsync (error|warning))'
  local rc=${PIPESTATUS[0]}
  # 24 = source files vanished during the transfer (normal on scratch)
  if [[ $rc != 0 && $rc != 24 ]]; then echo "!!! $label: rsync exit $rc"; FAILED+=("$label"); fi
}

echo "##### $(date '+%F %T') sync on $(hostname)${SLURM_JOB_ID:+ (job $SLURM_JOB_ID)} -> $DEST$([[ $DRY_RUN == 1 ]] && echo ' (dry run)')"
[[ $DRY_RUN == 1 ]] || mkdir -p "$DEST/repo" "$DEST/mbcscs/runs"

sync_part repo --exclude=/config.sh "$REPO/" "$DEST/repo/"
[[ -f $REPO/config.sh && ( $DRY_RUN != 1 || -d $DEST/repo ) ]] && sync_part repo/config.sh --chmod=F600 "$REPO/config.sh" "$DEST/repo/config.sh"

for d in "$IOPS/analysis" "$IOPS/hf_home" "$CAP/diag" "$CAP/images"; do
  [[ -d $d ]] && sync_part "mbcscs/${d##*/}" "$d" "$DEST/mbcscs/"
done
[[ -d $SETUP ]] && sync_part mbridge-setup "$SETUP" "$DEST/"

sync_part "mbcscs/runs (without checkpoints)" --exclude='/*/checkpoints/' "$CAP/runs/" "$DEST/mbcscs/runs/"

used_kb=$(du -sk "$DEST" | cut -f1)
echo "=== store copy before checkpoints: $(gb $used_kb) GB of ${SYNC_MAX_GB:-1000} GB"
for run in "$CAP"/runs/*/; do
  run=${run%/}; name=${run##*/}
  keep=0; for pat in "${CKPT_RUNS[@]}"; do [[ $name == $pat ]] && keep=1; done   # glob match
  [[ $keep == 1 && $name != *smoke* ]] || continue
  latest=$run/checkpoints/latest_checkpointed_iteration.txt
  if [[ ! -f $latest ]]; then echo "!!! $name: no latest_checkpointed_iteration.txt"; FAILED+=("$name"); continue; fi
  it=$(<"$latest")
  if [[ ! $it =~ ^[0-9]+$ ]]; then echo "!!! $name: latest iteration '$it' is not a number"; FAILED+=("$name"); continue; fi
  ckpt=$(printf 'iter_%07d' "$((10#$it))")
  if [[ ! -d $run/checkpoints/$ckpt ]]; then echo "!!! $name: $ckpt missing"; FAILED+=("$name"); continue; fi
  dst=$DEST/mbcscs/runs/$name/checkpoints
  need_kb=$(( $(du -sk "$run/checkpoints/$ckpt" | cut -f1) - $( { du -sk "$dst/$ckpt" 2>/dev/null || echo 0; } | cut -f1) ))
  (( need_kb < 0 )) && need_kb=0
  if (( used_kb + need_kb > MAX_KB )); then
    echo "!!! $name/$ckpt skipped: needs $(gb $need_kb) GB more, store copy would exceed ${SYNC_MAX_GB:-1000} GB"
    FAILED+=("$name"); continue
  fi
  [[ $DRY_RUN == 1 ]] || mkdir -p "$dst"
  sync_part "checkpoint $name/$ckpt (+$(gb $need_kb) GB)" "$run/checkpoints/$ckpt" "$run"/checkpoints/latest_* "$dst/"
  used_kb=$(( used_kb + need_kb ))
done
echo "=== store copy after checkpoints: ~$(gb $used_kb) GB of ${SYNC_MAX_GB:-1000} GB"

if (( ${#FAILED[@]} )); then
  echo "##### $(date '+%F %T') done with errors in: ${FAILED[*]}"; exit 1
fi
echo "##### $(date '+%F %T') done"
[[ $DRY_RUN == 1 ]] || date '+%F %T' > "$DEST/LAST_SYNC_OK"
