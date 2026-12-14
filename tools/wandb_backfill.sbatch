#!/bin/bash
#SBATCH --job-name=mbcscs-wandb-backfill
#SBATCH --partition=debug
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --no-requeue
#
# Uploads JSON files written by `tools/wandb_backfill.py parse` as W&B runs, in the container
# (the login node has no wandb). The key comes from the submitting environment, as for launch.sh:
#   ( source config.sh; sbatch tools/wandb_backfill.sbatch logs/wandb_backfill/A.json ... )
# run from the repository root (config.sh also exports SBATCH_ACCOUNT). The key never appears on
# a command line or in this script.
set -euo pipefail
[ -n "${WANDB_API_KEY:-}" ] || { echo "ERROR: WANDB_API_KEY not in the environment: submit from a shell that sourced config.sh"; exit 1; }
[ $# -ge 1 ] || { echo "usage: sbatch tools/wandb_backfill.sbatch FILE.json ..."; exit 1; }
WORKDIR=$(pwd)
EDF=$WORKDIR/logs/edf-wandb-backfill-$SLURM_JOB_ID.toml
cat > "$EDF" <<TOML
image = "${IMAGE:-/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh}"
mounts = ["/capstor", "/iopsstor", "/users"]
workdir = "$WORKDIR"
writable = true
entrypoint = true
[annotations]
com.hooks.cxi.enabled = "false"
TOML
echo "START $(date) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST files=$*"
srun --environment="$EDF" python "$WORKDIR/tools/wandb_backfill.py" upload "$@"
echo "END $(date)"
