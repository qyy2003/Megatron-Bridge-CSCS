#!/bin/bash
# Brief T, stage T0: TCP sockets between two compute nodes of one job, inside the training container.
# From the repo root:
#   sbatch --exclude=nid006554 analysis/2026-12-31-wan-transport/scripts/t0_sockets.sbatch
#SBATCH --job-name=mbcscs-t0-sockets
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -uo pipefail
WORKDIR=$(pwd)
A=$WORKDIR/analysis/2026-12-31-wan-transport
RDV=$A/data/t0-$SLURM_JOB_ID
mkdir -p "$RDV"
EDF=$WORKDIR/logs/edf-t0-sockets-$SLURM_JOB_ID.toml
cat > "$EDF" <<TOML
image = "/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh"
mounts = ["/capstor", "/iopsstor", "/users"]
workdir = "$WORKDIR"
writable = true
entrypoint = true

[env]
PMIX_MCA_psec = "native"

[annotations]
com.hooks.cxi.enabled = "false"
TOML
echo "START $(date) job=$SLURM_JOB_ID nodes=$SLURM_JOB_NODELIST"
srun -l --mpi=pmix --network=disable_rdzv_get --environment="$EDF" python "$A/scripts/t0_sockets.py" "$RDV"
echo "END $(date) srun exit code: $?"
