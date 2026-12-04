#!/bin/bash
# Offline codec study of a Dion trace (trace_codec.py) on one GPU node, in the container. From the
# repository root:
#   TRACE=<dir written by DION_TRACE> OUT=<dir> [ARGS="--quant-every 5"] \
#       sbatch analysis/2026-12-03-dion-codec/scripts/run_trace_codec.sbatch
#SBATCH --job-name=mbcscs-trace-codec
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
: "${TRACE:?}" "${OUT:?}"
ARGS=${ARGS:-}
WORKDIR=$(pwd)
EDF=$WORKDIR/logs/edf-trace-codec-$SLURM_JOB_ID.toml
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
echo "START $(date) job=$SLURM_JOB_ID trace=$TRACE out=$OUT args=$ARGS"
export TRACE OUT ARGS
srun --mpi=pmix --network=disable_rdzv_get --environment="$EDF" bash -c '
    python analysis/2026-12-03-dion-codec/scripts/trace_codec.py --trace "$TRACE" --out "$OUT" $ARGS'
echo "END $(date)"
