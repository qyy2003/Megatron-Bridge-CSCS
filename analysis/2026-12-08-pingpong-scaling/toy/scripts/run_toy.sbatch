#!/bin/bash
# Ping-pong toy, Part 1: all CPU numpy simulations (C1-C7) in one debug job, numpy from the
# project's container. From the repo root:
#   sbatch analysis/2026-12-08-pingpong-scaling/toy/scripts/run_toy.sbatch
# Optional: CMD=c4 (one claim), WORKERS=32, OUT=dir. Writes CSVs + checks_<cmd>.csv to toy/data/.
# Part 4: SCRIPT=pingpong_p4.py CMD=p4 OUT=$TOY/data_p4 SMOKE_FIRST=1 (tiny --smoke pass into OUT/smoke
# first; the full run starts only if it exits 0). ARGS = extra arguments (e.g. "--only d").
#SBATCH --job-name=mbcscs-pptoy
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
WORKDIR=$(pwd)
TOY=$WORKDIR/analysis/2026-12-08-pingpong-scaling/toy
CMD=${CMD:-all}; WORKERS=${WORKERS:-64}; OUT=${OUT:-$TOY/data}
SCRIPT=${SCRIPT:-pingpong_toy.py}; ARGS=${ARGS:-}; SMOKE_FIRST=${SMOKE_FIRST:-0}
EDF=$WORKDIR/logs/edf-pptoy-$SLURM_JOB_ID.toml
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
echo "START $(date) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST cmd=$CMD script=$SCRIPT args=$ARGS smoke_first=$SMOKE_FIRST workers=$WORKERS"
export TOY CMD WORKERS OUT SCRIPT ARGS SMOKE_FIRST
srun --mpi=pmix --network=disable_rdzv_get --cpus-per-task=288 --environment="$EDF" bash -c '
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per worker
    if [ "$SMOKE_FIRST" = 1 ]; then
        python -u "$TOY/scripts/$SCRIPT" "$CMD" --out "$OUT/smoke" --workers "$WORKERS" --smoke $ARGS || exit 1
        echo "SMOKE OK $(date)"
    fi
    python -u "$TOY/scripts/$SCRIPT" "$CMD" --out "$OUT" --workers "$WORKERS" $ARGS'
echo "END $(date)"
