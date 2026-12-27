#!/bin/bash
# D1: per-bin profiles of AdamW from ADAMSTAT trace windows (scripts/adam_profiles.py) on one node, one process per
# GPU: self-test, then per window `run` (NPROC processes in parallel) and `merge`. Submit from the repository root:
#   TRACE_DIR=<trace dir> WINDOWS="<first>:<steps>[@<lags>] ..." OUT=<output dir> \
#     sbatch [--time=..] analysis/2026-12-24-adam-profiles-decay/scripts/adam_profiles.sbatch
# Optional: SRC (snapshot whose train/adamstat.py wrote the traces), SNAP (code snapshot mounted in the container),
# NPROC (default 4), EXTRA (further arguments of `run`, e.g. "--max-matrices 2"; then MERGE_EXTRA="--allow-partial").
# "@<lags>" sets the lags averaged into `persist` for that window (default 9,10,11,12 = persist10).
#SBATCH --job-name=mbcscs-adam-profiles
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --exclude=nid006554
#SBATCH --no-requeue
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
: "${TRACE_DIR:?set TRACE_DIR}" "${WINDOWS:?set WINDOWS, e.g. \"3:2@1 8:3@1,2\"}" "${OUT:?set OUT}"
SRC=${SRC:-/iopsstor/scratch/cscs/yqin/mbcscs/code/src-0290c88a8b39}
SNAP=${SNAP:-/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-5c7575d7ac3c}
NPROC=${NPROC:-4}; EXTRA=${EXTRA:-}; MERGE_EXTRA=${MERGE_EXTRA:-}
WORKDIR=$(pwd)
SCRIPT=$WORKDIR/analysis/2026-12-24-adam-profiles-decay/scripts/adam_profiles.py
mkdir -p "$OUT"
EDF=$OUT/edf-$SLURM_JOB_ID.toml
cat > "$EDF" <<TOML
image = "/capstor/scratch/cscs/yqin/mbcscs/images/nemo-26.08.01-alps-mbcscs.sqsh"
mounts = ["/capstor", "/iopsstor", "/users", "$SNAP:/opt/Megatron-Bridge"]
workdir = "$WORKDIR"
writable = true
entrypoint = true

[env]
PMIX_MCA_psec = "native"

[annotations]
com.hooks.cxi.enabled = "false"
TOML
echo "START $(date) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST trace=$TRACE_DIR windows=$WINDOWS out=$OUT src=$SRC nproc=$NPROC extra=$EXTRA"
export TRACE_DIR WINDOWS OUT SRC NPROC EXTRA MERGE_EXTRA SCRIPT
srun --mpi=pmix --network=disable_rdzv_get --environment="$EDF" bash -c '
    set -uo pipefail
    export PYTHONPATH=/opt/Megatron-Bridge/3rdparty/Megatron-LM:/opt/Megatron-Bridge/src
    export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
    export PYTHONWARNINGS=ignore::FutureWarning
    T0=$SECONDS
    rc=0
    python -B "$SCRIPT" selftest --src "$SRC" || { echo "SELFTEST FAILED (the windows still run; exit code 1)"; rc=1; }
    echo "TIME selftest $((SECONDS - T0)) s"
    for W in $WINDOWS; do
        win=${W%@*}; lags=9,10,11,12; [ "$W" != "$win" ] && lags=${W#*@}
        T1=$SECONDS; pids=()
        for i in $(seq 0 $((NPROC - 1))); do
            CUDA_VISIBLE_DEVICES=$i python -B "$SCRIPT" run --trace-dir "$TRACE_DIR" --window "$win" --out "$OUT" \
                --proc "$i" --nproc "$NPROC" --src "$SRC" $EXTRA &
            pids+=($!)
        done
        ok=1; for p in "${pids[@]}"; do wait "$p" || ok=0; done
        echo "TIME run $win $((SECONDS - T1)) s (ok=$ok)"
        free -g | sed -n 2p; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr "\n" ";"; echo
        if [ $ok = 1 ]; then
            python -B "$SCRIPT" merge --window "$win" --out "$OUT" --nproc "$NPROC" --lags "$lags" $MERGE_EXTRA || rc=1
        else
            echo "RUN FAILED window $win: no merge"; rc=1
        fi
        echo "TIME window $win total $((SECONDS - T1)) s"
    done
    exit $rc'
echo "END $(date)"
