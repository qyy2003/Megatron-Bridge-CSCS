#!/bin/bash
# Brief B unit tests in one debug job on one node (analysis/2026-12-24-band-noise-baselines):
#   mode band of muon-spectral (1 GPU), the existing muon-spectral tests (1 GPU), the codec with scheme N and the
#   new clock heads (2 GPUs, one process per datacenter). From the repo root:
#   SNAP=<code snapshot with muon-zero1,muon-spectral,xdc-codec> \
#       sbatch --output=<log dir>/%x-%j.log analysis/2026-12-24-band-noise-baselines/scripts/run_unit.sbatch
#   TESTS="<file>:<nproc> ..." selects tests (default: all three).
#SBATCH --job-name=mbcscs-briefb-unit
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:25:00
#SBATCH --no-requeue
set -uo pipefail
: "${SNAP:?set SNAP to a code snapshot built with muon-zero1,muon-spectral,xdc-codec}"
TESTS=${TESTS:-"tests/test_muon_spectral_band.py:1 tests/test_muon_spectral.py:1 tests/test_xdc_codec.py:2"}
WORKDIR=$(pwd)
EDF=$WORKDIR/logs/edf-briefb-unit-$SLURM_JOB_ID.toml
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
echo "START $(date) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST snapshot=$SNAP tests=$TESTS"
SUMMARY=""
for item in $TESTS; do
    TEST=${item%:*}; NPROC=${item##*:}
    echo "=== $TEST (nproc $NPROC) $(date +%T)"
    export TEST NPROC
    srun --mpi=pmix --network=disable_rdzv_get --environment="$EDF" bash -c '
        export PYTHONPATH=/opt/Megatron-Bridge/3rdparty/Megatron-LM:/opt/Megatron-Bridge/src
        export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
        export TRITON_CACHE_DIR=/tmp/$USER/triton TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor
        if [ "$NPROC" = 1 ]; then python "$TEST"; else torchrun --nproc_per_node="$NPROC" --master_port=29511 "$TEST"; fi'
    rc=$?
    SUMMARY="$SUMMARY $TEST=exit$rc"
    echo "=== $TEST exit $rc $(date +%T)"
done
echo "SUMMARY:$SUMMARY"
echo "END $(date)"
