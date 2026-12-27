#!/bin/bash
# Unit tests of the xdc-codec patch set with the Adam-part codec (0002-xdc-adam.patch) on one node, two processes
# (= two datacenters) per test, one test after the other:
#   SNAP=<code snapshot with muon-zero1,muon-spectral,xdc-codec> [TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py"] \
#       sbatch --account=d135 --partition=debug --nodes=1 --time=00:10:00 --no-requeue tests/run_xdc_adam_tests.sbatch
# The job fails if any test fails; every test runs (a failure of the first does not skip the second).
# PARALLEL=1 (2026-12-26, brief L11): the tests run at the same time, each on its own NPROC GPUs (at most 4 / NPROC
# tests; the node has 4 GPUs), each into logs/unit-<job>-<i>.log, copied into this job's log afterwards in the order of
# TESTS. Default 0: one after the other, as before.
# Since brief L13: with more entries than GPU pairs, entry i runs on pair i % (4 / NPROC), one after the other on a pair;
# an entry <file>:<k>/<m> runs <file> with XDC_TEST_PART=<k>/<m> (tests/test_xdc_codec.py then runs part k of its
# sections), e.g. TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py:1/2 tests/test_xdc_codec.py:2/2".
#SBATCH --job-name=mbcscs-xdcadam-unit
#SBATCH --account=d135
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.log
set -uo pipefail
: "${SNAP:?set SNAP to a code snapshot built with the patch sets under test}"
TESTS=${TESTS:-tests/test_xdc_adam.py tests/test_xdc_codec.py}; NPROC=${NPROC:-2}; PARALLEL=${PARALLEL:-0}
WORKDIR=$(pwd)
EDF=$WORKDIR/logs/edf-xdcadam-unit-$SLURM_JOB_ID.toml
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
echo "START $(date) job=$SLURM_JOB_ID node=$SLURM_JOB_NODELIST snapshot=$SNAP tests=$TESTS nproc=$NPROC parallel=$PARALLEL"
export TESTS NPROC PARALLEL
srun --mpi=pmix --network=disable_rdzv_get --environment="$EDF" bash -c '
    export PYTHONPATH=/opt/Megatron-Bridge/3rdparty/Megatron-LM:/opt/Megatron-Bridge/src
    export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0   # the tests switch TF32 themselves
    export TRITON_CACHE_DIR=/tmp/$USER/triton TORCHINDUCTOR_CACHE_DIR=/tmp/$USER/inductor
    rc=0; port=29511
    if [ "$PARALLEL" = 1 ]; then   # entry i on GPU pair i % npair, the entries of a pair one after the other
        npair=$((4 / NPROC)); [ "$npair" -ge 1 ] || npair=1
        for p in $(seq 0 $((npair - 1))); do
            ( i=0
              for t in $TESTS; do
                  if [ $((i % npair)) = "$p" ]; then
                      f=${t%%:*}; part=; [ "$f" = "$t" ] || part=${t#*:}
                      out=logs/unit-$SLURM_JOB_ID-$i.log; devs=$(seq -s, $((NPROC * p)) $((NPROC * p + NPROC - 1)))
                      echo "TEST $t $(date) GPUs $devs -> $out"
                      CUDA_VISIBLE_DEVICES=$devs XDC_TEST_PART=$part torchrun --nproc_per_node="$NPROC" \
                          --master_port=$((port + i)) "$f" > "$out" 2>&1
                      echo $? > "$out.rc"
                  fi
                  i=$((i + 1))
              done ) &
        done
        wait
        i=0
        for t in $TESTS; do
            out=logs/unit-$SLURM_JOB_ID-$i.log
            echo "==== $t ($out), done $(date -r "$out.rc" 2>/dev/null)"; cat "$out"
            [ "$(cat "$out.rc" 2>/dev/null)" = 0 ] || { rc=1; echo "TEST FAILED: $t"; }
            i=$((i + 1))
        done
    else
        for t in $TESTS; do
            echo "TEST $t $(date)"
            f=${t%%:*}; part=; [ "$f" = "$t" ] || part=${t#*:}
            XDC_TEST_PART=$part torchrun --nproc_per_node="$NPROC" --master_port=$port "$f" || { rc=1; echo "TEST FAILED: $t"; }
            port=$((port + 1))
        done
    fi
    exit $rc'
rc=$?
echo "END $(date) rc=$rc"
exit $rc
