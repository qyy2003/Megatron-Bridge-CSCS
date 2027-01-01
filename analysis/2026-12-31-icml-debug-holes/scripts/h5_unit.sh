#!/bin/bash
# Brief H5: unit test of the ES worktree (tests/test_xdc_codec.py parts 1 and 2 side by side, incl. section 34 es-pure /
# es-glue) on the code snapshot built from source snapshot src-6573c6283a43. Debug 1 node x 0:10, nid006554 excluded by
# the sbatch shim. h_queue.sh list line:   any analysis/2026-12-31-icml-debug-holes/scripts/h5_unit.sh
set -euo pipefail
MAIN=/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
W=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/h-worktree
SNAP=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-f7d9ef2db437
[ -d "$SNAP" ] || { echo "code snapshot $SNAP missing"; exit 1; }
cd "$W"
SNAP=$SNAP TESTS="tests/test_xdc_codec.py:1/2 tests/test_xdc_codec.py:2/2" PARALLEL=1 \
    exec "$MAIN/analysis/2026-12-30-nsdi-wan-systems/scripts/bin/sbatch" --exclude="$(bash "$MAIN/tools/flaky_nodes.sh")" \
    --account=d135 --partition=debug --nodes=1 --time=00:10:00 --no-requeue --job-name=mbcscs-h5-unit \
    tests/run_xdc_adam_tests.sbatch
