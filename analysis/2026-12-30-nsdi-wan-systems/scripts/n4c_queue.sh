#!/bin/bash
# Brief N, N4c: submit the N4c debug jobs ONE AT A TIME: (1) check + tiny (0:15), then, only if its log says
# 'N4C CHECK PASSED', (2) bench 0.8B + 9B (0:30) and (3) bench 35B-A3B (0:30); worst case 1.25 node-h. Each job is
# submitted only after the previous one left the queue (one of the user's two debug submit slots at most). QOS refusals
# are retried every 60 s. The loop only submits; it never cancels or changes a job. From the repo root:
#   nohup setsid analysis/2026-12-30-nsdi-wan-systems/scripts/n4c_queue.sh > /dev/null 2>&1 < /dev/null &
# Log: analysis/2026-12-30-nsdi-wan-systems/data/n4c_queue.log (first line: pid and host).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-30-nsdi-wan-systems
LOG=$PWD/$A/data/n4c_queue.log
SNAP=/iopsstor/scratch/cscs/yqin/mbcscs/code/src-37a3a73a2a1b   # only mounted; the script is standalone
TEST=$A/scripts/n4c_sb_bench.py
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
JOB=
submit() {  # name walltime mode models
    local n=0 out job=
    while :; do
        out=$(env -u WANDB_API_KEY SNAP=$SNAP TEST=$TEST NPROC=4 N4C_MODE=$3 N4C_MODELS=$4 SRUN_CPUS_PER_TASK=288 \
              sbatch --job-name="$1" --time="$2" --partition=debug --nodes=1 --cpus-per-task=288 --no-requeue \
              --exclude=nid006554 tests/run_dion_tests.sbatch 2>&1)
        job=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        [ -n "$job" ] && break
        if echo "$out" | grep -qi "QOSMaxSubmitJobPerUserLimit\|accounting/QOS policy\|Socket timed out\|Unable to contact"; then
            n=$((n + 1)); [ $((n % 15)) -ne 1 ] || say "$1: submission refused ($n), again every 60 s"
            sleep 60; continue
        fi
        say "$1: NOT submitted (unexpected): $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-300)"; return 1
    done
    say "$1: submitted $job after $n refusals (log logs/$1-$job.log)"
    while ! gone "$job"; do sleep 60; done
    say "$1: $job left the queue: $(sacct -j "$job" -X -n -o state,start,elapsed,exitcode 2>/dev/null | tr -s ' ')"
    JOB=$job
}
say "start: pid $$ on $(hostname)"
submit mbcscs-n4c-check 00:15:00 check+tiny "" || exit 1
if ! grep -q "N4C CHECK PASSED" "logs/mbcscs-n4c-check-$JOB.log" 2>/dev/null; then
    say "check job $JOB: no 'N4C CHECK PASSED' in its log, benchmarks NOT submitted"; exit 1
fi
submit mbcscs-n4c-bench1 00:30:00 bench 0.8B,9B || exit 1
submit mbcscs-n4c-bench2 00:30:00 bench 35B-A3B || exit 1
say "list done"
