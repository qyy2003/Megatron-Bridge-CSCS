#!/bin/bash
# Brief N worker E (N3a): submit the N3a debug jobs ONE AT A TIME in the given order (as worker A's debug_queue.sh): the
# next item is submitted only after the previous one has left the queue, so this loop holds at most one of the user's two
# debug submit slots; a QOS refusal is retried every 60 s; it never cancels or changes a job. Gate: every item is
# submitted only if the previous one ended COMPLETED with exit code 0:0 (unit test -> smoke -> runs; a run that fails
# stops the rest). From the repo root:
#   nohup setsid analysis/2026-12-30-nsdi-wan-systems/scripts/n3a_queue.sh unit FC-smoke FC-fast8 BH-fast8 BO-fast8 \
#       > /dev/null 2>&1 < /dev/null &
# Items: unit (tests/test_xdc_schedule.py on 1 node x 0:15, code snapshot p-8929d6cc6f22) or a launch_n3a.sh id.
# Log: analysis/2026-12-30-nsdi-wan-systems/data/n3a_queue.log (first line: pid and host).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-30-nsdi-wan-systems
W=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n3a-worktree
CODE=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-8929d6cc6f22
export PATH=$PWD/$A/scripts/bin:$PATH          # sbatch shim: nid006554 excluded
LOG=${LOG:-$PWD/$A/data/n3a_queue.log}
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
submit() {
    case $1 in
        unit) (cd "$W" && SNAP=$CODE TESTS=tests/test_xdc_schedule.py NPROC=2 PARALLEL=0 sbatch --job-name=mbcscs-n3a-unit \
                  --partition=debug --nodes=1 --time=00:15:00 --no-requeue tests/run_xdc_adam_tests.sbatch 2>&1) ;;
        *) "$A/scripts/launch_n3a.sh" "$1" 2>&1 ;;
    esac
}
say "start: pid $$ on $(hostname), items: $*"
for it in "$@"; do
    n=0 job=
    while :; do
        out=$(submit "$it")
        job=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        [ -n "$job" ] && break
        if echo "$out" | /usr/bin/grep -qi "QOSMaxSubmitJobPerUserLimit\|accounting/QOS policy\|Socket timed out\|Unable to contact"; then
            n=$((n + 1)); [ $((n % 15)) -ne 1 ] || say "$it: submission refused ($n), again every 60 s"
            sleep 60; continue
        fi
        say "$it: NOT submitted (unexpected): $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-300); stop"; exit 1
    done
    say "$it: submitted $job after $n refusals; $(scontrol show job "$job" 2>/dev/null | /usr/bin/grep -o 'Requeue=[0-9]*\|ExcNodeList=[^ ]*\|TimeLimit=[^ ]*\|NumNodes=[0-9]*\|Partition=[^ ]*' | tr '\n' ' ')"
    while ! gone "$job"; do sleep 60; done
    st=$(sacct -j "$job" -X -n -o state,exitcode,start,elapsed 2>/dev/null | tr -s ' ')
    say "$it: $job left the queue: $st"
    case $st in *COMPLETED*0:0*) ;; *) say "$it: did not end COMPLETED 0:0; the remaining items are NOT submitted"; exit 1 ;; esac
done
say "list done"
