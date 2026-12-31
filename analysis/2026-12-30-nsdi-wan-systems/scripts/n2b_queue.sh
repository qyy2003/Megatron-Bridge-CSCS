#!/bin/bash
# Brief N, part N2b: submit the debug jobs of scripts/launch_n2b.sh ONE AT A TIME, in the order unit -> A -> B. The next
# item is submitted only after the previous job has left the queue AND passed its gate (so this loop never holds more
# than one of the user's two debug submit slots, shared with the other workers). A QOS refusal is retried every 60 s.
# The loop never cancels a job; the only change it makes is Requeue=0 on its own job if Slurm shows Requeue=1.
#   unit gate: COMPLETED and the census lines of steps 9 (50 ms) and 13 (local mode) in the log
#   A gate:    COMPLETED and at least one 50-ms step (1504) in the log (else B, same start-up, would fail too)
# Start from anywhere:  nohup setsid <this script> > /dev/null 2>&1 < /dev/null &
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-30-nsdi-wan-systems
LOG=$PWD/$A/data/n2b_queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
say "start: pid $$ on $(hostname), items ${*:-unit A B}"
for item in ${*:-unit A B}; do
    n=0 job=
    while :; do
        out=$($A/scripts/launch_n2b.sh "$item" 2>&1)
        job=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        [ -n "$job" ] && break
        if echo "$out" | /usr/bin/grep -qi "QOSMaxSubmitJobPerUserLimit\|accounting/QOS policy\|Socket timed out\|Unable to contact"; then
            n=$((n + 1)); [ $((n % 15)) -ne 1 ] || say "$item: submission refused ($n), again every 60 s"
            sleep 60; continue
        fi
        say "$item: NOT submitted (unexpected), loop stops: $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-300)"; exit 1
    done
    sj=$(scontrol show job "$job" 2>/dev/null)
    logf=$(echo "$sj" | sed -n 's/^ *StdOut=\(.*\)$/\1/p' | head -1)
    rq=$(echo "$sj" | grep -o "Requeue=[01]" | head -1); ex=$(echo "$sj" | grep -o "ExcNodeList=[^ ]*" | head -1)
    if [ "$rq" = Requeue=1 ]; then scontrol update JobId="$job" Requeue=0; rq="$rq -> $(scontrol show job "$job" | grep -o 'Requeue=[01]' | head -1)"; fi
    say "$item: submitted $job after $n refusals; $rq; $ex; log $logf"
    while ! gone "$job"; do sleep 60; done
    st=$(sacct -j "$job" -X -n -o state,start,elapsed,exitcode 2>/dev/null | tr -s ' ')
    say "$item: $job left the queue: $st"
    case $item in
        unit) ok=0; echo "$st" | grep -q COMPLETED && grep -q "xdcnet r0: step 9 rtt 50" "$logf" \
                  && grep -q "local mode from step 13" "$logf" && ok=1 ;;
        A)    ok=0; echo "$st" | grep -q COMPLETED && grep -q "xdcnet r0: step 1504 rtt 50" "$logf" && ok=1 ;;
        *)    ok=1 ;;
    esac
    [ "$ok" = 1 ] || { say "$item: gate FAILED, loop stops (nothing further submitted)"; exit 1; }
    say "$item: gate passed"
done
say "list done"
