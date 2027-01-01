#!/bin/bash
# Brief T2: submit debug jobs ONE AT A TIME in a fixed order (pattern of brief N's debug_queue.sh). An item is submitted
# only after the previous job of this list has left the queue; a QOS refusal is retried every 60 s. The loop only
# submits; it never cancels or changes a job. From the repo root:
#   nohup setsid analysis/2026-12-31-wan-transport/scripts/t2_queue.sh <list> > /dev/null 2>&1 < /dev/null &
# List lines:  <launch_t2.sh id-mode> [<schedule file>]        Log: data/t2_queue.log (first line: pid and host).
# A file data/t2_queue.stop ends the loop before its next submission.
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-31-wan-transport
LOG=$PWD/$A/data/t2_queue.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
LIST=${1:?usage: t2_queue.sh <list>}
say "start: pid $$ on $(hostname), list $LIST"
while read -r a sched; do
    case $a in ''|'#'*) continue ;; esac
    [ ! -e "$PWD/$A/data/t2_queue.stop" ] || { say "stop file: ending before $a"; break; }
    n=0 job=
    while :; do
        out=$(XDC_CODEC_WIRE_SCHEDULE=$sched $A/scripts/launch_t2.sh "$a" 2>&1)
        job=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        [ -n "$job" ] && break
        if echo "$out" | /usr/bin/grep -qi "QOSMaxSubmitJobPerUserLimit\|accounting/QOS policy\|Socket timed out\|Unable to contact"; then
            n=$((n + 1)); [ $((n % 15)) -ne 1 ] || say "$a: submission refused ($n), again every 60 s"
            sleep 60; continue
        fi
        say "$a: NOT submitted (unexpected): $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-300)"; break
    done
    [ -n "$job" ] || continue
    say "$a: submitted $job after $n refusals"
    while ! gone "$job"; do sleep 30; done
    say "$a: $job left the queue: $(sacct -j "$job" -X -n -o state,start,elapsed,exitcode 2>/dev/null | tr -s ' ')"
done < "$LIST"
say "list done"
