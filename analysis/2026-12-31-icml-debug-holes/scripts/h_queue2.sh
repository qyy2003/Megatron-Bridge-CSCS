#!/bin/bash
# Brief H: submit debug jobs in list order, keeping up to DEPTH [2] of the user's debug jobs in the queue (running +
# pending), i.e. both debug submit slots (brief T has ended; replaces h_queue.sh's one-at-a-time loop, 31.12. ~22:05).
# A line is submitted when the user has fewer than DEPTH jobs in the debug partition (counted with squeue, so a job of
# another queue also takes a slot). A QOS refusal is retried every 60 s. The loop only submits; it never cancels or
# changes a job. The list is re-read before every line, so lines can be appended while it runs; at the end of the list it
# waits for new lines up to IDLE_H hours [8]. Touch data/h_queue.stop to end it (no further submissions). From the repo root:
#   nohup setsid analysis/2026-12-31-icml-debug-holes/scripts/h_queue2.sh <list> > /dev/null 2>&1 < /dev/null &
# List lines (blank and '#' lines skipped):
#   any <command ...>   submit when a slot is free
#   ok  <command ...>   wait until the previous job of this list has left the queue; submit only if it ended COMPLETED
# <command> runs with bash from the repo root and must print "Submitted batch job <id>" (launch.sh, sbatch).
# Log: data/h_queue.log; one line per submitted job in data/h_jobs.tsv (time, job id, command).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-31-icml-debug-holes
LOG=$PWD/$A/data/h_queue.log JOBS=$PWD/$A/data/h_jobs.tsv STOP=$PWD/$A/data/h_queue.stop
IDLE_H=${IDLE_H:-8} DEPTH=${DEPTH:-2}
say() { echo "$(date '+%F %T') [q2] $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
ndebug() { squeue -h -u "$USER" -p debug 2>/dev/null | wc -l; }
LIST=$(readlink -f "${1:?usage: h_queue2.sh <list>}")
say "start: pid $$ on $(hostname), depth $DEPTH, list $LIST"
i=0 idle=0 prev=
while :; do
    [ -e "$STOP" ] && { say "stop file found: end"; break; }
    # wait for a free slot BEFORE reading the line, so list edits made meanwhile are honoured
    while [ "$(ndebug)" -ge "$DEPTH" ] && [ ! -e "$STOP" ]; do sleep 60; done
    [ -e "$STOP" ] && continue
    line=$(grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | sed -n "$((i + 1))p")
    if [ -z "$line" ]; then
        [ $idle -eq 0 ] && say "end of list after $i lines: waiting for new lines (up to $IDLE_H h)"
        idle=$((idle + 1)); [ $idle -gt $((IDLE_H * 60)) ] && { say "idle limit: end"; break; }
        sleep 60; continue
    fi
    gate=${line%% *} cmd=${line#* }
    case $gate in
        any) ;;
        ok) if [ -n "$prev" ]; then
                while ! gone "$prev"; do sleep 60; done; sleep 30
                st=$(sacct -j "$prev" -X -n -o state 2>/dev/null | head -1 | tr -d ' ')
                [ "$st" = COMPLETED ] || { i=$((i + 1)); idle=0; say "line $i skipped (previous job $prev $st): $cmd"; continue; }
            fi ;;
        *) i=$((i + 1)); idle=0; say "line $i: unknown gate '$gate', skipped"; continue ;;
    esac
    idle=0 i=$((i + 1))
    n=0 job=
    while :; do
        out=$(bash -c "$cmd" 2>&1)
        job=$(echo "$out" | sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        [ -n "$job" ] && break
        if echo "$out" | /usr/bin/grep -qi "QOSMaxSubmitJobPerUserLimit\|accounting/QOS policy\|Socket timed out\|Unable to contact"; then
            n=$((n + 1)); [ $((n % 15)) -ne 1 ] || say "line $i: submission refused ($n), again every 60 s"
            sleep 60; continue
        fi
        say "line $i NOT submitted (unexpected): $(echo "$out" | tail -n 3 | tr '\n' ' ' | cut -c1-300)"; break
    done
    [ -z "$job" ] && continue
    prev=$job
    say "line $i: submitted $job after $n refusals: $cmd"
    printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$job" "$cmd" >> "$JOBS"
    sleep 20   # let squeue see the new job before counting slots again
done
say "queue ended"
