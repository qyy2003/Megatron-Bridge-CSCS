#!/bin/bash
# Brief H: submit debug jobs ONE AT A TIME in list order (as brief N's debug_queue.sh / brief T's t_queue.sh). The next line
# is submitted only after the previous job of this list has left the queue, so this list never holds more than one of the
# user's two debug submit slots (brief T's queue holds the other). A QOS refusal is retried every 60 s. The loop only
# submits; it never cancels or changes a job. The list is re-read after every job, so lines can be appended while it runs;
# at the end of the list it waits for new lines up to IDLE_H hours [8]. Touch data/h_queue.stop to end it after the
# current job. From the repo root:
#   nohup setsid analysis/2026-12-31-icml-debug-holes/scripts/h_queue.sh <list> > /dev/null 2>&1 < /dev/null &
# List lines (blank and '#' lines skipped):
#   any <command ...>   submit whatever the previous job's result
#   ok  <command ...>   submit only if the previous job of this list ended COMPLETED (else skip the line, logged)
# <command> runs with bash from the repo root and must print "Submitted batch job <id>" (launch.sh, sbatch).
# Log: data/h_queue.log; one line per submitted job in data/h_jobs.tsv (time, job id, command).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-31-icml-debug-holes
LOG=$PWD/$A/data/h_queue.log JOBS=$PWD/$A/data/h_jobs.tsv STOP=$PWD/$A/data/h_queue.stop
IDLE_H=${IDLE_H:-8}
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
LIST=$(readlink -f "${1:?usage: h_queue.sh <list>}")
say "start: pid $$ on $(hostname), list $LIST"
i=0 prev_state=COMPLETED idle=0
while :; do
    [ -e "$STOP" ] && { say "stop file found: end"; break; }
    line=$(grep -v '^[[:space:]]*\(#\|$\)' "$LIST" | sed -n "$((i + 1))p")
    if [ -z "$line" ]; then
        [ $idle -eq 0 ] && say "end of list after $i lines: waiting for new lines (up to $IDLE_H h)"
        idle=$((idle + 1)); [ $idle -gt $((IDLE_H * 60)) ] && { say "idle limit: end"; break; }
        sleep 60; continue
    fi
    idle=0 i=$((i + 1))
    gate=${line%% *} cmd=${line#* }
    case $gate in
        any) ;;
        ok) [ "$prev_state" = COMPLETED ] || { say "line $i skipped (previous job $prev_state): $cmd"; prev_state=SKIPPED; continue; } ;;
        *) say "line $i: unknown gate '$gate', skipped"; continue ;;
    esac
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
    if [ -z "$job" ]; then prev_state=NOTSUBMITTED; continue; fi
    say "line $i: submitted $job after $n refusals: $cmd"
    printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$job" "$cmd" >> "$JOBS"
    while ! gone "$job"; do sleep 60; done
    sleep 30   # sacct catches up
    prev_state=$(sacct -j "$job" -X -n -o state 2>/dev/null | head -1 | tr -d ' ')
    say "line $i: $job left the queue: $(sacct -j "$job" -X -n -o state,start,elapsed,exitcode 2>/dev/null | tr -s ' ')"
done
say "queue ended"
