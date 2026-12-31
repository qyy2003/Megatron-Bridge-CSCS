#!/bin/bash
# Brief N worker A: submit debug jobs ONE AT A TIME in a fixed order (lead's follow-up, 2026-12-30). An item is submitted
# only after the previous job of this list has left the queue, so this list never holds more than one of the user's two
# debug submit slots (the other workers of brief N and brief G share them). A QOS refusal is retried every 60 s. The loop
# only submits; it never cancels or changes a job. From the repo root:
#   nohup setsid analysis/2026-12-30-nsdi-wan-systems/scripts/debug_queue.sh <list> > /dev/null 2>&1 < /dev/null &
# List lines:  one <launch_n.sh id-mode>
#              pack <name> <walltime> <suffix> <id> [<id> ...]     (pack_screens.sh --no-lines; it waits for its job)
# Log: $LOG [analysis/2026-12-30-nsdi-wan-systems/data/debug_queue.log] (first line: pid and host).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-30-nsdi-wan-systems
export PATH=$PWD/$A/scripts/bin:$PATH          # sbatch shim: nid006554 excluded
LOG=${LOG:-$PWD/$A/data/debug_queue.log}
PLOG=$PWD/$A/data/debug_queue_pack.log
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
gone() { [ -z "$(squeue -h -j "$1" 2>/dev/null)" ]; }
LIST=${1:?usage: debug_queue.sh <list>}
say "start: pid $$ on $(hostname), list $LIST"
while read -r kind a b c rest; do
    case $kind in ''|'#'*) continue ;; esac
    case $kind in
        one)
            n=0 job=
            while :; do
                out=$($A/scripts/launch_n.sh "$a" 2>&1)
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
            while ! gone "$job"; do sleep 60; done
            say "$a: $job left the queue: $(sacct -j "$job" -X -n -o state,start,elapsed,exitcode 2>/dev/null | tr -s ' ')" ;;
        pack)   # a = name, b = walltime, c = suffix, rest = ids
            say "pack $a ($rest): handing to pack_screens.sh"
            LOG=$PLOG $PWD/analysis/2026-12-25-adaptive-link-codec/scripts/pack_screens.sh --no-lines --name "$a" --walltime "$b" \
                --snapshot src-80979136496f --launcher $A/scripts/launch_n.sh --suffix "$c" $rest > /dev/null 2>&1
            rc=$?
            say "pack $a: tool exit $rc; $(/usr/bin/grep -o "submitted [0-9]*" "$PLOG" | tail -1); $(/usr/bin/grep "pack [0-9]* [A-Z]" "$PLOG" | tail -1 | cut -c20-140)" ;;
        *) say "unknown list line: $kind $a $b $c $rest" ;;
    esac
done < "$LIST"
say "list done"
