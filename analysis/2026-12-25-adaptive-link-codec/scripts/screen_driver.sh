#!/bin/bash
# Brief L1 step 4: the ten 100-step screens (501-600) on debug, in the brief's order. One submission whenever this user has
# fewer than two jobs in the debug partition (QOS: 2 submitted / 1 running per user, shared with the lead's smokes); after
# each screen has left the queue, one line in data/screens.md (scripts/screen_line.py, window 541-600). No cancelling, no
# resubmission: a failed screen gets its line (with what exists) and the lead decides.
#   cd <repo>; SRC_SNAPSHOT=src-<hash> nohup setsid analysis/2026-12-25-adaptive-link-codec/scripts/screen_driver.sh [ids] \
#       > /dev/null 2>&1 < /dev/null &
# Log: $LOG (default /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/l1/screen_driver.log).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
: "${SRC_SNAPSHOT:?pin the screens to one snapshot (SRC_SNAPSHOT=src-<hash>)}"
A=analysis/2026-12-25-adaptive-link-codec
LOG=${LOG:-/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/l1/screen_driver.log}
mkdir -p "$(dirname "$LOG")"
IDS=("$@"); [ ${#IDS[@]} -gt 0 ] || IDS=(P1 O1 P4 O3 P2 P3 O2 A1 O4 R0)
declare -A JLOG JRUN
pending=()   # id:job
say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "driver start pid $$ SRC_SNAPSHOT=$SRC_SNAPSHOT ids ${IDS[*]}"
done_job() {  # job: left the queue and sacct shows a final state
    [ -z "$(squeue -h -j "$1" 2>/dev/null)" ] || return 1
    case $(sacct -j "$1" -X -n -o state 2>/dev/null | head -1 | tr -d ' ') in
        ""|PENDING|RUNNING|REQUEUED|COMPLETING|CONFIGURING|SUSPENDED|RESIZING) return 1 ;;
    esac
    return 0
}
finish() {  # id job
    local id=$1 job=$2
    sleep 60   # the ranks flush their codec CSVs at exit
    say "$id $job $(sacct -j "$job" -X -n -o state,elapsed,exitcode | tr -s ' ')"
    timeout 600 python3.11 $A/scripts/screen_line.py --id "$id" --job "$job" --log "${JLOG[$job]}" --run-dir "${JRUN[$job]}" \
        --window 541-600 --out $A/data/screens.md >> "$LOG" 2>&1 || say "$id $job: screen_line.py failed"
}
i=0; tries=0
while [ $i -lt ${#IDS[@]} ] || [ ${#pending[@]} -gt 0 ]; do
    still=()
    for pj in "${pending[@]}"; do
        if done_job "${pj#*:}"; then finish "${pj%%:*}" "${pj#*:}"; else still+=("$pj"); fi
    done
    pending=("${still[@]}")
    if [ $i -lt ${#IDS[@]} ] && [ "$(squeue -h -u "$USER" -p debug 2>/dev/null | wc -l)" -lt 2 ]; then
        id=${IDS[$i]}
        out=$(SRC_SNAPSHOT=$SRC_SNAPSHOT $A/scripts/launch_l1.sh "$id-screen" 2>&1)
        job=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p' | head -1)
        if [ -n "$job" ]; then
            sb=$(echo "$out" | sed -n 's/^Generated: \(.*\)\.sbatch$/\1/p' | head -1)
            JLOG[$job]=logs/$(basename "$sb")-$job.log
            JRUN[$job]=$(echo "$out" | sed -n 's/^ *run dir: //p' | head -1)
            pending+=("$id:$job"); i=$((i + 1)); tries=0
            say "$id screen submitted $job (log ${JLOG[$job]}, run dir ${JRUN[$job]})"
        else
            tries=$((tries + 1)); say "$id submission refused ($tries): $(echo "$out" | tail -n 1 | cut -c1-160)"
            if [ $tries -ge 240 ]; then say "$id: not submitted after $tries tries, skipped"; i=$((i + 1)); tries=0; fi
        fi
    fi
    sleep 60
done
say "driver done"
