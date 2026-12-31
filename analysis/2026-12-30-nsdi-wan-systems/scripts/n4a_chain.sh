#!/bin/bash
# Brief N4a (worker D), lead's follow-up 2026-12-30: debug chain, ONE job at a time (at most one of the user's debug slots;
# a QOS refusal is retried every 60 s):
#   1. unit-test rerun: tests/test_xdc_local.py on code snapshot p-47ec6849488e (1 x 0:10). Pass = sacct COMPLETED with
#      exit 0:0, "ALL PASSED" and no "CHECK FAIL" line in logs/mbcscs-n4a-unit-<job>.log;
#   2. L5-smoke (2 x 0:20). Pass = COMPLETED with exit 0:0 (the lead checks the log itself: README "N4a");
#   3. L30-fast8 (8 x 0:28), only if the smoke passed.
# If step 1 or 2 does not pass (including a submission that fails for a reason other than the QOS), the chain scancels
# exactly the four long runs listed in data/n4a_longruns.ids (worker D's own jobs, by id, only while they are PENDING and
# owned by this user) and stops. It never touches any other job. From the repo root:
#   nohup setsid analysis/2026-12-30-nsdi-wan-systems/scripts/n4a_chain.sh > /dev/null 2>&1 < /dev/null &
# Log: analysis/2026-12-30-nsdi-wan-systems/data/n4a_chain.log
set -uo pipefail
unset SUBMIT DEPENDENCY
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DATA=$HERE/../data
LOG=${LOG:-$DATA/n4a_chain.log}
IDS=$DATA/n4a_longruns.ids
L=$HERE/launch_n4a.sh
WT=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n4a-worktree
CODE=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-47ec6849488e
LOGS=/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }
info() { log "  $1: $(scontrol show job "$1" 2>/dev/null | grep -o 'Requeue=[0-9]*\|ExcNodeList=[^ ]*\|TimeLimit=[^ ]*\|Partition=[^ ]*\|NumNodes=[0-9]*' | tr '\n' ' ')"; }

cancel_long() {  # $1 = reason; cancels only the recorded long runs, only if PENDING and ours
    log "GATE FAILED: $1"
    local id name st user
    while read -r id name; do
        [[ $id =~ ^[0-9]+$ ]] || continue
        st=$(squeue -h -j "$id" -o %T 2>/dev/null); user=$(squeue -h -j "$id" -o %u 2>/dev/null)
        if [ "$st" = PENDING ] && [ "$user" = "$USER" ]; then
            scancel "$id" && log "  scancel $id ($name): was PENDING" || log "  scancel $id ($name) failed"
        else
            log "  $id ($name) not cancelled: state '${st:-gone}', user '${user:-?}'"
        fi
    done < "$IDS"
    log "stop"; exit 1
}

submit() {  # <label> <command...>: retry QOS refusals every 60 s; echoes the job id, or returns 1
    local label=$1 out j n=0; shift
    while :; do
        out=$("$@" 2>&1); j=$(echo "$out" | grep -o 'Submitted batch job [0-9]*' | grep -o '[0-9]*$')
        [ -n "$j" ] && { log "$label: submitted $j after $n refusals"; info "$j"; echo "$j"; return 0; }
        if echo "$out" | grep -q QOSMax; then n=$((n + 1)); sleep 60; continue; fi
        log "$label: submission failed: $(echo "$out" | tail -2 | tr '\n' ' ')"; return 1
    done
}

wait_done() {  # <job>: until it left the queue and sacct shows a final state; echoes "STATE EXITCODE"
    local j=$1 s i warned=0
    while [ -n "$(squeue -h -j "$j" 2>/dev/null)" ]; do
        if [ $warned = 0 ]; then
            for i in $(cut -d' ' -f1 "$IDS"); do
                [ "$(squeue -h -j "$i" -o %T 2>/dev/null)" = RUNNING ] && { log "WARNING: long run $i started before the gate $j finished"; warned=1; }
            done
        fi
        sleep 60
    done
    for i in $(seq 1 20); do
        s=$(sacct -j "$j" -X -n -P -o State,ExitCode 2>/dev/null | head -1)
        case ${s%%|*} in COMPLETED|FAILED|CANCELLED*|TIMEOUT|NODE_FAIL|OUT_OF_MEMORY|PREEMPTED|BOOT_FAIL|DEADLINE) break ;; esac
        sleep 30
    done
    echo "${s%%|*} ${s#*|}"
}

unit_cmd() { (cd "$WT" && SNAP=$CODE TESTS=tests/test_xdc_local.py NPROC=4 /usr/bin/sbatch --job-name=mbcscs-n4a-unit \
    --account=d135 --partition=debug --nodes=1 --time=00:10:00 --no-requeue --exclude=nid006554 tests/run_xdc_adam_tests.sbatch); }

log "start: pid $$ on $(hostname -s); long runs: $(tr '\n' ' ' < "$IDS")"
[ -s "$IDS" ] || { log "no $IDS"; exit 1; }

# 1. unit-test rerun
U=$(submit unit-rerun unit_cmd) || cancel_long "unit-test rerun could not be submitted"
r=$(wait_done "$U"); UL=$LOGS/mbcscs-n4a-unit-$U.log
nf=$(grep -c "CHECK FAIL" "$UL" 2>/dev/null); np=$(grep -c "CHECK PASS" "$UL" 2>/dev/null)
log "unit-rerun $U: $r; CHECK PASS (rank 0) ${np:-?}, CHECK FAIL ${nf:-?}, ALL PASSED: $(grep -q 'ALL PASSED' "$UL" 2>/dev/null && echo yes || echo no)"
{ [ "$r" = "COMPLETED 0:0" ] && [ "${nf:-1}" = 0 ] && grep -q "ALL PASSED" "$UL"; } || cancel_long "unit-test rerun $U did not pass ($r, $nf FAIL lines)"

# 2. smoke
S=$(submit L5-smoke "$L" L5-smoke) || cancel_long "smoke could not be submitted"
r=$(wait_done "$S")
log "L5-smoke $S: $r (log $(ls "$LOGS"/*-loc5e0.7b0.9-gdp2-max1000-smoke-from500-"$S".log 2>/dev/null))"
[ "$r" = "COMPLETED 0:0" ] || cancel_long "smoke $S did not complete with exit 0 ($r)"

# 3. fast lane
F=$(submit L30-fast8 "$L" L30-fast8) && log "L30-fast8 $F submitted; chain done" || log "L30-fast8 NOT submitted; chain done"
