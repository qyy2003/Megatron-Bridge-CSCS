#!/bin/bash
# Pack several independent small jobs (the 100-step screens: 2 nodes, ~22 min each) into ONE debug job. The debug QOS
# lets a user have 2 submitted / 1 running job of at most 30 min, but a job may have up to 10 nodes: up to five 2-node
# screens side by side per queue wait instead of one. Record: analysis/2026-12-25-adaptive-link-codec/PACK_debug_jobs.md.
#
#   cd <repo>; SRC_SNAPSHOT=src-<hash> nohup setsid analysis/2026-12-25-adaptive-link-codec/scripts/pack_screens.sh \
#       [options] <id> [<id> ...] [options <id> ...] > /dev/null 2>&1 < /dev/null &
#
# The first five options hold for the ids that FOLLOW them on the command line, so one pack can mix launchers:
#   --snapshot H        SRC_SNAPSHOT for the launcher                      [$SRC_SNAPSHOT]
#   --launcher PATH     writes one run's job script when called as  SUBMIT=0 PATH <id><suffix>  and prints launch.sh's
#                       "Generated: <path>.sbatch" and "  run dir: <dir>"   [$A/scripts/launch_l1.sh]
#   --suffix S          appended to every id for the launcher              [-screen]
#   --line-tool PATH    after the job: python3.11 PATH --id <id> --job <pack job> --log <run log> --run-dir <run dir>
#                       --window W --out OUT                               [$A/scripts/screen_line.py]
#   --out FILE          the table the lines are appended to                [$A/data/screens.md]
# For the whole pack:
#   --window W          [541-600]
#   --walltime T        of the pack job                                    [00:28:00]
#   --name NAME         job name of the pack                               [mbcscs-pack-<id>-<id>...]
#   --script ID=PATH    add an already generated job script (no launcher call); its RUN_DIR= line gives the run dir
#   --no-lines          do not call the line tool (probes)
#   --dry-run           generate the run scripts and the wrapper, print the wrapper, do not submit
#   --finish DIR        only the last step (wait for the job, write the lines) for the pack in logs/packs/<DIR>
#   Adam-part screens:  --snapshot src-<hash> --launcher $A/scripts/launch_a1.sh --line-tool $A/scripts/screen_line_adam.py \
#                       --out $A/data/screens_adam.md V E QS ...
#
# What it does:
#   1. per id: the run's normal job script, generated without submitting, copied into logs/packs/<pack>-<time>/ (a later
#      launch.sh call with the same name rewrites logs/<job>.sbatch). Checked: bash -n, same per-node resources and
#      pre-limit signal in all scripts, MAX_RESUBMITS=0, distinct job names and run dirs, no W&B key.
#   2. one wrapper sbatch (pack.sbatch in that directory): sum of the runs' node counts, the scripts' per-node resources,
#      requeue off. It splits the allocation into consecutive node groups and starts every run script unchanged as its own
#      background process (bash <script>) with stdout/stderr in logs/<run's job name>-<pack job id>.log, the name a single
#      job's log has. What a run script sees inside the pack:
#        SLURM_JOB_ID                       the pack's (srun needs it; the per-job files of a run live in its own run dir)
#        SLURM_JOB_NODELIST, SLURM_NODELIST the run's nodes (srun takes them as the allocation; the ranks inherit them, and
#                                           Megatron-Bridge takes MASTER_ADDR from the first of them: with the pack's list
#                                           all runs would meet at the pack's first node on the same port)
#        SLURM_NNODES, SLURM_JOB_NUM_NODES, SLURM_NTASKS, SLURM_NPROCS, SLURM_TASKS_PER_NODE, SLURM_JOB_CPUS_PER_NODE
#                                           the run's own counts (srun reads -N / -n from them)
#        SLURM_JOB_NAME                     the run's job name
#        srun                               an exported shell function: srun --nodelist=<the run's nodes> "$@" (the first
#                                           of them for a step that asks for one node), so every step stays on the run's nodes
#        sbatch                             an exported shell function that refuses (no resubmission out of a pack)
#        squeue -j $SLURM_JOB_ID            unchanged: the pack's limit and end are the run's limit and end
#      The pre-limit signal (#SBATCH --signal=USR1@60, no "B:") goes from Slurm to every step of the job, i.e. to all runs'
#      trainers at once, as in a single job; the wrapper has nothing to forward. A run that fails ends its own srun step
#      and its own script; the wrapper waits for all of them and exits 1 if any failed.
#      --no-kill: a failing node ends the steps on it, not the whole job (a single job would be lost as well).
#   3. sbatch, as launch.sh does it (config.sh sourced in the submitting subshell: the W&B key travels in the job's
#      environment only; --exclude of the recently flaky nodes). QOSMaxSubmitJobPerUserLimit: again 60 s later.
#   4. when the job has left the queue: 60 s (the ranks flush their codec CSVs at exit), then one line per run.
# Log: $LOG (default /iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/pack/pack_screens.log), also on stdout.
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
WORKDIR=$PWD
A=analysis/2026-12-25-adaptive-link-codec
LOG=${LOG:-/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/pack/pack_screens.log}
mkdir -p "$(dirname "$LOG")"
LAUNCHER=$A/scripts/launch_l1.sh SUFFIX=-screen LINE_TOOL=$A/scripts/screen_line.py OUT=$A/data/screens.md
WINDOW=541-600 WALLTIME=00:28:00 NAME= DRY=0 LINES=1 FINISH=
MAX_NODES=10   # scontrol show partition debug: MaxNodes=10
SNAP=${SRC_SNAPSHOT:-}
IDS=()         # run ids, in the order of the node groups
declare -A GIVEN   # id -> script given with --script
declare -A R_LAUNCHER R_SUFFIX R_TOOL R_OUT R_SNAP   # per id: the options in force where the id stands
add_id() {
    [ -z "${R_TOOL[$1]:-}" ] || { echo "id $1 twice"; exit 1; }
    IDS+=("$1"); R_LAUNCHER[$1]=$LAUNCHER; R_SUFFIX[$1]=$SUFFIX; R_TOOL[$1]=$LINE_TOOL; R_OUT[$1]=$OUT; R_SNAP[$1]=$SNAP
}
while [ $# -gt 0 ]; do
    case $1 in
        --launcher) LAUNCHER=$2; shift 2 ;;
        --suffix) SUFFIX=$2; shift 2 ;;
        --line-tool) LINE_TOOL=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --window) WINDOW=$2; shift 2 ;;
        --walltime) WALLTIME=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --snapshot) SNAP=$2; shift 2 ;;
        --script) add_id "${2%%=*}"; GIVEN[${2%%=*}]=${2#*=}; shift 2 ;;
        --no-lines) LINES=0; shift ;;
        --dry-run) DRY=1; shift ;;
        --finish) FINISH=$2; shift 2 ;;
        -h|--help) sed -n '2,49p' "$0"; exit 0 ;;
        -*) echo "unknown option $1"; exit 1 ;;
        *) add_id "$1"; shift ;;
    esac
done
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
die() { say "ERROR: $*"; exit 1; }
hdr() { sed -n "s/^#SBATCH --$1=//p" "$2" | head -1; }             # <option> <script>: value of its #SBATCH line
setting() { sed -n "s/^$1=//p" "$2" | head -1; }                   # <NAME> <script>: value in launch.sh's settings block
done_job() {  # job: left the queue and sacct shows a final state (as screen_driver.sh)
    [ -z "$(squeue -h -j "$1" 2>/dev/null)" ] || return 1
    case $(sacct -j "$1" -X -n -o state 2>/dev/null | head -1 | tr -d ' ') in
        ""|PENDING|RUNNING|REQUEUED|COMPLETING|CONFIGURING|SUSPENDED|RESIZING) return 1 ;;
    esac
    return 0
}
finish() {  # pack dir: wait for its job, then the lines
    local dir=$1 job id name rd tool out
    job=$(cat "$dir/jobid") || die "no job id in $dir"
    say "pack $job: waiting for it to leave the queue"
    until done_job "$job"; do sleep 60; done
    sleep 60   # the ranks flush their codec CSVs at exit
    say "pack $job $(sacct -j "$job" -X -n -o state,elapsed,exitcode,nnodes | tr -s ' ')"
    /usr/bin/grep '^\[pack\]' "$WORKDIR/logs/$(cat "$dir/name")-$job.log" 2>/dev/null | tee -a "$LOG"
    [ "$(cat "$dir/lines" 2>/dev/null)" = 1 ] || { say "pack $job: no lines asked for"; return 0; }
    while IFS='|' read -r id name rd tool out; do
        timeout 600 python3.11 "$tool" --id "$id" --job "$job" --log "logs/$name-$job.log" --run-dir "$rd" \
            --window "$(cat "$dir/window")" --out "$out" 2>&1 | tee -a "$LOG"
        [ "${PIPESTATUS[0]}" -eq 0 ] || say "$id $job: $(basename "$tool") failed"
    done < "$dir/linespec"
    say "pack $job done"
}
if [ -n "$FINISH" ]; then
    [ -d "$FINISH" ] || FINISH=logs/packs/$FINISH
    finish "$FINISH"; exit 0
fi
[ ${#IDS[@]} -gt 0 ] || { sed -n '2,28p' "$0"; exit 1; }

################ 1. the runs' job scripts ################
[ -n "$NAME" ] || NAME=mbcscs-pack-$(IFS=-; echo "${IDS[*]}")
PACK_DIR=$WORKDIR/logs/packs/$NAME-$(date +%Y%m%d-%H%M%S)
mkdir -p "$PACK_DIR" || exit 1
say "pack $NAME: ids ${IDS[*]} -> $PACK_DIR"
KEY=$(bash -c 'source "$1" >/dev/null 2>&1; printf %s "${WANDB_API_KEY:-}"' _ "$WORKDIR/config.sh")
: > "$PACK_DIR/runs"       # id|job name|nodes|script|run dir
: > "$PACK_DIR/linespec"   # id|job name|run dir|line tool|table
TOTAL=0 RES=
declare -A SEEN
for id in "${IDS[@]}"; do
    if [ -n "${GIVEN[$id]:-}" ]; then
        sb=${GIVEN[$id]}; rd=$(setting RUN_DIR "$sb")
    else
        LAUNCHER=${R_LAUNCHER[$id]} SUFFIX=${R_SUFFIX[$id]}
        [ -n "${R_SNAP[$id]}" ] || say "note: $id without a snapshot, launch.sh snapshots the working tree"
        out=$(SUBMIT=0 SRC_SNAPSHOT=${R_SNAP[$id]} "$LAUNCHER" "$id$SUFFIX" 2>&1) || { echo "$out" | tail -n 5 | tee -a "$LOG"; die "$LAUNCHER $id$SUFFIX failed"; }
        sb=$(echo "$out" | sed -n 's/^Generated: \(.*\.sbatch\)$/\1/p' | head -1)
        rd=$(echo "$out" | sed -n 's/^ *run dir: //p' | head -1)
        echo "$out" | /usr/bin/grep -q 'Submitted batch job' && die "$LAUNCHER $id$SUFFIX submitted a job: it does not honour SUBMIT=0"
    fi
    [ -f "$sb" ] && [ -n "$rd" ] || die "$id: no generated script / run dir (script '$sb', run dir '$rd')"
    name=$(hdr job-name "$sb"); k=$(hdr nodes "$sb")
    [ -n "$name" ] && [[ $k =~ ^[0-9]+$ ]] || die "$id: no --job-name / --nodes in $sb"
    script=$PACK_DIR/$name.sbatch
    [ -z "${SEEN[$name]:-}" ] && [ -z "${SEEN[$rd]:-}" ] || die "$id: job name or run dir already in this pack ($name, $rd)"
    SEEN[$name]=1; SEEN[$rd]=1
    cp "$sb" "$script" || exit 1
    bash -n "$script" || die "$id: bash -n $script"
    [ "$(setting RUN_DIR "$script")" = "$rd" ] || die "$id: RUN_DIR in the script is not the printed run dir $rd"
    [ "$(setting MAX_RESUBMITS "$script")" = 0 ] || die "$id: MAX_RESUBMITS is not 0 (a pack cannot resubmit a run)"
    [ -z "$KEY" ] || [ "$(/usr/bin/grep -cF "$KEY" "$script")" = 0 ] || die "$id: the W&B key is in $script"
    res="account=$(hdr account "$script") ntasks-per-node=$(hdr ntasks-per-node "$script") gpus-per-node=$(hdr gpus-per-node "$script") cpus-per-task=$(hdr cpus-per-task "$script") signal=$(hdr signal "$script")"
    [ -z "$RES" ] || [ "$RES" = "$res" ] || die "$id: resources differ from the first run's ($res / $RES)"
    RES=$res
    TOTAL=$((TOTAL + k))
    echo "$id|$name|$k|$script|$rd" >> "$PACK_DIR/runs"
    echo "$id|$name|$rd|${R_TOOL[$id]}|${R_OUT[$id]}" >> "$PACK_DIR/linespec"
    say "  $id: $k nodes, own limit $(hdr time "$script"), scripts $(basename "$(setting SRC "$script")"), line -> $(basename "${R_OUT[$id]}"), $name"
done
unset KEY
[ "$TOTAL" -le "$MAX_NODES" ] || die "$TOTAL nodes, the debug partition allows $MAX_NODES per job"
first=$(head -1 "$PACK_DIR/runs" | cut -d'|' -f4)
echo "$NAME" > "$PACK_DIR/name"; echo "$LINES" > "$PACK_DIR/lines"; echo "$WINDOW" > "$PACK_DIR/window"

################ 2. the wrapper ################
W=$PACK_DIR/pack.sbatch
{
    cat <<EOF
#!/bin/bash
#SBATCH --account=$(hdr account "$first")
#SBATCH --partition=debug
#SBATCH --time=$WALLTIME
#SBATCH --job-name=$NAME
#SBATCH --nodes=$TOTAL
#SBATCH --ntasks-per-node=$(hdr ntasks-per-node "$first")
#SBATCH --gpus-per-node=$(hdr gpus-per-node "$first")
#SBATCH --cpus-per-task=$(hdr cpus-per-task "$first")
#SBATCH --output=$WORKDIR/logs/%x-%j.log
#SBATCH --error=$WORKDIR/logs/%x-%j.log
#SBATCH --no-requeue
#SBATCH --no-kill
#SBATCH --open-mode=append
EOF
    s=$(hdr signal "$first"); [ -z "$s" ] || echo "#SBATCH --signal=$s"
    cat <<EOF
#
# Generated by $A/scripts/pack_screens.sh on $(date -Is): ${#IDS[@]} job scripts side by side in one
# allocation, each unchanged on its own nodes (see that script's header).
WORKDIR=$WORKDIR
TASKS_PER_NODE=$(hdr ntasks-per-node "$first")
RUNS=(   # id|job name|nodes|script|run dir
EOF
    sed 's/.*/    "&"/' "$PACK_DIR/runs"
    echo ")"
    cat <<'EOF'
echo "[pack] START $(date)  job=$SLURM_JOB_ID  nodes=$SLURM_NNODES ($SLURM_JOB_NODELIST)  limit $(squeue -h -j "$SLURM_JOB_ID" -o '%l, ends %e' 2>/dev/null)"
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
need=0; for r in "${RUNS[@]}"; do IFS='|' read -r _ _ k _ <<< "$r"; need=$((need + k)); done
[ "${#NODES[@]}" -eq "$need" ] || { echo "[pack] ERROR: ${#NODES[@]} nodes allocated, the runs need $need"; exit 1; }
# Every srun of a run's script goes to that run's nodes: the health pre-step (-N "$SLURM_NNODES" --ntasks-per-node=1),
# the training (node and task count from the environment below), the final single-node step (-N1 -n1: first node).
srun() {
    local a prev='' nl=$PACK_NODELIST
    for a in "$@"; do
        case $a in
            -N1|--nodes=1) nl=$PACK_NODE0 ;;
            1) case $prev in -N|--nodes) nl=$PACK_NODE0 ;; esac ;;
        esac
        prev=$a
    done
    command srun --nodelist="$nl" "$@"
}
sbatch() { echo "[pack] sbatch $*: refused, a run inside a pack does not resubmit itself" >&2; return 1; }
export -f srun sbatch
per_node() {  # <Slurm's "288(x10)" or "288"> <nodes>: the same for this run's nodes
    local v=${1%%(*}
    [[ $1 =~ ^[0-9]+(\(x[0-9]+\))?$ ]] || { echo "$1"; return; }   # not uniform: leave it
    [ "$2" -gt 1 ] && echo "$v(x$2)" || echo "$v"
}
PIDS=(); off=0
for r in "${RUNS[@]}"; do
    IFS='|' read -r id name k script rd <<< "$r"
    mine=("${NODES[@]:off:k}"); off=$((off + k))
    nl=$(scontrol show hostlist "$(IFS=,; echo "${mine[*]}")")
    log=$WORKDIR/logs/$name-$SLURM_JOB_ID.log
    echo "[pack] $id nodes=$nl log=$log"
    (
        export PACK_NODELIST=$nl PACK_NODE0=${mine[0]}
        export SLURM_JOB_NODELIST=$nl SLURM_NODELIST=$nl SLURM_NNODES=$k SLURM_JOB_NUM_NODES=$k
        export SLURM_NTASKS=$((k * TASKS_PER_NODE)) SLURM_NPROCS=$((k * TASKS_PER_NODE)) SLURM_JOB_NAME=$name
        export SLURM_TASKS_PER_NODE=$(per_node "${SLURM_TASKS_PER_NODE:-$TASKS_PER_NODE}" "$k")
        [ -z "${SLURM_JOB_CPUS_PER_NODE:-}" ] || export SLURM_JOB_CPUS_PER_NODE=$(per_node "$SLURM_JOB_CPUS_PER_NODE" "$k")
        exec bash "$script"
    ) >> "$log" 2>&1 < /dev/null &
    PIDS+=($!)
done
RC=0; i=0
for r in "${RUNS[@]}"; do
    wait "${PIDS[$i]}"; rc=$?; i=$((i + 1))
    echo "[pack] ${r%%|*} exit $rc (waited for until $(date +%T))"
    [ "$rc" -eq 0 ] || RC=1
done
echo "[pack] END $(date)  exit $RC"
exit $RC
EOF
} > "$W"
bash -n "$W" || die "bash -n $W"
KEY=$(bash -c 'source "$1" >/dev/null 2>&1; printf %s "${WANDB_API_KEY:-}"' _ "$WORKDIR/config.sh")
[ -z "$KEY" ] || [ "$(/usr/bin/grep -cF "$KEY" "$W")" = 0 ] || die "the W&B key is in $W"
unset KEY
say "wrapper $W: $TOTAL nodes x $WALLTIME ($RES)"
if [ "$DRY" = 1 ]; then cat "$W"; say "dry run: not submitted"; exit 0; fi

################ 3. submit ################
tries=0
while :; do
    # As launch.sh: the key reaches the job only through the submitting environment; nothing of this shell's Slurm
    # output formatting or a stray RESUBMIT_COUNT may reach the job bodies.
    out=$( source "$WORKDIR/config.sh" >/dev/null 2>&1
           unset RESUBMIT_COUNT SLURM_TIME_FORMAT SQUEUE_FORMAT SQUEUE_FORMAT2 SQUEUE_SORT
           FLAKY=$([ "${EXCLUDE_FLAKY:-1}" = 1 ] && "$WORKDIR/tools/flaky_nodes.sh" || true)
           sbatch ${FLAKY:+--exclude="$FLAKY"} "$W" 2>&1 )
    JOB=$(echo "$out" | sed -n 's/.*Submitted batch job \([0-9]*\).*/\1/p' | head -1)
    [ -z "$JOB" ] || break
    tries=$((tries + 1))
    case $out in
        *QOSMaxSubmitJobPerUserLimit*|*"job submit limit"*|*"Socket timed out"*|*"Unable to contact"*)
            [ $((tries % 10)) -ne 1 ] || say "submission refused ($tries): $(echo "$out" | tail -n 1 | cut -c1-160); again every 60 s"
            sleep 60 ;;
        *) echo "$out" | tail -n 5 | tee -a "$LOG"; die "sbatch $W failed" ;;
    esac
done
echo "$JOB" > "$PACK_DIR/jobid"
while IFS='|' read -r id name k script rd; do   # as launch.sh: every submitted job keeps its script under its id
    cp "$script" "$WORKDIR/logs/$name-$JOB.sbatch"
done < "$PACK_DIR/runs"
say "pack $NAME submitted $JOB after $tries refusals: $TOTAL nodes x $WALLTIME, log logs/$NAME-$JOB.log, run logs logs/<job name>-$JOB.log"

################ 4. lines ################
finish "$PACK_DIR"
