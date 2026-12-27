#!/bin/bash
# queue_manager.sh: submit the lead's debug jobs in a fixed priority order (lead, 2026-12-26). Each line of the list is
# "pack <snapshot> <logfile> <id...>" or "one <snapshot> <id-mode>"; the next item is tried only after the previous one
# has been accepted by sbatch (the QOS allows 2 submitted jobs per user, so order of acceptance = order of running).
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-25-adaptive-link-codec
P=/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/pack
while read -r kind snap rest; do
    [ -z "$kind" ] && continue
    case $kind in
        pack) log=$P/${rest%% *}; ids=${rest#* }; : > "$log.started"
              LOG=$log nohup setsid $A/scripts/pack_screens.sh --snapshot "$snap" --launcher $A/scripts/launch_l3.sh $ids > /dev/null 2>&1 < /dev/null &
              while ! /usr/bin/grep -q " submitted [0-9]" "$log" 2>/dev/null; do sleep 20; done
              echo "$(date '+%F %T') pack $ids: $(/usr/bin/grep -o 'submitted [0-9]*' "$log" | tail -1)" >> $P/queue_manager.log ;;
        one)  $P/submit_retry.sh "$snap" "$rest" >> $P/fast8.log 2>&1
              echo "$(date '+%F %T') one $rest: $(tail -1 $P/fast8.log | cut -c1-80)" >> $P/queue_manager.log ;;
    esac
done < "$1"
echo "$(date '+%F %T') list $1 done" >> $P/queue_manager.log
