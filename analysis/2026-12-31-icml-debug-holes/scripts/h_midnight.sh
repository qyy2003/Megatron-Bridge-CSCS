#!/bin/bash
# Brief H: at 00:00 on 1.1.2027 end the debug queue loop (stop file) and cancel Brief H's debug jobs that are still PENDING.
# Running jobs are left alone. Only job ids listed in data/h_jobs.tsv are touched.
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-31-icml-debug-holes
LOG=$PWD/$A/data/h_queue.log
sleep $(( $(date -d '2027-01-01 00:00:00' +%s) - $(date +%s) ))
touch $A/data/h_queue.stop
echo "$(date '+%F %T') [midnight] stop file touched (no further debug submissions)" >> "$LOG"
sleep 5
for j in $(cut -f2 $A/data/h_jobs.tsv); do
    st=$(squeue -h -j "$j" -o %T 2>/dev/null)
    if [ "$st" = PENDING ]; then
        scancel "$j" && echo "$(date '+%F %T') [midnight] cancelled pending $j" >> "$LOG"
    elif [ -n "$st" ]; then
        echo "$(date '+%F %T') [midnight] left $j ($st)" >> "$LOG"
    fi
done
