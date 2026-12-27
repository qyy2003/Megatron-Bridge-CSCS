#!/bin/bash
# submit_retry.sh <snapshot> <id-mode> [wait-for-file-pattern]: submit one launch_l3.sh run to debug, retrying every 60 s while
# the QOS refuses (2 submitted per user). Lead, 2026-12-26. From the repo root.
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS || exit 1
A=analysis/2026-12-25-adaptive-link-codec
n=0
while :; do
    out=$(SRC_SNAPSHOT=$1 $A/scripts/launch_l3.sh $2 2>&1)
    if echo "$out" | /usr/bin/grep -q "Submitted batch job"; then echo "$(date '+%F %T') $2 $(echo "$out" | /usr/bin/grep 'Submitted batch job') after $n refusals"; exit 0; fi
    if ! echo "$out" | /usr/bin/grep -qi "QOSMaxSubmitJobPerUserLimit\|Job violates accounting/QOS policy"; then
        echo "$(date '+%F %T') $2 unexpected failure:"; echo "$out" | tail -5 | cut -c1-300; exit 1; fi
    n=$((n + 1)); sleep 60
done
