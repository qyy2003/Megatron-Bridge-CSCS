#!/bin/bash
# Brief H5: launch ES + EF on 8 nodes (debug 0:30) at the alpha the smoke pack gives for a target rate. From the repo root
# (h_queue.sh list line):   ok analysis/2026-12-31-icml-debug-holes/scripts/h5_submit.sh <target bits/value>
# Prints the chosen alpha and launch.sh's output ("Submitted batch job <id>"); the choice goes to data/h5_choice.log.
set -euo pipefail
A=analysis/2026-12-31-icml-debug-holes
t=${1:?usage: h5_submit.sh <target bits/value>}
a=$(python3.11 -B $A/scripts/h5_choose.py "$t" --table 2>> $A/data/h5_choice.log)
echo "$(date '+%F %T') target $t bits/value -> ES:$a" | tee -a $A/data/h5_choice.log
exec $A/scripts/launch_h2.sh "ES$a-fast8"
