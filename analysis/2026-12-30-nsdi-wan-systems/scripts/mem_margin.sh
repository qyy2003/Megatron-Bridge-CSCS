#!/bin/bash
# Brief N, N2a (worker C, 2026-12-30): memory margin of a 9B lean smoke from the codec's memory lines
#   xdc_codec memory step <N> rank <R> <where>: allocated A GiB, reserved R, peak allocated P, peak reserved Q, device free F
# left = F + R - P (GiB; = 95 GiB - peak allocated - memory outside PyTorch); rule (brief C README 88-90): >= 8 GiB on
# every task that prints the lines (ranks 0 and 15 bind). Prints the lowest margin per srun task, lowest first.
#   analysis/2026-12-30-nsdi-wan-systems/scripts/mem_margin.sh <job log>
# Smoke 5726851 (lean + lag:1 + nesthead k 2): task 15 12.71 GiB (step 504: peak 67.43, reserved 74.04, free 6.10),
# task 0 18.12 GiB.
set -euo pipefail
grep "xdc_codec memory step" "$1" \
  | sed -E 's/^ *([0-9]+): .*memory step ([0-9]+) rank ([0-9]+) [^:]*: allocated [0-9.]+ GiB, reserved ([0-9.]+), peak allocated ([0-9.]+), peak reserved [0-9.]+, device free ([0-9.]+).*/\1 \2 \3 \5 \4 \6/' \
  | awk 'NF == 6 && $1 ~ /^[0-9]+$/ { m = $6 + $5 - $4; n++
           if (!($1 in mn) || m < mn[$1]) { mn[$1] = m; w[$1] = sprintf("step %s rank %s: peak allocated %s, reserved %s, device free %s", $2, $3, $4, $5, $6) } }
         END { if (!n) { print "no xdc_codec memory lines"; exit 1 }
               for (k in mn) printf "task %s: lowest left %.2f GiB (%s)%s\n", k, mn[k], w[k], (mn[k] < 8 ? "  BELOW 8 GiB" : "") }' \
  | sort -t: -k2 -g -s | sort -k5 -g
