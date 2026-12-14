#!/bin/bash
# Regenerate the hand-back tables (login node, standard-library Python, reads logs only).
# Run from the repository root:  bash analysis/2026-12-08-pingpong-scaling/scripts/make_tables.sh
# The front CSVs come from pingpong_front.py (commands in ../RUNS.md and WORKLOG §16).
set -euo pipefail
D=analysis/2026-12-08-pingpong-scaling
PY=python3.11
L08=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log
L9=logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon-5567307.log
L35=logs/mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max500-ppmon-5567432.log
R9=logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3789784.log
R35=logs/mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3708048.log
R35b=logs/mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-max500-3706874.log

$PY $D/scripts/tables_model.py --data $D/data/0.8b-500 --model 0.8b --joblog $L08 > $D/data/0.8b-500/tables.md
$PY $D/scripts/tables_model.py --data $D/data/9b --model 9b --joblog $L9 \
    --pair "monitor 5567307 − October 3789784 (muon-zero1 + GDP2, same layout)|$L9|$R9" > $D/data/9b/tables.md
$PY $D/scripts/tables_model.py --data $D/data/35b --model 35b-a3b --joblog $L35 \
    --pair "monitor 5567432 − October 3708048 (muon-zero1 + GDP2, same layout)|$L35|$R35" \
    --pair "monitor 5567432 − October 3706874 (plain muon, no ZeRO-1 / GDP2, older patch set)|$L35|$R35b" \
    --pair "noise reference: October 3706874 − 3708048|$R35b|$R35" > $D/data/35b/tables.md
$PY $D/scripts/cross_model.py --run 0.8B:$D/data/0.8b-500 --run 9B:$D/data/9b --run 35B-A3B:$D/data/35b \
    > $D/data/cross_model.md
echo "tables written"
