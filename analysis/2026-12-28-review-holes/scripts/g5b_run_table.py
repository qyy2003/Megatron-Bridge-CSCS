#!/usr/bin/env python3
"""G5b: run_table.py for the plain Transformer, whose logs have no "mtp_1 loss" column (no MTP layer).
run_table.py's iteration regex requires that column, so on the plain logs it finds no step ("no step logged").
This wrapper only replaces that regex by one where the mtp column is optional (absent -> None on both sides, so the
first-step "exact" check compares lm loss and None == None); everything else is run_table.py unchanged.
    python3.11 -B g5b_run_table.py --ctl <control log> [--win N] LABEL=JOBID ..."""
import os
import re
import sys

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-24-band-noise-baselines/scripts"))
import run_table as rt  # noqa: E402

rt.IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+) \|(?: mtp_1 loss: ([0-9.E+-]+) \|)?.*?"
                   r"number of skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctl", default=rt.CTL)
    ap.add_argument("--win", type=int, default=100)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    rt.render(*rt.table_rows(a.ctl, a.win, a.runs), a.win)
