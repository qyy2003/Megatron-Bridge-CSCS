#!/usr/bin/env python3
"""Brief N, N4c: the Muon matrix shapes each rank of one datacenter (instance 0) codes, from existing runs (log analysis,
login node, no torch). Writes data/n4c_shapes.json for n4c_sb_bench.py.

Source: the spectral adapter's per-rank CSV (logs/spectral_adapt/adapt_r<rank>.csv: step, rows, cols, part, bin, matrices,
...), which lists every Muon matrix part the rank owns (QKV split into its 4 parts, as the codec), measured every
MUON_ADAPT_EVERY steps (staggered), so the counts are summed over one full stagger cycle of bin-0 rows. Cross-check against
the codec of the same run where one exists (0.8B: codec log line 'rank r codes N matrices (P parts, V M values)';
9B: codec CSV xdc_r<rank>.csv, sum of parts / values over the kinds of one step). 35B-A3B has no codec run: only the
adapter (control 5594476) and the instance mapping check (instance 1's ranks hold the same shapes as instance 0's).
Rank layout (Megatron order, DP fastest after TP, then PP; global DP = 2 instances x local DP): instance 0 = the first
half of the DP ranks of every pipeline stage (0.8B: 0-3; 9B PP2 x DP4: 0-3, 8-11; 35B PP2 x DP8: 0-7, 16-23), verified
on 9B by the codec log (rank r, instance i).
"""
import csv
import json
import os
import re
import sys
from collections import Counter

RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
LOGS = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "n4c_shapes.json")

MODELS = {
    "0.8B": dict(
        run="train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcSBef-bk10-gdp2-max1000-ppmon-from500",
        step0=500, cycle=1, ranks=[0, 1, 2, 3], mirror=None,  # adapter rows of control 5566130 (copied), step 500
        codec_log="mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcSBef-bk10-gdp2-max1000-ppmon-from500-5740092.log",
        src="spectral-adapter CSV of control 5566130 (copied into run 5740092), step 500; codec log of 5740092",
        t_step=8.0, t_src="0.8B, 2 nodes, GBS 512, control 5566130 (brief)"),
    "9B": dict(
        run="train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcSBef-bk10-gdp2-max1000-gsmoke-lean-from500",
        step0=502, cycle=4, ranks=[0, 1, 2, 3, 8, 9, 10, 11], mirror={0: 4, 1: 5, 2: 6, 3: 7, 8: 12, 9: 13, 10: 14, 11: 15},
        codec_csv=True,
        src="spectral-adapter CSV of smoke 5739823 (adapt every 4: steps 502-505); codec CSV xdc_r*.csv of 5739823, step 502",
        t_step=36.8, t_src="9B, 4 nodes, smoke 5726851 (brief)"),
    "35B-A3B": dict(
        run="train-q35a3b-gbs4096-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max1600-ppmon-gbs4096-fix-from1500",
        step0=1501, cycle=24, ranks=list(range(0, 8)) + list(range(16, 24)),
        mirror={r: r + 8 for r in list(range(0, 8)) + list(range(16, 24))},
        src="spectral-adapter CSV of control 5594476 (adapt every 24: steps 1501-1524); no codec run on 35B-A3B",
        t_step=94.7, t_src="35B-A3B, 8 nodes, GBS 4096, control 5594476: median of 100 steps 1501-1600 = 94.72 s (min 93.7)"),
}


def adapter_parts(path, step0, cycle):
    c = Counter()
    with open(path) as f:
        for row in csv.DictReader(f):
            s = int(row["step"])
            if step0 <= s < step0 + cycle and int(row["bin"]) == 0:
                c[(int(row["rows"]), int(row["cols"]), int(row["part"]))] += int(row["matrices"])
    return c


def summary(c):
    parts = sum(c.values())
    mats = sum(n for (r, k, p), n in c.items() if p <= 0)  # whole matrices (part -1) + first QKV part (part 0)
    vals = sum(r * k * n for (r, k, p), n in c.items())
    return parts, mats, vals


def main():
    out, ok = {}, True
    for name, cfg in MODELS.items():
        d = os.path.join(RUNS, cfg["run"], "logs")
        ranks = {}
        for r in cfg["ranks"]:
            c = adapter_parts(os.path.join(d, "spectral_adapt", f"adapt_r{r:03d}.csv"), cfg["step0"], cfg["cycle"])
            ranks[r] = c
            if cfg.get("mirror"):
                m = adapter_parts(os.path.join(d, "spectral_adapt", f"adapt_r{cfg['mirror'][r]:03d}.csv"), cfg["step0"],
                                  cfg["cycle"])
                if m != c:
                    print(f"{name}: rank {r} and its instance-1 mirror {cfg['mirror'][r]} differ", file=sys.stderr)
                    ok = False
        checks = []
        if "codec_log" in cfg:
            pat = re.compile(r"rank (\d+) codes (\d+) matrices \((\d+) parts, ([0-9.]+)M values\)")
            seen = {}
            with open(os.path.join(LOGS, cfg["codec_log"]), errors="replace") as f:
                for line in f:
                    mm = pat.search(line)
                    if mm and "xdc_codec" in line:
                        seen[int(mm.group(1))] = (int(mm.group(2)), int(mm.group(3)), float(mm.group(4)))
            for r, c in ranks.items():
                parts, mats, vals = summary(c)
                cm, cp, cv = seen[r]
                good = (cm, cp) == (mats, parts) and abs(cv - vals / 1e6) < 0.051
                checks.append(f"rank {r}: adapter {mats} matrices / {parts} parts / {vals / 1e6:.1f} M, codec log {cm} / {cp} "
                              f"/ {cv} M {'OK' if good else 'MISMATCH'}")
                ok &= good
        if cfg.get("codec_csv"):
            for r, c in ranks.items():
                parts, mats, vals = summary(c)
                cp = cv = 0
                with open(os.path.join(d, "xdc_codec", f"xdc_r{r:03d}.csv")) as f:
                    for row in csv.DictReader(f):
                        if int(row["step"]) == cfg["step0"]:
                            cp += int(row["parts"])
                            cv += int(row["values"])
                good = (cp, cv) == (parts, vals)
                checks.append(f"rank {r}: adapter {parts} parts / {vals} values, codec CSV {cp} / {cv} {'OK' if good else 'MISMATCH'}")
                ok &= good
        tot = [summary(c) for c in ranks.values()]
        out[name] = dict(
            source=cfg["src"], t_step=cfg["t_step"], t_step_source=cfg["t_src"], instance0_ranks=cfg["ranks"],
            ranks={str(r): [[rr, k, p, n] for (rr, k, p), n in sorted(c.items())] for r, c in ranks.items()},
            per_dc=dict(parts=sum(t[0] for t in tot), matrices=sum(t[1] for t in tot), values=sum(t[2] for t in tot)),
            per_rank_values=[t[2] for t in tot], checks=checks)
        pd = out[name]["per_dc"]
        print(f"{name}: {len(ranks)} ranks per DC, {pd['matrices']} matrices / {pd['parts']} parts / {pd['values'] / 1e6:.1f} M "
              f"values per DC; per rank {min(out[name]['per_rank_values']) / 1e6:.1f}-{max(out[name]['per_rank_values']) / 1e6:.1f} M")
        for s in checks:
            print("   ", s)
        shapes = Counter()
        for c in ranks.values():
            for (rr, k, p), n in c.items():
                shapes[(rr, k)] += n
        print("    shapes per DC:", ", ".join(f"{a}x{b}:{n}" for (a, b), n in sorted(shapes.items())))
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", os.path.normpath(OUT), "checks", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
