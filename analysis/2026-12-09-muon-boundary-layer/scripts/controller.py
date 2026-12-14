"""What the boundary-layer controller did, and the chatter measures against the Muon baseline (stdlib only).

    python3.11 -I controller.py --run LABEL:ADAPT_DIR [--run ...] --base LABEL --lr-csv ../data/loss_steps.csv \
        [--out ../data]

Input: adapt_r000..r003.csv of each run (one line per step, shape group (rows, cols, part) and rank bin).
Ranks 4-7 are the second mock datacenter and hold bit-identical files (checked with cmp), so only 0-3 are read.
Logged per line (patch muon-spectral; see the campaign README §4): matrices (parts), dirs, after / abs_after /
uphill / dirs_after (slope after the step along direction i of Muon's *unshortened* update o_i, so comparable
between runs), before_in (in-sample slope before the step), sum_c / min_c (sum / min of f), and for BL f_lt1,
hhat (sum of H_b over parts with H_b > 0), hhat_parts, and the step's secant sums dg_p, p_p, dg_z, p_z.

Per run, block (B = 50, 100 line steps) and bin, summed over all shape groups:
    f<1          sum f_lt1 / sum dirs                 share of directions shortened
    mean f       sum sum_c / sum dirs                 mean step factor (1 = Muon)
    f | f<1      (sum_c - (dirs - f_lt1)) / f_lt1     mean factor of the shortened directions
    H>0          sum hhat_parts / sum matrices        share of parts with a curvature estimate (else f = 1)
    H            sum hhat / sum hhat_parts            mean H_b over parts that have one
    OLS, IV      sum dg_p / sum p_p, sum dg_z / sum p_z   block-pooled secants of that step (raw, before the EMA)
    |a|/dir      sum abs_after / sum dirs_after       chatter amplitude
    uphill       sum uphill / sum dirs_after
    a/b          sum after(s) / sum before_in(s - 1)  end slope over start slope (-1 = symmetric hop)
    sum a        sum after / steps in block            net end slope per step (negative = past the optimum)
Also per block and kind of matrix (shape groups mapped as in the 2026-12-08 campaign), all bins and the top
three bins (rank 1 to 2%). Writes <out>/ctrl_steps_bins.csv, ctrl_blocks<B>_bins.csv, ctrl_blocks100_kinds.csv
and prints markdown tables.
"""
import argparse
import csv
import os
from collections import defaultdict

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
KINDS = {(7168, 1024, -1): "MLP fc1", (1024, 3584, -1): "MLP fc2", (8224, 1024, -1): "GDN in_proj",
         (1024, 2048, -1): "GDN out/attn proj/eh", (2048, 1024, 0): "attn Q", (2048, 1024, 1): "attn gate",
         (512, 1024, 2): "attn K", (512, 1024, 3): "attn V"}
SUMS = ("matrices", "dirs", "after", "abs_after", "before_in", "uphill", "sum_c", "dirs_after", "f_lt1", "hhat",
        "hhat_parts", "sec_dirs", "dg_p", "p_p", "dg_z", "p_z")


def read_run(d):
    per = defaultdict(lambda: [0.0] * len(SUMS))  # (step, bin) -> sums
    perk = defaultdict(lambda: [0.0] * len(SUMS))  # (step, kind, bin) -> sums
    for r in range(4):
        with open(os.path.join(d, "adapt_r%03d.csv" % r)) as fh:
            rd = csv.DictReader(fh)
            for row in rd:
                s, b = int(row["step"]), int(row["bin"])
                kind = KINDS[(int(row["rows"]), int(row["cols"]), int(row["part"]))]
                v = [float(row.get(k) or 0.0) for k in SUMS]
                for acc in (per[(s, b)], perk[(s, kind, b)]):
                    for i, x in enumerate(v):
                        acc[i] += x
    return per, perk


def metrics(S, prev_before):
    g = dict(zip(SUMS, S))
    m = {}
    dv = lambda a, b: a / b if b else float("nan")
    m["f<1"] = dv(g["f_lt1"], g["dirs"])
    m["mean f"] = dv(g["sum_c"], g["dirs"])
    m["f|f<1"] = dv(g["sum_c"] - (g["dirs"] - g["f_lt1"]), g["f_lt1"])
    m["H>0"] = dv(g["hhat_parts"], g["matrices"])
    m["H"] = dv(g["hhat"], g["hhat_parts"])
    m["OLS"] = dv(g["dg_p"], g["p_p"])
    m["IV"] = dv(g["dg_z"], g["p_z"])
    m["|a|/dir"] = dv(g["abs_after"], g["dirs_after"])
    m["uphill"] = dv(g["uphill"], g["dirs_after"])
    m["a/b"] = dv(g["after"], prev_before)
    m["sum a"] = g["after"]
    return m


COLS = ("f<1", "mean f", "f|f<1", "H>0", "H", "OLS", "IV", "|a|/dir", "uphill", "a/b", "sum a")


def blocks(per, keyrest, B, steps):
    """Sum per block of B line steps; prev_before = before_in summed over the lines s - 1."""
    out = {}
    ib = SUMS.index("before_in")
    for b0 in range(1, max(steps) + 1, B):
        S = [0.0] * len(SUMS)
        pb = 0.0
        n = 0
        for s in range(b0, b0 + B):
            if (s,) + keyrest not in per:
                continue
            n += 1
            for i, x in enumerate(per[(s,) + keyrest]):
                S[i] += x
            if (s - 1,) + keyrest in per:
                pb += per[(s - 1,) + keyrest][ib]
        if n:
            m = metrics(S, pb)
            m["sum a"] /= n
            out[b0] = m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--lr-csv", required=True)
    ap.add_argument("--out", default="../data")
    a = ap.parse_args()
    lr = {}
    with open(a.lr_csv) as fh:
        for row in csv.DictReader(fh):
            lr[int(row["step"])] = float(row["lr"])
    data = {}
    for spec in a.run:
        lab, d = spec.split(":", 1)
        data[lab] = read_run(d)
    labels = list(data)
    steps = sorted({k[0] for k in data[a.base][0]})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ctrl_steps_bins.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "step", "bin"] + list(SUMS))
        for lab in labels:
            per = data[lab][0]
            for (s, b) in sorted(per):
                w.writerow([lab, s, b] + ["%.6g" % x for x in per[(s, b)]])
    res = {}
    for B in (50, 100):
        with open(os.path.join(a.out, "ctrl_blocks%d_bins.csv" % B), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "first", "last", "lr_last", "bin"] + list(COLS))
            for lab in labels:
                for b in range(8):
                    bl = blocks(data[lab][0], (b,), B, steps)
                    res[(lab, B, b)] = bl
                    for b0, m in bl.items():
                        w.writerow([lab, b0, b0 + B - 1, "%.3e" % lr.get(b0 + B - 1, float("nan")), BINS[b]]
                                   + ["%.5g" % m[c] for c in COLS])
    kinds = sorted(set(KINDS.values()))
    resk = {}
    with open(os.path.join(a.out, "ctrl_blocks100_kinds.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "first", "last", "kind", "bins"] + list(COLS))
        for lab in labels:
            perk = data[lab][1]
            for kind in kinds:
                for bname, bset in (("all", range(8)), ("top3", range(3))):
                    agg = defaultdict(lambda: [0.0] * len(SUMS))
                    for (s, k, b), v in perk.items():
                        if k == kind and b in bset:
                            acc = agg[(s,)]
                            for i, x in enumerate(v):
                                acc[i] += x
                    bl = blocks(agg, (), 100, steps)
                    resk[(lab, kind, bname)] = bl
                    for b0, m in bl.items():
                        w.writerow([lab, b0, b0 + 99, kind, bname] + ["%.5g" % m[c] for c in COLS])

    show = (1, 101, 201, 301, 401, 501, 601, 701, 801, 901)
    ctrl = [l for l in labels if l != a.base]
    for lab in ctrl:
        for col, fmt in (("f<1", "%.2f"), ("f|f<1", "%.2f"), ("H>0", "%.2f"), ("H", "%.3g"), ("OLS", "%.2g")):
            print("\n## %s: %s per bin, 100-step blocks\n" % (lab, col))
            print("| steps | lr end | " + " | ".join(BINS) + " |")
            print("|---|---:|" + "---:|" * 8)
            for b0 in show:
                print("| %d–%d | %.1e | " % (b0, b0 + 99, lr[b0 + 99]) + " | ".join(
                    fmt % res[(lab, 100, b)][b0][col] for b in range(8)) + " |")
        print("\n## %s: H x mean lr of the block (f < 1 iff sigma / o < H lr / (k kappa)), top 4 bins\n" % lab)
        print("| steps | mean lr | " + " | ".join(BINS[:4]) + " |")
        print("|---|---:|" + "---:|" * 4)
        for b0 in show:
            ml = sum(lr[s] for s in range(b0, b0 + 100)) / 100
            print("| %d–%d | %.2e | " % (b0, b0 + 99, ml) + " | ".join(
                "%.2e" % (res[(lab, 100, b)][b0]["H"] * ml) for b in range(4)) + " |")
        print("\n## %s: share of directions with f < 1 per kind (all bins / top 3 bins), 100-step blocks\n" % lab)
        print("| kind | " + " | ".join("%d–%d" % (b0, b0 + 99) for b0 in show) + " |")
        print("|---|" + "---:|" * len(show))
        for kind in kinds:
            print("| %s | " % kind + " | ".join("%.2f/%.2f" % (resk[(lab, kind, "all")][b0]["f<1"],
                                                            resk[(lab, kind, "top3")][b0]["f<1"]) for b0 in show) + " |")
        print("\n## %s: mean f per kind (all bins), 100-step blocks\n" % lab)
        print("| kind | " + " | ".join("%d–%d" % (b0, b0 + 99) for b0 in show) + " |")
        print("|---|" + "---:|" * len(show))
        for kind in kinds:
            print("| %s | " % kind + " | ".join("%.3f" % resk[(lab, kind, "all")][b0]["mean f"] for b0 in show) + " |")
    for col, fmt in (("|a|/dir", "%.3g"), ("uphill", "%.2f"), ("a/b", "%.2f"), ("sum a", "%.3g")):
        print("\n## %s per bin, 100-step blocks: %s\n" % (col, " / ".join(labels)))
        print("| steps | " + " | ".join(BINS) + " |")
        print("|---|" + "---:|" * 8)
        for b0 in show:
            print("| %d–%d | " % (b0, b0 + 99) + " | ".join(
                " / ".join(fmt % res[(l, 100, b)][b0][col] for l in labels) for b in range(8)) + " |")
    print("\n## Ratio to %s of |a|/dir per bin, 100-step blocks: %s\n" % (a.base, " / ".join(ctrl)))
    print("| steps | " + " | ".join(BINS) + " |")
    print("|---|" + "---:|" * 8)
    for b0 in show:
        print("| %d–%d | " % (b0, b0 + 99) + " | ".join(
            " / ".join("%.2f" % (res[(l, 100, b)][b0]["|a|/dir"] / res[(a.base, 100, b)][b0]["|a|/dir"]) for l in ctrl)
            for b in range(8)) + " |")
    print("\n## Net end slope summed over all bins and groups (per step, block mean): %s\n" % " / ".join(labels))
    print("| steps | " + " | ".join(labels) + " |")
    print("|---|" + "---:|" * len(labels))
    for b0 in show:
        print("| %d–%d | " % (b0, b0 + 99) + " | ".join(
            "%.3g" % sum(res[(l, 100, b)][b0]["sum a"] for b in range(8)) for l in labels) + " |")


if __name__ == "__main__":
    main()
