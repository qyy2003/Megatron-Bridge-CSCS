"""B_simple per kind of matrix and per block of steps for several full-gradstat runs (noise_scale.py's estimator).

    python3.11 noise_blocks.py --run gbs16:16:<run>/logs/gradstat --run gbs64:64:<dir> --run gbs512:512:<dir> \
        [--blocks 1:1000:100] [--out data/noise_blocks.csv] > noise_blocks.md

Per run (LABEL:GBS:DIR), block and kind (noise_scale.kind; MLP also split into fc1 / fc2, attention into qkv /
proj, GDN into in_proj / out_proj): tr(Sigma), |g|^2, B_simple = tr(Sigma) / |g|^2 (sequences; ratio of sums
over the kind's matrices and the block's steps), noise share of |G|^2 = tr(Sigma)/GBS / |G|^2 and
B_simple / GBS.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise_scale as ns  # noqa: E402

SUB = (("linear_fc1", "mlp fc1"), ("linear_fc2", "mlp fc2"), ("linear_qkv", "attn qkv"),
       ("linear_proj", "attn proj"), ("in_proj", "gdn in_proj"), ("out_proj", "gdn out_proj"))
ORDER = ("all", "attention", "attn qkv", "attn proj", "gdn", "gdn in_proj", "gdn out_proj", "mlp", "mlp fc1",
         "mlp fc2", "mtp")


def kinds_of(name):
    k = ns.kind(name)
    if k in ("embed_out", "other"):
        return []
    out = ["all", k]
    if k != "mtp":
        out += [lab for key, lab in SUB if key in name][:1]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--blocks", default="1:1000:100")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    first, last, size = (int(x) for x in a.blocks.split(":"))
    nb = (last - first) // size + 1
    res = {}
    labels = []
    for spec in a.run:
        lab, gbs, path = spec.split(":", 2)
        gbs = float(gbs)
        labels.append((lab, gbs))
        full = ns.load_full(path, lambda s: first <= s <= last)
        acc = defaultdict(list)
        for (name, step), row in full.items():
            for k in kinds_of(name):
                acc[((step - first) // size, k)].append(row)
        for (b, k), rows in acc.items():
            tr, g2, bs = ns.estimate(rows, gbs / 2)
            share = (tr / gbs) / sum(r[2] for r in rows)
            res[(lab, b, k)] = (len(rows), tr, g2, bs, share, gbs)
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "gbs", "block_first", "block_last", "kind", "rows", "trSigma", "g2", "B_simple",
                        "noise_share_G2", "B_simple_over_gbs"])
            for (lab, b, k), (n, tr, g2, bs, sh, gbs) in sorted(res.items()):
                w.writerow([lab, int(gbs), first + b * size, first + (b + 1) * size - 1, k, n, f"{tr:.6g}",
                            f"{g2:.6g}", f"{bs:.4g}", f"{sh:.4f}", f"{bs / gbs:.4g}"])
    for lab, gbs in labels:
        print(f"\n### {lab} (GBS {gbs:g}): B_simple in sequences (noise share of |G|^2)\n")
        ks = [k for k in ORDER if any((lab, b, k) in res for b in range(nb))]
        print("| block | " + " | ".join(ks) + " |")
        print("|---" * (len(ks) + 1) + "|")
        for b in range(nb):
            cells = [f"{first + b * size}–{first + (b + 1) * size - 1}"]
            for k in ks:
                r = res.get((lab, b, k))
                cells.append(f"{r[3]:.0f} ({r[4]:.2f})" if r else "")
            print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
