"""H1 test for 9B: per-kind (x stage) noise-scale growth 501-520 -> 1,001-1,020 vs front recession (front_blocks.md).

    python3 h1_9b.py <9b-1000/front_blocks.md> data/9b_norms/kinds.csv > data/9b_norms/h1_9b.md
Recession = uphill change per bin (5-10 / 10-25 / 25-50 / 50-100%) between two 100-step blocks; growth = B_simple
ratio (ratio of sums). attn Q/K/V/gate share the fused qkv noise number. numpy only.
"""
import csv
import re
import sys

import numpy as np

MAP = {"MLP fc1": "mlp fc1", "MLP fc2": "mlp fc2", "GDN in_proj": "gdn in_proj",
       "GDN out_proj + attn proj": "gdn out_proj + attn proj", "attn K": "attn qkv", "attn Q": "attn qkv",
       "attn V": "attn qkv", "attn gate": "attn qkv", "eh_proj": "mtp eh_proj", "all": "all",
       "stage 0": ("all", "s0"), "stage 1": ("all", "s1")}
BINS = ("5-10%", "10-25%", "25-50%", "50-100%")


def parse(fn):
    out, sec, head = {}, None, None
    for line in open(fn):
        if line.startswith("### "):
            sec = line[4:].strip()
        elif line.startswith("| block"):
            head = [c.strip() for c in line.strip().strip("|").split("|")]
        elif sec and line.startswith("| ") and re.match(r"\| \d", line):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            out[(sec, c[0].replace("–", "-"))] = dict(zip(head, c))
    return out


def rank(x):
    return np.argsort(np.argsort(x)).astype(float)


def main():
    fb = parse(sys.argv[1])
    ks = {(r["label"], r["kind"], r["stage"]): float(r["B_simple"]) for r in csv.DictReader(open(sys.argv[2]))}
    pts = []
    for a, b0 in (("401-500", "401"), ("501-600", "501")):
        print(f"\n## {a} -> 901-1000\n\n| front kind | stage | noise kind | B/GBS 500 -> 1000 | growth | front | "
              "d uphill " + " / ".join(BINS) + " | mean d (5-50%) |\n|---|---|---|---|---:|---|---|---:|")
        for sec in sorted({s for s, _ in fb}):
            kind, _, st = sec.partition(" | ")
            if kind not in MAP:
                continue
            nk = MAP[kind]
            stage = st or "all"
            if isinstance(nk, tuple):
                nk, stage = nk
            k0, k1 = ("from500", nk, stage), ("from1000", nk, stage)
            if k0 not in ks or (sec, a) not in fb:
                continue
            u0, u1 = fb[(sec, a)], fb[(sec, "901-1000")]
            d = [float(u1[x]) - float(u0[x]) for x in BINS]
            g = ks[k1] / ks[k0]
            md = float(np.mean(d[:3]))
            print(f"| {kind} | {stage} | {nk} | {ks[k0] / 512:.3f} -> {ks[k1] / 512:.3f} | {g:.2f} | "
                  f"{u0['front pooled']} -> {u1['front pooled']} | " + " / ".join(f"{x:+.2f}" for x in d)
                  + f" | {md:+.3f} |")
            if kind not in ("all", "stage 0", "stage 1"):
                pts.append((a, kind, stage, g, md))
        for sel, lab in ((lambda p: p[2] == "all", "kinds, whole model"), (lambda p: p[2] != "all", "kinds x stage")):
            P = [p for p in pts if p[0] == a and sel(p)]
            x, y = np.log([p[3] for p in P]), np.array([p[4] for p in P])
            # H1: more growth -> more recession (more negative d): expect negative correlation
            print(f"\n{lab}: n = {len(P)}, Pearson(log growth, mean d) = {np.corrcoef(x, y)[0, 1]:+.2f}, "
                  f"Spearman = {np.corrcoef(rank(x), rank(y))[0, 1]:+.2f} (H1 expects < 0)")


if __name__ == "__main__":
    main()
