"""35B-A3B noise scale from the norm-only gradstat files: kinds, layers, experts by load, step halves.

Same estimator as noise_scale.py (B_simple = tr(Sigma) / |g|^2 in sequences, ratio of sums over the matrices
and steps of a group; noise share of |G|^2 = B_simple / (B_simple + GBS)). Kinds as noise_scale.py, but the
shared-expert gate vector goes to `other`, MTP and word embeddings / output layer are reported apart and kept
out of `dense` (= attention + GDN). Routed experts are grouped per (layer, expert) (fc1 + fc2) with relative
load l = tokens per step / mean over experts (65,536 = 16 sequences' worth at GBS 512, top-8 of 256).
If each token adds independent noise with the same per-token signal-to-noise as the shared expert,
B_simple(expert) = 32 / l x B_simple(shared): the column `B x l / 32` is then the shared expert's B_simple.

    python3 noise_35b.py <gradnorms dir> --gbs 512 --label from1000 --out-dir <dir>
writes <dir>/layers_<label>.csv, <dir>/expert_bins_<label>.csv and prints markdown tables. numpy only.
"""

import argparse
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noise_scale import load_norms, kind as base_kind  # noqa: E402

ORDER = ("routed_expert", "routed_expert@s0", "routed_expert@s1", "shared_expert", "shared_expert@s0",
         "shared_expert@s1", "router", "attention", "gdn", "dense", "other", "mtp", "embed_out")
LOAD_BINS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e9)


def kind(gid):
    k = base_kind(gid)
    if k == "shared_expert" and gid.endswith("gate_weight"):
        return "other"
    return k


def est(rows, b, gbs):
    a = sum(r[0] for r in rows)
    bb = sum(r[1] for r in rows)
    g = sum(r[2] for r in rows)
    m = (a + bb) / 2
    tr, g2 = 2 * b * (m - g), 2 * g - m
    bs = tr / g2 if g2 > 0 else float("nan")
    return bs, (tr / (2 * b)) / g if g else float("nan"), g2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--gbs", type=float, default=512)
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--split", type=int, default=21, help="first decoder layer of pipeline stage 1")
    args = p.parse_args()
    b = args.gbs / 2
    aa, gg, tokens, _ = load_norms(args.path, lambda s: True)
    steps = sorted({s for _, s in aa[0]})
    half = steps[len(steps) // 2]
    rows = defaultdict(list)  # (group key) -> rows
    for key, a0 in aa[0].items():
        if key not in aa[1]:
            continue
        gid, step = key
        row = (a0, aa[1][key], gg[0][key])
        k = kind(gid)
        h = "h1" if step < half else "h2"
        lm = re.search(r"decoder\.layers\.(\d+)\.", gid)
        extra = []
        if k in ("attention", "gdn"):
            extra = ["dense"]
        elif lm and k in ("routed_expert", "shared_expert"):
            extra = [k + ("@s0" if int(lm.group(1)) < args.split else "@s1")]
        for kk in [k] + extra:
            rows[("kind", kk)].append(row)
            rows[("kind", kk, h)].append(row)
        if lm and k in ("routed_expert", "shared_expert", "router", "attention", "gdn"):
            rows[("layer", int(lm.group(1)), k)].append(row)
        em = re.search(r"decoder\.layers\.(\d+)\..*experts\..+\.e(\d+)$", gid)
        if em and k == "routed_expert":
            rows[("expert", int(em.group(1)), int(em.group(2)))].append(row)

    # tokens per step per (layer, expert)
    load = {}
    for (rid, step), vec in tokens.items():
        lm = re.search(r"decoder\.layers\.(\d+)\.mlp\.router", rid)
        if not lm:
            continue
        L = int(lm.group(1))
        for e, t in enumerate(vec):
            load.setdefault((L, e), []).append(float(t))
    mean_load = np.mean([np.mean(v) for v in load.values()])

    out = sys.stdout
    out.write(f"## {args.label}: steps {steps[0]}-{steps[-1]} ({len(steps)}), GBS {args.gbs:g}, mean tokens per expert "
              f"per step {mean_load:.0f}\n\n")
    out.write("| kind | rows | B_simple (seq) | B_simple / GBS | noise share | B_simple steps 1st half / 2nd half |\n")
    out.write("|---|---:|---:|---:|---:|---|\n")
    res = {}
    for k in ORDER:
        r = rows.get(("kind", k))
        if not r:
            continue
        bs, sh, _ = est(r, b, args.gbs)
        h1 = est(rows[("kind", k, "h1")], b, args.gbs)[0]
        h2 = est(rows[("kind", k, "h2")], b, args.gbs)[0]
        res[k] = bs
        out.write(f"| {k} | {len(r)} | {bs:.0f} | {bs / args.gbs:.2f} | {sh:.3f} | {h1:.0f} / {h2:.0f} |\n")
    if "routed_expert" in res and "shared_expert" in res:
        out.write(f"\nrouted / shared = {res['routed_expert'] / res['shared_expert']:.1f}x\n")

    # experts: per expert estimate, then load bins (ratio of sums inside the bin)
    per = []
    for key, r in rows.items():
        if key[0] != "expert":
            continue
        L, e = key[1], key[2]
        bs, sh, g2 = est(r, b, args.gbs)
        l = np.mean(load[(L, e)]) / mean_load if (L, e) in load else float("nan")
        per.append((L, e, l, bs, g2, r))
    per.sort(key=lambda x: x[2])
    allper = per
    for stage, per in (("s0", [x for x in allper if x[0] < args.split]), ("s1", [x for x in allper if x[0] >= args.split])):
        bins_out = expert_bins(per, b, args, out, stage)
        with open(os.path.join(args.out_dir, f"expert_bins_{args.label}_{stage}.csv"), "w") as f:
            f.write("load_lo,load_hi,experts,mean_load,B_simple,median_expert_B,share_g2_nonpos\n")
            for x in bins_out:
                f.write(",".join(f"{v:.6g}" for v in x) + "\n")
    write_layers(rows, b, args, out)


def expert_bins(per, b, args, out, stage):
    out.write(f"\nRouted experts, stage {stage}, by relative load l (per (layer, expert), fc1 + fc2; B_simple = ratio of sums in the bin)\n\n")
    out.write("| load bin | experts | mean l | B_simple (seq) | B x l | B x l / 32 | median per-expert B (g2>0) | "
              "share g2<=0 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
    bins_out = []
    for lo, hi in zip(LOAD_BINS[:-1], LOAD_BINS[1:]):
        sel = [x for x in per if lo <= x[2] < hi]
        if not sel:
            continue
        r = [row for x in sel for row in x[5]]
        bs = est(r, b, args.gbs)[0]
        ml = float(np.mean([x[2] for x in sel]))
        good = [x[3] for x in sel if x[4] > 0]
        med = float(np.median(good)) if good else float("nan")
        neg = 1 - len(good) / len(sel)
        bins_out.append((lo, hi, len(sel), ml, bs, med, neg))
        hs = f"{hi:g}" if hi < 1e8 else "inf"
        out.write(f"| {lo:g}-{hs} | {len(sel)} | {ml:.2f} | {bs:.0f} | {bs * ml:.0f} | {bs * ml / 32:.0f} | {med:.0f} | "
                  f"{neg:.2f} |\n")
    # slope of log B vs log l over bins (H1: -1)
    xb = np.log([x[3] for x in bins_out if x[4] > 0])
    yb = np.log([x[4] for x in bins_out if x[4] > 0])
    slope = np.polyfit(xb, yb, 1)[0] if len(xb) > 1 else float("nan")
    good = [x for x in per if x[4] > 0 and x[2] > 0]
    s2 = np.polyfit(np.log([x[2] for x in good]), np.log([x[3] for x in good]), 1)[0]
    allb = np.array([x[3] for x in per if x[4] > 0])
    out.write(f"\nslope d log B / d log l: bins {slope:.2f}, per expert (g2>0, n={len(good)}) {s2:.2f} (H1: -1). "
              f"Per-expert B_simple (g2>0) quantiles 10/25/50/75/90%: "
              + " / ".join(f"{np.percentile(allb, q):.0f}" for q in (10, 25, 50, 75, 90))
              + f"; experts with g2<=0: {sum(1 for x in per if x[4] <= 0)} of {len(per)}\n")
    return bins_out


def write_layers(rows, b, args, out):
    layers = sorted({k[1] for k in rows if k[0] == "layer"})
    lk = ("routed_expert", "shared_expert", "router", "attention", "gdn")
    with open(os.path.join(args.out_dir, f"layers_{args.label}.csv"), "w") as f:
        f.write("layer," + ",".join(lk) + ",routed_over_shared\n")
        for L in layers:
            v = [est(rows[("layer", L, k)], b, args.gbs)[0] if ("layer", L, k) in rows else float("nan") for k in lk]
            f.write(f"{L}," + ",".join(f"{x:.5g}" for x in v) + f",{v[0] / v[1]:.4g}\n")
    out.write(f"\nper layer: {os.path.join(args.out_dir, 'layers_' + args.label + '.csv')}\n")


if __name__ == "__main__":
    main()
