"""Gradient noise scale per kind of matrix from two datacenters' half-batch gradients.

Estimator (README "Norm-only gradstat"): datacenters A, B each average b sequences, G = (G_A + G_B) / 2.
    tr(Sigma) / (2 b) = mean(|G_A|^2, |G_B|^2) - |G|^2,   |g|^2 = 2 |G|^2 - mean(|G_A|^2, |G_B|^2)
    B_simple = tr(Sigma) / |g|^2   (in sequences), a ratio of sums over the matrices of a kind and the steps.

    python3 noise_scale.py norms <run>/logs/gradnorms --gbs 512 [--steps 1001:1012] [--experts out.csv]
    python3 noise_scale.py full  <run>/logs/gradstat  --gbs 512 [--steps 951:1050]
    python3 noise_scale.py validate <run>/logs/gradnorms <run>/logs/gradstat

`norms` reads the norm-only files (GRADSTAT=norms|both: every datacenter, every rank, per parameter
segment aa = |own|^2, gg = |reduced|^2; segments are summed per matrix id), `full` the full gradstat
files of datacenter 0 (aa, bb, gg per Muon matrix), `validate` compares the two modes of one run step by
step and matrix by matrix (aa: DC 0's own, bb: DC 1's own, which full mode reconstructs as 2g - a from
the bf16 average, gg). Word embeddings and the output layer are listed but not trusted: with pipeline
parallelism and MTP their reduced gradient is summed over stages after the exchange.
numpy only (login node).
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

KINDS = ("routed_expert", "shared_expert", "router", "attention", "gdn", "mlp", "mtp", "embed_out", "other")


def kind(name):
    if ".mtp." in name or name.startswith("mtp."):
        return "mtp"
    if ".router." in name:
        return "router"
    if "shared_experts" in name:
        return "shared_expert"
    if ".experts." in name:
        return "routed_expert"
    if "embedding" in name or "output_layer" in name:
        return "embed_out"
    if name.endswith(("self_attention.linear_qkv.weight", "self_attention.linear_proj.weight")):
        return "attention"
    if name.endswith(("self_attention.in_proj.weight", "self_attention.out_proj.weight")):
        return "gdn"
    if name.endswith(("mlp.linear_fc1.weight", "mlp.linear_fc2.weight")):
        return "mlp"
    return "other"


def step_filter(spec):
    if not spec:
        return lambda s: True
    lo, hi = (int(x) for x in spec.split(":"))
    return lambda s: lo <= s <= hi


def load_norms(path, keep, key="gids"):
    """-> aa[inst][(id, step)], gg[inst][(id, step)], tokens[(router id, step)] (sums over segments)."""
    aa = defaultdict(lambda: defaultdict(float))
    gg = defaultdict(lambda: defaultdict(float))
    tokens = {}
    files = sorted(glob.glob(os.path.join(path, "norms_r*_s*.npz")))
    if not files:
        sys.exit(f"no norms_r*_s*.npz in {path}")
    for f in files:
        d = np.load(f)
        inst, ids, steps, data = int(d["instance"]), d[key], d["steps"], d["data"]
        for t, step in enumerate(steps):
            if not keep(int(step)):
                continue
            for i, name in enumerate(ids):
                aa[inst][(name, int(step))] += float(data[t, i, 0])
                gg[inst][(name, int(step))] += float(data[t, i, 1])
            if "tokens" in d.files:
                for r, rid in enumerate(d["router_gids"]):
                    tokens.setdefault((rid, int(step)), d["tokens"][t, r])
    return aa, gg, tokens, len(files)


def estimate(rows, b):
    """rows: (aa_A, aa_B, gg) summed over matrices and steps -> tr(Sigma), |g|^2, B_simple."""
    a, bb, g = (sum(r[k] for r in rows) for k in range(3))
    m = (a + bb) / 2
    tr = 2 * b * (m - g)
    g2 = 2 * g - m
    return tr, g2, (tr / g2 if g2 > 0 else float("nan"))


def table(by_kind, b, title):
    print(f"\n{title}\n")
    print("| kind | matrices x steps | tr(Sigma) | abs(g)^2 | B_simple (sequences) | noise share of abs(G)^2 |")
    print("|---|---:|---:|---:|---:|---:|")
    for k in KINDS:
        rows = by_kind.get(k)
        if not rows:
            continue
        tr, g2, bs = estimate(rows, b)
        share = (tr / (2 * b)) / sum(r[2] for r in rows)
        print(f"| {k} | {len(rows)} | {tr:.4g} | {g2:.4g} | {bs:.4g} | {share:.3f} |")


def cmd_norms(args):
    keep = step_filter(args.steps)
    aa, gg, tokens, nfiles = load_norms(args.path, keep)
    insts = sorted(aa)
    if len(insts) != 2:
        sys.exit(f"need two datacenters, found instances {insts}")
    b = args.gbs / 2
    by_kind, per_matrix = defaultdict(list), defaultdict(list)
    for key, a0 in aa[0].items():
        if key not in aa[1]:
            continue
        row = (a0, aa[1][key], gg[0][key])
        by_kind[kind(key[0])].append(row)
        per_matrix[key[0]].append(row)
    steps = sorted({s for _, s in aa[0]})
    print(f"{nfiles} files, steps {steps[0]}-{steps[-1]} ({len(steps)}), {len(per_matrix)} matrix ids, b = {b:g}")
    table(by_kind, b, "Per kind (ratio of sums over matrices and steps)")
    if args.experts:
        with open(args.experts, "w") as out:
            out.write("gid,layer,expert,proj,B_simple,tr_sigma,g2,tokens_per_step\n")
            for gid, rows in sorted(per_matrix.items()):
                m = re.search(r"layers\.(\d+)\..*experts\.(.+)\.e(\d+)$", gid)
                if kind(gid) != "routed_expert" or not m:
                    continue
                tr, g2, bs = estimate(rows, b)
                rid = gid[: gid.index(".experts.")] + ".router.weight"
                tk = [tokens[(rid, s)][int(m.group(3))] for s in steps if (rid, s) in tokens]
                tps = float(np.mean(tk)) if tk else float("nan")
                out.write(f"{gid},{m.group(1)},{m.group(3)},{m.group(2)},{bs:.6g},{tr:.6g},{g2:.6g},{tps:.6g}\n")
        print(f"\nper routed expert matrix: {args.experts}")


def load_full(path, keep):
    out = {}
    files = sorted(glob.glob(os.path.join(path, "stats_r*_s*.npz")))
    if not files:
        sys.exit(f"no stats_r*_s*.npz in {path}")
    for f in files:
        d = np.load(f)
        fields = list(d["fields"])
        ia, ib, ig = (fields.index(x) for x in ("aa", "bb", "gg"))
        for t, step in enumerate(d["steps"]):
            if keep(int(step)):
                for i, name in enumerate(d["names"]):
                    out[(name, int(step))] = (float(d["data"][t, i, ia]), float(d["data"][t, i, ib]),
                                              float(d["data"][t, i, ig]))
    return out


def cmd_full(args):
    full = load_full(args.path, step_filter(args.steps))
    by_kind = defaultdict(list)
    for (name, _), row in full.items():
        by_kind[kind(name)].append(row)
    steps = sorted({s for _, s in full})
    print(f"full gradstat, steps {steps[0]}-{steps[-1]} ({len(steps)}), b = {args.gbs / 2:g}")
    table(by_kind, args.gbs / 2, "Per kind (ratio of sums over matrices and steps)")


def cmd_validate(args):
    keep = lambda s: True  # noqa: E731
    aa, gg, _, _ = load_norms(args.norms, keep, key="names")  # local names = full mode's names
    full = load_full(args.full, keep)
    worst = {"aa (DC 0)": 0.0, "bb (DC 1)": 0.0, "gg": 0.0, "gg DC 1 = DC 0": 0.0}
    n = 0
    for key, (fa, fb, fg) in full.items():
        if key not in aa[0] or key not in aa[1]:
            continue
        n += 1
        for label, x, y in (("aa (DC 0)", aa[0][key], fa), ("bb (DC 1)", aa[1][key], fb), ("gg", gg[0][key], fg),
                            ("gg DC 1 = DC 0", gg[1][key], gg[0][key])):
            worst[label] = max(worst[label], abs(x - y) / max(abs(y), 1e-300))
    print(f"{n} (matrix, step) pairs in both modes (full mode has {len(full)})")
    for label, w in worst.items():
        print(f"  worst relative difference {label}: {w:.2e}")
    ok = n > 0 and worst["aa (DC 0)"] < 1e-4 and worst["gg"] < 1e-4 and worst["bb (DC 1)"] < 3e-2
    print("VALID" if ok else "MISMATCH")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd")
    for name in ("norms", "full"):
        s = sub.add_parser(name)
        s.add_argument("path")
        s.add_argument("--gbs", type=float, required=True, help="sequences per step (both datacenters)")
        s.add_argument("--steps", default="", help="first:last (inclusive)")
        if name == "norms":
            s.add_argument("--experts", default="", help="CSV of B_simple and tokens per routed expert matrix")
    s = sub.add_parser("validate")
    s.add_argument("norms")
    s.add_argument("full")
    args = p.parse_args()
    if args.cmd is None:
        p.error("choose norms, full or validate")
    if args.cmd == "norms":
        cmd_norms(args)
    elif args.cmd == "full":
        cmd_full(args)
    else:
        sys.exit(cmd_validate(args))


if __name__ == "__main__":
    main()
