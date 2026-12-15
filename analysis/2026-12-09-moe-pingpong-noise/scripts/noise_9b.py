"""9B (dense, PP 2) noise scale from norm-only gradstat runs: validity checks, kinds x stage, halves, bootstrap.

Estimator as noise_scale.py (B_simple = tr(Sigma) / |g|^2 in sequences, ratio of sums over a group's matrices and
steps). Only matrix weights count (norms, conv1d, A_log, dt_bias, embeddings, output layer are left out), as in
the 0.8B full-gradstat numbers. Kinds as noise_blocks.py, plus `gdn out_proj + attn proj` (the front's group),
`mtp eh_proj` / `mtp layer`. Stage 0 = decoder layers < --split, stage 1 = the rest + MTP. attn qkv is one fused
matrix (Q, K, V, gate); the norm files hold element-range shard norms, so it cannot be split.

    python3 noise_9b.py --run from500:<dir>/logs/gradnorms --run from1000:<dir> --gbs 512 --split 16 --out-dir <d>
writes <d>/kinds.csv, <d>/layers.csv and prints markdown. numpy only.
"""

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

SUB = (("linear_fc1", "mlp fc1"), ("linear_fc2", "mlp fc2"), ("linear_qkv", "attn qkv"),
       ("linear_proj", "attn proj"), ("in_proj", "gdn in_proj"), ("out_proj", "gdn out_proj"))
BASE = {"mlp fc1": "mlp", "mlp fc2": "mlp", "attn qkv": "attention", "attn proj": "attention",
        "gdn in_proj": "gdn", "gdn out_proj": "gdn"}
ORDER = ("all", "decoder", "attention", "attn qkv", "attn proj", "gdn", "gdn in_proj", "gdn out_proj",
         "gdn out_proj + attn proj", "mlp", "mlp fc1", "mlp fc2", "mtp", "mtp eh_proj", "mtp layer")


def classify(gid, split):
    """-> (kinds, stage, layer) for matrix weights, ([], None, None) otherwise."""
    name = re.sub(r"^(module\.)+", "", gid)
    parts = name.split(".")
    if (not name.endswith(".weight") or "norm" in parts[-2] or "conv1d" in name or "embedding" in name
            or "output_layer" in name):
        return [], None, None
    if name.startswith("mtp.") or ".mtp." in name:
        return ["all", "mtp", "mtp eh_proj" if "eh_proj" in name else "mtp layer"], "s1", None
    m = re.match(r"decoder\.layers\.(\d+)\.", name)
    sub = next((lab for key, lab in SUB if key in name), None)
    if not m or sub is None:
        return [], None, None
    L = int(m.group(1))
    kinds = ["all", "decoder", BASE[sub], sub]
    if sub in ("gdn out_proj", "attn proj"):
        kinds.append("gdn out_proj + attn proj")
    return kinds, ("s0" if L < split else "s1"), L


def load(path):
    aa = defaultdict(float)   # (inst, gid, step)
    gg = defaultdict(float)
    cov = defaultdict(int)
    numel = {}
    rank_steps = defaultdict(list)
    zero_aa = defaultdict(int)
    files = sorted(glob.glob(os.path.join(path, "norms_r*_s*.npz")))
    for f in files:
        d = np.load(f)
        r = int(re.search(r"norms_r(\d+)_", f).group(1))
        inst, gids, steps, data, segs = int(d["instance"]), d["gids"], d["steps"], d["data"], d["segs"]
        assert np.all(np.isfinite(data[..., :2])), f  # aa, gg (cross-step fields may be nan)
        rank_steps[(r, inst)] += [int(s) for s in steps]
        for t, s in enumerate(steps):
            for i, gid in enumerate(gids):
                gid = str(gid)
                k = (inst, gid, int(s))
                aa[k] += float(data[t, i, 0])
                gg[k] += float(data[t, i, 1])
                cov[k] += int(segs[i, 1] - segs[i, 0])
                numel[gid] = int(segs[i, 2])
                if data[t, i, 0] == 0:
                    zero_aa[gid] += 1
    return aa, gg, cov, numel, rank_steps, zero_aa, len(files)


def est(x, b):
    """x: (..., 3) sums of (aa_A, aa_B, gg) -> B_simple (nan if |g|^2 <= 0), noise share of |G|^2."""
    m = (x[..., 0] + x[..., 1]) / 2
    tr, g2 = 2 * b * (m - x[..., 2]), 2 * x[..., 2] - m
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(g2 > 0, tr / g2, np.nan), (m - x[..., 2]) / x[..., 2]


def analyse(label, path, a, out):
    aa, gg, cov, numel, rank_steps, zero_aa, nfiles = load(path)
    b = a.gbs / 2
    steps = sorted({s for (_, _, s) in aa})
    S = {s: j for j, s in enumerate(steps)}
    # checks
    ranks = sorted(rank_steps)
    bad_rank = [k for k, v in rank_steps.items() if sorted(v) != steps]
    gids = sorted({g for (_, g, _) in aa})
    mats = [g for g in gids if classify(g, a.split)[0]]
    badcov = [(i, g, s) for g in mats for i in (0, 1) for s in steps if cov[(i, g, s)] != numel[g]]
    rel = max(abs(gg[(0, g, s)] - gg[(1, g, s)]) / max(gg[(0, g, s)], 1e-300) for g in mats for s in steps)
    zero_m = sum(zero_aa[g] for g in mats)
    out.write(f"\n## {label}: {nfiles} files, {len(ranks)} (rank, instance) pairs, steps {steps[0]}-{steps[-1]} "
              f"({len(steps)}), {len(mats)} matrices of {len(gids)} gids, b = {b:g}\n\n")
    out.write(f"- every rank has every step once: {'yes' if not bad_rank else 'NO ' + str(bad_rank)}\n")
    out.write(f"- shard coverage = numel for every matrix x instance x step: "
              f"{'yes' if not badcov else 'NO, ' + str(len(badcov)) + ' gaps, e.g. ' + str(badcov[:3])}\n")
    out.write(f"- reduced |G|^2 equal in both instances: max rel. diff {rel:.1e}\n")
    out.write(f"- zero own-norm shards among matrices: {zero_m}\n")
    # per-step sums per group
    grp = defaultdict(lambda: np.zeros((len(steps), 3)))
    layer = defaultdict(lambda: np.zeros((len(steps), 3)))
    for g in mats:
        kinds, st, L = classify(g, a.split)
        for s in steps:
            row = np.array([aa[(0, g, s)], aa[(1, g, s)], gg[(0, g, s)]])
            for k in kinds:
                grp[(k, "")][S[s]] += row
                grp[(k, st)][S[s]] += row
            if L is not None:
                layer[(L, kinds[3])][S[s]] += row
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(steps), size=(a.boot, len(steps)))
    h = len(steps) // 2
    res = {}
    for key, x in grp.items():
        tot = x.sum(0)
        bs, share = est(tot, b)
        boot = est(x[idx].sum(1), b)[0]
        res[key] = dict(bs=float(bs), share=float(share), h1=float(est(x[:h].sum(0), b)[0]),
                        h2=float(est(x[h:].sum(0), b)[0]), boot=boot,
                        lo=float(np.nanpercentile(boot, 5)), hi=float(np.nanpercentile(boot, 95)),
                        steps=est(x, b)[0])
    out.write("\n| kind | B_simple (seq) | 90% CI (step bootstrap) | B/GBS | noise share | halves | stage 0 B/GBS | "
              "stage 1 B/GBS | s1/s0 |\n|---|---:|---|---:|---:|---|---:|---:|---:|\n")
    for k in ORDER:
        if (k, "") not in res:
            continue
        r = res[(k, "")]
        s0, s1 = res.get((k, "s0"), {}).get("bs", np.nan), res.get((k, "s1"), {}).get("bs", np.nan)
        out.write(f"| {k} | {r['bs']:.0f} | {r['lo']:.0f}-{r['hi']:.0f} | {r['bs'] / a.gbs:.3f} | {r['share']:.3f} | "
                  f"{r['h1']:.0f} / {r['h2']:.0f} | {s0 / a.gbs:.3f} | {s1 / a.gbs:.3f} | {s1 / s0:.2f} |\n")
    st = res[("all", "")]["steps"]
    out.write(f"\nper-step B_simple (all): min {np.nanmin(st):.0f}, median {np.nanmedian(st):.0f}, "
              f"max {np.nanmax(st):.0f}, steps with |g|^2 <= 0: {int(np.isnan(st).sum())}\n")
    lay = {k: float(est(x.sum(0), b)[0]) for k, x in layer.items()}
    return res, lay, steps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", action="append", required=True, help="LABEL:DIR")
    p.add_argument("--gbs", type=float, default=512)
    p.add_argument("--split", type=int, default=16, help="first decoder layer of pipeline stage 1")
    p.add_argument("--boot", type=int, default=4000)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    import sys
    out = sys.stdout
    runs = []
    for spec in a.run:
        lab, path = spec.split(":", 1)
        runs.append((lab,) + analyse(lab, path, a, out))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "kinds.csv"), "w") as f:
        f.write("label,first,last,kind,stage,B_simple,ci5,ci95,B_over_gbs,noise_share,half1,half2\n")
        for lab, res, _, steps in runs:
            for (k, s), r in sorted(res.items()):
                f.write(f"{lab},{steps[0]},{steps[-1]},{k},{s or 'all'},{r['bs']:.5g},{r['lo']:.5g},{r['hi']:.5g},"
                        f"{r['bs'] / a.gbs:.5g},{r['share']:.5g},{r['h1']:.5g},{r['h2']:.5g}\n")
    with open(os.path.join(a.out_dir, "layers.csv"), "w") as f:
        f.write("label,layer,kind,B_simple\n")
        for lab, _, lay, _ in runs:
            for (L, k), v in sorted(lay.items()):
                f.write(f"{lab},{L},{k},{v:.5g}\n")
    if len(runs) == 2:
        (l0, r0, y0, _), (l1, r1, y1, _) = runs
        out.write(f"\n## growth {l0} -> {l1} (B_simple ratio; 90% CI from independent step bootstraps)\n\n"
                  "| kind | all | CI | stage 0 | stage 1 |\n|---|---:|---|---:|---:|\n")
        for k in ORDER:
            if (k, "") not in r0:
                continue
            g = r1[(k, "")]["boot"] / r0[(k, "")]["boot"]
            gs = [r1[(k, s)]["bs"] / r0[(k, s)]["bs"] if (k, s) in r0 else np.nan for s in ("s0", "s1")]
            out.write(f"| {k} | {r1[(k, '')]['bs'] / r0[(k, '')]['bs']:.2f} | {np.nanpercentile(g, 5):.2f}-"
                      f"{np.nanpercentile(g, 95):.2f} | {gs[0]:.2f} | {gs[1]:.2f} |\n")
        out.write("\n## per layer B_simple around the stage boundary (layers 12-19)\n\n| layer | kind | " + l0 + " | " +
                  l1 + " |\n|---|---|---:|---:|\n")
        for (L, k) in sorted(y0):
            if a.split - 4 <= L < a.split + 4:
                out.write(f"| {L} | {k} | {y0[(L, k)]:.0f} | {y1.get((L, k), np.nan):.0f} |\n")


if __name__ == "__main__":
    main()
