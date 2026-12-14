"""Summarize the per-step gradient statistics of a GRADSTAT=1 run (patch set xdc-gradstat).

    python gradstat_summary.py <run>/logs/gradstat --out ../data [--momentum 0.95] [--windows 40:60,...]

Reads every stats_r*_s*.npz, joins ranks and steps, and writes

- <out>/gradstat_steps.csv: one row per step and group of matrices ("all" and one per kind such as
  mlp.linear_fc1), with the pooled quantities below;
- <out>/gradstat_matrices.csv: one row per matrix and window of steps;
- <out>/gradstat_summary.txt: the tables printed to stdout.

Pooled over a group means: sums of squared norms and inner products over the group's matrices
first, then the ratio, so large matrices count by their energy. Bits are weighted by values.

Quantities (a = one datacenter's own gradient, b = the other's, g = their mean, M = momentum
before the step):
  cos_ab      <a,b> / (|a| |b|): similarity of the two datacenters' gradients in the same step.
              Its expectation is the share of a's energy that both datacenters share.
  shared_g    <a,b> / |g|^2: the same share for the mean g.
  cos_l<k>    <g_t, g_{t-k}> / (|g_t| |g_{t-k}|): similarity of the synced gradient with the one
              k steps earlier.
  keep_l<k>   <g_t, g_{t-k}> / sqrt(<a,b>_t <a,b>_{t-k}): the same for the shared part alone
              (sampling noise of the two steps is independent, so it drops out of the numerator).
  cos_gm      <g, M> / (|g| |M|): similarity with the momentum of the earlier steps.
  cos_am      the same for one datacenter's own gradient.
  mm_over_gg  |M|^2 / |clipped g|^2. For gradients unrelated across steps it tends to
              (1 - mu) / (1 + mu); 1 if the gradient never changed.
  bits_*      bits per value an ideal coder saves by predicting with cosine c: -log2(1 - c^2) / 2.
              bits_ceiling uses the shared share: -log2(1 - cos_ab) / 2 (nothing can predict the
              part of a that the other datacenter does not share, except a itself).
  gain_*      Gaussian code-length savings of variance models, see xdc_gradstat.FIELDS.
"""

import argparse
import csv
import glob
import math
import os
import re
import sys

import numpy as np


def load(stats_dir):
    """-> steps [T], data [T, P, F], names [P], shapes [P, 2], fields list."""
    per_rank = {}
    fields = None
    for path in sorted(glob.glob(os.path.join(stats_dir, "stats_r*_s*.npz"))):
        rank = int(re.search(r"stats_r(\d+)_s", os.path.basename(path)).group(1))
        z = np.load(path, allow_pickle=False)
        fields = [str(f) for f in z["fields"]] if fields is None else fields
        assert [str(f) for f in z["fields"]] == fields, f"{path}: fields differ"
        per_rank.setdefault(rank, []).append((z["steps"], z["data"], z["names"], z["shapes"]))
    if not per_rank:
        sys.exit(f"no stats_r*_s*.npz in {stats_dir}")
    blocks, names, shapes, steps_ref = [], [], [], None
    for rank in sorted(per_rank):
        chunks = per_rank[rank]
        steps = np.concatenate([c[0] for c in chunks])
        data = np.concatenate([c[1] for c in chunks])
        # A resumed run repeats the steps after its checkpoint: keep the last record of each.
        order = np.argsort(steps, kind="stable")
        steps, data = steps[order], data[order]
        last = np.r_[steps[1:] != steps[:-1], True]
        steps, data = steps[last], data[last]
        if steps_ref is None:
            steps_ref = steps
        common = np.intersect1d(steps_ref, steps)
        if len(common) != len(steps_ref) or len(common) != len(steps):
            print(f"WARNING: rank {rank} has {len(steps)} steps, {len(common)} in common", file=sys.stderr)
            keep = np.isin(steps_ref, common)
            blocks = [b[keep] for b in blocks]
            steps_ref = steps_ref[keep]
            data = data[np.isin(steps, common)]
        blocks.append(data)
        names += [str(n) for n in chunks[0][2]]
        shapes += [tuple(int(x) for x in s) for s in chunks[0][3]]
    return steps_ref, np.concatenate(blocks, axis=1), names, shapes, fields


def kind(name):
    """decoder.layers.7.mlp.linear_fc1.weight -> (mlp.linear_fc1, 7)."""
    name = re.sub(r"^(module\.)+", "", name)
    m = re.search(r"layers\.(\d+)\.", name)
    layer = int(m.group(1)) if m else -1
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    short = re.sub(r"\.weight$", "", short)
    return short, layer


def safe_div(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y > 0, x / np.where(y > 0, y, 1), np.nan)


def bits(c2):
    """Bits per value saved when the residual keeps 1 - c2 of the energy."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return -0.5 * np.log2(np.clip(1.0 - c2, 1e-12, None))


def pooled(d, F, lags, idx, steps):
    """Quantities pooled over the matrices idx. d: [T, P, F]. -> dict of [T] arrays."""
    s = {f: np.nansum(d[:, idx, F[f]], axis=1) for f in ("aa", "bb", "ab", "gg", "gc", "mm", "gm", "am")}
    has_m = ~np.isnan(d[:, idx, F["mm"]]).all(axis=1)
    out = {
        "cos_ab": safe_div(s["ab"], np.sqrt(s["aa"] * s["bb"])),
        "shared_g": safe_div(s["ab"], s["gg"]),
        "norm_ratio_ab": np.sqrt(safe_div(s["aa"], s["bb"])),
        "cos_gm": np.where(has_m, safe_div(s["gm"], np.sqrt(s["gg"] * s["mm"])), np.nan),
        "cos_am": np.where(has_m, safe_div(s["am"], np.sqrt(s["aa"] * s["mm"])), np.nan),
        "mm_over_gg": np.where(has_m, safe_div(s["mm"], s["gc"]), np.nan),
        "clip": np.sqrt(safe_div(s["gc"], s["gg"])),
        "g_norm": np.sqrt(s["gg"]),
    }
    step_pos = {int(t): i for i, t in enumerate(steps)}
    for k in lags:
        col = d[:, idx, F[f"gg_l{k}"]]
        ok = ~np.isnan(col).any(axis=1)
        dot = np.where(ok, np.nansum(col, axis=1), np.nan)
        prev = np.array([step_pos.get(int(t) - k, -1) for t in steps])
        gg_prev = np.where(prev >= 0, s["gg"][prev], np.nan)
        ab_prev = np.where(prev >= 0, s["ab"][prev], np.nan)
        out[f"cos_l{k}"] = safe_div(dot, np.sqrt(s["gg"] * gg_prev))
        with np.errstate(invalid="ignore"):
            den = np.sqrt(np.where((s["ab"] > 0) & (ab_prev > 0), s["ab"] * ab_prev, np.nan))
        out[f"keep_l{k}"] = dot / den
    out["bits_l1"] = bits(out["cos_l1"] ** 2)
    out["bits_momentum"] = bits(out["cos_am"] ** 2)
    out["bits_other_dc"] = bits(out["cos_ab"] ** 2)
    out["bits_ceiling"] = bits(np.clip(out["cos_ab"], 0, 1))
    return out


def weighted(d, F, idx, numel, field):
    """Mean over matrices weighted by their number of values. -> [T]."""
    col = d[:, idx, F[field]]
    w = np.broadcast_to(numel[idx], col.shape)
    ok = ~np.isnan(col)
    return safe_div(np.where(ok, col * w, 0).sum(axis=1), np.where(ok, w, 0).sum(axis=1))


WEIGHTED = ("gain_row", "gain_col", "gain_rc", "gain_rc_prev", "gain_rc_ema", "gain_elem_ema", "kurt",
            "kurt_rc", "corr_row", "corr_col", "zeros", "sign_agree", "xcorr_row", "xcorr_col",
            "gain_rc_own", "gain_rc_other")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stats_dir")
    ap.add_argument("--out", default=".")
    ap.add_argument("--momentum", type=float, default=0.95)
    ap.add_argument("--windows", default="", help="first:last,... step windows of the tables [quarters of the run]")
    args = ap.parse_args()
    steps, d, names, shapes, fields = load(args.stats_dir)
    F = {f: i for i, f in enumerate(fields)}
    lags = sorted(int(f[4:]) for f in fields if f.startswith("gg_l"))
    numel = np.array([m * n for m, n in shapes], dtype=np.float64)
    kinds = [kind(n) for n in names]
    groups = {"all": np.arange(len(names))}
    for k in sorted({k for k, _ in kinds}):
        groups[k] = np.array([i for i, (kk, _) in enumerate(kinds) if kk == k])
    os.makedirs(args.out, exist_ok=True)
    lines = []

    def say(text=""):
        print(text)
        lines.append(text)

    say(f"{args.stats_dir}")
    say(f"steps {steps[0]}-{steps[-1]} ({len(steps)}), {len(names)} matrices, {int(numel.sum()):,} values, lags {lags}")
    say("kinds: " + ", ".join(f"{k} x{len(i)} {shapes[i[0]][0]}x{shapes[i[0]][1]}" for k, i in groups.items() if k != "all"))

    # Check: the momentum recursion M' = mu M + (1 - mu) c g links consecutive records, so it
    # verifies that g is the gradient the optimizer used and M its momentum.
    mu = args.momentum
    consecutive = np.r_[steps[1:] == steps[:-1] + 1, False]
    t = np.where(consecutive)[0]
    c = np.sqrt(safe_div(d[t][:, :, F["gc"]], d[t][:, :, F["gg"]]))
    pred = mu ** 2 * d[t][:, :, F["mm"]] + 2 * mu * (1 - mu) * c * d[t][:, :, F["gm"]] + (1 - mu) ** 2 * d[t][:, :, F["gc"]]
    rel = np.abs(pred - d[t + 1][:, :, F["mm"]]) / np.maximum(d[t + 1][:, :, F["mm"]], 1e-300)
    rel = rel[~np.isnan(rel)]
    if rel.size:
        say(f"momentum recursion (mu {mu}): relative error of |M|^2 median {np.median(rel):.2e}, "
            f"99% {np.quantile(rel, 0.99):.2e}, max {rel.max():.2e} over {rel.size} matrix-steps")

    per_group = {}
    for g, idx in groups.items():
        q = pooled(d, F, lags, idx, steps)
        for f in WEIGHTED:
            if f in F:
                q[f] = weighted(d, F, idx, numel, f)
        per_group[g] = q
    cols = list(per_group["all"])
    with open(os.path.join(args.out, "gradstat_steps.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "group", "matrices", "values"] + cols)
        for g, idx in groups.items():
            for i, s in enumerate(steps):
                w.writerow([int(s), g, len(idx), int(numel[idx].sum())] + [f"{per_group[g][c][i]:.6g}" for c in cols])

    if args.windows:
        windows = [tuple(int(x) for x in part.split(":")) for part in args.windows.split(",")]
    else:
        edges = np.linspace(steps[0], steps[-1] + 1, 5).astype(int)
        windows = [(int(edges[i]), int(edges[i + 1]) - 1) for i in range(4)]

    def table(title, keys, fmt="{:8.3f}"):
        say()
        say(title)
        say(f"{'group':28s} {'steps':>11s} " + " ".join(f"{k:>13s}" for k in keys))
        for g in groups:
            for lo, hi in windows:
                sel = (steps >= lo) & (steps <= hi)
                if not sel.any():
                    continue
                vals = []
                for k in keys:
                    v = per_group[g][k][sel]
                    vals.append(np.nanmean(v) if np.isfinite(v).any() else float("nan"))
                say(f"{g:28s} {lo:5d}-{hi:<5d} " + " ".join(f"{fmt.format(v):>13s}" for v in vals))

    table("Across datacenters, same step (means over the steps of each window)",
          ["cos_ab", "shared_g", "sign_agree", "xcorr_row", "xcorr_col", "norm_ratio_ab"])
    table("Across steps: the synced gradient against earlier ones",
          [f"cos_l{k}" for k in lags] + ["cos_gm", "mm_over_gg"])
    table("Across steps: the shared part alone", [f"keep_l{k}" for k in lags])
    table("Bits per value an ideal predictor of the values saves",
          ["bits_l1", "bits_momentum", "bits_other_dc", "bits_ceiling"])
    table("Bits per value from knowing the variances (Gaussian code)",
          ["gain_rc", "gain_rc_prev", "gain_rc_ema", "gain_elem_ema", "gain_rc_own", "gain_rc_other"])
    table("Shape of the distribution and persistence of the profiles",
          ["kurt", "kurt_rc", "corr_row", "corr_col", "zeros", "clip"])

    with open(os.path.join(args.out, "gradstat_matrices.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        keys = None
        for p, name in enumerate(names):
            q = pooled(d, F, lags, np.array([p]), steps)
            for f in WEIGHTED:
                if f in F:
                    q[f] = d[:, p, F[f]]
            if keys is None:
                keys = list(q)
                w.writerow(["name", "kind", "layer", "rows", "cols", "first", "last"] + keys)
            for lo, hi in windows:
                sel = (steps >= lo) & (steps <= hi)
                if sel.any():
                    w.writerow([name, kinds[p][0], kinds[p][1], shapes[p][0], shapes[p][1], lo, hi]
                               + [f"{np.nanmean(q[k][sel]) if np.isfinite(q[k][sel]).any() else float('nan'):.6g}" for k in keys])
    with open(os.path.join(args.out, "gradstat_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
