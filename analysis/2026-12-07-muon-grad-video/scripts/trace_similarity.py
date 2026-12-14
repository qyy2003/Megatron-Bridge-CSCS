"""Where is the similarity? Gradients of a trace window, split by singular direction.

Needs torch (run as a job in the container):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=analysis/.../data \
        WINDOW=1000 TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_similarity.py NPROC=1 \
        sbatch --job-name=mbcscs-gradsim tests/run_dion_tests.sbatch

For one trace window (WINDOW = its first step; empty = all windows) it replays the momentum
M' = mu M + (1 - mu) c g from the buffers saved at the window's first step, and every EVERY steps
takes the singular basis of the momentum before the step, M = U S V^T. Both datacenters' own
gradients a, b, their mean g and the previous step's mean are rotated into that basis
(X -> U^T X V); the basis depends only on earlier steps, so it is free for both sides and
independent of this step's sampling noise. Singular directions are grouped by rank into bands
(top 1%, 1-10%, 10-50%, rest), and for every pair (band of left directions, band of right
directions) the script accumulates

    energy of a, b, g, the previous g and M, and the inner products <a,b>, <g, previous g>, <g, M>.

Output <OUT>/similarity_w<first>.csv: one row per kind of matrix (and "all") and band pair with
    e_a      share of the own gradient's energy in the band pair
    e_m      share of the momentum's energy there
    cos_ab   cosine of the two datacenters' gradients restricted to the band pair
    cos_l1   cosine of the synced gradient with the previous step's
    cos_gm   cosine of the synced gradient with the momentum
and <OUT>/similarity_w<first>.txt with the diagonal band pairs printed as a table. It also writes
the singular-value spectra of g and M (cumulative energy at fixed rank shares) to
<OUT>/spectra_w<first>.csv.
"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch

BANDS = (0.01, 0.10, 0.50, 1.0)  # upper edges, as shares of min(m, n)
BAND_NAMES = ("top 1%", "1-10%", "10-50%", "50-100%", "outside")  # outside: directions M does not span
SPECTRUM_AT = (0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5)


def kind(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short)


def index_files(trace_dir):
    g_files = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt"))):
        step, inst = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r", os.path.basename(path)).groups())
        g_files[step][inst].append(path)
    m_files = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(trace_dir, "m_s*_r*.pt"))):
        m_files[int(re.search(r"m_s(\d+)_r", os.path.basename(path)).group(1))].append(path)
    return g_files, m_files


def windows_of(g_files, m_files):
    """[(first, last + 1)] for buffer steps that start a run of consecutive traced steps."""
    out = []
    for first in sorted(m_files):
        if first not in g_files:
            continue
        end = first
        while end in g_files:
            end += 1
        out.append((first, end))
    return out


def load_own(g_files, step):
    out = {}
    for inst, paths in g_files[step].items():
        merged = {}
        for p in paths:
            merged.update(torch.load(p, map_location="cpu")["own"])
        out[inst] = merged
    return out


def load_momentum(m_files, step):
    mom = {}
    for p in m_files[step]:
        mom.update(torch.load(p, map_location="cpu")["momentum"])
    return mom


def load_clip(stats_dir):
    clip = {}
    for path in glob.glob(os.path.join(stats_dir, "stats_r*_s*.npz")):
        z = np.load(path)
        fields = [str(f) for f in z["fields"]]
        gc, gg = z["data"][:, :, fields.index("gc")], z["data"][:, :, fields.index("gg")]
        for i, s in enumerate(z["steps"]):
            for j, n in enumerate(z["names"]):
                clip[(int(s), str(n))] = float(np.sqrt(gc[i, j] / gg[i, j])) if gg[i, j] > 0 else 1.0
    return clip


def band_edges(k, total):
    """Index ranges of the bands among `total` directions of which the first k are M's."""
    edges = [0] + [max(1, int(round(b * k))) for b in BANDS]
    edges = sorted(set(min(e, k) for e in edges))
    ranges = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    while len(ranges) < len(BANDS):  # tiny matrices: empty bands
        ranges.append((k, k))
    ranges.append((k, total))
    return ranges


def band_sums(x, y, rows, cols):
    """sum of x*y over every (row band, column band) -> [len(rows), len(cols)] float64."""
    p = (x * y).double()
    out = torch.zeros(len(rows), len(cols), dtype=torch.float64, device=x.device)
    for i, (r0, r1) in enumerate(rows):
        if r1 <= r0:
            continue
        strip = p[r0:r1]
        for j, (c0, c1) in enumerate(cols):
            if c1 > c0:
                out[i, j] = strip[:, c0:c1].sum()
    return out


QUANT = ("aa", "bb", "ab", "gg", "pp", "gp", "mm", "gm")


def main():
    trace_dir = os.environ["TRACE_DIR"]
    stats_dir = os.environ["STATS_DIR"]
    out_dir = os.environ.get("OUT", ".")
    mu = float(os.environ.get("MOMENTUM", "0.95"))
    every = int(os.environ.get("EVERY", "8"))
    want = os.environ.get("WINDOW", "")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = index_files(trace_dir)
    clip = load_clip(stats_dir)
    wins = [w for w in windows_of(g_files, m_files) if not want or w[0] == int(want)]
    if not wins:
        sys.exit(f"no trace window {want!r} in {trace_dir}")
    for first, end in wins:
        mom = {n: t.to(dev).float() for n, t in load_momentum(m_files, first).items()}
        if not mom:
            print(f"window {first}: no momentum saved at its first step, skipped")
            continue
        names = sorted(mom)
        sums = defaultdict(lambda: {q: torch.zeros(len(BAND_NAMES), len(BAND_NAMES), dtype=torch.float64, device=dev) for q in QUANT})
        spectra = defaultdict(lambda: defaultdict(list))
        prev = None
        used_steps = []
        for step in range(first, end):
            own = load_own(g_files, step)
            insts = sorted(own)
            analyse = prev is not None and (step - first) % every == 1 % every
            cur = {}
            for n in names:
                a = own[insts[0]][n].to(dev).float()
                b = sum(own[i][n].to(dev).float() for i in insts[1:]) / (len(insts) - 1)
                g = (a + (len(insts) - 1) * b) / len(insts)
                if analyse:
                    m_, n_ = a.shape
                    u, s, vh = torch.linalg.svd(mom[n], full_matrices=True)
                    k = min(m_, n_)
                    rows, cols = band_edges(k, m_), band_edges(k, n_)
                    rot = lambda x: u.T @ x @ vh.T  # noqa: E731
                    ra, rb, rg, rp = rot(a), rot(b), rot(g), rot(prev[n])
                    rm = torch.zeros_like(ra)
                    rm[:k, :k] = torch.diag(s)
                    for key in (kind(n), "all"):
                        acc = sums[key]
                        acc["aa"] += band_sums(ra, ra, rows, cols)
                        acc["bb"] += band_sums(rb, rb, rows, cols)
                        acc["ab"] += band_sums(ra, rb, rows, cols)
                        acc["gg"] += band_sums(rg, rg, rows, cols)
                        acc["pp"] += band_sums(rp, rp, rows, cols)
                        acc["gp"] += band_sums(rg, rp, rows, cols)
                        acc["mm"] += band_sums(rm, rm, rows, cols)
                        acc["gm"] += band_sums(rg, rm, rows, cols)
                    sg = torch.linalg.svdvals(g).double() ** 2
                    sm = s.double() ** 2
                    for label, e in (("g", sg), ("M", sm)):
                        cum = torch.cumsum(e, 0) / e.sum()
                        at = [float(cum[max(1, int(round(f * k))) - 1]) for f in SPECTRUM_AT]
                        stable = float(e.sum() / e[0])
                        spectra[(kind(n), label)]["at"].append(at)
                        spectra[(kind(n), label)]["stable_rank"].append(stable / k)
                    del u, s, vh, ra, rb, rg, rp, rm
                cur[n] = g
                mom[n].lerp_(clip.get((step, n), 1.0) * g, 1 - mu)
            if analyse:
                used_steps.append(step)
                print(f"window {first}: step {step} analysed", flush=True)
            prev = cur

        rows_out = []
        text = [f"trace window {first}-{end - 1}, analysed steps {used_steps}, basis: singular vectors of the momentum before each step",
                "bands of singular directions by rank; diagonal = left and right directions of the same band", ""]
        for key in ["all"] + sorted(k for k in sums if k != "all"):
            acc = {q: v.cpu().numpy() for q, v in sums[key].items()}
            ea, em = acc["aa"] / acc["aa"].sum(), acc["mm"] / acc["mm"].sum()
            with np.errstate(divide="ignore", invalid="ignore"):
                cab = acc["ab"] / np.sqrt(acc["aa"] * acc["bb"])
                cl1 = acc["gp"] / np.sqrt(acc["gg"] * acc["pp"])
                cgm = acc["gm"] / np.sqrt(acc["gg"] * acc["mm"])
            for i, bi in enumerate(BAND_NAMES):
                for j, bj in enumerate(BAND_NAMES):
                    rows_out.append([first, key, bi, bj, ea[i, j], em[i, j], cab[i, j], cl1[i, j], cgm[i, j]])
            tot = lambda q: acc[q].sum()  # noqa: E731
            text.append(f"{key}: whole matrix cos_ab {tot('ab') / np.sqrt(tot('aa') * tot('bb')):.4f}  "
                        f"cos_l1 {tot('gp') / np.sqrt(tot('gg') * tot('pp')):.4f}  cos_gm {tot('gm') / np.sqrt(tot('gg') * tot('mm')):.4f}")
            text.append(f"  {'band (left = right)':22s} {'e_a':>8s} {'e_m':>8s} {'cos_ab':>8s} {'cos_l1':>8s} {'cos_gm':>8s}")
            for i, bi in enumerate(BAND_NAMES[:-1]):
                text.append(f"  {bi:22s} {ea[i, i]:8.4f} {em[i, i]:8.4f} {cab[i, i]:8.4f} {cl1[i, i]:8.4f} {cgm[i, i]:8.4f}")
            off = 1.0 - sum(ea[i, i] for i in range(len(BAND_NAMES) - 1))
            text.append(f"  {'off-diagonal + outside':22s} {off:8.4f}")
            text.append("")
        with open(os.path.join(out_dir, f"similarity_w{first}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["window", "kind", "left_band", "right_band", "e_a", "e_m", "cos_ab", "cos_l1", "cos_gm"])
            for r in rows_out:
                w.writerow(r[:4] + [f"{x:.6g}" for x in r[4:]])
        with open(os.path.join(out_dir, f"spectra_w{first}.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["window", "kind", "tensor", "stable_rank_over_k"] + [f"energy_top_{f}" for f in SPECTRUM_AT])
            for (k_, label), v in sorted(spectra.items()):
                w.writerow([first, k_, label, f"{np.mean(v['stable_rank']):.6g}"] + [f"{x:.6g}" for x in np.mean(v["at"], axis=0)])
        with open(os.path.join(out_dir, f"similarity_w{first}.txt"), "w") as fh:
            fh.write("\n".join(text) + "\n")
        print("\n".join(text), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
