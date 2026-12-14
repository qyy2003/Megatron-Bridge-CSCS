"""The largest singular direction of every traced gradient: how much it holds and how it moves.

Needs torch (a job in the container):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> OUT=analysis/.../data/top1 WINDOW=1000 \
        TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_top1.py NPROC=1 \
        sbatch --job-name=mbcscs-gradtop1 tests/run_dion_tests.sbatch

For every step of a trace window and every Muon matrix, with a, b the two datacenters' own
gradients and g their mean, it takes the largest singular triplet (s, u, v) of g, of a and of b
(randomized, 6 vectors, 4 power iterations) and records

    e1        s^2 / |g|^2: share of the synced gradient's energy in its largest direction
    e3        the same for the three largest
    c_ab      (u_a . u_b)(v_a . v_b): cosine of the two datacenters' rank-1 parts s u v^T (the
              sign ambiguity of singular vectors cancels in the product)
    c_l<k>    (u_t . u_{t-k})(v_t . v_{t-k}) for k = 1, 2, 4, 8: the same against the synced
              gradient k steps earlier. -1: the same direction with the opposite sign
    rest_l1   cosine of g_t and g_{t-1} after removing each one's largest direction
    rest_ab   cosine of a and b after removing each one's largest direction

and, every EVERY-th step, whether the matrices share the direction on the side that faces the
residual stream (the 1024-wide side): mean |cosine| of the vectors over all pairs of matrices
that read from the stream (v of matrices with 1024 columns) and over all pairs that write to it
(u of matrices with 1024 rows). Random 1024-vectors give 0.025.

Output <OUT>/top1_w<first>.csv (one row per kind of matrix and "all": means over matrices and
steps, plus the share of matrix-steps with c_l1 < -0.5) and top1_w<first>.txt.
"""

import csv
import glob
import os
import re
import sys
from collections import defaultdict

import torch

LAGS = (1, 2, 4, 8)


def kind(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short)


def top(x, q=6):
    u, s, v = torch.svd_lowrank(x, q=q, niter=4)
    return u, s, v


def main():
    trace_dir = os.environ["TRACE_DIR"]
    out_dir = os.environ.get("OUT", ".")
    first = int(os.environ["WINDOW"])
    every = int(os.environ.get("EVERY", "8"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    files = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(os.path.join(trace_dir, "g_s*_i*_r*.pt"))):
        step, inst = (int(x) for x in re.search(r"g_s(\d+)_i(\d+)_r", os.path.basename(path)).groups())
        files[step][inst].append(path)
    end = first
    while end in files:
        end += 1
    if end - first < 2:
        sys.exit(f"no trace window starting at {first} in {trace_dir}")
    torch.manual_seed(0)
    acc = defaultdict(lambda: defaultdict(float))
    hist = defaultdict(list)  # name -> [(u, v, g without its top direction)] of earlier steps, newest last
    shared = defaultdict(list)
    for step in range(first, end):
        own = {}
        for inst, paths in files[step].items():
            merged = {}
            for p in paths:
                merged.update(torch.load(p, map_location="cpu")["own"])
            own[inst] = merged
        insts = sorted(own)
        readers, writers = [], []
        for n in sorted(own[insts[0]]):
            a = own[insts[0]][n].to(dev).float()
            b = sum(own[i][n].to(dev).float() for i in insts[1:]) / (len(insts) - 1)
            g = (a + (len(insts) - 1) * b) / len(insts)
            u, s, v = top(g)
            ua, sa, va = top(a)
            ub, sb, vb = top(b)
            gg = float((g * g).sum(dtype=torch.float64))
            rest = g - s[0] * torch.outer(u[:, 0], v[:, 0])
            ra = a - sa[0] * torch.outer(ua[:, 0], va[:, 0])
            rb = b - sb[0] * torch.outer(ub[:, 0], vb[:, 0])
            vals = {
                "e1": float(s[0] ** 2) / gg,
                "e3": float((s[:3] ** 2).sum()) / gg,
                "c_ab": float((ua[:, 0] @ ub[:, 0]) * (va[:, 0] @ vb[:, 0])),
                "rest_ab": float((ra * rb).sum() / (ra.norm() * rb.norm())),
            }
            h = hist[n]
            for k in LAGS:
                if len(h) >= k:
                    pu, pv, _ = h[-k]
                    vals[f"c_l{k}"] = float((u[:, 0] @ pu) * (v[:, 0] @ pv))
            if h:
                prest = h[-1][2]
                vals["rest_l1"] = float((rest * prest).sum() / (rest.norm() * prest.norm()))
                vals["flip"] = 1.0 if vals["c_l1"] < -0.5 else 0.0
            h.append((u[:, 0].clone(), v[:, 0].clone(), rest))
            if len(h) > max(LAGS):
                h.pop(0)
                # keep only the newest remainder (memory)
            for i in range(len(h) - 1):
                h[i] = (h[i][0], h[i][1], None)
            for key in (kind(n), "all"):
                for q, x in vals.items():
                    acc[key][q] += x
                    acc[key]["n_" + q] += 1
            if g.shape[1] == 1024:
                readers.append(v[:, 0].clone())
            if g.shape[0] == 1024:
                writers.append(u[:, 0].clone())
            del a, b, g, ra, rb
        if (step - first) % every == 0:
            for label, vecs in (("readers", readers), ("writers", writers)):
                m = torch.stack(vecs)
                c = (m @ m.T).abs()
                k = c.shape[0]
                shared[label].append(float((c.sum() - c.diag().sum()) / (k * (k - 1))))
                shared[label + "_n"] = k
        print(f"window {first}: step {step}", flush=True)

    cols = ["e1", "e3", "c_ab", "rest_ab"] + [f"c_l{k}" for k in LAGS] + ["rest_l1", "flip"]
    text = [f"trace window {first}-{end - 1}: largest singular direction of every gradient (means over matrices and steps)",
            f"  {'kind':44s} " + " ".join(f"{c:>8s}" for c in cols)]
    rows = []
    for key in ["all"] + sorted(k for k in acc if k != "all"):
        vals = [acc[key][c] / acc[key]["n_" + c] if acc[key]["n_" + c] else float("nan") for c in cols]
        rows.append([first, key] + vals)
        text.append(f"  {key:44s} " + " ".join(f"{x:8.3f}" for x in vals))
    for label in ("readers", "writers"):
        if shared[label]:
            text.append(f"shared direction, {shared[label + '_n']} matrices that are {label} of the residual stream: mean |cosine| over pairs "
                        f"{sum(shared[label]) / len(shared[label]):.3f} (min {min(shared[label]):.3f}, max {max(shared[label]):.3f} "
                        f"over {len(shared[label])} steps; random vectors 0.025)")
    with open(os.path.join(out_dir, f"top1_w{first}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["window", "kind"] + cols)
        for r in rows:
            w.writerow(r[:2] + [f"{x:.6g}" for x in r[2:]])
        for label in ("readers", "writers"):
            if shared[label]:
                w.writerow([first, f"shared_{label}", f"{sum(shared[label]) / len(shared[label]):.6g}"])
    with open(os.path.join(out_dir, f"top1_w{first}.txt"), "w") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
