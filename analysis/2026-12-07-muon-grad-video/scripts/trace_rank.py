"""Which directions of Muon's step are past their optimum after the step? Measured per rank.

Needs torch (a job in the container, one process per GPU):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=analysis/.../data/rank \
        WINDOW=1000 TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_rank.py NPROC=4 \
        sbatch --time=00:20:00 --job-name=mbcscs-gradrank tests/run_dion_tests.sbatch

    python3 trace_rank.py --summarize <OUT>      # login node, standard library only

Muon orthogonalizes N_t = (1 - mu) c g_t + mu M_{t+1} = U S V^T and moves every singular
direction u_i v_i^T of N_t by the same distance. So the natural coordinates for "which directions
ping-pong" are these directions, ordered by singular value (the order MUON_SPECTRAL=damp uses).
For a direction, the slope of the loss along it is u_i^T G v_i with G the gradient:

    before   slope at the weights before the step
    after    slope at the weights after it, from the next step's fresh batch
    after / before = -1: the step lands as far beyond the optimum as it started before it
                   =  0: it lands on the optimum;  > 0: it falls short (still descending)
    optimum at before / (before - after) of the step

"before" must not come from the batch that defined the direction (the direction partly fits that
batch's noise). Cross-fit: the directions come from N built with one datacenter's gradient of
step t (same momentum), "before" from the other datacenter's gradient of step t, "after" from the
synced gradient of step t+1, and the step actually taken along the direction is u_i^T O_t v_i with
O_t the real update (polar factor of the real N_t). Both assignments of the datacenters are
averaged. The in-sample values (directions of the real N_t, before = its own g_t) are kept too.

Every EVERY-th step of a trace window is analysed (replayed from the saved momentum; attention
Q, K, V per separately orthogonalized part). Directions are binned by rank: the first, then up to
1%, 2%, 5%, 10%, 25%, 50%, 100% of min(rows, columns).

Output <OUT>/rank_w<first>_p<proc>.csv: per matrix part and bin the sums over directions and
analysed steps of: n (directions), sv (singular values of N), before_x, after_x, step_x
(cross-fit), neg_x (directions with after < 0), before_in, after_in (in-sample), and
flip_x = number of directions whose cross-fit before and after have opposite signs.
"""

import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
SUMS = ("n", "sv", "before_x", "after_x", "step_x", "neg_x", "flip_x", "before_in", "after_in")
FIELDS = ["window", "name", "kind", "rows", "cols", "scale", "lr", "steps", "bin"] + list(SUMS)
PEAK_LR, WARMUP_SAMPLES, BATCH = 3e-4, 256000, 512


def kind_of(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short.split("#")[0])


def summarize(out_dir):
    acc = defaultdict(lambda: defaultdict(float))
    for path in sorted(glob.glob(os.path.join(out_dir, "rank_w*_p*.csv"))):
        for r in csv.DictReader(open(path)):
            # Muon's scale factor (scale mode "spectral" of the emerging_optimizers library) is
            # sqrt(max(rows, cols)) of the separately orthogonalized part. Files written before
            # 2026-12-08 carry sqrt(max(1, rows / cols)) of the whole matrix in "scale": not used.
            scale = math.sqrt(max(int(r["rows"]), int(r["cols"])))
            w, k = int(r["window"]), float(r["lr"]) * scale * 1e4 / max(1, int(r["steps"]))
            for key in ("all matrices", kind_of(r["name"])):
                a = acc[(w, key, r["bin"])]
                for q in ("before_x", "after_x", "step_x", "before_in", "after_in"):
                    a[q] += k * float(r[q]) if q != "step_x" else float(r[q])
                for q in ("n", "neg_x", "flip_x", "sv"):
                    a[q] += float(r[q])
    text = []
    rows = []
    head = ["window", "matrices", "bin", "share of directions", "before (cross-fit)", "after", "after / before", "optimum at share of step",
            "directions uphill after the step", "before and after of opposite sign", "step taken (1 = full)", "before (in-sample)", "after (in-sample)"]
    for w in sorted({k[0] for k in acc}):
        for key in ["all matrices"] + sorted({k[1] for k in acc if k[0] == w and k[1] != "all matrices"}):
            n_all = sum(acc[(w, key, b)]["n"] for b in BINS)
            text.append(f"window {w}, {key} (slopes: 1e-4 loss per step, summed over the bin's directions)")
            text.append(f"  {'bin':8s} {'dirs':>7s} {'before':>9s} {'after':>9s} {'ratio':>7s} {'optimum':>8s} {'uphill':>7s} {'opp.sign':>8s} {'step':>6s} {'bef(in)':>9s} {'aft(in)':>9s}")
            for b in BINS:
                a = acc[(w, key, b)]
                if a["n"] <= 0:
                    continue
                ratio = a["after_x"] / a["before_x"] if a["before_x"] else float("nan")
                opt = a["before_x"] / (a["before_x"] - a["after_x"]) if a["before_x"] != a["after_x"] else float("nan")
                vals = [a["n"] / n_all, a["before_x"], a["after_x"], ratio, opt, a["neg_x"] / a["n"], a["flip_x"] / a["n"], a["step_x"] / a["n"],
                        a["before_in"], a["after_in"]]
                rows.append([w, key, b] + vals)
                text.append(f"  {b:8s} {vals[0]:7.4f} {vals[1]:+9.4f} {vals[2]:+9.4f} {vals[3]:+7.2f} {vals[4]:+8.2f} {vals[5]:7.2f} {vals[6]:8.2f} "
                            f"{vals[7]:6.2f} {vals[8]:+9.4f} {vals[9]:+9.4f}")
            text.append("")
    with open(os.path.join(out_dir, "rank_summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(head)
        for r in rows:
            wr.writerow(r[:3] + [f"{x:.6g}" for x in r[3:]])
    with open(os.path.join(out_dir, "rank_summary.txt"), "w") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.dont_write_bytecode = True
    from trace_codec import index_files, load_clip

    trace_dir, stats_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"]
    out_dir = os.environ.get("OUT", ".")
    mu = float(os.environ.get("MOMENTUM", "0.95"))
    every = int(os.environ.get("EVERY", "4"))
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("NPROC", os.environ.get("LOCAL_WORLD_SIZE", "1")))
    dev = f"cuda:{proc}" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = index_files(trace_dir)
    clip = load_clip(stats_dir)
    first = int(os.environ["WINDOW"])
    end = first
    while end in g_files:
        end += 1
    steps = list(range(first, end))
    T = len(steps)
    assert T >= 3 and first in m_files, f"no trace window starting at {first} in {trace_dir}"
    analysed = [t for t in range(1, T - 1) if (t - 1) % every == 0]

    where, meta = {}, {}
    for (inst, rank), path in g_files[first].items():
        f = torch.load(path, map_location="cpu")
        for i, nme in enumerate(f["names"]):
            where.setdefault(nme, {})[inst] = rank
            if inst == 0:
                split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
        del f
    ranks0 = sorted({w[0] for w in where.values()})
    mine = ranks0[proc::nproc]
    print(f"[p{proc}] window {first}-{end - 1}: {len(analysed)} analysed steps, instance-0 ranks {mine}, device {dev}", flush=True)

    def pieces(x, qkv):
        if not qkv:
            return [("", x)]
        rows, cols = x.shape
        dim = sum(qkv)
        parts = torch.split(x.view(rows // dim, dim, cols), qkv, dim=1)
        return [(f"#{'qkv'[i] if len(parts) == 3 else i}", p.reshape(-1, cols)) for i, p in enumerate(parts)]

    def coef(x, u, vh):
        """u_i^T x v_i for every singular direction."""
        return ((u.T @ x) * vh).sum(1).double()

    fh = open(os.path.join(out_dir, f"rank_w{first}_p{proc}.csv"), "w", newline="")
    writer = csv.writer(fh)
    writer.writerow(FIELDS)
    for rank0 in mine:
        names = sorted(nme for nme, w in where.items() if w[0] == rank0)
        if max_matrices:
            names = names[:max_matrices]
        if not names:
            continue
        rank1 = where[names[0]][1]
        data = {nme: [] for nme in names}
        for s in steps:
            a = torch.load(g_files[s][(0, rank0)], map_location="cpu")["own"]
            b = torch.load(g_files[s][(1, rank1)], map_location="cpu")["own"]
            for nme in names:
                data[nme].append(torch.stack([a[nme], b[nme]]))
            del a, b
        mom0 = torch.load(m_files[first][rank0], map_location="cpu")["momentum"]
        print(f"[p{proc}] rank {rank0}: {len(names)} matrices loaded", flush=True)
        for nme in names:
            Xw = torch.stack(data.pop(nme)).to(dev).float()  # [T, 2, m, n]
            Mw = mom0[nme].to(dev).float()
            qkv = meta.get(nme)
            scale = math.sqrt(max(1.0, Xw.shape[-2] / Xw.shape[-1]))  # replaced per part below
            cs = [clip.get((s, nme), 1.0) for s in steps]
            for pi, (suffix, M0) in enumerate(pieces(Mw, qkv)):
                M = M0.clone()
                X = torch.stack([torch.stack([pieces(Xw[t, i], qkv)[pi][1] for i in range(2)]) for t in range(T)])
                m, n = M.shape
                k = min(m, n)
                cut = [0, 1] + [min(k, max(1, int(round(f * k)))) for f in FRACS]
                cut = [max(cut[i], cut[i - 1]) if i else cut[i] for i in range(len(cut))]
                for i in range(1, len(cut)):
                    cut[i] = max(cut[i], cut[i - 1])
                acc = {q: [0.0] * len(BINS) for q in SUMS}
                lr_sum = 0.0

                def add(q, v):
                    for i in range(len(BINS)):
                        if cut[i + 1] > cut[i]:
                            acc[q][i] += float(v[cut[i]:cut[i + 1]].sum())

                for t in range(T - 1):
                    c = cs[t]
                    a, b = X[t, 0], X[t, 1]
                    g = (a + b) / 2
                    if t in analysed:
                        g_next = X[t + 1].mean(0)
                        N = torch.lerp(c * g, torch.lerp(M, c * g, 1 - mu), mu)
                        u, sv, vh = torch.linalg.svd(N, full_matrices=False)
                        O = u @ vh
                        add("n", torch.ones(k, dtype=torch.float64, device=dev))
                        add("sv", sv.double())
                        add("before_in", coef(g, u, vh))
                        add("after_in", coef(g_next, u, vh))
                        bx = torch.zeros(k, dtype=torch.float64, device=dev)
                        ax = torch.zeros_like(bx)
                        om = torch.zeros_like(bx)
                        neg = torch.zeros_like(bx)
                        flip = torch.zeros_like(bx)
                        for z, o in ((a, b), (b, a)):
                            Nz = torch.lerp(c * z, torch.lerp(M, c * z, 1 - mu), mu)
                            uz, _, vhz = torch.linalg.svd(Nz, full_matrices=False)
                            b1, a1 = coef(o, uz, vhz), coef(g_next, uz, vhz)
                            bx += 0.5 * b1
                            ax += 0.5 * a1
                            om += 0.5 * coef(O, uz, vhz)
                            neg += 0.5 * (a1 < 0)
                            flip += 0.5 * ((a1 * b1) < 0)
                        add("before_x", bx)
                        add("after_x", ax)
                        add("step_x", om)
                        add("neg_x", neg)
                        add("flip_x", flip)
                        lr_sum += PEAK_LR * min(1.0, steps[t] * BATCH / WARMUP_SAMPLES)
                        del u, vh, O, uz, vhz
                    M = torch.lerp(M, c * g, 1 - mu)
                for i, bname in enumerate(BINS):
                    writer.writerow([first, nme + suffix, kind_of(nme), m, n, f"{math.sqrt(max(m, n)):.6g}", f"{lr_sum / max(1, len(analysed)):.6g}",
                                     len(analysed), bname] + [f"{acc[q][i]:.8g}" for q in SUMS])
                fh.flush()
            del Xw, Mw
        print(f"[p{proc}] rank {rank0} done", flush=True)
    fh.close()
    print(f"[p{proc}] DONE", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(sys.argv[2])
    else:
        main()
