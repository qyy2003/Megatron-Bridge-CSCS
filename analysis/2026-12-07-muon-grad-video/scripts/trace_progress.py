"""Where does Muon make progress? Its replayed updates, split by band of the momentum's directions.

Hypothesis under test: the momentum's top directions sit within one step of their optimum (the
update hops across it and is undone by the next one), and the loss falls through the other
directions.

Needs torch (a job in the container, one process per GPU):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=analysis/.../data/progress \
        WINDOW=1900 TEST=analysis/2026-12-07-muon-grad-video/scripts/trace_progress.py NPROC=4 \
        sbatch --job-name=mbcscs-gradprog tests/run_dion_tests.sbatch

    python3 trace_progress.py --summarize <OUT>      # login node, standard library only

For every Muon matrix (attention Q, K, V: every part that Muon orthogonalizes on its own) the
window is replayed from the saved momentum: M_t (momentum before step t), synced gradient g_t,
update direction O_t = Newton-Schulz((1 - mu) c g_t + mu M_{t+1}); the weights move by
-lr * scale * O_t. Steps are grouped in segments of SEG; within a segment everything is rotated
into the singular basis of the momentum before the segment's first step (fixed, and free of the
segment's batches) and split into bands of singular directions by rank (left and right direction
from the same band: top 1%, 1-10%, 10-50%, 50-100%; everything else: "mixed").

Sums per matrix, segment and band (all restricted to the band):
    oo            sum_t |O_t|^2                      energy of the updates
    net           |sum_t O_t|^2                      net displacement over the segment
    o1, o1a, o1b  sum <O_t, O_{t-1}>, and the two energies of these pairs (cosine of
                  consecutive updates)
    gg, g1, g1a, g1b   the same for the synced gradient
    left          sum <g_t, O_t>        slope of the loss along the step before it. Measured on the
                                        batch the step was computed from: too large by what the
                                        update fits of the batch noise
    xleft         sum (<b_t, O_t(a)> + <a_t, O_t(b)>) / 2, O_t(a) = the update had only
                                        datacenter a's gradient been used in step t: free of that
                                        bias, but for a noisier update (a lower bound)
    right         sum <g_{t+1}, O_t>    slope along the same step after it, on a fresh batch.
                                        > 0: still downhill, < 0: the step went past the optimum
For a quadratic loss the step changes the loss by -lr * scale * (left + right) / 2, and the
optimum along the step sits at left / (left - right) of its length.

Output <OUT>/progress_w<first>_p<proc>.csv; --summarize prints the pooled table per window
(<OUT>/progress_summary.txt and .csv).
"""

import csv
import glob
import math
import os
import re
import sys
from collections import defaultdict

BANDS = (0.01, 0.10, 0.50, 1.0)
GROUPS = ("top 1%", "1-10%", "10-50%", "50-100%", "mixed", "all")
SUMS = ("oo", "net", "o1", "o1a", "o1b", "gg", "g1", "g1a", "g1b", "left", "xleft", "right")
FIELDS = ["window", "name", "kind", "rows", "cols", "scale", "segment", "first_step", "steps", "lr", "group", "share_dirs"] + list(SUMS)
PEAK_LR, WARMUP_SAMPLES, BATCH = 3e-4, 256000, 512


def kind_of(name):
    name = re.sub(r"^(module\.)+", "", name)
    short = re.sub(r"^.*layers\.\d+\.", "", name)
    return re.sub(r"\.weight$", "", short)


def summarize(out_dir):
    acc = defaultdict(lambda: defaultdict(float))  # (window, kind key, group) -> sums in loss units or raw
    for path in sorted(glob.glob(os.path.join(out_dir, "progress_w*_p*.csv"))):
        for r in csv.DictReader(open(path)):
            # Muon's scale factor (scale mode "spectral" of the emerging_optimizers library) is
            # sqrt(max(rows, cols)) of the separately orthogonalized part. Files written before
            # 2026-12-08 carry sqrt(max(1, rows / cols)) of the whole matrix in "scale": not used.
            w, scale, lr, n = int(r["window"]), math.sqrt(max(int(r["rows"]), int(r["cols"]))), float(r["lr"]), int(r["steps"])
            for key in ("all matrices", kind_of(r["name"])):
                a = acc[(w, key, r["group"])]
                for q in SUMS:
                    a[q] += float(r[q])
                a["seg_oo"] += n * float(r["oo"])  # for net / path: |sum O|^2 against n * sum |O|^2
                for q in ("left", "xleft", "right"):
                    a["L" + q] += lr * scale * float(r[q])  # loss units
    windows = sorted({k[0] for k in acc})
    text, rows = [], []
    head = ["window", "matrices", "band", "update energy", "gradient energy", "net move energy", "net / path", "cos updates t, t-1",
            "cos gradients t, t-1", "slope after / before (in-sample)", "(cross-fit)", "optimum at (share of step)", "(cross-fit)",
            "loss change share (in-sample)", "(cross-fit)", "loss change of the window"]
    for w in windows:
        for key in ["all matrices"] + sorted({k[1] for k in acc if k[0] == w and k[1] != "all matrices"}):
            tot = acc[(w, key, "all")]
            text.append(f"window {w}, {key}: {' | '.join(head[2:])}")
            for g in GROUPS:
                a = acc[(w, key, g)]
                if not a or a["oo"] <= 0:
                    continue
                div = lambda x, y: x / y if y else float("nan")  # noqa: E731
                rho, xrho = div(a["Lright"], a["Lleft"]), div(a["Lright"], a["Lxleft"])
                dl, xdl = -(a["Lleft"] + a["Lright"]) / 2, -(a["Lxleft"] + a["Lright"]) / 2
                tdl, txdl = -(tot["Lleft"] + tot["Lright"]) / 2, -(tot["Lxleft"] + tot["Lright"]) / 2
                vals = [div(a["oo"], tot["oo"]), div(a["gg"], tot["gg"]), div(a["net"], tot["net"]),
                        math.sqrt(div(a["net"], a["seg_oo"])), div(a["o1"], math.sqrt(a["o1a"] * a["o1b"])),
                        div(a["g1"], math.sqrt(a["g1a"] * a["g1b"])), rho, xrho, div(1.0, 1.0 - rho), div(1.0, 1.0 - xrho),
                        div(dl, tdl), div(xdl, txdl), xdl]
                rows.append([w, key, g] + vals)
                text.append(f"  {g:8s} " + " ".join(f"{x:+9.3f}" if i >= 3 else f"{x:9.4f}" for i, x in enumerate(vals[:-1]))
                            + f" {vals[-1]:+.5f}")
            text.append("")
    with open(os.path.join(out_dir, "progress_summary.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(head)
        for r in rows:
            wr.writerow(r[:3] + [f"{x:.6g}" for x in r[3:]])
    with open(os.path.join(out_dir, "progress_summary.txt"), "w") as fh:
        fh.write("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    import torch

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from trace_codec import index_files, load_clip, newton_schulz

    trace_dir, stats_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"]
    out_dir = os.environ.get("OUT", ".")
    mu = float(os.environ.get("MOMENTUM", "0.95"))
    seg = int(os.environ.get("SEG", "8"))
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
    assert T >= seg + 1 and first in m_files, f"no trace window starting at {first} in {trace_dir}"
    nseg = (T - 1) // seg  # the last step of a segment needs the next step's gradient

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
    print(f"[p{proc}] window {first}-{end - 1}: {nseg} segments of {seg} steps, instance-0 ranks {mine}, device {dev}", flush=True)

    def pieces(x, qkv):
        """The parts Muon orthogonalizes on their own: [(suffix, 2-D tensor)]."""
        if not qkv:
            return [("", x)]
        rows, cols = x.shape
        dim = sum(qkv)
        parts = torch.split(x.view(rows // dim, dim, cols), qkv, dim=1)
        return [(f"#{'qkv'[i] if len(parts) == 3 else i}", p.reshape(-1, cols)) for i, p in enumerate(parts)]

    def group_sums(x, y, edges):
        p = (x * y).double()
        d = [float(p[e0:e1, e0:e1].sum()) for e0, e1 in edges]
        total = float(p.sum())
        return d + [total - sum(d), total]

    fh = open(os.path.join(out_dir, f"progress_w{first}_p{proc}.csv"), "w", newline="")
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
            scale = math.sqrt(max(1.0, Xw.shape[-2] / Xw.shape[-1]))  # spectral scale of the whole matrix (assumed)
            cs = [clip.get((s, nme), 1.0) for s in steps]
            mparts = pieces(Mw, qkv)
            for pi, (suffix, M0) in enumerate(mparts):
                M = M0.clone()
                X = torch.stack([torch.stack([pieces(Xw[t, i], qkv)[pi][1] for i in range(2)]) for t in range(T)])
                m, n = M.shape
                k = min(m, n)
                cut = sorted(set([0] + [min(k, max(1, int(round(b * k)))) for b in BANDS]))
                edges = [(cut[i], cut[i + 1]) for i in range(len(cut) - 1)]
                while len(edges) < len(BANDS):
                    edges.append((k, k))
                dirs = [(e1 - e0) / k for e0, e1 in edges] + [0.0, 1.0]
                prev_O = prev_g = None
                for si in range(nseg):
                    u, _, vh = torch.linalg.svd(M, full_matrices=True)
                    rot = lambda x: u.T @ x @ vh.T  # noqa: E731
                    acc = {q: [0.0] * len(GROUPS) for q in SUMS}
                    osum = torch.zeros_like(M)
                    lr_sum = 0.0

                    def add(q, x, y):
                        for i, v in enumerate(group_sums(x, y, edges)):
                            acc[q][i] += v

                    for t in range(si * seg, (si + 1) * seg):
                        c = cs[t]
                        a, b = X[t, 0], X[t, 1]
                        g = (a + b) / 2
                        Mn = torch.lerp(M, c * g, 1 - mu)
                        O = newton_schulz(torch.lerp(c * g, Mn, mu))
                        Oa = newton_schulz(torch.lerp(c * a, torch.lerp(M, c * a, 1 - mu), mu))
                        Ob = newton_schulz(torch.lerp(c * b, torch.lerp(M, c * b, 1 - mu), mu))
                        rO, rg, ra, rb = rot(O), rot(g), rot(a), rot(b)
                        rnext = rot(X[t + 1].mean(0))
                        add("oo", rO, rO)
                        add("gg", rg, rg)
                        add("left", rg, rO)
                        add("right", rnext, rO)
                        x1, x2 = group_sums(rb, rot(Oa), edges), group_sums(ra, rot(Ob), edges)
                        for i in range(len(GROUPS)):
                            acc["xleft"][i] += 0.5 * (x1[i] + x2[i])
                        if prev_O is not None:
                            rpO, rpg = rot(prev_O), rot(prev_g)
                            add("o1", rO, rpO)
                            add("o1a", rO, rO)
                            add("o1b", rpO, rpO)
                            add("g1", rg, rpg)
                            add("g1a", rg, rg)
                            add("g1b", rpg, rpg)
                        osum += rO
                        prev_O, prev_g = O, g
                        M = Mn
                        lr_sum += PEAK_LR * min(1.0, steps[t] * BATCH / WARMUP_SAMPLES)
                    for i, v in enumerate(group_sums(osum, osum, edges)):
                        acc["net"][i] = v
                    for i, gname in enumerate(GROUPS):
                        writer.writerow([first, nme + suffix, kind_of(nme), m, n, f"{math.sqrt(max(m, n)):.6g}", si, steps[si * seg], seg,
                                         f"{lr_sum / seg:.6g}", gname, f"{dirs[i]:.6g}"] + [f"{acc[q][i]:.8g}" for q in SUMS])
                    del u, vh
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
