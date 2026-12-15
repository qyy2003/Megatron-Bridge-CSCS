"""Step-to-step consistency of the 9B gradient from the norm-only recorder with cross-step fields (README §9).

    cd analysis/2026-12-14-signal-consistency
    R=/capstor/scratch/cscs/yqin/mbcscs/runs/<run name without -max...>
    python3 scripts/consistency_9b.py --run from500:<run a>/logs/gradnorms --run from1000:<run b>/logs/gradnorms \
        --pp 2 --split 16 --csv data/9b/blocks.csv --steps-csv data/9b/steps.csv > data/9b/tables.md 2> data/9b/run.log
    python3 scripts/consistency_9b.py --selftest

Login node, numpy only (python3). Input: norms_r<rank>_s<step>.npz of BOTH optimizer instances, written by
GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8 (patch set xdc-gradstat): per parameter segment of a rank's shard aa = |own|^2,
gg = |G|^2 and, for the whole Muon matrices ("tracked": the recorder filled their cross-step fields), mm = |M|^2,
gm = <G, M> (M = momentum before the step), gg_l<k> = <G_t, G_{t-k}>. With a = instance 0's own half-batch gradient,
b = instance 1's, G = (a + b) / 2:
    aa = |a|^2 (instance 0), bb = |b|^2 (instance 1), ab = <a, b> = 2 |G|^2 - (|a|^2 + |b|^2) / 2,
and the cross-step fields from instance 0 (instance 1 must agree). That gives the arrays of
gradstat_consistency.load (FIELDS), so the estimators are the same code as for 0.8B (README "Estimators";
layer_profiles.per_matrix_terms / estimate / jackknife: ratios of sums over the cell's matrices and the block's
steps, lag-k terms where step t - k was recorded). The closure S + N = sum |G|^2 holds by construction here.
Statistical error: jackknife over --group contiguous steps (default 2: one up and one down step of the
alternation per group).

Tables (stdout, markdown), one time point per --run:
  1. whole model (as README §1): the run's steps and its thirds;
  2. per kind (as §2): r, whole / signal lag-1, hill, signal lag-2, cos(g, M);
  3. stage 0 vs stage 1 (stage of a matrix = pipeline stage of the rank that wrote it: rank * pp // world),
     all matrices and per kind;
  4. per layer (as Table 8.1), all matrices of a layer pooled, the runs side by side ("?" = unreliable cell,
     layer_profiles.unreliable).
Validation on stderr: tracked matrices per instance and step (9B: 133 = 32 x 4 + MTP 5), whole-matrix coverage,
one stage per matrix and the --split check (layers < split = stage 0, MTP = last stage), instance agreement of
|G|^2 and of the cross-step fields, finite lag terms per lag.
--csv: every run x block x cell (kinds, stages, layer x slot, pools) with all estimators and s.e.;
--steps-csv: per step, whole model, per kind and per stage.
"""
import argparse
import csv
import glob
import math
import os
import re
import sys
import tempfile
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradstat_consistency import FIELDS, LAGS, ORDER, kind  # noqa: E402
from layer_profiles import (QTY, SE_QTY, TI, cells, estimate, fmt, jackknife,  # noqa: E402
                            layer_slot, per_matrix_terms, unreliable)

CROSS = ("mm", "gm") + tuple("gg_l%d" % k for k in LAGS)
FI = {f: i for i, f in enumerate(FIELDS)}
KINDS = tuple(k for k in ORDER if k != "all")


def read_run(path, pp):
    """-> dict with steps, names (tracked gids, sorted), arr [T, P, len(FIELDS)], stage {gid: stage}, checks."""
    files = sorted(glob.glob(os.path.join(path, "norms_r*_s*.npz")))
    if not files:
        sys.exit("no norm files in %s" % path)
    ranks = sorted({int(re.search(r"norms_r(\d+)_", f).group(1)) for f in files})
    world = ranks[-1] + 1
    val = {}  # (inst, step, gid) -> [aa, gg, cross...] (aa, gg summed over segments)
    cover = defaultdict(int)
    numel, stages, lags_seen, steps_of = {}, defaultdict(set), set(), defaultdict(set)
    for f in files:
        d = np.load(f)
        r = int(re.search(r"norms_r(\d+)_", f).group(1))
        inst = int(d["instance"])
        fl = [str(x) for x in d["fields"]]
        col = {c: fl.index(c) for c in fl}
        if "lags" in d.files:
            lags_seen |= {int(k) for k in d["lags"]}
        gids = [str(g) for g in d["gids"]]
        segs, data = d["segs"], d["data"]
        for t, s in enumerate(d["steps"]):
            s = int(s)
            steps_of[inst].add(s)
            for i, gid in enumerate(gids):
                key = (inst, s, gid)
                v = val.get(key)
                if v is None:
                    v = np.full(2 + len(CROSS), np.nan)
                    v[0] = v[1] = 0.0
                    val[key] = v
                v[0] += data[t, i, col["aa"]]
                v[1] += data[t, i, col["gg"]]
                cover[key] += int(segs[i, 1] - segs[i, 0])
                numel[gid] = int(segs[i, 2])
                for j, c in enumerate(CROSS):
                    if c in col and np.isfinite(data[t, i, col[c]]):
                        v[2 + j] = data[t, i, col[c]]
                stages[gid].add(r * pp // world)
    if set(steps_of) != {0, 1}:
        sys.exit("%s: need both instances, found %s" % (path, sorted(steps_of)))
    steps = sorted(steps_of[0])
    chk = {"files": len(files), "world": world, "lags": sorted(lags_seen),
           "steps_inst1_differ": sorted(steps_of[0] ^ steps_of[1])}
    tracked = sorted({g for (i, s, g), v in val.items() if i == 0 and np.isfinite(v[2:]).any()})
    chk["tracked"] = len(tracked)
    chk["no_kind"] = [g for g in tracked if kind(g) is None]
    chk["multi_stage"] = [g for g in tracked if len(stages[g]) != 1]
    per = defaultdict(int)
    partial, missing = 0, 0
    tset = set(tracked)
    for (i, s, g), c in cover.items():
        if g in tset:
            per[(i, s)] += 1
            partial += c != numel[g]
    for i in (0, 1):
        for s in steps:
            missing += sum(1 for g in tracked if (i, s, g) not in val)
    chk["tracked_per_inst_step"] = sorted(set(per.values()))
    chk["partial"], chk["missing"] = partial, missing
    T, P = len(steps), len(tracked)
    arr = np.full((T, P, len(FIELDS)), np.nan)
    dgg, dcross = 0.0, 0.0
    for ti, s in enumerate(steps):
        for j, g in enumerate(tracked):
            v0, v1 = val.get((0, s, g)), val.get((1, s, g))
            if v0 is None or v1 is None:
                continue
            aa, bb, gg = v0[0], v1[0], v0[1]
            arr[ti, j, FI["aa"]], arr[ti, j, FI["bb"]], arr[ti, j, FI["gg"]] = aa, bb, gg
            arr[ti, j, FI["ab"]] = 2 * gg - (aa + bb) / 2
            for c, x in zip(CROSS, v0[2:]):
                arr[ti, j, FI[c]] = x
            dgg = max(dgg, abs(v1[1] - gg) / max(abs(gg), 1e-300))
            both = np.isfinite(v0[2:]) & np.isfinite(v1[2:])
            if both.any():
                rd = np.abs(v1[2:][both] - v0[2:][both]) / np.maximum(np.abs(v0[2:][both]), 1e-300)
                dcross = max(dcross, float(rd.max()))
    chk["inst_rel_diff_gg"], chk["inst_rel_diff_cross"] = dgg, dcross
    chk["finite_lag_terms"] = {c: int(np.isfinite(arr[..., FI[c]]).sum()) for c in CROSS}
    stage = {g: min(stages[g]) for g in tracked}
    return dict(steps=steps, names=tracked, arr=arr, stage=stage, checks=chk)


def terms_of(run):
    """per-matrix terms [T, P, C] (layer_profiles.TERMS incl. Sall, Nall) of one run."""
    steps, arr = run["steps"], run["arr"]
    si = {s: i for i, s in enumerate(steps)}
    prev = {}
    for k in LAGS:
        pg = np.full(arr.shape[:2], np.nan)
        pa = np.full(arr.shape[:2], np.nan)
        for s, i in si.items():
            if s - k in si:
                pg[i] = arr[si[s - k], :, FI["gg"]]
                pa[i] = arr[si[s - k], :, FI["ab"]]
        prev[k] = (pg, pa)
    T = per_matrix_terms(arr, prev)
    whole = T.sum(1)
    Sall = np.broadcast_to(whole[:, None, TI["S"]], T.shape[:2])
    Nall = np.broadcast_to(whole[:, None, TI["N"]], T.shape[:2])
    return np.concatenate([T, Sall[..., None], Nall[..., None]], -1)


def add_g_split(e):
    e = dict(e)
    w1, w2 = e.get("wl1", float("nan")), e.get("wl2", float("nan"))
    e.update(riverG=(w1 + w2) / 2, hillG=(w2 - w1) / 2, restG=1 - w2)
    return e


def blocks_of(steps):
    n = len(steps)
    out = [("%d-%d" % (steps[0], steps[-1]), list(range(n)))]
    if n >= 9:
        cut = [0, n // 3, 2 * n // 3, n]
        for a, b in zip(cut[:-1], cut[1:]):
            out.append(("%d-%d" % (steps[a], steps[b - 1]), list(range(a, b))))
    return out


def cell_list(names, stage):
    """-> list of (label, type, slot, stage label, mask): model, kinds, stages (all + kinds), layer cells."""
    out = [("model", "", "all", "all", np.ones(len(names), bool))]
    ks = np.array([kind(n) for n in names], dtype=object)
    st = np.array([stage[n] for n in names])
    for k in KINDS:
        m = ks == k
        if m.any():
            out.append((k, "", "kind", "all", m))
    for s in sorted(set(st.tolist())):
        out.append(("stage%d" % s, "", "all", str(s), st == s))
        for k in KINDS:
            m = (ks == k) & (st == s)
            if m.any():
                out.append((k, "", "kind", str(s), m))
    lc, typ = cells(names)
    for lab, t, slot, sel in lc:
        out.append(("L" + lab if lab not in ("attn", "gdn", "dec", "model") else "pool-" + lab, t, slot, "all", sel))
    return out, typ


def cell_sum(T, sel):
    """per-step sums over the cell's matrices; Sall / Nall are the whole-model totals per step (already broadcast
    to every matrix), so they are taken once, not summed over the cell (as layer_profiles, line ~364)."""
    Y = T[:, sel].sum(1)
    Y[:, TI["Sall"]] = T[:, 0, TI["Sall"]]
    Y[:, TI["Nall"]] = T[:, 0, TI["Nall"]]
    return Y


def analyse(runs, group):
    """-> results[(run label, block label, cell label, slot, stage)] = (est, se, n_matrices), per-step rows."""
    res, steprows = {}, []
    meta = {}
    for label, run in runs:
        T = terms_of(run)
        cl, typ = cell_list(run["names"], run["stage"])
        meta[label] = (run, cl, typ)
        for blab, idx in blocks_of(run["steps"]):
            for lab, t, slot, stg, sel in cl:
                Y = cell_sum(T[idx], sel)
                est, se = jackknife(Y, group)
                res[(label, blab, lab, slot, stg)] = (add_g_split(est), se, int(sel.sum()), t)
        for lab, t, slot, stg, sel in cl:
            if lab.startswith("L") or lab.startswith("pool-"):
                continue
            e = estimate(cell_sum(T, sel))
            for i, s in enumerate(run["steps"]):
                steprows.append(dict(run=label, step=s, cell=lab, stage=stg,
                                     **{q: float(e[q][i]) for q in ("r", "wl1", "wl2", "sl1", "sl2", "cGM", "cgM")}))
    return res, steprows, meta


def table1(runs, res, out):
    out.write("Table 1. Whole model per time point (README §1 layout). ± = jackknife s.e. (groups of --group steps).\n\n")
    out.write("| run | steps | r | noise share | cos(G,g) | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 | "
              "cos(G,M) / cos(g,M) | river / hill / rest (of \\|g\\|²) | river / hill / rest (of \\|G\\|²) |\n")
    out.write("|---|---|---|---|---|---|---|---|---|---|\n")
    for label, run in runs:
        for blab, _ in blocks_of(run["steps"]):
            e, s, n, _ = res[(label, blab, "model", "all", "all")]
            out.write("| %s | %s | %s | %s | %s | %s | %s | %s / %s | %s | %s |\n" % (
                label, blab, fmt(e["r"], 3, s["r"]), fmt(e["share"]), fmt(e["cosGg"]),
                " / ".join(fmt(e["wl%d" % k]) for k in LAGS),
                " / ".join([fmt(e["sl1"], 2, s["sl1"])] + [fmt(e["sl%d" % k]) for k in LAGS[1:]]),
                fmt(e["cGM"]), fmt(e["cgM"], 2, s["cgM"]),
                " / ".join([fmt(e["river"]), fmt(e["hill"], 2, s["hill"]), fmt(e["rest"])]),
                " / ".join(fmt(e[q]) for q in ("riverG", "hillG", "restG"))))
    out.write("\n")


def table2(runs, res, out):
    out.write("Table 2. Per kind (README §2 layout), each run's steps. QKV = fused Q, K, V, gate.\n\n")
    out.write("| run | qty | " + " | ".join(KINDS) + " |\n|---|---|" + "---|" * len(KINDS) + "\n")
    for label, run in runs:
        blab = blocks_of(run["steps"])[0][0]
        get = lambda k: res.get((label, blab, k, "kind", "all"))  # noqa: E731
        rows = (("r", lambda e, s: fmt(e["r"], 3, s["r"])),
                ("whole / signal lag-1, hill", lambda e, s: "%s / %s, %s" % (fmt(e["wl1"]), fmt(e["sl1"], 2, s["sl1"]),
                                                                              fmt(e["hill"]))),
                ("signal lag-2 / 4, cos(g,M)", lambda e, s: "%s / %s, %s" % (fmt(e["sl2"]), fmt(e["sl4"]), fmt(e["cgM"]))),
                ("share of \\|g\\|² / noise", lambda e, s: "%s / %s" % (fmt(e["S_share"], 3), fmt(e["N_share"], 3))))
        for i, (q, f) in enumerate(rows):
            cells_ = []
            for k in KINDS:
                x = get(k)
                cells_.append(f(x[0], x[1]) if x else "")
            out.write("| %s | %s | %s |\n" % (label + " (" + blab + ")" if i == 0 else "", q, " | ".join(cells_)))
    out.write("\n")


def table3(runs, res, out):
    out.write("Table 3. Stage 0 vs stage 1 (pipeline stage of the rank that owns the matrix), each run's steps.\n\n")
    out.write("| run | stage | matrices | r | whole lag-1 | signal lag 1 / 2 / 4 | river | hill | cos(g,M) | "
              "share of \\|g\\|² | share of noise |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    for label, run in runs:
        blab = blocks_of(run["steps"])[0][0]
        for stg in sorted({k[4] for k in res if k[0] == label and k[4] != "all"}):
            e, s, n, _ = res[(label, blab, "stage" + stg, "all", stg)]
            out.write("| %s | %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
                label, stg, n, fmt(e["r"], 3, s["r"]), fmt(e["wl1"]),
                " / ".join([fmt(e["sl1"], 2, s["sl1"]), fmt(e["sl2"]), fmt(e["sl4"])]), fmt(e["river"]),
                fmt(e["hill"], 2, s["hill"]), fmt(e["cgM"]), fmt(e["S_share"], 3), fmt(e["N_share"], 3)))
    out.write("\nPer kind, stage 0 / stage 1: r, signal lag-1, hill.\n\n")
    out.write("| run | qty | " + " | ".join(KINDS) + " |\n|---|---|" + "---|" * len(KINDS) + "\n")
    for label, run in runs:
        blab = blocks_of(run["steps"])[0][0]
        for i, (q, nd) in enumerate((("r", 3), ("sl1", 2), ("hill", 2))):
            cs = []
            for k in KINDS:
                v = [res.get((label, blab, k, "kind", st)) for st in ("0", "1")]
                cs.append(" / ".join(fmt(x[0][q], nd) if x else "–" for x in v))
            out.write("| %s | %s | %s |\n" % (label if i == 0 else "", q, " | ".join(cs)))
    out.write("\n")


def table4(runs, res, meta, out):
    labels = [lab for lab, _ in runs]
    out.write("Table 4. Per layer, all matrices of the layer pooled (README Table 8.1 layout), each run's steps; "
              "cells %s. \"?\" = unreliable (layer_profiles.unreliable).\n\n" % " / ".join(labels))
    out.write("| layer | type | r | whole lag-1 | signal lag-1 | signal lag-2 | river | hill | cos(g,M) | "
              "share of \\|g\\|² | share of noise |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
    rows = []
    for lab, run in runs:
        for c in meta[lab][1]:
            if c[2] == "all" and (c[0].startswith("L") or c[0].startswith("pool-")) and c[0] not in rows:
                rows.append(c[0])
    for row in rows:
        typ = ""
        vals = {q: [] for q in ("r", "wl1", "sl1", "sl2", "river", "hill", "cgM", "S_share", "N_share")}
        for lab, run in runs:
            blab = blocks_of(run["steps"])[0][0]
            x = res.get((lab, blab, row, "all", "all"))
            if x is None:
                for q in vals:
                    vals[q].append("–")
                continue
            e, s, n, t = x
            typ = typ or t
            flag = "?" if unreliable(e, s) else ""
            for q in vals:
                vals[q].append(fmt(e[q], 3 if q in ("r", "S_share", "N_share") else 2) + flag)
        name = row[1:] if row.startswith("L") else row
        out.write("| %s | %s | %s |\n" % (name, typ, " | ".join(" / ".join(v) for v in vals.values())))
    out.write("\n")


def write_csv(path, res):
    cols = ["run", "block", "cell", "type", "slot", "stage", "matrices"] + list(QTY) + ["riverG", "hillG", "restG"] + \
        ["se_" + q for q in SE_QTY] + ["unreliable"]
    with open(path, "w") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for (lab, blab, cell, slot, stg), (e, s, n, t) in sorted(res.items()):
            w.writerow([lab, blab, cell, t, slot, stg, n] + ["%.6g" % e[q] for q in QTY] +
                       ["%.6g" % e[q] for q in ("riverG", "hillG", "restG")] + ["%.4g" % s[q] for q in SE_QTY] +
                       [int(unreliable(e, s))])


def report_checks(label, run, split, out):
    c = run["checks"]
    out.write("run %s: %d files, world %d, lags %s, steps %d-%d (%d), tracked matrices %d, per instance and step %s; "
              "steps only in one instance %s; partial %d, missing %d; no kind %s; multi-stage %s\n" % (
                  label, c["files"], c["world"], c["lags"], run["steps"][0], run["steps"][-1], len(run["steps"]),
                  c["tracked"], c["tracked_per_inst_step"], c["steps_inst1_differ"], c["partial"], c["missing"],
                  c["no_kind"][:3], c["multi_stage"][:3]))
    out.write("run %s: instance 1 vs 0, max rel diff |G|^2 %.2e, cross-step fields %.2e; finite terms %s\n" % (
        label, c["inst_rel_diff_gg"], c["inst_rel_diff_cross"], c["finite_lag_terms"]))
    bad = []
    if split is not None:
        for g, s in run["stage"].items():
            lay, _, _ = layer_slot(g)
            want = (1 if lay == "mtp" else int(lay >= split)) if lay is not None else None
            if want is not None and want != s:
                bad.append(g)
    out.write("run %s: --split %s check: %d matrices on the wrong stage %s\n" % (label, split, len(bad), bad[:3]))
    ok = (c["partial"] == 0 and c["missing"] == 0 and not c["multi_stage"] and not bad and len(c["tracked_per_inst_step"]) == 1
          and c["inst_rel_diff_gg"] < 1e-6 and c["finite_lag_terms"]["gg_l1"] > 0)
    out.write("run %s: validation %s\n" % (label, "PASS" if ok else "FAIL"))
    return ok


# ------------------------------------------------------------------------------------------------ self-test
def selftest(out=sys.stderr, keep=""):
    """Synthetic norm files (river 0.1 + hill 0.8 + fresh 0.1 of |g|^2, noise r ~ 0.25): the loader's ab, bb and the
    pooled estimators against direct sums, stage and tracked sets, and the river / hill split."""
    rng = np.random.RandomState(0)
    n = 4000
    tracked = [("module.module.decoder.layers.0.self_attention.linear_qkv.weight", 0),
               ("module.module.decoder.layers.1.mlp.linear_fc1.weight", 1),
               ("module.module.decoder.layers.2.mlp.linear_fc2.weight", 4),
               ("module.module.mtp.layers.0.mtp_model_layer.mlp.linear_fc1.weight", 5)]  # (gid, rank in inst 0)
    steps = list(range(101, 113))
    lags = LAGS
    R = {g: rng.randn(n) * math.sqrt(0.1) for g, _ in tracked}
    H = {g: rng.randn(n) * math.sqrt(0.8) for g, _ in tracked}
    A, B, G, M = {}, {}, {}, {}
    for g, _ in tracked:
        m = rng.randn(n)
        for s in steps:
            sig = R[g] + (-1) ** s * H[g] + rng.randn(n) * math.sqrt(0.1)
            a, b = sig + rng.randn(n) * 0.5, sig + rng.randn(n) * 0.5
            A[(g, s)], B[(g, s)], G[(g, s)], M[(g, s)] = a, b, (a + b) / 2, m.copy()
            m = 0.9 * m + 0.1 * G[(g, s)]
    fields = ("aa", "gg", "mm", "gm") + tuple("gg_l%d" % k for k in lags)
    fails = []

    def check(name, ok, detail=""):
        out.write("selftest %s  %s  %s\n" % ("PASS" if ok else "FAIL", name, detail))
        if not ok:
            fails.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        if keep:
            os.makedirs(keep, exist_ok=True)
            tmp = keep
        world = 8  # inst 0: ranks 0, 1 (stage 0), 4, 5 (stage 1); inst 1: 2, 3, 6, 7
        for inst in (0, 1):
            for r0 in (0, 1, 4, 5):
                r = r0 + 2 * inst
                mine = [g for g, rr in tracked if rr == r0]
                extra = [("module.module.embedding.word_embeddings.weight", (0, 50, 100))] if r0 in (0, 1) else []
                extra += [("module.module.decoder.layers.%d.mlp.linear_fc1.layer_norm_weight" % r0, (0, 8, 8))]
                gids = mine + [e[0] for e in extra]
                segs = [(0, n, n)] * len(mine) + [e[1] for e in extra]
                for first, part in ((steps[0], steps[:10]), (steps[10], steps[10:])):
                    data = np.full((len(part), len(gids), len(fields)), np.nan)
                    for t, s in enumerate(part):
                        for j, g in enumerate(mine):
                            own = A[(g, s)] if inst == 0 else B[(g, s)]
                            data[t, j, :4] = [own @ own, G[(g, s)] @ G[(g, s)], M[(g, s)] @ M[(g, s)],
                                              G[(g, s)] @ M[(g, s)]]
                            for i, k in enumerate(lags):
                                if s - k >= steps[0]:
                                    data[t, j, 4 + i] = G[(g, s)] @ G[(g, s - k)]
                        for j in range(len(mine), len(gids)):
                            data[t, j, :2] = [rng.rand() + 1, rng.rand() + 1]
                    np.savez(os.path.join(tmp, "norms_r%03d_s%07d.npz" % (r, first)), steps=np.asarray(part),
                             data=data, names=np.asarray(gids), gids=np.asarray(gids),
                             segs=np.asarray(segs, dtype=np.int64), expert=np.zeros(len(gids), bool),
                             fields=np.asarray(fields), router_gids=np.asarray([], dtype=str),
                             instance=np.int64(inst), num_instances=np.int64(2), lags=np.asarray(lags))
        run = read_run(tmp, pp=2)
    names = run["names"]
    check("tracked = the 4 matrices", names == sorted(g for g, _ in tracked), str(len(names)))
    check("stages", [run["stage"][g] for g, _ in tracked] == [0, 0, 1, 1], str(run["stage"]))
    arr = run["arr"]
    worst = 0.0
    for ti, s in enumerate(steps):
        for j, g in enumerate(names):
            for f, x in (("ab", A[(g, s)] @ B[(g, s)]), ("bb", B[(g, s)] @ B[(g, s)])):
                worst = max(worst, abs(arr[ti, j, FI[f]] - x) / abs(x))
    check("ab = <a, b>, bb = |b|^2", worst < 1e-9, "worst rel %.1e" % worst)
    est = estimate(terms_of(run).sum((0, 1)))
    num = sum(G[(g, s)] @ G[(g, s - 1)] for g in names for s in steps[1:])
    sab = lambda ss: sum(A[(g, s)] @ B[(g, s)] for g in names for s in ss)  # noqa: E731
    sgg = lambda ss: sum(G[(g, s)] @ G[(g, s)] for g in names for s in ss)  # noqa: E731
    sl1 = num / math.sqrt(sab(steps[1:]) * sab(steps[:-1]))
    wl1 = num / math.sqrt(sgg(steps[1:]) * sgg(steps[:-1]))
    gm = sum(G[(g, s)] @ M[(g, s)] for g in names for s in steps)
    mm = sum(M[(g, s)] @ M[(g, s)] for g in names for s in steps)
    cgm = gm / math.sqrt(sab(steps) * mm)
    noise = sum((A[(g, s)] - B[(g, s)]) @ (A[(g, s)] - B[(g, s)]) / 4 for g in names for s in steps)
    for q, x in (("sl1", sl1), ("wl1", wl1), ("cgM", cgm), ("r", noise / sab(steps))):
        check("%s = direct ratio of sums" % q, abs(est[q] - x) < 1e-9 * max(1, abs(x)), "%.6f vs %.6f" % (est[q], x))
    check("river / hill from the model (0.1 / 0.8)", abs(est["river"] - 0.1) < 0.05 and abs(est["hill"] - 0.8) < 0.05,
          "river %.3f hill %.3f" % (est["river"], est["hill"]))
    check("r from the model (0.125 / 1.0)", abs(est["r"] - 0.125) < 0.02, "%.3f" % est["r"])
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=[], help="LABEL:<run>/logs/gradnorms (one per time point)")
    ap.add_argument("--pp", type=int, default=2, help="pipeline stages (stage = rank * pp // world)")
    ap.add_argument("--split", type=int, default=None, help="first layer of stage 1, checked against the ranks")
    ap.add_argument("--group", type=int, default=2, help="jackknife group size in steps")
    ap.add_argument("--csv", default="")
    ap.add_argument("--steps-csv", default="")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--selftest-dir", default="", help="keep the synthetic norm files there (to try the tables)")
    a = ap.parse_args()
    ok = selftest(keep=a.selftest_dir)
    if a.selftest or not ok:
        sys.exit(0 if ok else 1)
    if not a.run:
        ap.error("--run is required")
    runs = []
    for spec in a.run:
        label, path = spec.split(":", 1)
        runs.append((label, read_run(path, a.pp)))
    valid = all([report_checks(lab, run, a.split, sys.stderr) for lab, run in runs])
    res, steprows, meta = analyse(runs, a.group)
    # share closure: model = 1; kinds, stages and layer cells each sum to 1 (per run and block)
    worst = 0.0
    for (lab, blab, cell, slot, stg), (e, _, _, _) in res.items():
        if cell == "model":
            worst = max(worst, abs(e["S_share"] - 1), abs(e["N_share"] - 1))
    for label, run in runs:
        for blab, _ in blocks_of(run["steps"]):
            sums = {"kinds": [0.0, 0.0], "stages": [0.0, 0.0], "layers": [0.0, 0.0]}
            for (lab, b, cell, slot, stg), (e, _, _, _) in res.items():
                if lab != label or b != blab:
                    continue
                grp = ("kinds" if slot == "kind" and stg == "all" else
                       "stages" if cell.startswith("stage") else
                       "layers" if cell.startswith("L") and slot == "all" else None)
                if grp:
                    sums[grp][0] += e["S_share"]
                    sums[grp][1] += e["N_share"]
            for v in sums.values():
                worst = max(worst, abs(v[0] - 1), abs(v[1] - 1))
    share_ok = worst < 1e-6
    sys.stderr.write("share closure (model = 1; kinds, stages, layers sum to 1): max |dev| %.1e  %s\n" % (
        worst, "PASS" if share_ok else "FAIL"))
    valid = valid and share_ok
    out = sys.stdout
    out.write("# 9B step-to-step consistency (norm recorder with cross-step fields)\n\n")
    out.write("Runs: %s. Validation: %s (details on stderr). Estimators: README \"Estimators\".\n\n" % (
        ", ".join("%s = %s" % (lab, p.split(":", 1)[1]) for (lab, _), p in zip(runs, a.run)),
        "PASS" if valid else "FAIL"))
    table1(runs, res, out)
    table2(runs, res, out)
    table3(runs, res, out)
    table4(runs, res, meta, out)
    if a.csv:
        write_csv(a.csv, res)
    if a.steps_csv:
        with open(a.steps_csv, "w") as f:
            w = csv.DictWriter(f, fieldnames=list(steprows[0].keys()))
            w.writeheader()
            for row in steprows:
                w.writerow({k: ("%.6g" % v if isinstance(v, float) else v) for k, v in row.items()})


if __name__ == "__main__":
    main()
