"""Per-layer (depth) profiles of the noise/signal ratio and step-to-step consistency (0.8B, Muon, GBS 512).

    python3 scripts/layer_profiles.py --run <5553596>/logs/gradstat --run <5564347>/logs/gradstat \
        --csv data/layer_blocks.csv --flip-csv data/layer_flip.csv --steps-csv data/layer_steps.csv \
        --readme-md data/layer_readme_tables.md > data/layer_tables.md 2> data/layer_run.log

Login node, numpy only (python3). Input: the full GRADSTAT directories (stats_r*_s*.npz) of the runs; their
steps are merged (lag terms only where the recorder had step t-k: 5564347's first steps have none).
Same estimators as gradstat_consistency.py (README "Estimators"): ratios of sums over the matrices of a cell
and the steps of a block. Cells: decoder layer 0..23 or the MTP layer ("mtp") x slot:
    in  = attention linear_qkv | GDN in_proj      out = attention linear_proj | GDN out_proj
    fc1, fc2 = MLP;  eh = MTP eh_proj (MTP only);  all = the layer's matrices pooled
plus pools: "attn" (the 6 attention layers), "gdn" (the 18 GDN layers), "dec" (24 decoder layers), "model" (101).
Extra columns: S_share / N_share = the cell's share of the whole model's signal energy sum <a,b> and of its
noise energy sum |a-b|^2/4 (same steps).
Statistical error: jackknife of the ratio-of-sums estimator over 10 contiguous groups of the block's steps
(--group 0, default: group = steps // 10, i.e. delete-one for blocks of <= 10 steps; --group g: fixed g). Delete-one
over steps underestimates it: the per-step terms are positively correlated in time (5-step groups give 1.5-2x the
delete-one s.e. in the 50- and 100-step blocks), so the s.e. of the 5- and 10-step blocks may be low by up to ~2x. A cell is flagged unreliable ("?") when
s.e.(r) > max(0.25 r, 0.005), s.e.(lag/cos) > 0.1, or the signal sum S <= 0.
Flip: per step, the signal lag-1 of each cell with 5-step centred smoothing (ratio of the sums over t-2..t+2);
reported: first step >= --flip-from with smoothed sl1 < 0, the linear-interpolated zero crossing before it,
the first step of a run of 10 negative smoothed values (and its interpolated crossing: the README's flip step),
and the first step below -0.5.
--selftest: synthetic check of the jackknife and the cell sums against gradstat_consistency.pooled.
"""
import argparse
import csv
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gradstat_consistency import FIELDS, LAGS, load, pooled  # noqa: E402

SLOTS = ("in", "out", "fc1", "fc2", "eh", "all")
DEFAULT_BLOCKS = "6-10,31-40,61-70,151-200,401-500,901-1000,1901-2000,2301-2400"
TERMS = (["S", "N", "Q"] + ["%s%d" % (c, k) for k in LAGS for c in ("X", "G", "P", "A", "B")]
         + ["GM", "GGm", "MM", "ABm", "Sall", "Nall"])
TI = {t: i for i, t in enumerate(TERMS)}
QTY = ("r", "share", "cosGg", "wl1", "wl2", "wl4", "wl8", "sl1", "sl2", "sl4", "sl8", "cGM", "cgM",
       "river", "hill", "rest", "S_share", "N_share")
SE_QTY = ("r", "wl1", "wl2", "sl1", "sl2", "hill", "river", "cgM", "S_share", "N_share")


def layer_slot(name):
    """-> (layer: int | 'mtp', slot, mixer type 'A'/'G'/'')."""
    m = re.search(r"decoder\.layers\.(\d+)\.", name)
    lay = int(m.group(1)) if m else ("mtp" if (".mtp." in name or name.startswith("mtp.")) else None)
    for key, slot, typ in (("linear_qkv", "in", "A"), ("in_proj", "in", "G"), ("linear_proj", "out", "A"),
                           ("out_proj", "out", "G"), ("linear_fc1", "fc1", ""), ("linear_fc2", "fc2", ""),
                           ("eh_proj", "eh", "")):
        if key in name:
            return lay, slot, typ
    return lay, None, ""


def per_matrix_terms(arr, prev):
    """arr [T, P, F]; prev k -> (gg, ab of step t-k) [T, P]. -> terms [T, P, len(TERMS)-2] with masked entries 0,
    so that sums over any set of matrices and steps reproduce gradstat_consistency.pooled exactly."""
    F = {f: arr[..., i] for i, f in enumerate(FIELDS)}
    z = lambda x, m: np.where(m, x, 0.0)  # noqa: E731
    out = []
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(F["ab"]) & np.isfinite(F["gg"])
        out += [z(F["ab"], ok), z((F["aa"] + F["bb"] - 2 * F["ab"]) / 4, ok), z(F["gg"], ok)]
        for k in LAGS:
            x = F["gg_l%d" % k]
            gp, ap = prev[k]
            m = np.isfinite(x) & np.isfinite(gp) & np.isfinite(ap) & ok
            out += [z(x, m), z(F["gg"], m), z(gp, m), z(F["ab"], m), z(ap, m)]
        m = np.isfinite(F["gm"]) & np.isfinite(F["mm"]) & ok & (F["mm"] > 0)
        out += [z(F["gm"], m), z(F["gg"], m), z(F["mm"], m), z(F["ab"], m)]
    return np.stack(out, -1)


def estimate(s):
    """s [..., len(TERMS)] sums -> dict of arrays."""
    c = lambda n: s[..., TI[n]]  # noqa: E731
    o = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        S, N = c("S"), c("N")
        o["r"] = N / S
        o["share"] = N / (S + N)
        o["cosGg"] = np.sqrt(S / (S + N))
        for k in LAGS:
            X = c("X%d" % k)
            o["wl%d" % k] = X / np.sqrt(c("G%d" % k) * c("P%d" % k))
            o["sl%d" % k] = X / np.sqrt(c("A%d" % k) * c("B%d" % k))
        o["cGM"] = c("GM") / np.sqrt(c("GGm") * c("MM"))
        o["cgM"] = c("GM") / np.sqrt(c("ABm") * c("MM"))
        o["river"] = (o["sl1"] + o["sl2"]) / 2
        o["hill"] = (o["sl2"] - o["sl1"]) / 2
        o["rest"] = 1 - o["sl2"]
        o["S_share"] = S / c("Sall")
        o["N_share"] = N / c("Nall")
    return o


def jackknife(Y, group=1):
    """Y [n, C] per-step sums of a cell in a block -> (estimates, s.e.) dicts (delete-one-group jackknife)."""
    tot = Y.sum(0)
    est = {q: float(v) for q, v in estimate(tot).items()}
    n = Y.shape[0]
    if group > 1:
        ng = n // group
        if ng >= 2:
            Y = np.add.reduceat(Y, np.arange(0, n, group)[:ng + (1 if n % group else 0)], axis=0)
    m = Y.shape[0]
    se = {}
    if m < 2:
        return est, {q: float("nan") for q in est}
    loo = estimate(tot[None, :] - Y)
    for q, v in loo.items():
        v = v[np.isfinite(v)]
        se[q] = float(math.sqrt((m - 1) / m * ((v - v.mean()) ** 2).sum())) if len(v) == m else float("nan")
    return est, se


def unreliable(e, s):
    if not e["S_share"] > 0 or not (e["r"] > 0):
        return True
    if not (s["r"] <= max(0.25 * e["r"], 0.005)):
        return True
    return any(not (s[q] <= 0.1) for q in ("sl1", "sl2", "wl1"))


def smooth_sums(Y, w=5):
    """centred running sums over w steps along axis 0 (edges: shorter windows)."""
    h = w // 2
    cs = np.concatenate([np.zeros((1,) + Y.shape[1:]), np.cumsum(Y, 0)], 0)
    n = Y.shape[0]
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    return cs[hi] - cs[lo]


def flip_steps(steps, sl, start):
    """sl: smoothed signal lag-1 per step. -> first negative step, interpolated crossing, sustained (10), first < -0.5."""
    res = {"first": float("nan"), "cross": float("nan"), "sustained": float("nan"), "cross_sus": float("nan"),
           "half": float("nan")}
    idx = [i for i, s in enumerate(steps) if s >= start and np.isfinite(sl[i])]
    for j, i in enumerate(idx):
        if sl[i] < 0 and np.isnan(res["first"]):
            res["first"] = steps[i]
            if j > 0 and steps[idx[j - 1]] == steps[i] - 1 and sl[idx[j - 1]] >= 0:
                res["cross"] = steps[i] - 1 + sl[idx[j - 1]] / (sl[idx[j - 1]] - sl[i])
        if np.isnan(res["sustained"]) and j + 10 <= len(idx) and all(sl[idx[j + u]] < 0 for u in range(10)) \
                and steps[idx[j + 9]] == steps[i] + 9:
            res["sustained"] = steps[i]
            if j > 0 and steps[idx[j - 1]] == steps[i] - 1 and sl[idx[j - 1]] >= 0:
                res["cross_sus"] = steps[i] - 1 + sl[idx[j - 1]] / (sl[idx[j - 1]] - sl[i])
        if sl[i] < -0.5 and np.isnan(res["half"]):
            res["half"] = steps[i]
    return res


def build(runs):
    """-> steps, names, terms [T, P, C] (incl. Sall, Nall)."""
    allsteps, chunks = [], []
    names0 = None
    for path in runs:
        steps, names, arr = load(path)
        if names0 is None:
            names0 = names
        assert names == names0, "matrix sets differ between runs"
        si = {s: i for i, s in enumerate(steps)}
        prev = {}
        for k in LAGS:
            pa = np.full(arr.shape[:2], np.nan)
            pg = np.full(arr.shape[:2], np.nan)
            for s, i in si.items():
                if s - k in si:
                    pa[i] = arr[si[s - k], :, FIELDS.index("ab")]
                    pg[i] = arr[si[s - k], :, FIELDS.index("gg")]
            prev[k] = (pg, pa)
        chunks.append(per_matrix_terms(arr, prev))
        allsteps += list(steps)
        print("run %s: steps %d-%d (%d), %d matrices" % (path, steps[0], steps[-1], len(steps), len(names)),
              file=sys.stderr)
    assert len(set(allsteps)) == len(allsteps), "overlapping steps between runs"
    T = np.concatenate(chunks, 0)
    order = np.argsort(allsteps)
    T = T[order]
    steps = [allsteps[i] for i in order]
    whole = T.sum(1)  # [T, C-2]
    Sall = np.broadcast_to(whole[:, None, TI["S"]], T.shape[:2])
    Nall = np.broadcast_to(whole[:, None, TI["N"]], T.shape[:2])
    T = np.concatenate([T, Sall[..., None], Nall[..., None]], -1)
    return steps, names0, T


def cells(names):
    """-> ordered list of (row label, type, slot, selection mask)."""
    ls = [layer_slot(n) for n in names]
    typ = {}
    for lay, slot, t in ls:
        if t:
            typ[lay] = t
    lays = sorted({l for l, _, _ in ls if isinstance(l, int)}) + ["mtp"]
    out = []
    for lay in lays:
        for slot in SLOTS:
            sel = np.array([l == lay and (slot == "all" or s == slot) for l, s, _ in ls])
            if sel.any():
                out.append((str(lay), typ.get(lay, ""), slot, sel))
    for lab, t, pred in (("attn", "A", lambda l: isinstance(l, int) and typ.get(l) == "A"),
                         ("gdn", "G", lambda l: isinstance(l, int) and typ.get(l) == "G"),
                         ("dec", "", lambda l: isinstance(l, int)), ("model", "", lambda l: True)):
        for slot in SLOTS:
            sel = np.array([pred(l) and (slot == "all" or s == slot) for l, s, _ in ls])
            if sel.any():
                out.append((lab, t, slot, sel))
    return out, typ


def fmt(x, nd=2, se=None, plus=False):
    if x is None or not np.isfinite(x):
        return ""
    s = ("%." + str(nd) + "f") % x
    if nd == 2 and abs(x) < 1:
        s = s.replace("0.", ".", 1)
    s = s.replace("-", "−")
    if se is not None and np.isfinite(se):
        t = ("%." + str(nd) + "f") % se
        if nd == 2 and se < 1:
            t = t.replace("0.", ".", 1)
        s += "±" + t
    return s


def selftest():
    """synthetic per-matrix stats: the cell sums reproduce pooled(); jackknife s.e. of a ratio ~ the analytic one."""
    rng = np.random.default_rng(0) if hasattr(np.random, "default_rng") else np.random.RandomState(0)
    Tn, P = 40, 6
    a = rng.normal(size=(Tn, P, 50)) + 1.0
    b = rng.normal(size=(Tn, P, 50)) + 1.0
    G = (a + b) / 2
    M = rng.normal(size=(Tn, P, 50))
    arr = np.full((Tn, P, len(FIELDS)), np.nan)
    arr[..., FIELDS.index("aa")] = (a * a).sum(-1)
    arr[..., FIELDS.index("bb")] = (b * b).sum(-1)
    arr[..., FIELDS.index("ab")] = (a * b).sum(-1)
    arr[..., FIELDS.index("gg")] = (G * G).sum(-1)
    arr[..., FIELDS.index("mm")] = (M * M).sum(-1)
    arr[..., FIELDS.index("gm")] = (G * M).sum(-1)
    prev = {}
    for k in LAGS:
        x = np.full((Tn, P), np.nan)
        x[k:] = (G[k:] * G[:-k]).sum(-1)
        arr[..., FIELDS.index("gg_l%d" % k)] = x
        pg = np.full((Tn, P), np.nan)
        pa = np.full((Tn, P), np.nan)
        pg[k:] = arr[:-k, :, FIELDS.index("gg")]
        pa[k:] = arr[:-k, :, FIELDS.index("ab")]
        prev[k] = (pg, pa)
    T = per_matrix_terms(arr, prev)
    whole = T.sum(1)
    T = np.concatenate([T, np.broadcast_to(whole[:, None, [TI["S"]]], T.shape[:2] + (1,)),
                        np.broadcast_to(whole[:, None, [TI["N"]]], T.shape[:2] + (1,))], -1)
    sel = np.array([1, 1, 0, 1, 0, 0], bool)
    ref = pooled(arr[10:30][:, sel], {k: (prev[k][0][10:30][:, sel], prev[k][1][10:30][:, sel]) for k in LAGS})
    est, se = jackknife(T[10:30][:, sel].sum(1))
    bad = [q for q in ("r", "share", "wl1", "wl2", "wl4", "wl8", "sl1", "sl2", "sl4", "sl8", "cGM", "cgM", "hill")
           if abs(est[q] - ref[q]) > 1e-9 * max(1, abs(ref[q]))]
    # jackknife s.e. of r vs the delta-method s.e. of a ratio of sums
    Y = T[10:30][:, sel].sum(1)
    R = Y[:, TI["N"]].sum() / Y[:, TI["S"]].sum()
    e = Y[:, TI["N"]] - R * Y[:, TI["S"]]
    delta = math.sqrt((e ** 2).sum() * len(e) / (len(e) - 1)) / Y[:, TI["S"]].sum()
    Yall = T[10:30].sum(1)
    Yall[:, TI["Sall"]] = T[10:30, 0, TI["Sall"]]
    Yall[:, TI["Nall"]] = T[10:30, 0, TI["Nall"]]
    eall, _ = jackknife(Yall)
    if abs(eall["S_share"] - 1) > 1e-9 or abs(eall["N_share"] - 1) > 1e-9:
        bad.append("share")
    ok = not bad and abs(se["r"] / delta - 1) < 0.1
    print("SELFTEST %s: pooled mismatch %s; jackknife s.e.(r) %.4g vs delta %.4g" % (
        "PASS" if ok else "FAIL", bad or "none", se["r"], delta), file=sys.stderr)
    return ok


def readme_tables(f, res, flips, sm, cl, si, typ):
    """compact tables for README section 8 (values: blocks separated by ' / '; '?' = unreliable)."""
    B4 = ((31, 40), (61, 70), (401, 500), (1901, 2000))
    B3 = B4[1:]
    lays = [str(i) for i in range(24)] + ["mtp", "attn", "gdn", "model"]
    tl = lambda lab: typ.get(int(lab), "") if lab.isdigit() else {"attn": "A", "gdn": "G", "mtp": "MTP"}.get(lab, "")  # noqa

    def v(b, lab, slot, q, nd=2):
        e, s = res[b + (lab, slot)]
        return fmt(e[q], nd) + ("?" if e["flag"] else "")

    def ser(bs, lab, q, nd=2, slot="all"):
        return " / ".join(v(b, lab, slot, q, nd) for b in bs)
    w = lambda x: print(x, file=f)  # noqa: E731
    w("Table 8.1. Per layer, all matrices of the layer pooled. r and the energy shares at steps 31–40 / 61–70 / "
      "401–500 / 1,901–2,000; the cosines and shares of \\|g\\|² at 61–70 / 401–500 / 1,901–2,000. "
      "\"?\" = unreliable cell.\n")
    w("| layer | type | r | whole lag-1 | signal lag-1 | signal lag-2 | river | hill | cos(g,M) | share of \\|g\\|² "
      "| share of noise |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for lab in lays:
        w("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            lab, tl(lab), ser(B4, lab, "r", 3), ser(B3, lab, "wl1"), ser(B3, lab, "sl1"), ser(B3, lab, "sl2"),
            ser(B3, lab, "river"), ser(B3, lab, "hill"), ser(B3, lab, "cgM"), ser(B4, lab, "S_share", 3),
            ser(B4, lab, "N_share", 3)))
    g0, g1 = (401, 500), (1901, 2000)
    w("\nTable 8.2. Noise per matrix kind: r at 1,901–2,000 (in = qkv or GDN in_proj, out = proj or GDN out_proj), "
      "its growth r(1,901–2,000)/r(401–500) at constant LR, and the growth of the layer's noise energy N and "
      "signal energy S (r× = N×/S×).\n")
    w("| layer | type | r in / out / fc1 / fc2 | r× in / out / fc1 / fc2 | r× all | N× / S× all |")
    w("|---|---|---|---|---|---|")
    for lab in lays:
        rr = " / ".join(v(g1, lab, sl, "r", 3) for sl in ("in", "out", "fc1", "fc2"))
        gr = []
        for sl in ("in", "out", "fc1", "fc2", "all"):
            e0, e1 = res[g0 + (lab, sl)][0], res[g1 + (lab, sl)][0]
            gr.append(fmt(e1["r"] / e0["r"]) + ("?" if (e0["flag"] or e1["flag"]) else ""))
        e0, e1 = res[g0 + (lab, "all")][0], res[g1 + (lab, "all")][0]
        w("| %s | %s | %s | %s | %s | %s / %s |" % (lab, tl(lab), rr, " / ".join(gr[:4]), gr[4],
                                                fmt(e1["N_mean"] / e0["N_mean"]), fmt(e1["S_mean"] / e0["S_mean"])))
    w("\nTable 8.3. The flip: zero crossing of the 5-step-smoothed signal lag-1 (interpolated, at the start of the "
      "first run of 10 negative steps), per kind and pooled; smoothed signal lag-1 of the layer at steps 52 / 54 / 56 "
      "/ 58 / 60 / 64.\n")
    w("| layer | type | crossing in / out / fc1 / fc2 | crossing all | signal lag-1, steps 52 / 54 / 56 / 58 / 60 / 64 |")
    w("|---|---|---|---|---|")
    f1 = lambda x: "%.1f" % x if np.isfinite(x) else "–"  # noqa: E731
    span = [52, 54, 56, 58, 60, 64]
    for lab in lays:
        ci = next(i for i, x in enumerate(cl) if x[0] == lab and x[2] == "all")
        sl = estimate(sm[ci, [si[s] for s in span]])["sl1"]
        w("| %s | %s | %s | %s | %s |" % (lab, tl(lab), " / ".join(f1(flips[(lab, s)]["cross_sus"]) for s in
                                                                 ("in", "out", "fc1", "fc2")),
                                          f1(flips[(lab, "all")]["cross_sus"]), " / ".join(fmt(x) for x in sl)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--blocks", default=DEFAULT_BLOCKS)
    ap.add_argument("--group", type=int, default=0, help="jackknife group size (steps); 0 = steps // 10")
    ap.add_argument("--flip-from", type=int, default=21)
    ap.add_argument("--steps-max", type=int, default=400, help="per-step CSV up to this step")
    ap.add_argument("--csv", default="")
    ap.add_argument("--flip-csv", default="")
    ap.add_argument("--steps-csv", default="")
    ap.add_argument("--readme-md", default="", help="compact tables for README section 8")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if not selftest():
        sys.exit(1)
    if a.selftest:
        return
    blocks = [tuple(int(x) for x in b.split("-")) for b in a.blocks.split(",")]
    steps, names, T = build(a.run)
    si = {s: i for i, s in enumerate(steps)}
    cl, typ = cells(names)
    # per-step sums per cell: [ncell, T, C]
    Ys = np.stack([T[:, sel].sum(1) for _, _, _, sel in cl], 0)
    Ys[..., TI["Sall"]] = T[None, :, 0, TI["Sall"]]  # whole-model totals per step, not summed over the cell
    Ys[..., TI["Nall"]] = T[None, :, 0, TI["Nall"]]
    res = {}
    se_ratio = []
    for (b0, b1) in blocks:
        ts = [si[s] for s in range(b0, b1 + 1) if s in si]
        for ci, (lab, t, slot, sel) in enumerate(cl):
            g = a.group if a.group > 0 else max(1, len(ts) // 10)
            e, s = jackknife(Ys[ci, ts], g)
            e["nmat"], e["nsteps"] = int(sel.sum()), len(ts)
            e["S_mean"] = float(Ys[ci, ts, TI["S"]].mean())  # per-step signal / noise energy (absolute)
            e["N_mean"] = float(Ys[ci, ts, TI["N"]].mean())
            e["flag"] = unreliable(e, s)
            res[(b0, b1, lab, slot)] = (e, s)
            if len(ts) >= 50:
                _, s1 = jackknife(Ys[ci, ts], 1)
                _, s5 = jackknife(Ys[ci, ts], 5)
                for q in ("r", "sl1", "wl1"):
                    if s1[q] > 0 and np.isfinite(s[q]) and np.isfinite(s5[q]):
                        se_ratio.append((q, s5[q] / s1[q], s[q] / s1[q]))
    if se_ratio:
        for q in ("r", "sl1", "wl1"):
            v = np.array([x[1:] for x in se_ratio if x[0] == q])
            print("blocks >= 50 steps, s.e. / delete-one s.e., %s: 5-step groups median %.2f (90%% %.2f); used "
                  "(10 groups) median %.2f (90%% %.2f)" % (q, np.median(v[:, 0]), np.percentile(v[:, 0], 90),
                                                          np.median(v[:, 1]), np.percentile(v[:, 1], 90)),
                  file=sys.stderr)
    # cross-check against gradstat_consistency's per-kind pools (model rows)
    chk = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "gradstat_blocks.csv")
    if os.path.exists(chk):
        mx = 0.0
        kmap = {"attn_qkv": ("attn", "in"), "attn_proj": ("attn", "out"), "gdn_in": ("gdn", "in"),
                "gdn_out": ("gdn", "out"), "all": ("model", "all")}
        n = 0
        with open(chk) as f:
            for row in csv.DictReader(f):
                key = (int(row["first"]), int(row["last"]))
                if row["label"] not in ("gbs512", "gbs512-2400") or key not in blocks or row["kind"] not in kmap:
                    continue
                e, _ = res[key + kmap[row["kind"]]]
                for q in ("r", "wl1", "sl1", "sl2", "cgM"):
                    x = float(row[q])
                    if np.isfinite(x):
                        mx = max(mx, abs(e[q] - x) / max(1e-3, abs(x)))
                        n += 1
        print("cross-check vs gradstat_blocks.csv (%d values): max rel diff %.2e" % (n, mx), file=sys.stderr)
    # flips per cell from the per-step smoothed signal lag-1
    sm = smooth_sums(Ys.transpose(1, 0, 2), 5).transpose(1, 0, 2)  # [ncell, T, C]
    # runs are separate in the smoothing only where steps are contiguous; steps 1..2000 here
    first_run = [i for i, s in enumerate(steps) if s <= 2000]
    flips = {}
    per_step_rows = []
    for ci, (lab, t, slot, sel) in enumerate(cl):
        raw = estimate(Ys[ci])
        smo = estimate(sm[ci])
        sl = smo["sl1"][first_run]
        flips[(lab, slot)] = dict(flip_steps([steps[i] for i in first_run], sl, a.flip_from),
                                  first_raw=flip_steps([steps[i] for i in first_run], raw["sl1"][first_run],
                                                       a.flip_from)["first"],
                                  first_wl=flip_steps([steps[i] for i in first_run], smo["wl1"][first_run],
                                                      a.flip_from)["first"])
        for i, s in enumerate(steps):
            if s <= a.steps_max:
                per_step_rows.append([lab, t, slot, s] + ["%.5g" % raw[q][i] for q in ("r", "wl1", "sl1", "sl2", "cgM")]
                                     + ["%.5g" % smo[q][i] for q in ("r", "wl1", "sl1", "sl2")])
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["first", "last", "row", "type", "slot", "nmat", "steps", "unreliable"] + list(QTY)
                       + ["se_" + q for q in SE_QTY] + ["S_mean", "N_mean"])
            for (b0, b1, lab, slot), (e, s) in res.items():
                t = next(x[1] for x in cl if x[0] == lab and x[2] == slot)
                w.writerow([b0, b1, lab, t, slot, e["nmat"], e["nsteps"], int(e["flag"])]
                           + ["%.5g" % e[q] for q in QTY] + ["%.3g" % s[q] for q in SE_QTY]
                           + ["%.5g" % e["S_mean"], "%.5g" % e["N_mean"]])
    if a.flip_csv:
        with open(a.flip_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "slot", "first_neg_s5", "cross_s5", "sustained10_s5", "cross_sustained_s5",
                        "below_m0.5_s5", "first_neg_raw", "first_neg_whole_s5"])
            for (lab, slot), v in flips.items():
                w.writerow([lab, slot] + ["%.4g" % v[k] for k in ("first", "cross", "sustained", "cross_sus", "half",
                                                                  "first_raw", "first_wl")])
    if a.steps_csv:
        with open(a.steps_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row", "type", "slot", "step", "r", "wl1", "sl1", "sl2", "cgM", "r_s5", "wl1_s5", "sl1_s5",
                        "sl2_s5"])
            w.writerows(per_step_rows)
    if a.readme_md:
        with open(a.readme_md, "w") as f:
            readme_tables(f, res, flips, sm, cl, si, typ)
    # ---------------- markdown ----------------
    rows = [lab for lab in dict.fromkeys(x[0] for x in cl)]
    slots_of = {}
    for lab, t, slot, _ in cl:
        slots_of.setdefault(lab, []).append(slot)
    tlab = lambda lab: typ.get(int(lab), "") if lab.isdigit() else {"attn": "A", "gdn": "G", "mtp": "A+MTP"}.get(lab, "")  # noqa
    print("# Per-layer profiles, 0.8B Muon GBS 512 (5553596 steps 1–2,000, 5564347 2,001–2,400)\n")
    print("Generated by `scripts/layer_profiles.py`. Rows: decoder layers 0–23 (type A = attention, G = GDN), the MTP "
          "layer, and pools (attn = the 6 attention layers, gdn = the 18 GDN layers, dec = all decoder layers, "
          "model = all 101 matrices). Slots: in = linear_qkv / in_proj, out = linear_proj / out_proj, fc1, fc2, "
          "eh = MTP eh_proj, all = the row's matrices pooled. Values ± jackknife s.e. over 10 contiguous groups "
          "of the block's steps (delete-one for ≤ 10-step blocks, which may then be low by up to ~2x: per-step terms "
          "are correlated in time); group option %d; \"?\" = unreliable cell (s.e.(r) > max(0.25 r, 0.005), s.e. of a lag cosine > 0.1, or signal sum ≤ 0). "
          "S share / N share = the cell's share of the whole model's signal / noise energy.\n" % a.group)
    for (b0, b1) in blocks:
        print("\n## Steps %d–%d\n" % (b0, b1))
        print("### Rows pooled over their matrices (slot all)\n")
        print("| row | type | r | noise share | whole lag 1 / 2 | signal lag 1 / 2 | river / hill / rest (\\|g\\|²) "
              "| cos(G,M) / cos(g,M) | S share | N share |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for lab in rows:
            e, s = res[(b0, b1, lab, "all")]
            q = " ?" if e["flag"] else ""
            print("| %s%s | %s | %s | %s | %s / %s | %s / %s | %s / %s / %s | %s / %s | %s | %s |" % (
                lab, q, tlab(lab), fmt(e["r"], 3, s["r"]), fmt(e["share"]), fmt(e["wl1"], 2, s["wl1"]), fmt(e["wl2"]),
                fmt(e["sl1"], 2, s["sl1"]), fmt(e["sl2"], 2, s["sl2"]), fmt(e["river"]), fmt(e["hill"], 2, s["hill"]),
                fmt(e["rest"]), fmt(e["cGM"]), fmt(e["cgM"]), fmt(e["S_share"], 3), fmt(e["N_share"], 3)))
        for q, title, nd in (("r", "noise/signal r", 3), ("wl1", "whole lag-1", 2), ("sl1", "signal lag-1", 2),
                             ("sl2", "signal lag-2", 2), ("hill", "hill share of |g|²", 2),
                             ("river", "river share of |g|²", 2), ("rest", "rest share of |g|²", 2),
                             ("cgM", "cos(g, M)", 2), ("S_share", "share of the model's signal energy", 3),
                             ("N_share", "share of the model's noise energy", 3)):
            print("\n### Per slot: %s\n" % title)
            print("| row | type | " + " | ".join(SLOTS) + " |")
            print("|---" * (len(SLOTS) + 2) + "|")
            for lab in rows:
                cells_ = []
                for slot in SLOTS:
                    if (b0, b1, lab, slot) not in res:
                        cells_.append("")
                        continue
                    e, s = res[(b0, b1, lab, slot)]
                    withse = q in SE_QTY
                    cells_.append(fmt(e[q], nd, s[q] if withse else None) + (" ?" if e["flag"] else ""))
                print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(cells_)))
    # growth of r 401-500 -> 1901-2000
    g0, g1 = (401, 500), (1901, 2000)
    if all(any(k[:2] == g for k in res) for g in (g0, g1)):
        print("\n## Growth of r from steps 401–500 to 1901–2000 (ratio ± s.e.; constant LR 3e-4)\n")
        print("| row | type | " + " | ".join(SLOTS) + " |")
        print("|---" * (len(SLOTS) + 2) + "|")
        for lab in rows:
            cells_ = []
            for slot in SLOTS:
                if (g0[0], g0[1], lab, slot) not in res:
                    cells_.append("")
                    continue
                e0, s0 = res[g0 + (lab, slot)]
                e1, s1 = res[g1 + (lab, slot)]
                ratio = e1["r"] / e0["r"]
                rse = ratio * math.sqrt((s0["r"] / e0["r"]) ** 2 + (s1["r"] / e1["r"]) ** 2)
                cells_.append(fmt(ratio, 2, rse) + (" ?" if (e0["flag"] or e1["flag"]) else ""))
            print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(cells_)))
        print("\n## The same growth split into noise energy N and signal energy S (per-step means; N× / S×, "
              "r× = N× / S×)\n")
        print("| row | type | " + " | ".join(SLOTS) + " |")
        print("|---" * (len(SLOTS) + 2) + "|")
        for lab in rows:
            cells_ = []
            for slot in SLOTS:
                if (g0[0], g0[1], lab, slot) not in res:
                    cells_.append("")
                    continue
                e0, e1 = res[g0 + (lab, slot)][0], res[g1 + (lab, slot)][0]
                cells_.append("%s / %s" % (fmt(e1["N_mean"] / e0["N_mean"]), fmt(e1["S_mean"] / e0["S_mean"])))
            print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(cells_)))
    print("\n## Flip of the signal lag-1 (5-step centred smoothing; search from step %d, steps ≤ 2,000)\n" % a.flip_from)
    print("Per cell: first step with smoothed sl1 < 0 (interpolated zero crossing) / first of 10 negative steps "
          "(its interpolated crossing) / first step < −0.5; [raw per-step first negative; whole lag-1 smoothed first "
          "negative].\n")
    print("| row | type | " + " | ".join(SLOTS) + " |")
    print("|---" * (len(SLOTS) + 2) + "|")
    fs = lambda x: "%d" % x if np.isfinite(x) else "–"  # noqa: E731
    for lab in rows:
        cells_ = []
        for slot in SLOTS:
            v = flips.get((lab, slot))
            if v is None:
                cells_.append("")
                continue
            f1 = lambda x: "%.1f" % x if np.isfinite(x) else "–"  # noqa: E731
            cells_.append("%s (%s) / %s (%s) / %s [%s; %s]" % (fs(v["first"]), f1(v["cross"]), fs(v["sustained"]),
                          f1(v["cross_sus"]), fs(v["half"]), fs(v["first_raw"]), fs(v["first_wl"])))
        print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(cells_)))
    # per-step smoothed sl1 around the flip, rows pooled
    span = [s for s in range(44, 71, 2) if s in si]
    print("\n## Smoothed signal lag-1 per step around the flip (rows pooled)\n")
    print("| row | type | " + " | ".join(str(s) for s in span) + " |")
    print("|---" * (len(span) + 2) + "|")
    for ci, (lab, t, slot, sel) in enumerate(cl):
        if slot != "all":
            continue
        smo = estimate(sm[ci, [si[s] for s in span]])
        print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(fmt(x) for x in smo["sl1"])))
    span2 = [s for s in range(100, 241, 10) if s in si]
    print("\n## Smoothed signal lag-1 per step, steps 100–240 (rows pooled; the MTP flip)\n")
    print("| row | type | " + " | ".join(str(s) for s in span2) + " |")
    print("|---" * (len(span2) + 2) + "|")
    for ci, (lab, t, slot, sel) in enumerate(cl):
        if slot != "all":
            continue
        smo = estimate(sm[ci, [si[s] for s in span2]])
        print("| %s | %s | %s |" % (lab, tlab(lab), " | ".join(fmt(x) for x in smo["sl1"])))


if __name__ == "__main__":
    main()
