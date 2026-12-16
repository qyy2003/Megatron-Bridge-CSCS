"""Summarize peer_bench.py output (standard library only, login node):

    python3 summarize_peer.py <raw dir> <out dir> [--ref <basis_bench raw dir>]

Reads curves_e*_p*.csv, basis_e*_p*.csv, energy_e*_p*.csv of peer_bench.py and writes <out>/tables.md, codec.csv,
basis.csv. --ref: basis_bench.py's output on the same windows and matrices (data/raw for the full run, data/smoke
for the smoke); `cur` and `oracle` must reproduce it (curves and basis rows bit for bit, energy shares to rounding).
Pooling as summarize_basis.py: e_O with the update scale s^2 = max(m, n); bits per value = sum of bits / sum of
values; Frobenius, overlaps, diagonal energies as unweighted ratios of sums; energy shares = mean over part-steps
(and over both coded datacenters). The protocol records proto*@A (A first) and proto*@B (B first) are pooled into
proto* (= the mean over the two orders); both orders are also shown alone. Groups: each window, "late" = 494 + 1004,
"all".
"""

import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
from summarize import bits_at  # noqa: E402  (log-interpolated; "~" extrapolated, "<=" floor, n.r.)

NB = 8
CUM = ("1", "1%", "2%", "5%", "10%", "25%", "50%", "100%")
LATE = (494, 1004)
TARGETS = (0.5, 0.75, 1.0)
STEP_ALPHAS = ("0.353553", "1.41421")
CODEC_ORDER = ("cur", "peer", "peer-dec", "peer-dec-ct", "proto", "proto-dec", "proto-dec-ct", "oracle")
NEW = ("peer", "peer-dec", "peer-dec-ct", "proto", "proto-dec", "proto-dec-ct")
SUMS = ("bits", "values", "eO2", "O2", "dn2", "parts")
CURVE_NUM = ("parts", "values", "bits", "eO2", "O2", "dn2", "eG2", "G2", "gn2")


def rows_of(pattern):
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            out.extend(csv.DictReader(fh))
    return out


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def groups(w):
    return [str(w)] + (["late"] if w in LATE else []) + ["all"]


def pooled(cand):
    return cand.split("@")[0]


def basis_order(c):
    base, _, al = c.partition(":")
    rank = {"cur": 0, "peer": 1, "peer-dec": 2, "peer-dec-ct": 3, "oracle": 9}.get(base, 5)
    return (rank, fl(al) if al else 0.0)


def ms(d, better=None):
    """mean +- sd (n better / n) of a list of paired differences; better(x) -> bool."""
    d = [x for x in d if x == x]
    if len(d) < 2:
        return "" if not d else f"{d[0]:+.3f} (n=1)"
    s = f"{statistics.mean(d):+.3f} +- {statistics.stdev(d):.3f}"
    return s + (f" ({sum(better(x) for x in d)}/{len(d)})" if better else f" (n={len(d)})")


def regression(raw, ref, md):
    """cur / oracle of peer_bench against basis_bench (same windows, same matrices)."""
    md.append("\n## P.0 Regression: `cur` and `oracle` rerun in this job against basis_bench.py\n")
    md.append(f"Reference: `{ref}`. Curves matched by (window, step, kind, candidate, alpha), basis rows by (window, step, part, "
              "candidate), energy shares by (window, step, candidate, X).\n")
    md.append("| candidate | curve keys matched / ours / ref | max rel. diff (9 curve fields) | basis rows matched / ours | rows identical "
              "| max rel. diff (basis fields) | energy keys | max abs diff of energy shares |")
    md.append("|---|---|---:|---|---:|---:|---:|---:|")
    ours_c = defaultdict(dict)
    for r in rows_of(os.path.join(raw, "curves_e*_p*.csv")):
        ours_c[r["cand"]][(r["eval0"], r["t"], r["kind"], r["alpha"])] = r
    ref_c = defaultdict(dict)
    for r in rows_of(os.path.join(ref, "curves_e*_p*.csv")):
        ref_c[r["cand"]][(r["eval0"], r["t"], r["kind"], r["alpha"])] = r
    ours_b = defaultdict(dict)
    for r in rows_of(os.path.join(raw, "basis_e*_p*.csv")):
        ours_b[r["cand"]][(r["eval0"], r["t"], r["name"])] = r
    ref_b = defaultdict(dict)
    bfields = None
    for r in rows_of(os.path.join(ref, "basis_e*_p*.csv")):
        ref_b[r["cand"]][(r["eval0"], r["t"], r["name"])] = r
        bfields = bfields or list(r.keys())
    ours_e, ref_e = {}, {}
    for src, dst in ((raw, ours_e), (ref, ref_e)):
        for r in rows_of(os.path.join(src, "energy_e*_p*.csv")):
            n = fl(r["parts"])
            dst[(r["eval0"], r["t"], r["cand"], r["X"])] = [fl(r[f"e{i // NB}{i % NB}"]) / n for i in range(NB * NB)]
    windows_ours = sorted({k[0] for c in ("cur", "oracle") for k in ours_c[c]}, key=int)
    worst_all = 0.0
    for cd in ("cur", "oracle"):
        mc, dc = 0, 0.0
        for k, r in ours_c[cd].items():
            b = ref_c[cd].get(k)
            if b is None:
                continue
            mc += 1
            for f in CURVE_NUM:
                x, y = fl(r[f]), fl(b[f])
                dc = max(dc, abs(x - y) / max(abs(y), 1e-30))
        mb, same, db = 0, 0, 0.0
        for k, r in ours_b[cd].items():
            b = ref_b[cd].get(k)
            if b is None:
                continue
            mb += 1
            same += all(r[f] == b[f] for f in bfields)
            for f in bfields:
                x, y = fl(r[f]), fl(b[f])
                if x == x and y == y and x != y:
                    db = max(db, abs(x - y) / max(abs(y), 1e-30))
        me, de = 0, 0.0
        for k, v in ours_e.items():
            if k[2] != cd or k not in ref_e:
                continue
            me += 1
            de = max(de, max(abs(x - y) for x, y in zip(v, ref_e[k])))
        nref = sum(1 for k in ref_c[cd] if k[0] in windows_ours)
        md.append(f"| {cd} | {mc} / {len(ours_c[cd])} / {nref} | {dc:.1e} | {mb} / {len(ours_b[cd])} | {same} | {db:.1e} | {me} | {de:.1e} |")
        worst_all = max(worst_all, dc, db)
    md.append(f"\nWindows compared: {', '.join(windows_ours)}. Worst relative difference in curves and basis rows: **{worst_all:.1e}**.\n")
    return worst_all


def main():
    args = sys.argv[1:]
    raw, out = args[0], args[1]
    ref = args[args.index("--ref") + 1] if "--ref" in args else None
    os.makedirs(out, exist_ok=True)
    md = ["# Basis from the other datacenter's message (generated by summarize_peer.py)\n",
          "Records: `cur` / `oracle` / `peer` / `peer-dec` / `peer-dec-ct` = both messages coded in that kind of basis "
          "(peer*: each message in the basis built from the OTHER datacenter's message: exact c_t G_Y, or Y's `cur`-decoded "
          "message at the same alpha times c_{t-1} or c_t); `proto*` = the sequential protocol: the first message in `cur`, the "
          "second in the peer / peer-dec(-ct) basis built from the first, pooled over the two orders (A first, B first). "
          "Bits = per value of one message (mean over the pair); e_O from the decoded average (G_hat_A + G_hat_B) / 2.\n"]

    # ---------------- codec curves ----------------
    curves = rows_of(os.path.join(raw, "curves_e*_p*.csv"))
    if not curves:  # a wrong path (e.g. run from another directory) used to write an empty summary and exit 0
        sys.exit(f"summarize_peer.py: no curves_e*_p*.csv rows under {raw!r} (run from the analysis folder?)")
    pool = defaultdict(lambda: [0.0] * 6)
    step = defaultdict(lambda: [0.0] * 6)
    windows, seen = set(), set()
    for r in curves:
        w = int(r["eval0"])
        windows.add(w)
        for cd in {r["cand"], pooled(r["cand"])}:
            seen.add(cd)
            for g in groups(w):
                a = pool[(g, cd, r["alpha"])]
                for i, f in enumerate(SUMS):
                    a[i] += fl(r[f])
            a = step[(w, int(r["t"]), cd, r["alpha"])]
            for i, f in enumerate(SUMS):
                a[i] += fl(r[f])
    windows = sorted(windows)
    gl = [str(w) for w in windows] + (["late"] if sum(w in LATE for w in windows) > 1 else []) + ["all"]
    cands = [c for c in CODEC_ORDER if c in seen]
    orders = sorted(c for c in seen if "@" in c)
    alphas = sorted({r["alpha"] for r in curves}, key=float)
    pts = defaultdict(list)
    with open(os.path.join(out, "codec.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["group", "cand", "alpha", "bits_per_value", "eO_over_dnoise", "eO_over_O", "dnoise_over_O", "parts"])
        for (g, cd, al), a in sorted(pool.items()):
            bits, ratio = a[0] / a[1], math.sqrt(a[2] / a[4])
            pts[(g, cd)].append((fl(al), bits, ratio))
            wr.writerow([g, cd, al, f"{bits:.4f}", f"{ratio:.4f}", f"{math.sqrt(a[2] / a[3]):.4f}", f"{math.sqrt(a[4] / a[3]):.4f}",
                         int(a[5])])

    def b_at(g, cd, q):
        b, flag = bits_at(pts.get((g, cd), []), q)
        return (None, "n.r.") if b is None else (b, flag)

    md.append("## P.3 Codec: bits per value at e_O = q x d_noise and bits / (e_O / d_noise) per alpha\n")
    md.append("Interpolation as the bench's summarize.py ('~' extrapolated below the finest step, '<=' floor, n.r. not reached).\n")
    for g in gl:
        anyp = next((a for (gg, _, _), a in pool.items() if gg == g), None)
        if anyp is None:
            continue
        md.append(f"\n**Window {g}** (d_noise = {math.sqrt(anyp[4] / anyp[3]):.3f} of |O|)\n")
        md.append("| record | " + " | ".join(f"bits at {q} x" for q in TARGETS) + " | " + " | ".join(f"a={fl(al):.3g}" for al in alphas) + " |")
        md.append("|---|" + "---:|" * (len(TARGETS) + len(alphas)))
        for cd in cands + orders:
            if (g, cd) not in pts:
                continue
            cells = []
            for q in TARGETS:
                b, flag = b_at(g, cd, q)
                cells.append("n.r." if b is None else f"{flag}{b:.3f}")
            for al in alphas:
                a = pool.get((g, cd, al))
                cells.append("" if a is None else f"{a[0] / a[1]:.3f} / {math.sqrt(a[2] / a[4]):.3f}")
            md.append(f"| {cd} | " + " | ".join(cells) + " |")

    # ---------------- per-step paired differences ----------------
    steps_w = sorted({(w, t) for (w, t, _, _) in step})

    def per_step(w, t, cd):
        o = {}
        for al in STEP_ALPHAS:
            a = step.get((w, t, cd, al))
            if a:
                o[("bits", al)] = a[0] / a[1]
                o[("ratio", al)] = math.sqrt(a[2] / a[4])
        p = [(fl(al), a[0] / a[1], math.sqrt(a[2] / a[4])) for (ww, tt, c2, al), a in step.items() if ww == w and tt == t and c2 == cd]
        for q, key in ((0.75, "b75"), (0.5, "b50")):
            b, flag = bits_at(p, q)
            o[key] = b if (b is not None and flag == "") else float("nan")
        return o

    md.append("\n## P.4 Scatter between eval steps: paired differences (per step, pooled over its parts)\n")
    md.append("Mean over the group's steps +- sd of the paired difference, (steps better / steps). 'share of oracle' = "
              "(cur - X) / (cur - oracle) at 0.75 x per step: the part of the oracle basis's saving that X recovers. "
              "0.5 x only on steps where both values are interpolated (not extrapolated).\n")
    labels = ["bits at 0.75 x: X - cur", "X - oracle", "share of oracle (0.75 x)", "bits at 0.5 x: X - cur",
              "bits a=0.354: X - cur", "bits a=1.414: X - cur", "e_O/d_n a=0.354: X - cur", "e_O/d_n a=1.414: X - cur"]
    md.append("Empty cells at 0.75 x / 0.5 x: the target is not reached on the step by the alpha grid (window 104: d_noise is "
              "0.31 |O| and even alpha 0.354 gives e_O/d_noise 0.85 for cur), so there only the equal-alpha columns compare.\n")
    for grp, wl in (("late (494, 1004: 8 steps)", LATE), ("104 (4 steps)", (104,))):
        sel = [(w, t) for (w, t) in steps_w if w in wl]
        if not sel:
            continue
        md.append(f"\n**{grp}**\n")
        md.append("| record | " + " | ".join(labels) + " |")
        md.append("|---|" + "---|" * len(labels))
        base = {wt: per_step(*wt, "cur") for wt in sel}
        orc = {wt: per_step(*wt, "oracle") for wt in sel}
        for cd in [c for c in cands if c != "cur"]:
            x = {wt: per_step(*wt, cd) for wt in sel}
            share = []
            for wt in sel:
                gap = base[wt]["b75"] - orc[wt]["b75"]
                share.append((base[wt]["b75"] - x[wt]["b75"]) / gap if gap == gap and abs(gap) > 1e-9 else float("nan"))
            cells = [ms([x[wt]["b75"] - base[wt]["b75"] for wt in sel], lambda v: v < 0),
                     ms([x[wt]["b75"] - orc[wt]["b75"] for wt in sel], lambda v: v < 0),
                     ms(share),
                     ms([x[wt]["b50"] - base[wt]["b50"] for wt in sel], lambda v: v < 0)]
            for al in STEP_ALPHAS:
                cells.append(ms([x[wt].get(("bits", al), float("nan")) - base[wt].get(("bits", al), float("nan")) for wt in sel],
                                lambda v: v < 0))
            for al in STEP_ALPHAS:
                cells.append(ms([x[wt].get(("ratio", al), float("nan")) - base[wt].get(("ratio", al), float("nan")) for wt in sel],
                                lambda v: v < 0))
            md.append(f"| {cd} | " + " | ".join(cells) + " |")
        own = [base[wt]["b75"] for wt in sel]
        own = [v for v in own if v == v]
        md.append(f"\n`cur` itself at 0.75 x: mean {statistics.mean(own):.3f}, sd over steps {statistics.stdev(own):.3f}." if len(own) > 1 else "")
        md.append("Per step, bits at 0.75 x (cur / proto-dec / oracle): " + "; ".join(
            f"{w}/{t}: " + " / ".join("n.r." if v != v else f"{v:.3f}" for v in (base[(w, t)]['b75'], per_step(w, t, 'proto-dec')['b75'],
                                                                                    orc[(w, t)]['b75'])) for (w, t) in sel) + "\n")

    # ---------------- protocol net result ----------------
    md.append("\n## P.5 The protocol's net result (first message in `cur`, second in the peer-dec basis), at equal total update error\n")
    md.append("Bits per value averaged over the pair; e_O of the decoded average. Saving = cur - X; share = saving / (cur - oracle). "
              "n.r. = the target is outside the alpha grid's range (window 104: compare at equal alpha, P.3 and P.4).\n")
    md.append("| window | record | bits at 0.75 x | saving | share of oracle | bits at 0.5 x | saving | share of oracle |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for g in gl:
        for cd in [c for c in ("cur", "proto-dec", "proto-dec@A", "proto-dec@B", "proto-dec-ct", "proto", "peer-dec", "peer", "oracle")
                   if (g, c) in pts]:
            cells = []
            for q in (0.75, 0.5):
                b, flag = b_at(g, cd, q)
                bc, _ = b_at(g, "cur", q)
                bo, _ = b_at(g, "oracle", q)
                if b is None:
                    cells += ["n.r.", "", ""]
                    continue
                sav = "" if bc is None else f"{bc - b:+.3f}"
                sh = "" if (bc is None or bo is None or abs(bc - bo) < 1e-9) else f"{(bc - b) / (bc - bo):.2f}"
                cells += [f"{flag}{b:.3f}", sav, sh]
            md.append(f"| {g} | {cd} | " + " | ".join(cells) + " |")

    # ---------------- c_{t-1} against c_t (window 104 only: c = 1 elsewhere) ----------------
    ct_steps = [(w, t) for (w, t) in steps_w if any((w, t, "peer-dec-ct", al) in step for al in alphas)]
    if ct_steps:
        md.append("\n## P.6 Clip factor in the peer-dec basis: c_{t-1} (realisable) against c_t, paired per step\n")
        md.append("| pair | bits at 0.75 x: (c_t) - (c_{t-1}) | bits a=0.354 | e_O/d_n a=0.354 | bits a=1.414 | e_O/d_n a=1.414 |")
        md.append("|---|---|---|---|---|---|")
        for a_, b_ in (("peer-dec", "peer-dec-ct"), ("proto-dec", "proto-dec-ct")):
            x = {wt: per_step(*wt, a_) for wt in ct_steps}
            y = {wt: per_step(*wt, b_) for wt in ct_steps}
            cells = [ms([y[wt]["b75"] - x[wt]["b75"] for wt in ct_steps])]
            for al in STEP_ALPHAS:
                for k in ("bits", "ratio"):
                    cells.append(ms([y[wt].get((k, al), float("nan")) - x[wt].get((k, al), float("nan")) for wt in ct_steps]))
            md.append(f"| {b_} - {a_} | " + " | ".join(cells) + " |")
        md.append("")

    # ---------------- basis rows: Frobenius, basis quality, zero-rate prediction ----------------
    brows = rows_of(os.path.join(raw, "basis_e*_p*.csv"))
    S = defaultdict(lambda: defaultdict(float))
    for r in brows:
        w = int(r["eval0"])
        s2 = fl(r["s2"])
        for g in groups(w):
            a = S[(g, r["cand"])]
            for f in ("N2", "err2", "dot", "hat2"):
                a[f] += fl(r[f])
            a["O2s"] += s2 * fl(r["O2"])
            a["dn2s"] += s2 * fl(r["dn2"])
            a["ep2s"] += s2 * fl(r["epred2"])
            a["n"] += 1
            for b in range(NB):
                for p in ("ovU", "ovV", "dim", "diag", "own"):
                    a[f"{p}{b}"] += fl(r[f"{p}{b}"])
    erows = rows_of(os.path.join(raw, "energy_e*_p*.csv"))
    E = defaultdict(lambda: [0.0] * (1 + NB * NB))
    for r in erows:
        for g in groups(int(r["eval0"])):
            a = E[(g, r["cand"], r["X"])]
            a[0] += fl(r["parts"])
            for i in range(NB * NB):
                a[1 + i] += fl(r[f"e{i // NB}{i % NB}"])

    def same_bin(g, cd, X):
        a = E.get((g, cd, X))
        return float("nan") if not a or not a[0] else sum(a[1 + b * NB + b] for b in range(NB)) / a[0]

    bc = sorted({c for (_, c) in S}, key=basis_order)
    if brows:
        md.append("\n## P.1 Frobenius accuracy of N_hat and zero-rate prediction of the update\n")
        md.append("Cells: |N_hat - N| / |N| ; cos(N_hat, N) ; |NS(N_hat) - O| / d_noise (s^2-pooled). peer-dec:<alpha> = the basis from "
                  "the other datacenter's message decoded at that alpha. Pooled over both coded datacenters.\n")
        md.append("| basis | " + " | ".join(gl) + " |")
        md.append("|---|" + "---|" * len(gl))
        for cd in bc:
            cells = []
            for g in gl:
                a = S.get((g, cd))
                if not a or not a["N2"]:
                    cells.append("")
                    continue
                cells.append(f"{math.sqrt(a['err2'] / a['N2']):.3f} ; {a['dot'] / math.sqrt(a['hat2'] * a['N2']):+.3f} ; "
                             f"{math.sqrt(a['ep2s'] / a['dn2s']):.2f}")
            md.append(f"| {cd} | " + " | ".join(cells) + " |")
        md.append("\n## P.2 Basis quality against N's own SVD\n")
        md.append("Subspace overlaps |U_r(N_hat)^T U_r(N)|_F^2 / r (and V) at r = rank 1, 1%, 10%, 50% of m; diagonal share "
                  "sum_{i<r} (u_i^T N v_i)^2 / |N|^2 at r = 1%, 10%, 50% (oracle = N's own); same-bin share sum_b E[b, b] of N and of "
                  "the noise d = (G_A - G_B) / 2 (energy whose rank bin is unchanged between N's and N_hat's basis).\n")
        sel_b = (0, 1, 4, 6)
        hdr = ([f"ovU r={CUM[b]}" for b in sel_b] + [f"ovV r={CUM[b]}" for b in sel_b] + [f"diag r={CUM[b]}" for b in (1, 4, 6)]
               + ["same bin N", "same bin d"])
        for g in gl:
            if not any(gg == g for (gg, _) in S):
                continue
            md.append(f"\n**Window {g}**\n")
            md.append("| basis | " + " | ".join(hdr) + " |")
            md.append("|---|" + "---:|" * len(hdr))
            for cd in bc:
                a = S.get((g, cd))
                if not a:
                    continue
                cells = ([f"{a[f'ovU{b}'] / a[f'dim{b}']:.3f}" for b in sel_b] + [f"{a[f'ovV{b}'] / a[f'dim{b}']:.3f}" for b in sel_b]
                         + [f"{a[f'diag{b}'] / a['N2']:.3f}" for b in (1, 4, 6)]
                         + [f"{same_bin(g, cd, 'N'):.3f}", f"{same_bin(g, cd, 'd'):.3f}"])
                md.append(f"| {cd} | " + " | ".join(cells) + " |")
        with open(os.path.join(out, "basis.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["group", "basis", "rows", "relerr", "cos", "epred_over_dnoise", "same_bin_N", "same_bin_d"]
                        + [f"ovU_{c}" for c in CUM] + [f"ovV_{c}" for c in CUM] + [f"diag_{c}" for c in CUM])
            for g in gl:
                for cd in bc:
                    a = S.get((g, cd))
                    if not a or not a["N2"]:
                        continue
                    wr.writerow([g, cd, int(a["n"]), f"{math.sqrt(a['err2'] / a['N2']):.5f}", f"{a['dot'] / math.sqrt(a['hat2'] * a['N2']):.5f}",
                                 f"{math.sqrt(a['ep2s'] / a['dn2s']):.5f}", f"{same_bin(g, cd, 'N'):.5f}", f"{same_bin(g, cd, 'd'):.5f}"]
                                + [f"{a[f'ovU{b}'] / a[f'dim{b}']:.5f}" for b in range(NB)]
                                + [f"{a[f'ovV{b}'] / a[f'dim{b}']:.5f}" for b in range(NB)]
                                + [f"{a[f'diag{b}'] / a['N2']:.5f}" for b in range(NB)])

    worst = regression(raw, ref, md) if ref else None
    with open(os.path.join(out, "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {out}/tables.md ({len(curves)} curve rows, {len(brows)} basis rows, {len(erows)} energy rows)"
          + ("" if worst is None else f"; regression worst rel. diff {worst:.1e}"))


if __name__ == "__main__":
    main()
