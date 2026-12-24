#!/usr/bin/env python3
"""Summary of split_bench.py (login node, standard library):

    python3 scripts/summarize_split.py <raw dir> <out dir>

Pools the per-part CSVs (bins_*, coset_*, skew_*) over parts and eval steps. Writes <out>/tables.md and
<out>/pooled.csv. Exit 1 if the raw data are incomplete, contain nan or fail a consistency check.

Part W (coset coding against the receiver's own gradient). Per (part, bin, direction, step) the cheapest L is chosen,
L = 0 being the plain message. A coset-coded bin (L > 0) pays its symbols, FAIL_BITS = 48 bits per wrong symbol (a
correction list) and 2 x 16 bits of side information per message. Two coders, as in
summarize_snapshot.py: "plain" = one frequency table per (part, bin), ent_u + tab_u; "bucketed" = the cheaper of the
plain coder and one table per dither bucket, plus one flag bit. The 16 bits per (part, bin) step size are the same in
both arms and left out. The choice of L uses the measured number of wrong symbols, which the sender can compute only
if it knows the receiver's prediction: the "coset" columns are a lower bound for a sender that has to guess L.

Part K (symmetric part of the noise). gain^2 = dO2 / (k^2 E2), pooled as sum dO2 / sum k^2 E2: the squared error of
Muon's update per unit of squared noise in N, for the part of the datacenter noise D that lies in the symmetric /
antisymmetric half of the square block or in the columns beyond it, in the basis "own" (SVD of N) or "cur" (codec).
"""
import csv
import glob
import math
import os
import sys
from collections import Counter, defaultdict

NB, SIDE, FAIL_BITS = 8, 16, 48
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
GROUPS = (("all bins", tuple(range(NB))), ("head: bins 0-1", (0, 1)), ("head: bins 0-3", (0, 1, 2, 3)),
          ("bulk: bins 4-7", (4, 5, 6, 7)))
CODERS = ("plain", "bucketed")
TYPES = ("sym", "skew", "rect")
K_ROWS = len(TYPES) * (NB + 1) + 1  # rows per (step, part, basis)
POOLED_FIELDS = ["section", "window", "basis", "coder", "type", "bin", "values_share", "message_bits", "coset_bits",
                 "saving_bits", "wrong_per_step", "mode_L", "gain2_sym", "gain2_skew", "gain2_rect", "sym_over_skew",
                 "energy_share", "error_share"]


def read(raw, prefix):
    rows = []
    for path in sorted(glob.glob(os.path.join(raw, f"{prefix}_e*_p*.csv"))):
        with open(path) as f:
            rows.extend(csv.DictReader(f))
    return rows


def fnum(x):
    return f"{x:.3f}"


def gnum(x):
    return "-" if x is None else f"{x:.4g}"


def ratio(a, b):
    return a / b if b > 0 else None


def main():
    raw, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    bins, coset, skew = read(raw, "bins"), read(raw, "coset"), read(raw, "skew")
    problems = []
    if not (bins and coset and skew):
        print(f"no data in {raw}: bins {len(bins)}, coset {len(coset)}, skew {len(skew)} rows")
        return 1
    nonfinite = Counter()

    def fl(r, key, src):
        v = float(r[key])
        if v != v or abs(v) == math.inf:
            nonfinite[f"{src}.{key}"] += 1
            return 0.0
        return v

    # ---------------------------------------------------------------- raw rows
    nvals, shape = {}, {}
    msgs = defaultdict(set)  # window -> {(t, pid)}: one message per direction each
    for r in bins:
        key = (int(r["eval0"]), int(r["t"]), r["pid"], int(r["bin"]))
        if key in nvals:
            problems.append(f"duplicate bin row {key}")
        nvals[key] = int(r["values"])
        shape[key[:3]] = int(r["m"]) * int(r["n"])
        for k in ("Saa", "Sbb", "Sab"):
            fl(r, k, "bins")
        msgs[key[0]].add((key[1], key[2]))
    windows = sorted(msgs)
    parts = {w: len({p for _, p in msgs[w]}) for w in windows}
    for w in windows:
        steps = sorted({t for t, _ in msgs[w]})
        if steps != list(range(w, w + 4)):
            problems.append(f"window {w}: eval steps {steps}, expected {w}..{w + 3}")
        if len(msgs[w]) != 4 * parts[w]:
            problems.append(f"window {w}: {len(msgs[w])} (step, part) pairs for {parts[w]} parts")
    for key3, mn in shape.items():
        if sum(nvals.get(key3 + (bi,), 0) for bi in range(NB)) != mn:
            problems.append(f"bin rows of {key3} do not cover the matrix ({mn} values)")

    cells = defaultdict(dict)  # (window, t, pid, bin, dir) -> {L: (values, plain bits, bucketed bits, wrong symbols)}
    for r in coset:
        key = (int(r["eval0"]), int(r["t"]), r["pid"], int(r["bin"]), r["dir"])
        Lc = int(r["L"])
        eu, tu, ec, tc, fails = (fl(r, k, "coset") for k in ("ent_u", "tab_u", "ent_c", "tab_c", "fails"))
        if Lc in cells[key]:
            problems.append(f"duplicate coset row {key} L {Lc}")
        cells[key][Lc] = (int(r["values"]), eu + tu, min(eu + tu, ec + tc) + 1, fails)
    ls = sorted({Lc for c in cells.values() for Lc in c})
    dirs = sorted({key[4] for key in cells})
    if 0 not in ls:
        print(f"no plain message (L = 0) in the coset rows of {raw}")
        return 1
    if len(coset) != len(nvals) * len(dirs) * len(ls):
        problems.append(f"row counts: coset {len(coset)}, expected {len(nvals)} x {len(dirs)} directions x {len(ls)} L")

    krows = {}  # (window, t, pid, basis, bin, type) -> (values, E2, dO2, k)
    for r in skew:
        key = (int(r["eval0"]), int(r["t"]), r["pid"], r["basis"], int(r["bin"]), r["type"])
        if key in krows:
            problems.append(f"duplicate skew row {key}")
        krows[key] = (int(r["values"]), fl(r, "E2", "skew"), fl(r, "dO2", "skew"), fl(r, "k", "skew"))
        fl(r, "O2", "skew")
    bases = sorted({key[3] for key in krows}, key=lambda b: (b != "own", b))
    nmsg_all = sum(len(msgs[w]) for w in windows)
    if len(skew) != nmsg_all * len(bases) * K_ROWS:
        problems.append(f"row counts: skew {len(skew)}, expected {nmsg_all} x {len(bases)} bases x {K_ROWS}")
    if {key[:3] for key in krows} != {(w, t, p) for w in windows for t, p in msgs[w]}:
        problems.append("skew rows and bin rows do not cover the same (window, step, part) set")
    for src, cnt in sorted(nonfinite.items()):
        problems.append(f"{cnt} non-finite values in {src}")

    def groups(w):
        return [w, "all"] + (["late"] if w >= 400 else [])

    glist = windows + (["late"] if any(w >= 400 for w in windows) and len(windows) > 1 else []) + (["all"] if len(windows) > 1 else [])
    nsteps = {g: len({(w, t) for w in windows if g in groups(w) for t, _ in msgs[w]}) for g in glist + ["all", "late"]}

    # ---------------------------------------------------------------- part W: choose L per cell
    WA = defaultdict(lambda: defaultdict(float))  # (group, coder, bin) -> n, base, coset, fails, cells
    WL = defaultdict(Counter)                      # (group, coder, bin) -> chosen L -> cells
    incomplete = wrong_n = 0
    for key, c in cells.items():
        w, bi = key[0], key[3]
        n = nvals.get(key[:4])
        if n is None or set(c) != set(ls):
            incomplete += 1
            continue
        if any(v[0] != n for v in c.values()) or c[0][3] != 0:
            wrong_n += 1
        if n == 0:
            continue
        for ci, coder in enumerate(CODERS):
            best, best_l = c[0][1 + ci], 0
            for Lc in ls[1:]:
                tot = c[Lc][1 + ci] + FAIL_BITS * c[Lc][3] + 2 * SIDE
                if tot < best:
                    best, best_l = tot, Lc
            for g in groups(w):
                a = WA[(g, coder, bi)]
                a["n"] += n
                a["base"] += c[0][1 + ci]
                a["coset"] += best
                a["fails"] += c[best_l][3]
                WL[(g, coder, bi)][best_l] += 1
    if incomplete:
        problems.append(f"{incomplete} (part, bin, direction, step) cells without a bin row or without every L")
    if wrong_n:
        problems.append(f"{wrong_n} coset cells whose values differ from the bin row or with wrong symbols at L = 0")

    # ---------------------------------------------------------------- part K: pool
    KA = defaultdict(lambda: defaultdict(float))  # (group, basis, bin, type) -> values, e2, do2, k2e2
    for (w, t, pid, basis, bi, typ), (vals, e2, do2, k) in krows.items():
        for g in groups(w):
            a = KA[(g, basis, bi, typ)]
            a["values"] += vals
            a["e2"] += e2
            a["do2"] += do2
            a["k2e2"] += k * k * e2
    for g in glist:
        for basis in bases:
            e_all = KA[(g, basis, -1, "all")]["e2"]
            e_typ = sum(KA[(g, basis, -1, typ)]["e2"] for typ in TYPES)
            e_bin = sum(KA[(g, basis, bi, typ)]["e2"] for typ in TYPES for bi in range(NB))
            if e_all <= 0 or abs(e_typ / e_all - 1) > 1e-3 or abs(e_bin / e_all - 1) > 1e-3:
                problems.append(f"{g} {basis}: energies of the parts do not add up to the noise's "
                                f"(per type {e_typ:.6g}, per bin {e_bin:.6g}, noise {e_all:.6g})")

    # ---------------------------------------------------------------- tables
    L = []
    P = L.append
    pooled = []

    def table(head, rows):
        P("| " + " | ".join(head) + " |")
        P("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
        for row in rows:
            P("| " + " | ".join(str(c) for c in row) + " |")
        P("")

    def saving(b, c):
        return f"{b - c:.3f} ({100 * (b - c) / b:.1f}%)" if b > 0 else "-"

    P("# Split bench: summary")
    P("")
    P(f"Written by `scripts/summarize_split.py {raw} {out}`; do not edit. Basis `cur` in part W, `own` and `cur` in part K.")
    P(f"Coset sizes L: {', '.join(str(x) for x in ls[1:])} (0 = plain message). \"late\" = windows from step 400 on.")
    P("")
    P("## 0 Data")
    P("")
    table(["window", "parts", "(step, part) pairs", "values per step"],
          [[w, parts[w], len(msgs[w]), f"{sum(n for k, n in nvals.items() if k[0] == w) // 4:,}"] for w in windows])

    P("## W.1 Coset coding per rank bin")
    P("")
    P("Bits per value of the bin, one direction's message, pooled over parts, eval steps and both directions. message =")
    P(f"plain message (L = 0); coset = the cheapest L per (part, bin, direction, step), with {FAIL_BITS} bits per wrong")
    P(f"symbol and {2 * SIDE} side bits per coset-coded bin. wrong / step = wrong symbols at the chosen L, summed over")
    P("parts and both directions, per eval step. L = the most frequent choice (share of the cells).")
    P("")
    for g in glist:
        P(f"### Window {g}")
        P("")
        ntot = sum(WA[(g, CODERS[0], bi)]["n"] for bi in range(NB))
        rows = []
        for bi in range(NB):
            if WA[(g, CODERS[0], bi)]["n"] == 0:
                continue
            row = [BINS[bi], f"{100 * WA[(g, CODERS[0], bi)]['n'] / ntot:.1f}%"]
            for coder in CODERS:
                a, lc = WA[(g, coder, bi)], WL[(g, coder, bi)]
                mode_l, cnt = min(lc.items(), key=lambda kv: (-kv[1], kv[0]))
                b, c = a["base"] / a["n"], a["coset"] / a["n"]
                row += [fnum(b), fnum(c), saving(b, c), f"{a['fails'] / nsteps[g]:.1f}", f"{mode_l} ({100 * cnt / sum(lc.values()):.0f}%)"]
                pooled.append(dict(section="W-bin", window=g, coder=coder, bin=bi, values_share=a["n"] / ntot, message_bits=b,
                                   coset_bits=c, saving_bits=b - c, wrong_per_step=a["fails"] / nsteps[g], mode_L=mode_l))
            rows.append(row)
        table(["bin", "values", "plain: message", "coset", "saving", "wrong / step", "L",
               "bucketed: message", "coset", "saving", "wrong / step", "L"], rows)

    P("## W.2 Totals")
    P("")
    P("Bits per value OF THE WHOLE MATRIX (the bits of the named bins over all values of the matrix), so the rows of a")
    P("window add up (bins 0-3 + bins 4-7 = all bins) and the saving of a row is what coset coding of only these bins")
    P("takes off the whole message.")
    P("")
    rows = []
    for g in glist:
        ntot = sum(WA[(g, CODERS[0], bi)]["n"] for bi in range(NB))
        for label, members in GROUPS:
            row = [g, label, f"{100 * sum(WA[(g, CODERS[0], bi)]['n'] for bi in members) / ntot:.1f}%"]
            for coder in CODERS:
                b = sum(WA[(g, coder, bi)]["base"] for bi in members) / ntot
                c = sum(WA[(g, coder, bi)]["coset"] for bi in members) / ntot
                fails = sum(WA[(g, coder, bi)]["fails"] for bi in members) / nsteps[g]
                whole = sum(WA[(g, coder, bi)]["base"] for bi in range(NB)) / ntot
                row += [fnum(b), fnum(c), f"{b - c:.3f}", f"{100 * (b - c) / whole:.1f}%", f"{fails:.1f}"]
                pooled.append(dict(section="W-total", window=g, coder=coder, bin=label, message_bits=b, coset_bits=c,
                                   saving_bits=b - c, wrong_per_step=fails,
                                   values_share=sum(WA[(g, coder, bi)]["n"] for bi in members) / ntot))
            rows.append(row)
    table(["window", "bins", "values", "plain: message", "coset", "saving", "of the whole message", "wrong / step",
           "bucketed: message", "coset", "saving", "of the whole message", "wrong / step"], rows)

    P("## K.1 gain^2 of the noise's parts per rank bin")
    P("")
    P("gain^2 = sum dO2 / sum k^2 E2 over parts and eval steps. sym / skew = gain^2 of the symmetric part over the")
    P("antisymmetric part's (0 = the update does not see the symmetric part; 1 = no difference).")
    P("")
    for g in glist:
        P(f"### Window {g}")
        P("")
        rows = []
        for basis in bases:
            for bi in list(range(NB)) + [-1]:
                a = {typ: KA[(g, basis, bi, typ)] for typ in TYPES}
                if all(a[typ]["values"] == 0 for typ in TYPES):
                    continue
                g2 = {typ: ratio(a[typ]["do2"], a[typ]["k2e2"]) for typ in TYPES}
                rel = g2["sym"] / g2["skew"] if g2["sym"] is not None and g2["skew"] else None
                rows.append([basis, BINS[bi] if bi >= 0 else "all bins"] + [gnum(g2[typ]) for typ in TYPES] + [gnum(rel)])
                pooled.append(dict(section="K-gain", window=g, basis=basis, bin=bi, gain2_sym=g2["sym"], gain2_skew=g2["skew"],
                                   gain2_rect=g2["rect"], sym_over_skew=rel))
        table(["basis", "bin", "sym", "skew", "rect", "sym / skew"], rows)

    P("## K.2 Shares of the three parts (all bins)")
    P("")
    P("values = share of the matrix's coefficients (half of the square block each for sym and skew, the columns beyond")
    P("it for rect); noise = share of the noise energy, E2 / E2 of the whole noise; update = dO2 / dO2 of the whole")
    P("noise (the three need not add up to 1: the update is not linear in the noise). Last column: gain^2 of the")
    P("whole noise.")
    P("")
    rows = []
    for g in glist:
        for basis in bases:
            al = KA[(g, basis, -1, "all")]
            row = [g, basis]
            for typ in TYPES:
                a = KA[(g, basis, -1, typ)]
                sh = [ratio(a["values"] / (1 if typ == "rect" else 2), al["values"]), ratio(a["e2"], al["e2"]), ratio(a["do2"], al["do2"])]
                row += ["-" if x is None else f"{100 * x:.1f}%" for x in sh]
                pooled.append(dict(section="K-share", window=g, basis=basis, type=typ, bin=-1, values_share=sh[0],
                                   energy_share=sh[1], error_share=sh[2]))
            rows.append(row + [gnum(ratio(al["do2"], al["k2e2"]))])
    table(["window", "basis"] + [f"{typ}: {x}" for typ in TYPES for x in ("values", "noise", "update")] + ["gain^2, whole noise"], rows)

    P("## Checks")
    P("")
    if problems:
        for p in problems:
            P(f"- PROBLEM: {p}")
    else:
        P("- All windows complete (4 eval steps per part; every (bin, direction, L) and (basis, bin, type) row present).")
        P("- No nan or inf in the raw data; no wrong symbol at L = 0.")
        P("- Part K: the energies of the parts add up to the noise's (per type and per bin, within 0.1%).")
    P("")
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(out, "pooled.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(POOLED_FIELDS)
        for rec in pooled:
            vals = [rec.get(k, "") for k in POOLED_FIELDS]
            wr.writerow(["" if v is None else f"{v:.6g}" if isinstance(v, float) else v for v in vals])
    print("\n".join(L))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
