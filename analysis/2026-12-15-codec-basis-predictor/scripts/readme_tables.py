"""Condensed per-window tables of Part B for the README (standard library, login node):

    python3 readme_tables.py <raw dir> > data/summary/condensed.md

One table per window: Frobenius (a), basis quality (b: subspace overlaps at r = 1%, 10%, 50% of m, diagonal share,
rank 1, share of N's and of the noise's energy that stays in its bin), zero-rate update error (c); then the
decisive codec table (d): bits at e_O = 0.5 / 0.75 x d_noise and at the cap floor (alpha 2), with differences to
`cur` and to `oracle`. Pooling as summarize_basis.py.
"""
import csv
import glob
import math
import os
import statistics
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
from summarize import bits_at  # noqa: E402

NB = 8
ORDER = ("cur", "bench", "t2", "zero", "neg", "fit1", "fit2", "prevN", "oracle")
LATE = (494, 1004, 1904)


def rows_of(pattern):
    out = []
    for p in sorted(glob.glob(pattern)):
        with open(p) as fh:
            out.extend(csv.DictReader(fh))
    return out


def groups(w):
    return [str(w)] + (["late"] if w in LATE else [])


def main():
    raw = sys.argv[1]
    S = defaultdict(lambda: defaultdict(float))
    med = defaultdict(lambda: defaultdict(list))
    for r in rows_of(os.path.join(raw, "basis_e*_p*.csv")):
        for g in groups(int(r["eval0"])):
            a = S[(g, r["cand"])]
            s2 = float(r["s2"])
            for f in ("N2", "err2", "dot", "hat2"):
                a[f] += float(r[f])
            a["O2s"] += s2 * float(r["O2"])
            a["dn2s"] += s2 * float(r["dn2"])
            a["ep2s"] += s2 * float(r["epred2"])
            for b in range(NB):
                for p in ("ovU", "ovV", "dim", "diag"):
                    a[f"{p}{b}"] += float(r[f"{p}{b}"])
            med[(g, r["cand"])]["uv"].append(float(r["u1"]) * float(r["v1"]))
            med[(g, r["cand"])]["s1"].append(float(r["s1r"]))
    E = defaultdict(lambda: [0.0, 0.0])
    for r in rows_of(os.path.join(raw, "energy_e*_p*.csv")):
        for g in groups(int(r["eval0"])):
            a = E[(g, r["cand"], r["X"])]
            a[0] += float(r["parts"])
            a[1] += sum(float(r[f"e{b}{b}"]) for b in range(NB))
    C = defaultdict(lambda: [0.0] * 5)
    for r in rows_of(os.path.join(raw, "curves_e*_p*.csv")):
        for g in groups(int(r["eval0"])):
            a = C[(g, r["cand"], r["alpha"])]
            for i, f in enumerate(("bits", "values", "eO2", "O2", "dn2")):
                a[i] += float(r[f])
    wins = sorted({g for g, _ in S}, key=lambda g: (g == "late", int(g) if g.isdigit() else 0))
    print("## Per window: (a) Frobenius, (b) basis quality, (c) zero-rate update error\n")
    print("ovU / ovV: subspace overlap |U_r(N_hat)^T U_r(N)|_F^2 / r at r = 1%, 10%, 50% of m; diag: share of |N|^2 on the diagonal "
          "in N_hat's top 1% / all directions (N's own top 1%: oracle row); rank 1: median |u1.u1_hat||v1.v1_hat| ; median "
          "sigma1(N_hat) / sigma1(N); same bin: share of N's / the noise's energy whose bin is the same in N_hat's basis as in N's; "
          "update: |NS(N_hat) - O| / |O| ; / d_noise.\n")
    pick = (1, 4, 6)  # bins ending at 1%, 10%, 50%
    for g in wins:
        print(f"\n**Window {g}**\n")
        print("| cand | rel. err ; cos | ovU 1% / 10% / 50% | ovV 1% / 10% / 50% | diag 1% / all | rank 1 | same bin N / d | update |")
        print("|---|---|---|---|---|---|---|---|")
        for cd in ORDER:
            a = S.get((g, cd))
            if not a:
                continue
            m = med[(g, cd)]
            en, ed = E.get((g, cd, "N")), E.get((g, cd, "d"))
            print(f"| {cd} | {math.sqrt(a['err2'] / a['N2']):.2f} ; {a['dot'] / math.sqrt(a['hat2'] * a['N2']):+.2f} | "
                  + " / ".join(f"{a[f'ovU{b}'] / a[f'dim{b}']:.2f}" for b in pick) + " | "
                  + " / ".join(f"{a[f'ovV{b}'] / a[f'dim{b}']:.2f}" for b in pick) + " | "
                  + f"{a['diag1'] / a['N2']:.2f} / {a['diag7'] / a['N2']:.2f} | "
                  + f"{statistics.median(m['uv']):.2f} ; {statistics.median(m['s1']):.2f} | "
                  + (f"{en[1] / en[0]:.2f} / {ed[1] / ed[0]:.2f}" if en and ed else "") + " | "
                  + f"{math.sqrt(a['ep2s'] / a['O2s']):.2f} ; {math.sqrt(a['ep2s'] / a['dn2s']):.2f} |")
    print("\n## (d) Codec outcome at equal error\n")
    print("Bits per value at e_O = 0.5 x and 0.75 x d_noise (log-interpolated as the bench's summarize.py; '~' = extrapolated "
          "below the finest step alpha = 0.354), and at the cap floor (alpha = 2: e_O / d_noise never reaches 1.0, so the bench's "
          "'bits at 1.0 x' is this floor). In brackets: difference to `cur` / to `oracle`.\n")
    for g in wins:
        print(f"\n**Window {g}**\n")
        print("| cand | bits at 0.5 x | bits at 0.75 x | floor: bits / (e_O / d_noise) at alpha 2 |")
        print("|---|---|---|---|")
        pts = defaultdict(list)
        for (gg, cd, al), a in C.items():
            if gg == g:
                pts[cd].append((float(al), a[0] / a[1], math.sqrt(a[2] / a[4])))
        vals = {}
        for cd in ORDER:
            if cd not in pts:
                continue
            vals[cd] = [bits_at(pts[cd], q) for q in (0.5, 0.75)]
            fa = C[(g, cd, "2")]
            vals[cd].append((fa[0] / fa[1], math.sqrt(fa[2] / fa[4])))
        for cd, v in vals.items():
            cells = []
            for i in range(2):
                b, flag = v[i]
                bc, bo = vals["cur"][i][0], vals["oracle"][i][0]
                if b is None:
                    cells.append("n.r.")
                    continue
                d1 = f"{b - bc:+.2f}" if bc is not None else "-"
                d2 = f"{b - bo:+.2f}" if bo is not None else "-"
                cells.append(f"{flag}{b:.2f} ({d1} / {d2})")
            fb, fr = v[2]
            cells.append(f"{fb:.2f} / {fr:.2f} ({fb - vals['cur'][2][0]:+.2f} / {fb - vals['oracle'][2][0]:+.2f})")
            print(f"| {cd} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
