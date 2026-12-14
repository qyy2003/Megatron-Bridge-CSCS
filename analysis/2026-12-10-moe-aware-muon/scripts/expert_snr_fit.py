"""Per-expert noise scale vs load on 35B-A3B, stage 0 (layers 0-20), from the norm runs.

Input: ../2026-12-09-moe-pingpong-noise/data/35b_norms/experts_from{1000,1500}.csv
(B_simple, tr_sigma, g2 and tokens per step per routed-expert matrix, 12 steps each).
Output (stdout, markdown): fits of log B, log tr_sigma, log g2 on log load; persistence of B and
load between the two windows (same gid); the step multipliers of the proposed rules.
Login node, python3 (3.6) + numpy, ~1 s:
  python3 -I scripts/expert_snr_fit.py ../2026-12-09-moe-pingpong-noise/data/35b_norms --shares > data/expert_snr_fit.md
"""
import sys
import numpy as np

GBS = 512.0
MEAN_TOK = 65536.0
W2 = 0.0303  # Nesterov |w|^2 for mu = 0.95: noise variance of N relative to one step's gradient


def load(path):
    a = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    keep = a["layer"] <= 20
    return a[keep]


def fit(x, y):
    A = np.vstack([x, np.ones_like(x)]).T
    coef, res, _, _ = np.linalg.lstsq(A, y, rcond=None)
    pred = A.dot(coef)
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return coef[0], coef[1], r2, np.std(y - pred)


def q(v, ps=(10, 50, 90)):
    return " / ".join("%.3g" % np.percentile(v, p) for p in ps)


def main(d):
    w = {s: load("%s/experts_from%d.csv" % (d, s)) for s in (1000, 1500)}
    print("# Per-expert noise scale vs load, 35B-A3B stage 0 (layers 0-20)\n")
    for s, a in w.items():
        l = a["tokens_per_step"] / MEAN_TOK
        g2 = a["g2"]
        ok = (g2 > 0) & (l > 0)
        print("## window from %d: %d expert matrices, g2 <= 0 in %d (%.1f%%)\n"
              % (s, len(a), np.sum(g2 <= 0), 100.0 * np.mean(g2 <= 0)))
        print("load l 10/50/90%%: %s; min %.2g max %.3g" % (q(l), l.min(), l.max()))
        print("B_simple (g2 > 0) 10/50/90%%: %s\n" % q(a["B_simple"][ok]))
        print("| y | slope on log l | R^2 | residual std (factor) | n |")
        print("|---|---:|---:|---:|---:|")
        for name, y, m in (("log B_simple", np.log(a["B_simple"]), ok),
                           ("log tr_sigma", np.log(a["tr_sigma"]), a["tr_sigma"] > 0),
                           ("log g2", np.log(np.where(g2 > 0, g2, np.nan)), ok)):
            mm = m & (l > 0)
            sl, ic, r2, sd = fit(np.log(l[mm]), y[mm])
            print("| %s | %.3f | %.3f | x%.2f | %d |" % (name, sl, r2, np.exp(sd), mm.sum()))
        for proj in ("linear_fc1.weight", "linear_fc2.weight"):
            mm = ok & (a["proj"] == proj)
            sl, ic, r2, sd = fit(np.log(l[mm]), np.log(a["B_simple"][mm]))
            print("| log B, %s only | %.3f | %.3f | x%.2f | %d |" % (proj, sl, r2, np.exp(sd), mm.sum()))
        print()
        # rule multipliers (relative, before renormalisation)
        R = a["B_simple"][ok] / GBS
        RM = R * W2
        A_step = 1 / np.sqrt(1 + R)
        A_mom = 1 / np.sqrt(1 + RM)
        tok = l[ok] ** 0.25
        print("Rule multipliers (10/50/90%; mean):")
        print("- 1/sqrt(1+B/GBS) (one-step SNR): %s; mean %.3f" % (q(A_step), A_step.mean()))
        print("- 1/sqrt(1+|w|^2 B/GBS) (momentum SNR, static signal): %s; mean %.3f" % (q(A_mom), A_mom.mean()))
        print("- (l)^0.25 (token rule, measured exponent), clipped to [0.25, 2]: %s; mean %.3f"
              % (q(np.clip(tok, 0.25, 2)), np.clip(tok, 0.25, 2).mean()))
        print("- (l)^0.5 (naive iid-token rule), clipped to [0.25, 2]: %s; mean %.3f\n"
              % (q(np.clip(l[ok] ** 0.5, 0.25, 2)), np.clip(l[ok] ** 0.5, 0.25, 2).mean()))
    # persistence between windows (same matrix id)
    a, b = w[1000], w[1500]
    ia = {g: i for i, g in enumerate(a["gid"])}
    pairs = [(ia[g], j) for j, g in enumerate(b["gid"]) if g in ia]
    i0 = np.array([p[0] for p in pairs]); i1 = np.array([p[1] for p in pairs])
    print("## Persistence 1,001-1,012 -> 1,501-1,512 (same matrix, n = %d)\n" % len(pairs))
    print("| quantity | Pearson r of logs | n |")
    print("|---|---:|---:|")
    la = a["tokens_per_step"][i0]; lb = b["tokens_per_step"][i1]
    m = (la > 0) & (lb > 0)
    print("| load | %.3f | %d |" % (np.corrcoef(np.log(la[m]), np.log(lb[m]))[0, 1], m.sum()))
    for f in ("tr_sigma", "g2", "B_simple"):
        x = a[f][i0]; y = b[f][i1]
        m = (x > 0) & (y > 0) & (a["g2"][i0] > 0) & (b["g2"][i1] > 0)
        print("| %s | %.3f | %d |" % (f, np.corrcoef(np.log(x[m]), np.log(y[m]))[0, 1], m.sum()))
    # B residual after load, persistence
    m = (a["g2"][i0] > 0) & (b["g2"][i1] > 0) & (la > 0) & (lb > 0)
    ra = np.log(a["B_simple"][i0][m]); rb = np.log(b["B_simple"][i1][m])
    xa = np.log(la[m] / MEAN_TOK); xb = np.log(lb[m] / MEAN_TOK)
    sa = fit(xa, ra); sb = fit(xb, rb)
    resa = ra - (sa[0] * xa + sa[1]); resb = rb - (sb[0] * xb + sb[1])
    print("| B_simple residual after load | %.3f | %d |" % (np.corrcoef(resa, resb)[0, 1], m.sum()))
    # experts that are rare in both windows
    rare = (la < 0.1 * MEAN_TOK) & (lb < 0.1 * MEAN_TOK)
    print("\nexpert matrices with load < 0.1 in both windows: %d of %d" % (rare.sum(), len(pairs)))


if __name__ == "__main__":
    main(sys.argv[1])


def floor_shares(d):
    """Share of the summed noise amplitude sqrt(tr_sigma) (floor ~ eta * s at equal step) and of g2 per load bin."""
    print("\n## Floor and signal shares by load bin (stage 0; floor at equal step ~ sqrt(tr_sigma))\n")
    print("| window | l bin | matrices | share of sum sqrt(tr_sigma) | share of sum g2 (g2 > 0) | median B_simple |")
    print("|---|---|---:|---:|---:|---:|")
    edges = [0, 0.25, 0.5, 1, 2, 4, 1e9]
    for s in (1000, 1500):
        a = load("%s/experts_from%d.csv" % (d, s))
        l = a["tokens_per_step"] / MEAN_TOK
        amp = np.sqrt(np.clip(a["tr_sigma"], 0, None))
        g2 = np.clip(a["g2"], 0, None)
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (l >= lo) & (l < hi)
            ok = m & (a["g2"] > 0)
            print("| %d | %g-%g | %d | %.3f | %.3f | %.0f |" % (
                s, lo, hi if hi < 1e8 else float("inf"), m.sum(), amp[m].sum() / amp.sum(),
                g2[m].sum() / g2.sum(), np.median(a["B_simple"][ok]) if ok.any() else float("nan")))


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "--shares":
    floor_shares(sys.argv[1])
