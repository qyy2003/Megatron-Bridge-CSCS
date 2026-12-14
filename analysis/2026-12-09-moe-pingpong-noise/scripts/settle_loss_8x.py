"""Settling of the 8x-batch front and loss per token (35B-A3B, 5594476 vs control 5594474 and 5577149).

    python3 settle_loss_8x.py LOG_DIR_8X JOBLOG_8X JOBLOG_CTRL JOBLOG_BUG

(1) Centred 24-step moving uphill share (complete windows) per step for routed experts stage 0 / stage 1 and
dense, bins rank 1 .. 2-5%: printed every 6 steps. (2) lm loss per step from the job logs; 10-step means; the
8x run against the GBS-512 runs at equal tokens (one 8x step = 8 GBS-512 steps = 16.8 M tokens).
"""
import re
import sys

import front_8x as f8
import pingpong_front as pf

ITER = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?global batch size:\s*(\d+) \|.*?lm loss: ([0-9.Ee+-]+) \|")


def losses(path):
    out = {}
    for line in open(path, errors="replace"):
        m = ITER.search(line)
        if m:
            out[int(m.group(1))] = (int(m.group(2)), float(m.group(3)))
    return out


def mean(d, lo, hi):
    v = [d[s][1] for s in range(lo, hi + 1) if s in d]
    return (sum(v) / len(v), len(v)) if v else (float("nan"), 0)


def main():
    log_dir, j8, jc, jb = sys.argv[1:5]
    print("(1) centred 24-step moving uphill share, 8x run (bins rank 1 / to 1% / 1-2% / 2-5%)")
    scopes = []
    for stage, ranks in (("s0", range(16)), ("s1", range(16, 32))):
        per = f8.read(log_dir, set(ranks))
        steps = sorted({s for s, _, _ in per})
        groups = sorted({g for _, g, _ in per})
        scopes.append((f"{stage} experts", per, steps, [g for g in groups if g in f8.EXPERT]))
        scopes.append((f"{stage} dense", per, steps, [g for g in groups if g not in f8.EXPERT]))
    print("centre  " + "  ".join(f"{n:>23s}" for n, *_ in scopes))
    for c in range(1513, 1590, 6):
        cells = []
        for _, per, steps, gs in scopes:
            st = pf.window_stats(per, steps, gs, c - 11, c + 12)
            cells.append(" ".join(f"{x['uphill']:.2f}" for x in st[:4]))
        print(f"{c:6d}  " + "  ".join(f"{x:>23s}" for x in cells))
    L8, Lc, Lb = losses(j8), losses(jc), losses(jb)
    print("\n(2) lm loss, 10-step means (steps, GBS from the log)")
    for name, d in (("8x", L8), ("ctrl", Lc), ("bug", Lb)):
        s = sorted(d)
        print(f"{name:5s} steps {s[0]}-{s[-1]} GBS {sorted({d[k][0] for k in s})} first {d[s[0]][1]:.4f} last {d[s[-1]][1]:.4f}")
    for lo in range(1501, 1600, 10):
        m8, n8 = mean(L8, lo, lo + 9)
        mc, nc = mean(Lc, lo, lo + 9)
        print(f"  {lo}-{lo + 9}: 8x {m8:.4f} (n {n8})  ctrl {mc:.4f} (n {nc})")
    for lo in range(1001, 1500, 50):
        mb, nb = mean(Lb, lo, lo + 9)
        print(f"  bug {lo}-{lo + 9}: {mb:.4f} (n {nb})")
    # equal tokens: 8x step 1500 + k has seen as many tokens since 1500 as GBS-512 step 1500 + 8k
    print("\n  equal tokens since step 1500 (8x step 1500+k vs GBS-512 step 1500+8k; 5-step means)")
    for k in (3, 5, 6):
        m8, _ = mean(L8, 1498 + k, 1502 + k)
        mc, nc = mean(Lc, 1500 + 8 * k - 2, 1500 + 8 * k + 2)
        print(f"  k={k}: 8x {m8:.4f}  ctrl {mc:.4f} (n {nc})")


if __name__ == "__main__":
    sys.path.insert(0, f8.os.path.dirname(f8.os.path.abspath(__file__)))
    main()
