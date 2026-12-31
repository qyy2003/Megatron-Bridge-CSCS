#!/usr/bin/env python3
"""G2.2 SB horizon (5734165) checks that run_table.py does not make, from the training logs only.

Usage (repo root):  python3.11 -B analysis/2026-12-28-review-holes/scripts/g22sb_checks.py > analysis/2026-12-28-review-holes/data/g22sb_checks.md

- continuity: 5726057 (SB from 500) against 5566130 at its last steps; 5734165 against 5707219 at its first steps
- pairing: learning rate and consumed samples of 5734165 / 5733851 equal 5707219's at every step
- restart transient: per-step gap and grad norm 1,001-1,012
- SB - S (5734165 - 5733851, both against 5707219) per 500 and per 100 steps over 1,001-2,000
- OLS slope of the per-step gap over 2,801-3,000, 2,501-3,000, 2,001-3,000 (per 100 steps; no uncertainty printed)
- validation losses and gaps; tracebacks; W&B key count in log + job script (count only, never printed)
"""
import glob
import re

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
PAT = re.compile(r"iteration\s+(\d+)/\s*\d+ \| consumed samples:\s+(\d+).*?learning rate: ([\d.E+-]+)"
                 r".*?lm loss: ([\d.E+-]+).*?grad norm: ([\d.]+)")
VAL = re.compile(r"validation loss at iteration (\d+) .*?lm loss value: ([\d.E+-]+)")


def log(job):
    return glob.glob(f"{REPO}/logs/*-{job}.log")[0]


def steps(job):
    d = {}
    for line in open(log(job), errors="replace"):
        m = PAT.search(line)
        if m:
            d[int(m.group(1))] = (int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5)))
    return d


def val(job):
    return {int(m.group(1)): float(m.group(2)) for m in (VAL.search(l) for l in open(log(job), errors="replace")) if m}


def mean(x):
    return sum(x) / len(x)


def ols(xs, ys):
    mx, my = mean(xs), mean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def key():
    for line in open(f"{REPO}/config.sh"):
        m = re.match(r'\s*(?:export\s+)?WANDB_API_KEY=["\']?([^"\'\s#]*)', line)
        if m and m.group(1) and not m.group(1).startswith("$"):
            return m.group(1)
    return None


def main():
    c0, r0, c, sb, s = (steps(j) for j in (5566130, 5726057, 5707219, 5734165, 5733851))
    gap = lambda r, k, i: r[i][2] - k[i][2]
    w = lambda r, k, lo, hi: mean([gap(r, k, i) for i in range(lo, hi + 1)])
    out = ["# G2.2 SB horizon 5734165: checks beyond run_table (scripts/g22sb_checks.py)", ""]
    out.append(f"- steps logged: 5734165 {min(sb)}-{max(sb)} ({len(sb)}); 5707219 {min(c)}-{max(c)} ({len(c)}); "
               f"5726057 {min(r0)}-{max(r0)}; 5733851 {min(s)}-{max(s)}")
    for name, r in (("5734165", sb), ("5733851", s)):
        bad = sum(1 for i in r if i not in c or r[i][:2] != c[i][:2])
        out.append(f"- {name} vs 5707219: steps where learning rate or consumed samples differ: {bad} of {len(r)}")
    out.append(f"- 5726057 vs 5566130: gap at 1,000 {gap(r0, c0, 1000):+.6f}; mean 991-1,000 {w(r0, c0, 991, 1000):+.5f}; "
               f"mean 901-1,000 {w(r0, c0, 901, 1000):+.5f}")
    out.append(f"- 5734165 vs 5707219: gap at 1,001 {gap(sb, c, 1001):+.6f}; mean 1,001-1,010 {w(sb, c, 1001, 1010):+.5f}; "
               f"mean 1,011-1,100 {w(sb, c, 1011, 1100):+.5f}")
    out.append(f"- 5733851 vs 5707219 (S, same restart): mean 1,001-1,010 {w(s, c, 1001, 1010):+.5f}; "
               f"mean 1,011-1,100 {w(s, c, 1011, 1100):+.5f}")
    out.append("- per-step gap 1,001-1,012: " + " ".join(f"{gap(sb, c, i):+.4f}" for i in range(1001, 1013)))
    out.append("- grad norm 1,001-1,012 run: " + " ".join(f"{sb[i][3]:.3f}" for i in range(1001, 1013)))
    out.append("- grad norm 1,001-1,012 control: " + " ".join(f"{c[i][3]:.3f}" for i in range(1001, 1013)))
    out.append("- grad norm 991-1,000 of 5726057: " + " ".join(f"{r0[i][3]:.3f}" for i in range(991, 1001)))
    gmax = max((v[3], i) for i, v in sb.items())
    out.append(f"- largest grad norm of 5734165: {gmax[0]:.3f} at step {gmax[1]}; of 5707219: "
               f"{max((v[3], i) for i, v in c.items())[0]:.3f}")
    for lo, hi in ((2801, 3000), (2501, 3000), (2001, 3000)):
        xs = list(range(lo, hi + 1))
        out.append(f"- OLS slope of the per-step gap {lo}-{hi}: {100 * ols(xs, [gap(sb, c, i) for i in xs]):+.5f} per 100 steps")
    for win in (500, 100):
        out.append(f"- SB - S per {win} steps 1,001-2,000: " + " / ".join(
            f"{w(sb, c, lo, lo + win - 1) - w(s, c, lo, lo + win - 1):+.4f}" for lo in range(1001, 2001, win)))
    vs, vc, vS = val(5734165), val(5707219), val(5733851)
    out.append("- validation SB (control) gap: " + "; ".join(f"{i}: {vs[i]:.6f} ({vc[i]:.6f}) {vs[i] - vc[i]:+.6f}" for i in sorted(vs)))
    out.append("- validation S (control) gap: " + "; ".join(f"{i}: {vS[i]:.6f} ({vc[i]:.6f}) {vS[i] - vc[i]:+.6f}" for i in sorted(vS)))
    k = key()
    txt = open(log(5734165), errors="replace").read()
    sbatch = glob.glob(f"{REPO}/logs/*-5734165.sbatch")
    kc = "key not found" if k is None else txt.count(k) + sum(open(f, errors="replace").read().count(k) for f in sbatch)
    out.append(f"- 5734165: Traceback {txt.count('Traceback')}; W&B key count (log + {len(sbatch)} job script) {kc}; "
               f"'training complete' {txt.count('training complete')}")
    print("\n".join(out))


if __name__ == "__main__":
    main()
