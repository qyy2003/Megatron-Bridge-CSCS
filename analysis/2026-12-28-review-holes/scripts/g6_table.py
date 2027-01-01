"""Brief G6 controls: AdamW at 1.5e-4 / 3e-4 / 6e-4 / 1.2e-3 beside Muon at the same rates (login node, stdlib).
  python3.11 -B analysis/2026-12-28-review-holes/scripts/g6_table.py > analysis/2026-12-28-review-holes/data/g6_controls.md
Reads logs/*-<job>.log (repo root = cwd): lm loss per step, learning rate, skipped / nan counts, validation lines."""
import glob, re, sys

ADAM = {"1.5e-4": 5735942, "3e-4": 5709399, "6e-4": 5735941, "1.2e-3": 5748776}
MUON = {"1.5e-4": 5735456, "3e-4": 5566130, "6e-4": 5735457, "1.2e-3": 5748784}
RATES = ["1.5e-4", "3e-4", "6e-4", "1.2e-3"]
IT = re.compile(r"iteration +(\d+)/ +\d+ \|.*?learning rate: ([0-9.E+-]+) .*?lm loss: ([0-9.E+-]+) .*?skipped iterations: +(\d+) .*?nan iterations: +(\d+)")
VAL = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.E+-]+)")


def load(job):
    fs = sorted(glob.glob(f"logs/*-{job}.log"))
    if len(fs) != 1:
        sys.exit(f"job {job}: {len(fs)} logs")
    st, val, tb = {}, {}, 0
    for line in open(fs[0], errors="replace"):
        m = IT.search(line)
        if m:
            st[int(m.group(1))] = (m.group(2), float(m.group(3)), int(m.group(4)), int(m.group(5)))
        m = VAL.search(line)
        if m:
            val[int(m.group(1))] = float(m.group(2))
        tb += "Traceback" in line
    return st, val, tb


def block(st, lo, hi):
    v = [st[k][1] for k in range(lo, hi + 1)]
    return sum(v) / len(v)


A = {r: load(j) for r, j in ADAM.items()}
M = {r: load(j) for r, j in MUON.items()}
print("# G6: AdamW vs Muon at four peak rates, steps 1-1,000\n")
print("## Checks of the AdamW controls (against 5709399 at 3e-4)\n")
ref = A["3e-4"][0]
for r, f in (("6e-4", 2.0), ("1.5e-4", 0.5), ("1.2e-3", 4.0)):
    st, val, tb = A[r]
    steps = sorted(st)
    bad = [k for k in range(1, 1001) if float(st[k][0]) != f * float(ref[k][0])]
    dev = max(abs(float(st[k][0]) / float(ref[k][0]) / f - 1) for k in range(1, 1001))
    print(f"- {r} (job {ADAM[r]}): steps {steps[0]}-{steps[-1]} ({len(steps)}), skipped {sum(v[2] for v in st.values())}, "
          f"nan {sum(v[3] for v in st.values())}, Traceback lines {tb}; lr = {f} x 5709399's exactly at {1000 - len(bad)} "
          f"steps, not at {len(bad)} (first {bad[0] if bad else '-'}, last {bad[-1] if bad else '-'}; largest relative "
          f"deviation {dev:.1e}); steps 1-2 lm loss {st[1][1]:.6g} / {st[2][1]:.6g} vs {ref[1][1]:.6g} / {ref[2][1]:.6g} "
          f"(equal: {st[1][1] == ref[1][1] and st[2][1] == ref[2][1]})")
print("\n## Train loss (mean lm loss per 100 steps) and validation\n")
hdr = "| steps | " + " | ".join(f"AdamW {r}" for r in RATES) + " | " + " | ".join(f"Muon {r}" for r in RATES) + \
      " | " + " | ".join(f"A−M {r}" for r in RATES) + " | A best − M best |"
print(hdr)
print("|" + "---|" * (hdr.count("|") - 1))
rows = [(f"{lo}-{lo + 99}", {r: block(A[r][0], lo, lo + 99) for r in RATES}, {r: block(M[r][0], lo, lo + 99) for r in RATES})
        for lo in range(1, 1001, 100)]
rows += [(f"val {s}", {r: A[r][1][s] for r in RATES}, {r: M[r][1][s] for r in RATES}) for s in (500, 1000)]
for name, a, m in rows:
    ab, mb = min(a.values()), min(m.values())
    print(f"| {name} | " + " | ".join(f"{a[r]:.4f}" for r in RATES) + " | " + " | ".join(f"{m[r]:.4f}" for r in RATES) + " | "
          + " | ".join(f"{a[r] - m[r]:+.4f}" for r in RATES) + f" | {ab - mb:+.4f} |")
print("\nGap AdamW(rate) − AdamW(3e-4) per 100 steps:")
for r in ("6e-4", "1.5e-4", "1.2e-3"):
    print(f"- {r}: " + " ".join(f"{block(A[r][0], lo, lo + 99) - block(A['3e-4'][0], lo, lo + 99):+.4f}" for lo in range(1, 1001, 100)))
for name, D in (("AdamW", A), ("Muon", M)):
    print(f"\nBest of the four at 1,000 ({name}): train 901-1000 {min(RATES, key=lambda r: block(D[r][0], 901, 1000))}, "
          f"validation {min(RATES, key=lambda r: D[r][1][1000])}")
