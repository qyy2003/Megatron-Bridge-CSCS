"""9B smoke checks against the control 5594477 (brief C):  python3.11 analysis/2026-12-24-codec-9b/scripts/smoke9b.py <job log>

Paired lm-loss gap per step, gap at 501 exact?, skipped / nan iterations, step time, peak memory per pipeline stage
(Megatron's 'memory (GB)' lines, max over ranks of mem-max-allocated; ranks 0-7 stage 0, 8-15 stage 1), the codec's own
memory line, codec seconds (rank-0 line: stage 0 only), bits/value per step from every rank's CSV, mismatch flags."""
import csv, glob, os, re, sys
from collections import defaultdict

LOGS = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS/logs"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
CTL = os.path.join(LOGS, "mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max1000-ppmon-fix-from500-5594477.log")
IT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?elapsed time per iteration \(ms\): ([0-9.]+).*?\| lm loss: ([0-9.E+-]+) \| mtp_1 loss: ([0-9.E+-]+)"
                r".*?number of skipped iterations:\s+(\d+) \| number of nan iterations:\s+(\d+)")
MEM = re.compile(r"\[Rank (\d+)\] \(after (\d+) iterations\) memory \(GB\).*?mem-max-allocated-gigabytes: ([0-9.]+)")
CM = re.compile(r"codec memory ([0-9.]+) GiB here, max over ranks ([0-9.]+) GiB")
XS = re.compile(r"xdc_codec step (\d+): bits/value ([0-9.]+).*codec s per rank \(mean of \d+\): hook ([0-9.]+), before-step ([0-9.]+)")


def parse(p):
    it, mem, cm, xs = {}, defaultdict(float), None, {}
    for line in open(p, errors="replace"):
        m = IT.search(line)
        if m:
            it[int(m.group(1))] = (float(m.group(2)) / 1000, m.group(3), m.group(4), int(m.group(5)), int(m.group(6)))
        m = MEM.search(line)
        if m:
            k = (int(m.group(2)), 0 if int(m.group(1)) < 8 else 1)
            mem[k] = max(mem[k], float(m.group(3)))
        m = CM.search(line)
        if m:
            cm = (float(m.group(1)), float(m.group(2)))
        m = XS.search(line)
        if m:
            xs[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return it, mem, cm, xs


ctl, cmem, _, _ = parse(CTL)
for path in sys.argv[1:]:
    it, mem, cm, xs = parse(path)
    print(f"## {os.path.basename(path)}")
    if not it:
        print("no step\n"); continue
    s0 = min(it)
    print(f"steps {s0}-{max(it)}; at 501 lm {it[s0][1]} / mtp {it[s0][2]} vs control {ctl[s0][1]} / {ctl[s0][2]}: "
          f"{'EXACT' if it[s0][1:3] == ctl[s0][1:3] else 'DIFFERENT'}; skipped {max(v[3] for v in it.values())}, nan {max(v[4] for v in it.values())}")
    gaps = {s: float(it[s][1]) - float(ctl[s][1]) for s in it}
    print("gap: " + " ".join(f"{s}:{g:+.4f}" for s, g in sorted(gaps.items())))
    for a, z in ((502, 515), (506, 515)):
        g = [gaps[s] for s in range(a, z + 1) if s in gaps]
        if g:
            print(f"mean gap {a}-{z}: {sum(g) / len(g):+.4f} ({len(g)} steps)")
    st = [it[s][0] for s in sorted(it) if s >= 503]
    ct = [ctl[s][0] for s in sorted(it) if s >= 503]
    print(f"step time >= 503: mean {sum(st) / max(len(st), 1):.2f} s (control same steps {sum(ct) / max(len(ct), 1):.2f} s); "
          + " ".join(f"{s}:{it[s][0]:.1f}" for s in sorted(it)))
    print("peak memory GB (step, stage): " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(mem.items()))
          + " | control: " + ", ".join(f"{k}: {v:.2f}" for k, v in sorted(cmem.items())))
    print(f"codec memory (this rank 0, max over ranks) GiB: {cm}")
    print("codec s (stage-0 ranks, mean): " + " ".join(f"{s}:{v[1]:.2f}+{v[2]:.2f}" for s, v in sorted(xs.items())))
    rd = os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(path)))
    rows = []
    for p in sorted(glob.glob(os.path.join(rd, "logs", "xdc_codec", "xdc_r[0-9]*.csv"))):
        rows += list(csv.DictReader(open(p)))
    if rows:
        b, v = defaultdict(float), defaultdict(float)
        for r in rows:
            b[int(r["step"])] += float(r["bits"]); v[int(r["step"])] += float(r["values"])
        print(f"CSV ({len(glob.glob(os.path.join(rd, 'logs', 'xdc_codec', 'xdc_r[0-9]*.csv')))} rank files): bits/value per step "
              + " ".join(f"{s}:{b[s] / v[s]:.3f}" for s in sorted(b)))
        late = [s for s in b if s >= 506]
        if late:
            print(f"bits/value 506+: {sum(b[s] for s in late) / sum(v[s] for s in late):.4f}")
        for k in ("mom_mismatch", "basis_mismatch"):
            f = [float(r[k]) for r in rows if r[k] not in ("nan", "")]
            print(f"{k}: {len(f)} rows, all 0: {all(x == 0 for x in f)}")
    print()
