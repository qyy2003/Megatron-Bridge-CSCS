"""Brief T: summary of a wire run and its loss comparison with a reference run (login node; python3.11, no numpy).

  t_summary.py wire <run dir> [--blocks first:last[:label],...]   per-step table from logs/xdc_codec/xdc_wire_r*.csv
  t_summary.py loss <log A> <log B> [--blocks ...]                per-step printed losses of two job logs, differences

Wire table, per training step (all ranks): wire bytes per direction and class (sum over a datacenter's ranks; frames
with headers), wire bits per coded value, the entropy-counted bits per value of the codec's CSV (xdc_r*.csv), blocked
seconds (max over ranks: own head written, partner's head read, late bulk), packing and decoding seconds (max over
ranks), link busy seconds (max over ranks), step time (first exchange call to the next step's, rank 0), elements that
differ from the emulator's all-reduces (mism, sum; -1: not compared) and non-finite decodes (bad).
"""
import csv
import glob
import os
import re
import statistics
import sys


def rows_of(run, name):
    out = []
    for f in sorted(glob.glob(os.path.join(run, "logs/xdc_codec", f"{name}_r*.csv"))):
        rank = int(re.search(r"_r(\d+)\.csv$", f).group(1))
        for r in csv.DictReader(open(f)):
            r["rank"] = rank
            out.append(r)
    return out


def blocks_arg(argv):
    if "--blocks" not in argv:
        return []
    res = []
    for b in argv[argv.index("--blocks") + 1].split(","):
        f = b.split(":")
        res.append((int(f[0]), int(f[1]), f[2] if len(f) > 2 else f"{f[0]}-{f[1]}"))
    return res


def wire(run, blocks):
    W = rows_of(run, "xdc_wire")
    C = rows_of(run, "xdc")
    if not W:
        print("no xdc_wire rows in", run)
        return 1
    ent = {}
    for r in C:
        e = ent.setdefault((int(r["step"]), int(r["instance"])), [0.0, 0.0])
        e[0] += float(r["bits"])
        e[1] += float(r["values"])
    steps = sorted({int(r["step"]) for r in W})
    t0 = {int(r["step"]): float(r["t0"]) for r in W if r["rank"] == 0}
    table = []
    print("step  inst  head_MB  bulk_MB  wire_b/v  ent_b/v  blk_head_tx  blk_head_rx  blk_bulk  pack   decode  late   busy    step_s  mism  bad  ranks")
    for s in steps:
        for inst in (0, 1):
            rr = [r for r in W if int(r["step"]) == s and int(r["instance"]) == inst]
            if not rr:
                continue
            f = lambda k: [float(r[k]) for r in rr]  # noqa: E731
            hb, bb, vals = sum(f("tx_head")), sum(f("tx_bulk")), sum(f("values"))
            e = ent.get((s, inst), [float("nan"), 1.0])
            st = t0[s + 1] - t0[s] if s in t0 and s + 1 in t0 else float("nan")
            row = dict(step=s, inst=inst, head=hb, bulk=bb, wbv=8 * (hb + bb) / vals, ebv=e[0] / e[1], htx=max(f("t_head_tx")),
                       hrx=max(f("t_head_rx")), bw=max(f("t_bulk_wait")), pack=max(f("t_pack")), dec=max(f("t_decode")),
                       late=max(f("t_late")), busy=max(f("busy")), step_s=st, mism=int(sum(f("mism"))), bad=int(sum(f("bad"))),
                       n=len(rr), exch=max(f("t_exch")), values=vals, rate=sum(f("rate")))
            table.append(row)
            print(f"{s:4d}  {inst:4d}  {hb / 1e6:7.2f}  {bb / 1e6:7.2f}  {row['wbv']:8.3f}  {row['ebv']:7.3f}  {row['htx']:11.3f}  "
                  f"{row['hrx']:11.3f}  {row['bw']:8.3f}  {row['pack']:5.2f}  {row['dec']:6.2f}  {row['late']:5.2f}  {row['busy']:6.3f}  "
                  f"{st:6.2f}  {row['mism']:4d}  {row['bad']:3d}  {row['n']:5d}")
    tot = [r for r in table]
    print(f"\nall steps: mism sum {sum(r['mism'] for r in tot)} (-1 per rank and step = not compared), bad sum {sum(r['bad'] for r in tot)}, "
          f"wire bits/value {statistics.mean(r['wbv'] for r in tot):.3f}, entropy-counted {statistics.mean(r['ebv'] for r in tot):.3f}")
    T0 = None  # the first block is the reference (unlimited link): rho = capacity x T0 / wire bits per step and direction
    for a, b, label in blocks:
        rr = [r for r in table if a <= r["step"] <= b and r["step_s"] == r["step_s"]]
        if not rr:
            continue
        med = lambda k: statistics.median(r[k] for r in rr)  # noqa: E731
        bits = statistics.mean(8 * (r["head"] + r["bulk"]) for r in rr)
        if T0 is None:
            T0 = med("step_s")
        cap = statistics.mean(r["rate"] for r in rr) * 8
        hshare = statistics.mean(r["head"] / (r["head"] + r["bulk"]) for r in rr)
        print(f"TABLE {label} | rho {cap * T0 / bits if cap > 0 else float('inf'):.3f} | step {med('step_s'):.3f} s | slowdown "
              f"{100 * (med('step_s') / T0 - 1):+.1f}% | head tx {med('htx'):.3f} rx {med('hrx'):.3f} | bulk wait {med('bw'):.3f} | "
              f"mean bulk wait {statistics.mean(r['bw'] for r in rr):.3f} | wire b/v {statistics.mean(r['wbv'] for r in rr):.3f} | "
              f"ent b/v {statistics.mean(r['ebv'] for r in rr):.3f} | head share {hshare:.4f} | mean step {statistics.mean(r['step_s'] for r in rr):.3f}")
        print(f"block {label} ({a}-{b}, {len(rr) // 2} steps): step time median {med('step_s'):.3f} s, exchange calls {med('exch'):.3f} s, "
              f"blocked head tx {med('htx'):.3f} rx {med('hrx'):.3f} s, blocked bulk {med('bw'):.3f} s, busy {med('busy'):.3f} s, "
              f"wire bits per step and direction {bits:.4g} ({statistics.mean(r['wbv'] for r in rr):.3f} per value; "
              f"entropy-counted {statistics.mean(r['ebv'] for r in rr):.3f}), capacity {statistics.mean(r['rate'] for r in rr) * 8 / 1e6:.1f} Mbit/s")
        lim = [r for r in W if a <= int(r["step"]) <= b and float(r["rate"]) > 0]
        if lim:  # limited link: busy time against bytes / capacity, per rank over the block
            per = {}
            for r in lim:
                x = per.setdefault(r["rank"], [0.0, 0.0])
                x[0] += float(r["busy"])
                x[1] += (float(r["tx_head"]) + float(r["tx_bulk"])) / float(r["rate"])
            q = [x[0] / x[1] for x in per.values() if x[1] > 0]
            print(f"    busy time / (bytes / capacity) per rank over the block: min {min(q):.4f}, max {max(q):.4f} ({len(q)} ranks); "
                  f"sum of busy {sum(x[0] for x in per.values()):.1f} s, of bytes / capacity {sum(x[1] for x in per.values()):.1f} s")
    return 0


LOSS = re.compile(r"iteration\s+(\d+)/.*?lm loss: ([0-9.Ee+-]+)")


def losses(path):
    d = {}
    for line in open(path, errors="replace"):
        m = LOSS.search(line)
        if m:
            d.setdefault(int(m.group(1)), m.group(2))
    return d


def loss(a, b, blocks):
    A, B = losses(a), losses(b)
    common = sorted(set(A) & set(B))
    if not common:
        print("no common steps")
        return 1
    same = [s for s in common if A[s] == B[s]]
    diff = [(s, float(A[s]) - float(B[s])) for s in common]
    print(f"{len(common)} common steps {common[0]}-{common[-1]}: {len(same)} with identical printed loss; "
          f"max |A - B| {max(abs(d) for _, d in diff):.3e}; mean A - B {statistics.mean(d for _, d in diff):+.3e}")
    if len(common) <= 20:
        for s in common:
            print(f"  {s}: {A[s]}  {B[s]}  {float(A[s]) - float(B[s]):+.3e}")
    for x, y, label in blocks:
        dd = [d for s, d in diff if x <= s <= y]
        if dd:
            print(f"  block {label}: {len(dd)} steps, mean A - B {statistics.mean(dd):+.5f}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "wire":
        sys.exit(wire(sys.argv[2], blocks_arg(sys.argv)))
    if len(sys.argv) >= 4 and sys.argv[1] == "loss":
        sys.exit(loss(sys.argv[2], sys.argv[3], blocks_arg(sys.argv)))
    print(__doc__)
    sys.exit(2)
