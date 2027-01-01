"""Brief T2: summary of a wire run of the second round (login node; python3.11, no numpy).

  t2_summary.py steps <run dir> [first last]          per-step table (all ranks) and the stage checks R1, R2, R3
  t2_summary.py blocks <run dir> <schedule.json> [skip]   R6: one line per block of the schedule, slowdown of a limited
                                                       block against the mean of the unlimited blocks around it
  t2_summary.py traffic <run dir> <first> <last> <policy> <out.jsonl>   traffic recording (fields of t_traffic.py)

Files read, all in <run dir>/logs/xdc_codec: xdc_wire_r*.csv (one row per coded step and rank), xdc_wire_frames_r*.csv
and xdc_adam_frames_r*.csv (one row per frame sent / taken), xdc_adam_wire_r*.csv, xdc_r*.csv, xdc_adam_r*.csv
(entropy-counted bits). A step's time = first exchange call of the step to the next step's (column t0, rank 0).
Bytes per class are the frame bytes queued in the step (q_head, q_bulk: Muon and Adam part); wire bits per value are
given per kind of frame: Muon head class, Muon bulk class, Adam part.
"""
import csv
import glob
import json
import os
import re
import statistics
import sys

NAN = float("nan")


def rows_of(run, name):
    out = []
    for f in sorted(glob.glob(os.path.join(run, "logs/xdc_codec", f"{name}_r*.csv"))):
        rank = int(re.search(r"_r(\d+)\.csv$", f).group(1))
        for r in csv.DictReader(open(f)):
            r["rank"] = rank
            out.append(r)
    return out


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


class Run:
    def __init__(self, run):
        self.W = rows_of(run, "xdc_wire")
        if not self.W:
            raise SystemExit(f"no xdc_wire rows in {run}")
        self.ranks = sorted({r["rank"] for r in self.W})
        self.inst = {r["rank"]: int(r["instance"]) for r in self.W}
        self.w = {(r["rank"], int(r["step"])): r for r in self.W}
        self.steps = sorted({int(r["step"]) for r in self.W})
        self.t0 = {int(r["step"]): fl(r["t0"]) for r in self.W if r["rank"] == self.ranks[0]}
        self.F = rows_of(run, "xdc_wire_frames")
        self.FA = rows_of(run, "xdc_adam_frames")
        self.AW = {(r["rank"], int(r["step"])): r for r in rows_of(run, "xdc_adam_wire")}
        self.ent = {}  # step -> [bits, values] of the Muon matrices (entropy-counted, both datacenters)
        for r in rows_of(run, "xdc"):
            e = self.ent.setdefault(int(r["step"]), [0.0, 0.0])
            e[0] += fl(r["bits"])
            e[1] += fl(r["values"])
        self.aent = {}  # the same for the coded pieces of the Adam part
        for r in rows_of(run, "xdc_adam"):
            coded = fl(r["values"]) - fl(r["exact"])
            if coded > 0:
                e = self.aent.setdefault(int(r["step"]), [0.0, 0.0])
                e[0] += fl(r["bits"]) - 16.0 * fl(r["exact"])
                e[1] += coded
        # frame bytes per (step, kind), kind = muon head / muon bulk / adam, summed over all ranks (both directions)
        self.fb = {}
        for rows, adam in ((self.F, False), (self.FA, True)):
            for r in rows:
                if r["dir"] == "tx":
                    k = (int(r["step"]), "adam" if adam else ("head" if r["cls"] == "0" else "bulk"))
                    self.fb[k] = self.fb.get(k, 0) + int(r["bytes"]) + 20
        n = len(self.ranks)
        self.partner = {r: self.ranks[(i + n // 2) % n] for i, r in enumerate(self.ranks)}

    def step_s(self, s):
        return self.t0[s + 1] - self.t0[s] if s in self.t0 and s + 1 in self.t0 else NAN

    def col(self, s, k, inst=None):
        return [fl(self.w[(r, s)][k]) for r in self.ranks if (r, s) in self.w and (inst is None or self.inst[r] == inst)]

    def line(self, s):
        """One step, both datacenters: bytes per direction (mean of the two), times as the maximum over ranks."""
        d = {}
        vals = sum(self.col(s, "values"))
        hv = sum(self.col(s, "head_values"))
        d["q_head"] = sum(self.col(s, "q_head")) / 2 if "q_head" in self.W[0] else sum(self.col(s, "tx_head")) / 2
        d["q_bulk"] = sum(self.col(s, "q_bulk")) / 2 if "q_bulk" in self.W[0] else sum(self.col(s, "tx_bulk")) / 2
        d["bits"] = 8 * (d["q_head"] + d["q_bulk"])
        av = sum(fl(r["values"]) for (rk, st), r in self.AW.items() if st == s)
        d["values"], d["adam_values"] = vals / 2, av / 2
        two = hv < vals  # two classes for the Muon matrices
        d["bv_head"] = 8 * self.fb.get((s, "head"), 0) / hv if hv else NAN
        d["bv_bulk"] = 8 * self.fb.get((s, "bulk"), 0) / (vals - hv) if two and vals > hv else NAN
        d["bv_muon"] = 8 * (self.fb.get((s, "head"), 0) + self.fb.get((s, "bulk"), 0)) / vals if vals else NAN
        d["bv_adam"] = 8 * self.fb.get((s, "adam"), 0) / av if av else NAN
        e = self.ent.get(s)
        d["ent_muon"] = e[0] / e[1] if e and e[1] else NAN
        e = self.aent.get(s)
        d["ent_adam"] = e[0] / e[1] if e and e[1] else NAN
        for k in ("t_pack", "t_head_tx", "t_head_rx", "t_bulk_wait", "t_decode", "t_late", "busy", "t_exch"):
            d[k] = max(self.col(s, k))
        d["a_wait"] = max([fl(r["t_wait"]) for (rk, st), r in self.AW.items() if st == s] or [0.0])
        d["a_pack"] = max([fl(r["t_pack"]) + fl(r["t_decode"]) for (rk, st), r in self.AW.items() if st == s] or [0.0])
        d["waits"] = max(self.col(s, "waits")) if "waits" in self.W[0] else NAN
        d["mism"] = int(sum(self.col(s, "mism"))) + sum(int(r["mism"]) for (rk, st), r in self.AW.items() if st == s)
        d["bad"] = int(sum(self.col(s, "bad")))
        d["rate"] = sum(self.col(s, "rate", 0)) * 8  # bit/s per direction: head class shares of datacenter 0 sum to 1
        d["step_s"] = self.step_s(s)
        d["head_share"] = d["q_head"] / (d["q_head"] + d["q_bulk"]) if d["q_head"] + d["q_bulk"] else NAN
        return d


def med(xs):
    xs = [x for x in xs if x == x]
    return statistics.median(xs) if xs else NAN


def mean(xs):
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else NAN


def steps_cmd(run, a=None, b=None):
    R = Run(run)
    ss = [s for s in R.steps if (a is None or s >= a) and (b is None or s <= b)]
    print("step  head_MB bulk_MB  b/v: m.head m.bulk  adam | ent: muon  adam | wait: head  bulk  adam | pack   dec  late | busy   step_s waits mism bad")
    L = {}
    for s in ss:
        d = L[s] = R.line(s)
        print(f"{s:4d}  {d['q_head'] / 1e6:7.2f} {d['q_bulk'] / 1e6:7.2f}      {d['bv_head']:6.2f} {d['bv_bulk']:6.2f} {d['bv_adam']:5.2f} |"
              f"     {d['ent_muon']:5.2f} {d['ent_adam']:5.2f} |      {d['t_head_rx']:5.3f} {d['t_bulk_wait']:5.3f} {d['a_wait']:5.3f} |"
              f" {d['t_pack']:4.2f} {d['t_decode']:5.2f} {d['t_late']:5.2f} | {d['busy']:5.2f}  {d['step_s']:6.2f} {d['waits']:5.0f} {d['mism']:4d} {d['bad']:3d}")
    tot = [L[s] for s in ss]
    print(f"\nall steps: mism sum {sum(d['mism'] for d in tot)} (negative: not compared), bad sum {sum(d['bad'] for d in tot)}; "
          f"wire bits per value: Muon head {mean(d['bv_head'] for d in tot):.3f}, Muon bulk {mean(d['bv_bulk'] for d in tot):.3f}, "
          f"Muon all {mean(d['bv_muon'] for d in tot):.3f} (entropy-counted {mean(d['ent_muon'] for d in tot):.3f}), Adam part "
          f"{mean(d['bv_adam'] for d in tot):.3f} (entropy-counted {mean(d['ent_adam'] for d in tot):.3f}); packing max over ranks "
          f"median {med(d['t_pack'] for d in tot):.3f} s, decoding {med(d['t_decode'] for d in tot):.3f} s, late part "
          f"{med(d['t_late'] for d in tot):.3f} s; Adam pack + decode {med(d['a_pack'] for d in tot):.3f} s")
    # R3: blocking waits for the head per step and rank
    if "waits" in R.W[0]:
        w = [int(fl(R.w[(r, s)]["waits"])) for r in R.ranks for s in ss if (r, s) in R.w]
        print(f"R3: blocking waits for head frames per step and rank: min {min(w)}, max {max(w)} "
              f"(frames per step and rank: {sorted({int(R.w[(r, s)]['frames']) for r in R.ranks for s in ss if (r, s) in R.w})})")
    # R1: limited steps: per rank, busy time against bytes / capacity; slowest against mean pair
    lim = [s for s in ss if any(fl(R.w[(r, s)]["rate"]) > 0 for r in R.ranks if (r, s) in R.w)]
    lim = lim[1:]  # the first limited step's interval starts on the old segment
    if lim:
        per, need = {}, {}
        for r in R.ranks:
            for s in lim:
                x = R.w.get((r, s))
                if x is None or fl(x["rate"]) <= 0:
                    continue
                rb = fl(x["rate_bulk"]) if "rate_bulk" in x else fl(x["rate"])
                per.setdefault(r, [0.0, 0.0])
                per[r][0] += fl(x["busy"])
                per[r][1] += fl(x["tx_head"]) / fl(x["rate"]) + (fl(x["tx_bulk"]) / rb if rb > 0 else 0.0)
                need.setdefault(s, {})[r] = fl(x["q_head"]) / fl(x["rate"]) + (fl(x["q_bulk"]) / rb if rb > 0 else 0.0) \
                    if "q_head" in x else fl(x["tx_head"]) / fl(x["rate"]) + fl(x["tx_bulk"]) / rb
        q = [v[0] / v[1] for v in per.values() if v[1] > 0]
        print(f"R1: limited steps {lim[0]}-{lim[-1]}: busy time / (bytes / capacity) per rank: min {min(q):.4f}, max {max(q):.4f} "
              f"({len(q)} ranks)")
        ratio = [max(v.values()) / statistics.mean(v.values()) for v in need.values() if v]
        low = [min(v.values()) / statistics.mean(v.values()) for v in need.values() if v]
        print(f"R1: time a rank pair needs for its step's bytes at its share of the capacity (queued bytes per class / rate per "
              f"class): slowest pair / mean pair per step: median {med(ratio):.4f}, max {max(ratio):.4f}; fastest / mean median "
              f"{med(low):.4f}; mean pair {mean(statistics.mean(v.values()) for v in need.values()):.3f} s")
        bs = {}
        for r in R.ranks:
            for s in lim:
                if (r, s) in R.w:
                    bs.setdefault(s, {})[r] = fl(R.w[(r, s)]["busy"])
        ratio = [max(v.values()) / statistics.mean(v.values()) for v in bs.values() if v]
        print(f"R1: logged busy time per step: slowest pair / mean pair median {med(ratio):.4f}, max {max(ratio):.4f}; "
              f"mean {mean(statistics.mean(v.values()) for v in bs.values()):.3f} s")
    # R2: slack of the bulk frames = needed on the receiving rank - queued on the sending rank
    slack(R, ss)
    return 0


def slack(R, ss, quiet=False):
    """Bulk frames (Muon: F cls 1; Adam part with a lag: FA cls 1): receiver's need time - sender's queue time."""
    out = {}
    for rows, kind in ((R.F, "muon"), (R.FA, "adam")):
        tx = {(r["rank"], int(r["step"]), int(r["seq"])): r for r in rows if r["dir"] == "tx" and r["cls"] == "1"}
        rx = {(r["rank"], int(r["step"]), int(r["seq"])): r for r in rows if r["dir"] == "rx" and r["cls"] == "1"}
        sl, bad = [], 0
        for (rk, s, q), t in tx.items():
            if s not in ss or s + 1 not in R.t0 or s not in R.t0:
                continue
            x = rx.get((R.partner[rk], s, q))
            if x is None:
                continue
            if int(x["bytes"]) != int(t["bytes"]):
                bad += 1
            st = R.step_s(s)
            sl.append(((fl(x["t_a"]) - fl(t["t_a"])) / st, fl(x["t_a"]) - fl(t["t_a"]), fl(x["waited"]), s, q))
        if sl:
            out[kind] = sl
            if not quiet:
                rel = [x[0] for x in sl]
                print(f"R2 ({kind} bulk frames, {len(sl)}; {bad} with a byte count that does not match the partner's): slack "
                      f"(needed by the receiver - queued by the sender) / step time: median {med(rel):.4f}, min {min(rel):.4f}, "
                      f"max {max(rel):.4f}; seconds median {med(x[1] for x in sl):.3f}; frames the receiver waited for "
                      f"(> 1 ms): {sum(x[2] > 1e-3 for x in sl)}")
                bys = {}
                for x in sl:
                    bys.setdefault(x[4], []).append(x[0])
                print("    by frame number in the step: " + ", ".join(f"{q % (1 << 14)}{'a' if q >= (1 << 14) else ''}: {med(v):.3f}"
                                                                      for q, v in sorted(bys.items())))
    return out


def blocks_cmd(run, sched, skip=10):
    R = Run(run)
    S = json.load(open(sched))
    segs = S["segments"]
    last = R.steps[-1] - 1
    first = segs[0]["step"]
    B = []
    for i, g in enumerate(segs):
        a = g["step"]
        b = segs[i + 1]["step"] - 1 if i + 1 < len(segs) else last
        use = [s for s in range(a + 1, b + 1) if s >= first + skip and s in R.t0 and s + 1 in R.t0]  # not the block's first step
        if not use:
            continue
        L = [R.line(s) for s in use]
        B.append(dict(a=a, b=b, mbit=g.get("mbit") or 0.0, delay=g.get("delay_ms") or 0.0, n=len(use), L=L,
                      step=med(d["step_s"] for d in L), mean_step=mean(d["step_s"] for d in L)))
    sl = slack(R, set(R.steps), quiet=True)
    print(f"run {os.path.basename(run.rstrip('/'))}\nschedule {sched}; first {skip} steps of the job and the first step of every block left out")
    pool = med(d["step_s"] for b in B if b["mbit"] <= 0 and b["delay"] <= 0 for d in b["L"])
    npool = sum(b["n"] for b in B if b["mbit"] <= 0 and b["delay"] <= 0)
    print(f"pooled T0 = median over the {npool} unlimited steps of the job: {pool:.3f} s")
    print("| steps | capacity Mbit/s | delay ms | ρ | step s (median) | slowdown | T0 around | ρ, pooled T0 | slowdown, pooled T0 | head wait s | bulk wait s | Adam wait s | "
          "busy s | wire bits / step and direction | head share | b/v Muon head / bulk / Adam | entropy-counted Muon / Adam | waits | "
          "bulk slack / step | mism |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    res = []
    for i, b in enumerate(B):
        L = b["L"]
        unl = b["mbit"] <= 0 and b["delay"] <= 0
        prev = next((x for x in reversed(B[:i]) if x["mbit"] <= 0 and x["delay"] <= 0), None)
        nxt = next((x for x in B[i + 1:] if x["mbit"] <= 0 and x["delay"] <= 0), None)
        around = [x["step"] for x in (prev, nxt) if x is not None]
        T0 = b["step"] if unl else (statistics.mean(around) if around else NAN)
        bits = mean(d["bits"] for d in L)
        rho = b["mbit"] * 1e6 * T0 / bits if b["mbit"] > 0 else float("inf")
        slw = 100 * (b["step"] / T0 - 1) if not unl else 0.0
        ss = {d_s for d_s in range(b["a"] + 1, b["b"] + 1)}
        rel = [x[0] for k in sl for x in sl[k] if x[3] in ss and k == "muon"]
        rho_p = b["mbit"] * 1e6 * pool / bits if b["mbit"] > 0 else float("inf")
        slw_p = 100 * (b["step"] / pool - 1)
        res.append(dict(a=b["a"], b=b["b"], rho=rho, step=b["step"], slow=slw, T0=T0, bits=bits, unl=unl, delay=b["delay"],
                        head_share=mean(d["head_share"] for d in L), rho_p=rho_p, slow_p=slw_p, pool=pool, mbit=b["mbit"],
                        head_wait=med(d["t_head_rx"] for d in L), bulk_wait=med(d["t_bulk_wait"] for d in L),
                        adam_wait=med(d["a_wait"] for d in L), busy=med(d["busy"] for d in L),
                        mean_bulk_wait=mean(d["t_bulk_wait"] for d in L), n=b["n"]))
        print(f"| {b['a']}–{b['b']} ({b['n']}) | {b['mbit'] if b['mbit'] > 0 else 'unlimited'} | {b['delay']:g} | "
              f"{rho:.3f} | {b['step']:.3f} | {'' if unl else f'{slw:+.1f}%'} | {'' if unl else f'{T0:.3f}'} | {rho_p:.3f} | {slw_p:+.1f}% | "
              f"{med(d['t_head_rx'] for d in L):.3f} | {med(d['t_bulk_wait'] for d in L):.3f} | {med(d['a_wait'] for d in L):.3f} | "
              f"{med(d['busy'] for d in L):.3f} | {bits:.4g} | {mean(d['head_share'] for d in L):.4f} | "
              f"{mean(d['bv_head'] for d in L):.2f} / {mean(d['bv_bulk'] for d in L):.2f} / {mean(d['bv_adam'] for d in L):.2f} | "
              f"{mean(d['ent_muon'] for d in L):.2f} / {mean(d['ent_adam'] for d in L):.2f} | {max(d['waits'] for d in L):.0f} | "
              f"{med(rel):.3f} | {sum(d['mism'] for d in L)} |")
    print("JSON " + json.dumps(res))
    return 0


def traffic_cmd(run, a, b, policy, out):
    """One line per training step, datacenter and class (fields of round one's t_traffic.py; class by frame kind)."""
    R = Run(run)
    fr = {}
    for rows, adam in ((R.F, False), (R.FA, True)):
        for r in rows:
            fr.setdefault((r["rank"], int(r["step"]), r["dir"]), []).append((("adam_" if adam else "") + ("head" if r["cls"] == "0" else "bulk"),
                                                                            int(r["seq"]), int(r["bytes"]) + 20, fl(r["t_a"])))
    n = 0
    with open(out, "w") as fo:
        for s in range(a, b + 1):
            if not all((r, s - 1) in R.w and (r, s) in R.w and (r, s + 1) in R.w for r in R.ranks):
                continue
            for dc in (0, 1):
                rr = [r for r in R.ranks if R.inst[r] == dc]
                start = {r: fl(R.w[(r, s - 1)]["t0"]) + fl(R.w[(r, s - 1)]["t_exch"]) for r in rr}
                nxt = mean(fl(R.w[(r, s + 1)]["t0"]) - start[r] for r in rr)
                comp = mean(fl(R.w[(r, s)]["t0"]) - start[r] for r in rr)
                exch = mean(fl(R.w[(r, s)]["t_exch"]) for r in rr)
                cyc = fl(R.w[(rr[0], s + 1)]["t0"]) - fl(R.w[(rr[0], s)]["t0"])
                for cls in ("head", "bulk", "adam_head", "adam_bulk"):
                    by, ready, need = 0, [], []
                    for r in rr:
                        for c, q, nb, t in fr.get((r, s, "tx"), []):
                            if c == cls:
                                by += nb
                                ready.append((t - start[r], nb))
                        for c, q, nb, t in fr.get((R.partner[r], s, "rx"), []):  # when the other side asked for this rank's frame
                            if c == cls:
                                need.append((t - start[r], nb))
                    if not by:
                        continue
                    wm = lambda v: sum(x * w for x, w in v) / sum(w for _, w in v) if v else NAN  # noqa: E731
                    fo.write(json.dumps(dict(policy=policy, step=s, dc=dc, **{"class": cls}, ranks=len(rr), bytes=by,
                                             frames=len(ready), ready_s=round(wm(ready), 4), ready_max_s=round(max(x for x, _ in ready), 4),
                                             deadline_s=round(wm(need), 4) if need else None,
                                             deadline_min_s=round(min(x for x, _ in need), 4) if need else None,
                                             compute_s=round(comp, 4), exchange_s=round(exch, 4), next_first_call_s=round(nxt, 4),
                                             cycle_s=round(cyc, 4))) + "\n")
                    n += 1
    print(f"{out}: {n} lines, steps {a}-{b}, {len(R.ranks)} ranks")
    return 0


if __name__ == "__main__":
    v = sys.argv
    if len(v) >= 3 and v[1] == "steps":
        sys.exit(steps_cmd(v[2], int(v[3]) if len(v) > 3 else None, int(v[4]) if len(v) > 4 else None))
    if len(v) >= 4 and v[1] == "blocks":
        sys.exit(blocks_cmd(v[2], v[3], int(v[4]) if len(v) > 4 else 10))
    if len(v) >= 7 and v[1] == "traffic":
        sys.exit(traffic_cmd(v[2], int(v[3]), int(v[4]), v[5], v[6]))
    print(__doc__)
    sys.exit(2)
