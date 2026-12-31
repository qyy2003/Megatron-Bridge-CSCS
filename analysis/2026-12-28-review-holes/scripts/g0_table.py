#!/usr/bin/env python3
"""Brief G0 (the early dip): per 20-step block over 501-700, for each run resumed from the seed-0 control's step 500,
the paired train-loss gap against the control 5566130 beside measures of the oscillation (hop) along the run's own
trajectory: |G|^2 of the Muon part, the momentum cosine cos(G_t, M_{t-1}), the whole lag-1 / lag-2 cosines where a
gradient recorder ran, and the monitor's uphill shares of the rank bins rank 1, <= 1%, 1-2%, 2-5%. Then, across the
runs, the dip (mean gap 501-600, smallest 20-step block) against the change of each measure. Standard library only
(python3.11, login node, about a minute).

    cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
    python3.11 -B analysis/2026-12-28-review-holes/scripts/g0_table.py [--ctlrec JOB] [--ref 5553596] \\
        [--runs B=5598743,E=5690625,S=5707572,SB=5726057,damp=5708349] [--ctl 5566130] [--range 501-700] \\
        [--damprec JOB] [--block 20] [--csv analysis/2026-12-28-review-holes/data/g0_blocks.csv]

Sources (run directory from the job log's name, seed_table.run_dir_of):
- paired gap: lm loss of the job logs (run_table.parse), per step run - control on the same batches, block mean;
  no Newey-West s.e. is printed (single runs: the seed spread 0.0008 is the resolution).
- codec runs: <run>/logs/xdc_codec/xdc_r*.csv (every coded step from 502; the warm-up step 501 is exchanged exactly
  and not logged). Per step, instance-0 rows summed over ranks and kinds (122 parts, 518,062,080 values = the 101
  Muon matrices of the recorder): G2 = |G_t|^2 with G_t the exact (uncoded) gradient sum of the instances at the
  coded run's weights, M2 = |M*_{t-1}|^2 with M* the shadow momentum built from those exact gradients
  (xdc_codec.before_step: mstar_new = lerp(mstar, c G, 1 - mu), M2 = |mstar| before this step's update, c = the clip
  factor = 1 here: grad norm <= 0.24 < clip_grad 1.0). Hence <G_t, M*_{t-1}> = (M2_{t+1} - b^2 M2_t - (1-b)^2 G2_t)
  / (2 b (1-b)), b = muon_momentum 0.95. The same identity holds to 2e-8 on the full recorder's mm / gm / gg
  (5553596), so this is the recorder's gm on the coded trajectory.
- recorder runs (--ctlrec: the control rerun with GRADSTAT=norms GRADSTAT_LAGS=1,2; --ref: 5553596, full recorder,
  same seed and batches but a trajectory that left 5566130's at step 3): seed_table.LagRecord / lag_block (whole
  lag-1 / lag-2 cosine, |G|^2 = sum gg over the tracked Muon matrices of instance 0) and mm / gm read here
  (M = momentum before the step).
- uphill shares: monitor log (MUON_SPECTRAL=adapt:0:1) through seed_table.Adapt / pingpong_front.window_stats,
  pooled over the block (sum uphill / sum dirs_after). Runs from the checkpoint restart the monitor, whose first line
  (501) scores nothing, so every indicator's first block is 502-520 for all runs (the gap's is 501-520).
- cos(G, M) per block, pooled like the whole lag cosine: sum_t <G_t, M_{t-1}> / sqrt(sum_t |G_t|^2 sum_t |M_{t-1}|^2).

Blocks a source does not cover print "n/a (reason)"; nothing is filled in.
"""
import argparse
import csv
import glob
import math
import os
import sys
from collections import defaultdict

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-24-horizon-seeds/scripts"))
import seed_table as st  # noqa: E402

pf, rt = st.pf, st.rt
BETA = 0.95
TOP = (0, 1, 2, 3)  # rank 1, to 1%, 1-2%, 2-5%


# ---------------------------------------------------------------- codec CSVs: |G|^2 and |M*|^2 per step

class Codec:
    def __init__(self, run_dir):
        files = sorted(glob.glob(os.path.join(run_dir, "logs", "xdc_codec", "xdc_r*.csv")))
        if not files:
            raise st.NotCovered(f"no codec CSVs in {run_dir}/logs/xdc_codec")
        self.G, self.M, self.eG = defaultdict(float), defaultdict(float), defaultdict(float)
        G1, M1 = defaultdict(float), defaultdict(float)
        rows, parts, vals = defaultdict(int), defaultdict(int), defaultdict(int)
        for f in files:
            for r in csv.DictReader(open(f)):
                s, i = int(r["step"]), int(r["instance"])
                if i == 0:
                    self.G[s] += float(r["G2"])
                    self.M[s] += float(r["M2"])
                    self.eG[s] += float(r["eG2"])
                    rows[s] += 1
                    parts[s] += int(r["parts"])
                    vals[s] += int(r["values"])
                else:
                    G1[s] += float(r["G2"])
                    M1[s] += float(r["M2"])
        self.steps = sorted(self.G)
        self.checks = {
            "files": len(files), "steps": f"{self.steps[0]}-{self.steps[-1]} ({len(self.steps)})",
            "rows/step": sorted(set(rows.values())), "parts/step": sorted(set(parts.values())),
            "values/step": sorted(set(vals.values())),
            "inst1 rel diff G2": max(abs(G1[s] - self.G[s]) / self.G[s] for s in self.steps if s in G1),
            "inst1 rel diff M2": max(abs(M1[s] - self.M[s]) / self.M[s] for s in self.steps if s in M1),
        }

    def gm(self, t):
        """<G_t, M*_{t-1}> from the shadow-momentum recursion (needs M2 at t and t + 1)."""
        if t not in self.G or t + 1 not in self.M:
            return None
        b = BETA
        return (self.M[t + 1] - b * b * self.M[t] - (1 - b) ** 2 * self.G[t]) / (2 * b * (1 - b))

    def block(self, lo, hi):
        miss = [t for t in range(lo, hi + 1) if self.gm(t) is None]
        if miss:
            raise st.NotCovered(f"codec steps {st.ranges(miss)} missing")
        n = hi - lo + 1
        G = sum(self.G[t] for t in range(lo, hi + 1))
        M = sum(self.M[t] for t in range(lo, hi + 1))
        X = sum(self.gm(t) for t in range(lo, hi + 1))
        eG = sum(self.eG[t] for t in range(lo, hi + 1))
        return {"G2": G / n, "cosGM": X / math.sqrt(G * M), "eG": math.sqrt(eG / G)}


# ---------------------------------------------------------------- gradient recorder: lags (seed_table) + mm / gm

class Recorder:
    def __init__(self, run_dir):
        self.lag = st.LagRecord(run_dir)
        self.kind = self.lag.kind
        nd, sd = os.path.join(run_dir, "logs", "gradnorms"), os.path.join(run_dir, "logs", "gradstat")
        files = sorted(glob.glob(os.path.join(nd if self.kind == "norms" else sd, "*_r*_s*.npz")))
        self.mg = defaultdict(lambda: [0.0, 0.0, 0.0, 0])  # step -> [gg, mm, gm, count] over matrices with finite mm, gm
        for path in files:
            z = st.load_npz(path)
            inst = int(z["instance"][1][0]) if "instance" in z else 0
            if inst != 0:
                continue
            (T, P, F), data = z["data"]
            fields = list(z["fields"][1])
            if "mm" not in fields or "gm" not in fields:
                raise st.NotCovered(f"{path} has no mm / gm fields")
            ig, im, ix = fields.index("gg"), fields.index("mm"), fields.index("gm")
            for t, s in enumerate(z["steps"][1]):
                acc = self.mg[s]
                for p in range(P):
                    o = (t * P + p) * F
                    g, m, x = data[o + ig], data[o + im], data[o + ix]
                    if st.fin(m) and st.fin(x) and st.fin(g):
                        acc[0] += g
                        acc[1] += m
                        acc[2] += x
                        acc[3] += 1
        counts = {v[3] for v in self.mg.values()}
        self.checks = dict(self.lag.checks(), mm_gm_matrices_per_step=sorted(counts))

    def block(self, lo, hi):
        o = st.lag_block(self.lag, lo, hi)
        miss = [t for t in range(lo, hi + 1) if t not in self.mg]
        if miss:
            raise st.NotCovered(f"recorder steps {st.ranges(miss)} missing")
        G = sum(self.mg[t][0] for t in range(lo, hi + 1))
        M = sum(self.mg[t][1] for t in range(lo, hi + 1))
        X = sum(self.mg[t][2] for t in range(lo, hi + 1))
        return {"G2": o["G2"], "cosGM": X / math.sqrt(G * M), "wl1": o["wl1"], "wl2": o["wl2"], "note": o["note"]}


# ---------------------------------------------------------------- one run

class Run:
    def __init__(self, label, job, need_codec=False, need_rec=False):
        self.label, self.job = label, job
        self.log = st.job_log(job)
        self.dir = st.run_dir_of(self.log)
        self.it = rt.parse(self.log)[0]
        self.err = {}
        self.codec = self.rec = self.ad = None
        if need_codec:
            try:
                self.codec = Codec(self.dir)
            except st.NotCovered as e:
                self.err["codec"] = e
        if need_rec:
            try:
                self.rec = Recorder(self.dir)
            except st.NotCovered as e:
                self.err["rec"] = e
        try:
            self.ad = st.Adapt(self.log, 20)
        except st.NotCovered as e:
            self.err["ad"] = e

    def osc(self, lo, hi):
        """Oscillation measures over steps lo..hi (lo >= 502)."""
        out = {}
        src = self.codec or self.rec
        if src is not None:
            try:
                out.update(src.block(lo, hi))
            except st.NotCovered as e:
                out["err_g"] = str(e)
        else:
            out["err_g"] = str(self.err.get("codec") or self.err.get("rec") or "no |G|^2 source")
        if self.ad is not None:
            try:
                w = self.ad.window(lo, hi)
                out["up"] = [w["uphill"][b] for b in TOP]
            except st.NotCovered as e:
                out["err_u"] = str(e)
        else:
            out["err_u"] = f"no monitor ({self.err['ad']})"
        return out

    def gap(self, ctl, lo, hi):
        miss = [s for s in range(lo, hi + 1) if s not in self.it or s not in ctl]
        if miss:
            return None
        return sum(float(self.it[s][0]) - float(ctl[s][0]) for s in range(lo, hi + 1)) / (hi - lo + 1)


def f(x, spec):
    return "n/a" if x is None else format(x, spec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="B=5598743,E=5690625,S=5707572,SB=5726057,damp=5708349")
    ap.add_argument("--ctl", default="5566130", help="paired control (loss, monitor)")
    ap.add_argument("--ctlrec", default=None, help="control rerun with the gradient-norm recorder (|G|^2, lags, mm/gm)")
    ap.add_argument("--ref", default="5553596", help="uncoded reference with the full recorder (other trajectory)")
    ap.add_argument("--damprec", default=None, help="rerun of the damp run with the recorder (its |G|^2, lags, cos)")
    ap.add_argument("--range", default="501-700")
    ap.add_argument("--block", type=int, default=20)
    ap.add_argument("--dip", default="501-600", help="window of the dip (gap) and of the pooled changes")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    first, last = (int(x) for x in a.range.split("-"))
    d0, d1 = (int(x) for x in a.dip.split("-"))
    blocks = [(lo, min(lo + a.block - 1, last)) for lo in range(first, last + 1, a.block)]
    ind = lambda lo: max(lo, 502)  # noqa: E731  first indicator step (monitor / codec log from 502)

    ctl = Run("ctl", a.ctl)
    runs = [Run(lab, job, need_codec=(lab != "damp")) for lab, job in (s.split("=") for s in a.runs.split(","))]
    crec = Run("ctl-rerun", a.ctlrec, need_rec=True) if a.ctlrec else None
    ref = Run("ref", a.ref, need_rec=True) if a.ref else None
    drec = Run("damp-rerun", a.damprec, need_rec=True) if a.damprec else None
    extra = [x for x in (crec, drec, ref) if x is not None]
    ctl_g = crec if (crec is not None and crec.rec is not None) else ref  # |G|^2 / cos source of the control

    # ---- checks
    print("### Sources and checks\n")
    for r in [ctl] + runs + extra:
        s0 = min(r.it)
        c0 = ctl.it.get(s0)
        exact = c0 is not None and r.it[s0][:2] == c0[:2]
        line = (f"- {r.label} ({r.job}): steps {min(r.it)}-{max(r.it)} in the job log; first step {s0} lm/mtp "
                f"{r.it[s0][0]} / {r.it[s0][1]} vs control {c0[0] if c0 else 'n/a'} / {c0[1] if c0 else 'n/a'} "
                f"({'exact' if exact else 'NOT EXACT'}); skipped {max(v[2] for v in r.it.values())}, "
                f"nan {max(v[3] for v in r.it.values())}")
        if r is not ctl:
            both = [s for s in range(first, last + 1) if s in r.it and s in ctl.it]
            eq = sum(r.it[s][:2] == ctl.it[s][:2] for s in both)
            dmax = max(both, key=lambda s: abs(float(r.it[s][0]) - float(ctl.it[s][0])))
            line += (f"; {first}-{last}: {len(both)} common steps, {eq} equal to every printed digit, largest |diff| "
                     f"{float(r.it[dmax][0]) - float(ctl.it[dmax][0]):+.6f} at {dmax}")
        print(line)
        if r.codec is not None:
            print(f"  codec CSV: {r.codec.checks}")
        if r.rec is not None:
            print(f"  recorder: {r.rec.checks}")
        if r.ad is not None:
            print(f"  monitor: {r.ad.dir} K {r.ad.K} offset {r.ad.offset} steps {r.ad.first}-{r.ad.last}")
        for k, e in r.err.items():
            print(f"  {k}: not available ({e})")
    if drec is not None:
        dmp = next((r for r in runs if r.label == "damp"), None)
        if dmp is not None:
            both = [s for s in range(first, last + 1) if s in drec.it and s in dmp.it]
            eq = sum(drec.it[s][:2] == dmp.it[s][:2] for s in both)
            dmax = max(both, key=lambda s: abs(float(drec.it[s][0]) - float(dmp.it[s][0])))
            print(f"- damp-rerun against the original damp run {dmp.job}: {len(both)} common steps, {eq} equal to every "
                  f"printed digit, largest |diff| {float(drec.it[dmax][0]) - float(dmp.it[dmax][0]):+.6f} at {dmax}")
    # units: at step 502 every run resumed from step 500 has the control's weights after the exact step 501
    if crec is not None and crec.rec is not None and 502 in crec.rec.mg:
        gg, mm = crec.rec.mg[502][0], crec.rec.mg[502][1]
        print(f"- units at step 502 (same weights in every run up to run-to-run noise): control rerun recorder "
              f"|G|^2 {gg:.6g}, |M|^2 {mm:.6g}; codec CSVs " + ", ".join(
                  f"{r.label} G2 {r.codec.G[502]:.6g} ({r.codec.G[502] / gg:.4f}), M2 {r.codec.M[502]:.6g} "
                  f"({r.codec.M[502] / mm:.4f})" for r in runs if r.codec is not None))
    print()

    # ---- per-block table
    rows = []
    head = ["block", "run", "gap (run − ctl)", "|G|² Muon", "|G|² / ctl", "cos(G_t, M_t−1)", "Δcos vs ctl",
            "lag-1 / lag-2", "uphill rank 1 / ≤1% / 1–2% / 2–5%"]
    print(f"### Per {a.block}-step block (indicators from step 502; |G|² and cos of the control from "
          f"{ctl_g.label} {ctl_g.job if ctl_g else ''})\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for lo, hi in blocks:
        cg = ctl_g.osc(ind(lo), hi) if ctl_g is not None else {}
        cu = ctl.osc(ind(lo), hi)
        for r in [ctl] + runs + extra:
            o = r.osc(ind(lo), hi) if r is not ctl else dict(cg, **{k: v for k, v in cu.items() if k in ("up", "err_u")})
            g = r.gap(ctl.it, lo, hi) if r is not ctl else 0.0
            G2, cos = o.get("G2"), o.get("cosGM")
            rat = G2 / cg["G2"] if (G2 is not None and cg.get("G2")) else None
            dcos = cos - cg["cosGM"] if (cos is not None and cg.get("cosGM") is not None) else None
            lag = f"{o['wl1']:+.3f} / {o['wl2']:+.3f}" if "wl1" in o else "not recorded"
            up = " / ".join(f"{x:.3f}" for x in o["up"]) if "up" in o else f"n/a ({o.get('err_u', '')[:40]})"
            G2s = f"{G2:.5f}" if G2 is not None else f"n/a ({o.get('err_g', '')[:40]})"
            lab = f"{r.label} ({r.job})" + (" [ctl: loss, monitor; |G|², cos from " + (ctl_g.label if ctl_g else "none") + "]"
                                             if r is ctl else "")
            print(f"| {lo}-{hi} | {lab} | {f(g, '+.4f')} | {G2s} | {f(rat, '.3f')} | {f(cos, '+.3f')} | "
                  f"{f(dcos, '+.3f')} | {lag} | {up} |")
            rows.append({"block": f"{lo}-{hi}", "run": r.label, "job": r.job, "gap": g, "G2": G2, "G2_ratio_ctl": rat,
                         "cosGM": cos, "dcosGM": dcos, "lag1": o.get("wl1"), "lag2": o.get("wl2"),
                         **{f"up_{pf.BINS[b]}": (o["up"][i] if "up" in o else None) for i, b in enumerate(TOP)}})
    print()

    # ---- across runs: dip against the change of each measure over the dip window
    print(f"### Dip against the change of the oscillation measures ({d0}-{d1}; indicators pooled over {ind(d0)}-{d1}, "
          f"changes = run − control on the same steps; control |G|², cos from {ctl_g.label if ctl_g else 'none'})\n")
    cg = ctl_g.osc(ind(d0), d1) if ctl_g is not None else {}
    cu = ctl.osc(ind(d0), d1)
    gfirst = ctl_g.osc(ind(first), first + a.block - 1) if ctl_g is not None else {}
    glast = ctl_g.osc(d1 - a.block + 1, d1) if ctl_g is not None else {}
    head = ["run", f"mean gap {d0}-{d1}", "smallest block gap (block)", f"|G|² run / ctl − 1", f"Δcos(G,M)",
            "Δlag-1 / Δlag-2", "Δuphill rank 1 / ≤1% / 1–2% / 2–5%", "codec e_G (rms)"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    if cg.get("G2"):
        print(f"| control (|G|² {cg['G2']:.5f}, cos {cg['cosGM']:+.3f}, lag-1 / lag-2 "
              + (f"{cg['wl1']:+.3f} / {cg['wl2']:+.3f}" if "wl1" in cg else "n/a")
              + f"; uphill {' / '.join(f'{x:.3f}' for x in cu['up'])}) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |")
    summ = []
    for r in runs:
        gd = r.gap(ctl.it, d0, d1)
        bl = [(r.gap(ctl.it, lo, hi), f"{lo}-{hi}") for lo, hi in blocks]
        bl = [x for x in bl if x[0] is not None]
        mn = min(bl) if bl else (None, "")
        src = drec if (r.label == "damp" and drec is not None) else r  # damp: measures from its recorder rerun
        o = src.osc(ind(d0), d1)
        if src is not r:
            o.pop("err_u", None)
        dG = o["G2"] / cg["G2"] - 1 if (o.get("G2") and cg.get("G2")) else None
        dl = (o["wl1"] - cg["wl1"], o["wl2"] - cg["wl2"]) if ("wl1" in o and "wl1" in cg) else None
        dc = o["cosGM"] - cg["cosGM"] if (o.get("cosGM") is not None and cg.get("cosGM") is not None) else None
        du = [x - y for x, y in zip(o["up"], cu["up"])] if ("up" in o and "up" in cu) else None
        print(f"| {r.label} ({r.job}) | {f(gd, '+.4f')} | {f(mn[0], '+.4f')} ({mn[1]}) | {f(dG, '+.3f')} | "
              f"{f(dc, '+.3f')} | " + (f"{dl[0]:+.3f} / {dl[1]:+.3f}" if dl else "not recorded") + " | " + (" / ".join(f"{x:+.3f}" for x in du) if du else "n/a (no monitor)") +
              f" | {f(o.get('eG'), '.3f')} |" + (f" ← |G|², cos from {src.label} {src.job}" if src is not r else ""))
        summ.append((r.label, gd, mn[0], dG, dl, dc, du))
    print()

    # rank orderings across the runs that have each measure
    if len(summ) >= 3:
        def ranks(v):
            o = sorted(range(len(v)), key=lambda i: v[i])
            rk = [0] * len(v)
            for k, i in enumerate(o):
                rk[i] = k + 1
            return rk

        def spearman(x, y):
            rx, ry = ranks(x), ranks(y)
            n = len(x)
            return 1 - 6 * sum((p - q) ** 2 for p, q in zip(rx, ry)) / (n * (n * n - 1))

        meas = {"|G|² fall (−(run/ctl − 1))": lambda s: None if s[3] is None else -s[3],
                "Δcos(G,M) (toward 0 = weaker)": lambda s: s[5],
                "Δlag-1 (toward 0 = weaker)": lambda s: None if s[4] is None else s[4][0]}
        for i, nm in enumerate(("rank 1", "≤1%", "1–2%", "2–5%")):
            meas[f"uphill drop {nm} (−Δ)"] = (lambda i: lambda s: None if s[6] is None else -s[6][i])(i)
        print("Spearman rank correlation, across the runs that have the measure, of the dip size (−mean gap; −smallest "
              "block) with the measure's weakening (positive = the deeper dip goes with the weaker oscillation; with "
              "n = 4 or 5 runs only values near ±1 stand out):\n")
        for nm, fn in meas.items():
            have = [s for s in summ if s[1] is not None and fn(s) is not None]
            if len(have) < 3:
                print(f"- {nm}: n = {len(have)} ({', '.join(s[0] for s in have)}), too few")
                continue
            v = [fn(s) for s in have]
            print(f"- {nm}: n = {len(have)}: {spearman([-s[1] for s in have], v):+.2f} (mean gap), "
                  f"{spearman([-s[2] for s in have], v):+.2f} (smallest block); values "
                  + ", ".join(f"{s[0]} {x:+.3f}" for s, x in zip(have, v)))
        print()

    # within each run: does the gap move with the measures over the blocks?
    def pearson(x, y):
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        sx = math.sqrt(sum((u - mx) ** 2 for u in x))
        sy = math.sqrt(sum((v - my) ** 2 for v in y))
        return sum((u - mx) * (v - my) for u, v in zip(x, y)) / (sx * sy) if sx > 0 and sy > 0 else float("nan")

    print(f"Within each run over the {len(blocks)} blocks {first}-{last}: Pearson r of the block gap with the block's "
          f"|G|² / ctl, Δcos(G,M), Δuphill (≤1%) and Δlag-1, all against the control on the same block (positive for "
          f"|G|² / ctl and negative for the Δ of cos, lag-1 = the gap is lowest where the oscillation is weakest):\n")
    lab_rows = {}
    for row in rows:
        lab_rows.setdefault(row["run"], []).append(row)
    ctl_up = {row["block"]: row["up_to 1%"] for row in lab_rows.get("ctl", [])}
    ctl_l1 = {row["block"]: row["lag1"] for row in lab_rows.get("ctl", [])}
    for lab, rr in lab_rows.items():
        if lab in ("ctl", "ref", "ctl-rerun"):
            continue
        cells = []
        for key, nm in (("G2_ratio_ctl", "|G|²/ctl"), ("dcosGM", "Δcos")):
            pr = [(x["gap"], x[key]) for x in rr if x["gap"] is not None and x[key] is not None]
            cells.append(f"{nm} {pearson(*zip(*pr)):+.2f}" if len(pr) >= 3 else f"{nm} n/a")
        pr = [(x["gap"], x["up_to 1%"] - ctl_up[x["block"]]) for x in rr
              if x["gap"] is not None and x["up_to 1%"] is not None and ctl_up.get(x["block"]) is not None]
        cells.append(f"Δuphill≤1% {pearson(*zip(*pr)):+.2f}" if len(pr) >= 3 else "Δuphill≤1% n/a")
        pr = [(x["gap"], x["lag1"] - ctl_l1[x["block"]]) for x in rr
              if x["gap"] is not None and x["lag1"] is not None and ctl_l1.get(x["block"]) is not None]
        cells.append(f"Δlag-1 {pearson(*zip(*pr)):+.2f}" if len(pr) >= 3 else "Δlag-1 n/a (not recorded)")
        print(f"- {lab}: " + ", ".join(cells))
    print()

    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if v is None else v) for k, v in r.items()})
        print(f"CSV: {a.csv}")


if __name__ == "__main__":
    main()
