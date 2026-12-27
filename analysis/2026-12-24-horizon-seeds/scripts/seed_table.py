#!/usr/bin/env python3
"""Brief A2 (seeds): the seed controls' lag cosines, flip step and fronts, and the codec gaps per seed with
mean [min, max] over the seeds. Standard library only (python3.11, login node, seconds per run).

    cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
    S=analysis/2026-12-24-horizon-seeds/scripts/seed_table.py
    python3.11 -B $S controls s0=5566130:5553596 s4321=5708350 s8765=5708354 \\
        [--blocks 401-500,901-1000] [--fronts 490,990] [--width W] [--flip-from 21]
    python3.11 -B $S codecs --seed s0=5566130 B=5598743 E=5690625 C=5690936 \\
        --seed s4321=5708350 B=5708351 E=5708352 C=5708353 --seed s8765=5708354 B=5708355 E=5708356 C=5708357 \\
        [--window 901-1000] [--val-at 1000] [--win 100] [--full]

controls: LABEL=JOB[:LAGJOB]. JOB's run (directory from the job log's name, as run_table.py) must have the monitor
log <run>/logs/spectral_adapt (fronts); LAGJOB's run (default JOB) the gradient-norm recorder with lags
(<run>/logs/gradnorms/norms_r*_s*.npz, GRADSTAT=norms GRADSTAT_LAGS=1,2,4,8) or the full recorder
(<run>/logs/gradstat/stats_r*_s*.npz, GRADSTAT=1). Seed 0's control 5566130 has no recorder: its lag cosines come
from 5553596 (full GRADSTAT, same command without the monitor, same seed and batches).

Definitions (existing code, not new):
- whole lag-k cosine wl_k = sum <G_t, G_{t-k}> / sqrt(sum |G_t|^2 * sum |G_{t-k}|^2), sums over the Muon matrices
  that carry the lag field (instance 0) and the block's steps, only where step t-k was recorded
  (analysis/2026-12-14-signal-consistency/scripts/gradstat_consistency.py docstring, layer_profiles.per_matrix_terms
  / estimate; consistency_9b.py for the norm recorder). G = reduced gradient before clipping.
- flip step: first step >= --flip-from (21) with wl_1 < 0: raw per step, 5-step centred (ratio of the sums over
  t-2..t+2, shorter at the record's ends) and the first of 10 negative 5-step values in a row
  (layer_profiles.smooth_sums / flip_steps, there on the signal lag; its "first_wl" is the 5-step first).
- alternating share (most recent definition, analysis/2026-12-15-codec-basis-predictor/scripts/summarize_detail.py
  split3): X_t = S + (-1)^t D + rest, alternating = (sum <G_t,G_{t-2}> - sum <G_t,G_{t-1}>) / (2 sum |G_t|^2),
  sums over the (t, matrix) pairs that have both lag terms. The older definition (2026-12-14,
  gradstat_consistency.py docstring, consistency_9b.add_g_split "hillG", "hill share of |G|^2") = (wl_2 - wl_1) / 2
  is printed beside it.
- |G|^2: mean over the block's steps of sum |G_t|^2 over the same Muon matrices (and, norm recorder only, over every
  parameter segment of instance 0: "all").
- front: deepest bin edge down to which every bin has uphill share >= 0.9 in the window of width W centred on c
  (line steps [c - W//2 + 1, c - W//2 + W]; default W = smallest multiple of the monitor's K >= 20, so 20:
  490 -> 481-500, 990 -> 981-1,000): analysis/2026-12-08-pingpong-scaling/scripts/pingpong_front.py (read_logs,
  window_bounds, window_stats, fronts; uphill share = sum uphill / sum dirs_after), names as front_blocks.fname.
  A run started from a checkpoint without MUON_ADAPT_STEP0 labels its monitor log from 1: the offset is
  (first iteration of the job log - 1) - optimizer.muon_spectral_step0 of its command line.
codecs: run_table.py (analysis/2026-12-24-band-noise-baselines/scripts) per seed (--full prints its table); the paired
gap over --window with run_table.block_nw (Newey-West s.e.), validation gap at --val-at, bits/value over all coded
steps; then per codec mean [min, max] over the seeds.

Windows a run does not cover are refused ("NOT COVERED: ..." in the cell, a line on stderr, exit status 1);
nothing is interpolated or filled.
"""
import argparse
import ast
import glob
import math
import os
import re
import struct
import sys
import zipfile
from array import array

REPO = "/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS"
RUNS = "/capstor/scratch/cscs/yqin/mbcscs/runs"
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-08-pingpong-scaling/scripts"))
sys.path.insert(0, os.path.join(REPO, "analysis/2026-12-24-band-noise-baselines/scripts"))
import front_blocks  # noqa: E402
import pingpong_front as pf  # noqa: E402
import run_table as rt  # noqa: E402

LAGS = (1, 2, 4, 8)
NAN = float("nan")
REFUSED = []  # messages of refused cells (stderr at the end, exit status 1)


class NotCovered(Exception):
    pass


def fin(x):
    return x == x and x not in (float("inf"), float("-inf"))


def ranges(steps):
    """[1, 2, 3, 7] -> '1-3, 7'."""
    out, steps = [], sorted(steps)
    i = 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1] == steps[j] + 1:
            j += 1
        out.append(str(steps[i]) if i == j else f"{steps[i]}-{steps[j]}")
        i = j + 1
    return ", ".join(out)


def refuse(where, exc):
    REFUSED.append(f"{where}: {exc}")
    return f"NOT COVERED: {exc}"


# ---------------------------------------------------------------- npz without numpy

_DT = {"<f8": ("d", 8), "<i8": ("q", 8), "|b1": ("B", 1), "<f4": ("f", 4), "<i4": ("i", 4)}


def read_npy(buf):
    """-> (shape, flat values) of one .npy member (C order; float, int, bool, unicode)."""
    if buf[:6] != b"\x93NUMPY":
        raise ValueError("not an .npy member")
    if buf[6] == 1:
        hl, off = struct.unpack("<H", buf[8:10])[0], 10
    else:
        hl, off = struct.unpack("<I", buf[8:12])[0], 12
    hdr = ast.literal_eval(buf[off:off + hl].decode("latin1"))
    off += hl
    shape = tuple(hdr["shape"])
    if hdr["fortran_order"] and len(shape) > 1:
        raise ValueError("Fortran order not supported")
    n = math.prod(shape)
    d = hdr["descr"]
    if d.startswith("<U"):
        w = int(d[2:]) * 4
        return shape, [buf[off + i * w:off + (i + 1) * w].decode("utf-32-le").rstrip("\x00") for i in range(n)]
    if d not in _DT:
        raise ValueError(f"dtype {d} not supported")
    code, size = _DT[d]
    a = array(code)
    a.frombytes(buf[off:off + n * size])
    if sys.byteorder != "little":
        a.byteswap()
    return shape, a


def load_npz(path):
    with zipfile.ZipFile(path) as z:
        return {n[:-4] if n.endswith(".npy") else n: read_npy(z.read(n)) for n in z.namelist()}


# ---------------------------------------------------------------- gradient recorder (lags)

class LagRecord:
    """Per instance and step: per tracked Muon matrix (gg, gg_l1, gg_l2, gg_l4, gg_l8) and the sum of gg over every
    segment. Norm recorder (norms_r*_s*.npz): both instances write, key = gid; tracked = segments whose cross-step
    fields (mm, gm, gg_l<k>) are finite somewhere in the file. Full recorder (stats_r*_s*.npz): instance-0 ranks
    only, every Muon matrix, key = name."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        nd, sd = os.path.join(run_dir, "logs", "gradnorms"), os.path.join(run_dir, "logs", "gradstat")
        files = sorted(glob.glob(os.path.join(nd, "norms_r*_s*.npz")))
        self.kind = "norms"
        if not files:
            files = sorted(glob.glob(os.path.join(sd, "stats_r*_s*.npz")))
            self.kind = "stats"
        if not files:
            raise NotCovered(f"no gradient records (logs/gradnorms/norms_r*.npz or logs/gradstat/stats_r*.npz) in {run_dir}")
        self.files = len(files)
        self.mat = {}      # inst -> step -> key -> tuple(gg, l1, l2, l4, l8)
        self.all_gg = {}   # inst -> step -> sum of gg over every segment (norm recorder)
        self.lags_seen = set()
        self.dup = 0
        for path in files:
            self._read(path)
        if 0 not in self.mat:
            raise NotCovered(f"no instance-0 records in {run_dir}")
        self.steps = sorted(self.mat[0])
        self.first, self.last = self.steps[0], self.steps[-1]
        self.keys = {i: set().union(*(set(v) for v in m.values())) for i, m in self.mat.items()}
        self.ntracked = len(self.keys[0])
        if not self.lags_seen:
            raise NotCovered(f"{self.kind} records in {run_dir} have no lag fields (GRADSTAT_LAGS not set)")

    def _read(self, path):
        z = load_npz(path)
        steps = list(z["steps"][1])
        (T, P, F), data = z["data"]
        fields = list(z["fields"][1])
        names = z["gids"][1] if "gids" in z else z["names"][1]
        inst = int(z["instance"][1][0]) if "instance" in z else 0
        if "lags" in z:
            self.lags_seen |= {int(k) for k in z["lags"][1]}
        fi = {f: fields.index(f) for f in fields}
        cross = [fi[f] for f in fields if f in ("mm", "gm") or f.startswith("gg_l")]
        lag_i = [fi.get(f"gg_l{k}") for k in LAGS]
        gg_i = fi["gg"]
        tracked = [p for p in range(P) if any(fin(data[(t * P + p) * F + c]) for t in range(T) for c in cross)]
        M = self.mat.setdefault(inst, {})
        A = self.all_gg.setdefault(inst, {})
        for t, s in enumerate(steps):
            base = t * P * F
            tot = 0.0
            for p in range(P):
                x = data[base + p * F + gg_i]
                if fin(x):
                    tot += x
            row = M.setdefault(s, {})
            if self.kind == "norms":
                A[s] = A.get(s, 0.0) + tot
            for p in tracked:
                o = base + p * F
                key = names[p]
                if key in row:
                    self.dup += 1
                row[key] = (data[o + gg_i],) + tuple(data[o + i] if i is not None else NAN for i in lag_i)

    def complete(self, t, k):
        """Every tracked matrix of instance 0 has a finite lag-k term at step t."""
        row = self.mat[0].get(t)
        j = LAGS.index(k) + 1
        return row is not None and len(row) == self.ntracked and all(fin(v[j]) for v in row.values())

    def terms(self, t, k):
        """(sum <G_t,G_{t-k}>, sum |G_t|^2, sum |G_{t-k}|^2) over the matrices with a lag-k term at t."""
        row, prev = self.mat[0].get(t, {}), self.mat[0].get(t - k, {})
        j = LAGS.index(k) + 1
        X = G = Pp = 0.0
        for key, v in row.items():
            if fin(v[j]) and key in prev and fin(prev[key][0]) and fin(v[0]):
                X += v[j]
                G += v[0]
                Pp += prev[key][0]
        return X, G, Pp

    def need(self, lo, hi, k):
        """Steps of lo..hi that must carry a lag-k term (t - k >= first record); refuse gaps."""
        miss = [t for t in range(lo, hi + 1) if t not in self.mat[0]]
        if miss:
            raise NotCovered(f"steps {ranges(miss)} not recorded (records {self.first}-{self.last})")
        req = [t for t in range(lo, hi + 1) if t - k >= self.first]
        bad = [t for t in req if not self.complete(t, k)]
        if bad:
            raise NotCovered(f"lag-{k} terms incomplete at steps {ranges(bad)}")
        if not req:
            raise NotCovered(f"no step of {lo}-{hi} has a lag-{k} term (records from {self.first})")
        return req

    def checks(self):
        """Instance agreement (norm recorder): largest relative difference of the per-step sums of gg and gg_l1
        over the tracked matrices between instance 1 and instance 0."""
        out = {"files": self.files, "kind": self.kind, "steps": f"{self.first}-{self.last} ({len(self.steps)})",
               "tracked": self.ntracked, "dup": self.dup, "lags": sorted(self.lags_seen)}
        if 1 in self.mat:
            dg = dl = 0.0
            for s, row in self.mat[0].items():
                r1 = self.mat[1].get(s)
                if r1 is None:
                    continue
                for j, name in ((0, "g"), (1, "l")):
                    a = sum(v[j] for v in row.values() if fin(v[j]))
                    b = sum(v[j] for v in r1.values() if fin(v[j]))
                    d = abs(a - b) / max(abs(a), 1e-300) if a or b else 0.0
                    if name == "g":
                        dg = max(dg, d)
                    else:
                        dl = max(dl, d)
            out["inst1_tracked"] = len(self.keys[1])
            out["inst_rel_diff_gg"], out["inst_rel_diff_l1"] = dg, dl
        return out


def lag_block(rec, lo, hi):
    """Whole lag-1 / lag-2 cosines, alternating share (2 definitions), |G|^2 over steps lo..hi (refuses gaps)."""
    req1, req2 = rec.need(lo, hi, 1), rec.need(lo, hi, 2)
    o = {}
    for k, req in ((1, req1), (2, req2)):
        X = G = Pp = 0.0
        for t in req:
            x, g, p = rec.terms(t, k)
            X, G, Pp = X + x, G + g, Pp + p
        o[f"wl{k}"] = X / math.sqrt(G * Pp)
    x1 = x2 = t2 = 0.0
    for t in req2:  # pairs with both lag terms (split3)
        row, p1, p2 = rec.mat[0][t], rec.mat[0].get(t - 1, {}), rec.mat[0].get(t - 2, {})
        for key, v in row.items():
            if fin(v[1]) and fin(v[2]) and key in p1 and key in p2:
                x1, x2, t2 = x1 + v[1], x2 + v[2], t2 + v[0]
    o["alt"] = (x2 - x1) / (2 * t2)
    o["persist"] = (x2 + x1) / (2 * t2)
    o["hillG"] = (o["wl2"] - o["wl1"]) / 2
    steps = range(lo, hi + 1)
    o["G2"] = sum(sum(v[0] for v in rec.mat[0][t].values()) for t in steps) / len(steps)
    o["G2all"] = sum(rec.all_gg[0][t] for t in steps) / len(steps) if rec.kind == "norms" else None
    o["note"] = "; ".join(f"lag-{k} from {req[0]}" for k, req in ((1, req1), (2, req2)) if req[0] != lo)
    return o


def flip_steps(steps, sl, start):
    """layer_profiles.flip_steps (2026-12-14), unchanged logic: first negative from start, interpolated crossing,
    first of 10 negative values in a row (and its crossing), first < -0.5."""
    res = {"first": None, "cross": None, "sustained": None, "cross_sus": None, "half": None}
    idx = [i for i, s in enumerate(steps) if s >= start and fin(sl[i])]
    for j, i in enumerate(idx):
        if sl[i] < 0 and res["first"] is None:
            res["first"] = steps[i]
            if j > 0 and steps[idx[j - 1]] == steps[i] - 1 and sl[idx[j - 1]] >= 0:
                res["cross"] = steps[i] - 1 + sl[idx[j - 1]] / (sl[idx[j - 1]] - sl[i])
        if res["sustained"] is None and j + 10 <= len(idx) and all(sl[idx[j + u]] < 0 for u in range(10)) \
                and steps[idx[j + 9]] == steps[i] + 9:
            res["sustained"] = steps[i]
            if j > 0 and steps[idx[j - 1]] == steps[i] - 1 and sl[idx[j - 1]] >= 0:
                res["cross_sus"] = steps[i] - 1 + sl[idx[j - 1]] / (sl[idx[j - 1]] - sl[i])
        if sl[i] < -0.5 and res["half"] is None:
            res["half"] = steps[i]
    return res


def flip(rec, start=21):
    """First step >= start with whole lag-1 < 0: raw, 5-step centred, 10 in a row (5-step). Refuses a record that
    has a gap between start and the step found (or the end)."""
    if rec.first > start - 1:
        raise NotCovered(f"records start at {rec.first}, after step {start - 1}")
    steps = [t for t in rec.steps if t - 1 >= rec.first]
    terms = {t: rec.terms(t, 1) for t in steps}
    raw = [terms[t][0] / math.sqrt(terms[t][1] * terms[t][2]) if terms[t][1] * terms[t][2] > 0 else NAN for t in steps]
    sm = []
    for t in steps:
        X = G = Pp = 0.0
        for u in range(t - 2, t + 3):
            if u in terms:
                X, G, Pp = X + terms[u][0], G + terms[u][1], Pp + terms[u][2]
        sm.append(X / math.sqrt(G * Pp) if G * Pp > 0 else NAN)
    fr, fs = flip_steps(steps, raw, start), flip_steps(steps, sm, start)
    out = {}
    for name, val, extra in (("raw", fr["first"], 0), ("s5", fs["first"], 2), ("sus", fs["sustained"], 11)):
        upto = rec.last if val is None else min(rec.last, val + extra)
        bad = [t for t in range(start, upto + 1) if not rec.complete(t, 1)]
        if bad:
            raise NotCovered(f"lag-1 incomplete at steps {ranges(bad)} (before the {name} flip step)")
        out[name] = val
    out["cross_sus"] = fs["cross_sus"]
    out["upto"] = rec.last
    return out


# ---------------------------------------------------------------- job logs, monitor log

def job_log(job):
    logs = glob.glob(f"{REPO}/logs/*-{job}.log")
    if len(logs) != 1:
        raise NotCovered(f"{'no' if not logs else len(logs)} job log logs/*-{job}.log" + (" (job not started?)" if not logs else ""))
    return logs[0]


def run_dir_of(log):
    return os.path.join(RUNS, re.sub(r"^mbcscs-(.*)-\d+\.log$", r"\1", os.path.basename(log)))


def first_iteration(log):
    for line in open(log, errors="replace"):
        m = pf.ITER_RE.search(line)
        if m:
            return int(m.group(1))
    return None


def adapt_offset(log):
    """(first iteration of the job log - 1) - muon_spectral_step0 of its first command line: added to the monitor
    log's line steps to get iterations (0 for a run from scratch and for runs started with MUON_ADAPT_STEP0)."""
    step0 = None
    for line in open(log, errors="replace"):
        m = re.search(r"optimizer\.muon_spectral_step0=(\d+)", line)
        if m:
            step0 = int(m.group(1))
            break
    it = first_iteration(log)
    if step0 is None or it is None:
        raise NotCovered(f"cannot place the monitor log: muon_spectral_step0 {step0}, first iteration {it} in {log}")
    return it - 1 - step0


class Adapt:
    """Monitor log of MUON_SPECTRAL=adapt (pingpong_front.read_logs) with line steps shifted to iterations."""

    def __init__(self, log, width=None):
        self.log = log
        self.dir = os.path.join(run_dir_of(log), "logs", "spectral_adapt")
        if not glob.glob(os.path.join(self.dir, "adapt_r*.csv")):
            raise NotCovered(f"no monitor log {self.dir}/adapt_r*.csv")
        per, self.groups, self.nfiles, _, armed = pf.read_logs(self.dir)
        lines = sorted({s for s, _, _ in per})
        self.offset = adapt_offset(log)
        self.per = {(s + self.offset, g, b): v for (s, g, b), v in per.items()} if self.offset else per
        self.steps = set(s + self.offset for s in lines)
        ks = pf.joblog_every([log])
        self.K = ks.pop() if len(ks) == 1 else pf.infer_every(armed, lines)
        if self.K is None:
            raise NotCovered(f"measurement stagger K unknown for {self.dir}")
        self.width = width or self.K * math.ceil(pf.DEFAULT_MIN_WIDTH / self.K)
        self.first, self.last = min(self.steps), max(self.steps)

    def window(self, lo, hi):
        miss = [s for s in range(lo, hi + 1) if s not in self.steps]
        if miss:
            raise NotCovered(f"monitor steps {ranges(miss)} missing (monitor log {self.first}-{self.last})")
        stats = pf.window_stats(self.per, self.steps, self.groups, lo, hi)
        fneg, fhop = pf.fronts(stats)
        return {"lo": lo, "hi": hi, "front": fhop, "front_neg": fneg, "uphill": [x["uphill"] for x in stats]}

    def centred(self, c):
        return self.window(*pf.window_bounds(c, self.width))


def fname(f):
    return front_blocks.fname(f)


def mean_range(vals, fmt):
    v = [x for x in vals if x is not None and fin(x)]
    if len(v) < len(vals) or not v:
        return f"({len(v)} of {len(vals)} seeds)" if v else "—"
    return f"{format(sum(v) / len(v), fmt)} [{format(min(v), fmt)}, {format(max(v), fmt)}]"


# ---------------------------------------------------------------- subcommands

def cmd_controls(a):
    blocks = [tuple(int(x) for x in b.split("-")) for b in a.blocks.split(",")]
    centres = [int(c) for c in a.fronts.split(",")]
    res = []
    for spec in a.runs:
        label, jobs = spec.split("=")
        fjob, ljob = (jobs.split(":") + [None])[:2]
        ljob = ljob or fjob
        r = {"label": label, "fjob": fjob, "ljob": ljob, "cells": {}, "vals": {}}
        try:
            rec = LagRecord(run_dir_of(job_log(ljob)))
            r["rec"] = rec
            c = rec.checks()
            r["src"] = (f"{ljob} ({'norm recorder + lags' if rec.kind == 'norms' else 'full GRADSTAT'}; "
                        f"records {c['steps']}, {c['tracked']} matrices)")
            try:
                fl = flip(rec, a.flip_from)
                r["vals"]["flip"] = fl["raw"]
                r["cells"]["flip"] = " / ".join("none" if fl[k] is None else str(fl[k]) for k in ("raw", "s5", "sus")) + \
                    (f" (crossing {fl['cross_sus']:.1f})" if fl["cross_sus"] is not None else "") + \
                    (f" [searched to {fl['upto']}]" if fl["raw"] is None or fl["sus"] is None else "") + \
                    (f" [negative at the first step searched, {a.flip_from}: no turn seen]" if fl["raw"] == a.flip_from else "")
            except NotCovered as e:
                r["cells"]["flip"] = refuse(f"{label} flip", e)
            for lo, hi in blocks:
                try:
                    o = lag_block(rec, lo, hi)
                    for q in ("wl1", "wl2", "alt", "hillG"):
                        r["vals"][(q, lo)] = o[q]
                    r["cells"][("lag", lo)] = (f"{o['wl1']:+.3f} / {o['wl2']:+.3f} / {o['alt']:.3f} ({o['hillG']:.3f})"
                                               + (f" [{o['note']}]" if o["note"] else ""))
                except NotCovered as e:
                    r["cells"][("lag", lo)] = refuse(f"{label} lags {lo}-{hi}", e)
        except NotCovered as e:
            r["src"] = refuse(f"{label} lag source {ljob}", e)
            r["cells"]["flip"] = "NOT COVERED: no lag record (see Sources)"
            for lo, _ in blocks:
                r["cells"][("lag", lo)] = "NOT COVERED: no lag record (see Sources)"
        try:
            ad = Adapt(job_log(fjob), a.width)
            r["fsrc"] = f"{fjob} (monitor lines {ad.first}-{ad.last}, offset {ad.offset:+d}, K {ad.K}, width {ad.width})"
            for c in centres:
                try:
                    w = ad.centred(c)
                    r["vals"][("front", c)] = w["front"]
                    r["cells"][("front", c)] = f"{fname(w['front'])} ({w['uphill'][6]:.3f} / {w['uphill'][7]:.3f})"
                except NotCovered as e:
                    r["cells"][("front", c)] = refuse(f"{label} front {c}", e)
            r["width"] = ad.width
        except NotCovered as e:
            r["fsrc"] = refuse(f"{label} monitor {fjob}", e)
            for c in centres:
                r["cells"][("front", c)] = "NOT COVERED: no monitor log (see Sources)"
        res.append(r)
    width = next((r["width"] for r in res if "width" in r), a.width or pf.DEFAULT_MIN_WIDTH)
    head = ["seed", f"first whole lag-1 < 0 from step {a.flip_from}: raw / 5-step / 10 in a row"]
    head += [f"{lo}-{hi}: lag-1 / lag-2 / alternating (hill)" for lo, hi in blocks]
    head += [f"front ≥ 0.9 at {c} ({'-'.join(map(str, pf.window_bounds(c, width)))}) (uphill 25-50% / 50-100%)" for c in centres]
    print("### Seed controls: whole-gradient lag cosines, flip step, fronts\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in res:
        cells = [r["label"], r["cells"].get("flip", "")] + [r["cells"].get(("lag", lo), "") for lo, _ in blocks] + \
                [r["cells"].get(("front", c), "") for c in centres]
        print("| " + " | ".join(cells) + " |")
    if len(res) > 1:
        cells = ["mean [min, max]", mean_range([r["vals"].get("flip") for r in res], ".1f")]
        for lo, _ in blocks:
            cells.append(" / ".join(mean_range([r["vals"].get((q, lo)) for r in res], f) for q, f in
                                    (("wl1", "+.3f"), ("wl2", "+.3f"), ("alt", ".3f"))))
        for c in centres:
            v = [r["vals"].get(("front", c)) for r in res]
            cells.append("values: " + ", ".join("—" if x is None else fname(x) for x in v))
        print("| " + " | ".join(cells) + " |")
    print("\nSources (lags; monitor):")
    for r in res:
        c = r["rec"].checks() if "rec" in r else None
        chk = ""
        if c:
            chk = f"; {c['files']} files, lags {c['lags']}, duplicate keys {c['dup']}"
            if "inst_rel_diff_gg" in c:
                chk += (f", instance 1: {c['inst1_tracked']} matrices, largest rel. diff to instance 0 "
                        f"|G|^2 {c['inst_rel_diff_gg']:.1e}, lag-1 {c['inst_rel_diff_l1']:.1e}")
        print(f"- {r['label']}: lags {r['src']}{chk}; fronts {r['fsrc']}")
    print("\nAlternating share = (Σ⟨G_t,G_{t-2}⟩ − Σ⟨G_t,G_{t-1}⟩)/(2Σ|G_t|²) (summarize_detail.split3, 2026-12-15); "
          "in brackets the hill share of |G|² (wl₂ − wl₁)/2 (gradstat_consistency, 2026-12-14). "
          "Front = deepest bin edge down to which every bin has uphill share ≥ 0.9 (pingpong_front.fronts).")


def cmd_codecs(a):
    lo, hi = (int(x) for x in a.window.split("-"))
    labels, per = [], []
    for grp in a.seed:
        seed, ctl_job = grp[0].split("=")
        specs = grp[1:]
        for s in specs:
            if s.split("=")[0] not in labels:
                labels.append(s.split("=")[0])
        try:
            ctl_log = job_log(ctl_job)
        except NotCovered as e:
            msg = refuse(f"{seed} control", e)
            per.append((seed, ctl_job, {s.split("=")[0]: msg for s in specs}))
            continue
        rows, nwin = rt.table_rows(ctl_log, a.win, specs)
        if a.full:
            print(f"### {seed}: run_table.py against {ctl_job}\n")
            rt.render(rows, nwin, a.win)
            print()
        ctl = rt.parse(ctl_log)[0]
        out = {}
        for (label, job, r), spec in zip(rows, specs):
            if r is None:
                out[label] = refuse(f"{seed} {label}", NotCovered(f"no step of job {job} logged (or no job log)"))
                continue
            it = rt.parse(job_log(job))[0]
            miss = [s for s in range(lo, hi + 1) if s not in it or s not in ctl]
            if miss:
                out[label] = refuse(f"{seed} {label} gap {lo}-{hi}", NotCovered(f"steps {ranges(miss)} not in both logs"))
                continue
            m, se = rt.block_nw([float(it[s][0]) - float(ctl[s][0]) for s in range(lo, hi + 1)])
            vg = r["val"].get(a.val_at, (None, None))[1]
            out[label] = dict(gap=m, se=se, val=vg, bits=r["bits"], bits_last=r["bits_last"], job=job,
                              exact=r["exact"], first=r["first"])
        per.append((seed, ctl_job, out))
    print(f"### Codec runs per seed: paired gap {lo}-{hi} (± Newey-West s.e.), validation gap at {a.val_at}, bits/value\n")
    head = ["codec"] + [f"{seed} (ctl {cj})" for seed, cj, _ in per] + ["mean [min, max] over seeds"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for lab in labels:
        cells, gaps, vals, bits = [lab], [], [], []
        for seed, _, out in per:
            r = out.get(lab)
            if isinstance(r, dict):
                v = "n/a" if r["val"] is None else f"{r['val']:+.4f}"
                cells.append(f"{r['job']}: gap {r['gap']:+.4f} ± {r['se']:.4f}; val {v}; bits "
                             + ("n/a" if r["bits"] is None else f"{r['bits']:.3f}")
                             + ("" if r["exact"] else f"; FIRST STEP {r['first']} NOT EXACT"))
                gaps.append(r["gap"])
                vals.append(r["val"])
                bits.append(r["bits"])
            else:
                cells.append(r or "not given")
                gaps.append(None)
                vals.append(None)
                bits.append(None)
        cells.append(f"gap {mean_range(gaps, '+.4f')}; val {mean_range(vals, '+.4f')}; bits {mean_range(bits, '.3f')}")
        print("| " + " | ".join(cells) + " |")
    print("\nGap = mean over the window of the per-step lm-loss difference to the seed's own control on the same batches "
          "(run_table.block_nw); val = validation lm loss minus the control's at that iteration; bits = mean bits/value "
          "over all coded steps (run_table.py). [min, max] over the seeds given; a mean is printed only when every seed has "
          "the value.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("controls", help="lag cosines, flip step, fronts of the seed controls")
    c.add_argument("runs", nargs="+", metavar="LABEL=JOB[:LAGJOB]")
    c.add_argument("--blocks", default="401-500,901-1000")
    c.add_argument("--fronts", default="490,990")
    c.add_argument("--width", type=int, default=None, help="front window width (default: smallest multiple of K >= 20)")
    c.add_argument("--flip-from", type=int, default=21)
    d = sub.add_parser("codecs", help="codec gaps per seed, mean [min, max]")
    d.add_argument("--seed", action="append", nargs="+", required=True, metavar="SEED=CTLJOB LABEL=JOBID")
    d.add_argument("--window", default="901-1000")
    d.add_argument("--val-at", type=int, default=1000)
    d.add_argument("--win", type=int, default=100, help="run_table window (for --full)")
    d.add_argument("--full", action="store_true", help="also print run_table.py's table per seed")
    a = ap.parse_args()
    cmd_controls(a) if a.cmd == "controls" else cmd_codecs(a)
    if REFUSED:
        print("\nREFUSED (not covered by the runs):\n" + "\n".join("  " + m for m in REFUSED), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
