#!/usr/bin/env python3
"""One-step update error of the link variants (companion of offline_replay.py; same data, same variants).

offline_replay.py measures E_t = O^v_t - O_t with the variant's own momentum (the project's "error against the shadow
momentum"). The codec README's gap model b also needs the ONE-STEP error: the update from the EXACT momentum and the
variant's applied gradient, E1_t = O(mu^2 M_{t-1} + (1 - mu^2) Ghat^v_t) - O_t. This script recomputes the variants
(same code path for Ghat) and stores per step |E_t|^2 and |E1_t|^2 for the exact polar factor and the run's NS5.
The |E_t|^2 must equal the diagonal of offline_replay.py's Gram matrices (cross-check in the summary).

    python -B offline_replay_onestep.py --window 450 --sel 18 --out <dir>
"""
import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_replay as R  # noqa: E402

VARIANTS = [v for v in R.VARIANTS if v[0] in ("lag:1", "lag:2", "lag:3", "headlag:1", "headlag:2", "alllag:1", "alllag:2",
                                               "own:1", "own:2", "own:4", "own:8", "ownhalf")]


def onestep_part(a, b, M0, variants, startup="steady", log=print):
    T, m, k = a.shape
    f32, f64 = np.float32, np.float64
    mu, mu2, a2c, omu, half = f32(R.MU), f32(R.MU * R.MU), f32(R.A2), f32(1 - R.MU), f32(0.5)
    ch = max(1, math.ceil(R.HEAD_FRAC * k))
    want = (True, True, False)
    out = {"T": T, "m": m, "k": k}
    Mprev = np.empty((T, m, k), f32)
    O = [np.empty((T, m, k), f32), np.empty((T, m, k), f32)]
    dn2 = np.zeros((2, T))
    O2 = np.zeros((2, T))
    M = M0.copy()
    for t in range(T):
        G = half * (a[t] + b[t])
        Mprev[t] = M
        o, _, _ = R.orth3(mu2 * M + a2c * G, want)
        oa, _, _ = R.orth3(mu2 * M + a2c * a[t], want)
        ob, _, _ = R.orth3(mu2 * M + a2c * b[t], want)
        for x in (0, 1):
            O[x][t] = o[x]
            O2[x, t] = R.dot64(o[x], o[x])
            dn2[x, t] = 0.5 * (R.dot64(oa[x] - o[x], oa[x] - o[x]) + R.dot64(ob[x] - o[x], ob[x] - o[x]))
        M = mu * M + omu * G
    out["O2"], out["dn2"] = O2, dn2
    for name, kind, d in variants:
        tv = time.time()
        M = M0.copy()
        Ghat_prev = None
        hist = {}
        es = np.zeros((2, T))
        e1 = np.zeros((2, T))
        for t in range(T):
            at, bt = a[t], b[t]
            G = half * (at + bt)
            if kind in ("lag", "headlag"):
                Nhat = mu2 * M + a2c * Ghat_prev if Ghat_prev is not None else mu2 * M
                Uh, Vh = R.head_basis(Nhat, ch)
                head = R.head_part(G, Uh, Vh)
                bulk = G - head
                now, late = (head, bulk) if kind == "lag" else (bulk, head)
                hist[t] = late
                if t - d >= 0:
                    late_in = hist[t - d]
                elif startup == "steady":
                    hm = R.head_part(M, Uh, Vh)
                    late_in = (M - hm) if kind == "lag" else hm
                else:
                    late_in = f32(0.0)
                Ghat = now + late_in
                hist.pop(t - d, None)
            elif kind == "alllag":
                if t - d >= 0:
                    Ghat = half * (a[t - d] + b[t - d])
                else:
                    Ghat = M.copy() if startup == "steady" else np.zeros((m, k), f32)
            elif kind == "own":
                Ghat = at if t - d < 0 else at - a[t - d] + half * (a[t - d] + b[t - d])
            elif kind == "ownhalf":
                Ghat = at
            else:
                raise ValueError(kind)
            o, _, _ = R.orth3(mu2 * M + a2c * Ghat, want)
            o1, _, _ = R.orth3(mu2 * Mprev[t] + a2c * Ghat, want)
            for x in (0, 1):
                es[x, t] = R.dot64(o[x] - O[x][t], o[x] - O[x][t])
                e1[x, t] = R.dot64(o1[x] - O[x][t], o1[x] - O[x][t])
            M = mu * M + omu * Ghat
            Ghat_prev = Ghat
        out[f"es/{name}"], out[f"e1/{name}"] = es, e1
        log(f"    {name:10s} {time.time() - tv:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=450)
    ap.add_argument("--sel", default="18")
    ap.add_argument("--out", default=".")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        rs = np.random.default_rng(0)
        m, k, T = 96, 40, 20
        g = rs.standard_normal((m, k)) * (1.0 / np.arange(1, k + 1))
        av = np.stack([((-1) ** t) * g + 0.3 * rs.standard_normal((m, k)) for t in range(T)]).astype(np.float32)
        bv = np.stack([((-1) ** t) * g + 0.3 * rs.standard_normal((m, k)) for t in range(T)]).astype(np.float32)
        M0 = (0.05 * rs.standard_normal((m, k))).astype(np.float32)
        var = [("lag:1", "lag", 1), ("own:2", "own", 2), ("ownhalf", "ownhalf", 0)]
        o = onestep_part(av, bv, M0, var, log=lambda s: None)
        ref = R.replay_part(av, bv, M0, var, bins=False, kj=False, log=lambda s: None)
        ok = True
        for v in ("lag:1", "own:2", "ownhalf"):
            for x, on in enumerate(("polar", "ns5run")):
                e = float(np.abs(o[f"es/{v}"][x] - np.diag(ref[f"gramE/{v}/{on}"])).max() / np.diag(ref[f"gramE/{v}/{on}"]).max())
                ok &= e < 1e-4
                print(v, on, f"shadow error vs offline_replay.py: {e:.1e}")
        # ownhalf: the one-step error is the batch-noise reference of datacenter A; first step: shadow = one-step
        e = abs(o["e1/ownhalf"][0, 0] - o["es/ownhalf"][0, 0]) / o["es/ownhalf"][0, 0]
        ok &= e < 1e-6
        print(f"first step, one-step = shadow: {e:.1e}")
        print("SELFTEST", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    os.makedirs(a.out, exist_ok=True)
    where, meta = R.trace_index(a.window)
    for i in (int(x) for x in a.sel.split(",")):
        layer, matrix, part = R.SELECTION[i]
        name = R.find_name(where, layer, matrix)
        t0 = time.time()
        steps, cs, av, bv, M0, Mend, red = R.load_part(a.window, name, part, where, meta)
        kind = R.kind_of(matrix, part)
        print(f"[{i}] window {steps[0]}-{steps[-1]} L{layer} {kind} {av.shape[1]}x{av.shape[2]} loaded in "
              f"{time.time() - t0:.0f}s", flush=True)
        o = onestep_part(av, bv, M0, VARIANTS, log=lambda s: print(s, flush=True))
        o.update(layer=layer, matrix=matrix, part=part, kind=kind, name=name, steps=np.array(steps),
                 variants=np.array([v[0] for v in VARIANTS]))
        np.savez(os.path.join(a.out, f"onestep_w{a.window}_{i:02d}.npz"), **o)
        print(f"    total {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
