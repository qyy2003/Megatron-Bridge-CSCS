#!/usr/bin/env python3
"""Two-replica toy for "own gradient now, difference late" (Step 9, THEORY_link.md section 6).

Same landscape and Muon as link_toy.py, but each datacenter has its own weights and momentum:
  Ghat^A_t = Ga_t(W^A_t) + 1/2 (Gb_{t-d}(W^B_{t-d}) - Ga_{t-d}(W^A_{t-d})),   B symmetric.
Options: R = average the two weight sets every R steps (0 = never); mavg = also average the momenta then.
Reference: the synchronous run (both use the mean gradient, one weight set) with the same noise.
Reports loss of replica A, of the weight average, and the distance ||W^A - W^B||_F / ||eta * O||_F (in steps).
"""
import sys
import numpy as np
MU = 0.95; A2 = 1 - MU * MU; SQ2 = 2 ** 0.5

def polar(N):
    U, _, Vt = np.linalg.svd(N, full_matrices=False)
    return U @ Vt

def world(m, n, seed):
    rs = np.random.default_rng(1000 + seed)
    Up = np.linalg.qr(rs.standard_normal((m, m)))[0]; Uq = np.linalg.qr(rs.standard_normal((n, n)))[0]
    P = (Up / np.arange(1, m + 1)) @ Up.T; Q = (Uq / np.arange(1, n + 1)) @ Uq.T
    return P, Q, 1e-4 * rs.standard_normal((m, n))

def run(m, n, sigma, eta, d, R, T0=900, T1=600, Tw=300, seed=0, mavg=False, sync=False):
    P, Q, W0 = world(m, n, seed)
    rng = np.random.default_rng(2000 + seed)
    WA = W0.copy(); WB = W0.copy(); MA = np.zeros_like(W0); MB = np.zeros_like(W0)
    hist = []
    lossA = []; lossAvg = []; dist = []
    for t in range(T0 + T1):
        et = eta * min(1.0, (t + 1) / Tw)
        gA = P @ WA @ Q; gB = P @ WB @ Q
        Ga = gA + SQ2 * sigma * rng.standard_normal((m, n)); Gb = gB + SQ2 * sigma * rng.standard_normal((m, n))
        Wm = 0.5 * (WA + WB)
        lossA.append(0.5 * float(np.sum(WA * gA))); lossAvg.append(0.5 * float(np.sum(Wm * (P @ Wm @ Q))))
        dist.append(float(np.linalg.norm(WA - WB)) / (et * n ** 0.5))
        if sync or t < T0:
            GhA = GhB = 0.5 * (Ga + Gb)
        else:
            if len(hist) >= d:
                Ga_o, Gb_o = hist[-d]
                GhA = Ga + 0.5 * (Gb_o - Ga_o); GhB = Gb + 0.5 * (Ga_o - Gb_o)
            else:
                GhA, GhB = Ga, Gb
            hist.append((Ga, Gb)); hist = hist[-(d + 1):]
        NA = A2 * GhA + MU * MU * MA; MA = MU * MA + (1 - MU) * GhA
        NB = A2 * GhB + MU * MU * MB; MB = MU * MB + (1 - MU) * GhB
        WA = WA - et * polar(NA)
        WB = WA.copy() if (sync or t < T0) else WB - et * polar(NB)
        if not sync and t >= T0 and R and (t - T0 + 1) % R == 0:
            WA = WB = 0.5 * (WA + WB); WB = WB.copy()
            if mavg:
                MA = MB = 0.5 * (MA + MB); MB = MB.copy()
    return np.array(lossA[T0:]), np.array(lossAvg[T0:]), np.array(dist[T0:])

if __name__ == "__main__":
    m, n = 128, 64
    for sigma in (1e-6, 1e-5, 1e-4):
        base, _, _ = run(m, n, sigma, 0.01, 1, 0, sync=True)
        print(f"\nsigma {sigma:g}: loss of replica A / synchronous, steps +41..100 | +501..600 ; distance between the replicas in "
              f"units of one step, at +100 | +600")
        for d in (1, 2, 4, 8):
            for R, mavg in ((0, False), (50, False), (10, False)):
                a, av, ds = run(m, n, sigma, 0.01, d, R, mavg=mavg)
                print(f"  difference {d} late, weights averaged every {R if R else 'never':>5}: "
                      f"{a[40:100].mean() / base[40:100].mean():6.3f} | {a[500:600].mean() / base[500:600].mean():6.3f} ;  "
                      f"{ds[99]:6.2f} | {ds[599]:6.2f}")
        sys.stdout.flush()
