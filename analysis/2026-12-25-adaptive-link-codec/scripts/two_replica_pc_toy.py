#!/usr/bin/env python3
"""Two-replica toy, predictor-corrector on the weights (THEORY_link.md section 10).

As two_replica_toy.py (each datacenter steps on G^X_n = x_n - x_{n-d} + ghat_{n-d}), plus: when the mean gradient of
step n-d has arrived, the datacenter replaces the step it took at n-d by the consensus step,
    W^X += U^X_{n-d} - Utilde_{n-d},   Utilde_s = eta * polar(mu^2 Mtilde_{s-1} + (1-mu^2) ghat_s),
Mtilde = the momentum of the mean gradients (identical on both). Then both weight sets are the same consensus
trajectory plus their own last d provisional steps. Modes: "swap" (momentum only, = own2), "pc" (also the weights).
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

def run(m, n, sigma, eta, d, mode, T0=900, T1=400, Tw=300, seed=0):
    P, Q, W0 = world(m, n, seed)
    rng = np.random.default_rng(2000 + seed)
    W = [W0.copy(), W0.copy()]; M = [np.zeros_like(W0), np.zeros_like(W0)]; Mt = np.zeros_like(W0)
    hist = []          # per step since T0: (xA, xB, UA, UB)
    loss = []; dist = []
    for t in range(T0 + T1):
        et = eta * min(1.0, (t + 1) / Tw)
        g = [P @ W[0] @ Q, P @ W[1] @ Q]
        x = [g[0] + SQ2 * sigma * rng.standard_normal((m, n)), g[1] + SQ2 * sigma * rng.standard_normal((m, n))]
        loss.append(0.5 * (0.5 * float(np.sum(W[0] * g[0])) + 0.5 * float(np.sum(W[1] * g[1]))))
        dist.append(float(np.linalg.norm(W[0] - W[1])) / (et * n ** 0.5))
        if mode == "sync" or t < T0:
            gh = 0.5 * (x[0] + x[1])
            N = A2 * gh + MU * MU * M[0]; M[0] = MU * M[0] + (1 - MU) * gh; M[1] = M[0].copy(); Mt = M[0].copy()
            W[0] = W[0] - et * polar(N); W[1] = W[0].copy()
            continue
        old = hist[-d] if len(hist) >= d else None
        U = []
        for X in (0, 1):
            G = x[X] if old is None else x[X] - old[X] + 0.5 * (old[0] + old[1])
            N = A2 * G + MU * MU * M[X]; M[X] = MU * M[X] + (1 - MU) * G
            U.append(et * polar(N)); W[X] = W[X] - U[X]
        if old is not None and mode == "pc":
            gh = 0.5 * (old[0] + old[1])
            Ut = et * polar(A2 * gh + MU * MU * Mt)
            for X in (0, 1):
                W[X] = W[X] + old[2 + X] - Ut
        if old is not None and mode.startswith("davg"):   # both replace their step of n-d by the mean of the two steps
            gam = float(mode[4:] or 1.0)
            dU = 0.5 * gam * (old[2] - old[3])
            W[0] = W[0] + dU; W[1] = W[1] - dU
        if old is not None:
            Mt = MU * Mt + (1 - MU) * 0.5 * (old[0] + old[1])
        hist.append((x[0], x[1], U[0], U[1])); hist = hist[-(d + 1):]
    return np.array(loss[T0:]), np.array(dist[T0:])

if __name__ == "__main__":
    m, n = 128, 64
    for sigma in (1e-6, 1e-5, 1e-4):
        base, _ = run(m, n, sigma, 0.01, 1, "sync")
        print(f"\nsigma {sigma:g}: mean loss of the two replicas / synchronous, steps +41..100 | +301..400 ; distance in steps at +100 | +400")
        for d in (1, 2, 4, 8):
            for mode in ("swap", "davg", "davg0.3", "davg0.1"):
                a, ds = run(m, n, sigma, 0.01, d, mode)
                print(f"  d = {d}  {mode:8s}: {a[40:100].mean() / base[40:100].mean():6.3f} | {a[300:400].mean() / base[300:400].mean():6.3f} ;  {ds[99]:5.2f} | {ds[399]:5.2f}")
        sys.stdout.flush()
