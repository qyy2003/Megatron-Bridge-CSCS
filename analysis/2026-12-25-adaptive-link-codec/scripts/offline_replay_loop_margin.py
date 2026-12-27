#!/usr/bin/env python3
"""Stability margin of ONE linear direction under Megatron's Nesterov filter when the gradient information is d steps
late (pure calculation, no data; a hypothesis aid for OFFLINE_replay.md, not a result of the replay).

Loop: x_{t+1} = x_t - kappa * [H(z) z^-d] x_t,  H(z) = (1 - mu)((1 + mu) z - mu) / (z - mu)  (N = H G).
kappa = (step per unit of N) x curvature: the small-signal gain of the direction. Characteristic polynomial
    z^d (z - 1)(z - mu) + kappa (1 - mu)((1 + mu) z - mu) = 0.
Printed: the largest stable gain k_c = kappa_c (1 - mu) (units of MEETING_MUON_GRADIENTS.md section 4: the limit
without delay is 2(1 + mu)/(1 + 2 mu) = 1.345), the period of the marginal oscillation, and for a few gains the
spectral radius (growth per step of the fastest mode).
"""
import numpy as np

MU = 0.95


def roots(kappa, d, mu=MU):
    p = np.zeros(d + 3)
    # z^d (z^2 - (1 + mu) z + mu)
    p[0], p[1], p[2] = 1.0, -(1 + mu), mu
    q = np.zeros(d + 3)
    q[-2], q[-1] = kappa * (1 - mu) * (1 + mu), -kappa * (1 - mu) * mu
    return np.roots(p + q)


def radius(kappa, d):
    return float(np.abs(roots(kappa, d)).max())


def critical(d):
    lo, hi = 1e-6, 1e-6
    while radius(hi, d) <= 1 + 1e-12 and hi < 1e4:
        lo, hi = hi, hi * 1.05
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if radius(mid, d) <= 1 + 1e-12:
            lo = mid
        else:
            hi = mid
    r = roots(hi, d)
    z = r[np.argmax(np.abs(r))]
    ang = abs(np.angle(z))
    return lo, (2 * np.pi / ang if ang > 1e-9 else float("inf"))


if __name__ == "__main__":
    print("| delay d | largest stable gain k_c = kappa_c (1 - mu) | k_c / k_c(0) | period of the marginal mode (steps) |")
    print("|---|---|---|---|")
    k0 = None
    kc = {}
    for d in range(0, 5):
        k, per = critical(d)
        kc[d] = k * (1 - MU)
        k0 = k0 or kc[d]
        print(f"| {d} | {kc[d]:.4f} | {kc[d] / k0:.4f} | {per:.1f} |")
    print()
    gains = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.3, 1.0)
    print("Spectral radius of the loop (1 = marginal) at gain k = kappa (1 - mu):\n")
    print("| k | " + " | ".join(f"d = {d}" for d in range(0, 4)) + " |")
    print("|---|" + "---|" * 4)
    for k in gains:
        print(f"| {k} | " + " | ".join(f"{radius(k / (1 - MU), d):.4f}" for d in range(0, 4)) + " |")
