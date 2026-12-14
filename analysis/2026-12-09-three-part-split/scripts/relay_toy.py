#!/usr/bin/env python3
"""Scalar toy of one hopping direction under Muon (stdlib, seconds).

Muon along one singular direction is a relay: x <- x - d * sign(N), N = Nesterov EMA momentum
(M = mu M + (1 - mu) g, N = mu M + (1 - mu) g, mu = 0.95), g = h (x - x*) + sigma * xi, and the
optimum drifts, x*_t = v t (the valley floor moves: this is the direction's "work").
Units: d = 1, h = 1, so the store of a symmetric hop is h d^2 / 8 = 0.125.
sigma is set so that the uphill share after a step is ~0.97 (as measured for the top bins),
v so that the hop's net descent (s0 + s1) / (s0 - s1) is a few % (as measured).

Policies (from step 0 of the measurement, after a burn-in):
  muon        : every step a fresh gradient (baseline)
  reuse_alt   : every other step the previous gradient is reused (not transmitted)
  reuse_all   : the gradient used at t is g_{t-1} (one-step delay on every step)
  flip_alt    : every other step -g_{t-1} is used (sign-flip predictor)
  freeze_alt  : every other step no gradient and no step (momentum unchanged)
  freeze_all  : no step at all (lag grows with the drift)
  half        : step d/2 (shortening, for comparison)
Output: mean excess loss h (x - x*)^2 / 2 in units of the store 0.125, mean lag (x - x*), uphill share.
"""
import math, random, sys


def run(policy, v, sigma, mu=0.95, steps=20000, burn=2000, seed=1):
    rng = random.Random(seed)
    x, M, g_prev = 0.5, 0.0, 0.0  # hop between -0.5 and +0.5 around x* (no lattice coincidence)
    ex = lag = 0.0
    up = n_up = 0
    n = 0
    last_dir = None
    for t in range(burn + steps):
        xs = v * t
        g = (x - xs) + sigma * rng.gauss(0, 1)
        if last_dir is not None:  # slope after the previous step along its direction
            n_up += 1
            up += (g * last_dir) < 0  # last_dir = sign of the update (weights moved by -d * dir)
        meas = t >= burn
        odd = meas and (t % 2 == 1)
        d = 1.0
        use = g
        step = True
        if meas:
            if policy == "reuse_alt" and odd:
                use = g_prev
            elif policy == "reuse_all":
                use = g_prev
            elif policy == "flip_alt" and odd:
                use = -g_prev
            elif policy == "freeze_alt" and odd:
                step = False
            elif policy == "freeze_all":
                step = False
            elif policy == "half":
                d = 0.5
        if step:
            M = mu * M + (1 - mu) * use
            N = mu * M + (1 - mu) * use
            s = 1.0 if N > 0 else -1.0
            x -= d * s
            last_dir = s
        else:
            last_dir = None
        g_prev = g
        if meas:
            e = x - v * (t + 1)
            ex += 0.5 * e * e
            lag += e
            n += 1
    return ex / n / 0.125, lag / n, up / max(n_up, 1)


def main():
    pols = ["muon", "reuse_alt", "reuse_all", "flip_alt", "freeze_alt", "half", "freeze_all"]
    print("| v (drift per step) | sigma | policy | excess loss / store | mean lag | uphill share |")
    print("|---:|---:|---|---:|---:|---:|")
    for v in (0.0, 0.01, 0.03):
        for sigma in (0.1, 0.2):
            for p in pols:
                steps = 2000 if p == "freeze_all" else 20000
                r = [run(p, v, sigma, seed=s, steps=steps) for s in (1, 2, 3)]
                e = sum(q[0] for q in r) / 3
                l = sum(q[1] for q in r) / 3
                u = sum(q[2] for q in r) / 3
                print(f"| {v} | {sigma} | {p} | {e:.2f} | {l:+.2f} | {u:.3f} |")


if __name__ == "__main__":
    main()
