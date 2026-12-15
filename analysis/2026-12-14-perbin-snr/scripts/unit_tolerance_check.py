"""Null distribution of the bias-corrected per-bin SNR in tests/test_perbin.py::test_statistics (numpy, CPU).

Why unit job 5629338 failed (bins 10-25% / 25-50%): is the estimator biased, or is the test's tolerance wrong?
The test's bins come from a fixed, noise-free N with distinct singular values, so bin membership is the true
index; part_stats' per-direction s_i = u_i^T G v_i and n_i are exact (checked by the exact tests), so the bin
statistic is, per trial and direction, s = t + a, n = b with a, b iid N(0, sigma^2) (a = (e0 + e1) / 2,
b = (e0 - e1) / 2, e_j ~ N(0, 2 sigma^2)). Simulate the test's design many times and compare with the old and
new tolerances.
    python3 analysis/2026-12-14-perbin-snr/scripts/unit_tolerance_check.py
"""

import math

import numpy as np

FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
SNR = [4.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.02]
OBSERVED = {0: 3.908, 5: 0.167, 6: 0.206, 7: 0.019}  # job 5629338


def bin_edges(r):
    out, lo = [], 0
    for hi in [1] + [max(1, math.ceil(f * r)) for f in FRACS]:
        hi = max(hi, lo)
        out.append((lo, hi))
        lo = hi
    return out


def sd_true(snr, K):
    """Delta-method sd of (sum ss - sum nn) / sum nn over K independent directions."""
    return math.sqrt((4 * snr + 2 + 2 * (1 + snr) ** 2) / K)


def simulate(rng, t, edges, trials, reps, sigma, chunk):
    est = {b: [] for b in OBSERVED}
    for _ in range(reps // chunk):
        a = rng.standard_normal((chunk, trials, t.size)) * sigma
        n = rng.standard_normal((chunk, trials, t.size)) * sigma
        ss, nn = ((t + a) ** 2).sum(1), (n ** 2).sum(1)
        for b in OBSERVED:
            lo, hi = edges[b]
            S, M = ss[:, lo:hi].sum(1), nn[:, lo:hi].sum(1)
            est[b].append((S - M) / M)
    return {b: np.concatenate(x) for b, x in est.items()}


def main(r=256, sigma=0.5, seed=0):
    rng = np.random.default_rng(seed)
    edges = bin_edges(r)
    t = np.zeros(r)
    for b, (lo, hi) in enumerate(edges):
        t[lo:hi] = math.sqrt(SNR[b]) * sigma
    # old design (job 5629338): 60 trials, tolerance with the trials counted twice
    trials, reps = 60, 4000
    est = simulate(rng, t, edges, trials, reps, sigma, 200)
    print(f"OLD test (job 5629338): r={r} trials={trials}, {reps} simulated runs")
    print("bin      true   mean    sd(sim) sd(formula) old_tol  P(fail old)  observed  z_obs  P(|dev|>=obs)")
    fail_any = np.zeros(reps, dtype=bool)
    for b, x in est.items():
        lo, hi = edges[b]
        K = (hi - lo) * trials
        old = 0.15 * SNR[b] + 5.0 * math.sqrt(2.0 / (K * trials)) * (1 + SNR[b]) + (2.5 if b == 0 else 0)
        fail = np.abs(x - SNR[b]) > old
        fail_any |= fail
        dev = abs(OBSERVED[b] - SNR[b])
        print(f"{BINS[b]:8s} {SNR[b]:5.2f}  {x.mean():6.3f}  {x.std():7.4f}  {sd_true(SNR[b], K):7.4f}    {old:6.3f}  "
              f"{fail.mean():8.3f}     {OBSERVED[b]:6.3f}  {(OBSERVED[b] - SNR[b]) / sd_true(SNR[b], K):+5.2f}  "
              f"{(np.abs(x - SNR[b]) >= dev).mean():.4f}")
    print(f"P(at least one of the four SNR checks fails with the old tolerance) = {fail_any.mean():.3f}\n")
    # new design (tests/test_perbin.py after the fix): 600 trials, tol = 5 sd + 2 % of the true SNR
    trials, reps = 600, 2000
    est = simulate(rng, t, edges, trials, reps, sigma, 20)
    print(f"NEW test: r={r} trials={trials}, {reps} simulated runs, tol = 5 sd(formula) + 0.02 snr")
    print("bin      true   mean    sd(sim) sd(formula) new_tol  P(fail new)  max|z| over runs")
    fail_any = np.zeros(reps, dtype=bool)
    for b, x in est.items():
        lo, hi = edges[b]
        K = (hi - lo) * trials
        sd = sd_true(SNR[b], K)
        new = 5 * sd + 0.02 * SNR[b]
        fail = np.abs(x - SNR[b]) > new
        fail_any |= fail
        print(f"{BINS[b]:8s} {SNR[b]:5.2f}  {x.mean():6.3f}  {x.std():7.4f}  {sd:7.4f}    {new:6.3f}  "
              f"{fail.mean():8.4f}     {np.abs((x - SNR[b]) / sd).max():5.2f}")
    print(f"P(at least one of the four SNR checks fails with the new tolerance) = {fail_any.mean():.4f}")


if __name__ == "__main__":
    main()
