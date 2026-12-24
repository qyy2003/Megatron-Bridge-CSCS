"""Rate of a subtractively dithered uniform quantizer on a Gaussian coefficient (stdlib; brief E1).

x ~ N(0, rms^2), step s * rms, dither u ~ U(-1/2, 1/2) known to both sides, symbol q = round(x / (s rms) + u).
  P(q = k | u) = Phi(s (k + 1/2 - u)) - Phi(s (k - 1/2 - u))           (x in units of rms)
  marginal     H(q)      = H(E_u P(. | u))
  conditional  H(q | u)  = E_u H(P(. | u))                            (a coder that knows the dither)
  bucketed     H(q | b)  with b = floor((u + 1/2) * B): the in-loop estimator of brief B3 (B = 16 phase buckets)
At the noise cap step^2 / 12 = nu^2, so s = sqrt(12 * noise share), noise share = nu^2 / rms^2.
"""
import math

NU = 512  # midpoint nodes for the dither integral


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _pk_given_u(s, u, kmax):
    return [_phi(s * (k + 0.5 - u)) - _phi(s * (k - 0.5 - u)) for k in range(-kmax, kmax + 1)]


def _h(p):
    return -sum(x * math.log2(x) for x in p if x > 0)


def rates(s, buckets=16, nu=NU):
    """(marginal, conditional, bucketed conditional) bits per value at step / rms = s."""
    kmax = int(8.0 / s) + 3
    us = [-0.5 + (i + 0.5) / nu for i in range(nu)]
    pu = [_pk_given_u(s, u, kmax) for u in us]
    marg = [sum(col) / nu for col in zip(*pu)]
    cond = sum(_h(p) for p in pu) / nu
    per = nu // buckets
    buck = 0.0
    for b in range(buckets):
        grp = pu[b * per:(b + 1) * per]
        buck += _h([sum(col) / len(grp) for col in zip(*grp)]) / buckets
    return _h(marg), cond, buck


_CACHE = {}


def rates_cached(s, buckets=16):
    key = (round(s, 3), buckets)
    if key not in _CACHE:
        _CACHE[key] = rates(key[0], buckets)
    return _CACHE[key]


if __name__ == "__main__":
    for share in (0.013, 0.062, 0.117, 0.169, 0.229, 0.276, 0.315, 0.345, 0.43, 0.45):
        s = math.sqrt(12 * share)
        m, c, b = rates(s)
        print(f"noise share {share:.3f}  step/rms {s:.3f}  marginal {m:.3f}  conditional {c:.3f}  16 buckets {b:.3f}")
    m, c, b = rates(2.27)
    print(f"desk point step/rms 2.27: marginal {m:.3f} conditional {c:.3f} 16 buckets {b:.3f}")
    # sanity: fine step -> h(N(0,1)) - log2(s) (differential entropy) for the marginal
    s = 0.05
    m, c, _ = rates(s, nu=256)
    print(f"fine step {s}: marginal {m:.3f} vs h - log2 s = {0.5 * math.log2(2 * math.pi * math.e) - math.log2(s):.3f}")
