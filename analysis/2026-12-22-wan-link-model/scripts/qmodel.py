"""Entropy model of a subtractively dithered uniform quantizer for a Gaussian input (standard library).

The quantizer of the codec bench: u ~ U(-1/2, 1/2), symbol k = round(x / step + u), decoded (k - u) step.
With z = x / step ~ N(0, s^2):

  h_uncond(s)        H(k): the dither is not known to the entropy coder (how the bench counts bits)
  h_cond(s)          H(k | u): the coder is conditioned on the dither value, which both sides know
  h_cond_buckets(s)  H(k | bucket of u), nb equal buckets (what a coder with nb tables reaches)
  res_var(...)       variance left after the best linear prediction from a quantized snapshot

Used by link_model.py, summarize_snapshot.py and the self-test of snapshot_bench.py.
"""
import math
from functools import lru_cache

_SQ2 = math.sqrt(2.0)
_SQ2PI = math.sqrt(2.0 * math.pi)
HIGH_RES = 4.0  # above this s the conditional entropies use the high-resolution formula


def _cdf(x):
    return 0.5 * (1.0 + math.erf(x / _SQ2))


def _pdf(x):
    return math.exp(-0.5 * x * x) / _SQ2PI


def _ent(ps):
    return -sum(p * math.log2(p) for p in ps if p > 1e-300)


def _ramp(mm, s):
    """E[(z - mm)^+] for z ~ N(0, s^2)."""
    return s * _pdf(mm / s) - mm * (1.0 - _cdf(mm / s))


def sym_probs(s):
    """P(k), k = -K .. K. P(k | z) = max(0, 1 - |z - k|), so P(k) = R(k-1) - 2 R(k) + R(k+1)."""
    kmax = int(8.0 * s) + 2
    r = [_ramp(k, s) for k in range(-kmax - 1, kmax + 2)]
    return [max(r[i - 1] - 2.0 * r[i] + r[i + 1], 0.0) for i in range(1, len(r) - 1)]


@lru_cache(maxsize=None)
def _h_uncond(s):
    p = sym_probs(s)
    tot = sum(p)
    return _ent([v / tot for v in p])


def h_uncond(s):
    return _h_uncond(round(s, 4)) if s > 5e-5 else 0.0


def _cond(s, us):
    kmax = int(8.0 * s) + 2
    return [[_cdf((k + 0.5 - u) / s) - _cdf((k - 0.5 - u) / s) for k in range(-kmax, kmax + 1)] for u in us]


@lru_cache(maxsize=None)
def _h_cond(s, nu):
    if s > HIGH_RES:
        return 0.5 * math.log2(2.0 * math.pi * math.e * (s * s + 1.0 / 12.0))
    us = [(j + 0.5) / nu - 0.5 for j in range(nu)]
    return sum(_ent(p) for p in _cond(s, us)) / nu


def h_cond(s, nu=64):
    return _h_cond(round(s, 4), nu) if s > 5e-5 else 0.0


@lru_cache(maxsize=None)
def _h_cond_buckets(s, nb, sub):
    if s > HIGH_RES:
        return 0.5 * math.log2(2.0 * math.pi * math.e * (s * s + 1.0 / 12.0))
    out = 0.0
    for j in range(nb):
        us = [(j + (i + 0.5) / sub) / nb - 0.5 for i in range(sub)]
        rows = _cond(s, us)
        out += _ent([sum(col) / sub for col in zip(*rows)])
    return out / nb


def h_cond_buckets(s, nb=8, sub=8):
    return _h_cond_buckets(round(s, 4), nb, sub) if s > 5e-5 else 0.0


def res_var(var_x, var_e, cov, d_e):
    """Variance of x - c e_hat for the best c, e_hat = e + quantization error of variance d_e."""
    return var_x - cov * cov / (var_e + d_e)


if __name__ == "__main__":
    # numeric cross-check of the closed form and of the high-resolution switch
    def brute(s):
        h = min(s / 200.0, 0.002)
        n = int((8.0 * s + 1.0) / h)
        kmax = int(8.0 * s) + 3
        p = [0.0] * (2 * kmax + 1)
        for i in range(-n, n + 1):
            x = i * h
            w = math.exp(-0.5 * (x / s) ** 2) * h / (s * _SQ2PI)
            k0 = math.floor(x)
            p[k0 + kmax] += w * (1.0 - (x - k0))
            p[k0 + 1 + kmax] += w * (x - k0)
        tot = sum(p)
        return _ent([v / tot for v in p])

    worst = max(abs(brute(s) - h_uncond(s)) for s in (0.05, 0.2, 0.408, 1.0, 2.5))
    lo = (1 - 1e-9) * HIGH_RES
    jump = max(abs(_h_cond(lo, 64) - _h_cond(HIGH_RES + 1e-6, 64)),
               abs(_h_cond_buckets(lo, 8, 8) - _h_cond_buckets(HIGH_RES + 1e-6, 8, 8)))
    order = all(h_cond(s) <= h_cond_buckets(s) + 1e-9 <= h_uncond(s) + 2e-9 for s in (0.1, 0.408, 1.0, 3.0))
    print(f"closed form vs brute force: max |diff| {worst:.2e}; high-resolution switch: jump {jump:.2e}; "
          f"H(k|u) <= H(k|bucket) <= H(k): {order}")
    print(f"h_uncond(0.408) {h_uncond(0.408):.4f}  h_cond {h_cond(0.408):.4f}  8 buckets {h_cond_buckets(0.408):.4f}")
    raise SystemExit(0 if worst < 2e-3 and jump < 2e-3 and order else 1)
