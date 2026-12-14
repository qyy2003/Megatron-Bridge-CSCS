"""Desk math: noise floor and tracking speed of a sign step behind Nesterov momentum (lerp form).

Scalar model of THEORY.md (loss h x^2/2, gradient h x + xi, xi ~ N(0, s^2), step -eta*sign(N)),
small-rho (Ornstein-Uhlenbeck) regime, where x moves slowly against the filter:
  drift      E[sign N | x] = sqrt(2/pi) h x / (|w| s)        (DC gain of the filter is 1)
  diffusion  per step eta^2 * D,  D = 1 + 2 sum_k (2/pi) arcsin(c_k)   (sign of a Gaussian process)
  floor      excess = h Var(x)/2 = eta s |w| D / (4 sqrt(2/pi))        (no momentum: 0.313, C5 of THEORY.md)
  speed      relaxation rate per step k = sqrt(2/pi) rho / |w|,  rho = h eta / s
  floor at fixed speed = (pi/8) k s^2/h * |w|^2 D   -> report |w|^2 D
Valid while 1/k >> lag mu^2/(1-mu). Also the hop numbers: H(-1) and the hop-sign SNR factor H(-1)/(2|w|).
python3 -I scripts/momentum_floor.py > data/momentum_floor.md   (login node, < 1 s)
"""
import math


def weights(mu, n=20000):
    # N_t = (1-mu^2) xi_t + mu^2 (1-mu) sum_{j>=1} mu^(j-1) xi_{t-j}
    if mu == 0:
        return [1.0]
    w = [1 - mu * mu]
    for j in range(1, n):
        w.append(mu * mu * (1 - mu) * mu ** (j - 1))
        if w[-1] < 1e-14:
            break
    return w


def row(mu):
    w = weights(mu)
    w2 = sum(x * x for x in w)
    nw = math.sqrt(w2)
    D = 1.0
    for k in range(1, len(w)):
        c = sum(w[j] * w[j + k] for j in range(len(w) - k)) / w2
        if c < 1e-9:
            break
        D += 2 * (2 / math.pi) * math.asin(min(c, 1.0))
    floor = nw * D / (4 * math.sqrt(2 / math.pi))
    speed = math.sqrt(2 / math.pi) / nw
    lag = mu * mu / (1 - mu) if mu > 0 else 0.0
    hm1 = (1 - mu) * (1 + 2 * mu) / (1 + mu) if mu > 0 else 1.0
    return nw, D, floor, speed, w2 * D, lag, hm1, hm1 / (2 * nw)


print("| mu | \\|w\\| | D | floor / (eta s) | speed k / rho | floor at fixed speed (\\|w\\|^2 D) | lag (steps) | H(-1) | hop-sign SNR / rho |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for mu in (0.0, 0.9, 0.95, 0.975, 0.99):
    r = row(mu)
    print("| %.3f | %.3f | %.1f | %.3f | %.2f | %.3f | %.1f | %.4f | %.3f |" % ((mu,) + r))
