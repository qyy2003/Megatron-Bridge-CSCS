#!/usr/bin/env python3
"""Matrix toy for link impairments (Step 9 of analysis/2026-12-25-adaptive-link-codec).

The landscape and optimizer are those of the ping-pong study's matrix toy (analysis/2026-12-08-pingpong-scaling,
THEORY.md C7): W m x n, loss 1/2 ||P^1/2 (W - W*) Q^1/2||^2 with P, Q spectra i^-1 in random bases, i.i.d. Gaussian
gradient noise sigma on the two-datacenter mean, Muon with Megatron's Nesterov form (mu = 0.95) and the exact polar
factor. Added here: an optional drift of W* (a "river": every direction has to keep moving), and the link emulator's
semantics for the gradient that reaches the optimizer:

  basis of step t   = SVD of Nhat_t = mu^2 M_{t-1} + (1 - mu^2) Ghat_{t-1}   (the codec's causal proxy)
  head_t            = the coefficients of G_t with min(i, j) < c_h in that basis (L-shaped set, c_h = 5% of n)
  bulk_t            = G_t - head_t
  lag:d             Ghat_t = head_t + bulk_{t-d}
  headlag:d         Ghat_t = head_{t-d} + bulk_t            (not run in training; the mirror case)
  alllag:d          Ghat_t = G_{t-d}
  per:k[+lag:d]     the bulk is accumulated and sent on every k-th step, applied d steps later
  gap=head          a step without an applied bulk moves only the head block: W -= eta P_U O P_V
  catchup=c         a step with an applied bulk uses H + c (O - H), H = P_U O P_V
  bulkscale=c       every step uses H + c (O - H)            (c < 1: damped bulk)

No quantisation: only the timing of the information is changed. All variants continue from the same state at step
T0 with the same noise. Output: loss relative to the undisturbed run in two windows.

Usage: venv-plots python -B link_toy.py [--out data/link_toy.md]
"""
import argparse
import copy
import sys
import time

import numpy as np

MU = 0.95
A2 = 1 - MU * MU
POLAR = "exact"
TWO_DC = False
SQ2 = 2 ** 0.5


def make_world(m, n, seed, drift):
    rs = np.random.default_rng(1000 + seed)
    Up = np.linalg.qr(rs.standard_normal((m, m)))[0]
    Uq = np.linalg.qr(rs.standard_normal((n, n)))[0]
    p = 1.0 / np.arange(1, m + 1)
    q = 1.0 / np.arange(1, n + 1)
    P = (Up * p) @ Up.T
    Q = (Uq * q) @ Uq.T
    D = rs.standard_normal((m, n))
    D /= np.linalg.norm(D, 2)          # spectral norm 1: drift per step = drift * eta in the largest direction
    W0 = 1e-4 * rs.standard_normal((m, n))
    return dict(P=P, Q=Q, D=D * drift, W0=W0, m=m, n=n)


class Run:
    """State of one run; step() advances by one optimizer step under a link variant."""

    def __init__(self, world, sigma, eta, seed):
        self.w = world
        self.sigma, self.eta = sigma, eta
        self.W = world["W0"].copy()
        self.Wstar = np.zeros_like(self.W)
        self.M = np.zeros_like(self.W)
        self.Gprev = None                      # Ghat_{t-1}
        self.rng = np.random.default_rng(2000 + seed)
        self.t = 0
        self.hist = {}                         # t -> (head, bulk, G)
        self.acc = np.zeros_like(self.W)
        self.pending = {}                      # apply step -> bulk matrix
        self.c_h = max(1, int(round(0.05 * world["n"])))

    def fork(self):
        r = copy.copy(self)
        for k in ("W", "Wstar", "M", "acc"):
            setattr(r, k, getattr(self, k).copy())
        r.Gprev = None if self.Gprev is None else self.Gprev.copy()
        r.rng = copy.deepcopy(self.rng)
        r.hist = dict(self.hist)
        r.pending = dict(self.pending)
        return r

    def step(self, eta, v):
        """v: dict(link=..., d=..., k=..., gap=..., catchup=..., bulkscale=...). Returns the loss before the step."""
        w = self.w
        m, n = w["m"], w["n"]
        self.t += 1
        t = self.t
        self.Wstar = self.Wstar + eta * w["D"]
        E = self.W - self.Wstar
        grad = w["P"] @ E @ w["Q"]
        loss = 0.5 * float(np.sum(E * grad))
        if TWO_DC:                              # two datacenters' half-batch gradients; G is their mean
            Ga = grad + SQ2 * self.sigma * self.rng.standard_normal((m, n))
            Gb = grad + SQ2 * self.sigma * self.rng.standard_normal((m, n))
            G = 0.5 * (Ga + Gb)
        else:
            G = grad + self.sigma * self.rng.standard_normal((m, n))
            Ga = Gb = G
        # codec basis
        Nhat = MU * MU * self.M + (A2 * self.Gprev if self.Gprev is not None else A2 * G)
        U, _, Vt = np.linalg.svd(Nhat, full_matrices=True)
        C = U.T @ G @ Vt.T                      # m x n
        ch = self.c_h
        Ch = C.copy()
        Ch[ch:, ch:] = 0.0
        head = U @ Ch @ Vt
        bulk = G - head
        Dn = 0.5 * (Gb - Ga)                    # what datacenter A lacks: half the difference (pure batch noise)
        Cd = U.T @ Dn @ Vt.T
        Cd[:ch, :] = 0.0
        Cd[:, :ch] = 0.0
        self.hist[t] = (head, bulk, G, Dn, U @ Cd @ Vt)
        link = v.get("link", "none")
        d = v.get("d", 0)
        k = v.get("k", 1)
        got_bulk = True
        if link == "none":
            Ghat = G
        elif link == "lag":
            if t - d in self.hist and v.get("since", 0) <= t - d:
                Ghat = head + self.hist[t - d][1]
            else:
                Ghat = head
                got_bulk = False
        elif link == "headlag":
            Ghat = (self.hist[t - d][0] if t - d in self.hist else 0.0) + bulk
        elif link == "alllag":
            Ghat = self.hist[t - d][2] if t - d in self.hist else G
        elif link == "ownall":                  # step on the own gradient now, the difference arrives d steps late
            Ghat = Ga + (self.hist[t - d][3] if d > 0 and t - d in self.hist and v.get("since", 0) <= t - d
                         else (Dn if d == 0 else 0.0))
            if v.get("nocorr"):
                Ghat = Ga
        elif link == "ownbulk":                 # head exchanged on time, bulk: own now + difference d steps late
            Ghat = G - self.hist[t][4] + (self.hist[t - d][4] if t - d in self.hist and v.get("since", 0) <= t - d
                                          else 0.0)
        elif link == "per":
            self.acc += bulk
            if t % k == 0:
                self.pending[t + d] = self.acc
                self.acc = np.zeros_like(self.acc)
            if t in self.pending:
                Ghat = head + self.pending.pop(t)
            else:
                Ghat = head
                got_bulk = False
        else:
            raise ValueError(link)
        for s in [s for s in self.hist if s < t - 9]:
            del self.hist[s]
        N = A2 * Ghat + MU * MU * self.M
        self.M = MU * self.M + (1 - MU) * Ghat
        self.Gprev = Ghat
        if POLAR == "ns5":                      # Muon's quintic Newton-Schulz, 5 iterations (finite gain at small s)
            X = N / (np.linalg.norm(N) + 1e-30)
            for _ in range(5):
                Am = X @ X.T
                X = 3.4445 * X - 4.7750 * (Am @ X) + 2.0315 * (Am @ (Am @ X))
            O = X
        else:
            Un, _, Vnt = np.linalg.svd(N, full_matrices=False)
            O = Un @ Vnt
        gap_head = v.get("gap") == "head"
        cu = v.get("catchup", 1.0)
        bs = v.get("bulkscale", 1.0)
        if (gap_head and not got_bulk) or (got_bulk and cu != 1.0) or bs != 1.0:
            Uh, Vh = U[:, :ch], Vt[:ch, :].T
            H = Uh @ (Uh.T @ O @ Vh) @ Vh.T
            if gap_head and not got_bulk:
                upd = H
            else:
                upd = H + (cu if got_bulk and cu != 1.0 else bs) * (O - H)
        else:
            upd = O
        self.W = self.W - eta * upd
        return loss


VARIANTS = [
    ("base", {}),
    ("lag:1", dict(link="lag", d=1)),
    ("lag:2", dict(link="lag", d=2)),
    ("lag:3", dict(link="lag", d=3)),
    ("headlag:1", dict(link="headlag", d=1)),
    ("headlag:2", dict(link="headlag", d=2)),
    ("alllag:1", dict(link="alllag", d=1)),
    ("alllag:2", dict(link="alllag", d=2)),
    ("per:2 full step", dict(link="per", k=2)),
    ("per:4 full step", dict(link="per", k=4)),
    ("per:2 head-only", dict(link="per", k=2, gap="head")),
    ("per:4 head-only", dict(link="per", k=4, gap="head")),
    ("per:2+lag:1 head-only", dict(link="per", k=2, d=1, gap="head")),
    ("per:2+lag:2 head-only", dict(link="per", k=2, d=2, gap="head")),
    ("per:4+lag:1 head-only", dict(link="per", k=4, d=1, gap="head")),
    ("per:2+lag:1 full step", dict(link="per", k=2, d=1)),
    ("per:2+lag:1 head-only c1.5", dict(link="per", k=2, d=1, gap="head", catchup=1.5)),
    ("per:2+lag:1 head-only c2", dict(link="per", k=2, d=1, gap="head", catchup=2.0)),
    ("per:4+lag:1 head-only c2", dict(link="per", k=4, d=1, gap="head", catchup=2.0)),
    ("per:4+lag:1 head-only c4", dict(link="per", k=4, d=1, gap="head", catchup=4.0)),
    ("own gradient, difference 1 late", dict(link="ownall", d=1)),
    ("own gradient, difference 2 late", dict(link="ownall", d=2)),
    ("own gradient, difference 3 late", dict(link="ownall", d=3)),
    ("own gradient, difference 8 late", dict(link="ownall", d=8)),
    ("own gradient, never corrected", dict(link="ownall", d=1, nocorr=True)),
    ("own bulk, bulk difference 1 late", dict(link="ownbulk", d=1)),
    ("own bulk, bulk difference 2 late", dict(link="ownbulk", d=2)),
    ("own bulk, bulk difference 3 late", dict(link="ownbulk", d=3)),
    ("lag:2 bulk x0.75", dict(link="lag", d=2, bulkscale=0.75)),
    ("lag:2 bulk x0.5", dict(link="lag", d=2, bulkscale=0.5)),
    ("lag:2 bulk x0.25", dict(link="lag", d=2, bulkscale=0.25)),
    ("lag:1 bulk x0.5", dict(link="lag", d=1, bulkscale=0.5)),
    ("no lag bulk x0.5", dict(bulkscale=0.5)),
    ("no lag bulk x2", dict(bulkscale=2.0)),
]


def run_setting(m, n, sigma, drift, eta, seed, Tw, T0, T1, variants, log):
    world = make_world(m, n, seed, drift)
    base = Run(world, sigma, eta, seed)
    for t in range(T0):
        base.step(eta * min(1.0, (t + 1) / Tw), {})
    out = {}
    for name, v in variants:
        r = base.fork()
        vv = dict(v)
        vv["since"] = T0 + 1
        r.t = base.t
        r.hist = {}                     # impairments start from a clean history
        losses = np.array([r.step(eta, vv) for _ in range(T1)])
        out[name] = losses
        log(f"    {name:32s} done")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--T1", type=int, default=400)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--polar", default="exact", choices=["exact", "ns5"])
    ap.add_argument("--only", default=None, help="comma list of substrings; keep base and matching variants")
    ap.add_argument("--sigmas", default="1e-6,1e-5")
    ap.add_argument("--two-dc", action="store_true", help="draw the two datacenters' noise separately (own-gradient variants)")
    ap.add_argument("--drifts", default="0,0.3")
    a = ap.parse_args()
    global POLAR, VARIANTS, TWO_DC
    POLAR = a.polar
    TWO_DC = a.two_dc
    if a.only:
        keys = a.only.split(",")
        VARIANTS = [x for x in VARIANTS if x[0] == "base" or any(x[0].startswith(k) for k in keys)]
    t00 = time.time()

    def log(s):
        print(s, file=sys.stderr, flush=True)

    settings = [(float(sg), float(dr)) for sg in a.sigmas.split(",") for dr in a.drifts.split(",")]
    if a.quick:
        settings = settings[:2]
    lines = []
    for sigma, drift in settings:
        log(f"sigma {sigma:g} drift {drift:g}  ({time.time() - t00:.0f} s)")
        res = run_setting(a.m, a.n, sigma, drift, 0.01, 0, 300, 900, a.T1, VARIANTS, log)
        b = res["base"]
        w1 = slice(40, 100)
        w2 = slice(a.T1 - 100, a.T1)
        lines.append(f"\n### sigma = {sigma:g}, drift = {drift:g} of the step per step "
                     f"(base loss {b[w1].mean():.3e} at +41..100, {b[w2].mean():.3e} at +{a.T1 - 99}..{a.T1})\n")
        lines.append("| variant | loss / base, steps +41..100 | loss / base, last 100 | trend (last 100 / +41..100) |")
        lines.append("|---|---|---|---|")
        for name, _ in VARIANTS:
            x = res[name]
            r1 = x[w1].mean() / b[w1].mean()
            r2 = x[w2].mean() / b[w2].mean()
            lines.append(f"| {name} | {r1:.3f} | {r2:.3f} | {r2 / r1:.2f} |")
    txt = "\n".join(lines) + "\n"
    print(txt)
    if a.out:
        with open(a.out, "w") as f:
            f.write("# link_toy.py: loss relative to the undisturbed run (m = %d, n = %d, eta = 0.01, mu = 0.95, "
                    "polar %s, impairment from step 901)\n" % (a.m, a.n, a.polar) + txt)
    log(f"total {time.time() - t00:.0f} s")


if __name__ == "__main__":
    main()
