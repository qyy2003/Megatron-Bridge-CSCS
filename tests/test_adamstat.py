"""Unit tests of train/adamstat.py (AdamW gradient recorder, analysis/2026-12-15-adam-consistency).

    SNAP=<any code snapshot> TEST=tests/test_adamstat.py NPROC=1 \
        sbatch --job-name=mbcscs-adamstat-unit --time=00:10:00 --no-requeue tests/run_dion_tests.sbatch
(run from the repository root; the module is imported from ./train; no Megatron needed).

Sim below plays R ranks of ZeRO-1: the matrices are concatenated and cut into R contiguous shards (segments
cross matrix boundaries, as in a gradient bucket); each rank has its own ShardTracker; the whole-matrix sums and
rows_and_checks are the recorder's own functions. Only the Megatron plumbing (callbacks, collectives) is left out.
Checks:
  exact       every column against float64 sums of whole matrices over 12 steps of a real AdamW with clipping
              and warm-up (lr 0 at step 1, 6e-7 at step 2, theta ~ 0.02: the smallest updates of the run), and
              all in-run checks PASS;
  negative    the in-run checks catch m taken after the update, q_r not normalised as G = mean q_r, G after
              clipping, a wrong lr in the recomputation;
  bf16        the identity's rounding with bf16 buffers reduced in bf16 (NCCL-like ring) is < TOL / 10;
  statistics  river + period-2 hill + noise (R = 4): N, |g|^2 (from q_r and from the halves), the halves'
              noise and lags 1 / 2 / 4 / 8 are unbiased (|z| < 5 with sd from the simulated scatter, 300 trials);
  after/before on a quadratic: exact without noise (1 - eta g'Hg / g'g; -1 and lag-1 cos -1 for eta h = 2, the
              period-2 bounce), and with noise "after" <G_{t+1}, D_t> is unbiased for <g(theta_{t+1}), D_t>;
  top_triple  s1^2 and u1, v1 against the exact SVD; ov1 = +1 for the same matrix and -1 for its negative;
  wrap        the start_grad_sync wrapper copies q_r before the reduction, once, and passes the call on;
  kinds, missing(), selftest;
  trace       (trace windows, analysis/2026-12-24-adam-profiles-decay) the AdamStat writers _write_halves /
              _write_moments on 4 simulated ZeRO-1 ranks over 8 AdamW steps with clipping, window 3:4: file set,
              halves = bf16 of the float32 half means exactly, read_moments = Adam's state exactly (pre at 3, post at
              6), replay of m, v over the window (exact G: < 1e-6; G = (a+b)/2 from the bf16 halves: < 1e-2),
              adam_direction = the update's direction, a missing rank's segments are refused, the writers leave every
              input tensor bitwise unchanged; parse_windows;
  trace_off   with OLD_ADAMSTAT=<copy of train/adamstat.py before the trace change>: the same 12-step simulation
              through the old and the new module gives identical rows, step lines and check results (bitwise), and
              the column / tolerance constants are equal.
"""

import math
import os
import sys
import types

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import adamstat as A  # noqa: E402
import lookahead as L  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
NAN = float("nan")
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        failures.append(name)


# ------------------------------------------------------------------------------ simulated ranks
def layout(shapes, R):
    """ZeRO-1-like shards: per rank [(matrix, start, end, pos)] and the owned element counts."""
    numels = [r * c for r, c in shapes]
    total = sum(numels)
    bounds = [total * k // R for k in range(R + 1)]
    starts = [sum(numels[:i]) for i in range(len(numels))]
    segs = []
    for r in range(R):
        lo, hi, pos, lst = bounds[r], bounds[r + 1], 0, []
        for i, (st, n) in enumerate(zip(starts, numels)):
            a, b = max(lo, st), min(hi, st + n)
            if a < b:
                lst.append((i, a - st, b - st, pos))
                pos += b - a
        segs.append(lst)
    return segs, [sum(b - a for _, a, b, _ in s) for s in segs]


class Sim:
    def __init__(self, shapes, R, dev, gdtype=torch.float32, svd=True):
        self.R, self.dev, self.svd = R, dev, svd
        self.mats = [{"idx": i, "name": f"decoder.layers.{i}.mlp.linear_fc1.weight", "kind": "fc1",
                      "module": "fc1", "layer": i, "rows": r, "cols": c, "numel": r * c}
                     for i, (r, c) in enumerate(shapes)]
        self.segs, own = layout(shapes, R)
        self.tr = [A.ShardTracker(n, gdtype, dev) for n in own]
        self.svd_prev = {}
        g = torch.Generator().manual_seed(99)
        self.start = {i: torch.randn(min(r, c), 8, generator=g, dtype=torch.float64).to(dev)
                      for i, (r, c) in enumerate(shapes)}

    def step(self, t, q, th0, th1, m0, m1, v1, lr, wd, grad_norm, clip, b1=0.9, b2=0.95, eps=1e-8,
             skipped=False, G=None, lr_rec=None):
        """q[i]: [R, n] the ranks' gradients of matrix i; G[i] the reduced gradient (default mean_r q_r);
        th0 / th1: theta_t / theta_{t+1}; m0 = m_{t-1} (None: no state yet); m1, v1 after the update."""
        P, R, h = len(self.mats), self.R, self.R // 2
        if G is None:
            G = [qi.float().mean(0).to(qi.dtype) for qi in q]
        lr_rec = lr if lr_rec is None else lr_rec
        for r, tr in enumerate(self.tr):
            tr.begin(t, [(pos, th0[i][a:b], None if m0 is None else m0[i][a:b]) for i, a, b, pos in self.segs[r]])
        S = torch.zeros(P, len(A.SHARD), dtype=torch.float64, device=self.dev)
        for r, tr in enumerate(self.tr):
            for i, a, b, pos in self.segs[r]:
                S[i] += tr.segment(t, pos, G[i][a:b], th1[i][a:b], None if m1 is None else m1[i][a:b],
                                   None if v1 is None else v1[i][a:b], lr_rec, wd, b1, b2, eps, t)
        lag_ok = {k: self.tr[0].lag_ok(t, k) for k in A.LAGS}
        prev_ok = self.tr[0].prev_ok(t)
        for tr in self.tr:
            tr.commit(t)
        F = torch.zeros(P, len(A.FULL), dtype=torch.float64, device=self.dev)
        for i, m in enumerate(self.mats):
            for r in range(R):
                F[i, 0] += A.dot64(q[i][r], q[i][r])
                F[i, 1] += A.dot64(q[i][r], G[i])
            a, b = q[i][:h].float().mean(0), q[i][h:].float().mean(0)
            F[i, 2], F[i, 3], F[i, 4], F[i, 5] = A.dot64(a, a), A.dot64(a, G[i]), A.dot64(b, b), A.dot64(b, G[i])
            if self.svd:
                s1sq, u, v = A.top_triple(G[i].view(m["rows"], m["cols"]), self.start[i])
                prev = self.svd_prev.get(i)
                ov = (u @ prev[1]) * (v @ prev[2]) if prev is not None and prev[0] == t - 1 else NAN
                F[i, 6], F[i, 7], F[i, 8] = s1sq, ov, 1.0
                self.svd_prev[i] = (t, u, v)
        gg_all = float(S[:, 0].sum())
        return A.rows_and_checks(t, self.mats, S.tolist(), F.tolist(), gg_all, [[lr, wd]] * P, R,
                                 lambda k: lag_ok[k], prev_ok, True, grad_norm, clip, b1, skipped, lr)


def adamw(G, th0, m0, v0, t, lr, wd, c, b1=0.9, b2=0.95, eps=1e-8):
    """FusedAdam (adam_w_mode) in float32 on the clipped gradient c G."""
    g = c * G.float()
    m1 = b1 * m0 + (1 - b1) * g
    v1 = b2 * v0 + (1 - b2) * g * g
    u = (m1 / (1 - b1 ** t)) / ((v1 / (1 - b2 ** t)).sqrt() + eps)
    return th0 - lr * (u + wd * th0), m1, v1


def cs_err(got, x, y):
    """|got - <x, y>| relative to |x||y| (nan if both are nan)."""
    if isinstance(got, float) and math.isnan(got):
        return 0.0 if x is None else math.inf
    if x is None:
        return math.inf
    x, y = x.double().cpu(), y.double().cpu()
    return abs(got - float(x @ y)) / max(float(x.norm() * y.norm()), 1e-300)


# ------------------------------------------------------------------------------ tests
def run_adam(gen, shapes, R, T, corrupt=None, dev=DEV):
    """T steps of AdamW on synthetic gradients (river + period-2 + noise); returns per-step (rows, srow, fails)
    and the histories for the exact comparison."""
    sim = Sim(shapes, R, dev)
    wd, clip = 0.1, 1.0
    ns = [r * c for r, c in shapes]
    th = [(torch.randn(n, generator=gen) * 0.02).to(dev) for n in ns]
    m = [torch.zeros(n, device=dev) for n in ns]
    v = [torch.zeros(n, device=dev) for n in ns]
    river = [torch.randn(n, generator=gen).to(dev) * 0.03 for n in ns]   # |G| ~ 2: clipping at 1 is active
    hill = [torch.randn(n, generator=gen).to(dev) * 0.03 for n in ns]
    out, hist = [], []
    for t in range(1, T + 1):
        lr = 6e-7 * (t - 1)
        q = [(river[i] + (-1) ** t * hill[i] + 0.06 * torch.randn(R, ns[i], generator=gen).to(dev))
             for i in range(len(ns))]
        G = [qi.mean(0) for qi in q]
        gn = math.sqrt(sum(float(g.double() @ g.double()) for g in G))
        c = min(1.0, clip / (gn + 1e-6))
        upd = [adamw(G[i], th[i], m[i], v[i], t, lr, wd, c) for i in range(len(ns))]
        th1, m1, v1 = [u[0] for u in upd], [u[1] for u in upd], [u[2] for u in upd]
        kw = {}
        m0 = m if t > 1 else None
        qq = q
        if corrupt == "m_after" and t == T:
            m0 = m1
        if corrupt == "q_scaled" and t == T:   # copies taken after a 1/R pre-scaling; the reduced G is right
            qq = [qi / R for qi in q]
            kw["G"] = G
        if corrupt == "G_clipped" and t == T:
            kw["G"] = [c * g for g in G]
        if corrupt == "lr_wrong" and t == T:
            kw["lr_rec"] = lr * 1.05
        rows, srow, fails = sim.step(t, qq, th, th1, m0, m1, v1, lr, wd, gn, clip, **kw)
        out.append((rows, srow, fails))
        hist.append({"q": q, "G": G, "th": th, "th1": th1, "m0": m, "c": c, "gn": gn})
        th, m, v = th1, m1, v1
    return out, hist


def test_exact(gen):
    shapes, R, T = [(24, 40), (33, 17), (8, 64)], 4, 12
    out, hist = run_adam(gen, shapes, R, T)
    worst, which, bad_fails, clip_steps = 0.0, "", [], 0
    for t in range(1, T + 1):
        rows, srow, fails = out[t - 1]
        hcur = hist[t - 1]
        clip_steps += hcur["c"] < 1
        if fails:
            bad_fails.append((t, fails))
        for i, r in enumerate(rows):
            q, G = hcur["q"][i], hcur["G"][i]
            a, b = q[:2].mean(0), q[2:].mean(0)
            D = hcur["th1"][i].double() - hcur["th"][i].double()
            Dp = (hist[t - 2]["th1"][i].double() - hist[t - 2]["th"][i].double()) if t > 1 else None
            want = {"gg": (G, G), "gd": (G, D), "dd": (D, D), "gth": (G, hcur["th"][i]),
                    "mm": (hcur["m0"][i], hcur["m0"][i]), "gm": (G, hcur["m0"][i]), "aa": (a, a), "bb": (b, b),
                    "ab": (a, b), "ag": (a, G), "bg": (b, G), "gd_prev": (G, Dp) if t > 1 else (None, None)}
            for k in A.LAGS:
                want[f"gg_l{k}"] = (G, hist[t - 1 - k]["G"][i]) if t > k else (None, None)
            errs = {key: cs_err(r[key], x, y) for key, (x, y) in want.items()}
            qq = float(sum(q[j].double() @ q[j].double() for j in range(R))) / R
            qg = float(sum(q[j].double() @ G.double() for j in range(R))) / R
            errs["qq"] = abs(r["qq"] - qq) / qq
            errs["qg"] = abs(r["qg"] - qg) / qq
            sv = torch.linalg.svd(G.double().cpu().view(shapes[i]), full_matrices=False)
            errs["s1sq"] = abs(r["s1sq"] - float(sv.S[0]) ** 2) / float(sv.S[0]) ** 2
            if t > 1:
                sp = torch.linalg.svd(hist[t - 2]["G"][i].double().cpu().view(shapes[i]), full_matrices=False)
                ov = float(sv.U[:, 0] @ sp.U[:, 0]) * float(sv.Vh[0] @ sp.Vh[0])
                errs["ov1"] = abs(r["ov1"] - ov)
            elif not math.isnan(r["ov1"]):
                errs["ov1"] = math.inf
            for key, e in errs.items():
                if not e <= worst:
                    worst, which = e, f"step {t} matrix {i} {key}"
    check("exact: every column vs float64 sums of whole matrices (3 matrices, 4 ranks, 12 steps)", worst < 1e-5,
          f"worst {worst:.1e} ({which})")
    check("exact: all in-run checks PASS (clipping active in some steps, lr 0 / 6e-7 / ...)",
          not bad_fails and clip_steps > 0, f"fails {bad_fails[:2]}, clipped steps {clip_steps}")
    s2 = out[1][1]
    check("exact: update check at step 2 (lr 6e-7, theta ~ 0.02) has margin", 1 - s2["upd_cos"] < A.TOL["upd_cos"] / 10
          and abs(s2["upd_ratio"] - 1) < A.TOL["upd_ratio"] / 10,
          f"1 - cos {1 - s2['upd_cos']:.1e}, ratio - 1 {s2['upd_ratio'] - 1:.1e}")
    s1 = out[0][1]
    check("exact: step 1 (lr 0) skips the update check, m check passes", math.isnan(s1["upd_cos"])
          and abs(s1["m_ratio_c"] - 1) < 1e-5, f"m ratio/c {s1['m_ratio_c']:.7f}")


def test_negative(gen):
    want = {"m_after": "m_t - b1", "q_scaled": "identity", "G_clipped": "identity", "lr_wrong": "ratio - 1"}
    for corrupt, key in want.items():
        out, _ = run_adam(gen, [(24, 40), (33, 17)], 4, 3, corrupt=corrupt)
        fails = out[-1][2]
        ok_before = all(not o[2] for o in out[:-1])
        check(f"negative: {corrupt} is caught", ok_before and any(key in f for f in fails), str(fails)[:160])


def test_bf16_identity(gen):
    R, n = 4, 1 << 20
    g = torch.randn(n, generator=gen) * 0.05
    q = (g + torch.randn(R, n, generator=gen)).to(torch.bfloat16).to(DEV)   # noise-dominated: |q|^2/|G|^2 ~ R
    s = q[0] * 0.25            # NCCL-like AVG: premultiply by 1/R (exact), ring sums rounded to bf16
    for r in range(1, R):
        s = (s.float() + q[r].float() * 0.25).to(torch.bfloat16)
    G = s
    qg = float(sum(A.dot64(q[r], G) for r in range(R))) / R
    gg = float(A.dot64(G, G))
    a, b = q[:2].float().mean(0), q[2:].float().mean(0)
    half = abs(0.5 * float(A.dot64(a, G) + A.dot64(b, G)) - gg) / gg
    rel = abs(qg - gg) / gg
    check("bf16: identity rounding < TOL/10 (noise-dominated, ring sums in bf16)", rel < A.TOL["id_rel"] / 10
          and half < A.TOL["half_rel"] / 10, f"identity {rel:.1e}, halves {half:.1e}, |q|^2/|G|^2 "
          f"{float(A.dot64(q[0], q[0])) / gg:.1f}")


def ztest(name, xs, truth):
    k = len(xs)
    mean = sum(xs) / k
    sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (k - 1))
    z = (mean - truth) / (sd / math.sqrt(k)) if sd > 0 else math.inf
    check(f"statistics: {name} unbiased", abs(z) < 5, f"mean {mean:.4f} vs {truth:.4f}, sd {sd:.4f}, z {z:+.2f}")


def test_statistics(gen):
    """g_t = river + (-1)^t hill, |river|^2 = 1, |hill|^2 = 0.5 (orthogonal); per-rank noise with N = 2."""
    R, rows_, cols_, K, T, N_true = 4, 64, 64, 300, 9, 2.0
    n = rows_ * cols_
    r = torch.randn(n, generator=gen, dtype=torch.float64)
    r /= r.norm()
    w = torch.randn(n, generator=gen, dtype=torch.float64)
    w -= (w @ r) * r
    w *= math.sqrt(0.5) / w.norm()
    s = math.sqrt(N_true * R / n)
    z = [torch.zeros(n)]
    est = {k: [] for k in ("N", "g2", "g2_half", "noise_half", "lag1", "lag2", "lag4", "lag8")}
    for _ in range(K):
        sim = Sim([(rows_, cols_)], R, "cpu", svd=False)
        for t in range(1, T + 1):
            g = r + (-1) ** t * w
            q = (g + s * torch.randn(R, n, generator=gen, dtype=torch.float64)).float()
            rows, _, _ = sim.step(t, [q], z, z, None, None, None, 0.0, 0.0, None, 0.0, skipped=True)
        row = rows[0]
        d = A.derived(row, R)
        est["N"].append(d["noise"])
        est["g2"].append(d["g2"])
        est["g2_half"].append(d["g2_half"])
        est["noise_half"].append(d["noise_half"])
        for k in A.LAGS:
            est[f"lag{k}"].append(row[f"gg_l{k}"])
    truth = {"N": N_true, "g2": 1.5, "g2_half": 1.5, "noise_half": N_true, "lag1": 0.5, "lag2": 1.5, "lag4": 1.5,
             "lag8": 1.5}
    for k, xs in est.items():
        ztest(k, xs, truth[k])


def test_after_before(gen):
    n, R = 32 * 32, 4
    lam = torch.logspace(math.log10(0.5), math.log10(2.0), n, dtype=torch.float64)
    # noise-free GD: after/before = 1 - eta g'Hg / g'g exactly
    for eta, lam_c, label in ((0.4, lam, "log-spread h, eta 0.4"), (2.0, torch.ones(n, dtype=torch.float64),
                                                                    "h = 1, eta 2 (pure period-2 bounce)")):
        sim = Sim([(32, 32)], R, "cpu", svd=False)
        th = torch.randn(n, generator=gen, dtype=torch.float64).float()
        prev, worst, lag1 = None, 0.0, []
        for t in range(1, 6):
            g = (lam_c * th.double()).float()
            th1 = (th.double() - eta * g.double()).float()
            rows, _, _ = sim.step(t, [g.expand(R, n)], [th], [th1], None, None, None, eta, 0.0, None, 0.0,
                                  skipped=True)
            r = rows[0]
            if prev is not None:
                gp = prev[1].double()
                want = 1 - eta * float((lam_c * gp) @ gp) / float(gp @ gp)
                worst = max(worst, abs(r["gd_prev"] / prev[0]["gd"] - want))
                lag1.append(r["gg_l1"] / math.sqrt(r["gg"] * prev[0]["gg"]))
            prev = (r, g)
            th = th1
        extra = f", lag-1 cos {min(lag1):+.6f}..{max(lag1):+.6f}" if eta == 2.0 else ""
        ok = worst < 1e-5 and (eta != 2.0 or all(abs(x + 1) < 1e-6 for x in lag1))
        check(f"after/before exact without noise ({label})", ok, f"max error {worst:.1e}{extra}")
    # with noise: the recorded "after" <G_{t+1}, D_t> is unbiased for <g(theta_{t+1}), D_t>
    K, eta, N_true = 300, 0.4, 0.5
    s = math.sqrt(N_true * R / n)
    diffs = []
    for _ in range(K):
        sim = Sim([(32, 32)], R, "cpu", svd=False)
        th = torch.randn(n, generator=gen, dtype=torch.float64).float()
        D = None
        for t in range(1, 4):
            g = (lam * th.double())
            q = (g + s * torch.randn(R, n, generator=gen, dtype=torch.float64)).float()
            G = q.mean(0)
            th1 = (th.double() - eta * G.double()).float()
            rows, _, _ = sim.step(t, [q], [th], [th1], None, None, None, eta, 0.0, None, 0.0, skipped=True)
            if t == 3:
                diffs.append(rows[0]["gd_prev"] - float(g @ D))
            D = th1.double() - th.double()
            th = th1
    ztest("after <G_{t+1}, D_t> - <g(theta_{t+1}), D_t> (noisy GD on a quadratic)", diffs, 0.0)


def test_top_triple(gen):
    worst = 0.0
    for shape in ((48, 200), (200, 48)):
        k = min(shape)
        U, _ = torch.linalg.qr(torch.randn(shape[0], k, generator=gen, dtype=torch.float64))
        V, _ = torch.linalg.qr(torch.randn(shape[1], k, generator=gen, dtype=torch.float64))
        s = torch.arange(1, k + 1, dtype=torch.float64) ** -0.5
        X = ((U * s) @ V.T).float().to(DEV)
        start = torch.randn(k, 8, generator=gen, dtype=torch.float64).to(DEV)
        s1sq, u, v = A.top_triple(X, start)
        sv = torch.linalg.svd(X.double().cpu(), full_matrices=False)
        worst = max(worst, abs(float(s1sq) - float(sv.S[0]) ** 2) / float(sv.S[0]) ** 2,
                    1 - abs(float(u.cpu() @ sv.U[:, 0]) * float(v.cpu() @ sv.Vh[0])))
        _, u2, v2 = A.top_triple(-X, start)
        _, u3, v3 = A.top_triple(X, torch.randn(k, 8, generator=gen, dtype=torch.float64).to(DEV))
        same, flip = float((u3 @ u) * (v3 @ v)), float((u2 @ u) * (v2 @ v))
        worst = max(worst, abs(same - 1), abs(flip + 1))
    check("top_triple: s1^2, u1, v1 vs exact SVD; ov1 +1 same / -1 negated (both orientations)", worst < 1e-8,
          f"worst {worst:.1e}")


def test_wrap():
    class FakeBG:
        def __init__(self, params):
            self.buckets = [types.SimpleNamespace(params_list=params)]
            self.is_first_batch, self.grad_reduce_handle, self.calls, self.real = True, None, 0, 0

        def start_grad_sync(self, force_all_reduce=False):
            self.calls += 1
            if self.is_first_batch and self.grad_reduce_handle is not None:
                return
            self.real += 1
            self.grad_reduce_handle = object()
            for p in self.buckets[0].params_list:
                p.main_grad.mul_(0.25)   # the reduction changes the buffer after the copy

        def register_grad_ready(self):  # Megatron calls self.start_grad_sync from inside the class
            self.start_grad_sync()

    ps = [types.SimpleNamespace(main_grad=torch.full((3, 2), float(k + 1))) for k in range(2)]
    bg = FakeBG(ps)
    got = []
    A.wrap_bucket_group(bg, lambda b: got.append([p.main_grad.clone() for p in b.buckets[0].params_list]))
    bg.start_grad_sync()            # first batch, no handle yet: reduction starts -> capture
    bg.start_grad_sync()            # first batch, handle set: the original returns at once -> no capture
    bg.is_first_batch, bg.grad_reduce_handle = False, None
    for p, k in zip(ps, (1, 2)):
        p.main_grad.fill_(float(k + 10))
    bg.register_grad_ready()        # later steps: from the backward hook
    ok = (bg.calls == 3 and bg.real == 2 and len(got) == 2 and float(got[0][1][0, 0]) == 2.0
          and float(got[1][0][0, 0]) == 11.0)
    check("wrap: q_r copied before the reduction, once per reduction, original always called", ok,
          f"calls {bg.calls}, reductions {bg.real}, captures {len(got)}")


def test_kinds():
    names = ["decoder.layers.3.mlp.linear_fc1.weight", "decoder.layers.0.self_attention.linear_qkv.weight",
             "decoder.layers.1.self_attention.in_proj.weight", "decoder.layers.1.self_attention.out_proj.weight",
             "decoder.layers.11.mlp.linear_fc2.weight", "decoder.layers.3.self_attention.linear_proj.weight",
             "mtp.layers.0.transformer_layer.mlp.linear_fc2.weight", "mtp.layers.0.eh_proj.weight"]
    same = all(A.kind_of(nm) == L.kind_of("module." + nm) for nm in names)
    layers = [A.layer_of(nm, 24) for nm in names]
    mods = [A.module_of(nm) for nm in names]
    ok = same and layers == [3, 0, 1, 1, 11, 3, 24, 24] and mods[-2:] == ["fc2", "other"] \
        and A.kind_of(names[-1]) == "mtp"
    check("kinds = lookahead's; layers (MTP after the 24 decoder layers); modules", ok, f"{layers} {mods}")


class _Inner:
    """Stand-in for an inner torch optimizer: state keyed by the fp32 shard tensors."""

    def __init__(self):
        self.state = {}


class _Ctx:
    def __init__(self, gn, loss):
        self.grad_norm, self.loss_dict = gn, {"lm loss": loss}


def test_trace(gen):
    import tempfile

    # parse_windows
    ok = A.parse_windows("1000:48,450:48") == [(450, 497), (1000, 1047)]
    for bad in ("450:48,480:10", "3:4,7:2", "0:4", "3", "3:4,", ""):
        try:
            A.parse_windows(bad)
            ok = False
        except ValueError:
            pass
    check("trace: parse_windows (sorted, inclusive; overlap / touch / bad specs refused)", ok)

    shapes, R, T, spec = [(24, 40), (33, 17), (8, 64)], 4, 8, "3:4"
    sim = Sim(shapes, R, DEV, svd=False)
    ns = [r * c for r, c in shapes]
    qoff, off = {}, 0
    for i, n in enumerate(ns):
        qoff[i] = off
        off += n
    out_dir = tempfile.mkdtemp(prefix="adamstat-trace-")
    trace = A.TraceWindows(spec, out_dir)
    inners = [_Inner() for _ in range(R)]
    sps = [[torch.zeros(b - a, device=DEV) for (_, a, b, _) in sim.segs[r]] for r in range(R)]   # state keys
    stats = []
    for r in range(R):
        st = object.__new__(A.AdamStat)   # no __init__ (Megatron, exit check): only what the writers use
        st.trace, st.trace_files = trace, 0
        st.rank = st.dp_rank = r
        st.R, st.b1, st.b2, st.eps, st.clip = R, 0.9, 0.95, 1e-8, 1.0
        st.mats = sim.mats
        st.qoff = qoff
        st.msegs = [(i, None, sps[r][k], a, b, inners[r], {}, pos) for k, (i, a, b, pos) in enumerate(sim.segs[r])]
        stats.append(st)
    wd, clip = 0.1, 1.0
    th = [(torch.randn(n, generator=gen) * 0.02).to(DEV) for n in ns]
    m = [torch.zeros(n, device=DEV) for n in ns]
    v = [torch.zeros(n, device=DEV) for n in ns]
    river = [torch.randn(n, generator=gen).to(DEV) * 0.03 for n in ns]
    hill = [torch.randn(n, generator=gen).to(DEV) * 0.03 for n in ns]

    def set_state(mm, vv, t):
        for r in range(R):
            for k, (i, a, b, _) in enumerate(sim.segs[r]):
                if mm is None:
                    inners[r].state.pop(sps[r][k], None)
                else:
                    inners[r].state[sps[r][k]] = {"exp_avg": mm[i][a:b].clone(), "exp_avg_sq": vv[i][a:b].clone(),
                                                  "step": t}

    def snapshot():
        return [x.clone() for r in range(R) for s in inners[r].state.values() for x in (s["exp_avg"], s["exp_avg_sq"])]

    untouched, hist = True, {}
    for t in range(1, T + 1):
        lr = 6e-7 * (t - 1)
        set_state(m if t > 1 else None, v, t - 1)
        for st in stats:
            st.lrwd = [(lr, wd)] * len(st.msegs)
        if trace.is_first(t):
            before = snapshot()
            for st in stats:
                st._write_moments(t, "pre")
            untouched &= all(torch.equal(x, y) for x, y in zip(before, snapshot()))
        q = [(river[i] + (-1) ** t * hill[i] + 0.06 * torch.randn(R, ns[i], generator=gen).to(DEV))
             for i in range(len(ns))]
        G = [qi.mean(0) for qi in q]
        gn = math.sqrt(sum(float(g.double() @ g.double()) for g in G))
        c = min(1.0, clip / (gn + 1e-6))
        upd = [adamw(G[i], th[i], m[i], v[i], t, lr, wd, c) for i in range(len(ns))]
        th, m, v = [u[0] for u in upd], [u[1] for u in upd], [u[2] for u in upd]
        set_state(m, v, t)
        qflat = torch.cat([qi for qi in q], dim=1)   # [R, total]: the recorder's q buffer, matrices in qoff order
        h = {0: qflat[:R // 2].float().sum(0).mul_(2.0 / R), R // 2: qflat[R // 2:].float().sum(0).mul_(2.0 / R)}
        hist[t] = {"G": G, "c": c, "m": [x.clone() for x in m], "v": [x.clone() for x in v], "h": h, "gn": gn}
        if trace.window(t) is not None:
            for r in (0, R // 2):
                hc = h[r].clone()
                stats[r]._write_halves(t, h[r], _Ctx(gn, 1.0), float(t), False)
                untouched &= torch.equal(hc, h[r])
        if trace.is_last(t):
            before = snapshot()
            for st in stats:
                st._write_moments(t, "post")
            untouched &= all(torch.equal(x, y) for x, y in zip(before, snapshot()))
    check("trace: the writers leave the state and the halves bitwise unchanged", untouched)
    names = sorted(os.listdir(out_dir))
    want = sorted([f"g_s{t:06d}_i{hh}_r{rk:03d}.pt" for t in range(3, 7) for hh, rk in ((0, 0), (1, R // 2))]
                  + [f"mv_s000003_pre_r{r:03d}.pt" for r in range(R)] + [f"mv_s000006_post_r{r:03d}.pt" for r in range(R)])
    counts = [st.trace_files for st in stats]
    check("trace: file set (halves 3..6 on ranks 0 and R/2, moments pre 3 / post 6 on every rank)",
          names == want and counts == [6, 2, 6, 2], f"{len(names)} files, counts {counts}")
    # moments = Adam's state exactly
    pre, post = A.read_moments(out_dir, 3, "pre"), A.read_moments(out_dir, 6, "post")
    ok = True
    for i, mt in enumerate(sim.mats):
        nm, shp = mt["name"], (mt["rows"], mt["cols"])
        ok &= torch.equal(pre[nm][0], hist[2]["m"][i].cpu().view(shp)) and torch.equal(pre[nm][1], hist[2]["v"][i].cpu().view(shp))
        ok &= torch.equal(post[nm][0], hist[6]["m"][i].cpu().view(shp)) and torch.equal(post[nm][1], hist[6]["v"][i].cpu().view(shp))
    check("trace: read_moments = Adam's m, v exactly (before step 3, after step 6)", ok)
    # halves exactly; meta
    ok, meta_ok = True, True
    halves = {}
    for t in range(3, 7):
        for hh, rk in ((0, 0), (1, R // 2)):
            f = torch.load(os.path.join(out_dir, f"g_s{t:06d}_i{hh}_r{rk:03d}.pt"), map_location="cpu")
            for i, mt in enumerate(sim.mats):
                want_t = hist[t]["h"][rk][qoff[i]:qoff[i] + ns[i]].view(mt["rows"], mt["cols"]).to(torch.bfloat16).cpu()
                ok &= f["own"][mt["name"]].dtype == torch.bfloat16 and torch.equal(f["own"][mt["name"]], want_t)
            meta_ok &= (f["step"] == t and f["half"] == hh and f["clip"] == min(1.0, 1.0 / (hist[t]["gn"] + 1e-6))
                        and f["adam_step"] == float(t) and f["lr"] == 6e-7 * (t - 1) and f["b2"] == 0.95
                        and f["shapes"] == shapes and f["R"] == R)
            halves[(t, hh)] = f["own"]
    check("trace: halves = bf16 of the float32 half means exactly; step meta (clip c, Adam step, lr, shapes)",
          ok and meta_ok, f"halves {ok}, meta {meta_ok}")
    # replay over the window from the pre moments
    worst_exact, worst_bf16, worst_dir = 0.0, 0.0, 0.0
    for i, mt in enumerate(sim.mats):
        nm = mt["name"]
        me, ve = pre[nm][0].to(DEV).reshape(-1), pre[nm][1].to(DEV).reshape(-1)
        mb, vb = me.clone(), ve.clone()
        for t in range(3, 7):
            me, ve = A.adam_moments(me, ve, hist[t]["G"][i], hist[t]["c"], 0.9, 0.95)
            gh = (halves[(t, 0)][nm].float() + halves[(t, 1)][nm].float()).to(DEV).reshape(-1) / 2
            mb, vb = A.adam_moments(mb, vb, gh, hist[t]["c"], 0.9, 0.95)
        mt_, vt_ = hist[6]["m"][i], hist[6]["v"][i]
        rel = lambda x, y: float((x - y).norm() / y.norm())   # noqa: E731
        worst_exact = max(worst_exact, rel(me, mt_), rel(ve, vt_))
        worst_bf16 = max(worst_bf16, rel(mb, mt_), rel(vb, vt_))
        u_sim = (mt_ / (1 - 0.9 ** 6)) / ((vt_ / (1 - 0.95 ** 6)).sqrt() + 1e-8)
        worst_dir = max(worst_dir, rel(A.adam_direction(mt_, vt_, 6.0, 0.9, 0.95, 1e-8), u_sim))
    check("trace: replay of m, v over the window (exact G < 1e-6; bf16 halves < 1e-2); adam_direction (< 1e-6)",
          worst_exact < 1e-6 and worst_bf16 < 1e-2 and worst_dir < 1e-6,
          f"exact {worst_exact:.1e}, bf16 halves {worst_bf16:.1e}, direction {worst_dir:.1e}")
    # incomplete or mixed moment files are refused: a rank missing (last, middle), a segment missing, a wrong step
    def refused_with(files, fake=None):
        part = tempfile.mkdtemp(prefix="adamstat-trace-part-")
        for r in files:
            os.symlink(os.path.join(out_dir, f"mv_s000003_pre_r{r:03d}.pt"), os.path.join(part, f"mv_s000003_pre_r{r:03d}.pt"))
        if fake is not None:
            r, f = fake
            torch.save(f, os.path.join(part, f"mv_s000003_pre_r{r:03d}.pt"))
        try:
            A.read_moments(part, 3, "pre")
            return False
        except RuntimeError:
            return True

    f3 = torch.load(os.path.join(out_dir, f"mv_s000003_pre_r{R - 1:03d}.pt"), map_location="cpu")
    cut = dict(f3, segs=f3["segs"][1:], exp_avg=f3["exp_avg"][1:], exp_avg_sq=f3["exp_avg_sq"][1:])
    wrong = torch.load(os.path.join(out_dir, f"mv_s000006_post_r{R - 1:03d}.pt"), map_location="cpu")
    cases = [refused_with(range(R - 1)), refused_with([r for r in range(R) if r != 1]),
             refused_with(range(R - 1), (R - 1, cut)), refused_with(range(R - 1), (R - 1, wrong))]
    check("trace: read_moments refuses a missing rank (last / middle), a missing segment, another step's file",
          all(cases), str(cases))


def test_trace_off_old_vs_new(gen_seed=1234):
    """The pure path through the old and the new module, same inputs: identical outputs (trace windows off)."""
    import importlib.util

    global A
    path = os.environ.get("OLD_ADAMSTAT", "")
    if not path:
        print("SKIP  trace_off: OLD_ADAMSTAT not set", flush=True)
        return
    spec = importlib.util.spec_from_file_location("adamstat_old", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    consts = all(getattr(old, k) == getattr(A, k) for k in ("LAGS", "FIELDS", "ROW_COLS", "SHARD", "FULL",
                                                                "STEP_COLS", "TOL", "MODULE_KEYS"))
    new = A
    outs = []
    for mod in (old, new):
        A = mod
        try:
            out, _ = run_adam(torch.Generator().manual_seed(gen_seed), [(24, 40), (33, 17), (8, 64)], 4, 12)
        finally:
            A = new
        outs.append(out)

    def same(x, y):
        if isinstance(x, float) and isinstance(y, float):
            return (math.isnan(x) and math.isnan(y)) or x == y
        return x == y

    ok = len(outs[0]) == len(outs[1])
    for (r0, s0, f0), (r1, s1, f1) in zip(*outs):
        ok &= f0 == f1 and s0.keys() == s1.keys() and all(same(s0[k], s1[k]) for k in s0)
        ok &= len(r0) == len(r1) and all(a.keys() == b.keys() and all(same(a[k], b[k]) for k in a) for a, b in zip(r0, r1))
    check("trace_off: old vs new module, 12 simulated steps: rows, step lines, checks bitwise equal; constants equal",
          ok and consts, f"rows/steps {ok}, constants {consts}, old {path}")


def test_missing():
    st = object.__new__(A.AdamStat)   # no __init__: it would register the exit check in this test
    bad = []
    for started, measured, want in ((0, 0, 0), (12, 12, 0), (12, 11, 1), (500, 0, 500)):
        st.started, st.measured = started, measured
        if st.missing() != want:
            bad.append((started, measured, st.missing()))
    check("missing() = started - recorded", not bad, str(bad))


def main():
    gen = torch.Generator().manual_seed(20261215)
    print(f"device {DEV}, torch {torch.__version__}", flush=True)
    test_kinds()
    test_missing()
    test_wrap()
    test_top_triple(gen)
    test_exact(gen)
    test_negative(gen)
    test_bf16_identity(gen)
    test_statistics(gen)
    test_after_before(gen)
    test_trace(gen)
    test_trace_off_old_vs_new()
    try:
        msg = A.selftest(DEV)
        check("selftest", msg.startswith("selftest PASS"), msg)
    except Exception as exc:
        check("selftest", False, str(exc))
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
