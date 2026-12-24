"""Unit tests of train/splitprobe.py (snapshot and optimistic-step measurements; WORKLOG section 30).

The pure functions against the codec bench's and against the entropy model, and the whole measurement
(SplitProbe._measure) on a toy model with fake optimizer entries, one process, CPU or GPU:
    SNAP=<snapshot with muon-zero1,muon-spectral,xdc-gradstat> TEST=tests/test_splitprobe.py NPROC=1 \
        sbatch --time=00:10:00 tests/run_dion_tests.sbatch
or, without Megatron (nothing of it is imported here):  python tests/test_splitprobe.py
(run from the repository root; the module is imported from ./train).
"""

import csv
import math
import os
import sys
import tempfile
import types

os.environ["SPLITPROBE_KS"] = "2,4,6"  # the toy model has 8 microbatches per rank
import torch  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "train"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, os.path.join(ROOT, "analysis", "2026-12-22-wan-link-model", "scripts"))
import perbin as P  # noqa: E402
import qmodel as qm  # noqa: E402
import splitprobe as S  # noqa: E402
import xdc_codec_bench as xb  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def test_against_bench(gen):
    bad = []
    for m, n in ((64, 256), (512, 1024), (1024, 2048), (96, 96)):
        rb, cut = xb.rank_bins(m, "cpu")
        bmap, cut2 = S.coef_bins(m, n)
        if cut != cut2 or not torch.equal(bmap, xb.coef_bins(m, n, rb)):
            bad.append((m, n))
    check("coef_bins = the bench's", not bad, str(bad))
    x = torch.randn(48, 160, generator=gen)
    check("ns = the bench's (wide and tall)", torch.allclose(S.ns(x), xb.ns(x), atol=1e-6)
          and torch.allclose(S.ns(x.T.contiguous()), xb.ns(x.T.contiguous()), atol=1e-6))
    M = torch.randn(40, 120, generator=gen) @ torch.diag(torch.linspace(2, 0.1, 120))
    U, Vf = S.wide_basis(M)
    U2, s2, V2 = xb.thin_svd(M)
    C = U.T @ M @ Vf
    off = C.clone()
    off[:, :40] -= torch.diag(torch.diagonal(C[:, :40]))
    check("wide_basis: U^T M Vf = diag(s), zero elsewhere", float(off.abs().max()) < 1e-4 * float(s2[0])
          and torch.allclose(torch.diagonal(C[:, :40]), s2.float(), rtol=1e-4, atol=1e-5),
          f"max off-diagonal {float(off.abs().max()):.2e}")
    check("wide_basis: Vf orthonormal, = the bench's full_v", float((Vf.T @ Vf - torch.eye(120)).abs().max()) < 1e-5
          and torch.allclose(Vf, xb.full_v(V2).float(), atol=1e-5))
    q = torch.round(3 * torch.randn(64, 256, generator=gen))
    u = torch.rand(64, 256, generator=gen) - 0.5
    bmap, _ = S.coef_bins(64, 256)
    e1, t1 = S.bin_bits(q, bmap)
    e2, t2 = S.bin_bits(q, bmap, force_unique=True)
    ref = xb.entropy_bits(q, bmap, S.NB)
    ec, tc = S.bin_bits(q, bmap, u)
    check("bin_bits = the bench's entropy_bits, both code paths; buckets cost fewer bits and more tables",
          abs(float((e1 + t1).sum()) - ref) < 1e-6 * ref and float((e1 - e2).abs().max()) < 1e-6
          and float((t1 - t2).abs().max()) == 0 and bool((ec <= e1 + 1e-6).all()) and bool((tc >= t1).all()))


def test_parts_and_projection(gen):
    x = torch.randn(64, 96, generator=gen)
    split = [8, 4, 4]
    parts = P.split_parts(x, split)
    check("join_parts inverts split_parts", torch.equal(S.join_parts(parts, split), x)
          and torch.equal(S.join_parts(P.split_parts(x, None), None), x), str([tuple(p.shape) for p in parts]))
    bad = []
    for shape in ((40, 120), (120, 40)):
        M, X = torch.randn(*shape, generator=gen), torch.randn(*shape, generator=gen)
        U, _, V = P.basis(M)
        h = 5
        B = S.bulk_part(X, U, V, h)
        H = X - B
        if float((U[:, :h].T @ B).abs().max()) > 1e-4 or float((B @ V[:, :h]).abs().max()) > 1e-4 \
                or float((S.bulk_part(B, U, V, h) - B).abs().max()) > 1e-4 \
                or abs(float((H * B).sum())) > 1e-3 * float(X.pow(2).sum()):
            bad.append(shape)
        # in the basis: the bulk is the block of the coefficients with both indices >= h
        C = U.T @ B @ V
        if float(C[:h].abs().max()) > 1e-4 or float(C[:, :h].abs().max()) > 1e-4:
            bad.append(("coef", shape))
    check("bulk_part: orthogonal to the head's L-shape, idempotent, both orientations", not bad, str(bad))


def test_provisional_identity(gen):
    """N of the provisional gradient through Megatron's lerps = N + (1 - mu^2) c P_bulk(G_own - G)."""
    mu, c = 0.95, 0.7
    M, G, Go = (torch.randn(40, 120, generator=gen, dtype=torch.float64) for _ in range(3))
    U, _, V = P.basis(M)
    U, V = U.double(), V.double()
    E = S.bulk_part(Go - G, U, V, 4)

    def nest(g):
        buf = torch.lerp(M, c * g, 1 - mu)
        return torch.lerp(c * g, buf, mu)

    lhs = nest(G + E)
    rhs = nest(G) + (1 - mu * mu) * c * E
    check("N(G_prov) = N(G) + (1 - mu^2) c P_bulk(G_own - G)", float((lhs - rhs).abs().max()) < 1e-12)
    buf = torch.lerp(M, c * G, 1 - mu)
    check("momentum before the step from the buffer after it", float(((buf - (1 - mu) * c * G) / mu - M).abs().max()) < 1e-12)


def test_fit(gen):
    O, th = torch.randn(64, 96, generator=gen), torch.randn(64, 96, generator=gen)
    a, b, r = S.fit_step(-3e-4 * O - 2e-6 * th, O, th)
    ok = abs(a + 3e-4) < 1e-9 and abs(b + 2e-6) < 1e-9 and r < 1e-4
    a2, b2, r2 = S.fit_step(-3e-4 * O + 1e-5 * torch.randn(64, 96, generator=gen), O, th)
    ok = ok and abs(a2 + 3e-4) < 2e-6 and 0.02 < r2 < 0.05
    a3, b3, r3 = S.fit_step(0.5 * O, O, torch.zeros_like(O))
    check("fit_step: exact, with noise (residual reported), degenerate second regressor",
          ok and abs(a3 - 0.5) < 1e-9 and b3 == 0.0 and r3 < 1e-6, f"a {a:.3e} b {b:.3e} r {r:.1e}; noisy r {r2:.3f}")


def test_exchange(gen):
    """2 instances x 3 ranks: after the sum over all ranks every rank holds its instance's owner's value."""
    ninst, per = 2, 3
    vals = {(i, 1): torch.randn(4, 5, generator=gen).to(torch.bfloat16) for i in range(ninst)}  # owner = rank 1
    bufs = [S.fill_row(ninst, i, (4, 5), vals.get((i, r)), "cpu") for i in range(ninst) for r in range(per)]
    tot = torch.stack(bufs).sum(0)
    ok = all(torch.equal(tot[i].to(torch.bfloat16), vals[(i, 1)]) for i in range(ninst))
    check("fill_row: the exchange gives every rank its instance's value, exact in bf16", ok)


def test_snap_rows(gen):
    """Gaussian coefficients with a partial batch: bits and residual against the entropy model."""
    m, n, K = 256, 1024, 32
    bmap, _ = S.coef_bins(m, n)
    nvals = torch.bincount(bmap.flatten(), minlength=S.NB).double()
    qsig = torch.tensor([50.0, 10.0, 3.0, 1.0, 0.5, 0.3, 0.2, 0.1])[bmap]
    sig = torch.tensor([3.0, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5])[bmap]          # the instance's own noise rms
    Sg = torch.randn(m, n, generator=gen) * qsig.sqrt() * sig
    snaps, x = {}, None
    for k in (16, 24, 28):
        e = Sg + sig * math.sqrt(K / k) * torch.randn(m, n, generator=gen)
        late = Sg + sig * math.sqrt(K / (K - k)) * torch.randn(m, n, generator=gen)
        if x is None:  # the full gradient is built from the k = 16 split; the other snapshots are consistent draws
            x = (k / K) * e + (1 - k / K) * late
            snaps[k] = e
        else:          # e_k = x plus what the later microbatches change: conditional draw given x
            snaps[k] = Sg + (x - Sg) + sig * math.sqrt(K / k - 1) * torch.randn(m, n, generator=gen)
    other = Sg + sig * torch.randn(m, n, generator=gen)
    noise = (x - other) / 2
    base, recs = S.snap_rows(x, noise, snaps, bmap, nvals, (0.5, 1.0), ("t",), "cpu")
    nv = nvals.tolist()
    big = [b for b in range(S.NB) if nv[b] >= 20000]
    sxx, snn = base[0].tolist(), base[1].tolist()
    worst = dict(one=0.0, onec=0.0, d=0.0, i=0.0, ic=0.0, res=0.0, err=0.0)
    for b in big:
        nu2 = snn[b] / nv[b]
        worst["one"] = max(worst["one"], abs(float(base[3][b]) / nv[b] - qm.h_uncond(math.sqrt(sxx[b] / nv[b] / (12 * nu2)))))
        worst["onec"] = max(worst["onec"], abs(float(base[5][b]) / nv[b]
                                               - qm.h_cond_buckets(math.sqrt(sxx[b] / nv[b] / (12 * nu2)), S.NU)))
    for (k, ratio), rec in recs.items():
        for b in big:
            nu2 = snn[b] / nv[b]
            vx, ve, cov = sxx[b] / nv[b] / nu2, float(rec[0][b]) / nv[b] / nu2, float(rec[1][b]) / nv[b] / nu2
            res = qm.res_var(vx, ve, cov, ratio * ratio)
            worst["d"] = max(worst["d"], abs(float(rec[2][b]) / nv[b] - qm.h_uncond(math.sqrt(ve / (12 * ratio * ratio)))))
            worst["i"] = max(worst["i"], abs(float(rec[6][b]) / nv[b] - qm.h_uncond(math.sqrt(res / 12))))
            worst["ic"] = max(worst["ic"], abs(float(rec[8][b]) / nv[b] - qm.h_cond_buckets(math.sqrt(res / 12), S.NU)))
            worst["res"] = max(worst["res"], abs(float(rec[10][b]) / nv[b] / nu2 / res - 1))
            worst["err"] = max(worst["err"], abs(float(rec[11][b]) / nv[b] / nu2 - 1))
    # The index of a late, coarsely quantized snapshot is not Gaussian: the dictionary's uniform quantization
    # error is a large part of the residual. The Gaussian model is then off by up to 0.03 bits (0.022 here).
    check("snap_rows: plain coder = model within 0.02 bits (index: 0.03)", max(worst["one"], worst["d"]) < 0.02 and worst["i"] < 0.03,
          f"one {worst['one']:.4f} dictionary {worst['d']:.4f} index {worst['i']:.4f}")
    check("snap_rows: bucketed coder = model within 0.02 bits", max(worst["onec"], worst["ic"]) < 0.02,
          f"one {worst['onec']:.4f} index {worst['ic']:.4f}")
    check("snap_rows: residual variance = model within 3%, decoded error = full-batch noise within 3%",
          worst["res"] < 0.03 and worst["err"] < 0.03, f"{worst['res']:.4f} {worst['err']:.4f}")
    # a later snapshot leaves a smaller residual: res2(k) falls with k in every large bin
    r = {k: recs[(k, 0.5)][10] for k in (16, 24, 28)}
    check("snap_rows: the residual falls from k = 16 to 24 to 28", all(float(r[16][b]) > float(r[24][b]) > float(r[28][b]) for b in big),
          " ".join(f"{float(r[k][big[-1]]) / snn[big[-1]]:.3f}" for k in (16, 24, 28)))
    # the model's scaling assumption on this synthetic data: Var(e_k) - signal = (K / k) x the instance's noise
    b = big[-1]
    got = [(float(recs[(k, 0.5)][0][b]) - float(recs[(k, 0.5)][1][b])) / (snn[b] * 2) for k in (16, 24, 28)]
    check("synthetic partial batches: See - Sxe = (K / k - 1) x the instance's noise",
          all(abs(g - (32 / k - 1)) < 0.05 for g, k in zip(got, (16, 24, 28))), str([round(g, 3) for g in got]))


# ------------------------------------------------------------------------------------------------ toy end to end
class Entry:
    def __init__(self, name, model_param, main_param, split):
        self.name, self.model_param, self.main_param, self.split = name, model_param, main_param, split
        self.mom = torch.zeros_like(main_param.data)
        self.own_grad = None
        self.torch_optimizer = None

    def momentum(self):
        return self.mom

    def is_qkv(self):
        return self.split is not None

    def qkv_split_shapes(self):
        return self.split


def test_measure(gen):
    import torch.distributed as dist

    K, MU, LR, WD, HS, SIG = 8, 0.95, 3e-3, 0.01, 0.5, 0.05
    shapes = [("layers.0.mlp.linear_fc1.weight", (48, 160), None), ("layers.0.self_attention.linear_qkv.weight", (64, 96), [8, 4, 4]),
              ("layers.0.mlp.linear_fc2.weight", (160, 48), None)]
    target = [torch.randn(*s, generator=gen) * 0.1 for _, s, _ in shapes]
    entries, params = [], []
    for name, s, split in shapes:
        main = torch.nn.Parameter(torch.randn(*s, generator=gen) * 0.1, requires_grad=False)
        model = torch.nn.Parameter(main.data.to(torch.bfloat16), requires_grad=False)
        model.main_grad = torch.zeros(*s)
        entries.append(Entry(name, model, main, split))
        params.append(model)
    params.append(torch.nn.Parameter(torch.zeros(10, dtype=torch.bfloat16), requires_grad=False))  # not a Muon matrix
    noise = {}
    seen = []

    def grad(t, inst, j, batches):
        key = (t, inst, j)
        if key not in noise:
            noise[key] = torch.randn(K, *shapes[j][1], generator=gen) * SIG * math.sqrt(K)
        return HS * (entries[j].model_param.data.float() - target[j]) + noise[key][batches].mean(0)

    state = {"t": 0}

    def fwdbwd(batches):
        seen.append([p.data.float().clone() for p in params])
        tot = 0.0
        for j, e in enumerate(entries):
            a, b = grad(state["t"], 0, j, batches), grad(state["t"], 1, j, batches)
            e.own_grad, e.model_param.main_grad = a, (a + b) / 2
            tot += float((e.model_param.data.float() - target[j]).pow(2).sum())
        return 0.5 * HS * tot

    old_all_reduce = dist.all_reduce
    dist.all_reduce = lambda tensor, op=None, group=None: None  # one process: every sum is the local value
    out = os.environ.get("SPLITPROBE_TEST_OUT") or tempfile.mkdtemp(prefix="splitprobe_")
    os.makedirs(out, exist_ok=True)
    try:
        pr = S.SplitProbe.__new__(S.SplitProbe)
        pr.DEVICE = "cpu"
        pr.first, pr.last, pr.out_dir, pr.rank, pr.ninst, pr.inst, pr.clip = 1, 4, out, 0, 2, 0, 0.0
        pr.recording, pr.ready, pr.theta_prev, pr.measured, pr.first_seen = None, True, None, 0, None
        pr.prov, pr.prov_step, pr.main_prev, pr.main_step = None, -1, None, -1
        pr.params = params
        pr.all_entries = [{"e": e, "mu": MU, "nesterov": True, "split": e.split, "pidx": j, "measured": j % 2 == 0,
                           "kinds": [S.kind_of(e.name, p if e.split else -1, len(e.split) if e.split else 1)
                                     for p in range(len(e.split) if e.split else 1)]} for j, e in enumerate(entries)]
        pr.entries = [x for x in pr.all_entries if x["measured"]]
        pr.muon_idx = [0, 1, 2]
        pr._fwdbwd = fwdbwd
        pr._agree = lambda ok, what: (_ for _ in ()).throw(RuntimeError(what)) if not ok else None
        pr._open_files()
        model = [types.SimpleNamespace(parameters=lambda: iter(params), zero_grad_buffer=lambda: None)]
        pr.model = model
        expect_dd, got_parts = {}, {}
        for t in range(1, 5):
            state["t"] = t
            ctx = types.SimpleNamespace(state=types.SimpleNamespace(train_state=types.SimpleNamespace(step=t - 1)), model=model,
                                        grad_norm=None, loss_dict=None, optimizer=None)
            pr.on_train_step_start(ctx)
            loss = fwdbwd(list(range(K)))          # training's forward / backward at theta_{t-1}
            seen.clear()
            for e in entries:                      # the toy optimizer: Megatron's Muon with Nesterov, weight decay
                g = e.model_param.main_grad.clone()
                e.mom = torch.lerp(e.mom, g, 1 - MU)
                N = torch.lerp(g, e.mom, MU)
                O = S.join_parts([S.ns(p) for p in P.split_parts(N, e.split)], e.split)
                e.main_param.data = e.main_param.data - LR * O - LR * WD * e.main_param.data
                e.main_param.grad = g
                e.model_param.data = e.main_param.data.to(torch.bfloat16)
            ctx.loss_dict = {"lm loss": loss}
            pr.recording = list(range(K))
            prev = [q.float().clone() for q in pr.theta_prev]
            had_prov = pr.prov is not None and pr.prov_step == t
            pr.on_train_step_end(ctx)
            # calls: control, K-partials, then (if any) the provisional weights
            got_parts[t] = len(seen)
            if had_prov:
                expect_dd[t] = sum(HS * HS * float((seen[-1][j] - prev[j]).pow(2).sum()) for j in (0, 2))
        for f, _ in pr.files.values():
            f.close()
        pr.sfile.close()
        rows = {k: list(csv.reader(open(os.path.join(out, f"{k}_r000.csv")))) for k in ("snap", "prov", "provpart", "prep")}
        steps = list(csv.DictReader(open(os.path.join(out, "steps.csv"))))
        cols_ok = all(len(r) == len(c) for k, c in (("snap", S.SNAP_COLS), ("prov", S.PROV_COLS), ("provpart", S.PART_COLS),
                                                    ("prep", S.PREP_COLS)) for r in rows[k])
        check("toy run: 4 steps measured, every row has its header's width", pr.measured == 4 and len(steps) == 4 and cols_ok,
              f"{[len(v) - 1 for v in rows.values()]} rows")
        check("toy run: evaluations per step = control + partial batches (+ provisional from the third step)",
              [got_parts[t] for t in range(1, 5)] == [4, 4, 5, 5], str(got_parts))
        nbins = {s: len({int(b) for b in S.coef_bins(min(s), max(s))[0].flatten().tolist()}) for s in ((48, 160),)}[(48, 160)]
        check("toy run: row counts", len(rows["snap"]) - 1 == 4 * 2 * nbins * len(S.KS) * len(S.RATIOS)
              and len(rows["prep"]) - 1 == 3 * 5 and len(rows["provpart"]) - 1 == 2 * 2 and len(rows["prov"]) - 1 == 2 * 2 * nbins,
              f"snap {len(rows['snap']) - 1} prep {len(rows['prep']) - 1} provpart {len(rows['provpart']) - 1} prov {len(rows['prov']) - 1}")
        prep = [dict(zip(S.PREP_COLS, r)) for r in rows["prep"][1:]]
        check("toy run: the fit recovers the optimizer's step (a = -lr, b = -lr wd, residual ~ 0)",
              all(abs(float(r["a"]) + LR) < 1e-5 and abs(float(r["b"]) + LR * WD) < 1e-5 and float(r["resid"]) < 1e-3 for r in prep),
              f"max residual {max(float(r['resid']) for r in prep):.2e}")
        check("toy run: the provisional update differs from the exact one by less than one instance alone does",
              all(0 < float(r["dprov2"]) <= float(r["dn2"]) * 1.0001 for r in prep),
              f"mean dprov2 / dn2 {sum(float(r['dprov2']) for r in prep) / sum(float(r['dn2']) for r in prep):.3f}")
        dd = {int(r["step"]): float(r["dd"]) for r in steps}
        ok = all(abs(dd[t] / expect_dd[t] - 1) < 2e-3 for t in expect_dd) and all(dd[t] == 0 for t in (1, 2))
        check("toy run: |dG|^2 = (curvature x provisional shift)^2 on the measured matrices", ok and len(expect_dd) == 2,
              str({t: (round(dd[t], 6), round(expect_dd[t], 6)) for t in expect_dd}))
        fin = all(math.isfinite(float(v)) for k in rows for r in rows[k][1:] for v in r[7:] if v not in ("",))
        nanp = [r["loss_prov"] for r in steps]
        check("toy run: all values finite; no provisional loss on the first two steps",
              fin and nanp[0] == "nan" and nanp[1] == "nan" and all(math.isfinite(float(v)) for v in nanp[2:]), str(nanp))
        snap = [dict(zip(S.SNAP_COLS, r)) for r in rows["snap"][1:]]
        e16 = sum(float(r["err2"]) for r in snap) / sum(float(r["Snn"]) for r in snap)
        check("toy run: decoded error of the two-phase message = the full batch's noise (pooled, within 10%)", abs(e16 - 1) < 0.1,
              f"{e16:.3f}")
    finally:
        dist.all_reduce = old_all_reduce


def main():
    gen = torch.Generator().manual_seed(4321)
    test_against_bench(gen)
    test_parts_and_projection(gen)
    test_provisional_identity(gen)
    test_fit(gen)
    test_exchange(gen)
    test_snap_rows(gen)
    try:
        test_measure(gen)
    except Exception:
        import traceback

        check("toy run", False, traceback.format_exc())
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
