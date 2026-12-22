"""Two-phase exchange ("dictionary" early, "index" late), k = 16 analogue: GPU bench on the traces of 5553596
(WORKLOG section 30; sibling of analysis/2026-12-15-codec-basis-predictor/scripts/peer_bench.py, whose trace loading
it copies; it imports the 2026-12-09 xdc_codec_bench.py, unchanged).

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> EVALS=494,1004,104 \
        TEST=analysis/2026-12-22-wan-link-model/scripts/snapshot_bench.py NPROC=4 SNAP=<snapshot> \
        sbatch tests/run_dion_tests.sbatch

Every process first runs the bench's self-test and this file's (exit 1 if any fails), then its share of the trace
(same split as peer_bench). SELFTEST_ONLY=1 stops after the tests; MAX_MATRICES=k takes only the first k matrices of
each rank (smoke); SYNTH=1 replaces the trace by three synthetic parts (pipeline test without a trace, CPU is enough).

Idea under test. A datacenter could send a snapshot of its gradient after k of its K micro-batches while the others
still compute, and at the end only the residual of the full gradient against that snapshot. No trace holds partial
gradients, but the two datacenters' gradients of one step are two halves of one batch at the same weights. So here

    source    g = (G_A + G_B) / 2     the gradient to deliver (plays one datacenter's full gradient)
    snapshot  a = G_A                 its first half (k = K / 2, phi = 0.5)

both in the codec's shared basis `cur` (SVD of mu^2 M_t + (1 - mu^2) c_{t-1} G_{t-1}, completed to n x n), in the
bench's 8 rank bins. nu_b = rms of (a - b) / 2 in bin b of THIS step = the source's own noise (the codec would take
the previous step's; the step sizes are side information either way).

Arms, per eval step, part and cf (cf = error variance / the source's noise variance; 0.5 is the codec's operating
point for one datacenter's message, 1.0 is B's absolute cap sqrt(12) nu_b):

  one message   g quantized with the final step sqrt(12 cf) nu_b                           -> bits, error
  two-phase     a quantized with step ratio x final step ("dictionary"); per bin the best coefficient c_b of g on the
                decoded snapshot (side information); residual g - c_b a_hat quantized with the final step ("index").
                The decoded gradient c_b a_hat + r_hat has the one-message arm's error by construction (checked).

Quantizer: the bench's subtractive dither (symbol = round(x / step + u), decoded (symbol - u) step). Bits per bin, two
coders: "u" one frequency table per (part, bin), as the bench; "c" one table per (part, bin, dither bucket), 8 buckets
of u (the dither is known to both sides). Entropy and table cost (TABLE bits per used symbol) are written separately.

Output per window and process (CSV): bins_e<e0>_p<proc>.csv (second moments per part and bin), one_..., two_...
Summary (login node, stdlib): scripts/summarize_snapshot.py <raw> <out>, which compares with the Gaussian entropy
model of scripts/qmodel.py.
"""

import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, HERE)
import qmodel as qm  # noqa: E402
import xdc_codec_bench as xb  # noqa: E402
from xdc_codec_bench import MU, NB, TABLE, Basis, coef_bins, full_v, make_gen, nest, rank_bins, thin_svd  # noqa: E402

CFS = tuple(float(x) for x in os.environ.get("CFS", "0.5,1.0").split(","))
RATIOS = tuple(float(x) for x in os.environ.get("RATIOS", "0.25,0.5,1.0").split(","))
NU = 8  # dither buckets of the conditioned coder

BIN_FIELDS = ["eval0", "t", "pid", "name", "kind", "m", "n", "bin", "values", "Saa", "Sbb", "Sab"]
ONE_FIELDS = ["eval0", "t", "pid", "kind", "bin", "cf", "step", "ent_u", "tab_u", "ent_c", "tab_c", "err2"]
TWO_FIELDS = ["eval0", "t", "pid", "kind", "bin", "cf", "ratio", "d_ent_u", "d_tab_u", "d_ent_c", "d_tab_c",
              "i_ent_u", "i_tab_u", "i_ent_c", "i_tab_c", "res2", "err2", "coef"]


def dq(x, stepmap, gen):
    """Subtractive dithered uniform quantizer of the bench (xb.dquant), returning symbols and dither too."""
    u = torch.rand(x.shape, generator=gen, device=x.device, dtype=x.dtype) - 0.5
    q = torch.round(x / stepmap + u)
    return q, u, (q - u) * stepmap


def bin_dot(x, y, bmap):
    return torch.bincount(bmap.flatten(), weights=(x.double() * y.double()).flatten(), minlength=NB)[:NB]


def bin_bits(q, bmap, u=None, force_unique=False):
    """Per bin (fp64 tensors of length NB): empirical entropy of the symbols in bits, and the table cost (TABLE bits
    per used symbol). One table per bin, or per bin and dither bucket if u is given."""
    qi = q.long()
    lo = int(qi.min())
    width = int(qi.max()) - lo + 1
    if u is None:
        rows, nrows = bmap, NB
    else:
        rows, nrows = bmap * NU + ((u + 0.5) * NU).long().clamp_(0, NU - 1), NB * NU
    key = (rows * width + (qi - lo)).flatten()
    ent = torch.zeros(nrows, dtype=torch.float64, device=q.device)
    tab = torch.zeros(nrows, dtype=torch.float64, device=q.device)
    if nrows * width <= (1 << 26) and not force_unique:
        cnt = torch.bincount(key, minlength=nrows * width).view(nrows, width).double()
        tot = cnt.sum(1, keepdim=True).clamp_min(1)
        nz = cnt > 0
        ent = torch.where(nz, -cnt * torch.log2(torch.where(nz, cnt, torch.ones_like(cnt)) / tot),
                          torch.zeros_like(cnt)).sum(1)
        tab = TABLE * nz.sum(1).double()
    else:
        kb, c1 = torch.unique(key, return_counts=True)
        r, c1 = kb // width, c1.double()
        tot = torch.zeros(nrows, dtype=torch.float64, device=q.device).index_add_(0, r, c1)
        ent.index_add_(0, r, -c1 * torch.log2(c1 / tot[r]))
        tab.index_add_(0, r, torch.full_like(c1, float(TABLE)))
    if u is not None:
        ent, tab = ent.view(NB, NU).sum(1), tab.view(NB, NU).sum(1)
    return ent, tab


def code_step(a, b, bmap, nvals, key, dev):
    """a, b: the two halves' coefficients (fp32, m x n). Returns (sums, one_rows, two_rows); every row is a list of
    NB-long fp64 tensors, see the *_FIELDS."""
    g = (a + b) / 2
    saa, sbb, sab = bin_dot(a, a, bmap), bin_dot(b, b, bmap), bin_dot(a, b, bmap)
    nu = ((saa + sbb - 2 * sab) / 4 / nvals.clamp_min(1)).clamp_min(0).sqrt()  # the source's noise rms per bin
    one, two = [], []
    for cf in CFS:
        step_f = (math.sqrt(12.0 * cf) * nu).clamp_min(1e-30)
        smap = step_f.to(a.dtype)[bmap]
        q, u, gh = dq(g, smap, make_gen(dev, "snap-one", cf, *key))
        eu, tu = bin_bits(q, bmap)
        ec, tc = bin_bits(q, bmap, u)
        one.append((cf, step_f, eu, tu, ec, tc, bin_dot(gh - g, gh - g, bmap)))
        del q, u, gh
        for ratio in RATIOS:
            q, u, ah = dq(a, smap * ratio, make_gen(dev, "snap-dict", cf, ratio, *key))
            du, dtu = bin_bits(q, bmap)
            dc, dtc = bin_bits(q, bmap, u)
            saha, sgah = bin_dot(ah, ah, bmap), bin_dot(g, ah, bmap)
            coef = torch.where(saha > 0, sgah / saha.clamp_min(1e-300), torch.zeros_like(saha))
            pred = coef.to(a.dtype)[bmap] * ah
            r = g - pred
            q, u, rh = dq(r, smap, make_gen(dev, "snap-idx", cf, ratio, *key))
            iu, itu = bin_bits(q, bmap)
            ic, itc = bin_bits(q, bmap, u)
            err = pred + rh - g
            two.append((cf, ratio, du, dtu, dc, dtc, iu, itu, ic, itc, bin_dot(r, r, bmap), bin_dot(err, err, bmap), coef))
            del q, u, ah, pred, r, rh, err
    return (saa, sbb, sab), one, two


def run_part_snap(data, L, kind, name, pid, eval0, dev, rows_bins, rows_one, rows_two):
    """data[t] = (A, B, M, c) for t in L (wide fp32 on dev; M = momentum before step t). Eval steps eval0 .. eval0 + 3."""
    t_start = time.time()
    m, n = data[L[0]][0].shape
    rb, _ = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = torch.bincount(bmap.flatten(), minlength=NB)[:NB].double()
    assert L[0] <= eval0 - 1 and L[-1] >= eval0 + 3, (L, eval0)
    for t in range(eval0, eval0 + 4):
        A, B, M, _ = data[t]
        Ap, Bp, _, cp = data[t - 1]
        Uh, _, Vh = thin_svd(nest(M, cp, (Ap + Bp) / 2))  # the codec's shared basis `cur`
        bs = Basis(Uh, full_v(Vh))
        a, b = bs.fwd(A), bs.fwd(B)
        del bs, Uh, Vh
        (saa, sbb, sab), one, two = code_step(a, b, bmap, nvals, (eval0, t, name), dev)
        del a, b
        nv, saa, sbb, sab = nvals.tolist(), saa.tolist(), sbb.tolist(), sab.tolist()
        one = [[rec[0]] + [x.tolist() for x in rec[1:]] for rec in one]
        two = [[rec[0], rec[1]] + [x.tolist() for x in rec[2:]] for rec in two]
        for bi in range(NB):
            rows_bins.append([eval0, t, pid, name, kind, m, n, bi, int(nv[bi]), saa[bi], sbb[bi], sab[bi]])
            for rec in one:
                rows_one.append([eval0, t, pid, kind, bi, rec[0]] + [x[bi] for x in rec[1:]])
            for rec in two:
                rows_two.append([eval0, t, pid, kind, bi, rec[0], rec[1]] + [x[bi] for x in rec[2:]])
    return time.time() - t_start


# ------------------------------------------------------------------------------------------------ self-test


def synthetic(dev, m, n, L, seed):
    """Window with a persistent low-rank signal, a period-2 component and datacenter noise; M by Megatron's lerp
    (as basis_bench.synthetic with clip factor 1, but the two datacenters' noises are independent, as two halves of
    a batch are: basis_bench uses +noise / -noise, which leaves the mean gradient free of noise)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64)

    sig = torch.tensor([1.0 / (1 + i) ** 1.5 for i in range(m)], dtype=torch.float64)
    U0, V0 = torch.linalg.qr(rnd(m, m))[0], torch.linalg.qr(rnd(n, n))[0][:, :m]
    M = ((U0 * sig) @ V0.T).float() * 3
    S = rnd(m, n).float() * 0.3
    Dd = (U0[:, :6] @ V0[:, :6].T).float()
    data = {}
    for t in L:
        Gt = S + (-1) ** t * Dd + 0.2 * rnd(m, n).float()
        data[t] = tuple(x.to(dev) for x in (Gt + rnd(m, n).float(), Gt + rnd(m, n).float(), M)) + (1.0,)
        M = torch.lerp(M, Gt, 1 - MU)
    return data


def selftest_snap(dev):
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {msg}", flush=True)

    print("snapshot_bench self-test", flush=True)
    gen = make_gen(dev, "selftest", 0)
    m, n = 256, 1024
    rb, _ = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = torch.bincount(bmap.flatten(), minlength=NB)[:NB].double()

    # 1. bin_bits against the bench's entropy_bits, both code paths, and the dither buckets
    q = torch.round(3.0 * torch.randn(m, n, generator=gen, device=dev))
    u = torch.rand(m, n, generator=gen, device=dev) - 0.5
    e1, t1 = bin_bits(q, bmap)
    e2, t2 = bin_bits(q, bmap, force_unique=True)
    ref = xb.entropy_bits(q, bmap, NB)
    check(abs(float((e1 + t1).sum()) - ref) < 1e-6 * ref, f"bin_bits = entropy_bits ({float((e1 + t1).sum()):.1f} vs {ref:.1f})")
    check(float((e1 - e2).abs().max()) < 1e-6 and float((t1 - t2).abs().max()) == 0, "bincount path = unique path")
    ec, tc = bin_bits(q, bmap, u)
    ec2, tc2 = bin_bits(q, bmap, u, force_unique=True)
    check(float((ec - ec2).abs().max()) < 1e-6 and float((tc - tc2).abs().max()) == 0, "bucketed: bincount path = unique path")
    check(bool((ec <= e1 + 1e-6).all()) and bool((tc >= t1).all()), "bucketed entropy <= plain entropy, tables >= plain")

    # 2. Gaussian coefficients with a known signal-to-noise ratio per bin: bits, residual and error against qmodel
    qsig = [50.0, 10.0, 3.0, 1.0, 0.5, 0.3, 0.2, 0.1]
    nus = [3.0, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5]
    qmap = torch.tensor(qsig, device=dev)[bmap]
    numap = torch.tensor(nus, device=dev)[bmap]
    S = torch.randn(m, n, generator=gen, device=dev) * qmap.sqrt() * numap
    a = S + math.sqrt(2.0) * numap * torch.randn(m, n, generator=gen, device=dev)
    b = S + math.sqrt(2.0) * numap * torch.randn(m, n, generator=gen, device=dev)
    (saa, sbb, sab), one, two = code_step(a, b, bmap, nvals, ("selftest", 1), dev)
    nv = nvals.cpu().tolist()
    big = [bi for bi in range(NB) if nv[bi] >= 20000]
    nu2 = ((saa + sbb - 2 * sab) / 4 / nvals).cpu().tolist()
    vg = ((saa + sbb + 2 * sab) / 4 / nvals).cpu().tolist()
    va = (saa / nvals).cpu().tolist()
    cv = ((saa + sab) / 2 / nvals).cpu().tolist()
    check(all(abs(nu2[bi] / nus[bi] ** 2 - 1) < 0.05 for bi in big), "noise variance per bin recovered within 5%")
    worst = dict(one_u=0.0, one_c=0.0, d_u=0.0, i_u=0.0, i_c=0.0, res=0.0, err=0.0)
    for cf, step_f, eu, tu, ec, tc, e2s in one:
        for bi in big:
            s = math.sqrt(vg[bi] / nu2[bi] / (12 * cf))
            worst["one_u"] = max(worst["one_u"], abs(float(eu[bi]) / nv[bi] - qm.h_uncond(s)))
            worst["one_c"] = max(worst["one_c"], abs(float(ec[bi]) / nv[bi] - qm.h_cond_buckets(s, NU)))
            worst["err"] = max(worst["err"], abs(float(e2s[bi]) / nv[bi] / (cf * nu2[bi]) - 1))
    for cf, ratio, du, dtu, dc, dtc, iu, itu, ic, itc, r2, e2s, coef in two:
        for bi in big:
            d_e = ratio * ratio * cf
            res = qm.res_var(vg[bi] / nu2[bi], va[bi] / nu2[bi], cv[bi] / nu2[bi], d_e)
            worst["d_u"] = max(worst["d_u"], abs(float(du[bi]) / nv[bi] - qm.h_uncond(math.sqrt(va[bi] / nu2[bi] / (12 * d_e)))))
            worst["i_u"] = max(worst["i_u"], abs(float(iu[bi]) / nv[bi] - qm.h_uncond(math.sqrt(res / (12 * cf)))))
            worst["i_c"] = max(worst["i_c"], abs(float(ic[bi]) / nv[bi] - qm.h_cond_buckets(math.sqrt(res / (12 * cf)), NU)))
            worst["res"] = max(worst["res"], abs(float(r2[bi]) / nv[bi] / nu2[bi] / res - 1))
            worst["err"] = max(worst["err"], abs(float(e2s[bi]) / nv[bi] / (cf * nu2[bi]) - 1))
    check(len(big) >= 3, f"{len(big)} bins with >= 20000 values")
    check(max(worst[k] for k in ("one_u", "d_u", "i_u")) < 0.02,
          f"plain coder = model within 0.02 bits (one {worst['one_u']:.4f}, dictionary {worst['d_u']:.4f}, index {worst['i_u']:.4f})")
    check(max(worst["one_c"], worst["i_c"]) < 0.02,
          f"bucketed coder = model within 0.02 bits (one {worst['one_c']:.4f}, index {worst['i_c']:.4f})")
    check(worst["res"] < 0.03, f"residual variance = model within 3% ({worst['res']:.4f})")
    check(worst["err"] < 0.03, f"decoded error variance = cf x noise within 3%, both arms ({worst['err']:.4f})")
    # the index is cheaper than the one message, and a finer dictionary makes it cheaper still
    for cf in CFS:
        o = sum(float(r[2].sum()) for r in one if r[0] == cf)
        idx = {r[1]: float(r[6].sum()) for r in two if r[0] == cf}
        rs = sorted(idx)
        check(all(idx[x] < o for x in rs) and all(idx[rs[i]] <= idx[rs[i + 1]] * 1.001 for i in range(len(rs) - 1)),
              f"cf {cf:g}: index bits {', '.join(f'{idx[x] / sum(nv):.3f}' for x in rs)} < one message {o / sum(nv):.3f}, rising with the ratio")

    # 3. end to end on a synthetic window: shapes, finiteness, error variance
    L = list(range(96, 104))
    data = synthetic(dev, 96, 384, L, 3)
    rb_, ro_, rt_ = [], [], []
    run_part_snap(data, L, "synthetic", "synthetic.0", "s0", 100, dev, rb_, ro_, rt_)
    check(len(rb_) == 4 * NB and len(ro_) == 4 * NB * len(CFS) and len(rt_) == 4 * NB * len(CFS) * len(RATIOS),
          f"row counts {len(rb_)} / {len(ro_)} / {len(rt_)}")
    flat = [v for row in rb_ + ro_ + rt_ for v in row if isinstance(v, float)]
    check(all(v == v and abs(v) < 1e300 for v in flat), "all values finite")
    nb_ = {(r[1], r[7]): r for r in rb_}
    num = den = 0.0
    for r in rt_:
        base = nb_[(r[1], r[4])]
        nu2_ = (base[9] + base[10] - 2 * base[11]) / 4
        num, den = num + r[16], den + r[5] * nu2_
    check(abs(num / den - 1) < 0.03, f"end to end: pooled decoded error / (cf x noise) = {num / den:.4f}")
    print(f"snapshot_bench self-test: {'PASSED' if ok else 'FAILED'}", flush=True)
    return ok


# ------------------------------------------------------------------------------------------------ main


def write_all(out_dir, e0, proc, rows_bins, rows_one, rows_two):
    xb.write_csv(os.path.join(out_dir, f"bins_e{e0}_p{proc}.csv"), BIN_FIELDS, rows_bins)
    xb.write_csv(os.path.join(out_dir, f"one_e{e0}_p{proc}.csv"), ONE_FIELDS, rows_one)
    xb.write_csv(os.path.join(out_dir, f"two_e{e0}_p{proc}.csv"), TWO_FIELDS, rows_two)


def main():
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC", "1")))
    dev = f"cuda:{proc}" if torch.cuda.is_available() else "cpu"
    if dev.startswith("cuda"):
        torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    if os.environ.get("SKIP_BENCH_SELFTEST") != "1" and not xb.selftest(dev):
        sys.exit(1)
    if not selftest_snap(dev):
        sys.exit(1)
    print(f"[p{proc}] self-tests {time.time() - t0:.1f} s; CFS {CFS} RATIOS {RATIOS}", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    out_dir = os.environ["OUT"]
    evals0 = [int(x) for x in os.environ["EVALS"].split(",")]
    os.makedirs(out_dir, exist_ok=True)

    if os.environ.get("SYNTH") == "1":
        for e0 in evals0:
            L = list(range(e0 - 4, e0 + 4))
            rows_bins, rows_one, rows_two = [], [], []
            for i, (m, n) in enumerate(((128, 512), (192, 192), (64, 1024))[proc::nproc]):
                sec = run_part_snap(synthetic(dev, m, n, L, 10 * e0 + i), L, f"synth{m}x{n}", f"synth.{i}", f"p{proc}.{i}",
                                    e0, dev, rows_bins, rows_one, rows_two)
                print(f"[p{proc}]   synth.{i} {m}x{n}: {sec:.1f} s", flush=True)
            write_all(out_dir, e0, proc, rows_bins, rows_one, rows_two)
        print(f"[p{proc}] DONE (synthetic) {time.time() - t0:.0f} s", flush=True)
        return

    trace_dir, stats_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"]
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    for e0 in evals0:  # the loading below is peer_bench.main's
        L = list(range(e0 - 4, e0 + 4))
        assert all(t in g_files for t in L), f"missing gradient steps in {L}"
        if L[0] in m_files:
            mstep, forward = L[0], True
        elif L[-1] + 1 in m_files:
            mstep, forward = L[-1] + 1, False
        else:
            raise FileNotFoundError(f"no momentum at {L[0]} or {L[-1] + 1}")
        where, meta = {}, {}
        for (inst, rank), path in g_files[L[0]].items():
            f = torch.load(path, map_location="cpu")
            for i, nme in enumerate(f["names"]):
                where.setdefault(nme, {})[inst] = rank
                if inst == 0:
                    split = f.get("qkv_split_shapes", [None] * len(f["names"]))[i]
                    meta[nme] = split if f.get("is_qkv", [False] * len(f["names"]))[i] else None
            del f
        ranks0 = sorted({w[0] for w in where.values()})
        mine = ranks0[proc::nproc]
        rows_bins, rows_one, rows_two = [], [], []
        missing_clip, nparts = 0, 0
        for rank0 in mine:
            names = sorted(nme for nme, w in where.items() if w[0] == rank0)
            if max_matrices:
                names = names[:max_matrices]
            rank1 = where[names[0]][1]
            raw = {nme: {} for nme in names}
            for t in L:
                a = torch.load(g_files[t][(0, rank0)], map_location="cpu")["own"]
                b = torch.load(g_files[t][(1, rank1)], map_location="cpu")["own"]
                for nme in names:
                    raw[nme][t] = (a[nme], b[nme])
                del a, b
            mom = torch.load(m_files[mstep][rank0], map_location="cpu")["momentum"]
            print(f"[p{proc}] eval0 {e0}: rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, "
                  f"momentum at {mstep} ({'forward' if forward else 'backward'})", flush=True)
            for nme in names:
                cs = {}
                for t in L:
                    if (t, nme) not in clip:
                        missing_clip += 1
                    cs[t] = clip.get((t, nme), 1.0)
                gs = {t: [x.to(dev).float() for x in raw[nme][t]] for t in L}
                Mfull = {}
                Mt = mom[nme].to(dev).float()
                if forward:
                    for t in L:
                        Mfull[t] = Mt
                        Mt = torch.lerp(Mt, cs[t] * (gs[t][0] + gs[t][1]) / 2, 1 - MU)
                else:
                    for t in reversed(L):
                        Mt = (Mt - (1 - MU) * cs[t] * (gs[t][0] + gs[t][1]) / 2) / MU
                        Mfull[t] = Mt
                qkv = meta.get(nme)
                for pi, (suffix, _) in enumerate(xb.pieces(Mfull[L[0]], qkv)):
                    data = {}
                    for t in L:
                        tr = [xb.pieces(x, qkv)[pi][1] for x in (gs[t][0], gs[t][1], Mfull[t])]
                        if tr[0].shape[0] > tr[0].shape[1]:
                            tr = [x.T for x in tr]
                        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
                    r_, c_ = data[L[0]][0].shape
                    sec = run_part_snap(data, L, xb.kind_of(nme) + suffix, nme + suffix, f"p{proc}.{nparts}", e0, dev,
                                        rows_bins, rows_one, rows_two)
                    nparts += 1
                    print(f"[p{proc}]   {nme + suffix} {r_}x{c_}: {sec:.1f} s", flush=True)
                    del data
                del gs, Mfull
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
            del raw, mom
        if missing_clip:
            print(f"[p{proc}] WARNING: {missing_clip} (step, matrix) clip factors missing, 1.0 used", flush=True)
        write_all(out_dir, e0, proc, rows_bins, rows_one, rows_two)
        print(f"[p{proc}] eval0 {e0} written: {nparts} parts ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
