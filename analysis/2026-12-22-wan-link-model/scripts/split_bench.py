"""Two ways to shrink the late message ("index") of the two-phase gradient exchange: GPU bench on the traces of 5553596
(sibling of snapshot_bench.py, whose quantizer, coders, synthetic window and trace loading it reuses; it imports the
2026-12-09 xdc_codec_bench.py, unchanged).

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> EVALS=494,1004,104 \
        TEST=analysis/2026-12-22-wan-link-model/scripts/split_bench.py NPROC=4 SNAP=<snapshot> \
        sbatch tests/run_dion_tests.sbatch

Every process first runs the bench's self-test and this file's (exit 1 if any fails), then its share of the trace
(same split as snapshot_bench). SELFTEST_ONLY=1 stops after the tests; MAX_MATRICES=k takes only the first k matrices
of each rank (smoke); SYNTH=1 replaces the trace by three synthetic parts (pipeline test without a trace, CPU is enough).

Per part, data[t] = (G_A, G_B, M, c): the two datacenters' gradients of step t (wide, m <= n), the momentum before the
step and the clip factor. G = (G_A + G_B) / 2. Rank bins and coefficient bins are the bench's (8 bins).

Part W: coset coding of a datacenter's message against the receiver's own gradient. Both datacenters hold a gradient
of the same step, so A need not send what B can predict from G_B. In the codec's shared basis `cur` (SVD of
mu^2 M_t + (1 - mu^2) c_{t-1} G_{t-1}, completed to n x n), a = U^T G_A Vf, b = U^T G_B Vf, per rank bin:

    step     Delta_b = sqrt(12) nu_b, nu_b = rms of (a - b) / 2 in bin b of THIS step (the codec's absolute cap)
    sender   q = round(x / Delta + u) (subtractive dither u, shared seed); it sends only cs = q mod L
    receiver z = w_b y / Delta + u with its own coefficients y and w_b = <x, y> / <y, y> of the bin (side information),
             and takes the member of the coset nearest to z: khat = cs + L round((z - cs) / L)

khat = q unless |q - z| >= L / 2. Both directions (A sends: x = a, y = b; B sends: x = b, y = a), L in LS; L = 0 is
the plain message (q itself, never wrong). Per bin, direction and L: the bits of the sent symbols with the two coders
of snapshot_bench ("u" one frequency table per (part, bin), "c" one per (part, bin, dither bucket); entropy and table
cost separately) and the number of wrong symbols, counted by decoding. The summarizer charges every wrong symbol a
fixed number of bits (a correction list) and picks L per bin.

Part K: does the symmetric part of the noise move Muon's update? N = mu^2 M + (1 - mu^2) c G, O = NS(N), noise
D = (G_A - G_B) / 2, k = (1 - mu^2) c. In a basis (U, Vf) the coefficients C = U^T D Vf split into the square block
S = C[:, :m], with sym = (S + S^T) / 2 and skew = (S - S^T) / 2, and rect = C[:, m:]. In the basis of N's own singular
vectors the exact polar factor does not respond to sym at first order (N + k E stays U (symmetric) V^T), so a codec
would not have to send it; Newton-Schulz with 5 steps and the codec's basis `cur` (not N's own) are approximations of
that. Measured: for the bases "own" (SVD of N) and "cur", every rank bin and each of the three types, the part E of D
that holds only these coefficients, E2 = |E|^2 and dO2 = |NS(N + k E) - O|^2; bin -1 = all bins of the type together;
type "all" = D itself. gain^2 = dO2 / (k^2 E2) is what the summarizer compares.

Output per window and process (CSV): bins_e<e0>_p<proc>.csv (second moments per part and bin, as snapshot_bench),
coset_... (part W), skew_... (part K). Summary (login node, stdlib): scripts/summarize_split.py <raw> <out>.
"""

import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, HERE)
import snapshot_bench as sb  # noqa: E402
import xdc_codec_bench as xb  # noqa: E402
from snapshot_bench import BIN_FIELDS, NU, bin_bits, bin_dot, dq  # noqa: E402
from xdc_codec_bench import MU, NB, Basis, coef_bins, full_v, make_gen, nest, rank_bins, thin_svd  # noqa: E402

LS = (0, 2, 3, 4, 6, 8, 16, 32)  # coset sizes; 0 = the plain message
TYPES = ("sym", "skew", "rect")
BASES = ("own", "cur")
FAIL_BITS = 48  # bits per wrong symbol, as in summarize_split.py (self-test only)

COSET_FIELDS = ["eval0", "t", "pid", "kind", "bin", "dir", "L", "values", "ent_u", "tab_u", "ent_c", "tab_c", "fails"]
SKEW_FIELDS = ["eval0", "t", "pid", "kind", "basis", "bin", "type", "values", "E2", "dO2", "k", "O2"]


def coset_step(a, b, bmap, nvals, key, dev, keep=None):
    """a, b: the two datacenters' coefficients (fp32, m x n). Returns (sums, recs); recs holds one tuple per direction
    and L: (dir, L, ent_u, tab_u, ent_c, tab_c, fails), the last five NB-long fp64 tensors. keep (self-test): a dict
    that receives dir -> (q, z)."""
    saa, sbb, sab = bin_dot(a, a, bmap), bin_dot(b, b, bmap), bin_dot(a, b, bmap)
    nu = ((saa + sbb - 2 * sab) / 4 / nvals.clamp_min(1)).clamp_min(0).sqrt()  # the noise rms per bin
    step = (math.sqrt(12.0) * nu).clamp_min(1e-30)
    smap = step.to(a.dtype)[bmap]
    flat = bmap.flatten()
    recs = []
    for d, x, y, syy in (("A", a, b, sbb), ("B", b, a, saa)):
        q, u, _ = dq(x, smap, make_gen(dev, "split-msg", *key, d))
        w = torch.where(syy > 0, sab / syy.clamp_min(1e-300), torch.zeros_like(syy))
        z = w.to(a.dtype)[bmap] * y / smap + u  # the receiver's prediction of x / step + u
        if keep is not None:
            keep[d] = (q, z)
        for Lc in LS:
            if Lc == 0:
                sym, fails = q, torch.zeros(NB, dtype=torch.float64, device=q.device)
            else:
                sym = torch.remainder(q, Lc)
                khat = sym + Lc * torch.round((z - sym) / Lc)
                fails = torch.bincount(flat, weights=(khat != q).flatten().double(), minlength=NB)[:NB]
                del khat
            eu, tu = bin_bits(sym, bmap)
            ec, tc = bin_bits(sym, bmap, u)
            recs.append((d, Lc, eu, tu, ec, tc, fails))
        del q, u, z, sym
    return (saa, sbb, sab), recs


def effect(N, O, k, E, orth=xb.ns):
    """(|E|^2, |orth(N + k E) - O|^2) with O = orth(N); no call of orth if E = 0."""
    e2 = xb.s64(E)
    return e2, (xb.s64(orth(N + k * E) - O) if e2 > 0 else 0.0)


def polar(X):
    """Exact polar factor of a wide full-rank matrix (fp64, Gram eigh): the self-test's reference for Newton-Schulz."""
    Xd = X.double()
    lam, Q = torch.linalg.eigh(Xd @ Xd.T)
    return (Q / lam.clamp_min(1e-300).sqrt()) @ Q.T @ Xd


def skew_rows(N, O, D, k, bs, bmap, acc=None, orth=xb.ns):
    """The noise D (m x n) in the basis bs, split into the symmetric and the antisymmetric part of the square block
    (columns < m) and the rest (columns >= m), each per rank bin and over all bins (bin -1). Returns a list of
    (bin, type, values, E2, dO2). Self-test only: acc, a tensor that receives the sum of the per-bin parts E, and
    orth, the orthogonalizer (O must be orth(N))."""
    m, n = D.shape
    C = bs.fwd(D)
    S = C[:, :m]
    out = []
    for typ, P, c0 in (("sym", (S + S.T) / 2, 0), ("skew", (S - S.T) / 2, 0), ("rect", C[:, m:], m)):
        c1 = c0 + P.shape[1]
        bm = bmap[:, c0:c1]
        for bi in list(range(NB)) + [-1]:
            vals = P.numel() if bi < 0 else int((bm == bi).sum())
            if vals == 0:
                out.append((bi, typ, 0, 0.0, 0.0))
                continue
            W = torch.zeros_like(C)
            W[:, c0:c1] = P if bi < 0 else torch.where(bm == bi, P, torch.zeros_like(P))
            E = bs.inv(W)
            if acc is not None and bi >= 0:
                acc += E
            out.append((bi, typ, vals) + effect(N, O, k, E, orth))
            del W, E
    return out


def run_part_split(data, L, kind, name, pid, eval0, dev, rows_bins, rows_coset, rows_skew):
    """data[t] = (A, B, M, c) for t in L (wide fp32 on dev; M = momentum before step t). Eval steps eval0 .. eval0 + 3."""
    t_start = time.time()
    m, n = data[L[0]][0].shape
    rb, _ = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = torch.bincount(bmap.flatten(), minlength=NB)[:NB].double()
    assert L[0] <= eval0 - 1 and L[-1] >= eval0 + 3, (L, eval0)
    for t in range(eval0, eval0 + 4):
        A, B, M, c = data[t]
        Ap, Bp, _, cp = data[t - 1]
        Uh, _, Vh = thin_svd(nest(M, cp, (Ap + Bp) / 2))  # the codec's shared basis `cur`
        cur = Basis(Uh, full_v(Vh))
        del Uh, Vh
        # part W
        a, b = cur.fwd(A), cur.fwd(B)
        (saa, sbb, sab), recs = coset_step(a, b, bmap, nvals, (eval0, t, name), dev)
        del a, b
        nv, saa, sbb, sab = nvals.tolist(), saa.tolist(), sbb.tolist(), sab.tolist()
        recs = [[rec[0], rec[1]] + [x.tolist() for x in rec[2:]] for rec in recs]
        for bi in range(NB):
            rows_bins.append([eval0, t, pid, name, kind, m, n, bi, int(nv[bi]), saa[bi], sbb[bi], sab[bi]])
            for rec in recs:
                rows_coset.append([eval0, t, pid, kind, bi, rec[0], rec[1], int(nv[bi])] + [x[bi] for x in rec[2:6]]
                                  + [int(rec[6][bi])])
        # part K
        N = nest(M, c, (A + B) / 2)
        O = xb.ns(N)
        D = (A - B) / 2
        k = float((1 - MU * MU) * c)
        o2 = xb.s64(O)
        full = effect(N, O, k, D)
        for basis in BASES:
            if basis == "own":
                Uo, _, Vo = thin_svd(N)
                bs = Basis(Uo, full_v(Vo))
                del Uo, Vo
            else:
                bs = cur
            for bi, typ, vals, e2, do2 in skew_rows(N, O, D, k, bs, bmap) + [(-1, "all", m * n) + full]:
                rows_skew.append([eval0, t, pid, kind, basis, bi, typ, vals, e2, do2, k, o2])
            del bs
        del cur, N, O, D
    return time.time() - t_start


# ------------------------------------------------------------------------------------------------ self-test


def selftest_split(dev, seed=0):
    ok = True

    def check(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {msg}", flush=True)

    print("split_bench self-test", flush=True)
    gen = make_gen(dev, "split-selftest", seed)

    # 1. coset decoding on Gaussian coefficients with a known signal-to-noise ratio per bin (built directly, no SVD)
    m, n = 256, 1024
    rb, _ = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = torch.bincount(bmap.flatten(), minlength=NB)[:NB].double()
    nv = nvals.cpu().tolist()
    qsig = [50.0, 10.0, 3.0, 1.0, 0.5, 0.3, 0.2, 0.1]
    nus = [3.0, 2.0, 1.5, 1.2, 1.0, 0.8, 0.6, 0.5]
    qmap = torch.tensor(qsig, device=dev)[bmap]
    numap = torch.tensor(nus, device=dev)[bmap]
    S = torch.randn(m, n, generator=gen, device=dev) * qmap.sqrt() * numap
    a = S + math.sqrt(2.0) * numap * torch.randn(m, n, generator=gen, device=dev)
    b = S + math.sqrt(2.0) * numap * torch.randn(m, n, generator=gen, device=dev)
    keep = {}
    _, recs = coset_step(a, b, bmap, nvals, ("selftest", seed), dev, keep)
    check(len(recs) == 2 * len(LS) and all(nv[bi] > 0 for bi in range(NB)), f"{len(recs)} (direction, L) records, no empty bin")
    worst_a, ok_a, ok_b, ok_c, ok_l0 = 0.0, True, True, True, True
    stat = {}
    for d in ("A", "B"):
        q, z = keep[d]
        dist = (q.double() - z.double()).abs()
        rec = {r[1]: [x.cpu().tolist() for x in r[2:]] for r in recs if r[0] == d}  # L -> eu, tu, ec, tc, fails
        ok_l0 = ok_l0 and sum(rec[0][4]) == 0
        for Lc in LS[1:]:
            # (a) fails = number of |q - z| >= L / 2, up to ties (a band of 1e-5 around L / 2, the fp32 rounding of
            # the decoder's (z - cs) / L) and 1e-4 of the bin's values
            lo = torch.bincount(bmap.flatten(), weights=(dist > Lc / 2 + 1e-5).flatten().double(), minlength=NB)[:NB].cpu().tolist()
            hi = torch.bincount(bmap.flatten(), weights=(dist >= Lc / 2 - 1e-5).flatten().double(), minlength=NB)[:NB].cpu().tolist()
            ex = torch.bincount(bmap.flatten(), weights=(dist >= Lc / 2).flatten().double(), minlength=NB)[:NB].cpu().tolist()
            for bi in range(NB):
                f = rec[Lc][4][bi]
                ok_a = ok_a and lo[bi] - 1e-4 * nv[bi] <= f <= hi[bi] + 1e-4 * nv[bi]
                worst_a = max(worst_a, abs(f - ex[bi]) / nv[bi])
                # (b) the coset index is a function of q: its entropy cannot be larger (both coders)
                ok_b = ok_b and rec[Lc][0][bi] <= rec[0][0][bi] + 1e-6 and rec[Lc][2][bi] <= rec[0][2][bi] + 1e-6
        for bi in range(NB):
            fl = [rec[Lc][4][bi] for Lc in LS[1:]]
            ok_c = ok_c and all(fl[i] >= fl[i + 1] for i in range(len(fl) - 1))  # (c)
            tot = {Lc: rec[Lc][0][bi] + rec[Lc][1][bi] + FAIL_BITS * rec[Lc][4][bi] for Lc in LS}
            best = min(LS[1:], key=lambda Lc: tot[Lc])
            stat[(d, bi)] = (tot[0], tot[best], best)
        del q, z, dist
    check(ok_l0, "L = 0 (plain message): no wrong symbol")
    check(ok_a, f"wrong symbols by decoding = number of |q - z| >= L / 2 (largest difference {worst_a:.1e} of a bin's values)")
    check(ok_b, "entropy of q mod L <= entropy of q in every bin, both coders")
    check(ok_c, "wrong symbols do not increase with L")
    for bi in range(NB):
        txt = ", ".join(f"{d} {stat[(d, bi)][0] / nv[bi]:.3f} -> {stat[(d, bi)][1] / nv[bi]:.3f} (L {stat[(d, bi)][2]})" for d in ("A", "B"))
        print(f"       bin {bi} (signal / noise {qsig[bi]:g}, {int(nv[bi])} values): plain -> best coset, bits per value: {txt}", flush=True)
    # (d) the coset code pays where the receiver's gradient predicts the sender's, and costs nothing where it does not.
    # Signal / noise 3 is the break-even (plain message 1.7 bits, a coset of 4 costs 1.6 bits + its wrong symbols):
    # over random seeds the best coset there is the plain message itself (L >= 6, same alphabet) in 1 case of 8, so
    # only "not above" is required for it; from signal / noise 10 on the saving is at least 5% of the plain message.
    for bi in range(NB):
        if qsig[bi] >= 10:
            check(all(stat[(d, bi)][1] < stat[(d, bi)][0] for d in ("A", "B")),
                  f"bin {bi} (signal / noise {qsig[bi]:g}): best coset below the plain message, both directions")
        elif qsig[bi] >= 3:
            check(all(stat[(d, bi)][1] <= stat[(d, bi)][0] + 1e-6 for d in ("A", "B")),
                  f"bin {bi} (signal / noise {qsig[bi]:g}, break-even): best coset not above the plain message, both directions")
    check(all(stat[(d, NB - 1)][0] <= 1.03 * stat[(d, NB - 1)][1] for d in ("A", "B")),
          f"bin {NB - 1} (signal / noise {qsig[NB - 1]:g}): plain message within 3% of the best coset")
    del a, b, S, keep

    # 2. symmetric / antisymmetric / rectangular parts of a small perturbation of a well-conditioned N
    m2, n2 = 64, 256
    U0 = torch.linalg.qr(torch.randn(m2, m2, generator=gen, device=dev, dtype=torch.float64))[0]
    V0 = torch.linalg.qr(torch.randn(n2, m2, generator=gen, device=dev, dtype=torch.float64))[0]
    s0 = 0.5 + 0.5 * torch.rand(m2, generator=gen, device=dev, dtype=torch.float64)
    N = ((U0 * s0) @ V0.T).float()
    D = torch.randn(m2, n2, generator=gen, device=dev)
    k = 1 - MU * MU
    D = D * (1e-3 * math.sqrt(xb.s64(N)) / (k * math.sqrt(xb.s64(D))))
    rb2, _ = rank_bins(m2, dev)
    bmap2 = coef_bins(m2, n2, rb2)
    Uo, _, Vo = thin_svd(N)
    bs = Basis(Uo, full_v(Vo))
    O = xb.ns(N)
    acc = torch.zeros_like(D)
    rows = skew_rows(N, O, D, k, bs, bmap2, acc)
    rel = math.sqrt(xb.s64(acc - D) / xb.s64(D))
    check(rel < 1e-5, f"sym + skew + rect parts over all bins reconstruct the noise (relative error {rel:.1e})")
    tot = {typ: (vals, e2, do2) for bi, typ, vals, e2, do2 in rows if bi < 0}
    e2_bins = sum(r[3] for r in rows if r[0] >= 0)
    e2_all, do2_all = effect(N, O, k, D)
    check(abs(e2_bins / e2_all - 1) < 1e-4 and abs(sum(v[1] for v in tot.values()) / e2_all - 1) < 1e-4,
          f"energies of the parts add up to the noise's (per bin {e2_bins / e2_all:.6f}, per type {sum(v[1] for v in tot.values()) / e2_all:.6f})")
    check(tot["sym"][0] == m2 * m2 and tot["skew"][0] == m2 * m2 and tot["rect"][0] == m2 * (n2 - m2)
          and sum(r[2] for r in rows if r[0] >= 0) == m2 * m2 + m2 * n2, "positions per type and bin add up")
    # (b) own basis, |k D| = 1e-3 |N|. The exact polar factor does not see the symmetric part. Newton-Schulz with 5
    # steps does: its polynomial ripples between 0.978 and 1.032 over the whole range of singular values, and the
    # response to a symmetric coefficient (i, j) is the divided difference of that polynomial at (s_i, s_j). Over
    # 300 random seeds the ratio below lies between 10 and 21 (median 14), in line with that first-order formula.
    tot_p = {typ: (e2, do2) for bi, typ, vals, e2, do2 in skew_rows(N, polar(N), D, k, bs, bmap2, orth=polar) if bi < 0}
    gp = {typ: tot_p[typ][1] / tot_p[typ][0] / (k * k) for typ in TYPES}
    ratio_p = gp["skew"] / max(gp["sym"], 1e-300)
    check(ratio_p >= 1e4, f"exact polar factor: gain^2 of the symmetric part is {ratio_p:.1e} times smaller than the "
                          f"antisymmetric part's (sym {gp['sym']:.2e}, skew {gp['skew']:.3f}, rect {gp['rect']:.3f})")
    g = {typ: tot[typ][2] / tot[typ][1] / (k * k) for typ in TYPES}
    ratio = g["skew"] / max(g["sym"], 1e-300)
    check(ratio >= 5, f"Newton-Schulz, 5 steps: gain^2 of the symmetric part is {ratio:.1f} times smaller than the "
                      f"antisymmetric part's (sym {g['sym']:.4f}, skew {g['skew']:.3f}, rect {g['rect']:.3f})")
    del N, D, O, acc, bs, Uo, Vo

    # 3. end to end on a synthetic window: row counts, finiteness
    L = list(range(96, 104))
    data = sb.synthetic(dev, 96, 384, L, 3)
    rb_, rc_, rk_ = [], [], []
    run_part_split(data, L, "synthetic", "synthetic.0", "s0", 100, dev, rb_, rc_, rk_)
    exp_k = 4 * len(BASES) * (len(TYPES) * (NB + 1) + 1)
    check(len(rb_) == 4 * NB and len(rc_) == 4 * NB * 2 * len(LS) and len(rk_) == exp_k,
          f"row counts {len(rb_)} / {len(rc_)} / {len(rk_)}")
    flat = [v for row in rb_ + rc_ + rk_ for v in row if isinstance(v, float)]
    check(all(v == v and abs(v) < 1e300 for v in flat), "all values finite")
    print(f"split_bench self-test: {'PASSED' if ok else 'FAILED'}", flush=True)
    return ok


# ------------------------------------------------------------------------------------------------ main


def write_all(out_dir, e0, proc, rows_bins, rows_coset, rows_skew):
    xb.write_csv(os.path.join(out_dir, f"bins_e{e0}_p{proc}.csv"), BIN_FIELDS, rows_bins)
    xb.write_csv(os.path.join(out_dir, f"coset_e{e0}_p{proc}.csv"), COSET_FIELDS, rows_coset)
    xb.write_csv(os.path.join(out_dir, f"skew_e{e0}_p{proc}.csv"), SKEW_FIELDS, rows_skew)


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
    if not selftest_split(dev):
        sys.exit(1)
    print(f"[p{proc}] self-tests {time.time() - t0:.1f} s; LS {LS} dither buckets {NU} bases {BASES}", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    out_dir = os.environ["OUT"]
    evals0 = [int(x) for x in os.environ["EVALS"].split(",")]
    os.makedirs(out_dir, exist_ok=True)

    if os.environ.get("SYNTH") == "1":
        for e0 in evals0:
            L = list(range(e0 - 4, e0 + 4))
            rows_bins, rows_coset, rows_skew = [], [], []
            for i, (m, n) in enumerate(((128, 512), (192, 192), (64, 1024))[proc::nproc]):
                sec = run_part_split(sb.synthetic(dev, m, n, L, 10 * e0 + i), L, f"synth{m}x{n}", f"synth.{i}", f"p{proc}.{i}",
                                     e0, dev, rows_bins, rows_coset, rows_skew)
                print(f"[p{proc}]   synth.{i} {m}x{n}: {sec:.1f} s", flush=True)
            write_all(out_dir, e0, proc, rows_bins, rows_coset, rows_skew)
        print(f"[p{proc}] DONE (synthetic) {time.time() - t0:.0f} s", flush=True)
        return

    trace_dir, stats_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"]
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    for e0 in evals0:  # the loading below is snapshot_bench.main's (peer_bench.main's)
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
        rows_bins, rows_coset, rows_skew = [], [], []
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
                    sec = run_part_split(data, L, xb.kind_of(nme) + suffix, nme + suffix, f"p{proc}.{nparts}", e0, dev,
                                         rows_bins, rows_coset, rows_skew)
                    nparts += 1
                    print(f"[p{proc}]   {nme + suffix} {r_}x{c_}: {sec:.1f} s", flush=True)
                    del data
                del gs, Mfull
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()
            del raw, mom
        if missing_clip:
            print(f"[p{proc}] WARNING: {missing_clip} (step, matrix) clip factors missing, 1.0 used", flush=True)
        write_all(out_dir, e0, proc, rows_bins, rows_coset, rows_skew)
        print(f"[p{proc}] eval0 {e0} written: {nparts} parts ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
