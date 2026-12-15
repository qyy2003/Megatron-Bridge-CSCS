"""Unit tests of train/perbin.py (per-bin signal / noise / response / persistence of Muon's directions).

Synthetic matrices whose signal s, noise n, response d and basis overlaps are known exactly:
    SNAP=<snapshot with muon-zero1,muon-spectral,xdc-gradstat> TEST=tests/test_perbin.py NPROC=1 \
        sbatch --time=00:10:00 tests/run_dion_tests.sbatch
(run from the repository root; the module is imported from ./train).
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train"))
import perbin as P  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def orthonormal(m, r, gen):
    q, _ = torch.linalg.qr(torch.randn(m, r, generator=gen, dtype=torch.float64))
    return q


def offdiag(r, scale, gen):
    z = torch.randn(r, r, generator=gen, dtype=torch.float64) * scale
    return z - torch.diag(torch.diag(z))


def test_bins():
    want = [(0, 1), (1, 11), (11, 21), (21, 52), (52, 103), (103, 256), (256, 512), (512, 1024)]
    check("bin_edges(1024)", P.bin_edges(1024) == want, str(P.bin_edges(1024)))
    try:
        from megatron.core.optimizer.emerging_optimizers import SpectralStepAdapter
    except Exception as exc:  # snapshot without muon-spectral
        print(f"SKIP  bin_index vs SpectralStepAdapter ({exc})")
        return
    for r in (1, 2, 3, 7, 50, 64, 100, 512, 1024, 2048):
        a = P.bin_index(r).tolist()
        b = SpectralStepAdapter.bin_index(r).tolist()
        check(f"bin_index({r}) = monitor's", a == b)


def test_basis(gen):
    for m, n in ((64, 200), (300, 48), (96, 96)):
        r = min(m, n)
        U0, V0 = orthonormal(m, r, gen), orthonormal(n, r, gen)
        sig = torch.logspace(1, -3, r, dtype=torch.float64)
        X = ((U0 * sig) @ V0.t()).to(DEV).float()
        U, s, V = P.basis(X)
        eye = torch.eye(r, device=DEV)
        e_u = float((U.t() @ U - eye).abs().max())
        e_v = float((V.t() @ V - eye).abs().max())
        rec = float(((U * s) @ V.t() - X).norm() / X.norm())
        desc = bool((s[:-1] >= s[1:] - 1e-6).all())
        dp = float((P.diag_proj(U, X, V) - s).abs().max() / s[0])
        check(f"basis {m}x{n}: orthonormal, U S V^T = X, descending, u^T X v = s",
              e_u < 1e-4 and e_v < 1e-3 and rec < 1e-5 and desc and dp < 1e-5,
              f"|U'U-I| {e_u:.1e} |V'V-I| {e_v:.1e} rec {rec:.1e} diag {dp:.1e}")


def test_exact(gen):
    """s, n, d, dn, up_same and the next-batch sums are exact for gradients U diag(.) V^T + off-diagonal parts."""
    for m, n, ninst in ((80, 240, 2), (240, 80, 2), (128, 128, 4)):
        r = min(m, n)
        U0, V0 = orthonormal(m, r, gen), orthonormal(n, r, gen)
        sig = torch.linspace(5, 0.1, r, dtype=torch.float64)
        N = (U0 * sig) @ V0.t()
        t = torch.randn(r, generator=gen, dtype=torch.float64)
        e = [torch.randn(r, generator=gen, dtype=torch.float64) for _ in range(ninst)]

        def mat(diag, junk=0.3):
            return U0 @ (torch.diag(diag) + offdiag(r, junk, gen)) @ V0.t()

        Gi = [mat(t + ei) for ei in e]
        G = sum(Gi) / ninst
        dev = lambda x: x.to(DEV).float()  # noqa: E731
        sums, U, V, idx, edges, s, nv = P.part_stats(dev(N), dev(G), dev(Gi[0]), ninst)
        es = float((s.double().cpu() - (t + sum(e) / ninst)).abs().max())
        n_true = e[0] - sum(e) / ninst
        en = float((nv.double().cpu() - n_true).abs().max())
        enn = abs(float(sums["nn"].sum()) - float((n_true ** 2).sum()) / (ninst - 1)) / float((n_true ** 2).sum())
        check(f"part_stats {m}x{n} N={ninst}: s, n exact, nn = sum n^2/(N-1)", es < 1e-4 and en < 1e-4 and enn < 1e-5,
              f"s {es:.1e} n {en:.1e} nn {enn:.1e}")
        dl = torch.randn(r, generator=gen, dtype=torch.float64) * 2
        eta = torch.randn(r, generator=gen, dtype=torch.float64) * 0.1
        D = mat(dl)
        Gn = G + D
        Gon = Gi[0] + D + U0 @ torch.diag(eta) @ V0.t()
        ps = P.post_stats(U, V, idx, s, nv, dev(Gn), dev(Gon), ninst)
        d_true = dl
        post_true = t + sum(e) / ninst + dl
        ok = (abs(float(ps["dd"].sum()) - float((d_true ** 2).sum())) / float((d_true ** 2).sum()) < 1e-5
              and abs(float(ps["dm"].sum()) - float(d_true.sum())) < 1e-3
              and abs(float(ps["dnn"].sum()) - float((eta ** 2).sum()) / (ninst - 1)) < 1e-4
              and int(ps["up_same"].sum()) == int((post_true < 0).sum())
              and abs(float(ps["ds"].sum()) - float((d_true * (t + sum(e) / ninst)).sum())) < 1e-3)
        check(f"post_stats {m}x{n}: d, dm, ds, dnn, up_same exact", ok,
              f"dd {float(ps['dd'].sum()):.4f}/{float((d_true ** 2).sum()):.4f} up {int(ps['up_same'].sum())}/"
              f"{int((post_true < 0).sum())}")
        # next batch: the (fp16-stored) basis of this step against another gradient
        t2 = t + dl
        G2 = mat(t2)
        Go2 = G2 + U0 @ torch.diag(eta) @ V0.t()
        pv = P.prev_stats(U.half(), V.half(), s, idx, dev(G2), dev(Go2), ninst)
        ok = (abs(int(pv["prev_up"].sum()) - int((t2 < 0).sum())) <= 2  # fp16 basis: a value near 0 may flip
              and abs(float(pv["prev_dx"].sum()) - float(((t2 - (t + sum(e) / ninst)) ** 2).sum()))
              / float(((t2 - (t + sum(e) / ninst)) ** 2).sum()) < 2e-2
              and abs(float(pv["prev_nn"].sum()) - float((eta ** 2).sum()) / (ninst - 1)) < 2e-2 * float((eta ** 2).sum()) + 1e-3)
        check(f"prev_stats {m}x{n}: next-batch sign count, dx, noise (fp16 basis)", ok,
              f"up {int(pv['prev_up'].sum())}/{int((t2 < 0).sum())}")


def snr_sd(snr, K):
    """sd of (sum ss - sum nn) / sum nn over K independent directions with s = t + a, n = b, a, b ~ N(0, sigma^2),
    t^2 = snr sigma^2 (delta method: Var ss = (4 snr + 2) sigma^4, Var nn = 2 sigma^4). Checked by simulation in
    analysis/2026-12-14-perbin-snr/scripts/unit_tolerance_check.py."""
    return math.sqrt((4 * snr + 2 + 2 * (1 + snr) ** 2) / K)


def test_statistics(gen):
    """Bias-corrected SNR per bin and nn -> sigma^2 over many draws (two instances, half-batch noise).
    Bins come from the fixed, noise-free N (distinct singular values), so bin membership is the true index.
    Tolerance: 5 sd of the estimator over K = (directions in the bin) x trials samples, + 2 % for the ratio's
    O(1/K) bias. (Job 5629338 used sqrt(2 / (K trials)), counting the trials twice; it fails ~80 % of correct
    runs.)"""
    m, n, ninst, trials = 256, 512, 2, 600
    r = min(m, n)
    U0, V0 = orthonormal(m, r, gen), orthonormal(n, r, gen)
    N = ((U0 * torch.linspace(4, 0.2, r, dtype=torch.float64)) @ V0.t()).to(DEV).float()
    sigma_full = 0.5
    t = torch.zeros(r, dtype=torch.float64)
    edges = P.bin_edges(r)
    snr_true = [4.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.02]
    for b, (lo, hi) in enumerate(edges):
        t[lo:hi] = math.sqrt(snr_true[b]) * sigma_full
    acc = None
    for _ in range(trials):
        e = [torch.randn(r, generator=gen, dtype=torch.float64) * sigma_full * math.sqrt(ninst) for _ in range(ninst)]
        Gi = [U0 @ (torch.diag(t + ei) + offdiag(r, 1.0, gen)) @ V0.t() for ei in e]
        G = sum(Gi) / ninst
        sums, *_ = P.part_stats(N, G.to(DEV).float(), Gi[0].to(DEV).float(), ninst)
        sums = {k: v.cpu() for k, v in sums.items()}
        acc = sums if acc is None else {k: acc[k] + sums[k] for k in acc}
    nn_mean = float(acc["nn"].sum() / acc["k"].sum())
    check("nn / k -> full-batch sigma^2", abs(nn_mean / sigma_full ** 2 - 1) < 0.05, f"{nn_mean:.4f} vs {sigma_full ** 2}")
    for b in (0, 5, 6, 7):
        K = float(acc["k"][b])  # already summed over the trials
        snr = float((acc["ss"][b] - acc["nn"][b]) / acc["nn"][b])
        sd = snr_sd(snr_true[b], K)
        tol = 5.0 * sd + 0.02 * snr_true[b]
        check(f"bias-corrected SNR bin {P.BINS[b]}", abs(snr - snr_true[b]) <= tol,
              f"{snr:.3f} vs {snr_true[b]} (z {(snr - snr_true[b]) / sd:+.2f}, tol {tol:.3f}, "
              f"{int(K) // trials} dirs x {trials} trials)")


def test_overlap(gen):
    m, n = 1024, 1536
    r = min(m, n)
    U = orthonormal(m, r, gen).to(DEV).float()
    idx, edges = P.bin_index(r, DEV), P.bin_edges(r)
    k = P.bin_sums(torch.ones(r, device=DEV), idx)
    same, cum = P.overlap_sums(U, U, idx, edges)
    check("overlap with itself = 1", float((same - k).abs().max()) < 1e-3 and float((cum - k).abs().max()) < 1e-3)
    # rotation inside each bin: same-bin overlap stays 1
    R = torch.zeros(r, r, dtype=torch.float64)
    for lo, hi in edges:
        if hi > lo:
            R[lo:hi, lo:hi] = orthonormal(hi - lo, hi - lo, gen)
    W = U @ R.to(DEV).float()
    same, cum = P.overlap_sums(U, W, idx, edges)
    check("rotation within bins: overlap 1", float((same - k).abs().max()) < 2e-3 and float((cum - k).abs().max()) < 2e-3,
          f"{float((same - k).abs().max()):.1e}")
    # Givens rotation by theta between direction 0 (rank 1) and 600 (bin 50-100%)
    th = 0.6
    W = U.clone()
    W[:, 0] = math.cos(th) * U[:, 0] + math.sin(th) * U[:, 600]
    W[:, 600] = -math.sin(th) * U[:, 0] + math.cos(th) * U[:, 600]
    same, cum = P.overlap_sums(U, W, idx, edges)
    c2, s2 = math.cos(th) ** 2, math.sin(th) ** 2
    ok = (abs(float(same[0]) - c2) < 1e-4 and abs(float(cum[0]) - c2) < 1e-4
          and abs(float(same[7]) - (float(k[7]) - s2)) < 1e-2 and abs(float(cum[7]) - float(k[7])) < 1e-2
          and abs(float(same[3]) - float(k[3])) < 1e-3)
    check("Givens rank 1 <-> bin 50-100%: cos^2 / k - sin^2 / cumulative", ok,
          f"bin0 {float(same[0]):.4f}/{c2:.4f} bin7 {float(same[7]):.3f}/{float(k[7]) - s2:.3f} cum7 {float(cum[7]):.3f}")
    # direction moved up in rank: old rank 300 (bin 25-50%) becomes new rank 120 (bin 10-25%)
    perm = list(range(r))
    perm.remove(300)
    perm.insert(120, 300)
    W = U[:, perm]
    same, cum = P.overlap_sums(U, W, idx, edges)
    # old bin 6 loses direction 300 (now in bin 5) and gets old 255 (pushed down from bin 5) instead
    ok = abs(float(same[6]) - (float(k[6]) - 1)) < 1e-2 and abs(float(cum[6]) - float(k[6])) < 1e-2 \
        and abs(float(same[5]) - (float(k[5]) - 1)) < 1e-2 and abs(float(cum[5]) - (float(k[5]) - 1)) < 1e-2
    check("rank shift: same-bin loses it, cumulative keeps the upward move", ok,
          f"same6 {float(same[6]):.3f}/{float(k[6]) - 1:.0f} cum6 {float(cum[6]):.3f} same5 {float(same[5]):.3f} "
          f"cum5 {float(cum[5]):.3f}")
    # random bases: same-bin overlap ~ k_b / m per direction
    W = orthonormal(m, r, gen).to(DEV).float()
    same, _ = P.overlap_sums(U, W, idx, edges)
    exp7 = float(k[7]) * float(k[7]) / m
    check("random basis: same-bin overlap ~ k^2/m", abs(float(same[7]) - exp7) < 0.1 * exp7, f"{float(same[7]):.1f} vs {exp7:.1f}")


def test_split_and_kinds():
    ng, shapes, cols = 2, [256, 256, 64, 64], 32
    x = torch.randn(ng * sum(shapes), cols)
    ref = [g.reshape(-1, cols) for g in torch.split(x.view(ng, sum(shapes), -1), shapes, dim=1)]  # Megatron's Muon
    got = P.split_parts(x, shapes)
    check("split_parts = Muon's QKV split", all(torch.equal(a, b) for a, b in zip(ref, got)) and len(got) == 4)
    check("split_parts without split", P.split_parts(x, None)[0] is x)
    names = {
        ("module.decoder.layers.3.self_attention.linear_qkv.weight", 1, 4): "attn_gate",
        ("module.decoder.layers.3.self_attention.linear_qkv.weight", 3, 4): "attn_v",
        ("module.decoder.layers.3.self_attention.linear_proj.weight", -1, 1): "attn_proj",
        ("module.decoder.layers.0.self_attention.in_proj.weight", -1, 1): "gdn_in",
        ("module.decoder.layers.0.self_attention.out_proj.weight", -1, 1): "gdn_out",
        ("module.decoder.layers.0.mlp.linear_fc1.weight", -1, 1): "fc1",
        ("module.decoder.layers.0.mlp.linear_fc2.weight", -1, 1): "fc2",
        ("module.mtp.layers.0.eh_proj.weight", -1, 1): "mtp_eh_proj",
        ("module.mtp.layers.0.transformer_layer.mlp.linear_fc2.weight", -1, 1): "mtp_fc2",
    }
    bad = {k: P.kind_of(*k) for k, v in names.items() if P.kind_of(*k) != v}
    check("kind_of", not bad, str(bad))


def test_find_layer_wise():
    """Discovery of the layer-wise Muon optimizer behind the training loop's chain (job 5630448's bug)."""

    class Chained:
        def __init__(self, subs):
            self.chained_optimizers = subs

    class LayerWise(Chained):
        pass

    class Leaf:
        pass

    lw = LayerWise([Leaf(), Leaf()])
    outer = Chained([lw, Leaf(), Leaf()])  # = Mcore's ChainedOptimizer([layer_wise] + DistOpt results)
    check("find_layer_wise in Mcore's chain", P.find_layer_wise(outer, LayerWise) is lw)
    check("find_layer_wise on itself", P.find_layer_wise(lw, LayerWise) is lw)
    check("find_layer_wise nested", P.find_layer_wise(Chained([Leaf(), Chained([lw])]), LayerWise) is lw)
    for what, opt in (("none", Chained([Leaf()])), ("two", Chained([lw, LayerWise([])]))):
        try:
            P.find_layer_wise(opt, LayerWise)
            check(f"find_layer_wise raises ({what})", False)
        except RuntimeError as exc:
            check(f"find_layer_wise raises ({what})", "found" in str(exc), str(exc))
    try:
        from megatron.core.optimizer import ChainedOptimizer
        from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
        ok = issubclass(LayerWiseDistributedOptimizer, ChainedOptimizer)
        check("Mcore LayerWiseDistributedOptimizer importable (default cls), a ChainedOptimizer", ok)
    except Exception as exc:
        check("Mcore LayerWiseDistributedOptimizer importable (default cls)", False, repr(exc))


def test_missing():
    """Completeness check at exit (a run cut short must not pass as a finished measurement)."""
    pr = object.__new__(P.PerBinProbe)  # no __init__: it would register the exit check in this test
    pr.first, pr.last = 1001, 1016
    cases = [(None, 0, 16), (1001, 16, 0), (1001, 2, 14), (995, 0, 16), (1010, 7, 0), (1010, 3, 4), (1020, 0, 0)]
    bad = []
    for first_seen, measured, want in cases:
        pr.first_seen, pr.measured = first_seen, measured
        if pr.missing() != want:
            bad.append((first_seen, measured, pr.missing(), want))
    check("missing() (first seen, measured -> missing steps)", not bad, str(bad))


def main():
    gen = torch.Generator().manual_seed(1234)
    test_find_layer_wise()
    test_missing()
    test_bins()
    test_basis(gen)
    test_exact(gen)
    test_statistics(gen)
    test_overlap(gen)
    test_split_and_kinds()
    try:
        check("selftest", P.selftest(DEV).endswith("ok"))
    except Exception as exc:
        check("selftest", False, str(exc))
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
