"""Unit tests of megatron.core.optimizer.xdc_gradstat (optional patch set xdc-gradstat).

Checks the per-matrix statistics against synthetic gradients whose properties are known:
shared signal + independent noise, a gradient that persists over steps, row x column and
per-element variance patterns, and the momentum recursion.

    SNAP=<snapshot with muon-zero1,xdc-gradstat> TEST=tests/test_xdc_gradstat.py NPROC=1 \
        sbatch tests/run_dion_tests.sbatch
"""

import math
import sys

import torch

from megatron.core.optimizer import xdc_gradstat as X

DEV = "cuda" if torch.cuda.is_available() else "cpu"
F = {name: i for i, name in enumerate(X.FIELDS)}
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def close(x, y, tol):
    return abs(float(x) - float(y)) <= tol


def bf(x):
    return x.to(torch.bfloat16)


def test_signal_and_noise():
    """a = s + n1, b = s + n2: <a, b> estimates |s|^2 and the norms are those of a and b."""
    torch.manual_seed(0)
    m, n = 512, 384
    s = torch.randn(m, n, device=DEV)
    for rho_true in (0.1, 0.5, 0.9):
        sigma = math.sqrt((1 - rho_true) / rho_true)
        a = bf(s + sigma * torch.randn(m, n, device=DEV))
        b = bf(s + sigma * torch.randn(m, n, device=DEV))
        g = bf((a.float() + b.float()) / 2)
        r = X.MatrixState().update(1, g, a, 2)
        aa, bb, ab, gg = (float(r[F[k]]) for k in ("aa", "bb", "ab", "gg"))
        rho = ab / math.sqrt(aa * bb)
        check(f"signal share {rho_true}", close(rho, rho_true, 0.02), f"measured {rho:.4f}")
        check(f"|a|^2 at {rho_true}", close(aa / float((a.float() ** 2).sum()), 1, 1e-5))
        # b is rebuilt from the bf16 mean: its error is the rounding of g (2^-9 of an entry).
        check(f"|b|^2 at {rho_true}", close(bb / float((b.float() ** 2).sum()), 1, 2e-3),
              f"ratio {bb / float((b.float() ** 2).sum()):.6f}")
        check(f"|g|^2 at {rho_true}", close(gg / float((g.float() ** 2).sum()), 1, 1e-5))


def test_cross_instance_structure():
    """Sign agreement and profile agreement of the two sides, against their known values."""
    torch.manual_seed(6)
    m, n = 512, 384
    s = torch.randn(m, n, device=DEV)
    for rho_true in (0.0, 0.5, 1.0):
        if rho_true == 0.0:
            a, b = torch.randn(m, n, device=DEV), torch.randn(m, n, device=DEV)
        else:
            sigma = math.sqrt((1 - rho_true) / rho_true)
            a = s + sigma * torch.randn(m, n, device=DEV)
            b = s + sigma * torch.randn(m, n, device=DEV)
        r = X.MatrixState().update(1, (a + b) / 2, a, 2)
        expect = 0.5 + math.asin(rho_true) / math.pi  # two Gaussians with correlation rho
        check(f"sign agreement at {rho_true}", close(r[F["sign_agree"]], expect, 0.01),
              f"{float(r[F['sign_agree']]):.4f} vs {expect:.4f}")
    # Both sides share a row x column scale and nothing else: profiles agree, values do not.
    rho = torch.exp(torch.randn(m, device=DEV))
    gamma = torch.exp(0.7 * torch.randn(n, device=DEV))
    scale = (rho[:, None] * gamma[None, :]).sqrt()
    a, b = scale * torch.randn(m, n, device=DEV), scale * torch.randn(m, n, device=DEV)
    r = X.MatrixState().update(1, (a + b) / 2, a, 2)
    check("shared scale: cosine ~ 0", close(float(r[F["ab"]]) / math.sqrt(float(r[F["aa"]]) * float(r[F["bb"]])), 0, 0.02))
    # Each side estimates a profile from one noisy step: for log profiles with variance v and
    # an estimation variance e per side the correlation is v / (v + e), here 0.99 and 0.98.
    check("shared scale: profiles agree", float(r[F["xcorr_row"]]) > 0.97 and float(r[F["xcorr_col"]]) > 0.96,
          f"{float(r[F['xcorr_row']]):.4f} {float(r[F['xcorr_col']]):.4f}")
    own, other = float(r[F["gain_rc_own"]]), float(r[F["gain_rc_other"]])
    check("shared scale: the other side's profile is worth the own one", own > 0.4 and own - 0.08 < other < own,
          f"own {own:.4f} other {other:.4f}")
    a, b = torch.randn(m, n, device=DEV), torch.randn(m, n, device=DEV)
    r = X.MatrixState().update(1, (a + b) / 2, a, 2)
    check("white noise: the other side's profile gains nothing", close(r[F["gain_rc_other"]], 0, 0.01),
          f"{float(r[F['gain_rc_other']]):.5f}")


def test_three_instances():
    """With N instances b is the mean of the others."""
    torch.manual_seed(1)
    a, b1, b2 = (torch.randn(64, 48, device=DEV) for _ in range(3))
    g = (a + b1 + b2) / 3
    r = X.MatrixState().update(1, g, a, 3)
    other = (b1 + b2) / 2
    check("N=3 |b|^2", close(float(r[F["bb"]]) / float((other ** 2).sum()), 1, 1e-4))
    check("N=3 <a,b>", close(float(r[F["ab"]]), float((a * other).sum()), 1e-2 * 64 * 48 ** 0.5))


def test_lags():
    """g_t = c g_{t-1} + noise: the lag-k cosine is c^k; lags without history are nan."""
    torch.manual_seed(2)
    m, n, c = 256, 256, 0.8
    st = X.MatrixState()
    g = torch.randn(m, n, device=DEV)
    gg_hist = {}
    rows = {}
    for step in range(1, 21):
        if step > 1:
            g = c * g + math.sqrt(1 - c * c) * torch.randn(m, n, device=DEV)
        rows[step] = st.update(step, bf(g), bf(g), 2)
        gg_hist[step] = float(rows[step][F["gg"]])
    check("lag 1 is nan at the first step", math.isnan(float(rows[1][F["gg_l1"]])))
    check("lag 8 is nan at step 8", math.isnan(float(rows[8][F["gg_l8"]])))
    check("lag 8 is there at step 9", not math.isnan(float(rows[9][F["gg_l8"]])))
    for k in X.LAGS:
        cos = [float(rows[t][F[f"gg_l{k}"]]) / math.sqrt(gg_hist[t] * gg_hist[t - k])
               for t in range(k + 1, 21)]
        mean = sum(cos) / len(cos)
        check(f"lag {k} cosine", close(mean, c ** k, 0.02), f"{mean:.4f} vs {c ** k:.4f}")
    # A gap in the steps: no history is used across it.
    r = st.update(30, bf(g), bf(g), 2)
    check("no lag across a gap", all(math.isnan(float(r[F[f"gg_l{k}"]])) for k in X.LAGS))
    check("no previous profile across a gap", math.isnan(float(r[F["gain_rc_prev"]])))


def test_variance_models():
    """Entries N(0, rho_i gamma_j): the row x column model saves -(E log2 rho + E log2 gamma)/2."""
    torch.manual_seed(3)
    m, n = 768, 512
    rho = torch.exp(1.0 * torch.randn(m, device=DEV)).double()
    gamma = torch.exp(0.7 * torch.randn(n, device=DEV)).double()
    rho, gamma = rho / rho.mean(), gamma / gamma.mean()
    scale = (rho[:, None] * gamma[None, :]).sqrt().float()
    expect_rc = -0.5 * float(torch.log2(rho).mean() + torch.log2(gamma).mean())
    expect_row = -0.5 * float(torch.log2(rho).mean())
    expect_col = -0.5 * float(torch.log2(gamma).mean())
    st = X.MatrixState()
    for step in range(1, 41):
        g = scale * torch.randn(m, n, device=DEV)
        r = st.update(step, bf(g), bf(g), 2)
    # Profiles of other steps are mixed with MIX of the flat profile before use: with the true
    # profiles rho, gamma and the models rho~, gamma~ the saving is
    # -(E log2 rho~ + E log2 gamma~) / 2 + (1 - E[rho / rho~] E[gamma / gamma~]) / (2 ln 2).
    rho_m, gamma_m = X.mixed(rho), X.mixed(gamma)
    expect_mixed = (-0.5 * float(torch.log2(rho_m).mean() + torch.log2(gamma_m).mean())
                    + (1 - float((rho / rho_m).mean() * (gamma / gamma_m).mean())) / (2 * math.log(2)))
    check("mixing costs little", 0 < expect_rc - expect_mixed < 0.05, f"{expect_rc:.4f} -> {expect_mixed:.4f}")
    for key, expect in (("gain_rc", expect_rc), ("gain_rc_prev", expect_mixed), ("gain_rc_ema", expect_mixed)):
        check(key, close(r[F[key]], expect, 0.02), f"{float(r[F[key]]):.4f} vs {expect:.4f}")
    # A row-only model also absorbs nothing of the columns (and the reverse): for a product
    # of profiles the savings add up.
    check("gain_row", close(r[F["gain_row"]], expect_row, 0.03), f"{float(r[F['gain_row']]):.4f} vs {expect_row:.4f}")
    check("gain_col", close(r[F["gain_col"]], expect_col, 0.03), f"{float(r[F['gain_col']]):.4f} vs {expect_col:.4f}")
    check("row + col = row x col", close(float(r[F["gain_row"]]) + float(r[F["gain_col"]]), float(r[F["gain_rc"]]), 0.03))
    check("kurtosis > 0 before scaling", float(r[F["kurt"]]) > 1.0, f"{float(r[F['kurt']]):.3f}")
    check("kurtosis ~ 0 after scaling", close(r[F["kurt_rc"]], 0, 0.05), f"{float(r[F['kurt_rc']]):.4f}")
    check("profiles correlate", float(r[F["corr_row"]]) > 0.98 and float(r[F["corr_col"]]) > 0.97,
          f"{float(r[F['corr_row']]):.4f} {float(r[F['corr_col']]):.4f}")
    check("no zeros", close(r[F["zeros"]], 0, 1e-4))

    # White Gaussian noise: nothing to gain, kurtosis 0.
    st = X.MatrixState()
    for step in range(1, 31):
        g = torch.randn(m, n, device=DEV)
        r = st.update(step, bf(g), bf(g), 2)
    for key in ("gain_row", "gain_col", "gain_rc", "gain_rc_prev", "gain_rc_ema"):
        check(f"white noise {key}", close(r[F[key]], 0, 0.01), f"{float(r[F[key]]):.5f}")
    # A variance estimated from ~19 effective samples per element costs bits: must be < 0.
    check("white noise gain_elem_ema < 0", -0.3 < float(r[F["gain_elem_ema"]]) < 0,
          f"{float(r[F['gain_elem_ema']]):.4f}")
    check("white noise kurtosis", close(r[F["kurt"]], 0, 0.05), f"{float(r[F['kurt']]):.4f}")


def test_elementwise_model():
    """A per-element variance pattern that is not row x column: only the per-element model sees it."""
    torch.manual_seed(4)
    m, n = 512, 512
    w = torch.exp(1.5 * torch.randn(m, n, device=DEV))
    w = w / w.mean()
    expect = -0.5 * float(torch.log2(w.double()).mean())
    st = X.MatrixState()
    for step in range(1, 81):
        g = w.sqrt() * torch.randn(m, n, device=DEV)
        r = st.update(step, bf(g), bf(g), 2)
    gain = float(r[F["gain_elem_ema"]])
    check("per-element model finds the pattern", 0.5 * expect < gain < expect, f"{gain:.3f} of {expect:.3f}")
    # This step's own profile fits a little of the noise of 512 heavy-tailed entries per row
    # (about +0.04 bit); the previous step's profile cannot.
    check("row x column model does not (own profile)", 0 <= float(r[F["gain_rc"]]) < 0.1, f"{float(r[F['gain_rc']]):.4f}")
    check("row x column model does not (previous profile)", close(r[F["gain_rc_prev"]], 0, 0.05),
          f"{float(r[F['gain_rc_prev']]):.4f}")


def test_momentum_and_clip():
    """mm, gm, am are those of the momentum passed in; gc is the clipped gradient's norm."""
    torch.manual_seed(5)
    m, n, mu = 128, 96, 0.95
    mom = torch.zeros(m, n, device=DEV)
    st = X.MatrixState()
    ok = True
    for step in range(1, 16):
        a = torch.randn(m, n, device=DEV)
        b = torch.randn(m, n, device=DEV)
        g = (a + b) / 2
        used = 0.5 * g
        r = st.update(step, g, a, 2, momentum=mom.clone(), g_used=used)
        ok &= close(r[F["mm"]], (mom ** 2).sum(), 1e-3 * max(1.0, float((mom ** 2).sum())))
        ok &= close(r[F["gm"]], (g * mom).sum(), 1e-2)
        ok &= close(r[F["am"]], (a * mom).sum(), 1e-2)
        ok &= close(float(r[F["gc"]]) / float(r[F["gg"]]), 0.25, 1e-5)
        mom.lerp_(used, 1 - mu)
    check("momentum and clipped-gradient fields", ok)
    r = X.MatrixState().update(1, g, a, 2)
    check("no momentum -> nan", all(math.isnan(float(r[F[k]])) for k in ("mm", "gm", "am", "gc")))


def test_request_is_off_by_default():
    X.request(None)
    X.before_step(object())  # must not touch the optimizer
    X.flush()
    check("before_step is a no-op without a request", X._recorder is None)


def test_profile_that_vanishes():
    """A row that was (almost) zero in the previous step and is not now: the cost stays bounded."""
    torch.manual_seed(7)
    m, n = 256, 256
    st = X.MatrixState()
    g = torch.randn(m, n, device=DEV)
    g[:8] *= 1e-6
    st.update(1, bf(g), bf(g), 2)
    r = st.update(2, bf(torch.randn(m, n, device=DEV)), bf(torch.randn(m, n, device=DEV)), 2)
    # 8 of 256 rows are coded with 1/20 of their variance: about -0.2 bit per value on average.
    check("vanished rows cost a bounded number of bits", -0.5 < float(r[F["gain_rc_prev"]]) < 0,
          f"{float(r[F['gain_rc_prev']]):.4f}")


if __name__ == "__main__":
    print(f"device {DEV}, {len(X.FIELDS)} fields")
    for test in (test_signal_and_noise, test_cross_instance_structure, test_three_instances, test_lags, test_variance_models,
                 test_elementwise_model, test_profile_that_vanishes, test_momentum_and_clip, test_request_is_off_by_default):
        test()
    print(f"{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    sys.exit(1 if failures else 0)
