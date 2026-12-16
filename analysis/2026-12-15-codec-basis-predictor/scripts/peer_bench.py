"""Basis from the other datacenter's message (sequential exchange): GPU bench on the traces of 5553596, sibling of
basis_bench.py (imported, unchanged; it imports the 2026-12-09 xdc_codec_bench.py, unchanged):

    TRACE_DIR=$MBCSCS_CAP/traces/<run> STATS_DIR=<run>/logs/gradstat OUT=<dir> EVALS=494,1004,104 \
        TEST=analysis/2026-12-15-codec-basis-predictor/scripts/peer_bench.py NPROC=4 SNAP=<snapshot> \
        sbatch tests/run_dion_tests.sbatch

Every process first runs the bench's self-test, basis_bench's and this file's (exit 1 if any fails), then its share
of the trace (same split as basis_bench). SELFTEST_ONLY=1 stops after the tests; MAX_MATRICES=k takes only the first
k matrices of each rank (smoke).

Protocol: datacenter A sends first, coded in the `cur` basis; B then codes its own gradient in the basis of
N_hat = mu^2 M_t + (1 - mu^2) c P with P built from A's message (mirrored: B first). Conventions as basis_bench
(M_t = momentum BEFORE step t, c_t = clip factor of step t, G_t = (G_A + G_B) / 2, N_t = mu^2 M_t + (1 - mu^2) c_t G_t).
The basis that codes datacenter X's message (Y = the other datacenter):
  cur          P = c_{t-1} G_{t-1}  (the same for both messages; regression: must equal basis_bench / 5640755)
  oracle       N_t itself            (regression)
  peer         P = c_t G_Y           (Y's exact message: the bound of the idea)
  peer-dec     P = c_{t-1} G_hat_Y,  G_hat_Y = Y's message decoded at the SAME alpha, coded in the `cur` basis
               (the realisable protocol; c_t is not known before the exchange, so c_{t-1})
  peer-dec-ct  as peer-dec with c_t  (only where c varies in the window: how much using c_{t-1} matters)
Codec records (curves CSV, same fields as basis_bench; everything except the basis source as for `cur`):
  cur, oracle, peer, peer-dec(, peer-dec-ct): BOTH messages coded in this kind of basis (A's from B's message and B's
      from A's: not realisable at once, but the like-for-like comparison of the basis with `cur` and `oracle`);
  proto@A, proto-dec@A(, proto-dec-ct@A): A first in the `cur` basis, B in the peer / peer-dec(-ct) basis built
      from A's message; proto*@B mirrored (the summarizer pools @A and @B). Bits = mean over the pair; e_O from the
      decoded average G_hat = (G_hat_A + G_hat_B) / 2, as the bench.
Gains and caps (as basis_bench, so as for `oracle`): gains g_b at step t-1 around the EXACT N_{t-1}, white
noise-level perturbation in bin b of the candidate's basis of step t-1 (for peer: built from c_{t-1} G_{Y,t-1}; for
peer-dec: from Y's decoded message of step t-1 at the same alpha, hence per alpha; so the `cur` codec also runs at the
warm-up step e0 - 1, with its gains measured at e0 - 2); caps sqrt(12) x the rms of the previous step's noise
(G_A - G_B)_{t-1} / 2 in bin b of the candidate's basis of step t. Dither keyed as basis_bench by (scheme "B", alpha,
eval0 key, t, part, datacenter): every candidate gets the same random numbers for the same message.
Basis rows (basis CSV = basis_bench's fields + "dir" = the coded datacenter, "" for cur / oracle): one row per
(part, eval step, candidate, coded datacenter); peer-dec per alpha as cand "peer-dec:<alpha>". Energy matrices:
mean over parts and both directions.
Windows: eval steps e0 .. e0 + 3, warm-up e0 - 1, `cur` gains also at e0 - 2; loaded e0 - 4 .. e0 + 3. Each window's
CSVs are written when it is done: put 104 (the heaviest, with peer-dec-ct) last.
Summary (login node, stdlib): scripts/summarize_peer.py <raw> <out> --ref <basis_bench raw> (regression of cur / oracle).
"""

import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "2026-12-09-xdc-gradient-codec", "scripts"))
sys.path.insert(0, HERE)
import basis_bench as bb  # noqa: E402
import xdc_codec_bench as xb  # noqa: E402
from xdc_codec_bench import (MU, NB, SIDE, Basis, coef_bins, diag_coef, dot64, dquant, full_v, make_gen,  # noqa: E402
                             nest, ns, rank_bins, rms, s64, thin_svd)

ALPHAS = bb.ALPHAS
DCS = ("A", "B")
OTHER = {"A": "B", "B": "A"}
CURVE_FIELDS = bb.CURVE_FIELDS
BASIS_FIELDS = bb.BASIS_FIELDS + ["dir"]
ENERGY_FIELDS = bb.ENERGY_FIELDS
SYM = ("cur", "oracle", "peer", "peer-dec")  # + "peer-dec-ct" where c varies
PROTO = (("proto", "peer"), ("proto-dec", "peer-dec"))  # (protocol name, basis of the second message)


def alab(alpha):
    return f"{alpha:.6g}"


def run_part_peer(data, L, scale2, kind, name, eval0, key_e0, dev, alphas, acc, rows, eacc, ct=False, energies=True,
                  test_hooks=False):
    """data[t] = (A, B, M, c) for t in L (wide fp32 on dev), L = [e0 - 4, ..., e0 + 3]. Returns seconds (and the
    decoded messages if test_hooks: then also the protocol 'proto-cur' = cur + cur, which must equal cur)."""
    t_start = time.time()
    m, n = data[L[0]][0].shape
    rb, cut = rank_bins(m, dev)
    bmap = coef_bins(m, n, rb)
    nvals = [int((bmap == b).sum()) for b in range(NB)]
    evals = [eval0 + i for i in range(4)]
    warm, pre = eval0 - 1, eval0 - 2
    assert L[0] <= warm - 3 and L[0] <= pre - 1 and L[-1] >= evals[-1], (L, eval0)
    G, xs, N = {}, {}, {}
    for t in L:
        A, B, M, c = data[t]
        G[t] = (A + B) / 2
        xs[t] = c * G[t]
        N[t] = nest(M, c, G[t])
    betas = {t: bb.fit_betas(xs, t) for t in [warm] + evals}
    O = {t: ns(N[t]) for t in [pre, warm] + evals}
    ref, own = {}, {}
    for t in evals:
        A, B, M, c = data[t]
        OA, OB = ns(nest(M, c, A)), ns(nest(M, c, B))
        ref[t] = dict(O2=s64(O[t]), dn2=(s64(OA - O[t]) + s64(OB - O[t])) / 2, G2=s64(G[t]),
                      gn2=(s64(A - G[t]) + s64(B - G[t])) / 2, N2=s64(N[t]))
        del OA, OB
        U, s, V = thin_svd(N[t])
        own[t] = (U, s, V, Basis(U, full_v(V)))

    # ---- the pieces of basis_bench.run_part_basis, line for line ----
    def gains(bs, t):
        A, c = data[t][0], data[t][3]
        k = (1 - MU * MU) * c
        Cn = bs.fwd(A - G[t])
        nu_now = [math.sqrt(s64(Cn[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
        del Cn
        gen = make_gen(dev, "sens", key_e0, t, name)
        g2n = []
        for b in range(NB):
            if nvals[b] == 0:
                g2n.append(float("nan"))
                continue
            Z = torch.randn(m, n, generator=gen, device=dev) * (bmap == b)
            E = bs.inv(Z)
            e2 = s64(E)
            Es = E * (nu_now[b] / math.sqrt(e2 / nvals[b]))
            dO = ns(N[t] + k * Es) - O[t]
            g2n.append(s64(dO) / max(s64(Es), 1e-300))
            del Z, E, Es, dO
        return g2n

    def caps(bs, t):
        Cp = bs.fwd((data[t - 1][0] - data[t - 1][1]) / 2)
        capnu = [math.sqrt(s64(Cp[bmap == b]) / nvals[b]) if nvals[b] else 0.0 for b in range(NB)]
        del Cp
        return capnu

    def code(bs, gains_prev, capnu, t, alpha, dc):
        X = data[t][0 if dc == "A" else 1]
        g = [math.sqrt(v) if v == v and v > 0 else 0.0 for v in gains_prev]
        gbar = math.sqrt(sum(nvals[b] * g[b] ** 2 for b in range(NB)) / sum(nvals))
        gen = make_gen(dev, "B", alpha, key_e0, t, name, dc)
        base = alpha * rms(X) * gbar
        st_b = []
        for b in range(NB):
            st = base / g[b] if g[b] > 0 else base
            st = min(st, math.sqrt(12.0) * capnu[b]) if capnu[b] > 0 else st
            st_b.append(max(st, 1e-30))
        stepmap = torch.tensor(st_b, device=dev, dtype=X.dtype)[bmap]
        Ch, bt = dquant(bs.fwd(X), stepmap, gen, bmap, NB + 1, None)
        out = bs.inv(Ch)
        del Ch, stepmap
        return out, bt + SIDE * NB

    def record(cand, t, alpha, pA, bA, pB, bB):
        M, c = data[t][2], data[t][3]
        r = ref[t]
        bits = 0.0
        bits += bA / 2
        bits += bB / 2
        Gh = (pA + pB) / 2
        Oh = ns(nest(M, c, Gh))
        a = acc[(eval0, t, kind, cand, alab(alpha))]
        for i, v in enumerate((1, m * n, bits, scale2 * s64(Oh - O[t]), scale2 * r["O2"], scale2 * r["dn2"],
                               s64(Gh - G[t]), r["G2"], r["gn2"])):
            a[i] += v
        del Gh, Oh

    def stats(lab, t, Nh, Uh, sh, Vh, bs, dirlab):
        A, B, M, c = data[t]
        U, s, V, own_bs = own[t]
        Ru, Rv = U.T @ Uh, V.T @ Vh
        ovU = [float(Ru[:cut[b + 1], :cut[b + 1]].pow(2).sum()) for b in range(NB)]
        ovV = [float(Rv[:cut[b + 1], :cut[b + 1]].pow(2).sum()) for b in range(NB)]
        dg = diag_coef(N[t].double(), Uh, Vh).pow(2).cumsum(0)
        ow = s.pow(2).cumsum(0)
        diag = [float(dg[cut[b + 1] - 1]) for b in range(NB)]
        owns = [float(ow[cut[b + 1] - 1]) for b in range(NB)]
        epred2 = s64(ns(Nh) - O[t])
        r = ref[t]
        rows.append([eval0, t, name, kind, m, n, scale2, lab, f"{c:.6g}", r["N2"], s64(Nh - N[t]), dot64(Nh, N[t]), s64(Nh),
                     r["O2"], r["dn2"], epred2, abs(float(U[:, 0] @ Uh[:, 0])), abs(float(V[:, 0] @ Vh[:, 0])),
                     float(sh[0] / s[0]), betas[t][0], betas[t][1][0], betas[t][1][1]]
                    + ovU + ovV + [cut[b + 1] for b in range(NB)] + diag + owns + [dirlab])
        if energies:
            for X, xl in ((N[t], "N"), ((A - B) / 2, "d")):
                E = bb.energy_matrix(X, own_bs, bs, bmap, nvals) / max(s64(X), 1e-300)
                a = eacc[(eval0, t, lab, xl)]
                a[0] += 1
                for i in range(NB * NB):
                    a[1 + i] += float(E.view(-1)[i])

    dec = {}  # (cand, t, alpha, coded datacenter) -> (decoded message, bits)

    def run_cand(cand, nh_fn, variants, steps, codec_steps):
        """variants: (coded datacenter or None = both, alpha or None = all); one basis per variant and step."""
        gp = {}
        for t in steps:
            for v in variants:
                dcv, alv = v
                Nh = nh_fn(t, dcv, alv)
                Uh, sh, Vh = thin_svd(Nh)
                bs = Basis(Uh, full_v(Vh))
                if t in codec_steps:
                    capnu = caps(bs, t)
                    for alpha in (alphas if alv is None else (alv,)):
                        for dc in (DCS if dcv is None else (dcv,)):
                            dec[(cand, t, alpha, dc)] = code(bs, gp[(v, t - 1)], capnu, t, alpha, dc)
                if t in evals:
                    stats(cand if alv is None else f"{cand}:{alab(alv)}", t, Nh, Uh, sh, Vh, bs, dcv or "")
                if t != evals[-1]:
                    gp[(v, t)] = gains(bs, t)
                del bs, Nh, Uh, sh, Vh
        for t in evals:
            for alpha in alphas:
                record(cand, t, alpha, *dec[(cand, t, alpha, "A")], *dec[(cand, t, alpha, "B")])

    def M_(t):
        return data[t][2]

    run_cand("cur", lambda t, d, a: bb.nhat("cur", t, data, G, N, xs, betas), [(None, None)], [pre, warm] + evals,
             [warm] + evals)
    run_cand("oracle", lambda t, d, a: N[t], [(None, None)], [warm] + evals, evals)
    for key in [k for k in dec if k[0] == "oracle"]:
        del dec[key]
    run_cand("peer", lambda t, d, a: nest(M_(t), data[t][3], data[t][0 if OTHER[d] == "A" else 1]),
             [(d, None) for d in DCS], [warm] + evals, evals)
    pd_vars = [(d, al) for d in DCS for al in alphas]
    run_cand("peer-dec", lambda t, d, a: nest(M_(t), data[t - 1][3], dec[("cur", t, a, OTHER[d])][0]), pd_vars,
             [warm] + evals, evals)
    proto = list(PROTO)
    if ct:
        run_cand("peer-dec-ct", lambda t, d, a: nest(M_(t), data[t][3], dec[("cur", t, a, OTHER[d])][0]), pd_vars,
                 [warm] + evals, evals)
        proto.append(("proto-dec-ct", "peer-dec-ct"))
    if test_hooks:
        proto.append(("proto-cur", "cur"))
    # ---- the protocol: the first message in `cur`, the second in the peer basis built from the first ----
    for t in evals:
        for alpha in alphas:
            for first in DCS:
                for pname, second_cand in proto:
                    msg = {first: dec[("cur", t, alpha, first)], OTHER[first]: dec[(second_cand, t, alpha, OTHER[first])]}
                    record(f"{pname}@{first}", t, alpha, *msg["A"], *msg["B"])
    sec = time.time() - t_start
    if test_hooks:
        return sec, dec
    dec.clear()
    return sec


# ------------------------------------------------------------------------------------------
# Self-test of the new code path
# ------------------------------------------------------------------------------------------

def selftest_peer(dev):
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  [peer] {name}  {detail}", flush=True)
        if not ok:
            fails.append(name)

    m, n = 40, 128
    e0 = 24
    L = list(range(e0 - 4, e0 + 4))
    data = bb.synthetic(dev, m, n, L, lambda t: 0.4 + 0.05 * (t % 3), 3)  # c varies every step

    # 1. cur and oracle through the new code path = basis_bench.run_part_basis, bit for bit (curves, basis, energies)
    accb, rowsb, eaccb = defaultdict(lambda: [0.0] * 9), [], defaultdict(lambda: [0.0] * (1 + NB * NB))
    bb.run_part_basis(data, L, n, "synthetic", "syn", e0, e0, dev, ("cur", "oracle"), ALPHAS, accb, rowsb, eaccb)
    acc, rows, eacc = defaultdict(lambda: [0.0] * 9), [], defaultdict(lambda: [0.0] * (1 + NB * NB))
    _, dec = run_part_peer(data, L, n, "synthetic", "syn", e0, e0, dev, ALPHAS, acc, rows, eacc, ct=True, test_hooks=True)
    nb_ = len(bb.BASIS_FIELDS)
    worst, cnt = 0.0, 0
    for key, b in accb.items():
        a = acc[key]
        cnt += 1
        worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(a, b)))
    check("cur, oracle curves = basis_bench.run_part_basis (all 9 fields)", worst == 0.0 and cnt == 2 * 4 * len(ALPHAS),
          f"{cnt} keys, max |diff| {worst:.1e}")
    mine = {(r[1], r[7]): r[:nb_] for r in rows if r[7] in ("cur", "oracle")}
    theirs = {(r[1], r[7]): r for r in rowsb}
    same = len(mine) == len(theirs) == 8 and all(mine[k] == theirs[k] for k in theirs)
    check("cur, oracle basis rows = basis_bench (every column)", same, f"{len(mine)} / {len(theirs)} rows")
    # (energy shares go through torch.bincount with weights = CUDA atomics: equal to rounding, not bit for bit)
    worst = max(max(abs(x - y) for x, y in zip(eacc[k], v)) for k, v in eaccb.items())
    check("cur, oracle energy matrices = basis_bench (to 1e-12)", worst < 1e-12 and len(eaccb) == 16, f"max |diff| {worst:.1e}")

    # 2. the protocol assembly with cur as the second message is cur itself (bits, e_O, e_G, counts)
    worst = 0.0
    for t in range(e0, e0 + 4):
        for al in ALPHAS:
            c0 = acc[(e0, t, "synthetic", "cur", alab(al))]
            for first in DCS:
                worst = max(worst, max(abs(float(x) - float(y)) for x, y in zip(acc[(e0, t, "synthetic", f"proto-cur@{first}", alab(al))], c0)))
    check("protocol assembly: first and second message both in cur = cur (bit for bit)", worst == 0.0, f"{worst:.1e}")
    ok = all(acc[(e0, t, "synthetic", f"{p}@{f}", alab(al))][0] == 1 for t in range(e0, e0 + 4) for al in ALPHAS
             for f in DCS for p in ("proto", "proto-dec", "proto-dec-ct"))
    check("protocol records: one part per order, step and alpha", ok)

    # 3. the bases: closed forms of the basis input from the messages (peer: c_t G_Y; peer-dec: c_{t-1} G_hat_Y; -ct: c_t),
    #    with Y = the OTHER datacenter. |N_hat - N|^2 alone cannot tell the direction (G_A - G = -(G_B - G)), so <N_hat, N>
    #    and |N_hat|^2 are checked too, and the swapped direction must fail them (power of the test).
    G = {t: (data[t][0] + data[t][1]) / 2 for t in L}
    N = {t: nest(data[t][2], data[t][3], G[t]) for t in L}  # the true Nesterov input, as run_part_peer computes it
    worst = {"peer": 0.0, "peer-dec": 0.0, "peer-dec-ct": 0.0}
    swapped = {"peer": 0.0, "peer-dec": 0.0, "peer-dec-ct": 0.0}

    def p_of(base, t, al, Y):
        M, c, cp = data[t][2], data[t][3], data[t - 1][3]
        if base == "peer":
            return nest(M, c, data[t][0 if Y == "A" else 1])
        alpha = [a for a in ALPHAS if alab(a) == al][0]
        return nest(M, cp if base == "peer-dec" else c, dec[("cur", t, alpha, Y)][0])

    for r in rows:
        cand, t, d = r[7], r[1], r[-1]
        if not d:
            continue
        base, _, al = cand.partition(":")
        for Y, store in ((OTHER[d], "ok"), (d, "swap")):
            Nr = p_of(base, t, al, Y)
            dif = max(abs(s64(Nr - N[t]) - r[10]), abs(dot64(Nr, N[t]) - r[11]), abs(s64(Nr) - r[12])) / r[9]
            if store == "ok":
                worst[base] = max(worst[base], dif)
            else:
                swapped[base] = max(swapped[base], dif)
    for base, lab in (("peer", "c_t G_Y"), ("peer-dec", "c_{t-1} G_hat_Y (cur-decoded, same alpha)"), ("peer-dec-ct", "c_t G_hat_Y")):
        check(f"{base}: |N_hat - N|^2, <N_hat, N>, |N_hat|^2 = closed forms with P = {lab}, Y = other datacenter",
              worst[base] < 1e-5, f"{worst[base]:.1e} of |N|^2")
        check(f"{base}: the swapped direction (own message) is rejected by the same check", swapped[base] > 1e-3,
              f"swapped: max {swapped[base]:.1e} of |N|^2 (tolerance 1e-5)")
    nrow = defaultdict(int)
    for r in rows:
        nrow[r[7].partition(":")[0]] += 1
    ok = nrow["peer"] == 8 and nrow["peer-dec"] == 8 * len(ALPHAS) and nrow["peer-dec-ct"] == 8 * len(ALPHAS)
    check("basis rows: 2 directions x 4 steps (x alphas for peer-dec)", ok, str(dict(nrow)))
    e2 = {al: sum(r[10] for r in rows if r[7] == f"peer-dec:{alab(al)}") for al in ALPHAS}
    check("peer-dec basis error grows with alpha (coarser A message)", e2[ALPHAS[0]] < e2[ALPHAS[-1]],
          f"{e2[ALPHAS[0]]:.3e} < {e2[ALPHAS[-1]]:.3e}")

    # 4. constant c, alpha -> 0: peer-dec's N_hat -> peer's; every new record exact at alpha = 1e-4
    data_c = bb.synthetic(dev, m, n, L, lambda t: 0.6, 3)
    acc2, rows2 = defaultdict(lambda: [0.0] * 9), []
    run_part_peer(data_c, L, n, "synthetic", "syn", e0, e0, dev, (1e-4,), acc2, rows2, defaultdict(lambda: [0.0] * 65), ct=True,
                  energies=False)
    pe = {(r[1], r[-1]): r for r in rows2 if r[7] == "peer"}
    rel = max(abs(r[10] / pe[(r[1], r[-1])][10] - 1) for r in rows2 if r[7] == "peer-dec:0.0001")
    dd = max(abs(r[11] - pe[(r[1], r[-1])][11]) / r[9] for r in rows2 if r[7] == "peer-dec:0.0001")
    check("constant c, alpha 1e-4: N_hat(peer-dec) -> N_hat(peer) (|N_hat - N|^2 and <N_hat, N>)", rel < 1e-2 and dd < 1e-4,
          f"rel. diff of err^2 {rel:.1e}, dot diff {dd:.1e} of |N|^2")
    cands2 = sorted({k[3] for k in acc2})
    worst = max(math.sqrt(acc2[k][3] / acc2[k][5]) for k in acc2)
    check("every record exact at alpha = 1e-4", worst < 1e-3, f"max e_O/d_noise {worst:.1e} over {cands2}")

    # 5. coarser alpha -> fewer bits, larger error
    mono = {}
    for cd in ("peer", "peer-dec", "peer-dec-ct", "proto@A", "proto-dec@B", "proto-dec-ct@A"):
        bits = [sum(acc[(e0, t, "synthetic", cd, alab(al))][2] for t in range(e0, e0 + 4)) for al in ALPHAS]
        eo = [sum(acc[(e0, t, "synthetic", cd, alab(al))][3] for t in range(e0, e0 + 4)) for al in ALPHAS]
        mono[cd] = bits[0] > bits[2] > bits[-1] and eo[0] < eo[2] < eo[-1]
    check("coarser alpha -> fewer bits, larger error (new records)", all(mono.values()), str(mono))
    print("SELFTEST-PEER " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace (basis_bench.main with the new part runner)
# ------------------------------------------------------------------------------------------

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
    if not xb.selftest(dev):
        sys.exit(1)
    if not bb.selftest_basis(dev):
        sys.exit(1)
    if not selftest_peer(dev):
        sys.exit(1)
    print(f"[p{proc}] self-tests {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    evals0 = [int(x) for x in os.environ["EVALS"].split(",")]
    key_map = dict(bb.DITHER_E0)
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    for e0 in evals0:
        L = list(range(e0 - 4, e0 + 4))
        key_e0 = key_map.get(e0, e0)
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
        acc = defaultdict(lambda: [0.0] * 9)
        eacc = defaultdict(lambda: [0.0] * (1 + NB * NB))
        rows = []
        missing_clip = 0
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
            print(f"[p{proc}] eval0 {e0} (dither key {key_e0}): rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, "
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
                ct = any(cs[t] != cs[t - 1] for t in range(e0 - 1, e0 + 4))
                qkv = meta.get(nme)
                for pi, (suffix, _) in enumerate(xb.pieces(Mfull[L[0]], qkv)):
                    data = {}
                    for t in L:
                        tr = [xb.pieces(x, qkv)[pi][1] for x in (gs[t][0], gs[t][1], Mfull[t])]
                        if tr[0].shape[0] > tr[0].shape[1]:
                            tr = [x.T for x in tr]
                        data[t] = tuple(x.contiguous() for x in tr) + (cs[t],)
                    r_, c_ = data[L[0]][0].shape
                    sec = run_part_peer(data, L, max(r_, c_), xb.kind_of(nme) + suffix, nme + suffix, e0, key_e0, dev, ALPHAS,
                                        acc, rows, eacc, ct=ct)
                    print(f"[p{proc}]   {nme + suffix} {r_}x{c_} (ct {int(ct)}): {sec:.1f} s", flush=True)
                    del data
                del gs, Mfull
                torch.cuda.empty_cache()
            del raw, mom
        if missing_clip:
            print(f"[p{proc}] WARNING: {missing_clip} (step, matrix) clip factors missing, 1.0 used", flush=True)
        xb.write_csv(os.path.join(out_dir, f"curves_e{e0}_p{proc}.csv"), CURVE_FIELDS,
                     [[k[0], k[1], k[2], k[3], k[4]] + v for k, v in sorted(acc.items())])
        xb.write_csv(os.path.join(out_dir, f"basis_e{e0}_p{proc}.csv"), BASIS_FIELDS, rows)
        xb.write_csv(os.path.join(out_dir, f"energy_e{e0}_p{proc}.csv"), ENERGY_FIELDS,
                     [[k[0], k[1], k[2], k[3], int(v[0])] + v[1:] for k, v in sorted(eacc.items())])
        print(f"[p{proc}] eval0 {e0} written ({time.time() - t0:.0f} s since start)", flush=True)
    print(f"[p{proc}] DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
