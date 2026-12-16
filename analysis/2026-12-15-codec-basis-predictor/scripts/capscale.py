"""Cap-scale replay: how many bits does a higher noise cap buy under error feedback? GPU job in the container:

    TRACE_DIR=... STATS_DIR=... OUT=<dir> WINDOWS=1000,450 NPROC=8 \
        TEST=analysis/2026-12-15-codec-basis-predictor/scripts/capscale.py SNAP=<snapshot> sbatch tests/run_dion_tests.sbatch

Replay as codec_detail.py Part 2 (the in-loop module xdc_codec.py loaded by path and driven from outside, all shared
state from decoded data, two exact warm-up steps, open loop along the recorded gradients), `cur` basis, EF. The only
new switches, both applied from outside the module (the patch is not changed):
- cap multiplier k: after every update_state the part's noise cap is scaled, p.cap *= k, so that the scheme-B step is
  min(alpha rms gbar / g_b, k sqrt(12) nu_b) (b_steps reads p.cap at the next encode);
- EF with leak: eps <- mu_leak (A + eps - A_hat), mu_leak = 0.95.
Configurations: k in {1, 1.26, 1.58, 2, 2.5} at alpha 1.414 + EF; alpha 2.0 and 2.83 at k = 1.58 and 2 (EF);
EF with leak at k = 1 and 1.58 (alpha 1.414). Per coded step and configuration: bits, e_G, |eps|, |M_hat - M*|,
|N_hat - N*|, shadow e_O (against the exact-momentum update) with d_noise around M*, the in-loop one-step e_O (coded
momentum, exact gradient) with its d_noise, the quantization error of the step (filter gain), and per rank bin the
share of (part, bin, datacenter) steps set by the cap (count and value-weighted). Per kind: totals over all coded steps
and over the steady state (coded step >= 20), and |sum_t (O_hat_t - O*_t)|^2 for the bias ratio.
Parallel layout: process p works on window WINDOWS[p // (NPROC / #windows)] and the trace ranks
ranks0[(p mod g)::g], g = NPROC / #windows, on GPU p mod #GPUs (two processes per GPU with NPROC=8). Its CSVs carry
the index p mod g, which for g = 4 equals the codec_detail process that coded the same rank (regression by file).
CSVs are rewritten after every matrix, so a time limit loses only the matrix in progress.
"""

import math
import os
import sys
import time
from collections import defaultdict

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import codec_detail as cd  # noqa: E402
from codec_detail import MU, NB, bb, ns, s64, xb  # noqa: E402

A14, A20, A28 = xb.ALPHAS[7], xb.ALPHAS[8], xb.ALPHAS[9]
CAPK = (1.0, 1.26, 1.58, 2.0, 2.5)
LEAK = 0.95
SS_FROM = cd.SS_FROM


def label(alpha, k, mode):
    return f"a{alpha:.3g}:k{k:g}:{mode}"


CONFIGS = tuple([(label(A14, k, "ef"), A14, k, "ef") for k in CAPK]
                + [(label(a, k, "ef"), a, k, "ef") for a in (A20, A28) for k in (1.58, 2.0)]
                + [(label(A14, k, "leak"), A14, k, "leak") for k in (1.0, 1.58)])
REG_LABEL = label(A14, 1.0, "ef")  # = codec_detail's cur:a1.4ef
STEP_SCAL = ["parts", "values", "bits", "eG2", "G2", "eps2", "A2", "dM2", "M2", "dN2", "N2", "eO2", "O2", "dn2", "eO1", "O1_2",
             "dn1", "q2", "E2"]
STEP_FIELDS = STEP_SCAL + [f"{g}{b}" for g in ("capc", "capv", "nbin", "vals") for b in range(NB)]
KIND_FIELDS = ["parts", "steps", "values", "bits", "eG2", "G2", "eps2", "A2", "dN2", "eO2", "O2", "dn2", "eO1", "O1_2", "dn1", "q2",
               "S2", "Sn"]


def replay_cap(xc, seq, cs, M0, steps, scale2, kind, name, pidx, w0, dev, configs, acc_step, acc_kind, bf16=True):
    """codec_detail.replay_part's arithmetic (cur basis, EF) with the cap multiplier and the leak; no lag statistics.
    configs: (label, alpha, k, mode) with mode 'ef' or 'leak'. Returns (seconds, states)."""
    t_start = time.time()
    m, n = seq[steps[0]][0].shape
    st = {lab: cd._State(xc, m, n, kind, pidx, M0, True, dev) for lab, _, _, _ in configs}
    nvals = st[configs[0][0]].p.nvals
    nv = torch.tensor(nvals, dtype=torch.float64, device=dev)
    valid = (nv > 0).double()
    Mst = M0.clone()
    kacc = {(lab, ph): [0.0] * len(KIND_FIELDS) for lab, _, _, _ in configs for ph in ("all", "ss")}
    for i, t in enumerate(steps):
        A, B = seq[t]
        c = cs[t]
        G = (A + B) / 2
        cG = c * G
        Mst_next = torch.lerp(Mst, cG, 1 - MU)
        Nst = torch.lerp(cG, Mst_next, MU)
        exact = i < 2
        ic = i - 2
        if not exact:
            Ost = ns(Nst)
            O2 = s64(Ost)
            dn2 = 0.0
            for X in (A, B):
                cX = c * X
                dn2 += s64(ns(torch.lerp(cX, torch.lerp(Mst, cX, 1 - MU), MU)) - Ost) / 2
            ss = ic >= SS_FROM
        for lab, alpha, capk, mode in configs:
            s = st[lab]
            p = s.p
            lk = LEAK if mode == "leak" else 1.0
            if exact:
                AhA, AhB, XA, XB = A, B, A, B
                Ghat = G
                stA = stB = None
            else:
                XA = A + s.eps[0]
                XB = B + s.eps[1]
                AhA = p.encode(XA, "B", alpha, xc.make_gen(dev, "xdc", t, name, pidx, 0))
                bitsA, stA = p.bits("B"), p.steps.clone()
                capA = ((p.steps == p.cap) & (p.cap > 0)).double()
                AhB = p.encode(XB, "B", alpha, xc.make_gen(dev, "xdc", t, name, pidx, 1))
                bitsB, stB = p.bits("B"), p.steps.clone()
                capB = ((p.steps == p.cap) & (p.cap > 0)).double()
                if bf16:
                    AhA, AhB = AhA.bfloat16().float(), AhB.bfloat16().float()
                s.eps[0] = XA - AhA
                s.eps[1] = XB - AhB
                if lk != 1.0:
                    s.eps[0] = lk * s.eps[0]
                    s.eps[1] = lk * s.eps[1]
                Ghat = (AhA + AhB) / 2
                if bf16:
                    Ghat = Ghat.bfloat16().float()
            ghat = c * Ghat
            Mh_next = torch.lerp(s.Mh, ghat, 1 - MU)
            Nh = torch.lerp(ghat, Mh_next, MU)
            if not exact:
                Oh = ns(Nh)
                O1 = ns(torch.lerp(cG, torch.lerp(s.Mh, cG, 1 - MU), MU))
                dn1 = 0.0
                for X in (A, B):
                    cX = c * X
                    dn1 += s64(ns(torch.lerp(cX, torch.lerp(s.Mh, cX, 1 - MU), MU)) - O1) / 2
                E = Ghat - G
                qv = ((AhA - XA) + (AhB - XB)) / 2
                dN = Nh - Nst
                a = acc_step[(w0, t, ic, lab)]
                vals = dict(parts=1, values=m * n, bits=(bitsA + bitsB) / 2, eG2=s64(E), G2=s64(G), eps2=s64(s.eps[0]) + s64(s.eps[1]),
                            A2=s64(A) + s64(B), dM2=s64(s.Mh - Mst), M2=s64(Mst), dN2=s64(dN), N2=s64(Nst), eO2=scale2 * s64(Oh - Ost),
                            O2=scale2 * O2, dn2=scale2 * dn2, eO1=scale2 * s64(Oh - O1), O1_2=scale2 * s64(O1), dn1=scale2 * dn1,
                            q2=c * c * s64(qv), E2=s64(E))
                for key, v in vals.items():
                    a[STEP_SCAL.index(key)] += v
                cb = torch.stack([(capA + capB) / 2 * valid, nv * (capA + capB) / 2, valid, nv]).tolist()
                for gi, grp in enumerate(("capc", "capv", "nbin", "vals")):
                    for b in range(NB):
                        a[STEP_FIELDS.index(f"{grp}{b}")] += cb[gi][b]
                for phase in ("all", "ss") if ss else ("all",):
                    ka = kacc[(lab, phase)]
                    for key in KIND_FIELDS[2:16]:
                        ka[KIND_FIELDS.index(key)] += vals[key]
                    ka[1] += 1
                s.S += Oh - Ost
                s.SE = lk * s.SE + E.double()  # leak: sum_t lk^(T-t) E_t telescopes to -(eps_A + eps_B) / (2 lk)
                del Oh, O1, qv, dN
            # ---- shared state for the next exchange: the module's after_step / update_state (cur), then the cap scale ----
            if exact:
                dvar = torch.zeros(NB, dtype=torch.float64, device=dev)
            else:
                st2 = stA.double() ** 2 + stB.double() ** 2
                dvar = st2 / 48.0
                if s.prev_st2 is not None:
                    dvar = dvar + s.prev_st2 / 48.0
                s.prev_st2 = st2.clone()
            measure = exact or (s.n_coded % cd.GAIN_EVERY == 0)
            Nb = (MU * MU) * Mh_next + (1 - MU * MU) * ghat
            cd.update_state_cand(xc, p, Nb, AhA - Ghat, dvar, Nh, (1 - MU * MU) * c, xc.make_gen(dev, "gain", t, name, pidx), measure)
            if capk != 1.0:
                p.cap.mul_(capk)
            s.Mh = Mh_next
            s.gprev = ghat
            if not exact:
                s.n_coded += 1
        Mst = Mst_next
    for lab, _, _, _ in configs:
        kacc[(lab, "all")][KIND_FIELDS.index("S2")] += scale2 * s64(st[lab].S)
        kacc[(lab, "all")][KIND_FIELDS.index("Sn")] += st[lab].n_coded
        for phase in ("all", "ss"):
            ka = kacc[(lab, phase)]
            if ka[1] == 0:
                continue
            ka[0] += 1
            tgt = acc_kind[(w0, lab, phase, kind)]
            for j, v in enumerate(ka):
                tgt[j] += v
    return time.time() - t_start, st


# ------------------------------------------------------------------------------------------
# Self-test of the new switches
# ------------------------------------------------------------------------------------------

def selftest_capscale(dev):
    fails = []

    def check(nm, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  [capscale] {nm}  {detail}", flush=True)
        if not ok:
            fails.append(nm)

    xc, sha = cd.load_xc()
    check("in-loop module = patch xdc-codec (sha256)", sha == cd.XDC_SHA256, sha[:16])
    m, n = 40, 128
    T = list(range(100, 140))
    syn = bb.synthetic(dev, m, n, T, lambda t: 1.0, 7)
    seq = {t: (syn[t][0], syn[t][1]) for t in T}
    cs = {t: 1.0 for t in T}
    M0 = syn[T[0]][2]

    def run(configs, steps=T, bf16=True):
        acc_s, acc_k = defaultdict(lambda: [0.0] * len(STEP_FIELDS)), defaultdict(lambda: [0.0] * len(KIND_FIELDS))
        _, sts = replay_cap(xc, seq, cs, M0, steps, n, "syn", "syn", 0, 0, dev, configs, acc_s, acc_k, bf16=bf16)
        return acc_s, acc_k, sts

    def pool(acc, lab, fld, lo=0):
        return sum(v[STEP_FIELDS.index(fld)] for (w, t, ic, lb), v in acc.items() if lb == lab and ic >= lo)

    # (1) k = 1, alpha 1.414, EF = codec_detail.replay_part's cur:a1.4ef, bitwise, every step and field
    acc_d = defaultdict(lambda: [0.0] * len(cd.STEP_FIELDS))
    cd.replay_part(xc, seq, cs, M0, T, n, "syn", "syn", 0, 0, dev, (("cur:a1.4ef", "cur", A14, True),), acc_d,
                   defaultdict(lambda: [0.0] * len(cd.SIG_FIELDS)), defaultdict(lambda: [0.0] * len(cd.KIND_FIELDS)))
    acc_c, _, _ = run(((REG_LABEL, A14, 1.0, "ef"),))
    same, nfld = True, 0
    for (w, t, ic, lb), v in acc_c.items():
        ref = acc_d[(w, t, ic, "cur:a1.4ef")]
        for fld in STEP_SCAL:
            nfld += 1
            same &= v[STEP_FIELDS.index(fld)] == ref[cd.STEP_FIELDS.index(fld)]
    check("k = 1, alpha 1.414, EF = codec_detail cur:a1.4ef (bitwise, all steps and fields)", same and nfld == 38 * len(STEP_SCAL), f"{nfld} values")
    # (2) the cap multiplier reaches the step: huge k -> no bin capped; tiny k -> every bin capped, steps = k * noise cap
    acc_c, _, _ = run(((label(A28, 1e6, "ef"), A28, 1e6, "ef"), (label(A28, 1e-3, "ef"), A28, 1e-3, "ef"), (label(A28, 1.0, "ef"), A28, 1.0, "ef")))
    share = {k: sum(pool(acc_c, label(A28, k, "ef"), f"capc{b}") for b in range(NB)) / sum(pool(acc_c, label(A28, k, "ef"), f"nbin{b}") for b in range(NB))
             for k in (1e6, 1e-3, 1.0)}
    check("cap share: k = 1e6 -> 0, k = 1e-3 -> 1, k = 1 in between", share[1e6] == 0.0 and share[1e-3] == 1.0 and 0.0 < share[1.0] < 1.0,
          " ".join(f"k={k:g}: {v:.3f}" for k, v in share.items()))
    # (3) a higher cap: fewer bits and a larger error at alpha 2.83 (where the cap binds)
    cfgs = tuple((label(A28, k, "ef"), A28, k, "ef") for k in CAPK)
    acc_c, _, _ = run(cfgs)
    bits = [pool(acc_c, label(A28, k, "ef"), "bits") for k in CAPK]
    eg = [pool(acc_c, label(A28, k, "ef"), "eG2") for k in CAPK]
    check("alpha 2.83: fewer bits and a larger e_G at k = 2.5 than at k = 1", bits[0] > bits[-1] and eg[0] < eg[-1],
          " ".join(f"{b / pool(acc_c, label(A28, 1.0, 'ef'), 'values'):.3f}" for b in bits))
    # (4) leak telescoping: sum_t lk^(T-t) E_t = -(eps_A + eps_B) / (2 lk); without leak the plain sum (bf16 off)
    for mode, lk in (("ef", 1.0), ("leak", LEAK)):
        _, _, sts = run(((label(A14, 1.58, mode), A14, 1.58, mode),), steps=T[:12], bf16=False)
        s = sts[label(A14, 1.58, mode)]
        resid = ((s.eps[0] + s.eps[1]) / (2 * lk)).double()
        rel = math.sqrt(s64(s.SE + resid) / max(s64(resid), 1e-300))
        check(f"EF telescoping ({mode}, k 1.58)", rel < 1e-3 and s.n_coded == 10, f"rel. {rel:.1e}")
    # (5) filter gain on dithered synthetic errors: EF 0.0123, leak 0.0118 (theory); steady state, bf16 off
    gains = {}
    for mode in ("ef", "leak"):
        acc_c, _, _ = run(((label(A14, 1.0, mode), A14, 1.0, mode),), bf16=False)
        gains[mode] = pool(acc_c, label(A14, 1.0, mode), "dN2", SS_FROM) / pool(acc_c, label(A14, 1.0, mode), "q2", SS_FROM)
    check("filter gain EF ~ 0.0123, leak ~ 0.0118", 0.008 < gains["ef"] < 0.017 and 0.008 < gains["leak"] < 0.017,
          f"ef {gains['ef']:.4f} leak {gains['leak']:.4f}")
    # (6) every configuration of the job runs
    acc_c, acc_k, _ = run(CONFIGS, steps=T[:8])
    labs = {lb for (w, t, ic, lb) in acc_c}
    check("all configurations run", labs == {c[0] for c in CONFIGS} and len(acc_k) == len(CONFIGS), f"{len(labs)} configurations")
    print("SELFTEST-CAPSCALE " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)), flush=True)
    return not fails


# ------------------------------------------------------------------------------------------
# Trace
# ------------------------------------------------------------------------------------------

def write_out(out_dir, w, sub, acc_s, acc_k):
    xb.write_csv(os.path.join(out_dir, f"capscale_steps_w{w}_p{sub}.csv"), ["w0", "t", "ic", "config"] + STEP_FIELDS,
                 [list(k) + v for k, v in sorted(acc_s.items())])
    xb.write_csv(os.path.join(out_dir, f"capscale_kinds_w{w}_p{sub}.csv"), ["w0", "config", "phase", "kind"] + KIND_FIELDS,
                 [list(k) + v for k, v in sorted(acc_k.items())])


def main():
    proc = int(os.environ.get("LOCAL_RANK", "0"))
    nproc = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("NPROC", "1")))
    ngpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nwin = max(len([x for x in os.environ.get("WINDOWS", "1000,450").split(",") if x]), 1)
    g0 = max(nproc // nwin, 1)
    # GPU of (window wi, rank index sub): (sub + 2 wi) mod #GPUs, so that with 2 windows x 4 ranks each GPU pairs a heavy rank
    # with a light one (5649896, s per window: rank 3 1217-1229, ranks 0-2 929-1038): worst GPU ~2160 s instead of ~2450 s
    dev = f"cuda:{(proc % g0 + 2 * (proc // g0)) % ngpu}" if ngpu else "cpu"
    if ngpu:
        torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    t0 = time.time()
    if proc < max(ngpu, 1):  # the tests once per GPU
        if not cd.selftest_detail(dev) or not selftest_capscale(dev):
            sys.exit(1)
        print(f"[p{proc}] self-tests {time.time() - t0:.1f} s", flush=True)
    if os.environ.get("SELFTEST_ONLY") == "1":
        return
    trace_dir, stats_dir, out_dir = os.environ["TRACE_DIR"], os.environ["STATS_DIR"], os.environ["OUT"]
    windows = [int(x) for x in os.environ.get("WINDOWS", "1000,450").split(",") if x]
    max_matrices = int(os.environ.get("MAX_MATRICES", "0"))
    replay_steps = int(os.environ.get("REPLAY_STEPS", "46"))
    g = max(nproc // len(windows), 1)
    if proc >= g * len(windows):
        print(f"[p{proc}] idle", flush=True)
        return
    w, sub = windows[proc // g], proc % g
    os.makedirs(out_dir, exist_ok=True)
    g_files, m_files = xb.index_files(trace_dir)
    clip = xb.load_clip(stats_dir)
    xc, sha = cd.load_xc()
    assert sha == cd.XDC_SHA256
    L = list(range(w, w + 2 + replay_steps))
    assert all(t in g_files for t in L), f"missing gradient steps in {L}"
    assert w in m_files, f"no momentum at {w}"
    where, meta = cd.rank_layout(g_files, L[0])
    ranks0 = sorted({x[0] for x in where.values()})
    acc_s = defaultdict(lambda: [0.0] * len(STEP_FIELDS))
    acc_k = defaultdict(lambda: [0.0] * len(KIND_FIELDS))
    for rank0 in ranks0[sub::g]:
        names = sorted(nme for nme, x in where.items() if x[0] == rank0)
        if max_matrices:
            names = names[:max_matrices]
        raw = cd.load_raw(g_files, L, rank0, where[names[0]][1], names)
        mom = torch.load(m_files[w][rank0], map_location="cpu")["momentum"]
        print(f"[p{proc}] window {w} on {dev}: rank {rank0}, {len(names)} matrices, steps {L[0]}-{L[-1]}, load {time.time() - t0:.0f} s", flush=True)
        for nme in names:
            cs = {t: clip.get((t, nme), 1.0) for t in L}
            gs = {t: [x.to(dev).float() for x in raw[nme][t]] for t in L}
            qkv = meta.get(nme)
            M0 = mom[nme].to(dev).float()
            per_t = {t: cd.wide_parts([gs[t][0], gs[t][1]], qkv) for t in L}
            M0p = cd.wide_parts([gs[L[0]][0], M0], qkv)
            for pi in range(len(per_t[L[0]])):
                seq = {t: tuple(per_t[t][pi]) for t in L}
                r_, c_ = seq[L[0]][0].shape
                suffix = xb.pieces(gs[L[0]][0], qkv)[pi][0]
                sec, _ = replay_cap(xc, seq, cs, M0p[pi][1], L, max(r_, c_), xb.kind_of(nme) + suffix, nme, pi, w, dev, CONFIGS, acc_s, acc_k)
                print(f"[p{proc}]   {nme}#{pi} {r_}x{c_}: {sec:.1f} s", flush=True)
            del per_t, M0p, gs
            torch.cuda.empty_cache()
            write_out(out_dir, w, sub, acc_s, acc_k)
        del raw, mom
    write_out(out_dir, w, sub, acc_s, acc_k)
    print(f"[p{proc}] window {w} written, DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
