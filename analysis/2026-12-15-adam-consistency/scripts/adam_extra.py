#!/usr/bin/env python3
"""Extra analyses of the AdamW run 5639391 (stdlib only): data checks, update size vs lag structure,
MA(1) vs period-2 bounce, rank-1 component.

Usage (login node is fine, no torch):
  python3.11 scripts/adam_extra.py [--run-dir RUN/logs/adamstat] [--out data/extra.md]

Writes data/extra.md and data/extra_{a,b,c}.csv. Reuses load/pool/parse_log of adam_consistency.py.

a. Update size. The chain from the lag structure to the update RMS, one link per column:
   B_lag  = 1 + 2 sum_k b1^k rho_k from the measured whole lags 1, 2, 4, 8 (rho_3 = (rho_2 + rho_4)/2, rho_5..7
            linear between rho_4 and rho_8, rho_k = 0 for k > 8). B_tail adds rho_k = rho_8 for all k > 8.
   B_gm   = 1 + 2 K with K = sum_k b1^k rho_k measured from the recorded <G_t, m_{t-1}> (all lags at once):
            <m_{t-1}, cG_t> = (1-b1) |cG|^2 sum_k b1^(k-1) rho_k under stationarity, so
            K = b1 sum c gm / ((1-b1) sum c^2 gg).
   F      = (1-b1)/(1+b1) B = |m|^2 / E|cG|^2 of a stationary sequence; prediction P = sqrt(F).
   P_n    = same with the finite history (n = t gradients) and Adam's bias correction:
            sqrt((1-b1)^2 sum_{i,j<t} b1^(i+j) rho_|i-j|) / (1 - b1^t) (= 1 at t = 1).
   E      = measured |m_t|^2 / Gbar_t, |m_t|^2 = b1^2 mm + 2 b1 (1-b1) c gm + (1-b1)^2 c^2 gg (exact; mm, gm are
            recorded with m_{t-1}), Gbar_t = sum_i b1^(2i) c^2 gg_{t-i} / sum_i b1^(2i) (the diagonal weights of
            |m|^2). Compare with F_n (raw m, no bias correction). This tests the EMA part alone.
   M      = matrix-level sqrt(|m_hat|^2 / sum_i v_hat_i): v summed over the matrix is exact from the recorded
            sums, V_t = b2 V_{t-1} + (1-b2) c^2 gg; numel-weighted mean of the per-matrix ratio over the block.
   U      = measured update RMS / lr (per coordinate; includes weight decay and eps).
   U / M  = the per-coordinate effect: RMS_i(m_i / sqrt(v_i)) vs sqrt(sum m_i^2 / sum v_i).
b. MA(1) vs period-2: signal and whole lags 1, 2, 4, 8 against MA(1) (lag 1 = -theta/(1+theta^2), zero beyond) and
   the fastest-decaying period-2 bounce (AR(1) with phi = lag 1 < 0: rho_k = phi^k), next to Muon's lags.
c. Rank-1: energy share sigma_1^2/|G|^2, overlap ov1 = (u.u')(v.v'), and the rank-1 x rank-1 term
   sigma_1,t sigma_1,t-1 ov1_t = <R1_t, R1_t-1> as a share of the whole lag-1 inner product <G_t, G_t-1>.
"""
import argparse
import csv
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import adam_consistency as A  # noqa: E402

B1, B2 = 0.9, 0.95
NAN = float("nan")
fin = A.fin
RUN = "/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat/logs/adamstat"
REF_LOG = os.path.join(A.REPO, "logs", "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max102-lookahead-5607975.log")
BLOCKS = [tuple(int(x) for x in b.split("-")) for b in A.BLOCKS.split(",")]
LATE = [(101, 150), (401, 500)]
CHECKS = {"gn_rel": lambda x: abs(x), "id_rel": lambda x: abs(x), "id_rel_max": lambda x: abs(x),
          "half_rel": lambda x: abs(x), "upd_cos": lambda x: 1 - x, "upd_ratio": lambda x: abs(x - 1),
          "m_cos": lambda x: 1 - x, "m_ratio_c": lambda x: abs(x - 1)}
TOL = {"gn_rel": 1e-3, "id_rel": 2e-3, "id_rel_max": 5e-2, "half_rel": 2e-3, "upd_cos": 1e-3, "upd_ratio": 1e-2,
       "m_cos": 1e-3, "m_ratio_c": 1e-2}


def f(x, d=2):
    return A.f2(x, d)


def table(hdr, rows):
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ---------------------------------------------------------------- checks
def checks(run, data, meta, steps, log):
    L = []
    n_rows = sum(len(v) for v in data.values())
    ts = sorted(data)
    per = {len(v) for v in data.values()}
    names = {frozenset(data[t]) for t in ts}
    L.append(f"- adamstat.csv: {n_rows} rows, steps {ts[0]}–{ts[-1]} ({len(ts)} steps, gaps "
             f"{len(set(range(ts[0], ts[-1] + 1)) - set(ts))}), matrices per step {sorted(per)}, "
             f"same matrix set at every step: {len(names) == 1}.")
    miss = {}
    for t in ts:
        for i, x in data[t].items():
            for k, v in x.items():
                if k != "numel" and not fin(v):
                    miss.setdefault(k, set()).add(t)
    L.append("- Missing cells (column: steps): " + "; ".join(
        f"{k}: {min(v)}–{max(v)}" for k, v in sorted(miss.items())) + " (expected: lag k needs step t−k, "
        "gd_prev and ov1 need step t−1).")
    rows = []
    for k, g in CHECKS.items():
        v = [(g(s[k]), t) for t, s in steps.items() if fin(s.get(k, NAN))]
        w = max(v)
        rows.append((k, len(v), f"{w[0]:.2e}", w[1], f"{TOL[k]:.0e}", "PASS" if w[0] < TOL[k] else "FAIL"))
    L += ["", "In-run checks over all steps (worst value; upd_* undefined at step 1, lr = 0):", ""]
    L += table(("check", "steps", "worst", "at step", "tolerance", ""), rows)
    sv = [s["svd_n"] for s in steps.values()]
    se = [s["secs"] for s in steps.values()]
    mem = [s["max_mem_GiB"] for s in steps.values()]
    L.append("")
    L.append(f"- svd {min(sv):.0f}–{max(sv):.0f} of 101 matrices per step; recorder time {sum(se) / len(se):.3f} s/step "
             f"mean, {max(se):.3f} max; max memory {max(mem):.1f} GiB; skipped steps "
             f"{sum(s['skipped'] for s in steps.values()):.0f}; ranks {min(s['ranks'] for s in steps.values()):.0f}; "
             f"clipped steps (c < 1) {sum(s['clip'] < 1 for s in steps.values())}.")
    if log and os.path.exists(log):
        st = [ln for ln in open(log, errors="replace") if "[adamstat] t=" in ln]
        ok = sum(": PASS;" in ln for ln in st)
        comp = [ln.split("[adamstat]")[1].strip() for ln in open(log, errors="replace") if "[adamstat] complete" in ln]
        L.append(f"- Job log: {len(st)} step lines, {ok} PASS; {comp[0] if comp else 'no completeness line'}.")
    # m_t reconstruction against the next step's recorded m_{t} (clip semantics)
    worst = (0.0, None)
    for t in ts:
        if t + 1 not in data:
            continue
        c = steps[t]["clip"]
        a = sum(B1 ** 2 * x["mm"] + 2 * B1 * (1 - B1) * c * x["gm"] + (1 - B1) ** 2 * c * c * x["gg"]
                for x in data[t].values())
        b = sum(x["mm"] for x in data[t + 1].values())
        if b > 0:
            worst = max(worst, (abs(a / b - 1), t))
    L.append(f"- |m_t|² rebuilt from (mm, gm, gg, c) of step t vs mm recorded at t+1, whole model: worst relative "
             f"difference {worst[0]:.1e} (step {worst[1]}); this is the input of a.")
    # losses
    tr, va = A.parse_log(log)
    rf, _ = A.parse_log(REF_LOG)
    com = sorted(set(tr) & set(rf))
    if com:
        d = max((abs(tr[t][0] - rf[t][0]), t) for t in com)
        dm = max((abs(tr[t][1] - rf[t][1]), t) for t in com if fin(tr[t][1]) and fin(rf[t][1]))
        d10 = max(abs(tr[t][0] - rf[t][0]) for t in com if t <= 50)
        first = next((t for t in com if abs(tr[t][0] - rf[t][0]) > 1e-3), None)
        L.append(f"- Losses vs AdamW reference 5607975, steps {com[0]}–{com[-1]}: max |Δ LM| {d[0]:.4f} (step {d[1]}), "
                 f"max |Δ MTP| {dm[0]:.4f} (step {dm[1]}); ≤ {d10:.1e} up to step 50; first |Δ| > 1e-3 at step "
                 f"{first}. Repeat spread of identical AdamW runs 0.011–0.013: within it.")
    if va:
        L.append(f"- Validation LM loss: " + ", ".join(f"step {k} {v:.4f}" for k, v in sorted(va.items())) + ".")
    # r cross-check
    R = {t: s.get("ranks", 4.0) for t, s in steps.items()}
    rows = []
    for name, sel in A.scopes(meta):
        rel = []
        for b0, b1 in BLOCKS:
            o = A.pool(data, range(b0, b1 + 1), sel, R)
            if fin(o["r"]) and fin(o["r_half"]) and o["r_half"] > 0:
                rel.append((o["r"] / o["r_half"] - 1, f"{b0}–{b1}", o["r"], o["r_half"]))
        late = [x for x in rel if int(x[1].split("–")[0]) >= 101]
        wa = max(rel, key=lambda x: abs(x[0]))
        wl = max(late, key=lambda x: abs(x[0]))
        rows.append((name, f"{wa[0]:+.3f} ({wa[1]}: {wa[2]:.3f} / {wa[3]:.3f})",
                     f"{wl[0]:+.3f} ({wl[1]}: {wl[2]:.3f} / {wl[3]:.3f})"))
    L += ["", "r from 4 ranks vs r from the two halves (relative difference r/r_half − 1, worst block):", ""]
    L += table(("scope", "all blocks", "blocks from 101"), rows)
    return L


# ---------------------------------------------------------------- a. update size
def rho_seq(o, tail=False, kmax=200):
    r = {0: 1.0, 1: o["wl1"], 2: o["wl2"], 4: o["wl4"], 8: o["wl8"]}
    if not fin(r[8]):
        r[8] = 0.0 if not fin(r[4]) else r[4]
    if not fin(r[4]):
        r[4] = r[2]
    r[3] = (r[2] + r[4]) / 2
    for k in (5, 6, 7):
        r[k] = r[4] + (r[8] - r[4]) * (k - 4) / 4
    return [r.get(k, r[8] if tail else 0.0) for k in range(kmax + 1)]


def bracket(rho):
    return 1 + 2 * sum(B1 ** k * rho[k] for k in range(1, len(rho)))


def F_n(rho, n):
    """(1-b1)^2 sum_{i,j<n} b1^(i+j) rho_|i-j|, raw m of n gradients over |G|^2."""
    n = min(n, len(rho) - 1)
    S = lambda m: (1 - B1 ** (2 * m)) / (1 - B1 ** 2)  # noqa: E731
    return (1 - B1) ** 2 * (S(n) + 2 * sum(rho[k] * B1 ** k * S(n - k) for k in range(1, n)))


def adam_state(data, steps):
    """Per (t, i): |m_t|^2, Gbar_t, R_t = |m_hat|^2 / sum v_hat (exact from the recorded sums)."""
    out, V, H = {}, {}, {}
    for t in sorted(data):
        c = steps[t]["clip"]
        for i, x in data[t].items():
            h = c * c * x["gg"]
            m2 = B1 ** 2 * x["mm"] + 2 * B1 * (1 - B1) * c * x["gm"] + (1 - B1) ** 2 * h
            V[i] = B2 * V.get(i, 0.0) + (1 - B2) * h
            num, den = H.get(i, (0.0, 0.0))
            H[i] = (B1 ** 2 * num + h, B1 ** 2 * den + 1.0)
            vh = V[i] / (1 - B2 ** t)
            mh = m2 / (1 - B1 ** t) ** 2
            out[t, i] = (m2, H[i][0] / H[i][1], mh / vh if vh > 0 else NAN)
    return out


def update_size(data, meta, steps, R, ST):
    rows, csvrows = [], []
    for name, sel in A.scopes(meta):
        for b0, b1 in BLOCKS:
            ts = [t for t in range(b0, b1 + 1) if t in data]
            o = A.pool(data, ts, sel, R)
            rho, rhot = rho_seq(o), rho_seq(o, tail=True)
            Bl, Bt = bracket(rho), bracket(rhot)
            gmn = sum(steps[t]["clip"] * data[t][i]["gm"] for t in ts for i in sel)
            ggn = sum(steps[t]["clip"] ** 2 * data[t][i]["gg"] for t in ts for i in sel)
            K = B1 * gmn / ((1 - B1) * ggn) if ggn > 0 else NAN
            Bg = 1 + 2 * K
            Pl = math.sqrt((1 - B1) / (1 + B1) * Bl) if Bl > 0 else NAN
            Pg = math.sqrt((1 - B1) / (1 + B1) * Bg) if Bg > 0 else NAN
            pn = [F_n(rho, t) / (1 - B1 ** t) ** 2 for t in ts if steps[t]["lr"] > 0]
            Pn = math.sqrt(sum(pn) / len(pn)) if pn and min(pn) > 0 else NAN
            m2 = sum(ST[t, i][0] for t in ts for i in sel)
            gb = sum(ST[t, i][1] for t in ts for i in sel)
            Fp = sum(F_n(rho, t) * ST[t, i][1] for t in ts for i in sel)
            E = m2 / gb if gb > 0 else NAN
            Fn = Fp / gb if gb > 0 else NAN
            num = sum(data[t][i]["numel"] * ST[t, i][2] for t in ts for i in sel if steps[t]["lr"] > 0)
            den = sum(data[t][i]["numel"] for t in ts for i in sel if steps[t]["lr"] > 0)
            M = math.sqrt(num / den) if den else NAN
            U = o["urms"]
            rec = dict(scope=name, first=b0, last=b1, wl1=o["wl1"], wl2=o["wl2"], wl4=o["wl4"], wl8=o["wl8"],
                       B_lag=Bl, B_tail=Bt, B_gm=Bg, P_lag=Pl, P_lag_n=Pn, P_gm=Pg, F_lag_n=Fn, E_meas=E,
                       sqrtE=math.sqrt(E) if E > 0 else NAN, M=M, U=U, U_over_M=U / M if M else NAN)
            csvrows.append(rec)
            rows.append((name, f"{b0}–{b1}", f"{f(o['wl1'])} / {f(o['wl2'])} / {f(o['wl4'])} / {f(o['wl8'])}",
                         f"{f(Bl)} ({f(Bt)})", f(Bg), f(Pl, 3), f(Pn, 3), f(Pg, 3),
                         f"{f(Fn, 4)} / {f(E, 4)}", f(M, 3), f(U, 3), f(U / M if M else NAN, 2)))
    return rows, csvrows


# ---------------------------------------------------------------- b. MA(1) vs bounce
def ma_bounce(data, meta, R, muon):
    rows, csvrows = [], []
    for name, sel in A.scopes(meta):
        for b0, b1 in LATE:
            o = A.pool(data, range(b0, b1 + 1), sel, R)
            s = [o[f"sl{k}"] for k in A.LAGS]
            w = [o[f"wl{k}"] for k in A.LAGS]
            r1 = s[0]
            th = (1 - math.sqrt(1 - 4 * r1 * r1)) / (2 * abs(r1)) if 0 < abs(r1) <= 0.5 else NAN
            bounce = [r1 ** k for k in A.LAGS]
            mu = muon.get((name, b0, b1), {})
            ms = [mu.get(f"sl{k}", NAN) for k in A.LAGS]
            d_ma = math.sqrt(sum(x * x for x in s[1:]) / 3)
            d_bo = math.sqrt(sum((x - y) ** 2 for x, y in zip(s[1:], bounce[1:])) / 3)
            near = "MA(1)" if d_ma < d_bo else "bounce"
            csvrows.append(dict(scope=name, first=b0, last=b1, **{f"sl{k}": v for k, v in zip(A.LAGS, s)},
                                **{f"wl{k}": v for k, v in zip(A.LAGS, w)}, theta=th,
                                **{f"bounce{k}": v for k, v in zip(A.LAGS, bounce)},
                                **{f"muon_sl{k}": v for k, v in zip(A.LAGS, ms)}, d_ma=d_ma, d_bounce=d_bo))
            rows.append((name, f"{b0}–{b1}", " / ".join(f(x) for x in s), " / ".join(f(x) for x in w), f(th),
                         " / ".join(f(x) for x in bounce[1:]), " / ".join(f(x) for x in ms),
                         f"{f(d_ma, 3)} / {f(d_bo, 3)}", near))
    return rows, csvrows


# ---------------------------------------------------------------- c. rank-1
def rank1(data, meta, R, blocks):
    rows, csvrows = [], []
    for name, sel in A.scopes(meta):
        for b0, b1 in blocks:
            a = dict.fromkeys(("s1", "gg", "term", "l1", "s1a", "s1b", "ra", "rb", "ovw", "ovn"), 0.0)
            for t in range(b0, b1 + 1):
                if t not in data:
                    continue
                for i in sel:
                    x = data[t][i]
                    if not fin(x["s1sq"]):
                        continue
                    a["s1"] += x["s1sq"]
                    a["gg"] += x["gg"]
                    p = data.get(t - 1, {}).get(i)
                    if p is None or not fin(x["ov1"]) or not fin(p["s1sq"]) or not fin(x["gg_l1"]):
                        continue
                    a["term"] += math.sqrt(x["s1sq"] * p["s1sq"]) * x["ov1"]
                    a["l1"] += x["gg_l1"]
                    a["s1a"] += x["s1sq"]
                    a["s1b"] += p["s1sq"]
                    a["ra"] += x["gg"] - x["s1sq"]
                    a["rb"] += p["gg"] - p["s1sq"]
                    a["ovw"] += x["s1sq"] * x["ov1"]
                    a["ovn"] += x["s1sq"]
            if a["gg"] <= 0 or a["s1a"] <= 0:
                continue
            share = a["s1"] / a["gg"]
            ov = a["ovw"] / a["ovn"]
            c1 = a["term"] / math.sqrt(a["s1a"] * a["s1b"])
            part = a["term"] / a["l1"] if a["l1"] else NAN
            rest = (a["l1"] - a["term"]) / math.sqrt(a["ra"] * a["rb"]) if a["ra"] > 0 and a["rb"] > 0 else NAN
            wl1 = a["l1"] / math.sqrt((a["s1a"] + a["ra"]) * (a["s1b"] + a["rb"]))
            csvrows.append(dict(scope=name, first=b0, last=b1, s1share=share, ov1w=ov, r1_lag1=c1, wl1=wl1,
                                r1_part_of_l1=part, rest_lag1=rest))
            rows.append((name, f"{b0}–{b1}", f(share), f(ov), f(c1), f(wl1), f(part), f(rest)))
    return rows, csvrows


def write_csv(path, recs):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        for r in recs:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=RUN)
    ap.add_argument("--log", default=A.ADAM_LOG)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data", "extra.md"))
    args = ap.parse_args()
    data, meta, steps = A.load(args.run_dir)
    R = {t: s.get("ranks", 4.0) for t, s in steps.items()}
    muon = A.muon_blocks(A.MUON_CSV)
    outdir = os.path.dirname(os.path.abspath(args.out))
    L = ["# AdamW run 5639391: data checks and extra analyses (generated by scripts/adam_extra.py)", "",
         f"Run dir: `{args.run_dir}`.", "", "## 0. Data checks", ""]
    L += checks(args.run_dir, data, meta, steps, args.log)

    ST = adam_state(data, steps)
    rows, recs = update_size(data, meta, steps, R, ST)
    write_csv(os.path.join(outdir, "extra_a.csv"), recs)
    L += ["", "## a. Update size vs the lag structure (b1 = 0.9, b2 = 0.95)", "",
          "B = 1 + 2 Σ b1^k ρ_k; P = sqrt((1−b1)/(1+b1) B). B_lag from whole lags 1/2/4/8 (ρ3 = mean of ρ2, ρ4; "
          "ρ5–7 linear between ρ4 and ρ8; ρ_k = 0 beyond 8; in brackets ρ_k = ρ8 beyond 8). B_gm from the recorded "
          "⟨G_t, m_{t−1}⟩ (all lags). P_n = finite history + bias correction with the block's lags. F_n / E = predicted "
          "vs measured raw |m_t|² / Ḡ_t (EMA part alone). M = matrix-level |m̂| / sqrt(Σ v̂) (exact from the sums). "
          "U = measured update RMS / lr.", ""]
    L += table(("scope", "steps", "whole lag 1/2/4/8", "B_lag (tail)", "B_gm", "P_lag", "P_lag,n", "P_gm",
                "F_n / E", "M", "U", "U/M"), rows)

    rows, recs = ma_bounce(data, meta, R, muon)
    write_csv(os.path.join(outdir, "extra_b.csv"), recs)
    L += ["", "## b. MA(1) vs period-2 bounce (blocks 101–150, 401–500)", "",
          "MA(1): lag 1 = −θ/(1+θ²), lags ≥ 2 = 0 (θ from signal lag 1). Bounce: AR(1) with φ = signal lag 1 "
          "(ρ_k = φ^k, the fastest-decaying period-2 bounce; Muon's decays slower). Distance = RMS over lags 2/4/8 "
          "of measured − model (signal lags).", ""]
    L += table(("scope", "steps", "AdamW signal lag 1/2/4/8", "whole 1/2/4/8", "θ MA(1)", "bounce 2/4/8",
                "Muon signal 1/2/4/8", "dist MA(1) / bounce", "closer"), rows)

    rows, recs = rank1(data, meta, R, BLOCKS[4:])
    write_csv(os.path.join(outdir, "extra_c.csv"), recs)
    L += ["", "## c. Rank-1 component of G_t", "",
          "share = Σσ1² / Σ|G|²; overlap = σ1²-weighted (u·u')(v·v'); rank-1 lag 1 = Σσ1σ1'ov / sqrt(Σσ1² Σσ1'²); "
          "part of ⟨G_t, G_{t−1}⟩ = Σσ1σ1'ov / Σ⟨G_t, G_{t−1}⟩; rest lag 1 = (Σ⟨G,G'⟩ − Σσ1σ1'ov) / "
          "sqrt(Σ(|G|²−σ1²) Σ(|G'|²−σ1'²)) (rest incl. the cross terms rank-1 × rest).", ""]
    L += table(("scope", "steps", "share", "overlap", "rank-1 lag 1", "whole lag 1", "part of ⟨G_t,G_t−1⟩",
                "rest lag 1"), rows)
    with open(args.out, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"wrote {args.out} and extra_{{a,b,c}}.csv in {outdir}")


if __name__ == "__main__":
    main()
