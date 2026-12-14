#!/usr/bin/env python3
"""Stage-1 analysis of the three-part split (hop / descend / noise) on the gain-0 monitor log of
0.8B run 5566130 (python3.11, stdlib only).

Definitions (patch set muon-spectral, SpectralStepAdapter):
  row t of adapt_r*.csv holds, per shape group and rank bin,
    after(t)     = sum_i <g_t, P_i(O_{t-1})>   (g_t scores the previous step's update part; out of sample)
    before_in(t) = sum_i <g_t, P_i(O_t)>       (in-sample: N_t contains g_t)
  O = Muon's scaled update, the weights move by -lr_t * O_t (decoupled weight decay aside), g = gradient of
  J = lm + 0.1 * mtp (after clipping to norm 1.0, undone here with the logged pre-clip norm).
  Loss decrease of step t along the bin's part of the update (exact for a quadratic along the line):
    W(t) = lr_t * (s0 + s1) / 2 with s0 = start slope, s1 = A(t+1) = after on row t+1.
    W_in : s0 = before_in(t)              (in-sample, biased upward)
    W_cf : s0 = rho_b(t) * before_in(t)   (rho = cross-fit / in-sample ratio measured offline on the
                                           2026-12-07 traces, windows 60/450/1000, interpolated)
    W_end: lr_t * s1                      (end slope only)
  Oscillation store (loss held above the line minimum at the end of the step, independent 1-D quadratics):
    S_sym = lr_t * abs_after(t+1) / 4  (symmetric hop), S_lo = lr_t * A^2 / (2 (s0 - A)) on bin sums (A < 0).
"""
import argparse, bisect, collections, csv, math, os, re

FRAC = ["rank1", "to1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%"]
NB = 8


def parse_log(path):
    pat = re.compile(r"iteration\s+(\d+)/.*?learning rate: ([0-9.E+-]+).*?lm loss: ([0-9.E+-]+)"
                     r"(?:.*?mtp_1 loss: ([0-9.E+-]+))?.*?grad norm: ([0-9.]+)")
    out = {}
    for line in open(path, errors="replace"):
        m = pat.search(line)
        if m:
            it = int(m.group(1))
            out[it] = dict(lr_printed=float(m.group(2)), lm=float(m.group(3)),
                           mtp=float(m.group(4)) if m.group(4) else float("nan"), gn=float(m.group(5)))
    return out


def load_rho(path):
    """rho[window][bin] = before(cross-fit) / before(in-sample), all matrices."""
    rho = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        if r["matrices"] != "all matrices":
            continue
        b = ["rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%"].index(r["bin"])
        rho[int(r["window"])][b] = float(r["before (cross-fit)"]) / float(r["before (in-sample)"])
    return rho


def rho_at(rho, wins, t, b):
    if t <= wins[0]:
        return rho[wins[0]][b]
    if t >= wins[-1]:
        return rho[wins[-1]][b]
    j = bisect.bisect_right(wins, t)
    t0, t1 = wins[j - 1], wins[j]
    x = (t - t0) / (t1 - t0)
    return (1 - x) * rho[t0][b] + x * rho[t1][b]


def smooth(series, t, half=10):
    vals = [series[s] for s in range(t - half, t + half + 1) if s in series]
    return sum(vals) / len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapt-dir", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--rho", required=True, help="rank_summary.csv of 2026-12-07-muon-grad-video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rho-windows", default="60,450,1000")
    ap.add_argument("--mtp-scale", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    log = parse_log(a.log)
    T = max(log)
    J = {t: v["lm"] + a.mtp_scale * v["mtp"] for t, v in log.items()}
    LM = {t: v["lm"] for t, v in log.items()}
    # lr used by iteration t = lr printed at iteration t-1 (Megatron prints after the scheduler step)
    lr = {t: (log[t - 1]["lr_printed"] if t - 1 in log else 0.0) for t in log}
    k = {t: max(1.0, v["gn"] / a.clip) for t, v in log.items()}  # undo clipping of g_t
    rho = load_rho(a.rho)
    wins = [int(w) for w in a.rho_windows.split(",")]

    # --- monitor log: ranks 0-3 (4-7 are the other datacenter's identical copy) ---
    F = ["A", "AA", "B", "U", "DA", "D"]
    tot = collections.defaultdict(lambda: [0.0] * 6)   # (t, b)
    grp = collections.defaultdict(lambda: [0.0] * 6)   # (gkey, t, b)
    for r in range(4):
        for row in csv.DictReader(open(os.path.join(a.adapt_dir, f"adapt_r{r:03d}.csv"))):
            t, b = int(row["step"]), int(row["bin"])
            g = f'{row["rows"]}x{row["cols"]}/{row["part"]}'
            kk = k.get(t, 1.0)
            v = [float(row["after"]) * kk, float(row["abs_after"]) * kk, float(row["before_in"]) * kk,
                 float(row["uphill"]), float(row["dirs_after"]), float(row["dirs"])]
            for i in range(6):
                tot[(t, b)][i] += v[i]
                grp[(g, t, b)][i] += v[i]
    groups = sorted({g for g, _, _ in grp})
    steps = sorted({t for t, _ in tot})

    def work(src, key_t, b, t):
        """Per-step quantities of step t (scored on row t+1) for one (group or total) bin."""
        cur, nxt = src(t, b), src(t + 1, b)
        if cur is None or nxt is None or cur[5] == 0 or nxt[4] == 0:
            return None
        L = lr[t]
        A1, AA1, B = nxt[0], nxt[1], cur[2]
        r = rho_at(rho, wins, t, b)
        s0 = r * B
        w_in = L * (B + A1) / 2
        w_cf = L * (s0 + A1) / 2
        w_end = L * A1
        s_sym = L * AA1 / 4
        s_lo = L * A1 * A1 / (2 * (s0 - A1)) if (A1 < 0 < s0) else 0.0
        return dict(w_in=w_in, w_cf=w_cf, w_end=w_end, s_sym=s_sym, s_lo=s_lo, rho=r, A1=A1, AA1=AA1, B=B,
                    up=nxt[3] / nxt[4], dirs=cur[5], abs_l=L * AA1, x=L * s0 / 2, y=L * A1 / 2)

    tsrc = lambda t, b: tot.get((t, b))
    last = steps[-1] - 1  # step T needs row T+1

    # ---------- 1. per step and bin ----------
    with open(os.path.join(a.out, "steps_bins.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["step", "bin", "lr", "gn", "dirs", "before_in", "rho", "after_next", "abs_after_next",
                    "uphill_share_next", "W_in", "W_cf", "W_end", "store_sym", "store_lo"])
        for t in steps:
            if t > last:
                continue
            for b in range(NB):
                q = work(tsrc, None, b, t)
                if q:
                    w.writerow([t, FRAC[b], f"{lr[t]:.4e}", log[t]["gn"], int(q["dirs"]), f'{q["B"]:.5g}',
                                f'{q["rho"]:.3f}', f'{q["A1"]:.5g}', f'{q["AA1"]:.5g}', f'{q["up"]:.3f}',
                                f'{q["w_in"]:.4e}', f'{q["w_cf"]:.4e}', f'{q["w_end"]:.4e}',
                                f'{q["s_sym"]:.4e}', f'{q["s_lo"]:.4e}'])

    # 100-step blocks: per-bin sums and shares; actual decrease of smoothed J
    blocks = [(1, 100)] + [(s, s + 99) for s in range(101, 1000, 100)]
    md = []
    rows100 = []
    md.append("### Per 100-step block: first-order loss decrease of the Muon steps vs the measured decrease\n")
    md.append("Sums over the block's steps (loss units). `actual` = smoothed J = lm + 0.1 mtp (21-step mean) at "
              "the block's first step minus at its last step + 1. `W_cf` uses the cross-fit-corrected start slope, "
              "`W_in` the in-sample one, `W_end` only the end slope.\n")
    md.append("| steps | actual dJ | actual dlm | sum W_cf | sum W_in | sum W_end | W_cf/actual | in-sample excess (W_in-W_cf) | store_sym at end | store_lo at end |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    sharetab = []
    for (s0, s1) in blocks:
        s1 = min(s1, last)
        acc = [collections.defaultdict(float) for _ in range(NB)]
        for t in range(s0, s1 + 1):
            for b in range(NB):
                q = work(tsrc, None, b, t)
                if not q:
                    continue
                for kq in ("w_in", "w_cf", "w_end"):
                    acc[b][kq] += q[kq]
                acc[b]["n"] += 1
        st_sym = sum(work(tsrc, None, b, s1)["s_sym"] for b in range(NB))
        st_lo = sum(work(tsrc, None, b, s1)["s_lo"] for b in range(NB))
        sums = {kq: sum(acc[b][kq] for b in range(NB)) for kq in ("w_in", "w_cf", "w_end")}
        dJ = smooth(J, s0) - smooth(J, s1 + 1)
        dlm = smooth(LM, s0) - smooth(LM, s1 + 1)
        md.append(f"| {s0}-{s1} | {dJ:.4f} | {dlm:.4f} | {sums['w_cf']:.4f} | {sums['w_in']:.4f} | "
                  f"{sums['w_end']:.4f} | {sums['w_cf'] / dJ:.2f} | {sums['w_in'] - sums['w_cf']:.4f} | "
                  f"{st_sym:.4f} | {st_lo:.4f} |")
        for b in range(NB):
            rows100.append([f"{s0}-{s1}", FRAC[b], f"{acc[b]['w_cf']:.5f}", f"{acc[b]['w_in']:.5f}",
                            f"{acc[b]['w_end']:.5f}", f"{acc[b]['w_cf'] / sums['w_cf']:.3f}",
                            f"{acc[b]['w_in'] / sums['w_in']:.3f}", f"{dJ:.5f}"])
        sharetab.append((f"{s0}-{s1}", [acc[b]["w_cf"] / sums["w_cf"] for b in range(NB)],
                         [acc[b]["w_in"] / sums["w_in"] for b in range(NB)]))
    with open(os.path.join(a.out, "blocks100_bins.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["steps", "bin", "W_cf", "W_in", "W_end", "share_W_cf", "share_W_in", "actual_dJ"])
        w.writerows(rows100)
    md.append("\n### Share of the first-order decrease per rank bin (W_cf; in brackets W_in)\n")
    md.append("| steps | " + " | ".join(FRAC) + " |")
    md.append("|---|" + "---:|" * NB)
    for name, cf, inn in sharetab:
        md.append(f"| {name} | " + " | ".join(f"{c * 100:.0f}% ({i * 100:.0f}%)" for c, i in zip(cf, inn)) + " |")

    # ---------- 2. classes per (group, bin, 50-step block) ----------
    gsrc = lambda g: (lambda t, b: grp.get((g, t, b)))
    cls_rows = []
    CL = ["hop", "desc", "noise", "over", "weak"]
    shares = collections.OrderedDict()
    for s0 in range(1, 1000, 50):
        s1 = min(s0 + 49, last)
        agg = {c: collections.defaultdict(float) for c in CL}
        for g in groups:
            for b in range(NB):
                rows = [grp.get((g, t, b)) for t in range(s0 + 1, s1 + 2)]  # after rows scoring steps s0..s1
                rows = [r for r in rows if r and r[4] > 0]
                if not rows:
                    continue
                sA = sum(r[0] for r in rows)
                sAA = sum(r[1] for r in rows)
                up = sum(r[3] for r in rows) / sum(r[4] for r in rows)
                fpos = sum(1 for r in rows if r[0] > 0) / len(rows)
                coh = abs(sA) / sAA if sAA > 0 else 0.0
                if up >= 0.9 and sA < 0:
                    c = "hop"
                elif fpos >= 0.8 and sA > 0:
                    c = "desc"
                elif coh < 0.2:
                    c = "noise"
                elif sA < 0:
                    c = "over"
                else:
                    c = "weak"
                q = collections.defaultdict(float)
                n = 0
                for t in range(s0, s1 + 1):
                    x = work(gsrc(g), None, b, t)
                    if x:
                        n += 1
                        for kq in ("w_cf", "w_in", "w_end", "s_sym", "s_lo", "dirs", "abs_l", "x", "y"):
                            q[kq] += x[kq]
                if n == 0:
                    continue
                d = q["dirs"] / n
                cls_rows.append([f"{s0}-{s1}", g, FRAC[b], c, f"{d:.0f}", f"{up:.3f}", f"{fpos:.2f}", f"{coh:.3f}",
                                 f"{q['w_cf']:.5f}", f"{q['w_in']:.5f}", f"{q['s_sym'] / n:.5f}", f"{q['s_lo'] / n:.5f}"])
                agg[c]["dirs"] += d
                agg[c]["w_cf"] += q["w_cf"]
                agg[c]["w_in"] += q["w_in"]
                agg[c]["w_end"] += q["w_end"]
                agg[c]["s_sym"] += q["s_sym"] / n
                agg[c]["s_lo"] += q["s_lo"] / n
                agg[c]["abs_l"] += q["abs_l"] / n
                agg[c]["x"] += q["x"]
                agg[c]["y"] += q["y"]
                agg[c]["n"] = n
        shares[(s0, s1)] = agg
    with open(os.path.join(a.out, "classes50.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["steps", "group", "bin", "class", "dirs", "uphill_share", "frac_steps_after_pos",
                    "coherence_|sumA|/sum|A|", "W_cf_sum", "W_in_sum", "store_sym_mean", "store_lo_mean"])
        w.writerows(cls_rows)
    with open(os.path.join(a.out, "class_shares50.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["steps", "class", "dir_share", "W_cf_per_step", "W_cf_share", "W_in_per_step", "W_in_share",
                    "store_sym", "store_lo", "lr_sum_abs_after"])
        for (s0, s1), agg in shares.items():
            D = sum(agg[c]["dirs"] for c in CL)
            Wc = sum(agg[c]["w_cf"] for c in CL)
            Wi = sum(agg[c]["w_in"] for c in CL)
            n = s1 - s0 + 1
            for c in CL:
                w.writerow([f"{s0}-{s1}", c, f"{agg[c]['dirs'] / D:.4f}", f"{agg[c]['w_cf'] / n:.3e}",
                            f"{agg[c]['w_cf'] / Wc:.3f}", f"{agg[c]['w_in'] / n:.3e}", f"{agg[c]['w_in'] / Wi:.3f}",
                            f"{agg[c]['s_sym']:.4f}", f"{agg[c]['s_lo']:.4f}", f"{agg[c]['abs_l']:.4f}"])

    md.append("\n### Classes per (shape group, rank bin, 50-step block): share of directions / share of W_cf "
              "(W_in in brackets)\n")
    md.append("hop: uphill share >= 0.9 and sum after < 0; desc: after > 0 on >= 80% of the steps; noise: "
              "|sum after| / sum |after| < 0.2; over / weak: the rest with sum after < 0 / > 0.\n")
    md.append("| steps | " + " | ".join(CL) + " | W_cf per step (all) |")
    md.append("|---|" + "---:|" * (len(CL) + 1))
    for (s0, s1), agg in shares.items():
        D = sum(agg[c]["dirs"] for c in CL)
        Wc = sum(agg[c]["w_cf"] for c in CL)
        Wi = sum(agg[c]["w_in"] for c in CL)
        n = s1 - s0 + 1
        md.append(f"| {s0}-{s1} | " + " | ".join(
            f"{agg[c]['dirs'] / D * 100:.0f}% / {agg[c]['w_cf'] / Wc * 100:.0f}% ({agg[c]['w_in'] / Wi * 100:.0f}%)"
            for c in CL) + f" | {Wc / n:.2e} |")

    md.append("\n### Sensitivity: start slope rescaled (rho -> kappa * rho) so that the Muon matrices' summed W equals "
              "f x the measured decrease of the block (f = 1 and 0.5); hop share of W under each\n")
    md.append("| steps | measured dJ per step | kappa (f=1) | hop share (f=1) | over share (f=1) | kappa (f=0.5) | hop share (f=0.5) | hop share W_cf | hop share W_in |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    calib = []
    for (s0, s1), agg in shares.items():
        n = s1 - s0 + 1
        dJ = smooth(J, s0) - smooth(J, s1 + 1)
        X = sum(agg[c]["x"] for c in CL)
        Y = sum(agg[c]["y"] for c in CL)
        cells = []
        for f_ in (1.0, 0.5):
            kap = (f_ * dJ - Y) / X
            Wt = f_ * dJ
            cells.append((kap, (kap * agg["hop"]["x"] + agg["hop"]["y"]) / Wt, (kap * agg["over"]["x"] + agg["over"]["y"]) / Wt))
        Wc = sum(agg[c]["w_cf"] for c in CL)
        Wi = sum(agg[c]["w_in"] for c in CL)
        md.append(f"| {s0}-{s1} | {dJ / n:.2e} | {cells[0][0]:.3f} | {cells[0][1] * 100:.0f}% | {cells[0][2] * 100:.0f}% | "
                  f"{cells[1][0]:.3f} | {cells[1][1] * 100:.0f}% | {agg['hop']['w_cf'] / Wc * 100:.0f}% | {agg['hop']['w_in'] / Wi * 100:.0f}% |")
        calib.append([f"{s0}-{s1}", f"{dJ / n:.4e}", f"{cells[0][0]:.4f}", f"{cells[0][1]:.4f}", f"{cells[1][0]:.4f}", f"{cells[1][1]:.4f}"])
    with open(os.path.join(a.out, "calibration50.csv"), "w") as f:
        w = csv.writer(f)
        w.writerow(["steps", "dJ_per_step", "kappa_f1", "hop_share_f1", "kappa_f05", "hop_share_f05"])
        w.writerows(calib)

    # ---------- 3. predictions per class ----------
    md.append("\n### Predicted effect of the scheme per class (blocks around 200, 500, 1000)\n")
    md.append("Per step: W = first-order decrease the class delivers (lost if frozen / dropped, W_cf; W_in in "
              "brackets). Store = loss held in the class's end-of-step overshoot (S_sym = lr sum|a|/4; S_lo from bin "
              "sums). Freeze at the midpoint releases ~S once; reuse of the previous step in a period-2 relay hop "
              "(one-step delay) raises the level to ~5 S (+4 S); reuse every step drifts away (no bound).\n")
    md.append("| steps | class | dirs | W per step (1e-4) | S_sym | S_lo | freeze 100 steps: lost work | reuse: +4 S_sym |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in [(151, 200), (201, 250), (451, 500), (501, 550), (951, 999)]:
        if key not in shares:
            continue
        agg = shares[key]
        D = sum(agg[c]["dirs"] for c in CL)
        n = key[1] - key[0] + 1
        for c in CL:
            if agg[c]["dirs"] == 0:
                continue
            md.append(f"| {key[0]}-{key[1]} | {c} | {agg[c]['dirs'] / D * 100:.0f}% | "
                      f"{agg[c]['w_cf'] / n * 1e4:.2f} ({agg[c]['w_in'] / n * 1e4:.2f}) | {agg[c]['s_sym']:.4f} | "
                      f"{agg[c]['s_lo']:.4f} | {agg[c]['w_cf'] / n * 100:.4f} | {4 * agg[c]['s_sym']:.4f} |")

    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
