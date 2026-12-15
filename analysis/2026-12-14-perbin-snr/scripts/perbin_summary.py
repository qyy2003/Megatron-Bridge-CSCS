#!/usr/bin/env python3
"""Tables of the per-bin measurement (train/perbin.py, launch.sh PERBIN) at several training times.

    perbin_summary.py --point 500=<run dir> --point 1000=<run dir> --point 1500=<run dir> [--out <dir>]

Reads <run>/logs/perbin/perbin_r*.csv and steps.csv, and the monitor's <run>/logs/spectral_adapt/adapt_r*.csv
(uphill of the hops of the measured steps t = lines t + 1). Sums over matrix parts and measured steps, then:

  SNR      = (sum s^2 - sum sigma^2) / sum sigma^2        (bias-corrected; sigma^2 = n^2 / (N - 1))
  sig_sh   = the bin's share of sum (s^2 - sigma^2) over all bins (of the same group)
  noise_sh = the bin's share of sum sigma^2
  rho      = sqrt(sum d^2 / sum sigma^2)                    (same-batch response to the step / noise, RMS)
  rho_m    = -mean(d) / rms(sigma)                         (signed: > 0 = the step lowered the slope)
  rho_x    = sqrt(max(dx - 2 sigma'^2, 0) / sigma'^2)       (other-batch estimate: next step's gradient)
  dnoise   = sum dn^2 / sum d^2                            (batch-noise share of d^2)
  ov1, ov5 = mean overlap of the bin's U and V with the same bin 1 / 5 steps later (c: cumulative, to the
             bin's upper edge); rand = the overlap of random subspaces of that size
  up_same  = share of directions with u^T G(theta_t; B_t) v < 0 (two-sided, same batch)
  up_next  = share with u_t^T G(theta_t; B_{t+1}) v_t < 0 (two-sided, next batch: the monitor's quantity)
  mon_up   = the monitor's uphill share (one-sided, next batch), lines first+1 .. last+1

Selection-free versions (added after the jobs). N_t contains this step's gradient, so the basis of step t is
selected on B_t's noise: along u_t the projection of B_t's noise is biased up, by far more than one sigma in the
deep bins. SNR, sig_sh, up_same and rho_x (its s is selected) therefore carry this selection there. The prev_* columns project the same
gradient G_t on the basis of step t-1 (N_{t-1} holds no noise of B_t), as the traces of
analysis/2026-12-14-signal-consistency §5 do:
  SNR_x    = (sum prev_ss - sum prev_nn) / sum prev_nn     (selection-free; r_x = 1 / SNR_x = §5's r)
  sig_sh_x = the bin's share of sum (prev_ss - prev_nn) (diagonal of basis t-1)
  rho_r    = 2 sqrt(SNR_x) = §5's 2/sqrt(r): the h eta / sigma a clean period-2 hop (amplitude h eta / 2) would have
Absolute units (gradient units; table 3): sigma = rms noise sqrt(nn/k), d_mean, d_rms, s_mean, a_rms = rms of the
deterministic part of G_t along basis t-1 (sqrt((prev_ss - prev_nn)/kp): the post-step gradient of step t-1 on a
fresh batch), sv = mean singular value of N_t; s_sig = s_mean / sigma, a_sig = a_rms / sigma_x, sv_sig = sv / sigma,
hop = 2 a_rms / d_rms (1 for a symmetric period-2 hop with the response along the direction only), coh = -d_mean / d_rms.
Table 4: ratios between consecutive time points (constant LR 3e-4 from step 500, so d is proportional to h).

Output: <out>/table1_bins.csv, <out>/table2_kinds.csv, <out>/summary.md (printed too).
"""
import argparse
import collections
import csv
import glob
import math
import os

BINS = ("rank 1", "to 1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%")
DEEP = (5, 6, 7)
SUM = ("k", "ss", "nn", "sm", "dd", "dm", "ds", "dnn", "up_same", "kp", "prev_up", "prev_ss", "prev_nn",
       "prev_dx", "k1", "ov1u", "ov1v", "ov1uc", "ov1vc", "r1", "k5", "ov5u", "ov5v", "ov5uc", "ov5vc", "r5")
# monitor shape groups of 0.8B (pingpong_front.py KINDS); the MTP layer shares the main layers' shapes
SHAPE_OF = {"fc1": (7168, 1024, -1), "fc2": (1024, 3584, -1), "gdn_in": (8224, 1024, -1),
            "gdn_out": (1024, 2048, -1), "attn_proj": (1024, 2048, -1), "eh_proj": (1024, 2048, -1),
            "attn_q": (2048, 1024, 0), "attn_gate": (2048, 1024, 1), "attn_k": (512, 1024, 2),
            "attn_v": (512, 1024, 3)}


def fnum(x):
    return float(x) if x not in ("", None) else None


def read_perbin(run):
    files = sorted(glob.glob(os.path.join(run, "logs", "perbin", "perbin_r*.csv")))
    if not files:
        raise SystemExit(f"no perbin_r*.csv in {run}/logs/perbin")
    acc = collections.defaultdict(lambda: collections.defaultdict(float))  # (group, bin) -> sums
    steps = set()
    for path in files:
        for r in csv.DictReader(open(path)):
            t, b, kind = int(r["step"]), int(r["bin"]), r["kind"]
            steps.add(t)
            k = float(r["k"])
            m, n = float(r["rows"]), float(r["cols"])
            vals = {"k": k}
            for c in ("sv", "ss", "nn", "sm", "pp", "dd", "dm", "ds", "dnn", "up_same"):
                vals[c] = fnum(r[c]) or 0.0
            if fnum(r["prev_up"]) is not None:
                vals["kp"] = k
                for c in ("prev_up", "prev_ss", "prev_nn", "prev_dx"):
                    vals[c] = fnum(r[c])
            for L in (1, 5):
                if fnum(r[f"ov{L}u"]) is not None:
                    vals[f"k{L}"] = k
                    vals[f"r{L}"] = k * (k / m + k / n) / 2  # random k-dim subspaces in R^m, R^n
                    for x in ("u", "v", "uc", "vc"):
                        vals[f"ov{L}{x}"] = fnum(r[f"ov{L}{x}"])
            for g in ("all", kind):
                a = acc[g, b]
                for c, v in vals.items():
                    a[c] += v
    return acc, sorted(steps)


def read_steps(run):
    path = os.path.join(run, "logs", "perbin", "steps.csv")
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []


def read_monitor(run, lo, hi):
    """Uphill / dirs_after per (group, bin) on the adapt lines lo..hi; group = 'all' or a shape (rows, cols, part)."""
    files = sorted(glob.glob(os.path.join(run, "logs", "spectral_adapt", "adapt_r*.csv")))
    acc = collections.defaultdict(lambda: [0.0, 0.0])
    seen = set()
    for path in files:
        for r in csv.DictReader(open(path)):
            s = int(r["step"])
            seen.add(s)
            if not lo <= s <= hi or "dirs_after" not in r:
                continue
            b, g = int(r["bin"]), (int(r["rows"]), int(r["cols"]), int(r["part"]))
            for key in (("all", b), (g, b)):
                acc[key][0] += float(r["uphill"])
                acc[key][1] += float(r["dirs_after"])
    return acc, (min(seen), max(seen)) if seen else (None, None)


def ratio(a, b):
    return a / b if b else float("nan")


def metrics(acc, group, bins=range(8)):
    sig_tot = sum(acc[group, b]["ss"] - acc[group, b]["nn"] for b in bins if (group, b) in acc)
    sigx_tot = sum(acc[group, b]["prev_ss"] - acc[group, b]["prev_nn"] for b in bins if (group, b) in acc)
    nn_tot = sum(acc[group, b]["nn"] for b in bins if (group, b) in acc)
    out = {}
    for b in bins:
        if (group, b) not in acc:
            continue
        a = acc[group, b]
        k, nn = a["k"], a["nn"]
        out[b] = {
            "dirs": k,
            "SNR": ratio(a["ss"] - nn, nn),
            "sig_sh": ratio(a["ss"] - nn, sig_tot),
            "noise_sh": ratio(nn, nn_tot),
            "rho": math.sqrt(ratio(a["dd"], nn)) if nn > 0 else float("nan"),
            "rho_m": ratio(-a["dm"] / k, math.sqrt(nn / k)) if k and nn > 0 else float("nan"),
            "rho_x": (math.sqrt(max(a["prev_dx"] - 2 * a["prev_nn"], 0.0) / a["prev_nn"])
                      if a["prev_nn"] > 0 else float("nan")),
            "dnoise": ratio(a["dnn"], a["dd"]),
            "ov1": ratio(a["ov1u"] + a["ov1v"], 2 * a["k1"]),
            "ov1c": ratio(a["ov1uc"] + a["ov1vc"], 2 * a["k1"]),
            "ov5": ratio(a["ov5u"] + a["ov5v"], 2 * a["k5"]),
            "ov5c": ratio(a["ov5uc"] + a["ov5vc"], 2 * a["k5"]),
            "rand": ratio(a["r1"], a["k1"]),
            "up_same": ratio(a["up_same"], k),
            "up_next": ratio(a["prev_up"], a["kp"]),
        }
        o = out[b]
        kp, sx = a["kp"], a["prev_ss"] - a["prev_nn"]
        o["SNR_x"] = ratio(sx, a["prev_nn"])
        o["r_x"] = ratio(a["prev_nn"], sx) if sx > 0 else float("nan")
        o["sig_sh_x"] = ratio(sx, sigx_tot)
        o["rho_r"] = 2 * math.sqrt(o["SNR_x"]) if o["SNR_x"] > 0 else float("nan")
        sig = math.sqrt(nn / k) if k else float("nan")
        sigx = math.sqrt(a["prev_nn"] / kp) if kp else float("nan")
        o["sigma"] = sig
        o["d_mean"] = ratio(a["dm"], k)
        o["d_rms"] = math.sqrt(ratio(a["dd"], k))
        o["s_mean"] = ratio(a["sm"], k)
        o["post_mean"] = ratio(a["sm"] + a["dm"], k)
        o["a_rms"] = math.sqrt(max(sx, 0.0) / kp) if kp else float("nan")
        o["sv"] = ratio(a["sv"], k)
        o["s_sig"] = ratio(o["s_mean"], sig)
        o["p_sig"] = ratio(o["post_mean"], sig)
        o["a_sig"] = ratio(o["a_rms"], sigx)
        o["sv_sig"] = ratio(o["sv"], sig)
        o["hop"] = ratio(2 * o["a_rms"], o["d_rms"])
        o["coh"] = ratio(-o["d_mean"], o["d_rms"])
    return out


def fmt(v, spec=".3f"):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else format(v, spec)


def front(ups, thr=0.9):
    """Deepest bin with uphill share >= thr such that every shallower bin also has it (the clean-hop front)."""
    last = None
    for b in range(8):
        if b in ups and ups[b] is not None and not math.isnan(ups[b]) and ups[b] >= thr:
            last = b
        else:
            break
    return BINS[last] if last is not None else "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--point", action="append", required=True, help="label=run dir (repeat; time order)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pts = [p.split("=", 1) for p in args.point]
    t1, t2, lines = [], [], []
    cols1a = ["SNR", "SNR_x", "r_x", "sig_sh", "sig_sh_x", "noise_sh", "rho", "rho_m", "rho_r", "rho_x", "dnoise"]
    cols1b = ["ov1", "ov1c", "ov5", "ov5c", "rand", "up_same", "up_next", "mon_up"]
    cols3 = ["sigma", "d_mean", "d_rms", "s_mean", "a_rms", "sv_sig", "s_sig", "p_sig", "a_sig", "hop", "coh"]
    e6 = ("sigma", "d_mean", "d_rms", "s_mean", "a_rms")  # printed in units of 1e-6
    small = ("r_x", "sig_sh", "sig_sh_x", "noise_sh", "dnoise")  # printed with 3 significant digits
    lines.append("# Per-bin signal, noise, step response and basis persistence (train/perbin.py)\n")
    lines.append("## Run checks per time point (means over the measured steps)\n")
    lines.append("| time | steps | loss | same-batch loss change | \\|G'-G\\|/\\|G\\| | cos(G',G) | noise/signal (Muon) "
                 "| diagonal share | smoke (loss diff, cos, ratio, own cos) | s / step |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    per_point = {}
    for label, run in pts:
        acc, steps = read_perbin(run)
        mon, span = read_monitor(run, steps[0] + 1, steps[-1] + 1)
        per_point[label] = (acc, steps, mon)
        st = read_steps(run)
        if st:
            f = lambda c: [float(r[c]) for r in st if r[c] not in ("", "nan")]  # noqa: E731
            mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
            dl = mean([float(r["loss_reeval"]) - float(r["loss_train"]) for r in st])
            rel = mean([math.sqrt(float(r["dd"]) / float(r["gg"])) for r in st])
            cos = mean([float(r["gp"]) / math.sqrt(float(r["pp"]) * float(r["gg"])) for r in st])
            ns = mean([float(r["nn"]) / (float(r["gg"]) - float(r["nn"])) for r in st])
            dg = mean([float(r["diag_ss"]) / float(r["gg"]) for r in st])
            sm = [r for r in st if r["loss_smoke"] not in ("", "nan")]
            smoke = (f"{float(sm[0]['loss_smoke']) - float(sm[0]['loss_train']):+.1e}, {float(sm[0]['smoke_cos']):.5f}, "
                     f"{float(sm[0]['smoke_ratio']):.4f}, {float(sm[0]['smoke_own_cos']):.5f}") if sm else "–"
            lines.append(f"| {label} | {st[0]['step']}–{st[-1]['step']} ({len(st)}) | {mean(f('loss_train')):.4f} | "
                         f"{dl:+.5f} | {rel:.4f} | {cos:.4f} | {ns:.4f} | {dg:.3f} | {smoke} | {mean(f('secs')):.1f} |")
        else:
            lines.append(f"| {label} | {steps[0]}–{steps[-1]} | no steps.csv | | | | | | | |")
        if span[0] is None or span[1] < steps[0] + 1:
            lines.append(f"\nWARNING {label}: monitor lines {span} do not cover {steps[0] + 1}-{steps[-1] + 1} "
                         "(MUON_ADAPT_STEP0 set to the checkpoint step?)\n")
    # table 1: per bin x time point, all matrices
    fronts, mets = [], {}
    for label, _ in pts:
        acc, steps, mon = per_point[label]
        met = metrics(acc, "all")
        ups = {}
        for b, m in met.items():
            u, d = mon.get(("all", b), (0.0, 0.0))
            m["mon_up"] = ratio(u, d)
            ups[b] = m["mon_up"]
            t1.append(dict(time=label, bin=BINS[b], **m))
        mets[label] = met
        fronts.append((label, front(ups), front({b: m["up_same"] for b, m in met.items()}),
                       front({b: m["up_next"] for b, m in met.items()})))
    for title, cols, spec in (
            ("(1a) Per bin × time point, all Muon matrix parts: signal, noise, step response", cols1a, ".3f"),
            ("(1b) Per bin × time point: basis persistence and uphill", cols1b, ".3f"),
            ("(3) Per bin × time point in absolute units (sigma … a_rms in 1e-6 gradient units) and the selection "
             "check", cols3, ".3g")):
        lines.append(f"\n## {title}\n")
        lines.append("| time | bin | dirs | " + " | ".join(cols) + " |")
        lines.append("|---|---|---|" + "---|" * len(cols))
        for label, _ in pts:
            steps = per_point[label][1]
            for b, m in mets[label].items():
                lines.append(f"| {label} | {BINS[b]} | {m['dirs'] / max(len(steps), 1):.0f} | " +
                             " | ".join(fmt(m[c] * 1e6 if c in e6 else m[c], ".3g" if c in small else spec)
                                        for c in cols) + " |")
        if cols is cols1b:
            lines.append("\n'dirs' = directions per step. Clean-hop front (deepest bin with uphill ≥ 0.9, all shallower "
                         "too): " + "; ".join(f"{l}: monitor {a}, same-batch {b}, next-batch {c}"
                                              for l, a, b, c in fronts) + "\n")
        if cols is cols1a:
            lines.append("\nSNR, sig_sh: basis of step t (holds B_t's noise: selection-biased in the deep bins); "
                         "SNR_x, r_x, sig_sh_x: basis of step t-1 (selection-free, = signal-consistency §5's r).\n")
    # table 4: ratios between consecutive time points
    labels = [l for l, _ in pts]
    if len(labels) > 1:
        lines.append("\n## (4) Change between time points: ratio later / earlier (Δ for uphill)\n")
        rc = ["sigma", "d_mean", "d_rms", "a_rms", "rho_m", "rho", "r_x"]
        lines.append("| bin | span | " + " | ".join(rc) + " | Δ mon_up | Δ up_next |")
        lines.append("|---|---|" + "---|" * (len(rc) + 2))
        for b in range(8):
            for l0, l1 in zip(labels, labels[1:]):
                m0, m1 = mets[l0].get(b), mets[l1].get(b)
                if m0 is None or m1 is None:
                    continue
                lines.append(f"| {BINS[b]} | {l0}→{l1} | " + " | ".join(fmt(ratio(m1[c], m0[c])) for c in rc) +
                             f" | {m1['mon_up'] - m0['mon_up']:+.3f} | {m1['up_next'] - m0['up_next']:+.3f} |")
    # table 2: per kind, deep bins
    kinds = sorted({g for acc, _, _ in per_point.values() for g, _ in acc if g != "all"})
    cols2 = ["SNR", "SNR_x", "r_x", "rho", "rho_m", "rho_r", "sigma", "d_mean", "ov1", "ov5", "rand", "up_same",
             "up_next", "mon_up"]
    lines.append("## (2) Per matrix kind, bins 10–25 / 25–50 / 50–100%\n")
    lines.append("sigma, d_mean in 1e-6. sig_sh / noise_sh (CSV only) are shares within the kind (all bins). "
                 "mon_up is the monitor's shape group "
                 "(GDN out_proj, attention proj and eh_proj share one shape; MTP parts share the main layers' shapes).\n")
    lines.append("| kind | time | bin | " + " | ".join(cols2) + " |")
    lines.append("|---|---|---|" + "---|" * len(cols2))
    for kind in kinds:
        for label, _ in pts:
            acc, steps, mon = per_point[label]
            met = metrics(acc, kind)
            shape = SHAPE_OF.get(kind[4:] if kind.startswith("mtp_") else kind)
            for b in DEEP:
                if b not in met:
                    continue
                m = met[b]
                u, d = mon.get((shape, b), (0.0, 0.0)) if shape else (0.0, 0.0)
                m["mon_up"] = ratio(u, d)
                t2.append(dict(kind=kind, time=label, bin=BINS[b], **m))
                lines.append(f"| {kind} | {label} | {BINS[b]} | " +
                             " | ".join(fmt(m[c] * 1e6 if c in e6 else m[c]) for c in cols2) + " |")
    # compact pivot of the edge bin 25-50%
    lines.append("\n### Edge bin 25–50%: rho_m · rho_r (= 2 sqrt SNR_x) · ov5 · up_next per kind and time\n")
    lines.append("| kind | " + " | ".join(l for l, _ in pts) + " |")
    lines.append("|---|" + "---|" * len(pts))
    for kind in ["all"] + kinds:
        cells = []
        for label, _ in pts:
            m = metrics(per_point[label][0], kind).get(6)
            cells.append("–" if m is None else
                         f"{fmt(m['rho_m'], '.1f')} · {fmt(m['rho_r'], '.1f')} · {fmt(m['ov5'], '.2f')} · "
                         f"{fmt(m['up_next'], '.3f')}")
        lines.append(f"| {kind} | " + " | ".join(cells) + " |")
    for name, rows in (("table1_bins.csv", t1), ("table2_kinds.csv", t2)):
        if rows:
            with open(os.path.join(args.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                for r in rows:
                    w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
