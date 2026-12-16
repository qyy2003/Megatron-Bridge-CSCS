"""Noise/signal ratio, step-to-step consistency and the period-2 flip of AdamW's gradient (ADAMSTAT=1 CSVs).

    python3.11 scripts/adam_consistency.py --dir <run>/logs/adamstat --adam-log <job log> [--out data]

Login node, stdlib only. Input: <dir>/adamstat.csv (one row per step and hidden matrix) and <dir>/steps.csv of
train/adamstat.py (column definitions in README section 1), the job log(s) for the losses, Muon's block table
analysis/2026-12-14-signal-consistency/data/gradstat_blocks.csv (label gbs512 = 5553596; the CSV source of its
gradstat_tables.md) and Muon's job log 5553596.

Estimators (ratios of sums over the scope's matrices and the block's steps, as gradstat_consistency.py; lag terms
only where step t-k was recorded; R = data-parallel ranks, 4):
    N  = sum (qq - gg)/(R - 1)      tr(Sigma)/B, the noise energy of G;  S = sum gg - N = |g|^2;  Q = sum gg
    r = N/S, noise share N/Q, cos(G, g) = sqrt(S/Q)
    whole lag-k  sum gg_lk / sqrt(sum gg_t sum gg_{t-k});  signal lag-k  sum gg_lk / sqrt(sum g2_t sum g2_{t-k})
                 (g2 = gg - N per matrix and step); "halves": the same with g2 = ab (gradstat's estimator)
    cos(G, m) = sum gm / sqrt(sum gg sum mm), cos(g, m) = sum gm / sqrt(sum g2 sum mm) (m = exp_avg before the step)
    river / hill / rest = (sl1 + sl2)/2, (sl2 - sl1)/2, 1 - sl2 (and the same from wl1, wl2 for |G|^2)
    after/before = sum_t gd_prev[t+1] / sum_t gd[t] over the block's steps t (= <G_{t+1}, D_t> / <G_t, D_t>)
    update RMS / lr = sqrt(sum dd/lr^2 / sum numel) (steps with lr > 0); clip = mean clip factor of the block
    rank-1 share = sum s1sq / sum gg;  rank-1 overlap = sum s1sq ov1 / sum s1sq (weighted by step t's sigma_1^2)
    s.e. of signal lag-1 = sd / sqrt(n) of the per-step values (each pooled over the scope's matrices)
    flip = first step >= --flip-from (21, as layer_profiles.py) whose centred 5-step mean of the per-step whole
           lag-1 is < 0, and the first step that starts 10 consecutive such negative means
Outputs in --out: tables.md, blocks.csv (scope x block), steps.csv (scope x step), flip.csv, losses.csv.
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
BLOCKS = ("2-5,6-10,11-20,21-30,31-40,41-50,51-60,61-70,71-80,81-100,101-150,151-200,201-300,301-400,401-500")
KINDS = ("gdn_in", "gdn_out", "fc1", "fc2", "attn_qkv", "attn_proj", "mtp")
LAGS = (1, 2, 4, 8)
NUM = ("gg", "qq", "qg", "aa", "bb", "ab", "ag", "bg", "gg_l1", "gg_l2", "gg_l4", "gg_l8", "mm", "gm", "dd", "gd",
       "gd_prev", "gth", "s1sq", "ov1", "lr", "wd")
MUON_CSV = os.path.join(REPO, "analysis", "2026-12-14-signal-consistency", "data", "gradstat_blocks.csv")
MUON_LOG = os.path.join(REPO, "logs", "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000-5553596.log")
ADAM_LOG = os.path.join(REPO, "logs", "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max500-adamstat-5639391.log")
LOSS_STEPS = (50, 100, 200, 300, 400, 500)
NAN = float("nan")
COLS = ("lr", "r", "share", "cosGg", "wl1", "wl2", "wl4", "wl8", "sl1", "sl2", "sl4", "sl8", "sl1_se", "hl1", "hl2",
        "r_half", "cGm", "cgm", "river", "hill", "rest", "riverG", "hillG", "restG", "after_before", "urms",
        "clip", "s1share", "ov1w", "id")


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return NAN


def fin(x):
    return x == x and abs(x) != math.inf


def div(n, d):
    return n / d if d else NAN


def load(d):
    """data[step][idx] = row (floats + meta); later rows of the same (step, idx) win (a resumed run)."""
    data, meta = defaultdict(dict), {}
    with open(os.path.join(d, "adamstat.csv")) as f:
        for r in csv.DictReader(f):
            t, i = int(r["step"]), int(r["idx"])
            x = {k: fl(r[k]) for k in NUM}
            x["numel"] = int(r["rows"]) * int(r["cols"])
            data[t][i] = x
            meta[i] = {"name": r["name"], "kind": r["kind"], "module": r["module"], "layer": int(r["layer"])}
    steps = {}
    with open(os.path.join(d, "steps.csv")) as f:
        for r in csv.DictReader(f):
            steps[int(r["step"])] = {k: fl(v) for k, v in r.items()}
    return data, meta, steps


def pool(D, ts, sel, R):
    """Estimators of the steps ts and matrices sel (ratio of sums)."""
    a = defaultdict(float)
    for t in ts:
        rows = D.get(t)
        if not rows:
            continue
        nxt = D.get(t + 1, {})
        rt = R.get(t, 4.0)
        for i in sel:
            x = rows.get(i)
            if x is None:
                continue
            gg = x["gg"]
            n = (x["qq"] - gg) / (rt - 1)
            g2 = gg - n
            a["Q"] += gg
            a["N"] += n
            a["S"] += g2
            a["qg"] += x["qg"]
            if fin(x["ab"]):
                a["Sh"] += x["ab"]
                a["Nh"] += (x["aa"] + x["bb"] - 2 * x["ab"]) / 4
            for k in LAGS:
                v, p = x[f"gg_l{k}"], D.get(t - k, {}).get(i)
                if not fin(v) or p is None:
                    continue
                pn = (p["qq"] - p["gg"]) / (R.get(t - k, 4.0) - 1)
                a[f"n{k}"] += v
                a[f"wa{k}"] += gg
                a[f"wb{k}"] += p["gg"]
                a[f"sa{k}"] += g2
                a[f"sb{k}"] += p["gg"] - pn
                a[f"c{k}"] += 1
                if fin(x["ab"]) and fin(p["ab"]):
                    a[f"hn{k}"] += v
                    a[f"ha{k}"] += x["ab"]
                    a[f"hb{k}"] += p["ab"]
            if x["mm"] > 0:
                a["gm"] += x["gm"]
                a["mm"] += x["mm"]
                a["mQ"] += gg
                a["mS"] += g2
            y = nxt.get(i)
            if x["lr"] > 0:
                a["u2"] += x["dd"] / x["lr"] ** 2
                a["un"] += x["numel"]
                if y is not None and fin(y["gd_prev"]):
                    a["after"] += y["gd_prev"]
                    a["before"] += x["gd"]
            if fin(x["s1sq"]):
                a["s1"] += x["s1sq"]
                a["s1Q"] += gg
                if fin(x["ov1"]):
                    a["ovw"] += x["s1sq"] * x["ov1"]
                    a["ovn"] += x["s1sq"]
    o = {"r": div(a["N"], a["S"]) if a["S"] > 0 else NAN, "share": div(a["N"], a["Q"]),
         "cosGg": math.sqrt(a["S"] / a["Q"]) if a["S"] > 0 and a["Q"] > 0 else NAN,
         "r_half": div(a["Nh"], a["Sh"]) if a["Sh"] > 0 else NAN, "id": div(a["qg"], a["Q"]) - 1}
    for k in LAGS:
        c = a[f"c{k}"] > 0
        o[f"wl{k}"] = a[f"n{k}"] / math.sqrt(a[f"wa{k}"] * a[f"wb{k}"]) if c and a[f"wa{k}"] * a[f"wb{k}"] > 0 else NAN
        o[f"sl{k}"] = a[f"n{k}"] / math.sqrt(a[f"sa{k}"] * a[f"sb{k}"]) if c and a[f"sa{k}"] > 0 and a[f"sb{k}"] > 0 else NAN
        o[f"hl{k}"] = a[f"hn{k}"] / math.sqrt(a[f"ha{k}"] * a[f"hb{k}"]) if a[f"ha{k}"] > 0 and a[f"hb{k}"] > 0 else NAN
    o["cGm"] = a["gm"] / math.sqrt(a["mQ"] * a["mm"]) if a["mm"] > 0 and a["mQ"] > 0 else NAN
    o["cgm"] = a["gm"] / math.sqrt(a["mS"] * a["mm"]) if a["mm"] > 0 and a["mS"] > 0 else NAN
    s1, s2, w1, w2 = o["sl1"], o["sl2"], o["wl1"], o["wl2"]
    o.update(river=(s1 + s2) / 2, hill=(s2 - s1) / 2, rest=1 - s2, riverG=(w1 + w2) / 2, hillG=(w2 - w1) / 2,
             restG=1 - w2)
    o["after_before"] = div(a["after"], a["before"])
    o["urms"] = math.sqrt(a["u2"] / a["un"]) if a["un"] > 0 else NAN
    o["s1share"] = div(a["s1"], a["s1Q"])
    o["ov1w"] = div(a["ovw"], a["ovn"])
    return o


def scopes(meta):
    out = [("all", sorted(meta))]
    for k in KINDS:
        sel = sorted(i for i, m in meta.items() if m["kind"] == k)
        if sel:
            out.append((k, sel))
    return out


def layer_scopes(meta):
    out = []
    for L in sorted({m["layer"] for m in meta.values()}):
        sel = sorted(i for i, m in meta.items() if m["layer"] == L)
        mtp = all(meta[i]["kind"] == "mtp" for i in sel)
        out.append((f"layer {L}{' (mtp)' if mtp else ''}", sel))
    return out


def flips(series, start):
    """series: {step: whole lag-1}; centred 5-step mean (edges: shorter windows)."""
    ts = sorted(series)
    sm = {}
    for t in ts:
        w = [series[s] for s in range(t - 2, t + 3) if s in series and fin(series[s])]
        sm[t] = sum(w) / len(w) if w else NAN
    first = next((t for t in ts if t >= start and fin(sm[t]) and sm[t] < 0), None)
    sus = None
    for t in ts:
        if t < start:
            continue
        run = [sm.get(s, NAN) for s in range(t, t + 10)]
        if all(fin(v) and v < 0 for v in run):
            sus = t
            break
    return first, sus, sm


def parse_log(path):
    """{step: (lm loss, mtp_1 loss)}, {step: validation lm loss} from a job log (missing file: empty)."""
    tr, va = {}, {}
    if not path or not os.path.exists(path):
        return tr, va
    it = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.Ee+-]+) \|(?: mtp_1 loss: ([0-9.Ee+-]+) \|)?")
    vl = re.compile(r"validation loss at iteration (\d+) \| lm loss value: ([0-9.Ee+-]+)")
    with open(path, errors="replace") as f:
        for line in f:
            m = it.search(line)
            if m:
                tr[int(m.group(1))] = (fl(m.group(2)), fl(m.group(3)))
                continue
            m = vl.search(line)
            if m:
                va[int(m.group(1))] = fl(m.group(2))
    return tr, va


def muon_blocks(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["label"] == "gbs512":
                out[r["kind"], int(r["first"]), int(r["last"])] = {k: fl(v) for k, v in r.items()}
    return out


def f2(x, d=2):
    return f"{x:.{d}f}" if fin(x) else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", required=True, help="<run>/logs/adamstat")
    ap.add_argument("--adam-log", action="append", default=[], help=f"AdamW job log(s) (default {ADAM_LOG})")
    ap.add_argument("--muon-log", default=MUON_LOG)
    ap.add_argument("--muon-csv", default=MUON_CSV)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "data"))
    ap.add_argument("--blocks", default=BLOCKS)
    ap.add_argument("--per-step", default="30-120", help="first-last steps of the per-step table")
    ap.add_argument("--flip-from", type=int, default=21)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D, meta, info = load(a.dir)
    R = {t: (v.get("ranks") if fin(v.get("ranks", NAN)) else 4.0) for t, v in info.items()}
    allsteps = sorted(D)
    blocks = [tuple(int(x) for x in b.split("-")) for b in a.blocks.split(",")]
    sc = scopes(meta)
    warn = []
    print(f"adamstat: {len(allsteps)} steps ({allsteps[0]}-{allsteps[-1]}), {len(meta)} matrices, kinds "
          f"{ {k: len(s) for k, s in sc[1:]} }", file=sys.stderr)
    missing = [t for t in range(allsteps[0], allsteps[-1] + 1) if len(D.get(t, {})) != len(meta)]
    if missing:
        warn.append(f"steps with missing matrices or not recorded: {missing[:10]}{' ...' if len(missing) > 10 else ''}")

    # per step, per scope (all, kinds, layers)
    lays = layer_scopes(meta)
    per = {}
    for name, sel in sc + lays:
        for t in allsteps:
            per[name, t] = pool(D, [t], sel, R)

    # blocks
    res = []
    for name, sel in sc:
        for b0, b1 in blocks:
            ts = [t for t in range(b0, b1 + 1) if t in D]
            if not ts:
                continue
            o = pool(D, ts, sel, R)
            v = [per[name, t]["sl1"] for t in ts if fin(per[name, t]["sl1"])]
            m = sum(v) / len(v) if v else NAN
            o["sl1_se"] = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else NAN
            o["lr"] = sum(info[t]["lr"] for t in ts if t in info) / max(1, sum(t in info for t in ts))
            cl = [info[t]["clip"] for t in ts if t in info and fin(info[t]["clip"])]
            o["clip"] = sum(cl) / len(cl) if cl else NAN
            if fin(o["id"]) and abs(o["id"]) > 1e-3:
                warn.append(f"identity {o['id']:.1e} in {name} {b0}-{b1}")
            res.append((name, b0, b1, len(ts), o))
    with open(os.path.join(a.out, "blocks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "first", "last", "steps"] + list(COLS))
        for name, b0, b1, n, o in res:
            w.writerow([name, b0, b1, n] + ["%.6g" % o[c] for c in COLS])
    pcols = ("r", "wl1", "wl2", "wl4", "wl8", "sl1", "sl2", "hl1", "cGm", "cgm", "after_before", "urms", "s1share",
             "ov1w")
    with open(os.path.join(a.out, "steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "step", "lr", "loss", "clip"] + list(pcols))
        for name, _ in sc + lays:
            for t in allsteps:
                o = per[name, t]
                s = info.get(t, {})
                w.writerow([name, t, "%.6g" % s.get("lr", NAN), "%.6g" % s.get("loss", NAN),
                            "%.6g" % s.get("clip", NAN)] + ["%.6g" % o[c] for c in pcols])
    fl_rows = []
    for name, _ in sc + lays:
        first, sus, _ = flips({t: per[name, t]["wl1"] for t in allsteps}, a.flip_from)
        fl_rows.append((name, first, sus))
    with open(os.path.join(a.out, "flip.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope", "first_neg_s5_wl1", "sustained10_s5_wl1"])
        for r in fl_rows:
            w.writerow([r[0], r[1] if r[1] is not None else "", r[2] if r[2] is not None else ""])

    # losses
    alog = a.adam_log or [ADAM_LOG]
    atr, ava = {}, {}
    for p in alog:
        t1, v1 = parse_log(p)
        atr.update(t1)
        ava.update(v1)
    mtr, mva = parse_log(a.muon_log)
    with open(os.path.join(a.out, "losses.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "adam_lm", "muon_lm", "adam_mtp", "muon_mtp", "adam_val_lm", "muon_val_lm"])
        for t in sorted(set(LOSS_STEPS) | set(ava) | set(mva)):
            if t > max(LOSS_STEPS):
                continue
            x, y = atr.get(t, (NAN, NAN)), mtr.get(t, (NAN, NAN))
            w.writerow([t, x[0], y[0], x[1], y[1], ava.get(t, NAN), mva.get(t, NAN)])

    # ---------------------------------------------------------------- tables.md
    mu = muon_blocks(a.muon_csv)
    L = []
    w = L.append
    w("# AdamW gradient consistency (ADAMSTAT=1), generated by scripts/adam_consistency.py\n")
    w(f"Input `{a.dir}`: steps {allsteps[0]}–{allsteps[-1]} ({len(allsteps)} recorded), {len(meta)} matrices. "
      f"Muon: `{os.path.relpath(a.muon_csv, REPO)}` (label gbs512 = 5553596) and `{os.path.relpath(a.muon_log, REPO)}`.")
    w("Warnings: " + ("; ".join(warn) if warn else "none") + "\n")
    hdr = ("| steps | n | LR | r | noise share | cos(G,g) | whole lag 1 / 2 / 4 / 8 | signal lag 1 / 2 / 4 / 8 | "
           "s.e. sl1 | halves: signal lag 1 / 2, r | cos(G,m) / cos(g,m) | river / hill / rest (\\|g\\|²) | "
           "river / hill / rest (\\|G\\|²) | after/before | upd RMS / lr | clip | rank-1 share / overlap |")
    sep = "|" + "---|" * (len(re.split(r"(?<!\\)\|", hdr)) - 2)   # escaped \| are not column bars

    def brow(b0, b1, n, o):
        return (f"| {b0}–{b1} | {n} | {o['lr']:.1e} | {f2(o['r'], 3)} | {f2(o['share'])} | {f2(o['cosGg'])} | "
                + " / ".join(f2(o[f'wl{k}']) for k in LAGS) + " | " + " / ".join(f2(o[f'sl{k}']) for k in LAGS)
                + f" | {f2(o['sl1_se'], 3)} | {f2(o['hl1'])} / {f2(o['hl2'])}, {f2(o['r_half'], 3)} | "
                f"{f2(o['cGm'])} / {f2(o['cgm'])} | {f2(o['river'])} / {f2(o['hill'])} / {f2(o['rest'])} | "
                f"{f2(o['riverG'])} / {f2(o['hillG'])} / {f2(o['restG'])} | {f2(o['after_before'])} | "
                f"{f2(o['urms'], 3)} | {f2(o['clip'], 3)} | {f2(o['s1share'], 3)} / {f2(o['ov1w'])} |")

    w("## a. Whole model (all hidden matrices) per block\n")
    w(hdr)
    w(sep)
    for name, b0, b1, n, o in res:
        if name == "all":
            w(brow(b0, b1, n, o))
    w("\n## b. Per kind\n")
    for k, _ in sc[1:]:
        w(f"\n### {k}\n")
        w(hdr)
        w(sep)
        for name, b0, b1, n, o in res:
            if name == k:
                w(brow(b0, b1, n, o))
    p0, p1 = (int(x) for x in a.per_step.split("-"))
    w(f"\n## c. Per step {p0}–{p1}, whole model\n")
    w("| step | LR | loss | r | whole lag 1 | signal lag 1 | whole lag 2 | signal lag 2 | cos(g,m) | after/before |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for t in allsteps:
        if p0 <= t <= p1:
            o, s = per["all", t], info.get(t, {})
            w(f"| {t} | {s.get('lr', NAN):.2e} | {f2(s.get('loss', NAN), 4)} | {f2(o['r'], 3)} | {f2(o['wl1'])} | "
              f"{f2(o['sl1'])} | {f2(o['wl2'])} | {f2(o['sl2'])} | {f2(o['cgm'])} | {f2(o['after_before'])} |")
    w(f"\nFlip: first step ≥ {a.flip_from} whose centred 5-step mean of whole lag-1 is < 0, and the first step "
      "that starts 10 consecutive negative means (– = none in the recorded steps).\n")
    w("| scope | first < 0 | sustained (10 steps) |")
    w("|---|---|---|")
    for name, first, sus in fl_rows:
        w(f"| {name} | {first if first is not None else '–'} | {sus if sus is not None else '–'} |")

    w("\n## d. AdamW vs Muon (5553596), common blocks\n")
    w("Muon from gradstat_blocks.csv: |g|² = ⟨a,b⟩ (two datacenters). AdamW: |g|² = |G|² − N from the 4 ranks "
      "(halves column in a. for the like-for-like estimator).\n")
    for name, _ in sc:
        w(f"\n### {name}\n")
        w("| steps | r A / M | whole lag 1 A / M | whole lag 2 A / M | signal lag 1 A / M | signal lag 2 A / M | "
          "cos(G,m) A / cos(G,M) M | cos(g,m) A / M | river / hill / rest A | river / hill / rest M |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for nm, b0, b1, n, o in res:
            m = mu.get((name, b0, b1))
            if nm != name or m is None:
                continue
            w(f"| {b0}–{b1} | {f2(o['r'], 3)} / {f2(m['r'], 3)} | {f2(o['wl1'])} / {f2(m['wl1'])} | "
              f"{f2(o['wl2'])} / {f2(m['wl2'])} | {f2(o['sl1'])} / {f2(m['sl1'])} | {f2(o['sl2'])} / {f2(m['sl2'])} | "
              f"{f2(o['cGm'])} / {f2(m['cGM'])} | {f2(o['cgm'])} / {f2(m['cgM'])} | {f2(o['river'])} / "
              f"{f2(o['hill'])} / {f2(o['rest'])} | {f2(m['river'])} / {f2(m['hill'])} / {f2(m['rest'])} |")

    w("\n## e. Losses, AdamW vs Muon 5553596\n")
    w("AdamW log(s): " + ", ".join(f"`{os.path.relpath(p, REPO)}`" for p in alog) + "\n")
    w("| step | LM AdamW | LM Muon | Δ (A − M) | MTP AdamW | MTP Muon | Δ (A − M) |")
    w("|---|---|---|---|---|---|---|")
    for t in LOSS_STEPS:
        x, y = atr.get(t, (NAN, NAN)), mtr.get(t, (NAN, NAN))
        w(f"| {t} | {f2(x[0], 4)} | {f2(y[0], 4)} | {f2(x[0] - y[0], 4)} | {f2(x[1], 4)} | {f2(y[1], 4)} | "
          f"{f2(x[1] - y[1], 4)} |")
    w(f"\nValidation LM loss at 500: AdamW {f2(ava.get(500, NAN), 4)}, Muon {f2(mva.get(500, NAN), 4)}, "
      f"Δ {f2(ava.get(500, NAN) - mva.get(500, NAN), 4)}.")
    with open(os.path.join(a.out, "tables.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {a.out}/tables.md, blocks.csv ({len(res)} rows), steps.csv, flip.csv, losses.csv; "
          f"warnings: {len(warn)}", file=sys.stderr)
    for x in warn:
        print("WARNING: " + x, file=sys.stderr)


if __name__ == "__main__":
    main()
