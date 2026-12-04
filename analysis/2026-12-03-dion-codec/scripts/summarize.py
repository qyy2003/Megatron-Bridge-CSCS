"""Tables from trace_codec.py's output (standard library only; runs on the login node).

    python3.11 summarize.py <dir with steps.jsonl, quant.jsonl> [<data dir for the CSVs>]

Everything is relative to the SUMMED factor (what the optimizer uses); see trace_codec.py.
A segment is a stretch of a trace window without an averaging of the momenta: the window from
step 225 is split at the averaging before step 251.

Prints and writes:
  drift.csv        per step: drift and cancellation under the run's rule, the local error feedback
                   and the consensus rule; today's bf16 error of the summed factor
  predictors.csv   per segment and module: energy left by every predictor, as a share of the summed
                   factor's energy (rs; "raw" = nothing predicted = gain^2)
  rate.csv         per segment, target and coding: bits per value and error at the steps
                   delta = 1/128 (about today's accuracy), 1/16, 1/4, 1 of each column of the summed factor
  layer_rate.csv   per segment: bits per value of a whole exchange (P and R weighted by their sizes),
                   mean over the traced matrices, and the ratio to today's 16 bits
  layer_rate_full.csv   the same for every step size, with the rms error of the summed factors
"""
import collections
import csv
import json
import math
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
MODULE = {(7168, 1024): "MLP fc1", (1024, 3584): "MLP fc2", (8224, 1024): "GDN in_proj",
          (5120, 1024): "attn QKV+gate", (1024, 2048): "out proj"}
P_KEYS = ("raw", "prev", "prev_rot", "prev_full", "prev_ar1", "key_prev", "floor", "cons_raw", "cons_prev_full")
R_KEYS = ("raw", "prev_rot", "cur", "cur_prev", "key_cur_prev", "floor", "cons_raw", "cons_cur_prev")
POINTS = (("1/128", "d0.0078125"), ("1/16", "d0.0625"), ("1/4", "d0.25"), ("1", "d1"))
# codings of one exchange: label -> (target for P, target for R)
CODECS = (("direct (no prediction)", "run/P_raw", "run/R_raw"),
          ("last frame", "run/P_prev", "run/R_cur"),
          ("last frame, 2nd order", "run/P_ar1", "run/R_cur"),
          ("last frame + key frame", "run/P_key", "run/R_key"),
          ("consensus, direct", "cons/P_raw", "cons/R_raw"),
          ("consensus, last frame", "cons/P_prev", "cons/R_cur"))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def module(row):
    return MODULE.get(tuple(row["shape"]), "x".join(map(str, row["shape"])))


steps = [json.loads(line) for line in open(SRC / "steps.jsonl")]
quant = [json.loads(line) for line in open(SRC / "quant.jsonl")]

# segments: (window's first step, part); a new part starts at an averaging
avg_steps = collections.defaultdict(set)
for r in steps:
    if r["averaged"]:
        avg_steps[r["first"]].add(r["step"])


def segment(r):
    cuts = sorted(avg_steps.get(r["first"], ()))
    part = sum(1 for c in cuts if r["step"] >= c)
    return (r["first"], part)


def seg_name(seg):
    first, part = seg
    cuts = sorted(avg_steps.get(first, ()))
    if not cuts:
        return f"steps {first}+"
    return f"steps {first}+ (before the averaging at {cuts[0] - 1})" if part == 0 else f"steps {cuts[part - 1]}+ (after the averaging)"


segments = sorted({segment(r) for r in steps})
print(f"{len(steps)} matrix-steps, {len(quant)} coding rows; segments: {[seg_name(s) for s in segments]}")
print(f"matrices: {sorted({(module(r), r['peer'], r['pos']) for r in steps})}")
print(f"replay error (max): P {max(r['replay_err_p'] for r in steps):.1e}, R {max(r['replay_err_r'] for r in steps):.1e};"
      f" consensus replay: summed P vs the run's {max(r['cons_sum_err_p'] for r in steps):.1e}")

drift_rows, pred_rows, rate_rows, layer_rows, full_rows = [], [], [], [], []

print("\n== Drift of the local momenta, cancellation, today's rounding (mean over the traced matrices) ==")
print("step  since-avg  |M0-M1|/|M0+M1|  cancel p / r / b       gain p / r     bf16 error of the summed P / R (as received)"
      "  | local EF: cancel p / r / b | consensus: drift, cancel p / r / b, gain p / r")
for first in sorted({r["first"] for r in steps}):
    rows_w = [r for r in steps if r["first"] == first]
    all_steps = sorted({r["step"] for r in rows_w})
    for st in all_steps:
        rs = [r for r in rows_w if r["step"] == st]
        rec = {"window_first": first, "step": st, "since_average_or_window_start": rs[0]["key_age"],
               "averaged": max(r["averaged"] for r in rs),
               **{k: mean(r.get(k) for r in rs) for k in (
                   "drift_m", "cancel_p", "cancel_r", "cancel_b", "gain_p", "gain_r", "bf16_err_p", "bf16_err_r",
                   "recv_err_p", "recv_err_r", "served", "kurt_p", "kurt_r", "alt_cancel_p", "alt_cancel_r",
                   "alt_cancel_b", "cons_drift_m", "cons_cancel_p", "cons_cancel_r", "cons_cancel_b", "cons_gain_p",
                   "cons_gain_r")}}
        drift_rows.append(rec)
        if st in (all_steps[0], all_steps[-1]) or (st - all_steps[0]) % 10 == 0 or rec["averaged"]:
            print(f"{st:4d} {rec['since_average_or_window_start']:5d}{'*' if rec['averaged'] else ' '}     {rec['drift_m']:.3f}"
                  f"            {rec['cancel_p']:.3f} / {rec['cancel_r']:.3f} / {rec['cancel_b']:.3f}"
                  f"   {rec['gain_p']:.3f} / {rec['gain_r']:.3f}"
                  f"   {rec['bf16_err_p']:.2e} / {rec['bf16_err_r']:.2e} ({rec['recv_err_p']:.2e} / {rec['recv_err_r']:.2e})"
                  f"  | {rec['alt_cancel_p']:.3f} / {rec['alt_cancel_r']:.3f} / {rec['alt_cancel_b']:.3f}"
                  f" | {rec['cons_drift_m']:.3f}, {rec['cons_cancel_p']:.3f} / {rec['cons_cancel_r']:.3f} / {rec['cons_cancel_b']:.3f},"
                  f" {rec['cons_gain_p']:.3f} / {rec['cons_gain_r']:.3f}")
print("  (* = the run averaged the momenta before this step)")

print("\n== Energy left by each predictor, as a share of the SUMMED factor's energy (both instances together) ==")
print("   raw = nothing predicted (= gain^2); floor = this step's own gradients; cons_* = under the consensus rule")
for seg in segments:
    # steps with a previous frame and without the averaging step itself (its last frame is the mean)
    rows_s = [r for r in steps if segment(r) == seg and "prev_full" in r["rs_p"] and not r["averaged"]]
    if not rows_s:
        continue
    print(f"\n{seg_name(seg)}: {len({r['step'] for r in rows_s})} steps")
    for name, keys, field in (("P = B_i Q", P_KEYS, "rs_p"), ("R = B_i^T P", R_KEYS, "rs_r")):
        print(f"  {name:13s} " + " ".join(f"{k:>14s}" for k in keys))
        groups = collections.defaultdict(list)
        for r in rows_s:
            groups[module(r)].append(r)
            groups["all"].append(r)
        for mod in sorted(groups, key=lambda m: (m != "all", m)):
            vals = {k: mean(r[field].get(k) for r in groups[mod]) for k in keys}
            print(f"  {mod:13s} " + " ".join(f"{vals[k]:14.4f}" for k in keys))
            pred_rows.append({"segment": seg_name(seg), "factor": field[-1].upper(), "module": mod, **vals})
    cols_p = [mean(r["rho_p_cols"][i] for r in rows_s if "rho_p_cols" in r) for i in range(3)]
    cols_r = [mean(r["rho_r_cols"][i] for r in rows_s if "rho_r_cols" in r) for i in range(3)]
    print(f"  by column energy (top 10% / next 40% / bottom 50% of the columns), share of the own factor left:"
          f" P last frame {cols_p[0]:.3f} / {cols_p[1]:.3f} / {cols_p[2]:.3f};  R {cols_r[0]:.3f} / {cols_r[1]:.3f} / {cols_r[2]:.3f}")
    print(f"  excess kurtosis of the column-normalized entries: P {mean(r['kurt_p'] for r in rows_s):.1f}, R {mean(r['kurt_r'] for r in rows_s):.1f};"
          f" residuals P {mean(r.get('kurt_p_res') for r in rows_s):.1f}, R {mean(r.get('kurt_r_res') for r in rows_s):.1f};"
          f"  second-order gain (oracle) {mean(r.get('ar_alpha') for r in rows_s):.2f}")
    ages = sorted({r["key_age"] for r in rows_s})
    pick = [a for a in ages if a in (1, 2, 5, 10, 20, 30, 40, 49)]
    print("  with a key frame, by its age (P key_prev vs prev_full | R key_cur_prev vs cur_prev):  " + "  ".join(
        f"{a}: {mean(r['rs_p']['key_prev'] for r in rows_s if r['key_age'] == a):.3f} vs {mean(r['rs_p']['prev_full'] for r in rows_s if r['key_age'] == a):.3f}"
        f" | {mean(r['rs_r']['key_cur_prev'] for r in rows_s if r['key_age'] == a):.4f} vs {mean(r['rs_r']['cur_prev'] for r in rows_s if r['key_age'] == a):.4f}"
        for a in pick))

# ---------------------------------------------------------------- bits
qseg = collections.defaultdict(list)
for r in quant:
    qseg[segment(r)].append(r)

print("\n== Bits per value, entropy-coded, steps of delta x the column rms of the summed factor / sqrt(N) ==")
print("   (the summed factor then has an rms error of delta / sqrt(12) of every column: 0.23% / 1.8% / 7.2% / 29%;"
      " today: 16 bits, error 0.23% as received)")
for seg in segments:
    rows_s = [r for r in qseg.get(seg, []) if r["key_age"] > 0 or True]
    targets = sorted({r["target"] for r in rows_s})
    if not rows_s:
        continue
    print(f"\n{seg_name(seg)}")
    print("  target        " + "   ".join(f"delta {lab:>5s}: bits (error)" for lab, _ in POINTS))
    table = {}
    for tg in targets:
        cells = []
        for lab, dkey in POINTS:
            rs = [r for r in rows_s if r["target"] == tg and r["scheme"] == f"entropy/sumcol/{dkey}"]
            if rs:
                bits, err = mean(r["bits"] for r in rs), mean(r["err"] for r in rs) ** 0.5
                table[(tg, lab)] = (bits, err)
                cells.append(f"{bits:6.2f} ({err:.1e})")
                rate_rows.append({"segment": seg_name(seg), "target": tg, "coding": "entropy/sumcol", "delta": lab,
                                  "bits": round(bits, 3), "rms_error_of_summed_factor": float(f"{err:.4g}")})
            else:
                cells.append("     -          ")
        print(f"  {tg:13s} " + "         ".join(cells))
    # a whole exchange: P has m r values, R has n r
    print("  whole exchange (P and R by their sizes), bits per value and ratio to 16, mean over the traced matrices:")
    mats = sorted({(r["peer"], r["matrix"], tuple(r["shape"])) for r in rows_s})
    for label, tp, tr in CODECS:
        cells = []
        for lab, dkey in POINTS:
            per = []
            for peer, j, (m, n) in mats:
                bp = [r["bits"] for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tp and r["scheme"] == f"entropy/sumcol/{dkey}"]
                br = [r["bits"] for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tr and r["scheme"] == f"entropy/sumcol/{dkey}"]
                if bp and br:
                    per.append((m * mean(bp) + n * mean(br)) / (m + n))
            if per:
                b = mean(per)
                cells.append(f"{b:5.2f} ({16 / b:5.1f}x)")
                layer_rows.append({"segment": seg_name(seg), "coding": label, "delta": lab, "bits_per_value": round(b, 3),
                                   "ratio_to_16_bits": round(16 / b, 2)})
            else:
                cells.append("      -       ")
        print(f"    {label:26s} " + "   ".join(f"delta {lab:>5s}: {c}" for (lab, _), c in zip(POINTS, cells)))

    deltas = sorted({r["scheme"].rsplit("/d", 1)[1] for r in rows_s if r["scheme"].startswith("entropy/sumcol/")}, key=float)
    for label, tp, tr in CODECS:
        for dk in deltas:
            per_b, per_e = [], []
            for peer, j, (m, n) in mats:
                rp = [r for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tp and r["scheme"] == f"entropy/sumcol/d{dk}"]
                rr = [r for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tr and r["scheme"] == f"entropy/sumcol/d{dk}"]
                if rp and rr:
                    per_b.append((m * mean(r["bits"] for r in rp) + n * mean(r["bits"] for r in rr)) / (m + n))
                    per_e.append((m * mean(r["err"] for r in rp) + n * mean(r["err"] for r in rr)) / (m + n))
            if per_b:
                full_rows.append({"segment": seg_name(seg), "coding": label, "delta": float(dk),
                                  "bits_per_value": round(mean(per_b), 4),
                                  "rms_error_of_summed_factors": float(f"{mean(per_e) ** 0.5:.4g}")})

    # B Q at delta 1/4 and B^T P at delta 1: the training runs show the loss tolerates this split
    print("  split precision, P at delta 1/4 (7.2%) and R at delta 1 (<= 29%): bits per value of a whole exchange, ratio to 16")
    for label, tp, tr in CODECS:
        per = []
        for peer, j, (m, n) in mats:
            bp = [r["bits"] for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tp and r["scheme"] == "entropy/sumcol/d0.25"]
            br = [r["bits"] for r in rows_s if (r["peer"], r["matrix"]) == (peer, j) and r["target"] == tr and r["scheme"] == "entropy/sumcol/d1"]
            if bp and br:
                per.append((m * mean(bp) + n * mean(br)) / (m + n))
        if per:
            print(f"    {label:26s} {mean(per):5.2f} ({16 / mean(per):5.1f}x)")
            layer_rows.append({"segment": seg_name(seg), "coding": label, "delta": "P 1/4, R 1",
                               "bits_per_value": round(mean(per), 3), "ratio_to_16_bits": round(16 / mean(per), 2)})

    # the other codings at one error level: bits for the error of sumcol at delta 1/16
    def curve(tg, family):
        pts = collections.defaultdict(list)
        for r in rows_s:
            if r["target"] != tg:
                continue
            sch = r["scheme"]
            if sch.startswith("entropy/") and sch.rsplit("/", 1)[0] == family:
                pts[sch].append(r)
            elif sch == family:
                pts[r["bits"]].append(r)
        return sorted((mean(x["bits"] for x in rs), mean(x["err"] for x in rs) ** 0.5,
                       mean(x["worst_col"] for x in rs) ** 0.5, mean(x["median_col"] for x in rs) ** 0.5) for rs in pts.values())

    def at_error(pts, level):
        pts = sorted(pts, key=lambda p: p[1])
        for a, b in zip(pts, pts[1:]):
            if a[1] <= level <= b[1] and b[1] > a[1]:
                t = (math.log(level) - math.log(a[1])) / (math.log(b[1]) - math.log(a[1]))
                return tuple(a[i] + t * (b[i] - a[i]) for i in (0, 2, 3))
        return None

    level = (1 / 16) / 12 ** 0.5
    print(f"  other codings at the same total error ({level:.1%} of the summed factor): bits, worst column's error, median column's error")
    for tg in ("run/P_raw", "run/P_prev", "run/R_raw", "run/R_cur"):
        cells = []
        for family in ("entropy/sumcol", "entropy/column", "entropy/matrix", "uniform/column", "uniform/rowcol"):
            got = at_error(curve(tg, family), level)
            if got:
                cells.append(f"{family.replace('entropy/', 'ent/').replace('uniform/', 'fixed/')} {got[0]:.2f} ({got[1]:.1%}, {got[2]:.1%})")
                rate_rows.append({"segment": seg_name(seg), "target": tg, "coding": family, "delta": "error of 1/16",
                                  "bits": round(got[0], 3), "rms_error_of_summed_factor": float(f"{level:.4g}"),
                                  "worst_column_error": float(f"{got[1]:.4g}"), "median_column_error": float(f"{got[2]:.4g}")})
        print(f"    {tg:11s} " + " | ".join(cells))
    bf = [r for r in rows_s if r["scheme"] == "bf16" and r["target"] in ("run/P_raw", "run/R_raw", "cons/P_raw", "cons/R_raw")]
    for tg in ("run/P_raw", "run/R_raw", "cons/P_raw", "cons/R_raw"):
        rs = [r for r in bf if r["target"] == tg]
        if rs:
            print(f"    bf16 on {tg}: error {mean(r['err'] for r in rs) ** 0.5:.2e} of the summed factor (before the all-reduce's own rounding)")

if OUT is not None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in (("drift.csv", drift_rows), ("predictors.csv", pred_rows), ("rate.csv", rate_rows),
                       ("layer_rate.csv", layer_rows), ("layer_rate_full.csv", full_rows)):
        if rows:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(OUT / name, "w", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                for r in rows:
                    wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\nwrote {OUT}/drift.csv, predictors.csv, rate.csv, layer_rate.csv")
