"""Markdown tables of REPORT.md from data/gradstat_steps.csv and data/codec_summary.csv.

    python3 report_tables.py [--data ../data] > ../data/report_tables.md

Standard library only. Every number of the report's tables is printed here, so the report can
be checked against the CSVs.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "data"))
args = ap.parse_args()
DATA = Path(args.data)

PHASES = ((2, 10), (11, 50), (51, 200), (201, 500), (501, 1000), (1001, 1500), (1501, 2000))
KINDS = (
    ("all", "all 101 matrices"),
    ("self_attention.linear_qkv", "attention Q,K,V (6)"),
    ("self_attention.linear_proj", "attention output (6)"),
    ("self_attention.in_proj", "Gated DeltaNet input (18)"),
    ("self_attention.out_proj", "Gated DeltaNet output (18)"),
    ("mlp.linear_fc1", "MLP first layer (24)"),
    ("mlp.linear_fc2", "MLP second layer (24)"),
    ("eh_proj", "MTP input projection (1)"),
    ("mtp_model_layer.self_attention.linear_qkv", "MTP attention Q,K,V (1)"),
    ("mtp_model_layer.self_attention.linear_proj", "MTP attention output (1)"),
    ("mtp_model_layer.mlp.linear_fc1", "MTP MLP first layer (1)"),
    ("mtp_model_layer.mlp.linear_fc2", "MTP MLP second layer (1)"),
)


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


steps = defaultdict(list)
path = DATA / "gradstat_steps.csv"
if path.exists():
    for r in csv.DictReader(open(path)):
        steps[r["group"]].append(r)


def mean(group, key, lo, hi):
    v = [float(r[key]) for r in steps[group] if lo <= int(r["step"]) <= hi and r[key] not in ("", "nan")]
    return sum(v) / len(v) if v else float("nan")


if steps:
    last = max(int(r["step"]) for r in steps["all"])
    phases = [(a, min(b, last)) for a, b in PHASES if a <= last]
    print(f"## Similarity over training (all 101 matrices pooled, means over the steps; run of {last} steps)\n")
    cols = (("cos_ab", "two datacenters, same step"), ("sign_agree", "signs agree"), ("cos_l1", "1 step earlier"),
            ("cos_l2", "2 steps"), ("cos_l4", "4 steps"), ("cos_l8", "8 steps"), ("cos_gm", "momentum"))
    table(["steps"] + [c[1] for c in cols],
          [[f"{a:,}–{b:,}"] + [f"{mean('all', k, a, b):.2f}" for k, _ in cols] for a, b in phases])

    print("## Sizes: persistence of the row and column energies, and how peaked the values are\n")
    cols = (("corr_row", "rows, previous step"), ("corr_col", "columns, previous step"), ("xcorr_row", "rows, other datacenter"),
            ("xcorr_col", "columns, other datacenter"), ("kurt", "excess kurtosis"), ("kurt_rc", "after dividing by row × column scale"),
            ("clip", "clip factor"), ("mm_over_gg", "momentum energy / gradient energy"))
    table(["steps"] + [c[1] for c in cols],
          [[f"{a:,}–{b:,}"] + [f"{mean('all', k, a, b):.3f}" if k in ("mm_over_gg",) else f"{mean('all', k, a, b):.2f}" for k, _ in cols]
           for a, b in phases])

    print("## Bits per value an ideal Gaussian coder would save (energy-based bounds)\n")
    cols = (("bits_l1", "predict from the previous step"), ("bits_momentum", "from the momentum"), ("bits_other_dc", "from the other datacenter"),
            ("bits_ceiling", "ceiling (all that is shared)"), ("gain_rc_prev", "sizes from the previous step's rows × columns"),
            ("gain_elem_ema", "sizes per element, running mean"), ("gain_rc_own", "sizes from own rows × columns (sent)"),
            ("gain_rc_other", "sizes from the other datacenter"))
    table(["steps"] + [c[1] for c in cols],
          [[f"{a:,}–{b:,}"] + [f"{mean('all', k, a, b):.2f}" for k, _ in cols] for a, b in phases])

    lo = min(1001, max(2, last // 2 + 1))
    print(f"## By kind of matrix, steps {lo:,}–{last:,}\n")
    cols = (("cos_ab", "two datacenters"), ("cos_l1", "1 step earlier"), ("cos_l2", "2 steps"), ("cos_l4", "4 steps"), ("cos_l8", "8 steps"))
    table(["kind (matrices)"] + [c[1] for c in cols],
          [[label] + [f"{mean(k, c, lo, last):.2f}" for c, _ in cols] for k, label in KINDS if k in steps])

codec = {}
path = DATA / "codec_summary.csv"
if path.exists():
    for r in csv.DictReader(open(path)):
        if r["group"] == "all":
            codec[(int(r["window"]), r["coder"])] = r
if codec:
    windows = sorted({w for w, _ in codec})
    head = [f"steps {w + 8:,}–{w + 47:,}" for w in windows]

    def bits(coder, w):
        return float(codec[(w, coder)]["bits"]) if (w, coder) in codec else float("nan")

    print("## What each technique saves: bits per value at the same error (step = 1 × rms, error 0.29 × rms of one gradient)\n")
    rows = []
    for label, coder, ref in (
        ("entropy coder, one table per matrix (reference)", "q1+ctx-none", None),
        ("+ sizes from the previous step's row × column energies", "q1+ctx-rc", "q1+ctx-none"),
        ("+ sizes per element, running mean of earlier steps", "q1+ctx-ema", "q1+ctx-none"),
        ("+ sizes from the previous step's 16 × 16 blocks", "q1+ctx-blk", "q1+ctx-none"),
        ("+ sizes from own row × column energies, sent along", "q1+ctx-own", "q1+ctx-none"),
        ("+ sizes from the other datacenter's gradient", "q1+ctx-other", "q1+ctx-none"),
        ("rows × columns, + values predicted from the previous step", "q1+ctx-rc+pred-last", "q1+ctx-rc"),
        ("rows × columns, + values predicted from the momentum", "q1+ctx-rc+pred-mom", "q1+ctx-rc"),
        ("rows × columns, + other datacenter's values known (bound)", "q1+ctx-rc+pred-other", "q1+ctx-rc"),
        ("rows × columns, + largest direction sent as factors", "q1+ctx-rc+top1", "q1+ctx-rc"),
        ("rows × columns, + 4 largest directions sent as factors", "q1+ctx-rc+top4", "q1+ctx-rc"),
        ("rows × columns, + momentum's singular basis", "q1+ctx-rc+t-svd", "q1+ctx-rc"),
        ("rows × columns, + cosine transform", "q1+ctx-rc+t-dct", "q1+ctx-rc"),
    ):
        cells = []
        for w in windows:
            b = bits(coder, w)
            cells.append(f"{b:.2f}" if ref is None else f"{b:.2f} ({b - bits(ref, w):+.2f})")
        rows.append([label] + cells)
    table(["coder"] + head, rows)

    print("## Bits against errors (pooled over the 101 matrices): bits / error of the momentum / error of Muon's update\n")
    rows = []
    for label, coder in (
        ("half of the batch dropped (yardstick, not a coder)", "half"),
        ("entropy coder, step 0.5", "q0.5+ctx-rc"),
        ("entropy coder, step 1", "q1+ctx-rc"),
        ("entropy coder, step 2", "q2+ctx-rc"),
        ("+ error feedback, step 0.5", "q0.5+ctx-rc+ef"),
        ("+ error feedback, step 1", "q1+ctx-rc+ef"),
        ("+ error feedback, step 2", "q2+ctx-rc+ef"),
        ("+ error feedback, step 4", "q4+ctx-rc+ef"),
        ("largest direction as factors + error feedback, step 1", "q1+ctx-rc+top1+ef"),
        ("largest direction as factors + error feedback, step 2", "q2+ctx-rc+top1+ef"),
        ("momentum basis + error feedback, step 1", "q1+ctx-rc+t-svd+ef"),
        ("momentum basis, shaped error, error feedback, step 1", "q1+ctx-rc+t-svd+shape-sv+ef"),
        ("momentum basis, shaped error, error feedback, step 2", "q2+ctx-rc+t-svd+shape-sv+ef"),
        ("momentum basis, shaped error, error feedback, step 4", "q4+ctx-rc+t-svd+shape-sv+ef"),
        ("row × column shaped error, error feedback, step 1", "q1+shape-rc+ef"),
        ("sign, error feedback", "sign+ef"),
        ("2 bits, row × column scaled, error feedback", "fix2rc+ef"),
        ("3 bits, row × column scaled, error feedback", "fix3rc+ef"),
        ("4 bits, row × column scaled, error feedback", "fix4rc+ef"),
        ("4 bits, row × column scaled, no feedback", "fix4rc"),
        ("largest 10% of the values, error feedback", "top0.1+ef"),
        ("rank 1/16, error feedback", "rank0.0625+ef"),
        ("rank 1/4, error feedback", "rank0.25+ef"),
    ):
        cells = []
        for w in windows:
            r = codec.get((w, coder))
            cells.append("–" if r is None else f"{float(r['bits']):.2f} / {float(r['err_M']):.2f} / {float(r['err_O']):.2f}")
        rows.append([label] + cells)
    table(["coder"] + head, rows)

# ---------------------------------------------------------------- structure: largest direction, bands
import glob  # noqa: E402

top = {}
for path in sorted(glob.glob(str(DATA / "top1" / "top1_w*.csv"))):
    for r in csv.DictReader(open(path)):
        top[(int(r["window"]), r["kind"])] = r
if top:
    windows = sorted({w for w, _ in top})
    print("## The largest singular direction of each matrix's gradient (means over the 101 matrices and the window's steps)\n")
    cols = (("e1", "share of the energy"), ("e3", "three largest"), ("c_ab", "cosine of the two datacenters' largest parts"),
            ("c_l1", "against 1 step earlier"), ("c_l2", "2 steps"), ("c_l4", "4 steps"), ("c_l8", "8 steps"),
            ("flip", "share of matrix-steps with sign flip (< −0.5)"), ("rest_ab", "remainder: two datacenters"),
            ("rest_l1", "remainder: 1 step earlier"))
    rows = []
    for w in windows:
        r = top[(w, "all")]
        rows.append([f"{w:,}–{w + 47:,}"] + [f"{float(r[k]):.2f}" for k, _ in cols]
                    + [f"{float(top[(w, 'shared_readers')]['e1']):.2f}", f"{float(top[(w, 'shared_writers')]['e1']):.2f}"])
    table(["steps"] + [c[1] for c in cols] + ["same input direction across the 50 reading matrices (mean abs. cosine of pairs)",
                                              "same output direction across the 51 writing matrices"], rows)

bands = ("top 1%", "1-10%", "10-50%", "50-100%")
sim = {}
for path in sorted(glob.glob(str(DATA / "similarity" / "similarity_w*.csv"))):
    for r in csv.DictReader(open(path)):
        if r["kind"] == "all":
            sim[(int(r["window"]), r["left_band"], r["right_band"])] = r
if sim:
    windows = sorted({k[0] for k in sim})
    print("## By band of the momentum's singular directions (left and right direction from the same band): "
          "share of the gradient's energy / cosine of the two datacenters / cosine with the previous step\n")
    rows = []
    for b in bands:
        rows.append([b] + [f"{float(sim[(w, b, b)]['e_a']):.3f} / {float(sim[(w, b, b)]['cos_ab']):.2f} / {float(sim[(w, b, b)]['cos_l1']):.2f}"
                           for w in windows])
    table(["band"] + [f"steps {w:,}–{w + 47:,}" for w in windows], rows)
