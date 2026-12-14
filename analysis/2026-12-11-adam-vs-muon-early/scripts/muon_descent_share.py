"""Where Muon's first-order descent comes from, per early window and rank bin (all matrices pooled).

Input: data/front-fine/<model>/front_windows.csv (pingpong_front.py of 2026-12-08-pingpong-scaling run with
24-step windows centred on 12, 24, ..., 144, 200, 300 on the three ppmon runs).
before_in(bin) = sum over the bin's directions of <g_t, Muon update's part along u_i v_i^T> (in-sample slope
before the step: the first-order loss decrease the step buys along those directions, up to -lr).
share_b = before_in(bin) / sum over bins; share_d = dirs(bin) / sum over bins (≈ the bin's share of
Muon's squared step length, since Newton-Schulz gives every direction ~the same length).
-> data/muon_descent_share.md
"""
import csv
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
out = ["# Muon: share of the in-sample first-order descent per rank bin vs share of directions (all matrices)", "",
       "top = rank 1 + to 1% bins. r = sum after / sum |after| (sign of the slope after the step; < 0: beyond the optimum).", ""]
for model in ("0.8b", "9b", "35b"):
    rows = [r for r in csv.DictReader(open(D / "front-fine" / model / "front_windows.csv")) if r["kind"] == "all"]
    wins = sorted({(int(r["first"]), int(r["last"])) for r in rows})
    out += [f"## {model}", "", "| window | LR | loss | b share rank 1 | b share top 1% | dir share top 1% | b per dir: rank 1 / 50-100% "
            "| b share 25-100% | dir share 25-100% | r rank 1 | r to 1% |", "|" + "---|" * 11]
    for w in wins:
        rs = {int(r["bin"]): r for r in rows if (int(r["first"]), int(r["last"])) == w}
        b = {k: float(v["before_in"]) for k, v in rs.items()}
        n = {k: float(v["dirs"]) for k, v in rs.items()}
        B, N = sum(b.values()), sum(n.values())
        top_b, top_n = (b[0] + b[1]) / B, (n[0] + n[1]) / N
        bulk_b, bulk_n = (b[6] + b[7]) / B, (n[6] + n[7]) / N
        ratio = (b[0] / n[0]) / (b[7] / n[7])
        r0 = rs[0]
        out.append(f"| {w[0]}-{w[1]} | {float(r0['lr']):.1e} | {float(r0['lm_loss']):.2f} | {b[0]/B:.3f} | {top_b:.3f} | {top_n:.4f} "
                   f"| {ratio:.0f} | {bulk_b:.2f} | {bulk_n:.2f} | {rs[0]['r']} | {rs[1]['r']} |")
    out.append("")
(D / "muon_descent_share.md").write_text("\n".join(out))
print("\n".join(out))
