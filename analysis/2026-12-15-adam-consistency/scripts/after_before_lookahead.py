"""After/before ratio along the real step from the one-step lookahead (5607974 Muon, 5607975 AdamW).

For a quadratic along the step u: L(theta - alpha lr u) = L0 + alpha fo + alpha^2 so, so the directional
derivative at the end of the step over the one at its start is (fo + 2 so) / fo = 1 - 2 so / |fo| (fo < 0).
Rows: cand "real" (the matrices: scope "all") and "real_all" (all parameters), alpha = 1; A' = batch S+1's first
128 sequences (the batch of the step), B' = batch S+2's (held out).

    python3.11 scripts/after_before_lookahead.py [all.csv]   (stdlib only; default: the 2026-12-11 data)
"""
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "..", "2026-12-11-adam-vs-muon-early", "data", "lookahead", "all.csv")
# the lead's table (README "Existing evidence"), to report differences
LEAD = {10: (0.76, 0.76, 0.76, 0.90, 0.87, 0.90), 25: (0.63, 0.67, 0.78, 1.00, 0.94, 1.03),
        60: (0.06, -0.03, 0.51, 0.20, 0.29, 0.54), 100: (-1.20, -0.89, -0.13, -0.81, -0.50, -0.38)}


def ratio(row, batch):
    fo, so = float(row[f"fo_{batch}"]), float(row[f"so_{batch}"])
    return 1 - 2 * so / abs(fo)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if float(r["alpha"]) != 1.0:
                continue
            opt = "muon" if "muon" in r["run"] else "adam"
            if r["cand"] == "real" and r["scope"] == "all":
                rows[opt, "mat", int(float(r["ckpt_step"]))] = r
            elif r["cand"] == "real_all":
                rows[opt, "allp", int(float(r["ckpt_step"]))] = r
    cols = [("adam", "mat", "B"), ("adam", "mat", "A"), ("adam", "allp", "B"),
            ("muon", "mat", "B"), ("muon", "mat", "A"), ("muon", "allp", "B")]
    print("| S | AdamW, matrices, held-out B' | AdamW, matrices, batch A' | AdamW, all params, B' "
          "| Muon, matrices, B' | Muon, matrices, A' | Muon, all params, B' |")
    print("|---|---|---|---|---|---|---|")
    diffs = []
    for S in sorted({k[2] for k in rows}):
        vals = [ratio(rows[o, s, S], b) for o, s, b in cols]
        print(f"| {S} | " + " | ".join(f"{v:+.2f}" for v in vals) + " |")
        for (o, s, b), v, lead in zip(cols, vals, LEAD.get(S, [None] * 6)):
            if lead is not None and abs(round(v, 2) - lead) > 1e-9:
                diffs.append(f"S={S} {o} {s} {b}': {v:+.4f} (lead {lead:+.2f})")
    print()
    print("differences to the lead's table (after rounding to 2 decimals): " + ("; ".join(diffs) if diffs else "none"))
    print()
    print("unrounded:")
    for S in sorted({k[2] for k in rows}):
        print(f"S={S}: " + ", ".join(f"{o}/{s}/{b}' {ratio(rows[o, s, S], b):+.4f}" for o, s, b in cols))


if __name__ == "__main__":
    main()
