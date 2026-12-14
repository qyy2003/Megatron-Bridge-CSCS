"""Pool the coding bench's per-matrix rows (trace_codec.py) into one table per window.

    python codec_summary.py <dir with codec_w*_p*.csv> [--out <dir>] [--kinds]

Per window and coder (and with --kinds per kind of matrix):
    bits      bits per value sent (bf16 today: 16)
    err_x     rms coding error of one datacenter's gradient, relative to its rms
    err_g     rms error of the decoded mean gradient, relative to the mean's rms
    err_M     rms error of the momentum, relative to its rms
    err_O     rms error of Muon's update, relative to its rms (1.41 = unrelated updates)
Errors are pooled as sqrt(sum of squared errors / sum of squared references) over matrices and
steps. Also prints the range-coder check: bits written for the sampled symbols against the
entropy the bench counts for them.
"""

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

NUM = ("steps", "values", "bits", "eg_num", "eg_den", "em_num", "em_den", "eo_num", "eo_den", "xx", "ex")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory")
    ap.add_argument("--out", default="")
    ap.add_argument("--kinds", action="store_true")
    args = ap.parse_args()
    acc = defaultdict(lambda: defaultdict(float))
    order = []
    checks = []
    matrices = defaultdict(set)
    for path in sorted(glob.glob(os.path.join(args.directory, "codec_w*_p*.csv"))):
        with open(path) as fh:
            for row in csv.DictReader(fh):
                w = int(row["window"])
                matrices[w].add(row["name"])
                groups = ["all"] + ([row["kind"]] if args.kinds else [])
                if row["coder"] not in order:
                    order.append(row["coder"])
                for g in groups:
                    a = acc[(w, g, row["coder"])]
                    for k in NUM:
                        v = float(row[k])
                        if v == v:
                            a[k] += v
                if row.get("rc_written") not in (None, "", "nan"):
                    checks.append((w, row["name"], row["coder"], float(row["rc_written"]), float(row["rc_bound"]), row["rc_ok"]))
    out_rows = []
    lines = []
    for w in sorted({k[0] for k in acc}):
        for g in sorted({k[1] for k in acc if k[0] == w}, key=lambda x: (x != "all", x)):
            lines.append(f"window {w}, {g}" + (f" ({len(matrices[w])} matrices)" if g == "all" else ""))
            lines.append(f"  {'coder':30s} {'bits':>7s} {'err_x':>7s} {'err_g':>7s} {'err_M':>7s} {'err_O':>7s}")
            for coder in order:
                a = acc.get((w, g, coder))
                if not a or not a["values"]:
                    continue
                r = lambda n, d: (a[n] / a[d]) ** 0.5 if a[d] > 0 else float("nan")  # noqa: E731
                vals = [a["bits"] / a["values"], r("ex", "xx"), r("eg_num", "eg_den"), r("em_num", "em_den"), r("eo_num", "eo_den")]
                out_rows.append([w, g, coder] + vals)
                lines.append(f"  {coder:30s} " + " ".join(f"{v:7.3f}" for v in vals))
            lines.append("")
    if checks:
        ratio = [c[3] / c[4] for c in checks if c[4] > 0]
        ok = sum(1 for c in checks if c[5] in ("1", "1.0"))
        lines.append(f"range coder check: {len(checks)} bit streams of up to 200,000 symbols, {ok} decoded exactly; "
                     f"bits written / entropy: min {min(ratio):.5f}, mean {sum(ratio) / len(ratio):.5f}, max {max(ratio):.5f}")
    print("\n".join(lines))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "codec_summary.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["window", "group", "coder", "bits", "err_x", "err_g", "err_M", "err_O"])
            for r in out_rows:
                wr.writerow(r[:3] + [f"{v:.6g}" for v in r[3:]])
        with open(os.path.join(args.out, "codec_summary.txt"), "w") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
