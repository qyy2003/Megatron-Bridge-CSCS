"""Compact README tables from data/trace_whole.csv and data/trace_bins.csv (login node, stdlib).

    python3 scripts/readme_tables.py data > data/readme_tables.md
"""
import csv
import os
import sys

WINS = ("6-10", "20-23", "60-83", "84-107", "450-497", "1000-1047", "1900-1947", "2380-2395")
BINS = ("r1", "-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%", "diag", "offdiag")


def num(x):
    try:
        return float(x)
    except ValueError:
        return float("nan")


def cell(x, fmt):
    return "" if x != x else fmt % x


def main(d):
    bins = {(r["window"], r["group"], r["bin"]): r for r in csv.DictReader(open(os.path.join(d, "trace_bins.csv")))}
    whole = {(r["window"], r["group"]): r for r in csv.DictReader(open(os.path.join(d, "trace_whole.csv")))}
    print("#### Whole model (traces)\n")
    print("| window | r | whole lag 1 / 2 / 5 / 10 / 20 | signal lag 1 / 2 / 5 / 10 / 20 | placebo 1 / 2 / 5 | slow share ±2 / ±5 | cos(G,M) / cos(g,M) |")
    print("|---|---|---|---|---|---|---|")
    for w in ("6-10", "20-23", "60-107", "450-497", "1000-1047", "1900-1947", "2380-2395"):
        r = whole.get((w, "all"))
        if not r:
            continue
        f = lambda c, fm="%.2f": cell(num(r.get(c, "")), fm)  # noqa: E731
        print("| %s | %s | %s | %s | %s | %s | %s |" % (
            w, f("r", "%.3f"), " / ".join(f("wl%d" % k) for k in (1, 2, 5, 10, 20)),
            " / ".join(f("sl%d" % k) for k in (1, 2, 5, 10, 20)), " / ".join(f("pl%d" % k) for k in (1, 2, 5)),
            f("slow2") + " / " + f("slow5"), f("cGM") + " / " + f("cgM")))
    for col, title, fmt in (("sig_share", "Share of the signal energy \\|g\\|² along the bin's rank-1 directions u_iv_iᵀ", "%.3f"),
                            ("r", "Noise/signal r per bin", "%.3f"),
                            ("rho_hop", "2/√r (hop-equivalent hη/σ; meaningful where the bin hops)", "%.0f"),
                            ("up", "Uphill share (the monitor's quantity, two-sided)", "%.2f"),
                            ("sl1", "Signal lag-1 cosine", "%.2f"),
                            ("wl1", "Whole (minibatch) lag-1 cosine", "%.2f"),
                            ("sl2", "Signal lag-2 cosine", "%.2f"),
                            ("persist10", "Persistent share X_k/S_0 at lags 9–12 (same-sign signal still there ~10 steps later)", "%.2f"),
                            ("persist18", "Persistent share at lags 17–20", "%.2f"),
                            ("retain2", "Retention S_2/S_0 (signal energy of G_{t+2} along the basis-t directions)", "%.2f"),
                            ("retain10", "Retention S_10/S_0", "%.2f")):
        print("\n#### %s\n" % title)
        print("| window | " + " | ".join(BINS) + " |")
        print("|---" * (len(BINS) + 1) + "|")
        for w in WINS:
            if not any((w, "all", b) in bins for b in BINS):
                continue
            print("| %s | " % w + " | ".join(cell(num(bins[(w, "all", b)].get(col, "")), fmt) if (w, "all", b) in bins else ""
                                          for b in BINS) + " |")
    # per kind, top bin and deep bins at the constant-LR windows
    kinds = ("attn_q", "attn_gate", "attn_k", "attn_v", "attn_proj", "gdn_in", "gdn_out", "fc1", "fc2", "mtp")
    for col, title, fmt in (("r", "r", "%.3f"), ("persist10", "persistent share (lags 9–12)", "%.2f"),
                            ("sl1", "signal lag-1", "%.2f")):
        print("\n#### Per kind: %s in rank 1 / 10–25%% / 50–100%%\n" % title)
        print("| window | " + " | ".join(kinds) + " |")
        print("|---" * (len(kinds) + 1) + "|")
        for w in ("84-107", "450-497", "1000-1047", "1900-1947"):
            cells = []
            for k in kinds:
                v = [num(bins[(w, k, b)].get(col, "")) if (w, k, b) in bins else float("nan") for b in ("r1", "10-25%", "50-100%")]
                cells.append(" / ".join(cell(x, fmt) for x in v))
            print("| %s | " % w + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
