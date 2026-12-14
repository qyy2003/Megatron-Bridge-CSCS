"""Cross-model table of the ping-pong front: 0.8B / 9B / 35B-A3B side by side (standard library only).

    python3.11 cross_model.py --run 0.8B:data/0.8b-500 --run 9B:data/9b --run 35B-A3B:data/35b \
        > data/cross_model.md

Each --run LABEL:DIR names a directory written by pingpong_front.py (front_onset.csv, front_windows.csv;
kind "all" = every Muon matrix). The first run is the reference for the differences (step of the
model minus step of the reference, smoothed onsets). Use runs cut at the same last step
(pingpong_front.py --max-step) so that "holds to the end of the log" means the same in every column.
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables_model import BINS, edge, fnum, table  # noqa: E402

FRONT_CENTRES = (75, 100, 125, 150, 250, 400, 490)
SHARE_CENTRES = (300, 490)


def load(d):
    onset, win, meta = {}, {}, {}
    for row in csv.DictReader(open(os.path.join(d, "front_onset.csv"))):
        if row["kind"] == "all":
            onset[int(row["bin"])] = row
            meta = {"every": row["every"], "width": row["width"], "last": row["last_step"]}
    for row in csv.DictReader(open(os.path.join(d, "front_windows.csv"))):
        if row["kind"] == "all":
            win[int(row["centre"]), int(row["bin"])] = row
    return onset, win, meta


def smoothed(row, key):
    s, f = row[f"onset_{key}"], row[f"first_{key}"]
    if not s:
        return "–"
    return s if s == f else f"{s} ({f})"


def diff(a, b):
    return f"{int(b) - int(a):+d}" if a and b else "–"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="LABEL:DIR (first = reference)")
    a = ap.parse_args()
    runs = []
    for spec in a.run:
        label, d = spec.split(":", 1)
        runs.append((label, *load(d)))
    ref = runs[0][0]
    out = ["Ping-pong front across models, every Muon matrix pooled (kind 'all'). Runs: " + "; ".join(
        f"{lab}: stagger K = {m['every']}, window width {m['width']}, log to step {m['last']}" for lab, _, _, m in runs)
        + ". LR = 6e-7 × step in all three runs (warmup over 500 steps), so a step is also a learning rate.", ""]

    for key, title in (("neg", "after < 0 (sign turn: the step undoes the previous one on that direction)"),
                       ("hop", "uphill share ≥ 0.9 (clean hopping)")):
        out += [f"## Onset step per bin: {title}", "",
                "raw / smoothed (smoothed = first step from which the centred moving value holds to the end of the "
                "log; the first step where it holds in brackets where it differs). Δ = smoothed onset minus "
                f"{ref}'s. Compare the smoothed onsets: with stagger K > 1 a step scores only 1/K of the parts, so "
                "raw onsets (a run of consecutive per-step values) rest on noisier values than at K = 1 and tend to come later.", ""]
        head = ["bin"] + [f"{lab} raw / sm." for lab, *_ in runs] + [f"Δ {lab}" for lab, *_ in runs[1:]]
        rows = []
        for b, name in enumerate(BINS):
            r = [name]
            for _, on, _, _ in runs:
                row = on[b]
                r.append(f"{row[f'raw_{key}'] or '–'} / {smoothed(row, key)}")
            for _, on, _, _ in runs[1:]:
                r.append(diff(runs[0][1][b][f"onset_{key}"], on[b][f"onset_{key}"]))
            rows.append(r)
        out += [table(head, rows), ""]

    out += ["## Fronts per window", "",
            "front<0: deepest rank share down to which every bin has Σ after < 0 over the window; front≥0.9: every "
            "bin uphill share ≥ 0.9. '~': window runs past the log.", ""]
    head = ["centre"] + [f"{lab} front<0" for lab, *_ in runs] + [f"{lab} front≥0.9" for lab, *_ in runs]
    rows = []
    for c in FRONT_CENTRES:
        r = [str(c)]
        for col in ("front_neg", "front_hop"):
            for _, _, win, _ in runs:
                row = win.get((c, 0))
                if row is None:
                    r.append("n/a")
                    continue
                part = "~" if int(row["steps"]) < int(row["width"]) else ""
                r.append(part + edge(row[col]))
        rows.append(r)
    out += [table(head, rows), ""]

    out += ["## Uphill share per bin at the windows centred on " + " and ".join(map(str, SHARE_CENTRES)), "",
            "Σ uphill / Σ dirs_after over the window. The bottom half of the spectrum is the 50-100% bin.", ""]
    head = ["bin"] + [f"{lab} @{c}" for c in SHARE_CENTRES for lab, *_ in runs]
    rows = []
    for b, name in enumerate(BINS):
        r = [name]
        for c in SHARE_CENTRES:
            for _, _, win, _ in runs:
                row = win.get((c, b))
                r.append(fnum(row["uphill"], ".3f") if row else "n/a")
        rows.append(r)
    out += [table(head, rows), ""]
    print("\n".join(out))


if __name__ == "__main__":
    main()
