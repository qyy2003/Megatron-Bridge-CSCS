"""Joined ping-pong front over consecutive training segments (e.g. 35B-A3B steps 1-500 and 501-1000),
whole model and two kinds: dense (every shape group except the MoE expert ones: attention, GDN,
router, shared-expert gate, eh_proj) and routed experts (MoE expert fc1 / fc2; the shared expert has
the same shapes and is counted with them, 1 of 257 matrices per layer). Standard library only.

    python3.11 join_segments.py --model 35b-a3b \
        --seg <run 1-500>/logs/spectral_adapt:logs/<job log 1-500> \
        --seg <run 501-1000>/logs/spectral_adapt:logs/<job log 501-1000> \
        --ends 25:1000:25 --width 24 --csv <out>/joined_windows.csv > <out>/joined.md

Windows of --width line steps end at each of --ends (first:last:step); a window must lie inside one
segment (the first line step of a later segment is unscored: its monitor starts afresh). Sums,
uphill share, r, after / before (in-sample) and the two fronts as in pingpong_front.py (imported).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pingpong_front as pf  # noqa: E402

EXPERT_KINDS = ("MoE expert fc1 (+ shared)", "MoE expert fc2 (+ shared)")
TOP = 4  # rank 1, to 1%, 1-2%, 2-5%: the top 5 %


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(pf.KINDS))
    ap.add_argument("--seg", action="append", required=True, help="LOG_DIR:JOB_LOG, in step order")
    ap.add_argument("--ends", default="25:1000:25")
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    first, last_end, inc = (int(x) for x in a.ends.split(":"))
    segs = []
    for item in a.seg:
        log_dir, job = item.split(":", 1)
        per, groups, _, _, _ = pf.read_logs(log_dir)
        steps = {s for s, _, _ in per}
        lr, loss = pf.read_joblogs([job])
        segs.append((per, groups, steps, lr, loss, min(steps), max(steps)))
    rows, lines = [], []
    sel_names = ("all", "dense", "experts")
    for name in sel_names:
        lines.append(f"\n### {name}\n")
        lines.append("| window | LR | loss | " + " | ".join(pf.BINS) + " | front<0 | front≥0.9 | r top 4 bins | after/before top 4 |")
        lines.append("|---|---:|---:|" + "---:|" * len(pf.BINS) + "---:|---:|---|---|")
        for end in range(first, last_end + 1, inc):
            lo, hi = end - a.width + 1, end
            seg = next((s for s in segs if s[5] <= lo and hi <= s[6]), None)
            if seg is None:
                continue
            per, groups, steps, lr, loss, s0, _ = seg
            if lo == s0 and s0 > 1:  # first line of a continuation is unscored
                lo += 1
            kinds = {g: pf.kind_of(a.model, g) for g in groups}
            gsel = [g for g in groups if name == "all" or (kinds[g] in EXPERT_KINDS) == (name == "experts")]
            st = pf.window_stats(per, steps, gsel, lo, hi)
            fneg, fhop = pf.fronts(st)
            wl = [loss[s] for s in range(lo, hi + 1) if s in loss]
            lr_c = lr.get(hi)
            for b, x in enumerate(st):
                rows.append([name, lo, hi, f"{lr_c:.4e}" if lr_c else "", f"{sum(wl) / len(wl):.4f}" if wl else "", b, pf.BINS[b],
                             int(x["dirs_after"]), pf.fmt(x["uphill"], ".4f"), pf.fmt(x["r"], "+.4f"),
                             pf.fmt(x["after_over_before_in"], "+.4f"), f"{fneg:.4f}", f"{fhop:.4f}"])
            lines.append(f"| {lo}–{hi} | {lr_c:.2e} | {sum(wl) / len(wl):.3f} | "
                         + " | ".join(pf.fmt(x["uphill"], ".2f") for x in st)
                         + f" | {pf.edge_str(fneg)} | {pf.edge_str(fhop)} | "
                         + " ".join(pf.fmt(x["r"], "+.2f") for x in st[:TOP]) + " | "
                         + " ".join(pf.fmt(x["after_over_before_in"], "+.2f") for x in st[:TOP]) + " |")
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sel", "first", "last", "lr_at_last", "lm_loss", "bin", "name", "dirs_after", "uphill", "r",
                    "after_over_before_in", "front_neg", "front_hop"])
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
