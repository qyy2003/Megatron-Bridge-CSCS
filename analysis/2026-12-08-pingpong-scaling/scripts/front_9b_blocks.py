"""9B ping-pong front over joined segments (steps 1-500 + 501-1,000), per 100-step block, per kind of
matrix and per pipeline stage. Standard library only.

    python3.11 front_9b_blocks.py --seg <run 1-500>/logs/spectral_adapt:logs/<job log 1-500> \
        --seg <run 501-1000>/logs/spectral_adapt:logs/<job log 501-1000> \
        --stage1 8-15 --ends 20:1000:20 --width 20 --blocks 1:1000:100 \
        --csv <out>/joined_windows.csv > <out>/front_blocks.md

Windows of --width line steps (a multiple of K = 4) end at each of --ends and lie inside one segment.
Selections: all, stage 0, stage 1, each kind of matrix, each kind x stage. Per window and bin as in
pingpong_front.py (imported): uphill share, r, after / before (in-sample), front >= 0.9 (deepest bin
down to which every bin has uphill >= 0.9). Per block: the front of the block's pooled counts, the
deepest / shallowest window front, uphill per bin pooled over the block, rank-1 after/before. Fix
boundary: per bin, uphill in the 40 line steps before / after the segment boundary, stage 1 minus
stage 0 (difference in differences; the grad-sync fix starts at the second segment).
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pingpong_front as pf  # noqa: E402

MODEL = "9b"


def rank_set(spec):
    lo, hi = (int(x) for x in spec.split("-"))
    return set(range(lo, hi + 1))


def fname(f):
    return "rank 1" if 0 < f < 0.01 else pf.edge_str(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seg", action="append", required=True, help="LOG_DIR:JOB_LOG, in step order")
    ap.add_argument("--stage1", default="8-15", help="rank files of pipeline stage 1 (the rest: stage 0)")
    ap.add_argument("--ends", default="20:1000:20")
    ap.add_argument("--width", type=int, default=20)
    ap.add_argument("--blocks", default="1:1000:100")
    ap.add_argument("--boundary-width", type=int, default=40)
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    st1 = rank_set(a.stage1)
    segs = []
    for item in a.seg:
        log_dir, job = item.split(":", 1)
        _, _, nfiles, _, _ = pf.read_logs(log_dir)
        allr = set(range(nfiles))
        data = {}
        for stage, ranks in (("all", None), ("stage 0", allr - st1), ("stage 1", st1)):
            per, groups, _, _, _ = pf.read_logs(log_dir, ranks=ranks)
            data[stage] = (per, groups)
        # layout check: eh_proj (MTP, last stage) only in the stage-1 rank files
        eh = [g for g in data["stage 0"][1] if pf.kind_of(MODEL, g) == "eh_proj"]
        assert not eh and any(pf.kind_of(MODEL, g) == "eh_proj" for g in data["stage 1"][1]), f"stage layout? {log_dir}"
        steps = {s for s, _, _ in data["all"][0]}
        lr, loss = pf.read_joblogs([job])
        segs.append((data, steps, lr, loss, min(steps), max(steps)))

    kinds = sorted({pf.kind_of(MODEL, g) for s in segs for g in s[0]["all"][1]})
    sels = [("all", "all", None), ("stage 0", "stage 0", None), ("stage 1", "stage 1", None)]
    sels += [(k, "all", k) for k in kinds]
    sels += [(f"{k} | s{st[-1]}", st, k) for k in kinds for st in ("stage 0", "stage 1")]

    def stats(seg, stage, kind, lo, hi):
        data, steps = seg[0], seg[1]
        per, groups = data[stage]
        gsel = [g for g in groups if kind is None or pf.kind_of(MODEL, g) == kind]
        if not gsel:
            return None
        return pf.window_stats(per, steps, gsel, lo, hi)

    def seg_of(lo, hi):
        return next((s for s in segs if s[4] <= lo and hi <= s[5]), None)

    first, last_end, inc = (int(x) for x in a.ends.split(":"))
    win = {}  # (sel, end) -> (lo, hi, stats, fhop, loss)
    rows = []
    for name, stage, kind in sels:
        for end in range(first, last_end + 1, inc):
            lo, hi = end - a.width + 1, end
            seg = seg_of(lo, hi)
            if seg is None:
                continue
            st = stats(seg, stage, kind, lo, hi)
            if st is None:
                continue
            _, fhop = pf.fronts(st)
            wl = [seg[3][s] for s in range(lo, hi + 1) if s in seg[3]]
            ml = sum(wl) / len(wl) if wl else float("nan")
            win[name, end] = (lo, hi, st, fhop, ml)
            for b, x in enumerate(st):
                rows.append([name, lo, hi, f"{ml:.4f}", b, pf.BINS[b], int(x["dirs_after"]), pf.fmt(x["uphill"], ".4f"),
                             pf.fmt(x["r"], "+.4f"), pf.fmt(x["after_over_before_in"], "+.4f"), f"{fhop:.4f}"])
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sel", "first", "last", "lm_loss", "bin", "name", "dirs_after", "uphill", "r",
                    "after_over_before_in", "front_hop"])
        w.writerows(rows)

    b0, b1, bs = (int(x) for x in a.blocks.split(":"))
    blocks = [(lo, min(lo + bs - 1, b1)) for lo in range(b0, b1 + 1, bs)]
    print(f"## Per {bs}-step block: windows of {a.width} line steps ending every {inc}\n")
    print("pooled = the block's counts summed (a multiple of K = 4 steps); front ≥ 0.9 = deepest bin down to "
          "which every bin has uphill ≥ 0.9; windows = deepest / shallowest of the block's window fronts; "
          "uphill per bin pooled over the block; a/b = rank-1 after/before (in-sample).\n")
    for name, stage, kind in sels:
        if not any((name, e) in win for e in range(first, last_end + 1, inc)):
            continue
        print(f"\n### {name}\n")
        print("| block | loss | front pooled | windows | " + " | ".join(pf.BINS) + " | a/b r1 |")
        print("|---|---:|---|---|" + "---:|" * len(pf.BINS) + "---:|")
        for lo, hi in blocks:
            seg = seg_of(lo, hi)
            if seg is None:
                continue
            st = stats(seg, stage, kind, lo, hi)
            _, fp = pf.fronts(st)
            fw = [win[name, e][3] for e in range(first, last_end + 1, inc) if lo <= e <= hi and (name, e) in win]
            ls = [seg[3][s] for s in range(lo, hi + 1) if s in seg[3]]
            print(f"| {lo}–{hi} | {sum(ls) / len(ls):.3f} | {fname(fp)} | {fname(max(fw))} / {fname(min(fw))} | "
                  + " | ".join(pf.fmt(x["uphill"], ".2f") for x in st) + f" | {pf.fmt(st[0]['after_over_before_in'], '+.2f')} |")

    # fix boundary: difference in differences across the start of each later segment
    bw = a.boundary_width
    for seg in segs[1:]:
        s0 = seg[4]
        prev = seg_of(s0 - bw, s0 - 1)
        if prev is None:
            continue
        print(f"\n## Boundary at line step {s0}: uphill {s0 - bw}–{s0 - 1} → {s0}–{s0 + bw - 1}, "
              "stage 1 minus stage 0 (Δ = after − before)\n")
        print("| selection | " + " | ".join(pf.BINS) + " |")
        print("|---|" + "---:|" * len(pf.BINS))
        for kind in [None] + kinds:
            d = {}
            for stage in ("stage 0", "stage 1"):
                x0 = stats(prev, stage, kind, s0 - bw, s0 - 1)
                x1 = stats(seg, stage, kind, s0, s0 + bw - 1)
                if x0 is None or x1 is None:
                    break
                d[stage] = (x0, x1)
            if len(d) < 2:
                continue
            lab = kind or "all"
            for stage in ("stage 0", "stage 1"):
                x0, x1 = d[stage]
                print(f"| {lab} {stage}: before → after | " + " | ".join(
                    f"{pf.fmt(p['uphill'], '.2f')}→{pf.fmt(q['uphill'], '.2f')}" for p, q in zip(x0, x1)) + " |")
            print(f"| **{lab} Δs1 − Δs0** | " + " | ".join(
                pf.fmt((d['stage 1'][1][b]['uphill'] - d['stage 1'][0][b]['uphill'])
                       - (d['stage 0'][1][b]['uphill'] - d['stage 0'][0][b]['uphill']), "+.3f")
                for b in range(len(pf.BINS))) + " |")


if __name__ == "__main__":
    main()
