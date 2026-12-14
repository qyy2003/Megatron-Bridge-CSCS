"""Summarise the one-step lookahead jobs 5607974 (Muon) / 5607975 (Adam) -> data/lookahead/.

Python 3 standard library only. Inputs: <run>/logs/lookahead/lookahead.csv and the job logs (training losses).
Outputs: summary.md (tables) and all.csv (copy of both CSVs with derived columns).
Derived: step = alpha*lr*rms_u (RMS of the applied step); gain = -dB / step (held-out loss drop per unit RMS step);
so_rel = so_B / |fo_B|.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_early import read  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data" / "lookahead"
RUNS = Path("/capstor/scratch/cscs/yqin/mbcscs/runs")
SETS = {"muon": "train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-max102-lookahead",
        "adam": "train-q35-0.8b-gbs512to2560-sl4096-max102-lookahead"}
LOGS = {"muon": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-max102-lookahead-5607974.log",
        "adam": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max102-lookahead-5607975.log",
        "muon_ref": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000-5553596.log",
        "muon_ppmon": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log",
        "adam_a": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max1000-exitsig-test2-5596507.log",
        "adam_b": "mbcscs-train-q35-0.8b-gbs512to2560-sl4096-max1000-exitsig-test3-5597271.log"}
CANDS = ["real", "sign", "ns_g", "pow_g", "ns_m", "sign_m"]


def f(x):
    return float(x) if x not in ("", None) else None


def load():
    rows = []
    for opt, run in SETS.items():
        for r in csv.DictReader(open(RUNS / run / "logs/lookahead/lookahead.csv")):
            r = {k: (f(v) if k not in ("run", "cand", "scope") else v) for k, v in r.items()}
            r["opt"] = opt
            r["S"] = int(r["ckpt_step"])
            if r["rms_u"] is not None and r["alpha"]:
                r["step"] = r["alpha"] * r["lr"] * r["rms_u"]
                r["gain"] = -r["dB"] / r["step"]
                r["fo_gain"] = -r["fo_B"] / r["step"]
            else:
                r["step"] = r["gain"] = r["fo_gain"] = None
            r["so_rel"] = r["so_B"] / abs(r["fo_B"]) if r["fo_B"] else None
            rows.append(r)
    return rows


def g(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fmt(x, p=3):
    return "" if x is None else f"{x:+.{p}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    keys = list(rows[0].keys())
    with open(OUT / "all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    L = ["# One-step lookahead, jobs 5607974 (Muon, GDP1) / 5607975 (AdamW)", "",
         "dB / fo / so = held-out (B') LM-loss change, first order, actual − first order. "
         "rms = RMS of u (step = α·lr·rms). gain = −dB per unit RMS step (×1e-3). "
         "Scope: all Muon matrices unless stated.", ""]
    # 1. alpha=1 table + best alpha
    L += ["## 1. All matrices: α = 1 and best α (min dB over 0.5/1/2/4)", "",
          "| S | ckpt | cand | rms_u | cos_gA | dB | fo_B | so_B | so/|fo| | gain | dB α=.5/1/2/4 | best α |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for S in (10, 25, 60, 100):
        for opt in ("adam", "muon"):
            for c in CANDS:
                rs = sorted(g(rows, S=S, opt=opt, cand=c, scope="all"), key=lambda r: r["alpha"])
                if not rs:
                    continue
                r1 = [r for r in rs if r["alpha"] == 1][0]
                best = min(rs, key=lambda r: r["dB"])
                L.append(f"| {S} | {opt} | {c} | {r1['rms_u']:.3f} | {r1['cos_gA']:.3f} | {fmt(r1['dB'])} | "
                         f"{fmt(r1['fo_B'])} | {fmt(r1['so_B'])} | {r1['so_rel']:.2f} | {r1['gain'] / 1e3:.2f} | "
                         + "/".join(f"{r['dB']:+.3f}" for r in rs) + f" | {best['alpha']:g} |")
            ra = g(rows, S=S, opt=opt, cand="real_all")
            if ra:
                r = ra[0]
                L.append(f"| {S} | {opt} | real_all | {r['rms_u']:.3f} | {r['cos_gA']:.3f} | {fmt(r['dB'])} | "
                         f"{fmt(r['fo_B'])} | {fmt(r['so_B'])} | {r['so_rel']:.2f} | | | |")
    # 2. per kind
    L += ["", "## 2. Per kind (α = 1 and 4): dB (fo, so)", "",
          "| S | ckpt | cand | kind | rms_u | α=1 dB (fo, so) | α=4 dB (fo, so) |", "|---|---|---|---|---|---|---|"]
    for S in (10, 25, 60, 100):
        for opt in ("adam", "muon"):
            for c in ("real", "sign", "ns_g", "pow_g"):
                for k in ("fc2", "attn", "gdn"):
                    rs = {r["alpha"]: r for r in g(rows, S=S, opt=opt, cand=c, scope=k)}
                    if not rs:
                        continue
                    cell = lambda r: f"{r['dB']:+.3f} ({r['fo_B']:+.3f}, {r['so_B']:+.3f})"  # noqa: E731
                    L.append(f"| {S} | {opt} | {c} | {k} | {rs[1]['rms_u']:.3f} | {cell(rs[1])} | {cell(rs[4])} |")
    # 3. training losses
    tr = {k: read(v) for k, v in LOGS.items()}
    L += ["", "## 3. Training LM loss (job logs) and gaps", "",
          "| step | adam (5607975) | adam_a 5596507 | adam_b 5597271 | muon GDP1 (5607974) | muon_ref 5553596 | "
          "muon ppmon 5566130 | muon−adam (lookahead pair) | muonGDP1−ref |", "|---|---|---|---|---|---|---|---|---|"]
    for s in (1, 5, 10, 11, 12, 15, 20, 25, 26, 27, 30, 35, 40, 45, 50, 55, 60, 61, 62, 70, 80, 90, 100, 101, 102):
        v = {k: tr[k].get(s, {}).get("lm") for k in tr}
        d = (v["muon"] - v["adam"]) if v["muon"] and v["adam"] else None
        e = (v["muon"] - v["muon_ref"]) if v["muon"] and v["muon_ref"] else None
        L.append(f"| {s} | " + " | ".join("" if v[k] is None else f"{v[k]:.4f}" for k in
                                         ("adam", "adam_a", "adam_b", "muon", "muon_ref", "muon_ppmon"))
                 + f" | {fmt(d)} | {fmt(e)} |")
    # per-window loss drops
    L += ["", "Loss drop per window (mean of LM over 3 steps around each end):", "",
          "| window | adam | muon GDP1 | muon_ref | adam/muon |", "|---|---|---|---|---|"]

    def m3(k, s):
        xs = [tr[k][t]["lm"] for t in (s - 1, s, s + 1) if t in tr[k]]
        return sum(xs) / len(xs) if xs else None
    for a, b in ((2, 10), (10, 25), (25, 40), (40, 50), (50, 60), (60, 80), (80, 101)):
        da = m3("adam", a) - m3("adam", b)
        dm = m3("muon", a) - m3("muon", b)
        dr = m3("muon_ref", a) - m3("muon_ref", b)
        L.append(f"| {a}–{b} | {da:.3f} | {dm:.3f} | {dr:.3f} | {da / dm:.2f} |")
    diffs = [tr["muon"][s]["lm"] - tr["muon_ref"][s]["lm"] for s in range(1, 103) if s in tr["muon"] and s in tr["muon_ref"]]
    diffa = [tr["adam"][s]["lm"] - tr["adam_a"][s]["lm"] for s in range(1, 103) if s in tr["adam"] and s in tr["adam_a"]]
    L += ["", f"Muon GDP1 − 5553596 over 1–102: mean {sum(diffs) / len(diffs):+.4f}, "
          f"max |Δ| {max(map(abs, diffs)):.4f}; Adam 5607975 − 5596507: mean {sum(diffa) / len(diffa):+.4f}, "
          f"max |Δ| {max(map(abs, diffa)):.4f}"]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print(OUT / "summary.md")


if __name__ == "__main__":
    main()
