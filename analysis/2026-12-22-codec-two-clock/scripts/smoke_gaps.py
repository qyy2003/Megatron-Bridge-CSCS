"""Paired lm-loss gap of the 15-step smokes against the control 5566130, steps 501-515 (lead, 2026-12-22)."""
import re, glob, sys
P = "logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1"
PAT = re.compile(r"iteration\s+(\d+)/\s*\d+ \|.*?\| lm loss: ([0-9.E+-]+)")
def parse(p):
    d = {}
    for line in open(p, errors="replace"):
        m = PAT.search(line)
        if m:
            d[int(m.group(1))] = float(m.group(2))
    return d
ctl = parse(P + "-gdp2-max1000-ppmon-5566130.log")
runs = {"B1.4ef": P + "-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log"}
for tag in ("xdcE1.89ef", "xdcB1.4ef-ck2h1h", "xdcB1.4ef-ck2h5h", "xdcB1.4ef-ck2h1b", "xdcB1.4ef-ck4h1h", "xdcB1.4ef-ck4h5h", "xdcB1.4ef-ck8h5h"):
    g = sorted(glob.glob(P + "-" + tag + "-gdp2-max1000-xdcsmoke-from500-*.log"))
    g = [x for x in g if len(parse(x)) >= 15]
    if g:
        runs[tag.replace("xdcB1.4ef-", "").replace("xdc", "")] = g[-1]
d = {k: parse(v) for k, v in runs.items()}
print("| step | " + " | ".join(runs) + " |")
print("|---|" + "---|" * len(runs))
for s in range(501, 516):
    print(f"| {s} | " + " | ".join(f"{d[k][s] - ctl[s]:+.4f}" for k in runs) + " |")
print("| mean 502-515 | " + " | ".join(f"{sum(d[k][s] - ctl[s] for s in range(502, 516)) / 14:+.4f}" for k in runs) + " |")
print("| mean 506-515 | " + " | ".join(f"{sum(d[k][s] - ctl[s] for s in range(506, 516)) / 10:+.4f}" for k in runs) + " |")
