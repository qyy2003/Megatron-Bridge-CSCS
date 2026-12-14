"""First 300 steps of the matched Adam / Muon runs (job logs) -> data/steps.csv, data/crossover.md.

Python 3 standard library only. Reads the iteration lines that carry the LM loss (last pipeline stage),
keeps the last record of a repeated iteration.
"""
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "logs"
OUT = Path(__file__).resolve().parents[1] / "data"
MAXSTEP = 300
P = "mbcscs-train-"
RUNS = {  # label: (model, optimizer, job log)
    "0.8b-adam-a": ("0.8b", "adam", P + "q35-0.8b-gbs512to2560-sl4096-max1000-exitsig-test2-5596507.log"),
    "0.8b-adam-b": ("0.8b", "adam", P + "q35-0.8b-gbs512to2560-sl4096-max1000-exitsig-test3-5597271.log"),
    "0.8b-muon": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000-5553596.log"),
    "0.8b-muon-ppmon": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log"),
    "0.8b-muon-oct": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3797996.log"),
    "0.8b-muon-top0.25": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-top0.25-gdp2-max500-3812935.log"),
    "0.8b-muon-power0.5": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-power0.5-gdp2-max500-3798001.log"),
    "0.8b-muon-polar": ("0.8b", "muon", P + "q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-polar-gdp2-max500-3798002.log"),
    "9b-muon": ("9b", "muon", P + "q35-9b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3789784.log"),
    "9b-muon-ppmon": ("9b", "muon", P + "q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max500-ppmon-5567307.log"),
    "35b-adam": ("35b", "adam", P + "q35a3b-gbs512to2560-sl4096-3705060.log"),
    "35b-muon": ("35b", "muon", P + "q35a3b-gbs512to2560-sl4096-muon-max500-3706874.log"),
    "35b-muon-zero1-gdp2": ("35b", "muon", P + "q35a3b-gbs512to2560-sl4096-muon-zero1-gdp2-max500-3708048.log"),
    "35b-muon-ppmon": ("35b", "muon", P + "q35a3b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev24-gdp2-max500-ppmon-5567432.log"),
}
FIELDS = {"lr": r"learning rate: ([\dE.+-]+)", "lm": r"lm loss: ([\dE.+-]+)", "mtp": r"mtp_1 loss: ([\dE.+-]+)",
          "gnorm": r"grad norm: ([\d.]+)", "gbs": r"global batch size: +(\d+)"}
PAIRS = [("0.8b", "0.8b-adam-a", "0.8b-muon"), ("0.8b", "0.8b-adam-a", "0.8b-muon-ppmon"),
         ("0.8b", "0.8b-adam-a", "0.8b-muon-oct"), ("0.8b", "0.8b-adam-a", "0.8b-muon-polar"),
         ("0.8b", "0.8b-adam-a", "0.8b-muon-power0.5"), ("0.8b", "0.8b-adam-a", "0.8b-muon-top0.25"),
         ("35b", "35b-adam", "35b-muon"), ("35b", "35b-adam", "35b-muon-zero1-gdp2"),
         ("35b", "35b-adam", "35b-muon-ppmon")]


def read(log):
    rows = {}
    for line in open(LOGS / log, errors="replace"):
        if "lm loss:" not in line:
            continue
        m = re.search(r"\] iteration +(\d+)/", line)
        if not m or int(m.group(1)) > MAXSTEP:
            continue
        rec = {}
        for k, rx in FIELDS.items():
            v = re.search(rx, line)
            rec[k] = float(v.group(1)) if v else None
        rows[int(m.group(1))] = rec
    return rows


def smooth(d, s, w=2):
    vals = [d[t] for t in range(s - w, s + w + 1) if t in d]
    return sum(vals) / len(vals)


def crossover(a, m, key):
    """Gap = Muon - Adam (> 0: Adam ahead). Returns last step with Adam ahead (raw and 5-step centred mean),
    max gap and its step, steps covered."""
    steps = sorted(set(a) & set(m))
    gap = {t: m[t][key] - a[t][key] for t in steps}
    last_raw = max((t for t in steps if gap[t] > 0), default=None)
    sm = {t: smooth(gap, t) for t in steps}
    last_sm = max((t for t in steps if sm[t] > 0), default=None)
    tmax = max(steps, key=lambda t: gap[t])
    tmin = min(steps, key=lambda t: gap[t])
    # first crossing after the largest Adam lead (before it the curves start together at step 1)
    first_neg = min((t for t in steps if t > tmax and gap[t] < 0), default=None)
    return dict(steps=f"{steps[0]}-{steps[-1]}", first_muon_ahead=first_neg, last_adam_ahead=last_raw if last_raw != steps[-1] else f"≥{last_raw} (end of data)",
                last_adam_ahead_sm=last_sm, max_gap=gap[tmax], max_gap_step=tmax, min_gap=gap[tmin],
                min_gap_step=tmin, ends_muon_ahead=gap[steps[-1]] < 0)


def last_raw_of(c):
    v = c["last_adam_ahead"]
    return v if isinstance(v, int) or v is None else int(v[1:].split()[0])


def main():
    OUT.mkdir(exist_ok=True)
    data = {lab: read(log) for lab, (_, _, log) in RUNS.items()}
    with open(OUT / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "model", "optimizer", "job_log", "step"] + list(FIELDS))
        for lab, (model, opt, log) in RUNS.items():
            for t in sorted(data[lab]):
                w.writerow([lab, model, opt, log, t] + [data[lab][t][k] for k in FIELDS])
    lines = ["# Crossover of Adam and Muon in the first 300 steps (gap = Muon − Adam, > 0: Adam ahead)", ""]
    lines += ["| model | Adam | Muon | loss | steps | first step Muon ahead after the max gap | last step Adam ahead (raw / 5-step mean) "
              "| max gap (step) | LR at last Adam-ahead step | min gap (step) |", "|" + "---|" * 10]
    for model, la, lm in PAIRS:
        for key in ("lm", "mtp"):
            c = crossover(data[la], data[lm], key)
            lr = data[lm].get(last_raw_of(c), {}).get("lr")
            lines.append(f"| {model} | {la} | {lm} | {key} | {c['steps']} | {c['first_muon_ahead']} | "
                         f"{c['last_adam_ahead']} / {c['last_adam_ahead_sm']} | {c['max_gap']:+.3f} ({c['max_gap_step']}) "
                         f"| {lr if lr is None else f'{lr:.2e}'} | {c['min_gap']:+.3f} ({c['min_gap_step']}) |")
    # same-optimizer reproducibility checks
    lines += ["", "## Same-optimizer checks (max |Δ| over common steps)", ""]
    for x, y in [("0.8b-adam-a", "0.8b-adam-b"), ("0.8b-muon", "0.8b-muon-ppmon"), ("9b-muon", "9b-muon-ppmon"),
                 ("35b-muon", "35b-muon-zero1-gdp2"), ("35b-muon-zero1-gdp2", "35b-muon-ppmon")]:
        st = sorted(set(data[x]) & set(data[y]))
        for key in ("lm", "mtp", "gnorm"):
            d = max(abs(data[x][t][key] - data[y][t][key]) for t in st)
            lines.append(f"- {x} vs {y}, {key}, steps {st[0]}-{st[-1]}: {d:.4f}")
    # curves at selected steps
    sel = [1, 2, 3, 5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 90, 100, 110, 120, 150,
           200, 250, 300]
    for key in ("lm", "mtp", "gnorm"):
        labs = ["0.8b-adam-a", "0.8b-muon", "0.8b-muon-polar", "0.8b-muon-power0.5", "0.8b-muon-top0.25", "9b-muon", "35b-adam", "35b-muon", "35b-muon-zero1-gdp2"]
        lines += ["", f"## {key} at selected steps", "", "| step | LR | " + " | ".join(labs) + " |",
                  "|" + "---|" * (len(labs) + 2)]
        for t in sel:
            lr = data["35b-muon"].get(t, {}).get("lr")
            cells = [f"{data[l][t][key]:.3f}" if t in data[l] else "–" for l in labs]
            lines.append(f"| {t} | {lr:.1e} | " + " | ".join(cells) + " |")
    (OUT / "crossover.md").write_text("\n".join(lines) + "\n")
    for lab in data:
        print(lab, len(data[lab]), "steps")


if __name__ == "__main__":
    main()
