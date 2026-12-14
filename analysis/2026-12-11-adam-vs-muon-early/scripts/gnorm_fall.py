"""Grad-norm fall per run: 5-step centred mean; step where it first drops below 1/2 and 1/4 of its
maximum over steps 1-40 (after that maximum). Reads data/steps.csv -> data/gnorm_fall.md."""
import csv
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
d = {}
for r in csv.DictReader(open(D / "steps.csv")):
    d.setdefault(r["run"], {})[int(r["step"])] = float(r["gnorm"])
out = ["| run | median g, steps 1-10 | smoothed max 1-40 (step) | < 1/2 of max | < 1/4 of max | smoothed g at 25 / 50 / 75 / 100 |",
       "|---|---|---|---|---|---|"]
for run, g in d.items():
    sm = {t: sum(g[u] for u in range(t - 2, t + 3) if u in g) / len([u for u in range(t - 2, t + 3) if u in g]) for t in g}
    med = sorted(g[t] for t in range(1, 11))[5]
    tp = max(range(1, 41), key=lambda t: sm[t])
    half = next((t for t in sorted(sm) if t > tp and sm[t] < sm[tp] / 2), None)
    quart = next((t for t in sorted(sm) if t > tp and sm[t] < sm[tp] / 4), None)
    at = " / ".join(f"{sm[t]:.2f}" if t in sm else "–" for t in (25, 50, 75, 100))
    out.append(f"| {run} | {med:.2f} | {sm[tp]:.2f} ({tp}) | {half} | {quart} | {at} |")
(D / "gnorm_fall.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
