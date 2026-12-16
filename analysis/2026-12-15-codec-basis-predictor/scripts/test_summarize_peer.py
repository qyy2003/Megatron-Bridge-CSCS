"""Fabricated-CSV test of summarize_peer.py (stdlib; exits 1 on failure):

    python3 test_summarize_peer.py

bits = B(record) - log2(alpha), e_O / d_noise = 0.6 sqrt(alpha) for every record, so the bits at any target error differ
by exactly the B differences: cur 3.00, oracle 2.76, proto-dec@A 2.90, proto-dec@B 2.88 (pooled 2.89, share of the
oracle's saving (3 - 2.89) / 0.24 = 0.458). Also: the regression against an identical reference is 0.0 and a
perturbed reference is detected.
"""

import csv
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_peer as sp  # noqa: E402

ALPHAS = (0.353553, 0.5, 0.707107, 1.0, 1.41421, 2.0)
B = {"cur": 3.0, "oracle": 2.76, "peer": 2.8, "peer-dec": 2.95, "proto@A": 2.9, "proto@B": 2.9, "proto-dec@A": 2.90,
     "proto-dec@B": 2.88, "peer-dec-ct": 2.94, "proto-dec-ct@A": 2.89, "proto-dec-ct@B": 2.89}
NB = 8


def write(path, fields, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        w.writerows(rows)


def fabricate(d, perturb=0.0):
    os.makedirs(d, exist_ok=True)
    for e0 in (494, 1004, 104):
        cr, br, er = [], [], []
        for t in range(e0, e0 + 4):
            for cd, b0 in B.items():
                if "ct" in cd and e0 != 104:
                    continue
                if d.endswith("ref") and cd not in ("cur", "oracle"):
                    continue
                for al in ALPHAS:
                    V = 1000.0
                    ratio = 0.6 * math.sqrt(al)
                    bits = (b0 - math.log2(al)) * V * (1 + (perturb if cd == "cur" else 0.0))
                    cr.append([e0, t, "mlp", cd, f"{al:.6g}", 1, V, bits, ratio ** 2, 10.0, 1.0, 0.1, 1.0, 0.5])
            for cd in ("cur", "oracle", "peer", "peer-dec:0.353553"):
                if d.endswith("ref") and cd not in ("cur", "oracle"):
                    continue
                for dirl in (("",) if cd in ("cur", "oracle") else ("A", "B")):
                    row = [e0, t, "p0", "mlp", 4, 8, 8, cd, "1", 1.0, 0.25 if cd != "oracle" else 0.0, 0.9, 1.0, 10.0, 1.0, 0.5,
                           0.9, 0.9, 1.0, 0.1, 0.1, 0.1] + [1.0] * (5 * NB)
                    br.append(row + ([] if d.endswith("ref") else [dirl]))
                    if dirl != "B":
                        er.append([e0, t, cd, "N", 1] + [1.0 if i % 9 == 0 else 0.0 for i in range(NB * NB)])
        bf = ["eval0", "t", "name", "kind", "m", "n", "s2", "cand", "c", "N2", "err2", "dot", "hat2", "O2", "dn2", "epred2",
              "u1", "v1", "s1r", "beta1", "b21", "b22"] + [f"{p}{b}" for p in ("ovU", "ovV", "dim", "diag", "own") for b in range(NB)]
        write(os.path.join(d, f"curves_e{e0}_p0.csv"), ["eval0", "t", "kind", "cand", "alpha", "parts", "values", "bits", "eO2",
                                                         "O2", "dn2", "eG2", "G2", "gn2"], cr)
        write(os.path.join(d, f"basis_e{e0}_p0.csv"), bf + ([] if d.endswith("ref") else ["dir"]), br)
        write(os.path.join(d, f"energy_e{e0}_p0.csv"), ["eval0", "t", "cand", "X", "parts"] + [f"e{b}{bh}" for b in range(NB)
                                                                                              for bh in range(NB)], er)


def main():
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
        if not ok:
            fails.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        raw, ref, ref2, out = (os.path.join(tmp, x) for x in ("raw", "ref", "bad_ref", "out"))
        fabricate(raw)
        fabricate(ref)
        fabricate(ref2, perturb=1e-3)
        r = subprocess.run([sys.executable, os.path.join(HERE, "summarize_peer.py"), raw, out, "--ref", ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        check("summarizer runs", r.returncode == 0, r.stderr[-300:])
        check("regression against identical reference = 0", "worst rel. diff 0.0e+00" in r.stdout, r.stdout.strip())
        r2 = subprocess.run([sys.executable, os.path.join(HERE, "summarize_peer.py"), raw, out + "2", "--ref", ref2], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            universal_newlines=True)
        check("perturbed reference detected (1e-3)", "worst rel. diff 1.0e-03" in r2.stdout, r2.stdout.strip())
        rows = list(csv.DictReader(open(os.path.join(out, "codec.csv"))))
        v = {(x["group"], x["cand"], x["alpha"]): float(x["bits_per_value"]) for x in rows}
        ok = abs(v[("late", "proto-dec", "1")] - 2.89) < 1e-4 and abs(v[("494", "proto-dec@B", "1")] - 2.88) < 1e-4
        check("@A / @B pooled into the mean", ok, f"{v[('late', 'proto-dec', '1')]:.4f}")
        md = open(os.path.join(out, "tables.md")).read()
        line = next((ln for ln in md.splitlines() if ln.startswith("| late | proto-dec |")), "")
        cells = [c.strip() for c in line.split("|")[1:-1]]
        ok = len(cells) == 8 and abs(float(cells[3]) - 0.11) < 2e-3 and cells[4] == "0.46" and cells[7] == "0.46"
        check("protocol net: saving 0.110, share 0.46 at 0.75 x and 0.5 x", ok, line)
        line = next((ln for ln in md.splitlines() if ln.startswith("| oracle |") and "+-" in ln), "")
        check("paired: oracle - cur = -0.240 on 8/8 late steps", "-0.240 +- 0.000 (8/8)" in line, line[:80])
        check("P.6 (c_t vs c_{t-1}) present at 104", "## P.6" in md and "peer-dec-ct - peer-dec | -0.010" in md)
        line = next((ln for ln in md.splitlines() if ln.startswith("| peer | 0.500 ; +0.900")), "")
        check("P.1 peer row: relerr 0.5, cos 0.9", bool(line), line[:60])
        check("module importable", hasattr(sp, "main"))
    print("TEST-SUMMARIZE-PEER " + ("ALL PASSED" if not fails else "FAILED: " + ", ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
