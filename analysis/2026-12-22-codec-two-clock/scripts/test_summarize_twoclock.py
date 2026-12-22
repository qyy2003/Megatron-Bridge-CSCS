"""Test of summarize_twoclock.py on fabricated CSVs with twoclock.py's field lists (stdlib; exits 1 on failure):
regression match (and a negative control), pooling over p files without counting R0 twice, send averaging, the S.3
interpolation on a known curve, end-to-end run."""

import ast
import csv
import math
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
CAPS = os.path.join(HERE, "..", "..", "2026-12-15-codec-basis-predictor", "scripts")
sys.path.insert(0, HERE)
import summarize_twoclock as ST  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def assigns(path, names, ns):
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in names:
            ns[node.targets[0].id] = eval(compile(ast.Expression(body=node.value), "f", "eval"), ns)
    return ns


cs = assigns(os.path.join(CAPS, "capscale.py"), ("STEP_SCAL", "STEP_FIELDS", "KIND_FIELDS"), {"NB": 8})
tc = assigns(os.path.join(HERE, "twoclock.py"), ("STEP_SCAL", "STEP_EXTRA", "BIN_GROUPS", "STEP_FIELDS", "KIND_FIELDS"),
             {"NB": 8, "capscale": types.SimpleNamespace(STEP_SCAL=cs["STEP_SCAL"])})
SF, KF, CSF = tc["STEP_FIELDS"], tc["KIND_FIELDS"], cs["STEP_FIELDS"]
assert list(ST.REG_FIELDS) == cs["STEP_SCAL"], "regression fields = capscale STEP_SCAL"
assert set(ST.REG_FIELDS) <= set(SF), "regression fields present in twoclock"


def write(path, head, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.8g}" if isinstance(v, float) else v for v in r])


ALPHAS = (0.7071067811865476, 1.0, 1.4142135623730951, 2.0, 2.8284271247461903)
B0, SL = 1.40, 0.5  # A1 bits = B0 - SL ln alpha; shadow = 0.5 + 0.1 ln alpha (exactly linear in ln alpha)


def base_vals(c, p, ic):
    v = {f: 0.0 for f in SF}
    v.update(parts=1.0, values=1000.0, G2=1.0, eG2=0.16, eps2=0.04, A2=1.0, dN2=0.0123, N2=1.0, q2=1.0, eO2=0.578 ** 2, O2=1.0, dn2=0.25,
             eO1=0.717 ** 2, O1_2=1.0, dn1=0.25, E2=0.16, send=1.0)
    v["bits"] = 1406.0 * (1 + p)  # p0: 1.406 bits/value, p1: 2.812 -> pooled 2.109
    if c.startswith("E:a"):
        al = float(c[3:])
        v["bits"] = 1000.0 * (B0 - SL * math.log(al))
        v["eO2"] = (0.5 + 0.1 * math.log(al)) ** 2
        v["bits_rem"] = v["bits"]
    if c.startswith("T:"):
        k = int(c.split(":")[1][1:])
        v["send"] = 1.0 if (ic + 1) % k == 0 else 0.0
        v["acc2"] = 0.01
    for b in range(8):
        v.update({f"bitsb{b}": v["bits"] / 8, f"vals{b}": 125.0, f"nbin{b}": 1.0, f"eNb{b}": 0.001, f"N2b{b}": 0.1, f"eGb{b}": 0.02,
                  f"G2b{b}": 0.125})
    return v


with tempfile.TemporaryDirectory() as tmp:
    raw, ref, out = (os.path.join(tmp, d) for d in ("raw", "ref", "out"))
    os.makedirs(raw)
    os.makedirs(ref)
    sets = {"a": ["R0"] + [f"E:a{a:.3g}" for a in ALPHAS] + ["A2:m0.707", "A2:m1", "A2:m1.414"],
            "t1": ["R0"] + [f"T:k{k}:h1:{m}" for k in (2, 4, 8) for m in ("burst", "hold")]}
    for p in (0, 1):
        refrows, refk = [], []
        for ic in range(24):
            v = base_vals("R0", p, ic)
            for cc in ("a1.41:k1:ef", "a1.41:k1.26:ef", "a1.41:k1.58:ef"):
                r = {f: 0.0 for f in CSF}
                r.update({f: v[f] for f in ST.REG_FIELDS})
                if cc != "a1.41:k1:ef":  # B's curve: fewer bits, larger shadow
                    kk = float(cc.split(":")[1][1:])
                    r["bits"] = v["bits"] / kk
                    r["eO2"] = v["eO2"] * kk
                refrows.append(["1000", str(1002 + ic), str(ic), cc] + [r[f] for f in CSF])
        write(os.path.join(ref, f"capscale_steps_w1000_p{p}.csv"), ["w0", "t", "ic", "config"] + CSF, refrows)
        for cset, cfgs in sets.items():
            rows, krows = [], []
            for ic in range(24):
                for c in cfgs:
                    v = base_vals(c, p, ic)
                    rows.append(["1000", str(1002 + ic), str(ic), c] + [v[f] for f in SF])
            for c in cfgs:
                for ph, nst in (("all", 24.0), ("ss", 4.0)):
                    v = {f: 0.0 for f in KF}
                    v.update(parts=1.0, steps=nst, values=1000.0 * nst, bits=1406.0 * nst, eO2=0.334 * nst, O2=nst,
                             S2=0.334 * 24 * 4 if ph == "all" else 0.0)
                    krows.append(["1000", c, ph, "mlp.fc1"] + [v[f] for f in KF])
            write(os.path.join(raw, f"twoclock_steps_{cset}_w1000_p{p}.csv"), ["w0", "t", "ic", "config"] + SF, rows)
            write(os.path.join(raw, f"twoclock_kinds_{cset}_w1000_p{p}.csv"), ["w0", "config", "phase", "kind"] + KF, krows)
    # regression
    lines, st = ST.regression(raw, ref)
    check("regression: R0 of both sets = capscale a1.41:k1:ef, all identical; R0 identical across sets",
          st["rows"] == 96 and st["cmp"] == 96 * 19 and st["same"] == st["cmp"] and st["worst"] == 0.0 and st["missing"] == 0
          and st["x"] == 48 * (4 + len(SF)) and st["xsame"] == st["x"], " | ".join(lines))
    # negative control: one changed value in set t1
    pth = os.path.join(raw, "twoclock_steps_t1_w1000_p1.csv")
    keep = open(pth).read()
    rr = list(csv.reader(open(pth)))
    rr[1][rr[0].index("eO2")] = "0.3341"
    write(pth, rr[0], rr[1:])
    lines2, st2 = ST.regression(raw, ref)
    check("regression negative control: one changed value is found (against capscale and across sets)",
          st2["cmp"] - st2["same"] == 1 and st2["x"] - st2["xsame"] == 1 and st2["worst"] > 0, " | ".join(lines2))
    open(pth, "w").write(keep)
    # pooling: two p files, R0 from set a only
    steps, fs, owner = ST.load_merged(raw, "steps")
    kinds, fk, _ = ST.load_merged(raw, "kinds")
    P = ST.Pool(steps, fs, lambda k: k[3] == "R0" and int(k[2]) >= 20)
    K = ST.Pool(kinds, fk, lambda k: k[1] == "R0" and k[2] == "all")
    m = ST.metrics(P, K)
    check("pooling over p files (bits 2.109), R0 taken once (from set a), shadow 0.578, gain 0.0123, f 4, bias 2",
          owner["R0"] == "a" and abs(m["bits"] - 2.109) < 1e-9 and abs(P["parts"] - 8) < 1e-12 and abs(m["sh"] - 0.578) < 1e-9
          and abs(m["gain"] - 0.0123) < 1e-12 and abs(m["f"] - 4) < 1e-9 and abs(m["bias"] - 2) < 1e-9,
          f"owner {owner['R0']}, parts {P['parts']}, " + str({k: round(v, 4) for k, v in m.items()}))
    # send averaging
    sends = {k: ST.metrics(ST.Pool(steps, fs, lambda x: x[3] == f"T:k{k}:h1:burst"), None)["send"] for k in (2, 4, 8)}
    check("send share = 1/k over 24 coded steps (k 2, 4, 8), acc reported", abs(sends[2] - 0.5) < 1e-12 and abs(sends[4] - 0.25) < 1e-12
          and abs(sends[8] - 0.125) < 1e-12, str(sends))
    # S.3 interpolation on a known curve
    bits = [B0 - SL * math.log(a) for a in ALPHAS]
    shs = [0.5 + 0.1 * math.log(a) for a in ALPHAS]
    al, sh, one, ext = ST.a1_at_bits(ALPHAS, bits, shs, [1.0] * 5, 1.406)
    al_true = math.exp((B0 - 1.406) / SL)
    al2, sh2, _, ext2 = ST.a1_at_bits(ALPHAS, bits, shs, [1.0] * 5, 0.5)
    check("S.3: alpha at 1.406 bits and the shadow there on a log-linear curve; extrapolation flagged",
          abs(al - al_true) < 1e-12 and abs(sh - (0.5 + 0.1 * math.log(al_true))) < 1e-12 and not ext
          and abs(al2 - math.exp((B0 - 0.5) / SL)) < 1e-9 and ext2, f"alpha {al:.6f} (true {al_true:.6f}), shadow {sh:.6f}; 0.5 bits -> {al2:.3f}")
    # end to end
    r = subprocess.run([sys.executable, os.path.join(HERE, "summarize_twoclock.py"), raw, out, "--ref", ref], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    md = open(os.path.join(out, "tables.md")).read() if r.returncode == 0 else ""
    check("summarize_twoclock.py runs end to end, all sections", r.returncode == 0 and all(f"S.{i}" in md for i in range(7)),
          (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
print("TEST " + ("ALL PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
