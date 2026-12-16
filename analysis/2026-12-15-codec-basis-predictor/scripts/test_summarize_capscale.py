"""Test of summarize_capscale.py on fabricated CSVs with capscale.py's field lists (stdlib; exits 1 on failure)."""

import ast
import csv
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_capscale as SC  # noqa: E402
import summarize_detail as SD  # noqa: E402

ns = {"NB": 8}
for node in ast.parse(open(os.path.join(HERE, "capscale.py")).read()).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in ("STEP_SCAL", "STEP_FIELDS", "KIND_FIELDS"):
        ns[node.targets[0].id] = eval(compile(ast.Expression(body=node.value), "f", "eval"), ns)
for node in ast.parse(open(os.path.join(HERE, "codec_detail.py")).read()).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in ("STEP_SCAL", "LAG_GROUPS", "STEP_FIELDS"):
        ns["CD_" + node.targets[0].id] = eval(compile(ast.Expression(body=node.value), "f", "eval"), dict(ns, **{k[3:]: v for k, v in ns.items() if k.startswith("CD_")}))
FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        FAILS.append(name)


def write(path, head, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for r in rows:
            w.writerow([f"{v:.8g}" if isinstance(v, float) else v for v in r])


assert set(SC.REG_FIELDS) == set(ns["STEP_SCAL"]), "regression fields = capscale STEP_SCAL"
assert set(SC.REG_FIELDS) <= set(ns["CD_STEP_FIELDS"]), "regression fields present in codec_detail"
with tempfile.TemporaryDirectory() as tmp:
    raw, ref, out = (os.path.join(tmp, d) for d in ("raw", "ref", "out"))
    os.makedirs(raw)
    os.makedirs(ref)
    SF, KF, CF = ns["STEP_FIELDS"], ns["KIND_FIELDS"], ns["CD_STEP_FIELDS"]
    cfgs = ("a1.41:k1:ef", "a1.41:k1.58:ef", "a2.83:k2:ef", "a1.41:k1:leak")
    for p in (0, 1):
        rows, refrows, krows = [], [], []
        for ic in range(24):
            for c in cfgs:
                k = float(c.split(":")[1][1:])
                v = {f: 0.0 for f in SF}
                v.update(parts=1.0, values=1000.0, bits=1406.0 / k, eG2=0.16, G2=1.0, eps2=0.04, A2=1.0, dN2=0.0123, N2=1.0, q2=1.0,
                         eO2=0.578 ** 2, O2=1.0, dn2=0.25, eO1=0.717 ** 2, O1_2=1.0, dn1=0.25, E2=1.0)
                for b in range(8):
                    v.update({f"capc{b}": 0.5 if b < 4 else 0.0, f"nbin{b}": 1.0, f"capv{b}": 10.0, f"vals{b}": 100.0})
                rows.append(["1000", str(1002 + ic), str(ic), c] + [v[f] for f in SF])
                if c == "a1.41:k1:ef":
                    r = {f: 0.0 for f in CF}
                    r.update({f: v[f] for f in SC.REG_FIELDS})
                    refrows.append(["1000", str(1002 + ic), str(ic), "cur:a1.4ef"] + [r[f] for f in CF])
        for c in cfgs:
            for ph, nst in (("all", 24.0), ("ss", 4.0)):
                v = {f: 0.0 for f in KF}
                v.update(parts=1.0, steps=nst, values=1000.0 * nst, bits=1406.0 * nst, eO2=0.334 * nst, O2=nst, S2=0.334 * nst * 4 if ph == "all" else 0.0)
                krows.append(["1000", c, ph, "mlp.fc1"] + [v[f] for f in KF])
        write(os.path.join(raw, f"capscale_steps_w1000_p{p}.csv"), ["w0", "t", "ic", "config"] + SF, rows)
        write(os.path.join(raw, f"capscale_kinds_w1000_p{p}.csv"), ["w0", "config", "phase", "kind"] + KF, krows)
        write(os.path.join(ref, f"replay_steps_w1000_p{p}.csv"), ["w0", "t", "ic", "config"] + CF, refrows)
    txt, worst, nrows = SC.regression(raw, ref)
    check("regression identical", worst == 0.0 and nrows == 48, txt)
    steps, fs = SD.load(raw, "capscale_steps")
    kinds, fk = SD.load(raw, "capscale_kinds")
    P = SD.Pool(steps, fs, lambda k: k[3] == "a1.41:k1:ef" and int(k[2]) >= 20)
    K = SD.Pool(kinds, fk, lambda k: k[1] == "a1.41:k1:ef" and k[2] == "all")
    m = SC.metrics(P, K)
    check("metrics: bits 1.406, shadow 0.578, one-step 0.717, gain 0.0123, bias 2, capped 0.25 (count) / 0.1 (values)",
          abs(m["bits"] - 1.406) < 1e-9 and abs(m["sh"] - 0.578) < 1e-9 and abs(m["one"] - 0.717) < 1e-9 and abs(m["gain"] - 0.0123) < 1e-12
          and abs(m["bias"] - 2) < 1e-9 and abs(m["capc"] - 0.25) < 1e-12 and abs(m["capv"] - 0.1) < 1e-12, str({k: round(v, 4) for k, v in m.items()}))
    check("config order: ef by alpha and k, leak last", SC.order(cfgs) == ["a1.41:k1:ef", "a1.41:k1.58:ef", "a2.83:k2:ef", "a1.41:k1:leak"])
    r = subprocess.run([sys.executable, os.path.join(HERE, "summarize_capscale.py"), raw, out, "--ref", ref], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    md = open(os.path.join(out, "tables.md")).read() if r.returncode == 0 else ""
    check("summarize_capscale.py runs end to end, all sections", r.returncode == 0 and all(s in md for s in ("C.0", "C.1", "C.2", "C.3", "C.4")),
          (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
print("TEST " + ("ALL PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
