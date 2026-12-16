"""Test of summarize_detail.py on fabricated CSVs with codec_detail.py's field lists (stdlib; exits 1 on failure)."""

import ast
import csv
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_detail as S  # noqa: E402

NAMES = ("TOT_SCAL", "BIN_GROUPS", "TOT_FIELDS", "CROSS_FIELDS", "STEP_SCAL", "LAG_GROUPS", "STEP_FIELDS", "SIG_FIELDS", "KIND_FIELDS")
ns = {"NB": 8}
for node in ast.parse(open(os.path.join(HERE, "codec_detail.py")).read()).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) in NAMES:
        ns[node.targets[0].id] = eval(compile(ast.Expression(body=node.value), "fields", "eval"), ns)
assert all(n in ns for n in NAMES), [n for n in NAMES if n not in ns]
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


with tempfile.TemporaryDirectory() as tmp:
    raw, ref, out = (os.path.join(tmp, d) for d in ("raw", "ref", "out"))
    for d in (raw, ref):
        os.makedirs(d)
    # ---- Part 1: e_O/|O| = 0.5, bits/value 1.5, bins uniform ----
    TF, rows, refrows = ns["TOT_FIELDS"], [], []
    for p in (0, 1):
        rows, refrows = [], []
        for t in (494, 495):
            for kind in ("mlp.fc1", "attn.qkv#q"):
                for cand in ("zero", "cur", "t2", "oracle"):
                    for a in (S.A35, S.A14):
                        v = {f: 1.0 for f in TF}
                        v.update(parts=1.0, values=1000.0, bits=1500.0, eO2=0.25, O2=1.0, dn2=0.5, eG2=0.04, G2=1.0, gn2=0.3,
                                 OhO=0.9, Oh2=1.0, shrink=-0.1, attr_sum=0.3, lin_res=0.001)
                        for b in range(8):
                            v.update({f"vals{b}": 125.0, f"OerrN{b}": 0.25 / 8, f"attr{b}": 0.3 / 8, f"eGb{b}": 0.005, f"bits_b{b}": 160.0})
                        rows.append(["494", str(t), kind, cand, a] + [v[f] for f in TF])
                        refrows.append(["494", str(t), kind, cand, a] + [v[f] for f in S.BENCH9])
        write(os.path.join(raw, f"inside_tot_e494_p{p}.csv"), ["eval0", "t", "kind", "cand", "alpha"] + TF, rows)
        write(os.path.join(ref, f"curves_e494_p{p}.csv"), ["eval0", "t", "kind", "cand", "alpha"] + list(S.BENCH9), refrows)
        cr = [["494", "494", "mlp.fc1", pr, a, 0.5, 0.0, 0.25, 0.25, 1.0] for pr in ("cur-t2", "cur-zero", "t2-zero") for a in (S.A35, S.A14)]
        write(os.path.join(raw, f"inside_cross_e494_p{p}.csv"), ["eval0", "t", "kind", "pair", "alpha"] + ns["CROSS_FIELDS"], cr)
    txt, worst, missing = S.regression(raw, ref)
    check("regression identical", worst == 0.0 and missing == 0, txt.splitlines()[0])
    tot, f = S.load(raw, "inside_tot")
    P = S.Pool(tot, f, lambda k: k[3] == "cur" and k[4] == S.A14)
    check("Part 1 pooled e_O/|O| = 0.5 and bits/value = 1.5", abs(S.sq(P["eO2"], P["O2"]) - 0.5) < 1e-12 and abs(S.div(P["bits"], P["values"]) - 1.5) < 1e-12)
    # ---- Part 2: alternating error (lag-1 = -1), gain 0.03, persistent signal ----
    SF, GF, KF = ns["STEP_FIELDS"], ns["SIG_FIELDS"], ns["KIND_FIELDS"]
    steps, sig, kinds = [], [], []
    for ic in range(24):
        t = 1002 + ic
        for c in S.CANDS2:
            for m in S.MODES2:
                v = {fl: 0.0 for fl in SF}
                v.update(parts=1.0, values=1000.0, bits=1420.0, eG2=0.25, G2=1.0, eps2=0.01, A2=2.0, dM2=0.04, M2=1.0, dN2=0.03, N2=1.0,
                         eO2=0.3249, O2=1.0, dn2=0.25, eO1=0.5041, O1_2=1.0, eO1x=0.36, dn1=0.1415, q2=1.0, E2=1.0, lagsteps=1.0)
                for b in range(8):
                    v.update({f"Et2L{b}": 1.0, f"Ex1{b}": -1.0, f"Es1{b}": 1.0, f"Ex2{b}": 1.0, f"Es2{b}": 1.0,
                              f"dNt2L{b}": 2.0, f"dNx1{b}": 1.0, f"dNs1{b}": 2.0, f"dNx2{b}": 1.0, f"dNs2{b}": 2.0})
                steps.append(["1000", str(t), str(ic), f"{c}:{m}"] + [v[fl] for fl in SF])
        g = {fl: 0.0 for fl in GF}
        g.update(parts=1.0, G2=1.0, N2=1.0, lagsteps=1.0)
        for b in range(8):  # G: |S|^2 = 0.2, |D|^2 = 0.3, rest 0.5; N: persistent only
            g.update({f"Gt2L{b}": 1.0, f"Gx1{b}": -0.1, f"Gs1{b}": 1.0, f"Gx2{b}": 0.5, f"Gs2{b}": 1.0,
                      f"Nt2L{b}": 1.0, f"Nx1{b}": 1.0, f"Ns1{b}": 1.0, f"Nx2{b}": 1.0, f"Ns2{b}": 1.0})
        sig.append(["1000", str(t), str(ic)] + [g[fl] for fl in GF])
    for c in S.CANDS2:
        for m in S.MODES2:
            for ph, nst in (("all", 24.0), ("ss", 4.0)):
                v = {fl: 0.0 for fl in KF}
                v.update(parts=1.0, steps=nst, values=1000.0 * nst, bits=1420.0 * nst, eO2=0.3249 * nst, O2=nst, eO1=0.5041 * nst, O1_2=nst,
                         S2=0.3249 * nst if ph == "all" else 0.0, Sn=nst if ph == "all" else 0.0)
                kinds.append(["1000", f"{c}:{m}", ph, "mlp.fc1"] + [v[fl] for fl in KF])
    write(os.path.join(raw, "replay_steps_w1000_p0.csv"), ["w0", "t", "ic", "config"] + SF, steps)
    write(os.path.join(raw, "replay_signal_w1000_p0.csv"), ["w0", "t", "ic"] + GF, sig)
    write(os.path.join(raw, "replay_kinds_w1000_p0.csv"), ["w0", "config", "phase", "kind"] + KF, kinds)
    st, fs = S.load(raw, "replay_steps")
    P = S.Pool(st, fs, lambda k: k[3] == "cur:a1.4ef" and int(k[2]) >= S.SS_FROM)
    m = S.p2_metrics(P)
    check("Part 2 steady-state pool: 4 steps, gain 0.030, shadow 0.57, one-step 0.71, ratio 0.803",
          P.n == 4 and abs(m["gq"] - 0.03) < 1e-12 and abs(m["sh"] - 0.57) < 1e-9 and abs(m["one"] - 0.71) < 1e-9 and abs(m["ratio"] - 0.57 / 0.71) < 1e-9,
          f"n={P.n} gain={m['gq']:.4f} ratio={m['ratio']:.4f}")
    check("lag-1 of an alternating error = -1, lag-2 = +1; dN lag-1 = 0.5", abs(S.rho(P, "E", 1) + 1) < 1e-12 and abs(S.rho(P, "E", 2) - 1) < 1e-12
          and abs(S.rho(P, "dN", 1) - 0.5) < 1e-12)
    sg, fg = S.load(raw, "replay_signal")
    G = S.Pool(sg, fg, lambda k: True)
    sp = S.split3(G, "G")
    check("signal split persistent 0.2 / alternating 0.3 / rest 0.5", all(abs(x - y) < 1e-12 for x, y in zip(sp, (0.2, 0.3, 0.5))), str(sp))
    check("N* all persistent", all(abs(x - y) < 1e-12 for x, y in zip(S.split3(G, "N"), (1.0, 0.0, 0.0))))
    r = subprocess.run([sys.executable, os.path.join(HERE, "summarize_detail.py"), raw, out, "--ref", ref], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    ok = r.returncode == 0 and os.path.exists(os.path.join(out, "tables.md")) and os.path.exists(os.path.join(out, "replay_traj.csv"))
    check("summarize_detail.py runs end to end", ok, (r.stdout + r.stderr).strip().splitlines()[-1] if (r.stdout + r.stderr).strip() else "")
    if ok:
        md = open(os.path.join(out, "tables.md")).read()
        check("tables.md has all sections", all(s in md for s in ("P1.0", "P1.1", "P1.2", "P1.3", "P1.4", "P1.5", "P2.1", "P2.2", "P2.3", "P2.4", "P2.5")))
        check("bias ratio 1 for independent errors", "| 1000 | cur:a1.4ef | 24.000 |" in md and "| 1.000 |" in md)
print("TEST " + ("ALL PASSED" if not FAILS else "FAILED: " + ", ".join(FAILS)))
sys.exit(1 if FAILS else 0)
