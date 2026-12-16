"""Fabricated-CSV test of summarize_basis.py (login node): writes fake bench and basis_bench outputs to a temp dir,
runs the summarizer and checks the regression (exact match by construction), the pooling and the tables."""
import csv, math, os, random, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ast, types  # noqa: E402

# the field lists of basis_bench.py (it imports torch, which the login node lacks): evaluated from its source
F = types.SimpleNamespace()
for node in ast.parse(open(os.path.join(HERE, "basis_bench.py")).read()).body:
    if isinstance(node, ast.Assign) and node.targets[0].id in ("CURVE_FIELDS", "BASIS_FIELDS", "ENERGY_FIELDS") if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else False:
        setattr(F, node.targets[0].id, eval(compile(ast.Expression(node.value), "basis_bench.py", "eval"), {"NB": 8}))

random.seed(0)
tmp = tempfile.mkdtemp()
raw, bench, out = (os.path.join(tmp, d) for d in ("raw", "bench", "out"))
for d in (raw, bench):
    os.makedirs(d)
alphas = [0.125 * 2 ** (k / 2) for k in range(3, 9)]
kinds = ["mlp.linear_fc1", "self_attention.in_proj"]
cands = ["cur", "t2", "zero", "neg", "fit1", "fit2", "prevN", "oracle"]
for w in (494, 1004, 104):
    kw = {1004: 1002}.get(w, w)
    for p in range(2):
        cr, br, bb, en = [], [], [], []
        for t in range(w, w + 4):
            for kd in kinds:
                for ci, cd in enumerate(cands + (["bench"] if w == 104 else [])):
                    for al in alphas:
                        bits = 3e6 / al * (1 + 0.1 * ci)
                        eo = 1e3 * al * (1 + 0.2 * ci)
                        row = [w, t, kd, cd, f"{al:.6g}", 1, 1e6, bits, eo, 1e4, 4e3, 1.0, 2.0, 0.5]
                        cr.append(row)
                        if cd == ("bench" if w == 104 else "cur") and (w != 1004 or t <= 1005):
                            br.append([kw, t, kd, "B", f"{al:.6g}", 1, 1e6, bits, eo, 1e4, 4e3, 1.0, 2.0, 0.5])
                for cd in cands:
                    N2 = random.uniform(1, 2)
                    row = [w, t, "x", kd, 64, 256, 256, cd, 1.0, N2, 0.3 * N2, 0.8 * N2, N2, 10.0, 3.0, 1.0,
                           0.9, 0.8, 1.1, -0.7, -0.5, 0.2]
                    row += [random.uniform(0, 1) * r for r in (1, 1, 1, 3, 6, 16, 32, 64)] * 2 + [1, 1, 1, 3, 6, 16, 32, 64]
                    row += [N2 * f for f in (0.3, 0.3, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)] * 2
                    bb.append(row)
                    for X in ("N", "d"):
                        en.append([w, t, cd, X, 1] + [random.random() / 64 for _ in range(64)])
        for path, fields, rows in ((os.path.join(raw, f"curves_e{w}_p{p}.csv"), F.CURVE_FIELDS, cr),
                                   (os.path.join(raw, f"basis_e{w}_p{p}.csv"), F.BASIS_FIELDS, bb),
                                   (os.path.join(raw, f"energy_e{w}_p{p}.csv"), F.ENERGY_FIELDS, en),
                                   (os.path.join(bench, f"curves_e{kw}_p{p}.csv"), ["eval0", "t", "kind", "scheme"] + F.CURVE_FIELDS[4:], br)):
            with open(path, "a" if os.path.exists(path) else "w", newline="") as fh:
                wr = csv.writer(fh)
                if fh.tell() == 0:
                    wr.writerow(fields)
                wr.writerows(rows)
subprocess.run([sys.executable, os.path.join(HERE, "summarize_basis.py"), raw, out, "--bench", bench], check=True)
txt = open(os.path.join(out, "tables.md")).read()
ok = True
for w, cd, n in (("494", "cur", 48), ("1004", "cur", 24), ("104", "bench", 48)):
    line = next(l for l in txt.splitlines() if l.startswith(f"| {w} (key"))
    cells = [c.strip() for c in line.split("|")]
    good = cells[2] == cd and int(cells[3]) == n and cells[4] == cells[5] == cells[6] == "0.0e+00"
    print("PASS" if good else "FAIL", "regression row", line[:90])
    ok &= good
# bits at alpha 1.0, window 494, cur: 3e6 / 1 / 1e6 = 3.00 bits; ratio sqrt(eO2 / dn2) = sqrt(1e3 / 4e3) = 0.5
row = next(l for l in txt.splitlines() if l.startswith("| cur |") and "3.00 / 0.50" in l)
print("PASS pooled bits / ratio at alpha 1"); 
for sec in ("B.0", "B.1", "B.2", "B.3", "B.4", "(iii)"):
    good = sec in txt
    print("PASS" if good else "FAIL", "section", sec)
    ok &= good
print("TEST", "ALL PASSED" if ok else "FAILED", tmp)
sys.exit(0 if ok else 1)
