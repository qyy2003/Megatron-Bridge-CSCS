"""Brief T: section "wire-glue" of tests/test_xdc_codec.py."""
import sys

p = sys.argv[1] + "/tests/test_xdc_codec.py"
s = open(p).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)


rep('''def main():
    global INTRA
''', '''MAIN_MODULE = os.environ.get("XDC_MAIN_MODULE", "/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build/xdc_codec.orig.py")
MAIN_SHA256 = "MAINSHA"  # the module of main fa10766 (before brief T)


def load_main_module():
    import hashlib

    if not os.path.exists(MAIN_MODULE):
        return None, "missing"
    sha = hashlib.sha256(open(MAIN_MODULE, "rb").read()).hexdigest()
    if sha != MAIN_SHA256:
        return None, f"sha256 {sha[:16]}"
    spec_o = importlib.util.spec_from_file_location("xdc_codec_main", MAIN_MODULE)
    mod = importlib.util.module_from_spec(spec_o)
    spec_o.loader.exec_module(mod)
    return mod, sha[:16]


def test_wire_glue():
    """Brief T (analysis/2026-12-31-wan-transport): the exchange as packed bytes over TCP between the two processes.
    Option off = the module before brief T, bitwise. Wire on (B1.4 + EF; and 5:acc:lag:1): decoded sums, momenta, weights
    bitwise equal to the emulator's run at every step, every CSV column but the timings equal (the basis comparison of a
    lag run's last diagnostic step is not made: its state update waits for a bulk that the next step would fetch), and,
    with wire=2, zero elements differing from the emulator's all-reduces (view sum, pure messages' sum, steps)."""
    steps = 9
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    keep_lag = [f for f in keep if f != "basis_mismatch"]
    old, info = load_main_module()
    check("module of main fa10766 loaded (wire off comparison)", old is not None, f"{MAIN_MODULE}: {info}")
    for name, link in (("B1.4 + EF", None), ("5:acc:lag:1", "5:acc:lag:1")):
        tg = "lag1" if link else "plain"
        ref = run_link(f"t-{tg}-off", steps, link=link)
        if old is not None:
            P = run_link(f"t-{tg}-main", steps, link=link, mod=old)
            check(f"wire off, {name}: decoded sums, momenta, weights bitwise = main's module", same_run(ref["rec"], P["rec"]))
            check(f"wire off, {name}: every CSV column but timings = main's module", same_rows(ref["rows"], P["rows"], keep),
                  f"{len(ref['rows'])} rows")
            ok = all(torch.equal(a[n]["view16"], b[n]["view16"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                     for a, b in zip(ref["info"], P["info"]) for n in a)
            check(f"wire off, {name}: buffer values as sent and eps bitwise = main's module", ok)
        for w in (2, 1):
            R = run_link(f"t-{tg}-wire{w}", steps, link=link, extra={"wire": w})
            check(f"wire {w}, {name}: decoded sums, momenta, weights bitwise = the emulator every step", same_run(R["rec"], ref["rec"]),
                  f"{len(R['rec'])} steps")
            check(f"wire {w}, {name}: every CSV column but timings = the emulator" + (" (basis comparison apart)" if link else ""),
                  same_rows(R["rows"], ref["rows"], keep_lag if link else keep), f"{len(R['rows'])} rows")
            ok = all(torch.equal(a[n]["A32"], b[n]["A32"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                     for a, b in zip(R["info"], ref["info"]) for n in a)
            check(f"wire {w}, {name}: own gradients and eps (= input - own message as sent) bitwise = the emulator", ok)
            check(f"wire {w}, {name}: momentum / basis comparison flags all 0, sums / momenta / bases the same on both",
                  R["flags_ok"] and R["ok_sum"] and R["ok_mom"] and R["ok_basis"] and R["ok_w"])
            wr = read_csv(f"t-{tg}-wire{w}", "xdc_wire")
            vals = sum(r * c for r, c in SHAPES.values())
            ok = len(wr) == steps - 1 and all(int(r["bad"]) == 0 and int(r["values"]) == vals and int(r["tx_head"]) > 0
                                              and int(r["rx_head"]) > 0 for r in wr)
            if link:
                ok = ok and all(int(r["tx_bulk"]) > 0 for r in wr) and sum(int(r["rx_bulk"]) for r in wr) > 0 \\
                    and all(0 < int(r["head_values"]) < vals for r in wr)
            else:
                ok = ok and all(int(r["tx_bulk"]) == 0 and int(r["rx_bulk"]) == 0 for r in wr)
            nb = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in wr)
            check(f"wire {w}, {name}: wire CSV: one row per coded step, bytes in both classes as expected, no non-finite decode", ok,
                  f"{len(wr)} rows, {8 * nb / max(vals * len(wr), 1):.2f} wire bits/value against {R['bits']:.2f} entropy-counted")
            if w == 2:
                check(f"wire 2, {name}: 0 elements differ from the emulator's all-reduces (view sum"
                      + (", pure messages' sum" if link else "") + ", steps) in every step",
                      len(wr) > 0 and all(int(r["mism"]) == 0 for r in wr), f"mism {[int(r['mism']) for r in wr]}")
            else:
                check(f"wire 1, {name}: no comparison all-reduce (mism -1)", all(int(r["mism"]) == -1 for r in wr))
    for bad in (dict(wire=1, clock="2:5:burst"), dict(wire=1, link="5:acc:lag:2"), dict(wire=1, link="5:acc:per:2"),
                dict(wire=1, lean=True), dict(wire=3), dict(wire_schedule="/x")):
        try:
            X.configure("B", 1.4, None, ef=True, **bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    X._codec = None


def main():
    global INTRA
''')
rep('''                     ("leanlag-pure", test_leanlag_pure), ("leanlag-glue", test_leanlag_glue),
''', '''                     ("leanlag-pure", test_leanlag_pure), ("leanlag-glue", test_leanlag_glue),
                     ("wire-glue", test_wire_glue),
''')
import hashlib
s = s.replace("MAINSHA", hashlib.sha256(open("/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build/xdc_codec.orig.py", "rb").read()).hexdigest())
open(p, "w").write(s)
print("edited", p)
s = open(p).read()
rep('''        if PART and (name in PART2) != (PART.split("/")[0] == "2"):  # brief L13: the other part's section
            continue
''', '''        if PART and (name in PART2) != (PART.split("/")[0] == "2"):  # brief L13: the other part's section
            continue
        if os.environ.get("XDC_TEST_ONLY") and name not in os.environ["XDC_TEST_ONLY"].split(","):  # brief T: named sections
            continue
''')
open(p, "w").write(s)
