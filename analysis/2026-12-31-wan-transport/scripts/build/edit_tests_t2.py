"""Brief T2: section "wire2-glue" of tests/test_xdc_codec.py (with a harness of several bucket groups) and section
"wire-glue" of tests/test_xdc_adam.py."""
import hashlib
import sys

B = "/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/t-build"


def edit(path, pairs):
    s = open(path).read()
    for old, new in pairs:
        n = s.count(old)
        assert n == 1, (path, n, old[:100])
        s = s.replace(old, new)
    open(path, "w").write(s)
    print("edited", path)


sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
edit(sys.argv[1] + "/tests/test_xdc_codec.py", [
    ('''def fake_model():
    names = list(SHAPES)
''', '''def fake_model(ngroups=1):
    names = list(SHAPES)
    offs = []
'''),
    ('''        mp.main_grad = grad_data[off : off + r * c].view(r, c)
        off += r * c
        models.append(mp)
        torch.manual_seed(7)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
    muon = make_muon(mains, mains[2], QKV)''', '''        mp.main_grad = grad_data[off : off + r * c].view(r, c)
        offs.append(off)
        off += r * c
        models.append(mp)
        torch.manual_seed(7)
        mains.append(torch.nn.Parameter(0.02 * torch.randn(r, c, device=DEV)))
    muon = make_muon(mains, mains[2], QKV)'''),
    ('''        intra_distributed_optimizer_instance_group=INTRA,
    )
    return names, models, mains, muon, opt, group, grad_data


def same_on_both(x):''', '''        intra_distributed_optimizer_instance_group=INTRA,
    )
    if ngroups > 1:  # brief T2: the parameters in ngroups bucket groups, each a slice of the same buffer
        per = -(-len(names) // ngroups)
        group = []
        for i in range(0, len(names), per):
            a = 0 if i == 0 else offs[i]
            b = total if i + per >= len(names) else offs[i + per]
            group.append(SimpleNamespace(
                buckets=[SimpleNamespace(grad_data=grad_data[a:b], params_list=models[i : i + per])],
                cached_grad_buffer_shard_list=[None],
                intra_distributed_optimizer_instance_size=1,
                intra_distributed_optimizer_instance_rank=0,
                inter_distributed_optimizer_instance_group=dist.group.WORLD,
                intra_distributed_optimizer_instance_group=INTRA,
            ))
    return names, models, mains, muon, opt, group, grad_data


def same_on_both(x):'''),
    ('''             applied=False, micro=None, state=False, poison=False, scheme=("B", 1.4), probe=None, zero_eps=False):
''', '''             applied=False, micro=None, state=False, poison=False, scheme=("B", 1.4), probe=None, zero_eps=False,
             ngroups=1):
'''),
    ('''    hold_step = getattr(M, "hold_step", lambda: False)
    names, models, mains, muon, opt, group, grad_data = fake_model()
    sp, sp_t = None, [0]''', '''    hold_step = getattr(M, "hold_step", lambda: False)
    names, models, mains, muon, opt, group, grad_data = fake_model(ngroups)
    sp, sp_t = None, [0]'''),
    ('''        M.on_grad_sync(group, dist.ReduceOp.SUM)
        if t >= 1:  # section 25: acc after the exchange''', '''        if isinstance(group, list):  # brief T2: every group's hook and all-reduce in turn; the last all-reduce below
            for gq in group[:-1]:
                M.on_grad_sync(gq, dist.ReduceOp.SUM)
                dist.all_reduce(gq.buckets[0].grad_data)
            M.on_grad_sync(group[-1], dist.ReduceOp.SUM)
        else:
            M.on_grad_sync(group, dist.ReduceOp.SUM)
        if t >= 1:  # section 25: acc after the exchange'''),
    ('''        dist.all_reduce(grad_data)
        if lk is not None and t >= 1 and cdc._link_now() == "lost":''', '''        dist.all_reduce(group[-1].buckets[0].grad_data if isinstance(group, list) else grad_data)
        if lk is not None and t >= 1 and cdc._link_now() == "lost":'''),
    ('''def main():
    global INTRA
''', '''R1_MODULE = os.environ.get("XDC_R1_MODULE", "%s/xdc_codec.r1.py")
R1_SHA256 = "%s"  # the module of brief T's round one


def test_wire2_glue():
    """Brief T2: the wire options demand, group, once, esc, in a harness of three bucket groups. No option = round one's
    module, bitwise (same harness, wire 1). Every option alone and all together (B1.4 + EF; and 5:acc:lag:1): decoded
    sums, momenta, weights bitwise equal to the emulator's run at every step, every CSV column but the timings, and with
    wire=2 zero elements differing from the emulator's all-reduces; once: one blocking wait for the head per step."""
    import hashlib

    steps, ng = 9, 3
    keep = [f for f in X.LOG_FIELDS if f not in ("sec_hook", "sec_opt")]
    keep_lag = [f for f in keep if f != "basis_mismatch"]
    wkeep = ("step", "instance", "frames", "values", "head_values", "tx_head", "tx_bulk", "rx_head", "rx_bulk", "mism", "bad")
    r1, info = None, "missing"
    if os.path.exists(R1_MODULE):
        info = hashlib.sha256(open(R1_MODULE, "rb").read()).hexdigest()
        if info == R1_SHA256:
            spec_o = importlib.util.spec_from_file_location("xdc_codec_r1", R1_MODULE)
            r1 = importlib.util.module_from_spec(spec_o)
            spec_o.loader.exec_module(r1)
    check("module of brief T round one loaded (no-option comparison)", r1 is not None, f"{R1_MODULE}: {info[:16]}")
    vals = sum(r * c for r, c in SHAPES.values())
    for name, link in (("B1.4 + EF", None), ("5:acc:lag:1", "5:acc:lag:1")):
        tg = "lag1" if link else "plain"
        ref = run_link(f"t2-{tg}-off", steps, link=link, ngroups=ng)
        one = run_link(f"t2-{tg}-off1", steps, link=link)
        check(f"emulator, {name}: three bucket groups = one group (decoded sums, momenta, weights, CSV)",
              same_run(ref["rec"], one["rec"]) and same_rows(ref["rows"], one["rows"], keep))
        N = run_link(f"t2-{tg}-w1", steps, link=link, extra={"wire": 1}, ngroups=ng)
        if r1 is not None:
            P = run_link(f"t2-{tg}-r1", steps, link=link, extra={"wire": 1}, mod=r1, ngroups=ng)
            check(f"no option, {name}: decoded sums, momenta, weights bitwise = round one's module", same_run(N["rec"], P["rec"]))
            check(f"no option, {name}: every CSV column but timings = round one's module", same_rows(N["rows"], P["rows"], keep),
                  f"{len(N['rows'])} rows")
            wa, wb = read_csv(f"t2-{tg}-w1", "xdc_wire"), read_csv(f"t2-{tg}-r1", "xdc_wire")
            check(f"no option, {name}: wire CSV (fields, bytes per class, frames) = round one's module",
                  len(wa) == len(wb) == steps - 1 and list(wa[0]) == list(X.WIRE_FIELDS) and same_rows(wa, wb, wkeep)
                  and not os.path.exists(os.path.join(OUT, f"t2-{tg}-w1", f"xdc_wire_frames_r{RANK:03d}.csv")),
                  f"{len(wa)} rows, frames per step {wa[0]['frames'] if wa else '-'}")
        check(f"no option, {name}: decoded sums, momenta, weights bitwise = the emulator", same_run(N["rec"], ref["rec"]))
        plain_bytes = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in read_csv(f"t2-{tg}-w1", "xdc_wire"))
        for opts in ("demand", "group", "once", "esc", "demand,group,once,esc"):
            if opts == "group" and not link:
                continue
            for w in ((2, 1) if "," in opts else (2,)):
                tag = f"t2-{tg}-{opts.replace(',', '')}-wire{w}"
                R = run_link(tag, steps, link=link, extra={"wire": w, "wire_opts": opts}, ngroups=ng)
                lab = f"wire {w} [{opts}], {name}"
                check(f"{lab}: decoded sums, momenta, weights bitwise = the emulator every step", same_run(R["rec"], ref["rec"]),
                      f"{len(R['rec'])} steps")
                check(f"{lab}: every CSV column but timings = the emulator" + (" (basis comparison apart)" if link else ""),
                      same_rows(R["rows"], ref["rows"], keep_lag if link else keep), f"{len(R['rows'])} rows")
                ok = all(torch.equal(a[n]["A32"], b[n]["A32"]) and torch.equal(a[n]["eps32"], b[n]["eps32"])
                         for a, b in zip(R["info"], ref["info"]) for n in a)
                check(f"{lab}: own gradients and eps bitwise = the emulator", ok)
                check(f"{lab}: momentum / basis comparison flags all 0, sums / momenta / bases the same on both",
                      R["flags_ok"] and R["ok_sum"] and R["ok_mom"] and R["ok_basis"] and R["ok_w"])
                wr = read_csv(tag, "xdc_wire")
                ok = len(wr) == steps - 1 and list(wr[0]) == list(X.WIRE_FIELDS2) and all(
                    int(r["bad"]) == 0 and int(r["values"]) == vals and int(r["frames"]) == ng and int(r["tx_head"]) > 0
                    and int(r["q_head"]) > 0 and int(r["mism"]) == (0 if w == 2 else -1) for r in wr)
                if link:
                    ok = ok and all(int(r["tx_bulk"]) > 0 and int(r["q_bulk"]) > 0 for r in wr)
                nb = sum(int(r["tx_head"]) + int(r["tx_bulk"]) for r in wr)
                check(f"{lab}: wire CSV: a row per coded step, {ng} frames, bytes, no non-finite decode, mism "
                      f"{'0 in every step' if w == 2 else '-1 (not compared)'}", ok,
                      f"{8 * nb / max(vals * len(wr), 1):.2f} wire bits/value (one width per bin "
                      f"{8 * plain_bytes / max(vals * len(wr), 1):.2f}, entropy-counted {R['bits']:.2f}); mism {[r['mism'] for r in wr]}")
                waits = [int(r["waits"]) for r in wr]
                check(f"{lab}: blocking waits for the head per step = {1 if 'once' in opts else ng}",
                      all(x == (1 if "once" in opts else ng) for x in waits), f"{waits}")
                if "esc" in opts:
                    check(f"{lab}: escape packing is not longer than one width per bin", nb <= plain_bytes + 9 * 8 * len(wr) * 6 * 8,
                          f"{nb} against {plain_bytes} bytes")
                fr = read_csv(tag, "xdc_wire_frames")
                ncls = 2 if link else 1
                tx = [r for r in fr if r["dir"] == "tx"]
                rx = [r for r in fr if r["dir"] == "rx"]
                ok = len(tx) == ncls * ng * (steps - 1) and len(rx) == ng * (steps - 1) + (ng * (steps - 2) if link else 0) \\
                    and all(float(r["t_b"]) >= float(r["t_a"]) - 1e-3 for r in tx if r["t_b"] != "nan") \\
                    and sum(int(r["bytes"]) for r in tx) + 20 * len(tx) == sum(int(r["q_head"]) + int(r["q_bulk"]) for r in wr)
                check(f"{lab}: frame log: every frame sent and taken, bytes = the queued bytes of the wire CSV", ok,
                      f"{len(tx)} tx, {len(rx)} rx rows")
    for bad in (dict(wire_opts="once"), dict(wire=1, wire_opts="fast"), dict(wire=1, wire_opts="once,once")):
        try:
            X.configure("B", 1.4, None, ef=True, **bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    X._codec = None


def main():
    global INTRA
''' % (B, sha(B + "/xdc_codec.r1.py"))),
    ('''                     ("wire-glue", test_wire_glue),
''', '''                     ("wire-glue", test_wire_glue), ("wire2-glue", test_wire2_glue),
'''),
])

edit(sys.argv[1] + "/tests/test_xdc_adam.py", [
    ('''def run_alink(mod, spec, steps, tag, ef=False, link=None):
''', '''def run_alink(mod, spec, steps, tag, ef=False, link=None, wire=0):
'''),
    ('''    kw = {"link": link} if link else {}
    mod.configure(spec, out, diag_every=2, ef=ef, **kw)
    cdc = mod._codec
''', '''    kw = {"link": link} if link else {}
    if wire:  # brief T2
        kw["wire"] = wire
    mod.configure(spec, out, diag_every=2, ef=ef, **kw)
    cdc = mod._codec
    if wire:  # the connection xdc_codec's wire option would give
        from megatron.core.optimizer import xdc_wire

        cdc.wx = xdc_wire.connect_pair(dist.group.WORLD, "lo")
'''),
    ('''    mod.finish()
    R["rows"] = read_csv(tag, "xdc_adam")
    R["cdc"], R["adam"], R["mains"] = cdc, adam, mains
''', '''    mod.finish()
    if wire:
        cdc.wx.close()
    R["rows"] = read_csv(tag, "xdc_adam")
    R["cdc"], R["adam"], R["mains"] = cdc, adam, mains
'''),
    ('''def main():
    global INTRA
''', '''ORIG_ADAM = os.environ.get("XDC_ORIG_ADAM", "%s/xdc_adam.orig.py")
ORIG_ADAM_SHA256 = "%s"  # the module before brief T2


def test_wire_glue():
    """Brief T2 (R4): scheme S with lag:1 as packed bytes over a TCP connection between the two processes. Option off =
    the module before brief T2, bitwise. Wire on: the sum after the all-reduce, Adam's m, v and weights bitwise equal to
    the emulator's run at every step, every CSV column but the timings, and with wire=2 zero elements differing from the
    emulator's all-reduce of the two late messages."""
    import importlib.util

    steps = LINK_STEPS
    orig, info = None, "missing"
    if os.path.exists(ORIG_ADAM):
        info = hashlib.sha256(open(ORIG_ADAM, "rb").read()).hexdigest()
        if info == ORIG_ADAM_SHA256:
            spec_o = importlib.util.spec_from_file_location("megatron.core.optimizer.xdc_adam_t1", ORIG_ADAM)
            orig = importlib.util.module_from_spec(spec_o)
            spec_o.loader.exec_module(orig)
    check("xdc_adam module before brief T2 loaded (wire off comparison)", orig is not None, f"{ORIG_ADAM}: {info[:16]}")
    for ef, link in ((True, "lag:1"), (False, "lag:1"), (True, None)):
        nm = f"S{' + EF' if ef else ''} {link or 'on time'}"
        tg = f"t2-S{'ef' if ef else ''}-{'lag1' if link else 'now'}"
        E = run_alink(XA, "S", steps, tg, ef=ef, link=link)
        if orig is not None:
            O = run_alink(orig, "S", steps, tg + "-orig", ef=ef, link=link)
            same = same_states(E, O) and all(torch.equal(x, y) for x, y in zip(E["sum"], O["sum"]))
            same &= len(E["rows"]) == len(O["rows"]) and all(r[k] == q[k] for r, q in zip(E["rows"], O["rows"]) for k in CSV_KEEP)
            check(f"wire off, {nm}: = the module before brief T2 bitwise (sums, Adam's m, v, weights; CSV but timings)", same)
        coded = sum(numel(s) if n not in PIECE else PIECE[n][1] - PIECE[n][0] for n, s in ASHAPES.items() if numel(s) >= XA.MIN_VALUES)
        for w in (2, 1):
            R = run_alink(XA, "S", steps, f"{tg}-wire{w}", ef=ef, link=link, wire=w)
            check(f"wire {w}, {nm}: the sum after the all-reduce bitwise = the emulator's every step",
                  len(R["sum"]) == steps and all(torch.equal(x, y) for x, y in zip(R["sum"], E["sum"])))
            check(f"wire {w}, {nm}: Adam's m, v and weights bitwise = the emulator's every step", same_states(R, E))
            check(f"wire {w}, {nm}: every CSV column but timings = the emulator's",
                  len(R["rows"]) == len(E["rows"]) and all(r[k] == q[k] for r, q in zip(R["rows"], E["rows"]) for k in CSV_KEEP),
                  f"{len(R['rows'])} rows")
            wr = read_csv(f"{tg}-wire{w}", "xdc_adam_wire")
            ok = len(wr) == steps - 1 and all(int(r["frames"]) == 1 and int(r["values"]) == coded and int(r["bytes"]) > coded // 8
                                              and int(r["mism"]) == (0 if w == 2 else -1) for r in wr)
            check(f"wire {w}, {nm}: wire CSV: a frame per coded step, {coded} values, mism "
                  f"{'0 in every step' if w == 2 else '-1 (not compared)'}", ok,
                  f"{8 * sum(int(r['bytes']) for r in wr) / max(coded * len(wr), 1):.3f} wire bits per value; mism {[r['mism'] for r in wr]}")
            fr = read_csv(f"{tg}-wire{w}", "xdc_adam_frames")
            check(f"wire {w}, {nm}: frame log: {steps - 1} sent, {steps - 2 if link else steps - 1} taken (lag: one step after)",
                  sum(r["dir"] == "tx" for r in fr) == steps - 1 and sum(r["dir"] == "rx" for r in fr) == (steps - 2 if link else steps - 1)
                  and all(int(r["seq"]) == XA.WIRE_SEQ for r in fr))
    for bad in (dict(scheme="S", link="lag:2", wire=1), dict(scheme="Q:4", link="lag:1", wire=1),
                dict(scheme="S", link="lag:1", wire=3), dict(scheme="S", link="own:1", wire=1)):
        try:
            XA.configure(**bad)
            ok = False
        except ValueError:
            ok = True
        check(f"configure refuses {bad}", ok)
    XA._codec = None


def main():
    global INTRA
''' % (B, sha(B + "/xdc_adam.orig.py"))),
    ('''                     ("link-parse", test_link_parse), ("link-glue", test_link_glue)):
''', '''                     ("link-parse", test_link_parse), ("link-glue", test_link_glue), ("wire-glue", test_wire_glue)):
        if os.environ.get("XDC_TEST_ONLY") and name not in os.environ["XDC_TEST_ONLY"].split(","):  # brief T2: named sections
            continue
'''),
])
