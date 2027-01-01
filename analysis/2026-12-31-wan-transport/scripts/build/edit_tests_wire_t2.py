"""Brief T2: CPU tests of the second round of xdc_wire.py (appended to tests/test_xdc_wire.py)."""
import sys

p = sys.argv[1] + "/tests/test_xdc_wire.py"
s = open(p).read()
old = '''test_pack()
test_frames()
test_shaper()
'''
assert s.count(old) == 1
s = s.replace(old, '''def test_t2():
    """Brief T2: whole-byte paths, escape packing, the Adam part's sign packing, per-class shares, the frame log."""
    g = torch.Generator().manual_seed(3)
    ok = True
    for w in (1, 2, 4, 8, 3):
        for n in (1, 7, 8, 9, 1000, 12345):
            v = torch.randint(0, 2**w, (n,), generator=g, dtype=torch.int64)
            W.FAST = False
            a = W.pack_values(v, w)
            W.FAST = True
            b = W.pack_values(v, w)
            ok &= torch.equal(a, b) and torch.equal(W.unpack_values(b, n, w), v)
            W.FAST = False
            ok &= torch.equal(W.unpack_values(b, n, w), v)
    check("T2 whole-byte packing of widths 1, 2, 4, 8 = the general path's bytes, both unpack", ok)
    W.FAST = True
    NB, m, n = 8, 40, 300
    bmap = torch.randint(0, NB, (m, n), generator=g)
    bmap[bmap == 6] = 5  # bin 6 empty
    nv = [int((bmap == b).sum()) for b in range(NB)]
    ok, rates = True, []
    for trial, sd in enumerate((0.5, 0.5, 3.0, 40.0, 0.6, 1.0, 0.45)):
        q = (torch.randn(m, n, generator=g) * sd).round().int()
        if trial == 1:
            q[0, 0], q[3, 5] = 100000, -7000  # outliers far outside the histogram
        if trial == 4:
            q[bmap == 2] = 7  # a constant bin
        if trial == 5:
            q += 400  # everything outside the histogram: falls back to the full width
        rng = W.bin_ranges(q, bmap, NB)
        sel = W.choose_widths(W.bin_hists(q, bmap, NB)[None], rng[None])[0]
        for bins in (range(0, 4), range(4, NB), range(0, NB)):
            meta, data = W.pack_part_esc(q, bmap, bins, sel)
            buf = torch.cat(data) if data else torch.empty(0, dtype=torch.uint8)
            q2 = torch.full_like(q, -99)
            off, moff = W.unpack_part_esc(buf, 0, meta, 0, q2, bmap, bins, nv)
            msk = torch.zeros_like(bmap, dtype=torch.bool)
            for b in bins:
                msk |= bmap == b
            ok &= off == buf.numel() and moff == len(meta) and torch.equal(q2[msk], q[msk]) and bool((q2[~msk] == -99).all())
        plain = sum(x.numel() for x in W.pack_part(q, bmap, range(0, NB), rng.tolist())[1])
        ok &= buf.numel() <= plain
        if trial == 5:
            ok &= buf.numel() == plain and all(x[3] == W.PLAIN for x in sel)
        rates.append(f"{8 * buf.numel() / q.numel():.2f}/{8 * plain / q.numel():.2f}")
    check("T2 escape packing: round trip by bin sets, never longer than one width per bin", ok,
          "bits per value escape/plain: " + " ".join(rates))
    ok = True
    for f, rows, ncol, n in ((0, 5, 16, 80), (3, 5, 16, 70), (0, 1, 100, 100), (5, 2, 16, 20)):
        X = torch.randn(rows, ncol, generator=g)
        X[rows - 1] = 0.0  # a row without a value (scale 0)
        X[0, 7] = 0.0  # an exact zero in a row with a scale
        X[0, 8] = -0.0
        x = X.reshape(-1)[f : f + n].clone()
        Xr = W._rows(x, f, rows, ncol)
        cnt = torch.full((rows,), float(ncol), dtype=torch.float64)
        cnt[0] -= f
        cnt[-1] -= rows * ncol - f - n
        scale = (Xr.double().abs().sum(1, keepdim=True) / cnt[:, None]).float()
        xh = (torch.sign(Xr) * scale).reshape(-1)[f : f + n]  # xdc_adam.enc_s, then real()
        sc, bits, esc = W.pack_signs(xh, (f, rows, ncol))
        y = W.unpack_signs(sc, bits, esc, (f, rows, ncol), n)
        ok &= torch.equal(y.view(torch.int32), xh.view(torch.int32)) and bits.numel() == (n + 7) // 8 and sc.numel() == rows
    check("T2 sign packing of scheme S: x_hat bitwise (cut rows, zero rows, exact zeros, -0.0)", ok)
    # per-class shares: two pairs of one datacenter with different byte counts finish each class together
    seg = [dict(step=1, rate=1e6, delay=0.0, outage=None)]
    L = [pair(seg, 0.5), pair(seg, 0.5)]
    nbytes = ((30_000, 300_000), (90_000, 100_000))  # head, bulk bytes of pair 0 and pair 1
    tot = [sum(x[c] for x in nbytes) for c in (0, 1)]
    for (A, B), nb in zip(L, nbytes):
        A.shaper.set_shares([nb[0] / tot[0], nb[1] / tot[1]])
        A.shaper.set_step(1, time.monotonic())
    t0 = time.monotonic()
    done = {}
    for i, ((A, B), nb) in enumerate(zip(L, nbytes)):
        A.send(W.BULK, 1, 0, 0, [os.urandom(nb[1])])
        A.send(W.HEAD, 1, 0, 0, [os.urandom(nb[0])])

    def take(i, B):
        B.recv(W.HEAD, 1, 0)
        done[(i, 0)] = time.monotonic() - t0
        B.recv(W.BULK, 1, 0)
        done[(i, 1)] = time.monotonic() - t0

    th = [threading.Thread(target=take, args=(i, B)) for i, (A, B) in enumerate(L)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    want_h, want_b = tot[0] / 1e6, (tot[0] + tot[1]) / 1e6
    ok = all(abs(done[(i, 0)] / want_h - 1) < 0.25 for i in (0, 1)) and all(abs(done[(i, 1)] / want_b - 1) < 0.05 for i in (0, 1)) \\
        and abs(done[(0, 1)] / done[(1, 1)] - 1) < 0.03
    check("T2 shares by bytes per class: both pairs end the head at H / C and the bulk at (H + B) / C, within 3% of each other", ok,
          f"head {done[(0, 0)]:.3f} {done[(1, 0)]:.3f} s (H / C {want_h:.3f}), bulk {done[(0, 1)]:.3f} {done[(1, 1)]:.3f} s "
          f"((H + B) / C {want_b:.3f}); queued {L[0][0].queued} {L[1][0].queued}")
    ok = L[0][0].queued[0] == nbytes[0][0] + W.FRAME_HDR.size and L[0][0].queued[1] == nbytes[0][1] + W.FRAME_HDR.size
    check("T2 queued byte counters per class", ok)
    fl = W.FrameLog()
    A, B = L[0]
    ev = A.send(W.HEAD, 2, 0, 0, [b"x" * 10])
    fl.tx(2, 0, W.HEAD, 10, ev)
    buf, t_arr, waited = B.recv(W.HEAD, 2, 0)
    fl.rx(2, 0, W.HEAD, len(buf), time.time() - waited, t_arr, waited)
    fl.tx(3, 0, W.HEAD, 1, threading.Event())
    path = os.path.join(tempfile.mkdtemp(), "frames.csv")
    fl.flush(path, 3)
    rows = open(path).read().strip().split("\\n")
    ok = len(rows) == 3 and rows[0] == ",".join(W.FRAME_FIELDS) and rows[1].startswith("tx,2,0,0,10,") and rows[2].startswith("rx,2,0,0,10,") \\
        and len(fl.rows) == 1 and abs(float(rows[1].split(",")[6]) - time.time()) < 5
    fl.flush(path)
    ok &= len(open(path).read().strip().split("\\n")) == 4 and not fl.rows
    check("T2 frame log: rows of finished steps, the written time of a sent frame, the rest at the end", ok)
    for A, B in L:
        A.close(); B.close()
    W.FAST = False


test_pack()
test_frames()
test_shaper()
test_t2()
''')
open(p, "w").write(s)
print("edited", p)
