"""Brief T: unit tests of megatron/core/optimizer/xdc_wire.py that need no GPU and no Megatron (packing, frames over a
socket pair, the limited link). Run: python tests/test_xdc_wire.py <path to xdc_wire.py>. The codec-level tests (decode
of the wire bytes = the emulator's decoded message, bitwise; option off = the module without it) are section "wire" of
tests/test_xdc_codec.py (GPU, two processes)."""
import importlib.util
import json
import os
import socket
import sys
import tempfile
import threading
import time

import torch

spec = importlib.util.spec_from_file_location("xdc_wire", sys.argv[1])
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
FAIL = 0


def check(name, ok, info=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"CHECK {'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


def test_pack():
    g = torch.Generator().manual_seed(1)
    for w in (1, 2, 3, 5, 8, 13, 31):
        for n in (1, 7, 8, 9, 1000):
            v = torch.randint(0, 2**w, (n,), generator=g, dtype=torch.int64)
            b = W.pack_values(v, w)
            ok = b.numel() == W.packed_bytes(n, w) == (n * w + 7) // 8 and torch.equal(W.unpack_values(b, n, w), v)
            if not ok:
                check(f"pack w{w} n{n}", False)
                return
    check("pack_values / unpack_values round trip, widths 1..31", True)
    old = W.PACK_ROWS
    W.PACK_ROWS = 64  # several packing calls
    v = torch.randint(0, 8, (1000,), generator=g, dtype=torch.int64)
    b = W.pack_values(v, 3)
    check("chunked packing", b.numel() == W.packed_bytes(1000, 3) and torch.equal(W.unpack_values(b, 1000, 3), v))
    W.PACK_ROWS = old
    m, n, nb = 12, 40, 8
    bmap = torch.minimum(torch.arange(m).unsqueeze(1).expand(m, n), torch.arange(n).unsqueeze(0).expand(m, n)) % 7  # bin 7 empty
    q = torch.randint(-300, 300, (m, n), generator=g, dtype=torch.int32)
    q[bmap == 3] = 5  # width 0
    q[0, 0] = -(2**30)
    rng = W.bin_ranges(q, bmap, nb).tolist()
    nvals = [int((bmap == b).sum()) for b in range(nb)]
    out = torch.full((m, n), 77, dtype=torch.int32)
    tot = 0
    for bins in (range(0, 4), range(4, 8)):
        meta, data = W.pack_part(q, bmap, bins, rng)
        buf = torch.cat(data) if data else torch.empty(0, dtype=torch.uint8)
        tot += buf.numel()
        off, moff = W.unpack_part(buf, 0, meta, 0, out, bmap, bins, nvals)
        ok = off == buf.numel() and moff == len(meta)
    check("pack_part / unpack_part by bin (empty bin, width 0, large range)", ok and torch.equal(out, q), f"{tot} bytes for {m * n} values")


def pair(seg=None, share=1.0):
    ls = socket.socket(); ls.bind(("127.0.0.1", 0)); ls.listen(1)
    a = socket.create_connection(ls.getsockname()); b, _ = ls.accept(); ls.close()
    return W.Link(a, W.Shaper(seg or [], share), "a"), W.Link(b, W.Shaper(seg or [], share), "b")


def test_frames():
    A, B = pair()
    big = os.urandom(3_000_000)
    small = os.urandom(1000)
    evb = A.send(W.BULK, 5, 0, 0, [big[:1_000_000], big[1_000_000:]])
    evh = A.send(W.HEAD, 6, 0, 0, [small])
    evz = A.send(W.HEAD, 6, 0, 1, [])
    B.send(W.HEAD, 6, 1, 0, [small[::-1]])
    h, _, _ = B.recv(W.HEAD, 6, 0)
    z, _, _ = B.recv(W.HEAD, 6, 1)
    bk, _, _ = B.recv(W.BULK, 5, 0)
    h2, _, _ = A.recv(W.HEAD, 6, 0)
    A.wait_sent(evb), A.wait_sent(evh), A.wait_sent(evz)
    check("frames: two classes, both directions, empty frame", bytes(h) == small and len(z) == 0 and bytes(bk) == big and bytes(h2) == small[::-1])
    n_over = (len(big) // W.CHUNK + 6) * W.CHUNK_HDR.size + W.FRAME_HDR.size
    check("frames: byte counters", A.tx[W.BULK] >= len(big) + W.FRAME_HDR.size and A.tx[W.BULK] <= len(big) + n_over and B.rx[W.BULK] == A.tx[W.BULK] and B.rx[W.HEAD] == A.tx[W.HEAD])
    A.close(), B.close()
    try:
        B.recv(W.HEAD, 99, 0, timeout=5)
        check("recv after the partner closed raises", False)
    except RuntimeError:
        check("recv after the partner closed raises", True)


def test_shaper():
    # capacity: bytes over time against the schedule; 8 Mbit/s = 1e6 bytes/s, share 0.5 -> 5e5 bytes/s
    seg = [dict(step=1, rate=0.0, delay=0.0, outage=None), dict(step=2, rate=1e6, delay=0.0, outage=None),
           dict(step=3, rate=1e6, delay=0.2, outage=None), dict(step=4, rate=1e6, delay=0.0, outage=(0.1, 0.4))]
    A, B = pair(seg, 0.5)
    payload = os.urandom(400_000)
    for L in (A, B):
        L.shaper.set_step(1, time.monotonic())
    t0 = time.monotonic()
    A.send(W.HEAD, 1, 0, 0, [payload]); B.recv(W.HEAD, 1, 0)
    check("unlimited: 400 kB in < 0.2 s", time.monotonic() - t0 < 0.2, f"{time.monotonic() - t0:.3f} s")
    for L in (A, B):
        L.shaper.set_step(2, time.monotonic())
    b0, x0 = A.busy(), A.tx[W.HEAD]
    t0 = time.monotonic()
    A.send(W.HEAD, 2, 0, 0, [payload]); B.recv(W.HEAD, 2, 0)
    dt = time.monotonic() - t0
    nbytes = A.tx[W.HEAD] - x0
    want = nbytes / 5e5
    busy = A.busy() - b0
    check("capacity: transfer time = bytes / capacity within 5%", abs(dt / want - 1) < 0.05, f"{dt:.3f} s, bytes / capacity {want:.3f} s")
    check("capacity: logged busy time = bytes / capacity within 5%", abs(busy / want - 1) < 0.05, f"busy {busy:.3f} s")
    # head goes before a bulk in flight
    t0 = time.monotonic()
    A.send(W.BULK, 2, 0, 1, [payload])
    time.sleep(0.2)
    A.send(W.HEAD, 2, 0, 2, [payload[:50_000]])
    _, _, _ = B.recv(W.HEAD, 2, 2)
    t_head = time.monotonic() - t0
    B.recv(W.BULK, 2, 1)
    t_bulk = time.monotonic() - t0
    check("priority: head of 50 kB sent during a bulk arrives 0.1 s after it was queued", 0.28 < t_head < 0.34, f"head at {t_head:.3f} s")
    check("priority: the bulk ends at (400 + 50 kB) / capacity", abs(t_bulk / 0.9 - 1) < 0.05, f"bulk at {t_bulk:.3f} s")
    A.close(), B.close()
    A, B = pair(seg, 0.5)
    for L in (A, B):
        L.shaper.set_step(3, time.monotonic())
    t0 = time.monotonic()
    A.send(W.HEAD, 3, 0, 0, [payload[:100_000]]); B.recv(W.HEAD, 3, 0)
    dt = time.monotonic() - t0
    check("delay: 100 kB at 0.5 MB/s + 200 ms one way", abs(dt - 0.4) < 0.03, f"{dt:.3f} s")
    for L in (A, B):
        L.shaper.set_step(4, time.monotonic())
    t0 = time.monotonic()
    A.send(W.HEAD, 4, 0, 0, [payload[:100_000]]); B.recv(W.HEAD, 4, 0)
    dt = time.monotonic() - t0
    check("outage: 0.1 s of transfer, 0.4 s dark, the rest", abs(dt - 0.6) < 0.04, f"{dt:.3f} s")
    A.close(), B.close()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"segments": [{"step": 560, "mbit": 80, "delay_ms": 5}, {"step": 501, "mbit": None}, {"step": 620, "mbit": 8, "outage_s": [1, 2]}]}, f)
    s = W.load_schedule(f.name)
    os.unlink(f.name)
    sh = W.Shaper(s, 0.25)
    sh.set_step(500, 0.0); r0 = sh.rate
    sh.set_step(559, 0.0); r1 = sh.rate
    sh.set_step(560, 0.0); r2, d2 = sh.rate, sh.delay
    sh.set_step(700, 0.0); r3, o3 = sh.rate, sh.outage
    check("schedule file", (r0, r1, r2, d2, r3, o3) == (0.0, 0.0, 2.5e6, 0.005, 2.5e5, (1.0, 2.0)) and sh.uses_delay)


def test_t2():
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
    ok = all(abs(done[(i, 0)] / want_h - 1) < 0.25 for i in (0, 1)) and all(abs(done[(i, 1)] / want_b - 1) < 0.05 for i in (0, 1)) \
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
    rows = open(path).read().strip().split("\n")
    ok = len(rows) == 3 and rows[0] == ",".join(W.FRAME_FIELDS) and rows[1].startswith("tx,2,0,0,10,") and rows[2].startswith("rx,2,0,0,10,") \
        and len(fl.rows) == 1 and abs(float(rows[1].split(",")[6]) - time.time()) < 5
    fl.flush(path)
    ok &= len(open(path).read().strip().split("\n")) == 4 and not fl.rows
    check("T2 frame log: rows of finished steps, the written time of a sent frame, the rest at the end", ok)
    for A, B in L:
        A.close(); B.close()
    W.FAST = False


test_pack()
test_frames()
test_shaper()
test_t2()
print(f"xdc_wire CPU tests: {'ALL PASS' if FAIL == 0 else f'{FAIL} FAILED'}")
sys.exit(1 if FAIL else 0)
