"""Brief T2: second round of xdc_wire.py (exact, unique replacements on round one's module)."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, (n, old[:100])
    s = s.replace(old, new)


rep('''holds from training step ``step`` until the next segment's; ``mbit`` = capacity per direction between the two
datacenters in Mbit/s (null or 0: unlimited), split between the rank pairs in proportion ``share`` (the rank's share
of the datacenter's coded values); ``outage_s``: no chunk leaves between t0 and t0 + dur seconds after the step's
start (the first exchange call of the step).
"""''', '''holds from training step ``step`` until the next segment's; ``mbit`` = capacity per direction between the two
datacenters in Mbit/s (null or 0: unlimited), split between the rank pairs in proportion ``share`` (the rank's share
of the datacenter's coded values); ``outage_s``: no chunk leaves between t0 and t0 + dur seconds after the step's
start (the first exchange call of the step).

Brief T2 (2027-01-01, second round; each piece is used only when its option is set in xdc_codec / xdc_adam):

- The link shared by demand: ``Shaper.set_shares`` gives a share per class (the rank's share of the datacenter's wire
  bytes of that class); a chunk of class c occupies the link for n / (C x share[c]) seconds. With the same total
  capacity every rank pair of a datacenter then needs the same time for a step's bytes of a class. The two classes
  of different pairs are not coordinated: while one pair still sends bulk and another already sends head, the sum of
  the pairs' rates can be above C for that time (pairs run in step, so this is short).
- Escape packing (``bin_hists``, ``choose_widths``, ``pack_part_esc``): per (part, bin) a window [lo, lo + 2^w - 2]
  of symbols is sent at w bits; the code 2^w - 1 marks a symbol outside, whose value q - qmin follows in a second
  field list at the full width W0 (bits of max - min) in the order of the marks. w and lo minimize
  n w + n_esc W0 over w = 1..8 from the bin's histogram of the symbols in [-255, 254]; w = 255: every symbol at W0
  (round one's packing), taken when that is not longer. Meta per (part, bin): qmin (int32), W0 (uint8), lo (int32),
  w (uint8), n_esc (uint32). Widths 1, 2, 4, 8 pack and unpack whole bytes (the same bit stream as the general path).
- Scheme S of the Adam part (``pack_signs``): per piece the row scales (fp32), one sign bit per value and the
  positions (int32) of exact zeros in rows whose scale is not 0; ``unpack_signs`` returns x_hat bitwise.
- ``FrameLog``: one CSV row per frame sent (queued, last byte written) and per frame taken (needed, arrived, waited).
"""''')

rep('''def pack_values(v: torch.Tensor, w: int) -> torch.Tensor:
    """v: (N,) int64 with 0 <= v < 2^w -> uint8 tensor of ceil(N w / 8) bytes."""
    n = v.numel()
    if w == 0 or n == 0:
        return torch.empty(0, dtype=torch.uint8, device=v.device)
''', '''FAST = False  # brief T2: whole-byte paths for w = 1, 2, 4, 8 (same bytes as the general path); set by the callers


def pack_values(v: torch.Tensor, w: int) -> torch.Tensor:
    """v: (N,) int64 with 0 <= v < 2^w -> uint8 tensor of ceil(N w / 8) bytes."""
    n = v.numel()
    if w == 0 or n == 0:
        return torch.empty(0, dtype=torch.uint8, device=v.device)
    if FAST and w in (1, 2, 4, 8):
        b = v.to(torch.uint8)
        if w == 8:
            return b
        per = 8 // w
        pad = (-n) % per
        if pad:
            b = torch.cat([b, torch.zeros(pad, dtype=torch.uint8, device=v.device)])
        sh = torch.arange(0, 8, w, device=v.device, dtype=torch.uint8)
        return (b.view(-1, per) << sh).sum(1, dtype=torch.uint8)
''')

rep('''    if w == 0 or n == 0:
        return torch.zeros(n, dtype=torch.int64, device=b.device)
    sh8 = torch.arange(8, device=b.device)''', '''    if w == 0 or n == 0:
        return torch.zeros(n, dtype=torch.int64, device=b.device)
    if FAST and w in (1, 2, 4, 8):
        if w == 8:
            return b[:n].long()
        sh = torch.arange(0, 8, w, device=b.device, dtype=torch.uint8)
        return ((b[: (n * w + 7) // 8].unsqueeze(1) >> sh) & ((1 << w) - 1)).reshape(-1)[:n].long()
    sh8 = torch.arange(8, device=b.device)''')

rep('''# ---------------------------------------------------------------------------------------------
# Limited link
# ---------------------------------------------------------------------------------------------
''', '''# ---- brief T2: escape packing ----

HMAX = 512  # histogram buckets: symbols -255..254 in buckets 1..510, everything below / above in 0 / 511
ESC_META = struct.Struct("<iBiBI")  # qmin, W0, lo, w (255: no escape code), escapes
PLAIN = 255


def bin_hists(q: torch.Tensor, bmap: torch.Tensor, nb: int) -> torch.Tensor:
    """(nb, HMAX) int64: per rank bin the counts of the symbols, clamped to the buckets."""
    idx = bmap.reshape(-1).long() * HMAX + (q.reshape(-1).long() + HMAX // 2).clamp_(0, HMAX - 1)
    return torch.bincount(idx, minlength=nb * HMAX).view(nb, HMAX)


def choose_widths(hist: torch.Tensor, rng: torch.Tensor) -> list:
    """hist: (P, nb, HMAX), rng: (P, 2, nb) (bin_ranges), both on the CPU. Per (part, bin) the list [qmin, W0, lo, w,
    escapes] with the fewest bits n w + escapes W0 (w = PLAIN: n W0)."""
    hist, rng = hist.long(), rng.long()
    mn, mx = rng[:, 0], rng[:, 1]
    empty = mx < mn
    mn = torch.where(empty, torch.zeros_like(mn), mn)
    d = torch.where(empty, torch.zeros_like(mx), mx - mn)
    W0 = sum(((d >> k) > 0).long() for k in range(33))
    n = hist.sum(-1)
    best = n * W0
    bw = torch.full_like(W0, PLAIN)
    blo = torch.zeros_like(W0)
    besc = torch.zeros_like(W0)
    cs = torch.nn.functional.pad(hist[..., 1 : HMAX - 1].cumsum(-1), (1, 0))  # (P, nb, HMAX - 1)
    for w in range(1, 9):
        s = (1 << w) - 1
        cover, a = (cs[..., s:] - cs[..., :-s]).max(-1)
        cost = n * w + (n - cover) * W0
        take = cost < best
        best = torch.where(take, cost, best)
        bw = torch.where(take, torch.full_like(bw, w), bw)
        blo = torch.where(take, a + 1 - HMAX // 2, blo)
        besc = torch.where(take, n - cover, besc)
    return torch.stack([mn, W0, blo, bw, besc], -1).tolist()


def pack_part_esc(q: torch.Tensor, bmap: torch.Tensor, bins: range, sel: list):
    """Symbols of the bins ``bins`` of one part, sel = choose_widths(...)[part]. Returns (meta bytes, [uint8 tensors])."""
    meta, data = bytearray(), []
    for b in bins:
        qmin, W0, lo, w, nesc = sel[b]
        meta += ESC_META.pack(qmin, W0, lo, w, nesc)
        if W0 == 0:
            continue
        v = q[bmap == b].long()
        if w == PLAIN:
            data.append(pack_values(v - qmin, W0))
            continue
        s = (1 << w) - 1
        c = v - lo
        esc = (c < 0) | (c >= s)
        data.append(pack_values(torch.where(esc, torch.full_like(c, s), c), w))
        if nesc:
            data.append(pack_values((v - qmin)[esc], W0))
    return bytes(meta), data


def unpack_part_esc(buf: torch.Tensor, off: int, meta: bytes, moff: int, q: torch.Tensor, bmap: torch.Tensor, bins: range,
                    nvals: List[int]):
    """Inverse of pack_part_esc into q (int32, m x n; other bins untouched). Returns (new data offset, new meta offset)."""
    for b in bins:
        qmin, W0, lo, w, nesc = ESC_META.unpack_from(meta, moff)
        moff += ESC_META.size
        n = int(nvals[b])
        if n == 0:
            continue
        if W0 == 0:
            q[bmap == b] = qmin
            continue
        if w == PLAIN:
            nb = packed_bytes(n, W0)
            q[bmap == b] = (unpack_values(buf[off : off + nb], n, W0) + qmin).to(q.dtype)
            off += nb
            continue
        nb = packed_bytes(n, w)
        c = unpack_values(buf[off : off + nb], n, w)
        off += nb
        vals = c + lo
        if nesc:
            nb = packed_bytes(nesc, W0)
            vals[c == (1 << w) - 1] = unpack_values(buf[off : off + nb], nesc, W0) + qmin
            off += nb
        q[bmap == b] = vals.to(q.dtype)
    return off, moff


# ---- brief T2: scheme S of the Adam part ----


def _rows(x: torch.Tensor, f: int, rows: int, ncol: int) -> torch.Tensor:
    back = rows * ncol - f - x.numel()
    if f or back:
        x = torch.nn.functional.pad(x, (f, back))
    return x.reshape(rows, ncol)


def pack_signs(xh: torch.Tensor, lay: tuple):
    """xh: the flat fp32 message of scheme S (sign x row scale) of a piece with row layout lay = (front pad, rows,
    columns). Returns (row scales fp32, packed sign bits uint8, int32 positions of zeros in rows with a scale)."""
    f, rows, ncol = lay
    X = _rows(xh, f, rows, ncol)
    scale = X.abs().amax(1)
    zero = ((X == 0) & (scale[:, None] > 0)).reshape(-1)[f : f + xh.numel()]
    return scale, pack_values(torch.signbit(xh).long(), 1), zero.nonzero().reshape(-1).to(torch.int32)


def unpack_signs(scale: torch.Tensor, bits: torch.Tensor, esc: torch.Tensor, lay: tuple, n: int) -> torch.Tensor:
    f, rows, ncol = lay
    mag = scale[:, None].expand(rows, ncol).reshape(-1)[f : f + n].clone()
    if esc.numel():
        mag[esc.long()] = 0
    return torch.where(unpack_values(bits, n, 1).bool(), -mag, mag)


# ---- brief T2: one row per frame ----

FRAME_FIELDS = ("dir", "step", "seq", "cls", "bytes", "t_a", "t_b", "waited")  # tx: queued, written; rx: needed, arrived


def wall(t_mono: float) -> float:
    return time.time() - (time.monotonic() - t_mono)


class FrameLog:
    def __init__(self) -> None:
        self.rows = []

    def tx(self, step: int, seq: int, cls: int, nbytes: int, ev) -> None:
        self.rows.append(["tx", step, seq, cls, nbytes, time.time(), ev, ""])

    def rx(self, step: int, seq: int, cls: int, nbytes: int, t_need: float, t_arr: float, waited: float) -> None:
        self.rows.append(["rx", step, seq, cls, nbytes, t_need, wall(t_arr), waited])

    def flush(self, path: str, before_step: Optional[int] = None) -> None:
        """Appends the rows of steps < before_step (all: None) to ``path``."""
        import csv
        import os

        out = [r for r in self.rows if before_step is None or r[1] < before_step]
        if not out:
            return
        self.rows = [r for r in self.rows if not (before_step is None or r[1] < before_step)]
        for r in out:
            if r[0] == "tx":
                t = getattr(r[6], "t_done", None)
                r[6] = wall(t) if t is not None else float("nan")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(FRAME_FIELDS)
            w.writerows(out)


# ---------------------------------------------------------------------------------------------
# Limited link
# ---------------------------------------------------------------------------------------------
''')

rep('''        self.segments, self.share = segments, float(share)
        self.clock, self.sleep = clock, sleep
        self.seg = None
        self.rate, self.delay, self.outage = 0.0, 0.0, None''', '''        self.segments, self.share = segments, float(share)
        self.shares = [float(share), float(share)]  # brief T2: per class (set_shares)
        self.rates = [0.0, 0.0]
        self.clock, self.sleep = clock, sleep
        self.seg = None
        self.rate, self.delay, self.outage = 0.0, 0.0, None''')
rep('''        self.seg = seg
        self.rate = seg["rate"] * self.share if seg else 0.0
''', '''        self.seg = seg
        self.rate = seg["rate"] * self.share if seg else 0.0
        self.rates = [seg["rate"] * x if seg else 0.0 for x in self.shares]
        self.rate = self.rates[0]
''')
rep('''    def chunk(self) -> int:
        """Chunk size: at most CHUNK, about 5 ms of the link, at least 1024 bytes."""
        if self.rate <= 0:
            return CHUNK
        return int(max(1024, min(CHUNK, self.rate * 0.005)))

    def serve(self, nbytes: int) -> float:''', '''    def set_shares(self, shares) -> None:
        """Brief T2: this rank pair's share of the capacity per class, from the next set_step on."""
        self.shares = [float(shares[0]), float(shares[1])]

    def chunk(self, cls: int = 0) -> int:
        """Chunk size: at most CHUNK, about 5 ms of the link, at least 1024 bytes."""
        rate = self.rates[cls]
        if rate <= 0:
            return CHUNK
        return int(max(1024, min(CHUNK, rate * 0.005)))

    def serve(self, nbytes: int, cls: int = 0) -> float:''')
rep('''        if self.rate <= 0:
            return now + self.delay
        start = max(now, self.free)
        done = start + nbytes / self.rate''', '''        rate = self.rates[cls]
        if rate <= 0:
            return now + self.delay
        start = max(now, self.free)
        done = start + nbytes / rate''')
rep('''        self.tx = [0, 0]  # bytes written per class (frames + headers)
''', '''        self.tx = [0, 0]  # bytes written per class (frames + headers)
        self.queued = [0, 0]  # brief T2: frame bytes handed to send() per class
''')
rep('''        item = [views, 0, 0, threading.Event(), 0.0]
        with self.cv:
            self.q[cls].append(item)''', '''        item = [views, 0, 0, threading.Event(), 0.0]
        with self.cv:
            self.queued[cls] += n + FRAME_HDR.size
            self.q[cls].append(item)''')
rep('''            n = min(sh.chunk(), len(v) - off)''', '''            n = min(sh.chunk(cls), len(v) - off)''')
rep('''            release = sh.serve(n + CHUNK_HDR.size)''', '''            release = sh.serve(n + CHUNK_HDR.size, cls)''')
rep('''        if last:
            item[4] = t1
            item[3].set()''', '''        if last:
            item[4] = t1
            item[3].t_done = t1
            item[3].set()''')
open(p, "w").write(s)
print("edited", p)
