"""Brief T2 (R4): the Adam part's coded exchange as bytes over the codec's TCP connection (exact replacements on the
xdc_adam.py that patches 0002 + 0003 give)."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, (n, old[:120])
    s = s.replace(old, new)


rep('''Memory per rank: two copies of every shard that holds Adam parameters (own, exact sum) in the buffer's dtype, per coded
value fp32 m*, v* (8 B) and with error feedback eps (4 B); transients of a few fp32 copies of the largest piece.
"""''', '''Memory per rank: two copies of every shard that holds Adam parameters (own, exact sum) in the buffer's dtype, per coded
value fp32 m*, v* (8 B) and with error feedback eps (4 B); transients of a few fp32 copies of the largest piece.

Wire (2027-01-01, brief T2, analysis/2026-12-31-wan-transport; ``configure(..., wire=1)``, off by default: without it
no line of this path runs). Scheme S with the link lag:1 or without a link, and only next to ``xdc_codec`` with its
wire option, whose TCP connection per rank pair is used (frame sequence numbers from WIRE_SEQ). Without a link the
frame goes in the HEAD class and the call blocks until the partner's frame of the same step has arrived (the message
is applied on time). With lag:1 (class BULK), per exchange call
(bucket group) and rank: the messages of this step's coded pieces are packed (xdc_wire.pack_signs: row scales, one
sign bit per value, positions of exact zeros) and queued; nothing waits for them in this step. At the same group's
call of the next coded step the rank takes the partner's frame of the previous step (waits if it has not arrived),
rebuilds the partner's message as sent (x_hat, then / scale, then the buffer dtype: the partner's own operations) and
puts into every coded piece's view the value both sides must hold for the all-reduce to return what it returns for
the two late messages (xdc_codec's _wire_reduce rule). The all-reduce still runs (the pieces under min_values and the
other tensors of the buffer cross in it, exactly); for the coded pieces it moves no information. ``wire=2``: also the
emulator's all-reduce on a copy and a bitwise comparison. One row per frame sent and taken in
xdc_adam_frames_r<rank>.csv (xdc_wire.FRAME_FIELDS) and one per step in xdc_adam_wire_r<rank>.csv (WIRE_FIELDS).
"""''')

rep('''MIN_VALUES = 65536  # tensors with fewer values are exchanged exactly
''', '''MIN_VALUES = 65536  # tensors with fewer values are exchanged exactly
WIRE_SEQ = 1 << 14  # brief T2: the Adam part's frame sequence numbers start here (the Muon frames count from 0)
WIRE_FIELDS = ("step", "instance", "frames", "values", "bytes", "t_pack", "t_wait", "t_decode", "mism")
''')

rep('''        self.line = None  # this step's log line (rank 0), printed after the step with the state check
''', '''        self.line = None  # this step's log line (rank 0), printed after the step with the state check
        # brief T2 (wire): 0 off, 1 bytes over the codec's connection, 2 the same + comparison with the all-reduce; the
        # Link; the previous / this step's frames by bucket group (step, seq); this step's row; rows; frame log
        self.wire = int(cfg.get("wire", 0) or 0)
        self.wx = None
        self.w_prev, self.w_cur, self.w_step, self.w_acc, self.w_rows, self.w_frames = {}, {}, None, None, [], None
        self.reduce_op = None
''')

rep('''            self.reduce_sum = reduce_op == torch.distributed.ReduceOp.SUM
        t0 = time.perf_counter()
        coded = False
''', '''            self.reduce_sum = reduce_op == torch.distributed.ReduceOp.SUM
            self.reduce_op = reduce_op
        t0 = time.perf_counter()
        coded = False
        wrecs = []
''')
rep('''                rec.exact.copy_(rec.own)
                torch.distributed.all_reduce(rec.exact, op=reduce_op, group=self.inter_group)
                coded = True
        if coded:''', '''                rec.exact.copy_(rec.own)
                torch.distributed.all_reduce(rec.exact, op=reduce_op, group=self.inter_group)
                coded = True
                wrecs.append(rec)
        if self.wire and wrecs:  # brief T2: this group's coded pieces over the wire
            with torch.no_grad():
                self._wire_group(id(group), wrecs)
        if coded:''')

rep('''    def _own_scale(self) -> float:
        return float(self.num_instances) if self.reduce_sum else 1.0

    def _encode(self, e: _Entry) -> None:''', '''    def _own_scale(self) -> float:
        return float(self.num_instances) if self.reduce_sum else 1.0

    # ---------------- brief T2: the exchange as bytes (module xdc_wire, xdc_codec's connection) ---

    def _wire_link(self):
        if self.wx is None:
            from megatron.core.optimizer import xdc_codec, xdc_wire

            c = xdc_codec._codec
            if c is None or c.wx is None:
                raise RuntimeError("xdc_adam wire: needs xdc_codec with its wire option, connected (its first coded "
                                   "exchange call comes before this one)")
            self.wx = c.wx
            xdc_wire.FAST = True
        if self.w_frames is None:
            from megatron.core.optimizer import xdc_wire

            self.w_frames = xdc_wire.FrameLog()
        return self.wx

    def _wire_row(self) -> None:
        a = self.w_acc
        if a is not None:
            self.w_rows.append([self.w_step, self.instance, a["frames"], a["values"], a["bytes"], a["t_pack"], a["t_wait"],
                                a["t_decode"], int(a["mism"]) if self.wire == 2 else -1])
        self.w_acc = None

    def _wire_group(self, gid, recs) -> None:
        import struct

        from megatron.core.optimizer import xdc_wire

        wx = self._wire_link()
        if self.w_step != self.step:
            self._wire_row()
            self.w_step, self.w_prev, self.w_cur = self.step, self.w_cur, {}
            self.w_acc = dict(frames=0, values=0, bytes=0, t_pack=0.0, t_wait=0.0, t_decode=0.0, mism=0)
        acc = self.w_acc
        ents = [e for r in recs for e in r.entries if e.coded]
        if not ents:
            return
        dev = ents[0].rec.view.device
        t0 = time.perf_counter()
        ref = None
        if self.wire == 2:  # what the emulator's all-reduce gives for these pieces (the late messages)
            ref = [r.view.clone() for r in recs]
            for x in ref:
                torch.distributed.all_reduce(x, op=self.reduce_op, group=self.inter_group)
            ref = {id(r): x for r, x in zip(recs, ref)}
        t1 = time.perf_counter()
        hdr, data = bytearray(), []
        for e in ents:
            sc, bits, esc = xdc_wire.pack_signs(e.w_xh, e.lay)
            e.w_xh = None
            hdr += struct.pack("<III", sc.numel(), bits.numel(), esc.numel())
            data += [sc.contiguous().view(torch.uint8), bits, esc.contiguous().view(torch.uint8)]
            acc["values"] += e.n
        payload = [bytes(hdr), torch.cat(data).cpu().numpy()]
        seq = WIRE_SEQ + len(self.w_cur)
        cls = xdc_wire.HEAD if self.link is None else xdc_wire.BULK  # on time: before the step, with the heads
        ev = wx.send(cls, self.step, self.instance, seq, payload)
        nbytes = sum(len(x) for x in payload)
        self.w_frames.tx(self.step, seq, cls, nbytes, ev)
        self.w_cur[gid] = (self.step, seq)
        acc["frames"] += 1
        acc["bytes"] += nbytes
        acc["t_pack"] += time.perf_counter() - t1
        prev = self.w_cur[gid] if self.link is None else self.w_prev.get(gid)
        if prev is None:  # lag, the first coded step: nothing is late yet (zeros in the views on both sides)
            return
        buf, t_arr, waited = wx.recv(cls, prev[0], prev[1])
        self.w_frames.rx(prev[0], prev[1], cls, len(buf), time.time() - waited, t_arr, waited)
        acc["t_wait"] += waited
        t2 = time.perf_counter()
        scale = self._own_scale()
        nh = 12 * len(ents)
        g = torch.frombuffer(buf, dtype=torch.uint8).to(dev)
        off = nh
        mism = torch.zeros((), dtype=torch.int64, device=dev)
        for i, e in enumerate(ents):
            ns, nb, ne = struct.unpack_from("<III", buf, 12 * i)
            sc = g[off : off + 4 * ns].clone().view(torch.float32)
            off += 4 * ns
            bits = g[off : off + nb]
            off += nb
            esc = g[off : off + 4 * ne].clone().view(torch.int32)
            off += 4 * ne
            view = e.slice(e.rec.view)
            other = (xdc_wire.unpack_signs(sc, bits, esc, e.lay, e.n) / scale).to(view.dtype)  # the partner's message as sent
            if self.reduce_sum:
                tot = view + other
                put = tot * 0.5
            else:
                tot = view * 0.5 + other * 0.5
                put = tot
            if ref is not None:
                mism += (_bits(e.slice(ref[id(e.rec)])) != _bits(tot)).sum()
            view.copy_(put)
        if off != g.numel():
            raise RuntimeError(f"xdc_adam wire: frame of {g.numel()} bytes, {off} used")
        acc["mism"] += int(mism)
        torch.cuda.current_stream().synchronize()
        acc["t_decode"] += time.perf_counter() - t2 + (t1 - t0)

    def _encode(self, e: _Entry) -> None:''')

rep('''            ref = (xh / scale).to(view.dtype)
            sent = ref.float() * scale
            view.copy_(self._link_view(e, ref, A, scale))
''', '''            ref = (xh / scale).to(view.dtype)
            sent = ref.float() * scale
            view.copy_(self._link_view(e, ref, A, scale))
            if self.wire:  # brief T2: the message before the buffer's rounding, for the packing
                e.w_xh = xh
''')
rep('''        if self.link is None:
            view.copy_(xh / scale)
            sent = view.float() * scale  # as sent: after the rounding to the buffer's dtype
''', '''        if self.link is None:
            view.copy_(xh / scale)
            sent = view.float() * scale  # as sent: after the rounding to the buffer's dtype
            if self.wire:  # brief T2
                e.w_xh = xh
''')

rep('''    def flush(self) -> None:
        for rows, name, fields in ((self.rows, "xdc_adam", ADAM_FIELDS), (self.bench_rows, "xdc_adam_bench", BENCH_FIELDS),
                                   (self.stats_rows, "xdc_adam_stats", STATS_FIELDS)):''', '''    def flush(self, final: bool = False) -> None:
        if self.wire and self.out_dir and self.w_frames is not None:  # brief T2
            if final:
                self._wire_row()
            os.makedirs(self.out_dir, exist_ok=True)
            self.w_frames.flush(os.path.join(self.out_dir, f"xdc_adam_frames_r{self.rank:03d}.csv"),
                                None if final else (self.w_step or 0) - 1)
        for rows, name, fields in ((self.rows, "xdc_adam", ADAM_FIELDS), (self.bench_rows, "xdc_adam_bench", BENCH_FIELDS),
                                   (self.stats_rows, "xdc_adam_stats", STATS_FIELDS), (self.w_rows, "xdc_adam_wire", WIRE_FIELDS)):''')

rep('''              min_values: int = MIN_VALUES, link=None) -> None:''', '''              min_values: int = MIN_VALUES, link=None, wire: int = 0) -> None:''')
rep('''    if lk is not None:  # brief L11 (only when set: the dict of every other run is as before)
        _cfg["link"] = lk
''', '''    if lk is not None:  # brief L11 (only when set: the dict of every other run is as before)
        _cfg["link"] = lk
    if wire:  # brief T2 (only when set)
        if wire not in (1, 2) or sch is None or sch["kind"] != "S" or not (lk is None or (lk["kind"] == "lag" and lk["d"] == 1)):
            raise ValueError(f"xdc_adam: wire (1 or 2) needs scheme S and no link or the link lag:1, got wire {wire!r}, scheme "
                             f"{scheme!r}, link {link!r}")
        _cfg["wire"] = int(wire)
''')
rep('''def finish() -> None:
    if _codec is not None:
        _codec.flush()''', '''def finish() -> None:
    if _codec is not None:
        _codec.flush(final=True) if _codec.wire else _codec.flush()''')
rep('''WIRE_FIELDS = ("step", "instance", "frames", "values", "bytes", "t_pack", "t_wait", "t_decode", "mism")
''', '''WIRE_FIELDS = ("step", "instance", "frames", "values", "bytes", "t_pack", "t_wait", "t_decode", "mism")


def _bits(x: torch.Tensor) -> torch.Tensor:
    """Brief T2: the bit patterns of a floating-point tensor (bitwise comparisons)."""
    return x.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])
''')
open(p, "w").write(s)
print("edited", p)
