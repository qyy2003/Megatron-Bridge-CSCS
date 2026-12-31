"""Brief T: the wire option of xdc_codec.py (exact, unique string replacements on main's module, fa10766)."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, (n, old[:120])
    s = s.replace(old, new)


# ---- docstring ---------------------------------------------------------------------------------
rep('''Options of brief G round 2 (2026-12-28,''', '''Wire (2026-12-31, brief T, analysis/2026-12-31-wan-transport; ``configure(..., wire=1)``, off by default: without it no
line of this path runs): the coded Muon matrices cross between the two datacenters as real bytes over one TCP connection
per rank pair (module ``xdc_wire``), not through the inter-instance all-reduce. Scheme B, with or without error feedback,
no clock, no lean, and either no link or the link pattern h:acc:lag:1. Per exchange call (bucket group) and rank:

- the sender packs each part's symbols by rank bin at a fixed width (xdc_wire.pack_part) and sends them with the side
  information the receiver cannot derive from shared state: the 8 steps per part (fp32) and per (part, bin) the lowest
  symbol and the width. The entropy-counted bits of the CSV are unchanged; the wire bytes are in xdc_wire_r<rank>.csv;
- the receiver rebuilds the partner's decoded message from the bytes and the shared state (its own copy of the basis, the
  partner's steps from the frame, the dither regenerated from its seed with the partner's instance number), forms the
  partner's buffer value exactly as the partner formed its own, adds its own (in the buffer dtype) and puts half of that
  sum into the view. Megatron's all-reduce still runs on the buffer (it carries the values that are not coded); for the
  coded matrices both sides hold the same half sum, so it returns the sum the two decoded messages give, and no
  information about a coded matrix crosses in it. Reduce op AVG (what training uses): the mean a / 2 + b / 2 is formed
  and both sides put the mean itself (_wire_reduce).
- No link: one class. All bins go in the HEAD class; the main thread blocks until its frame is written and the partner's
  has arrived. The step sizes of both sides (after_step's dither variance) come from the frames, not from an all-reduce.
- Link h:acc:lag:1: two classes. HEAD = this step's symbols of the head bins (0..hb), blocking as above; the receiver
  decodes the partner's head piece inv(C_hat H) from them. BULK = the other bins' symbols, queued for the sender thread
  when they are coded and received by the receiver thread; they are needed at the next step's first exchange call, where
  the main thread waits for them if they have not arrived. There the receiver decodes the partner's whole message of the
  previous step, takes its late bulk (message - head piece, as the sender's ring) and forms the sum of the pure messages
  (the emulator's second all-reduce, psum). The shared-state update of a coded step (_state_link: basis, caps, gains),
  which needs that sum, therefore moves from after the optimizer step to the next step's first exchange call, before
  that step's encode; it reads the same inputs (momentum after the step, clipped decoded gradient, messages) and the
  same seeds, so the numbers are those of the emulator. The basis comparison of a diagnostic step moves with it.
- ``wire=2``: the same exchange plus, every step, the emulator's all-reduces on copies (view sum, psum, steps) and a
  bitwise comparison with what the wire formed (column ``mism`` of the wire CSV, elements that differ).
- Diagnostics that a real system could not compute stay as they are and still use the fabric: the exact sum of the own
  gradients (rec.exact, all columns against G) and the checksum comparisons.
- xdc_wire_r<rank>.csv (WIRE_FIELDS), one row per coded step: bytes written to / read from the socket per class in the
  row's interval (from this step's first exchange call to the next step's; frames with all headers), seconds packing,
  blocked for the own head to be written and for the partner's head, blocked at this step's first exchange call for the
  previous step's bulk (t_bulk_wait), decoding, in the deferred state update, the link's busy time in the interval,
  wall time of the exchange calls, and wall-clock stamps (t0 = first exchange call of the step, t_queued = frames
  handed to the sender, t_bulk_arr = arrival of the partner's last bulk frame of the previous step).
- A limited link: ``wire_schedule`` = a schedule file for xdc_wire.Shaper (capacity, delay, outages by training step).

Options of brief G round 2 (2026-12-28,''')

# ---- constants ---------------------------------------------------------------------------------
rep('''LOG_FIELDS = (
''', '''WIRE_FIELDS = ("step", "instance", "frames", "values", "head_values", "tx_head", "tx_bulk", "rx_head", "rx_bulk", "t0",
               "t_pack", "t_head_tx", "t_head_rx", "t_bulk_wait", "t_decode", "t_late", "busy", "t_exch", "t_queued",
               "t_bulk_arr", "mism", "bad", "rate")  # brief T
LOG_FIELDS = (
''')

rep('''def _as_sent(x: torch.Tensor, dtype) -> torch.Tensor:''', '''def _bits(x: torch.Tensor) -> torch.Tensor:
    """Brief T: the bit patterns of a floating-point tensor (bitwise comparisons)."""
    return x.contiguous().view({2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])


def _as_sent(x: torch.Tensor, dtype) -> torch.Tensor:''')

# ---- __init__ ----------------------------------------------------------------------------------
rep('''        self.debug = None  # tests: a dict -> per entry name what the last exchange sent (_encode_clock)
''', '''        self.debug = None  # tests: a dict -> per entry name what the last exchange sent (_encode_clock)
        # brief T (wire): 0 off, 1 bytes over TCP, 2 the same + bitwise comparison with the emulator's all-reduces;
        # schedule file of the limited link, interface; the Link; the deferred state update (step, st2, dvar, measure,
        # check); this step's exchanges [(seq, recs)], the previous step's; this step's row accumulators
        self.wire = int(cfg.get("wire", 0) or 0)
        self.wire_schedule, self.wire_if = cfg.get("wire_schedule"), cfg.get("wire_if") or "hsn0"
        self.wx = None
        self.wx_pending, self.wx_step, self.wx_cur, self.wx_prev, self.wx_prev_step = None, None, [], [], None
        self.wx_acc, self.wx_mism, self.wx_bad, self.wx_rows, self.wx_last = None, None, None, [], None
''')

# ---- on_grad_sync ------------------------------------------------------------------------------
rep('''        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for idx, bucket in enumerate(group.buckets):
            key = (id(group), idx)
            if self.entries is None:  # warm-up step: keep every shard's own gradient''', '''        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        wire = self.wire > 0 and self.entries is not None and self.ready  # brief T: this exchange goes over the wire
        wrecs = []
        if wire:
            t_w0 = time.perf_counter()
            self._wire_begin()
        for idx, bucket in enumerate(group.buckets):
            key = (id(group), idx)
            if self.entries is None:  # warm-up step: keep every shard's own gradient''')
rep('''                if hold:  # the views carry the held bulk; the noise estimate needs the pure messages' mean
                    rec.psum.copy_(rec.msg)
                    torch.distributed.all_reduce(rec.psum, op=reduce_op, group=self.inter_group)
                else:
                    rec.msg.copy_(rec.view)
                rec.exact.copy_(rec.own)
                torch.distributed.all_reduce(rec.exact, op=reduce_op, group=self.inter_group)
            else:
                rec.msg.copy_(rec.own)
        ev1.record()''', '''                if wire:  # brief T: the pure messages' sum is formed from the partner's bytes (next step: late bulk)
                    if not hold:
                        rec.msg.copy_(rec.view)
                    elif self.wire == 2:  # the emulator's psum, for the comparison
                        rec.psum_ref = rec.msg.clone()
                        torch.distributed.all_reduce(rec.psum_ref, op=reduce_op, group=self.inter_group)
                    wrecs.append(rec)
                elif hold:  # the views carry the held bulk; the noise estimate needs the pure messages' mean
                    rec.psum.copy_(rec.msg)
                    torch.distributed.all_reduce(rec.psum, op=reduce_op, group=self.inter_group)
                else:
                    rec.msg.copy_(rec.view)
                rec.exact.copy_(rec.own)
                torch.distributed.all_reduce(rec.exact, op=reduce_op, group=self.inter_group)
            else:
                rec.msg.copy_(rec.own)
        if wire:
            if wrecs:
                self._wire_exchange(wrecs)
            torch.cuda.synchronize()
            self.wx_acc["t_exch"] += time.perf_counter() - t_w0
        ev1.record()''')

# ---- wire methods (before _own_scale) ----------------------------------------------------------
rep('''    def _own_scale(self) -> float:
        return float(self.num_instances) if self.reduce_sum else 1.0
''', '''    # ---------------- brief T: the exchange as bytes over TCP (module xdc_wire) ---------------------

    def _wire_connect(self) -> None:
        from megatron.core.optimizer import xdc_wire

        dev = torch.device("cuda", torch.cuda.current_device())
        vals = float(sum(p.m * p.n for e in self.entries for p in e.parts))
        tot = torch.tensor([vals], dtype=torch.float64, device=dev)
        torch.distributed.all_reduce(tot, group=self.intra_group)
        share = vals / float(tot) if float(tot) > 0 else 1.0
        shaper = xdc_wire.Shaper(xdc_wire.load_schedule(self.wire_schedule), share)
        self.wx = xdc_wire.connect_pair(self.inter_group, self.wire_if, shaper, name=f"rank {self.rank}")
        self.wx_mism = torch.zeros((), dtype=torch.int64, device=dev)
        self.wx_bad = torch.zeros((), dtype=torch.int64, device=dev)
        self.wx_last = (list(self.wx.tx), list(self.wx.rx), 0.0)
        peer = self.wx.sock.getpeername()
        msg = (f"xdc_codec wire: rank {self.rank} (instance {self.instance}) connected to its partner at {peer[0]}:{peer[1]} "
               f"from {self.wx.sock.getsockname()[0]} (interface {self.wire_if}), {int(vals)} coded values = share "
               f"{share:.4f} of the datacenter's, link schedule {self.wire_schedule or 'none (unlimited)'}, "
               f"{'two classes (head bins 0-%d blocking, bulk late)' % self.hb if self.lag else 'one class (blocking)'}"
               f"{', bitwise comparison with the all-reduce every step' if self.wire == 2 else ''}")
        if self.rank == 0:
            print(msg, flush=True)
        logger.info(msg)

    def _wire_begin(self) -> None:
        """First exchange call of a training step: the previous step's row, the limited link's segment, and (lag) the
        previous step's late bulk and the state update that waited for it."""
        if self.wx_step == self.step:
            return
        if self.wx is None:
            self._wire_connect()
        self._wire_row()
        self.wx_step = self.step
        self.wx_prev, self.wx_cur = self.wx_cur, []
        self.wx_acc = dict(frames=0, values=0, head_values=0, t0=time.time(), t_pack=0.0, t_head_tx=0.0, t_head_rx=0.0,
                           t_bulk_wait=0.0, t_decode=0.0, t_late=0.0, t_exch=0.0, t_queued=float("nan"),
                           t_bulk_arr=float("nan"))
        self.wx.shaper.set_step(self.step, time.monotonic())
        if self.wx_pending is not None:
            self._wire_late()

    def _wire_parts(self, recs):
        return [(e, p) for r in recs for e in r.entries for p in e.parts]

    def _wire_buf(self, buf, dev) -> torch.Tensor:
        if len(buf) == 0:
            return torch.empty(0, dtype=torch.uint8, device=dev)
        return torch.frombuffer(buf, dtype=torch.uint8).to(dev)

    def _wire_exchange(self, recs) -> None:
        """One exchange call: pack and send this rank's symbols of ``recs``, receive the partner's head class, decode it
        and put half of the sum of the two buffer values into each coded matrix's view."""
        from megatron.core.optimizer import xdc_wire

        wx, acc = self.wx, self.wx_acc
        dev = recs[0].view.device
        t0 = time.perf_counter()
        lag = self.lag > 0
        hbins = range(0, self.hb + 1) if lag else range(0, NB)
        bbins = range(self.hb + 1, NB)
        parts = self._wire_parts(recs)
        ref = None
        if self.wire == 2:  # what the emulator's all-reduce gives for these shards
            ref = [r.view.clone() for r in recs]
            for x in ref:
                torch.distributed.all_reduce(x, op=self.reduce_op, group=self.inter_group)
        rng = torch.stack([xdc_wire.bin_ranges(p.q, p.bmap(), NB) for _, p in parts]).tolist()
        steps = torch.stack([p.steps for _, p in parts])
        hmeta, hdata, bmeta, bdata = [], [], [], []
        for (e, p), r in zip(parts, rng):
            bm = p.bmap()
            m, d = xdc_wire.pack_part(p.q, bm, hbins, r)
            hmeta.append(m)
            hdata += d
            if lag:
                m, d = xdc_wire.pack_part(p.q, bm, bbins, r)
                bmeta.append(m)
                bdata += d
            acc["values"] += p.m * p.n
            acc["head_values"] += sum(p.nvals[: self.hb + 1]) if lag else p.m * p.n
        hbytes = torch.cat(hdata).cpu().numpy() if hdata else b""
        bbytes = torch.cat(bdata).cpu().numpy() if bdata else b""
        sbytes = steps.cpu().numpy().tobytes()
        seq = len(self.wx_cur)
        self.wx_cur.append((seq, recs))
        ev = wx.send(xdc_wire.HEAD, self.step, self.instance, seq, [sbytes, b"".join(hmeta), hbytes])
        if lag:
            wx.send(xdc_wire.BULK, self.step, self.instance, seq, [b"".join(bmeta), bbytes])
        acc["frames"] += 1
        acc["t_queued"] = time.time()
        t1 = time.perf_counter()
        acc["t_pack"] += t1 - t0
        acc["t_head_tx"] += wx.wait_sent(ev)
        buf, _, waited = wx.recv(xdc_wire.HEAD, self.step, seq)
        acc["t_head_rx"] += waited
        t2 = time.perf_counter()
        ns, nm = len(parts) * NB * 4, len(parts) * len(hbins) * 5
        if len(buf) < ns + nm:
            raise RuntimeError(f"xdc_codec wire: head frame of {len(buf)} bytes for {len(parts)} parts")
        g = self._wire_buf(buf, dev)
        psteps = g[:ns].clone().view(torch.float32).view(len(parts), NB)
        meta, data = bytes(buf[ns : ns + nm]), g[ns + nm :]
        off = moff = 0
        for i, (e, p) in enumerate(parts):
            p.wst = psteps[i].clone()
            if getattr(p, "wq", None) is None:
                p.wq = torch.zeros(p.m, p.n, dtype=torch.int32, device=dev)
            off, moff = xdc_wire.unpack_part(data, off, meta, moff, p.wq, p.bmap(), hbins, p.nvals)
        if off != data.numel():
            raise RuntimeError(f"xdc_codec wire: head frame data of {data.numel()} bytes, {off} used")
        for i, r in enumerate(recs):
            for e in r.entries:
                sent = e.slice(r.view)
                tot, put = self._wire_reduce(sent, self._wire_partner(e, lag))
                if ref is not None:
                    self.wx_mism += (_bits(e.slice(ref[i])) != _bits(tot)).sum()
                    self.wx_mism += (_bits(self._wire_reduce(put, put)[0]) != _bits(tot)).sum()
                sent.copy_(put)
        torch.cuda.synchronize()
        acc["t_decode"] += time.perf_counter() - t2

    def _wire_reduce(self, a: torch.Tensor, b: torch.Tensor):
        """What the inter-instance all-reduce makes of the two buffer values a, b (buffer dtype), and the value that both
        sides put into their buffers so that the all-reduce returns it. SUM: a + b, half of it. AVG (NCCL scales each
        input by 1 / 2 before the sum): a / 2 + b / 2, itself."""
        if self.reduce_sum:
            tot = a + b
            return tot, tot * 0.5
        tot = a * 0.5 + b * 0.5
        return tot, tot

    def _wire_coef(self, e: _Entry, p: _Part, step: int, dev) -> torch.Tensor:
        """The partner's dequantized coefficients of part p from its symbols, its steps and its dither."""
        gen = make_gen(dev, "xdc", step, e.name, p.idx, 1 - self.instance)
        u = torch.rand((p.m, p.n), generator=gen, device=dev, dtype=torch.float32) - 0.5
        return (p.wq.float() - u) * p.wst[p.bmap()]

    def _wire_partner(self, e: _Entry, lag: bool) -> torch.Tensor:
        """The value the partner put into its buffer for this matrix (buffer dtype), from its bytes. No link: its decoded
        message / scale. lag:1: (its head piece of this step + its late bulk of the previous step) / scale."""
        scale = self._own_scale()
        dtype = e.rec.view.dtype
        dev = e.rec.view.device
        dec = []
        for p in e.parts:
            Ch = self._wire_coef(e, p, self.step, dev)
            if lag:
                rh = p.basis.inv(Ch * (p.bmap() <= self.hb).to(Ch.dtype))
                x = _as_sent(torch.where(torch.isfinite(rh), rh, torch.zeros_like(rh)), dtype)
            else:
                x = p.basis.inv(Ch)
                self.wx_bad += (~torch.isfinite(x)).sum()  # the sender put its own input there: not decodable
            dec.append(wide(x, p.transpose))
        x = merge_parts(dec, e.qkv, e.shape)
        if lag:
            e.w_head = x
            late = getattr(e, "w_late", None)
            x = x + late if late is not None else x
        return (x / scale).to(dtype)

    def _wire_late(self) -> None:
        """lag:1, first exchange call of the next step: the partner's bulk symbols of the previous step (waits for them),
        its whole decoded message, its late bulk for this step, the pure messages' sum, then the state update of the
        previous step (and its basis comparison)."""
        from megatron.core.optimizer import xdc_wire

        step, st2, dvar, measure, check = self.wx_pending
        self.wx_pending = None
        acc = self.wx_acc
        bbins = range(self.hb + 1, NB)
        scale = self._own_scale()
        t_late = 0.0
        dev = None
        for seq, recs in self.wx_prev:
            dev = recs[0].view.device
            buf, t_arr, waited = self.wx.recv(xdc_wire.BULK, step, seq)
            acc["t_bulk_wait"] += waited
            acc["t_bulk_arr"] = time.time() - (time.monotonic() - t_arr)
            t0 = time.perf_counter()
            parts = self._wire_parts(recs)
            nm = len(parts) * len(bbins) * 5
            g = self._wire_buf(buf, dev)
            meta, data = bytes(buf[:nm]), g[nm:]
            off = moff = 0
            for e, p in parts:
                off, moff = xdc_wire.unpack_part(data, off, meta, moff, p.wq, p.bmap(), bbins, p.nvals)
            if off != data.numel():
                raise RuntimeError(f"xdc_codec wire: bulk frame data of {data.numel()} bytes, {off} used")
            for r in recs:
                dtype = r.view.dtype
                for e in r.entries:
                    msgs = []
                    for p in e.parts:
                        raw = p.basis.inv(self._wire_coef(e, p, step, dev))
                        self.wx_bad += (~torch.isfinite(raw)).sum()
                        msgs.append(wide(_as_sent(raw, dtype), p.transpose))
                    Pmsg = merge_parts(msgs, e.qkv, e.shape)
                    e.w_late = Pmsg - e.w_head  # the partner's bulk piece, applied with this step's heads
                    ps = self._wire_reduce(e.slice(r.msg), (Pmsg / scale).to(dtype))[0]  # the pure messages reduced
                    if self.wire == 2:
                        self.wx_mism += (_bits(e.slice(r.psum_ref)) != _bits(ps)).sum()
                    e.slice(r.psum).copy_(ps)
            torch.cuda.synchronize()
            t_late += time.perf_counter() - t0
        t0 = time.perf_counter()
        if dev is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        cur, self.step = self.step, step  # the state update of ``step`` (seeds)
        try:
            self._state_link(dev, st2, dvar, measure)
            if check:
                bases = [t for e in self.entries for p in e.parts for t in (p.basis.U, p.basis.hh)]
                self.basis_mismatch = self._mismatch(int_checksum(bases, dev) if bases else torch.zeros((), dtype=torch.int64, device=dev))
                for row in self.rows:
                    if row[0] == step:
                        row[22] = self.basis_mismatch
        finally:
            self.step = cur
        torch.cuda.synchronize()
        acc["t_late"] += t_late + time.perf_counter() - t0

    def _wire_row(self) -> None:
        """The finished step's row of xdc_wire_r<rank>.csv."""
        if self.wx is None or self.wx_acc is None:
            return
        a, wx = self.wx_acc, self.wx
        tx, rx, busy = list(wx.tx), list(wx.rx), wx.busy()
        ltx, lrx, lbusy = self.wx_last
        self.wx_last = (tx, rx, busy)
        mism = int(self.wx_mism) if self.wire == 2 else -1
        bad = int(self.wx_bad)
        self.wx_mism.zero_()
        self.wx_bad.zero_()
        self.wx_rows.append([self.wx_step, self.instance, a["frames"], a["values"], a["head_values"], tx[0] - ltx[0],
                             tx[1] - ltx[1], rx[0] - lrx[0], rx[1] - lrx[1], a["t0"], a["t_pack"], a["t_head_tx"],
                             a["t_head_rx"], a["t_bulk_wait"], a["t_decode"], a["t_late"], busy - lbusy, a["t_exch"],
                             a["t_queued"], a["t_bulk_arr"], mism, bad, wx.shaper.rate])
        self.wx_acc = None

    def _wire_flush(self, final: bool = False) -> None:
        if final:
            self._wire_row()
            if self.wx is not None:
                self.wx.close()
        if self.wx_rows and self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, f"xdc_wire_r{self.rank:03d}.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(WIRE_FIELDS)
                w.writerows(self.wx_rows)
        self.wx_rows = []

    def _own_scale(self) -> float:
        return float(self.num_instances) if self.reduce_sum else 1.0
''')

# ---- after_step: the partner's steps from its frame; the deferred state update -----------------
rep('''            if self.ready and torch.distributed.is_initialized():
                torch.distributed.all_reduce(st2, group=self.inter_group)
            dvar = st2 / 48.0 if self.ready else torch.zeros_like(st2)''', '''            wired = self.wx is not None and self.coded  # brief T: this step's exchange went over the wire
            if wired:  # the partner's steps came in its frame (side information)
                pst2 = torch.stack([p.wst.double() ** 2 for p in parts])
                if self.wire == 2:
                    ref2 = st2.clone()
                    torch.distributed.all_reduce(ref2, group=self.inter_group)
                    self.wx_mism += (ref2 != st2 + pst2).sum()
                st2 = st2 + pst2
            elif self.ready and torch.distributed.is_initialized():
                torch.distributed.all_reduce(st2, group=self.inter_group)
            dvar = st2 / 48.0 if self.ready else torch.zeros_like(st2)''')
rep('''            if self.link is not None:
                self._state_link(dev, st2, dvar, gain_step or not self.ready)
            elif self.clock is not None:''', '''            if self.link is not None and wired and self.lag:  # brief T: waits for the partner's late bulk (_wire_late)
                self.wx_pending = (self.step, st2, dvar, gain_step or not self.ready, check)
                self.basis_mismatch = float("nan")
            elif self.link is not None:
                self._state_link(dev, st2, dvar, gain_step or not self.ready)
            elif self.clock is not None:''')
rep('''                            self.nesterov, gen, gain_step or not self.ready, refresh,
                        )
                        pi += 1
            if check:''', '''                            self.nesterov, gen, gain_step or not self.ready, refresh,
                        )
                        pi += 1
            if check and self.wx_pending is None:''')

# ---- fill_checks / flush / finish --------------------------------------------------------------
rep('''        if self.step % FLUSH_EVERY == 0:
            self.flush()

    def _range_code''', '''        if self.step % FLUSH_EVERY == 0 and not (self.wx_pending is not None and self.checked_now):
            self.flush()  # (brief T: a diagnostic step's row waits for its deferred basis comparison)

    def _range_code''')
rep('''    def flush(self) -> None:
        self._flush_extra()
''', '''    def flush(self) -> None:
        self._flush_extra()
        self._wire_flush()
''')
rep('''def finish() -> None:
    if _codec is not None:
        _codec.flush()''', '''def finish() -> None:
    if _codec is not None:
        _codec._wire_flush(final=True)
        _codec.flush()''')

# ---- configure ---------------------------------------------------------------------------------
rep('''              extrap_gap: int = 1, mextrap: float = 0.0, snap=None, basis_every: int = 1, lags: bool = False) -> None:''',
    '''              extrap_gap: int = 1, mextrap: float = 0.0, snap=None, basis_every: int = 1, lags: bool = False,
              wire: int = 0, wire_schedule=None, wire_if=None) -> None:''')
rep('''        _cfg["lags"] = True
    _codec = _Codec(_cfg)''', '''        _cfg["lags"] = True
    if wire:  # brief T (only when set)
        if wire not in (1, 2):
            raise ValueError(f"xdc_codec: wire must be 0, 1 or 2, got {wire!r}")
        plain_lag1 = lk is not None and lk["kind"] == "lag" and lk["lag"] == 1 and lk["mode"] == "acc" and lk.get("late") is None
        if scheme != "B" or ck is not None or lean or rc_every or not (lk is None or plain_lag1):
            raise ValueError(f"xdc_codec: wire needs scheme B without clock, lean or rc_every, and no link or the link "
                             f"pattern h:acc:lag:1, got scheme {scheme!r}, clock {clock!r}, link {link!r}")
        if (gap == "head" or catchup not in (None, "") or dark == "hold" or avg or extrap or hextrap or mextrap
                or sn is not None or basis_every > 1):
            raise ValueError("xdc_codec: wire does not go with gap head, catch-up, dark hold, avg, an extrapolation, "
                             "snap or basis_every")
        if lk is not None and not ef:
            raise ValueError("xdc_codec: wire with a link needs error feedback")
        _cfg["wire"], _cfg["wire_schedule"], _cfg["wire_if"] = int(wire), wire_schedule or None, wire_if or None
    elif wire_schedule:
        raise ValueError("xdc_codec: wire_schedule needs wire")
    _codec = _Codec(_cfg)''')

open(p, "w").write(s)
print("edited", p)
