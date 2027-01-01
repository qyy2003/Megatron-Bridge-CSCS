    # ---------------- brief T, T2: the exchange as bytes over TCP (module xdc_wire) ------------------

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
        self.wx_last = (list(self.wx.tx), list(self.wx.rx), 0.0, list(self.wx.queued))
        self.wx_vshare = share
        self.wx_ngroups = len({k[0] for k in self.recs})
        if self.wx_t2:
            self.wx_frames = xdc_wire.FrameLog()
        if self.wo_esc:
            xdc_wire.FAST = True
        peer = self.wx.sock.getpeername()
        opts = [x for x, on in zip(WIRE_OPTS, (self.wo_demand, self.wo_group, self.wo_once, self.wo_esc)) if on]
        msg = (f"xdc_codec wire: rank {self.rank} (instance {self.instance}) connected to its partner at {peer[0]}:{peer[1]} "
               f"from {self.wx.sock.getsockname()[0]} (interface {self.wire_if}), {int(vals)} coded values = share "
               f"{share:.4f} of the datacenter's, link schedule {self.wire_schedule or 'none (unlimited)'}, "
               f"{'two classes (head bins 0-%d blocking, bulk late)' % self.hb if self.lag else 'one class (blocking)'}"
               f"{', bitwise comparison with the all-reduce every step' if self.wire == 2 else ''}"
               f"{', options ' + ','.join(opts) + ' (%d coded bucket groups)' % self.wx_ngroups if opts else ''}")
        if self.rank == 0:
            print(msg, flush=True)
        logger.info(msg)

    def _wire_begin(self) -> None:
        """First exchange call of a training step: the previous step's row, the limited link's segment, and (lag) the
        previous step's late bulk and the state update that waited for it (option group: only its shared part)."""
        if self.wx_step == self.step:
            return
        if self.wx is None:
            self._wire_connect()
        self._wire_row()
        self.wx_step = self.step
        self.wx_prev, self.wx_cur = self.wx_cur, []
        self.wx_prevmap = {x["gid"]: x for x in self.wx_prev}
        self.wx_acc = dict(frames=0, values=0, head_values=0, t0=time.time(), t_pack=0.0, t_head_tx=0.0, t_head_rx=0.0,
                           t_bulk_wait=0.0, t_decode=0.0, t_late=0.0, t_exch=0.0, t_queued=float("nan"),
                           t_bulk_arr=float("nan"), waits=0)
        if self.wo_demand and self.wx_qstep is not None:  # brief T2: shares by the wire bytes per class of the last steps
            self.wx_qhist = (self.wx_qhist + [self.wx_qstep])[-WIRE_SHARE_STEPS:]
            mine = [sum(q[c] for q in self.wx_qhist) for c in (0, 1)]
            dev = torch.device("cuda", torch.cuda.current_device())
            tot = torch.tensor(mine, dtype=torch.float64, device=dev)
            torch.distributed.all_reduce(tot, group=self.intra_group)
            tot = tot.tolist()
            self.wx.shaper.set_shares([mine[c] / tot[c] if (tot[c] > 0 and mine[c] > 0) else self.wx_vshare for c in (0, 1)])
        self.wx.shaper.set_step(self.step, time.monotonic())
        if self.wx_pending is not None and self.wo_group:
            self._wire_late_shared()
        elif self.wx_pending is not None:
            self._wire_late()

    def _wire_parts(self, recs):
        return [(e, p) for r in recs for e in r.entries for p in e.parts]

    def _wire_buf(self, buf, dev) -> torch.Tensor:
        if len(buf) == 0:
            return torch.empty(0, dtype=torch.uint8, device=dev)
        return torch.frombuffer(buf, dtype=torch.uint8).to(dev)

    def _wire_pack_send(self, recs, gid):
        """Packs this rank's symbols of ``recs`` and queues the frames. Returns (the exchange's record, the head frame's
        event)."""
        from megatron.core.optimizer import xdc_wire

        wx, acc = self.wx, self.wx_acc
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
        steps = torch.stack([p.steps for _, p in parts])
        if self.wo_esc:  # brief T2
            rl, hl = [], []
            for _, p in parts:
                bm = p.bmap()
                rl.append(xdc_wire.bin_ranges(p.q, bm, NB))
                hl.append(xdc_wire.bin_hists(p.q, bm, NB))
            sel = xdc_wire.choose_widths(torch.stack(hl).cpu(), torch.stack(rl).cpu())
            pack = xdc_wire.pack_part_esc
        else:
            sel = torch.stack([xdc_wire.bin_ranges(p.q, p.bmap(), NB) for _, p in parts]).tolist()
            pack = xdc_wire.pack_part
        hmeta, hdata, bmeta, bdata = [], [], [], []
        for (e, p), r in zip(parts, sel):
            bm = p.bmap()
            m, d = pack(p.q, bm, hbins, r)
            hmeta.append(m)
            hdata += d
            if lag:
                m, d = pack(p.q, bm, bbins, r)
                bmeta.append(m)
                bdata += d
            acc["values"] += p.m * p.n
            acc["head_values"] += sum(p.nvals[: self.hb + 1]) if lag else p.m * p.n
        hbytes = torch.cat(hdata).cpu().numpy() if hdata else b""
        bbytes = torch.cat(bdata).cpu().numpy() if bdata else b""
        sbytes = steps.cpu().numpy().tobytes()
        seq = len(self.wx_cur)
        x = dict(seq=seq, recs=recs, gid=gid, ref=ref, own=None, group=None)
        self.wx_cur.append(x)
        hp = [sbytes, b"".join(hmeta), hbytes]
        ev = wx.send(xdc_wire.HEAD, self.step, self.instance, seq, hp)
        if self.wx_frames is not None:
            self.wx_frames.tx(self.step, seq, xdc_wire.HEAD, sum(len(y) for y in hp), ev)
        if lag:
            bp = [b"".join(bmeta), bbytes]
            evb = wx.send(xdc_wire.BULK, self.step, self.instance, seq, bp)
            if self.wx_frames is not None:
                self.wx_frames.tx(self.step, seq, xdc_wire.BULK, sum(len(y) for y in bp), evb)
        acc["frames"] += 1
        acc["t_queued"] = time.time()
        acc["t_pack"] += time.perf_counter() - t0
        return x, ev

    def _wire_meta(self) -> int:
        from megatron.core.optimizer import xdc_wire

        return xdc_wire.ESC_META.size if self.wo_esc else 5

    def _wire_unpack(self, data, off, meta, moff, p, bins):
        from megatron.core.optimizer import xdc_wire

        fn = xdc_wire.unpack_part_esc if self.wo_esc else xdc_wire.unpack_part
        return fn(data, off, meta, moff, p.wq, p.bmap(), bins, p.nvals)

    def _wire_unpack_head(self, buf, recs) -> None:
        """The partner's head frame of one exchange: its steps and its head class symbols into each part (wst, wq)."""
        dev = recs[0].view.device
        hbins = range(0, self.hb + 1) if self.lag > 0 else range(0, NB)
        parts = self._wire_parts(recs)
        ns, nm = len(parts) * NB * 4, len(parts) * len(hbins) * self._wire_meta()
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
            off, moff = self._wire_unpack(data, off, meta, moff, p, hbins)
        if off != data.numel():
            raise RuntimeError(f"xdc_codec wire: head frame data of {data.numel()} bytes, {off} used")

    def _wire_apply(self, x, direct: bool) -> None:
        """Forms, per coded matrix of the exchange x, what the all-reduce makes of the two buffer values and writes it:
        direct (the group's all-reduce has run): the reduced value; else the value both sides put before it."""
        lag = self.lag > 0
        recs, ref, own = x["recs"], x["ref"], x["own"]
        for i, r in enumerate(recs):
            for e in r.entries:
                sent = e.slice(r.view)
                tot, put = self._wire_reduce(own[e] if own is not None else sent, self._wire_partner(e, lag))
                if ref is not None:
                    self.wx_mism += (_bits(e.slice(ref[i])) != _bits(tot)).sum()
                    if not direct:
                        self.wx_mism += (_bits(self._wire_reduce(put, put)[0]) != _bits(tot)).sum()
                sent.copy_(tot if direct else put)

    def _wire_recv(self, cls: int, step: int, seq: int):
        buf, t_arr, waited = self.wx.recv(cls, step, seq)
        if self.wx_frames is not None:
            self.wx_frames.rx(step, seq, cls, len(buf), time.time() - waited, t_arr, waited)
        return buf, t_arr, waited

    def _wire_exchange(self, recs, gid=None) -> None:
        """One exchange call: pack and send this rank's symbols of ``recs``, receive the partner's head class, decode it
        and put half of the sum of the two buffer values into each coded matrix's view."""
        from megatron.core.optimizer import xdc_wire

        wx, acc = self.wx, self.wx_acc
        x, ev = self._wire_pack_send(recs, gid)
        acc["t_head_tx"] += wx.wait_sent(ev)
        buf, _, waited = self._wire_recv(xdc_wire.HEAD, self.step, x["seq"])
        acc["t_head_rx"] += waited
        acc["waits"] += 1
        t2 = time.perf_counter()
        self._wire_unpack_head(buf, recs)
        self._wire_apply(x, False)
        x["ref"] = None
        torch.cuda.synchronize()
        acc["t_decode"] += time.perf_counter() - t2

    def _wire_send(self, group, recs) -> None:
        """Brief T2 (option once): pack and send, keep the own contribution aside, zeros in the view for the group's
        all-reduce; at the step's last coded group: the one wait for all head frames, decode, write."""
        from megatron.core.optimizer import xdc_wire

        acc = self.wx_acc
        x, _ = self._wire_pack_send(recs, id(group))
        t0 = time.perf_counter()
        last = len(self.wx_cur) == self.wx_ngroups
        x["group"], x["own"] = group, {}
        for r in recs:
            for e in r.entries:
                v = e.slice(r.view)
                x["own"][e] = v.clone()
                if not last:
                    v.zero_()
        acc["t_pack"] += time.perf_counter() - t0
        if not last:
            return
        bufs = []
        for y in self.wx_cur:
            buf, _, waited = self._wire_recv(xdc_wire.HEAD, self.step, y["seq"])
            acc["t_head_rx"] += waited
            bufs.append(buf)
        acc["waits"] += 1
        t2 = time.perf_counter()
        for y, buf in zip(self.wx_cur, bufs):
            self._wire_unpack_head(buf, y["recs"])
            self._wire_apply(y, y is not x)
            y["own"] = y["ref"] = None
            if y is not x:  # Megatron's copy-back of the group ran on the zeros
                back = getattr(y["group"], "_copy_back_extra_main_grads", None)
                if back is not None:
                    back()
            y["group"] = None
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

    def _wire_late_recv(self, step: int, x) -> float:
        """lag:1: the partner's bulk symbols of exchange x of the previous step (waits for them), its whole decoded
        message, its late bulk for this step and the pure messages' sum. Returns the seconds after the wait."""
        from megatron.core.optimizer import xdc_wire

        acc = self.wx_acc
        bbins = range(self.hb + 1, NB)
        scale = self._own_scale()
        recs = x["recs"]
        dev = recs[0].view.device
        buf, t_arr, waited = self._wire_recv(xdc_wire.BULK, step, x["seq"])
        acc["t_bulk_wait"] += waited
        acc["t_bulk_arr"] = time.time() - (time.monotonic() - t_arr)
        t0 = time.perf_counter()
        parts = self._wire_parts(recs)
        nm = len(parts) * len(bbins) * self._wire_meta()
        g = self._wire_buf(buf, dev)
        meta, data = bytes(buf[:nm]), g[nm:]
        off = moff = 0
        for e, p in parts:
            off, moff = self._wire_unpack(data, off, meta, moff, p, bbins)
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
        return time.perf_counter() - t0

    def _wire_late_check(self, step: int, check: bool, dev) -> None:
        """The basis comparison of a diagnostic step, after its deferred state update (self.step = that step)."""
        if check:
            bases = [t for e in self.entries for p in e.parts for t in (p.basis.U, p.basis.hh)]
            self.basis_mismatch = self._mismatch(int_checksum(bases, dev) if bases else torch.zeros((), dtype=torch.int64, device=dev))
            for row in self.rows:
                if row[0] == step:
                    row[22] = self.basis_mismatch

    def _wire_late(self) -> None:
        """lag:1, first exchange call of the next step: the partner's late bulk of every exchange of the previous step,
        then the state update of the previous step (and its basis comparison)."""
        step, st2, dvar, measure, check = self.wx_pending
        self.wx_pending = None
        acc = self.wx_acc
        t_late = 0.0
        for x in self.wx_prev:
            t_late += self._wire_late_recv(step, x)
        t0 = time.perf_counter()
        dev = torch.device("cuda", torch.cuda.current_device())
        cur, self.step = self.step, step  # the state update of ``step`` (seeds)
        try:
            self._state_link(dev, st2, dvar, measure)
            self._wire_late_check(step, check, dev)
        finally:
            self.step = cur
        torch.cuda.synchronize()
        acc["t_late"] += t_late + time.perf_counter() - t0

    def _wire_late_shared(self) -> None:
        """Brief T2 (option group), first exchange call of the next step: the part of the previous step's state update
        that is shared between the groups (no bulk needed)."""
        step, st2, dvar, measure, check = self.wx_pending
        dev = torch.device("cuda", torch.cuda.current_device())
        cur, self.step = self.step, step
        try:
            self._state_link(dev, st2, dvar, measure, defer=True)
            self.wx_left = len(self.wx_prev)
            if self.wx_left == 0:  # the basis comparison is a collective of all ranks: after_step (all ranks in step)
                self.wx_check, self.wx_pending = (step, check), None
        finally:
            self.step = cur

    def _wire_late_group(self, gid) -> None:
        """Brief T2 (option group), a group's exchange call of the next step, before its encode: the partner's late bulk
        of this group, then the previous step's state update of this group's matrices."""
        x = self.wx_prevmap.pop(gid, None)
        if x is None:
            return
        step, st2, dvar, measure, check = self.wx_pending
        acc = self.wx_acc
        t_late = self._wire_late_recv(step, x)
        t0 = time.perf_counter()
        dev = x["recs"][0].view.device
        kind, send, dv, fac, pkt, measure = self.wx_sl
        cur, self.step = self.step, step
        try:
            self._state_link_parts(dev, kind, send, dv, fac, pkt, measure, {e for r in x["recs"] for e in r.entries})
            self.wx_left -= 1
            if self.wx_left == 0:  # the ranks' last coded groups differ: the basis comparison waits for after_step
                self.wx_check, self.wx_pending = (step, check), None
        finally:
            self.step = cur
        torch.cuda.synchronize()
        acc["t_late"] += t_late + time.perf_counter() - t0

    def _wire_row(self) -> None:
        """The finished step's row of xdc_wire_r<rank>.csv."""
        if self.wx is None or self.wx_acc is None:
            return
        a, wx = self.wx_acc, self.wx
        tx, rx, busy, q = list(wx.tx), list(wx.rx), wx.busy(), list(wx.queued)
        ltx, lrx, lbusy, lq = self.wx_last
        self.wx_last = (tx, rx, busy, q)
        self.wx_qstep = [float(q[0] - lq[0]), float(q[1] - lq[1])]
        mism = int(self.wx_mism) if self.wire == 2 else -1
        bad = int(self.wx_bad)
        self.wx_mism.zero_()
        self.wx_bad.zero_()
        row = [self.wx_step, self.instance, a["frames"], a["values"], a["head_values"], tx[0] - ltx[0],
               tx[1] - ltx[1], rx[0] - lrx[0], rx[1] - lrx[1], a["t0"], a["t_pack"], a["t_head_tx"],
               a["t_head_rx"], a["t_bulk_wait"], a["t_decode"], a["t_late"], busy - lbusy, a["t_exch"],
               a["t_queued"], a["t_bulk_arr"], mism, bad, wx.shaper.rate]
        if self.wx_t2:
            row += [a["waits"], wx.shaper.rates[1], q[0] - lq[0], q[1] - lq[1]]
        self.wx_rows.append(row)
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
                    w.writerow(WIRE_FIELDS2 if self.wx_t2 else WIRE_FIELDS)
                w.writerows(self.wx_rows)
        self.wx_rows = []
        if self.wx_frames is not None and self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            self.wx_frames.flush(os.path.join(self.out_dir, f"xdc_wire_frames_r{self.rank:03d}.csv"),
                                 None if final else (self.wx_step or 0) - 1)

