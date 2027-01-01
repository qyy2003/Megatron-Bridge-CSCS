"""Brief T2: second round of the wire option of xdc_codec.py (exact replacements on round one's module, 87ffe314...)."""
import sys

p = sys.argv[1]
s = open(p).read()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, (n, old[:120])
    s = s.replace(old, new)


# ---- docstring ---------------------------------------------------------------------------------
rep('''- A limited link: ``wire_schedule`` = a schedule file for xdc_wire.Shaper (capacity, delay, outages by training step).
''', '''- A limited link: ``wire_schedule`` = a schedule file for xdc_wire.Shaper (capacity, delay, outages by training step).

Wire, second round (2027-01-01, brief T2; ``configure(..., wire_opts="demand,group,once,esc")``, each off by default:
without them the module is round one's). None of them changes a number of the training:

- ``demand``: the limited link is shared between the rank pairs of a datacenter by the wire bytes each pair queued in
  the previous WIRE_SHARE_STEPS coded steps, per class (one all-reduce of two numbers inside the datacenter at the
  step's first exchange call; the first coded step uses the share of coded values). All pairs then finish a class
  together, up to the change of a pair's byte count from step to step.
- ``group`` (link h:acc:lag:1): the late bulk of bucket group g of step n is awaited at group g's exchange call of
  step n + 1, not at the step's first call, and the state update of step n runs there for that group's matrices only.
  No state is shared between groups but three vectors that do not depend on the bulk (the dither variances per part
  of this and the previous send step, and the count of held steps): they are set at the step's first call
  (_state_link(defer=True)); the per-matrix part (_state_link_parts) reads them by part index. The basis comparison
  of a diagnostic step is a collective of all ranks, and the ranks' last coded groups differ, so it is made at the
  start of the next step's after_step (the bases do not change in between).
- ``once``: each group's frames are sent when they are coded and the call returns without waiting. The group's coded
  matrices hold zeros during Megatron's all-reduce of the group (own contribution kept aside), so the all-reduce moves
  nothing for them. At the last coded group's call, before its all-reduce, the rank blocks once until the partner's
  head frames of all groups of the step have arrived, decodes them and writes the reduced value into every group's
  matrices: directly for the groups whose all-reduce has run (followed by Megatron's own copy-back for parameters
  with a separate main_grad), as the value both sides put for the last group. Nothing reads a gradient buffer between
  a group's all-reduce and the last group's call (start_grad_sync of the groups follow each other; the consumers,
  gradient clipping and the optimizers, run after finish_grad_sync).
- ``esc``: escape packing (xdc_wire.pack_part_esc) instead of one width per (part, bin).
- With any of them: xdc_wire_r<rank>.csv has the columns WIRE_FIELDS2 (waits = blocking waits for head frames in the
  step; rate_bulk; q_head / q_bulk = frame bytes queued in the step, the Adam part's included) and
  xdc_wire_frames_r<rank>.csv has one row per frame (xdc_wire.FRAME_FIELDS).
''')

# ---- constants ---------------------------------------------------------------------------------
rep('''LOG_FIELDS = (
''', '''WIRE_FIELDS2 = WIRE_FIELDS + ("waits", "rate_bulk", "q_head", "q_bulk")  # brief T2 (with a wire option)
WIRE_OPTS = ("demand", "group", "once", "esc")
WIRE_SHARE_STEPS = 4  # option demand: the shares come from the bytes queued in this many previous coded steps
LOG_FIELDS = (
''')

# ---- __init__ ----------------------------------------------------------------------------------
rep('''        self.wx_acc, self.wx_mism, self.wx_bad, self.wx_rows, self.wx_last = None, None, None, [], None
''', '''        self.wx_acc, self.wx_mism, self.wx_bad, self.wx_rows, self.wx_last = None, None, None, [], None
        # brief T2: the options; the deferred state update's shared part and the groups still to update; the previous
        # step's exchanges by group; coded groups per step; share of coded values; bytes queued in the last step; frames
        wo = set(cfg.get("wire_opts") or ())
        self.wo_demand, self.wo_group, self.wo_once, self.wo_esc = (x in wo for x in WIRE_OPTS)
        self.wx_t2 = bool(wo)
        self.wx_sl, self.wx_left, self.wx_prevmap, self.wx_ngroups, self.wx_vshare = None, 0, {}, 0, 1.0
        self.wx_qstep, self.wx_frames, self.wx_check, self.wx_qhist = None, None, None, []
''')

# ---- on_grad_sync ------------------------------------------------------------------------------
rep('''            t_w0 = time.perf_counter()
            self._wire_begin()
''', '''            t_w0 = time.perf_counter()
            self._wire_begin()
            if self.wo_group and self.wx_pending is not None:  # brief T2: this group's late bulk and state update
                self._wire_late_group(id(group))
''')
rep('''            if wrecs:
                self._wire_exchange(wrecs)
''', '''            if wrecs and self.wo_once:  # brief T2: send, no wait before the step's last coded group
                self._wire_send(group, wrecs)
            elif wrecs:
                self._wire_exchange(wrecs, id(group))
''')

rep('''        refresh = self.basis_every == 1 or self.n_basis % self.basis_every == 0  # G4: rebuild the shared basis now
        # momentum identical on both instances? (diagnostic steps)
''', '''        refresh = self.basis_every == 1 or self.n_basis % self.basis_every == 0  # G4: rebuild the shared basis now
        if self.wx_check is not None:  # brief T2 (option group): the previous step's basis comparison, its update is done
            (st_prev, ck_prev), self.wx_check = self.wx_check, None
            self._wire_late_check(st_prev, ck_prev, dev)
        # momentum identical on both instances? (diagnostic steps)
''')

# ---- the wire methods --------------------------------------------------------------------------
a = s.index("    # ---------------- brief T: the exchange as bytes over TCP (module xdc_wire) ---------------------\n")
b = s.index("    def _own_scale(self) -> float:\n")
s = s[:a] + open(sys.argv[2]).read() + s[b:]

# ---- _state_link: the shared part and the per-matrix part ---------------------------------------
rep('''    def _state_link(self, dev, st2, dvar, measure: bool) -> None:''',
    '''    def _state_link(self, dev, st2, dvar, measure: bool, defer: bool = False) -> None:''')
rep('''        fac = self.lk_jbar / self.n_dsend
        pkt = kind == "pkt"
        pi = 0
        for e in self.entries:
            Mn = self._mom(e)
            if Mn is None:
                Mn = torch.zeros(e.shape, dtype=torch.float32, device=dev)
            if e.rec.psum is not None and self.ready:  # lag: mean of the pure messages, not of the applied views''', '''        fac = self.lk_jbar / self.n_dsend
        pkt = kind == "pkt"
        if defer:  # brief T2 (wire option group): the per-matrix part follows per bucket group (_wire_late_group)
            self.wx_sl = (kind, send, dv, fac, pkt, measure)
            return
        self._state_link_parts(dev, kind, send, dv, fac, pkt, measure)

    def _state_link_parts(self, dev, kind, send, dv, fac, pkt, measure: bool, only=None) -> None:
        """The per-matrix part of _state_link (brief T2: split off unchanged; only = the entries to update, None = all)."""
        mu, scale = self.mu, self._own_scale()
        hbm = torch.arange(NB, device=dev) <= self.hb
        pi = 0
        for e in self.entries:
            if only is not None and e not in only:
                pi += len(e.parts)
                continue
            Mn = self._mom(e)
            if Mn is None:
                Mn = torch.zeros(e.shape, dtype=torch.float32, device=dev)
            if e.rec.psum is not None and self.ready:  # lag: mean of the pure messages, not of the applied views''')

# ---- configure ---------------------------------------------------------------------------------
rep('''              wire: int = 0, wire_schedule=None, wire_if=None) -> None:''',
    '''              wire: int = 0, wire_schedule=None, wire_if=None, wire_opts=None) -> None:''')
rep('''        _cfg["wire"], _cfg["wire_schedule"], _cfg["wire_if"] = int(wire), wire_schedule or None, wire_if or None
''', '''        _cfg["wire"], _cfg["wire_schedule"], _cfg["wire_if"] = int(wire), wire_schedule or None, wire_if or None
        wo = [x for x in (wire_opts.split(",") if isinstance(wire_opts, str) else (wire_opts or ())) if x]
        if any(x not in WIRE_OPTS for x in wo) or len(set(wo)) != len(wo):
            raise ValueError(f"xdc_codec: wire_opts must be a list of {WIRE_OPTS}, got {wire_opts!r}")
        if wo:  # brief T2 (only when set)
            _cfg["wire_opts"] = tuple(x for x in WIRE_OPTS if x in wo)
    elif wire_opts:
        raise ValueError("xdc_codec: wire_opts needs wire")
''')
open(p, "w").write(s)
print("edited", p)
