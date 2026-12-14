"""Reference for tests/test_muon_spectral.py: SpectralStepAdapter of patch set muon-spectral as it was
before the measurement stagger (patch of 2026-12-08 00:50, unit test job 5562224), copied verbatim.
The test checks that the new adapter with every = 1 logs the same numbers on the same inputs."""
import math
import os
from typing import Any, Dict, Optional

import torch


class SpectralStepAdapter:
    """Per-rank step factors for Muon, steered online by the slope of the loss after each step.

    Muon moves every singular direction u_i v_i^T of its Nesterov momentum N_t by the same
    distance. One step later the fresh gradient g_{t+1} gives the slope of the loss along each
    of these directions at the new weights: a_i = <g_{t+1}, u_i v_i^T> (times the direction's
    Newton-Schulz factor). a_i < 0: the step went beyond the optimum of that direction; a_i > 0:
    it fell short. The directions come from step t and the gradient from the batch of step
    t + 1, so batch noise does not bias the sign. a_i summed over a set of directions is the
    derivative of the loss with respect to that set's step factor (up to -lr).

    Directions are binned by rank (the largest, then up to 1, 2, 5, 10, 25, 50, 100% of
    min(m, n)). Per matrix and bin: A = sum a_i, D = sum |a_i|, both averaged over steps with
    decay ``beta``; r = A / D in [-1, 1]; the bin's step factor c follows
    log c += gain * r, kept in [floor, ceil] (ceil = 1: the step is only ever shortened; above 1
    a bin that is still descending after its steps may also get a longer step than Muon's).
    gain = 0 only measures (the update is returned as is).

    With ``log_dir``: per step and group of matrices of one shape a line per bin in
    adapt_r<rank>.csv (sums over the group's matrices and the bin's directions: a, |a|,
    in-sample slope before the step b, number of directions with a < 0, the step factors, and
    their minimum), and the controller state in state_r<rank>.pt (every ``save_every`` steps;
    loaded at the start if present, so a restart continues).
    """

    FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
    FIELDS = "step,rows,cols,part,bin,matrices,dirs,after,abs_after,before_in,uphill,sum_c,min_c"

    def __init__(self, gain: float, floor: float, beta: float = 0.9, log_dir: str = "",
                 step0: int = 0, save_every: int = 50, ceil: float = 1.0) -> None:
        if not (gain >= 0 and 0 < floor <= 1 <= ceil and 0 <= beta < 1):
            raise ValueError(
                f"adapt needs gain >= 0, 0 < floor <= 1 <= ceil, 0 <= beta < 1; got {gain}, {floor}, {ceil}, {beta}"
            )
        self.gain, self.floor, self.beta, self.ceil = float(gain), float(floor), float(beta), float(ceil)
        self.log_dir, self.save_every = log_dir, int(save_every)
        self.step = int(step0)  # optimizer steps done
        self.parts: Dict[Any, Dict[str, Any]] = {}
        self.order: list = []
        self.loaded: Optional[list] = None
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.log_file = None
        self.acc: Dict[Any, torch.Tensor] = {}
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            path = os.path.join(log_dir, f"state_r{self.rank:03d}.pt")
            if os.path.exists(path):
                saved = torch.load(path, map_location="cpu")
                self.step, self.loaded = int(saved["step"]), saved["parts"]
            log_path = os.path.join(log_dir, f"adapt_r{self.rank:03d}.csv")
            new = not os.path.exists(log_path)
            self.log_file = open(log_path, "a")
            if new:
                self.log_file.write(self.FIELDS + "\n")

    @staticmethod
    def bin_index(k: int, device=None) -> torch.Tensor:
        """Bin of each direction, directions in descending order of singular value."""
        idx = torch.empty(k, dtype=torch.long, device=device)
        lo = 0
        for b, hi in enumerate([1] + [max(1, math.ceil(f * k)) for f in SpectralStepAdapter.FRACS]):
            hi = max(hi, lo)
            idx[lo:hi] = b
            lo = hi
        return idx

    def _part(self, key: Any, update: torch.Tensor, label: int) -> Dict[str, Any]:
        st = self.parts.get(key)
        if st is None:
            m, n = update.shape
            nb = len(self.FRACS) + 1
            st = {"shape": (m, n), "label": label, "idx": self.bin_index(min(m, n), update.device),
                  "logc": torch.zeros(nb, dtype=torch.float64, device=update.device),
                  "num": torch.zeros(nb, dtype=torch.float64, device=update.device),
                  "den": torch.zeros(nb, dtype=torch.float64, device=update.device),
                  "vecs": None, "update": None}
            if self.loaded is not None:
                saved = self.loaded[len(self.order)] if len(self.order) < len(self.loaded) else None
                if saved is None or tuple(saved["shape"]) != (m, n):
                    raise RuntimeError(f"adapt state in {self.log_dir} does not match the matrices of this run")
                for name in ("logc", "num", "den"):
                    st[name].copy_(saved[name])
            self.parts[key] = st
            self.order.append(key)
        return st

    @staticmethod
    def _slopes(grad: torch.Tensor, vecs: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """<grad, update's part along direction i> for the directions in ``vecs`` (fp64)."""
        g, o = grad.double(), update.double()
        x = g @ o.t() if g.size(0) < g.size(1) else o.t() @ g
        return ((vecs.t() @ x) * vecs.t()).sum(1)

    @torch.no_grad()
    def update(self, key: Any, update: torch.Tensor, nest: torch.Tensor, grad: torch.Tensor,
               label: int = -1) -> torch.Tensor:
        """Return ``update`` (made from ``nest``) with the per-rank step factors applied.

        ``grad`` is this step's gradient: it scores the previous step of the same matrix first.
        """
        st = self._part(key, update, label)
        idx, nb = st["idx"], st["logc"].numel()
        row = torch.zeros(6, nb, dtype=torch.float64, device=update.device)
        if st["vecs"] is not None:
            a = self._slopes(grad, st["vecs"], st["update"])
            row[0].index_add_(0, idx, a)
            row[1].index_add_(0, idx, a.abs())
            row[3].index_add_(0, idx, (a < 0).double())
            st["num"].mul_(self.beta).add_(row[0], alpha=1 - self.beta)
            st["den"].mul_(self.beta).add_(row[1], alpha=1 - self.beta)
            if self.gain > 0:
                r = st["num"] / st["den"].clamp(min=torch.finfo(torch.float64).tiny)
                st["logc"].add_(r, alpha=self.gain).clamp_(min=math.log(self.floor), max=math.log(self.ceil))
        g = nest.double()
        wide = g.size(0) < g.size(1)
        _, vecs = torch.linalg.eigh(g @ g.t() if wide else g.t() @ g)
        vecs = vecs.flip(1)  # descending singular value
        c = st["logc"].exp()[idx]  # step factor per direction
        if self.log_file is not None:
            row[2].index_add_(0, idx, self._slopes(grad, vecs, update))
            row[4].index_add_(0, idx, c)
            row[5].fill_(float("inf")).index_reduce_(0, idx, c, "amin")
            group = (update.size(0), update.size(1), label)
            acc = self.acc.get(group)
            if acc is None:
                acc = self.acc[group] = torch.zeros(8, nb, dtype=torch.float64, device=update.device)
                acc[7].fill_(float("inf"))
            acc[:5] += row[:5]
            acc[5] += 1
            acc[6].index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
            acc[7] = torch.minimum(acc[7], row[5])
        st["vecs"], st["update"] = vecs, update.clone()
        if bool((c == 1).all()):
            return update
        less = (1.0 - c).to(update.dtype)
        v = vecs.to(update.dtype)
        if wide:
            return update - v @ (less[:, None] * (v.t() @ update))
        return update - ((update @ v) * less) @ v.t()

    def end_step(self) -> None:
        """Call once after every optimizer step: write the log lines, save the state."""
        self.step += 1
        if self.log_file is not None:
            for (m, n, label), acc in sorted(self.acc.items(), key=lambda kv: kv[0]):
                acc = acc.cpu()
                for b in range(acc.size(1)):
                    self.log_file.write(
                        f"{self.step},{m},{n},{label},{b},{int(acc[5, b])},{int(acc[6, b])},{acc[0, b]:.6e},"
                        f"{acc[1, b]:.6e},{acc[2, b]:.6e},{int(acc[3, b])},{acc[4, b]:.6f},{acc[7, b]:.6f}\n")
            self.log_file.flush()
            if self.step % self.save_every == 0:
                self.save()
        self.acc = {}

    def save(self) -> None:
        if not self.log_dir:
            return
        parts = [{"shape": self.parts[k]["shape"], "label": self.parts[k]["label"],
                  **{name: self.parts[k][name].cpu() for name in ("logc", "num", "den")}} for k in self.order]
        path = os.path.join(self.log_dir, f"state_r{self.rank:03d}.pt")
        torch.save({"step": self.step, "parts": parts}, path + ".tmp")
        os.replace(path + ".tmp", path)
        if self.step % (2 * self.save_every) == 0:
            torch.save({"step": self.step, "parts": parts},
                       os.path.join(self.log_dir, f"state_r{self.rank:03d}_s{self.step:07d}.pt"))
