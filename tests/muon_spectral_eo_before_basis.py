# Reference for tests/test_muon_spectral.py section (j): megatron/core/optimizer/emerging_optimizers.py as patched by
# muon-zero1 + muon-spectral (0001-muon-spectral.patch sha256 0738d759..., 2026-12-27, nesthead late, unit test 5727339),
# i.e. before the nesthead late basis (spectral_nesthead_basis), copied verbatim below these lines. Loaded by the test as
# megatron.core.optimizer._eo_before_basis (relative imports resolve in that package); basis buf is checked bitwise against it.
# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Emerging optimizer registry.

To add a new emerging optimizer:
  1. Define its optimizer class (or import it).
  2. Write its ``_<name>_init_state_fn`` and ``_<name>_config_to_kwargs``.
  3. Add an ``EmergingOptimizerEntry`` to ``_EMERGING_OPTIMIZERS`` at the bottom.
"""

import inspect
import math
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Literal, Optional, get_args

import torch
from torch.optim.optimizer import ParamsT

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.utils import get_pg_rank, get_pg_size, log_single_rank

from .optimizer_config import ParamKey, ParamPredicate

try:
    from emerging_optimizers import registry
    from emerging_optimizers.orthogonalized_optimizers import (
        AdaptiveMuon,
        OrthogonalizedOptimizer,
        get_muon_scale_factor,
    )
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import NSCoeffT, newton_schulz_tp

    # It is necessary to import optimizers for the registry to work.
    from emerging_optimizers.scalar_optimizers import Lion  # pylint: disable=unused-import
    from emerging_optimizers.soap import SOAP  # pylint: disable=unused-import

    HAVE_EMERGING_OPTIMIZERS = True
except ImportError:
    HAVE_EMERGING_OPTIMIZERS = False
    OrthogonalizedOptimizer = object
    AdaptiveMuon = object


logger = logging.getLogger(__name__)


def get_supported_coefficient_types() -> tuple[str, ...]:
    """Return the coefficient types supported by the installed emerging_optimizers.

    Reads the members of the ``NSCoeffT`` Literal type so that new types
    added upstream are automatically available without code changes here.
    """
    assert (
        HAVE_EMERGING_OPTIMIZERS
    ), "emerging_optimizers >= 0.2 is required for NSCoeffT. Please install or upgrade it."
    return get_args(NSCoeffT)


def validate_coefficient_type(coefficient_type: str) -> None:
    """Raise ``ValueError`` if *coefficient_type* is not supported."""
    supported = get_supported_coefficient_types()
    if coefficient_type not in supported:
        raise ValueError(
            f"Unsupported muon coefficient type '{coefficient_type}'. "
            f"Supported types: {supported}"
        )


# ===========================================================================
# Registry dataclass and public API
# ===========================================================================


def _eopt_init_state_fn(opt, config=None):
    """Initialize emerging optimizer state for torch_dist checkpoint format."""
    for group in opt.param_groups:
        # Checkpoint init needs state for all parameters, including those without grads yet.
        opt._init_group(group, skip_non_grad_params=False)


def _default_param_overrides_factory() -> Dict[ParamKey, Dict[str, Any]]:
    """Default param overrides: route non-linear/embedding params to Adam."""
    return {
        ParamKey(
            predicate=ParamPredicate(name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding)
        ): {'optimizer': 'adam'}
    }


@dataclass
class EmergingOptimizerEntry:
    """Everything needed to create and configure an emerging optimizer.

    Attributes:
        optimizer_cls: The torch optimizer class.
        init_state_fn: Lazily initialises optimizer state (needed for checkpoint formats).
        config_to_kwargs: ``(config, model_chunks, pg_collection) -> dict`` of constructor kwargs.
        default_param_overrides: Per-parameter config overrides applied automatically
            (e.g. route non-linear params to Adam).
    """

    optimizer_cls: type
    init_state_fn: Callable = _eopt_init_state_fn
    config_to_kwargs: Callable | None = None
    default_param_overrides: Dict[ParamKey, Dict[str, Any]] = field(
        default_factory=_default_param_overrides_factory
    )


def _create_emerging_optimizer(config, param_groups, eopt_name, model_chunks, pg_collection):
    """Instantiate an emerging optimizer and return it with its init_state_fn."""
    entry = _EMERGING_OPTIMIZERS[eopt_name]
    if entry.config_to_kwargs is not None:
        eopt_kwargs = entry.config_to_kwargs(config, model_chunks, pg_collection)
    else:
        eopt_kwargs = _default_adam_based_eopt_config_to_kwargs(
            eopt_name, config, model_chunks, pg_collection
        )
    optimizer = entry.optimizer_cls(param_groups, **eopt_kwargs)
    return optimizer, entry.init_state_fn


# ===========================================================================
# Shared helpers
# ===========================================================================


def _is_nonlinear_or_embedding(param):
    """True for parameters that should NOT use the emerging optimizer."""
    return getattr(param, 'is_embedding_or_output_parameter', False) or len(param.shape) != 2


def _get_qkv_split_shapes(model_cfg) -> list[int]:
    """Compute QKV split shapes from model config."""
    query_projection_size = (
        model_cfg.num_attention_heads // model_cfg.num_query_groups * model_cfg.kv_channels
    )
    if getattr(model_cfg, 'attention_output_gate', False):
        return [
            query_projection_size,
            query_projection_size,
            model_cfg.kv_channels,
            model_cfg.kv_channels,
        ]
    return [query_projection_size, model_cfg.kv_channels, model_cfg.kv_channels]


# ===========================================================================
# Registry – populated below only when emerging_optimizers is installed.
# ===========================================================================

_EMERGING_OPTIMIZERS: Dict[str, EmergingOptimizerEntry] = {}


# ===========================================================================
# Muon
# ===========================================================================


@torch.no_grad()
def spectral_update(grad: torch.Tensor, mode: str, param: float, rel_eps: float = 1e-4) -> torch.Tensor:
    """Muon update with an exact, reweighted spectrum (optional patch set muon-spectral).

    With G = U diag(s) V^T (from the eigendecomposition of the smaller Gram matrix in fp64: the
    Gram matrix squares the condition number, which fp32 cannot resolve for gradients with a few
    strong directions over a noisy bulk), the
    update is U diag(w(s)) V^T rescaled to the Frobenius norm sqrt(min(m, n)) of a full-rank polar
    factor, i.e. the RMS of Muon's ideal update, so that modes differ only in how the step is spread
    over the singular directions:

    - ``polar``: w = 1 (exact Muon; Newton-Schulz approximates it),
    - ``power``: w = s**param (param = 0: polar; param = 1: the normalized gradient),
    - ``top``:   w = 1 for the top ceil(param * min(m, n)) directions, 0 for the rest (no error
      feedback: the tail is dropped).

    Directions with s < rel_eps * max(s) count as numerically zero (w = 0).
    """
    g = grad.double()
    transpose = g.size(0) < g.size(1)
    if transpose:
        g = g.t()
    k = g.size(1)  # min(m, n); g is m x k with m >= k
    evals, vecs = torch.linalg.eigh(g.t() @ g)  # ascending, k x k
    s = evals.clamp(min=0).sqrt()
    smax = s.max()
    valid = s > rel_eps * smax
    if mode == "polar":
        w = torch.ones_like(s)
    elif mode == "power":
        w = s.pow(param)
    elif mode == "top":
        r = max(1, math.ceil(param * k))
        w = torch.zeros_like(s)
        w[-r:] = 1.0
    else:
        raise ValueError(f"unknown spectral mode {mode!r}")
    w = torch.where(valid, w, torch.zeros_like(w))
    # U diag(w) V^T = G V diag(w / s) V^T
    coef = torch.where(valid, w / s.clamp(min=torch.finfo(s.dtype).tiny), torch.zeros_like(s))
    update = g @ ((vecs * coef) @ vecs.t())
    norm = update.norm()
    if norm > 0:
        update = update * (math.sqrt(k) / norm)
    if transpose:
        update = update.t()
    return update.to(grad.dtype)


@torch.no_grad()
def damp_top_directions(update: torch.Tensor, grad: torch.Tensor, frac: float, factor: float) -> torch.Tensor:
    """Scale the part of ``update`` along the top singular directions of ``grad`` by ``factor``.

    ``grad`` is what the update was made from (Muon: the Nesterov momentum). Its top
    ceil(frac * min(m, n)) singular vectors on the smaller side come from the eigendecomposition
    of the smaller Gram matrix (fp64, see spectral_update). Newton-Schulz keeps the singular vectors
    of its input, so for update = U diag(p(s)) V^T this multiplies the top directions' p(s_i) by
    ``factor`` and leaves every other direction as it is (no rescaling of the whole update).
    factor = 1: unchanged; 0: no step along the top directions.
    """
    g = grad.double()
    wide = g.size(0) < g.size(1)
    gram = g @ g.t() if wide else g.t() @ g
    k = gram.size(0)
    r = max(1, math.ceil(frac * k))
    _, vecs = torch.linalg.eigh(gram)  # ascending
    top = vecs[:, -r:].to(update.dtype)
    if wide:  # top: left singular vectors
        return update - (1.0 - factor) * (top @ (top.t() @ update))
    return update - (1.0 - factor) * ((update @ top) @ top.t())


@torch.no_grad()
def damp_band_directions(update: torch.Tensor, grad: torch.Tensor, lo: float, hi: float, factor: float) -> torch.Tensor:
    """Scale the part of ``update`` along a band of singular directions of ``grad`` by ``factor``.

    Generalises damp_top_directions (2026-12-24, launch.sh MUON_SPECTRAL=band:<lo>:<hi>:<a>). With
    k = min(m, n) and the singular directions of ``grad`` ranked 1, 2, ... by singular value (smaller
    Gram matrix's eigendecomposition in fp64, as damp_top_directions), the band is the ranks
    ceil(lo * k) + 1 ... max(1, ceil(hi * k)): the rank fractions in (lo, hi], counted the way
    damp_top_directions counts its top ceil(frac * k). lo = 0 selects the same directions with the same
    arithmetic, so damp_band_directions(u, g, 0, f, a) equals damp_top_directions(u, g, f, a) bitwise.
    Every direction outside the band stays as it is and the update is not rescaled: the removed part is
    (1 - factor) x the projection of ``update`` on the band. factor = 1: unchanged; 0: no step along
    the band. An empty band (ceil(lo * k) >= ceil(hi * k)) returns ``update`` itself.
    """
    g = grad.double()
    wide = g.size(0) < g.size(1)
    gram = g @ g.t() if wide else g.t() @ g
    k = gram.size(0)
    r_hi = min(k, max(1, math.ceil(hi * k)))
    r_lo = min(k, max(0, math.ceil(lo * k)))
    if r_lo >= r_hi:
        return update
    _, vecs = torch.linalg.eigh(gram)  # ascending
    band = vecs[:, k - r_hi : k - r_lo].to(update.dtype)
    if wide:  # band: left singular vectors
        return update - (1.0 - factor) * (band @ (band.t() @ update))
    return update - (1.0 - factor) * ((update @ band) @ band.t())


@torch.no_grad()
def nesterov_head_input(
    nest: torch.Tensor, buf: torch.Tensor, frac: float, lookahead: float = 0.0, mu: Optional[float] = None
) -> torch.Tensor:
    """Muon's Nesterov input with the fresh gradient kept only in the head of the momentum's spectrum.

    2026-12-24, launch.sh MUON_SPECTRAL=nesthead:<frac> (way 3 of the dictionary / index splits). Muon with
    Nesterov orthogonalizes N = g.lerp(buf, mu) = buf + (1 - mu)(g - buf), buf = the momentum after this step's
    lerp. With ``nest`` = N this returns

        buf + (1 - mu) [(g - buf) - P_bulk(g - buf)] = nest - P_bulk(nest - buf),
        P_bulk(X) = (I - U_h U_h^T) X (I - V_h V_h^T),

    U_h, V_h = the top h = ceil(frac * k) singular directions of ``buf`` (k = min(m, n), counted as
    damp_top_directions counts its top). It uses (1 - mu)(g - buf) = nest - buf, so neither g nor mu is needed.
    In buf's singular basis the result equals ``nest`` except in the bulk block (both indices > h), where it
    equals ``buf``: the fresh term enters only through the head. The smaller side's singular vectors come from
    the smaller Gram matrix's eigendecomposition in fp64 (as damp_top_directions), the larger side's head from
    a QR of buf times them (the span of U_h, orthonormal to rounding; if buf has rank < h, arbitrary within
    buf's null space). h = k (frac = 1): ``nest`` itself (plain Muon); h = 0 (frac = 0): ``buf`` itself (what
    nesterov=False orthogonalizes). Computed in fp64, returned in nest's dtype; ``buf`` is not modified.

    ``lookahead`` = k (2026-12-27, launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>; analysis/2026-12-25-adaptive-link-codec
    THEORY_link.md section 14, point 3): the bulk gets the k-step look-ahead mu^k buf + (1 - mu^k) g instead of heavy
    ball, the head plain Muon's input as before:

        N_std + (mu - mu^k) P_bulk(g - buf) = nest + c P_bulk(nest - buf),  c = (mu - mu^k) / (1 - mu),

    ``mu`` = the momentum of the lerp (needed for k != 0 only). k = 0 (default): the code path above, unchanged
    (c = -1); k = 1: ``nest`` itself (c = 0, plain Muon); h = 0 with k != 0: nest + c (nest - buf) everywhere.
    """
    if lookahead != 0.0 and lookahead != 1.0:
        coeff = nesterov_lookahead_coeff(mu, lookahead)
    b = buf.double()
    wide = b.size(0) < b.size(1)
    if wide:
        b = b.t()
    k = b.size(1)  # min(m, n); b is m x k with m >= k
    h = min(k, max(0, math.ceil(frac * k)))
    if h >= k or lookahead == 1.0:
        return nest
    if h == 0:
        if lookahead != 0.0:  # P_bulk = I: mu^k buf + (1 - mu^k) g everywhere
            return (nest.double() + coeff * (nest.double() - buf.double())).to(nest.dtype)
        return buf
    _, vecs = torch.linalg.eigh(b.t() @ b)  # ascending
    v = vecs[:, -h:]  # top h singular vectors on the smaller side, k x h
    u, _ = torch.linalg.qr(b @ v)  # orthonormal basis of the top h on the larger side, m x h
    x = nest.double() - buf.double()
    if wide:
        x = x.t()
    x = x - u @ (u.t() @ x)
    x = x - (x @ v) @ v.t()  # P_bulk(nest - buf)
    if wide:
        x = x.t()
    if lookahead != 0.0:  # k-step look-ahead in the bulk
        return (nest.double() + coeff * x).to(nest.dtype)
    return (nest.double() - x).to(nest.dtype)


def nesterov_lookahead_coeff(mu: Optional[float], lookahead: float) -> float:
    """c = (mu - mu^k) / (1 - mu), so that N_std + (mu - mu^k)(g - buf) = nest + c (nest - buf) (nesterov_head_input)."""
    if mu is None or not 0.0 <= mu < 1.0:
        raise ValueError(f"nesthead look-ahead k needs a momentum 0 <= mu < 1, got {mu}")
    if not (math.isfinite(lookahead) and lookahead >= 0.0):
        raise ValueError(f"nesthead look-ahead needs a number k >= 0, got {lookahead}")
    return (mu - mu ** lookahead) / (1.0 - mu)


def nesterov_lookahead_full(nest: torch.Tensor, buf: torch.Tensor, lookahead: float, mu: Optional[float]) -> torch.Tensor:
    """The k-step look-ahead on the whole matrix, mu^k buf + (1 - mu^k) g = nest + c (nest - buf), c = nesterov_lookahead_coeff.

    2026-12-27, nesthead late (launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>:1): L_n, kept for step n + 1. ``nest`` = Muon's
    Nesterov input g.lerp(buf, mu), ``buf`` = the momentum after this step's lerp. Computed in fp64, returned in buf's dtype;
    k = 1 gives nest exactly (c = 0), k = 0 gives buf (c = -1).
    """
    c = nesterov_lookahead_coeff(mu, lookahead)
    n = nest.double()
    return (n + c * (n - buf.double())).to(buf.dtype)


def nesterov_head_late_input(nest: torch.Tensor, buf: torch.Tensor, late: torch.Tensor, frac: float) -> torch.Tensor:
    """Muon's Nesterov input in the head of the momentum's spectrum and ``late`` in the bulk: nest + P_bulk(late - nest).

    2026-12-27, nesthead late (launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>:1): the bulk of the update one step late,
    emulated in the optimizer without a link. With late = L_(n-1) = mu^k buf_(n-1) + (1 - mu^k) g_(n-1) (nesterov_lookahead_full of
    the previous step) this is

        P_head(N_std,n) + P_bulk(L_(n-1)),  P_bulk(X) = (I - U_h U_h^T) X (I - V_h V_h^T),

    U_h, V_h = the top h = ceil(frac min(m, n)) singular directions of ``buf`` (this step's momentum), computed as in
    nesterov_head_input. The momentum itself stays on time. h = min(m, n): ``nest`` itself; h = 0: ``late`` (in nest's
    dtype). Computed in fp64, returned in nest's dtype; no argument is modified.
    """
    b = buf.double()
    wide = b.size(0) < b.size(1)
    if wide:
        b = b.t()
    k = b.size(1)  # min(m, n); b is m x k with m >= k
    h = min(k, max(0, math.ceil(frac * k)))
    if h >= k:
        return nest
    if h == 0:
        return late.to(nest.dtype)
    _, vecs = torch.linalg.eigh(b.t() @ b)  # ascending
    v = vecs[:, -h:]  # top h singular vectors on the smaller side, k x h
    u, _ = torch.linalg.qr(b @ v)  # orthonormal basis of the top h on the larger side, m x h
    x = late.double() - nest.double()
    if wide:
        x = x.t()
    x = x - u @ (u.t() @ x)
    x = x - (x @ v) @ v.t()  # P_bulk(late - nest)
    if wide:
        x = x.t()
    return (nest.double() + x).to(nest.dtype)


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
    gain = 0 only measures (the update is returned as is: the very same tensor).

    Measurement stagger ``every`` = K (gain 0 only): matrix part number j (order of first
    appearance) is "armed" on the optimizer steps t with (t + j) % K == 0: its eigendecomposition
    is done, the in-sample slope before the step logged, and its directions (fp32) and update (own
    dtype) are kept; on step t + 1 they are scored against that step's gradient and freed (unless
    the part is armed again, as always for K = 1). So every part is measured every K-th step,
    1/K of the parts per step, and memory and time are 1/K of K = 1. K = 1 is the unstaggered
    measurement.

    With ``log_dir``: per step and group of matrices of one shape a line per bin in
    adapt_r<rank>.csv (sums over the group's matrices and the bin's directions: a, |a|,
    in-sample slope before the step b, number of directions with a < 0, the step factors, and
    their minimum; ``matrices`` / ``dirs`` count the armed parts and their directions (denominator
    of b and of the factors), ``mats_after`` / ``dirs_after`` the scored ones (denominator of a,
    |a| and the uphill count)), and the controller state in state_r<rank>.pt (every
    ``save_every`` steps; loaded at the start if present, so a restart continues). On the first
    three steps of a process and on its step 2K one line per rank goes to stdout with the bytes
    the adapter holds and the seconds it spent in that step (timed with CUDA synchronization on
    those steps only).
    """

    FRACS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.0)
    FIELDS = ("step,rows,cols,part,bin,matrices,dirs,after,abs_after,before_in,uphill,sum_c,min_c,"
              "dirs_after,mats_after")

    def __init__(self, gain: float, floor: float, beta: float = 0.9, log_dir: str = "",
                 step0: int = 0, save_every: int = 50, ceil: float = 1.0, every: int = 1) -> None:
        if not (gain >= 0 and 0 < floor <= 1 <= ceil and 0 <= beta < 1):
            raise ValueError(
                f"adapt needs gain >= 0, 0 < floor <= 1 <= ceil, 0 <= beta < 1; got {gain}, {floor}, {ceil}, {beta}"
            )
        if int(every) != every or every < 1:
            raise ValueError(f"adapt: the measurement stagger must be an integer >= 1, got {every}")
        if every > 1 and gain != 0:
            raise ValueError(f"adapt: a measurement stagger (every = {every}) needs gain 0 (measure only), got {gain}")
        self.gain, self.floor, self.beta, self.ceil = float(gain), float(floor), float(beta), float(ceil)
        self.every = int(every)
        self.log_dir, self.save_every = log_dir, int(save_every)
        self.step = int(step0)  # optimizer steps done
        self.proc_steps = 0  # optimizer steps done by this process
        self.report_at = {1, 2, 3, 2 * self.every}
        self.timing = True  # time (and report) the coming step
        self.t_step, self.n_armed, self.n_scored = 0.0, 0, 0
        self.parts: Dict[Any, Dict[str, Any]] = {}
        self.order: list = []
        self.loaded: Optional[list] = None
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        self.tag = f"r{self.rank:03d}"
        self.log_file = None
        self.acc: Dict[Any, torch.Tensor] = {}
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            path = os.path.join(log_dir, f"state_{self.tag}.pt")
            if os.path.exists(path):
                saved = torch.load(path, map_location="cpu")
                self.step, self.loaded = int(saved["step"]), saved["parts"]
            log_path = os.path.join(log_dir, f"adapt_{self.tag}.csv")
            new = not os.path.exists(log_path)
            self.log_file = open(log_path, "a")
            if new:
                self.log_file.write(self.FIELDS + "\n")
        print(f"[spectral-adapt] rank {self.rank}: adapter created (gain {self.gain}, floor {self.floor}, every {self.every}, "
              f"step {self.step}{', state loaded' if self.loaded is not None else ''}, log {log_dir or 'none'})", flush=True)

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
            st = {"shape": (m, n), "label": label, "j": len(self.order),
                  "idx": self.bin_index(min(m, n), update.device),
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
                if self.every > 1 and bool(st["logc"].ne(0).any()):
                    raise RuntimeError(f"adapt state in {self.log_dir} has step factors != 1; a stagger needs factors 1")
            self.parts[key] = st
            self.order.append(key)
        return st

    @staticmethod
    def _slopes(grad: torch.Tensor, vecs: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """<grad, update's part along direction i> for the directions in ``vecs`` (fp64)."""
        g, o = grad.double(), update.double()
        x = g @ o.t() if g.size(0) < g.size(1) else o.t() @ g
        del g, o
        v = vecs.double()
        return ((v.t() @ x) * v.t()).sum(1)

    def _acc(self, update: torch.Tensor, label: int, nb: int) -> torch.Tensor:
        """Per-step sums of one shape group: after, |after|, before_in, uphill, sum_c, matrices,
        dirs, min_c, dirs_after, mats_after."""
        group = (update.size(0), update.size(1), label)
        acc = self.acc.get(group)
        if acc is None:
            acc = self.acc[group] = torch.zeros(10, nb, dtype=torch.float64, device=update.device)
            acc[7].fill_(float("inf"))
        return acc

    def held_bytes(self) -> tuple:
        """Bytes of the directions and updates kept between two steps, and the parts holding them."""
        vb = ub = n = 0
        for st in self.parts.values():
            if st["vecs"] is not None:
                vb += st["vecs"].numel() * st["vecs"].element_size()
                ub += st["update"].numel() * st["update"].element_size()
                n += 1
        return vb, ub, n

    @torch.no_grad()
    def update(self, key: Any, update: torch.Tensor, nest: torch.Tensor, grad: torch.Tensor,
               label: int = -1) -> torch.Tensor:
        """Return ``update`` (made from ``nest``) with the per-rank step factors applied.

        ``grad`` is this step's gradient: it scores the previous measured step of the same matrix
        first.
        """
        st = self._part(key, update, label)
        armed = (self.step + 1 + st["j"]) % self.every == 0  # self.step + 1: the step being taken
        scored = st["vecs"] is not None
        if not (armed or scored):
            return update
        timed = self.timing and update.is_cuda
        if timed:
            torch.cuda.synchronize(update.device)
            t0 = time.perf_counter()
        idx, nb = st["idx"], st["logc"].numel()
        acc = self._acc(update, label, nb) if self.log_file is not None else None
        if scored:
            row = torch.zeros(3, nb, dtype=torch.float64, device=update.device)
            a = self._slopes(grad, st["vecs"], st["update"])
            row[0].index_add_(0, idx, a)
            row[1].index_add_(0, idx, a.abs())
            row[2].index_add_(0, idx, (a < 0).double())
            st["num"].mul_(self.beta).add_(row[0], alpha=1 - self.beta)
            st["den"].mul_(self.beta).add_(row[1], alpha=1 - self.beta)
            if self.gain > 0:
                r = st["num"] / st["den"].clamp(min=torch.finfo(torch.float64).tiny)
                st["logc"].add_(r, alpha=self.gain).clamp_(min=math.log(self.floor), max=math.log(self.ceil))
            if acc is not None:
                acc[0] += row[0]
                acc[1] += row[1]
                acc[3] += row[2]
                acc[8].index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
                acc[9] += 1
            st["vecs"], st["update"] = None, None
            self.n_scored += 1
        out = update
        if armed:
            g = nest.double()
            wide = g.size(0) < g.size(1)
            gram = g @ g.t() if wide else g.t() @ g
            del g
            _, vecs = torch.linalg.eigh(gram)
            del gram
            vecs = vecs.flip(1)  # descending singular value
            c = st["logc"].exp()[idx]  # step factor per direction
            if acc is not None:
                acc[2].index_add_(0, idx, self._slopes(grad, vecs, update))
                acc[4].index_add_(0, idx, c)
                acc[5] += 1
                acc[6].index_add_(0, idx, torch.ones_like(idx, dtype=torch.float64))
                min_c = torch.full((nb,), float("inf"), dtype=torch.float64, device=update.device)
                acc[7] = torch.minimum(acc[7], min_c.index_reduce_(0, idx, c, "amin"))
            st["vecs"], st["update"] = vecs.float(), update.clone()
            self.n_armed += 1
            if self.every == 1 and not bool((c == 1).all()):  # with a stagger the factors are all 1
                less = (1.0 - c).to(update.dtype)
                v = vecs.to(update.dtype)
                if wide:
                    out = update - v @ (less[:, None] * (v.t() @ update))
                else:
                    out = update - ((update @ v) * less) @ v.t()
        if timed:
            torch.cuda.synchronize(update.device)
            self.t_step += time.perf_counter() - t0
        return out

    def end_step(self) -> None:
        """Call once after every optimizer step: write the log lines, save the state."""
        self.step += 1
        self.proc_steps += 1
        if self.log_file is not None:
            for (m, n, label), acc in sorted(self.acc.items(), key=lambda kv: kv[0]):
                acc = acc.cpu()
                for b in range(acc.size(1)):
                    self.log_file.write(
                        f"{self.step},{m},{n},{label},{b},{int(acc[5, b])},{int(acc[6, b])},{acc[0, b]:.6e},"
                        f"{acc[1, b]:.6e},{acc[2, b]:.6e},{int(acc[3, b])},{acc[4, b]:.6f},{acc[7, b]:.6f},"
                        f"{int(acc[8, b])},{int(acc[9, b])}\n")
            self.log_file.flush()
            if self.step % self.save_every == 0:
                self.save()
        self.acc = {}
        if self.timing:
            vb, ub, n = self.held_bytes()
            print(f"[spectral-adapt] rank {self.rank} step {self.step} (process step {self.proc_steps}, every {self.every}): "
                  f"holds {(vb + ub) / 1e9:.3f} GB ({vb / 1e9:.3f} directions + {ub / 1e9:.3f} updates) for {n} of "
                  f"{len(self.order)} parts; {self.t_step:.3f} s in the adapter this step "
                  f"({self.n_armed} armed, {self.n_scored} scored)", flush=True)
        self.timing = (self.proc_steps + 1) in self.report_at
        self.t_step, self.n_armed, self.n_scored = 0.0, 0, 0

    def save(self) -> None:
        if not self.log_dir:
            return
        parts = [{"shape": self.parts[k]["shape"], "label": self.parts[k]["label"],
                  **{name: self.parts[k][name].cpu() for name in ("logc", "num", "den")}} for k in self.order]
        path = os.path.join(self.log_dir, f"state_{self.tag}.pt")
        torch.save({"step": self.step, "parts": parts}, path + ".tmp")
        os.replace(path + ".tmp", path)
        if self.step % (2 * self.save_every) == 0:
            torch.save({"step": self.step, "parts": parts},
                       os.path.join(self.log_dir, f"state_{self.tag}_s{self.step:07d}.pt"))


class TensorParallelMuon(OrthogonalizedOptimizer):
    """Tensor Parallel Muon optimizer."""

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        spectral_mode: str = "ns",
        spectral_param: float = 0.0,
        spectral_factor: float = 0.0,
        spectral_beta: float = 0.9,
        spectral_log_dir: str = "",
        spectral_step0: int = 0,
        spectral_ceil: float = 1.0,
        spectral_every: int = 1,
        spectral_lo: float = 0.0,
        spectral_nesthead: float = -1.0,
        spectral_nesthead_k: float = 0.0,
        spectral_nesthead_late: int = 0,
    ) -> None:
        if num_ns_steps < 1:
            raise ValueError(f"num_ns_steps must be at least 1, got {num_ns_steps}")
        if spectral_mode not in ("ns", "polar", "power", "top", "damp", "adapt"):
            raise ValueError(
                f"spectral_mode must be ns, polar, power, top, damp or adapt, got {spectral_mode!r}"
            )
        if spectral_every != 1 and spectral_mode != "adapt":
            raise ValueError(f"muon_spectral_every (measurement stagger) applies to spectral_mode adapt only, got {spectral_mode!r}")

        def scaled_orthogonalize_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
        ) -> torch.Tensor:
            log_single_rank(
                logger,
                logging.DEBUG,
                f'Orthogonalizing grad with {num_ns_steps} steps, '
                f'{coefficient_type} coefficient, '
                f'{scale_mode} scale mode, extra_scale_factor={extra_scale_factor}',
            )
            size = [grad.size(-2), grad.size(-1)]
            if partition_dim is not None:
                size[partition_dim] *= get_pg_size(tp_group)
            orth_grad = newton_schulz_tp(
                grad,
                steps=num_ns_steps,
                coefficient_type=coefficient_type,
                tp_group=tp_group,
                partition_dim=partition_dim,
                tp_mode="duplicated" if tp_mode == "blockwise" else tp_mode,
            )
            scale_factor = get_muon_scale_factor(size[0], size[1], mode=scale_mode)
            return orth_grad * scale_factor * extra_scale_factor

        def spectral_update_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
        ) -> torch.Tensor:
            if partition_dim is not None and get_pg_size(tp_group) > 1:
                raise ValueError("Muon spectral modes support tensor parallel size 1 only")
            update = spectral_update(grad, spectral_mode, spectral_param)
            scale_factor = get_muon_scale_factor(grad.size(-2), grad.size(-1), mode=scale_mode)
            return update * scale_factor * extra_scale_factor

        newton_schulz_update_fn = scaled_orthogonalize_fn
        # band (launch.sh MUON_SPECTRAL=band:<lo>:<hi>:<a>) = mode damp with a lower edge spectral_lo > 0:
        # the step along the rank fractions (lo, hi] multiplied by a (damp_band_directions); lo = 0 is damp
        if spectral_lo != 0.0:
            if spectral_mode != "damp":
                raise ValueError(f"muon_spectral_lo (band) applies to spectral_mode damp only, got {spectral_mode!r}")
            if not 0.0 < spectral_lo < spectral_param <= 1.0:
                raise ValueError(
                    f"band: need 0 < muon_spectral_lo < muon_spectral_param <= 1, got {spectral_lo}, {spectral_param}"
                )
        # nesthead (launch.sh MUON_SPECTRAL=nesthead:<frac>, 2026-12-24) = mode ns of another Nesterov input: the
        # fresh gradient enters only along the head of the momentum's spectrum (nesterov_head_input, orthogonalize)
        self.spectral_nesthead = None
        if spectral_nesthead >= 0.0:
            if spectral_mode != "ns":
                raise ValueError(f"muon_spectral_nesthead applies to spectral_mode ns only, got {spectral_mode!r}")
            if not spectral_nesthead <= 1.0:
                raise ValueError(f"nesthead: need 0 <= muon_spectral_nesthead <= 1, got {spectral_nesthead}")
            if not nesterov:
                raise ValueError("muon_spectral_nesthead changes the Nesterov input: needs nesterov=True")
            if pg_collection is not None and any(
                get_pg_size(getattr(pg_collection, name, None)) > 1
                for name in ("tp", "expt_tp", "gtp_remat", "expt_gtp_remat")
            ):
                raise ValueError("muon_spectral_nesthead supports tensor parallel size 1 only (no GTP remat)")
            self.spectral_nesthead = float(spectral_nesthead)
        # nesthead k (launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>, 2026-12-27): the bulk gets the k-step look-ahead
        # mu^k buf + (1 - mu^k) g; 0 = heavy ball (nesthead as before, the same code path), 1 = plain Muon
        self.spectral_nesthead_k = float(spectral_nesthead_k)
        if self.spectral_nesthead_k != 0.0:
            if self.spectral_nesthead is None:
                raise ValueError("muon_spectral_nesthead_k needs muon_spectral_nesthead >= 0 (mode nesthead)")
            nesterov_lookahead_coeff(momentum, self.spectral_nesthead_k)  # raises unless 0 <= mu < 1 and k >= 0
        # nesthead late (launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>:1, 2026-12-27): the bulk gets the previous step's
        # k-step look-ahead L_(n-1) (nesterov_head_late_input), the head and the momentum stay on time. L lives in pinned
        # host memory in the momentum's dtype (_nesthead_late_held, not in the state dict: the first step after a start
        # or a load uses N_std). 0 = off (the code paths above unchanged)
        self.spectral_nesthead_late = int(spectral_nesthead_late)
        self._nesthead_late_held = {}
        if self.spectral_nesthead_late not in (0, 1) or self.spectral_nesthead_late != spectral_nesthead_late:
            raise ValueError(f"muon_spectral_nesthead_late must be 0 or 1, got {spectral_nesthead_late!r}")
        if self.spectral_nesthead_late:
            if self.spectral_nesthead is None:
                raise ValueError("muon_spectral_nesthead_late needs muon_spectral_nesthead >= 0 (mode nesthead)")
            nesterov_lookahead_coeff(momentum, self.spectral_nesthead_k)  # raises unless 0 <= mu < 1 (k = 0 too)

        def damped_update_fn(
            grad: torch.Tensor,
            tp_group: torch.distributed.ProcessGroup,
            partition_dim: int | None = None,
        ) -> torch.Tensor:
            if partition_dim is not None and get_pg_size(tp_group) > 1:
                raise ValueError("Muon spectral modes support tensor parallel size 1 only")
            update = newton_schulz_update_fn(grad, tp_group, partition_dim)
            if spectral_lo != 0.0:
                return damp_band_directions(update, grad, spectral_lo, spectral_param, spectral_factor)
            return damp_top_directions(update, grad, spectral_param, spectral_factor)

        if spectral_mode == "damp":
            scaled_orthogonalize_fn = damped_update_fn
        elif spectral_mode not in ("ns", "adapt"):
            scaled_orthogonalize_fn = spectral_update_fn
        # adapt: Newton-Schulz, then per-rank step factors steered by the slope after each step
        self.spectral_adapter = None
        if spectral_mode == "adapt":
            self.spectral_adapter = SpectralStepAdapter(
                spectral_param, spectral_factor, spectral_beta, spectral_log_dir, spectral_step0,
                ceil=spectral_ceil, every=spectral_every,
            )

        self.pg_collection = pg_collection
        self.tp_mode = tp_mode
        self.split_qkv = split_qkv
        self.is_qkv_fn = is_qkv_fn
        self.qkv_split_shapes = qkv_split_shapes

        weight_decay_method = "decoupled" if use_decoupled_weight_decay else "l2"
        # Use explicit class call instead of super() so that subclasses with
        # multiple inheritance (e.g. TensorParallelAdaptiveMuon) don't route
        # through an intermediate class that doesn't accept scaled_orthogonalize_fn.
        OrthogonalizedOptimizer.__init__(
            self,
            params,
            lr,
            momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            weight_decay_method=weight_decay_method,
            fp32_matmul_prec=fp32_matmul_prec,
            scaled_orthogonalize_fn=scaled_orthogonalize_fn,
        )

    def scaled_orthogonalize_fn_with_gtp_remat(self, p, grad, tp_group, partition_dim):
        """All-gather grad along GTP_remat/EGTP_remat dim 0, orthogonalize, then slice back.

        GTP_remat shards weights along dim 0 independently of TP's partition_dim. Newton-Schulz
        needs the full weight matrix, so we reconstruct the GTP_remat dimension before running
        the TP-aware orthogonalization, then extract the local GTP_remat shard from the result.
        When GTP_remat is inactive this is a plain passthrough to scaled_orthogonalize_fn.
        """
        # TODO: Clean up code that determines if parameter is a MoE layer and which TP group to use
        is_expert = getattr(p, 'expert_tp', False)
        gtp_remat_group = (
            (self.pg_collection.expt_gtp_remat if is_expert else self.pg_collection.gtp_remat)
            if self.pg_collection
            else None
        )

        if gtp_remat_group is None or get_pg_size(gtp_remat_group) <= 1:
            return self.scaled_orthogonalize_fn(grad, tp_group, partition_dim)

        # Parameters with is_gtp_weight_remat=False are not sharded along the
        # GTP process group, and do not require all-gathering prior to
        # orthogonalization.
        if not getattr(p, 'is_gtp_weight_remat', False):
            return self.scaled_orthogonalize_fn(grad, tp_group, partition_dim)

        gtp_remat_size = get_pg_size(gtp_remat_group)
        gtp_rank = get_pg_rank(gtp_remat_group)
        shards = [torch.empty_like(grad) for _ in range(gtp_remat_size)]
        torch.distributed.all_gather(shards, grad, gtp_remat_group)
        gathered_grad = torch.cat(shards, dim=0)

        gathered_grad = self.scaled_orthogonalize_fn(gathered_grad, tp_group, partition_dim)

        shard_size = gathered_grad.shape[0] // gtp_remat_size
        return gathered_grad[gtp_rank * shard_size : (gtp_rank + 1) * shard_size].contiguous()

    def orthogonalize(self, p: torch.Tensor, grad: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Orthogonalize the momentum.

        Args:
            p: The parameter tensor. i is necessary to pass param tensor in addition to
                momentum because a lot of information is only available in the param tensor,
                attributes for example.
            grad: The momentum tensor.

        Returns:
            The orthogonalized gradient tensor.
        """
        if self.spectral_nesthead is not None:  # muon-spectral nesthead: the fresh term in the head only
            grad = self._nesthead_input(p, grad, kwargs.get("momentum"))
        # TODO(deyuf): switch to group
        if self.pg_collection:
            tp_group = (
                self.pg_collection.expt_tp
                if getattr(p, 'expert_tp', False)
                else self.pg_collection.tp
            )
        else:
            tp_group = None
        partition_dim = None if self.tp_mode == "blockwise" else getattr(p, "partition_dim", None)
        if partition_dim == -1:
            partition_dim = None

        if self.split_qkv and self.is_qkv_fn(p):  # type: ignore[misc]
            grad_shape = grad.shape
            qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
            if qkv_split_shapes is None:
                qkv_split_shapes = self.qkv_split_shapes
            if qkv_split_shapes is None:
                raise RuntimeError("Muon QKV split requested but qkv_split_shapes is not set")
            qkv_split_dim = sum(qkv_split_shapes)
            if grad_shape[0] % qkv_split_dim != 0:
                raise RuntimeError(
                    f"Muon QKV split shape mismatch: grad_shape={tuple(grad_shape)}, "
                    f"split_shapes={qkv_split_shapes}"
                )
            log_single_rank(
                logger,
                logging.DEBUG,
                f'qkv split grad shape {grad_shape}, split shapes {qkv_split_shapes}',
            )
            num_query_groups = grad_shape[0] // qkv_split_dim
            qkv_grads = torch.split(
                grad.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1
            )
            qkv_grads = [g.reshape(-1, grad_shape[-1]) for g in qkv_grads]
            raw_grads = [None] * len(qkv_grads)
            if self.spectral_adapter is not None:
                raw_grads = torch.split(
                    p.grad.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1
                )
                raw_grads = [g.reshape(-1, grad_shape[-1]) for g in raw_grads]

            qkv_grads = [
                self._orthogonalize_part(p, j, g, raw, tp_group, partition_dim).view(
                    num_query_groups, -1, grad_shape[-1]
                )
                for j, (g, raw) in enumerate(zip(qkv_grads, raw_grads))
            ]
            grad = torch.cat(qkv_grads, dim=1).view(grad_shape)
        else:
            grad = self._orthogonalize_part(p, -1, grad, p.grad, tp_group, partition_dim)
        return grad

    def _orthogonalize_part(self, p, part, grad, raw_grad, tp_group, partition_dim):
        """Update of one separately orthogonalized matrix; spectral mode "adapt" rescales it."""
        update = self.scaled_orthogonalize_fn_with_gtp_remat(p, grad, tp_group, partition_dim)
        if self.spectral_adapter is None:
            return update
        if update.shape != grad.shape or (partition_dim is not None and get_pg_size(tp_group) > 1):
            raise ValueError("Muon spectral modes support tensor parallel size 1 only")
        return self.spectral_adapter.update((id(p), part), update, grad, raw_grad, label=part)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        loss = OrthogonalizedOptimizer.step(self, closure)
        if self.spectral_adapter is not None:
            self.spectral_adapter.end_step()
        return loss

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if self.spectral_nesthead_late:  # nesthead late: L is not in the state dict; the next step uses N_std
            self._nesthead_late_held = {}
        super().load_state_dict(state_dict)

    def _nesthead_input(self, p: torch.Tensor, grad: torch.Tensor, mu: Optional[float] = None) -> torch.Tensor:
        """Mode nesthead: the Nesterov input with the fresh gradient kept in the head of buf's spectrum only.

        OrthogonalizedOptimizer.step lerps state["momentum_buffer"] (= buf) towards p.grad (= g) and passes
        grad = g.lerp(buf, momentum) (nesterov=True) to orthogonalize, so buf of this step is in the state
        here and grad - buf = (1 - momentum)(g - buf). nesterov_head_input per separately orthogonalized part:
        Q, K, V of a fused QKV matrix (split as orthogonalize splits them, then concatenated back, so its own
        split sees the new input), else the whole matrix. frac 0: buf itself (P_bulk = I in every part, as
        nesterov=False); frac 1: grad itself (plain Muon). The momentum is not changed.
        Look-ahead k = spectral_nesthead_k (2026-12-27) with mu = the group's momentum (orthogonalize's kwargs):
        the bulk gets mu^k buf + (1 - mu^k) g (nesterov_head_input); k 0: as before, k 1: grad itself.
        """
        frac = self.spectral_nesthead
        lookahead = self.spectral_nesthead_k
        buf = self.state[p]["momentum_buffer"]
        if self.spectral_nesthead_late:  # late 1 (2026-12-27): before the shortcuts below (k 1 is not plain Muon here)
            return self._nesthead_late_input(p, grad, buf, mu)
        if lookahead == 1.0:
            return grad
        if frac == 0.0 and lookahead == 0.0:
            return buf
        if frac == 1.0:
            return grad
        if lookahead != 0.0 and mu is None:
            raise RuntimeError("nesthead look-ahead k: orthogonalize got no momentum in its kwargs")
        if not (self.split_qkv and self.is_qkv_fn(p)):  # type: ignore[misc]
            return nesterov_head_input(grad, buf, frac, lookahead, mu)
        grad_shape = grad.shape
        qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
        if qkv_split_shapes is None:
            qkv_split_shapes = self.qkv_split_shapes
        if qkv_split_shapes is None or grad_shape[0] % sum(qkv_split_shapes) != 0:
            raise RuntimeError(
                f"Muon QKV split (nesthead): grad_shape={tuple(grad_shape)}, split_shapes={qkv_split_shapes}"
            )
        qkv_split_dim = sum(qkv_split_shapes)
        num_query_groups = grad_shape[0] // qkv_split_dim
        parts = zip(
            torch.split(grad.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1),
            torch.split(buf.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1),
        )
        parts = [
            nesterov_head_input(
                n.reshape(-1, grad_shape[-1]), b.reshape(-1, grad_shape[-1]), frac, lookahead, mu
            ).view(num_query_groups, -1, grad_shape[-1])
            for n, b in parts
        ]
        return torch.cat(parts, dim=1).view(grad_shape)

    def _nesthead_late_input(
        self, p: torch.Tensor, nest: torch.Tensor, buf: torch.Tensor, mu: Optional[float]
    ) -> torch.Tensor:
        """Mode nesthead with late 1 (launch.sh MUON_SPECTRAL=nesthead:<frac>:<k>:1, 2026-12-27): the bulk one step late.

        With M_n = mu M_(n-1) + (1 - mu) G_n (buf) and the bulk of G arriving one step late, the bulk's momentum is M_(n-1)
        and its k-step look-ahead input L_(n-1) = mu^k M_(n-1) + (1 - mu^k) G_(n-1) (= N^(k-1)_n - (1 - mu^k)(G_n - G_(n-1))).
        So no link is needed: the momentum stays as it is (on time), L_n = nesterov_lookahead_full(nest, buf) is kept for
        the next step, and Newton-Schulz gets N_std,n + P_bulk(L_(n-1) - N_std,n) (nesterov_head_late_input; P_bulk in
        this step's buf basis, per separately orthogonalized part: Q, K, V of a fused QKV matrix split as _nesthead_input
        splits them). First step after a start or a load (no L yet): N_std. k = 1 emulates plain Muon with the bulk one
        step late, k = 2 the two-step look-ahead with the bulk one step late. L is kept per matrix in pinned host memory
        in buf's dtype (4 B per value for fp32 buf) and copied to the device for this step only (blocking copies).
        """
        if mu is None:
            raise RuntimeError("nesthead late: orthogonalize got no momentum in its kwargs")
        held = self._nesthead_late_held.get(p)
        late = None if held is None else held.to(nest.device)  # L_(n-1)
        cur = nesterov_lookahead_full(nest, buf, self.spectral_nesthead_k, mu)  # L_n
        if held is None:
            held = torch.empty(cur.shape, dtype=cur.dtype, device="cpu", pin_memory=cur.is_cuda)
            self._nesthead_late_held[p] = held
        held.copy_(cur)
        del cur
        if late is None:
            return nest
        frac = self.spectral_nesthead
        if not (self.split_qkv and self.is_qkv_fn(p)):  # type: ignore[misc]
            return nesterov_head_late_input(nest, buf, late, frac)
        grad_shape = nest.shape
        qkv_split_shapes = getattr(p, "qkv_split_shapes", None)
        if qkv_split_shapes is None:
            qkv_split_shapes = self.qkv_split_shapes
        if qkv_split_shapes is None or grad_shape[0] % sum(qkv_split_shapes) != 0:
            raise RuntimeError(
                f"Muon QKV split (nesthead late): grad_shape={tuple(grad_shape)}, split_shapes={qkv_split_shapes}"
            )
        qkv_split_dim = sum(qkv_split_shapes)
        num_query_groups = grad_shape[0] // qkv_split_dim
        parts = zip(
            *(torch.split(x.view(num_query_groups, qkv_split_dim, -1), qkv_split_shapes, dim=1) for x in (nest, buf, late))
        )
        parts = [
            nesterov_head_late_input(
                n.reshape(-1, grad_shape[-1]), b.reshape(-1, grad_shape[-1]), l.reshape(-1, grad_shape[-1]), frac
            ).view(num_query_groups, -1, grad_shape[-1])
            for n, b, l in parts
        ]
        return torch.cat(parts, dim=1).view(grad_shape)


class TensorParallelAdaptiveMuon(TensorParallelMuon, AdaptiveMuon):
    """Tensor Parallel Adaptive Muon optimizer.

    This class extends Muon by adding AdamW-style or NorMuon-style second moment
    accumulation after orthogonalization. This idea was first explored in D.E. Carlson,
    E. Collins, Ya-Ping Hsieh, L. Carin, and V. Cevher. *Preconditioned spectral
    descent for deep learning.* In Advances in neural information processing systems 28 (2015).
    The step() method is overridden to include second moment normalization logic.

    Args:
        params: Iterable of parameters to optimize or dicts defining parameter groups.
        lr: Learning rate.
        momentum: The exponential decay rate for momentum.
        nesterov: Whether to use Nesterov momentum.
        weight_decay: Weight decay coefficient.
        use_decoupled_weight_decay: Whether to use decoupled weight decay.
        split_qkv: Whether to split QKV weights for orthogonalization.
        is_qkv_fn: Function to determine if a tensor is a QKV weight.
        qkv_split_shapes: Shapes for splitting QKV weights.
        fp32_matmul_prec: Precision for FP32 matrix multiplication.
        coefficient_type: The type of coefficient set to use for the Newton-Schulz iteration.
        num_ns_steps: The number of iteration steps to use in the Newton-Schulz iteration.
        scale_mode: The type of scale factor to use for the update.
        extra_scale_factor: The additional scale factor to use for the update.
        pg_collection: Process group collection for distributed training.
        tp_mode: Tensor parallel mode ("blockwise", "duplicated", or "distributed").
        moment2_method: Method for second moment accumulation ("adamuon" or "normuon").
        beta2: The exponential decay rate for second moment.
        eps: Small constant for numerical stability.
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 3e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        use_decoupled_weight_decay: bool = True,
        split_qkv: bool = False,
        is_qkv_fn: Callable[[torch.Tensor], bool] | None = None,
        qkv_split_shapes: list[int] | None = None,
        fp32_matmul_prec: str = "medium",
        coefficient_type: str = "quintic",
        num_ns_steps: int = 5,
        scale_mode: str = "spectral",
        extra_scale_factor: float = 1.0,
        pg_collection: Optional[ProcessGroupCollection] = None,
        tp_mode: Literal["blockwise", "duplicated", "distributed"] = "duplicated",
        moment2_method: Literal["adamuon", "normuon"] = "adamuon",
        beta2: float = 0.95,
        eps: float = 1e-8,
    ) -> None:
        TensorParallelMuon.__init__(
            self,
            params,
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            use_decoupled_weight_decay=use_decoupled_weight_decay,
            split_qkv=split_qkv,
            is_qkv_fn=is_qkv_fn,
            qkv_split_shapes=qkv_split_shapes,
            fp32_matmul_prec=fp32_matmul_prec,
            coefficient_type=coefficient_type,
            num_ns_steps=num_ns_steps,
            scale_mode=scale_mode,
            extra_scale_factor=extra_scale_factor,
            pg_collection=pg_collection,
            tp_mode=tp_mode,
        )
        self.moment2_method = moment2_method

        for group in self.param_groups:
            group.setdefault("beta2", beta2)
            group.setdefault("eps", eps)

    @torch.no_grad()  # type: ignore[misc]
    def step(self, closure: Optional[Callable] = None) -> Optional[float]:
        """Step function"""
        return AdaptiveMuon.step(self, closure)


def _kwargs_from_config(optimizer_cls: type, prefix: str, config) -> Dict[str, Any]:
    """Match ``optimizer_cls.__init__`` parameters to config attributes.

    For each init parameter, looks for ``{prefix}_{name}`` on *config* first,
    then falls back to ``{name}`` (unprefixed).  ``self`` and ``params`` are
    always skipped.
    """
    skip_params = {"self", "params"}
    sig = inspect.signature(optimizer_cls.__init__)
    kwargs: Dict[str, Any] = {}
    for name in sig.parameters:
        if name in skip_params:
            continue
        prefixed = f"{prefix}_{name}"
        if hasattr(config, prefixed):
            kwargs[name] = getattr(config, prefixed)
        elif hasattr(config, name):
            kwargs[name] = getattr(config, name)
    return kwargs


def _muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelMuon constructor kwargs."""
    kwargs = _kwargs_from_config(TensorParallelMuon, "muon", config)
    kwargs["is_qkv_fn"] = lambda p: getattr(p, "is_qkv", False)
    kwargs["qkv_split_shapes"] = _get_qkv_split_shapes(model_chunks[0].config)
    kwargs["pg_collection"] = pg_collection
    return kwargs


def _adaptive_muon_config_to_kwargs(config, model_chunks, pg_collection) -> Dict[str, Any]:
    """Convert OptimizerConfig to TensorParallelAdaptiveMuon constructor kwargs."""
    kwargs = _muon_config_to_kwargs(config, model_chunks, pg_collection)
    kwargs.pop("spectral_mode", None)  # muon-spectral: plain Muon only
    kwargs.pop("spectral_param", None)
    kwargs.pop("spectral_factor", None)
    kwargs.pop("spectral_beta", None)
    kwargs.pop("spectral_log_dir", None)
    kwargs.pop("spectral_step0", None)
    kwargs.pop("spectral_ceil", None)
    kwargs.pop("spectral_every", None)
    kwargs.pop("spectral_lo", None)
    kwargs.pop("spectral_nesthead", None)
    kwargs.pop("spectral_nesthead_k", None)
    kwargs.pop("spectral_nesthead_late", None)
    kwargs.update(_kwargs_from_config(TensorParallelAdaptiveMuon, "adaptive_muon", config))
    return kwargs


def _default_adam_based_eopt_config_to_kwargs(
    eopt_name, config, model_chunks, pg_collection
) -> Dict[str, Any]:
    """Convert OptimizerConfig to default emerging optimizer constructor kwargs."""
    kwargs = _kwargs_from_config(registry.get_optimizer_cls(eopt_name), eopt_name, config)
    kwargs["betas"] = (config.adam_beta1, config.adam_beta2)
    return kwargs


# -----------------------------------------------------------------------
# Register emerging optimizers
# -----------------------------------------------------------------------
_EMERGING_OPTIMIZERS.update(
    {
        'muon': EmergingOptimizerEntry(
            optimizer_cls=TensorParallelMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
        "adaptive_muon": EmergingOptimizerEntry(
            optimizer_cls=TensorParallelAdaptiveMuon,
            init_state_fn=_eopt_init_state_fn,
            config_to_kwargs=_adaptive_muon_config_to_kwargs,
            default_param_overrides={
                ParamKey(
                    predicate=ParamPredicate(
                        name="nonlinear_or_embedding", fn=_is_nonlinear_or_embedding
                    )
                ): {'optimizer': 'adam'}
            },
        ),
    }
)

# Register soap with default config
# TODO(skyw): register all emerging optimizers.
if HAVE_EMERGING_OPTIMIZERS:
    for eopt_name in registry.get_optimizer_name_list():
        if eopt_name in _EMERGING_OPTIMIZERS:
            # skip already registered local versions, e.g. TensorParallel versions.
            continue
        _EMERGING_OPTIMIZERS[eopt_name] = EmergingOptimizerEntry(
            optimizer_cls=registry.get_optimizer_cls(eopt_name)
        )
