# Optional patch sets (per job)

`patches/<tree>/*.patch` are applied to every job. A directory `patches/optional/<set>/` holds
patches that only jobs launched with `PATCHES=<set>` get:

```
patches/optional/<set>/megatron-bridge/NNNN-name.patch   # inside Megatron-Bridge/
patches/optional/<set>/megatron-lm/NNNN-name.patch       # inside Megatron-Bridge/3rdparty/Megatron-LM/
```

- Applied after the always-on patches of the same tree, sets in the order given
  (`PATCHES=a,b`), files in name order. Same header convention as the other patches.
- Each combination builds its own content-addressed code snapshot, so jobs with different sets
  can be queued and run at the same time; the run name gets `-p<set>` (train runs therefore
  never share checkpoints across sets).
- Write one with the usual workflow: edit the submodule working tree, `git -C <tree> diff > file`,
  then restore the working tree (`./code_store.sh` would make it an always-on patch instead).

Example: `PATCHES=my-change EXP_SUFFIX=a ./launch.sh train 8 1T` next to the same command
without `PATCHES`. A change that is only a config value (e.g. the optimizer: Megatron-Core
already has Muon, `optimizer.optimizer=muon` + `optimizer.muon_*`) needs no patch: use `EXTRA=`.

Sets in this repository:

| Set | What | Used by |
|---|---|---|
| `muon-zero1` | ZeRO-1 for Megatron-Core's layer-wise Muon (shard-aligned buffers) and optimizer instances (GLOBAL_DP) | `OPTIMIZER=muon-zero1` |
| `dion` | Dion (own implementation) with compressed cross-instance sync; needs `muon-zero1` first. `0002`: experimental drain / random directions and subspace diagnostics. `0003`: trace of single matrices (gradients and factors of every instance) and cancellation diagnostics. `0004`: factors rounded to steps of δ × column rms before the sum (emulates a coder's error). `0005`: consensus on the exchanged subspaces (no traffic, same update, stops the drift of the instances' momenta). `0006`: predictive coding of the factors (the rounded difference to a prediction from the last step's decoded factors; entropy of the symbols in the diagnostics; an emulation, no bit stream). Each default = the patch before, bitwise | `OPTIMIZER=dion-zero1`; `DION_DRAIN`, `DION_RANDOM`, `DION_DIAG`, `DION_TRACE`, `DION_QUANT*`, `DION_CONSENSUS`, `DION_PREDICT` |
| `muon-spectral` | Mode `damp`: Newton-Schulz with a shortened step along the momentum's top directions. Mode `adapt`: a step factor per matrix and rank bin, steered during training by the slope of the loss after each step (`SpectralStepAdapter`; unit tests `tests/test_muon_spectral.py`); with gain 0 a measurement stagger `MUON_ADAPT_EVERY=<K>` measures each matrix part every K-th step (memory and time / K, for 9B and 35B-A3B). Muon with an exact, reweighted spectrum (polar / power / top-fraction) for the spectral experiments. The patch is the one the monitor runs used (snapshots `src-72800ad22c8b`, `src-7b1b311112f7`; restored 2026-12-10) | `MUON_SPECTRAL=...` |
| `muon-boundary-layer` | Mode `bl` (2026-12-09, no lasting gain; split out of `muon-spectral` 2026-12-10): a sliding-mode boundary layer per singular direction (`BoundaryLayerAdapter`, a subclass of `SpectralStepAdapter`, plus hooks in the base class). Applies on top of `muon-spectral`; with it, `muon-spectral` + this set give the code of the bl runs 5574626–5574629. Also makes adapt mode split the QKV weights (an unused copy), so `launch.sh` adds it for `bl:<k>` only and refuses it in `PATCHES`; unit tests `tests/test_muon_boundary_layer.py` | `MUON_SPECTRAL=bl:<k>` (launch.sh adds the set) |
| `xdc-gradstat` | Read-only instrumentation of the gradients that cross between optimizer instances (GLOBAL_DP): `ddp.record_pre_inter_instance_grads` keeps each instance's own gradient shard before the inter-instance all-reduce; `megatron/core/optimizer/xdc_gradstat.py` writes per-matrix statistics of every step (both sides' norms, inner product, sign and profile agreement; inner products with earlier reduced gradients and with the momentum; how well earlier steps' energy profiles predict this step's) and, in trace windows, every instance's own gradients. Norm-only mode for large MoE models (`ddp.record_pre_inter_instance_sqnorms`: per parameter segment |own gradient|² before the exchange and |reduced gradient|² after it on every instance, global layer / expert ids, routers' tokens per expert; no copies). Needs `muon-zero1` first. Training is unchanged | `GRADSTAT=1`, `GRADSTAT=norms`, `GRADSTAT=both`, `GRADSTAT_TRACE=...` |
| `xdc-codec` | Emulated compressed exchange of the Muon gradients between the two optimizer instances (muon-zero1, GLOBAL_DP = 2): `megatron/core/optimizer/xdc_codec.py`; a hook right before the inter-instance all-reduce in `start_grad_sync` replaces each Muon matrix in the local shard by this instance's encoded-then-decoded gradient (scheme B: Muon-aware precision in a shared singular basis, capped at the noise; E: dithered uniform), so both instances apply the same decoded average; optional error feedback; `LayerWiseDistributedOptimizer` hooks for the shared state and diagnostics (bits, gradient / update error against an exact shadow momentum, bias). Off unless configured. Patches the same lines as `xdc-gradstat` (use one) | `XDC_CODEC=B:0.35` / `E:0.71`, `XDC_CODEC_EF=1` (launch.sh adds the set); test `tests/test_xdc_codec.py`; analysis/2026-12-09-xdc-gradient-codec (In-loop) |
