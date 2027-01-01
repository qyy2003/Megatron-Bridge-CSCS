#!/usr/bin/env python3
"""Pretrain Qwen3.5/3.6-35B-A3B from scratch with Megatron-Bridge on CSCS Alps (GH200).

A thin entry point around the official Megatron-Bridge recipe, following the same
pattern as the Nemotron 3.5 Lightning stage-0 ``train.py``:

  1. build the official recipe (default ``qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config``),
  2. merge the cluster profile YAML (``conf/*.yaml``): every deviation from the GB200
     recipe needed on GH200 + Slingshot lives there, documented,
  3. apply the data blend produced by ``data/build_blend.py`` (no blend = mock data),
  4. apply Hydra-style ``KEY=VALUE`` overrides; unknown keys are an error (Bridge itself only
     warns and silently skips them),
  5. optionally enable the nsys capture window and the per-step network-traffic callback,
  6. ``pretrain(cfg, forward_step, callbacks)``.

Launched once per GPU by ``srun`` (see ``train/rank_wrapper.sh``); Megatron-Bridge derives
RANK / WORLD_SIZE / LOCAL_RANK / MASTER_* from the Slurm environment.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import logging
import os
import signal
import socket
import sys
import time
from pathlib import Path


logger = logging.getLogger("mbcscs.pretrain")

DEFAULT_RECIPE = "qwen35_text_35b_a3b_pretrain_8gpu_gb200_bf16_config"
# /proc/meminfo, /proc/*/status, smaps_rollup and NUMA-node meminfo say "kB" but mean KiB (1024 B).
# The netlog and W&B memory values are GB = 1e9 bytes. Until 2026-12-08 they were KiB / 1e6, i.e.
# 2.4 % too low; records written since carry "host_mem_unit" (see NetTrafficCallback).
KIB_TO_GB = 1024 / 1e9
MEM_UNIT = "GB (1e9 bytes)"
CXI_TELEMETRY = "/sys/class/cxi/{dev}/device/telemetry/{counter}"
CXI_BYTE_COUNTERS = ("hni_sts_tx_ok_octets", "hni_sts_rx_ok_octets")


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    """Parse runner arguments; everything of the form KEY=VALUE is a config override."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default=DEFAULT_RECIPE, help="Exported megatron.bridge.recipes function, or qwen35_text_dense:<0.8B|2B|4B|9B>.")
    parser.add_argument("--profile", action="append", default=[], help="YAML merged onto the recipe (repeatable).")
    parser.add_argument("--blend", help="Blend JSON from data/build_blend.py. Omit for mock data.")
    parser.add_argument("--nsys-steps", help="START:END global steps captured by nsys (needs the nsys wrapper).")
    parser.add_argument("--nsys-ranks", default="0", help="Comma-separated global ranks run under nsys.")
    parser.add_argument("--net-log-dir", help="Write per-step timestamps + NIC byte deltas here (per node).")
    parser.add_argument("--batch-step-marker", help="With train.step_batch_size_schedule: stop before each "
                        "batch-size step and write this file (the job restarts training, see BatchSizeStepCallback).")
    parser.add_argument("--final-eval", type=int, default=1, choices=(0, 1),
                        help="0 = skip Bridge's validation + test passes after the last training step "
                             "(for runs whose last step is already an evaluation step).")
    parser.add_argument("--train-time-log", help="JSONL of every step's end time and cumulative training time "
                        "(kept across jobs); also logs time/* and vs_time/* charts to W&B.")
    parser.add_argument("--dion-diag-interval", type=int, default=0,
                        help="Every N steps log Dion's subspace diagnostics (patch dion/0002) to W&B and "
                             "dion_diag.jsonl next to --train-time-log (0 = off).")
    parser.add_argument("--dion-trace", default="",
                        help="Windows 'first:steps[,first:steps...]' of training iterations in which Dion "
                             "writes its trace of single matrices (patch dion/0003) to --dion-trace-dir.")
    parser.add_argument("--dion-trace-dir", default="", help="Directory of the Dion trace files.")
    parser.add_argument("--gradstat-dir", default="",
                        help="Every step, write statistics of the gradients that cross between optimizer "
                             "instances (patch set xdc-gradstat, needs ddp.record_pre_inter_instance_grads) "
                             "to this directory.")
    parser.add_argument("--gradstat-trace", default="",
                        help="first:steps[,first:steps...]: in these windows of iterations also write every "
                             "instance's own gradients of all Muon matrices to --gradstat-trace-dir.")
    parser.add_argument("--gradstat-trace-dir", default="", help="Directory of the gradient trace files.")
    parser.add_argument("--gradstat-norms-dir", default="",
                        help="Norm-only mode of xdc-gradstat (needs ddp.record_pre_inter_instance_sqnorms): "
                             "every step every instance writes |own gradient|^2 and |reduced gradient|^2 "
                             "per parameter segment, and the tokens per expert, to this directory.")
    parser.add_argument("--gradstat-norms-lags", default="",
                        help="With --gradstat-norms-dir: lags k, e.g. '1,2,4,8': per Muon matrix also |M|^2, "
                             "<G, M> and <G_t, G_{t-k}> (history in host memory). The run stops with an error "
                             "if a lag's field is missing on the step it first becomes available.")
    parser.add_argument("--xdc-codec", default="",
                        help="SCHEME:ALPHA (B or E, step size alpha), N:GROUP:LAMBDA (band noise, group T, U, M, L "
                             "or W), S (scaled sign), SB (scaled sign per rank bin in B's basis), K:FRAC (top-k), R:FRAC "
                             "(rank r) or X (pass-through: the exact gradient, brief G1.1): emulate a compressed exchange "
                             "of the Muon gradients between the two optimizer instances (patch set xdc-codec).")
    parser.add_argument("--xdc-codec-dir", default="", help="Per-step codec diagnostics (xdc_r<rank>.csv).")
    parser.add_argument("--xdc-codec-diag-every", type=int, default=5,
                        help="One-step update error and d_noise every N coded steps.")
    parser.add_argument("--xdc-codec-gain-every", type=int, default=10,
                        help="Scheme B: re-measure the Newton-Schulz gains every N coded steps.")
    parser.add_argument("--xdc-codec-ef", action="store_true",
                        help="Error feedback: each instance adds its residual to the next gradient before encoding.")
    parser.add_argument("--xdc-codec-clock", default="",
                        help="k:h:mode (scheme B or SB with --xdc-codec-ef only): two clocks, the head (rank bins to h%%, "
                             "h 1, 2, 5, 10, 25 or 50) every coded step, the bulk every k-th (mode burst or hold).")
    parser.add_argument("--xdc-codec-link", default="",
                        help="h:mode:pattern (scheme B or X with --xdc-codec-ef, not with --xdc-codec-clock): link "
                             "impairments on the two-clock burst path; mode acc (undelivered data sent later) or drop; "
                             "pattern per:k, rand:p, out:P:L, pkt:p, lag:d (bulk applied d steps late), lag:d+pkt:p, "
                             "per:k+lag:d, alllag:d, headlag:d, headlag:dh+lag:db (brief L13) or own:d / own:inf (own gradient now, the other's late), "
                             "own2:d (as own:d with two weight sets: each instance steps on its own gradient now and on "
                             "the decoded mean d steps later), ownhead:d / ownhead2:d (as own:d / own2:d with only the head "
                             "piece of the own gradient now, the decoded mean d steps late for everything else; brief L10: "
                             "+tail:t:d2 = the mean's ranks below t% d2 steps late), '+h' after "
                             "rand / out / pkt hits the head too.")
    parser.add_argument("--xdc-codec-link-dark", default="", choices=["", "step", "hold"],
                        help="With --xdc-codec-link: a step in which nothing arrives (rand / out with +h) is stepped on "
                             "momentum alone (step, default) or held: no optimizer step at all (hold).")
    parser.add_argument("--xdc-codec-link-gap", default="", choices=["", "full", "head"],
                        help="With --xdc-codec-link: in a coded step without bulk the Muon update of the coded matrices is "
                             "full (default) or restricted to the head directions of the codec's basis (head).")
    parser.add_argument("--xdc-codec-link-catchup", default="",
                        help="With --xdc-codec-link: on a step with an applied bulk the Muon update becomes "
                             "H + c (O - H) (H = its head part); c a number > 0, auto (coded steps since the previous "
                             "bulk step) or auto:<max>.")
    parser.add_argument("--xdc-codec-link-avg", type=int, default=0,
                        help="With --xdc-codec-link own2:d or ownhead2:d: average the two instances' coded Muon weights "
                             "after every N-th coded step (momenta not; 0: never). own2 / ownhead2 refuse checkpoint.save.")
    parser.add_argument("--xdc-codec-link-extrap", type=float, default=0.0,
                        help="With --xdc-codec-link lag:d or ownhead[2]:d1+tail:t:d2 (brief L12): the late bulk / tail is "
                             "applied as x_(n-d) + kappa (x_(n-d) - x_(n-d-1)); 0 = off.")
    parser.add_argument("--xdc-codec-link-hextrap", type=float, default=0.0,
                        help="With --xdc-codec-link headlag:d or headlag:dh+lag:db (brief L13): the late head is applied as "
                             "H_(n-dh) + kappa_h (H_(n-dh) - H_(n-dh-2)); 0 = off.")
    parser.add_argument("--xdc-codec-link-extrap-gap", type=int, default=1, choices=[1, 2],
                        help="With --xdc-codec-link-extrap (brief L14): 2 = the raw difference over two steps, "
                             "x_(n-d) + kappa (x_(n-d) - x_(n-d-2)).")
    parser.add_argument("--xdc-codec-link-mextrap", type=float, default=0.0,
                        help="Brief L14: the late piece of lag:d / headlag:dh+lag:db / +tail applied as P + kappa_m (S_n - "
                             "S_(n-1)), S the EMA (Muon's mu) of the raw late pieces; 0 = off; not with --xdc-codec-link-extrap.")
    parser.add_argument("--xdc-codec-snap", default="",
                        help="phi:r (brief S5; with --xdc-codec-link per:1 or lag:d): the head piece of every message from a "
                             "snapshot of the instance's reduced gradient after the first k = phi K of the step's K "
                             "microbatches (times K / k), quantized at r x the codec's step with its own dither; the rest "
                             "of the message as without it; forward_step is wrapped to count the training microbatches.")
    parser.add_argument("--xdc-codec-bins-every", type=int, default=0,
                        help="Scheme B: per rank bin CSV (bits, conditional entropy, noise / cap share, gains) every N "
                             "coded steps (0: off); B, S, SB and X (brief G2.3): per rank bin error of the Muon input "
                             "(xdc_nb_r<rank>.csv).")
    parser.add_argument("--xdc-codec-rc-every", type=int, default=0,
                        help="Scheme B: arithmetic coder on the rank's smallest part every N coded steps (0: off).")
    parser.add_argument("--xdc-codec-basis-every", type=int, default=1,
                        help="Brief G4: rebuild the codec's shared basis every K-th state update (B, SB, N; 1 = every step).")
    parser.add_argument("--xdc-codec-wire", type=int, default=0, choices=(0, 1, 2),
                        help="Brief T: 1 = the coded matrices cross as packed bytes over TCP between partner ranks "
                             "(module xdc_wire) instead of the all-reduce; 2 = also compared bitwise with the "
                             "emulator's all-reduces every step.")
    parser.add_argument("--xdc-codec-wire-schedule", default="",
                        help="Brief T: schedule file of the limited link (capacity, delay, outages by step).")
    parser.add_argument("--xdc-codec-wire-opts", default="",
                        help="Brief T2: comma list of demand, group, once, esc (xdc_codec.configure wire_opts).")
    parser.add_argument("--xdc-adam-wire", type=int, default=0, choices=(0, 1, 2),
                        help="Brief T2: the Adam part's coded pieces (scheme S, lag:1) as packed bytes over the codec's "
                             "connections; 2 = also compared with the all-reduce every step.")
    parser.add_argument("--xdc-codec-lags", action="store_true",
                        help="Brief G0: lag terms <G_t, G_t-1>, <G_t, G_t-2> of the exact sum (xdc_g_r<rank>.csv).")
    parser.add_argument("--xdc-codec-lean", action="store_true",
                        help="Codec without shadow momentum and bias sums (12 B per value less).")
    parser.add_argument("--xdc-adam", default="",
                        help="Q:B[:max|g128|g128h|sig], QS:B, E:ALPHA, S, K:FRAC, KR:FRAC or V:ALPHA: emulate a compressed "
                             "exchange of the Adam-trained part (embedding / output matrix; tensors under 65,536 values stay "
                             "exact) between the two optimizer instances (patch set xdc-codec, module xdc_adam).")
    parser.add_argument("--xdc-adam-dir", default="", help="Per-step diagnostics of --xdc-adam (xdc_adam_r<rank>.csv).")
    parser.add_argument("--xdc-adam-ef", action="store_true",
                        help="--xdc-adam with error feedback (a residual per datacenter and coded tensor).")
    parser.add_argument("--xdc-adam-bench", action="store_true",
                        help="Bench mode of xdc_adam: nothing is coded; every N-th step the candidates are evaluated "
                             "one-step on the real gradients and Adam state (xdc_adam_bench_r<rank>.csv).")
    parser.add_argument("--xdc-adam-link", default="",
                        help="With --xdc-adam (brief L11): the Adam part's decoded mean applied late (lag:<d>; nothing "
                             "for the first d coded steps) or the own gradient now and the other's message d steps late "
                             "(own:<d>; own:inf = never corrected), instance 0's view. X as the scheme = the exact exchange.")
    parser.add_argument("--xdc-adam-diag-every", type=int, default=5,
                        help="xdc_adam: one-step update error, d_noise, state check and bench every N coded steps.")
    parser.add_argument("--exit-deadline", type=float, default=0.0,
                        help="UNIX time (job_body.sh: Slurm end time - EXIT_MARGIN_MINS): save and exit at the first "
                             "step end after it. Lowers train.exit_duration_in_mins, which counts from Megatron's "
                             "start, never raises it.")
    parser.add_argument("--exit-signal", default="",
                        help="Signal name (e.g. USR1): Megatron's exit signal handler saves and exits at the next step "
                             "end once any rank receives it (train.exit_signal_handler).")
    parser.add_argument("--save-steps", default="",
                        help="Comma-separated iterations: save a checkpoint exactly there and nowhere else "
                             "(overrides checkpoint.save_interval at run time; keep checkpoint.most_recent_k=-1).")
    parser.add_argument("--lookahead", default="",
                        help="Comma-separated steps S: one-step lookahead measurement (train/lookahead.py) at the "
                             "end of step S+1 from theta_S; needs train_iters >= max(S) + 2.")
    parser.add_argument("--lookahead-dir", default="", help="Output directory of --lookahead (rank 0 CSVs).")
    parser.add_argument("--lookahead-eval-seqs", type=int, default=128,
                        help="Sequences of each evaluation batch (A' from batch S+1, B' from batch S+2).")
    parser.add_argument("--lookahead-alphas", default="0.5,1,2,4", help="Step multiples (all matrices).")
    parser.add_argument("--lookahead-kind-alphas", default="1,4", help="Step multiples (one matrix kind at a time).")
    parser.add_argument("--perbin", default="",
                        help="first:count: per-bin signal, noise, step response and basis persistence of Muon's "
                             "directions (train/perbin.py) at the end of iterations first .. first+count-1; needs "
                             "GLOBAL_DP >= 2 and ddp.record_pre_inter_instance_grads (patch set xdc-gradstat).")
    parser.add_argument("--perbin-dir", default="", help="Output directory of --perbin (one CSV per rank + steps.csv).")
    parser.add_argument("--perbin-smoke", type=int, default=1,
                        help="1 = on the first measured step re-evaluate the batch at the old weights and stop the "
                             "run unless loss and gradients reproduce training's.")
    parser.add_argument("--splitprobe", default="",
                        help="first:count: snapshot and optimistic-step measurements of the cross-datacenter gradient "
                             "exchange (train/splitprobe.py) at the end of iterations first .. first+count-1; same "
                             "requirements as --perbin; not with --perbin / --lookahead.")
    parser.add_argument("--splitprobe-dir", default="", help="Output directory of --splitprobe (CSVs per rank + steps.csv).")
    parser.add_argument("--adamstat-dir", default="",
                        help="AdamW gradient recorder (train/adamstat.py): every step, per hidden matrix, |G|^2, the "
                             "ranks' own gradients (noise split), lags 1/2/4/8, Adam's m before the step and the real "
                             "update (before / after inner products); CSVs in this directory. Needs Adam with the "
                             "distributed optimizer, GLOBAL_DP=1, TP=PP=CP=1; not with --lookahead / --perbin.")
    parser.add_argument("--adamstat-svd", type=int, default=1,
                        help="1 = --adamstat-dir also records the top singular value of G and its signed overlap "
                             "with the previous step's top singular vectors.")
    parser.add_argument("--adamstat-trace", default="",
                        help="With --adamstat-dir, 'first:steps[,first:steps...]': in these windows write both "
                             "half-batch gradients of every hidden matrix (bf16) and, at the window edges, Adam's "
                             "first and second moments to --adamstat-trace-dir (train/adamstat.py).")
    parser.add_argument("--adamstat-trace-dir", default="", help="Directory of the --adamstat-trace files.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve and print the config, then exit.")
    args, rest = parser.parse_known_args(argv)
    overrides = []
    for item in rest:
        if item.startswith("-") or "=" not in item:
            parser.error(f"unexpected argument {item!r}; config overrides must be KEY=VALUE")
        overrides.append(item)
    return args, overrides


QWEN35_DENSE_SIZES = ("0.8B", "2B", "4B", "9B")


def qwen35_text_dense_config(size: str):
    """Text-only pretraining config of a Qwen3.5 dense model (0.8B, 2B, 4B, 9B).

    Megatron-Bridge v0.6.2 ships a text pretraining recipe for the 9B only
    (``qwen35_text_9b_pretrain_8gpu_gb200_bf16_config``). The dense sizes share its architecture
    (hybrid Gated DeltaNet / gated attention 3:1, one MTP layer, the same tokenizer), so the
    smaller ones use the same recipe built from their own HF config ``Qwen/Qwen3.5-<size>-Base``
    (config + tokenizer files in HF_HOME; no weights: training from scratch).
    """
    from megatron.bridge.recipes.qwen.gb200 import qwen35 as recipe_module

    if size not in QWEN35_DENSE_SIZES:
        raise SystemExit(f"Qwen3.5 dense size must be one of {QWEN35_DENSE_SIZES}, got {size!r}")
    if size == "9B":
        return recipe_module.qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    official = recipe_module._QWEN35_9B_BASE
    recipe_module._QWEN35_9B_BASE = f"Qwen/Qwen3.5-{size}-Base"  # read by the recipe function only
    try:
        return recipe_module.qwen35_text_9b_pretrain_8gpu_gb200_bf16_config()
    finally:
        recipe_module._QWEN35_9B_BASE = official


def load_recipe(name: str):
    """Return the ConfigContainer of an exported Megatron-Bridge recipe function, or of
    ``qwen35_text_dense:<size>`` (:func:`qwen35_text_dense_config`)."""
    if name.startswith("qwen35_text_dense:"):
        return qwen35_text_dense_config(name.split(":", 1)[1])
    recipes = importlib.import_module("megatron.bridge.recipes")
    if not hasattr(recipes, name):
        raise SystemExit(f"recipe {name!r} is not exported by megatron.bridge.recipes")
    return getattr(recipes, name)()


def check_override_keys(cfg, overrides: list[str]) -> None:
    """Fail on override paths that do not exist in the config (typos would be skipped silently)."""
    import dataclasses

    for item in overrides:
        key = item.split("=", 1)[0].lstrip("+~")
        obj = cfg
        parts = key.split(".")
        for i, part in enumerate(parts):
            if not hasattr(obj, part):
                where = ".".join(parts[:i]) or "<root>"
                raise SystemExit(f"override {item!r}: {type(obj).__name__} at {where!r} has no field {part!r}")
            obj = getattr(obj, part)
            if obj is None and i < len(parts) - 1:
                raise SystemExit(f"override {item!r}: {'.'.join(parts[: i + 1])} is None; set it in Python")
            if i < len(parts) - 1 and not dataclasses.is_dataclass(obj):
                break


def yaml_keys(path: str) -> list[str]:
    """Flatten a profile YAML into KEY=VALUE-style paths for check_override_keys."""
    from omegaconf import OmegaConf

    keys: list[str] = []

    def walk(prefix: str, node) -> None:
        if isinstance(node, dict) and node and "_target_" not in node:
            for k, v in node.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v)
        else:
            keys.append(f"{prefix}=")

    walk("", OmegaConf.to_container(OmegaConf.load(path), resolve=False))
    return keys


def apply_blend(cfg, blend_path: str) -> None:
    """Point the dataset at the tokenized Lightning blend written by data/build_blend.py."""
    from megatron.bridge.recipes.utils.dataset_utils import get_blend_fields_from_data_paths

    spec = json.loads(Path(blend_path).read_text())
    if {"train", "valid", "test"} & spec.keys():
        blend, blend_per_split, split = get_blend_fields_from_data_paths(per_split_data_args_path=blend_path)
    else:
        blend, blend_per_split, _ = get_blend_fields_from_data_paths(data_paths=spec["data_paths"])
        split = spec.get("split", "9990,8,2")
    cfg.dataset.blend = blend
    cfg.dataset.blend_per_split = blend_per_split
    cfg.dataset.split = split
    n_prefixes = len(blend[0]) if blend else sum(len(b[0]) for b in blend_per_split if b)
    logger.info("data blend %s: %d prefixes, split=%s", blend_path, n_prefixes, split)


def widen_blend_surplus(cfg) -> None:
    """Give the blended validation/test splits room for Megatron's per-prefix rounding.

    Megatron builds every prefix's dataset with ``ceil(N * w) * (1 + mid_level_dataset_surplus)``
    samples but sizes the blended split as ``sum_p ceil(N * w_p)``, i.e. up to one sample per
    prefix more than N. With ~600-1100 prefixes and an evaluation split of a few thousand samples
    the default surplus (0.005) is far too small and the build fails with "The test blend
    oversamples the contributing datasets" (job 3702526). Allow one extra sample per prefix in
    the smallest evaluation split, +25%.
    """
    ds, val = cfg.dataset, cfg.validation
    if ds.blend is not None:
        n_prefixes = len(ds.blend[0])
    elif ds.blend_per_split is not None:
        n_prefixes = max(len(b[0]) for b in ds.blend_per_split if b)
    else:
        return
    gbs = val.eval_global_batch_size or cfg.train.global_batch_size
    sizes = []
    if val.eval_iters:
        sizes.append(val.eval_iters * gbs)  # test split
        if val.eval_interval:
            sizes.append((cfg.train.train_iters // val.eval_interval + 1) * val.eval_iters * gbs)
    if not sizes:
        return
    needed = 1.25 * n_prefixes / min(sizes)
    if needed > ds.mid_level_dataset_surplus:
        logger.info("dataset.mid_level_dataset_surplus %.4f -> %.4f (%d prefixes, smallest eval split %d samples)",
                    ds.mid_level_dataset_surplus, needed, n_prefixes, min(sizes))
        ds.mid_level_dataset_surplus = needed


def build_config(args: argparse.Namespace, overrides: list[str]):
    """Recipe -> cluster profile -> data blend -> CLI overrides -> profiling."""
    from megatron.bridge.training.config import ProfilingConfig
    from megatron.bridge.training.mixed_precision import get_mixed_precision_config
    from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides

    cfg = load_recipe(args.recipe)
    # Recipes may name the precision recipe as a string ("bf16_mixed"); at setup Bridge copies its
    # fields over cfg.ddp/cfg.optimizer, so materialize it to make its fields overridable.
    if isinstance(cfg.mixed_precision, str):
        cfg.mixed_precision = get_mixed_precision_config(cfg.mixed_precision)
    for profile in args.profile:
        check_override_keys(cfg, yaml_keys(profile))
        cfg = process_config_with_overrides(cfg, config_filepath=profile)
        logger.info("merged profile %s", profile)
    if args.blend:
        apply_blend(cfg, args.blend)
    if overrides:
        check_override_keys(cfg, overrides)
        cfg = process_config_with_overrides(cfg, cli_overrides=overrides)

    # The dataset owns the sequence length (same rule as scripts/training/run_recipe.py).
    if cfg.dataset.seq_length is not None and cfg.model.seq_length != cfg.dataset.seq_length:
        cfg.model.seq_length = cfg.dataset.seq_length
    widen_blend_surplus(cfg)

    if args.nsys_steps:
        start, end = (int(x) for x in args.nsys_steps.split(":"))
        cfg.profiling = ProfilingConfig(
            use_nsys_profiler=True,
            profile_step_start=start,
            profile_step_end=end,
            profile_ranks=[int(r) for r in args.nsys_ranks.split(",") if r != ""],
        )
    return cfg


def _gpu_numa_nodes() -> tuple[str, ...]:
    """CPU-less NUMA nodes with memory, in node order (= GPU order): the GPUs' HBM on GH200."""
    global _GPU_NUMA_NODES
    if _GPU_NUMA_NODES is None:
        root, nodes = "/sys/devices/system/node", []
        try:
            names = sorted((n for n in os.listdir(root) if n.startswith("node") and n[4:].isdigit()),
                           key=lambda n: int(n[4:]))
        except OSError:
            names = []
        for n in names:
            try:
                with open(f"{root}/{n}/cpulist") as f:
                    if f.read().strip():
                        continue
                with open(f"{root}/{n}/meminfo") as f:
                    if any(len(p) >= 4 and p[2] == "MemTotal:" and int(p[3]) > 0 for p in map(str.split, f)):
                        nodes.append(n)
            except (OSError, ValueError):
                pass
        _GPU_NUMA_NODES = tuple(nodes)
    return _GPU_NUMA_NODES


_GPU_NUMA_NODES: tuple[str, ...] | None = None


class NetTrafficCallback:
    """Per-step wall-clock boundaries and Slingshot NIC byte counters.

    * local rank 0 of every node appends one JSON line per step to
      ``<log_dir>/<hostname>.jsonl`` with the step's start/end time (ns since epoch) and the
      TX/RX bytes each Slingshot NIC of that node moved during the step. These timestamps are
      what aligns the NCCL-inspector and netmon logs with training iterations.
    * the W&B rank (N-1) additionally logs ``net/*`` metrics for its own node, so network
      throughput sits next to the loss curve.

    The counters are the NIC hardware totals (NCCL + Lustre + everything else on the node).
    Each record also carries host memory: the node's MemAvailable / Shmem and this rank's
    VmRSS / VmHWM, to catch host-memory growth before the kernel OOM-kills a rank. All memory
    values (``host_mem_gb`` in the file, ``node/*_GB`` in W&B) are GB = 1e9 bytes, converted from
    the kernel's KiB; the record says so in ``host_mem_unit``. Records without that key (before
    2026-12-08) hold KiB / 1e6: multiply by 1.024 for GB.
    """

    def __init__(self, log_dir: str) -> None:
        from megatron.bridge.utils.common_utils import get_local_rank_preinit, get_rank_safe, get_world_size_safe

        self.enabled = get_local_rank_preinit() == 0 or get_rank_safe() == get_world_size_safe() - 1
        self.write_file = get_local_rank_preinit() == 0
        self.nics = sorted(d for d in os.listdir("/sys/class/cxi")) if os.path.isdir("/sys/class/cxi") else []
        self.fh = None
        if self.enabled and self.write_file:
            os.makedirs(log_dir, exist_ok=True)
            self.fh = open(os.path.join(log_dir, f"{socket.gethostname()}.jsonl"), "a", buffering=1)
        self.t0 = 0
        self.c0: dict[str, list[int]] = {}
        self.step = 0

    def _counters(self) -> dict[str, list[int]]:
        out = {}
        for dev in self.nics:
            vals = []
            for name in CXI_BYTE_COUNTERS:
                try:
                    with open(CXI_TELEMETRY.format(dev=dev, counter=name)) as f:
                        vals.append(int(f.read().split("@", 1)[0]))
                except (OSError, ValueError):
                    vals.append(-1)
            out[dev] = vals
        return out

    @staticmethod
    def _children_private_gb() -> dict[str, float]:
        """Private dirty memory of this rank's child processes (dataloader workers, checkpoint
        writers), in GB (1e9 bytes). Their per-prefix attention-mask caches once ran the nodes out
        of host memory (see dataset.create_attention_mask in the profile); constant since that fix.
        """
        pids: set[str] = set()
        try:
            for tid in os.listdir("/proc/self/task"):
                with open(f"/proc/self/task/{tid}/children") as f:
                    pids.update(f.read().split())
        except OSError:
            return {}
        kib = 0
        for pid in pids:
            try:
                with open(f"/proc/{pid}/smaps_rollup") as f:
                    for line in f:
                        if line.startswith("Private_Dirty:"):
                            kib += int(line.split()[1])  # "kB" = KiB
            except OSError:
                pass
        return {"workers_private": round(kib * KIB_TO_GB, 2), "workers": len(pids)}

    @staticmethod
    def _gpu_memory_gb() -> dict[str, float]:
        """This rank's GPU memory (the W&B/TensorBoard memory metrics come from the last rank only;
        with PP the first stage can be the fuller one)."""
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "gpu_reserved": round(torch.cuda.memory_reserved() / 1e9, 2),
            "gpu_max_reserved": round(torch.cuda.max_memory_reserved() / 1e9, 2),
            "gpu_max_allocated": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        }

    @staticmethod
    def _gpu_hbm_free_gb() -> dict[str, float]:
        """Lowest free HBM over the node's GPUs, in GB (1e9 bytes). On GH200 each GPU's memory is a
        CPU-less NUMA node (4/12/20/28) and CUDA allocations show up there as used memory, so this
        covers every rank of the node, also the expert-parallel ranks that get the busiest experts
        (dropless MoE: their activations grow with routing imbalance), unlike the counters above."""
        free = []
        for node in _gpu_numa_nodes():
            try:
                with open(f"/sys/devices/system/node/{node}/meminfo") as f:
                    for line in f:
                        parts = line.split()
                        if len(parts) >= 4 and parts[2] == "MemFree:":
                            free.append(int(parts[3]) * KIB_TO_GB)  # "kB" = KiB -> GB
            except OSError:
                pass
        return {"gpu_hbm_min_free": round(min(free), 2)} if free else {}

    @staticmethod
    def _host_memory_gb() -> dict[str, float]:
        """Node MemAvailable / Shmem and this rank's VmRSS / VmHWM, in GB (1e9 bytes)."""
        out: dict[str, float] = {}
        for path, keys in (("/proc/meminfo", ("MemAvailable", "Shmem")), ("/proc/self/status", ("VmRSS", "VmHWM"))):
            try:
                with open(path) as f:
                    for line in f:
                        key, _, rest = line.partition(":")
                        if key in keys:
                            out[key] = round(int(rest.split()[0]) * KIB_TO_GB, 2)  # "kB" = KiB -> GB
            except OSError:
                pass
        return out

    def on_train_step_start(self, context) -> None:
        if not self.enabled:
            return
        self.step = context.state.train_state.step + 1
        self.c0 = self._counters()
        self.t0 = time.time_ns()

    def on_train_step_end(self, context) -> None:
        if not self.enabled:
            return
        t1 = time.time_ns()
        c1 = self._counters()
        dt = max(t1 - self.t0, 1) / 1e9
        delta = {d: [b - a if a >= 0 and b >= 0 else None for a, b in zip(self.c0[d], c1[d])] for d in c1}
        mem = {**self._host_memory_gb(), **self._children_private_gb(), **self._gpu_memory_gb(),
               **self._gpu_hbm_free_gb()}
        if self.fh is not None:
            rec = {"iter": self.step, "t0_ns": self.t0, "t1_ns": t1, "nic_tx_rx_bytes": delta, "host_mem_gb": mem,
                   "host_mem_unit": MEM_UNIT}
            self.fh.write(json.dumps(rec) + "\n")
        wb = context.state.wandb_logger
        if wb is not None:
            tx = sum(v[0] for v in delta.values() if v[0] is not None)
            rx = sum(v[1] for v in delta.values() if v[1] is not None)
            wb.log(
                {
                    "net/node_tx_GB": tx / 1e9,
                    "net/node_rx_GB": rx / 1e9,
                    "net/node_tx_GBps": tx / 1e9 / dt,
                    "net/node_rx_GBps": rx / 1e9 / dt,
                    "net/step_wallclock_s": dt,
                    **{f"node/{k}_GB" if k != "workers" else "node/workers": v for k, v in mem.items()},
                },
                step=self.step,
            )


def freeze_gc(context=None) -> None:
    """Move every object that exists before the dataloader workers fork into the permanent GC
    generation, so the workers' garbage collector never touches (and copy-on-write copies) the
    parent's heap: model, optimizer and checkpoint state."""
    import gc

    gc.collect()
    gc.freeze()


def trim_host_memory(context=None) -> None:
    """Return freed heap memory to the OS (registered after the checkpoint load and every save).

    Loading and saving a checkpoint stage tens of GB per rank in host memory, and glibc keeps the
    freed arenas; with 4 ranks per node the host ran out of memory a few checkpoint operations
    later (job 3703471: rank OOM-killed by the kernel).
    """
    import ctypes
    import gc

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class BatchSizeStepCallback:
    """End the run cleanly at the last iteration before each step of the batch-size schedule.

    With PP > 1 the TE-scoped CUDA graphs are captured once per microbatch slot, in the 1F1B
    order of the microbatch count at capture time, and share input/output buffers according
    to that order; replaying them for more microbatches is not safe. So instead of growing the
    batch in-process, this sets ``train.exit_interval`` to the current iteration: Bridge saves
    a checkpoint and returns normally, rank 0 writes ``marker``, and ``train/job_body.sh``
    starts training again in the same allocation. The new process loads the checkpoint, takes
    the new batch size from ``consumed_train_samples`` and captures its graphs for it.
    """

    def __init__(self, marker: str, restart: bool = True) -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe

        self.marker = marker
        self.restart = restart  # False without checkpoint.save/load: reaching a step is an error
        self.rank = get_rank_safe()

    def on_train_step_end(self, context) -> None:
        from megatron.core import num_microbatches_calculator as nmc

        calc = nmc._GLOBAL_NUM_MICROBATCHES_CALCULATOR
        if not isinstance(calc, nmc.StepBatchsizeNumMicroBatchesCalculator):
            return
        train_cfg, ts = context.state.cfg.train, context.state.train_state
        # Bridge advances step and consumed_train_samples after this callback.
        current = calc.get_current_global_batch_size()
        upcoming = calc._get_batch_size_for_samples(ts.consumed_train_samples + current)
        if upcoming == current or ts.step + 1 >= train_cfg.train_iters:
            return
        if not self.restart:
            raise SystemExit(f"batch-size step {current} -> {upcoming} after iteration {ts.step + 1} needs "
                             "checkpoint.save and checkpoint.load (the restart resumes)")
        train_cfg.exit_interval = ts.step + 1
        if self.rank == 0:
            info = {"iteration": ts.step + 1, "consumed_samples": ts.consumed_train_samples + current,
                    "global_batch_size": current, "next_global_batch_size": upcoming}
            Path(self.marker).write_text(json.dumps(info) + "\n")
            logger.info("global batch size %d -> %d after iteration %d: checkpoint, exit, restart",
                        current, upcoming, ts.step + 1)


class TrainTimeCallback:
    """Wall-clock time of every step and the run's cumulative training time, across jobs.

    Training time = time spent in the training loop (from ``on_train_start`` of each process, so
    the first step's compile and CUDA-graph capture, evals and checkpoint saves count; queueing,
    container start and checkpoint loading do not), summed over all jobs and restarts of the run.
    The last rank (the W&B rank, last pipeline stage: it holds the loss) appends
    ``{"iter", "end_unix", "train_s", "lm_loss", "lm_ppl"}`` per step to ``path`` and logs
    ``time/train_hours``, ``time/end_unix``, ``vs_time/<loss>`` and the training perplexity
    ``ppl/<loss>`` = exp(loss of the step) (also ``vs_time/ppl <loss>``) to W&B; the ``vs_time/*``
    charts use ``time/train_hours`` as their x-axis. Validation perplexity is Bridge's own
    ``<loss> validation ppl`` (logger.log_validation_ppl_to_tensorboard in the profile). A resumed run continues from the record of the iteration
    it resumed from (later records belong to steps that were lost and are repeated).
    """

    def __init__(self, path: str, data_wait: "DataWaitTimer | None" = None) -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe, get_world_size_safe

        self.enabled = get_rank_safe() == get_world_size_safe() - 1
        self.data_wait = data_wait  # its step-end callback must run first
        self.path = Path(path)
        self.base_s = 0.0
        self.t_start = 0.0
        self.defined = False

    def on_train_start(self, context) -> None:
        if not self.enabled:
            return
        start_iter = context.state.train_state.step
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get("iter", 0) <= start_iter:
                    self.base_s = float(rec["train_s"])
        self.t_start = time.time()
        logger.info("training time so far: %.2f h (resuming at iteration %d)", self.base_s / 3600, start_iter)

    @staticmethod
    def _ppl(loss: float) -> float:
        """exp(loss), capped like Bridge's validation PPL (exp(min(20, loss)))."""
        return math.exp(min(20.0, loss))

    @staticmethod
    def _value(v) -> float | None:
        try:
            if isinstance(v, (tuple, list)):  # (sum, count)
                return float(v[0]) / max(float(v[1]), 1.0)
            return float(v.float().mean()) if hasattr(v, "float") else float(v)
        except (TypeError, ValueError, IndexError):
            return None

    def on_train_step_end(self, context) -> None:
        if not self.enabled:
            return
        now = time.time()
        train_s = self.base_s + (now - self.t_start)
        step = context.state.train_state.step + 1  # Bridge advances the step after this callback
        losses = {k: self._value(v) for k, v in (context.loss_dict or {}).items()}
        losses = {k: v for k, v in losses.items() if v is not None}
        ppls = {k: self._ppl(v) for k, v in losses.items() if k.endswith(" loss") and "balancing" not in k}
        with open(self.path, "a") as f:
            f.write(json.dumps({"iter": step, "end_unix": round(now, 3), "train_s": round(train_s, 3),
                                "lm_loss": losses.get("lm loss"),
                                "lm_ppl": round(ppls["lm loss"], 4) if "lm loss" in ppls else None,
                                **(self.data_wait.last if self.data_wait else {})}) + "\n")
        wb = context.state.wandb_logger
        if wb is not None:
            if not self.defined:
                wb.define_metric("time/train_hours")
                wb.define_metric("vs_time/*", step_metric="time/train_hours")
                self.defined = True
            wb.log({"time/train_hours": train_s / 3600, "time/end_unix": now,
                    **{f"vs_time/{k}": v for k, v in losses.items()},
                    **{f"ppl/{k}": v for k, v in ppls.items()},
                    **{f"vs_time/ppl {k}": v for k, v in ppls.items()}}, step=step)


class DionDiagCallback:
    """Dion's subspace diagnostics (optional patch set dion, 0002) every ``interval`` steps.

    ``on_train_step_start`` switches them on, on every rank, for the steps whose number is a
    multiple of ``interval`` (they sum Dion's buffer across optimizer instances, so all ranks must
    agree). ``on_train_step_end`` gathers the per-shape sums of all ranks; the last rank (W&B) logs
    the means over matrices as ``dion/<metric>/<m>x<n>`` and ``dion/<metric>/all`` (overlap_1,
    overlap_k, served, top_r, served_over_top_r, and with patch dion/0003 the cancellation ratios
    cancel_p, cancel_r, cancel_b, and with patch dion/0006 and rounded factors bits_p, bits_r,
    bits (both factors by their sizes), rho_p, rho_r; definitions in dion.py), appends them to ``path``
    and prints one line. Every instance holds the same values, so each matrix counts once per
    instance, which leaves the means unchanged.
    """

    def __init__(self, interval: int, path: str | None = None) -> None:
        from megatron.core.optimizer import dion

        self.dion = dion
        self.interval = interval
        self.path = Path(path) if path else None
        self.active = False

    def on_train_step_start(self, context) -> None:
        self.active = (context.state.train_state.step + 1) % self.interval == 0
        self.dion.request_diagnostics(self.active)

    def on_train_step_end(self, context) -> None:
        if not self.active:
            return
        import torch.distributed as dist

        self.active = False
        self.dion.request_diagnostics(False)
        step = context.state.train_state.step + 1  # Bridge advances the step after this callback
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, self.dion.pop_diagnostics())
        if dist.get_rank() != dist.get_world_size() - 1:
            return
        sums: dict[str, list[float]] = {}
        for stats in gathered:
            for key, v in (stats or {}).items():
                acc = sums.setdefault(key, [0.0] * len(v))
                for i, x in enumerate(v):
                    acc[i] += x
        if not sums:
            logger.warning("dion diagnostics step %d: no Dion matrices reported", step)
            return
        fields = min(len(v) for v in sums.values())
        sums["all"] = [sum(v[i] for v in sums.values()) for i in range(fields)]
        metrics: dict[str, float] = {}
        coded_total = [0.0] * 6
        for key, v in sums.items():
            n, ov1, ovk, nk, served, top = v[:6]
            if n and len(v) >= 9:  # patch dion/0003
                for name, x in zip(("cancel_p", "cancel_r", "cancel_b"), v[6:9]):
                    metrics[f"dion/{name}/{key}"] = x / n
            if len(v) >= 14 and v[13] and key != "all":  # patch dion/0006: rounded factors
                bits_p, bits_r, rho_p, rho_r = (x / v[13] for x in v[9:13])
                m_, n_ = (int(x) for x in key.split("x"))
                metrics[f"dion/bits_p/{key}"], metrics[f"dion/bits_r/{key}"] = bits_p, bits_r
                metrics[f"dion/rho_p/{key}"], metrics[f"dion/rho_r/{key}"] = rho_p, rho_r
                metrics[f"dion/bits/{key}"] = (m_ * bits_p + n_ * bits_r) / (m_ + n_)
                # all matrices: by the number of values sent (the rank is the same share of min(m, n))
                weight = v[13] * min(m_, n_)
                coded_total[0] += weight * (m_ * bits_p + n_ * bits_r)
                coded_total[1] += weight * (m_ + n_)
                coded_total[2] += weight * m_ * bits_p
                coded_total[3] += weight * m_
                coded_total[4] += weight * n_ * bits_r
                coded_total[5] += weight * n_
            if n:
                metrics[f"dion/overlap_1/{key}"] = ov1 / n
                metrics[f"dion/served/{key}"] = served / n
                metrics[f"dion/top_r/{key}"] = top / n
                metrics[f"dion/served_over_top_r/{key}"] = served / top if top else 0.0
            if nk:
                metrics[f"dion/overlap_k/{key}"] = ovk / nk
        if coded_total[1]:
            metrics["dion/bits/all"] = coded_total[0] / coded_total[1]
            metrics["dion/bits_p/all"] = coded_total[2] / coded_total[3]
            metrics["dion/bits_r/all"] = coded_total[4] / coded_total[5]
            logger.info("dion coder step %d: %.3f bits per value (B Q %.3f, B^T P %.3f)", step,
                        metrics["dion/bits/all"], metrics["dion/bits_p/all"], metrics["dion/bits_r/all"])
        logger.info("dion diagnostics step %d (%d matrix-instances): overlap_1 %.4f overlap_k %s served %.4f top_r %.4f%s",
                    step, sums["all"][0], metrics["dion/overlap_1/all"],
                    f"{metrics['dion/overlap_k/all']:.4f}" if "dion/overlap_k/all" in metrics else "n/a",
                    metrics["dion/served/all"], metrics["dion/top_r/all"],
                    " cancel p/r/b %.3f/%.3f/%.3f" % tuple(metrics[f"dion/cancel_{c}/all"] for c in "prb")
                    if "dion/cancel_p/all" in metrics else "")
        if self.path is not None:
            with open(self.path, "a") as f:
                f.write(json.dumps({"iter": step, **{k: round(v, 6) for k, v in metrics.items()},
                                    "matrices": {k: v[0] for k, v in sums.items()}}) + "\n")
        wb = context.state.wandb_logger
        if wb is not None:
            wb.log(metrics, step=step)


class DionTraceCallback:
    """Dion's trace of single matrices (optional patch set dion, 0003) in windows of iterations.

    ``windows`` is ``first:steps[,first:steps...]`` in training iterations (1-based, as logged).
    In a window Dion writes one file per traced rank and step to ``directory``; the first step of
    a window also holds the momentum and Q, from which the window can be replayed offline. Every
    rank requests the trace; Dion writes it on the ranks it selects (dion.request_trace).
    """

    def __init__(self, windows: str, directory: str) -> None:
        from megatron.core.optimizer import dion

        self.dion = dion
        self.directory = directory
        self.windows = []
        for part in windows.split(","):
            first, steps = (int(x) for x in part.split(":"))
            if first < 1 or steps < 1:
                raise SystemExit(f"--dion-trace: bad window {part!r} (first:steps, both >= 1)")
            self.windows.append((first, first + steps))

    def on_train_step_start(self, context) -> None:
        step = context.state.train_state.step + 1
        window = next((w for w in self.windows if w[0] <= step < w[1]), None)
        if window is None:
            self.dion.request_trace(None)
            return
        if step == window[0]:
            import torch.distributed as dist

            if dist.get_rank() == 0:
                logger.info("dion trace: iterations %d-%d -> %s", window[0], window[1] - 1, self.directory)
        self.dion.request_trace(self.directory, step=step, buffers=step == window[0])

    def on_train_end(self, context) -> None:
        self.dion.request_trace(None)


class GradStatCallback:
    """Statistics and trace of the cross-instance gradients (optional patch set xdc-gradstat).

    Every rank asks megatron.core.optimizer.xdc_gradstat to record the step that is about to run.
    Instance 0 then writes per-matrix statistics of every step to ``stats_dir``. ``windows`` is
    ``first:steps[,first:steps...]`` in training iterations (1-based, as logged): in a window
    every instance writes its own gradients, as sent, to ``trace_dir``; at the first step of a
    window and at the step after its last one, instance 0 also writes the momenta before the
    step and the reduced gradients, so a window can be replayed and the replay checked.
    With ``norms_dir`` every instance writes the norm-only records of every step there; with
    ``norms_lags`` ("1,2,4,8") also the cross-step fields (|M|^2, <G, M>, <G_t, G_{t-k}>) per Muon
    matrix. On the step where lag k first becomes available (k steps after the first recorded one)
    all ranks check that every matrix with cross-step fields has a finite <G_t, G_{t-k}>, and
    stop the run with an error if not (or if no rank has such a matrix); a missing momentum
    field is only logged.
    """

    def __init__(self, stats_dir: str, windows: str, trace_dir: str, norms_dir: str = "",
                 norms_lags: str = "") -> None:
        from megatron.core.optimizer import xdc_gradstat

        self.mod = xdc_gradstat
        self.stats_dir = stats_dir or None
        self.trace_dir = trace_dir or None
        self.norms_dir = norms_dir or None
        try:
            self.norms_lags = tuple(sorted({int(k) for k in norms_lags.split(",") if k.strip()}))
        except ValueError:
            raise SystemExit(f"--gradstat-norms-lags {norms_lags!r}: expected integers like 1,2,4,8")
        if self.norms_lags and (self.norms_dir is None or min(self.norms_lags) < 1):
            raise SystemExit("--gradstat-norms-lags needs --gradstat-norms-dir and lags >= 1")
        self.first_recorded = None
        self.windows = []
        for part in windows.split(",") if windows else []:
            first, steps = (int(x) for x in part.split(":"))
            if first < 1 or steps < 1:
                raise SystemExit(f"--gradstat-trace: bad window {part!r} (first:steps, both >= 1)")
            self.windows.append((first, first + steps))

    def on_train_step_start(self, context) -> None:
        step = context.state.train_state.step + 1
        window = next((w for w in self.windows if w[0] <= step < w[1]), None)
        buffers = any(step in w for w in self.windows)  # first step of a window, first after it
        if window is not None and step == window[0]:
            import torch.distributed as dist

            if dist.get_rank() == 0:
                logger.info("gradient trace: iterations %d-%d -> %s", window[0], window[1] - 1, self.trace_dir)
        lags = {"norm_lags": self.norms_lags} if self.norms_lags else {}
        self.mod.request(step, stats_dir=self.stats_dir, trace_dir=self.trace_dir,
                         trace=window is not None, buffers=buffers, norms_dir=self.norms_dir, **lags)
        self.current = step
        if self.first_recorded is None:
            self.first_recorded = step

    def on_train_step_end(self, context) -> None:
        self.mod.request(None)
        if not self.norms_lags or self.first_recorded is None:
            return
        # Decided from the step numbers only, so every rank takes part in the collective below.
        due = [k for k in self.norms_lags if self.current == self.first_recorded + k]
        if not due:
            return
        import torch
        import torch.distributed as dist

        status = self.mod.norm_lag_status()
        if status is None or status["step"] != self.current:  # this rank recorded nothing this step
            status = {"tracked": 0, "gm": 0, **{f"l{k}": 0 for k in self.norms_lags}}
        tracked = status["tracked"]
        missing_lag = sum(tracked - status[f"l{k}"] for k in due)
        missing_gm = tracked - status["gm"]
        tot = torch.tensor([tracked, missing_lag, missing_gm], dtype=torch.float64, device="cuda")
        dist.all_reduce(tot)
        tracked_all, missing_lag_all, missing_gm_all = (int(x) for x in tot.tolist())
        if dist.get_rank() == 0:
            logger.info("gradstat norms lag check at iteration %d (lags %s): %d matrices with cross-step "
                        "fields over all ranks, %d lag values missing, %d momentum values missing",
                        self.current, due, tracked_all, missing_lag_all, missing_gm_all)
            if missing_gm_all:
                logger.warning("gradstat norms: <G, M> missing for %d matrix-steps (no momentum_buffer?)",
                               missing_gm_all)
        if tracked_all == 0 or missing_lag_all > 0:
            raise RuntimeError(f"gradstat norms lag check failed at iteration {self.current} (lags {due}): "
                               f"{tracked_all} matrices with cross-step fields, {missing_lag_all} lag values "
                               f"missing (on this rank: {tracked} matrices, {missing_lag} missing)")

    def on_train_end(self, context) -> None:
        self.mod.request(None)
        self.mod.flush()


class XdcCodecCallback:
    """Emulated compressed cross-datacenter exchange of the Muon gradients (optional patch set xdc-codec).

    ``spec`` is ``SCHEME:ALPHA``. The codec is switched on here, before training, so the first
    exchange already keeps the own gradients it needs (that step is exchanged exactly); every rank
    tells it the iteration about to run (dither seeds, log rows).
    """

    def __init__(self, spec: str, out_dir: str, diag_every: int, gain_every: int, ef: bool = False,
                 clock: str = "", bins_every: int = 0, rc_every: int = 0, lean: bool = False, link: str = "",
                 link_dark: str = "", link_gap: str = "", link_catchup: str = "", link_avg: int = 0,
                 link_extrap: float = 0.0, link_hextrap: float = 0.0, link_extrap_gap: int = 1,
                 link_mextrap: float = 0.0, link_snap: str = "", basis_every: int = 1, lags: bool = False,
                 wire: int = 0, wire_schedule: str = "", wire_opts: str = "") -> None:
        from megatron.core.optimizer import xdc_codec

        scheme, _, alpha = spec.partition(":")
        # two clocks / noise group only when asked for (older xdc-codec snapshots have neither argument)
        extra = {"clock": clock} if clock else {}
        if scheme == "N":  # band noise N:GROUP:LAMBDA (2026-12-24)
            group, _, alpha = alpha.partition(":")
            extra["group"] = group
        elif scheme in ("S", "SB", "X") and alpha == "":  # scaled sign (per rank bin: SB, brief F2), pass-through X (G1.1): no parameter
            alpha = "1"
        try:
            alpha_f = float(alpha)
        except ValueError:
            raise SystemExit(f"--xdc-codec: expected SCHEME:ALPHA or N:GROUP:LAMBDA, got {spec!r}")
        # accounting options (2026-12-24) only when set: older snapshots' configure has no such arguments
        if bins_every:
            extra["bins_every"] = bins_every
        if rc_every:
            extra["rc_every"] = rc_every
        if lean:
            extra["lean"] = True
        if link:  # link impairments (2026-12-25); older snapshots' configure has no such argument
            extra["link"] = link
        if link_dark:  # dark-step reaction (brief L2, 2026-12-25), only when set
            extra["dark"] = link_dark
        if link_gap:  # gap steps (brief L3, 2026-12-25), only when set
            extra["gap"] = link_gap
        if link_catchup:  # catch-up on bulk steps (brief L5, 2026-12-25), only when set
            extra["catchup"] = link_catchup
        if link_avg:  # weight averaging of own2's two weight sets (brief L8, 2026-12-25), only when set
            extra["avg"] = link_avg
        if link_extrap:  # extrapolated late piece (brief L12, 2026-12-26), only when set
            extra["extrap"] = link_extrap
        if link_hextrap:  # head extrapolated over two steps (brief L13, 2026-12-26), only when set
            extra["hextrap"] = link_hextrap
        if link_extrap_gap != 1:  # the raw difference over two steps (brief L14), only when set
            extra["extrap_gap"] = link_extrap_gap
        if link_mextrap:  # momentum-slope extrapolation (brief L14), only when set
            extra["mextrap"] = link_mextrap
        if link_snap:  # head from a snapshot of the first k microbatches (brief S5), only when set
            extra["snap"] = link_snap
        if basis_every != 1:  # brief G4, only when set
            extra["basis_every"] = basis_every
        if lags:  # brief G0, only when set
            extra["lags"] = True
        if wire:  # brief T, only when set
            extra["wire"] = wire
            if wire_schedule:
                extra["wire_schedule"] = wire_schedule
            if wire_opts:  # brief T2, only when set
                extra["wire_opts"] = wire_opts
        xdc_codec.configure(scheme, alpha_f, out_dir or None, diag_every, gain_every, ef=ef, **extra)
        self.mod = xdc_codec
        # Planned stops (exit timer, exit signal, batch-size step) leave train() through sys.exit
        # without on_train_end: flush the buffered CSV rows at interpreter exit as well (finish()
        # writes only the rows not yet flushed, so a second call is a no-op).
        import atexit

        atexit.register(xdc_codec.finish)

    def on_train_step_start(self, context) -> None:
        self.mod.set_step(context.state.train_state.step + 1)

    def wrap_snap(self, forward_step):
        """Brief S5 (--xdc-codec-snap): ``forward_step`` that first tells the codec whether the model chunk trains (in
        validation it does not, and the codec ignores the call) and the step's microbatches per rank; the codec takes its
        head snapshot before the forward of microbatch k + 1 (same signature, so Bridge still injects the state)."""
        from megatron.core.num_microbatches_calculator import get_num_microbatches

        mod = self.mod

        def snap_forward_step(state, data_iterator, model, return_schedule_plan: bool = False):
            mod.on_forward(bool(getattr(model, "training", True)), get_num_microbatches())
            return forward_step(state, data_iterator, model, return_schedule_plan)

        return snap_forward_step

    def on_train_end(self, context) -> None:
        self.mod.finish()


class XdcAdamCallback:
    """Emulated compressed exchange of the Adam-trained part (patch set xdc-codec, megatron.core.optimizer.xdc_adam).

    ``spec`` is the scheme (``Q:4``, ``QS:2``, ``E:1.3``, ``S``, ``K:0.05``, ``KR:0.15``, ``V:1.2``) or empty with
    ``bench`` (nothing coded, candidates evaluated one-step). Switched on before training (the first step is exchanged
    exactly); every rank tells the module the iteration about to run (dither seeds, log rows).
    """

    def __init__(self, spec: str, out_dir: str, diag_every: int, ef: bool = False, bench: bool = False,
                 link: str = "", wire: int = 0) -> None:
        from megatron.core.optimizer import xdc_adam

        extra = {"link": link} if link else {}  # brief L11, only when set (older snapshots have no such argument)
        if wire:  # brief T2, only when set
            extra["wire"] = wire
        try:
            xdc_adam.configure(spec or None, out_dir or None, diag_every=diag_every, ef=ef, bench=bench, **extra)
        except ValueError as e:
            raise SystemExit(f"--xdc-adam: {e}")
        self.mod = xdc_adam
        import atexit  # planned stops leave train() through sys.exit without on_train_end (as XdcCodecCallback)

        atexit.register(xdc_adam.finish)

    def on_train_step_start(self, context) -> None:
        self.mod.set_step(context.state.train_state.step + 1)

    def on_train_end(self, context) -> None:
        self.mod.finish()


def exit_minutes(deadline: float, start_time: float, current: float | None) -> float:
    """``train.exit_duration_in_mins`` that stops training at the first step end after ``deadline``.

    Megatron's exit timer counts from its own start (``state.start_time``), which comes 3-30 min
    after the job's start (container start, imports, iopsstor data stalls), so a fixed WALLTIME - k
    can fire after the Slurm limit (job 5593872). The deadline is absolute; the result never exceeds
    an explicit ``current`` value and is at least 0.01 (0 would switch the timer off).
    """
    mins = max((deadline - start_time) / 60.0, 0.01)
    return min(mins, current) if current else mins


class SaveStepsCallback:
    """Checkpoint exactly at the listed iterations: sets ``checkpoint.save_interval`` before Bridge's
    save check of each step (Bridge advances the step after this callback): N at a listed iteration N,
    else 0 (no regular save, and no extra final save after the loop)."""

    def __init__(self, steps: str) -> None:
        self.steps = {int(s) for s in steps.split(",") if s.strip()}

    def on_train_step_end(self, context) -> None:
        n = context.state.train_state.step + 1
        context.state.cfg.checkpoint.save_interval = n if n in self.steps else 0


class ExitDeadline:
    """Sets the exit timer from an absolute deadline once Megatron's start time is known."""

    def __init__(self, deadline: float) -> None:
        self.deadline = deadline

    def on_train_start(self, context) -> None:
        st = context.state
        cur = st.cfg.train.exit_duration_in_mins
        new = exit_minutes(self.deadline, st.start_time, cur)
        st.cfg.train.exit_duration_in_mins = new
        logger.info("exit timer: %.1f min after Megatron's start (%s), i.e. at the first step end after %s "
                    "(--exit-deadline %s; train.exit_duration_in_mins was %s)", new,
                    time.strftime("%H:%M:%S", time.localtime(st.start_time)),
                    time.strftime("%H:%M:%S", time.localtime(st.start_time + 60 * new)),
                    time.strftime("%H:%M:%S", time.localtime(self.deadline)), cur)


_LIBC = None


def _libc():
    global _LIBC
    if _LIBC is None:
        import ctypes

        _LIBC = ctypes.CDLL(None, use_errno=True)
    return _LIBC


def c_signal_handler(sig: int) -> int | None:
    """Address of the handler the kernel has for ``sig`` (0 = SIG_DFL, 1 = SIG_IGN); None if unknown.

    Python's ``signal.getsignal`` only reports its own table, not a handler a C library installed.
    """
    try:
        import ctypes

        buf = ctypes.create_string_buffer(512)  # >= sizeof(struct sigaction); the handler comes first
        if _libc().sigaction(sig, None, buf) != 0:
            return None
        return ctypes.c_void_p.from_buffer(buf).value or 0
    except Exception:
        return None


def describe_address(addr: int | None) -> str:
    """``SIG_DFL``/``SIG_IGN``, or the address with its symbol and library (dladdr)."""
    if addr is None or addr in (0, 1):
        return {None: "unknown", 0: "SIG_DFL", 1: "SIG_IGN"}[addr]
    try:
        import ctypes

        class DlInfo(ctypes.Structure):
            _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p),
                        ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]

        info = DlInfo()
        if _libc().dladdr(ctypes.c_void_p(addr), ctypes.byref(info)):
            return f"{addr:#x} ({(info.sname or b'?').decode()} in {(info.fname or b'?').decode()})"
    except Exception:
        pass
    return f"{addr:#x}"


def describe_handler(h) -> str:
    if h is None:
        return "None (not installed from Python)"
    if h in (signal.SIG_DFL, signal.SIG_IGN):
        return signal.Handlers(h).name
    return f"{getattr(h, '__module__', '?')}.{getattr(h, '__qualname__', repr(h))}"


class ExitSignalGuard:
    """Keeps the exit signal working for the whole run.

    Job 5596507: USR1 reached the trainer (rank_wrapper.sh forwarded it to the Python pid), but
    Bridge's flag was never set and training ran on to the deadline. Bridge installs its handler
    when the config is set on its global state, before the process groups, data loaders, W&B and
    the first collectives exist. At train start and after every step this guard checks the
    signal's disposition, logs what replaced or blocked Bridge's handler (a Python handler, or a
    C-level owner found with dladdr), and installs a handler that sets Bridge's own flag
    (``state.signal_handler``), so ``checkpoint_and_decide_exit`` (after ``on_train_step_end``)
    saves and exits at that step end. Second path, independent of signal delivery:
    rank_wrapper.sh appends to ``request_file`` ($EXIT_REQUEST_FILE) when the signal arrives.
    """

    def __init__(self, sig: int, request_file: str = "") -> None:
        self.sig = sig
        self.name = signal.Signals(sig).name
        self.request_file = request_file
        self.flag = None  # Bridge's DistributedSignalHandler (its _signal_received is the flag)
        self.c_addr = None  # kernel-side handler right after our install (Python's C trampoline)
        self.seen: dict[str, int] = {}
        self.rank = os.environ.get("RANK", os.environ.get("SLURM_PROCID", "?"))
        self.handler = self._handler  # one bound method: each attribute access makes a new one

    def _handler(self, signum, frame) -> None:
        self.flag._signal_received = True
        # os.write, not print/logging: the handler may interrupt a print in progress (reentrant call).
        os.write(2, f"[exit signal] rank {self.rank}: {self.name} received {time.strftime('%H:%M:%S')}, "
                    "save and exit at the next step end\n".encode())

    def _install(self) -> None:
        signal.signal(self.sig, self.handler)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, [self.sig])
        self.c_addr = c_signal_handler(self.sig)

    def _state(self) -> tuple[str, str, bool]:
        return (describe_handler(signal.getsignal(self.sig)), describe_address(c_signal_handler(self.sig)),
                self.sig in signal.pthread_sigmask(signal.SIG_BLOCK, []))

    def on_train_start(self, context) -> None:
        self.flag = context.state.signal_handler
        py, c, blocked = self._state()
        self._install()
        logger.info("exit signal %s at train start: Python handler %s, kernel handler %s, %s in the main thread, "
                    "flag %s; installed the guard's handler (kernel %s), checked after every step; request file %s",
                    self.name, py, c, "BLOCKED" if blocked else "not blocked", self.flag._signal_received,
                    describe_address(self.c_addr), self.request_file or "none")

    def on_train_step_end(self, context) -> None:
        problems = []
        if signal.getsignal(self.sig) is not self.handler:
            problems.append(f"Python handler is {describe_handler(signal.getsignal(self.sig))}")
        c = c_signal_handler(self.sig)
        if c != self.c_addr:
            problems.append(f"kernel handler is {describe_address(c)}, not {describe_address(self.c_addr)}")
        if self.sig in signal.pthread_sigmask(signal.SIG_BLOCK, []):
            problems.append("blocked in the main thread")
        if problems:
            key = "; ".join(problems)
            n = self.seen[key] = self.seen.get(key, 0) + 1
            if n <= 3 or n % 100 == 0:
                logger.warning("exit signal %s after step %d: %s (%d times): re-installed", self.name,
                               context.state.train_state.step, key, n)
            self._install()
        if self.request_file and not self.flag._signal_received and os.path.exists(self.request_file):
            self.flag._signal_received = True
            logger.warning("exit request file %s exists (rank_wrapper.sh received %s): save and exit at this "
                           "step end (step %d)", self.request_file, self.name, context.state.train_state.step)


class FinalEvalSwitch:
    """Optionally skip Bridge's validation and test passes after the last training step.

    ``pretrain()`` runs both when ``train()`` returns at the end of the run (planned exits at the
    walltime limit or a batch-size step leave through ``sys.exit`` before). For a MAX_STEPS run
    whose last step is an evaluation step they repeat it: the 500-step Muon run spent 75 min there
    (job 3706874). ``on_train_end`` fires before them; the final checkpoint is already saved.
    """

    def __init__(self, final_eval: bool) -> None:
        self.final_eval = final_eval

    def on_train_end(self, context) -> None:
        ts = context.state.train_state
        if self.final_eval:
            return
        if ts.do_valid or ts.do_test:
            logger.info("--final-eval 0: skipping the validation/test passes after step %d", ts.step)
        ts.do_valid = False
        ts.do_test = False


class DataWaitTimer:
    """Host time every rank spends blocked in ``next(data_iterator)``, i.e. waiting for its
    dataloader workers, summed per step.

    A rank that waits for data (e.g. the workers stuck on a slow filesystem read) holds up all
    ranks at the next collective, so the step stalls without any network traffic (job 3708048).
    Megatron's own ``batch-generator`` timer measures the same but synchronizes the GPU on every
    micro-batch; this one only reads a host clock. At each step end the per-rank sums are
    all-gathered (one 4-byte-per-rank collective); a rank that waited more than ``warn_s`` logs a
    warning with its host, and the last rank logs ``time/data_wait_max_s``, ``time/data_wait_mean_s``
    and ``time/data_wait_max_rank`` to W&B and to the train-time log.
    """

    def __init__(self, warn_s: float = 30.0) -> None:
        from megatron.bridge.utils.common_utils import get_rank_safe, get_world_size_safe

        self.rank = get_rank_safe()
        self.is_last = self.rank == get_world_size_safe() - 1
        self.warn_s = warn_s
        self.wait_s = 0.0
        self.last: dict[str, float] = {}

    class _Iterator:
        def __init__(self, it, owner: "DataWaitTimer") -> None:
            self._it, self._owner = it, owner

        def __iter__(self):
            return self

        def __next__(self):
            t = time.perf_counter()
            try:
                return next(self._it)
            finally:
                self._owner.wait_s += time.perf_counter() - t

        def __getattr__(self, name):
            return getattr(self._it, name)

    def wrap(self, forward_step):
        """``forward_step`` with its data iterator timed (same signature, so Bridge still injects the state)."""
        owner = self

        def timed_forward_step(state, data_iterator, model, return_schedule_plan: bool = False):
            if data_iterator is not None:
                data_iterator = DataWaitTimer._Iterator(data_iterator, owner)
            return forward_step(state, data_iterator, model, return_schedule_plan)

        return timed_forward_step

    def on_train_step_start(self, context) -> None:
        self.wait_s = 0.0  # evaluation between steps does not count

    def on_train_step_end(self, context) -> None:
        import torch

        step = context.state.train_state.step + 1
        if self.wait_s > self.warn_s:
            logger.warning("step %d: rank %d on %s waited %.1f s for data", step, self.rank,
                           socket.gethostname(), self.wait_s)
        if not torch.distributed.is_initialized():
            return
        mine = torch.tensor([self.wait_s], dtype=torch.float32, device="cuda")
        every = torch.empty(torch.distributed.get_world_size(), dtype=torch.float32, device="cuda")
        torch.distributed.all_gather_into_tensor(every, mine)
        if self.is_last:
            every = every.tolist()
            worst = max(range(len(every)), key=every.__getitem__)
            self.last = {"data_wait_max_s": round(every[worst], 3), "data_wait_max_rank": worst,
                         "data_wait_mean_s": round(sum(every) / len(every), 3)}
            wb = context.state.wandb_logger
            if wb is not None:
                wb.log({f"time/{k}": v for k, v in self.last.items()}, step=step)


def main(argv: list[str] | None = None) -> None:
    """Build the config and run pretraining."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
    args, overrides = parse_args(argv)
    cfg = build_config(args, overrides)
    if args.exit_signal:
        # Before pretrain(): Bridge installs the handler when the config is set on its global state.
        name = args.exit_signal.upper()
        cfg.train.exit_signal_handler = True
        cfg.train.exit_signal = signal.Signals[name if name.startswith("SIG") else "SIG" + name]

    if args.dry_run:
        # Same validation the real run performs before initializing (parallel sizes, batch
        # divisibility, precision/overlap resolution), for the WORLD_SIZE given by launch.sh.
        from megatron.bridge.training.config import runtime_config_update

        runtime_config_update(cfg)
        cfg.print_yaml()
        logger.info("dry run OK: world_size=%s data_parallel_size=%s", os.environ.get("WORLD_SIZE"),
                    getattr(cfg, "data_parallel_size", "?"))
        return

    from megatron.bridge.training.callbacks import CallbackManager
    from megatron.bridge.training.gpt_step import forward_step
    from megatron.bridge.training.pretrain import pretrain

    callbacks = CallbackManager()
    if os.environ.get("MBCSCS_NO_MALLOC_TRIM") != "1":  # only for A/B memory tests
        callbacks.register("on_train_start", trim_host_memory)
        callbacks.register("on_checkpoint_save", trim_host_memory)
        callbacks.register("on_data_init_start", freeze_gc)
    if args.net_log_dir:
        net = NetTrafficCallback(args.net_log_dir)
        callbacks.register("on_train_step_start", net.on_train_step_start)
        callbacks.register("on_train_step_end", net.on_train_step_end)
    callbacks.register("on_train_end", FinalEvalSwitch(bool(args.final_eval)).on_train_end)
    if args.exit_deadline > 0:
        callbacks.register("on_train_start", ExitDeadline(args.exit_deadline).on_train_start)
    if args.exit_signal:
        guard = ExitSignalGuard(cfg.train.exit_signal, os.environ.get("EXIT_REQUEST_FILE", ""))
        callbacks.register("on_train_start", guard.on_train_start)
        callbacks.register("on_train_step_end", guard.on_train_step_end)
    raw_forward_step = forward_step
    data_wait = DataWaitTimer()
    callbacks.register("on_train_step_start", data_wait.on_train_step_start)
    callbacks.register("on_train_step_end", data_wait.on_train_step_end)
    forward_step = data_wait.wrap(forward_step)
    if args.save_steps:
        if not cfg.checkpoint.save:
            raise SystemExit("--save-steps needs checkpoint.save")
        callbacks.register("on_train_step_end", SaveStepsCallback(args.save_steps).on_train_step_end)
    if args.lookahead:
        from lookahead import Lookahead, parse_floats

        steps = [int(s) for s in args.lookahead.split(",") if s.strip()]
        if not args.lookahead_dir:
            raise SystemExit("--lookahead needs --lookahead-dir")
        if cfg.train.train_iters < max(steps) + 2:
            raise SystemExit(f"--lookahead {args.lookahead} needs train_iters >= {max(steps) + 2}")
        look = Lookahead(steps, args.lookahead_dir, raw_forward_step, args.lookahead_eval_seqs,
                         parse_floats(args.lookahead_alphas), parse_floats(args.lookahead_kind_alphas))
        callbacks.register("on_train_step_start", look.on_train_step_start)
        callbacks.register("on_train_step_end", look.on_train_step_end)
        forward_step = look.wrap(forward_step)  # outermost: sees training's own data iterator
    if args.perbin:
        if args.lookahead:
            raise SystemExit("--perbin and --lookahead both tap the data iterator: use one")
        from perbin import PerBinProbe

        try:
            first, count = (int(x) for x in args.perbin.split(":"))
        except ValueError:
            raise SystemExit(f"--perbin {args.perbin!r}: expected first:count")
        if not args.perbin_dir:
            raise SystemExit("--perbin needs --perbin-dir")
        if cfg.train.train_iters < first + count - 1:
            raise SystemExit(f"--perbin {args.perbin} needs train_iters >= {first + count - 1}")
        probe = PerBinProbe(first, count, args.perbin_dir, raw_forward_step, bool(args.perbin_smoke))
        callbacks.register("on_train_step_start", probe.on_train_step_start)
        callbacks.register("on_train_step_end", probe.on_train_step_end)
        forward_step = probe.wrap(forward_step)  # outermost: records training's microbatches
    if args.splitprobe:
        if args.lookahead or args.perbin:
            raise SystemExit("--splitprobe, --perbin and --lookahead all tap the data iterator: use one")
        from splitprobe import SplitProbe

        try:
            first, count = (int(x) for x in args.splitprobe.split(":"))
        except ValueError:
            raise SystemExit(f"--splitprobe {args.splitprobe!r}: expected first:count")
        if not args.splitprobe_dir:
            raise SystemExit("--splitprobe needs --splitprobe-dir")
        if cfg.train.train_iters < first + count - 1:
            raise SystemExit(f"--splitprobe {args.splitprobe} needs train_iters >= {first + count - 1}")
        sprobe = SplitProbe(first, count, args.splitprobe_dir, raw_forward_step)
        callbacks.register("on_train_step_start", sprobe.on_train_step_start)
        callbacks.register("on_train_step_end", sprobe.on_train_step_end)
        forward_step = sprobe.wrap(forward_step)  # outermost: records training's microbatches
    if args.adamstat_dir:  # before the batch-size step callback, which may exit
        if args.lookahead or args.perbin or args.splitprobe:
            raise SystemExit("--adamstat-dir cannot be combined with --lookahead, --perbin or --splitprobe")
        if "adam" not in str(cfg.optimizer.optimizer).lower():
            raise SystemExit(f"--adamstat-dir needs the Adam optimizer, not {cfg.optimizer.optimizer}")
        from adamstat import AdamStat

        if args.adamstat_trace and not args.adamstat_trace_dir:
            raise SystemExit("--adamstat-trace needs --adamstat-trace-dir")
        trace = {"trace": args.adamstat_trace, "trace_dir": args.adamstat_trace_dir} if args.adamstat_trace else {}
        adamstat = AdamStat(args.adamstat_dir, bool(args.adamstat_svd), **trace)
        callbacks.register("on_train_step_start", adamstat.on_train_step_start)
        callbacks.register("on_train_step_end", adamstat.on_train_step_end)
    elif args.adamstat_trace:
        raise SystemExit("--adamstat-trace needs --adamstat-dir")
    if args.train_time_log:
        tt = TrainTimeCallback(args.train_time_log, data_wait)
        callbacks.register("on_train_start", tt.on_train_start)
        callbacks.register("on_train_step_end", tt.on_train_step_end)
    if args.dion_diag_interval > 0:  # before the batch-size step callback, which may exit
        diag = DionDiagCallback(args.dion_diag_interval,
                                str(Path(args.train_time_log).with_name("dion_diag.jsonl")) if args.train_time_log else None)
        callbacks.register("on_train_step_start", diag.on_train_step_start)
        callbacks.register("on_train_step_end", diag.on_train_step_end)
    if args.dion_trace:
        if not args.dion_trace_dir:
            raise SystemExit("--dion-trace needs --dion-trace-dir")
        trace = DionTraceCallback(args.dion_trace, args.dion_trace_dir)
        callbacks.register("on_train_step_start", trace.on_train_step_start)
        callbacks.register("on_train_end", trace.on_train_end)
    if args.gradstat_dir or args.gradstat_trace or args.gradstat_norms_dir:  # before the batch-size step callback
        if args.gradstat_trace and not args.gradstat_trace_dir:
            raise SystemExit("--gradstat-trace needs --gradstat-trace-dir")
        gradstat = GradStatCallback(args.gradstat_dir, args.gradstat_trace, args.gradstat_trace_dir,
                                    args.gradstat_norms_dir, args.gradstat_norms_lags)
        callbacks.register("on_train_step_start", gradstat.on_train_step_start)
        callbacks.register("on_train_step_end", gradstat.on_train_step_end)
        callbacks.register("on_train_end", gradstat.on_train_end)
    if args.xdc_codec_snap and not args.xdc_codec:
        raise SystemExit("--xdc-codec-snap needs --xdc-codec (B with --xdc-codec-ef and --xdc-codec-link per:1 or lag:d)")
    if args.xdc_codec:  # before the batch-size step callback, which may exit
        codec = XdcCodecCallback(args.xdc_codec, args.xdc_codec_dir, args.xdc_codec_diag_every,
                                 args.xdc_codec_gain_every, args.xdc_codec_ef, args.xdc_codec_clock,
                                 args.xdc_codec_bins_every, args.xdc_codec_rc_every, args.xdc_codec_lean,
                                 args.xdc_codec_link, args.xdc_codec_link_dark, args.xdc_codec_link_gap,
                                 args.xdc_codec_link_catchup, args.xdc_codec_link_avg, args.xdc_codec_link_extrap,
                                 args.xdc_codec_link_hextrap, args.xdc_codec_link_extrap_gap, args.xdc_codec_link_mextrap,
                                 link_snap=args.xdc_codec_snap, basis_every=args.xdc_codec_basis_every,
                                 lags=args.xdc_codec_lags, wire=args.xdc_codec_wire,
                                 wire_schedule=args.xdc_codec_wire_schedule, wire_opts=args.xdc_codec_wire_opts)
        callbacks.register("on_train_step_start", codec.on_train_step_start)
        if args.xdc_codec_snap:  # brief S5: the codec counts the training microbatches and takes the head snapshot
            forward_step = codec.wrap_snap(forward_step)
        if (":own2:" in args.xdc_codec_link or ":ownhead2:" in args.xdc_codec_link) and cfg.checkpoint.save:
            # brief L8 (own2), L9 (ownhead2): the two instances' coded Muon weights differ; which instance's copy a
            # checkpoint would hold is not defined by this emulation, so saving is refused (the screens set
            # checkpoint.save=null)
            raise SystemExit("--xdc-codec-link own2:<d> / ownhead2:<d> (two weight sets) refuses saving: set checkpoint.save=null")
        callbacks.register("on_train_end", codec.on_train_end)
    if args.xdc_adam or args.xdc_adam_bench:  # the Adam-trained part (with or without --xdc-codec)
        acodec = XdcAdamCallback(args.xdc_adam, args.xdc_adam_dir, args.xdc_adam_diag_every, args.xdc_adam_ef,
                                 args.xdc_adam_bench, args.xdc_adam_link, args.xdc_adam_wire)
        callbacks.register("on_train_step_start", acodec.on_train_step_start)
        callbacks.register("on_train_end", acodec.on_train_end)
    if args.batch_step_marker and cfg.train.step_batch_size_schedule:
        # Without save/load (e.g. a no-save smoke test) the run may start but must not reach a step.
        restart = bool(cfg.checkpoint.save and cfg.checkpoint.load)
        callbacks.register("on_train_step_end",
                           BatchSizeStepCallback(args.batch_step_marker, restart).on_train_step_end)

    pretrain(cfg, forward_step, callbacks=callbacks)

    import torch

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
