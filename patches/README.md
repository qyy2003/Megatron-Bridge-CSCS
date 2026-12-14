# Patches

- `megatron-bridge/*.patch` apply inside `Megatron-Bridge/` (pinned at v0.6.2)
- `megatron-lm/*.patch` apply inside `Megatron-Bridge/3rdparty/Megatron-LM/` (pinned at a0f793d)

Applied in file-name order on top of the pinned commits by every job (see `How_To_Edit.md`).
`1000-cache.patch` is private WIP written by `./code_store.sh` and is git-ignored.

None of the GH200 fixes of the earlier Megatron-LM project are needed with these versions
(details in `How_To_Edit.md`). Base Megatron-LM patches:

- `megatron-lm/0001-fsdp-mesh-per-pp-stage.patch`: Megatron-FSDP device mesh per pipeline stage (FSDP with PP > 1).
- `megatron-lm/0002-ddp-instances-no-double-grad-sync.patch`: with two optimizer instances (GLOBAL_DP=2) and
  PP ≥ 2, stages after the first reduced their gradients twice per step. The patch makes them reduce once and
  changes nothing elsewhere. Base patch since 2026-12-10 (WORKLOG §20).
