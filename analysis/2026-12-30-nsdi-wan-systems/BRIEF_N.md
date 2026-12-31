# Brief N: NSDI Systems & WAN Experiments (Budget: 100–180 node-h, year-end quota)

We are preparing a companion **NSDI** systems/networking paper ("control-plane vs. data-plane split for cross-DC Muon training: zero-barrier head snapshot + 1-step-late bulk + 1-bit Adam, coarse ρ-regime controller, and WAN transport").
The ICML science runs (Brief G) are already running in another session — **do NOT touch Brief G's jobs, checkpoints, or uncommitted worktrees** (use isolated source snapshots `SRC_SNAPSHOT` or a separate git worktree for any new code).

**Budget:** 100–200 node-h total (aim for ~130–165 node-h expected; stop submitting before exceeding 180 node-h worst-case).
**New analysis folder:** `analysis/2026-12-30-nsdi-wan-systems/`
**Standard rules (`CLAUDE.md`):**
- Stage 0 first (check checkpoints, snapshots, iopsstor OSTs, `squeue`, and remaining node-h allocation).
- Slurm only, `--no-requeue` (`SBATCH_NO_REQUEUE=1`), `MAX_RESUBMITS=0`, static checks + `SUBMIT=0` + W&B key count 0 before every submission, smallest job / 15-step smoke first, `WORKLOG.md` row per job, exclude flaky nodes (`nid006554`).
- Report paired per-step train-loss gaps against each run's own control on the same batches (gap = 0 at first step from a shared checkpoint, `mom_mismatch` / `basis_mismatch` = 0, skipped/nan = 0), validation gaps, bits/value, and wall-clock step times.
- **Submit Phase 1 immediately (no code changes needed)** so we burn year-end quota while building Phase 2.

---

## Phase 1 — Submit Immediately (Zero Code Changes; ~65–80 node-h)

### N1: Full-Length "Zero-Barrier" System at 0.8B (Head Snapshot + 1-Step-Late Bulk + 1-Bit Late Adam) (~18–22 node-h)
Goal: Take the passing 100-step Head-Snapshot screens (`5726143`: `D3` = `0.75:0.5` + `lag:1`, `D5` = `0.5:0.5` + `lag:1`) to full length (501 → 1,000, and 1 continuation to 2,000), and test the complete zero-barrier system (with 1-bit Adam `S+EF` also 1 step late).
- Snapshot: **`src-80979136496f`** (verified in `analysis/2026-12-22-wan-link-model/S5_head_snapshot.md`; includes both `XDC_CODEC_SNAP` and L11's `XDC_ADAM_LINK`).
- Base launcher: `analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh` (0.8B, 2 nodes, from control `5566130` step-500 checkpoint, `B:1.4 + EF`).
- Runs (2 nodes × 2:30 each, ~3–3.5 node-h expected):
  1. `D3` full (501 → 1,000): `5:acc:lag:1`, `XDC_CODEC_SNAP=0.75:0.5` (no Adam codec — clean pair against `F3` `5725934` and `5598743`).
  2. `D5` full (501 → 1,000): `5:acc:lag:1`, `XDC_CODEC_SNAP=0.5:0.5` (hides half a step of head RTT/transfer).
  3. **Zero-barrier whole system (`D3-adam`)**: `D3` + `XDC_ADAM=S XDC_ADAM_EF=1 XDC_ADAM_LINK=lag:1` (smoke 15 steps on debug first to verify `XDC_CODEC_SNAP` + `XDC_ADAM_LINK` compose cleanly, then chain 501 → 1,000 with `afterok`).
  4. **Zero-barrier whole system (`D5-adam`)**: same as (3) with `0.5:0.5`, chained after the smoke.
  5. **Horizon continuation (1,001 → 2,000)**: chain `D3-adam` from its step-1,000 checkpoint with `MAX_STEPS=3000 train.exit_interval=2000` (paired against horizon control `5707219`) to confirm the gap stays flat and does not drift like `LOCAL-HEAD` (`V6-fast8`) or `nesthead k=2`.

### N2a: 9B Scale Timing Asymmetry (`lag:1` vs. `headlag:1`) (~28–38 node-h)
Goal: Prove the control-plane/data-plane timing asymmetry holds at 9B scale (4 nodes, PP 2, lean mode, paired against 9B control `5594477` and 9B `B:1.4+EF` reference `5709255`).
- Snapshot: **`src-bf99a3b2578e`** (unit-tested `5726806`, memory-smoked `5726851`).
- Launcher: `analysis/2026-12-25-adaptive-link-codec/scripts/launch_nh.sh`.
- Runs (4 nodes, 501 → 1,000 from `5567307` step-500 checkpoint):
  1. **`9B-G1`** (`5:acc:lag:1`, bulk 1 step late, head on time): already verified in `launch_nh.sh` (`WALLTIME=05:15:00`, ~20 node-h).
  2. **`9B-headlag1`** (`5:acc:headlag:1`, top 5% head 1 step late, bulk on time): check if lean mode accepts `headlag:1` in `src-bf99a3b2578e`; run a 15-step debug memory smoke (4 × 0:30, check ≥ 8 GiB margin rule), then submit 501 → 1,000 with watchdog `gapstop=+0.15` (so it stops early once divergence is clear, ~8–15 node-h). If lean mode refuses `headlag:1`, add the minimal lean support in a separate worktree + unit test first, or skip and report.

### N4b: Batch-Size / ρ Coupling Sweep at 0.8B (~18–22 node-h)
Goal: Quantify how global batch size B simultaneously changes compute step time T_step (and therefore ρ = C·T_step / V_step) AND gradient SNR / codec bitrate / late-bulk loss gap.
- Run on 0.8B (2 nodes, 501 → 1,000 from `5566130` step-500 checkpoint, constant LR 3e-4, `GBS_RAMP=none`):
  - **Small batch (`GBS=128`, 4× shorter T_step, higher noise):** Control + `B:1.4+EF` + `5:acc:lag:1` (2 runs; check `MBS` / `K` microbatches; ~2–3 node-h total since 4× fewer microbatches per step).
  - **Large batch (`GBS=2048`, 4× longer T_step, near B_crit, lower noise):** Control + `B:1.4+EF` + `5:acc:lag:1` (2 runs; check step time with a 15-step debug smoke first, ~12–16 node-h).
  - Baseline `GBS=512` already exists (`5566130`, `5598743`, `5725934`).
- Report per GBS: T_step (compute time), bits/value, paired gap vs. each GBS's own control, and implied required WAN bandwidth for ρ = 1.

---

## Phase 2 — Small Code Additions in a Separate Worktree (~45–65 node-h)

Work in a **fresh git worktree** (never modify the main working tree while Brief G is active). Always run unit tests + 15-step smoke before full runs.

### N4a: DiLoCo / Local-Muon Baseline at 0.8B (~10–12 node-h)
Goal: Build the exact **Bandwidth vs. Loss Pareto frontier** comparing our per-step/zero-barrier system against infrequent outer synchronization (DiLoCo-style Local-Muon) on the exact same 0.8B batches.
- Setup: 0.8B, 2 nodes, `GLOBAL_DP=2`, 501 → 1,000 from `5566130` step-500 checkpoint.
- Implement clean Local-Muon (each datacenter runs local Muon+Adam independently for H steps without cross-DC grad sync, then syncs weight deltas `ΔW` with outer Nesterov momentum `β_out = 0.9`, `η_out = 0.7`, plus plain weight averaging `η_out = 1.0, β_out = 0` check).
- Runs (3–4 runs × ~2.5–3 node-h): **H = 10, H = 30, H = 100** (and verify effective bits/step = 16/H or 32/H, plus paired train gap and validation at 1,000 against `5566130`).

### N3a: Live Dynamic WAN Mode Switching & Outage Recovery at 0.8B (~12–15 node-h)
Goal: Close the gap flagged in `SIM3_report.md`: prove that **mid-run policy switching** (without restarting momentum or EF residuals) works cleanly on dynamic WAN traces.
- Extend `XDC_CODEC_LINK` (in the separate worktree) with a piecewise step-schedule option, then run 501 → 1,000 (0.8B, 2 nodes, `B:1.4+EF`):
  1. **Fiber-cut switch (ρ ≥ 1 ↔ ρ < 1):** `5:acc:lag:1` (steps 501–650) → switch live to on-time `2:5:hold` (651–850) → switch back to `5:acc:lag:1` (851–1,000). Report per-10-step gap around the transitions (650 and 850) to confirm no spike/instability.
  2. **Periodic 60 s (~5-step) blackouts every 100 steps (501 → 1,000):** Run `HEAD-FIRST` (`5:acc:lag:1`) normally, switching during each 5-step blackout to: (a) `HOLD` (`XDC_CODEC_LINK_DARK=hold`), vs. (b) `OWN-ALL` (local gradient during blackout, resync after). Compare against the existing naive-stepping failure.
  3. **Bursty packet loss (0.5% bursts) with in-window repair vs. cross-step EF deferral** under `lag:1`.

### N2b: 35B-A3B MoE Tiny-Collectives RTT Measurement (and Optional `SB` Lean Smoke) (~10–20 node-h)
Goal: Turn the desk RTT calculation in `analysis/2026-12-22-wan-link-model/README.md` (662 tiny MoE all-reduces costing 6.6–33 s at 10–50 ms RTT) into a real measured result on 35B-A3B (8 nodes).
- Run a short (20–30 step) 35B-A3B profiling job on 8 nodes (from `5577149` step-1,500 checkpoint) logging exact count, byte size, and wall-clock time of all cross-instance collectives (MoE auxiliary/load-balance/norm all-reduces vs. gradient buckets), and measure the step-time impact of injecting synthetic RTT (e.g., 1 ms / 10 ms / 50 ms sleep in the cross-DC collective wrapper) **before vs. after making tiny non-gradient collectives DC-local**.
- Also check whether `SB` (1-bit per-bin sign, once Brief G's `SB` patch is merged or from `analysis/2026-12-27-programme-additions/f2_sb.patch`) fits in lean mode on 35B-A3B (15-step smoke, 8 nodes).

### N4c: Fast GPU `SB` + `BASIS_EVERY=10` Overhead Microbenchmark (~3–5 node-h)
Goal: Show that codec compute overhead is NOT a bottleneck in production.
- Benchmark a fused/vectorized PyTorch/Triton GPU implementation of `SB` (1-bit bit-packed sign + 8 scales/part, zero entropy coding) with basis recomputation amortized every `K = 1, 10, 50` steps on the exact tensor shapes of **0.8B, 9B, and 35B-A3B** (1 node / 4 GPUs, isolated timing script).
- Report exact ms/step and % of compute step time (`T_step`) for encode, decode, and amortized SVD.

---

## Execution & Handoff Protocol
1. Run Stage 0, check remaining node-h and queue wait times, and **submit Phase 1 (N1, N2a, N4b) first**.
2. Hand back a clean summary table of submitted job IDs, expected vs. worst-case node-hours, and any blockers before starting Phase 2.
3. Keep all results, tables, and logs organized in `analysis/2026-12-30-nsdi-wan-systems/README.md` with `WORKLOG.md` entries for every job.
