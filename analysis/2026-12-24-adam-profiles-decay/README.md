# Brief D: AdamW contrast (D1) and decay probe (D2) (2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief D". This folder so far holds **D1 only** (P7); D2 (P8)
belongs to another task. Jobs and results: WORKLOG §37.

## D1 question

Are energy, persistence and sensitivity also anti-aligned across the spectrum under AdamW, or is this specific to
Muon? Wanted: per rank bin of the first moment's singular basis, (1) share of gradient energy, (2) noise share,
(3) share of the signal with the same sign 9–12 steps later (as `analysis/2026-12-14-signal-consistency` §5), (4) the
relative gain of AdamW's update for a noise-level perturbation confined to the bin; the table of the paper's figure 1,
AdamW beside Muon (Muon: windows 450–497 and 1,000–1,047 of the traces, §5 there, and the 2026-12-09 bench).

## Instrument: `ADAMSTAT_TRACE` (trace windows of the AdamW recorder)

`train/adamstat.py` (module docstring), `train/pretrain.py --adamstat-trace / --adamstat-trace-dir`, `launch.sh
ADAMSTAT_TRACE=first:steps[,...]` (needs `ADAMSTAT=1`; off by default, and then nothing changes). In each window step:
both half-batch mean gradients a (data-parallel ranks 0–1) and b (ranks 2–3) of all 101 hidden matrices (Muon's set),
bf16, with lr, wd, Adam's step, clip factor c, grad norm and the skipped flag; at the window edges Adam's exp_avg and
exp_avg_sq (float32) before the first step and after the last. Files in `$MBCSCS_CAP/traces/<run name>/`:
`g_s<t>_i<0|1>_r<rank>.pt`, `mv_s<t>_<pre|post>_r<rank>.pt`. Readers in the module: `read_moments` (whole matrices;
refuses missing ranks, segments or a wrong step), `adam_moments` (one step of m, v on c·G), `adam_direction`
(m̂ / (√v̂ + ε)). A replay of m, v over a window from G = (a + b)/2 must reproduce the saved post moments (check of the
trace on real data).

Volume at 0.8B (518.1 M matrix elements): 2 × 2 B × 518.1 M = **2.07 GB per traced step**, 4.14 GB per window edge;
windows 450:48 and 1000:48 → 96 steps × 2.07 + 4 × 4.14 = **215 GB** on capstor (146 TB free). Muon's traces were
2.6 GB per step for two datacenters.

## D1 run: choice of start and batches

- **Existing AdamW 0.8B runs with checkpoints**: the lookahead run 5607975 (`…-max102-lookahead`: iterations 10, 25,
  60, 100) and the ADAMSTAT run 5639391 (`…-max500-adamstat`: 500). Window 450:48 needs a start at or before step 449:
  from 5639391's step 500 only the second window could be traced, and a second job from step 100 to 497 for the first
  window plus a job 500 → 1,050 costs 950 steps against 1,050 from scratch (−0.4 node-h) for two jobs and two
  trajectories. **Chosen: one run from scratch to 1,050** (1 node, 4 ranks, the configuration of 5639391 with
  MAX_STEPS 1,050, validation at 500 and 1,000, a checkpoint at 1,050, trace windows 450:48 and 1000:48). Steps 1–500
  then repeat 5639391 (a reproducibility check of the recorder), and both windows come from one trajectory.
- **Same batches as the Muon runs** (checked with the smoke 5709276, which has the full run's configuration and built
  its 1,050-step training index `ce0497fba022…`): lm loss at steps 1–3 12.6184 / 12.6211 / 12.6180 = the Muon control
  5566130's 12.61837 / 12.62105 / 12.61800 (common start, weights barely moved at lr ≤ 1.2e-6). The sample comparison of
  §16 (`analysis/2026-12-08-pingpong-scaling/scripts/compare_dataset_samples.py`) gives the same token spans as
  5566130's index `c53cfa762f0c…` in all 5,120 samples of steps 1–10, 24,576 of steps 450–497 and 25,600 of steps
  951–1,000, and as the 2,000-step index `a959407ca53a…` (equal to c53cfa on its range) in all 26,112 samples of steps
  1,000–1,050. The validation index is 5566130's (`0636fdbc9cbd…`, loaded, not built), so the validation loss at 1,000
  is comparable with its 2.4311.
- **Run**: job 5709399 (normal, 1 node, 5:20), snapshot `src-0290c88a8b39` (HEAD ff11cd8 + the ADAMSTAT trace code
  only), no optional patch set; WORKLOG §37.

## D1 analysis (after the run; a Slurm job: SVDs of 101 matrices × 96 steps; not written yet)

Per window, replay m_t, v_t from the pre moments with G_t = (a_t + b_t)/2 and c_t and check against the post moments
(`scripts/trace_check.py` does this and the file checks; run on the smoke first). Then, with the Muon side's
conventions so that the two columns of the table are comparable:
- basis = SVD of the first moment m_{t−1} (U Σ Vᵀ, completed to n × n; AdamW's analogue of Muon's N_{t−1}); rank bins
  rank 1, to 1 %, 1–2, 2–5, 5–10, 10–25, 25–50, 50–100 % of min(m, n);
- energy share, noise share, relative gain: L-shaped bins of the full basis (coefficient (i, j) in the bin of
  min(i, j)), as the 2026-12-09 bench: energy = |Uᵀ G V|² per bin / total (Muon's column uses one datacenter's G_X;
  here G_X = a or b), noise share = |Uᵀ d V|² / |Uᵀ a V|² per bin with d = (a − b)/2 (= the bench's |G_X − G|² / |G_X|²,
  since G_X − G = (G_A − G_B)/2; average of the a and b versions); relative gain =
  (|δu| / |u|) / (|δG| / |G|) for a white δG of the bin's noise level confined to the bin's coefficients, u = m̂ / (√v̂ + ε)
  after step t with G_t + δG entering both moments (c_t δG, as the clipped gradient), median over matrices and steps;
- persistence: §5's estimator on the rank-1 directions u_i v_iᵀ of the basis of step t−1, with d_s = (a_s − b_s)/2:
  X_k = Σ c(G_t) c(G_{t+k}), S_0 = Σ [c(G_t)² − c(d_t)²] over the bin's directions, persist10 = mean over k = 9..12 of
  Σ_t X_k / Σ_t S_0 (`analysis/2026-12-14-signal-consistency/scripts/trace_consistency.py`, lines 1–40 and 380–400).
