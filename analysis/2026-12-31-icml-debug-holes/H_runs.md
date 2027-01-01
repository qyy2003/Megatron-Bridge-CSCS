# Brief H: ICML final hole-closing runs (worker record, 2026-12-31)

Brief: pasted by the user (debug partition only, 8 × 0:30, nothing to `normal`). WORKLOG §85-H. `README.md` of this folder
is left to the lead (standing rule: workers never write an analysis folder's README.md); the H0.2 values the brief wanted
there are in section H0 below.

Files: `scripts/launch_h.sh` (Wave 1 launcher), `scripts/h_queue.sh` (one-at-a-time debug submitter),
`data/h_queue.list` (its list), `data/h_queue.log`, `data/h_jobs.tsv` (one line per submitted job),
`scripts/h0_persistence.py` → `data/h0_persistence.csv`.

## Wave 1 (no code change, source snapshot `src-24fb4ec5fecd`)

Frame: 0.8B, 8 nodes, two datacenters (`GLOBAL_DP=2`, DP 32, MBS 2, GBS 512), monitor `adapt:0:1`, `checkpoint.save=null`,
no evaluation (`EVAL_INTERVAL=100000 FINAL_EVAL=0`), `EXIT_MARGIN_MINS=1 EXIT_SIGNAL_SECS=60 train.exit_duration_in_mins=0`,
`SBATCH_NO_REQUEUE=1 MAX_RESUBMITS=0`, debug 8 × 0:30, nid006554 excluded by brief N's sbatch shim (checked on 5771225:
ExcNodeList holds it, Requeue=0). `SUBMIT=0` scripts of all nine checked: W&B key count 0, partition debug, 8 nodes, 0:30,
checkpoint and step as below, run directories new. Decay schedules as `launch_d2.sh` (lengths in units of the final batch
2,560; `MAX_STEPS=3000`, `MUON_ADAPT_STEP0` = start step); codec runs: 501 / 1,001 are warm-up steps (exact exchange).

**Submission.** The debug QOS allows 1 running and 2 submitted jobs per user, and brief T's `t_queue.sh` is using it. So
`h_queue.sh` submits the nine jobs in list order, one at a time: the next only after the previous has left the queue, never
more than one of the two submit slots. Only H1's id exists at hand-back; the others appear in `data/h_jobs.tsv` as they are
submitted. Expected wall time: 9 × ~30 min of my jobs, interleaved with brief T's.

| id | what | from | steps | expected reach | job |
|---|---|---|---|---|---|
| H1 | control, no codec | 5566130 @ 500 | 501 → 1,000 | 1,000 (≈ 2.2 s/step) | 5771225: **COMPLETED 29:07, only 501–663** (skipped / nan 0; 2.21 s/step). Start-up took 21.5 min: the job built its code snapshot p-83f87eee7568 (muon-zero1, muon-spectral) inside the job on a slow /iopsstor (19:09:56 → 19:24:51) |
| H1r | H1 again, own run name (`hfast8r-from500`) | 5566130 @ 500 | 501 → 1,000 | 1,000 (snapshot now exists) | 5771346 (submitted 19:39) |
| H2 | decay control (D2 schedule), `GRADSTAT=1 PERBIN=2440:48`, stops at 2,488 | 5707219 @ 2,000 | 2,001 → 2,488 | tight: ≈ 6 min start + 439 × ~2.4 s + 48 × ~6.5 s ≈ 29 min (see risks) | queued |
| H3-K0.26 | `K:0.26` + EF | 5566130 @ 500 | 501 → | ~990 (2.77 s/step as G1-fast8) | queued |
| H3-E3.0 | `E:3.0` + EF | 5566130 @ 500 | 501 → | ~990 | queued |
| H3-E1.1 | `E:1.1` + EF | 5566130 @ 500 | 501 → | ~990 | queued |
| H3-B0.4 | `B:0.4` + EF | 5566130 @ 500 | 501 → | ~990 | queued |
| H4-ctl | seed 4321 decay control (3e-4 → 3e-5 linear over 1,001–1,500) | 5708350 @ 1,000 | 1,001 → 1,500 | 1,500 | queued |
| H4-headlag | the same, `X` + EF + `5:acc:headlag:1` | 5708350 @ 1,000 | 1,001 → 1,500 | ~1,480–1,500 | queued |
| H4-lag | the same, `X` + EF + `5:acc:lag:1` | 5708350 @ 1,000 | 1,001 → 1,500 | ~1,480–1,500 | queued |

**Choice of the rate points (H3).**
- `K`: entropy-counted bits = H_b(f) + f (1 + H_exp); `K:0.15` = 0.95 bits gives H_exp ≈ 1.27, so f = 0.26 → 1.42 bits
  (0.25 → 1.38, 0.27 → 1.45). No smoke.
- `E`: only one measured point (`E:1.89` + EF = 1.423 bits, 5690625). A dithered-uniform entropy model with Laplace
  coefficients reproduces it (1.415 at 1.89) and gives 1.09 / 1.15 bits at α 2.8 / 2.6, 1.03 at 3.0; 1.99 at 1.1, 1.89 at
  1.2. The brief's E:2.6–2.8 assumes ~0.8 bit per doubling of α; the slope flattens at low rate. Hence `E:3.0` (≈ 1.0) and
  `E:1.1` (≈ 2.0). The measured bits go in the R–D table whatever they are.
- `B:0.4` as the brief (B:0.35 ≈ 2.05–2.2 bits offline).

**H2: PERBIN, and what it can give.** Not tested on 8 nodes before (2-node runs 5632627–29 passed: setup counts, selftest,
smoke PASS). On 2 nodes a measured step cost 19 s against 8 s. The per-bin **signal lag-1 cosine** comes from the
CSV's `prev_*` columns: in the basis of step t−1, Σ c(G_{t−1}) c(G_t) = (ss_{t−1} + prev_ss_t − prev_dx_t) / 2 per bin, and
the signal energies are ss − nn and prev_ss − prev_nn. Caveat: the basis of t−1 holds G_{t−1}'s noise, so ss_{t−1} carries
selection bias (the trace analysis uses the basis of t−1 against G_t, G_{t+1}). PERBIN has only lag 1 and basis overlaps
at lags 1 and 5. **Normalized persistence at lags 9–12 needs a half-batch trace** (`GRADSTAT_TRACE`, 2.6 GB per step), not
added: 48 traced steps would cost about 125 GB plus write time inside a slot that is already tight. Only one PERBIN window
fits in launch.sh, so the optional 2005:48 is out.

**Code snapshots.** Pre-built on the login node after H1's loss: p-7b3e662224cd (+ xdc-codec), p-481bf9a03e41 (+ xdc-gradstat),
p-83f87eee7568 already existed. Every later Wave 1 job finds its snapshot.

**Risks.** H2 may hit the wall time before 2,487 (GRADSTAT=1 overhead at 8 nodes is unmeasured). The CSV rows are flushed
every step, so a cut keeps the measured steps; the exit code would then be 3 (PERBIN's incomplete-window flag). If the PERBIN
smoke fails at step 2,440, the job stops there.

## H0 (login node)

**H0.2 Appendix G hyperparameters** (`logs/…-gdp2-max1000-ppmon-5566130.log`, rank 0 config dump):
- `weight_decay: 0.1` (Mcore default 0.01; optimizer config line 1635 `weight_decay=0.1`); `weight_decay_incr_style:
  'constant'` (so `start_weight_decay: 0.033` / `wd_incr_steps` are unused).
- `init_method_std`: not in the "[model] Non-default values" list ⇒ the Mcore default, **0.02**
  (`megatron/core/transformer/transformer_config.py:386 init_method_std: float = 0.02`).
- `embedding_init_method_std: 0.02`; 24 layers; `output_layer_init_method` not set (Mcore default derived from
  init_method_std; not checked further).

**H0.1 Table 10's persistence caveat** (`scripts/h0_persistence.py`, the brief-14 trace npz of 5553596, all kinds pooled; it
reproduces the published values: 1,000–1,047 bottom bin lag-1 −0.736, persistence 0.659).

| bin (1,000–1,047) | lag-1 cosine | persistence X_k/S_0 (k 9–12) | normalized X_k/√(S_0 S_k) | √(S_k/S_0) |
|---|---|---|---|---|
| r1 | −0.991 | 0.005 | 0.021 | 0.23 |
| 1–2% | −0.985 | 0.078 | 0.301 | 0.26 |
| 5–10% | −0.952 | 0.260 | 0.703 | 0.37 |
| 10–25% | −0.912 | 0.390 | 0.777 | 0.50 |
| 25–50% | −0.843 | 0.521 | 0.791 | 0.66 |
| 50–100% | −0.736 | 0.659 | 0.786 | 0.84 |

- **Not norm growth.** At lags 9–12, S_k/S_0 < 1 in every bin (bottom 0.66–0.74), so normalizing raises persistence
  (0.66 → 0.79). The retention > 1 in Table 10 is at lag 2 (1.26) only.
- **Per lag (bottom bin):** normalized cosine −0.74, +0.95, +0.30, +0.90, +0.69, +0.84, +0.78, +0.80, then 0.79 ± 0.01 for
  k = 9–12. S_k/S_0 alternates: 0.25 at k = 1, 1.26 at k = 2, 0.23 at k = 3. The alternating component dies out by k ≈ 7, and
  a component with cosine ≈ 0.79 remains. The lag-1 −0.74 is the alternation measured where the signal energy along the
  basis is lowest. It does not contradict 0.79 at long lags.
- Top bins: normalized persistence stays near 0 (r1 0.02, top 1% 0.07) while the bulk is 0.70–0.79. So the
  "head decorrelates, bulk persists" split is sharper normalized than in X_k/S_0. Other windows: `data/h0_persistence.csv`
  (1,900–1,947 bottom 0.76, 2,380–2,395 0.75).
- Suggested text for the caveat: "persistence normalized by both energies, X_k/√(S_0 S_k), is 0.79 in the bottom bin
  (0.02 in the top bin); the energy along the basis-t directions falls to 0.7 by lag 10, so the unnormalized 0.66 is not
  inflated by norm growth".

## Wave 2 (H5: scheme ES)

**Code.** Worktree `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/h-worktree` (`git worktree add --detach`, HEAD 405134a; `config.sh`,
`logs`, `Megatron-Bridge` symlinks to the main tree). Base: HEAD's xdc-codec. The pinned snapshot's patch (src-24fb4ec5fecd) was
never committed, and HEAD's module is that one plus brief G round 2's off-by-default options. The module header says "without
the options every number is the stage-2 module's", and HEAD's test file matches HEAD's module. Changes (diff against 405134a):
- `megatron/core/optimizer/xdc_codec.py` (last file of `0001-xdc-codec.patch`, blob b3246c5, 3,997 → 4,023 lines, one header
  entry): `encode_es(A, basis, alpha, gen)`: C = basis.fwd(A), step = alpha · sqrt(|C|²/numel) (E's arithmetic on C),
  quantize, inv. The part allocates B's basis for ES; state update = shared basis only (as N / SB / X); bits = one entropy
  + one SIDE (as E); configure accepts `ES` and refuses it with clock, link, bins_every, rc_every, lean, basis_every ≠ 1.
- `launch.sh`: `XDC_CODEC=ES:<alpha>` (run tag `-xdcES<alpha>ef`), refused with `XDC_CODEC_LEAN=1`.
- `tests/test_xdc_codec.py` section 34 (`es-pure` part 1, `es-glue` part 2): identity basis ES = E bitwise (encode and
  _Part: message, symbols, step, bits, errors); real basis: one step = alpha rms(C) = alpha rms(A), symbols = round(C/step
  + u) with the generator's dither, message = (q − u) step in the basis, error = coefficient error, bits = independent
  count + SIDE, differs from B; configure refusals; `run_glue` with EF (residual update, telescoping, sums / momenta /
  bases bitwise identical on both datacenters every step, warm-up exact, CSV bits = independent count, no mismatch flags)
  and without EF. `run_glue` counts ES's bits independently and compares bases.
- Patch stack checked in a temp index (base 0001/0002, muon-zero1, muon-spectral, new xdc-codec 0001, 0002, 0003: all
  apply; the module in the index = the edited file). Source snapshot **src-6573c6283a43**, code snapshot
  **p-f7d9ef2db437** (module = the edited file, `cmp`). First attempt's patch had a malformed `index` line (my rebuild
  script); fixed before any job.

**Choice of alpha.** A per-bin Laplace mixture on B:1.4's measured bin energies (xdc_bins of 5735469, step 592) gives ES
1.42 bits at α ≈ 1.85 and 1.0 bit at α ≈ 3.1. Smoke pack (one 8-node debug job, four 2-node runs, 501–515):
ES:1.6 / 1.9 / 2.3 / 3.0 + EF (`logs/packs/mbcscs-pack-h5-es-smoke-20261231-192548/pack.sbatch`, dry run checked: W&B key 0,
2 nodes each, stop 515, snapshot pinned). `scripts/h5_choose.py <bits>` interpolates ln α in the measured bits (502–515,
all ranks); `scripts/h5_submit.sh <bits>` launches `launch_h2.sh ES<α>-fast8` (8 × 0:30, 501 → ~990) and logs the choice
in `data/h5_choice.log`. It refuses (nothing submitted) without two complete smoke runs.

**Queue order** (`data/h_queue.list`): H1r, unit test (`scripts/h5_unit.sh`, 1 × 0:10), smoke pack (only if the unit test
COMPLETED), H2, H3 × 4, H4 × 3, ES at 1.42 bits, ES at ~1.0 bit. The two cheap Wave 2 checks go early so a failure shows
before the long runs. H6 (optional: B with a cap multiplier, SignMuon) is not built.

## Update 31.12. 22:10
- H1r 5771346 COMPLETED (24:49). ES unit test 5771452: both parts ALL PASSED.
- ES alpha smoke pack 5771535 (all four to step 515), bits/value over 502–515: ES:1.6 1.192 · 1.9 1.109 · 2.3 1.026 · 3.0 0.917.
  Rates are lower than the B-bins model (which put 1.42 bits at alpha ≈ 1.85). ~1.0 bit → alpha 2.45 (interpolated).
  1.42 bits would need extrapolation (alpha 0.99), so two extra 2-node smoke runs ES:1.0 and ES:1.25 were queued
  (scripts/h5_choose.py ALPHAS extended); the 1.42-bit run picks alpha from them.
- Brief T over: the queue moved from h_queue.sh (one at a time, pid 203761 stopped) to scripts/h_queue2.sh (pid 51662, two
  debug jobs in the queue at a time, list data/h_queue2.list). H2 5771666, H3-K0.26 5771668 submitted.

## Update 31.12. 23:10
- H3-K0.26 5771668 COMPLETED. H2 5771666: step 2,486, PERBIN 47 of 48 steps (2,440–2,486) on disk; exit 3 (incomplete window) at walltime → FAILED in Slurm.
- 2-node ES smokes dropped (not the 8-node layout); one queue bug (line read before the slot wait) skipped ES1.0-smoke; 5771783 (ES1.25, 2 nodes) cancelled before it ran.
- Second smoke pack 5771860 (8 x 0:20, ES:1.0 / 1.15 / 1.3 / 1.45); h5_choose.py reads all eight alpha points.
- Queue: scripts/h_queue2.sh (fixed) pid 146431, list data/h_queue3.list.
- 23:32: staying on debug. H3-E3.0 5771723 reached only 633 (slowdown to ~33 s/step after ~560); rerun H3-E3.0r queued after H3-E1.1.

## Stopped 1.1.2027 00:03
- Queue stopped; pending 5772022 (H3-E3.0r), 5772059 (H3-B0.4) cancelled.
- Smoke pack 2 5771860: ES:1.0 1.470 · 1.15 1.379 · 1.3 1.305 · 1.45 1.243 bits/value → alpha 1.08 for 1.42 bits, 2.45 for ~1.0 bit.
- H3-E1.1 5771946 FAILED at step 503: CUDA error during capture on rank 23 (Triton), likely a node fault.
- To do: H3-E1.1, H3-E3.0r, H3-B0.4, H4-ctl/headlag/lag, ES 1.42 / 1.0.

## Brief H-Q1 (1.1.2027): analysis of the finished runs, three 2-node `normal` jobs

### Part 1.1 — H2 (5771666): per-bin lag-1 and basis drift at the end of the LR decay

`scripts/h2_perbin.py` → `data/h2_perbin.csv`: 47 flushed PERBIN steps 2,440–2,486 (all 32 ranks), so 46 lag-1 pairs
(2,441–2,486). LR here is 6.24e-5 → 3.76e-5 (printed; linear decay 2,000 → 2,500, 3e-4 → 3e-5). Lag-1 is measured on the basis of step
t−1 (U, V of the Nesterov momentum N₍t−1₎): C = Σᵢ sᵢ(G₍t−1₎) sᵢ(G₍t₎) = (ss₍t−1₎ + prev_ss₍t₎ − prev_dx₍t₎)/2.
`cos1` = C / √(ss₍t−1₎ · prev_ss₍t₎) (raw). `cos1s` removes the noise power nn from both norms (signal only; the cross term
has no noise bias because the two batches are independent). `ov1` / `ov5` = the mean overlap of the bin's U and V with
the same bin 1 / 5 steps earlier; `rand` = random subspaces of that size; `c` = cumulative to the bin's upper edge.
Sums run over all matrices and steps.

| bin | cos1 | cos1s | SNR (next batch) | ov1 | ov1c | ov5 | ov5c | rand |
|---|---|---|---|---|---|---|---|---|
| rank 1 | −0.789 | −0.844 | 7.17 | 0.674 | 0.674 | 0.535 | 0.535 | 0.001 |
| to 1% | −0.433 | −0.611 | 1.04 | 0.672 | 0.676 | 0.503 | 0.507 | 0.006 |
| 1–2% | −0.140 | −0.309 | 0.26 | 0.519 | 0.600 | 0.349 | 0.435 | 0.006 |
| 2–5% | −0.038 | −0.102 | 0.16 | 0.548 | 0.615 | 0.381 | 0.456 | 0.020 |
| 5–10% | +0.073 | +0.256 | 0.09 | 0.481 | 0.587 | 0.324 | 0.440 | 0.033 |
| 10–25% | +0.162 | +0.572 | 0.09 | 0.539 | 0.633 | 0.390 | 0.501 | 0.098 |
| 25–50% | +0.205 | +0.756 | 0.08 | 0.511 | 0.648 | 0.375 | 0.538 | 0.165 |
| 50–100% | +0.194 | +0.805 | 0.06 | 0.661 | 0.813 | 0.551 | 0.746 | 0.329 |
| **top 5%** (bins 1–4) | **−0.734** | **−0.795** | 5.92 | 0.569 | 0.625 | 0.401 | 0.463 | 0.014 |
| **bulk** (5–100%) | **+0.156** | **+0.569** | 0.08 | 0.593 | 0.729 | 0.468 | 0.637 | 0.234 |
| all bins (diagonal) | −0.678 | −0.738 | 5.65 | 0.592 | 0.724 | 0.464 | 0.628 | 0.223 |

Halves (top 5% / bulk): cos1 −0.764 / +0.113 over 2,441–2,463, then −0.701 / +0.197 over 2,464–2,486. cos1s
−0.819 / +0.446, then −0.773 / +0.679. ov5 0.397 / 0.466, then 0.405 / 0.469.

Whole-gradient lag-1 over the same span, from H2's own GRADSTAT (`gradstat_summary.py` of analysis/2026-12-07-muon-grad-video,
`cos_l1` of group "all"; the files are flushed every 50 steps, so they end at 2,450): 2,001–2,050 −0.789 · 2,201–2,250
−0.590 · 2,401–2,440 **−0.041** · 2,441–2,450 **+0.004**. cos_ab (the share both instances have in common) falls
0.78 → 0.12 over the same span.

**Answer.** Yes, the two differ sharply when the whole-gradient lag-1 is ≈ −0.01 … 0.
- **Top 5%:** still flips sign from step to step (cos1 −0.73, signal −0.80; rank 1 alone −0.79 / −0.84).
- **Bulk:** lag-1 is *positive* (+0.16 raw, +0.57 signal), so it drifts consistently.
- **Why the whole gradient shows ≈ 0:** the gradient is ~85% batch noise here (cos_ab 0.12–0.15), which hides both.
  The bulk's positive signal correlation also offsets the top's negative one.
- **Trend over the window:** the top's alternation weakens slightly and the bulk's persistence grows.
- **Basis drift is similar in absolute terms** (ov1 0.57 top vs 0.59 bulk; ov5 0.40 vs 0.47). **Relative to random
  subspaces the top basis is far more stable** (≈ 40× vs ≈ 2× above random at lag 1). The bulk keeps more only when
  counted cumulatively (ov5c 0.64 vs 0.46): its directions reshuffle within the bulk rather than leave it.
- **Caveat:** the basis at t−1 is chosen on B₍t−1₎'s noise, so ss₍t−1₎ is selected upward in the deep bins. cos1s is
  therefore a lower bound in size there. The cross term itself is unbiased.

### Part 1.2 — H3-K0.26 (5771668) vs H1r (5771346) and 5566130

`scripts/hq1_k026.py` → `data/hq1_k026.md` (run_table.py's parser and statistics; ± = Newey-West s.e., lag 10). Full
run_table output in 50-step windows: `data/hq1_rt_vs5566130.md`, `data/hq1_rt_vsH1r.md`.

| run | control | steps | gap at 501 | skipped / nan | mom/basis mismatch rows | bits/value (log · CSV) | e_O rms | gap 851–950 | gap 901–1,000 | slope last 200 (/100 steps) |
|---|---|---|---|---|---|---|---|---|---|---|
| K:0.26 + EF | 5566130 | 501–1,000 (500) | 0 (exact) | 0 / 0 | 0 of 8,600 | 1.4656 · 1.4655 | 0.708 | +0.0064 ± 0.0002 | +0.0071 ± 0.0001 | +0.0015 ± 0.0002 |
| K:0.26 + EF | H1r | 501–1,000 (500) | 0 (exact) | 0 / 0 | 0 of 8,600 | 1.4656 · 1.4655 | 0.708 | +0.0063 ± 0.0002 | +0.0066 ± 0.0001 | +0.0013 ± 0.0002 |
| H1r (8 nodes) | 5566130 | 501–1,000 (500) | 0 (exact) | 0 / 0 | — | — | — | +0.0001 ± 0.0002 | +0.0004 ± 0.0001 | +0.0002 ± 0.0002 |

- **Rate:** K:0.26 runs at **1.466 bits/value**, not 1.42. The formula H_b(f) + f(1 + H_exp) was 3% low. It therefore
  sits slightly above the 1.42-bit point, so its gap is, if anything, flattered.
- **Gap trend:** negative early (−0.009 over 501–550), crosses 0 near step 680, and is still growing at the end
  (+0.0015 / 100 steps).
- **Frame offset:** H1r vs 5566130 is +0.0001 / +0.0004 with slope +0.0002 ± 0.0002, so the 8-node `-fast8` frame
  reproduces the 2-node Table 1 frame within about the seed-noise resolution. Both also print the same LR
  (2.999993e-4) and batch (512) at step 1,000.

### Part 2 — three lean 2-node `normal` jobs (submitted 1.1.2027)

`scripts/launch_hq1.sh <id>`: 5566130's frame (2 nodes, GLOBAL_DP=2, MBS=2, GBS=512, EVAL_INTERVAL=500 / EVAL_ITERS=16
→ validation at 1,000), 501 → 1,000 from 5566130's step 500, `checkpoint.save=null`, EF, WALLTIME 02:15:00 (exit 120
min), requeue off, MAX_RESUBMITS=0, nid006554 excluded. SUBMIT=0 check: key 0; against 5566130's job script the
TRAIN_ARGS differ only in codec flags, source snapshot, run paths and no-save. Code snapshots were confirmed on the login
node (reused: p-f7d9ef2db437 for ES, p-7b3e662224cd for E). Run names `…-xdc<scheme>ef-gdp2-max1000-hq1n2-from500`
(new).

| id | scheme | source snapshot | job |
|---|---|---|---|
| ES1.08 | ES:1.08 + EF (1.42 bits from the smoke packs) | src-6573c6283a43 | 5772334 |
| E3.0 | E:3.0 + EF (~1.0 bit) | src-24fb4ec5fecd | 5772340 |
| E1.1 | E:1.1 + EF (~2.0 bits) | src-24fb4ec5fecd | 5772341 |
