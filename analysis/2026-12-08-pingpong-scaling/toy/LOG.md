# Toy model of Muon's ping-pong: log (to be merged into WORKLOG)

Owner: toy-model session of 2026-12-08. Budget: at most 2 jobs, 1 node, `debug`, ≤ 15 min each,
account d135 (≤ 0.5 node-hours). Simulations run only on compute nodes; the login node only
compiles (`python3.11 -m py_compile`), plots and analyses CSVs.

| Time (2026-12-08) | What | Job | Result / status |
|---|---|---|---|
| start | Read HANDOVER, REPORT_PINGPONG §1–8, 0.8b/NOTES, `trace_rank.py` (definition of the cross-fit slopes: directions from N built with one datacenter's gradient and the shared momentum; before = other datacenter's gradient; after = next synced gradient). | – | – |
| start | Desk analysis before coding (recorded so the toy tests it): (1) with constant η, x stays on the lattice x₀ + cη·ℤ, so a period-2 hop with \|δ\| < H(−1)cη/2 exists only if x₀ mod cη lies in a band of width H(−1)·cη (7.4% of offsets for Nesterov). Other offsets cannot reach it; a period-4 orbit (0, −cη, 0, +cη) exists for \|q\| < 0.024cη (Nesterov). (2) Stationarity of E[x²] gives E[x·sign N] = cη/2 exactly, for any noise and momentum, so after/before along the update's own sign is −1 in every stationary state; this conflicts with the predicted +0.9 at small ρ. (3) Residual hop: the linear part amplifies the hop, a = αcη / (2(1 − 0.744(1−α)k)), not αcη/2. (4) Valley equilibrium: h·c² ≈ (8a/(β²η²))·ln(h0/h), so neither h·c nor h·c² is pinned exactly. | – | to be tested |

## Part 1: simulations (2026-12-09)

Scripts: `scripts/pingpong_toy.py` (subcommands `c1` … `c7`, `all`; a process pool runs the tasks;
every check prints PASS/FAIL against its predicted number and tolerance, or INFO when there is no
prediction) and `scripts/run_toy.sbatch` (one debug job, container numpy, 64 workers, one BLAS
thread each). Output: `data/*.csv`, all checks in `data/checks_all.csv`, and the check lines at the
end of the job log.

Conventions: Megatron's lerp Nesterov, N = μ²M_{t−1} + (1−μ²)g (= lerp(g, lerp(M, g, 1−μ), μ), as in
`xdc_codec_bench.py`). This is the filter of the desk analysis above: H(−1) = 0.0744, |Im H(i)| =
0.0237. Units: h = 1, cη = 1, so ρ = hη/s = 1/s. Here s is the noise std of the synced gradient
(each DC has √2·s). Monitor as in `trace_rank.py`: direction sign(N^a), before = DC b's gradient,
after = next synced gradient. The scalar ratios are also computed "Rao–Blackwellised" (h·x·sign, no
noise term) for precision.

| Claim | What is simulated | Predicted (checked) |
|---|---|---|
| C1 | 2000 lattice offsets × {far + ramp momentum, near + random M}, s = 0, 3 filters; periods from the last 256 steps (integer lattice index) | P2 only for \|q−½\| < H(−1)/2, P2 share = H(−1) (0.0744 Nesterov, 0.0256 HB, 1 none); P4 only for \|q\| < \|Im H(i)\| (0.0237 / 0.0250), share 2\|Im H(i)\|; hop loss h(cη)²/8·(1+4δ²) |
| C1w | warmup Tw ∈ {0, 100, 300, 1000}, then 3000 constant steps, random x0 (far, near) | constant η: P2 share = H(−1). Desk prediction (mine): the band grows with η and captures lanes, so P2 share ≥ 2H(−1) after warmup |
| C2 | ramp approach from 300 cη; warmup variants crossing mid / end of warmup | lag = μ²/(1−μ) = 18.05 (HB 19, none 0), overshoot in [τ, τ+1) cη; settling and decay time "order 20" (range 10–40); warmup lag: INFO |
| C3 | stationary sweep (from C5), ensemble transient from 50 cη, drifting optimum v ∈ {0, …, 0.3} | E[x sign N] = cη/2, after/before = −1 at every ρ; transient ratio = (Δ−(cη)²)/(Δ+(cη)²); drift identity (d − cη − vE[s])/d; old +0.9 checked as "OLD prediction" |
| C4 | linear-zone k scan; deadbeat; sat from far vs k and ĥ/h ∈ 0.3–2; noise sweep k ∈ {0.5, 1}; chatter map k × ĥ/h × ρ; online ĥ (in-sample, cross-fit naive, cross-fit projected); residual hop α ∈ {0.1, 0.25, 0.5} | k* = 1.3448; deadbeat x₂ = 0; converge iff k·h/ĥ < 1.345; linear-theory excess at small s; BL/Muon → 1 at s ≫ hη; amplitude αcη/(2(1−0.744(1−α)k)) |
| C5 | ρ = 1e−3 … 1e2 (21 values) × 32 offsets, 2·10⁵ steps, 3 filters | brief's numbers (0.313, π/8, 1.2, 2.7, uphill thresholds ρ ≈ 5 / 2), large-ρ excess for in-band vs all offsets; ρ range for the 0.8B ratio 0.66–0.72 (INFO) |
| C6 | valley h0 = 100, β = 1, η = 0.01, a so that h* = h0/e at c = 1; y by SGD + momentum (lr 0.05, μ 0.9); c → 0.5, 0.25 at step 40k; lanes: hop, P4 offset, mid offset, hop re-centred after the switch, noise ρ = 10, 1 | h c² = (8a/(β²η²)) ln(h0/h) for the centred hop; general balance a y + (β/2) h E[x²] = 0 for any orbit; h rises after shortening; h·c not pinned (ratio from the formula) |
| C7 | W 256×128, P, Q spectra i⁻¹ in random bases, i.i.d. noise σ ∈ {1e−6, 1e−5, 1e−4}, schedule 300/600/600 (η 0.01, decay to 10%), exact polar; BL oracle k = 1, 0.5, ĥ × {0.3, 0.5, 2}, residual α = 0.25, online ĥ (in-sample, cross-fit), ratio-gated (bins with after/before in (−1.3, −0.7)); seed 1 for Muon and BL k = 1 at σ = 1e−5 | front down in warmup, stops at constant η, up in decay; BL k_eff < 1.345 removes the chatter in Muon's hop bins and lowers the top-subspace loss; k_eff > 1.345 keeps chattering |

| Time (2026-12-09) | What | Job | Result / status |
|---|---|---|---|
| 12:15 | Login node: `python3.11 -m py_compile` OK, static undefined-name check OK, `bash -n` OK, `sbatch --test-only` OK, W&B key count 0 in both files. Submitted `sbatch analysis/2026-12-08-pingpong-scaling/toy/scripts/run_toy.sbatch` (debug, 1 node, 288 CPUs, ≤ 15 min = 0.25 node-h worst case) | 5584985 | **submitted**; log `logs/mbcscs-pptoy-5584985.log` |
| 12:16 | Job finished: **COMPLETED** in 40 s (44 tasks, 0 errors): 113 PASS, 47 FAIL, 131 INFO; CSVs in `data/`. FAILs classified in Part 2. | 5584985 | done |

Not tested before the job (login node rule): the scripts have never run. If a task raises, the
driver reports it at the end of the log and the other tasks still write their CSVs. The C7 noise
levels were chosen on paper (front around 60% / 6% / <1% of the ranks), so a σ level whose front
never forms fails its front checks. That is a calibration result, not a refutation.

## Part 2: FAIL classification, fixes, rerun (2026-12-09)

Classes: (a) intended old prediction, (b) tolerance / numerics / metric, (c) wrong prediction (the
correction is stated), (d) simulation set-up (fixed, rerun). 47 FAILs: (a) 4, (b) 3, (c) 31, (d) 9.

| Claim | Check | Measured | Predicted | Class | Reading / corrected statement |
|---|---|---|---|---|---|
| C3 | cross-fit ratio at small ρ (Nesterov) | −0.22 | +0.9 (old) | a | old brief number; the exact identity E[x sign N] = cη/2 (PASS to 0.2%) gives −1 along the update's own sign; the cross-fit monitor reads −0.22 … −0.98 from ρ = 1e−3 to 100 |
| C5 ×3 | ρ = 100, excess over all offsets | 0.167 / 0.871 / 0.216 (none/HB/Nest) | h(cη)²/8 = 0.125 | a | offset-dependent: none = (1+4E[δ²])/8 = 1/6 exactly; HB/Nest larger because non-hop lanes sit in longer cycles. In-band lanes PASS (0.1667, 0.1251) |
| C4 | eigenvalues vs polynomial roots | 3.4e−8 | 0 (tol 1e−9) | b | k = 1 makes the loop matrix nilpotent (trace 0, det 0, Jordan block); `eigvals` then errs by ~√(eps‖A‖) ≈ 6e−8. Tol → 1e−6 in r2 |
| C6 | hop-averaged y-gradient formula | 3.3% | 0 (tol 2%) | b | metric: the error was divided by the mean y-gradient, which goes to 0 at the valley equilibrium by construction. r2 divides by a\|y\| (size of each term) |
| C6 | general balance, all lanes | 6.05 | 0 (tol 3%) | b | only the ρ = 1 lane (others ≤ 0.009): balance used E[h]·E[x²]; with h ~ 0.0004–0.04 and x² ~ 10²–10⁵ (cη)² fluctuating together that is not E[h x²]. r2 uses E[h x²] and reports the ρ = 1 lane apart, against the small-ρ law E[h x²]/2 = 1.2 cη s (h* ≈ 0.007 at c = 1; measured 0.013–0.026) |
| C1 ×3 | HB far: P2 share, in-band reach, P4 share | 0, 0, 0.008 | 0.026, 1, 0.050 | c | **existence ≠ capture.** The bands are exactly the existence regions (no P2/P4 lane ever outside them; hop centre/loss exact to 1e−15), but HB never enters them: all 52 in-band offsets end in period 14 (far start), 84/100 P4-band offsets in period 8. Why (describing-function heuristic, sign relay + integrator + filter): the loop phase margin of HB stays 1.5–9° from −180° for periods 4–20 (Nesterov ≥ 25° for every period ≥ 4; both 0° at period 2), so HB's swing barely loses amplitude (≈ 1 cη per swing at small amplitude: 20, 12, 9, 7, 6, 5, 4, 3, 2, 2) and freezes in a period 8–20 cycle. Period histograms (2, 4, 6, 8, 10, 12, ≤64, none): HB [0, 16, 26, 29, 70, 134, 1331, 394]; Nest [143, 95, 125, 85, 128, 51, 1159, 214] |
| C1 | Nest far: in-band offsets reaching the hop | 0.966 | 1 | c | 5 of 148 in-band lanes (near: 8) end in period 6; the far misses are the most centred offsets (\|δ\| ≤ 0.001): a coexisting period-6 orbit catches them. Shares still match: P2 0.0715 vs H(−1) 0.0744, P4 0.0475 vs 0.0474 |
| C1w ×10 | HB const η: P2 share; warmup raises P2 share ≥ 2H(−1) | HB 0–0.0035; Nest 0.067–0.134 | 0.026; ≥ 0.051 (HB), ≥ 0.149 (Nest) | c | HB: no capture at any warmup (as C1). Nest: warmup helps only lanes already near the optimum during the ramp (near start: 0.166 / 0.134 / 0.118 for Tw = 100 / 300 / 1000 vs 0.076 constant, ≤ 2.2×); far lanes arrive after the ramp and see constant η (0.067–0.102 ≈ H(−1)). The absolute band H(−1)cη does grow with η, but a lane only stays in it if it was already hopping; the ramp does not pull swinging lanes in |
| C2 ×3 | settling time / decay time "order 1/(1−μ) = 20" | HB 1164 / 75; Nest 251 (decay 36 PASS) | 10–40 | c | the transient is a sequence of swings, not e^(−t/20): first overshoot = τ + ½ exact (PASS: 18.55, 19.50); each later swing has a smaller amplitude and lasts ≈ 2A + lag steps, so time = Σ swings. Nest lane 0: extremes 19, 10, 6, 4, 2 → enters period 4 at step 80 after crossing (≈ 4τ). "Settle to \|x\| ≤ 1.5" is undefined for lanes whose final cycle has amplitude ≥ 2 (period ≥ 8): they count the whole window (~1200), which makes the means. HB lane 0 ends in period 8 (±2). r2 reports time to the final cycle per lane |
| C5 ×2 | clean hop (uphill ≥ 0.9) from ρ ≈ 2 (none) / 5 (Nest) | 9.7 / never (in-band 9.8) | 1.3–3 / 3.3–7.5 | c | Nesterov: the hop's sign margin in N is only H(−1)·h cη/2 = 0.037 h cη while N's noise std is ‖w‖₂ s = 0.174 s (filter noise gain), so SNR_N = 0.21 ρ; wrong signs < ~5% need ρ ≈ 8–10. None: the offset average includes hops with one point near x = 0 (margin 1/2 − \|δ\| → 0), uphill ≈ 1 − O(1/ρ), ≥ 0.9 at ρ ≈ 10. Corrected threshold: ρ ≈ 10 for both |
| C5 ×2 | ρ = 100, all offsets: uphill ≥ 0.9 | 0.67 (HB) / 0.86 (Nest) | ≥ 0.9 | c | only in-band lanes hop (Nest in-band uphill 1.00); the rest sit in longer cycles whose uphill share is about one half plus the turn steps. The all-offset uphill share is the period mix of C1, not a noise property |
| C6 ×7 | c → 0.5 / 0.25, lanes p2, p4, mid, ρ = 10 (no re-centring): centred-hop law h c² = K ln(h0/h) | h 50.4 (c = 0.5), 77.0 (c = 0.25) | 64.5, 86.4 | c | the law assumes the centred hop, but a dyadic shortening moves the lattice: the p2 lane (x = 0.01 ± 0.5η) gets offset q′ = 0.02 < \|Im H(i)\| → **period 4**, E[x²] = (cη)²(½ + q′²) = 0.5004 (measured 0.5004). With that E[x²] the general balance h c² = (K/(4E[x²]/(cη)²)) ln(h0/h) holds to 4 digits (c = 0.5: 12.61 vs 12.60; c = 0.25: 4.815 vs 4.814). The mid lane at c = 0.5 lands on the centred hop and PASSes (64.51). Re-centred lanes PASS; h c not pinned PASS; h rises after every shortening PASS |
| C6 ×2 | same, ρ = 1 lane | 1.63, 12.1 | 64.5, 86.4 | c | noise-dominated lane (x² ≫ (cη)²): the hop law does not apply; it follows the small-ρ balance (see the (b) row) |
| C7 | σ = 1e−5 BL oracle k = 1: max uphill in Muon's hop bins < 0.9 | 1.0 (r1 bin, c ≈ 0.5, steady 450–1450) | < 0.9 | c (provisional) | top-subspace loss 0.39× Muon, k = 0.5 PASSes (0.85). Hypothesis: a period-2 drive leaks into the top bin (the other 125 directions still step ±η, and N's singular basis is not the Hessian's eigenbasis) and the BL loop amplifies it at ω = π by 1/(1 − 0.744k) (3.9× at k = 1, 1.6× at k = 0.5: same factor as the residual-hop formula, PASS in C4). The uphill share reads the sign pattern, not the amplitude. r2 adds k = 0.25 and the per-bin \|after\| amplitude to test this |
| C7 ×5 | front moves down in warmup; stops at constant η (σ = 1e−6, 1e−5, 1e−4) | no front at 50–100 or 250–300; fronts appear ~450 | down, then still | d | e0 = 0.1 gives ‖W0‖₂ ≈ 2.7; Muon moves every direction by η per step, so the lanes arrive at step ~420 and the swing settles by ~650. The warmup windows saw transit only. r2: e0 = 1e−4 (at the optimum within ~13 steps), far start kept as `muon_far` |
| C7 ×3 | σ = 1e−6 BL k = 1, 0.5, ĥ×2: chatter removed in Muon's hop bins | 0.97–0.99 | < 0.9 | d | Muon's "hop bins" at 600–900 are r1 … 50%, but the 25% and 50% bins were still settling from the far start and BL has c = 1 there (the Newton step exceeds Muon's). Top-subspace loss 0.04× / 0.01×. Retested in r2 |
| C7 ×1 | σ = 1e−4: front moves up in decay | no front ever (r1 uphill 0.76) | — | d | calibration: σ = 1e−4 never forms a front, σ = 1e−6 → ~25% (50% at 650), 1e−5 → ~2%. r2 uses σ ∈ {1e−7, 1e−6, 1e−5} |

Corrected statements kept for THEORY.md (Part 1 PASSes unchanged): lattice/band existence, hop
centre and loss, lag τ and overshoot τ + ½, E[x sign N] = cη/2 → −1, transient and drift identities,
BL stability limit 1.345 / deadbeat / misestimated ĥ / linear-zone noise excess / saturation at
s ≫ hη / residual-hop amplitude αcη/(2(1 − 0.744(1 − α)k)), cross-fit secant over φ s^a unbiased
(ĥ/h ≈ 1 at ρ ≥ 0.3), in-sample biased up, cross-fit naive biased down, valley h c² law for the
centred hop and h c not pinned, h rises after shortening.

Fixes in `scripts/pingpong_toy.py` (Part 1 code paths otherwise unchanged; Part 1 data stays in
`data/`): new subcommand `r2` = C7 + C2 + C4 linear + C6, written to `data_r2/`.
- C7: `task_c7_run(e0=…)`; specs: near start e0 = 1e−4 for Muon and all BL variants, σ ∈ {1e−7,
  1e−6, 1e−5}; `muon_far` (e0 = 0.1) per σ as the transit reference (front INFO at 50–100, 250–300,
  450–500, 850–900, 1450–1500); new variant `bl_or_k0.25` (in the chatter check); per-bin mean
  \|after\| (`abs_after` column in `c7_blocks.csv`, and an INFO per variant: uphill and \|after\|/Muon
  in Muon's hop bins). 41 runs.
- C2: per lane, time from the first crossing to entering the final cycle (exact, lattice index),
  final-period histogram, settling time among lanes whose final cycle stays within 1.5 cη (INFO);
  the two "order 20" checks relabelled OLD.
- C4: eigenvalue check tol 1e−6.
- C6: y-gradient error / (a\|y\|); balance with E[h x²]; ρ = 1 lane apart with the small-ρ h*;
  no-re-centring centred-law checks → INFO; new check: lattice rule for p2 at c = 0.5,
  E[x²]/(cη)² = ½ + 0.02² (tol 0.002).
- `scripts/run_toy.sbatch`: `OUT` env override (default `data/`).

| Time (2026-12-09) | What | Job | Result / status |
|---|---|---|---|
| 12:50 | Login node: `python3.11 -m py_compile` OK, AST undefined-name check OK, `bash -n` OK, `sbatch --test-only` OK, W&B key count 0 in both files, `data_r2/` did not exist. Submitted `CMD=r2 OUT=$PWD/analysis/2026-12-08-pingpong-scaling/toy/data_r2 sbatch analysis/2026-12-08-pingpong-scaling/toy/scripts/run_toy.sbatch` (debug, 1 node, ≤ 15 min; budget: this is the 2nd and last toy job) | 5585106 | **submitted** 12:54; log `logs/mbcscs-pptoy-5585106.log` |
| 12:55 | **COMPLETED** in 46 s, exit 0, 0 task errors: 48 PASS, 13 FAIL, 131 INFO, `data_r2/`. Results below. | 5585106 | done |

r2 results (from the check lines; full analysis in the next session):
- C4 eigenvalue check PASS (3.4e−8 < 1e−6). C6 all PASS: y-gradient formula error 1.7e−6, balance
  with E[h x²] ≤ 0.0094 (all lanes but ρ = 1), lattice rule p2 at c = 0.5 E[x²]/(cη)² = 0.5004
  exact. ρ = 1 lane h_end vs small-ρ h*: c = 0.5 1.63 vs 0.82, c = 0.25 12.1 vs 9.07, c = 1
  0.019 / 0.0004 vs 0.0068 (y wanders; order of magnitude right).
- C2 (const η, 64 lanes): Nesterov enters its final cycle 80 steps after the first crossing (median,
  IQR 78–84, max 135); 54/64 lanes end within 1.5 cη (median settle 79); final periods 2 (5), 4 (3),
  6 (4), … up to 32. HB: 161 steps (IQR 132–185, max 257) but into period 10–36 cycles; 2/64 within
  1.5 cη. The 3 OLD "order 20" checks stay FAIL (intended, class a).
- C7 fronts, near start: σ = 1e−6 10% (50–100) → 50% (250–300) → 25% (850–900) → 2% (1450–1500);
  σ = 1e−5 r1 → 2% → 2% → r1; σ = 1e−7 100% from 50–100 on, 50% in decay (1 FAIL "moves down in
  warmup" = ceiling, nothing deeper to reach). Far start (e0 = 0.1): no front before 450–500 at any
  σ, confirming (d). Note: at σ = 1e−6 the front recedes 50% → 25% at constant η; the "stops" check
  only bounds deepening, so it passes. Worth explaining in THEORY.md (cf. 35B receding at constant LR).
- C7 BL (9 FAILs, all "removes the chatter in Muon's hop bins"): class (c). In the top bins BL does
  remove it (σ = 1e−7 / 1e−6, k = 1 / 0.5 / 0.25: uphill 0.17–0.65 in the top 3–4 bins, \|after\|
  0.1–24% of Muon's, top-subspace loss 0.0001–0.04×). The max comes from Muon's lower hop bins
  (25–100%), where BL's c ≈ 1 and uphill stays 0.93–1 with \|after\| 1.3–2× Muon's. σ = 1e−5, k = 1:
  r1 uphill 1.0 at \|after\| 0.26× (shrunk 4×, sign pattern kept), k = 0.5 / 0.25 → 0.43 / 0.45.
  Open: why c = min(1, S/w) stays at 1 in the lower hop bins (an ideal hop gives c = 0.744k there,
  independent of h, so S must be dominated by something other than the bin's own hop).

Next session: figures F1–F6 (from `data/` and `data_r2/`; C7 from `data_r2/`) and `../THEORY.md`,
using the classification table and r2 results above. Toy job budget (2 jobs) is used up.

## Part 3: figures and THEORY.md (2026-12-09, no job)

Login node only, CSVs only: `$MBCSCS_IOPS/venv-plots/bin/python toy/scripts/make_toy_figures.py` (matplotlib
3.11 venv, 7 s) → `toy/figures/F1_hop.png` … `F6_fronts.png` plus `F7_bl_bins.png` (extra: BL per rank bin).
C2, C4 (k scan, sat, residual), C6, C7 from `data_r2/`; C1, C4 noise, C5 from `data/`. No toy job was needed
(budget stays at 2 jobs). THEORY.md: `../THEORY.md`.

Figures adapted to the Part 2 corrections:
- F1 shows lane 0's final cycle per filter (none: hop; Nesterov: period 4; HB: period 8), not a generic hop.
- F2 colours by final period and adds the period-mix bars (existence vs capture).
- F3 marks ρ ≈ 10 and the in-band curves.
- F4 replaces "loss vs step" by excess vs ρ and the residual-hop amplitude (the loss-vs-step comparison is in
  F6 d–f).
- F5 shows the re-centred and the lattice-moved lanes and the h·c ratio.
- F7 shows uphill, c and |after|/Muon per bin.

New readings from the CSVs (Part 3):
- **C7, σ = 1e−6 does not recede at constant η.** In 100-step block means the per-bin uphill shares are flat
  from 301 to 900 (25–50% bin 0.92 → 0.90, 50–100% 0.89), and the far start reaches the same values by ~600.
  Part 2's "50% → 25%" was the 0.9 threshold flickering on a bin at 0.90–0.92. The toy front moves only with η
  (down in warmup, up in decay).
  - Consequence for 35B: its recession (rank 1 0.94 → 0.75 per block) needs ρ = hη/σ to fall with training. The
    C3/C5 maps of the rank-1 ratio and uphill give a ~3× fall.
- C7 BL, means over 400–900 (constant η), σ = 1e−6:
  - Oracle k = 1 keeps uphill 0.87–0.95 in the top bins but |after| drops to 4–30% of Muon's (k ≤ ½: uphill
    0.34–0.66, |after| 1–8%).
  - From 10–25% down, c = 1 and |after| is 1.2–1.6× Muon's.
  - Hypothesis for c = 1 (untested): s_i includes the noise edge of N, ≈ 0.174σ(√256 + √128) ≈ 4.7σ, so
    c_i = 1 whenever ρ_i ≲ 95k.
- C5: the 0.8B excess/in-sample 0.66–0.72 corresponds to Nesterov ρ ≈ 0.95–1.25.
- C2: warmup shortens the lag to 14.5 at best (Tw = 100, crossing mid-ramp), vs the real ~7.
- C4 online (scalar): the single-step cross-fit secant reads ĥ ≤ 0 in ≤ 34% of steps (ρ = 0.1). The real
  "almost always ≤ 0" below the top bins is therefore not explained by noise alone.

| Time (2026-12-09) | What | Job | Result / status |
|---|---|---|---|
| 13:05–13:15 | figures F1–F7 written, inspected, layout fixed | – | done |
| 13:40 | `../THEORY.md` (summary, C1–C7 with math, prediction, verdict, class, figure, real models; limits; files) | – | done |

## Part 4: open items (a)–(d) (2026-12-10)

Brief: (a) 7-step reversal, (b) BL on a re-sharpening landscape, (c) why BL's c = 1 below the top bins,
(d) batch size / noise scale in the matrix toy vs the 0.8B batch dial and the 35B noise result. Budget ≤ 2 debug
jobs; 1 used. Results and verdicts in `../THEORY.md` "Part 4 results".

| Time (2026-12-10) | What | Job | Result / status |
|---|---|---|---|
| 06:00 | Found `scripts/pingpong_p4.py` from an earlier session (written 01:55, never submitted or logged), complete for (a)–(d). Edits: h-fall schedule now mirrors σ²-growth exactly (h/√(1+(x−1)u) ↔ σ√(1+(x−1)u)), so the pair doubles as a scale-invariance check; d1 σ grids extended (55 runs); 12 deep-front d2 runs added (GBS-512 analogue, σ² × 2.6); checks: fixed σ holds the front, h-fall ≡ σ-growth, frozen oracle BL reproduces C7. `run_toy.sbatch`: `SCRIPT`, `ARGS`, `SMOKE_FIRST` (smoke pass gates the full run). `py_compile` OK, `bash -n` OK, 161 tasks ≈ 115 C7-run equivalents, W&B key count 0 | – | done |
| 06:11 | `SCRIPT=pingpong_p4.py CMD=p4 OUT=$PWD/…/toy/data_p4 SMOKE_FIRST=1 WORKERS=144 sbatch --job-name=mbcscs-pptoy-p4 …/run_toy.sbatch` | 5593875 | **COMPLETED** in 2 min 16 s (smoke 20 tasks OK; full 101 s): 27 PASS, 0 FAIL, 62 INFO, 0 task errors. The smoke pass's one FAIL (NaN) is expected: its 90-step runs have no 601–1,200 window |

Readings (numbers in THEORY.md):
- (a) Scalar lag 18.0 (base). Asymmetric curvature (far side r× sharper): 13.5 / 9.9 / 7.05 / 4.9 for
  r = 2 / 4 / 8 / 16 (≈ 18/√r); with warmup 5.5 at r = 8. Short approach from rest: 3.6 / 6.6 / 10.6 / 14.8 / 17.5
  for x₀ = 5 / 10 / 20 / 40 / 80 cη. Global gain ramp t/100 from rest: 11.1.
  - These do not shorten it: NS5 gain < 1 (17–30), weight decay (18.2–18.3, overshoot 14.9–22.1), noise ρ 0.1–30
    on a far approach (18), power law (≥ 12), sharp well (12–17).
  - Matrix: polar median 14 (rank-1 coordinate 13–22); rotating bases 0.03 rad per step: 10 (rank-1 6–18);
    NS5: 24 (rank-1 26–33).
  - The flat spectrum (p = 0.5) gives median lag 0: its update components flicker (preflip share 0.14,
    persist-3 lag 88), so it is not a clean measure.
- (b) Valley calibration exact: Muon y₁ = −1.00 (D = e), −2.99 (D = 20).
  - D = 20, fixed c = 0.2 on the top 6: row-1 h × 7.6 (C6 7.8), rank-1 |after| 1.39× Muon's, uphill 0.998,
    ratio −0.95. Frozen landscape: 0.04×.
  - Oracle BL: 0.53× (frozen 0.027×). Cross-fit BL: 0.73× (frozen 0.32×; 1–2% bin 1.05×).
  - Loss lead fades on D = 20 (cross-fit 0.96 → 0.99–1.00 from ~600); it is held on the frozen landscape
    (0.58–0.78).
  - σ = 1e−5 with D = 20 is degenerate: noise-driven flattening runs away, y₁ = −4.9, every variant identical.
- (c) 256×128 Muon: top three bins s/w = 0.744–0.77 (ideal hop); below, s/w 10–25, with the clean part alone
  6–15.
  - Clean-s counterfactual: c = 0.87 / 1 vs 0.89 / 1 with the full s. The noise edge is not the cause, so the
    hypothesis is refuted.
  - s/w at ρ ≈ 60: 1.05 / 9.8 / 54 for 64×32 / 256×128 / 512×256. 64×32 shortens in every bin (c 0.72–0.85).
- (d) Fixed σ: max |Δ uphill| ≤ 0.022 (12 runs). h-fall ≡ σ-growth: |Δ uphill| ≤ 0.005 and B_noise/B within
  0.1% (6 pairs). B_noise/B ∝ σ² while a front exists.
  - Front against B_noise/B:
    - p = 1: 100% ≤ 3e−4, 50% 1.2e−3, 5% 0.02, 2% 0.07–0.3, rank 1 1.3–5.9, none ≥ 49.
    - p = 0.5: 100% ≤ 0.67, 2% 1.18, rank 1 2–3.2, none ≥ 4.7.
    - p = 0.25: 100% ≤ 1.2, none ≥ 2.
  - Recession: σ² × 2.2 moves the p = 1 fronts by one bin (5% → 2%, 5–10% → 5%); × 2.6 moves 50% → 10%
    (p = 1, σ = 1e−6). Fronts on the plateau hold (p ≤ 0.5; p = 1 σ = 4e−7).
  - The slow valley gives B_noise/B × 6–650 and recedes or collapses.
- Open checks for the real runs are listed in THEORY.md "What is open".
