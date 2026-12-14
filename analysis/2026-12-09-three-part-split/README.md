# Three-part split of Muon's directions for cross-datacenter training: hop / descend / noise (stage 1)

2026-12-09. Login-node analysis of the gain-0 monitor log of 0.8B run **5566130** (`MUON_SPECTRAL=adapt:0:1`,
1,000 steps, GDP2; `analysis/2026-12-08-pingpong-scaling/RUNS.md`). No GPU and no Slurm jobs. WORKLOG.md was
not edited (another worker was editing it): the lead adds the row.

Files: `scripts/three_part.py` (all of 1–3, stdlib), `scripts/relay_toy.py` (scalar toy for the policies),
`scripts/traffic.py` (value-weighted traffic shares), `scripts/asym.py` (hop asymmetry per bin).
Data: `data/tables.md` (all tables of `three_part.py`), `data/steps_bins.csv` (per step and bin),
`data/blocks100_bins.csv`, `data/classes50.csv` (class per shape group × bin × 50 steps),
`data/class_shares50.csv`, `data/calibration50.csv`, `data/traffic50.md`, `data/asym100.md`, `data/relay_toy.md`.
To rerun (about 1 s):

```
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon
python3.11 -I scripts/three_part.py --adapt-dir $R/logs/spectral_adapt \
  --log ../../logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log \
  --rho ../2026-12-07-muon-grad-video/data/rank/rank_summary.csv --out data
python3.11 -I scripts/traffic.py > data/traffic50.md; python3.11 -I scripts/asym.py > data/asym100.md
python3.11 -I scripts/relay_toy.py > data/relay_toy.md
```

## 1. The idea and my own reading of it

The idea splits each matrix's singular directions (those of the Nesterov momentum N) into (1) directions that hop
around their optimum ("close to optimal"), (2) r large directions that drive the loss down, and (3) noise.
(1) would reuse the previous gradient or step instead of transmitting, (2) would be transmitted, (3) ignored.

What I expected before looking at the data:

- **A clean hop does no net work.** Over one step the loss changes by −lr·(s0 + s1)/2 along a direction
  (s0, s1 are the slopes ⟨g, update part⟩ before and after; exact for a quadratic). A symmetric hop has
  s1 = −s0, so it neither gains nor loses. What it costs is a *level*: it sits h·d²/8 above the line
  minimum (d = lr·|update part|), which in measured units is **S = lr·|a|/4** per direction (a = end slope).
- **Freezing a hop at an endpoint releases nothing.** It stays at h·d²/8. Only stopping at the midpoint
  (one half step, then 0) releases S. That is the "shortening" result of `REPORT_PINGPONG.md` §4.
- **Reusing in a relay loop adds delay.** In a period-2 hop the next step has the opposite sign. The
  previous gradient or step has the wrong sign, so a stale one pushes the direction further beyond the
  optimum. The delay enlarges the limit cycle, and the loss held in it grows with the square of its
  amplitude.
- **The net descent is the hop's asymmetry.** It is the drift of the hop's centre: (s0 + s1)/(s0 − s1)
  of the slope scale. If most directions hop, then the hopping directions also do most of the remaining
  work, and "near optimum" and "drives the loss" are the same set, not separate parts.
- **"Noise" must be judged from the start slope.** A step along batch noise (s0 ≈ 0) also ends uphill
  (s1 ≈ −h·d·|u| < 0), so the end slope alone cannot tell noise from a hop. The start slope can, but the
  monitor measures it in sample (biased).
- **Traffic.** A direction of an m×n matrix sent in a basis both datacenters share (the previous step's
  directions) costs max(m, n) values, so the saving is the value share of the classes not sent. Both
  datacenters can agree on the classes at almost no cost: the per-bin slope sums are linear in the
  gradient, so an all-reduce of 8 floats per matrix gives them exactly.

## 2. Derivation of the estimates

Row t of `adapt_r*.csv` holds after(t) = Σ_i ⟨g_t, P_i(O_{t−1})⟩ (out of sample) and
before_in(t) = Σ_i ⟨g_t, P_i(O_t)⟩ (in sample: N_t contains g_t with weight 1 − μ² = 0.0975). Here O is
Muon's scaled update, the weights move by −lr_t·O_t, and g is the gradient of J = lm + 0.1·mtp
(`mtp_loss_scaling_factor` default 0.1). The loss decrease of step t along a bin is:

- **W_in** = lr_t·(before_in(t) + after(t+1))/2: the trapezoid with the in-sample start slope (biased upward);
- **W_cf** = lr_t·(ρ_b(t)·before_in(t) + after(t+1))/2, where ρ_b = cross-fit / in-sample start slope, measured
  offline on the 2026-12-07 traces (windows 60 / 450 / 1,000, interpolated linearly; per bin 0.99 → 0.88 for
  rank 1 and 0.43 → 0.055 for the bottom half);
- **W_end** = lr_t·after(t+1): the end slope alone.

Corrections applied:

- **Clipping.** The gradient was clipped to norm 1.0 up to step 186, so the slopes are multiplied by the
  logged pre-clip norm.
- **Learning rate.** The rate used by iteration t is the one printed at t−1. This is uncertain by one
  step, which matters by ≤ 1% after step 100.
- **Duplicate ranks.** Ranks 4–7 are byte-identical copies of ranks 0–3 (the other datacenter), so they
  are not counted twice.

## 3. Results

### 3.1 First-order work against the measured decrease (sums over 100 steps, loss units; `data/tables.md`)

| steps | measured ΔJ (smoothed) | Σ W_cf | Σ W_in | Σ W_end | W_cf / measured | store S at block end |
|---|---:|---:|---:|---:|---:|---:|
| 1–100 | 5.88 | 3.99 | 5.24 | +1.37 | 0.68 | 0.018 |
| 101–200 | 2.64 | 2.05 | 4.71 | −9.39 | 0.78 | 0.034 |
| 401–500 | 0.32 | 0.50 | 5.83 | −10.30 | 1.54 | 0.024 |
| 701–800 | 0.091 | 0.28 | 4.30 | −4.34 | 3.08 | 0.009 |
| 901–999 | 0.052 | 0.02 | 3.81 | −3.35 | 0.38 | 0.009 |

- **The whole step ends uphill from step ~100 on.** Σ W_end < 0: the end slope summed over all bins is
  negative in every block. The decrease is the small difference between a large positive start slope
  and a large negative end slope.
- **In-sample bias.** W_in exceeds the measured decrease 18× at step 500 and 70× at step 1,000. The
  in-sample excess, about 0.04–0.05 per step, is the step fitting its own batch's noise. It inflates the
  low ranks most (ρ = 0.055 for the bottom half at step 1,000). With W_in the bottom half seems to do
  25–27% of the work and rank 1 only 2–4% (after step 300). With the cross-fit correction the bottom half does 14–23%
  and rank 1 12–33% (steps 1–900).
- **Size of the net work.** Even W_cf misses by ×0.4–3. Matching the measured decrease needs the start
  slope rescaled by only κ = 0.92–1.03, because the net work is 2–9% of the hop's slope scale in the top
  10% and 11–25% in the bottom half (`data/asym100.md`, step 400–800). The estimate does not see the
  Adam-trained parameters (embeddings, output, norms) or the decoupled weight decay.

### 3.2 Classes per (shape group, bin, 50 steps)

Thresholds:

- **hop:** uphill share ≥ 0.9 and Σ after < 0;
- **desc:** after > 0 on ≥ 80% of the steps;
- **noise:** |Σ after| / Σ |after| < 0.2;
- **over / weak:** the rest, with Σ after < 0 (over) or > 0 (weak).

Shares of directions, of values (each direction weighted by max(m, n), which is the traffic), and of
the first-order work. For the work share, W_cf comes first, then W_in, then the calibrated value with
κ chosen so that the Muon matrices give f = 1 or f = 0.5 of the measured decrease.

| steps | hop: dirs / values | hop: work W_cf / W_in / κ(f=1) / κ(f=0.5) | desc: dirs, work | noise: dirs, work | over: dirs, work (W_cf) |
|---|---:|---:|---:|---:|---:|
| 151–200 | 12% / 18% | 42% / 36% / 39% / 7% | 3%, 0% | 12%, 4% | 73%, 54% |
| 201–250 | 26% / 37% | 60% / 55% / 51% / 19% | 5%, 0% | 0%, 0% | 70%, 39% |
| 451–500 | 58% / 66% | 81% / 83% / 72% / 48% | 0 | 0 | 42%, 19% |
| 951–999 | 51% / 63% | n/a (net ≈ 0) / 80% / 56% / 15% | 0 | 0 | 49%, — |

- **The hop class is the top ranks.** At steps 451–500 it covers 100% of bins rank 1 … 10–25%, 87% of
  25–50% and 21% of 50–100%. At steps 951–999 it covers the top 10% fully, 93% of 10–25%, 62% of 25–50%
  and 21% of the bottom half (`data/classes50.csv`).
- **There is no descending class after step ~150.** Fewer than 5% of directions qualify, with 0% of the
  work. Every bin's step ends beyond its line minimum.
- **There is almost no noise class after step 200** (≤ 5% of directions, none after step 400). Even the
  bottom half has a coherent negative end slope (78–84% uphill at steps 500–1,000). Its cross-fit start
  slope is larger than its end slope (ρ·B / |A| ≈ 1.25 here at steps 901–1,000, 1.3 on the earlier run),
  so it hops with more net descent; it is not a pure noise step.
- **The work split is not determined by this instrument.** Rescaling the start slope by κ = 0.85–1.03
  (f = 0.5 to 1) moves the hop class's share between ~0% and 80%. What is robust: the hop class does at least about half of the
  work at step 500 under any of the variants with f ≥ 0.5. At step 1,000 the share is anywhere from 15%
  to 80%.

### 3.3 Policies in a scalar relay toy (Muon along one direction = sign of the Nesterov EMA momentum, μ = 0.95; `data/relay_toy.md`)

Excess loss in units of the symmetric-hop store h·d²/8. The values are ranges over noise 0.1–0.2 (uphill
0.81–0.96) and drift 0–0.03·d per step.

| policy | excess / store | vs Muon |
|---|---:|---:|
| Muon (fresh gradient every step) | 1.3–2.1 | — |
| reuse the previous gradient every other step | 6.6–10.4 | **+5 to +9 S** |
| one-step-stale gradient on every step | 20–26 | **+18 to +24 S** |
| sign-flip predictor (−g_{t−1}) every other step | 4–17, diverges with drift ≥ 0.03 | unstable |
| skip every other step (no send, no step, momentum unchanged) | 1.4–2.1 | **≈ 0** |
| half step | 0.5–0.8 | −0.8 to −1.4 S (the release) |
| freeze for good | 1.0 without drift; grows as lag² with drift | stall |

## 4. Predicted effect of the three-part scheme (numbers from §3, step ~500 / ~1,000)

The hop store is S_H = 0.025 at step 500 and 0.008 at step 1,000 (sum lr·|a|/4 over the hop class). The
releasable loss measured on the earlier run at step 1,000 was 0.074, about 8.5× this model's total, so
the S-based numbers are lower bounds.

| what is done to which class | loss effect (first order + store) | values sent |
|---|---|---:|
| **(1) hop: reuse** the previous gradient every other step | **+0.12 to +0.22** at step 500 and +0.04 to +0.07 at step 1,000, a lasting level (+5–9 S_H); on every step +0.5 / +0.16; the sign-flip variant is unstable | −33% (every other step) / −63–66% |
| **(1) hop: freeze** while classified hop | brief gain ≤ S_H … ~8 S_H (0.02–0.2) only if frozen at the midpoint; then **loses 50–80% of the progress per step**: at step 500 about 0.0014–0.0022 per step, so 0.1–0.2 behind after 100 steps. With reclassification the frozen directions rebuild their slope and return, so it ends up as a skip schedule | −63–66% while frozen |
| (1) hop: **skip every other step** (no send, no step, no reuse) | ≈ 0 in the toy while the centre drifts by < d/2 per step (measured drift 2–9% of the scale) | **−32%** |
| (2) desc: transmit | an empty class after step ~150 | — |
| (3) noise: drop | ≤ 5% of directions after step 200 and none after step 400 by the end-slope criterion. By rank instead, the October run "Muon on the top 1/4 of directions only" was +0.20 at step 500 (`HANDOVER.md`), so the bottom directions are not free | — |

**Answer to "what happens to the loss trace".**

- **Reuse** (the literal proposal) lifts the trace at once by roughly 0.1–0.2 at step 500. The trace
  stays above the baseline because the stale step drives the relay hop wider.
- **Freeze** dips by at most a few hundredths. It then flattens and falls behind, because the hopping
  directions are the ones doing most of the remaining descent.
- **Drop** finds almost no noise class to drop after step 200.
- **Recommendation.** The data support a weaker, safe version: send the hop class only every K-th step
  and never reuse it. This saves about a third of the cross-datacenter values at K = 2 and costs about
  nothing to first order. A half step on the hop class adds the known release of 0.03–0.05
  (`REPORT_PINGPONG.md`), a gain that fades over about 1,000 steps.

## 5. Caveats

- **ρ comes from another run.** The cross-fit ratio is from the 2026-12-07 trace run (same model and
  batch, half-batch directions), interpolated between three windows. The per-class work depends on it to
  better than 5%, so the work shares in §3.2 are ranges, not measurements. The end-slope quantities (the
  classes, the stores S, the uphill shares) are out of sample and robust.
- **Only the Muon matrices are measured.** The Adam-trained parameters and weight decay are not seen,
  so the Muon matrices' share f of the measured decrease is unknown.
- **The classes are per bin, not per direction.** Each bin sums up to 6,144 directions; within a hop
  bin up to 10% of the directions may still descend.
- **The store model assumes independent 1-D quadratics.** The measured releasable loss is about 8–10×
  larger. The toy is 1-D with an external drift, while in the model the directions are recomputed every
  step and the drift is not external. The toy's Muon hop is less clean (uphill 0.81–0.96) than the
  measured top bins (≥ 0.99).
- **The early phase differs.** Before step ~150 nothing hops and the gradient is clipped, so the scheme
  is moot there: everything is "desc" in steps 1–50.

## 6. Stage 2: in-loop design (patch set `muon-spectral`)

A subclass `SplitAdapter(SpectralStepAdapter)`, mode `MUON_SPECTRAL=split:<policy>:<K>`:

- **Classification.** Per part and bin, the class comes from the adapter's existing EMA of after
  (num, den), plus an EMA of the uphill share: hop if uphill ≥ 0.9 and num < 0. The decision uses only
  shared information, namely the previous step's directions and the 8 per-bin slope sums, which are
  linear in the gradient and therefore exact after an all-reduce of 8 floats per matrix.
- **New hook before the momentum update.** On the steps where the hop class is not sent, the gradient's
  part along the hop bins' directions of N_{t−1} (`st["vecs"]`, already kept for scoring) is replaced
  before the momentum update: by 0 for `freeze`/`skip`, or by the previous step's part for `reuse`.
- **Step factor.** The hop bins also get step factor 0 on those steps, using the existing per-bin
  factor, but in N_{t−1}'s basis.
- **Policies.** `transmit` (must be bit-identical to Muon: unit test), `skip:K`, `reuse:K`, `freeze`.
- **Traffic.** The values are counted, not sent. The real cross-datacenter coding of U_T^T·G is a later
  step on top of the Dion codec.
- **Instrument fix, needed to resolve the work split.** Add the online cross-fit start slope: direction
  from the local momentum N^A, slope from the other datacenter's gradient g^B = 2g − g^A (each
  datacenter has both). This costs one extra eigh per measured part and no communication.

**Runs** (0.8B, continuing from 5566130's step-500 checkpoint to 1,000 with the same data order; the
baseline is 5566130's steps 501–1,000, at about 2.5 node-h per run):

- `skip:2`
- `reuse:2` (the literal proposal; expected +0.1–0.2)
- `freeze`
- `skip:2` plus a half step on the hop class

That is about 10 node-h, plus a debug smoke of steps 501–508 (~0.3 node-h). Running from scratch to
1,000 instead would cost about 5 node-h per run.
