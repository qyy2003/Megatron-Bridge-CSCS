# Brief E (P9): benches on existing data (2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief E". Login node only (stdlib `python3.11 -B`, CSVs of a
few MB, < 6 s per script); no job, 0 node-h. WORKLOG §37. Desk values: WORKLOG §33, row "Desk checks for the paper".

| item | script | output |
|---|---|---|
| 1 rate law | `scripts/gauss_rate.py` (Gaussian rate of a dithered uniform quantizer), `scripts/rate_law.py` | `data/e1_tables.md`, `data/e1_kind_bin.csv`, `data/e1_replay_r0_bins.csv` |
| 2 noise through the polar factor | `scripts/polar_noise.py` | `data/e2_tables.md`, `data/e2_polar_noise.csv` |
| 3 profiles per kind and over training | `scripts/profiles_kind.py` | `data/e3_tables.md`, `data/e3_profiles.csv` |

Commands (from this folder):

```
python3.11 -B scripts/gauss_rate.py
python3.11 -B scripts/rate_law.py --acct /capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB1.4ef-gdp2-max1000-acctsmoke-from500/logs/xdc_codec --replay ../2026-12-22-codec-two-clock/data/raw --out data
python3.11 -B scripts/polar_noise.py --bench ../2026-12-09-xdc-gradient-codec/data/raw --out data
python3.11 -B scripts/profiles_kind.py --bench ../2026-12-09-xdc-gradient-codec/data/raw --trace ../2026-12-14-signal-consistency/data/trace_bins.csv --out data
```

Rank bins everywhere: rank 1, to 1 %, 1–2, 2–5, 5–10, 10–25, 25–50, 50–100 % of min(m, n).

## 1. Rate law

**Question.** At the noise cap the step is √12 × the bin's noise, so step / rms = √(12 × noise share) and the rate of
a dithered uniform quantizer should depend on the noise share alone. Does the measured rate per rank bin and matrix
kind follow the Gaussian prediction, marginal and conditional on the dither?

**Method.** `gauss_rate.py`: x ~ N(0, 1), step s, subtractive dither u ~ U(−½, ½) known to both sides,
q = round(x/s + u); P(q = k | u) = Φ(s(k + ½ − u)) − Φ(s(k − ½ − u)); marginal H(q), conditional H(q | u), and
H(q | 16 phase buckets of u) (the in-loop estimator). Checks: the desk point s = 2.27 gives **1.309 / 1.122 bits**
(desk 1.31 / 1.12); a fine step (s = 0.05) gives h(N(0,1)) − log₂ s to 3 decimals. The 16-bucket conditional is
within 0.001 bits of the exact one at every s used here.

**What the replay CSVs hold, and what they lack.** `analysis/2026-12-22-codec-two-clock/data/raw`
(`twoclock_steps_dA1_w*_p*.csv`, config R0 = B 1.414 + EF) hold per step and rank bin the bits as counted (entropy +
16 bits per used symbol + side), the values and the values in capped bins. They hold **no per-bin energy of the coded
coefficients, no noise estimate and no step**, and no conditional entropy; `twoclock_kinds_*` has no per-bin columns
at all. So the Gaussian prediction cannot be computed from the replay, per bin or per kind. It can from the in-loop
accounting CSV of brief B3, which records exactly these fields: the B:1.4 + EF smoke **5708393** (501–515 from
5598743's step 500; rows at steps 502 / 507 / 512, both datacenters, per kind × bin: values, marginal entropy term,
16-bucket conditional entropy term, sig2 = energy of the coded coefficients, ν²n, capped values, step²n). That smoke is
brief B's (WORKLOG §35/§36); only read here. Its lm loss differs from 5598743 by up to 6e-4 (brief B's own caveat),
which does not touch these codec statistics. The prediction is made per CSV row (kind × bin × step × datacenter,
pooled over the kind's parts, the finest unit stored) at the row's own step / rms = √(step²n / sig2), then
value-weighted.

**Table 1a: per rank bin, all kinds** (in-loop B:1.4 + EF, steps 502–512; bits per value, entropy terms without tables)

| bin | values | noise share | cap share | step / rms | marginal meas. | Gaussian | meas. − G. | conditional meas. | Gaussian | meas. − G. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.0012 | 0.013 | 0.995 | 0.39 | 2.096 | 3.201 | −1.105 | 1.980 | 3.186 | −1.205 |
| to 1 % | 0.0107 | 0.062 | 1.000 | 0.86 | 1.758 | 2.381 | −0.623 | 1.649 | 2.339 | −0.690 |
| 1–2 % | 0.0119 | 0.117 | 1.000 | 1.19 | 1.669 | 1.941 | −0.272 | 1.552 | 1.864 | −0.312 |
| 2–5 % | 0.0367 | 0.169 | 1.000 | 1.43 | 1.595 | 1.742 | −0.147 | 1.471 | 1.641 | −0.170 |
| 5–10 % | 0.0593 | 0.229 | 1.000 | 1.66 | 1.516 | 1.585 | −0.069 | 1.382 | 1.460 | −0.078 |
| 10–25 % | 0.1725 | 0.276 | 1.000 | 1.82 | 1.458 | 1.497 | −0.038 | 1.314 | 1.354 | −0.040 |
| 25–50 % | 0.2641 | 0.315 | 1.000 | 1.94 | 1.405 | 1.433 | −0.028 | 1.249 | 1.276 | −0.028 |
| 50–100 % | 0.4436 | 0.345 | 0.984 | 2.03 | 1.358 | 1.386 | −0.029 | 1.191 | 1.219 | −0.028 |
| **all** | 1 | (0.054) | 0.993 | | **1.414** | **1.462** | −0.048 | **1.259** | **1.310** | −0.050 |

The noise share of "all" is weighted by energy (top bins); the Gaussian "all" is the value-weighted per-row prediction.
With s = √(12 × noise share) per row instead of the row's step the numbers change by ≤ 0.004 (the cap sets the step in
≥ 98 % of the values). Per kind (all bins; `data/e1_tables.md`): measured − Gaussian −0.03 to −0.09 marginal and
−0.03 to −0.10 conditional in every kind; per kind × bin (`data/e1_kind_bin.csv`) the bulk bins 25–100 % are within
−0.047 to +0.002 (marginal) and −0.042 to +0.003 (conditional) in every kind, the top 1 % −0.5 to −2.0 (marginal)
and −0.6 to −2.1 (conditional).

**Table 1b: R0 replay, bits per value as counted** (incl. tables and side; cap share by values in brackets; ss =
coded step ≥ 20; equals the two-clock summary S.5)

| window | rank 1 | to 1 % | 1–2 % | 2–5 % | 5–10 % | 10–25 % | 25–50 % | 50–100 % | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 450 ss | 2.279 (0.98) | 1.860 (0.99) | 1.741 | 1.657 | 1.574 | 1.506 | 1.442 | 1.382 (0.98) | 1.451 |
| 1000 ss | 1.845 (0.60) | 1.593 (0.95) | 1.527 | 1.495 | 1.464 | 1.435 | 1.398 | 1.374 (0.82) | 1.406 |

**Reading.**
- In the bulk (10–100 % of the ranks, 88 % of the values) the rate is the Gaussian rate at the bin's step / rms to
  0.03–0.04 bits, both marginal and conditional, in every kind. The rate law holds there. The small, uniform
  shortfall is the expected sign: at fixed variance the Gaussian has the largest entropy, and a bin pools directions of
  different variance.
- The top 2 % is not Gaussian, as the desk check already said: the prediction overshoots by 0.27 (1–2 %), 0.62 (to
  1 %) and 1.1 bits (rank 1). The overshoot grows with the spread of variances within a bin.
- Conditioning on the shared dither saves 0.13–0.17 bits in the bulk, measured and predicted alike (the Gaussian
  gap marginal − conditional is 0.14–0.17 there); whole model 1.414 → 1.259 measured, 1.462 → 1.310 predicted.

**What does not match the desk values.**
- The desk point is noise share 0.45 (step / rms 2.27). The coded bins here sit at **0.28–0.35** in the bulk
  (0.01–0.23 in the top 10 %): 0.45 is the noise share of one datacenter's raw gradient G_X in the 2026-12-09 bench (25–100 %
  at step 1002: 0.45–0.46), while sig2 here is the energy of the coefficients actually coded (gradient + error-feedback
  residual, in the codec's basis). At their own noise share the Gaussian gives 1.39–1.50 / 1.22–1.36, not 1.31 / 1.12.
- **"The replay measured 1.28–1.29" is not what the R0 replay CSVs give**: R0 counts 1.406 bits per value at window
  1000 and 1.451 at 450 (steady state), the in-loop smoke 1.414 (entropy) / 1.415 (counted). The numbers 1.28–1.30
  match the one-step bench of B **without** error feedback at steps 1002–1005 (α 1.414: 1.30, α 2.0: 1.28;
  `analysis/2026-12-15-codec-basis-predictor` README, Verification 1). I cannot check which source D.2 cites; the
  paper draft is not on this machine.
- Per bin × kind at windows 450 / 1000 the prediction cannot be made (fields missing, above); the in-loop rows are one
  short window (steps 502–512, right after a restart from 5598743's checkpoint), so the over-training change is not
  covered by item 1.

## 2. Noise through the polar factor

**Question.** For white noise of variance ν² per entry, the exact polar factor gives
E|δO|² = ν² [Σ_{i<j≤m} 4/(σ_i+σ_j)² + (n−m) Σ_i 1/σ_i²]. Split by rank bin, does it give the measured share of
d_noise² per bin, with and without the measured Newton-Schulz / polar ratio?

**Method.** The 2026-12-09 bench (5578136; `data/raw/bins_e<w>_p*.csv`, windows 104 / 494 / 1002, 4 eval steps,
122 parts) stores per part, step and bin: `g2_polar` = k² Σ_{(i,j) ∈ bin} w_ij / n_bin with w_ij = 2/(σ_i+σ_j)²
(i ≠ j ≤ m) and (n−m)/σ_i² (rectangle, in the bin of i), from N's singular values, which is the formula above split
by bin (coefficient (i, j) in the bin of min(i, j)); `g2_noise` = Newton-Schulz response to a white error of the bin's
own noise level; `noise2` = |G_X − G|² in the bin; `dn2` = measured d_noise². Pooled s2-weighted over parts and steps
as the bench summary. Columns: measured share = s2 g2_noise noise2 (the README's "share of d_noise²", NS gains at the
noise level); polar, own noise = s2 g2_polar noise2; polar, white = s2 g2_polar n_bin ν²_part, with ν²_part the part's
noise per coefficient, the same in every bin (the formula exactly as stated); "× ratio" multiplies by the bin's
median g2_noise / g2_polar (the README's NS/polar column, squared).

**Table 2: share of d_noise² per rank bin** (window 1002; 104 and 494 in `data/e2_tables.md`)

| bin | values | noise per value / part mean | NS/polar | measured | polar, own noise | × ratio | polar, white | × ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.0012 | 295 | 5.11 | 0.006 | 0.000 | 0.007 | 0.000 | 0.000 |
| to 1 % | 0.0107 | 14.1 | 2.43 | 0.033 | 0.007 | 0.039 | 0.000 | 0.001 |
| 1–2 % | 0.0119 | 4.20 | 2.17 | 0.028 | 0.007 | 0.031 | 0.000 | 0.002 |
| 2–5 % | 0.0367 | 2.15 | 1.84 | 0.063 | 0.022 | 0.072 | 0.002 | 0.008 |
| 5–10 % | 0.0593 | 1.18 | 1.54 | 0.076 | 0.035 | 0.079 | 0.005 | 0.016 |
| 10–25 % | 0.1725 | 0.64 | 1.28 | 0.173 | 0.108 | 0.172 | 0.031 | 0.071 |
| 25–50 % | 0.2641 | 0.35 | 1.10 | 0.230 | 0.193 | 0.227 | 0.117 | 0.194 |
| 50–100 % | 0.4436 | 0.20 | 0.78 | 0.391 | 0.629 | 0.372 | 0.845 | 0.708 |
| sum / measured d_noise² | | | | 1.46 | 1.42 | 1.47 | 8.21 | 6.00 |

Windows 104 / 494, 50–100 %: measured 0.293 / 0.381, polar own noise 0.646 / 0.644, × ratio 0.227 / 0.371, polar white
0.914 / 0.859; sums / d_noise²: NS 1.89 / 1.54, polar own 2.00 / 1.44, polar white 105 / 6.3.

**Reading.**
- **The batch noise is not white in the basis.** Per coefficient it is 108–295 × the part's mean in the rank-1 bin,
  14–17 × in the top 1 %, and 0.20–0.35 × in the bottom half. With white noise of the part's mean level the formula
  puts 84–91 % of E|δO|² in the 50–100 % bin and overshoots the measured d_noise² 6–105 times. As stated (white ν²),
  the formula does not describe the measured per-bin shares.
- With each bin's measured noise level, the exact-polar first order gives the right total (1.4–2.0 × d_noise², as the
  Newton-Schulz gains: 1.5–1.9; the bench's linearity caveat), but it still puts 63–65 % in the 50–100 % bin against
  29–39 % measured, and too little in the top 10 % (0.07 against 0.21 at 1002).
- Multiplying by the measured NS/polar ratio per bin recovers the measured shares within 0.07 (largest at window
  104: 50–100 % 0.227 vs 0.293, 25–50 % 0.231 vs 0.203; at 494 / 1002 within 0.02). The difference between the exact polar factor and Muon's update is
  that ratio: Newton-Schulz responds 0.6–0.8 × as much in the bottom half and 2–13 × as much in the top 2 %.

**What does not match.** The share depends on the noise model far more than on the formula: white noise (the desk
statement) and the measured per-bin noise give 0.85 against 0.63 in the bottom half, and the measured NS share is 0.39.
The formula is exact to first order for the polar factor; what it misses is (a) the noise's concentration in the top
bins and (b) Newton-Schulz's departure from the polar factor. Both must enter any paper statement that uses it.

## 3. Profiles per kind and over training

**Question.** Do the three profiles of figure 1 (energy, persistence, sensitivity per rank bin) hold per matrix kind
and at windows 104, 494, 1,002 and 1,900?

**Data and definitions** (the paper draft is not on this machine, so "figure 1" is taken as the three quantities of
the brief's D1 text, on their existing sources): energy = share of one datacenter's gradient energy |G_X|² per bin
of the codec basis (bench, `GX2`); persistence = share of the bin's signal still there with the same sign 9–12 steps
later (`persist10`, traces of `analysis/2026-12-14-signal-consistency` §5, basis N_{t−1}); sensitivity = relative gain
(|dO|/|O|)/(|dG|/|G|) of a noise-level white error confined to the bin, through Newton-Schulz (bench, median). Bench
windows 104 / 494 / 1002 are paired with the trace windows 84–107 / 450–497 / 1000–1047. Kinds: bench names mapped
to the trace groups (QKV parts #0–#3 = q, gate, k, v, assumed from the trace script's labels; the value counts agree);
the MTP layer's matrices and `eh_proj` pooled as mtp. Whole-model rows reproduce the 2026-12-09 README (energy
rank 1 .74/.72/.76, gains 0.69/0.42/0.31 and 13.8/3.78/3.01) and §5 (persistence 50–100 % 0.39/0.24/0.66/0.79).

**Missing.** No bench exists at 1,900: energy in the codec basis and sensitivity are missing there; the traces give
persistence and the signal energy along the rank-1 directions (`sig_share`, another basis and definition; in
`data/e3_tables.md`) at 1,900–1,947.

**Table 3: head (rank 1 + to 1 %) against bulk (50–100 %)** (full per-bin tables: `data/e3_tables.md`)

| kind | energy head / bulk (104, 494, 1002) | persistence head / bulk (84–107, 450–497, 1000–1047, 1900–1947) | gain head / bulk (104, 494, 1002) |
|---|---|---|---|
| all | .91/.011, .87/.013, .87/.019 | .06/.39, .01/.24, .02/.66, .02/.79 | 0.69/13.8, 0.42/3.78, 0.31/3.01 |
| attn_q | .96/.000, .90/.003, .95/.003 | −.06/.87, −.00/.02, .03/.20, .02/.35 | 1.09/24.8, 0.50/10.3, 0.35/5.81 |
| attn_gate | .96/.001, .89/.006, .94/.005 | .00/.52, −.00/.01, .02/.51, .02/.65 | 0.80/17.9, 0.36/4.59, 0.24/2.83 |
| attn_k | .75/.000, .83/.003, .85/.008 | −.04/.72, −.01/.08, .01/.23, .01/.32 | 1.47/24.9, 0.84/12.1, 0.68/5.29 |
| attn_v | .98/.000, .97/.000, .98/.001 | −.00/.47, .00/**−.15**, .01/.19, .01/.32 | 1.42/35.0, 1.04/20.4, 0.64/15.2 |
| attn_proj | .99/.000, .94/.002, .94/.004 | .00/.63, .01/.04, .02/.42, .03/.55 | 1.03/26.0, 0.59/9.36, 0.42/5.39 |
| gdn_in | .93/.010, .88/.013, .90/.011 | .01/.52, .01/.32, .05/.61, .05/.74 | 0.63/19.3, 0.32/4.19, 0.23/4.71 |
| gdn_out | .77/.042, .86/.012, .88/.017 | .00/.22, .02/.31, .01/.58, .03/.69 | 0.75/13.2, 0.51/3.08, 0.38/2.33 |
| fc1 | .88/.011, .72/.032, .72/.043 | .00/.49, .01/.19, .03/.63, .04/.77 | 0.59/13.1, 0.32/2.82, 0.19/2.04 |
| fc2 | .90/.008, .86/.024, .75/.056 | .00/.27, .00/.43, .02/.96, .02/**1.10** | 0.68/12.6, 0.41/2.58, 0.31/1.48 |
| mtp | 1.00/.000, .89/.005, .87/.013 | **1.06/1.29**, −.01/.68, .00/.95, .01/.91 | 0.09/8.84, 0.63/8.49, 0.49/5.83 |

**Reading.** In every kind and window the head holds 72–100 % of the energy and the bulk 0–6 %, the bulk's gain is
4.8–98 × the head's (smallest fc2 at 1002: 1.48 / 0.31; largest mtp at 104), and except attn_v at 450–497 the bulk persists
more than the head. The anti-alignment holds per kind. Over training the energy contrast stays, the gain contrast
shrinks (whole model bulk/head 20 → 9 → 10) and the bulk's persistence rises from 450–497 on (0.24 → 0.66 → 0.79).

**What does not match.**
- **attn_v at 450–497: bulk persistence −0.15** (head 0.00): the one cell where the persistence leg fails. The other
  attention parts are near zero at that window too (q 0.02, gate 0.01, k 0.08, proj 0.04), against 0.19–0.43 for the
  MLP and GDN kinds; the whole-model 0.24 at 450–497 is carried by gdn_in / gdn_out / fc2 / mtp.
- **Persistence above 1** (fc2 1,900–1,947: 1.10; mtp 84–107: head 1.06, bulk 1.29): X_k / S_0 > 1 means the same-sign
  energy 9–12 steps later exceeds the bin's estimated signal energy at t. It can, if the signal grows within the
  window or S_0 is underestimated (S_0 = signal energy after subtracting the noise estimate); I have not checked which.
  The mtp head at 84–107 (1.06) also breaks "head does not persist" there.
- mtp at 104: gain head 0.09 (all other kinds 0.6–1.5) and energy head 0.997; the MTP layer is early in its own
  onset then (§27: MTP sustained flip at 161–184).
