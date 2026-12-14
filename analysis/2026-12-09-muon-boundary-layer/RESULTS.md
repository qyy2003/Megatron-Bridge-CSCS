# Results: boundary-layer Muon on 0.8B (5574628 `bl:1`, 5574629 `bl:0.5`, baseline 5566130), 2026-12-09

This is a login-node analysis of the job logs and the per-step monitor logs; no new jobs were run. The design is
in `README.md` and the log is WORKLOG §18. Three runs are compared: 5574628 `bl:1`, 5574629 `bl:0.5` and the Muon
baseline 5566130 (the gain-0 monitor, numerically plain Muon). All three use the same command, data order, seed
and validation set. As a run-to-run noise reference I use 5553596: plain Muon with the same data (its losses are
identical up to step 2). Its validation set differs (train_iters 2,000), so only its training loss is used.

## Short answer

- **Loss (Q1).**
  - BL pulls ahead from step ~75, when the controller first shortens the rank-1 directions.
  - The lead is largest at steps 250–275: −0.080 (k = 1) and −0.090 (k = 0.5) in the 25-step moving mean,
    about 10 steps ahead in steps 301–400.
  - Between steps 300 and 700 the lead shrinks in loss but holds at 4–10 steps for k = 1, because the curve
    flattens.
  - After step 700 it is gone for k = 1: −0.0005 ± 0.0003 at 901–1,000, within run-to-run noise.
  - k = 0.5 is behind from step ~650 and ends +0.0031 ± 0.0003 (about 7 steps).
- **Controller (Q2).** BL acts only on the top ~2% of ranks.
  - In the bins from 2–5% down, the out-of-sample secant almost always reads curvature ≤ 0, so f = 1 and BL
    is plain Muon on about 98% of the directions.
  - In the rank-1 bin, 72% → 98% of directions are shortened, to f ≈ 0.13–0.28.
  - In the 1% bin, 46% → 61% (at step ~550) → 36% are shortened, to f ≈ 0.36–0.40.
  - H·lr, the layer's threshold scale, peaks at steps 200–400 and halves by step 500: from steps 301–400 to
    401–500, H falls 2.2× while LR rises 1.3×.
- **Chattering (Q3) did not drop.**
  - In the shortened bins the uphill share is 1.00, as in Muon, and after/before is −0.89 against −0.85.
  - `abs_after` per direction is 1.2–2.1× Muon's, and the start slopes are 1.2–2× Muon's as well.
  - The net end slope is 1.2–1.5× more negative overall.
  - In the bins BL leaves alone, `abs_after` is within ±10–20% of Muon's.
- **Interpretation (Q4).** Removing the hop cost does not explain the warmup gain:
  - the hops in the shortened bins stay intact;
  - the hop store released there is 0.002–0.006, against a lead of 0.04–0.08;
  - the lead follows H·lr, not LR itself.

  The loss of the advantage fits the three-part finding: the shortened top directions still hop with the same
  after/before ratio, so they do f× of their descent and keep 1.4–2× larger slopes. k = 0.5 shortens more and
  loses more. Details and confounds are in §4.
- **Node-hours (Q5): 10.22 actual** (worst case 12.75).

Files:
- `scripts/loss_paired.py` → `data/loss_steps.csv`, `data/loss_blocks{50,100}.csv`, `data/loss_tables.md`
- `scripts/controller.py` → `data/ctrl_steps_bins.csv` (per step and bin, summed over shape groups),
  `data/ctrl_blocks{50,100}_bins.csv`, `data/ctrl_blocks100_kinds.csv`, `data/ctrl_tables.md`
- `scripts/hop_store.py` → `data/hop_store.md`

Each script runs in a few seconds with stdlib Python 3.11. Run from this folder:

```
L=../../logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec
python3.11 -I scripts/loss_paired.py --log muon:$L-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log \
  --log bl1:$L-spec-bl1-gdp2-max1000-ppmon-5574628.log --log bl0.5:$L-spec-bl0.5-gdp2-max1000-ppmon-5574629.log \
  --log muon2:$L-gradstat-gdp2-max2000-5553596.log --base muon --ref bl0.5:bl1 --out data > data/loss_tables.md
python3.11 -I scripts/controller.py --run muon:$R-adapt0x1-gdp2-max1000-ppmon/logs/spectral_adapt \
  --run bl1:$R-bl1-gdp2-max1000-ppmon/logs/spectral_adapt --run bl0.5:$R-bl0.5-gdp2-max1000-ppmon/logs/spectral_adapt \
  --base muon --lr-csv data/loss_steps.csv --out data > data/ctrl_tables.md
python3.11 -I scripts/hop_store.py --steps data/ctrl_steps_bins.csv --lr data/loss_steps.csv --base muon > data/hop_store.md
```

The monitor files of ranks 4–7 (the second mock datacenter) are bit-identical to those of ranks 0–3 (checked
with `cmp`), so only ranks 0–3 are read and every matrix counts once.

## 1. Training loss, paired against 5566130

In the tables, d = loss(run) − loss(5566130) at the same step, averaged over a block. The ± is the standard error
inflated for the block's lag-1 autocorrelation (AR1); the naive standard error is in the CSV. "Steps ahead" is
d divided by the ordinary least-squares (OLS) slope of the baseline's loss over the block, so a positive value
means the run is ahead. The column muon2 − muon (5553596 − 5566130) is the noise reference.

**100-step blocks** (steps ahead in brackets):

| steps | LR at end | bl:1 − Muon | bl:0.5 − Muon | muon2 − muon (noise) | bl:0.5 − bl:1 |
|---|---:|---:|---:|---:|---:|
| 1–100 | 6.0e-5 | −0.0039 ± 0.0050 | −0.0081 ± 0.0092 | +0.0002 ± 0.0002 | −0.0042 ± 0.0034 |
| 101–200 | 1.2e-4 | −0.0423 ± 0.0027 (2.0) | −0.0499 ± 0.0032 (2.4) | +0.0004 ± 0.0005 | −0.0076 ± 0.0015 |
| 201–300 | 1.8e-4 | −0.0669 ± 0.0075 (6.3) | −0.0752 ± 0.0061 (7.1) | −0.0026 ± 0.0009 | −0.0082 ± 0.0011 |
| 301–400 | 2.4e-4 | −0.0521 ± 0.0052 (9.9) | −0.0534 ± 0.0049 (10.1) | +0.0001 ± 0.0007 | −0.0013 ± 0.0011 |
| 401–500 | 3.0e-4 | −0.0176 ± 0.0041 (6.1) | −0.0198 ± 0.0019 (6.9) | −0.0009 ± 0.0005 | −0.0022 ± 0.0021 |
| 501–600 | 3.0e-4 | −0.0093 ± 0.0009 (4.8) | −0.0060 ± 0.0013 (3.1) | −0.0000 ± 0.0005 | +0.0032 ± 0.0010 |
| 601–700 | 3.0e-4 | −0.0045 ± 0.0006 (3.7) | −0.0002 ± 0.0005 (0.2) | −0.0007 ± 0.0004 | +0.0043 ± 0.0006 |
| 701–800 | 3.0e-4 | −0.0013 ± 0.0003 (1.6) | +0.0022 ± 0.0003 (−2.6) | −0.0000 ± 0.0002 | +0.0035 ± 0.0004 |
| 801–900 | 3.0e-4 | −0.0008 ± 0.0002 (1.2) | +0.0027 ± 0.0004 (−4.1) | −0.0006 ± 0.0002 | +0.0035 ± 0.0004 |
| 901–1000 | 3.0e-4 | −0.0005 ± 0.0003 (1.1) | +0.0031 ± 0.0003 (−7.2) | −0.0002 ± 0.0002 | +0.0035 ± 0.0003 |

**50-step blocks:**

| steps | LR at end | bl:1 − Muon | bl:0.5 − Muon | noise |
|---|---:|---:|---:|---:|
| 1–50 | 3.0e-5 | −0.0001 ± 0.0001 | −0.0001 ± 0.0001 | −0.0000 ± 0.0001 |
| 51–100 | 6.0e-5 | −0.0077 ± 0.0090 | −0.0161 ± 0.0150 | +0.0004 ± 0.0003 |
| 101–150 | 9.0e-5 | −0.0473 ± 0.0018 | −0.0580 ± 0.0008 | +0.0004 ± 0.0005 |
| 151–200 | 1.2e-4 | −0.0372 ± 0.0032 | −0.0417 ± 0.0025 | +0.0004 ± 0.0010 |
| 201–250 | 1.5e-4 | −0.0559 ± 0.0100 | −0.0641 ± 0.0081 | −0.0027 ± 0.0015 |
| 251–300 | 1.8e-4 | **−0.0780 ± 0.0013** | **−0.0862 ± 0.0013** | −0.0024 ± 0.0009 |
| 301–350 | 2.1e-4 | −0.0629 ± 0.0043 | −0.0645 ± 0.0033 | +0.0005 ± 0.0008 |
| 351–400 | 2.4e-4 | −0.0414 ± 0.0016 | −0.0423 ± 0.0017 | −0.0002 ± 0.0012 |
| 401–450 | 2.7e-4 | −0.0259 ± 0.0029 | −0.0238 ± 0.0021 | −0.0014 ± 0.0009 |
| 451–500 | 3.0e-4 | −0.0093 ± 0.0007 | −0.0157 ± 0.0015 | −0.0003 ± 0.0006 |
| 501–550 | 3.0e-4 | −0.0111 ± 0.0010 | −0.0094 ± 0.0010 | −0.0002 ± 0.0008 |
| 551–600 | 3.0e-4 | −0.0075 ± 0.0009 | −0.0026 ± 0.0011 | +0.0002 ± 0.0005 |
| 601–650 | 3.0e-4 | −0.0055 ± 0.0009 | −0.0010 ± 0.0006 | −0.0004 ± 0.0005 |
| 651–700 | 3.0e-4 | −0.0035 ± 0.0005 | +0.0005 ± 0.0007 | −0.0010 ± 0.0005 |
| 701–750 | 3.0e-4 | −0.0017 ± 0.0004 | +0.0018 ± 0.0004 | −0.0002 ± 0.0003 |
| 751–800 | 3.0e-4 | −0.0010 ± 0.0004 | +0.0025 ± 0.0005 | +0.0002 ± 0.0002 |
| 801–850 | 3.0e-4 | −0.0010 ± 0.0002 | +0.0026 ± 0.0005 | −0.0004 ± 0.0003 |
| 851–900 | 3.0e-4 | −0.0006 ± 0.0003 | +0.0027 ± 0.0006 | −0.0008 ± 0.0003 |
| 901–950 | 3.0e-4 | −0.0003 ± 0.0004 | +0.0030 ± 0.0004 | −0.0001 ± 0.0003 |
| 951–1000 | 3.0e-4 | −0.0006 ± 0.0004 | +0.0032 ± 0.0004 | −0.0003 ± 0.0002 |

**Milestones of the 25-step centred moving mean of d** (the step at which d first or last crosses each
threshold):

| pair | first < −0.005 | first < −0.01 | peak | last < −0.01 | last < −0.005 | last < −0.002 |
|---|---:|---:|---:|---:|---:|---:|
| bl:1 − Muon | 80 | 84 | 249 (−0.0797) | 553 | 636 | 719 |
| bl:0.5 − Muon | 72 | 76 | 276 (−0.0895) | 522 | 559 | 604 |
| noise | – | – | 252 (−0.0043) | – | – | 384 |

**First step with a different loss.** bl:1 differs from Muon from step 4 and bl:0.5 from step 3; the noise pair
also differs from step 3. The smoke test 5574627 (30 steps) ended at 11.5694, against 11.5692 for its reference
5565994.

**Validation:**

| | 500 | 1,000 |
|---|---:|---:|
| Muon 5566130 | 2.9114 | 2.4311 |
| bl:1 5574628 | 2.8961 (−0.0153) | 2.4313 (+0.0002) |
| bl:0.5 5574629 | 2.8956 (−0.0158) | 2.4338 (+0.0027) |

**Step time.** The median time per iteration (steps 11–1,000) is 8.02 s for bl:1 and 7.95 s for bl:0.5, against
8.05 s for the gain-0 monitor and 7.66 s for plain Muon (5553596). BL costs no more than the monitor.

## 2. What the controller did (k = 1; k = 0.5 in `data/ctrl_tables.md`)

The rank bins are: rank 1, to 1%, 1–2%, 2–5%; bins from 5–10% down are 0.00 everywhere. Column meanings:

- **f<1**: share of directions shortened.
- **f | f<1**: mean step factor of the shortened directions.
- **H>0**: share of parts with a curvature estimate. Without one, f = 1.
- **H·lr**: mean H_b × the block's mean LR. f < 1 when σ/o < H·lr/(kκ), so a larger H·lr means a wider layer.

| steps | mean LR | f<1: rank 1 / 1% / 1–2% / 2–5% | f \| f<1: rank 1 / 1% / 1–2% | H>0: rank 1 / 1% / 1–2% / 2–5% / 50–100% | H·lr: rank 1 / 1% / 1–2% |
|---|---:|---|---|---|---|
| 1–100 | 3.0e-5 | 0.09 / 0.00 / 0 / 0 | 0.44 / 0.69 / – | 0.39 / 0.37 / 0.46 / 0.51 / 0.63 | 8.5e-4 / 1.3e-5 / 8.8e-6 |
| 101–200 | 9.0e-5 | 0.72 / 0.46 / 0.11 / 0.01 | 0.23 / 0.37 / 0.44 | 0.81 / 0.66 / 0.19 / 0.05 / 0.08 | 1.5e-2 / 6.1e-4 / 1.3e-4 |
| 201–300 | 1.5e-4 | 0.82 / 0.53 / 0.12 / 0.04 | 0.28 / 0.37 / 0.38 | 0.87 / 0.70 / 0.20 / 0.05 / 0.01 | 1.7e-2 / 7.7e-4 / 2.4e-4 |
| 301–400 | 2.1e-4 | 0.90 / 0.57 / 0.17 / 0.05 | 0.27 / 0.36 / 0.39 | 0.94 / 0.77 / 0.27 / 0.07 / 0.01 | 1.5e-2 / 8.6e-4 / 2.7e-4 |
| 401–500 | 2.7e-4 | 0.91 / 0.56 / 0.15 / 0.02 | 0.26 / 0.39 / 0.41 | 0.95 / 0.80 / 0.24 / 0.04 / 0.00 | 8.8e-3 / 5.0e-4 / 1.9e-4 |
| 501–600 | 3.0e-4 | 0.95 / 0.61 / 0.09 / 0.00 | 0.19 / 0.37 / 0.47 | 0.97 / 0.78 / 0.16 / 0.00 / 0.01 | 7.4e-3 / 4.0e-4 / 1.2e-4 |
| 701–800 | 3.0e-4 | 0.98 / 0.47 / 0.02 / 0.00 | 0.15 / 0.38 / 0.56 | 0.98 / 0.65 / 0.05 / 0.00 / 0.01 | 6.7e-3 / 2.9e-4 / 1.2e-4 |
| 901–1000 | 3.0e-4 | 0.98 / 0.36 / 0.01 / 0.00 | 0.13 / 0.40 / 0.60 | 0.99 / 0.61 / 0.04 / 0.00 / 0.02 | 1.1e-2 / 2.3e-4 / 8.4e-5 |

- **Onset (50-step blocks).** In steps 51–100, 18% of the rank-1 directions are shortened, to f = 0.44, and
  nothing else is. In steps 101–150 the rank-1 bin reaches 70% (f = 0.22) and the 1% bin 34% (f = 0.38). The
  loss lead starts at step 72–80 and reaches −0.047 in steps 101–150, so it begins together with the rank-1
  shortening.
- **Where H > 0.** The block-pooled raw secant (OLS) is positive only in the rank-1 bin and, from step 100, the
  1% bin. It is negative from 1–2% down in every block, for example −0.06, −0.035 and −0.014 for 1–2%, 2–5% and 5–10% at steps
  401–500. These are the curvature-coupling and rotation effects warned about in README limit 1. BL therefore
  never reaches the bulk, where f = 1 is the fallback.
- **Mean f over all directions** is ≥ 0.986 per kind of matrix at all times; the minimum is MLP fc1 at steps
  301–400 and attention K at 401–500.
- **H against LR.** H falls during warmup: in the rank-1 bin 170 → 32 (steps 101–200 → 401–500), and in the 1%
  bin 6.7 → 1.8 → 0.76 (at step 1,000). From steps 301–400 to 401–500 alone, H falls 2.2× in both bins while LR
  rises 1.3×. As a result H·lr peaks at steps 200–400 and is about halved by step 500, while LR is still rising. At constant LR it keeps falling in the 1% and 1–2% bins. The shortened share follows
  this: it rises with LR up to step ~400–550, then falls in the 1% bin (0.61 → 0.36) and the 1–2% bin
  (0.17 → 0.01). Only the rank-1 bin keeps rising, to 0.98.
- **k = 0.5** shortens more: in the 1% bin 0.74 at steps 401–500 and 0.49 at the end, to f = 0.29–0.36; in the
  rank-1 bin f = 0.11–0.22. Its H is about 1.3× lower than for k = 1.

**Share of directions shortened per kind of matrix, top three bins (rank 1 to 2%), k = 1:**

| kind | 101–200 | 301–400 | 501–600 | 701–800 | 901–1000 |
|---|---:|---:|---:|---:|---:|
| MLP fc1 | 0.61 | 0.70 | 0.52 | 0.28 | 0.24 |
| MLP fc2 | 0.43 | 0.50 | 0.48 | 0.38 | 0.27 |
| attn K | 0.22 | 0.72 | 0.74 | 0.60 | 0.56 |
| attn V | 0.18 | 0.26 | 0.76 | 0.76 | 0.69 |
| attn Q | 0.01 | 0.22 | 0.27 | 0.18 | 0.17 |
| attn gate | 0.10 | 0.19 | 0.19 | 0.20 | 0.21 |
| GDN in_proj | 0.22 | 0.29 | 0.24 | 0.13 | 0.08 |
| GDN out / attn proj / eh_proj | 0.11 | 0.16 | 0.22 | 0.22 | 0.18 |

The MLP matrices are shortened most during warmup. Attention K and V take over from step ~400 and stay
shortened.

## 3. Chattering against 5566130 at the same steps

The monitor scores the slope after the step along Muon's *unshortened* update o_i. The figures are therefore
comparable between runs. Under BL the step itself was f × o_i, though.

Each cell gives Muon / bl:1 / bl:0.5. The columns are:
- **|a|/dir**: `abs_after` per scored direction.
- **a/b**: Σ after(s) / Σ before_in(s − 1). −1 is a symmetric hop.

| steps | \|a\|/dir rank 1 | \|a\|/dir 1% | \|a\|/dir 1–2% | \|a\|/dir 10–25% | \|a\|/dir 50–100% | uphill 1% | uphill 50–100% | a/b rank 1 | a/b 1% | a/b 50–100% |
|---|---|---|---|---|---|---|---|---|---|---|
| 101–200 | 2.12 / 2.49 / 2.49 | 0.274 / 0.270 / 0.260 | 0.090 / 0.088 / 0.086 | 4.1e-3 / 3.5e-3 / 3.3e-3 | 5.2e-4 / 4.5e-4 / 4.3e-4 | 0.94 / 0.94 / 0.94 | 0.37 / 0.36 / 0.36 | −0.80 / −0.85 / −0.85 | −0.80 / −0.80 / −0.80 | −0.07 / −0.06 / −0.06 |
| 301–400 | 0.99 / 1.93 / 2.06 | 0.124 / 0.182 / 0.194 | 0.051 / 0.066 / 0.069 | 3.5e-3 / 3.9e-3 / 4.0e-3 | 4.4e-4 / 4.7e-4 / 4.7e-4 | 1.00 / 1.00 / 1.00 | 0.76 / 0.77 / 0.78 | −0.83 / −0.89 / −0.89 | −0.83 / −0.85 / −0.85 | −0.14 / −0.15 / −0.14 |
| 501–600 | 0.47 / 0.81 / 0.94 | 0.057 / 0.080 / 0.092 | 0.021 / 0.026 / 0.030 | 1.4e-3 / 1.5e-3 / 1.7e-3 | 1.8e-4 / 1.8e-4 / 1.9e-4 | 1.00 / 1.00 / 1.00 | 0.83 / 0.82 / 0.82 | −0.85 / −0.89 / −0.89 | −0.79 / −0.80 / −0.80 | −0.10 / −0.09 / −0.10 |
| 901–1000 | 0.29 / 0.58 / 0.61 | 0.026 / 0.038 / 0.041 | 7.7e-3 / 9.4e-3 / 9.8e-3 | 5.3e-4 / 5.6e-4 / 5.7e-4 | 7.6e-5 / 7.6e-5 / 7.6e-5 | 1.00 / 1.00 / 1.00 | 0.77 / 0.76 / 0.75 | −0.87 / −0.89 / −0.90 | −0.70 / −0.71 / −0.71 | −0.05 / −0.05 / −0.05 |

**`abs_after` per direction, BL / Muon (bl:1 / bl:0.5):**

| steps | rank 1 | 1% | 1–2% | 2–5% | 10–25% | 50–100% |
|---|---|---|---|---|---|---|
| 101–200 | 1.17 / 1.17 | 0.98 / 0.95 | 0.97 / 0.95 | 0.93 / 0.89 | 0.86 / 0.82 | 0.86 / 0.82 |
| 301–400 | 1.95 / 2.08 | 1.47 / 1.56 | 1.29 / 1.35 | 1.21 / 1.26 | 1.12 / 1.14 | 1.07 / 1.06 |
| 501–600 | 1.72 / 2.01 | 1.41 / 1.63 | 1.26 / 1.43 | 1.14 / 1.28 | 1.06 / 1.16 | 1.02 / 1.08 |
| 901–1000 | 1.98 / 2.09 | 1.46 / 1.57 | 1.22 / 1.27 | 1.12 / 1.15 | 1.06 / 1.08 | 0.99 / 1.00 |

**Net end slope, Σ after per step over all bins and groups (Muon / bl:1 / bl:0.5):**

| steps | Muon | bl:1 | bl:0.5 |
|---|---:|---:|---:|
| 1–100 | +599 | +601 | +605 |
| 101–200 | −938 | −938 | −912 |
| 201–300 | −846 | −1,020 | −998 |
| 301–400 | −577 | −815 | −856 |
| 501–600 | −251 | −333 | −380 |
| 901–1000 | −113 | −166 | −174 |

- **Shortened bins.** The uphill share is unchanged at 1.00 in the top bins. after/before is slightly *more*
  negative (rank 1: −0.89 against −0.85). `abs_after` per direction is 1.2–2.1× Muon's from step 300 on, and
  more so for k = 0.5.
- **Start slopes** (in-sample `before_in` per direction, `data/hop_store.md`) are also 1.2–2× Muon's in the top
  three bins: 1.82 / 1.48 / 1.33 at steps 401–500, and 1.93 / 1.43 / 1.21 at the end. The shortened directions
  carry larger slopes, and the end slope scales with them. **The hop is not removed: it moves less, from a
  steeper slope.**
- **Bulk.** In steps 101–200, `abs_after` in the bins BL leaves alone is 0.82–0.97× Muon's; after step 300 it is
  1.0–1.2× Muon's. This is the indirect effect of a different trajectory, since f = 1 in those bins.
- **The noisy isotropic unit-test toy does not carry over.** That toy predicted `abs_after` 2.7–5.5× *lower* for
  k = 1. In the toy H was positive and exact in every bin; here it is positive only in the top bins, and there
  the hop does not shrink with the step.

## 4. Interpretation (Q4) and confounds

**Is the warmup gain explained by removing the hop cost while LR rises? Mostly no.**

1. **No hops are removed.** BL changes only the top ~2% of ranks, and in those bins the hop stays: uphill 1.00,
   a/b about −0.89, |a| up to 2× Muon's.
2. **The hop store released is too small.** The store S = lr·f·|a|/4 that shortening released in the top three
   bins is 0.002–0.006 per step (`data/hop_store.md`: 0.015 → 0.010 at steps 101–200, 0.018 → 0.015 at 201–300).
   The lead there was 0.04–0.08. The store is a lower bound: the three-part campaign measured a releasable loss
   8.5× larger than S. Scaled by 8.5×, the release would be 0.02–0.05: the size of the lead only if the whole
   factor applied to these bins. In the bulk bins S is unchanged or higher under BL (0.0135 → 0.0153 at
   301–400), so the total store is lower by only 0.006 / 0.004 / 0.000 at steps 101–200 / 201–300 / 301–400.
3. **The timing follows H·lr, not LR.** The lead starts together with the rank-1 shortening (step ~75). It peaks
   in loss at step ~250–275 and in steps ahead at 301–400 (~10 steps), when H·lr peaks. It is already shrinking
   at 401–500 (6 steps) while LR is still rising.

What the gain looks like instead: a 3–7× smaller step on the largest-σ directions (rank 1 and the top 1%)
during the steep phase of the loss, which falls from 9.6 to 3.7 over steps 50–300. That amounts to a lower
learning rate for the top directions early in training. Without an ablation it cannot be told apart from simply
scaling those directions' step by a fixed factor in early warmup. Such an ablation would be a fixed f on the top
1% only, with no curvature estimate.

**Is the advantage lost because the controller shortens steps that the hops used for descent? This is
consistent with the data.**

- The three-part split found that after step ~150 the hopping directions carry the remaining descent through the
  hop's asymmetry: first-order descent per direction is ∝ d·(s0 + s1).
- Under BL the shortened directions keep a/b ≈ −0.89, so per unit of start slope their descent is about
  f × (1 − 0.89)/(1 − 0.85) ≈ 0.7·f ≈ 0.1–0.3 of Muon's.
- Their start slopes are 1.4–2× higher, so descent is left in them.
- k = 0.5 shortens more (1% bin 0.49 against 0.36 shortened at the end, smaller f). It loses its lead about 100
  steps earlier (last < −0.005 at step 559 against 636) and ends 0.003 behind (about 7 steps), while k = 1 ends
  level. bl:0.5 − bl:1 = +0.0035 ± 0.0004 in every 100-step block from step 600 on.
- The ordering by k matches the hypothesis. Its strength rests on one seed per k.

**Confounds:**

- **One seed per arm, with the same data order.** The noise reference 5553596 − 5566130 gives 100-step block
  means within ±0.0026 (largest at 201–300, −0.0026 ± 0.0009) and within ±0.0007 after step 600. The peak lead
  (0.04–0.08) and k = 0.5's final +0.0031 are clearly outside that. k = 1's final −0.0005 ± 0.0003 is inside.
  The reference pair never separated by more than 0.004, though. Two runs that were 0.08 apart may have a larger
  decorrelated noise floor, which this reference cannot measure.
- **Loss gaps during a steep phase are partly time shifts.** In steps, k = 1 stays 4–10 steps ahead from step 200
  to 700. The "vanishing" in loss between 300 and 600 is mostly the curve flattening. The real loss of the lead
  happens between 600 and 800, from 4 steps to about 1.
- **Only two validation points,** each from 16 iterations. At step 1,000 the k = 0.5 gap (+0.0027) agrees with its
  training loss.
- **Different directions are measured.** The monitor scores each run's own momentum directions. At the same step
  these are different direction sets, so per-bin ratios compare trajectories, not one set of directions.
- **The controller does not work as designed in the bulk.** The out-of-sample secant is negative below the top
  ~2%, so this run tests a top-rank damper, not the boundary layer of the README. A working bulk H could behave
  differently.
- **The hop store S** assumes f is independent of |a| within a bin, and it is a lower bound (see point 2 above).
- **No LR decay phase.** LR is constant after step 500. Under decay the hop amplitude shrinks by itself, and the
  BL effect there is untested.

## 5. Node-hours (sacct)

| Job | What | Nodes | Elapsed | Node-hours |
|---|---|---:|---:|---:|
| 5574626 | unit tests (debug) | 1 | 0:02:18 | 0.04 |
| 5574627 | smoke `bl:1`, 30 steps (debug) | 2 | 0:10:53 | 0.36 |
| 5574628 | `bl:1`, 1,000 steps | 2 | 2:28:13 | 4.94 |
| 5574629 | `bl:0.5`, 1,000 steps | 2 | 2:26:14 | 4.87 |
| | **total** (worst case 12.75) | | | **10.22** |

All four jobs ended COMPLETED.
