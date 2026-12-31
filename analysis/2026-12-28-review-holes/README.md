# Review holes (brief G of the paper programme, 2026-12-28)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief G: closing the holes an outside review found".
The work is done by external Opus workers (relay logs under `/users/yqin/opus-logs/`); the lead checks their
hand-backs and keeps this index and the WORKLOG. Watchdog for the brief G jobs: pid 280553 on daint-ln003,
`/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-28-review-holes/` (`watchdog.jobs`, `watchdog.log`); its
`gapstop=<x>` rule compares with the seed-0 control 5566130 only, so it is used for seed-0 runs over 501–1,000.

Status (2026-12-28 14:55): round 1 is fully submitted. Finished: G0, G1.2 / G1.3 (delays on exact gradients, three
seeds), G2.1 (`SB` and `S` on two more seeds), G3.1 (band noise from step 2,000), the `S` parts of G2.2 and G3.3.
Queued: `SB` to 3,000, the delay and `SB` runs from step 2,000, the late-by-2 screens, the per-band runs. Round 2: the
two 9B runs and the two learning-rate controls are queued; the code worker is on G4, the lag terms for G0, and `SB`
with two clocks. The external Opus account was out of usage from 11:00 to 14:20, which stopped five workers; they were
resumed at 14:50, at most three at a time. G6 and G5b (stage 0) wait for a free worker.

| Worker | Parts | Record | State |
|---|---|---|---|
| code | stage 1: merge of `SB`, scheme `X` (exact-gradient frame), per-band CSV. Stage 2: G1.2–G1.4, G2.1 / G2.2 (`SB`), G3.2, G3.3 (`SB`), G2.3 runs. Stage 3: G4, lag terms for G0, G2.5 | `G_code.md`, `scripts/launch_g_code.sh`, `scripts/g2_perband.py` | stages 1 and 2 done (source `src-24fb4ec5fecd`); stage 3 handed back 20:06: G4 (basis every K) and the lag terms tested and their runs queued (5740092, 5740093; 5740094, 5740095); `SB` with two clocks tested (5740101); its smoke 5740116 passes the checks but the gap reaches +0.09 by step 515 and rises; run 5740329 queued with `gapstop=0.20`. Snapshots `src-37a3a73a2a1b` (A + B), `src-942d6857c5a9` (C) |
| runs without code change | G2.1 `S` on seeds (5733791, 5733792); G2.2 `S` to 2,000 (5733851); G3.1 (5733818, 5733820, 5733821, 5733822); G3.3 `S` (5733849, 5733850). **G1.5 exists already**: 5709457 | `G_runs_nocode.md`, `scripts/launch_g.sh` | done; all nine runs COMPLETED |
| G0 | the early dip | `G0_dip.md`, `data/g0_*`, `scripts/g0_*`, `scripts/launch_g0.sh` | **done 10:49** |
| round-1 tables | gaps per 100 steps, slopes, validation gaps, verdicts for the finished runs | `G_round1.md`, `scripts/g_round1.py`, `data/g1r_*` | done 15:06; rerun the script when the queued runs finish |
| from scratch | G5a controls at 1.5e-4 and 6e-4 (5735456, 5735457); G5c `SB` + EF and B:1.4 + EF from step 1 (5735929, 5735930); smokes 5734154, 5735461 passed. Later in the same session: four runs from each control's step 500 | `G5_scratch.md`, `scripts/launch_g5.sh` | handed back 16:16; four runs queued (cluster full, starts expected 12-29) |
| 9B | G2.4 `SB` + EF and `S` + EF, lean: memory smoke 5734146 passed (16.68 / 11.88 GiB left, 34.4 s/step); runs 5735471, 5735472 queued | `G2_9b.md`, `scripts/launch_g9b.sh` | done (runs queued) |
| AdamW | G6 stage 0: **scheme N cannot run on the AdamW path; the port is 1.5–2 days, over the brief's one-day line, so the noise runs stop**; 5709399 has no step-500 checkpoint. Rate controls 5735941 (6e-4), 5735942 (1.5e-4) queued; smoke 5736702 passed | `G6_adamw.md`, `scripts/launch_g6.sh` | handed back 19:45 |
| plain Transformer | G5b stage 0: **feasible with overrides only** (0.8B recipe + 10 `model.*` overrides: 24 layers of softmax attention, 619 M parameters, 96 Muon matrices); smoke 5735591 passed; control 5736051 queued. Later in the same session: four runs from its step 500 | `G5b_plain.md`, `scripts/launch_g5b.sh` | handed back 16:29 |

## Results

### G0 The early dip (done)

Full record: `G0_dip.md`. Mean paired gap over 501–600 against 5566130, with the change of each measure over 502–600:

| Run | Dip (gap 501–600) | \|G\|² against control | cos(G, M) change | Uphill share change in the top bins |
|---|---|---|---|---|
| B:1.4 + EF 5598743 | −0.0069 | −7.5% | +0.007 | within 0.002 |
| E:1.89 + EF 5690625 | −0.0110 | −12.8% | +0.021 | within 0.002 |
| `S` + EF 5707572 | +0.0010 (no dip) | −36% | +0.70 | −0.27 to −0.67 |
| `SB` + EF 5726057 | −0.0078 | −66% | +0.33 | −0.05 to −0.07 |
| top-1% removal 5708349 (measures from rerun 5733819) | −0.0267 | −79% | +0.47 | no monitor |

- The expectation "the dip is larger where \|G\|² falls more" holds for B < E < removal and fails for `S` and `SB`.
- B and E do not disturb the hop's shape; they lower its size. The paper's sentence "an error in the head disturbs the
  hop" does not describe them.
- `S` has no dip at all, so "every codec run starts below the control" is wrong for `S`.
- Not measured: lag-1 / lag-2 of the four codec runs (launch.sh refuses the recorder together with a codec). The
  momentum cosine from the codec CSV stands in. The lags need a code change.

### Round 1, finished runs (2026-12-28 15:06; full tables, slopes, validation gaps and verdicts in `G_round1.md`)

Paired train-loss gap against each run's own control, mean over the last 100 steps; gap exactly 0 at the first step
and skipped / nan 0 in every run.

| Part | Run | Seed 0 | Seed 4321 | Seed 8765 |
|---|---|---|---|---|
| G1 | top 5% one step late, exact gradients (5734157, 5734159, 5734161) | +0.0502 | +0.0496 | +0.0497 |
| G1 | other 95% one step late (5734158, 5734160, 5734162) | +0.0024 | +0.0019 | +0.0019 |
| G1 | ratio | 21 | 26 | 26 |
| G2.1 | `SB` + EF (5726057, 5734163, 5734164) | −0.0000 | +0.0008 | +0.0010 |
| G2.1 | `S` + EF (5707572, 5733791, 5733792) | +0.0073 | +0.0086 | +0.0088 |
| G2.1 | `SB` − `S` | −0.0073 | −0.0078 | −0.0078 |

| G3 (from step 2,000, gap over 2,401–2,500) | Under decay | Constant rate |
|---|---|---|
| `N:T:0.05` (5733818 / 5733821) | +0.0016 | +0.0023 |
| `N:L:0.05` (5733820 / 5733822) | +0.0068 | +0.0103 |
| L / T | 4.3 | 4.5 |
| `S` + EF (5733849 / 5733850) | +0.0054, level | +0.0018, falling |

- G1 expectation holds on all three seeds (bulk late level near +0.002, head late above +0.04, ratio ≥ 8).
  `nesthead:0.05` (5709457) ends at +0.0010.
- G2.1 expectation holds (`SB` − `S` ≤ −0.005 on both new seeds).
- G3: L / T stays above 3 under decay (one seed; the T gap is two resolution units, so the ratio is pinned to about
  2.5–9). The fall of `S` at constant rate is one gradient spike at step 2,415 (grad norm 3.51 against 0.065); before
  it that run is level at +0.0027 to +0.0031. Unexplained: `S` under decay still ends 0.0027 above `S` at constant
  rate before the spike, at equal bits and relative error.
- G2.2 `S` 1,001 → 2,000 (5733851): +0.0107 over 1,001–1,100, +0.0084 over 1,901–2,000.

### G1.4 screens and G2.3 per-band error (2026-12-28 19:50; `G_round1.md`, "Answer, second batch")

- **Two steps of delay (501–600, seed 0, 100 steps):** head late by 2 +0.1444 (by 1: +0.0750); bulk late by 2 +0.1003
  (by 1: +0.0043). The head / bulk ratio is 1.3–1.6 at two steps against 11–31 at one, so "the bulk can be late" holds
  for one step of delay only. The screens do not show the level after step 600.
- **Per-band error of N (steps 551–600):** `SB` improves on `S` in the bulk (bottom half 0.98 against 1.72) but not
  at the top (rank 1: 0.95 against 0.90; B: 0.12). Totals `S` 0.90, `SB` 0.86, B 0.25. So `SB`'s better loss does not
  come from a better head.

### G3.2 and G3.3, runs from step 2,000 (12-29; jobs 5735458-5735464; detail in `G_round1.md`, third batch)

Checks on all six runs (tables worker; I confirmed the gaps with `st2.py`, also for the `S` pair): first-step gap exactly 0, skipped / nan 0, mismatch rows 0 of 12,400, tracebacks 0, key count 0, learning rate equal to the control's at every step. e_A (message against exact gradient) is 0 on the X runs; e_G is not 0 there because it compares the applied gradient, whose late part is one step old, with the current one.

**G3.2, head late against bulk late (exact gradients, from step 2,000). The expectation "head/bulk goes to 1 as lag-1 goes to 0" fails.**

| steps | lag-1 / lag-2, decay | head | bulk | ratio | lag-1, constant | head | bulk | ratio |
|---|---|---|---|---|---|---|---|---|
| 2001-2100 | -0.790 / +0.695 | +0.0348 | +0.0031 | 11.1 | -0.816 | +0.0389 | +0.0029 | 13.4 |
| 2101-2200 | -0.707 / +0.614 | +0.0235 | +0.0030 | 7.9 | -0.815 | +0.0349 | +0.0030 | 11.7 |
| 2201-2300 | -0.532 / +0.425 | +0.0162 | +0.0023 | 6.9 | -0.817 | +0.0317 | +0.0026 | 12.0 |
| 2301-2400 | -0.233 / +0.122 | +0.0107 | +0.0016 | 6.8 | -0.822 | +0.0305 | +0.0024 | 12.8 |
| 2401-2500 | -0.009 / -0.016 | +0.0075 | +0.0009 | 8.4 | -0.822 | +0.0291 | +0.0022 | 13.4 |

Under decay both costs fall with the rate (head by a factor 4.6, bulk by 3.4), and the ratio settles near 7-8 while lag-1 and lag-2 reach 0. The last two bulk gaps are one or two units of the 0.0008 resolution; shifting both gaps by 0.0008 against the ratio still leaves about 4. Validation gap at 2,500 (decay / constant): head +0.0068 / +0.0270, bulk +0.0007 / +0.0017. At constant rate the ratio from step 2,000 (12-13) is about half the one from step 500 (21-26).

**G3.3, `SB` against `S` from step 2,000. `SB` < `S` (true from step 500 on three seeds, -0.0074 to -0.0077) does not hold.**

| steps | `SB` decay | `S` decay | `SB`-`S` | `SB` const | `S` const | `SB`-`S` |
|---|---|---|---|---|---|---|
| 2001-2100 | +0.0053 | +0.0038 | +0.0014 | +0.0047 | +0.0030 | +0.0018 |
| 2101-2200 | +0.0068 | +0.0049 | +0.0020 | +0.0059 | +0.0031 | +0.0028 |
| 2201-2300 | +0.0061 | +0.0054 | +0.0008 | +0.0048 | +0.0029 | +0.0019 |
| 2301-2400 | +0.0046 | +0.0054 | -0.0008 | +0.0038 | +0.0027 | +0.0011 |
| 2401-2500 | +0.0034 | +0.0054 | -0.0020 | +0.0040 | +0.0018 | +0.0022 (the `S` run has its spike at 2,415) |

Single runs; the resolution is the seed spread, 0.0010-0.0015 for `SB` / `S`. At constant rate three of four clean windows are above it; under decay only the +0.0020 and the -0.0020 window are. Validation gap at 2,500 (decay / constant): `SB` +0.0031 / +0.0030, `S` +0.0054 / +0.0019. Bits per value 1.000 / 1.001.

Unexplained: (1) the head/bulk ratio stopping near 7 under decay with lag-1 at 0, and being half as large from step 2,000 as from step 500; (2) `SB` losing its advantage over `S` from step 2,000, with the sign turning during the decay run; (3) `S` costing more under decay than at constant rate (round 1), which `SB` does not show (its two schedules differ by at most 0.0013 per window).

### G4 (basis every K steps) and G0 lag terms (12-29; jobs 5740092-5740095)

Checks on the four runs (tables worker; gaps confirmed against my `st2.py` values): exact at 501, skipped / nan 0, mismatch rows 0, tracebacks 0, key count 0.

**G4, `SB` + EF with the basis rebuilt every K state updates (501-1,000, pair 5566130; K = 1 is 5726057). The expectation "K = 10 within 0.001 of K = 1" fails.**

| steps | K=1 | K=10 | K=50 | K10-K1 | K50-K1 | e_G K1 / K10 / K50 |
|---|---|---|---|---|---|---|
| 501-600 | -0.0078 | -0.0018 | -0.0017 | +0.0059 | +0.0061 | 0.988 / 0.976 / 0.999 |
| 601-700 | -0.0062 | -0.0005 | -0.0005 | +0.0057 | +0.0057 | 0.942 / 0.914 / 0.936 |
| 701-800 | -0.0028 | +0.0020 | +0.0012 | +0.0048 | +0.0039 | 0.924 / 0.902 / 0.910 |
| 801-900 | -0.0013 | +0.0032 | +0.0017 | +0.0045 | +0.0030 | 0.925 / 0.903 / 0.900 |
| 901-1000 | -0.0000 | +0.0041 | +0.0022 | +0.0041 | +0.0023 | 0.926 / 0.902 / 0.897 |

Validation gap at 1,000: -0.0006 / +0.0044 / +0.0013. Slope over the last 200 steps: +0.0011 / +0.0008 / +0.0005 per 100 steps. Bits 1.000 for all. Codec time per step 1.32 / 0.50 / 0.46 s (a rebuild costs about 0.8 s). The offset to K = 1 is set in the first 40 steps (gap per 20 steps over 501-560: K1 -0.0023 / -0.0095 / -0.0099, K10 +0.0001 / -0.0022 / -0.0033, K50 +0.0002 / -0.0015 / -0.0049); afterwards the three rise at similar rates and the offset shrinks. A kept basis does not raise the codec error (e_G is lower with K > 1) and leaves |G|^2 over the control's unchanged (0.34 / 0.35 / 0.34). K10 - K50 (0.0019 at the end) is at the `SB` seed spread. Reading (mine, not measured): what K > 1 loses is mostly the early dip of `SB`, not added error; no per-band CSV or lag terms were recorded on these runs, so where the difference sits is open.

**G0, lag terms of the codec runs (reruns 5740094 B, 5740095 `SB`, against the control's recorder rerun 5733817; G is the exact gradient at the run's own weights).**

| steps | control lag-1 / lag-2 | B gap | B lag-1 / lag-2 | B \|G\|^2/ctl | `SB` gap | `SB` lag-1 / lag-2 | `SB` \|G\|^2/ctl |
|---|---|---|---|---|---|---|---|
| 503-600 | -0.782 / +0.591 | -0.0069 | -0.778 / +0.585 | 0.92 | -0.0077 | -0.041 / -0.016 | 0.34 |
| 601-700 | -0.776 / +0.619 | -0.0040 | -0.771 / +0.600 | 0.98 | -0.0063 | -0.249 / -0.031 | 0.44 |

B keeps the control's oscillation (lag-1 within 0.03 in every 20-step block) with |G|^2 8% lower; under `SB` the lag-1 anticorrelation is nearly gone (+0.43 at 503-520, then -0.11 to -0.30 per block) and |G|^2 is 0.27-0.48 of the control's. The two reach a similar dip with opposite oscillation behaviour, so the dip is not tied to the lag-1 anticorrelation. Not shown: the cause (two runs, one seed), the lags of the decoded gradient, `S` and E.

### G5a, learning-rate controls 1.5e-4 / 3e-4 / 6e-4 (12-29; jobs 5735456, 5735457; detail in `G5_scratch.md`)

Checks on 5735456 / 5735457 (from-scratch worker; my loss gaps reproduce to the digit): 1,000 steps, skipped / nan 0, tracebacks 0, key count 0; learning rate exactly half / double 5566130's at steps 1-500 and within 1e-6 after (the unchanged minimum rate); losses at steps 1 and 2 equal to 5566130's; checkpoints 500 and 1,000 complete; recorder files 1-1,000.

| steps | 1.5e-4 | 3e-4 | 6e-4 | 1.5e-4 - 3e-4 | 6e-4 - 3e-4 |
|---|---|---|---|---|---|
| train 1-100 | 10.7325 | 9.8955 | 9.0071 | +0.8370 | -0.8885 |
| train 401-500 | 3.3525 | 3.0266 | 2.8313 | +0.3260 | -0.1953 |
| train 901-1000 | 2.5588 | 2.4305 | 2.3692 | +0.1283 | -0.0613 |
| validation at 500 | 3.1885 | 2.9114 | 2.7539 | +0.2771 | -0.1575 |
| validation at 1,000 | 2.5531 | 2.4311 | 2.3727 | +0.1220 | -0.0584 |

The doubled rate is ahead of 3e-4 in all ten windows and in validation (seed differences at 3e-4: at most 0.012 per window before step 500, 0.005 after, 0.004 in validation); the lead shrinks by a factor of about 0.85 per 100 steps. No 6e-4 run goes past step 1,000, so whether 3e-4 overtakes later is open.

| | 1.5e-4 | 3e-4 (seeds 4321; 8765) | 6e-4 |
|---|---|---|---|
| flip step (first step from 21 on with lag-1 < 0; brief A2 definition) | 81 | 57 (55; 57) | 39 |
| summed learning rate up to the flip | 9.96e-4 | 9.92e-4 (9.2e-4 to 1.03e-3) | 9.36e-4 |
| learning rate at the flip | 2.4e-5 | 3.4e-5 | 4.7e-5 |
| lm loss at the flip | 8.90 | 9.11 | 9.53 |
| lag-1 / lag-2, 101-200 | -0.793 / +0.767 | -0.743 / +0.655 | -0.759 / +0.500 |
| lag-1 / lag-2, 901-1,000 | -0.823 / +0.712 | -0.796 / +0.680 | -0.819 / +0.705 |
| front at 100 / 200 / 300 / 400 / 500 / 600 | none / none / 10% / 25% / 25% / 50% | rank 1 / 10% / 25% / 50% / 50% / 50% | 2% / 25% / 50% / 50% / 50% / 50% |

The expectation "the flip comes later at 1.5e-4" holds (81 against 57; 39 at 6e-4). The flip step goes as rate^(-1/2), that is, it comes at the same summed learning rate (about 1e-3) at all three rates, not at the same rate or loss level (I checked the three sums against the linear warm-up: 9.9e-4, 9.9e-4, 9.3e-4). Reading, not tested: with Muon the summed rate is the distance the weights have moved. From step 600 the fronts are equal and the lag values over 501-1,000 lie in the 3e-4 seed range. The top-1% energy share cannot be read from the monitor or the recorder files; short pass-through runs with the per-band accounting are being submitted for it (delegated 12-29 12:55).

### G5a top-1% share and G5c from step 1 (12-29; detail in `G5_scratch.md`)

**Top-1% energy share per rate (pass-through runs: X + EF, nothing late, `XDC_CODEC_BINS_EVERY=10`, steps 501-600, `launch_g5.sh share-<rate>`, snapshot `src-24fb4ec5fecd`). The expectation "lower at 1.5e-4" does not hold: about 0.91 at both new rates.**

| Run (job, control) | State | Share top 1% / 1-10% / 10-50% / 50-100%, 501-600 | 551-600 |
|---|---|---|---|
| 1.5e-4 (5744944, 5735456) | COMPLETED, debug | 0.915 / 0.055 / 0.023 / 0.007 | 0.910 / 0.057 / 0.024 / 0.008 |
| 6e-4 (5744945, 5735457) | COMPLETED, debug | 0.908 / 0.059 / 0.026 / 0.007 | 0.914 / 0.054 / 0.024 / 0.007 |
| 3e-4 (5745536, 5566130) | COMPLETED 14:54, debug | 0.910 / 0.059 / 0.024 / 0.007 | 0.913 / 0.056 / 0.024 / 0.007 |
| plain Transformer (5745189, 5736051) | COMPLETED, debug | 0.978 / 0.016 / 0.005 / 0.001 | 0.981 / 0.014 / 0.004 / 0.001 |
| 3e-4 stand-in at B's coded weights (5735469) | 12-28 | 0.899 / 0.065 / 0.027 / 0.008 | 0.897 / 0.065 / 0.029 / 0.009 |

Share = energy of the exact gradient in each group of rank bins of the shadow momentum's basis, over the total. Checks on the three finished runs: first-step gap exactly 0, learning rate equal at every step, e_A 0 and 0 bits on all 99 coded steps, mismatch 0, no traceback, key count 0; mean gap over 502-600 within 0.0003 (nothing late). These are shares at steps 501-600, not at the flips (39 / 57 / 81); at 3e-4 the share rises from 0.2 to 0.85 around the flip. The first 3e-4 attempt on normal (5745180) was cancelled by the worker after 65 min pending and resubmitted on debug as 5745536.

**G5c, codec from step 1 (5735929 `SB` + EF, 5735930 B:1.4 + EF; pair 5566130).** Checks: 1,000 steps, steps 1-2 equal to the control, skipped / nan 0, mismatch 0 of 24,800, tracebacks 0, key count 0. My `st2.py` gaps reproduce.

| steps | `SB` from 1 | B from 1 | `SB` from 500 | B from 500 |
|---|---|---|---|---|
| 1-100 / 101-200 | +0.1162 / -0.0242 | -0.0044 / +0.0014 | | |
| 201-300 / 401-500 | -0.1018 / -0.0512 | +0.0130 / +0.0069 | | |
| 501-600 | -0.0311 | +0.0057 | -0.0078 | -0.0069 |
| 901-1000 | -0.0086 | +0.0045 | -0.0000 | +0.0023 |
| validation 500 / 1,000 | -0.0401 / -0.0069 | +0.0050 / +0.0040 | - / -0.0006 | - / +0.0039 |
| bits per value | 1.000 | 1.467 | 1.000 | 1.417 |
| e_G, 901-1000 | 0.93 | 0.35 (rising) | | |

`SB` per 20 steps: +0.013, +0.109, +0.235 (41-60), +0.210, +0.014, then -0.038 at 101-120; B stays within -0.018 to +0.011 over 1-200. Per-band error at 901-1000 (top 1% / 1-10% / 10-50% / 50-100%): `SB` 0.90 / 0.63 / 0.68 / 0.92, B 0.19 / 0.38 / 0.50 / 0.76 (B's band errors grow over time).

The "stable head" proxy (e_head below 1.25 x its median over 502-997) fails: it tracks the coded run's accumulated momentum error, not the basis (`SB`: 0.42-0.54 before the flip, spike 1.32 at step 72, rule gives 192; B: 0.01-0.04 over 27-110, rising to 0.19, rule gives 957). What the data do show: the top 1% holds at least 0.85 of the momentum-input energy from steps 21-40 on and of the exact gradient's energy from 41-60 on. A direct basis-overlap measure would need new code.

`SB` from step 1 ends below the control. Shown: it falls behind just before the control's flip (decoded-gradient error peaks at 3.6 over 41-60), its exact |G|^2 is 1.38x the control's at 41-60 and 0.14 / 0.35 / 0.46x over 61-120 (the control's |G|^2 bursts at its flip, `SB`'s does not), then it leads most at 201-300 and the lead shrinks by 0.65-0.8x per 100 steps. B shows none of this. Not shown: lag terms (no recorder with a codec; `XDC_CODEC_LAGS` was not on), whether the lead is a different path or a decaying transient, the repeat difference from step 1. The 6e-4 control is 0.061 below the 3e-4 control at 901-1,000, so ending 0.0086 below the 3e-4 control is not by itself evidence of a better method.

**12-29 15:49, 3e-4 share row filled (5745536: first-step gap 0, e_A 0, mismatch 0 of 1,240, key count 0, mean gap over 502-600 -0.00004).** The top-1% shares of the three rates differ by at most 0.007 (501-600) and 0.004 (551-600), against 0.003-0.006 between the two windows of one run, and the order of the rates reverses between the windows: no rate dependence is resolved; about 0.91 at all three rates.

### G2.5, `SB` with two clocks (12-29; job 5740329; detail in `G_round1.md`, fifth batch)

Checks on 5740329 (tables worker; my five gaps confirmed): first-step gap exactly 0, skipped / nan 0, mismatch rows 0 of 12,400, tracebacks 0, key count 0.

| Run | Bits per value, head-only / send / mean | e_G, head-only / send | Gap per 100 steps, 501-1,000 | Slope, last 200 (per 100) | Validation gap at 1,000 |
|---|---|---|---|---|---|
| `SB` + EF, `2:5:hold` (5740329) | 0.061 / 1.000 / 0.530 | 1.179 / 1.145 | +0.1049 +0.0961 +0.0866 +0.0806 +0.0759 | -0.0048 | +0.0750 |
| plain `SB` + EF (5726057) | - / 1.000 / 1.000 | - / 0.943 | -0.0078 -0.0062 -0.0028 -0.0013 -0.0000 | +0.0011 | -0.0006 |
| B:1.4 + EF, `2:5:hold` (5690936) | 0.089 / 1.458 / 0.772 | 0.439 / 0.380 | -0.0013 +0.0003 +0.0027 +0.0034 +0.0040 | +0.0005 | +0.0046 |

`SB` per 20 steps over 501-600: +0.0629 +0.1217 +0.1198 +0.1129 +0.1071. No two-step pattern (even / odd steps +0.0881 / +0.0900). Seed 0 does not end below +0.006, so seeds 4321 / 8765 are not run (brief's rule).

Measured: with the bulk sent every second step `SB` costs +0.08 to +0.10 at 0.53 bits, B with the same clocks +0.004. Reading, not shown: a bulk correction every second step is too slow for a 1-bit bulk. Not excluded: a code fault. The unit tests cover the two-clock encoder in isolation, the bit counts, equal sums and states in both datacenters, and that the one-step setting equals plain `SB` bitwise; no test checks the accuracy of the decoded gradient with two or more steps, so a wrongly scaled bulk over the hold steps would pass. The decoded-gradient error is above 1 on send steps too (1.145 against 0.943 for plain `SB`). A test of exactly that goes to the code worker (delegated 12-29 18:53).

**Test of the two-clock arithmetic (12-29 19:02, code worker).**

No fault found. Unit test job 5746873 (debug, 1 node, 18:57-19:01, 4:04; code `p-6df1e7cce0a5`, the code run 5740329 used): ALL PASSED in all three parts (5,923 checks; I confirmed COMPLETED, the three "ALL PASSED" lines and key count 0 in the log). New section 33 of `tests/test_xdc_codec.py`: `SB` + EF and B:1.4 + EF (control of the test) with `2:5:hold`, 8 steps, three send periods, synthetic gradients (rank-4 signal plus noise); the variant "without EF" zeroes the residual before every exchange in the harness, because the codec refuses a clock without EF.

Arithmetic of `2:5:hold` as coded (now in `G_code.md`): on a non-send step the head bins are sign-coded and applied in full, the bulk goes into the accumulator; on a send step s the two-step bulk sum plus the step's head is sign-coded per bin, step s applies head + half the coded bulk, step s+1 applies its own head + the other half (the bulk is applied once in total), the residual is the input minus the coded message.

| Codec | EF | Error of the applied two-step sum | Error of coding the same sum in one go | Ratio |
|---|---|---|---|---|
| `SB` `2:5:hold` | yes | 0.601 | 0.621 | 0.968 |
| `SB` `2:5:hold` | no | 0.609 | 0.611 | 0.997 |
| B:1.4 `2:5:hold` | yes | 0.373 | 0.377 | 0.989 |
| B:1.4 `2:5:hold` | no | 0.375 | 0.366 | 1.024 |

So the clock adds no coding error beyond `SB`'s own coding of a two-step sum; what it changes is timing (the bulk arrives half a step late on average and its coding error is corrected one period later). The codec is unchanged, no new run; 5740329 stands: `SB` does not hold the loss with two clocks (+0.076 at 901-1,000 at 0.53 bits, B +0.004 at 0.77 bits). Why a late, coarse bulk costs that much while an exact bulk one step late costs +0.002 (G1) is a reading, not measured.

### G6, AdamW controls at 1.5e-4 / 3e-4 / 6e-4 beside Muon (12-29; jobs 5735941, 5735942; detail in `G6_adamw.md`)

Checks on 5735941 / 5735942 (AdamW worker; my gaps match to four decimals): 1,000 steps, skipped / nan 0, tracebacks 0, key count 0, losses at steps 1-2 equal to 5709399's, checkpoints 500 and 1,000 complete; learning rate exactly x2 / x0.5 up to step 597 / 641 and within 7e-7 relative after (the minimum rate 3e-5 is not scaled). 8.98 node-h.

| | AdamW 1.5e-4 | AdamW 3e-4 | AdamW 6e-4 | Muon 1.5e-4 | Muon 3e-4 | Muon 6e-4 |
|---|---|---|---|---|---|---|
| train 901-1,000 | 2.9561 | 2.6692 | 2.5039 | 2.5588 | 2.4305 | 2.3692 |
| validation at 500 | 4.0181 | 3.3770 | 3.0312 | 3.1885 | 2.9114 | 2.7539 |
| validation at 1,000 | 2.9311 | 2.6551 | 2.4972 | 2.5531 | 2.4311 | 2.3727 |
| AdamW - Muon, validation at 1,000 | +0.3780 | +0.2240 | +0.1245 | | | |

Both optimizers are best at 6e-4, the top of the range tested, so neither optimum is bracketed (a run at 1.2e-3 would be needed). AdamW minus Muon in validation at 1,000 is +0.224 with both at 3e-4 and +0.125 with both at 6e-4: the comparison at 3e-4 overstates Muon's lead by about 44%. Doubling the rate improves AdamW by 0.158 and Muon by 0.058, so the difference at the true optima may be smaller still. The remaining +0.125 is about 30 times the Muon seed scale (0.004); no AdamW seed spread exists. The earlier AdamW number 2.655 at 3e-4 is reproduced (2.6551). Band noise under AdamW (G6's other part) was not run: the port is about 1.5-2 days, stopped under the brief's one-day rule.
