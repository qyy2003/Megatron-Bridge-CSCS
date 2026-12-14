# 9B ping-pong front, steps 1–1,000 (5567307 + 5594477)

Segments: steps 1–500 job 5567307 (warmup, LR 6e-7 × step; snapshot `src-7b1b311112f7`, **with** the double
grad-sync bug on stage 1), 501–1,000 job 5594477 (from 5567307's step-500 checkpoint, `src-dfd2e0858f06` = the
same code + base patch 0002, i.e. **without** the bug; `checkpoint.fully_parallel_load=false`; LR 3.000000e-4 →
2.999993e-4, GBS 512). Monitor `adapt:0:1`, K = 4, PP = 2. Stage 0 = rank files 0–7, stage 1 = 8–15 (eh_proj
only in stage-1 files in both segments, checked by the script). Line step 501 is unscored (the monitor
restarts). Loss 2.6133 (481–500 mean) → 2.5853 (501–520): continuous across the load; 2.177 at 1,000.

```bash
D=analysis/2026-12-08-pingpong-scaling; R=/capstor/scratch/cscs/yqin/mbcscs/runs
P=train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2
python3.11 $D/scripts/pingpong_front.py --run 9b-1000:9b:$R/$P-max1000-ppmon-fix-from500/logs/spectral_adapt \
    --joblog 9b-1000:logs/mbcscs-$P-max1000-ppmon-fix-from500-5594477.log \
    --windows $(seq -s, 510 20 990)                                   # -> data/9b-1000/front_* (501-1,000 alone)
python3.11 $D/scripts/front_9b_blocks.py \
    --seg $R/$P-max500-ppmon/logs/spectral_adapt:logs/mbcscs-$P-max500-ppmon-5567307.log \
    --seg $R/$P-max1000-ppmon-fix-from500/logs/spectral_adapt:logs/mbcscs-$P-max1000-ppmon-fix-from500-5594477.log \
    --csv $D/data/9b-1000/joined_windows.csv > $D/data/9b-1000/front_blocks.md   # new script; blocks, kinds, stages, boundary
```

Windows of 20 line steps (5 × K) ending every 20; per 100-step block the front of the pooled counts and the
deepest / shallowest of its five window fronts. Full tables (every kind, every kind × stage, the boundary
table): `front_blocks.md`.

## Whole model and stages, per 100-step block

| block | loss | front ≥ 0.9 pooled (windows) | rank 1 | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% | stage 0 front · 50–100% | stage 1 front · 50–100% |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1–100 | 8.387 | none (1% / none) | 0.43 | 0.30 | 0.24 | 0.19 | 0.17 | 0.23 | none · 0.27 | none · 0.20 |
| 101–200 | 4.579 | 5% (10% / 2%) | 0.98 | 0.93 | 0.89 | 0.78 | 0.64 | 0.52 | 10% · 0.66 | 2% · 0.40 |
| 201–300 | 3.555 | 10% (10% / 10%) | 0.97 | 0.95 | 0.92 | 0.86 | 0.75 | 0.63 | 25% · 0.73 | 10% · 0.54 |
| 301–400 | 2.947 | 25% (25% / 10%) | 0.98 | 0.98 | 0.95 | 0.90 | 0.80 | 0.67 | 25% · 0.74 | 10% · 0.60 |
| 401–500 | 2.678 | 25% (25% / 25%) | 0.99 | 0.99 | 0.97 | 0.92 | 0.82 | 0.68 | 25% · 0.73 | 10% · 0.64 |
| 501–600 | 2.526 | 25% (25% / 10%) | 0.99 | 0.99 | 0.97 | 0.91 | 0.81 | 0.66 | 25% · 0.69 | 10% · 0.64 |
| 601–700 | 2.409 | 10% (10% / 10%) | 1.00 | 0.98 | 0.96 | 0.88 | 0.77 | 0.63 | 25% · 0.65 | 10% · 0.61 |
| 701–800 | 2.327 | 10% (10% / 10%) | 1.00 | 0.98 | 0.94 | 0.85 | 0.74 | 0.61 | 10% · 0.63 | 10% · 0.59 |
| 801–900 | 2.267 | 10% (10% / 10%) | 1.00 | 0.97 | 0.93 | 0.83 | 0.71 | 0.60 | 10% · 0.61 | 10% · 0.58 |
| 901–1000 | 2.217 | 10% (10% / 10%) | 1.00 | 0.97 | 0.92 | 0.82 | 0.70 | 0.59 | 10% · 0.60 | 10% · 0.58 |

Window fronts: 25% in every window 401–560, 10% in every window from 561–580 to 981–1,000. Bins rank 1 … 1–2%
≥ 0.99 throughout 401–1,000.

## Per kind (all ranks): pooled front per block, and 5–10% · 10–25% · 50–100% uphill at 401–500 → 901–1,000

| kind | 101 | 201 | 301 | 401 | 501 | 601 | 701 | 801 | 901 | 401–500 → 901–1,000 |
|---|---|---|---|---|---|---|---|---|---|---|
| MLP fc1 | 50% | 50% | 50% | 50% | 50% | 50% | 50% | 25% | 25% | 1.00 1.00 0.89 → 1.00 0.97 0.69 |
| MLP fc2 | 10% | 25% | 25% | 50% | 50% | 25% | 25% | 25% | 10% | 1.00 0.99 0.76 → 0.98 0.90 0.64 |
| attn K | 5% | 10% | 50% | 50% | 50% | 50% | 25% | 25% | 25% | 1.00 0.99 0.87 → 0.96 0.91 0.71 |
| attn V | 2% | 5% | 10% | 25% | 25% | 25% | 25% | 25% | 25% | 0.98 0.92 0.71 → 0.98 0.90 0.63 |
| GDN in_proj | 10% | 25% | 25% | 25% | 10% | 10% | 10% | 10% | 10% | 0.99 0.90 0.56 → 0.91 0.76 0.52 |
| eh_proj | none | 5% | 10% | 25% | 25% | 25% | 10% | 10% | 10% | 1.00 0.96 0.57 → 0.94 0.83 0.55 |
| GDN out_proj + attn proj | 5% | 2% | 10% | 10% | 10% | 10% | 10% | 5% | 5% | 0.94 0.86 0.56 → 0.88 0.74 0.53 |
| attn gate | 2% | none | none | none | none | 10% | 5% | 5% | 5% | 0.97 0.86 0.56 → 0.81 0.69 0.52 |
| attn Q | rank 1 | rank 1 | 2% | 5% | 5% | 2% | 2% | 2% | 2% | 0.81 0.67 0.50 → 0.68 0.57 0.49 |

(Columns = block start. attn gate: rank 1 is 0.50–0.76 in 201–500 and 0.90 in 501–600, so its front is
"none" while the lower bins are clean; its later 10% / 5% front is rank 1 reaching 0.97–1.00 while 5–10% falls
0.97 → 0.81.) Every kind's lower bins fall over 501–1,000; apart from attn gate's rank 1, no kind's front
deepens after 500.

## Fix boundary (line step 501)

Uphill 461–500 → 501–540, change on stage 1 minus change on stage 0 (whole model), against the same
difference at pseudo-boundaries every 40 steps (`front_blocks.md` has the per-kind table):

| boundary | 301 | 341 | 381 | 421 | 461 | **501 (fix)** | 541 | 581 | 621 | 661 | 701 | 741 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 25–50% | +.013 | +.021 | +.025 | .000 | +.015 | **+.030** | −.002 | −.003 | +.003 | +.002 | +.006 | −.004 |
| 50–100% | +.016 | +.025 | +.030 | +.007 | +.018 | **+.030** | −.001 | +.003 | +.002 | +.005 | +.003 | −.001 |

At 501 stage 1 rises by 0.03 relative to stage 0 in the bottom bins (5–10% +0.004), the same size as stage 1's
catch-up during the warmup (+0.03 at 381) and ~0 from 541 on. The sign is opposite to H1 (removing stage 1's
extra noise should lower its uphill), so no step attributable to the fix is visible; an effect smaller than
~0.03 in the bottom bins cannot be separated from the warmup trend. The stage-1 front stays 10% on both sides;
the stage gap (stage 1 lower) predates the fix and closes after it because stage 0 recedes faster
(bottom half 0.73 → 0.60 vs 0.64 → 0.58 over 401–500 → 901–1,000).

## Comparison and verdict (2026-12-10)

- **0.8B** (5553596, GBS 512, same windows; `../../2026-12-09-moe-pingpong-noise/README.md`): 50% front in
  every window to 1,001–1,100, mixed 50% / 25% in 1,101–1,400, 25% from 1,401;
  401–500 → 901–1,000 the 10–25% / 25–50% / 50–100% bins 0.98 0.94 0.83 → 0.97 0.91 0.77; B_simple/GBS 0.070 →
  0.129 over 501–1,000. **9B**: 0.92 0.82 0.68 → 0.82 0.70 0.59 (−0.10 / −0.12 / −0.09 in 10–25% … 50–100% vs the 0.8B's −0.01 / −0.03 / −0.06), and the front drops one bin
  (25% → 10%) at ~560 rather than ~1,100.
- **H1** (front depth follows the dense noise scale, which grows as the loss falls) predicts the 9B front
  holds or deepens at constant LR (loss 2.68 → 2.22, below the 0.8B's ~2.36 at 1,100). It recedes: H1 in this
  form is not supported for 9B. (9B B_simple is not measured; if it fell, H1 could still hold.)
- **Verdict: at constant LR the 9B front recedes from the bottom.** Top 2% stays clean (≥ 0.99); the 25% front
  held only through the end of the warmup (to ~560), then 10% to 1,000, with 5–10% at 0.92 by 901–1,000 (next
  step 5%). Slower than 35B-A3B's routed experts (rank 1 → none by ~575), faster than 0.8B (50% to ~1,100).
  Every kind recedes; stages 0 and 1 converge. No step at 500 from the grad-sync fix.
