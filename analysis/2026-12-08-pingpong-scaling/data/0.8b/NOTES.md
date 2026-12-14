# 0.8B ping-pong front, complete run (job 5566130, line steps 1–1,000): notes

Analysis on the login node, standard library only, 2026-12-08 (no Slurm job). Run: Qwen3.5-0.8B,
Muon ZeRO-1, two simulated datacenters, `MUON_SPECTRAL=adapt:0:1` (measure only), K = 1, width 20.
Baseline without the monitor: job 5553596.

## Commands

```bash
cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
D=analysis/2026-12-08-pingpong-scaling
R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon
JOB=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log
BASE=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000-5553596.log
CTL=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max1300-from1000-ctl-5558939.log

# 0. the default-window output written at 15:01 (cited in WORKLOG §16) kept as a copy
mkdir -p $D/data/0.8b/default-windows-1501 && cp -p $D/data/0.8b/front_*.* $D/data/0.8b/default-windows-1501/

# 1. front, windows of the hand-back (2 s)
python3.11 $D/scripts/pingpong_front.py --run 0.8b:0.8b:$R/logs/spectral_adapt --joblog 0.8b:$JOB \
    --windows 25,50,75,100,125,150,200,250,300,400,500,550,600,700,800,900,990 --width 20 --out $D/data
# -> front_summary.txt, front_windows.csv, front_onset.csv (K = 1 from the job log, adapter log period 1)

# 2. tables T1-T5 and the loss comparison (new script, 2 s)
python3.11 $D/scripts/tables_0p8b.py --data $D/data/0.8b --adapt $R/logs/spectral_adapt --joblog $JOB \
    --baseline $BASE --control $CTL > $D/data/0.8b/tables.md

# 3. are the two runs' training / validation samples the same? (new script; reads Megatron's index cache)
python3.11 -I $D/scripts/compare_dataset_samples.py train c53cfa762f0ca6edf3b844102983c675 a959407ca53ad62de542b57731f0c153 \
    0-512 255488-256000 511488-512000
python3.11 -I $D/scripts/compare_dataset_samples.py valid 0636fdbc9cbd5e09c1f308384b7f9164 dd9c6c4d26319c6844653941900d074b \
    0-8192 8192-16384
```

Checks: the windows shared with the 15:01 output (centres 25–500, 648 rows) and all onsets are
identical. The `data/0.8b-partial/` output was not touched.

## Facts checked on the way

- **Learning rate**: the job logs show LR = 6e-7 × step, so 3e-4 is reached at step 500 and held to 1,000
  (2.999993e-4 at 1,000), the same at all 1,000 steps in 5566130 and 5553596. The config prints
  `lr_warmup_iters: 100`, but `lr_warmup_steps: 256000` (samples, i.e. 500 steps at GBS 512) is what applies.
  The WORKLOG §16 row "0.8B production finished" says "warmup 100; LR 3e-4 constant from step 100 to
  1,000". **That is wrong** (left for the owner of WORKLOG to fix).
- **MTP cannot be separated**: the adapter log groups matrices by shape and rank, with no layer name. The
  MTP layer has the main layers' shapes. Its matrices also share ranks with other matrices: Megatron's
  layer-wise optimizer gives each rank a share of every bucket, filling the shares largest matrix first.
- **Code snapshots differ in their optional patch sets only**. 5566130:
  `mb-c0e164ed2a_mlm-a0f793dfa4_p-2213b1e4c837` (muon-zero1, **muon-spectral**), source `src-7b1b311112f7`.
  5553596: `…_p-3bb000bf7452` (muon-zero1, **xdc-gradstat**), source `src-94736e98dcfa`.
  The base commits are the same. The two source snapshots differ only in `patches/optional/muon-spectral/…patch` and
  `patches/optional/README.md`. A diff of the code snapshots shows only these files: `xdc_gradstat.py`,
  and xdc-gradstat's edits in `param_and_grad_buffer.py`, `distributed_data_parallel_config.py`,
  `layer_wise_optimizer.py` and `optimizer_config.py` (a read-only `copy_` of the gradient shard before the
  inter-instance all-reduce, and a statistics hook before the step). The monitor's code is in
  `emerging_optimizers.py`. The run overrides differ in: the muon_spectral settings,
  `ddp.record_pre_inter_instance_grads` and `--gradstat-*` (baseline only), **`train.train_iters` 1000 vs 2000**,
  the exit duration, and paths.
- **Training batches are identical; validation batches are not.** `train_iters` sets the size of the
  validation dataset ((train_iters / 500 + 1) × 16 × 2,560: 122,880 vs 204,800 samples). Each of the 964
  sub-datasets' validation split is small, so it needs a different number of epochs, and so a different
  shuffle. The blended index picks the same (sub-dataset, sample number) for all 2 × 8,192 validation
  samples, but only **1,896 / 8,192 (eval at 500) and 1,943 / 8,192 (eval at 1,000) are the same token
  spans**. Positive control: on the training split all 512 samples are the same at steps 1, 500 and
  1,000.
  Rough expected size of a validation difference from the sample change alone: the batch-to-batch
  scatter of the training loss is 0.035–0.043 per 512 samples (second differences, steps 401–600 and 801–1,000).
  That gives ≈ 0.009–0.011 for a mean over 8,192 samples, and ≈ 0.011–0.013 for two such means with 77% of their samples
  different. So −0.0047 at 500 and +0.0076 at 1,000 are within the expected scatter. They do not measure the monitor.

## Result in brief

- **(a) holds during the warmup, not after it.** The sign turn (Σ after < 0) moves from rank 1 at
  line step 52 (raw; LR 3.1e-5) to the bottom half at step 124 (LR 7.4e-5). Hopping with ≥ 90% uphill follows more
  slowly: rank 1 at 84, 5–10% at 168, 10–25% at 274, 25–50% at 410 (raw). front≥0.9: 1% (100), 5% (125), 10% (150–200),
  25% (250–300), 50% (400). From 500 on, nothing spreads further: front≥0.9 stays at 50%, the bottom half peaks at
  0.843 (window 491–510) and never reaches 0.9, and the lower bins recede. In every kind of matrix the
  bottom-half share is lower at 990 than at 500.
- **(b) is not contradicted; its prediction holds.** Bottom-half uphill share: +0.075 ± 0.003 per 100 steps over 300–500,
  −0.014 ± 0.0005 over 500–990. The sign changes at the LR plateau: +0.048 ± 0.006 (401–500), −0.038 ± 0.005 (501–600),
  −0.020 (601–700), then flat (|slope| ≤ 0.004 ± 0.005, 701–1,000). The same holds for 25–50% (+0.056 → −0.010)
  and 10–25% (+0.037 → −0.004). Caveat: the spread was already slowing inside the warmup: bottom half +0.38, +0.14,
  +0.12, +0.05 per 100 steps over 101–200 … 401–500, while the LR's relative growth per 100 steps fell
  100%, 50%, 33%, 25%. LR and training progress are confounded in one run. A change of the LR at a fixed point
  (e.g. the step-1,000 checkpoint at 1.5e-4, with the monitor) would separate them.
- **The monitor does not change training measurably.** Training loss on identical batches: block-mean
  differences −0.0004 … +0.0026 (the largest in 201–300, |d| ≤ 0.0009 in every block from 301 on). Mean over
  501–1,000: +0.0003 ± 0.00014 (SE across 5 blocks; the blocks are not independent either, so this
  overstates the significance). That is 0.01% of the loss and 25× smaller than the validation gap. Grad-norm differences have
  no consistent sign and are below 1.8 SE in every block (the largest: −1.75 SE in 901–1,000, −1.6 SE in 701–800,
  +1.3 SE in 201–300). For scale, a restart of the
  baseline itself (5558939 − 5553596, steps 1,001–1,300, after only 100–300 steps of divergence) differs by
  ±0.0001 per block, sd(d) 0.0005–0.0009. The monitor run's sd(d) after 700 steps is 0.0011–0.0012.

## Tables

The generated tables (`tables.md`, from `scripts/tables_0p8b.py`) follow.

## T1. Uphill share per bin (all matrices), fronts

Uphill share = Σ uphill / Σ dirs_after over the 20 line steps of the window; front<0: deepest rank share down to which every bin has Σ after < 0; front≥0.9: every bin uphill ≥ 0.9.

| centre | line steps | LR | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | front<0 | front≥0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 16–35 | 1.50e-05 | 0.005 | 0.002 | 0.002 | 0.006 | 0.009 | 0.008 | 0.006 | 0.019 | none | none |
| 50 | 41–60 | 3.00e-05 | 0.404 | 0.064 | 0.017 | 0.003 | 0.001 | 0.000 | 0.001 | 0.013 | none | none |
| 75 | 66–85 | 4.50e-05 | 0.864 | 0.719 | 0.560 | 0.327 | 0.145 | 0.065 | 0.041 | 0.049 | 2% | none |
| 100 | 91–110 | 6.00e-05 | 0.920 | 0.914 | 0.889 | 0.819 | 0.613 | 0.359 | 0.206 | 0.152 | 25% | 1% |
| 125 | 116–135 | 7.50e-05 | 0.906 | 0.932 | 0.923 | 0.910 | 0.844 | 0.636 | 0.411 | 0.269 | 100% | 5% |
| 150 | 141–160 | 9.00e-05 | 0.944 | 0.937 | 0.933 | 0.927 | 0.906 | 0.780 | 0.564 | 0.379 | 100% | 10% |
| 200 | 191–210 | 1.20e-04 | 0.978 | 0.955 | 0.944 | 0.933 | 0.922 | 0.876 | 0.729 | 0.541 | 100% | 10% |
| 250 | 241–260 | 1.50e-04 | 0.986 | 0.993 | 0.984 | 0.964 | 0.936 | 0.901 | 0.806 | 0.639 | 100% | 25% |
| 300 | 291–310 | 1.80e-04 | 0.985 | 0.997 | 0.997 | 0.989 | 0.964 | 0.925 | 0.850 | 0.697 | 100% | 25% |
| 400 | 391–410 | 2.40e-04 | 0.992 | 0.998 | 0.999 | 0.998 | 0.994 | 0.969 | 0.918 | 0.796 | 100% | 50% |
| 500 | 491–510 | 3.00e-04 | 0.992 | 0.998 | 0.999 | 0.998 | 0.997 | 0.989 | 0.954 | 0.843 | 100% | 50% |
| 550 | 541–560 | 3.00e-04 | 0.992 | 0.998 | 0.999 | 0.998 | 0.997 | 0.987 | 0.947 | 0.827 | 100% | 50% |
| 600 | 591–610 | 3.00e-04 | 0.994 | 0.999 | 0.998 | 0.997 | 0.995 | 0.984 | 0.938 | 0.811 | 100% | 50% |
| 700 | 691–710 | 3.00e-04 | 0.997 | 0.998 | 0.997 | 0.996 | 0.994 | 0.979 | 0.924 | 0.790 | 100% | 50% |
| 800 | 791–810 | 3.00e-04 | 0.997 | 0.999 | 0.997 | 0.996 | 0.992 | 0.975 | 0.917 | 0.784 | 100% | 50% |
| 900 | 891–910 | 3.00e-04 | 0.998 | 0.998 | 0.997 | 0.996 | 0.992 | 0.972 | 0.910 | 0.775 | 100% | 50% |
| 990 | 981–1000 | 3.00e-04 | 1.000 | 0.998 | 0.998 | 0.997 | 0.992 | 0.970 | 0.907 | 0.771 | 100% | 50% |

## T2. r = Σ after / Σ |after| per bin (all matrices)

| centre | line steps | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 16–35 | +1.000 | +1.000 | +0.998 | +0.992 | +0.985 | +0.991 | +0.997 | +0.991 |
| 50 | 41–60 | +0.345 | +0.882 | +0.993 | +1.000 | +1.000 | +1.000 | +1.000 | +0.999 |
| 75 | 66–85 | -0.911 | -0.811 | -0.500 | +0.130 | +0.736 | +0.915 | +0.957 | +0.958 |
| 100 | 91–110 | -0.842 | -0.941 | -0.931 | -0.880 | -0.692 | -0.244 | +0.188 | +0.365 |
| 125 | 116–135 | -0.824 | -0.948 | -0.941 | -0.926 | -0.894 | -0.779 | -0.466 | -0.241 |
| 150 | 141–160 | -0.986 | -0.966 | -0.969 | -0.961 | -0.952 | -0.923 | -0.776 | -0.554 |
| 200 | 191–210 | -0.999 | -0.993 | -0.989 | -0.983 | -0.972 | -0.959 | -0.905 | -0.768 |
| 250 | 241–260 | -0.999 | -0.999 | -0.998 | -0.996 | -0.990 | -0.979 | -0.950 | -0.868 |
| 300 | 291–310 | -0.999 | -1.000 | -1.000 | -0.999 | -0.995 | -0.989 | -0.967 | -0.897 |
| 400 | 391–410 | -1.000 | -1.000 | -1.000 | -1.000 | -0.999 | -0.997 | -0.986 | -0.939 |
| 500 | 491–510 | -0.997 | -0.997 | -0.999 | -0.999 | -1.000 | -0.999 | -0.994 | -0.956 |
| 550 | 541–560 | -0.997 | -0.996 | -1.000 | -1.000 | -0.999 | -0.998 | -0.991 | -0.938 |
| 600 | 591–610 | -0.997 | -0.997 | -0.998 | -0.999 | -0.999 | -0.998 | -0.987 | -0.916 |
| 700 | 691–710 | -0.998 | -0.997 | -0.999 | -0.999 | -0.999 | -0.996 | -0.980 | -0.880 |
| 800 | 791–810 | -0.997 | -0.999 | -0.999 | -0.998 | -0.998 | -0.995 | -0.975 | -0.862 |
| 900 | 891–910 | -0.999 | -0.998 | -0.999 | -0.999 | -0.999 | -0.995 | -0.971 | -0.846 |
| 990 | 981–1000 | -1.000 | -0.999 | -0.999 | -0.999 | -0.999 | -0.994 | -0.968 | -0.838 |

## T3. Onsets per bin (all matrices)

raw: first line step of 20 consecutive steps with the per-step value; smoothed: first step from which the 20-step centred moving value holds to step 1,000 ("first" in brackets where it differs). LR from the job log at that line step (the scored step was taken one step earlier, 6e-7 lower).

| bin | after<0 raw | after<0 smoothed | LR raw | LR smoothed | uphill≥0.9 raw | uphill≥0.9 smoothed | LR raw | LR smoothed (first) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| rank 1 | 52 | 53 | 3.12e-05 | 3.18e-05 | 84 | 84 | 5.04e-05 | 5.04e-05 |
| to 1% | 60 | 63 | 3.60e-05 | 3.78e-05 | 92 | 94 | 5.52e-05 | 5.64e-05 |
| 1-2% | 72 | 70 | 4.32e-05 | 4.20e-05 | 110 | 104 | 6.60e-05 | 6.24e-05 |
| 2-5% | 79 | 77 | 4.74e-05 | 4.62e-05 | 136 | 117 | 8.16e-05 | 7.02e-05 |
| 5-10% | 86 | 86 | 5.16e-05 | 5.16e-05 | 168 | 145 | 1.01e-04 | 8.70e-05 |
| 10-25% | 102 | 95 | 6.12e-05 | 5.70e-05 | 274 | 248 | 1.64e-04 | 1.49e-04 |
| 25-50% | 111 | 105 | 6.66e-05 | 6.30e-05 | 410 | 963 (369) | 2.46e-04 | 2.21e-04 |
| 50-100% | 124 | 112 | 7.44e-05 | 6.72e-05 | – | – | – | – |

## T4. Per kind of matrix: uphill ≥ 0.9 onset per bin (raw / smoothed-stays), bottom-half uphill share

MTP is not separable: the log has no layer identity and the MTP layer's matrices share the main layers' shapes (and ranks, via the size-sorted bucket assignment). 1024×2048 = GDN out_proj + attention proj + eh_proj together.

| kind | rank 1 | to 1% | 1-2% | 2-5% | 5-10% | 10-25% | 25-50% | 50-100% | 50–100% @300 | @500 | @990 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP fc1 | 73 / 61 | 76 / 77 | 80 / 81 | 102 / 97 | 112 / 113 | 150 / 138 | 237 / 204 | 361 / 340 | 0.857 | 0.984 | 0.951 |
| MLP fc2 | 56 / 59 | 86 / 79 | 84 / 81 | 102 / 98 | 136 / 129 | 210 / 194 | 360 / 336 | – / – | 0.674 | 0.895 | 0.796 |
| GDN in_proj | 155 / 90 | 87 / 87 | 93 / 95 | 104 / 104 | 116 / 115 | 146 / 142 | 255 / 207 | – / – | 0.793 | 0.875 | 0.750 |
| GDN out_proj + attn proj + eh_proj | 100 / 80 | 154 / 110 | 154 / 141 | 211 / 185 | 256 / 236 | 348 / 306 | 459 / – | – / – | 0.636 | 0.765 | 0.687 |
| attn Q | 210 / 175 | 251 / 234 | 274 / 266 | 360 / 299 | 375 / 369 | 497 / – | – / – | – / – | 0.424 | 0.599 | 0.578 |
| attn gate | 650 / 554 | 204 / 203 | 236 / 229 | 265 / 247 | 302 / 271 | 403 / 365 | – / – | – / – | 0.504 | 0.646 | 0.632 |
| attn K | 340 / 204 | 192 / 183 | 200 / 184 | 232 / 208 | 263 / 241 | 364 / 357 | 383 / 380 | – / – | 0.732 | 0.891 | 0.787 |
| attn V | 148 / 143 | 211 / 187 | 208 / 200 | 251 / 209 | 330 / 279 | 421 / 402 | – / – | – / – | 0.588 | 0.715 | 0.695 |

Same kinds, lower bins at 500 and 990:

| kind | 10–25% @500 | 25–50% @500 | 50–100% @500 | 10–25% @990 | 25–50% @990 | 50–100% @990 |
|---|---:|---:|---:|---:|---:|---:|
| MLP fc1 | 1.000 | 1.000 | 0.984 | 1.000 | 0.997 | 0.951 |
| MLP fc2 | 0.998 | 0.979 | 0.895 | 0.993 | 0.943 | 0.796 |
| GDN in_proj | 0.996 | 0.987 | 0.875 | 0.976 | 0.919 | 0.750 |
| GDN out_proj + attn proj + eh_proj | 0.981 | 0.927 | 0.765 | 0.950 | 0.854 | 0.687 |
| attn Q | 0.924 | 0.786 | 0.599 | 0.843 | 0.709 | 0.578 |
| attn gate | 0.993 | 0.891 | 0.646 | 0.950 | 0.818 | 0.632 |
| attn K | 0.997 | 0.985 | 0.891 | 0.979 | 0.925 | 0.787 |
| attn V | 0.983 | 0.912 | 0.715 | 0.982 | 0.892 | 0.695 |

## T5. Test of (b): lower bins and front≥0.9 around the end of the warmup

| centre | line steps | LR | up 10–25% | up 25–50% | up 50–100% | r 10–25% | r 25–50% | r 50–100% | front≥0.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 300 | 291–310 | 1.80e-04 | 0.925 | 0.850 | 0.697 | -0.989 | -0.967 | -0.897 | 25% |
| 400 | 391–410 | 2.40e-04 | 0.969 | 0.918 | 0.796 | -0.997 | -0.986 | -0.939 | 50% |
| 500 | 491–510 | 3.00e-04 | 0.989 | 0.954 | 0.843 | -0.999 | -0.994 | -0.956 | 50% |
| 600 | 591–610 | 3.00e-04 | 0.984 | 0.938 | 0.811 | -0.998 | -0.987 | -0.916 | 50% |
| 800 | 791–810 | 3.00e-04 | 0.975 | 0.917 | 0.784 | -0.995 | -0.975 | -0.862 | 50% |
| 990 | 981–1000 | 3.00e-04 | 0.970 | 0.907 | 0.771 | -0.994 | -0.968 | -0.838 | 50% |

Rate of change per 100 steps of the uphill share (per-step values over all matrices; OLS slope ± its standard error, and the difference of the 20-step window values; the window rate uses the windows centred on the span's ends):

| steps | LR | 10–25% per 100 | 25–50% per 100 | 50–100% per 100 | 50–100% windows per 100 |
|---|---:|---:|---:|---:|---:|
| 101–200 | 6.06e-05 → 1.20e-04 | +0.4525 ± 0.0204 | +0.5032 ± 0.0156 | +0.3823 ± 0.0103 |  |
| 201–300 | 1.21e-04 → 1.80e-04 | +0.0430 ± 0.0037 | +0.0998 ± 0.0086 | +0.1358 ± 0.0115 |  |
| 301–400 | 1.81e-04 → 2.40e-04 | +0.0440 ± 0.0032 | +0.0733 ± 0.0057 | +0.1156 ± 0.0085 |  |
| 401–500 | 2.41e-04 → 3.00e-04 | +0.0184 ± 0.0020 | +0.0361 ± 0.0040 | +0.0483 ± 0.0064 |  |
| 300–500 | 1.80e-04 → 3.00e-04 | +0.0365 ± 0.0011 | +0.0560 ± 0.0018 | +0.0749 ± 0.0029 | +0.0729 |
| 501–600 | 3.00e-04 → 3.00e-04 | -0.0073 ± 0.0012 | -0.0203 ± 0.0032 | -0.0381 ± 0.0054 |  |
| 601–700 | 3.00e-04 → 3.00e-04 | -0.0057 ± 0.0013 | -0.0140 ± 0.0035 | -0.0204 ± 0.0058 |  |
| 701–800 | 3.00e-04 → 3.00e-04 | -0.0017 ± 0.0014 | -0.0041 ± 0.0035 | -0.0037 ± 0.0051 |  |
| 801–900 | 3.00e-04 → 3.00e-04 | -0.0005 ± 0.0018 | +0.0000 ± 0.0041 | +0.0008 ± 0.0055 |  |
| 901–1000 | 3.00e-04 → 3.00e-04 | -0.0014 ± 0.0018 | -0.0020 ± 0.0039 | -0.0034 ± 0.0049 |  |
| 500–990 | 3.00e-04 → 3.00e-04 | -0.0042 ± 0.0001 | -0.0097 ± 0.0003 | -0.0136 ± 0.0005 | -0.0146 |
| 501–1000 | 3.00e-04 → 3.00e-04 | -0.0042 ± 0.0001 | -0.0096 ± 0.0003 | -0.0134 ± 0.0005 |  |

## Monitor (5566130) vs baseline (5553596): training lm loss and grad norm, 100-step blocks

d = monitor − baseline per step (same batches); SE = sd(d)/√100; ρ1 = lag-1 autocorrelation of d; SE_AR1 = SE·√((1+ρ1)/(1−ρ1)).

| steps | loss mon | loss base | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm mon | gnorm base | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1–100 | 9.8955 | 9.8957 | -0.0002 | 0.0002 | -0.06 | 0.0001 | 0.0016 | 0.0067 | 2.5750 | 2.5707 | +0.0043 ± 0.0172 |
| 101–200 | 5.6518 | 5.6522 | -0.0004 | 0.0005 | +0.08 | 0.0005 | 0.0046 | 0.0189 | 1.0669 | 1.0726 | -0.0057 ± 0.0128 |
| 201–300 | 4.2021 | 4.1996 | +0.0026 | 0.0007 | +0.24 | 0.0009 | 0.0068 | 0.0273 | 0.6637 | 0.6510 | +0.0127 ± 0.0100 |
| 301–400 | 3.4132 | 3.4134 | -0.0001 | 0.0005 | +0.32 | 0.0007 | 0.0052 | 0.0140 | 0.4414 | 0.4435 | -0.0021 ± 0.0049 |
| 401–500 | 3.0266 | 3.0257 | +0.0009 | 0.0003 | +0.43 | 0.0005 | 0.0034 | 0.0089 | 0.2997 | 0.2997 | +0.0000 ± 0.0030 |
| 501–600 | 2.8006 | 2.8005 | +0.0000 | 0.0003 | +0.57 | 0.0005 | 0.0025 | 0.0064 | 0.2189 | 0.2180 | +0.0008 ± 0.0027 |
| 601–700 | 2.6518 | 2.6512 | +0.0007 | 0.0002 | +0.55 | 0.0004 | 0.0020 | 0.0060 | 0.1756 | 0.1764 | -0.0008 ± 0.0019 |
| 701–800 | 2.5546 | 2.5546 | +0.0000 | 0.0001 | +0.33 | 0.0002 | 0.0012 | 0.0030 | 0.1520 | 0.1541 | -0.0021 ± 0.0013 |
| 801–900 | 2.4864 | 2.4857 | +0.0006 | 0.0001 | +0.52 | 0.0002 | 0.0011 | 0.0030 | 0.1393 | 0.1386 | +0.0007 ± 0.0012 |
| 901–1000 | 2.4305 | 2.4303 | +0.0002 | 0.0001 | +0.54 | 0.0002 | 0.0011 | 0.0027 | 0.1316 | 0.1338 | -0.0021 ± 0.0012 |

Mean of the 10 block means 1–1000: d = +0.00042 ± 0.00027 (SE across blocks, robust to correlation within a block).

Mean of the 5 block means 501–1000: d = +0.00031 ± 0.00014 (SE across blocks, robust to correlation within a block).

Steps 1–1,000: d = +0.00042, SE 0.00011 (ρ1 +0.31, SE_AR1 0.00016). First step with d ≠ 0: 3. Learning rate identical at all 1,000 steps: True.
Validation: 500 2.91143 vs 2.91614 (-0.00470); 1,000 2.43111 vs 2.42354 (+0.00758).

Run-to-run reference: control 5558939 (same code snapshot as 5553596, restarted from its step-1,000 checkpoint, same batches) − 5553596:

| steps | n | d mean | SE | ρ1 | SE_AR1 | sd(d) | max |d| | gnorm d ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1001–1100 | 100 | +0.0001 | 0.0001 | +0.65 | 0.0001 | 0.0005 | 0.0016 | +0.0009 ± 0.0006 |
| 1101–1200 | 100 | -0.0001 | 0.0001 | +0.71 | 0.0002 | 0.0009 | 0.0025 | -0.0013 ± 0.0010 |
| 1201–1300 | 100 | +0.0000 | 0.0001 | +0.56 | 0.0001 | 0.0007 | 0.0016 | -0.0007 ± 0.0008 |
