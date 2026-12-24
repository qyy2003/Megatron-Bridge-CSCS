# Does codec B need its basis, and can the bulk run on a slower clock?

**Question.** Scheme B codes the gradient in a shared basis (rank bins of N̂) with per-bin steps, noise caps and
Newton-Schulz gains. (1) How much of B's rate does that basis actually buy? It is compared with a plain uniform
entrywise quantizer (A1), and with a peel that keeps B only for the head and codes the rest entrywise (A2).
(2) The bulk of the spectrum is noise-dominated and strongly low-passed by Muon's momentum filter. Can it be sent
every k-th step only, as an accumulated sum, while the head stays on every step (T)? And what does the slow clock cost
by itself, without any quantization of the bulk (Tx)?

**Answer (2026-12-24, in-loop, 0.8B, steps 501 → 1000; details in "Full runs (501 → 1000)").**

1. **B needs its basis.** A uniform entrywise quantizer with error feedback at B's rate (1.42 bits) ends 8.7 × further
   from the control than B:1.4 + EF (paired train gap 901–1000 +0.0199 against +0.0023; validation +0.0203 against
   +0.0039), and its gap is still rising at step 1000 (+0.0033 per 100 steps). The peel (A2) was not run in-loop: in the replay it needs
   0.19–0.33 bits more than B for the same error.
2. **The bulk can run on a slower clock, but only one step slower and only with a 5% head.** B:1.4 + EF with the top
   5% of the spectrum sent every step and the rest every second step costs 0.77 bits (54% of B's) and passes: gap
   +0.0040, slope +0.0005 per 100 steps, validation +0.0046. Against B:1.4 + EF that is +0.0017 in the gap and
   +0.0007 in validation. One run; the margins are about 1.5–2 run-to-run scatters.
3. **A 1% head fails at k = 2 and k = 4, and k = 4 and k = 8 fail with a 5% head too.** This is from 15-step paired
   runs only (mean gap over 14 steps: +0.02 at k = 2 with 1%; +0.12 / +0.025 at k = 4 with 1% / 5%; +0.04 at k = 8
   with 5%; all still growing or not decaying).
4. **The replay bench and the e_O²·f loss model did not predict 2 or 3.** They are open loop. A 15-step paired run
   on the debug partition (0.28 node-h) shows the two-clock failures, because they appear at once. It does not show
   a loss that builds up slowly: uniform + EF was 0.009 below the control after 15 steps and 0.020 above it at 1000.

Stage 1 = this replay bench. Stage 0 (inputs present) was done by the lead (WORKLOG section 31).

## Design (`scripts/twoclock.py`, summary `scripts/summarize_twoclock.py`)

- **Replay.** As capscale (`../2026-12-15-codec-basis-predictor`, "Cap scale under error feedback"); `codec_detail`
  and `capscale` are imported from there.
  - The in-loop `xdc_codec.py` is loaded by path (sha256 = patch); shared state comes from decoded data only.
  - 2 exact warm-up steps, `cur` basis, windows 1000 and 450, all 122 parts, 46 replayed steps (coded steps ic 0–43),
    bf16 messages.
  - Same process layout (NPROC = 8 = 2 windows × 4 rank slices) and device mapping; CSVs are rewritten after every matrix.
  - All new schemes live in the script; the patch is unchanged. Everything coded "as B" keeps the module's dither key
    `make_gen(dev, "xdc", t, name, pidx, d)`.
- **Notation.** Per datacenter d: gradient A_d, EF residual r_d. H = coefficients whose rank bin is in the head
  (h = 1%: bins 0, 1; h = 5%: bins 0–3). α = 1.414 for everything B-like.
- **R0** (B α 1.414 + EF) is capscale's `a1.41:k1:ef` arithmetic.
- **A1** `E:a<α>`, α ∈ {0.707, 1, 1.414, 2, 2.83}: scheme E (uniform, entrywise) + EF. No basis, caps or gains.
- **A2** `A2:m<mult>`, mult ∈ {0.707, 1, 1.414}: peel + entrywise + EF.
  - The head (bins 0, 1) is coded as B.
  - The remainder R = inv(C·~H) is coded entrywise with one dithered step per part and datacenter,
    s_R = mult·√(Σ_{b≥2} 12 ν²_b n_b / Σ_{b≥2} n_b), where ν² is the module's noise estimate. Key `"xdc-rem"`.
  - The decoder projects the decoded remainder back: Ĉ = where(H, Ĉ_head, fwd(R̂)).
  - Bits = head bins + entropy(q_R) + 3 side scalars. Dither variance of D: head bins (s_A² + s_B²)/48, other bins
    (s_R,A² + s_R,B²)/48.
  - A part without bins ≥ 2 is coded as plain B.
- **T** `T:k<k>:h<1|5>:<burst|hold>`, k ∈ {2, 4, 8}: two clocks.
  - Each datacenter keeps an accumulator acc_d in **entry space**, because the basis changes every step.
  - A send step is one with (ic + 1) % k == 0.
  - **Non-send step.** Only the head is sent: Â = bf16(inv(Ĉ·H)). The bulk inv(C·~H) goes into acc_d, and
    r_d = (X − bulk) − Â.
  - **Send step.** Y = X + acc_d is coded as B. Head steps come from rms X, bulk steps from rms Y. Then r_d = Y − Â and
    acc_d = 0.
  - **burst** applies each message when it arrives. **hold** applies the head every step and spreads the decoded bulk
    sum: Σ/k in the send step and in each of the k − 1 steps after it.
  - **Shared state** uses the applied gradient (basis input Nb) and D_t = Â_A − bf16(mean Â).
    - Head-bin noise comes from D_t, as in R0.
    - Bulk-bin noise is estimated on the accumulated quantity: D of the last send step (before the first send, the last
      warm-up D with n = 1), projected on the new basis every step. Its dither variance is that of that send plus the
      send before it. The CAP_FLOOR applies, and the result is multiplied by k / n_Dsend.
    - Gains are re-measured with the combined ν², on R0's schedule.
    - At k = 1 this code path reproduces R0 bit for bit.
- **Tx** `Tx:...`: as T, but the bulk is sent unquantized on send steps (head bits only; no bulk dither variance). It
  measures the cost of the slow clock alone.
- **Config sets** (env `CONFIG_SET`; every set contains R0):
  - a = R0 + A1 × 5 + A2 × 3;
  - t1 / t5 = R0 + T (k 2, 4, 8 × burst, hold) at h = 1% / 5%;
  - x1 / x5 = R0 + Tx likewise;
  - all = all 33 configurations (smoke).
- **Metrics.**
  - capscale's per-step fields keep their meaning. e_G uses the **applied** gradient. q2 uses the coded input: X, Y on
    a send step, X − bulk on a non-send step.
  - New fields: acc2, send, bits_rem.
  - Per rank bin: bits, and the cap share counted over coded bins only. In the basis of the **true** N of the step,
    |fwd(N̂ − N*)|², |fwd(Ĝ − G)|², |N*|² and |G|².
  - Per kind: as capscale, + acc2. S2 / Sn give the bias ratio and f(44).
- **Self-tests** on capscale's synthetic window, after `cd.selftest_detail`. The job exits non-zero on any failure.
  1. R0 = `capscale.replay_cap(k 1, ef)` bit for bit.
  2. T(k 1, burst) at h 1% and 5% = R0 bit for bit, on two windows (40 × 128 with empty bins, and 160 × 256).
  3. Telescoping per datacenter for all 33 configurations: Σ Â = Σ A − r − acc. For hold, Σ applied + pending = Σ mean
     message, with bf16 off.
  4. `decode_msg` rebuilds every R0 / A2 / T message (burst and hold, head and bulk) bit for bit, from the symbols,
     side-info steps, shared basis, dither seed and send flag. The sum at A equals the sum at B.
  5. Non-send messages carry no bulk, and A2's projection leaves the head unchanged (< 1e-4).
  6. Sanity: T's bits fall with k, A1's bits fall with α, all configurations run.
- **Summary** (`summarize_twoclock.py`, stdlib; `test_summarize_twoclock.py` passes):
  - S.0: R0 = capscale `a1.41:k1:ef` per file and field, and R0 is identical across the sets.
  - S.1: one row per configuration.
  - S.2: change against R0, with the two-term loss model (labelled as a model).
  - S.3: A1 at R0's bits and at 1.42 bits.
  - S.4: A2 at equal shadow e_O, and against B's cap-scale curve.
  - S.5: per rank bin.
  - S.6: per kind.

## Jobs (account d135, snapshot `p-aa83e8f809c2`)

    A=analysis/2026-12-22-codec-two-clock
    export SNAP=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2 \
      TRACE_DIR=/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000 \
      STATS_DIR=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
      TEST=$A/scripts/twoclock.py NPROC=8 WINDOWS=1000,450
    CONFIG_SET=all OUT=$PWD/$A/data/smoke MAX_MATRICES=2 REPLAY_STEPS=22 \
      sbatch --account=d135 --job-name=mbcscs-twoclock-smoke --partition=debug --nodes=1 --time=00:30:00 --no-requeue tests/run_dion_tests.sbatch
    for S in a t1 t5 x1 x5; do CONFIG_SET=$S OUT=$PWD/$A/data/raw \
      sbatch --account=d135 --job-name=mbcscs-twoclock-$S --partition=normal --nodes=1 --time=01:00:00 --no-requeue \
      --dependency=afterok:<smoke> tests/run_dion_tests.sbatch; done

**What actually ran** (the plan above was overtaken by the queue and by a storage incident; details in WORKLOG
section 31). The normal partition was saturated (start estimates 10–12 h ahead), so the 33 configurations ran as
11 subsets on the debug partition, selected with `CONFIG_LABELS=<labels>` and a free `CONFIG_SET` name, 2–6
configurations per 30-min job. Outputs and Slurm logs went to capstor
(`C=/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-22-codec-two-clock/{dbg,logs}`), because two iopsstor
OSTs stalled; the CSVs were copied to `data/raw` afterwards.

    CONFIG_SET=<name> CONFIG_LABELS=<labels> OUT=$C/dbg sbatch --account=d135 --job-name=mbcscs-twoclock-<name> \
      --partition=debug --nodes=1 --time=00:30:00 --no-requeue --output=$C/logs/%x-%j.log tests/run_dion_tests.sbatch

| job | set: configurations | elapsed | state |
|---|---|---|---|
| 5688864 | smoke, all 33, 2 matrices, 22 steps | 3:05 | FAILED in self-test 2 (T(k 1) = R0 bitwise): per-bin sums used `torch.bincount` with weights, not deterministic on CUDA. Fixed with one masked fp64 sum per bin (`binsum_det`) |
| 5688878 | smoke, as above | 11:09 | COMPLETED, all 6 self-tests PASS; R0 = `capscale_smoke` in 176 rows / 3344 values |
| 5688953 | dA1: R0, E × 5 | 30:06 | TIMEOUT (iopsstor stall on every CSV rewrite); output not used |
| 5689046 | dA1: R0, E × 5 | 18:03 | COMPLETED |
| 5689545 | dT2a: T:k2:h1 burst, hold | 18:13 | COMPLETED |
| 5689588 | d1: T:k2:h5 burst, hold; T:k4:h1:hold | 20:16 | COMPLETED |
| 5689603 | d2: Tx:k2:h1 burst, hold; Tx:k4:h1:hold | 20:02 | COMPLETED |
| 5689611 | d3: A2 × 3 | 16:17 | COMPLETED |
| 5689623 | d4: T:k4:h1:burst; T:k8:h1 burst, hold | 18:29 | COMPLETED |
| 5689642 | d5: T:k4:h5 burst, hold; T:k8:h5:hold | 15:16 | COMPLETED |
| 5689963 | d6: Tx:k4:h1:burst; Tx:k8:h1 burst, hold | 20:55 | COMPLETED |
| 5690266 | d7: Tx:k2:h5 burst, hold; Tx:k4:h5:hold | 15:53 | COMPLETED |
| 5690274 | d8: Tx:k4:h5:burst; Tx:k8:h5 burst, hold | 14:53 | COMPLETED |
| 5690286 | d9: T:k8:h5:burst | 8:02 | COMPLETED |

Every completed job has 8 of 8 processes DONE and no warning other than the pynvml deprecation notice. The full jobs
in the normal queue (5688865–5688869, 5688879–5688883, 5689047–5689051) were cancelled while pending and never ran.

**Cost of the replay.** 3.83 node-h (`sacct`), of which 0.55 node-h went to the failed smoke and the timed-out
subset. The plan's worst case was 5.5 node-h.

Summary (login node, after the jobs):

    cd analysis/2026-12-22-codec-two-clock
    python3.11 scripts/summarize_twoclock.py data/smoke data/smoke_summary --ref ../2026-12-15-codec-basis-predictor/data/capscale_smoke
    python3.11 scripts/summarize_twoclock.py data/raw data/summary --ref ../2026-12-15-codec-basis-predictor/data/capscale_raw
    python3.11 scripts/test_summarize_twoclock.py

Only set dA1 contains R0, so S.0's cross-set check has nothing to compare; R0 against capscale is the regression.

## Results of the replay (stage 1)

Full tables: `data/summary/tables.md` (S.0–S.6). All numbers below are steady state (coded steps 20–43), window
1000 / window 450, all 122 parts. Errors are relative: one-step = |Ô − O₁| / |O₁| (coded momentum, exact gradient),
shadow = |Ô − O*| / |O*| against the update of the exact-momentum run. f = |Σ dO|² / Σ |dO|² over the 44 coded steps
(1 = independent errors, < 1 = errors that cancel over steps). X = shadow² · f.

**Regression.** R0 equals capscale's `a1.41:k1:ef` (job 5650773) in all 368 rows and 6992 values, bit for bit.

### 1. Does B need its basis? (A1, A2)

| config | bits/value | e_G | one-step | shadow | f | X |
|---|---|---|---|---|---|---|
| R0 = B 1.414 + EF | 1.406 / 1.451 | 0.336 / 0.229 | 0.717 / 0.691 | 0.578 / 0.557 | 1.65 / 1.57 | 0.550 / 0.486 |
| A1 E:a0.707 | 2.381 / 2.371 | 0.220 / 0.214 | 0.641 / 0.702 | 0.511 / 0.559 | 2.34 / 2.37 | 0.610 / 0.738 |
| A1 E:a1 | 1.995 / 1.989 | 0.319 / 0.309 | 0.793 / 0.864 | 0.632 / 0.687 | 2.88 / 3.01 | 1.15 / 1.42 |
| A1 E:a1.41 | 1.656 / 1.654 | 0.473 / 0.458 | 0.965 / 1.042 | 0.768 / 0.829 | 3.51 / 3.78 | 2.07 / 2.60 |
| A1 E:a2 | 1.375 / 1.376 | 0.748 / 0.725 | 1.162 / 1.236 | 0.922 / 0.980 | 4.30 / 4.74 | 3.65 / 4.54 |
| A1 E:a2.83 | 1.159 / 1.160 | 1.494 / 1.457 | 1.417 / 1.470 | 1.121 / 1.162 | 5.46 / 6.00 | 6.86 / 8.11 |
| A2:m0.707 | 1.720 / 1.903 | 0.286 / 0.184 | 0.647 / 0.629 | 0.519 / 0.504 | 1.65 / 1.56 | 0.445 / 0.397 |
| A2:m1 | 1.470 / 1.612 | 0.338 / 0.231 | 0.809 / 0.793 | 0.647 / 0.634 | 2.33 / 2.25 | 0.976 / 0.905 |
| A2:m1.414 | 1.282 / 1.367 | 0.440 / 0.318 | 1.003 / 0.994 | 0.799 / 0.791 | 3.21 / 3.24 | 2.05 / 2.03 |

- **A1 (uniform + EF) at B's rate is much worse.** Interpolated in ln α, A1 reaches 1.42 bits at α = 1.892 / 1.893.
  There its shadow error is 0.898 / 0.956, which is 1.55 × / 1.72 × R0's, and its one-step error is 1.58 × / 1.75 ×.
  Its errors also cancel less over steps: f is 4.3–4.7 at α 2 against 1.6 for R0.
- **A1 only matches B's shadow error at about 1 bit more**: E:a0.707 has shadow 0.511 / 0.559 at 2.38 / 2.37 bits.
- **Why A1 falls off so fast.** With EF the quantizer codes X = A + r, and its step is α · rms(X). The residual
  therefore enlarges its own step: |r|/|A| = α / √(12 − α²). The measured |r|/|A| is 0.209, 0.302, 0.447, 0.707 and
  1.414–1.419 for the five α, against 0.208, 0.302, 0.447, 0.707 and 1.414 from the formula. The loop diverges at
  α = √12. B's noise cap bounds the step, so B does not have this feedback.
- **A1's error is white in N's basis.** Its share of |dN|² per rank bin is the same for every α (0.2%, 1.1%, 1.3%,
  4.1%, 6.4%, 18.5%, 27.2%, 41.2%, window 1000), close to the share of coefficients in each bin. The top bins are
  coded more accurately than under B (rank 1: 0.034 against 0.180 at α 2), the bottom half far worse (2.55 against
  0.79).
- **A2 (peel + entrywise) is between the two, and outside the 0.1-bit condition.** At R0's shadow error A2 needs
  1.600 / 1.776 bits, that is **+0.19 / +0.33 bits** over R0. Against B's cap-scale curve at each A2 point's own
  shadow error the difference is +0.10 to +0.37 bits. So the basis is worth 0.2–0.3 bits in the bulk too, not only
  in the head. **I2 is not run** (the brief's condition was within 0.1 bits).

### 2. Can the bulk run on a slower clock? (T, Tx)

**Read this section together with the in-loop smokes below: in training, a 1% head fails at once at every k, and
only k = 2 with a 5% head survives the first 15 steps. The replay numbers here are correct as update errors, but they
did not predict that.**

| config | bits/value | e_G | \|acc\|/\|A\| | one-step | shadow | f | X | model g |
|---|---|---|---|---|---|---|---|---|
| R0 | 1.406 / 1.451 | 0.336 / 0.229 | 0 | 0.717 / 0.691 | 0.578 / 0.557 | 1.65 / 1.57 | 0.550 / 0.486 | 0.0040 |
| T:k2:h1:burst | 0.713 / 0.722 | 0.455 / 0.391 | 0.36 / 0.32 | 0.831 / 0.854 | 0.750 / 0.768 | 0.85 / 0.75 | 0.480 / 0.446 | 0.0044 / 0.0049 |
| **T:k2:h1:hold** | **0.712 / 0.717** | 0.419 / 0.379 | 0.36 / 0.32 | 0.806 / 0.830 | **0.719 / 0.739** | 0.63 / 0.61 | 0.326 / 0.335 | 0.0037 / 0.0042 |
| T:k4:h1:burst | 0.346 / 0.345 | 0.478 / 0.416 | 0.60 / 0.51 | 0.784 / 0.804 | 0.859 / 0.874 | 1.14 / 1.10 | 0.838 / 0.839 | 0.0055 / 0.0062 |
| T:k4:h1:hold | 0.346 / 0.345 | 0.409 / 0.371 | 0.59 / 0.51 | 0.766 / 0.785 | 0.838 / 0.850 | 1.07 / 1.08 | 0.751 / 0.781 | 0.0050 / 0.0058 |
| T:k8:h1:burst | 0.188 / 0.185 | 0.487 / 0.435 | 0.89 / 0.77 | 0.723 / 0.739 | 0.989 / 1.002 | 2.20 / 2.20 | 2.15 / 2.21 | 0.010 / 0.012 |
| T:k8:h1:hold | 0.187 / 0.185 | 0.392 / 0.364 | 0.89 / 0.76 | 0.718 / 0.733 | 1.003 / 1.009 | 2.54 / 2.54 | 2.56 / 2.58 | 0.011 / 0.013 |
| T:k2:h5:burst | 0.758 / 0.770 | 0.411 / 0.315 | 0.30 / 0.25 | 0.822 / 0.836 | 0.735 / 0.747 | 0.89 / 0.78 | 0.480 / 0.436 | 0.0044 / 0.0047 |
| T:k2:h5:hold | 0.758 / 0.769 | 0.379 / 0.296 | 0.30 / 0.25 | 0.797 / 0.812 | 0.706 / 0.718 | 0.62 / 0.59 | 0.311 / 0.303 | 0.0036 / 0.0040 |
| T:k4:h5:burst | 0.414 / 0.418 | 0.430 / 0.339 | 0.51 / 0.42 | 0.780 / 0.793 | 0.837 / 0.849 | 1.11 / 1.08 | 0.775 / 0.774 | 0.0052 / 0.0058 |
| T:k4:h5:hold | 0.413 / 0.418 | 0.375 / 0.295 | 0.50 / 0.42 | 0.764 / 0.773 | 0.820 / 0.827 | 1.03 / 1.02 | 0.690 / 0.700 | 0.0048 / 0.0054 |
| T:k8:h5:burst | 0.264 / 0.268 | 0.436 / 0.352 | 0.76 / 0.64 | 0.726 / 0.734 | 0.962 / 0.971 | 2.10 / 2.10 | 1.94 / 1.98 | 0.0092 / 0.011 |
| T:k8:h5:hold | 0.264 / 0.268 | 0.362 / 0.291 | 0.76 / 0.63 | 0.723 / 0.725 | 0.979 / 0.982 | 2.43 / 2.41 | 2.33 / 2.32 | 0.011 / 0.012 |
| Tx:k2:h1:burst | 0.020 / 0.023 | 0.380 / 0.340 | 0.27 / 0.26 | 0.656 / 0.696 | 0.549 / 0.585 | 0.30 / 0.40 | 0.089 / 0.136 | 0.0020 / 0.0026 |
| Tx:k2:h1:hold | 0.020 / 0.023 | 0.382 / 0.354 | 0.27 / 0.26 | 0.676 / 0.712 | 0.567 / 0.601 | 0.52 / 0.66 | 0.167 / 0.238 | 0.0024 / 0.0031 |
| Tx:k4:h1:burst | 0.021 / 0.024 | 0.420 / 0.372 | 0.45 / 0.40 | 0.735 / 0.756 | 0.699 / 0.715 | 0.56 / 0.64 | 0.273 / 0.326 | 0.0031 / 0.0037 |
| Tx:k4:h1:hold | 0.021 / 0.024 | 0.392 / 0.358 | 0.45 / 0.39 | 0.738 / 0.759 | 0.729 / 0.742 | 1.02 / 1.14 | 0.540 / 0.625 | 0.0041 / 0.0050 |
| Tx:k8:h1:burst | 0.022 / 0.024 | 0.440 / 0.395 | 0.70 / 0.60 | 0.751 / 0.770 | 0.851 / 0.855 | 1.30 / 1.36 | 0.944 / 0.994 | – |
| Tx:k8:h1:hold | 0.022 / 0.024 | 0.386 / 0.357 | 0.69 / 0.59 | 0.756 / 0.773 | 0.916 / 0.915 | 2.13 / 2.20 | 1.79 / 1.84 | – |

Tx's bits count the head only (the unquantized bulk is free in that bookkeeping). The six Tx rows at h = 5% are in
`tables.md`: within 0.01 of the h = 1% rows in shadow error. "model g" is the two-term fit of 2026-12-09,
g = 0.0025 · X′ + 0.0039 · Y′, scaled so that R0 gives +0.0040. **It is a model, not a measurement**; in training
B:1.4 + EF measured +0.0023 ± 0.0002 over steps 901–1000.

- **The bits fall as 1/k.** k = 2 halves the rate (0.71 bits), k = 4 quarters it (0.35), k = 8 gives 0.19. The head
  costs 0.02 bits per value at h = 1% and 0.10 at h = 5%.
- **The shadow error rises by 24–33% at k = 2**, 45–53% at k = 4 and 73–81% at k = 8 (hold; burst is 4–5 points
  worse at k = 2 and 4, about equal at k = 8).
- **The errors cancel over steps at k = 2.** f falls from 1.6 to 0.6 (hold), so X = shadow² · f is 0.33 against R0's
  0.55 / 0.49. At k = 4, f is about 1 and X is 1.4–1.6 × R0's. At k = 8, f is 2.5 and X is 4.7–5.3 × R0's.
- **At k = 2 the slow clock by itself costs nothing in shadow error.** With the bulk unquantized (Tx) the shadow
  error is 0.549 / 0.585 (burst), against R0's 0.578 / 0.557. All of T's extra error at k = 2 comes from quantizing
  the two-step sum of the bulk at the same α. At k = 4 the clock is most of it (Tx 0.70–0.74 of T's 0.84–0.87),
  and at k = 8 nearly all (0.85–0.92 of 0.99–1.01).
- **hold against burst.** With quantization hold is better at k = 2 and 4 in every column. Without quantization (Tx)
  it is the other way round (0.567 against 0.549 at k = 2, 0.916 against 0.851 at k = 8). I have not analysed why.
- **h = 5% instead of 1%** costs 0.05 bits at k = 2 (0.07–0.08 at k = 4 and 8) for a 2–3% lower shadow error. Not
  worth it at k = 2.
- **Where the two-clock error sits** (window 1000, |dN_b|/|N_b| per rank bin of the true N; `tables.md` S.5):

  | config | rank 1 | to 1% | 1–2% | 2–5% | 5–10% | 10–25% | 25–50% | 50–100% |
  |---|---|---|---|---|---|---|---|---|
  | R0 | 0.180 | 0.271 | 0.368 | 0.395 | 0.425 | 0.473 | 0.573 | 0.785 |
  | T:k2:h1:hold | 0.178 | 0.359 | 0.729 | 0.693 | 0.657 | 0.661 | 0.718 | 0.886 |
  | T:k4:h1:hold | 0.173 | 0.389 | 0.810 | 0.795 | 0.767 | 0.771 | 0.825 | 0.993 |
  | Tx:k2:h1:burst | 0.183 | 0.331 | 0.664 | 0.618 | 0.565 | 0.543 | 0.550 | 0.619 |
  | A1 E:a2 | 0.034 | 0.210 | 0.443 | 0.649 | 0.883 | 1.216 | 1.715 | 2.546 |
  | A2:m1 | 0.178 | 0.262 | 0.259 | 0.288 | 0.352 | 0.456 | 0.626 | 0.940 |

  The head bins are untouched. The largest relative loss is in the bins just below the head (1–2% and 2–5%: 0.37 →
  0.73), and it is there without quantization too (0.66). The bottom half changes least (0.79 → 0.89).
- **Unexplained.** T's one-step error falls with k (0.83 → 0.78 → 0.72, burst) while its shadow error rises. I have
  not analysed this; the one-step measure compares against the update from the same coded momentum, so it does not
  see the staleness that the momentum has already absorbed.

### Decisions for the in-loop runs (stage 2)

- **I1: `XDC_CODEC=E:1.89` + EF** (1.42 bits in the replay). The replay predicts a 1.55–1.72 × larger shadow error
  than B:1.4 + EF at the same bits.
- **I2: not run** (A2 is +0.19 / +0.33 bits from R0 at equal shadow error).
- **I3, first pick: `XDC_CODEC=B:1.4` + EF + `XDC_CODEC_CLOCK=2:1:hold`** (0.71 bits in the replay, half of B's). It was
  the only two-clock point whose model estimate (+0.0037 / +0.0042) stays at B:1.4 + EF's own (+0.0040). **Its
  15-step smoke overturned this pick; the full run is at `2:5:hold`** (next section).

## Results of the in-loop runs (stages 2 and 3)

Setup: 0.8B, steps 501 → 1000 from the control 5566130's checkpoint at step 500, 2 nodes, same batches in the same
order as the control (so the train loss can be paired step by step). Command = 5598743's (B:1.4 + EF) with another
codec. Reference row: B:1.4 + EF, 5598743.

### What the 15-step smokes already show

Every configuration first ran steps 501–515 on the debug partition (2 nodes, about 8.5 min, 0.28 node-h each). All
seven smokes pass the checks: the loss at step 501 equals the control's to every printed digit (2.941169), and
`mom_mismatch` (and `basis_mismatch` for B) is 0 in every row that carries it. Paired lm-loss gap against the
control (`scripts/smoke_gaps.py`, run from the repo root; the reference column is the first 15 steps of the full run
5598743, which an earlier smoke of the same configuration reproduced exactly):

| step | B:1.4+EF | E:1.89+EF | 2:1:hold | 2:1:burst | **2:5:hold** | 4:1:hold | 4:5:hold | 8:5:hold |
|---|---|---|---|---|---|---|---|---|
| 503 | −0.0024 | −0.0047 | +0.0005 | +0.0005 | −0.0098 | +0.0005 | −0.0098 | −0.0098 |
| 504 | −0.0032 | −0.0057 | +0.0160 | +0.0314 | −0.0005 | +0.0148 | +0.0026 | +0.0026 |
| 505 | −0.0031 | −0.0053 | +0.0442 | +0.0426 | −0.0014 | +0.0286 | +0.0124 | +0.0125 |
| 506 | −0.0038 | −0.0071 | −0.0017 | +0.0053 | −0.0042 | +0.0337 | +0.0093 | +0.0197 |
| 507 | −0.0044 | −0.0084 | +0.0521 | +0.0554 | −0.0004 | +0.0661 | +0.0104 | +0.0303 |
| 508 | −0.0043 | −0.0089 | +0.0163 | +0.0018 | −0.0043 | +0.1214 | +0.0248 | +0.0413 |
| 509 | −0.0047 | −0.0088 | +0.0301 | +0.0163 | +0.0013 | +0.1937 | +0.0378 | +0.0524 |
| 510 | −0.0049 | −0.0095 | +0.0110 | +0.0068 | −0.0035 | +0.0843 | +0.0248 | +0.0443 |
| 511 | −0.0039 | −0.0091 | +0.0428 | +0.0228 | +0.0030 | +0.1150 | +0.0313 | +0.0458 |
| 512 | −0.0052 | −0.0115 | +0.0143 | +0.0064 | −0.0051 | +0.2072 | +0.0438 | +0.0545 |
| 513 | −0.0060 | −0.0139 | +0.0252 | +0.0177 | −0.0035 | +0.3378 | +0.0618 | +0.0669 |
| 514 | −0.0070 | −0.0151 | +0.0154 | +0.0087 | −0.0049 | +0.2728 | +0.0467 | +0.0891 |
| 515 | −0.0076 | −0.0139 | +0.0394 | +0.0287 | +0.0009 | +0.2554 | +0.0512 | +0.1117 |
| **mean 502–515** | −0.0043 | −0.0087 | **+0.0218** | +0.0175 | **−0.0023** | **+0.124** | +0.025 | +0.040 |
| mean 506–515 | −0.0052 | −0.0106 | +0.0245 | +0.0170 | −0.0021 | +0.169 | +0.034 | +0.056 |
| bits/value | 1.42 | 1.41–1.42 | 0.76 | 0.78 | 0.78 | 0.39 | 0.40 | 0.20 |
| job | 5598743 | 5690622 | 5690621 | 5690917 | 5690875 | 5690865 | 5690937 | 5690938 |

(The loss printed at step t is measured before update t, so the gap at t reflects the updates up to t − 1. Bits:
total bits over total values of the coded steps in the smoke; these are start-up values, the replay's steady state is
0.71–0.72 for 2:1, 0.76–0.77 for 2:5, 0.35 for 4:1, 0.41–0.42 for 4:5, 0.26–0.27 for 8:5.)

- **With a 1% head the two clocks raise the loss at once.** `2:1:hold` sits at +0.022 against −0.004 for B:1.4 + EF,
  and it alternates with the clock: +0.03 to +0.05 after a head-only update, −0.002 to +0.016 after a send. It does
  not decay over the 14 steps. `2:1:burst` is similar (+0.018). `4:1:hold` climbs through each head-only stretch
  and reaches +0.26 to +0.34 by step 515.
- **With a 5% head and k = 2 the early loss is within +0.003 of B:1.4 + EF**, at 55% of its bits. No step is outside
  −0.010 … +0.003 and there is no alternation.
- **With a 5% head, k = 4 and k = 8 still fail** (+0.025 and +0.040, both growing from step to step), though far less
  badly than k = 4 with a 1% head.
- **The replay did not predict this.** Its update errors are right: split by clock phase the replay gives shadow e_O
  0.544 on send steps and 0.859 on head-only steps for `T:k2:h1:hold`, and training shows 0.52–0.56 and 0.82–0.85.
  But its summary rated h = 5% only 2–3% better than h = 1%, and the two-term loss model put `2:1:hold` at B's own
  gap. The replay is open loop: it follows the recorded trajectory, so it cannot see what a stale update does to
  the next gradient. The low f of the two-clock runs, which I read above as "errors cancel over steps", is the
  signature of an error with the clock's period, not a benefit.
- **Reading (hypothesis, not tested further).** Muon's msign gives every direction a full-size step, and the next
  gradient carries the curvature response to that step. The response reaches down to about the top 5% of the
  spectrum. If those bins are on the slow clock, the same stale directions are stepped along on consecutive steps and
  the correction arrives late. The replay's per-bin table had the pointer: under two clocks the largest relative loss
  in N is in the 1–2% and 2–5% bins (0.37 → 0.73), with or without quantization.
- **In-loop, burst is slightly better than hold at h = 1%** (+0.018 against +0.022), the reverse of the replay's
  ranking.

**Consequences.** I3 runs at **`XDC_CODEC_CLOCK=2:5:hold`** (full run 5690936). The `2:1:hold` full run (5690624) was
cancelled before it started: at +0.022 with no decay against a pass limit of +0.005 it would have spent 3.5 node-h
on confirming a failure. A full run at k = 4 (5690866) was cancelled for the same reason. So for h = 1% and for
k ≥ 4 the evidence is the 15-step smokes only.

### Full runs (501 → 1000)

Both runs waited 44–45 h in the normal queue, started together on 2026-12-24 at 04:56 and COMPLETED: I1 = 5690625
(`E:1.89` + EF, 1:16:47), I3 = 5690936 (`B:1.4` + EF + `2:5:hold`, 1:31:33); 2 nodes each, 5.61 node-h together.

| run | bits/value | paired train gap 901–1000 | slope 801–1000 per 100 steps | validation at 1000 (Δ to control 2.4311) | shadow e_O | f | e_O²·f |
|---|---:|---:|---:|---:|---:|---:|---:|
| B:1.4 + EF (reference, 5598743) | 1.417 | +0.0023 ± 0.0002 | +0.0011 ± 0.0002 | 2.4350 (+0.0039) | 0.571 | 2.51 | 0.82 |
| **I1** `E:1.89` + EF (5690625) | 1.422 | **+0.0199 ± 0.0002** | +0.0033 ± 0.0002 | 2.4515 (+0.0203) | 0.870 | 8.54 | 6.46 |
| **I3** B:1.4 + EF + `2:5:hold` (5690936) | **0.772** | **+0.0040 ± 0.0001** | +0.0005 ± 0.0002 | 2.4357 (+0.0046) | 0.687 | 0.50 | 0.24 |

(Bits: total bits over total values of all coded steps 502–1000; over 901–1000 they are 1.412 / 1.424 / 0.770. Gap
and slope: per-step train lm loss minus the control's on the same batch, ± Newey-West s.e. with lag 10. Shadow e_O:
rms over the steps. f = |Σ dO|² / Σ|dO|² over the 499 coded steps.)

**Checks, all three runs.** The loss at step 501 equals the control's exactly (gap 0). `mom_mismatch` is 0 in every
row that carries it, and `basis_mismatch` is 0 for the two B runs. 499 coded steps (502–1000), 500 logged steps, no
traceback, no skipped or nan iteration. I recomputed the gaps, their s.e. and the shadow errors from
`data/inloop/inloop_gap.csv` and `<label>/inloop_steps.csv` with separate code and get the same numbers.

Paired gap per 50 steps (`data/inloop/gap_blocks.md`):

| steps | B:1.4 + EF | I1 | I3 |
|---|---:|---:|---:|
| 501–550 | −0.0066 | −0.0126 | −0.0014 |
| 551–600 | −0.0071 | −0.0094 | −0.0011 |
| 601–650 | −0.0048 | −0.0019 | −0.0001 |
| 651–700 | −0.0028 | +0.0044 | +0.0007 |
| 701–750 | −0.0010 | +0.0096 | +0.0024 |
| 751–800 | −0.0003 | +0.0132 | +0.0029 |
| 801–850 | +0.0007 | +0.0154 | +0.0032 |
| 851–900 | +0.0015 | +0.0174 | +0.0035 |
| 901–950 | +0.0021 | +0.0193 | +0.0040 |
| 951–1000 | +0.0025 | +0.0204 | +0.0041 |

**Verdict I1: yes, B needs its basis. Uniform + EF is 8.7 × worse than B:1.4 + EF at equal bits.**

- At 1.422 against 1.417 bits the gap over 901–1000 is +0.0199 against +0.0023. The paired difference I1 − B is
  +0.0176 ± 0.0002. Validation says the same: +0.0203 against +0.0039.
- The difference is still growing: I1's slope is +0.0033 per 100 steps, three times B's, so +0.0176 is the value at
  step 1000, not a final one.
- The update error is 1.52 × B's (shadow e_O 0.870 against 0.571); the replay had said 1.55–1.72 ×. So the replay
  had the error right here.
- What the replay did not have is f: 8.5 against 2.5. With B, error feedback makes the error cancel over steps; with
  the uniform quantizer at this step size much less of it cancels. I have not looked into why.
- The early dip (I1 below the control until about step 650, down to −0.013) is deeper than B's. The dip itself is
  unexplained since 2026-12-09, and it is why the 15-step smoke (−0.009) said nothing about the end.

**Verdict I3: PASS. Two clocks with a 5% head and k = 2 hold the loss at 0.77 bits, 54% of B's rate.**

- Gap 901–1000 +0.0040 (limit +0.005), slope 801–1000 +0.0005 per 100 steps (limit +0.001), 0.772 bits (limit 0.8).
- Against B:1.4 + EF it costs +0.0017 ± 0.0001 in the train gap over 901–1000 (+0.0022 over 801–900) and +0.0007
  in validation, for 0.645 bits per value less. The gap rises more slowly than B's at the end (+0.0005 against
  +0.0011 per 100 steps).
- Rate per phase: 1.458 bits on send steps, 0.089 bits on head-only steps; 249 of the 499 coded steps are sends.
- Error per phase: shadow e_O 0.527 on send steps and 0.816 on head-only steps (one-step error 0.70 and 0.84).
- The loss barely follows the clock: over 801–1000 the gap is +0.0035 at the steps after a send and +0.0039 at the
  steps after a head-only update. With the 1% head the smoke showed +0.03 to +0.05 after head-only updates.
- **How firm.** This is one run of 500 steps. The margin to the gap limit is 0.001, and the 2026-12-09 rerun of the
  reference put the run-to-run scatter of such a gap at 0.0006–0.0007 per run. So "passes" and "costs about 0.002
  against B" are each about 1.5–2 such scatters wide, not more. The gap also still rises slowly at step 1000.
- For the 1% head and for k ≥ 4 the evidence stays the 15-step smokes above; none of them had a full run.

**The loss model does not order the three runs.** With g = 0.0025 · e_O²·f + 0.0039 · e_O,1² (the 2026-12-09 fit;
one-step error e_O,1 = 0.707 / 1.092 / 0.775), the model gives +0.0040 / +0.0208 / +0.0029 against measured
+0.0023 / +0.0199 / +0.0040. It gets I1 (the model is for the saturated level, and I1 is still rising). It puts I3
below B, and I3 is above B. I3's e_O²·f is 0.24, 3.5 × below B's, because its f is 0.50: that low f is the clock's
period in the error, as in the smokes, and it does not buy a lower loss.

**Unexplained, as they are.** (1) Why uniform + EF has f = 8.5. (2) Why a 5% head is enough at k = 2 and a 1% head
is not; the reading in the smoke section is a hypothesis. (3) The early dip, deeper for I1 and almost absent for I3.

The table and the verdicts come from `scripts/inloop_table.py` (output `data/inloop/inloop_table.md`), which also
reproduces every documented number of the reference run:

    cd /iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS
    R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
    L=logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1
    python3.11 analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py $L-gdp2-max1000-ppmon-5566130.log \
      B1.4ef_ref=$R-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun:$L-xdcB1.4ef-gdp2-max1000-ppmon-from500-rerun-5598743.log \
      I1=$R-xdcE1.89ef-gdp2-max1000-ppmon-from500:$L-xdcE1.89ef-gdp2-max1000-ppmon-from500-5690625.log \
      I3=$R-xdcB1.4ef-ck2h5h-gdp2-max1000-ppmon-from500:$L-xdcB1.4ef-ck2h5h-gdp2-max1000-ppmon-from500-5690936.log

### Cost

14.52 node-h in all by `sacct` (brief: 18 node-h worst case; cap 100): replay bench and unit test 3.90, 15-step
in-loop smokes 5.01 (of which 3.0 lost to the storage incident below), the two full runs 5.61.

### Storage incident

Three earlier 15-step smokes (5689095, 5689743, 5689750; 3.0 node-h) timed out before their first training step:
two iopsstor storage targets (OSTs 7 and 11, 98–99% full) stalled reads in bursts between about 02:10 and 07:40, and
nearly every training data file has stripes on them. Details and the probes are in WORKLOG section 31.

## Files

- `scripts/twoclock.py`: the replay bench and its self-tests (GPU job).
- `scripts/summarize_twoclock.py`: the summary, writing `tables.md` (S.0–S.6).
- `scripts/test_summarize_twoclock.py`: the summarizer test on fabricated CSVs.
- `scripts/inloop_table.py`: the in-loop results table and verdicts (login node), outputs in `data/inloop/`.
- `data/smoke`, `data/raw`: job outputs, `twoclock_{steps,kinds}_<set>_w<w>_p<p>.csv` (`data/raw`: the 11 debug subsets,
  copied from capstor); `data/smoke_summary`, `data/summary`: `tables.md`.
