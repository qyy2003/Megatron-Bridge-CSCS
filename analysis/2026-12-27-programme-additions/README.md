# Programme additions (brief F of the paper programme, 2026-12-27)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief F: four additions" and "Predictions for brief F".
Launcher: `scripts/launch_f.sh <name>[-smoke]` (F1, F3, F4), `scripts/launch_f2.sh` (F2, written by the worker).
Watchdog for these jobs: `analysis/2026-12-24-horizon-seeds/scripts/watchdog.py` with a per-job limit
(`gapstop=<x>` in the jobs file), second instance, pid 193751 on daint-ln003, directory
`/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-27-programme-additions/`.

Status (2026-12-27 23:55): **brief F is complete** (F1–F4, 11 runs; results below). Node-hours of brief F: 49.1
(runs 46.85, smokes and unit test 2.22).

## Stage 0 (2026-12-27 11:18, login node, read-only)

Nothing missing. Step-500 checkpoints of the seed-0 control 5566130, of the seed controls 5708350 (4321) and
5708354 (8765) and the 9B step-500 checkpoint of 5567307 are present; snapshots `src-5a34f5648819`,
`src-697cf3632dc7`, `src-8f2d4a940ec5` are present; the blend file is present. iopsstor OSTs 78–85% full, a 4 MB
write test took 1 ms.

## Jobs

| Part | Run | Job | Settings | State |
|---|---|---|---|---|
| F1 | seed 4321, `N:T:0.05` | 5725926 | `launch_f.sh s4321-NT0.05`: `rng.seed=4321`, from 5708350's step 500, `src-5a34f5648819`, 2 nodes × 2:30; pair 5708350 | COMPLETED 12-27 13:17–14:45 (1:24:44, 2.82 node-h); not stopped by the watchdog |
| F1 | seed 4321, `N:L:0.05` | 5725927 | `launch_f.sh s4321-NL0.05` | COMPLETED 12-27 13:17–14:45 (1:25:41, 2.86 node-h); not stopped by the watchdog |
| F1 | seed 0, `N:T:0.0125` | 5725928 | `launch_f.sh NT0.0125`: from 5566130's step 500; pair 5566130 | COMPLETED 12-27 13:17–14:45 (1:24:42, 2.82 node-h); not stopped by the watchdog |
| F1 | seed 0, `N:L:0.0125` | 5725929 | `launch_f.sh NL0.0125` | COMPLETED 12-27 13:17–14:45 (1:25:20, 2.84 node-h); not stopped by the watchdog |
| F1 | seed 0, `N:T:0.8` | 5725930 | `launch_f.sh NT0.8`; stop list at +0.25 | COMPLETED 12-27 13:17–14:45 (1:26:09, 2.87 node-h); not stopped by the watchdog |
| F1 | seed 0, `N:L:0.8` | 5725931 | `launch_f.sh NL0.8`; stop list at +0.25 | COMPLETED 12-27 13:17–14:45 (1:26:30, 2.88 node-h); not stopped by the watchdog |
| F3 (a) | bulk one step late, top 5% on time | 5725934 | `launch_f.sh lag1`: B:1.4 + EF + `XDC_CODEC_LINK=5:acc:lag:1`, `XDC_CODEC_BINS_EVERY=10`, `src-8f2d4a940ec5`, 2 × 2:30 | COMPLETED 12-27 13:17–14:45 (1:30:06, 3.00 node-h); not stopped by the watchdog |
| F3 (b) | top 5% one step late, bulk on time | 5725935 | `launch_f.sh headlag1`: `XDC_CODEC_LINK=5:acc:headlag:1`, otherwise as (a); stop list at +0.15 | COMPLETED 12-27 13:17–14:45 (1:30:15, 3.01 node-h); not stopped by the watchdog |
| F4 | memory smoke 9B `N:L:0.05`, lean, 501–515 | 5725946 | `launch_f.sh 9b-NL0.05-smoke`: debug 4 × 0:30, `src-697cf3632dc7` | COMPLETED 11:29–11:46 (0:16:39, 1.11 node-h), first attempt: 15 steps, no OOM (see below) |
| F4 | 9B `N:T:0.05`, 501 → 800 | 5726043 | `WALLTIME=03:30:00 launch_f.sh 9b-NT0.05`: 4 nodes, lean, `checkpoint.save_interval=800 train.exit_interval=800`; pair 5594477 | COMPLETED 12-27 21:08–23:45 (2:36:33, 10.44 node-h) |
| F4 | 9B `N:L:0.05`, 501 → 800 | 5726044 | `WALLTIME=03:30:00 launch_f.sh 9b-NL0.05` | COMPLETED 12-27 21:08–23:45 (2:36:12, 10.41 node-h) |
| F4 | 0.8B `N:L:0.05` lean, 501–515 (does lean change N's losses?) | 5726095 | `launch_f.sh NL0.05lean-smoke`: debug 2 × 0:30, `src-697cf3632dc7`; compare with 5707437 | COMPLETED 12:07–12:17: 15 steps, clean; not bitwise equal, but within scheme N's own repeat-to-repeat difference (see below) |
| F2 | unit test (`test_xdc_adam.py`, `test_xdc_codec.py` with the new section 24) | 5725954 | worker, from the worktree; code snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-f63c145441cf` | COMPLETED 0:03:39 (debug, 1 node), all passed, 0 FAIL |
| F2 | `SB` + EF smoke, 501–515 | 5726056 | `launch_f2.sh SB-smoke`, `src-be7f6f520a42` (from the worktree) | COMPLETED 0:09:56: loss at 501 exact, skipped / nan 0, mismatch rows 0 of 372, **1.000 bits / value**, shadow e_O 0.576 (`S` smoke: 0.780) |
| F2 | `SB` + EF, 501 → 1,000 | 5726057 | `launch_f2.sh SB`, 2 × 2:30, `afterok:5726056` (met) | COMPLETED 12-27 13:17–14:45 (1:26:39, 2.89 node-h); not stopped by the watchdog |

All submitted scripts: `SUBMIT=0` first, W&B key count 0, node nid006554 excluded after submission.

## Decisions and checks before submitting

**F1.** The four seed-0 scripts are the script of the seed-0 run 5707437 (`N:L:0.05`) except for the time stamp and
the codec string. The two seed-4321 scripts carry the same overrides as the queued seed codec run 5708351
(`rng.seed=4321`, the seed control's step-500 checkpoint). The scheme, the snapshot and both checkpoints' loading
path were smoked in brief B and brief A; the new combination (scheme N on the seed checkpoint) has no smoke of its
own: the debug queue was full (the other session's jobs). The seed codec runs 5708351–5708353 are due before these
two and test the same loading path; if their first step is not exact, I cancel 5725926 / 5725927.
λ = 0.8 is accepted by the code (the only condition is λ ≥ 0).

**F3, look-up.** Asked for: runs of at least 400 steps on the 2-node protocol.
(a) Bulk one step late, head on time (`5:acc:lag:1`): the 2-node run 5713190 (the link campaign's G1) was
cancelled while pending. What exists: the 100-step screen (+0.0041) and G1-fast8 5718734, 444 steps on **8 nodes**
on debug (THEORY_link.md §10.2: +0.004 to +0.005 in every 40-step block to 941, against the reference). Not the
2-node protocol, so (a) is run.
(b) Top 5% one step late (`5:acc:headlag:1`): only the 100-step screen Q3 in pack 5714258 (and K-pack screens
for 2 to 4 steps). (b) is run.
Snapshot: `src-8f2d4a940ec5`, the one on which screen Q3 ran on 2 nodes; the generated script of (b) is that
screen's script except partition, time limit, exit settings, run suffix and the per-bin interval (10 as the
programme's change 5; the link campaign used 5). The screens count as the smokes.

**F4.** Scheme N in lean mode: the code has no refusal and no lean branch that scheme N would miss (N keeps no
symbols; `bits_lowmem` returns 0 for it; the shadow momentum is skipped as for B). Not unit-tested for N; the
smoke is the test that it runs. Whether lean changes N's numbers cannot be read from the 9B smoke; to be checked
on 0.8B (15 steps of `N:L:0.05` with lean against 5707437's steps 501–515) if a debug slot is free. The smoke
script is brief C's passing memory smoke 5709202 except for the codec options. Full runs get
`checkpoint.save_interval=800 train.exit_interval=800`; their time limit comes from the smoke's step time.

**F2.** The main working tree has uncommitted changes of the other session in `patches/optional/xdc-codec`,
`tests/test_xdc_codec.py`, `launch.sh` and `train/pretrain.py`. The external Opus worker therefore developed `SB`
in a separate worktree at commit `ebd4cfe` (`/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/f2-worktree`; `config.sh`
and `logs` are symlinks to the main tree's) and launched from there. Its record: `F2_sb.md`; the diff against
`ebd4cfe`: `f2_sb.patch`. **Keep the worktree until 5726057 has ended** (the job's working directory is in it).
**Not merged into the main tree**, and not checked against the other session's version of the same patch file.

What `SB` is in the code (worker's report; I checked the unit-test log, the smoke's table and the key counts,
not the code line by line): `encode_sb` takes C = the coefficients of gradient + residual in codec B's shared
basis, one scale mean|C_b| per rank bin (8 per part), message coefficient scale · sign(C); bits = one entropy of
the signs over the part + 16 bits per used symbol + 16 bits × 8 scales, i.e. `S`'s count with 8 side values. The
basis is updated as for scheme N. Unit tests (all pass): one bin + identity basis = `S` bitwise (message,
symbols, scale, bits, errors); residual telescoping bitwise; momenta and bases identical on both sides; the bit
count on a synthetic part equals an independent count.

## F4 memory smoke 5725946 (9B, `N:L:0.05`, lean; 2026-12-27 11:29–11:46)

15 steps (501–515), no OOM, no traceback, srun exit 0. Checks: loss at step 501 equal to the control 5594477's to
every printed digit, skipped / nan 0, mismatch rows 0 of 708, injected λ 0.0500 on every logged step; codec memory
12.1–13.7 GiB per rank (B:1.4 + EF lean: 20.9).

Margin rule (lifetime peak allocated + memory outside PyTorch, of 95 GiB; outside = 95 − device free − reserved):

| logged rank | peak allocated | outside PyTorch | left | rule (≥ 8) |
|---|---|---|---|---|
| 0 (stage 0; lines for steps 501–506) | 64.52 | 13.82 | **16.66** | met |
| 15 (last stage; steps 501–506) | 68.30 | 14.84 | **11.86** | met |
| 1–14 (one line each, step 501) | 51.5–63.0 | 11.2–11.8 | 20.2–32.4 | met |

The two peaks are the numbers of brief C's smoke 5709202 (64.52 / 68.30): the lifetime peak is set by the
training step, not by the codec. Limits of this reading: the memory lines stop at step 506 (the code prints the
first steps and then every 50th), so steps 507–515 are covered only by "no OOM"; as in brief C the device itself
is full (node monitor: free memory down to 0.15 GiB, the allocator's cache). The 9B scheme-B run 5709255 with
the same peaks is past step 800 without an OOM.

Step time 31.4 s (steps 506–515; control 22.5 s, B:1.4 + EF lean about 35 s); step 501 was reached 8.5 min after
the start. Full runs: 300 steps ≈ 2:37 + start-up + save → limit 3:30 (the exit deadline is 15 min before the
end), about 11.5 node-h each.

`N:T:0.05` has no 9B smoke of its own: it differs from `N:L:0.05` in the band mask only (same tensors).

## Lean mode and scheme N: smoke 5726095 (0.8B, `N:L:0.05`, lean, steps 501–515)

The losses are **not** equal to the non-lean run 5707437's: step 501 is identical, steps 502–515 differ by up to
0.000156 (rms 0.000088). The same holds without any change: the non-lean smoke 5707431 (`N:T:0.05`) and its full
run 5707434, same snapshot and options, also differ on every step from 502 on, by up to 0.000159 (rms 0.000078).
**Scheme N is not reproducible to the printed digits from one run to the next**, so a bitwise test cannot
separate lean from non-lean. What can be said: the lean run's difference is the size of the repeat difference,
its injected λ is 0.0500 on every step, and its mean gap to the control over 506–515 is −0.002601 against
−0.002601 for the non-lean run. I take lean as leaving scheme N unchanged and let the two 9B runs go ahead.
I wrote before the smoke that I would cancel them "if the losses differ"; that rule assumed scheme N repeats
exactly, which it does not.

Open: where the repeat difference comes from (the noise draw on the GPU or the basis update; not looked into),
and how large it is over a full run. It is a floor under every paired gap of a scheme-N run; over 15 steps it
is about 1e-4 per step against gaps of 0.008 to 0.035 at 901–1,000.

## Results (2026-12-27): F1, F2, F3

All nine runs: loss at step 501 equal to their control's to every printed digit (seed 0: 5566130; seed 4321:
5708350), steps 501–1,000, skipped / nan 0, no traceback, srun exit 0, key count 0, mismatch rows 0 of 12,400,
checkpoint at 1,000. No run reached its stop limit. Gap = paired train-loss difference against the control on the
same batches, ± = Newey-West s.e. (lag 10); slope over 801–1,000 per 100 steps. Tables: `data/run_table_f_seed0.md`,
`data/run_table_f_seed4321.md`, `data/run_table_f_vsB.md`. Node-hours: 26.00 for the nine runs.

### F1 band noise: second seed and four energies

| run | job | gap 901–1,000 | slope | validation gap at 1,000 | injected λ |
|---|---|---|---|---|---|
| seed 4321, `N:T:0.05` | 5725926 | **+0.0078 ± 0.0002** | +0.0006 ± 0.0002 | +0.0091 | 0.0498–0.0501 |
| seed 4321, `N:L:0.05` | 5725927 | **+0.0347 ± 0.0003** | +0.0024 ± 0.0002 | +0.0349 | 0.0500 |
| seed 0, `N:T:0.0125` | 5725928 | +0.0031 ± 0.0001 | +0.0005 ± 0.0002 | +0.0022 | 0.0124–0.0126 |
| seed 0, `N:T:0.05` (5707434) | – | +0.0077 ± 0.0001 | +0.0006 ± 0.0002 | +0.0077 | 0.0500 |
| seed 0, `N:T:0.2` (5707439) | – | +0.0155 ± 0.0001 | +0.0015 ± 0.0002 | +0.0154 | 0.2000 |
| seed 0, `N:T:0.8` | 5725930 | +0.0248 ± 0.0002 | +0.0024 ± 0.0003 | +0.0251 | 0.797–0.80 |
| seed 0, `N:L:0.0125` | 5725929 | +0.0141 ± 0.0001 | +0.0010 ± 0.0003 | +0.0145 | 0.0125 |
| seed 0, `N:L:0.05` (5707437) | – | +0.0351 ± 0.0002 | +0.0025 ± 0.0002 | +0.0360 | 0.0500 |
| seed 0, `N:L:0.2` (5707440) | – | +0.0775 ± 0.0004 | +0.0060 ± 0.0003 | +0.0803 | 0.2000 |
| seed 0, `N:L:0.8` | 5725931 | +0.1521 ± 0.0010 | +0.0138 ± 0.0004 | +0.1603 | 0.799–0.80 |

- **L / T at λ = 0.05: seed 4321 4.45, seed 0 4.56.** The prediction "between 3.5 and 6" holds; the two seeds'
  gaps agree within 0.0004 in both bands.
- **Gap against λ, seed 0** (least squares in log-log over the four energies): top 1% exponent **0.50**
  (prefactor 0.031), residuals as factors 0.90, 1.11, 1.12, 0.90; bottom half exponent **0.57** (prefactor 0.183),
  residuals 0.94, 1.06, 1.06, 0.94. Both fitted exponents are inside the predicted 0.4–0.6, but the residuals
  are not scatter: both curves bend. The exponent between neighbouring energies falls with λ, 0.66 → 0.50 → 0.34
  in the top 1% and 0.66 → 0.57 → 0.49 in the bottom half. One power law does not describe either band over
  this range; at the small end both bands follow the same local exponent (0.66).
- L / T by energy: 4.55, 4.56, 5.0, 6.1 at λ = 0.0125, 0.05, 0.2, 0.8.
- Every slope is positive: no gap is level at step 1,000 (the λ = 0.8 bottom-half run still rises by +0.014
  per 100 steps).
- Floor under these numbers: scheme N does not repeat to the printed digits (section on lean mode above).

### F2 scaled sign in B's basis (`SB` + EF) against entry-wise scaled sign (`S` + EF)

| run | job | bits / value | gap 901–1,000 | gap per 100 steps, 501 → 1,000 | slope | validation gap | shadow e_O (rms) |
|---|---|---|---|---|---|---|---|
| `SB` + EF | 5726057 | 1.000 | **−0.0000 ± 0.0001** | −0.0078 −0.0062 −0.0028 −0.0013 −0.0000 | +0.0011 ± 0.0002 | −0.0006 | 0.574 |
| `S` + EF | 5707572 | 1.001 | +0.0073 ± 0.0003 | +0.0010 +0.0032 +0.0058 +0.0061 +0.0073 | +0.0010 ± 0.0002 | +0.0082 | 0.782 |
| B:1.4 + EF | 5598743 | 1.417 | +0.0023 ± 0.0002 | −0.0069 −0.0038 −0.0006 +0.0011 +0.0023 | +0.0011 ± 0.0002 | +0.0039 | 0.571 |

Paired against B:1.4 + EF on the same batches, per 100 steps: `SB` −0.0009, −0.0024, −0.0021, −0.0024,
**−0.0023 ± 0.0002**; `S` +0.0078, +0.0070, +0.0064, +0.0050, +0.0051 ± 0.0002.

- The prediction "`SB` ≤ +0.005 at 1.0 bit, below `S`" holds: at the same quantizer and rate the spectral basis
  takes the gap from +0.0073 to 0.
- **Not predicted:** `SB` at 1.000 bit is also below B:1.4 + EF at 1.417 bits, by a level 0.0023 from step 601 on,
  with the same shadow error (0.574 against 0.571). I have no explanation. The code was written by the worker;
  I checked its unit-test log (bit count against an independent count, identical momenta), the run's mismatch
  flags and the bits column, not the module line by line. The gap is not level (slope +0.0011, as B's), so "at
  the control's level" is the state at step 1,000, not an end value.

### F3 timing at full length

| run | job | bits / value | gap per 100 steps against the control | paired against B:1.4 + EF, per 100 steps | slope (against B) | validation gap |
|---|---|---|---|---|---|---|
| (a) bulk one step late, top 5% on time (`5:acc:lag:1`) | 5725934 | 1.449 | −0.0023 −0.0004 +0.0035 +0.0048 **+0.0059 ± 0.0001** | +0.0045 +0.0034 +0.0042 +0.0037 **+0.0036 ± 0.0001** | −0.0002 ± 0.0002 | +0.0054 |
| (b) top 5% one step late, bulk on time (`5:acc:headlag:1`) | 5725935 | 1.473 | +0.0668 +0.0629 +0.0573 +0.0532 **+0.0509 ± 0.0004** | +0.0737 +0.0667 +0.0580 +0.0521 **+0.0486 ± 0.0004** | −0.0037 ± 0.0005 | +0.0473 |

- (a) is level at +0.0034 to +0.0045 above B:1.4 + EF over all 500 steps: the prediction "level, +0.002 to
  +0.006" holds, and the 100-step screen's +0.0041 carries to full length.
- (b) is at +0.067 in its first 100 steps (prediction "above +0.05 within 100 steps" holds; the screen had
  +0.077) and then **falls slowly**, to +0.051 at 901–1,000, slope −0.0026 per 100 steps against the control.
  It stayed below the +0.15 stop limit. The head being one step late costs 14 times what the bulk being one
  step late costs at 901–1,000 (+0.0486 against +0.0036 over B).
- Against `MUON_SPECTRAL=nesthead:0.05`: the two runs named in the brief, 5709224 (`nesthead:0.05`) and 5709274
  (`nesthead:0`), have 120 steps (501–620), so only the first block compares. Gap against the control over
  501–600: `nesthead:0.05` +0.0037 ± 0.0005, `nesthead:0` +0.0065 ± 0.0006 (neither has a codec); (a) over B in
  the same block +0.0045 ± 0.0005. A per-100-step comparison beyond step 600 needs a longer `nesthead` run.

### F4 band noise on 9B (`N:T:0.05`, `N:L:0.05`, lean, 501 → 800)

Paired gap against the 9B control 5594477 per 100 steps (± = Newey-West s.e., lag 10; `data/run_table_f4_9b.md`),
beside the 0.8B runs 5707434 / 5707437 against 5566130 over the same windows.

| run | 501–600 | 601–700 | 701–800 | slope 601–800 per 100 |
|---|---|---|---|---|
| 9B top 1% (5726043) | −0.0033 ± 0.0006 | +0.0013 ± 0.0004 | **+0.0046 ± 0.0003** | +0.0032 ± 0.0003 |
| 9B bottom half (5726044) | −0.0002 ± 0.0009 | +0.0087 ± 0.0008 | **+0.0143 ± 0.0004** | +0.0058 ± 0.0004 |
| 0.8B top 1% (5707434) | −0.0019 ± 0.0006 | +0.0034 ± 0.0003 | +0.0063 ± 0.0003 | |
| 0.8B bottom half (5707437) | +0.0044 ± 0.0020 | +0.0215 ± 0.0011 | +0.0288 ± 0.0004 | |

- **L / T over 701–800: 3.1 at 9B** (+0.0143 / +0.0046), **4.6 at 0.8B** (+0.0288 / +0.0063). The prediction
  "L / T ≥ 3" holds, at its edge: with the single-run s.e. the 9B ratio is 3.1 ± 0.2, and the seed runs of brief
  A showed that this s.e. understates a gap's uncertainty 3 to 6 times. The paired difference L − T over 701–800
  is +0.0097 ± 0.0003 at 9B and +0.0225 ± 0.0003 at 0.8B.
- Neither 9B gap is level at step 800 (slopes +0.0032 and +0.0058 per 100 steps), and the top-1% run starts
  below the control, as the 9B codec runs do. The ratio at 701–800 is a ratio of two rising numbers, not of end
  values; at 0.8B the ratio over 701–800 (4.6) equals the one over 901–1,000 (4.56).
- Both gaps are about half the 0.8B gaps at the same step (0.73 and 0.50 times).

Checks, both runs: loss at step 501 equal to the control's to every printed digit, steps 501–800, skipped / nan
0, no traceback, no OOM, srun exit 0, key count 0, mismatch rows 0 of 14,160, injected λ 0.0500 (0.0499 on two
steps of the top-1% run), checkpoint at 800 written. Memory lines to step 800: lifetime peak allocated 68.30 GiB on
the last stage, as in the smoke. Step time 29.0 s (control 22.4 s). Node-hours 10.44 + 10.41 = 20.85.

### Predictions for brief F, outcome

| Prediction | Outcome |
|---|---|
| F1 seed 4321: L / T between 3.5 and 6 | holds: 4.45 (seed 0: 4.56) |
| F1 energies: exponent 0.4–0.6 in both bands | fitted 0.50 and 0.57, inside; but both curves bend (local exponent 0.66 → 0.34 and 0.66 → 0.49), so no single law |
| F2 `SB` ≤ +0.005 at 1.0 bit, below `S` | holds: −0.0000 against +0.0073; also 0.0023 below B:1.4 + EF at 1.417 bits (not predicted, not explained) |
| F3 bulk one late: level, +0.002 to +0.006 above B:1.4 + EF | holds: +0.0034 to +0.0045, +0.0036 at 901–1,000 |
| F3 head one late: above +0.05 within 100 steps | holds: +0.067 over 501–600; then falls to +0.051 |
| F4 9B: L / T ≥ 3 | holds at the edge: 3.1 over 701–800, both gaps still rising |

