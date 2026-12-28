# Brief S5 record: the head from a snapshot of the first k microbatches (2026-12-27)

Worker's record of `BRIEF_S5_head_snapshot.md` (this folder). The build, one unit-test job, one source snapshot, the five
screens D1–D5 prepared and checked with `SUBMIT=0`, the pack's dry run. **Nothing but the unit test was submitted.**

## What was built

| path | change |
|---|---|
| `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` | module `xdc_codec.py` 3453 → 3700 lines (sha256 f6d2bcce…, blob fc7e8a6); header entry "Head from a snapshot (2026-12-27, brief S5 …)". 0002, 0003 unchanged. |
| `train/pretrain.py` | `--xdc-codec-snap phi:r`; `XdcCodecCallback(link_snap=…)`; `XdcCodecCallback.wrap_snap`: the outermost `forward_step` wrapper that calls `xdc_codec.on_forward(model.training, get_num_microbatches())` before every microbatch's forward; `--xdc-codec-snap` without `--xdc-codec` stops. |
| `launch.sh` | `XDC_CODEC_SNAP=<phi>:<r>`: header lines, validation (0 < phi ≤ 1, r > 0; only with `XDC_CODEC_LINK <h>:<mode>:per:1` or `<h>:<mode>:lag:<d>`; not with gap head, catch-up, an extrapolation), run-name tag `-sn<phi>r<r>` after the `-lk` tag (0.875:0.5 → `-sn0.875r0.5`), `SRC_SNAPSHOT` check, `--xdc-codec-snap`. |
| `tests/test_xdc_codec.py` | section 24 (`snap-pure`, `snap-glue`, both in part 2); `run_link(micro=K, state=True)`: K microbatches into the bf16 buffer with `on_forward` before each. |
| `analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh` | new launcher, frame of the campaign's `launch_l3.sh`; ids D1–D5, modes `-screen`, `-fast8`, full. |
| `analysis/2026-12-25-adaptive-link-codec/scripts/screen_line.py` | link cell "head snapshot P:R (k of K; early bits/value, head error x cap, partial batch x cap)" when `--xdc-codec-snap` is on the command line; otherwise unchanged (checked: 10 lines of packs T and V byte-identical). |
| `patches/optional/README.md` | xdc-codec row: one clause for brief S5. |

## What the mode does (`XDC_CODEC_SNAP=<phi>:<r>`)

**Where the snapshot is taken.** `train/pretrain.py` wraps `forward_step`; before every microbatch's forward the codec gets
`model.training` (False in validation: Bridge's `evaluate` calls `model.eval()`; such calls are ignored) and K =
`get_num_microbatches()` of the step (the value the schedule was called with). `set_step` (callback `on_train_step_start`)
restarts the count of a step. At the first microbatch of every training step k = phi K is checked: not an integer → the run
stops (`RuntimeError: … needs k = phi x K microbatches to be an integer, but step N has K = … microbatches per rank`); K changing
within a step also stops. Before the forward of microbatch k + 1 of a coded step (k < K) the backward passes of
microbatches 1..k are done and the gradient buffers hold their sum.

**The reduce-scatter on the copy.** For every bucket of every bucket group (all ranks, in the order of the groups' first
exchange, the same on every rank): `tmp = bucket.grad_data.clone()`, `tmp *= bucket.gradient_scaling_factor`, then
`param_and_grad_buffer.dist_reduce_scatter_func(shard_buffer(tmp)[rank], tmp, op=<the step's reduce_op>, group=<the
intra-instance group>)` — `start_grad_sync`'s arithmetic, on the copy. This rank's shard is kept per bucket with coded
matrices (`rec.snap`, buffer dtype bf16). The buffers are only read; they go on accumulating and the step's own
reduce-scatter is the usual one. In the exchange E = `rec.snap` slice × scale × K / k (units of the codec's A; k = K: E = A
itself, no copy).

**overlap_grad_reduce is on in these runs** (job log of 5718734: `overlap_grad_reduce=True`, bucket_size 40M). The brief
names "overlap on" as a possible blocker; it does not block here: Megatron's `forward_backward_no_pipelining` runs the
first K − 1 microbatches inside `no_sync()` (Bridge sets `config.no_sync_func` to the chunks' `no_sync` when overlapping),
so `register_grad_ready` dispatches no reduce-scatter before the last microbatch's backward; k ≤ K − 1 is always read
before that. Guards that stop the run instead: a bucket group with `grad_reduce_handle` / `grad_reduce_dispatched` set at
snapshot time, a parameter with `main_grad_copy_in_grad_buffer`, `reduce_scatter_with_fp32_accumulation`; and at the
exchange of a coded step, fewer than K counted microbatches or no snapshot (k < K) — e.g. a module run without the wrapper.

**The message** (per coded Muon part, scheme B + EF; per:1 now also takes lag's split path, which gives the same message
bitwise):

- X = A + eps, X_k = E + eps (eps = the residual before this exchange).
- Today's message msg, its head piece head = inv(C_hat · H) as sent (H = rank bins ≤ hb, hb from `<h>`: 5 → bins 0–3), bulk =
  msg − head (fp32): bitwise today's (symbols, steps, dither, bits of the bins outside the head).
- **Step rule:** C_k = fwd(X_k) in the same basis; step per bin r × s_b(X_k), s_b = `b_steps(alpha, rms(X_k), gains, gbar,
  cap)` = min(alpha · rms(X_k) · gbar / g_b, cap_b), the cap √12 ν_b of the previous exchange as used for today's message.
- **Dither stream:** key ("xdcsnap", step, matrix, part, instance), independent of the message's ("xdc", …). Exception:
  phi = 1 and r = 1 use the message's own key, so that case is per:1 / lag:d bitwise (unit test).
- head_s = inv(C_k_hat · H) as sent (bf16); message as sent msg_s = bf16(msg + (head_s − head)): today's message with its
  head piece replaced (= bulk + head_s up to fp32 rounding; exactly msg when head_s = head, see the unit test).
- per:1: the view (what the all-reduce sums) is msg_s. lag:d: head_s of step n + bulk of step n − d (head_s takes the
  place of lag's head piece; for n ≤ d head_s alone).
- eps = X − msg_s: what the last K − k microbatches add to the head goes into the error feedback.
- The head bins' steps (`p.steps`, the dither variance in the next noise estimate) are the snapshot's r × s_b(X_k); D for
  the noise estimate = own msg_s − mean of both msg_s (per:1: the decoded sum; lag: the pure messages' all-reduce, as lag).
  Basis, bins, gains and caps otherwise as per:1 / lag:d. One weight set.
- eA2 (main CSV) = |pre + head_s − head − A|² (pre = today's message before its bf16 rounding).

**First coded steps.** Step 501 (the first after configure) is the exact warm-up as always; the snapshot mode runs from the
first coded step (502) on. With lag:1, step 502 applies head_s alone (no bulk yet).

**Bits and diagnostics.** Main CSV `bits` = today's message outside the head (bins > hb: entropy terms + 16 per bin) + the
snapshot's head symbols (`two_clock_bits` of bins ≤ hb). New `xdc_s_r<rank>.csv` per coded step and part kind: `k`, `K`,
`bits_snap` (crosses early), `bits_rest` (crosses late), `hs2` = |head_s − H(X)|², `dk2` = |H(X_k) − H(X)|² (coefficients,
no quantization: the partial batch alone), `hx2` = |H(X)|², `cap2` = Σ_head n_b cap_b² / 12 (today's allowed error);
hs2 / cap2 should come out near 2 (K / k − 1) + r². The per-bin CSV (`XDC_CODEC_BINS_EVERY`) still describes today's message.

**Memory and time (estimates, not measured).** Persistent: `rec.snap` (one bf16 shard per bucket with coded matrices;
phi < 1 only) ≈ 0.26 GB per GPU at 0.8B on 2 nodes (≈ 0.07 GB on 8), and one int32 matrix of head symbols per coded part
(4 B per coded value: ≈ 0.52 GB on 2 nodes, 0.13 GB on 8); during a snapshot one copy of one bucket's `grad_data` (40M
values, 80 MB). The codec's start-up line includes both in "codec memory". Per coded step: one more intra-instance
reduce-scatter of all gradient buckets (in the forward of microbatch k + 1, on the compute stream, synchronous) and per part
two more fwd / inv in the codec basis and one full-matrix quantization. The earlier screens reached step 600 with ~4 min
of the 26 to spare (pack T 5721795: 9.44 s/step, 26:58 for the pack): the snapshot may cost at most ~2 s per step before a
screen would stop short of 600.

**Without the knob** every number is the L14 module's (unit test against the capstor code snapshot p-3cf1f31759dd, with and
without microbatches); `launch.sh` T1-screen regenerates identical to its stored script but the timestamp.

## Unit test

Command (both attempts; `SNAP` = the code snapshot of the module under test):

    SNAP=<code snapshot> TESTS="tests/test_xdc_adam.py tests/test_xdc_codec.py:1/2 tests/test_xdc_codec.py:2/2" NPROC=2 PARALLEL=1 \
        sbatch --account=d135 --job-name=mbcscs-xdcs5-unit --partition=debug --nodes=1 --time=00:05:00 --no-requeue \
        tests/run_xdc_adam_tests.sbatch

| attempt | job | code snapshot | result | elapsed |
|---|---|---|---|---|
| 1 | 5725894 (accepted at the first try, 11:03) | `p-0fa38610c4eb` (first module) | **FAILED**: 4755 `CHECK PASS` lines, 1 `CHECK FAIL` (rank 0: "5:acc:lag:1 snap 1:1 = 5:acc:lag:1 bitwise"); Adam file and part 1 ALL PASSED | 3:15 |
| 2 | **5726040** (14th try, 11:46; the debug slots were held by other sessions) | `p-2ed5c911f51d` (fixed module) | **ALL PASSED**: 4792 `CHECK PASS` lines (682 Adam file, 2988 part 1, 1122 part 2; both ranks' lines counted), 0 `CHECK FAIL` | 3:26 |

Node-hours (sacct, ElapsedRaw x nodes): 195 + 206 node-s = **0.111 node-h** of 0.25.

**The failure of attempt 1 and its fix.** The first module formed the message as sent as bf16((msg − head) + head_s).
With phi = r = 1 (head_s = head bitwise) that is not exactly msg where an entry of the message is about 2^16 times smaller
than the head piece's entry there (head and bulk cancel): msg − head then loses msg's low bits in fp32. Rank 0's message,
eps and CSV differed from lag:1 at such an entry; the decoded sums, momenta and the head pieces stayed bitwise equal (with
lag the view is head_s + the late bulk, which does not use msg_s). Fix: msg_s = bf16(msg + (head_s − head)), the same
quantity up to fp32 rounding and exactly msg when head_s = head. The test's combined check was split into three (messages /
sums / CSV) and names the number of differing message values. New source and code snapshots were made after the fix.

Logs: `logs/mbcscs-xdcs5-unit-5726040.log`, `logs/unit-5726040-{0,1,2}.log` (attempt 1: `…-5725894…`). Section 24 took
0.1 s + 10.8 s of part 2. What it checked (all on both ranks):
- (a) parse / configure refusals and acceptance; k not an integer (phi 0.75, K = 2) stops the run with the message,
  validation calls are ignored, K followed 4 → 8 (k 3 → 6), a K changing within a step stops; the snapshot's
  reduce-scatter with two ranks in one instance (SUM and AVG) = the sum of the scaled copies to bf16 rounding, the gradient
  buffer bitwise unchanged; refusals of a reduction under way, a main_grad outside the buffer, fp32 accumulation; a run
  without `on_forward` stops at the first coded exchange.
- (b) per:1 and lag:1 with snap 1:1 = per:1 / lag:1 bitwise (messages, eps, views every step, 0 values differ; sums,
  momenta, weights, Adam; every CSV column but bits, bits to 2e-16).
- (c) per:1 with 0.75:0.5 and 0.5:1, lag:1 and lag:2 with 0.75:0.5, per:1 0.75:0.5 with K 4 → 8 (7 steps, K = 4
  microbatches): E = K / k x the test's own copy of the buffer after k microbatches bitwise (and the exact mean of the first
  k microbatch gradients to the bf16 buffer's rounding); today's message and its head piece re-encoded in the test from the
  recorded state bitwise; the snapshot head re-quantized in the test (r x step rule, "xdcsnap" stream) bitwise, head symbols
  bitwise; message as sent = bf16(msg + (head_s − head)) bitwise; eps = A + eps_prev − message as sent bitwise; per:1 view =
  message / 2 in bf16; lag:d view = head_s of n + bulk of n − d, the late bulk = the bulk piece of n − d, none before 1 + d;
  telescoped total (Σ messages + final eps = Σ A, rel ≤ 1e-5); xdc_s rows (k, K, bits_snap + bits_rest = bits, hs2 and dk2
  recomputed); CSV bits = own count; training's own reduced gradient, the uncoded values and the Adam parameter bitwise as
  without the knob every step; first coded step's message = per:1's; Muon weights, momenta, sums, bases identical on both.
- (d) per:1 and lag:1, with and without microbatches = the L14 module bitwise (sums, momenta, weights, Adam, every CSV
  column, no xdc_s rows).
- All earlier sections of both files passed.

Toy numbers (not evidence for the real model): hs2 / cap2 = 2.97–3.02 for 0.5:1 (desk law 3.00) and 0.71–0.80 for 0.75:0.5
(desk law 0.92 counts the quantization at the cap; the toy's steps are partly below the cap).

## Snapshots

- Source snapshot **`src-80979136496f`** (11:32; `diff -r` against the working tree's `train/`, `tools/`, `conf/`, `patches/`
  empty then). Its `muon-spectral` patch (sha256 be599b9b…) holds **another session's uncommitted change** (WORKLOG §59,
  `nesthead:<frac>:<k>`, additive; the `adapt` mode of the screens is not touched by it); the whole chain applies to the
  pinned commits (checked with a throw-away git index, and by the code snapshot build).
- Code snapshot of the unit test, built from that source snapshot with the screens' patch sets (muon-zero1, muon-spectral,
  xdc-codec): `/capstor/scratch/cscs/yqin/mbcscs/code-s5/mb-c0e164ed2a_mlm-a0f793dfa4_p-2ed5c911f51d` (xdc_codec.py sha256
  f6d2bcce…, xdc_adam.py = L11's 1d7d544b…). A screen's `job_body.sh` builds the same p-hash from `src-80979136496f`.
- Superseded (first version of the module, msg_s = bf16(bulk + head_s); unit test 5725894): source snapshot
  `src-acca29f8135a`, code snapshot `code-s5/…_p-0fa38610c4eb`. Do not use them.

## SUBMIT=0 checks (`SUBMIT=0 SRC_SNAPSHOT=src-80979136496f analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh <id>`)

| id | link | snapshot | 2 (K/k − 1) + r² | run name tags | nodes × limit | k of K |
|---|---|---|---:|---|---|---|
| D1-screen | `5:acc:per:1` | 0.875:0.5 | 0.54 | `-lk5aper1-sn0.875r0.5` | 2 × 0:26 debug | 28 of 32 |
| D2-screen | `5:acc:lag:1` | 0.875:0.5 | 0.54 | `-lk5alag1-sn0.875r0.5` | 2 × 0:26 debug | 28 of 32 |
| D3-screen | `5:acc:lag:1` | 0.75:0.5 | 0.92 | `-lk5alag1-sn0.75r0.5` | 2 × 0:26 debug | 24 of 32 |
| D4-screen | `5:acc:lag:1` | 0.875:1 | 1.29 | `-lk5alag1-sn0.875r1` | 2 × 0:26 debug | 28 of 32 |
| D5-screen | `5:acc:lag:1` | 0.5:0.5 | 2.25 | `-lk5alag1-sn0.5r0.5` | 2 × 0:26 debug | 16 of 32 |
| D2-fast8 | `5:acc:lag:1` | 0.875:0.5 | 0.54 | `-lk5alag1-sn0.875r0.5` (`-fast8-from500`) | 8 × 0:28 debug | 7 of 8 |

All six: account d135; `train.train_iters=1000`; checkpoint = the control 5566130's (`…-spec-adapt0x1-gdp2-max1000-ppmon/
checkpoints`, `ckpt_step=500`, `exit_on_missing_checkpoint=true`); `checkpoint.save=null` last; `train.exit_duration_in_mins=0`
last; screens `train.exit_interval=600` (fast8 none: as far as it gets); `MAX_RESUBMITS=0`; `SRC=…/src-80979136496f`;
patch sets muon-zero1, muon-spectral, xdc-codec; `optimizer.muon_spectral_mode=adapt`; codec arguments `--xdc-codec B:1.4
--xdc-codec-ef --xdc-codec-link <link> --xdc-codec-snap <phi:r> --xdc-codec-bins-every 5`; exit deadline end − 1 min, USR1
at end − 60 s; W&B key count 0 (`source ./config.sh` in a subshell, `grep -cF`). The scripts carry `#SBATCH --requeue` as
every launch.sh script; the launcher exports `SBATCH_NO_REQUEUE=1` and the pack wrapper has `--no-requeue`. The K per
rank follows from the schedule launch.sh prints (512 sequences until iteration 3578: 32 microbatches per rank on 2 nodes;
8 on 8 nodes). Copies of the six scripts: `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/s5/scripts-v2/` (the same checks on the
superseded `src-acca29f8135a`: `…/scripts/`, identical but the snapshot).

Refused as intended (`SUBMIT=0`): `XDC_CODEC_SNAP` with per:2, own:1, no link, phi 1.5, r 0, "0.5", with extrapolation or
gap head; D2-screen on the L14 snapshot `src-65cdb3029d68` ("has no XDC_CODEC_SNAP"); id D9.

## Pack dry run

    A=analysis/2026-12-25-adaptive-link-codec; W=analysis/2026-12-22-wan-link-model
    LOG=…/tmp-work/s5/pack_dryrun_v2.log $A/scripts/pack_screens.sh --dry-run --name mbcscs-pack-S5-D1-D2-D3-D4-D5 \
        --snapshot src-80979136496f --launcher $W/scripts/launch_s5.sh --suffix -screen --out $W/data/screens_snap.md D1 D2 D3 D4 D5

rc 0: wrapper `logs/packs/mbcscs-pack-S5-D1-D2-D3-D4-D5-20261227-113404/pack.sbatch`, 10 nodes × 0:28 debug (worst case
4.67 node-h), `--no-requeue --no-kill`, the tool's own checks passed (same per-node resources, MAX_RESUBMITS=0, distinct
names / run dirs, no key); printed output `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/s5/pack_dryrun_v2.out` (the dry run
on the superseded snapshot: `…-20261227-110548`, `pack_dryrun.out`). Not submitted. To submit (whoever takes the next
step): the same command without `--dry-run`, under `SRC_SNAPSHOT=src-80979136496f nohup setsid … &` as the tool's header
shows.
**Use `--name mbcscs-pack-S5-D1-D2-D3-D4-D5` when submitting:** another session's launcher `launch_l3.sh` got its own ids
D1–D5 today (`nesthead:<frac>:<k>`), and its pack `mbcscs-pack-D1-D2-D3-D4-D5` (5725869, submitted 10:54 by that session)
was running while this was built; the default pack name would be the same.

## Screens D1–D5: pack 5726143 (2026-12-27, submitted by the lead session on the user's word)

`pack_screens.sh --name mbcscs-pack-S5-D1-D2-D3-D4-D5 --snapshot src-80979136496f --launcher
analysis/2026-12-22-wan-link-model/scripts/launch_s5.sh --suffix -screen --out
analysis/2026-12-22-wan-link-model/data/screens_snap.md D1 D2 D3 D4 D5`. Debug, 10 nodes, submitted 12:10, ran
12:21:24–12:48:27 (27:03), COMPLETED, exit 0, **4.51 node-h** (sacct: 1,623 s × 10 nodes). Requeue off; W&B key count 0
in the pack's scripts and in Slurm's stored script. Pack directory
`logs/packs/mbcscs-pack-S5-D1-D2-D3-D4-D5-20261227-121022`, run logs `logs/<job name>-5726143.log`, table
`data/screens_snap.md`.

Health, all five: 0 tracebacks, 0 skipped / nan iterations, mom / basis mismatch 0 / 0, gap at step 501 against the
control +0.000000, the setup line "head snapshot after k = … of K = 32 microbatches per rank" with k = 28, 28, 24, 28, 16.
D3, D4, D5 reached step 600; D1 stopped at 597 and D2 at 588 (their trainers started 3 to 6 minutes after the
others inside the pack; the step time is the same). Step time 9.73–9.82 s against 9.47 s of `lag:1` alone (G1,
5713078): the snapshot costs 0.27–0.35 s per step (3–4%) on 2 nodes.

Gaps (mean paired train lm loss, run − B:1.4 + EF reference 5598743, Newey-West lag 10), on the window all five
share, 541–588, with `screen_line.py --window 541-588`; G1 recomputed on the same window:

| id | link | snapshot | 2 (K/k − 1) + r² | gap vs reference, 541–588 | minus its base | head error / cap (measured) | partial batch / cap (measured; law 2 (K/k − 1)) | early bits/value |
|---|---|---|---:|---:|---:|---:|---:|---:|
| REF | `per:1` | – | – | 0 (by definition) | | | | |
| G1 | `5:acc:lag:1` | – | – | +0.0042 ± 0.0004 | | | | |
| D1 | `5:acc:per:1` | 0.875:0.5 | 0.54 | +0.0017 ± 0.0003 | +0.0017 (base REF) | 0.47 | 0.23 (0.29) | 0.136 |
| D2 | `5:acc:lag:1` | 0.875:0.5 | 0.54 | +0.0052 ± 0.0004 | +0.0010 (base G1) | 0.46 | 0.23 (0.29) | 0.136 |
| D3 | `5:acc:lag:1` | 0.75:0.5 | 0.92 | +0.0054 ± 0.0002 | +0.0012 | 0.66 | 0.43 (0.67) | 0.135 |
| D4 | `5:acc:lag:1` | 0.875:1 | 1.29 | +0.0039 ± 0.0004 | −0.0003 | 1.19 | 0.26 (0.29) | 0.098 |
| D5 | `5:acc:lag:1` | 0.5:0.5 | 2.25 | +0.0052 ± 0.0003 | +0.0010 | 0.99 | 0.77 (2.00) | 0.133 |

On each run's own window 541–600 (the table file's lines): D1 +0.0019 ± 0.0003 (n 57), D2 +0.0052 ± 0.0004 (n 48),
D3 +0.0052 ± 0.0002, D4 +0.0037 ± 0.0004, D5 +0.0051 ± 0.0002; G1 +0.0041 ± 0.0003.

Against the predictions of the brief:

- **P1 holds, at its edge.** D1 is +0.0017 ± 0.0003 (+0.0019 on its own window): inside ±0.002, but not zero. The
  head from 7/8 of the batch costs about two fifths of what one step of lateness for the whole bulk costs (+0.0042), and
  a fortieth of the head one step late (+0.077).
- **P2 holds.** D2 is +0.0010 above `lag:1` alone, inside ±0.002. Nothing crosses after the last backward in this run.
- **P3 holds, and more than predicted.** D3 (3/4) and D5 (1/2) are at D2's level (+0.0054, +0.0052 against +0.0052):
  no dependence on phi from 7/8 down to 1/2 in 100 steps. D4 (r = 1) is at `lag:1`'s own level (−0.0003).

What the table shows beyond the predictions (my reading, one run each, 48 steps):

- The cost follows r, not phi: the four runs with r = 0.5 are +0.0010 to +0.0017 above their base, the one with r = 1 is
  not above it, although its head error is the largest of the five (1.19 × cap). So the head error against the cap is
  not what sets the gap here. A cause in the mode itself is not excluded: with r ≠ 1 the head bins' steps handed to the
  next noise estimate are r × the codec's, and the caps come from that estimate. Not checked. One run at r = 1; the
  difference D4 − D2 is −0.0013 with s.e. about 0.0006 if the two were independent.
- The quantization part of the head error is as the desk law says: head error − partial batch = 0.24, 0.23, 0.23, 0.93,
  0.22 for r² = 0.25, 0.25, 0.25, 1, 0.25.
- The partial-batch part is below the law and does not grow in proportion to K/k − 1: 0.23, 0.43, 0.77 × cap for
  K/k − 1 = 1/7, 1/3, 1 (law 0.29, 0.67, 2.00). At phi = 1/2 the snapshot's head is 2.6 times closer (in energy) to the full head
  than independent microbatch noise of the open-loop size would give. Not explained.

Not done: `D2-fast8` (8 nodes, K = 8) was checked with `SUBMIT=0` only. Runs longer than 100 steps: none; the campaign's
late-bulk level was read over 444 steps, these are 48 to 60.

## Deviations from the brief

- `--name mbcscs-pack-S5-D1-D2-D3-D4-D5` in the dry run (above), and `LOG=` pointed at my scratch directory.
- The dither stream of the snapshot is its own, except phi = 1 and r = 1 (the message's stream, so that case is bitwise
  per:1 / lag:d; the brief allowed either).
- Refused combinations beyond the brief's list: avg and the extrapolations (`XDC_CODEC_LINK_EXTRAP`, `_HEXTRAP`, `_MEXTRAP`)
  with `XDC_CODEC_SNAP` (untested combinations).
- The head steps of the message as sent enter the next noise estimate's dither correction (the noise estimate uses the
  messages as sent, so its dither is the snapshot's in the head bins).
- The main CSV's `bits` is the sum of early and late bits; the split is in the new `xdc_s` CSV, not in a new main-CSV column
  (the main CSV keeps its columns for every run).
- The unit test's "the gradient training applies is bitwise the one without the knob outside the head piece" is checked as:
  training's own reduced gradient at the exchange bitwise as without the knob at every step, today's message (and so its
  bulk piece) bitwise per:1's at the first coded step and bitwise a re-encoding from the recorded state at every step, and
  the message as sent = bf16(msg + (head_s − head)) bitwise. The applied sum itself differs from per:1's by the head pieces and the
  bf16 rounding of bulk + head_s.

## Not verified

- Anything on the real model: the snapshot's reduce-scatter on 4 (16) ranks per instance with the real buckets, the
  timing per step, the memory, and that no reduction is under way at microbatch k + 1 with overlap on (argued from the code;
  guarded at run time).
- That hs2 / cap2 reproduces 2 (K / k − 1) + r² in the loop (toy gradients only).
- (Screens and pack: run after the hand-back, see "Screens D1–D5" above.)
