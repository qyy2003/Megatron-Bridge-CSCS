# Two-step Nesterov look-ahead in the bulk: does it compensate a bulk that arrives one step late?

State of 2026-12-27, 23:30. Thread closed by the user; all queued runs of this thread were cancelled before they
started. Job log: `WORKLOG.md` §59, §62–§65. Nothing is committed or pushed.

## 1. Answer

**At 0.8B, no.** With the link emulator over 444 steps, a two-step look-ahead in the bulk looks better than standard
Nesterov for the first 100 steps and is worse from about step 700. The look-ahead drifts upward even when the bulk is on
time, and the late bulk costs it about the same as it costs standard Nesterov.

**At 9B and 35B there is no result.** The runs were prepared and queued but cancelled before they started.

## 2. What was tested

Muon's Nesterov input is `N = mu * buf + (1 - mu) * g`, a one-step look-ahead. The tested variant keeps this in the head
(the top 5 % of the momentum's singular directions) and gives the bulk a k-step look-ahead,
`mu^k * buf + (1 - mu^k) * g`. This is `MUON_SPECTRAL=nesthead:0.05:<k>`; k = 1 is plain Muon, k = 0 or omitted is the
old `nesthead:0.05` (heavy ball in the bulk), bitwise unchanged.

The idea behind it (`THEORY_link.md` §14, point 3): a bulk that is one step late under standard Nesterov equals the
on-time heavy ball plus a stale-gradient term, so one more step of look-ahead might cancel the lateness.

All 0.8B runs use the codec frame B:1.4 with error feedback, start from the step-500 checkpoint, and are measured as the
paired per-step train loss gap to the perfect-link reference 5598743 (positive = worse).

## 3. Results at 0.8B with the link emulator

### 3.1 First 100 steps (gap over steps 541–600)

| Setting | Job | Gap | Trend |
|---|---|---|---|
| Standard Nesterov, bulk 1 late (G1) | 5713078 | +0.0041 ± 0.0003 | level |
| Look-ahead k 2, bulk on time (D1) | 5725869 | −0.0026 ± 0.0005 | level |
| Look-ahead k 2, bulk 1 late (D2) | 5725869 | −0.0020 ± 0.0006 | level |
| Look-ahead k 2, bulk 2 late (D3) | 5725869 | +0.0597 ± 0.0027 | falling |
| Look-ahead k 3, bulk 2 late (D4) | 5725869 | +0.0387 ± 0.0016 | falling |
| Look-ahead k 3, bulk 3 late (D5) | 5725869 | +0.1483 ± 0.0032 | falling |
| For comparison: standard Nesterov, bulk 2 late (G2) | 5713078 | +0.1107 ± 0.0034 | – |
| For comparison: bulk 2 late, late piece extrapolated (E2) | 5720976 | +0.0314 ± 0.0007 | level |

Over 100 steps the look-ahead with a late bulk (D2) is 0.006 better than standard Nesterov with a late bulk (G1). For a
bulk two or three steps late, no tested look-ahead beats the existing extrapolation (two late: E2 above; three late: E5, 5720976,
+0.0828 ± 0.0007).

### 3.2 444 steps (40-step blocks)

| Block start | Standard Nesterov, bulk 1 late (5718734) | k 2, bulk on time (5726287) | k 2, bulk 1 late (5726288) |
|---|---|---|---|
| 501 | +0.0053 | −0.0028 | −0.0000 |
| 541 | +0.0046 | −0.0033 | −0.0023 |
| 581 | +0.0037 | −0.0013 | +0.0005 |
| 621 | +0.0036 | +0.0013 | +0.0032 |
| 661 | +0.0040 | +0.0033 | +0.0060 |
| 701 | +0.0039 | +0.0039 | +0.0075 |
| 741 | +0.0047 | +0.0060 | +0.0098 |
| 781 | +0.0043 | +0.0056 | +0.0105 |
| 821 | +0.0043 | +0.0066 | +0.0101 |
| 861 | +0.0039 | +0.0070 | +0.0115 |
| 901 | +0.0044 | +0.0076 | +0.0118 |

- Standard Nesterov with a late bulk stays flat at about +0.004.
- The look-ahead rises throughout, with the bulk on time as well, and is still rising at the end.
- The late-bulk look-ahead ends about 0.004 above the on-time look-ahead: the lateness is not compensated.
- The 100-step advantage was a short-horizon effect.

One run per setting. Per-step table: `data/trace_fast8_nesthead.txt`.

## 4. Optimizer-side emulation of the late bulk

The codec does not fit in memory at 35B-A3B with the 8× batch (GBS 4096), so the lateness was also built into the
optimizer: `nesthead:<frac>:<k>:1[:<basis>]` gives Newton-Schulz the on-time input in the head and the previous step's
k-step look-ahead in the bulk. The momentum stays on time.

0.8B, 100 steps, gap over 541–600:

| Basis for the head/bulk cut | Standard Nesterov, bulk late | k 2, bulk late | Job |
|---|---|---|---|
| `buf`: this step's momentum | +0.0144 ± 0.0002 | +0.0160 ± 0.0005 | 5727351 |
| `nest`: this step's Nesterov input | +0.0068 ± 0.0004 (to step 592) | +0.0036 ± 0.0005 | 5728011 |
| `prev`: previous step's look-ahead matrix (the link's rule) | −0.0005 ± 0.0002 | −0.0122 ± 0.0004 | 5728011 |
| Link emulator | +0.0041 ± 0.0003 | −0.0020 ± 0.0006 | 5713078, 5725869 |

- **The mechanics are right.** With the whole input one step late (`nesthead:0:1:1`) the emulation gives
  +0.2734 ± 0.0075; the link's whole-message-late screen gives +0.2738 ± 0.0073 (5714258).
- **The basis is a large factor.** Changing only which directions count as the head moves standard Nesterov from
  +0.0144 to −0.0005.
- **No basis reproduces the link.** `prev` is closest but lands 0.005 (k 1) and 0.010 (k 2) below the link. The
  emulation is therefore not a validated stand-in for the link.
- **The sign of (k 2 − k 1) depends on the basis:** +0.0016, −0.0032, −0.0117, against the link's −0.0061. A 100-step
  comparison of this kind is sensitive to the setup.

A likely reason for the remaining difference, derived from the code and not tested: the link cuts every message in the
basis of its own step, and the momentum then averages those pieces; the emulation cuts the whole input with one basis.

## 5. 9B and 35B: prepared, not run

| Scale | What exists | Job |
|---|---|---|
| 9B | Lean codec mode now accepts the late-bulk link (`h:acc:lag:d`); lean = non-lean in the unit test | 5726806 |
| 9B | 15-step smoke, k 2 with bulk 1 late, 4 nodes: loss at 501 = 2.631174 = control, peak 63.1 / 67.4 GiB, 36.8 s/step | 5726851 |
| 9B | Three 500-step runs (k 2 on time; standard, bulk late; k 2, bulk late) | 5727303, 5727304, 5727305: cancelled while pending |
| 35B, GBS 4096 | 5-step smoke of the optimizer-side lateness (`buf` basis), 8 nodes: loss at 1501 = 2.032697 = control 5594476, peak GPU 74.5 GB, host 85.4 GiB, 106–203 s/step | 5727350 |
| 35B, GBS 4096 | Two 100-step runs with the `prev` basis (standard and k 2, bulk late) | 5728512, 5728513: cancelled while pending |

To run them later: `scripts/launch_nh.sh 9B-{D1,G1,D2}` with `SRC_SNAPSHOT=src-bf99a3b2578e`, and
`scripts/launch_nh.sh 35B4096-{PG1,PD2}` with `SRC_SNAPSHOT=src-3c5dd817ff11 WALLTIME=4:00:00` (`WORKLOG.md` §62, §65).
The `prev` basis has never run at 35B.

## 6. Code state

| File | Change |
|---|---|
| `patches/optional/muon-spectral/megatron-lm/0001-muon-spectral.patch` | `nesthead:<frac>:<k>[:<d>[:<basis>]]`: look-ahead k in the bulk, late bulk d = 1, basis `buf` / `nest` / `prev` |
| `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` | lean mode with the plain late-bulk link |
| `launch.sh` | parses the new fields; lean accepted with `h:acc:lag:d` |
| `tests/test_muon_spectral.py`, `tests/test_xdc_codec.py` | new sections; reference modules `tests/muon_spectral_eo_before_late.py`, `tests/muon_spectral_eo_before_basis.py` |
| `analysis/2026-12-25-adaptive-link-codec/scripts/launch_l3.sh`, `launch_nh.sh` | ids D1–D5, O1, O2, B1–B5; 9B and 35B arms |

Every default is bitwise unchanged: existing run ids generate the same scripts apart from the time stamp, and the unit
tests compare against the modules as they were before each change. Last unit-test jobs: 5727995 (muon-spectral,
completed) and 5726806 (codec, completed).

## 7. Limits

- One run per setting; no repeat with another seed or data order.
- 0.8B only. The drift of the look-ahead over 444 steps is not explained; it was not tested whether a smaller k
  (between 1 and 2) or a smaller bulk avoids it.
- The codec frame is not bit-reproducible in principle: two diagnostic columns differ at 1e-14 between identical runs,
  and one of them feeds the noise caps. Caps and messages were identical in the unit test.
- The optimizer-side lateness was unit-tested single-process; in multi-rank runs only the no-cut case (whole input
  late) was compared with the link.
- The new screen ids O1 / O2 collide with older rows of `data/screens.md` (5711507, 5712406); use the job id 5727351.

## 8. Node-hours

22.52 node-hours by `sacct` for the whole thread, against a cap of 200. The five cancelled runs used none.

| Job | What | Node-h |
|---|---|---|
| 5725850, 5727339, 5727995 | muon-spectral unit tests | 0.10 |
| 5726736 (failed on two diagnostic columns), 5726806 | codec unit tests | 0.12 |
| 5725869 | screens D1–D5 | 4.49 |
| 5726287, 5726288 | 0.8B, 444 steps | 7.16 |
| 5726851 | 9B smoke | 1.23 |
| 5727351 | screens O1, O2 | 1.63 |
| 5727350 | 35B smoke | 3.27 |
| 5728011 | screens B1–B5 | 4.52 |
