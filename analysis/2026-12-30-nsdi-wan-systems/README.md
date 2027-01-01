# Brief N: NSDI systems & WAN experiments (analysis/2026-12-30-nsdi-wan-systems)

Brief: `BRIEF_N.md`. Sections per part (worker A: Stage 0, N1, N4b; worker B: N2a).

**Latest results: "Results of the finished jobs (analysis 2027-01-01)" at the end of this file.** The job tables in the
sections below show the state at submission (2026-12-30); where they say "loop" or "pending", the last section has the job ids and results.

## N2a: 9B timing asymmetry, `lag:1` against `headlag:1` (worker B, 2026-12-30 09:31)

Frame: brief C's 9B (4 nodes, TP 1, PP 2, MBS 1, two instances, GBS 512 on the ramp's first stage), 501 → 1,000 from 5567307's
step-500 checkpoint, B:1.4 + EF in lean mode, per-bin CSV every 10 coded steps. Pairs: control **5594477**, reference
**5709255** (= the same codec without a link). Code pinned: `src-bf99a3b2578e` (unit test 5726806, smoke 5726851). Launcher:
`scripts/launch_n9b.sh` (new; = `launch_nh.sh` 9B-G1 with its own `EXP_SUFFIX=n2a-from500`, nid006554 added to the job's
ExcNodeList right after submission).

| id | what | job | nodes × limit | node-h expected / worst | dependency | log |
|---|---|---|---|---|---|---|
| 9B-G1 | `XDC_CODEC_LINK=5:acc:lag:1` (bulk 1 step late, head on time), lean | **5756716** (pending, normal, Requeue=0) | 4 × 6:00 | ≈ 19–21.5 / 24.0 | – | `logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5alag1-gdp2-max1000-n2a-from500-5756716.log` |
| 9B-headlag1 | `5:acc:headlag:1` (head 1 step late, bulk on time) | **not submitted**: lean mode refuses it (worker C: lean support built; unit test 5757037 passed, smoke **5757167** passed (margin 11.87 GiB, 35.5 s per step), long run **5757184** queued (normal, 4 × 6:00); subsection below) | – | 0 / 0 | – | – |

- **Changed from the brief: walltime 6:00, not 5:15.** The only 9B lean + lag measurement, smoke 5726851 (lag:1 + nesthead),
  ran at 36.8 s per step (REF 5709255 31.8 s; host transfers of the late-bulk ring ≈ 1.2 s per step on rank 0). At 36.8 s,
  500 steps plus start-up take ≈ 5:15–5:20, and launch.sh stops training at the limit − 15 min, so a 5:15 job would end near step
  975 (with an exit save there, not at 1,000). WORKLOG 62 (part D) set 6:00 for G1 on 12-27 for the same reason. Expected node-h do not
  change (the job ends at step 1,000); the worst case grows from 21 to 24.
- **Script check:** `SUBMIT=0` of `launch_nh.sh 9B-G1` and of `launch_n9b.sh 9B-G1` (both `SRC_SNAPSHOT=src-bf99a3b2578e`,
  `WALLTIME=06:00:00`): equal except for the run name (`nh-from500` → `n2a-from500`) and the time stamp. The script also equals the
  12-27 record of 5727304 (the G1 that was cancelled while pending, written by launch.sh 4e353109…) except for the name and
  time stamp, so Brief G's uncommitted `launch.sh` edits do not change it. Inspected: normal, 4 nodes, 6:00, `train_iters`
  1,000, `ckpt_step` 500 from 5567307, `save_interval` 500, `--xdc-codec-lean`, `--xdc-codec-link 5:acc:lag:1`, adapt:0:1
  K 4 from 500, `MAX_RESUBMITS=0`, W&B key count 0. The run directory did not exist. `launch_nh.sh`'s record file
  `logs/…-nh-from500.sbatch` was backed up before its `SUBMIT=0` and restored afterwards (`cmp` equal, mtime restored).
- **9B-headlag1 refused** in `src-bf99a3b2578e` + the current `launch.sh` at two levels:
  (1) `launch.sh` 596–597: `XDC_CODEC_LEAN=1 takes only XDC_CODEC_LINK=<h>:acc:lag:<d> (2026-12-27), got '5:acc:headlag:1'`
  (`SUBMIT=0 launch_n9b.sh 9B-headlag1[-smoke]`, exit 1, no file written);
  (2) codec `configure` (snapshot `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch` lines 1456–1459 `lean_link_ok`:
  requires `late is None`, i.e. plain lag; line 3803 raises `lean mode takes only the link pattern h:acc:lag:d`). Unit test
  5726806 checks the refusal: `LEAN_REFUSED_LINKS` contains `5:acc:headlag:1`; `logs/unit-5726806-1.log` 5246 / 5252
  `CHECK PASS lean: every other link pattern / mode refused (18)`. Per the user's rule, no lean support was built; smoke,
  long run and watchdog were not submitted or started. **The lead decides**: (a) wire lean for headlag:d (WORKLOG 62's
  part-D path for lag:d: lean bits in `_encode_link`, the late-head ring on the host, unit test lean = non-lean), or
  (b) run headlag:1 without lean on 16 nodes (WORKLOG 62 part C: non-lean link state ≈ 49 B per value does not fit on 4 or
  8 nodes). `launch_n9b.sh 9B-headlag1[-smoke]` stays as the entry point (the launcher refuses nothing itself).
- **Margin rule for a future 9B-headlag1 smoke** (brief C README 88–90): in the smoke log, the codec's lines
  `xdc_codec memory step <N> rank <R> … allocated …, reserved R, peak allocated P, …, device free F` (GiB; ranks 0 and 15 only,
  steps 501–506 and every 50th); left = F + R − P (= 95 GiB − peak allocated − memory outside PyTorch), ≥ 8 GiB on both ranks.
  Rank 15 (last stage) binds (5726851: peak 67.43 GiB). Megatron's `memory (GB)` lines are decimal GB and have no device-free figure.
- Analysis when 5756716 ends: paired per-step train-loss gap against 5594477 and against 5709255 (gap 0 at 501), bits/value
  and `mom_mismatch` from `$RUN_DIR/logs/xdc_codec/`, skipped / nan, step time. `RUN_DIR=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5alag1-gdp2-max1000-n2a-from500`.
- N2a node-h: submitted worst case **24.0** (budget ≤ 44), expected ≈ 19–21.5 (33–37 s per step).

### N2a, 9B-headlag1: lean support for `headlag:d` built; first unit test failed on a test bug, rerun passed; smoke 5757167 (debug) and long run 5757184 submitted (worker C, 2026-12-30 09:50 / 09:57 / 10:06)

No file of the main tree changed except this folder and WORKLOG; nothing committed; jobs of others untouched.

- **Worktree** `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n-worktree` (git worktree detached at 83980c6; `config.sh`, `logs/`,
  `Megatron-Bridge/` are symlinks into the main tree, so records and logs land in the usual `logs/`). **Base = src-bf99a3b2578e
  exactly**: 83980c6's `train/ tools/ conf/ patches/` plus the snapshot's `muon-spectral` patch (the only differing file; the tree
  then hashes to bf99a3b2578e). `launch.sh` and tests from 83980c6 (test a280c605 = the file 5726806 ran; this `launch.sh` gives
  5756716's 9B-G1 script except the time stamp, after normalising run name and WORKDIR).
- **Codec** (`0001-xdc-codec.patch` ea488758 → f91b2cbb; module 3755 → 3761 lines, sha256 237bce06 → d3ce9597, regenerated by
  script, which regenerates the old patch byte for byte from the old module): `lean_link_ok` also takes `late == "head"`
  (h:acc:headlag:d, mode acc, no +h, d ≥ 1), error text, header paragraph "Lean mode with headlag (2026-12-30", module doc. Nothing
  else was needed: headlag:d already uses lag's sender (every coded step a send step: no acc / D_send read) and lag's ring, which
  under lean has lived in pinned host memory since 12-27 whatever piece it queues (here the head piece); psum per step as for lag.
  hextrap (split path), catch-up, gap head stay refused with lean.
- **launch.sh** (worktree only, 21ec3310 → 9440e8ce): lean regex `^[0-9]+:acc:(head)?lag:[1-9][0-9]*$`; with `SRC_SNAPSHOT` a lean
  headlag run needs the new header paragraph. **Test** (worktree `tests/test_xdc_codec.py` a280c605 → ab693a1a), section 25:
  (a) lean takes 5:acc:headlag:1 / 2 and 1:acc:headlag:3; the refused list keeps 18 entries (5:acc:headlag:1 → 5:drop:headlag:1);
  headlag:1 + catch-up / hextrap refused with lean, accepted without; `lean_link_ok`. (b) 5:acc:headlag:1 and :2 through lag's
  comparisons (non-lean acc 0; non-lean twice; poisoned acc / D_send = clean; lean = non-lean bitwise in sums, momenta, weights,
  Muon input, view, message, residual, head / bulk / late, psum, main CSV, bins CSV but sig2 / nu2n within 1e-12), `delay_checks`
  (head_(n-d) + bulk_n) on the lean run, placement of the late-head ring (d slots, pinned host). (c) lean 5:acc:lag:1 and non-lean
  5:acc:headlag:1 = src-bf99a3b2578e's module bitwise (code snapshot p-2a0b0503235c, sha256 checked); that module refuses lean +
  headlag:1. `delay_checks` got `exp_bits=False` for lean runs (no independent bit count), default unchanged.
- **Snapshots**: **src-802054e07b82** (= src-bf99a3b2578e but the xdc-codec patch); code snapshot
  `/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-897d63a951ec` (built on the login node, file copying;
  = p-2a0b0503235c except `xdc_codec.py`). Diff of everything: `data/n2a_lean_headlag.diff`.
- **Scripts** (new): `scripts/launch_n9bh.sh` = `launch_n9b.sh`'s 9B-headlag1[-smoke] environment through the worktree's
  `launch.sh`, pinned to src-802054e07b82, submits only with `DEPENDENCY` (nid006554 appended to ExcNodeList while the job
  waits), long `WALLTIME` default 6:00, `SMOKE_PARTITION`; `scripts/watchdog_n2a.py` = the project watchdog with CTL = 5709255's
  log (selftest: 5594477 never fires, last window +0.0008); `scripts/mem_margin.sh <log>` (the margin rule below).
- **Checks**: `bash -n`, `py_compile`; `SUBMIT=0` (copies in `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n-work/chk/`): long vs
  5756716 (9B-G1) token diff = run name, snapshot, time stamp and `--xdc-codec-link 5:acc:headlag:1` only; normal, 4 × 6:00,
  `train_iters` 1,000, `ckpt_step` 500 from 5567307, `save_interval` 500, `--xdc-codec-lean`, `MAX_RESUBMITS=0`, key count 0.
  Smoke: the same frame, 0:30, `exit_interval` 515, `checkpoint.save=null`. Submitted records = checked scripts except the time
  stamp (smoke: and the partition). Only new record names were written (`…-lk5aheadlag1-…-n2a[smoke]-from500.sbatch`,
  `…-lk5alag1-…-n2acheck-from500.sbatch`); run dirs created only for the two submitted runs.

| id | what | job | nodes × limit | node-h expected / worst | dependency | log |
|---|---|---|---|---|---|---|
| unit | `test_xdc_adam` + `test_xdc_codec` parts 1 / 2 on p-897d63a951ec, debug, from the worktree | **5756873**: **FAILED** (exit 1, 3:31; test bug, below) | 1 × 0:12 | 0.06 used | – | `logs/mbcscs-xdcleanhl-unit-5756873.log` (+ `logs/unit-5756873-{0,1,2}.log`) |
| 9B-headlag1-smoke | 501–515, no save, normal → debug (in place) | **5756886**: **CANCELLED** before start | 4 × 0:30 | 0 | afterok:5756873 | `logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5aheadlag1-gdp2-max1000-n2asmoke-from500-5756886.log` |
| 9B-headlag1 | 501 → 1,000, lean, `5:acc:headlag:1`, watchdog `gapstop=0.15` vs 5709255 | **5756890**: **CANCELLED** before start | 4 × 6:00 | 0 | afterok:5756886 | `logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5aheadlag1-gdp2-max1000-n2a-from500-5756890.log` |
| unit (rerun, test fixed) | as above, debug | **5757037**: **COMPLETED**, ALL PASSED × 3 (3:36) | 1 × 0:12 | 0.06 / 0.20 | – | `logs/mbcscs-xdcleanhl-unit-5757037.log` (+ `logs/unit-5757037-{0,1,2}.log`) |
| 9B-headlag1-smoke (rerun) | 501–515, no save, **debug** | **5757167**: **COMPLETED** 18:39, srun exit 0, every smoke check PASS (follow-up 3) | 4 × 0:30 | 1.24 used | afterok:5757037 (met) | `logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5aheadlag1-gdp2-max1000-n2asmoke-from500-5757167.log` |
| 9B-headlag1 (rerun) | 501 → 1,000, lean, `5:acc:headlag:1`, watchdog `gapstop=0.15` vs 5709255 | **5757184**: pending (Priority; dependency met), normal | 4 × 6:00 | 8–22 / 24.0 | afterok:5757167 | `logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5aheadlag1-gdp2-max1000-n2a-from500-5757184.log` |

- Node-h of worker C: worst case **26.2** (≤ 27); expected ≈ 1.3 + the long run: stop at step s ≈ 4 × (0.3 + (s − 500) × 37 s) h
  (≈ 7.4 at s = 650), no stop ≈ 21.8. `RUN_DIR=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-lk5aheadlag1-gdp2-max1000-n2a-from500`.
- **Smoke on normal, not debug**: the debug QOS takes 2 queued jobs per user, 1 running (`sacctmgr`: MaxSubmitPU 2, MaxJobsPU 1);
  at 09:48 the two were the unit test and another session's 10-node debug job 5756761 (`mbcscs-pack-N-smokes`), and sbatch refused
  the smoke (`QOSMaxSubmitJobPerUserLimit`). Same 4 × 0:30; it waits in the normal queue once the unit test is done. The unit
  test itself waits for that debug job (reason `QOSMaxJobsPerUserLimit`, ≤ 30 min).
- **Watchdog** (first instance, for the cancelled 5756890, stopped 09:57; the current one is in follow-up 2): pid **220730** on **daint-ln003**, started 09:49; dir `/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-30-nsdi-wan-systems/n2a-watchdog/`
  (`watchdog.jobs`: `5756890 gapstop=0.15`; log `watchdog.log`; stop: `touch watchdog.stop`). Cancels 5756890 without a step
  45 min after its start or without a new one for 40 min; USR1 (save + exit) once the mean gap against 5709255 over its latest 50
  steps exceeds +0.15. Exits 6 h after the job has left the queue. Brief G's instance (pid 280553) untouched.
- **Lead's checks before the long run may start** (it starts by itself after the smoke's exit 0; cancel 5756890 if one fails):
  1. Unit test: `logs/mbcscs-xdcleanhl-unit-5756873.log` exit 0, "ALL PASSED" for all three entries, `grep -c "CHECK FAIL"
     logs/unit-5756873-*.log` = 0; in `logs/unit-5756873-1.log` (part 1): `CHECK PASS lean: configure takes h:acc:headlag:d`,
     `CHECK PASS lean: every other link pattern / mode refused (18), each accepted without lean`, `CHECK PASS lean: headlag:1 with
     catch-up or hextrap refused, each accepted without lean`, `CHECK PASS lean_link_ok: headlag:d with mode acc`; for
     5:acc:headlag:1 and :2 every `… lean = non-lean: …` line, `… non-lean with acc and D_send NaN before every exchange and step =
     clean: …`, `… lean: the head piece applied at n is that of n - d bitwise`, `… lean: no acc / D_send / shadow; late-head ring`;
     the lag specs' lines as in 5726806; `CHECK PASS module of src-bf99a3b2578e loaded`, every `CHECK PASS 5:acc:lag:1 lean: this
     module = the module of src-bf99a3b2578e: …` and `CHECK PASS 5:acc:headlag:1 non-lean: this module = …` line, `CHECK PASS the
     module of src-bf99a3b2578e refuses lean + 5:acc:headlag:1`. A failed test leaves smoke and long run pending
     (DependencyNeverSatisfied): cancel both.
  2. Smoke log: COMPLETED, srun exit 0, no Traceback / OOM; codec line `link 5:acc:headlag:1: head = rank bins 0-3, … head applied
     1 coded step(s) late` and `lean True`; `iteration 501/ 1000 … lm loss: 2.631174E+00` (= 5594477 = 5709255); every
     `number of skipped iterations: 0 | number of nan iterations: 0`; memory: `scripts/mem_margin.sh <smoke log>` → lowest
     left = F + R − P **≥ 8 GiB on every task** (rank 15 binds; 5726851, lean + lag:1 + nesthead: 12.71 GiB rank 15, 18.12 rank 0;
     headlag's ring is the same size and on the host); steady step ≈ 37 s.

- **Follow-up 09:57 (worker C): unit test 5756873 FAILED, smoke and long run cancelled before they started (0 node-h).** Before
  that, the smoke 5756886 had been moved in place to debug (`scontrol update Partition=debug`, accepted; 0:30, 4 nodes, exclude
  list and 5756890's afterok kept; QOS normal is allowed on debug). Result (`logs/unit-5756873-{0,1,2}.log`):

  | check | result |
  |---|---|
  | ALL PASSED × 3 | **no**: Adam file ALL PASSED (700 PASS), part 2 ALL PASSED (1,128), part 1 rc 1 |
  | `CHECK FAIL` count | **2** (both ranks): `leanlag-glue ran without exception`: RuntimeError, tensors on cpu and cuda in `torch.equal` |
  | lean headlag (pure): configure takes headlag:d, catch-up / hextrap refused, `lean_link_ok` | PASS (both ranks) |
  | refused (18) | PASS |
  | lag specs in section 25 (as 5726806) | PASS (233 lines per rank) |
  | 5:acc:headlag:1 non-lean (acc 0, twice, poisoned = clean); lean: link checks, head_(n-1) + bulk_n, residual, telescoping | PASS (20 lines per rank) |
  | 5:acc:headlag:1 lean = non-lean; 5:acc:headlag:2; the three old-module lines | **not run** (section aborted) |

  Cause: a bug in my test code, not the codec. `delay_checks`' first-step comparison with per:1 (`torch.equal(R["info"][1][n]["eps"],
  P["info"][1][n]["eps"])`, test line 2664) compares the lean run's residual (`e.resid`, pinned host memory under lean) with the
  non-lean run's (GPU). The fix would be `.to(DEV)` there, then rerun the unit test (1 × 0:12). Not done: stopped as instructed.
  Watchdog stopped (`watchdog.stop`, nothing left to watch). The worktree and both snapshots stay.

- **Follow-up 2, 10:06 (worker C): test fixed, chain resubmitted.** Fix: in `delay_checks`' first-step comparison
  (test line 2664), `.to(DEV)` on both sides (the lean residual lives in pinned host memory). The other comparisons in section
  25 were already device-safe (`leanlag_same` moves tensors with `.to(DEV)`; `eps32`, `late`, `applied`, `rec` are on the GPU).
  Test sha256 ab693a1a → 1250c6b3. The codec patch is unchanged (f91b2cbb) and tests are not in the src snapshot, so
  **src-802054e07b82** and code snapshot p-897d63a951ec stay. `SUBMIT=0` scripts = the checked ones but the time stamp (key count 0). Run
  dirs reused (they held only `nodes` / `layout`). Unit test **5757037** COMPLETED: 0 `CHECK FAIL`, ALL PASSED × 3
  (694 / 3,359 / 1,105 PASS); part 1: configure takes headlag:d, refused (18), catch-up / hextrap refused, `lean_link_ok`,
  headlag:1 and headlag:2 lean = non-lean (6 lines each), poisoned = clean, late-head ring, the three old-module checks (lag:1
  lean and headlag:1 non-lean = src-bf99a3b2578e's module, it refuses lean headlag): all PASS on both ranks. bits/value lean =
  non-lean: lag:1 1.9117, headlag:1 1.9417, headlag:2 1.9424 (rank 0). The smoke went to **debug** on the 5th try (sbatch
  refused 4 times with `QOSMaxSubmitJobPerUserLimit` while the unit test and another worker's 5756987 held the 2 slots):
  **5757167**, running on nid[006555,006561-006562,006566] since 10:04 (its dependency was already met). Long run **5757184**
  (normal, 4 × 6:00, `afterok:5757167`, Requeue=0, nid006554 excluded). Watchdog: pid **176373** on **daint-ln003**, dir
  `/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-30-nsdi-wan-systems/n2a-watchdog-2/` (`watchdog.jobs`: `5757184
  gapstop=0.15`; `watchdog.log`). Worst case of the resubmission: 0.2 + 2.0 + 24.0 = **26.2** node-h (+ 0.06 used by 5756873).
  The lead's smoke checks before 5757184 starts are as before (list above), on the 5757167 log.

- **Follow-up 3, 10:30 (worker C): smoke 5757167 passed every check; 5757184 left queued.** Log
  `logs/…-lk5aheadlag1-gdp2-max1000-n2asmoke-from500-5757167.log`, codec CSVs in its run dir `logs/xdc_codec/`.

  | check | value | result |
  |---|---|---|
  | job state / srun exit | COMPLETED 0:0, 18:39; `srun exit code: 0` | PASS |
  | Traceback / OOM / CUDA error | 0 / 0 | PASS |
  | lean | `lean True` | PASS |
  | codec line | `link 5:acc:headlag:1: head = rank bins 0-3, head and bulk sent every coded step, mode acc, …, head applied 1 coded step(s) late` | PASS |
  | loss at 501 | 2.631174E+00 (= 5594477 = 5709255); 502: 2.605208 (REF 2.605215, control 2.605202) | PASS |
  | skipped / nan | 0 / 0 on all 15 steps | PASS |
  | `mom_mismatch` / `basis_mismatch` | 0 on every checked step (502, 507, 512; all 16 ranks; nan in between by design) | PASS |
  | memory (`scripts/mem_margin.sh`) | lowest left **11.87 GiB, task 15** (step 504: peak allocated 68.30, reserved 70.64, free 9.53); task 0 16.67; others ≥ 20.19 | PASS (≥ 8) |
  | step time | median 35.5 s (steps 503–515), mean 38.7 s over 502–515 with spikes 48.2 / 54.9 / 47.0 s at 502 / 504 / 512; 501 266 s; job start → step 501 9.4 min | – |

  Long-run estimate: 9.4 min + 499 × 36–39 s ≈ 5.2–5.5 h, inside the stop at 6:00 − 15 min = 5:45. (5726851, lag:1 + nesthead:
  36.8 s; REF 31.8 s.)

## Stage 0 (worker A, 2026-12-30 09:26–09:33)

- **squeue** (09:26, before brief N): 11 jobs of this user, all pending. Brief G: 5744063–5744073 (8 × 2 nodes × 1:50,
  pending since 12-29 10:11; Slurm's estimated start 13:35–13:42 today), 5748784 (2 × 2:45, est. 23:00), 5748776 (1 × 5:00,
  no estimate); xfer sync 5710831. No debug job of this user. Worker B's N2a job 5756716 came at ~09:31.
- **Checkpoints**: control 5566130 `…-gdp2-max1000-ppmon/checkpoints/iter_0000500` and `iter_0001000` present (12 entries,
  8.2 GB each). Horizon control 5707219 started from 5566130's `iter_0001000` (present); its own directory
  `…-gdp2-max3000-ppmon-from1000/checkpoints` has `iter_0002000` (8.2 GB), 2,500, 3,000.
- **Snapshot** `src-80979136496f` present (conf, patches, tools, train). Code snapshots for it: codec set
  `p-2ed5c911f51d` (existed), control set `muon-zero1,muon-spectral` `p-e82a2f83f5f2` (built on the login node 09:35, 6 s,
  so the five smokes in one pack do not build it at the same time).
- **iopsstor**: `lfs df /iopsstor/scratch/cscs`: OSTs 0–19 at 85–92 % (OST 7 92 %, OST 11 91 %, the two that stalled at
  98–99 % on 12-22), filesystem 87 %, MDTs 20 % / 5 %. 1 MB write + fsync + read on a file pinned to each OST: 0.01–0.03 s on
  all 20. Healthy.
- **Node-hours left**: no tool shows a remaining allocation (no `sbank` / `sbalance`; `sacctmgr` shows only
  `GrpTRES node=120000`, a concurrent-node cap, no `GrpTRESMins`). Used (`sreport -T node`): d135 3,030 node-h in 2026
  (yqin 914), 1,474 in December (yqin 895), 658 since 12-24 (yqin 595).
- **Queue waits** (`sacct` Submit → Start, this user's jobs since 12-28 00:00): normal 49 jobs, median **11.6 h**, max
  36.5 h; the 12-28 evening and 12-29 morning batches waited 11.6–19 h; brief G's 5744063–73 have waited 23 h so far.
  Debug: 30 jobs, median 0.16 h, max 2.1 h. Debug partition at 09:26: 24 nodes (18 allocated, 6 idle), at most 10 nodes
  and 0:30 per job, QOS 2 submitted / 1 running per user (shared by all sessions of this user). **So the normal-queue runs
  below should start roughly 12–24 h after submission (tonight to 12-31 morning), and the continuation (chained after
  D3-adam) waits again after that: little room for a resubmission before the year-end quota.**

## N1 and N4b (worker A, submitted 2026-12-30 09:34–09:38)

Launcher `scripts/launch_n.sh` (new; frame of `launch_s5.sh`: 0.8B, 2 nodes, two datacenters, MBS 2, muon-zero1,
`adapt:0:1` monitor, from 5566130's step 500; calls the main `launch.sh` with `SRC_SNAPSHOT=src-80979136496f` pinned).
`scripts/bin/sbatch` (new) is put first in PATH by the launcher and by the pack submission: it appends nid006554 to
launch.sh's `--exclude` (sbatch has no `SBATCH_EXCLUDE` variable). Checked on every job with `scontrol`: ExcNodeList
holds nid006554, Requeue=0 (`SBATCH_NO_REQUEUE=1`), MAX_RESUBMITS=0, limits as below; `bash -n` and `SUBMIT=0` first;
W&B key count 0 in every generated and stored script and in the pack directory. D3's script = `launch_s5.sh D3`'s except
the time stamp. No run directory existed before. No watchdog started (none asked for these runs).

**Control 5566130 at 501–1,000** (its log and `logs/sbatch-5566130.sh`): GBS 512 (first stage of the 512:2560:4:3 % ramp
over 1T tokens), MBS 2, DP 8 → K = 32 microbatches per rank = 128 per datacenter (4 ranks each); LR 3.000000e-4 at 501 →
2.999993e-4 at 1,000 (cosine over 1T tokens, i.e. constant); 8.0 s per step (501–1,000 in 67 min); validation 16 × 512 =
8,192 sequences.

**N4b setup.** `GBS_RAMP=none GBS=128|2048`, constant LR via `LR=MIN_LR=3e-4 WARMUP=100`: Bridge counts the schedule in
samples and the scheduler resumes at the checkpoint's 256,000 samples, so the warmup (100 × GBS samples) must stay below
that; the recipe's 500-iteration warmup would have put GBS 2048's step 501 at 7.5e-5. K = GBS / (MBS × DP): **8 per rank
(32 per datacenter) at GBS 128, 128 per rank (512 per datacenter) at GBS 2048**; launch.sh accepted both (multiples of
16). Validation 8,192 sequences as the control (`EVAL_ITERS` 64 / 4): GBS 128 at 1,000, GBS 2048 at 750
(`EVAL_INTERVAL=250`). `train_iters` 1,000 for every 501-start run; GBS 2048 stops at 750 by `train.exit_interval` and saves
a checkpoint there (a 751 → 1,000 extension can load it with the same data index and schedule). Script token diffs:
G128-ctl vs 5566130: snapshot, eval iterations, batch schedule removed, `lr_decay_iters`, GBS, LR / MIN_LR, paths, exit
duration, checkpoint load; codec arm vs its control: only the codec arguments and patch set `xdc-codec`; GBS 2048 vs 128:
GBS, eval, decay iterations, exit duration / interval, limit. Codec arm = `B:1.4` + EF, bins every 5, `5:acc:lag:1`.

**Smokes: one debug pack** (`pack_screens.sh --suffix -smoke`, 10 nodes = the debug maximum, one debug slot, the other left
to worker B / brief G): D3-adam, G128-ctl, G128-B, G2048-ctl, G2048-B, steps 501–515, no save. **No separate D5-adam smoke**
(no room in the 10 nodes): D5-adam rides on D3-adam's (same code path; k = 16 of K 32 is an integer). Coupling: any failing
smoke makes the pack exit 1, and then all six `afterok` runs and the continuation show DependencyNeverSatisfied (own jobs:
cancel and resubmit without the dependency). Checks when the pack ends (`logs/<job name>-5756761.log`): checkpoint 500
loaded (consumed samples 256,000 + GBS at 501), global batch size 512 / 128 / 2048, LR 3.0e-4, **loss at 501 equal between
G128-ctl and G128-B and between G2048-ctl and G2048-B** (D3-adam = 5566130's 2.941169), skipped / nan 0, step time,
memory at 128 microbatches per rank, `mom_mismatch` / `adam_mismatch` 0, srun exit 0.

**Continuation limitation (D3-adam-cont).** It loads D3-adam's step-1,000 checkpoint with `MAX_STEPS=3000
MUON_ADAPT_STEP0=1000` and stops at 2,000 by `train.exit_interval` (as the programme's continuations, WORKLOG §1613 / §1988,
and brief G's G2.2), paired with the horizon control 5707219 on the same batches. The codec state (Muon EF residual, link
ring of the late bulk, head snapshot state, Adam EF residual) is **not** in the checkpoint: it restarts at 1,001 (first
step exchanged exactly, EF from zero). In the earlier `S` continuation that cost a bump: gap +0.0085 at 1,001 rising to
+0.0151 over 1,001–1,010 (WORKLOG ~2624). Read the 1,001–2,000 gap after that transient.

Logs: P = `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1`, Q128 / Q2048 = the same with
`gbs128` / `gbs2048` instead of `gbs512to2560`; job scripts: the same names with `.sbatch`; run dirs
`/capstor/scratch/cscs/yqin/mbcscs/runs/<job name without mbcscs->`.
Expected node-h from 8.0 s per step (control) / ~9.5–10 s (codec with `lag:1`, snapshot, Adam link) at GBS 512, per
step ≈ 0.72 s + 0.228 s per microbatch (from 5566130 and the GBS-16 run 5586057) + ~1.5 s codec, start-up 6 min,
validation ~4 min. Walltimes include launch.sh's 15-min exit margin.

**Superseded by "Worker A update (2026-12-30 10:00)" below: the smoke pack failed and jobs 5756755–5756776 were cancelled.**

| id | what | job | nodes × limit | node-h exp. / worst | dependency | log |
|---|---|---|---|---|---|---|
| smokes | pack: D3-adam, G128-ctl, G128-B, G2048-ctl, G2048-B, 501–515 (debug) | **5756761** | 10 × 0:30 | 3.2 / 5.0 | – | `logs/mbcscs-pack-N-smokes-5756761.log`; runs: the full runs' names with `smoke-from500` for `ppmon-from500`, id 5756761 |
| N1 D3 | `5:acc:lag:1`, `SNAP=0.75:0.5`, no Adam codec, 501 → 1,000 | **5756755** | 2 × 2:30 | 3.1 / 5.0 | – | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-gdp2-max1000-ppmon-from500-5756755.log` |
| N1 D5 | the same with `SNAP=0.5:0.5` | **5756757** | 2 × 2:30 | 3.1 / 5.0 | – | `P-xdcB1.4ef-lk5alag1-sn0.5r0.5-gdp2-max1000-ppmon-from500-5756757.log` |
| N1 D3-adam | D3 + `XDC_ADAM=S` + EF + `XDC_ADAM_LINK=lag:1`, 501 → 1,000, checkpoint 1,000 | **5756768** | 2 × 2:30 | 3.2 / 5.0 | afterok:5756761 | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max1000-ppmon-from500-5756768.log` |
| N1 D5-adam | D5 + the same Adam part | **5756769** | 2 × 2:30 | 3.2 / 5.0 | afterok:5756761 | `P-xdcB1.4ef-lk5alag1-sn0.5r0.5-xaSef-xllag1-gdp2-max1000-ppmon-from500-5756769.log` |
| N1 D3-adam-cont | D3-adam 1,001 → 2,000 from its checkpoint 1,000 (pair 5707219; codec state restarts) | **5756776** | 2 × 4:00 | 6.1 / 8.0 | afterok:5756768 | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max3000-ppmon-from1000-5756776.log` |
| N4b G128-ctl | GBS 128, control, 501 → 1,000 | **5756770** | 2 × 1:15 | 1.1 / 2.5 | afterok:5756761 | `Q128-gdp2-max1000-ppmon-from500-5756770.log` |
| N4b G128-B | GBS 128, B:1.4 + EF, `5:acc:lag:1`, 501 → 1,000 | **5756772** | 2 × 1:15 | 1.5 / 2.5 | afterok:5756761 | `Q128-xdcB1.4ef-lk5alag1-gdp2-max1000-ppmon-from500-5756772.log` |
| N4b G2048-ctl | GBS 2048, control, **501 → 750** | **5756773** | 2 × 3:45 | 4.5 (7.0 at 48 s/step) / 7.5 | afterok:5756761 | `Q2048-gdp2-max1000-ppmon-from500-5756773.log` |
| N4b G2048-B | GBS 2048, B:1.4 + EF, `5:acc:lag:1`, **501 → 750** | **5756775** | 2 × 3:45 | 4.7 (7.0) / 7.5 | afterok:5756761 | `Q2048-xdcB1.4ef-lk5alag1-gdp2-max1000-ppmon-from500-5756775.log` |
| **total** | | | | **≈ 34 (≈ 38) / 53.0** | | budget: ~45 expected, ≤ 60 worst case |

GBS 2048 walltime 3:45 = 250 steps at the lead's 48 s per step (200 min) + start-up, validation and the 15-min exit margin;
from the measured GBS-512 step I expect 30–32 s per step (then the limit would hold ~390 steps; the window stays 501 → 750
for both arms as the lead asked). Analysis when the runs end: paired per-step gaps against each run's own control (D3 / D5
/ D3-adam / D5-adam against 5566130, with F3 5725934 and 5598743 as references; D3-adam-cont against 5707219; GBS runs
against their own GBS control), validation gap, bits/value, `mom_mismatch` / `adam_mismatch`, skipped / nan, step times.

## Worker A update (2026-12-30 10:00): smoke result, GBS 2048 to 1,000, debug fast lane

Lead's follow-up (user: "Let's directly step to 1000" for GBS 2048; "the job queueing time in normal is large, so adapt to
this"). **The table above (jobs 5756755–5756776) is superseded by this section.**

**Smoke pack 5756761: FAILED (exit 1, 09:43–09:51, 10 × 8:38 = 1.44 node-h).** Logs `logs/<run job name>-5756761.log`.

| run | exit | ckpt 500 | GBS | LR at 501 | lm loss at 501 | s / step (503–515) | skipped / nan | mismatch | max allocated (rank 0) |
|---|---|---|---|---|---|---|---|---|---|
| D3-adam | 0 | loaded | 512 | 3.000000e-4 | **2.941169** = 5566130's | 9.66–9.68 (501: 129 s; 504: 15.6) | 0 / 0 (15 steps) | `mom_mismatch` / `basis_mismatch` 0 in 186 rows, `adam_mismatch` 0 in 126 (other rows nan: diagnostics every 5) | 58.8 GB after 502 |
| G128-ctl, G128-B, G2048-ctl, G2048-B | 143 | **failed** | – | – | – | no step | – | – | – |

Cause of the four failures: `MIN_LR=3e-4`. min_lr is part of Megatron's optimizer param-group key, and the checkpoint's
groups carry (max_lr 3e-4, min_lr 3e-5): `ValueError: Could not find parameter group with key (None, 0.0003, 0.0003, …)
in loaded checkpoint` (`optimizer.py` 640, at load), then srun 143 on all ranks. **Fix** (`scripts/launch_n.sh`): no LR /
MIN_LR override. The recipe's cosine (3e-4 → 3e-5) then spans the same 1T tokens in samples as 5566130's (lr_decay_iters ×
GBS = 244.14M samples at both GBS), with WARMUP=100 (100 × GBS ≤ the checkpoint's 256,000 samples). So the LR is 3.0e-4 to
5 digits over 501–1,000: 2.99987e-4 at GBS 2048's step 1,000 and 2.99999e-4 at GBS 128's (5566130: 2.999993e-4). It is
not exactly constant, but it is the control's own schedule. The GBS scripts now differ from the failed ones only in the
missing LR / MIN_LR, the limits and (GBS 2048) the save / eval intervals and no exit_interval. The pack's failure left its
seven `afterok` jobs unstartable.

**Cancelled (own jobs, none had started, 0 node-h):** 5756768 D3-adam, 5756769 D5-adam, 5756770 G128-ctl, 5756772 G128-B,
5756773 G2048-ctl, 5756775 G2048-B (all `afterok:5756761`, failed), 5756776 D3-adam-cont (chained to 5756768); 5756755 D3
and 5756757 D5 (normal queue, replaced by the debug fast lane, as the lead asked).

**GBS 2048 to 1,000.** 501 → 1,000 on normal, 2 nodes, checkpoints at 750 and 1,000 (`SAVE_INTERVAL=250`, ~1 min each),
validation (8,192 sequences) at 1,000. No smoke measured a step (the GBS smokes died at load), so the walltime uses the
lead's 32 s per step. Start-up to step 502 is ~6 min (D3-adam smoke: 4 min to the first step, 129 s for step 501). Add
500 × 32 s = 267 min, validation ~4 min, two saves ~2 min and the 15-min exit margin: 294 min. The limit is **5:15**
(315 min), which holds up to 34.6 s per step; from the measured GBS-512 step I expect 30–31.5 s. **The analysis reports the
gap and slope over 651–750 and over 901–1,000** against the GBS 2048 control. No dependency (normal waits 12–36 h). A
15-step smoke of the pair (`-smoke2`, own run names, 4 × 0:25) runs in the debug lane to check the LR fix, step time and
memory at 128 microbatches per rank. **If it fails, cancel 5756982 / 5756983 before they start.**

**GBS 128 stays on normal.** A 4 + 4-node debug job (K = 4 per rank) does not fit in 28 min. Step ≈ fixed + 0.228 s per
microbatch. The codec arm's fixed part is ≈ 2.2 s on 2 nodes and 1.3 s on 8 (REF-fast8 3.11 s at K 8), so ≈ 1.65 s on 4
nodes, giving ≈ 2.6 s per step. With 6.2 min to step 502, 499 × 2.6 s = 21.6 min and ~2 min validation, the run needs
≈ 30 min. Resubmitted on normal without dependency, limit 1:10 (expected 32–44 min).

**Debug fast lane** (`-fast8`, as `launch_s5.sh`: 8 nodes × 0:28, 501 → as far as it gets, about 945, no save; D3-fast8's
script = `launch_s5.sh D3-fast8`'s except the time stamp; K = 8 per rank, k = 6 at φ 0.75, 4 at 0.5). Pairing on the same
8-node frame: **G1-fast8 5718734** (`5:acc:lag:1` without snapshot, 501–950) and **REF-fast8 5715147** (B:1.4 + EF,
501–881); the Adam part on the same frame: D3-adam-fast8 − D3-fast8, D5-adam-fast8 − D5-fast8. **No 8-node control
exists**: a gap against the control is the 8-node run minus the 2-node 5566130, with the frame difference measured as
REF-fast8 vs the 2-node reference 5598743 within ±0.0004 (WORKLOG §44). The exact 2-node pair, the validation at 1,000 and
the checkpoint come from the normal-queue D3-adam / D5-adam and the continuation (kept).

**Submit loop** `scripts/debug_queue.sh` with list `data/debug_queue.list`: **pid 87093 on daint-ln003**, log
`data/debug_queue.log` (pack lines `data/debug_queue_pack.log`), started 09:59. Order: D3-adam-fast8 (submitted 5756987
at 09:59), D5-adam-fast8, the GBS 2048 smoke2 pack (in place of the GBS 128 job), D3-fast8, D5-fast8. It submits the next
item only after the previous one has left the queue, so it holds at most one of the user's two debug slots. It retries a
QOS refusal every 60 s and never cancels. The loop needs about 2.5 h if the debug slots are free.

Logs: P = `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1`, Q128 / Q2048 = the same with `gbs128` /
`gbs2048` for `gbs512to2560`.

| id | what | job | nodes × limit | node-h exp. / worst | dependency | log |
|---|---|---|---|---|---|---|
| smokes (done) | pack, failed (above) | 5756761 | 10 × 0:30 | 1.44 used | – | `logs/mbcscs-pack-N-smokes-5756761.log` |
| N1 D3-adam | D3 + Adam `S` + EF + `lag:1`, 501 → 1,000, checkpoint 1,000 | **5756979** | 2 × 2:30 | 3.2 / 5.0 | – | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max1000-ppmon-from500-5756979.log` |
| N1 D5-adam | D5 + the same Adam part | **5756980** | 2 × 2:30 | 3.2 / 5.0 | – | `P-xdcB1.4ef-lk5alag1-sn0.5r0.5-xaSef-xllag1-gdp2-max1000-ppmon-from500-5756980.log` |
| N1 D3-adam-cont | 1,001 → 2,000 from D3-adam's checkpoint (pair 5707219; codec state restarts at 1,001) | **5756986** | 2 × 4:00 | 6.1 / 8.0 | afterok:5756979 | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max3000-ppmon-from1000-5756986.log` |
| N1 D3-adam-fast8 | 8-node fast lane, 501 → ~945 (debug) | **5756987** | 8 × 0:28 | 3.7 / 3.73 | loop | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-xaSef-xllag1-gdp2-max1000-fast8-from500-<job>.log` |
| N1 D5-adam-fast8 | the same, φ 0.5 | loop | 8 × 0:28 | 3.7 / 3.73 | loop | `P-…-sn0.5r0.5-xaSef-xllag1-gdp2-max1000-fast8-from500-<job>.log` |
| N1 D3-fast8 | `5:acc:lag:1`, `SNAP=0.75:0.5`, fast lane | loop | 8 × 0:28 | 3.7 / 3.73 | loop | `P-xdcB1.4ef-lk5alag1-sn0.75r0.5-gdp2-max1000-fast8-from500-<job>.log` |
| N1 D5-fast8 | `SNAP=0.5:0.5`, fast lane | loop | 8 × 0:28 | 3.7 / 3.73 | loop | `P-xdcB1.4ef-lk5alag1-sn0.5r0.5-gdp2-max1000-fast8-from500-<job>.log` |
| N4b G2048 smoke2 | pack G2048-ctl + G2048-B, 501–515 (debug) | loop | 4 × 0:25 | 1.1 / 1.67 | loop | `logs/mbcscs-pack-N-g2048-smoke2-<job>.log` |
| N4b G2048-ctl | GBS 2048, control, **501 → 1,000**, checkpoints 750 / 1,000 | **5756982** | 2 × 5:15 | 8.9 (9.3 at 32 s) / 10.5 | – | `Q2048-gdp2-max1000-ppmon-from500-5756982.log` |
| N4b G2048-B | GBS 2048, B:1.4 + EF, `5:acc:lag:1`, **501 → 1,000** | **5756983** | 2 × 5:15 | 9.1 (9.3) / 10.5 | – | `Q2048-xdcB1.4ef-lk5alag1-gdp2-max1000-ppmon-from500-5756983.log` |
| N4b G128-ctl | GBS 128, control, 501 → 1,000 | **5756984** | 2 × 1:10 | 1.1 / 2.33 | – | `Q128-gdp2-max1000-ppmon-from500-5756984.log` |
| N4b G128-B | GBS 128, B:1.4 + EF, `5:acc:lag:1` | **5756985** | 2 × 1:10 | 1.5 / 2.33 | – | `Q128-xdcB1.4ef-lk5alag1-gdp2-max1000-ppmon-from500-5756985.log` |
| **total worker A** (Stage 0, N1, N4b) | | | | **≈ 50 / 61.7** | | limit 62: D5-fast8 kept |

All new jobs: `bash -n`, `SUBMIT=0`, token diffs (normal D3-adam / D5-adam / continuation = the cancelled scripts but the
time stamp; GBS scripts = the cancelled ones minus LR / MIN_LR, new limits and intervals), Requeue=0, MAX_RESUBMITS=0,
nid006554 in ExcNodeList (`scontrol`), W&B key count 0. The fast-lane runs' run directories did not exist; the normal
runs reuse the directories that launch.sh created when the cancelled jobs were submitted (layout files only).

## N3a: live WAN mode switching and outage recovery at 0.8B (worker E, 2026-12-30 10:40)

**What changed.** The main tree was not edited, apart from this section, `scripts/launch_n3a.sh`, `scripts/n3a_queue.sh`
and `data/n3a_queue.log` in this folder.

- **Worktree:** `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n3a-worktree`, created with `git worktree add --detach … 83980c6`.
  - How the snapshot was reproduced: no commit equals src-80979136496f. 83980c6 differs from it only in
    `patches/optional/{muon-spectral,xdc-codec}/megatron-lm/0001-*.patch`, so those two files were copied from the snapshot.
    The launch.sh hash formula then gives src-80979136496f again.
  - `config.sh`, `logs` and `Megatron-Bridge` are symlinks to the main tree.
- **Edits.** The submodule is changed only through the xdc-codec patch.
  - `xdc_codec.py` (sha256 e563fef970d85298…):
    - `parse_schedule`;
    - `configure(..., schedule=)` and its refusals;
    - `schedule_step` / `_switch` / `_drain_take` / `_psum_now`;
    - docstring section "Link schedule".
  - `train/pretrain.py`: `--xdc-codec-link-schedule`.
  - `launch.sh` (the worktree copy):
    - `XDC_CODEC_LINK_SCHEDULE="s=SET,..."`, validated; it needs B + EF and refuses LINK / CLOCK / RC_EVERY / LEAN / GAP /
      CATCHUP / extrapolation / SNAP / AVG;
    - run tag `-ls<nseg>x<sha8>[-hold]`.
  - New `tests/test_xdc_schedule.py`.
  - Build scripts: `tmp-work/n3a-scripts/`; build products: `tmp-work/n3a-build/`.
- **Snapshots:** source **src-855587df9f44**; code `code/mb-c0e164ed2a_mlm-a0f793dfa4_p-8929d6cc6f22`. Compared with S5's
  p-2ed5c911f51d, only `xdc_codec.py` differs.

**Switch semantics.** The switch happens in `set_step`, before that step's exchange. The coded step n = step − 501 runs on
through all segments: clock phase, `out`/`rand`/`pkt` patterns and ring slots are those of a run with that setting from the
start. Each switch writes one rank-0 line, `xdc_codec step S: link schedule switch i to segment j/J SET (from OLD, after
coded step n): …`.

| state | at a switch |
|---|---|
| Muon momentum, shared basis, gains, caps, dither | kept (nothing restarts) |
| EF residual (per instance, matrix) | kept. The next message codes A + eps in the new setting. eps is always computed from the message as sent, never from a drained piece |
| acc (undelivered bulk) | kept with its count. Link → clock: filled iff some matrix holds a remainder. Clock → link: j = n % k |
| late-bulk ring, leaving `lag:d` | **applied, not dropped**: the bulk of step m is added at m + d on top of the new setting. If m + d is a lost step it goes into the sender's acc. Entering `lag:d`: the ring starts empty, so the first d steps apply their head only |
| held message, leaving `clock:k:h:hold` | the remaining 1/k shares are applied at the steps the clock would have used (lost step: into acc). Entering hold: nothing held |
| own-gradient correction, leaving `own:d` | applied at m + d: instance 0 adds −a_m/2 and instance 1 adds +b̂_m/2, i.e. the late swap (b̂_m − a_m)/2. `own:inf` has none |
| dark hold | decided per step from that step's setting |
| bulk-bin noise nu², caps | rescaled per bin by N_new / N_old (messages of N steps: clock k, link jbar; head bins 1) |
| pure-message sum (noise estimate) | formed on lag / own / hold steps and on any step that applies a drained piece |

Several segments with one and the same setting (and a single segment) run the old arithmetic. The unit test checks this
bitwise.

**Job table.** All jobs run in debug. Each item is submitted by the loop only after the previous job has left the queue
and ended COMPLETED 0:0. The loop is **pid 289725 on daint-ln003** (nohup setsid), log `data/n3a_queue.log`. That log
records each job id and scontrol's Requeue / ExcNodeList / TimeLimit. Every job has no requeue, MAX_RESUBMITS=0,
nid006554 excluded and SRC src-855587df9f44.

| id | what | job id | nodes × limit | expected / worst node-h | dependency | log |
|---|---|---|---|---|---|---|
| unit | `tests/test_xdc_schedule.py` (NPROC 2, CPU) | loop | 1 × 0:15 | 0.1 / 0.25 | none (waits for a debug slot) | `logs/mbcscs-n3a-unit-<job>.log`, `logs/unit-<job>-0.log` |
| FC-smoke | `501=5:acc:lag:1,505=clock:2:5:hold,510=5:acc:lag:1`, from 5566130 @500, exits at 515, no save | loop | 2 × 0:30 | 0.35 / 1.0 | unit 0:0 | `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-xdcB1.4ef-ls3x2ec641ac-gdp2-max1000-n3afc-smoke-from500-<job>.log` |
| FC (run 1) | fibre cut: `501=5:acc:lag:1,651=clock:2:5:hold,851=5:acc:lag:1`, fast8 | loop | 8 × 0:28 | 3.65 / 3.73 | smoke 0:0 | `logs/…-xdcB1.4ef-ls3xc67f13c1-gdp2-max1000-n3afc-fast8-from500-<job>.log` |
| BH (run 2a) | lag:1 with `5:acc:out:50:5+h` over 547–551, 647–651, …, 947–951, DARK=hold, fast8 | loop | 8 × 0:28 | 3.65 / 3.73 | FC 0:0 | `logs/…-xdcB1.4ef-ls11x065e74cf-hold-gdp2-max1000-n3abh-fast8-from500-<job>.log` |
| BO (run 2b) | the same windows as `5:acc:own:5`, fast8 | loop | 8 × 0:28 | 3.65 / 3.73 | BH 0:0 | `logs/…-xdcB1.4ef-ls11x7776639b-gdp2-max1000-n3abo-fast8-from500-<job>.log` |
| run 3 | bursty packet loss | not built | – | – | – | – |
| **total** | | | | **≈ 11.4 / 12.45** (cap 20) | | |

The fast-lane runs are expected to stop at about step 945 (G1-fast8 reached 946). That covers the switches at 651 / 851 and
four blackouts; the fifth (947–951) most likely falls past the end. **A run that stops before step 900 must be marked in
its row**; none has run yet. The full 2-node `.sbatch` records (n3afc / n3abh / n3abo `-from500`, without `-fast8`) were
generated by SUBMIT=0 and **not submitted**.

**Pairing.**
- Run 1 is compared against G1-fast8 5718734 (5:acc:lag:1) and REF-fast8 5715147.
  - FC: steps 501–650 should match G1-fast8 exactly (same arithmetic; the token diff against 5718734's record differs only in
    paths, SRC and `--xdc-codec-link-schedule` vs `--xdc-codec-link`).
  - Then: the loss gap over 651–850 and the recovery after 851.
- Runs 2a / 2b use the same pair. BH / BO should equal G1-fast8 up to 546.
- There is no 8-node control; 5566130 / 5598743 / F3 5725934 serve only for the 2-node frame.

**Naive-stepping comparison** for 2a / 2b:
- O3 **5711759** (`5:acc:out:50:5+h`, dark = step, so Muon steps on its momentum alone) on the 100-step debug screen 501–600.
  Its lost steps 547–551 are the first blackout here.
- Its hold twin is H1 5713078.
- Neither has lag:1 around the blackout.
- An exact naive twin of BH (DARK=step) would be one more fast8 run (3.73 node-h); it was not submitted.

**What "resync" means in 2b (OWN-ALL, own:5).**
- During a blackout step m, each datacenter applies its own gradient in place of the other's (one weight set, instance 0's
  view).
- At m + 5 (steps 552–556 for the first window), the swap (b̂_m − a_m)/2 is applied. That is the resync: afterwards the sum
  equals what the on-time exchange would have applied.
- The bulk of 546, which was in flight, is applied at 547. Lag:1 restarts at 552 with an empty ring.
- `own:inf` would never resync.

**Run 3 (bursty packet loss): not expressed by the existing modes, not built.**
- `pkt:p` loses packets i.i.d. per step. There is no time-correlated loss process.
- With the schedule, only deterministic windows of i.i.d. loss could be approximated (`lag:1+pkt:p` or `5:acc:pkt:p+h`
  segments).
- A real burst model needs a new pattern, e.g. `ge:pGB:pBG:lossB`: a seeded two-state Gilbert–Elliott chain per step (or
  per packet), shared by both sides like the pkt seeds, with the same per-packet loss mask and accounting as `pkt`.
- Repair: "repair" is lag:1 plus bits, and deferral is acc. An in-window repair variant does not exist either.

**What the lead must check.**
- **Unit test log:**
  - every `CHECK … PASS`, no `FAIL`;
  - last line `ALL PASSED`, exit 0.
  - Covered: parse / configure refusals; bitwise equality of one segment and of equal segments against the plain run for
    lag:1, clock 2:5:hold, out:6:3+h hold, own:3, own:inf, lag:1+pkt; the handovers FC1 / FC2 / BH / BO / PB (EF, acc,
    drained pieces, held shares, own corrections, lost flags, noise rescale, psum).
- **Smoke log:**
  - checkpoint 500 loaded;
  - lm loss at 501 = **2.941169** (= 5566130);
  - a switch line at 505 with "late bulk … ring … 1 piece" and the bulk noise ×2;
  - a switch line at 510 with "held bulk … 1 share" and the noise ×0.5;
  - skipped / nan 0, `mom_mismatch` / `basis_mismatch` 0;
  - step times similar to G1's;
  - srun exit 0, sacct COMPLETED 0:0.
- **Runs:**
  - switch lines at 651 and 851 (FC) and at every window edge (BH / BO);
  - BH: `dark step held` at 547–551, 647–651, …;
  - last step reached (≥ 900?);
  - FC losses equal to G1-fast8 over 501–650.

**Blockers.**
- The debug QoS (2 submitted / 1 running per user) is shared with the other workers. The loop waits; it started behind
  5756987 and 5757457.
- The loop stops at the first job that does not end COMPLETED 0:0. That gate is stricter than "long runs gated on the smoke".
  So a failed FC also holds back BH / BO; restart the loop with the remaining items after checking.

## N4c: GPU overhead microbenchmark of `SB` with amortised basis (worker F, 2026-12-30 11:00)

**Scripts** (new, nothing else changed): `scripts/n4c_shapes.py` (login node, log analysis → `data/n4c_shapes.json`),
`scripts/n4c_sb_bench.py` (timing + correctness check, run in the container through `tests/run_dion_tests.sbatch` with
`TEST=` this script, `NPROC=4`, `N4C_MODE=check+tiny | bench`, `N4C_MODELS=`), `scripts/n4c_queue.sh` (submit loop).

**Shapes** (exact per-rank sets of one DC = instance 0; `n4c_shapes.py` prints the checks): from the spectral adapter's
per-rank CSV (rows, cols, QKV part, count; summed over one stagger cycle), which equals the codec's set rank by rank where a
codec run exists.

| model | source | ranks / DC | Muon matrices (parts) / DC | values / DC | values per rank | check |
|---|---|---|---|---|---|---|
| 0.8B | adapter rows of control 5566130 (in run 5740092), step 500 | 4 (0–3) | 101 (122) | 518.1 M | 122.9–137.2 M | = codec log of 5740092 (matrices, parts, values per rank) |
| 9B | adapter of smoke 5739823, steps 502–505 | 8 (0–3, 8–11; PP2 × DP4) | 133 (160) | 7.16 G | 789.6–973.3 M | = codec CSV of 5739823 per rank; instance mapping from its codec log |
| 35B-A3B | adapter of control 5594476, steps 1501–1524 | 16 (0–7, 16–23; PP2 × DP8) | 21,239 (21,272) | 34.49 G | 2,103–2,239 M | no codec run on 35B-A3B exists; instance-1 ranks (+8) hold the same shapes |

Included: every matrix Muon holds (attention / linear-attention projections with QKV split into 4 parts, dense MLP, MoE
experts 1024×2048 / 2048×512, MTP projections; on 35B-A3B also 41 matrices 256×2048 and 41 of 1×2048, probably routers
and shared-expert gates). Excluded: the Adam-side parameters (embedding / output layer, norms, biases, other non-matrix
tensors; they go through 1-bit Adam `S`). Assumption for 35B-A3B: the codec codes the same set as the adapter (0
skipped, as on 0.8B and 9B).

**What is timed** (per rank, per step; fp32 data and basis, fp32 matmuls without TF32 as the codec; random fp32 inputs
with a decaying spectrum; warm-up, `torch.cuda.synchronize()` around each phase, median and min–max over repeats):
encode = projection C = (Uᵀ X) Q + 8 bin scales (float64 sums) + 1-bit sign packing; decode = unpack + scales +
reconstruction U (msg Qᵀ); basis = N = μ² M + (1 − μ²) g and `Basis.build` (fp64 Gram eigh, fp64 QR, fp64 geqrf, cast
fp32: same algorithm and precision, batched over equal shapes) + the compact-WY factor T (fp64). Reported: ms per step and
% of T_step for encode, decode, basis/K at K = 1, 10, 50, and total = encode + 2 × decode (own message for the EF
residual + the other DC's) + basis/K. **Per-rank accounting**: each rank codes only the matrices it owns; ranks of a DC run
in parallel, so every number is the maximum over the DC's ranks (DC GPU-seconds = sum over ranks, given separately). The
35B-A3B rank sets (≈ 2.2 G values) are timed in batched chunks of ≤ 2²⁸ values (fp64 basis calls ≤ 2²⁶), summed inside
one synchronized phase per rank. T_step: 8.0 s (0.8B, 5566130), 36.8 s (9B, 5726851), **94.7 s** (35B-A3B control 5594476:
median of steps 1501–1600, min 93.7 s; step 1501 with start-up excluded by the median).

**Differences from the reference `SB`** (`encode_sb`, `Basis.fwd/inv` with `torch.ormqr` per part): (1) the transform uses
the compact WY form Q = I − Y T Yᵀ of the same fp32 Householder reflectors as batched GEMMs (T stored in fp32: m² extra
floats per part); (2) bin scales as L-shaped float64 sums + `index_add` instead of 8 masked sums over a per-step m×n int64
bin map; (3) signs are 1 bit (C ≥ 0 → 1), so an exact C = 0 decodes to +s_b instead of 0; (4) batched over equal shapes, no
Python loop over parts or coefficients. Not timed: EF add / residual (elementwise), the isfinite guard, statistics,
entropy counting. The reference loop (`encode_sb` per part, same basis) is timed too for comparison.

**Verification** (`N4C_MODE=check`, → `data/n4c_check.txt`): small shapes (1×64 … 100×300, odd sizes for padding) and
production shapes (512×2048, 1024×3584, 2048×12352, 4096×12288): pack/unpack bitwise; the quantiser on the reference's
coefficients bitwise (scales, signs, message; scales within 1 ulp allowed for float64 summation order); forward and
inverse transform within 2e-5 relative (fp32: the WY GEMMs and cuSOLVER ormqr sum the same products in another order);
sign flips ≤ 1e-4 of the coefficients (only rounding-level coefficients can flip; the X̂ difference is these flips, reported);
batched basis = reference up to eigenvector column signs (|U|, Y, τ within 1e-5, U's column signs = d's, which leaves X̂
unchanged); no exact zeros.

| what | job | nodes × limit | log / output |
|---|---|---|---|
| check + tiny shapes (all phases, all models shrunk) | in loop | 1 × 0:15 (debug) | `logs/mbcscs-n4c-check-<id>.log`, `data/n4c_check.txt`, `data/n4c_sb_overhead_tiny.md` |
| bench 0.8B + 9B (only if the check passed) | in loop | 1 × 0:30 (debug) | `logs/mbcscs-n4c-bench1-<id>.log`, `data/n4c/main_0.8B-9B_g*.json` |
| bench 35B-A3B | in loop | 1 × 0:30 (debug) | `logs/mbcscs-n4c-bench2-<id>.log`, `data/n4c/main_35B-A3B_g*.json` |

Worst case 1.25 node-h. Submit loop `scripts/n4c_queue.sh`: pid 144036 on daint-ln003, log `data/n4c_queue.log` (one job at
a time, refusals retried every 60 s, never cancels). **Result table**: `data/n4c_sb_overhead.md` (+ `.json`), rewritten
after each bench job with every model done so far; `python3 scripts/n4c_sb_bench.py merge` redoes it on the login node
from the per-GPU files (saved after every rank set, so a timeout keeps the finished sets).

**For the lead to check**: `N4C CHECK PASSED` and the flip counts in `data/n4c_check.txt`; the notes column (basis or
reference passes cut by the time budget) and `cpus` in the per-GPU JSON meta (288 expected; a single core would inflate the
launch-bound per-matrix loops: eigh, the reference); the bench job states (TIMEOUT → run the merge); the reference loop
against the codec time measured in runs (`sec_hook + sec_opt`: 0.8B 1.23 s/step at K = 1 and 0.35 s at K = 10, 5735923;
9B 7.5 s and 3.6 s, 5739823; those include statistics and EF, so they should be above the reference loop here).

## N2b: 35B-A3B tiny collectives, measured census and synthetic RTT (worker N2b, 2026-12-30 10:20–11:05)

**Where the 662 come from.** `analysis/2026-12-22-wan-link-model` took them from the NCCL-inspector logs of 3708048
(WORKLOG line 186: "662 tiny AllReduces over the 16 ranks of a stage (aux-loss token counts)", steps 401–450, GBS 512). In the
code (35B snapshot `mb-c0e164ed2a_mlm-a0f793dfa4`): the recipe uses `moe_router_load_balancing_type='global_aux_loss'`
(coefficient 1e-3), so every MoE router, in every microbatch's forward, calls `_apply_global_aux_loss` →
`moe_utils.get_tokens_per_expert_and_token_count` → `reduce_from_tensor_model_parallel_region` → `mappings._reduce`:
one `all_reduce` of the 256 expert token counts (int64, 2 KB) over `tp_dp_cp` = the 16 data-parallel ranks of the stage,
which span both instances. Count per step and rank = routers on the stage × microbatches per rank: GBS 512 / DP 16 = 32
microbatches; stage 0 holds 21 MoE layers (layout `Et*21|t*19mL`), stage 1 19 + the MTP layer = 20, so 672 / 640 per
step (mean 656; the inspector's 662 adds the per-step tracker reductions). These calls sit inside the TE CUDA graphs
(`cuda_graph_modules` attn, **moe_router**, moe_preprocess) in production.

**Arithmetic check of the brief.** 50 ms × 662 ≈ 33 s holds for **GBS 512**. In the GBS 4096 frame (5594476) a rank runs
256 microbatches, so the count is ×8 (stage 0: 5,376 per step) and 50 ms would add ≈ 270 s to a ≈ 100 s step; with the
14.5-min start-up that frame cannot reach all settings in a 30-min debug job (and the 12–36 h normal queue was the
alternative). **So both jobs use the GBS 512 frame of 5594474** (the same step-1,500 checkpoint of 5577149, same layout,
same data index: train_iters 1,600, 1T ramp at GBS 512); the per-microbatch count makes the GBS 4096 numbers a
multiplication, stated with the results.

**Code** (worktree `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n2b-worktree`, base **83980c6** = source snapshot
**src-4c2f5639871b** used at 35B by smoke 5727350, except its muon-spectral patch, which these runs do not load; base
patches and set `muon-zero1` identical to 5594474's `src-85ec336c93ab`). New source snapshot **src-30e556030f04**, code
snapshot `mb-c0e164ed2a_mlm-a0f793dfa4_p-8807cbe9ef83` (set `muon-zero1`, existed, `.src_ready`). No submodule change.
Diff: `data/n2b_worktree.diff`.
- `train/xdcnet.py` (new, off unless `--xdcnet-dir`): installed in `pretrain.py` main() before any Megatron import;
  wraps torch.distributed's collectives, `_coalescing_manager` (bound by `param_and_grad_buffer` at import) and
  `batch_isend_irecv`. DC of a rank = its optimizer instance (DP rank // (DP / instances)); table by one
  `all_gather_object` at train start, checked against the intra-instance DP group. Per call: crosses the DC boundary
  (group ranks in > 1 DC), label = function[group size]@first four megatron/train frames, payload = bytes of the largest
  tensor argument, class (moe-aux, moe-logging, grad-param, grad-small, optimizer-stats/-large, loss-logging, control,
  p2p, other) from the label. Cross-DC launches are timed by two CUDA events on the current stream (until the result is
  usable there, incl. the delay). **RTT** = `torch.cuda._sleep` (calibrated cycles/ms at train start) on the current
  stream after each cross-DC launch, so consumers wait rtt longer; a coalesced block (the gradient buckets'
  inter-instance all-reduce, run synchronously on the communication stream with two instances) is one launch.
  Output `<run>/logs/xdcnet/xdcnet_r<rank>.jsonl` (one line per step window and rank; header line with the DC table and
  calibration) and per step one line `xdcnet r0:` / `xdcnet r31:` in the job log (stage 0 DC 0 / stage 1 DC 1).
- **Local mode** (`--xdcnet-local S`): from step S the `tp_dp_cp_group` of every MoE router (incl. MTP) is swapped for
  the intra-instance DP group (8 ranks; needs TP = CP = 1, checked). **What changes in training:** the global aux loss
  of each MoE layer is computed from the expert token counts of the own datacenter's 8 DP ranks (accumulated over the
  step's microbatches, `total_num_tokens` = local × 8 consistently) instead of all 16, so the load-balancing gradient on
  the router logits follows the DC's expert frequencies; the logged load_balancing_loss is per DC. The lm loss and its
  forward value at the first step are unchanged (the aux term enters only the backward via `MoEAuxLossAutoScaler`);
  differences start at step 2. Everything else stays global: gradient all-reduce, loss logging reductions (so the logged
  lm loss stays comparable), optimizer statistics and exit / control flags (making those local could desynchronize the
  datacenters).
- `pretrain.py` +21 lines (3 args, install, 3 callbacks registered first); `launch.sh` +22 lines (`XDCNET`,
  `XDCNET_RTT`, `XDCNET_LOCAL`; XDCNET needs `CUDA_GRAPHS=0` and `GLOBAL_DP>1`).
- **CUDA graphs off in all N2b jobs**: graph replays bypass Python, so the census needs eager mode (October: GBS 512
  eager 15.5 s vs 11.7 s per step with graphs, WORKLOG line 143). The delay is GPU-side, so its cost transfers.
- Small MoE configuration exists (`launch.sh smoke`: 35B-A3B block shrunk to 4 layers, 32 experts, mock data): used as
  the unit check on 2 nodes (PP 2, EP 2, DP 4 → two DCs of 2; 8 microbatches; stage 0 3 routers, stage 1 1 + MTP).

**Jobs** (`scripts/launch_n2b.sh unit|A|B`; all: no requeue (`SBATCH_NO_REQUEUE=1`, the loop also checks `Requeue=0`),
MAX_RESUBMITS=0, nid006554 excluded by `scripts/bin/sbatch`, pinned src-30e556030f04, `checkpoint.save=null`, W&B key
count 0; `bash -n`, py_compile (python3.11), `SUBMIT=0` and inspection done; A's TRAIN_ARGS against 5594474's command:
only xdcnet args, `cuda_graph_impl=none`, no muon_spectral monitor (plain Muon; adapt:0:1 is arithmetic-neutral,
WORKLOG line 473), `ckpt_step=1500` (5594474 loaded 1,500 as latest), save null, exit settings; B = A + `--xdcnet-local
1501`). RTT schedule A / B: **1501–1503 0 ms, 1504–1505 50 ms, 1506–1507 10 ms, 1508–1510 1 ms, 1511–1512 0 ms**
(largest first in case the start-up is slow; expected extra ≈ 2 × 33 + 2 × 6.6 + 3 × 0.66 ≈ 81 s; 11 steps at ~20–30 s
eager → steps done ≈ 7 min after step 1501, which ends ≈ 14–15 min after the start; exit at 28 min / end − 2 min).
Unit RTT: 0 for 1–4, 1 ms 5–6, 10 ms 7–8, 50 ms 9–10, 0 from 11, local from 13, 50 ms 15–16.

Submit loop `scripts/n2b_queue.sh`: **pid 149869 on daint-ln003**, log `data/n2b_queue.log`, started 10:59; order unit →
A → B, one job at a time, refusals retried every 60 s, never cancels. Gates: unit must be COMPLETED with the census of
step 9 (50 ms) and the local-mode line of step 13 in its log; A must be COMPLETED with a 50-ms step (1504); otherwise
the loop stops without submitting the rest.

| id | what | job | nodes × limit | node-h exp. / worst | log |
|---|---|---|---|---|---|
| unit | small MoE census + RTT + local-mode check, 20 steps (debug) | 5758031 COMPLETED (0.25 node-h) | 2 × 0:20 | 0.3 / 0.67 | `logs/mbcscs-smoke-q35a3b-2n-ep2-pp2-lay3x-mbs1-gbs32-sl4096-nocg-hybridep-muon-zero1-gdp2-n2b-unit-<job>.log` |
| A | 35B-A3B, aux counts global, RTT schedule, 1501–1512 (debug) | 5758113 COMPLETED (2.26 node-h) | 8 × 0:30 | 3.2 / 4.0 | `logs/mbcscs-train-q35a3b-gbs512to2560-sl4096-muon-zero1-gdp2-max1600-n2b-xnetA-gbs512-from1500-<job>.log` |
| B | the same, aux counts DC-local from 1501 (debug) | 5758992 COMPLETED (2.28 node-h) | 8 × 0:30 | 3.2 / 4.0 | `logs/…-n2b-xnetB-gbs512-from1500-<job>.log` |
| **total N2b** | | | | **≈ 6.7 / 8.67** | |

**Optional `SB` lean smoke: not built.** `analysis/2026-12-27-programme-additions/f2_sb.patch` (made on ebd4cfe) does not
apply to base 83980c6: `git apply --check` fails in launch.sh, the xdc-codec patch (hunk at line 118) and
tests/test_xdc_codec.py, and `--3way` leaves conflicts there. Missing: a merged xdc-codec patch with SB (Brief G merged
one into the main tree, uncommitted: its `src-24fb4ec5fecd`, WORKLOG line 2561) and a statement that SB runs with
`XDC_CODEC_LEAN=1` on 35B (the patch's docstring lists lean as incompatible with link impairments only).

**For the lead to check in the logs**
- unit: `xdcnet r0: DC …` header (DC table, intra-DC group, cycles/ms ≈ 1.7–2.0e6), per-step `xdcnet r0:` /
  `xdcnet r7:` lines: moe-aux launches = 8 × 3 (stage 0) and 8 × 2 (stage 1) per step, their time ≈ launches × rtt at
  1 / 10 / 50 ms; `local mode from step 13: … routers` and moe-aux cross-DC = 0 from step 13; no Traceback.
- A: `successfully loaded checkpoint … iteration 1500`; **lm loss at 1501 = 5594474's 2.028158** (the instrumentation must
  not change the arithmetic; graphs off is the only other change, also arithmetic-neutral in principle — a mismatch would
  be graphs vs eager, report it); steps 1502–1512 against 5594474 (2.008387, 2.065922, 2.013883, 2.063753, 1.993823, …;
  run-to-run noise of this MoE ≤ ~4e-4); per step from `xdcnet r0/r31:`: cross-DC launches, calls, bytes, GPU time by
  class and label (JSONL for all 32 ranks); step-time increments of 1504–1510 against the 0-ms steps 1502–1503 and
  1511–1512 vs launches × rtt.
- B: `local mode from step 1501: N MoE routers …` (N = 21 on stage 0, 20 on stage 1), moe-aux cross-DC 0, the remaining
  cross-DC launches and their RTT cost; **lm loss 1501 identical to A's**, 1502–1512 B − A (and B − 5594474) = the effect
  of DC-local load-balancing statistics over 11 steps, compared with A − 5594474 as the noise floor.
- GBS 4096 projection: multiply the moe-aux count by 8 (256 microbatches) per step, the other classes by their own
  per-step counts.

### N2b results (analysis 2026-12-30, jobs 5758031 / 5758113 / 5758992)

Script `scripts/n2b_analyse.py` (login node, JSONL of all 32 ranks + job logs) → `data/n2b_results.md` (all tables, both
stages, every call site) and `data/n2b_results.json`. Jobs: unit 5758031 COMPLETED (7:29), A 5758113 COMPLETED (16:56),
B 5758992 COMPLETED (17:05); all exit 0, no Traceback, no requeue, nid006554 excluded; **4.79 node-h used** (2 × 0:07:29 +
8 × 0:16:56 + 8 × 0:17:05; planned 6.7 / 8.67).

**Checks.**
- unit (small MoE, 2 DCs of 2): DC table [0,0,1,1,0,0,1,1] as built by Megatron; moe-aux 24 launches per step on stage 0
  (8 microbatches × 3 routers); step window 1.0 s → 3.3 s at 50 ms (+2.3 s; 49 launches × 50 ms = 2.45 s); local mode
  from 13: "3 MoE routers … over [0, 1] instead of [0, 1, 2, 3]", moe-aux cross-DC 0, 24 launches left, +1.23 s at 50 ms
  (24 × 50 ms = 1.2 s).
- **lm loss at 1501: A 2.028158 = 5594474's 2.028158; B 2.028158 = A** (7 printed digits). Graphs off and no spectral
  monitor leave step 1501 unchanged. Skipped / nan iterations 0 in all 12 steps of A and B; checkpoint 1,500 of 5577149
  loaded; both ran 1501–1512 and stopped at `exit_interval` (exit 0). Sleep calibration 1.978e6 cycles / ms on every GPU.
- RTT per step (A and B): 1501–1503 0 ms, 1504–1505 50 ms, 1506–1507 10 ms, 1508–1510 1 ms, 1511–1512 0 ms.

**Census: cross-DC collectives per step at GBS 512, 0-ms steps (1502, 1503, 1511, 1512), A.** Counts are identical on all
16 ranks of a stage (only the exit step 1512 adds one barrier). Time = CUDA-event time on the issuing stream without
injected delay, mean per step over 16 ranks × 4 steps; it includes waiting for the slowest peer (skew), so it is not
network time and not exposed time.

| class | call site | stage 0: launches (calls) | stage 1: launches (calls) | payload per call | payload per step and rank | time / step s0 / s1 (ms) | per launch s0 / s1 (ms) |
|---|---|---|---|---|---|---|---|
| moe-aux | `all_reduce[16]` mappings._reduce ← moe_utils.get_tokens_per_expert_and_token_count ← router._apply_global_aux_loss | **672** | **640** | 2,048 B (256 × int64) | 1.38 / 1.31 MB | 1,205 / 979 | 1.79 / 1.53 |
| grad-param | coalesced `all_reduce[2]` param_and_grad_buffer.start_grad_sync (inter-instance shard all-reduce, one block per bucket group) | 108 (108) | 4 (4) | 42.6 MB / 1.115 GB | 4.605 / 4.461 GB | 732 / 255 (comm stream, overlapped) | 6.8 / 63.8 |
| grad-small | `barrier[32]` timers.start ← finalize_model_grads (Megatron timers, `barrier_with_L1_time`) | 4 | 4 | 0 | 0 | 46 / 665 | 11 / 166 (pipeline wait) |
| loss-logging | `all_gather_into_tensor[32]` timers._get_elapsed_time_all_ranks ← training_log writers (tb / wandb / mlflow / comet) | 4 | 4 | 1,536 B | 6 KB | 5.5 / 5.3 | 1.4 / 1.3 |
| loss-logging | `barrier[32]` timers.start / stop ← training_log | 2 | 2 | 0 | 0 | 4.5 / 2.2 | 2.2 / 1.1 |
| loss-logging | `all_reduce[16]` multi_token_prediction.reduce_metrics_in_tracker (MTP loss) | – | 3 | 4 B | 12 B | – / 2.0 | – / 0.7 |
| moe-logging | `all_reduce[16]` moe_logging._sync_metrics (reduce_group + DP average) | 2 | 2 | 164 B | 328 B | 4.2 / 4.3 | 2.1 / 2.2 |
| control | `all_gather[32]` sig_utils.signals_received, `all_reduce[32]` checkpoint_and_decide_exit, `all_gather_into_tensor[32]` timers min/max string, `barrier[32]` timers.start ← schedule | 4 | 4 | 4–1,536 B | 1.7 KB | 4.3 / 4.5 | 1.1 / 1.1 |
| other | `all_gather_into_tensor[32]` DataWaitTimer.on_train_step_end (harness callback in train/pretrain.py) | 1 | 1 | 128 B | 128 B | 60 / 53 | 60 / 53 |
| other | `all_reduce[16]` train.py:train_step (stage 1) | – | 1 | 8 B | 8 B | – / 5 | – / 5 |
| **total** | | **797** | **665** | | 4.607 / 4.462 GB | | |

- **Gradient exchange**: each bucket group's inter-instance step is one `_coalescing_manager` block holding one 2-rank
  `all_reduce` of the rank's ZeRO-1 shard with its partner in the other DC (synchronous, on the DDP communication
  stream; one launch = one injected RTT). Stage 0 has 108 groups (layer-wise layout, dispatched by the backward hooks,
  overlapping the backward); stage 1 4 groups dispatched at the end of its backward. **Sum over the DC-0 ranks: 72.53 GB
  per direction per step**, the 72.4 GB of the link model. The intra-DC reduce-scatter / all-gather, the stage-0 ↔ 1
  embedding all-reduce, PP send / recv, grad-norm all-reduces (group of 16 = one instance) and the HybridEP metadata
  all-gather are all intra-DC (census rows with cross = 0, in `data/n2b_results.md`).
- **Not visible**: (i) anything inside one NCCL call: its algorithm (a 16-rank ring / tree crossing the boundary can need
  several WAN round trips; the model here is one RTT per launch) and the payload's transfer time at link capacity (not
  emulated; the link model covers bytes); (ii) the expert dispatch / combine data movement (HybridEP custom kernels, not
  torch.distributed; intra-node); (iii) collectives inside CUDA graphs: in production the 672 / 640 router all-reduces
  run inside the TE graphs (`moe_router` scope), same NCCL ops and counts, but no Python hook, which is why N2b ran with
  graphs off; (iv) collectives issued from C++ (none expected).

**Step time against injected RTT** (Megatron's elapsed time per iteration; 0-ms mean over 1502, 1503, 1511, 1512: A 17.64 s,
B 17.72 s, spread ±0.2 s; prediction = cross-DC launches on stage 0 (the longer list) × RTT)

| RTT | A step (s) | A + vs 0 ms | A predicted 797 × RTT | B step (s) | B + vs 0 ms | B predicted 124 × RTT | A − B (moe-aux part) vs 672 × RTT |
|---|---|---|---|---|---|---|---|
| 0 ms | 17.88 / 17.71 / 17.49 / 17.48 | 0 | 0 | 17.97 / 17.67 / 17.73 / 17.51 | 0 | 0 | 0 (−0.08) |
| 1 ms (1508–1510) | 18.99 / 17.96 / 18.16 | +0.73 (mean) | 0.80 | 17.48 / 17.47 / 17.52 | −0.23 (noise) | 0.12 | +0.96 vs 0.67 |
| 10 ms (1506–1507) | 25.54 / 25.90 | **+8.08** | 7.97 | 18.69 / 18.49 | **+0.87** | 1.24 | +7.21 vs 6.72 |
| 50 ms (1504–1505) | 58.15 / 58.23 | **+40.55** | 39.85 | 23.87 / 24.08 | **+6.26** | 6.20 | +34.3 vs 33.6 |

- Agreement: A within +1.4 % (10 ms) and +1.8 % (50 ms) of launches × RTT; at 1 ms the effect (0.8 s) is at the noise
  level (the first step after a switch, 1508, is +1.35, the next two +0.31 / +0.52). The moe-aux delays are fully
  serial on the critical path (A − B = 1.02–1.07 × 672 × RTT); the measured injected time on the stream confirms it
  (moe-aux event time 34.7 s per step on stage 0 at 50 ms = 672 × 51.6 ms).
- **What remains in B** (stage 0, 124 launches per step; stage 1 24): 108 gradient-bucket blocks (5.4 s at 50 ms, 1.08 s
  at 10 ms, 0.11 s at 1 ms) and 16 control / logging launches (7 timer barriers, 5 timer all-gathers, 2 exit / signal
  checks, 1 moe-logging DP average, 1 harness DataWaitTimer gather: 0.8 / 0.16 / 0.016 s). Measured +6.26 s at 50 ms (=
  prediction), +0.87 s at 10 ms (below 1.24: part of the bucket delays hide behind the backward on the communication
  stream), nothing measurable at 1 ms. The 16 control / logging launches are artefacts of Megatron's timer barriers and
  per-step logging (removable: `barrier_with_L1_time` off, timers logged less often, the harness gather off); the 108
  bucket launches are the layer-wise bucket layout (fewer, larger buckets → fewer RTTs).
- At 0 ms the tiny collectives cost nothing measurable: B's 0-ms step is 17.72 s against A's 17.64 s although A spends
  1.2 s of event time per step in them (that time is peer skew, which reappears elsewhere in B).
- Caveat: CUDA graphs off. The 0-ms step (17.6 s, no spectral monitor) is not slower than production: 5594474 (graphs on,
  spectral adapt monitor) took 19.9–49.8 s at 1502–1512 (median 24.3 s, slow steps after the resume) and 16.1–20.7 s at
  1550–1555 (median 18.7 s). The delay is a GPU-stream kernel, so the added time should transfer to the graph-captured
  production step, where the router all-reduces would get the same per-launch delay.

**Loss effect of DC-local MoE statistics** (lm loss; noise floor = A − 5594474, the same arithmetic run eager vs graphs + monitor)

| step | 1502 | 1503 | 1504 | 1505 | 1506 | 1507 | 1508 | 1509 | 1510 | 1511 | 1512 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B − A (1e-5) | +0.4 | +2.4 | +4.8 | +5.0 | +8.5 | +10.4 | +11.1 | +10.1 | +14.8 | +15.4 | +12.1 |
| A − ctl (1e-5) | −1.1 | +0.8 | +1.8 | −1.0 | +0.8 | +1.1 | +0.1 | +3.9 | +1.1 | +0.9 | −5.6 |

- B − A is positive at all 11 steps and grows to +1.2–1.5e-4 (mean +8.6e-5); the floor A − ctl has mean +0.3e-5, sd
  2.4e-5, max |5.6e-5|. From 1506 on B − A exceeds the floor: a small, systematic loss cost of per-DC load balancing
  (≈ 0.007 % of the loss after 11 steps; MTP loss B − A +1.6e-4 at 1512). Its long-run size needs a longer run.
- The logged `global_load_balancing_loss` (A: 1.488–1.510, flat, = ctl within 6e-4) is in B the per-DC statistic: 1.512
  at 1501 (same weights, different statistic: +0.0027) falling to 1.425 at 1512 (−5.7 %). The routers balance the
  statistic they are given quickly; whether the global balance gets worse in B was not measured (needs the global
  counts logged next to the local ones).

**GBS 4096 (5594476 frame): extrapolation, not measured.** Per microbatch and rank the census is exact: 21 (stage 0) / 20
(stage 1) router all-reduces of 2,048 B. At 256 microbatches per rank: **5,376 / 5,120 per step** (11.0 / 10.5 MB); the
gradient (108 / 4 blocks, 72.5 GB per direction) and control / logging launches (16 / 20) are per step, independent of
GBS. With the measured agreement (launches × RTT on the longer stage): **(a) global: 5,500 launches → +5.5 / +55 / +275 s
per step at 1 / 10 / 50 ms** on a ≈ 95 s step (5594476 median 94.7 s); **(b) DC-local: 124 launches → +0.12 / ≤ 1.2 /
6.2 s**, i.e. at GBS 4096 the router statistics are 98 % of the latency cost of the step and DC-local statistics remove
it. The per-call event time (1.8 ms, mostly skew) is no estimate of WAN cost.

## N4a: DiLoCo-style Local-Muon baseline at 0.8B (worker D, 2026-12-30, 09:40–11:05)

**State (update 11:05, lead's follow-up): the four long runs are submitted on normal without dependency (5758018–5758021);
the debug chain `scripts/n4a_chain.sh` (unit rerun → smoke → L30-fast8) runs as pid 211144 on daint-ln003** and scancels
exactly those four ids (only while PENDING) if the unit rerun or the smoke does not pass. (First attempt: debug QOS full
for the whole 15-min retry window, 10:44–10:59.)

**What existed (`own2:<d>` + `XDC_CODEC_LINK_AVG=R` + `XDC_ADAM_LINK=own:inf`, snapshot src-80979136496f).** Not local
optimisation. own2 keeps two weight sets *only for the codec's coded Muon matrices*: their weights and Muon momenta are per
instance, but Muon's input is x_n − x_(n−d) + ĝ_(n−d) (own gradient now, the coded B:1.4 mean of both datacenters swapped in
after d steps; d finite, the d-slot fp32 ring makes large d infeasible); the exchange runs every step; clip factor and codec
basis are common. The Adam part (embedding / output matrix / norms) and the uncoded parameters are exchanged exactly every
step: one weight set, one set of Adam moments. The averaging (every R-th step, S/2) covers the coded matrices only (momenta
not averaged). `XDC_ADAM_LINK=own:inf` gives *both* instances instance A's Adam gradient (one weight set, A's view). So
plain averaging every H steps existed only for the coded Muon matrices and only on top of a per-step gradient exchange.

**What was built** (worktree `/iopsstor/scratch/cscs/yqin/mbcscs/tmp-work/n4a-worktree` = commit 83980c6 + src-80979136496f's
`train/ tools/ conf/ patches/` copied over with rsync; content hash recomputed as launch.sh does = 80979136496f, so the
sources are exactly that snapshot's; submodule, `config.sh`, `logs` are symlinks to the main tree's):
- `patches/optional/xdc-codec/megatron-lm/0004-xdc-local.patch` (new): module `megatron/core/optimizer/xdc_local.py`
  (off unless configured); `start_grad_sync`: the inter-instance gradient all-reduce is skipped when on
  (`xdc_local.local_grad_sync`; reduce op SUM: shard × 2); `LayerWise` / `DistributedOptimizer.step_with_ready_grads`:
  `xdc_local.before_step` (first call keeps the start weights W_g) and `after_step` (outer step, before the param all-gather).
- `train/pretrain.py`: `--xdc-local H:ETA:BETA`, `--xdc-local-dir`; refuses saving and `--xdc-codec` / `--xdc-adam`;
  last step = min(train_iters, exit_interval).
- `launch.sh` (worktree copy only): `XDC_LOCAL=H:ETA:BETA` (implies set xdc-codec, tag `-loc<H>e<ETA>b<BETA>`, needs
  `checkpoint.save=null`, refuses XDC_CODEC / XDC_ADAM / GRADSTAT, SRC_SNAPSHOT check). `tests/test_xdc_local.py` (new).
- Source snapshot **`src-8340dd47342b`** (= src-80979136496f + the patch file + pretrain.py, `diff -r`), code snapshot
  **`mb-c0e164ed2a_mlm-a0f793dfa4_p-47ec6849488e`** (built on the login node: git archive + git apply; differs from S5's
  p-2ed5c911f51d only in the three hooked files and the new module). Launcher `scripts/launch_n4a.sh` (pinned to
  src-8340dd47342b, frame of `launch_n.sh`, nid006554 via `scripts/bin/sbatch`).

**Semantics.** Every step: no gradient value crosses between the datacenters; each instance's optimizers (Muon for the
hidden matrices, Adam for the rest) step on its own half-batch gradient at its own weights with their own state (Muon
momenta, Adam m / v / step: never exchanged, never averaged); clipping uses the instance's own norm (grad statistics are
reduced over the instance's ranks). Outer step after steps 500 + kH and the last step: per owned fp32 main param,
S = W^A + W^B (fp32 all-reduce), Δ = W_g − S/2, v ← β v + Δ, W = W_g − η(Δ + β v) (= torch SGD(nesterov) on Δ, DiLoCo);
η 1, β 0 gives exactly S/2. Main params, W_g and model params set on both instances (checked bitwise equal by checksum each
outer step; start weights checked equal; the parts checked to cover the model's parameter count). **Validation at 1,000 is
on the synchronised model**: the run always ends with an outer step at its last step (H 30: rounds end 530, …, 980, then a
20-step round to 1,000), and Bridge evaluates after step 1,000's optimizer step. **Logged lm loss** = mean over both
instances' ranks = the mean of the two datacenters' losses at their own weights; at the first step after an outer step
(501, 500 + kH + 1) both hold the synchronised weights, so those steps are the synchronised model's loss on that batch.
The logged grad norm is the printing rank's (instance 1's) own norm.

**What the emulation shares that a real deployment would not:** the identical global batch sequence and its split, LR
schedule and step counter (arrangeable in practice); Bridge's per-step scalar collectives over both instances (loss for
logging, timers, NaN checks); lock-step execution (the outer step blocks both; no stragglers, latency or overlapped /
streaming outer steps); the outer all-reduce is exact fp32 full weights, whereas the bits convention below assumes bf16
deltas (their rounding is not emulated). Same as real: both start from one checkpoint with identical optimizer state.

**Unit test 5757457** (debug, 1 × 0:10, 4 GPUs = 2 instances × 2 ranks; 1:16, exit 1): `logs/mbcscs-n4a-unit-5757457.log`.
55 CHECK PASS on rank 0; the only 4 FAIL lines (ranks 1 and 3) are the sanity check "own mean differs from the all-rank
mean", a test bug (it divided rank 1/3's shard difference by the whole-bucket norm); fixed in the worktree's test file,
not rerun. Passed, on every rank: real DDP grad sync (fp32, overlap, AVG and SUM): off = mean over all 4 ranks, on = mean
over the own instance (rel 4.3e-8), all-reduce skipped every call; outer formula vs float64 and torch SGD(nesterov)
(rel ≤ 3.6e-8), plain = (W^A + W^B)·0.5 bitwise; **real DistributedOptimizer (Adam, bf16): identical data on both
instances, H 1 and H 3 with η 1, β 0 = the synchronous run bitwise (main shards and model params, 6 steps)** (the exact
identity; with different data neither the synchronous step nor own2 is an identity); different data, H 3, (0.7, 0.9):
weights differ inside rounds, bitwise equal after steps 3 / 6, Adam moments differ at every step, the hook's W_new
satisfies the formula (rel 4.8e-8), completeness check ran; LayerWise wiring (fake child): bitwise equal to an independent
two-instance simulation for (H 2, 0.7, 0.9), (H 4, 0.7, 0.9), (H 1, 1, 0) = (W^A + W^B)·0.5 every step.

**Jobs.** Checked with `SUBMIT=0` (pinned): the long runs' scripts equal worker A's D3 script except limit, names / paths /
WORKDIR, snapshot, exit_duration (100 = 115 − 15) and the codec arguments replaced by `checkpoint.save=null --xdc-local
… --xdc-local-dir …`; the four differ from each other only in the spec; L30-fast8 = worker A's D3-fast8 frame with the
same swap. All: MAX_RESUBMITS=0, `SBATCH_NO_REQUEUE=1`, nid006554 appended by the shim, W&B key count 0, train_iters 1,000,
ckpt_step 500 from 5566130. Limits: 1:55 (not 2:15) to fit the 20 node-h cap with the fast-lane run; it holds start-up
~6 min + 500 steps + validation ~4 min up to ~10.8 s per step (5566130: 8.0 s; local steps skip the inter-node gradient
all-reduce, outer steps add one fp32 weight all-reduce every H steps). Smoke 0:20 (D3-adam's smoke took 8:38).
P = `logs/mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1`.

| id | what | job | nodes × limit | node-h exp. / worst | dependency | log |
|---|---|---|---|---|---|---|
| unit | tests/test_xdc_local.py (debug) | **5757457** (done, see above) | 1 × 0:10 | 0.02 used | – | `logs/mbcscs-n4a-unit-5757457.log` |
| unit rerun | the same with the fixed sanity check; pass = exit 0, ALL PASSED, 0 FAIL lines | chain (1st) | 1 × 0:10 | 0.1 / 0.17 | chain | `logs/mbcscs-n4a-unit-<job>.log` |
| L5-smoke | 5:0.7:0.9, 501–515, outer at 505 / 510 / 515 (debug); pass (chain) = COMPLETED 0:0 | chain (2nd) | 2 × 0:20 | 0.4 / 0.67 | unit rerun passed | `P-loc5e0.7b0.9-gdp2-max1000-smoke-from500-<job>.log` |
| L10 | 10:0.7:0.9, 501 → 1,000 | **5758018** (normal, Requeue=0, nid006554 excluded) | 2 × 1:55 | 2.7 / 3.83 | none (chain cancels if a gate fails) | `P-loc10e0.7b0.9-gdp2-max1000-ppmon-from500-5758018.log` |
| L30 | 30:0.7:0.9 | **5758019** (normal, Requeue=0, nid006554 excluded) | 2 × 1:55 | 2.7 / 3.83 | none (chain cancels if a gate fails) | `P-loc30e0.7b0.9-gdp2-max1000-ppmon-from500-5758019.log` |
| L100 | 100:0.7:0.9 | **5758020** (normal, Requeue=0, nid006554 excluded) | 2 × 1:55 | 2.7 / 3.83 | none (chain cancels if a gate fails) | `P-loc100e0.7b0.9-gdp2-max1000-ppmon-from500-5758020.log` |
| L30avg | 30:1:0 (plain averaging) | **5758021** (normal, Requeue=0, nid006554 excluded) | 2 × 1:55 | 2.7 / 3.83 | none (chain cancels if a gate fails) | `P-loc30e1b0-gdp2-max1000-ppmon-from500-5758021.log` |
| L30-fast8 | 30:0.7:0.9, 8 nodes, 501 → ~945, no save / validation (debug) | chain (3rd) | 8 × 0:28 | 3.7 / 3.73 | smoke COMPLETED 0:0 | `P-loc30e0.7b0.9-gdp2-max1000-fast8-from500-<job>.log` |
| **total** | | | | **≈ 15.0 / 19.92** | | cap 20 |

Start the chain (lead): `nohup setsid analysis/2026-12-30-nsdi-wan-systems/scripts/n4a_chain.sh > /dev/null 2>&1 < /dev/null &`
(smoke with a QOS retry every 60 s, holding at most one debug slot; then the four runs with `afterok:<smoke>`; L30-fast8
only after the smoke COMPLETED; log `data/n4a_chain.log` with job ids and `scontrol` Requeue / ExcNodeList). It never
cancels. If the smoke fails, the four runs show DependencyNeverSatisfied (cancel them: they are N4a's own).

**Lead checks in the smoke log:** `xdc_local: local steps from step 501; outer step every 5 steps and at step 515`;
`registered the muon part` / `adam part … start weights equal on both instances`; at 502 `the outer step covers N values per
instance (model parameters: N)` (equal, else the run stops) and `inter-instance gradient all-reduces skipped … > 0`;
`xdc_local step 505 / 510 / 515: outer step k … muon part … adam part … equal on both instances: yes`; lm loss at 501 =
2.941169 (5566130) and different from 5566130 from 502; skipped / nan 0; s / step at 503–515 (≤ ~10.8 s for the 1:55
limit), memory (W_g + v add 8 B per owned value; compare D3-adam's 58.8 GB); srun exit 0.

**Analysis plan.** Paired per-step train gap against 5566130 (gap 0 at 501 by construction), over all steps (mean of the
two datacenters' own-weight losses) and over the post-sync steps only (synchronised model); validation at 1,000 (8,192
sequences) against 5566130's; outer diagnostics in `<run>/logs/xdc_local/xdc_local_r0.csv` (|Δ| / |W_g|, |W^A − W^B| /
|W_g| before the outer step, |v| per part). **Bits per value per step** (convention: bf16 deltas, 16 bits per value of all
parameters, Muon and Adam parts, per outer step and direction): L10 50 outer steps → 1.6; L30 / L30avg 17 (16 full rounds
+ the 20-step round) → 0.544; L100 5 → 0.16 (= 16 / H when H divides 500). L30-fast8: pair against 5566130 with worker A's
frame difference (REF-fast8 5715147 vs 5598743 within ±0.0004); its datacenter halves are the same global batches split
over 32 ranks, so which samples go to which datacenter differs from the 2-node runs; no validation.

**Blockers.** (1) The debug QOS (2 submitted / 1 running per user) was full during the whole retry window (worker A's
D3-adam-fast8 5756987 has itself waited since 09:59 for the running slot): smoke, runs and fast lane not submitted; start
`n4a_chain.sh` or submit by hand (`launch_n4a.sh L5-smoke`, then `DEPENDENCY=afterok:<smoke> launch_n4a.sh L10|L30|L100|L30avg`,
then `launch_n4a.sh L30-fast8` once the smoke is done). (2) The unit test's job exit is 1 because of the test bug above.

**Chain (update 11:05).** `scripts/n4a_chain.sh`, started `nohup setsid` at 11:04:58, **pid 211144 on daint-ln003**, log
`data/n4a_chain.log` (job ids, `scontrol` Requeue / ExcNodeList / limits, gate results). Long-run ids in
`data/n4a_longruns.ids`. One debug job at a time, QOS refusals retried every 60 s. Gates: unit rerun (sacct COMPLETED 0:0,
`ALL PASSED`, no `CHECK FAIL`), smoke (COMPLETED 0:0); on a failed gate (or a non-QOS submission error) it scancels
5758018–5758021 only if PENDING and owned by this user, logs `GATE FAILED: <reason>` and stops; L30-fast8 only after a passed
smoke. It logs a WARNING if a long run starts before a gate finished. The lead still checks the smoke log (list above); the
long runs will still be pending then (normal waits 12–36 h).


## Results (worker A)

### D3-adam-fast8 5756987 (whole zero-barrier system on the 8-node fast lane; 2026-12-30 11:40–12:07, 8 × 27:02 = 3.60 node-h)

`5:acc:lag:1` + head snapshot `0.75:0.5` (k 6 of K 8 per rank) + Adam part `S` + EF + `lag:1`, from 5566130's step 500,
GBS 512 on 32 ranks, no save. Tools: `analysis/2026-12-25-adaptive-link-codec/scripts/screen_line.py` (bits, flags, step time)
and `screen_trace.py` (per-step gaps, `data/trace_D3-adam-fast8.txt`); 100-step blocks and slopes from that output with
`scripts/gap_blocks.py` (new, post-processing only; `data/gap_blocks_D3-adam-fast8.txt`). ± = Newey-West (lag 10) s.e.

- Reached step **908** (time limit; G1-fast8 reached 946 and H3-fast8 943 in the same 28 min). Loss at 501 = 5566130's
  2.941169 (gap 0.000000); skipped / nan 0; `mom_mismatch` / `basis_mismatch` / `adam_mismatch` 0; srun exit 0.
- **Bits per value**: Muon part **1.491** (B:1.4 + EF bulk plus the snapshot head, early bits 0.133; head error 0.65 × cap,
  partial batch 0.43 × cap); Adam part **1.046** (`S` + EF, `lag:1`).
- **Step time** (median, 510–881): **2.861 s**. Same frame: REF-fast8 2.707, G1-fast8 2.729, H3-fast8 2.739, H1-fast8
  2.782 s. So the snapshot head adds about 0.12 s per step on 8 nodes (the 2-node smoke: 9.67 s against G1's 9.47).

Paired per-step train lm-loss gap, block means:

| D3-adam-fast8 against | 501–600 | 601–700 | 701–800 | 801–900 | 901–908 | slope, last 200 steps (per 100) |
|---|---|---|---|---|---|---|
| (a) REF-fast8 5715147 (B:1.4 + EF, 8 nodes; ends 881) | +0.0095 ± 0.0007 | +0.0074 ± 0.0002 | +0.0082 ± 0.0001 | +0.0080 ± 0.0002 (801–881) | – | +0.0002 ± 0.0002 (682–881) |
| (b) G1-fast8 5718734 (`5:acc:lag:1`, 8 nodes) | +0.0048 ± 0.0003 | +0.0042 ± 0.0001 | +0.0043 ± 0.0001 | +0.0042 ± 0.0001 | +0.0041 ± 0.0002 | −0.0002 ± 0.0001 (709–908) |
| (c1) 2-node reference 5598743 (B:1.4 + EF) | +0.0096 ± 0.0007 | +0.0079 ± 0.0002 | +0.0088 ± 0.0002 | +0.0083 ± 0.0001 | +0.0089 ± 0.0001 | −0.0003 ± 0.0002 |
| (c2) 2-node control 5566130 | +0.0027 ± 0.0005 | +0.0041 ± 0.0005 | +0.0081 ± 0.0003 | +0.0094 ± 0.0002 | +0.0108 ± 0.0003 | +0.0015 ± 0.0002 |
| H3-fast8 5721888 (same without the snapshot head) | +0.0014 ± 0.0002 | +0.0007 ± 0.0002 | +0.0011 ± 0.0001 | +0.0004 ± 0.0002 | +0.0003 ± 0.0000 | −0.0006 ± 0.0001 |
| H1-fast8 5721785 (`ownhead1` + the same Adam part) | +0.0014 ± 0.0003 | +0.0002 ± 0.0002 | +0.0005 ± 0.0002 | −0.0001 ± 0.0001 | −0.0002 ± 0.0001 | −0.0006 ± 0.0002 |

For comparison, the earlier whole-system runs against the 2-node reference over the same blocks: H3-fast8 +0.0082 /
+0.0072 / +0.0077 / +0.0078 / +0.0079 (901–943), slope −0.0001 ± 0.0001; H1-fast8 +0.0082 / +0.0077 / +0.0083 / +0.0084 /
+0.0084, slope −0.0001 ± 0.0002. The 8-node frame against the 2-node reference (REF-fast8 − 5598743) is +0.0001 to +0.0006
per block.

Reading:
- **D3-adam-fast8 is flat at about +0.008 to +0.009** against the B:1.4 + EF reference, on both frames (slopes within
  ±0.0003 per 100 steps), i.e. at the level of the earlier whole-system runs H3 / H1.
- **The snapshot head adds little.** Against H3, which is the same system without the snapshot, the gap is +0.0014 in the
  first block and falls to +0.0003 (slope −0.0006 ± 0.0001).
- **Most of the +0.004 over `lag:1` alone (G1-fast8) is the 1-bit Adam part.** H3 − G1-fast8 is +0.0035, flat.
- **The control gap rises** (+0.0015 per 100) because the reference itself rises against the control on these steps
  (5598743 − 5566130: −0.0069 → +0.0021 per block). H3 and H1 have the same +0.0015 slope against the control.
- The exact 2-node pair (validation at 1,000, checkpoint) is the normal-queue D3-adam 5756979, still pending.

### D5-adam-fast8 5758981: failed at the CUDA-graph capture (transient); re-queued once as `-fast8r`

FAILED 12:25:55–12:33, 8 × 7:04 = 0.94 node-h, exit 15. Steps 501–503 ran normally: 2.82 s, Adam 1.050 bits/value.
At the TE CUDA-graph capture before step 504 (log line "Start CUDA Graphs capture…", 12:32:36), rank 15 (node nid006552)
failed: `AcceleratorError: CUDA error: operation failed due to a previous error during capture`
(`cudaErrorStreamCaptureInvalidated`). The error was raised in the FLA gated-delta-rule Triton kernel (`chunk_fwd_o`, autotuner)
of the GDN attention layer inside `_te_cuda_graph_capture`. The other ranks then lost their TCPStore and were terminated
(srun 143).

Why I treat it as transient and not as a φ = 0.5 / Adam-link incompatibility:
- The capture graphs only the transformer layers.
- The codec, the head snapshot and the Adam link run synchronously in the optimizer step / gradient accumulation, with no
  threads or side streams (`xdc_codec.py`, `xdc_adam.py`).
- D3-adam-fast8 ran the same capture at 11:46:57 without error, and D3-adam's 2-node smoke passed it too.

Unexplained: what invalidated the capture on rank 15; that rank printed nothing before the error.

Action:
- Re-queued once in the debug loop as `D5-adam-fast8r`: a new launcher mode, the same script but its own run name
  `fast8r-from500`. The failed run directory holds rank 15's partial codec CSVs (the codec appends) and adapter state.
- Normal-queue D5-adam 5756980 kept: the same capture runs in every job and passed in all others.
- D5-fast8 dropped from the loop: with the rerun, worker A's worst case would be 62.5 > 62 (lead's rule).

### Worker A tally (12:45)

Used: smokes 1.44, D3-adam-fast8 3.60, D5-adam-fast8 (failed) 0.94. Pending (worst case):
- normal queue: D3-adam 5.0, D5-adam 5.0, continuation 8.0, G2048 pair 21.0, G128 pair 4.67;
- debug loop: G2048 smoke2 1.67, D5-adam-fast8r 3.73, D3-fast8 3.73.

**Worst case 58.8 node-h, expected ≈ 47.6.**

Debug loop (pid 87093, daint-ln003), remaining order: G2048 smoke2 pack (waiting for a slot since 12:34; other sessions
hold both), D5-adam-fast8r, D3-fast8.

### GBS 2048 smoke pack 5759412 (2026-12-30 13:21–13:36, 4 × 15:10 = 1.01 node-h; each arm on 2 nodes = the long runs' frame)

| arm | exit | ckpt 500 | GBS | LR | lm loss 501 / 502 | s / step (503–515, w/o 504) | skipped / nan | mismatch | bits/value | max allocated (rank 0) |
|---|---|---|---|---|---|---|---|---|---|---|
| G2048-ctl | 0 | loaded (5566130) | 2048 | 3.000000e-4 → 2.999999e-4 | 2.912630 / 2.896941 | **29.9** (median 29.92) | 0 / 0 | – | – | 52.0 GB |
| G2048-B (`B:1.4` + EF, `5:acc:lag:1`) | 0 | loaded | 2048 | same | **2.912630 / 2.896941** (= control) | **31.6** (median 31.44) | 0 / 0 | `mom_mismatch` / `basis_mismatch` 0 (186 rows; rest nan) | **1.61** (1.50–1.67 per step; GBS 512: 1.405) | 57.5 GB |

- **Step 501 and start-up:** step 501 took 149 s. Job start to the end of step 501 is 7.2–7.3 min. Step 504 (CUDA-graph capture) is +5.6 s.
- **Memory:** 128 microbatches per rank cost no extra memory (D3-adam at GBS 512: 58.8 GB).
- **Rate:** the higher bits/value is a first N4b observation (14 steps).

**Long runs 5756982 / 5756983 kept.**
- **Time needed:** start-up 7.3 min + 499 × 31.6 s (262.8 min) + validation at 1,000 (8,192 sequences, ~3.8 min) + two saves (~2 min) = **276 min** for the codec arm, 262 min for the control.
- **Time available:** training must end within `train.exit_duration_in_mins=300` (5:15 limit minus the 15-min margin). That leaves 24 / 38 min spare.
- **Tolerance:** the codec arm holds up to 34.5 s per step.
- **Expected cost:** 9.2 / 8.8 node-h.

### Worker A tally and loop (13:45)

**D5-fast8 re-added** at the end of the debug loop (lead: worker A cap 66 node-h). It was appended to the list in place; the loop's read position is unchanged. The loop (pid 87093, daint-ln003) is retrying D5-adam-fast8r for a debug slot since 13:37. Remaining order: **D5-adam-fast8r, D3-fast8, D5-fast8**.

Used 6.99 node-h: smokes 1.44, D3-adam-fast8 3.60, D5-adam-fast8 0.94, G2048 smoke2 1.01.

Pending, worst case:
- normal queue: D3-adam 5.0, D5-adam 5.0, continuation 8.0, G2048 pair 21.0, G128 pair 4.67;
- debug loop: D5-adam-fast8r, D3-fast8, D5-fast8 at 3.73 each.

**Worst case 61.9 node-h (cap 66), expected ≈ 51.**

## Results of the finished jobs (analysis 2027-01-01)

Covers every brief N job that had left the queue by 2027-01-01 10:30 and had no result section yet: N1 (D3-adam, D5-adam,
three fast-lane runs), N4b GBS 128 (failed), N3a (unit, smoke, FC / BH / BO), N4a (unit rerun, smoke, L10, L30, L30-fast8),
N4c (check, two benches). Login-node log analysis only; no job submitted, cancelled or changed.

Data: `data/trace_all_2027-01-01.txt` (per-step gaps of all runs, `screen_trace.py`, TO=1000), `data/gap_blocks_all_2027-01-01.txt`
(100-step blocks and slopes, `scripts/gap_blocks.py`), `data/screen_lines_2027-01-01.md` (bits, flags, step time,
`screen_line.py`). ± = Newey-West (lag 10) s.e. "Reference" = 2-node `B:1.4` + EF 5598743, "control" = 5566130.
`sacct` was down (slurmdbd refused connections), so job states come from the job logs and the submit loops' logs.

**Still pending (squeue 10:20, all Priority):** D3-adam-cont 5756986 (its `afterok` on 5756979 is met), G2048 pair
5756982 / 5756983, 9B-G1 5756716, 9B-headlag1 5757184, L100 5758020, L30avg 5758021.

### N1: zero-barrier system on the exact 2-node frame, D3-adam 5756979 and D5-adam 5756980 (501 → 1,000)

Both COMPLETED (srun exit 0), 2 × 1:35:31 and 2 × 1:36:31 = 3.18 + 3.22 node-h. Loss at 501 = 2.941169 (gap 0.000000),
skipped / nan 0, `mom_mismatch` / `basis_mismatch` / `adam_mismatch` 0, checkpoint `iter_0001000` saved in both run dirs
(the continuation 5756986 can start).

| run | Muon bits/value (early part) | Adam bits/value | s / step | head error / partial batch (× cap) | validation at 1,000 | − control 2.431111 | − reference 2.435022 | − F3 2.436521 |
|---|---|---|---|---|---|---|---|---|
| D3-adam (φ 0.75, k 24 of 32) | 1.489 (0.133) | 1.046 | 9.75 | 0.64 / 0.42 | 2.441112 | **+0.0100** | **+0.0061** | +0.0046 |
| D5-adam (φ 0.5, k 16 of 32) | 1.465 (0.131) | 1.046 | 9.74 | 0.95 / 0.74 | 2.442531 | **+0.0114** | **+0.0075** | +0.0060 |

Control 5566130 runs at 8.0 s per step, so the whole system costs +1.75 s per step on 2 nodes (G1 `lag:1` alone: 9.47 s).

Paired train lm-loss gap, 100-step blocks:

| gap | 501–600 | 601–700 | 701–800 | 801–900 | 901–1,000 | slope 801–1,000 (per 100) |
|---|---|---|---|---|---|---|
| D3-adam − reference | +0.0099 ± 0.0007 | +0.0080 ± 0.0002 | +0.0083 ± 0.0002 | +0.0078 ± 0.0001 | +0.0078 ± 0.0001 | −0.0001 ± 0.0002 |
| D3-adam − F3 5725934 (`5:acc:lag:1`, 2 nodes) | +0.0053 ± 0.0004 | +0.0045 ± 0.0001 | +0.0042 ± 0.0002 | +0.0041 ± 0.0001 | +0.0042 ± 0.0001 | +0.0001 ± 0.0001 |
| D3-adam − control | +0.0030 ± 0.0005 | +0.0041 ± 0.0004 | +0.0077 ± 0.0004 | +0.0089 ± 0.0002 | +0.0101 ± 0.0001 | +0.0010 ± 0.0002 |
| D5-adam − reference | +0.0097 ± 0.0007 | +0.0082 ± 0.0002 | +0.0092 ± 0.0001 | +0.0092 ± 0.0002 | +0.0093 ± 0.0002 | +0.0001 ± 0.0002 |
| D5-adam − F3 | +0.0052 ± 0.0003 | +0.0047 ± 0.0002 | +0.0050 ± 0.0001 | +0.0056 ± 0.0002 | +0.0057 ± 0.0001 | +0.0003 ± 0.0002 |
| D5-adam − control | +0.0028 ± 0.0004 | +0.0044 ± 0.0006 | +0.0085 ± 0.0002 | +0.0104 ± 0.0003 | +0.0116 ± 0.0001 | +0.0012 ± 0.0002 |
| D5-adam − D3-adam | −0.0002 | +0.0002 | +0.0008 | +0.0014 | +0.0015 ± 0.0001 | +0.0002 ± 0.0001 |
| F3 − reference (for scale) | +0.0045 | +0.0034 | +0.0042 | +0.0037 | +0.0036 | −0.0002 ± 0.0002 |

- **D3-adam is flat at +0.0078 against the reference over the last 200 steps** (slope −0.0001 ± 0.0002), and the 2-node
  result equals the 8-node D3-adam-fast8 (+0.0083 / +0.0089 over 801–908). Validation agrees with the train gap: +0.0061
  against the reference, +0.0100 against the control.
- **The rise against the control is the reference's own** (5598743 − 5566130 goes from −0.0069 to +0.0023 per block); the
  system adds a constant on top of it.
- **D5-adam (half a step of head hidden) costs +0.0015 more than D3-adam** at the end, on train and on validation
  (+0.0014). Its slope against F3 is +0.0003 ± 0.0002 per 100: no clear drift in 500 steps, but not as flat as D3.

### N1 fast lane (8 nodes, debug): D5-adam-fast8r 5760345, D3-fast8 5761462, D5-fast8 5762388

All COMPLETED, exit 0, 8 × 26:59 / 27:12 / 27:15 = 3.60 + 3.63 + 3.63 node-h. Loss at 501 = 2.941169, skipped / nan 0,
mismatch flags 0. The rerun of D5-adam passed the CUDA-graph capture, so the failure of 5758981 was transient.

| run | last step | Muon bits/value | Adam bits/value | s / step (510–881) | − REF-fast8 5715147, 801–881 | − G1-fast8 5718734, 801–900 | slope vs G1-fast8, last 200 (per 100) |
|---|---|---|---|---|---|---|---|
| D3-fast8 (snapshot 0.75:0.5, no Adam codec) | 928 | 1.488 | – | 2.858 | +0.0043 ± 0.0001 | +0.0005 ± 0.0001 | −0.0005 ± 0.0002 |
| D5-fast8 (snapshot 0.5:0.5) | 937 | 1.464 | – | 2.838 | +0.0052 ± 0.0002 | +0.0015 ± 0.0001 | +0.0003 ± 0.0001 |
| D3-adam-fast8 5756987 (earlier section) | 908 | 1.491 | 1.046 | 2.861 | +0.0080 ± 0.0002 | +0.0042 ± 0.0001 | −0.0002 ± 0.0001 |
| D5-adam-fast8r | 925 | 1.465 | 1.046 | 2.862 | +0.0091 ± 0.0002 | +0.0054 ± 0.0002 | +0.0001 ± 0.0001 |

Decomposition on the same 8-node frame (block means 501–600 / 601–700 / 701–800 / 801–900):

| part | gap |
|---|---|
| head snapshot φ 0.75 alone (D3-fast8 − G1-fast8) | +0.0010 / +0.0004 / +0.0007 / +0.0005, then −0.0001 over 901–928 |
| head snapshot φ 0.5 alone (D5-fast8 − G1-fast8) | +0.0010 / +0.0010 / +0.0012 / +0.0015, +0.0014 over 901–937 |
| 1-bit late Adam part at φ 0.75 (D3-adam-fast8 − D3-fast8) | +0.0039 / +0.0038 / +0.0037 / +0.0037 |
| 1-bit late Adam part at φ 0.5 (D5-adam-fast8r − D5-fast8) | +0.0036 / +0.0035 / +0.0040 / +0.0038 |
| D5 − D3 without Adam codec | +0.0000 / +0.0006 / +0.0005 / +0.0010, +0.0016 over 901–928 (slope +0.0008 ± 0.0002) |

- **The snapshot at φ 0.75 is free within noise** (≤ +0.0010, falling to 0); at φ 0.5 it costs +0.0010 to +0.0015.
- **The 1-bit late Adam part costs +0.0037, flat, at both φ.** It is the largest single term of the zero-barrier system
  above `lag:1` (`lag:1` itself: +0.0036 to +0.0045 against the reference).
- D5 − D3 grows slowly (+0.0008 per 100 over the last 200 steps), on both the fast lane and the 2-node pair. 500 steps do
  not say where it settles; the continuation to 2,000 runs D3 only.
- Step time on 8 nodes: the snapshot adds 0.11–0.13 s to G1-fast8's 2.729 s; the Adam part adds nothing measurable.

### N4b GBS 128 pair 5756984 / 5756985: FAILED at data-loader setup, no step run

Both started 2027-01-01 01:09:31 and ended at 01:15 with srun 143 (2 × 6:19 + 2 × 5:31 = 0.39 node-h). No resubmission
happened (`MAX_RESUBMITS=0`; nothing with `gbs128` is in the queue).

- **Error:** `AssertionError: no samples left to consume: 256000, 128485` in `MegatronPretrainingSampler.__init__`
  (`megatron/bridge/data/samplers.py` 160), raised on every rank while building the train data loader.
- **Cause:** the train dataset is sized from `train_iters × GBS` = 1,000 × 128 = 128,000 samples (128,485 built), but the
  checkpoint of 5566130 carries 256,000 consumed samples (500 steps at GBS 512). The sampler refuses to resume past the
  end of its dataset. GBS 2048 does not hit this (1,000 × 2,048 > 256,000), which is why its smoke passed; GBS 128 never
  had a smoke that got past the LR-key failure of pack 5756761, and it was resubmitted without one.
- **Fix, not applied and not submitted:** run G128 with `MAX_STEPS=2500` (dataset 320,000 samples ≥ 256,000 + 500 × 128)
  and stop at 1,000 with `train.exit_interval=1000`, as the continuations do. `lr_decay_iters` is set separately
  (1,907,349), so the LR schedule does not change. Both arms need the same change (same dataset index for the pair), and
  a 15-step smoke must load the checkpoint before the pair is queued again.
- **N4b state:** no GBS 128 result. The ρ-coupling table has GBS 512 (existing) and will get GBS 2048 when 5756982 /
  5756983 run. The only N4b numbers so far are the 14-step smoke's (29.9 / 31.6 s per step, 1.61 bits/value at GBS 2048).

### N3a: live mode switching and blackouts (unit 5757539, FC-smoke 5757938, FC 5759080, BH 5761115, BO 5761931)

All five COMPLETED 0:0. Node-h: 0.03 + 0.30 + 3.62 + 3.60 + 3.58 = **11.13** (cap 20).

**Checks.**
- Unit 5757539: `ALL PASSED`, rc 0 (1:33).
- FC-smoke: loss at 501 = 2.941169; switch line at 505 ("bulk ring of d 1: 26 piece(s) in flight applied at their steps;
  bulk noise x 1/2") and at 510 ("held bulk: 1 share(s) of 1/2 applied at their steps; bulk noise x 0.5/1"); skipped / nan 0.
- FC / BH / BO: loss at 501 = 2.941169, skipped / nan 0, `mom_mismatch` / `basis_mismatch` 0. Switch lines at 651 and 851
  (FC) and at 547 / 552, 647 / 652, 747 / 752, 847 / 852 (BH, BO); BH has 20 held steps (4 windows × 5).
- **Last step: FC 948, BH 920, BO 938; all ≥ 900.** The fifth blackout (947–951) did not run in BH or BO, so there are
  four blackouts, not five.
- **"FC = G1-fast8 over 501–650" does not hold bitwise.** Step 501 is equal; from 502 on the runs differ in the 6th digit
  and the per-step difference reaches 0.0026 by 650 (block means within ±0.0008). This is the 8-node frame's run-to-run
  noise, not the schedule: BH and BO, which run identical arithmetic up to 546, differ from each other by up to 0.0004
  there, and the four N3a runs print four different losses at 502 (2.911177–2.911208). Read block differences below
  ±0.001 as noise.

**Run 1, fibre cut (FC):** `5:acc:lag:1` → `clock:2:5:hold` at 651 → `5:acc:lag:1` at 851. 1.148 bits/value over the run
(mean send 0.731), 2.739 s per step.

| FC − G1-fast8 (lag:1 throughout), 10-step blocks | value |
|---|---|
| 501–650 (same setting) | −0.0008 to +0.0004 |
| 651–660 / 661–670 / 671–680 (after the switch to on-time hold) | +0.0011 / +0.0034 / +0.0033 |
| 681–850 | +0.0021 to +0.0051 (mean 701–800 +0.0039 ± 0.0002) |
| 851–860 / 861–870 / 871–880 (after the switch back) | +0.0026 / −0.0002 / −0.0015 |
| 881–946 | −0.0026 to −0.0046 (mean 901–946 −0.0042 ± 0.0001) |

- **No spike at either switch.** The largest single-step gap is +0.0077 at step 725, inside the segment; at 651–655 and
  851–855 the per-step gap stays within −0.0024 to +0.0065. Each transition takes about 20 steps.
- `clock:2:5:hold` sits +0.004 above `lag:1` while it is on, at half the bulk rate.
- **After the switch back, FC ends 0.004 below G1-fast8**, at the level of the link-free reference (FC − reference +0.0002
  ± 0.0002 over 901–948). I have no explanation: the log shows the accumulator holding a remainder in all 5 matrices of
  rank 0 at 851, which is delivered afterwards, but the gap stays negative for 90 steps. One run; it needs a repeat
  before it is read as a gain.

**Run 2, 5-step blackouts every 100 steps on top of `lag:1`:** (a) BH = hold, (b) BO = own gradient with the swap 5 steps
later. Gap against G1-fast8 (no blackout), 10-step blocks:

| window | BH: block with the blackout / next / +20 / +30 / +40 | BH: last block before the next blackout | BO: block with the blackout / next |
|---|---|---|---|
| 547–551 | +0.0011 / **+0.0411** / +0.0301 / +0.0202 / +0.0138 | +0.0061 (631–640) | +0.0028 / +0.0004 |
| 647–651 | +0.0075 / **+0.0368** / +0.0271 / +0.0183 / +0.0144 | +0.0073 (741–750) | +0.0032 / +0.0029 |
| 747–751 | +0.0073 / **+0.0236** / +0.0192 / +0.0145 / +0.0115 | +0.0084 (841–850) | +0.0027 / +0.0040 |
| 847–851 | +0.0084 / **+0.0240** / +0.0185 / +0.0147 / +0.0124 | +0.0085 (911–920) | +0.0031 / +0.0029 |

| | BH (hold) | BO (own:5) |
|---|---|---|
| bits/value, mean send | 1.389, 0.946 | 1.450, 1.000 |
| largest single-step gap vs G1-fast8 | **+0.0786** at step 654 (+0.0741 at 554) | +0.0147 at step 549 |
| mean gap vs G1-fast8, 801–900 | +0.0124 ± 0.0015 | +0.0023 ± 0.0002 |
| mean gap vs reference, 801–900 | +0.0164 ± 0.0015 | +0.0063 ± 0.0003 |
| slope, last 200 steps (per 100) | −0.0002 ± 0.0018 | −0.0001 ± 0.0004 |

- **OWN-ALL (BO) rides through the blackouts.** One step of +0.015 at the start of a window, back at G1-fast8's level
  within 5 steps, and a standing cost of about +0.002 against the run without blackouts.
- **HOLD (BH) is stable but pays twice.** The gap grows slowly during the five held steps (the weights do not move), then
  jumps to +0.07 two to three steps after the link returns and decays over about 40 steps. It does not return to zero: the
  level before the next blackout is +0.006 to +0.0085, and it does not grow from window to window.
- **Against the existing screens on the first window (501–600, 2-node frame, gap against the reference per 10-step
  block 541 / 551 / 561 / 571 / 581 / 591):** naive stepping O3 5711759 +0.046 / **+0.156** / +0.039 / +0.025 / +0.020 /
  +0.053; hold without lag H1 5713078 +0.002 / +0.021 / +0.012 / +0.013 / +0.012 / +0.011; BH +0.006 / +0.047 / +0.034 /
  +0.024 / +0.018 / +0.015; BO +0.008 / +0.006 / +0.005 / +0.005 / +0.005 / +0.006 (G1-fast8 +0.005 / +0.005 / +0.004 / +0.004 /
  +0.004 / +0.004). So BH is 3× better than naive stepping at the peak, but **hold with `lag:1` around it has a larger
  post-blackout bump than hold alone** (+0.047 against +0.021). BO is the only variant without a bump.
- Not run: an exact naive twin of BH (`DARK=step` with `lag:1`), and run 3 (bursty loss; not built).

### N4a: Local-Muon (unit rerun 5759399, L5-smoke 5759952, L10 5758018, L30 5758019, L30-fast8 5760807)

All COMPLETED, exit 0. Node-h: 0.02 + 0.27 + 2.66 + 2.65 + 3.42 = 9.02 (+ 0.02 for 5757457). **L100 5758020 and L30avg
5758021 are still pending.**

**Checks.** Unit rerun: 55 CHECK PASS on rank 0, 0 FAIL, ALL PASSED. Every run: "local steps from step 501 … no
inter-instance gradient exchange"; start weights equal on both instances for every part; every outer step reports "equal
on both instances: yes" (smoke 48 lines, L10 800, L30 272, L30-fast8 1,088; no "no"); loss at 501 = 2.941169 and different
from the control from 502 (2.9086 against 2.9112); skipped / nan 0.

| run | outer steps | bits/value/step (bf16-delta convention) | s / step | validation at 1,000 (synchronised model) | − control 2.431111 | train gap vs control 501–600 / 601–700 / 701–800 / 801–900 / 901–1,000 |
|---|---|---|---|---|---|---|
| L10 (H 10, η 0.7, β 0.9) | 50 | 1.6 | 7.97 | 2.462435 | **+0.0313** | +0.0539 / +0.0469 / +0.0285 / +0.0220 / +0.0198 |
| L30 (H 30, η 0.7, β 0.9) | 17 | 0.544 | 7.94 | 2.412629 | **−0.0185** | +0.0286 / +0.0084 / −0.0132 / −0.0241 / −0.0286 |
| L30-fast8 (8 nodes, other datacenter split) | 17 | 0.544 | 2.236 | 2.410132 | −0.0210 | +0.0289 / +0.0087 / −0.0137 / −0.0242 / −0.0284 |

- **Step time:** local steps are no slower than the control on 2 nodes (7.94–7.97 s against 8.0 s). On 8 nodes the step is
  2.24 s against REF-fast8's 2.71 s, so L30-fast8 reached step 1,000 and its validation inside the 28 minutes.
- **L30 = L30-fast8 within ±0.0005 per block** although the two split the global batch differently over the datacenters.
  The result does not depend on which samples go to which datacenter.
- The logged train loss inside a round is the mean of the two datacenters' losses at their own weights. On the
  synchronised steps only (first step after each outer step), the gap against the control is L10 +0.071 / +0.064 / +0.042 /
  +0.035 / +0.032 and L30 +0.019 / +0.004 / −0.011 / −0.023 / −0.025: same picture.

**Reading, with a warning.** L30 ends **below the synchronous control** (validation −0.0185) at 0.54 bits/value/step,
while L10 with three times as many outer steps ends +0.031 above it. That ordering is the opposite of "more
communication is better", so these two runs are not yet a Pareto baseline. What the diagnostics show
(`<run>/logs/xdc_local/xdc_local_r0.csv`):

| | L10 | L30 |
|---|---|---|
| |Δ| / |W_g| of the Muon part, first outer step | 0.074 | 0.176 |
| |W^A − W^B| / |W_g| before the first outer step | 0.084 | 0.241 |
| |v|² / |Δ|² of the Muon part at the end (momentum gain²) | 15.3 (step 1,000) | 7.8 (step 860) |
| |W_g|² of the Muon part: first outer step → step 1,000 | 382,140 (checkpoint) → **14.09 M (× 36.9)** | 382,140 → **6.55 M (× 17.1)** |
| |W_g|² of the Adam part at the end | 419,720 | 398,861 |

- **The two datacenters move almost independently inside a round.** After 30 local steps the distance between them
  (0.24) is larger than the distance their mean moved (0.18): the cosine between the two displacements is about 0.36.
- **The outer Nesterov step multiplies the Muon weights.** With β 0.9 the steady-state gain on a persistent direction is
  η / (1 − β) = 7. The Muon matrices' norm grew 4.1× (L30) and 6.1× (L10) over 500 steps; the Adam part's stayed. The
  control's weight norm at 1,000 is not logged in the same form, so the factor against the control is not measured here.
- **My hypothesis, not tested:** the gain of L30 is an effective learning-rate increase from the outer momentum on a
  phase where the loss still falls fast, and L10 applies the same amplification three times as often and overshoots. The
  test is already queued: **L30avg 5758021 (η 1, β 0, plain averaging)** has no amplification. If it ends above the
  control, the Pareto figure must use the plain-averaging points or state the outer step as a tuned optimiser. Until
  then, do not quote "Local-Muon H = 30 beats per-step exchange".

### N4c: `SB` codec GPU overhead (check 5758749, bench 0.8B + 9B 5759837, bench 35B-A3B 5759855)

All three COMPLETED (0:52 + 1:41 + 3:09 on 1 node = 0.10 node-h). `N4C CHECK PASSED` (`data/n4c_check.txt`); `cpus` 288
in every per-GPU file; no phase was cut by the time budget (notes column empty). Full tables: `data/n4c_sb_overhead.md`.

| model | T_step | encode ms | decode ms | basis rebuild ms | total ms at K = 1 / 10 / 50 | % of T_step at K = 1 / 10 / 50 | speed-up over the reference loop |
|---|---|---|---|---|---|---|---|
| 0.8B (4 ranks per DC, max rank 137 M values) | 8.0 s | 22.1 | 21.3 | 651 | 716 / 130 / 78 | 8.95 / **1.62** / 0.97 | 3.0× |
| 9B (8 ranks, 973 M) | 36.8 s | 563 | 558 | 4,936 | 6,394 / 2,071 / 1,757 | 17.4 / **5.63** / 4.78 | 1.1× |
| 35B-A3B (16 ranks, 2,239 M) | 94.7 s | 343 | 328 | 12,372 | 13,357 / 2,230 / 1,245 | 14.1 / **2.36** / 1.31 | 4.3× |

Total = encode + 2 × decode + basis / K, maximum over the datacenter's ranks.

- **With the basis rebuilt every 10 steps the codec costs 1.6 % (0.8B) and 2.4 % (35B-A3B) of the compute step.** Rebuilding
  every step costs 9–17 %: the basis build (fp64 Gram eigh and QR) is 77–93 % of the per-step cost, so amortising it is
  what makes the claim.
- **9B is the outlier at 5.6 % (K = 10) and 4.8 % (K = 50)**: its encode and decode (0.56 s each) are larger than
  35B-A3B's (0.34 s) on fewer values per rank, and the batched path is only 1.1× faster than the reference loop there.
  9B has few, very large matrices (up to 4,096 × 12,288), so batching over equal shapes gains little and the cost is the
  dense projections themselves. "Not a bottleneck" holds for 0.8B and 35B-A3B; for 9B it is a 5 % cost that does not
  amortise away.
- Against the codec time measured inside runs (0.8B 1.23 s per step at K = 1, 0.35 s at K = 10): the benchmark's 0.72 /
  0.13 s is 1.7–2.7× lower. The in-run figure includes statistics, error feedback and entropy counting, which the
  benchmark leaves out.

### Node-hours, brief N, 2027-01-01 10:30

| part | used | pending, worst case |
|---|---|---|
| worker A (N1, N4b) | 24.64 (6.99 to 12-30 13:45, fast lane 10.86, D3-adam 3.18, D5-adam 3.22, G128 failed 0.39) | 29.0 (continuation 8.0, G2048 pair 21.0) |
| N2a (workers B, C) | 1.36 | 48.0 (9B-G1 24.0, 9B-headlag1 24.0) |
| N2b | 4.79 | – |
| N3a | 11.13 | – |
| N4a | 9.04 | 7.67 (L100, L30avg) |
| N4c | 0.10 | – |
| **total** | **51.1** | **84.7** (worst case 135.8; brief: stop before 180) |
