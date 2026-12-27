# Briefs: tests of the dictionary / index splits (for the cluster)

Written 2026-12-24 on the local machine (WORKLOG §30, "Other dictionary / index splits"). Three briefs,
one per worker session, independent of each other. They are **not part of the paper programme**
(`analysis/2026-12-24-paper-program/`): lower priority, debug partition only unless said otherwise.

| Brief | Ways | What | Code | Worst case |
|---|---|---|---|---:|
| S1 | 4, 5 | bench on the existing traces | written here, CPU-tested | 0.8 node-h |
| S2 | 1, 2 | probe inside training, three time points | written here, CPU-tested on a toy model | 3.5 node-h |
| S3 | 3 | Nesterov's fresh term in the head only: patch and control runs | to be written on the cluster | 2.8 node-h (+ 7 if the screen passes and the user agrees) |
| S4 | 2 | head-size control with the existing probe (added 2026-12-25) | no new code; one launcher change, not run | 2.7 node-h |

Status 2026-12-25: S1, S2 and S3 are done (results in `README.md`; S3's two 500-step runs 5709457 and
5709458 finished on 2026-12-27, README "S3"). S4 is done (2026-12-26; `README.md`, "S4"). The next
brief, S5 (the head from a snapshot, in the adaptive-link campaign's emulator), is its own file:
`BRIEF_S5_head_snapshot.md`.

The ways (details: `README.md`, "Other splits"):

1. **Bulk before.** Snapshot of the gradient after k of 32 microbatches sent early; at the end only the
   head (top 5% of the directions).
2. **Bulk after.** Each datacenter steps at once with the shared head and its own bulk; the other
   datacenter's bulk arrives during the next step, then a correction to the exact update.
3. **Bulk as a tracked momentum.** Needs Muon without the direct (Nesterov) use of the fresh bulk.
4. **The receiver's own gradient as dictionary.** Coset index instead of the symbol; decoded values
   unchanged.
5. **Skew / symmetric split.** Does the symmetric part of the noise move Muon's update at all?

Rules of `CLAUDE.md` apply. Common facts: 0.8B control 5566130, command and overrides in
`analysis/2026-12-09-xdc-gradient-codec/README.md` ("Runs"); traces of 5553596 under
`$MBCSCS_CAP/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000` (last used
2026-12-22). Stage 0 before anything: traces, checkpoints and tokenized data still present.

---

## Brief S1: bench for ways 4 and 5 (existing traces, one debug job)

Files: `scripts/split_bench.py`, `scripts/summarize_split.py` (same pattern as the snapshot bench of
2026-12-22, jobs 5692578 / 5692605; its trace-loading loop is copied line for line).

Tested on the local machine only, on CPU: `xb.selftest` and the bench's own self-test pass (also for
60 other random seeds, because a GPU draws other random numbers); the synthetic pipeline (`SYNTH=1`,
one and two processes) and the summarizer exit 0. **Never run on a GPU or a real trace.**

- **Part W (way 4).** Today's message of a datacenter (symbols at B's cap) is re-coded as
  `symbol mod L`; the receiver picks the member nearest to its own value (its own coefficient times a
  fitted factor). Counted: bits of the coset symbols for L = 2 … 32, and the symbols the receiver
  would decode wrongly (each charged 48 bits). The decoded gradient is the same as today's.
- **Part K (way 5).** The noise D = (G_A − G_B) / 2 is split, per rank bin, into the symmetric and the
  skew part of the square block and the rectangular rest, in the basis of N and in the codec's basis;
  each piece goes through Newton-Schulz alone. Output: how much of d_noise² each piece causes.

Commands (as `BRIEF_snapshot_bench.md`, with `TEST=…/split_bench.py`, `OUT=…/data/split_smoke`
and `…/data/split_raw`): smoke `EVALS=494 MAX_MATRICES=2` on debug, 20 min; then the full job
`EVALS=494,1004,104` on debug, 30 min, after the smoke passed. The snapshot bench took 1:34 for all
three windows; part K adds about 60 Newton-Schulz calls per part and step. If the full job does not
fit into 30 min, run one window per job. Worst case 0.33 + 0.5 = 0.83 node-h (one node per job); the
snapshot bench needed 0.041.

Then `python3 scripts/summarize_split.py data/split_raw data/split_summary`.

Report: (W) saving in bits per value of the whole matrix for the head (bins 0–1 and 0–3) and for
everything, plain and bucketed coder, and the wrong symbols per step. Desk estimate: 0.010 (window
1004) to 0.032 bits (494) on the 5% head, 0.017 to 0.072 on the whole message. (K) the symmetric
part's share of the values, of the noise energy and of the update error, per basis and bin. The
square block holds 22.6% of the values, so the symmetric part can matter for at most 11%; the question
is whether its share of the update error is far below its share of the energy. Expect a reduced but
not a vanishing share: in the self-test (well-conditioned spectrum, N's own basis) the exact polar
factor is blind to the symmetric part (gain² 2e8 times below the skew part's), but Megatron's five
Newton-Schulz steps are not (14 times below, 10–21 over 300 seeds), because their polynomial ripples
between 0.978 and 1.032.

---

## Brief S2: probe for ways 1 and 2 (three short runs from checkpoints)

Files (new, repository code, no patch): `train/splitprobe.py` (subclass of `train/perbin.py`'s probe),
`tests/test_splitprobe.py`, wiring in `train/pretrain.py` (`--splitprobe`, `--splitprobe-dir`) and
`launch.sh` (`SPLITPROBE=first:count`), `scripts/summarize_probe.py`. Read the docstring of
`train/splitprobe.py` first.

**Tested on the local machine only**: the unit tests pass on CPU, including the whole measurement on a
toy model with fake optimizer entries (the fit recovers the toy optimizer's step; |dG|² equals
curvature × shift). **Never run with Megatron.** What can only fail on the cluster: the entry
attributes (`e.model_param`, `e.main_param`, `e.own_grad`, `e.momentum()`), `_fwdbwd` with fewer
microbatches than the step has, and memory. If the smoke fails there, fix the probe; do not change
what it measures without saying so.

What the probe does at the end of every measured step, with the weights set back to the step's start:

- control: the step's microbatches again; must reproduce training's loss and gradients (perbin's smoke
  tolerances), on every measured step;
- way 1: only the first 16 / 24 / 28 of the 32 microbatches; the instance's own gradient of that
  partial batch is the snapshot. Bits of dictionary and index and the residual, per rank bin;
- way 2: once more with every instance at the provisional weights it could have taken one step
  earlier (shared head, own bulk). From the third measured step on (the first prepares the fit of the
  optimizer's step, the second the provisional weights).

Order:

1. Unit tests: `SNAP=<snapshot> TEST=tests/test_splitprobe.py NPROC=1 sbatch --time=00:10:00 tests/run_dion_tests.sbatch`
   (it imports nothing of Megatron; `python tests/test_splitprobe.py` works wherever torch is).
2. Smoke, the perbin command of `analysis/2026-12-14-perbin-snr/README.md` ("Jobs") with
   `SPLITPROBE=1001:3 MAX_STEPS=1004 WALLTIME=00:20:00 EXP_SUFFIX=splitprobe-from1000-smoke` instead
   of `PERBIN=…` (keep `GRADSTAT=1 MUON_SPECTRAL=adapt:0:1 MUON_ADAPT_STEP0=1000`, debug, 2 nodes).
   `SUBMIT=0` first. Pass: `[splitprobe] setup: 101 Muon matrices (one owner per instance each)`,
   three `[splitprobe] step …` lines, the third with "provisional weights:", exit code 0, and
   `python3 scripts/summarize_probe.py <out> smoke=<run>/logs/splitprobe` exits 0.
3. Three runs, `SPLITPROBE=<first>:8 MAX_STEPS=<first+8> WALLTIME=00:27:00`, from 5566130's
   `iter_0000500` and `iter_0001000` and 5592285's `iter_0001500` (`first` = 501, 1001, 1501;
   `MUON_ADAPT_STEP0` = 500, 1000, 1500). Debug partition, one after the other. Expected per job:
   7 min to the first step, then about 1 min per measured step (4 extra forward-backward passes).
4. `python3 scripts/summarize_probe.py data/probe_summary 500=<dir> 1000=<dir> 1500=<dir>`; copy the
   CSVs to `data/probe_raw/<label>/`.

Worst case 0.17 + 0.67 + 3 × 0.9 = 3.5 node-h; expected about 2.

Report the tables P.0–P.5 and the answers to:

1. **P.1: is a partial batch's noise (K/k − 1) × the instance's noise?** 1.00 confirms the forecast
   of `data/snapshot_summary/forecast.md`. Above 1 (microbatches of a rank are correlated, for
   example by source) the snapshot is worth less than forecast.
2. **P.2: "bulk left / noise" at k = 24 and 28.** Below 1.00 the bulk needs no index at today's error
   and the late message is the head alone ("index, head only": forecast 0.07–0.09 bits).
3. **P.3 / P.4: the optimistic step.** |dG|² / noise, and e_O / d_noise at f = 0.05, 0.1, 0.25.
   For a link the share is f = bulk bits / (capacity × compute time): 4% at 100 Gbit/s, 14–17% at
   25 Gbit/s for 35B. As a yardstick: B:1.4 + EF has a one-step e_O / d_noise of 1.34.
   Also the loss at the provisional weights against the control.
4. **P.0: the fit residual.** Small (below 0.05) means the probe's update model matches the
   optimizer's; if not, way 2's numbers are not valid: report it and stop there.

---

## Brief S3: way 3, Nesterov's fresh term in the head only (patch `muon-spectral`, control runs)

Question: Muon orthogonalizes N = buf + (1 − μ)(g − buf), buf = the momentum after this step's lerp
(Megatron's Nesterov). Way 3 would hand the bulk over as a slowly tracked momentum, so the fresh
gradient could enter N directly only in the head. Does training lose anything without the fresh term
in the bulk? No codec, no gradient exchange change: an optimizer control.

**New mode** `MUON_SPECTRAL=nesthead:<frac>` in `patches/optional/muon-spectral` (next to `damp`):

    N = buf + (1 − μ) · [ (g − buf) − P_bulk(g − buf) ],
    P_bulk(X) = (I − U_h U_hᵀ) X (I − V_h V_hᵀ),

U_h, V_h = the top h = ceil(frac · min(m, n)) singular directions of buf (per separately
orthogonalized part, as `damp` takes them; frac = 0 gives N = buf: Nesterov off everywhere; frac = 1
is plain Muon). Everything else (Newton-Schulz, scaling, QKV split, weight decay) unchanged. `damp`
already computes the top directions of the Nesterov input; here they are needed of buf, and the
function needs g and buf, not only their mix: find where `TensorParallelMuon` (or its base step)
forms the Nesterov input.

Unit tests (`tests/test_muon_spectral.py`): frac = 1 reproduces mode `ns` bitwise; frac = 0 equals a
run with `nesterov=False`; for 0 < frac < 1 the input differs from plain Muon's only inside the bulk
block of buf's basis (coefficients with both indices ≥ h) and equals buf there; identical momenta
across the two optimizer instances after a step.

Runs, all 0.8B from 5566130's step 500 with the control's command, `MUON_SPECTRAL=nesthead:…` in
place of `adapt:0:1`:

1. 15-step smokes of `nesthead:0.05` and `nesthead:0` (debug, as the two-clock smokes of WORKLOG §31;
   paired gap against 5566130 on the same batches, `smoke_gaps.py`). The loss at step 501 must equal
   the control's.
2. If neither explodes: 120 steps each on debug (2 nodes × 0:30), paired gap over 561–620.
3. Report and stop. A 500-step run of each (2 × 3.5 node-h, normal partition) only if the user says
   so after seeing the gaps.

What the result means: gap ≈ 0 for `nesthead:0.05` opens way 3 (the bulk can go through a tracked
momentum; forecast 0.07–0.24 bits per value). A clear gap closes it. `nesthead:0` tells whether
Nesterov matters at all here.

Worst case: unit tests 0.2 + smokes 2 × 0.3 + 2 × 1.0 = 2.8 node-h.

---

## Brief S4: head-size control for way 2 (existing probe, three debug jobs)

Added 2026-12-25, after S2. Question: S2's provisional step shared the top 5% of the directions (the
head, 0.086 bits per value). It is 98% as far from the exact step as a step on the instance's own
gradient alone, and still the next gradient barely moved (|dG|² / noise 0.037 at step 1,000). Is
that because the head was shared? This is what the index buys in way 2.

Head sizes and what they cost before the step (run from step 1,000, plain coder):

| `SPLITPROBE_HEAD_BINS` | shared | values | bits per value |
|---:|---|---:|---:|
| 0 | nothing: every instance steps on its own gradient alone | 0 | 0 |
| 2 | top 1% of the directions | 1.2% | 0.019 |
| 4 | top 5% (S2, job 5709009) | 6.1% | 0.086 |
| 6 | top 25% | 29.2% | 0.390 |

Runs: S2's command of the run from step 1,000 (job 5709009: `SPLITPROBE=1001:8 MAX_STEPS=1009`,
5566130's `iter_0001000`, debug, 2 nodes, 0:27) with

    SPLITPROBE_HEAD_BINS=<h> SPLITPROBE_KS=28 EXP_SUFFIX=splitprobe-from1000-head<h>      h = 0, 2, 6

`SPLITPROBE_KS=28` leaves out two of the three partial-batch passes; way 1 is not the question here.
Run h = 0 first: it is the most informative, and it tests the launcher change.

**New and untested on the cluster:** `launch.sh` now writes `SPLITPROBE_HEAD_BINS`, `SPLITPROBE_KS`,
`SPLITPROBE_RATIOS` and `SPLITPROBE_FS` into the job script as `export` lines (as `NCCL_DEBUG`), so
that the script records them and does not depend on the submitting shell. Checked here only with
`bash -n` and the loop in isolation. The probe's toy test passes with head sizes 0, 2 and 6.

- `SUBMIT=0` first: the generated script must contain `export SPLITPROBE_HEAD_BINS=<h>` and
  `export SPLITPROBE_KS=28`.
- In the job log the line `[splitprobe] setup: …` must show `KS (28,)` and `head = bins 0-<h − 1>`
  (`0--1` for h = 0). If it still shows `0-3`, the variables did not reach the training processes:
  stop, fix the way they are passed (`train/job_body.sh`), and only then run the other two.
- For h = 0 the column "against one instance alone" of P.4 must be 1.000.

Summary: `python3 scripts/summarize_probe.py data/probe_head_summary h0=<dir> h2=<dir>
h4=data/probe_raw/1000 h6=<dir>`; copy the CSVs to `data/probe_raw/head<h>/`. The summarizer's "head"
and "bulk" columns are always bins 0–3 and 4–7, whatever the run shared.

Report P.0 (controls, fit residual), P.3 and P.4 for the four head sizes: |dG|² / noise (all, head,
bulk), e_O / d_noise at f = 0.25 and 1, the loss at the provisional weights against the control.

Prediction, written before the result: with nothing shared dG is several times larger, because the
provisional step then differs in the head too, where S2 found the gradient's response. If dG stays
as small as with the head shared, the exchange before the step is not needed for the matrices at all.

Worst case 3 × 0.9 = 2.7 node-h; expected 1.2 (S2's runs took 0.40 each with three snapshot sizes).

---

## After each brief

`WORKLOG.md` §30: a row per job (ID, state, node-hours) and the result; fill in "Results of the split
tests" in this folder's `README.md`. No commit. Hand back after submitting.
