# Brief G hand-off (written 2026-12-31 17:15)

For an agent that takes over the analysis of brief G. Read this file, then the brief, then only the
records a task names. Nothing of brief G is committed; do not commit or push unless the user asks.

## Where things are

- Repo: `/iopsstor/scratch/cscs/yqin/Megatron-Bridge-CSCS`, branch `main`, HEAD `83980c6`.
- The brief: `analysis/2026-12-24-paper-program/README.md`, section "Brief G" (about lines 361-489),
  with the common rules and the expectations table.
- This folder (`analysis/2026-12-28-review-holes/`, untracked): `README.md` is the index with every
  result table so far; one record per work line (`G_round1.md`, `G0_dip.md`, `G_code.md`,
  `G5_scratch.md`, `G5b_plain.md`, `G2_9b.md`, `G6_adamw.md`); launchers and table scripts in
  `scripts/`; tables in `data/`.
- `WORKLOG.md` section 68: one row per job and every hand-back, in time order. Append new rows there.
- Job list with the launch entry and the control of every job:
  `/capstor/scratch/cscs/yqin/mbcscs/analysis-out/2026-12-28-review-holes/watchdog.jobs`.
- Uncommitted code of brief G: `launch.sh`, `train/pretrain.py`, `tests/test_xdc_codec.py`,
  `patches/optional/xdc-codec/megatron-lm/0001-xdc-codec.patch`.

## Rules that apply to every task

- Experiments on Slurm only (account d135). Static checks and `SUBMIT=0` before any submission; smallest
  job first; after `sbatch` add nid006554 to the job's excluded nodes
  (`scontrol update JobId=<id> ExcNodeList="<existing list>,nid006554"`).
- The W&B key is only in `config.sh`. Never print it; key count must be 0 in job scripts, logs and
  staged changes.
- Login node: `python3.11 -B`, `/usr/bin/grep`. Analysis on the login node is reading logs and running
  table scripts only.
- Every run is compared with its own control on the same batches: gap of the train loss per 100 steps,
  slope over the last 200 steps, validation gap. Checks per run: first-step gap exactly 0 (runs from a
  shared checkpoint), skipped / nan steps 0, mismatch rows 0, no traceback, key count 0.
  `analysis/2026-12-24-band-noise-baselines/scripts/run_table.py --ctl <control log>` does the pairing;
  `scripts/g_round1.py` in this folder builds the brief G tables.
- Single runs: no Newey-West +- as the uncertainty. The resolution is the seed spread: 0.0008 for the
  control and B, 0.0010-0.0015 for `S` / `SB`. Say which differences are below it.
- State what is measured and what is a reading. Report failed expectations and unexplained numbers as
  they are.
- Do not cite or build on `analysis/2026-12-03-dion-codec`.
- Other sessions of the user run jobs on the same account (at 17:09 on 12-31: 5756716, 5757184,
  5756979-5756986, 5758018-5758021, 5770876, and `mbcscs-sync` 5710831). They are not brief G jobs: do
  not touch them and do not count them.
- A logger I started is still running on daint-ln003 (pid 280553,
  `analysis/2026-12-24-horizon-seeds/scripts/watchdog.py`); it only writes `watchdog.log` and exits
  after six idle hours. It may be stopped.

## Done and recorded (tables in `README.md`)

| Item | Result in one line |
|---|---|
| G0 early dip | B and E keep the control's oscillation and only lower the gradient norm; under `SB` the lag-1 anticorrelation is nearly gone (-0.04 against -0.78). The dip is not tied to lag-1 |
| G1 delays on exact gradients | holds on three seeds: head late +0.050, bulk late +0.002, ratio 21-26; at two steps late both cost (+0.144 / +0.100) |
| G2.1 `SB` against `S` from step 500 | holds: `SB` - `S` = -0.0074 to -0.0077 on three seeds |
| G2.3 per-band error | `SB` beats `S` only in the bulk; neither is close to B at the top |
| G2.5 `SB` with two clocks | fails: +0.076 at 901-1,000 at 0.53 bits (B: +0.004). A unit test (section 33) excludes a scaling fault |
| G3 both rules under LR decay | L/T 4.3 (decay) and 4.5 (constant): holds. Head/bulk stays near 7-8 under decay while lag-1 goes to 0: the expectation "goes to 1" fails. `SB` < `S` does not hold from step 2,000 |
| G4 basis every K steps | fails: K = 10 ends +0.0041 above K = 1 (K = 50: +0.0023); the difference arises in the first 40 steps, the codec error is not larger |
| G5a controls | flip step 81 / 57 / 39 at 1.5e-4 / 3e-4 / 6e-4, at the same summed learning rate (about 1e-3). 6e-4 is ahead of 3e-4 by 0.058 in validation at 1,000. Top-1% share about 0.91 at all three rates ("lower at 1.5e-4" fails) |
| G5c codec from step 1 | `SB` ends -0.0086 below the control, B +0.0045; the "stable head" proxy does not work |
| G6 AdamW controls | both optimizers best at 6e-4 (edge of the range). AdamW - Muon in validation: +0.224 at 3e-4, +0.125 at 6e-4. Band noise under AdamW not run (port of 1.5-2 days, stopped under the brief's one-day rule) |

## To analyse (all COMPLETED; no number of these runs has been looked at)

Each task: run the checks, build the tables with the existing scripts, append a dated section to the
named record, append the hand-back to `WORKLOG.md` section 68 and the table to `README.md`.

**Task 1. `SB` horizon (G2.2).** Job 5734165: `SB` + EF, steps 1,001-3,000, started from the step-1,000
checkpoint of 5726057 (so the first step is not an exact-0 check; say what is checked instead). Pair:
5707219 (control continuation, checkpoints 2,000 / 2,500 / 3,000). Beside it the `S` horizon 5733851
(per 500 steps +0.0109 / +0.0090 to step 2,000). Report the gap per 500 and per 100 steps, the slope,
validation gaps at each checkpoint. Expectation: at 2,501-3,000 the gap is at most +0.006 and not
rising. Record: `G_round1.md`.

**Task 2. 9B (G2.4).** Jobs 5735471 (`SB` + EF, lean) and 5735472 (`S` + EF, lean), steps 501-1,000, 4
nodes. Control 5594477. Beside them B 5709255 and E 5709455 at 9B, and the 0.8B results
(`SB` -0.0000, `S` +0.0073, `SB` - `S` -0.0074). Lean runs write no per-band file. Question: does
`SB` < `S` carry over to 9B, and where does `SB` stand against B. Record: `G2_9b.md`.

**Task 3. Learning-rate sweep, runs from step 500 (G5a).** All steps 501-1,000, each paired with the
control at its own rate.

| | 1.5e-4 (control 5735456) | 6e-4 (control 5735457) | 3e-4 reference (control 5566130) |
|---|---|---|---|
| `N:T:0.05` | 5744063 | 5744070 | 5707434 |
| `N:L:0.05` | 5744064 | 5744071 | 5707437 |
| head late (X + EF, `5:acc:headlag:1`) | 5744065 | 5744072 | 5734157 (+0.0502) |
| bulk late (X + EF, `5:acc:lag:1`) | 5744068 | 5744073 | 5734158 (+0.0024) |

The two 3e-4 band-noise jobs are 5707434 and 5707437; confirm from their run names which is `N:T` and which is `N:L` before using them. Report per rate: L/T (expectation: at least 3 at both rates), head/bulk, the gaps per 100 steps, and
put them beside the control facts already in `G5_scratch.md` (flip step, lag-1 / lag-2, share, front,
validation). Then the Muon control at 1.2e-3, job 5748784 (1-1,000; my addition, not in the brief):
train and validation loss beside 1.5e-4 / 3e-4 / 6e-4, flip step and whether it again falls at a summed
rate of about 1e-3; is 6e-4 still the best rate. Record: `G5_scratch.md`.

**Task 4. Plain Transformer (G5b).** Control 5736051 (24 layers of softmax attention, 619M parameters;
recorder and monitor on). From its step 500: `N:T:0.05` 5743869, `N:L:0.05` 5743870, head late 5743871,
bulk late 5743872. Share run 5745189 (top-1% share 0.978). Report as G5a: flip step, lag-1 / lag-2,
front, validation at 1,000 for the control; L/T and head/bulk for the four runs, beside the hybrid
model's numbers at 3e-4. Record: `G5b_plain.md`.

**Task 5. AdamW at 1.2e-3 (my addition).** Job 5748776, still pending at 17:09 on 12-31 (1 node x
5:00). When it has run: add its column to the table in `G6_adamw.md` (`scripts/g6_table.py`) and state
which rate is best for each optimizer and the AdamW - Muon difference at each optimizer's best rate.

**Task 6. Closing table.** One table with every line of the brief's expectations table (G0-G6):
expectation, result, holds / fails / not run, record. Then the list of unexplained items below, updated.
Put it at the top of `README.md` and replace the status text there, which is from 12-28.

## Unexplained, carried forward

- `SB` ends below B from step 500, but loses to `S` from step 2,000; under decay the sign turns.
- `S` costs more under decay than at constant rate; `SB` does not show this. One gradient spike at step
  2,415 in the constant `S` run (5733850).
- Head/bulk ratio: 21-26 from step 500, 12-13 from step 2,000 at constant rate, 7-8 under decay.
- A kept basis (K = 10 / 50) removes most of `SB`'s early dip without raising the codec error.
- `SB` with two clocks costs +0.076 while an exact bulk one step late costs +0.002.
- `SB` from step 1 ends below the control; no lag terms were recorded on that run.
- Why the flip comes at a fixed summed learning rate.

## Open decisions for the user

1. Port band noise to AdamW (1.5-2 days of code) or leave G6's noise part as "not run".
2. More rates above 1.2e-3 if 1.2e-3 is still better than 6e-4 for either optimizer.
3. When to commit: the code, this folder and `WORKLOG.md` section 68 are all uncommitted.

## Node-hours

Brief G jobs finished by 12-31 17:09: about 208 node-h (127.1 at 12-29 21:50, plus the horizon 11.0,
9B 34.4, plain Transformer 7.2, learning-rate runs 23.0, Muon 1.2e-3 5.0). A plain `sacct -u` sum since
12-28 gives 247 because it includes the other sessions' jobs.
