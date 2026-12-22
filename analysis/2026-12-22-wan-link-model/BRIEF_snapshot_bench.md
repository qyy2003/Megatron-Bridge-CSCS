# Brief: snapshot bench on the existing traces (for the cluster)

Written 2026-12-22 on the local machine. One short GPU job on the traces of run 5553596; no training.

## Goal

Check the entropy model behind the two-phase exchange (WORKLOG §30, `README.md` §3 of this folder): a
datacenter sends a quantized snapshot of its gradient early ("dictionary") and at the end only the
residual against it ("index"). No trace holds partial gradients, so the bench uses what the traces do
hold: the two datacenters' gradients of one step are two halves of one batch. It codes the mean
gradient g = (G_A + G_B) / 2 once directly and once against the snapshot a = G_A (half of the batch),
and counts the bits. Details: docstring of `scripts/snapshot_bench.py`.

## Files (new, nothing else changed)

| file | what |
|---|---|
| `scripts/snapshot_bench.py` | the bench; trace loading copied from `2026-12-15-codec-basis-predictor/scripts/peer_bench.py`; imports the 2026-12-09 `xdc_codec_bench.py` unchanged |
| `scripts/summarize_snapshot.py` | summary and comparison with the model (standard library, login node) |
| `scripts/qmodel.py` | the entropy model (standard library); `python3 scripts/qmodel.py` checks it |

Tested on the local machine only, on CPU: `py_compile`; `xb.selftest` and the bench's own self-test
(15 checks) pass; the synthetic pipeline (`SYNTH=1`) and the summarizer run end to end. **Never run on
a GPU or on a real trace.**

## Before submitting (login node, read-only)

1. The traces are still there (they expire 30 days after their last use):
   `ls $TRACE_DIR | wc -l`, and the files of steps 100–107, 490–497, 1000–1007 (`g_s<step>_i<0|1>_r<rank>.pt`)
   and the momenta `m_s108_r*.pt`, `m_s498_r*.pt`, `m_s1000_r*.pt` exist.
2. `STATS_DIR` holds `stats_r*_s*.npz`.
3. A code snapshot for `SNAP` exists. The bench does not import Megatron; the snapshot only has to mount.
   If the one below is gone, take any `ls -d /iopsstor/scratch/cscs/yqin/mbcscs/code/mb-*`.
4. `python3 -m py_compile` on the three scripts; `python3 analysis/2026-12-22-wan-link-model/scripts/qmodel.py` exits 0.

## Jobs (account d135; the peer bench's commands with another `TEST` and `OUT`)

    export SNAP=/iopsstor/scratch/cscs/yqin/mbcscs/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-aa83e8f809c2 \
      TRACE_DIR=/capstor/scratch/cscs/yqin/mbcscs/traces/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000 \
      STATS_DIR=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-gradstat-gdp2-max2000/logs/gradstat \
      TEST=analysis/2026-12-22-wan-link-model/scripts/snapshot_bench.py NPROC=4
    OUT=analysis/2026-12-22-wan-link-model/data/snapshot_smoke EVALS=494 MAX_MATRICES=2 \
      sbatch --job-name=mbcscs-snapbench-smoke --partition=debug --time=00:20:00 --no-requeue tests/run_dion_tests.sbatch
    OUT=analysis/2026-12-22-wan-link-model/data/snapshot_raw EVALS=494,1004,104 MAX_MATRICES=0 \
      sbatch --job-name=mbcscs-snapbench --partition=normal --time=00:45:00 --no-requeue --dependency=afterok:<smoke> \
      tests/run_dion_tests.sbatch

- Worst case 0.33 + 0.75 = 1.08 node-hours. Expected below the peer bench's 0.34 node-hours (job
  5650003, 20 min): one basis and 14 quantizer passes per part and step, no Newton-Schulz.
- The smoke must pass before the full job starts (`afterok`). In the smoke log look for
  `SELFTEST ALL PASSED`, `snapshot_bench self-test: PASSED` (once per process), `[p0..3] DONE`, and
  twelve CSVs in `data/snapshot_smoke`. Then:

      cd analysis/2026-12-22-wan-link-model
      python3 scripts/summarize_snapshot.py data/snapshot_smoke data/snapshot_smoke_summary   # must exit 0

- A failing self-test on the GPU is a finding: report the `[FAIL]` line; do not loosen the tolerance.

## After the full job

    cd analysis/2026-12-22-wan-link-model
    python3 scripts/summarize_snapshot.py data/snapshot_raw data/snapshot_summary   # tables.md (S.0-S.4), pooled.csv

Expected: 122 parts per window, 488 (step, part) messages; raw CSVs about 11 MB.

**What the model forecasts** (from the bench's noise share per rank bin; cf = 0.5 is the codec's
operating point, entropies without overhead):

| window | one message | index at ratio 0.25 / 0.5 / 1 | index share | index, bucketed coder |
|---|---:|---|---|---|
| 494 | 1.49 | 1.09 / 1.11 / 1.16 | 0.73 / 0.74 / 0.78 | 0.85 / 0.87 / 0.94 |
| 1004 | 1.36 | 1.05 / 1.07 / 1.12 | 0.77 / 0.79 / 0.82 | 0.81 / 0.83 / 0.89 |

**Report** (short): job IDs and states; the "late" rows of S.1 and S.2 at cf 0.5; S.3; S.4. And the
answers to three questions:

1. Does the Gaussian model hold on real gradients? ("entropy − model" in S.1; index entropy against
   model in S.2; per bin in S.3.) Within about ±0.05 bits pooled counts as yes.
2. Is the index share near the forecast 0.73–0.82? If it is clearly above, a snapshot predicts the
   rest of the batch worse than the model says, and the table for k = 24–30 in `README.md` is too
   optimistic.
3. What does the bucketed coder save on the one message? The model says 0.17–0.19 bits at the same
   error. This number matters on its own: it would lower B:1.4+EF's rate without any two-phase scheme.

## Rules

- `WORKLOG.md` §30: add a row per job (ID, state, node-hours) and the result; fill in "Bench result"
  in this folder's `README.md`.
- No commit. Do not delete or move the traces.
- Hand back after submitting: report job IDs and log paths; the analysis is a second task.

## Limits (known, do not fix)

- Only phi = 0.5 can be tested this way. The forecast for later snapshots (k = 24–30 of 32) rests on
  the noise of a partial batch scaling as 1 / (its share), which this bench does not test.
- The noise per bin comes from the same step (the codec would use the previous step's).
