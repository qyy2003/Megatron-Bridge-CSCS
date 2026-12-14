# Coding Dion's cross-datacenter traffic like video

**In one paragraph.** When a model is trained across two datacenters with the Dion optimizer, each
datacenter sends two small matrices per weight matrix and step, as 16-bit numbers. We tested
whether this traffic can be compressed the way video is: send only the difference to a prediction,
round it coarsely, and entropy-code it. It works, but less well than video: **the traffic drops
from 16 to about 2.5 bits per number (6× less) and the training loss stays the same.** Most of the
gain comes from coarse rounding with an entropy coder (16 to about 4 bits), which the loss does not
notice. Prediction adds less than hoped (4 to 2.6 bits), because a large part of what each
datacenter sends is new in every step. On the way we found and fixed a weakness of Dion itself:
the datacenters' momenta drift apart.

This file is the overview. Every number, table and caveat is in [`REPORT.md`](REPORT.md); the day
by day log with Slurm job IDs is in `WORKLOG.md` §14 and §14b at the repository root.

## 1. The problem

Dion updates each weight matrix (m × n) with a low-rank step of rank r. Each datacenter i keeps its
own momentum buffer `B_i` (momentum plus the new gradient). Per step and matrix, two exchanges
cross between the datacenters:

| Exchange | What each datacenter sends | Size | Used for |
|---|---|---|---|
| 1 | the first factor `P_i = B_i Q` | m × r | the sum, orthonormalized, gives the update's left directions `P` |
| 2 | the second factor `R_i = B_iᵀ P` | n × r | the sum gives the right directions `Q` of this and the next step |

Only the **sums** over the datacenters are used. This is already (m+n)·r numbers instead of the
m·n of a full gradient. The numbers are sent as bf16, 16 bits each. The question here is how many
of those 16 bits are needed.

All experiments use Qwen3.5-0.8B on 2 nodes that play two datacenters, rank r = 1/4, 500 training
steps. The baseline run ("C′") reaches a validation loss of 3.0325 at step 500.

## 2. The hypothesis

An earlier experiment showed that the subspace Dion applies overlaps the previous step's by 0.945.
So consecutive steps look alike, as consecutive video frames do. The proposal was to borrow five
ideas from video coding:

1. **Key frames**: send a full, precise copy now and then, off the critical path.
2. **Prediction**: predict each step from the last step and the last key frame; send only the
   difference.
3. **A better residual coder**: more than plain rounding; choose well which numbers share a
   rounding step.
4. **A lossless entropy coder** on top.
5. **Unequal precision**: training tolerates error, and some parts must matter less than others.

## 3. What was built

### The coder

For each factor, in each step, a datacenter does three things:

1. **Predict.** Compute what the receiver can already work out from the last step's factors. The
   last step's factors are first moved into this step's basis (`Q` changed), and what the last
   step's update removed from the buffer is subtracted. For the second factor the prediction also
   uses the first factor of the same step, which was just sent.
2. **Round the difference.** The difference to the prediction is rounded to a uniform step, one
   step size per column: a fraction δ of the column's rms. A random offset that both sides know
   (dither) keeps the error unbiased.
3. **Entropy-code the rounded numbers.** Small numbers are frequent and get short codes.

The receiver adds the decoded difference to the same prediction. Both sides predict from the
rounded factors, so they never disagree.

**What "x% error" means in this document:** the rms rounding error of every column, as a share of
that column's rms, of each datacenter's own factor. A step of 1/4 of the rms gives 7.2%, 0.35
gives 10%, 1/2 gives 14%, 1 gives 29%. Today's bf16 is 0.23%.

### The drift rule

Each datacenter has its own momentum, and the momenta differ by the sum of all past gradient
differences. Nothing ever shrinks that difference. After 250 steps each datacenter sends a factor
3.3 times larger than its share of the sum, and the excess cancels when the factors are added.
Coding that excess wastes bits and multiplies the rounding error.

The fix needs no traffic. After the two exchanges every datacenter knows the average momentum on
the two exchanged subspaces, so it can replace its own part there by the average. The sum of the
momenta does not change, so the weight update is exactly the same.

### How it runs today

Everything is an **emulation inside training**: the factors are really predicted and rounded, so
the loss is real, and the bits are the entropy of the rounded numbers. No bit stream is written
and no coder speed is measured.

| Piece | Patch (`patches/optional/dion/megatron-lm/`) | Switch in `launch.sh` |
|---|---|---|
| Record what Dion sends | `0003-dion-trace` | `DION_TRACE=first:steps,...` |
| Round the factors | `0004-dion-quantized-factors` | `DION_QUANT=δ`, `DION_QUANT_P`, `DION_QUANT_R` |
| Drift rule | `0005-dion-consensus` | `DION_CONSENSUS=1 DION_COMM_DTYPE=fp32` |
| Prediction and bit count | `0006-dion-predictive-coding` | `DION_PREDICT=1` |

With all switches off the optimizer is bitwise the old one. Unit tests: `tests/test_dion.py`
(61 checks).

## 4. The experiments

| Stage | What was done | What it answers |
|---|---|---|
| 1. Trace | One run recorded gradients and factors of 8 matrices for 150 steps; every coding idea was then tried offline | What can be predicted? How many bits for which error? |
| 2. Rounding runs | Six training runs with rounded factors, 1.8% to 29% error, also one factor at a time | How much error does the loss tolerate? |
| 3. Drift rule | Two training runs with the rule, with and without rounding | Does the rule hold in training? Does it cost loss? |
| 4. Coder in training | Four training runs with prediction, rounding and the rule together; one baseline with another seed | Loss and bits together, measured in the same run |

In total 14 runs of 500 steps, 39.6 node-hours with smokes, unit tests and analysis jobs.

## 5. Results

### The headline

![The coder inside training](figures/coder_in_loop.png)

| Run | Error of first / second factor | Validation loss at step 500 | Bits per number | Against bf16 |
|---|---|---|---|---|
| Baseline | bf16 | 3.0325 | 16 | 1× |
| Baseline, another seed | bf16 | 3.0306 | 16 | 1× |
| **Coder A** | 7.2% / 7.2% | **3.0314** | **2.63** | **6.1×** |
| **Coder B** | 7.2% / 14% | **3.0351** | **2.42** | **6.6×** |
| Coder D | 10% / 10% | 3.0373 | 2.27 | 7.0× |
| Coder E | 10% / 14% | 3.0376 | 2.19 | 7.3× |

- **Coder A and B train like the baseline.** Two seeds of the baseline differ by 0.002–0.004; A is
  inside that at every point of the run, B is at its edge.
- **Coarser than that does not pay.** D and E save another 0.2–0.4 bit, but they are 0.005 behind
  at the end and 0.01–0.03 behind during the run.
- **The operating point is 2.4–2.6 bits per number.**
- **Where the 16 bits go:** rounding at 7.2% without prediction needs about 4 bits; prediction
  brings that to 2.6.

### The five ideas

| Idea | Verdict | What the experiments showed |
|---|---|---|
| 1. Key frames | Little left to gain once the drift is fixed; not built | On the trace, a key frame's main job was resetting the drift (worth 1.0 bit under drift, 0.3 without). The drift rule does that for free |
| 2. Prediction from the last step | Works, worth 1.3–1.6 bits | Very good for the second factor (3–12% left). Limited for the first factor (see below) |
| 3. Better residual coding, groups | One rounding step per column is right | The useful "transform" is the change of basis between steps, which costs no traffic. One step per matrix instead of per column hurts the weak columns |
| 4. Entropy coder | Needed | The first factor has heavy-tailed entries; fixed-length codes need 2–4 bits more for the same error |
| 5. Unequal precision | Yes, between the two factors | The first factor needs 7% error. The second can take 14% at almost no loss. Between columns there is nothing to gain |

### How much error the loss tolerates

![Loss against the rounding error](figures/loss_vs_error.png)

- **Up to 7.2% the loss does not change** (+0.002). At 14% it is 0.014 worse, at 29% 0.055 worse.
- **The damage comes from the first factor.** It decides which directions the update uses.
  Rounding only the first factor at 29% is as bad as rounding both; rounding only the second at
  29% costs 0.006 at the end (0.02 during the run).

### Why prediction helps less than in video

The hypothesis was half right. The subspace of the **sum** is stable from step to step. But each
datacenter sends its **own** factor, and that contains its own fresh mini-batch gradient, which
the other side cannot know.

- In the first 90 steps this fresh part is 4% of the first factor, and prediction removes almost
  everything else.
- From about step 225 on it is 25%. Measured in training, the prediction leaves 20–70% of the
  first factor.
- The second factor stays predictable, because the first factor of the same step already tells
  most of it.

So no better predictor can fix this; it is a floor. Where the floor settles after warmup is the
open question that decides the bits.

### The drift, and the rule that removes it

![Drift](figures/drift.png)

- **Without the rule** each datacenter's factor grows to 3.3–3.5 times its share of the sum within
  250 steps. At bf16 this does not hurt the loss, but any coarse coding pays for it.
- **With the rule** the ratio stays below 1.02 for the whole run, the loss is unchanged (3.0314),
  and the step time is the same.
- The rule is useful for Dion on its own, also without any coding.

## 6. A correction made on the way

The offline analysis of the trace first gave **0.7–1.8 bits** per number. The training runs
measured **2.4–2.6**. Three reasons:

1. **Two different rounding steps were compared** (0.5 bit). The trace analysis measured the error
   against the summed factor, the training runs against each datacenter's own factor, which is a
   finer step.
2. **The low end came from the first 90 steps**, before the fresh-gradient share grew.
3. **Real feedback costs 0.2–0.4 bit.** In training the prediction uses rounded factors; the
   offline replay used exact ones.

The numbers in section 5 are the measured ones.

## 7. What is not shown

- **No real coder.** Bits are entropies; a real arithmetic coder needs a few percent more, and it
  must be fast enough. Coded messages also cannot be summed by an all-reduce: the exchange becomes
  send, decode, sum.
- **Small and short.** 0.8B parameters, 500 steps (all learning-rate warmup), two datacenters,
  rank 1/4, one seed per coder run.
- **Rounding without prediction was not measured in a training run** at this step size. The
  "about 4 bits" is from the unit test (4.05) and the trace (3.9–4.2).
- **One weak spot.** For the attention query/key/value matrices the prediction of the first factor
  is at times worse than no prediction. The cause is unknown; it costs little.

## 8. How to run it

All jobs go through Slurm; see the repository's `README.md` for the setup.

The coder run A:

```bash
MODEL=0.8b MBS=2 GLOBAL_DP=2 MAX_STEPS=500 EVAL_INTERVAL=250 SAVE_INTERVAL=250 \
WALLTIME=02:00:00 MAX_RESUBMITS=0 \
OPTIMIZER=dion-zero1 DION_RANK_FRACTION=0.25 DION_SCALE=2 DION_SYNC_CHECK=100 DION_DIAG=25 \
DION_PREDICT=1 DION_QUANT=0.25 DION_CONSENSUS=1 DION_COMM_DTYPE=fp32 \
EXP_SUFFIX=codec EXTRA='dist.distributed_timeout_minutes=90' \
./launch.sh train 2 1T
```

- Put `SUBMIT=0` in front to write the job script without submitting.
- Run B: replace `DION_QUANT=0.25` by `DION_QUANT_P=0.25 DION_QUANT_R=0.5`.
- The bits appear every 25 steps in the log ("dion coder step N: X bits per value"), in W&B as
  `dion/bits`, `dion/bits_p`, `dion/bits_r`, and in `<run>/logs/dion_diag.jsonl`.

Unit tests (1 node, 2 minutes):

```bash
SNAP=$MBCSCS_IOPS/code/mb-c0e164ed2a_mlm-a0f793dfa4_p-188eb372fc91 sbatch tests/run_dion_tests.sbatch
```

Tables and figures from the finished runs (login node):

```bash
python3.11 analysis/2026-12-03-dion-codec/scripts/collect_runs.py
$MBCSCS_IOPS/venv-plots/bin/python analysis/2026-12-03-dion-codec/scripts/make_figures.py
```

## 9. Where things are

| What | Where |
|---|---|
| Full report with all tables and caveats | [`REPORT.md`](REPORT.md) |
| Losses and diagnostics of all runs | `data/runs.csv`, `data/diag_runs.csv`, `data/loss_curves.csv` |
| Offline trace analysis | `scripts/trace_codec.py`, `data/summary.txt`, `data/rate.csv`, `data/predictors.csv`, `data/drift.csv` |
| Figures | `figures/` |
| Optimizer patches | `patches/optional/dion/megatron-lm/0003` to `0006` |
| Unit tests | `tests/test_dion.py` §7–10 |
| Log with job IDs | `WORKLOG.md` §14, §14b |
| Recorded trace (73 GB, scratch, not backed up) | `$MBCSCS_CAP/traces/train-q35-0.8b-…-max500-trace` |

## 10. What comes next

1. **A 9B run past warmup** (about 2,000 steps): does the 7% tolerance hold, and how large is the
   fresh-gradient share there? That share decides the bits.
2. **A real coder** (arithmetic coding of the rounded numbers, exchange as send, decode, sum), to
   measure bytes on the wire and time.
3. **Use the drift rule by default** whenever the factors are coded more coarsely than bf16.
