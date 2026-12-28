# Brief C: codecs on 9B (2026-12-24)

Brief: `analysis/2026-12-24-paper-program/README.md`, "Brief C: codecs on 9B", and the lead's messages of 2026-12-24.
WORKLOG §36 has every job with its result.

## Question

Do the three headline codec results hold at a second scale? B:1.4 + EF (codec B at the cap), the uniform quantizer at
equal bits (E:<alpha> + EF), and the two clocks (B:1.4 + EF + `2:5:hold`), each 501 → 1,000 from the 9B control's
step-500 checkpoint, judged by the paired train-loss gap against the control 5594477 on the same batches.

## Control and command

5594477 (9B, 4 nodes, PP 2, MBS 1, two optimizer instances, monitor `adapt:0:1` with stagger 4, constant LR,
eval interval 2,000, 3:23:25 for 501–1,000, 22.5 s/step, last-stage peak 69.2 GB). It loaded 5567307's
`…-ev4-gdp2-max500-ppmon/checkpoints` at 500. `scripts/launch_c.sh ctl-check` reproduces its arguments exactly
(`SUBMIT=0` on its snapshot `src-dfd2e0858f06`). Every run here is that command plus the codec options (and
`checkpoint.ckpt_step=500`; the exit deadline replaces `train.exit_duration_in_mins`), on the source snapshot
`src-0214db179734` (stage-2 xdc-codec; code snapshot `p-94e0f5491eb4`).

**No validation in the control** (eval interval 2,000, no final evaluation): skipped (lead's decision); see Status.

## Jobs

| job | what | limit | result |
|---|---|---|---|
| 5708408 | part timing at the 9B shapes (1 GPU) | debug 1 × 0:20 | B lean ≈ +7.8 s/step on the busiest rank, clocks ≈ +10 s, E ≲ 1 s (WORKLOG §36) |
| 5708488 | unit test, lean mode empties the cache | debug 1 × 0:15 | ALL PASSED |
| 5708489 | memory smoke, second attempt (`src-d33169ed83e0`) | debug 4 × 0:30 | **FAILED: OOM at step 502 again**; ~14.5 GiB outside PyTorch, 0.1 GiB cached |
| 5708538 / 5708546 | unit test (per-step buffers); the first failed in the test harness | debug 1 node | 5708546 ALL PASSED |
| 5708547 | memory smoke, third attempt | debug 4 × 0:30 | FAILED in 35 s: interconnect error on nid006554 (infrastructure) |
| 5708609 | memory smoke, fourth attempt (`src-f58d725824ec`, nid006554 excluded) | debug 4 × 0:30 | **FAILED: OOM at step 504 on stage 0** (steps 501–503 ran) |
| 5708714, 5708789, 5708839, 5708866, 5709033, 5709071, 5709201 | offline profile / trim rounds + unit tests (1 node) | debug | final: peak ≤ 11.9 GiB above resting; unit tests ALL PASSED |
| 5709202 | memory smoke, fifth attempt (`src-697cf3632dc7`, trimmed) | debug 4 × 0:30 | **15 steps, no OOM**; device-free rule not met (see Status) |
| 5708464 | memory smoke: B:1.4 + EF, lean, bins every 5, steps 501–515 | debug 4 × 0:30 | **FAILED: CUDA OOM at step 502 on the last stage** (codec 20.9 GiB per rank; 77–80 GiB allocated, 91.6–94.8 of 95 GiB in use; step 501 exact, peak 75.3 GB vs 67.6). Brief C stopped here; options in WORKLOG §36 |

## Status (2026-12-24, 22:45)

**Fifth memory smoke 5709202 (trimmed lean codec, snapshot `src-697cf3632dc7`): 15 steps, no OOM, but the lead's
device-free rule is not met; handed back.** Loss at 501 = control exactly, mean paired gap 502–515 −0.0050, 1.39 bits/value,
34.5–35 s per plain step (control 22.5 s), mismatch flags 0. Device free after step 505 (netmon, per GPU minimum): stage 0
0.04–6.7 GiB, last stage 0.01–0.64 GiB; the allocator regrows its reserve to 71–81 GiB each step while the lifetime peak
allocated stays 64.5 / 68.3 GiB (stage 0 / 1), so device free mostly measures the cache (details WORKLOG §36).

Offline profile of the codec on the 973 M-value rank (`scripts/profile_codec_9b.py`), peak above resting (GiB):

| phase | before the trim (plain / bins step) | after the trim (plain / bins step) |
|---|---|---|
| exchange | 12.8 / 15.4 | 10.0 / 10.0 |
| before_step | 17.5 / 20.1 | 9.2 / 11.9 |
| Muon step | 14.6 / 14.6 | 3.7 / 3.7 |
| after_step | 17.1 / 18.4 | 6.6 / 7.9 |

The real run's extra ~20 GiB at step 504 (4th iteration) is the CUDA-graph capture (control: step 504 takes 43.7 s),
not the codec. Two clocks on 9B are left out (memory on 4 nodes). nid006554 is excluded by hand (`--exclude`; two
interconnect failures and one NCCL failure on it today); `tools/flaky_nodes.sh` has no documented way to add a node.

Projection if the lead accepts the smoke (not submitted): B:1.4 + EF lean, bins every 10, ≈ 37.5 s/step → limit 6:15,
25 node-h worst case (≈ 22 expected); E:<α> + EF lean ≈ 25–26 s/step (not measured) → limit 4:30, 18 node-h worst case;
B + E ≈ 43 node-h worst case. α for E before its smoke: 1.89 × exp((1.42 − 1.3945) / 0.79) ≈ 1.95. Brief C so far: 4.30 node-h.

## Earlier status

**Fourth memory smoke 5708609** (lean keeps only the basis on the GPU between steps: residual in pinned host memory,
previous gradient / symbols / shard copies per step; snapshot `src-f58d725824ec`): steps 501–503 ran (gap 0 at 501,
−0.0013 at 503; 1.33–1.42 bits/value; 35.7 s per step vs 22.5 s), then **OOM at step 504 on stage 0** inside the codec's
bit count (23.95 GiB of the 80.1 GiB allocated are CUDA-graph pools, 13.8 GiB outside PyTorch). Handed back.
**Two clocks on 9B left out** (memory on 4 nodes; the lead's threshold of 17 GiB free is far off). The control already
runs MBS 1, so no micro-batch reduction is available.


**Second memory smoke 5708489 (lean + `empty_cache`, snapshot `src-d33169ed83e0`): OOM at step 502 again.** At the
OOM only 0.1 GiB is cached; ~14.5 GiB is in use outside PyTorch's allocator, and the codec's 18.4 GiB of live state
leaves the last stage ~4 GiB short. Handed back to the lead (WORKLOG §36).

Validation: the control has none; a separate evaluation of the four step-1,000 checkpoints (control + codec runs)
would be needed for a validation gap (~4 nodes × 0.3–0.5 h per checkpoint including start-up, ~6–8 node-h). The paired
train-loss gap is the measure here.

Earlier status:

Stopped after the memory smoke (brief: "if it does not fit, stop and report"). Options for the lead: activation
recomputation on 9B; a smaller codec state (int16 symbols, no diagnostic exact copy, host-memory buffers); 8 nodes
(over budget); see WORKLOG §36.

## Full runs (lead's decision 22:45)

Margin measure (lead): lifetime peak allocated (`torch.cuda.max_memory_allocated`) + memory outside PyTorch (device in use −
reserved) against the 95 GiB device, at least 8 GiB left on every logged rank. Smoke 5709202 (B:1.4 + EF lean, bins every 5):
**rank 0: 64.52 + 13.81 → 16.67 GiB left; rank 15 (last stage): 68.30 + 14.82 → 11.88 GiB left.** The peak stayed flat
from step 504 (graph capture) to 515, which includes bins steps (507, 512), a gains step (512) and diagnostic steps (507,
512); the full run's bins every 10 fall on its gains steps, i.e. the shape of smoke step 512. **The device itself is
full: device free memory (netmon) went to 0.01 GiB on a last-stage GPU and 0.04 GiB on stage 0** — the allocator's cache
fills what live tensors leave, and lean empties it at the end of every step.

**No validation** in these runs: the control ran none (eval interval 2,000, no final evaluation), so the 9B result is the
paired train-loss gap only; a separate evaluation of the step-1,000 checkpoints would cost ~6–8 node-h. Two clocks on 9B
are left out (memory on 4 nodes). All runs use lean mode (shadow e_O, |dM|, the shadow and one-step bias are nan; e_G and
the one-step error are logged), so the shadow e_O and f of the 0.8B table are not available at 9B.

| job | run | what | limit |
|---|---|---|---|
| 5709255 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcB1.4ef-gdp2-max1000-ppmon-fix-from500` | B:1.4 + EF, lean, per-bin CSV every 10, 501 → 1,000 | normal 4 × 6:15 |
| 5709455 | `train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-xdcE1.95ef-gdp2-max1000-ppmon-fix-from500` | E:1.95 + EF, lean, 501 → 1,000 | normal 4 × 4:45 |

E smoke 5709374 (α 1.95): 1.4029 bits/value over 506–515 against B's 1.3945 (+0.0084), mean paired gap −0.0067 (502–515), 27.2 s per step (control 22.5 s, B 35 s), margin 21.5 / 16.4 GiB (rank 0 / 15). B + E at their limits: 44 node-h (brief C limit 60, stop line 45). Brief C so far: see WORKLOG §36.

## Results (2026-12-27): B:1.4 + EF and E:1.95 + EF on 9B, 501 → 1,000

Paired train-loss gap against the control 5594477 on the same batches, per 100 steps (± = Newey-West s.e., lag 10;
`data/run_table_9b.md`, `data/inloop/inloop_table.md`). No validation (plan change 4).

| run | bits / value | 501–600 | 601–700 | 701–800 | 801–900 | 901–1,000 | slope 801–1,000 per 100 | step time (control 22.4 s) |
|---|---|---|---|---|---|---|---|---|
| B:1.4 + EF 5709255 | 1.398 | −0.0095 ± 0.0007 | −0.0076 ± 0.0004 | −0.0040 ± 0.0003 | −0.0021 ± 0.0003 | **−0.0011 ± 0.0002** | +0.0013 ± 0.0002 | 31.8 s |
| E:1.95 + EF 5709455 | 1.406 | −0.0124 ± 0.0010 | −0.0042 ± 0.0009 | +0.0032 ± 0.0006 | +0.0075 ± 0.0003 | **+0.0097 ± 0.0002** | +0.0024 ± 0.0001 | 25.1 s |

Reading, as it is:
- Both runs start **below** the control and rise. The uniform run is above the control from about step 700 (first
  50-step window with a positive mean ends at 727) and at +0.0104 over 951–1,000; scheme B is still below the
  control at the end (−0.0008 over 951–1,000).
- Neither gap is level at step 1,000: the slopes over 801–1,000 are +0.0013 and +0.0024 per 100 steps. The numbers
  at 901–1,000 are not end values.
- Uniform minus B over 901–1,000: **+0.0108**. The prediction "9B uniform ≥ 3 × B's" cannot be judged as a ratio,
  because B's gap is negative; the order (uniform worse than B at equal bits) holds.
- The early dip also exists at 0.8B (seed-0 B run: negative over the first 100 steps, +0.0025 at 901–1,000); at
  9B it lasts longer. Not explained here.

Checks, both runs: loss at step 501 equal to the control's to every printed digit, steps 501–1,000, skipped / nan
0, no traceback, no OOM, srun exit 0, key count 0, `mom_mismatch` / `basis_mismatch` 0 in 23,600 / 11,800 CSV
rows; checkpoint at 1,000 written. Shadow columns do not exist in lean mode. Node-hours: B 4 × 4:46 = 19.05,
E 4 × 3:41 = 14.71.

Per rank bin, scheme B (`data/perbin_B_5709255.txt`, summed over ranks, kinds and the per-bin steps): bits per
value 1.86 (rank 1), 1.52 (to 1%), 1.45, 1.44, 1.43, 1.41, 1.37, 1.38 (50–100%), all 1.391; entropy conditional
on the dither 1.227 (saving 0.16 bits); noise share 0.06 at rank 1 rising to 0.40 in the bottom half.

## How to analyse

From the repository root, once the runs are done:

    R=/capstor/scratch/cscs/yqin/mbcscs/runs/train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
    L=logs/mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4
    timeout 1800 python3.11 analysis/2026-12-22-codec-two-clock/scripts/inloop_table.py --out analysis/2026-12-24-codec-9b/data/inloop \
      --ref B $L-gdp2-max1000-ppmon-fix-from500-5594477.log \
      B=$R-xdcB1.4ef-gdp2-max1000-ppmon-fix-from500:$L-xdcB1.4ef-gdp2-max1000-ppmon-fix-from500-5709255.log \
      E=$R-xdcE1.95ef-gdp2-max1000-ppmon-fix-from500:$L-xdcE1.95ef-gdp2-max1000-ppmon-fix-from500-5709455.log

gives bits/value (total bits / total values over the coded steps), the paired gap over 901–1,000 against 5594477 with
Newey-West (lag 10) s.e., the slope over 801–1,000 and the gap at 501 (exactly 0 expected); the shadow columns are nan in
lean mode and the validation column is empty (no validation). Per-bin CSV of the B run (bits, entropy conditional on the
dither, noise share, cap share, gain per rank bin at 9B): `python3.11 analysis/2026-12-24-band-noise-baselines/scripts/acct_smokes.py <B job log>`
prints the table summed over ranks, kinds and the bins steps (its loss / memory lines compare against the 0.8B runs and
are not meaningful here). Memory and margin: `scripts/smoke9b.py <job log>` (loss, memory lines, bits) and
`scripts/mem9b.py <job log> <run dir>` (device free from netmon); the codec's `xdc_codec memory` lines give allocated /
reserved / peak / device free on ranks 0 and 15 at steps 501–505 and every 50th step. Step time: the job log's
`elapsed time per iteration` against the control's 22.5 s.

