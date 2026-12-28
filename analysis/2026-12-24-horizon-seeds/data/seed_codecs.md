### Codec runs per seed: paired gap 901-1000 (± Newey-West s.e.), validation gap at 1000, bits/value

| codec | s0 (ctl 5566130) | s4321 (ctl 5708350) | s8765 (ctl 5708354) | mean [min, max] over seeds |
|---|---|---|---|---|
| B | 5598743: gap +0.0023 ± 0.0002; val +0.0039; bits 1.417 | 5708351: gap +0.0022 ± 0.0001; val +0.0030; bits 1.419 | 5708355: gap +0.0028 ± 0.0001; val +0.0024; bits 1.422 | gap +0.0024 [+0.0022, +0.0028]; val +0.0031 [+0.0024, +0.0039]; bits 1.419 [1.417, 1.422] |
| E | 5690625: gap +0.0199 ± 0.0002; val +0.0203; bits 1.423 | 5708352: gap +0.0201 ± 0.0003; val +0.0219; bits 1.426 | 5708356: gap +0.0193 ± 0.0002; val +0.0187; bits 1.425 | gap +0.0198 [+0.0193, +0.0201]; val +0.0203 [+0.0187, +0.0219]; bits 1.425 [1.423, 1.426] |
| C | 5690936: gap +0.0040 ± 0.0001; val +0.0046; bits 0.772 | 5708353: gap +0.0039 ± 0.0001; val +0.0048; bits 0.772 | 5708357: gap +0.0044 ± 0.0001; val +0.0037; bits 0.773 | gap +0.0041 [+0.0039, +0.0044]; val +0.0044 [+0.0037, +0.0048]; bits 0.772 [0.772, 0.773] |

Gap = mean over the window of the per-step lm-loss difference to the seed's own control on the same batches (run_table.block_nw); val = validation lm loss minus the control's at that iteration; bits = mean bits/value over all coded steps (run_table.py). [min, max] over the seeds given; a mean is printed only when every seed has the value.
