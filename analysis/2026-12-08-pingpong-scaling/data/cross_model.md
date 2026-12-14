Ping-pong front across models, every Muon matrix pooled (kind 'all'). Runs: 0.8B: stagger K = 1, window width 20, log to step 500; 9B: stagger K = 4, window width 20, log to step 500; 35B-A3B: stagger K = 24, window width 24, log to step 500. LR = 6e-7 × step in all three runs (warmup over 500 steps), so a step is also a learning rate.

## Onset step per bin: after < 0 (sign turn: the step undoes the previous one on that direction)

raw / smoothed (smoothed = first step from which the centred moving value holds to the end of the log; the first step where it holds in brackets where it differs). Δ = smoothed onset minus 0.8B's. Compare the smoothed onsets: with stagger K > 1 a step scores only 1/K of the parts, so raw onsets (a run of consecutive per-step values) rest on noisier values than at K = 1 and tend to come later.

| bin | 0.8B raw / sm. | 9B raw / sm. | 35B-A3B raw / sm. | Δ 9B | Δ 35B-A3B |
|---|---:|---:|---:|---:|---:|
| rank 1 | 52 / 53 | 54 / 55 | 50 / 51 | +2 | -2 |
| to 1% | 60 / 63 | 50 / 50 | 52 / 59 | -13 | -4 |
| 1-2% | 72 / 70 | 63 / 62 | 70 / 69 | -8 | -1 |
| 2-5% | 79 / 77 | 70 / 67 | 83 / 80 | -10 | +3 |
| 5-10% | 86 / 86 | 77 / 73 | 100 / 85 | -13 | -1 |
| 10-25% | 102 / 95 | 79 / 78 | 147 / 100 | -17 | +5 |
| 25-50% | 111 / 105 | 86 / 83 | 203 / 122 | -22 | +17 |
| 50-100% | 124 / 112 | 98 / 89 | 268 / 133 | -23 | +21 |

## Onset step per bin: uphill share ≥ 0.9 (clean hopping)

raw / smoothed (smoothed = first step from which the centred moving value holds to the end of the log; the first step where it holds in brackets where it differs). Δ = smoothed onset minus 0.8B's. Compare the smoothed onsets: with stagger K > 1 a step scores only 1/K of the parts, so raw onsets (a run of consecutive per-step values) rest on noisier values than at K = 1 and tend to come later.

| bin | 0.8B raw / sm. | 9B raw / sm. | 35B-A3B raw / sm. | Δ 9B | Δ 35B-A3B |
|---|---:|---:|---:|---:|---:|
| rank 1 | 84 / 84 | 88 / 75 | 108 / 107 | -9 | +23 |
| to 1% | 92 / 94 | 103 / 86 | – / – | -8 | – |
| 1-2% | 110 / 104 | 128 / 99 | – / – | -5 | – |
| 2-5% | 136 / 117 | 156 / 111 | – / – | -6 | – |
| 5-10% | 168 / 145 | 312 / 151 (140) | – / – | +6 | – |
| 10-25% | 274 / 248 | – / 332 | – / – | +84 | – |
| 25-50% | 410 / 369 | – / – | – / – | – | – |
| 50-100% | – / – | – / – | – / – | – | – |

## Fronts per window

front<0: deepest rank share down to which every bin has Σ after < 0 over the window; front≥0.9: every bin uphill share ≥ 0.9. '~': window runs past the log.

| centre | 0.8B front<0 | 9B front<0 | 35B-A3B front<0 | 0.8B front≥0.9 | 9B front≥0.9 | 35B-A3B front≥0.9 |
|---|---:|---:|---:|---:|---:|---:|
| 75 | 2% | 10% | 2% | none | rank 1 | none |
| 100 | 25% | 100% | 25% | 1% | 2% | none |
| 125 | 100% | 100% | 50% | 5% | 5% | rank 1 |
| 150 | 100% | 100% | 100% | 10% | 5% | rank 1 |
| 250 | 100% | 100% | 100% | 25% | 10% | rank 1 |
| 400 | 100% | 100% | 100% | 50% | 25% | rank 1 |
| 490 | 100% | 100% | ~100% | 50% | 25% | ~rank 1 |

## Uphill share per bin at the windows centred on 300 and 490

Σ uphill / Σ dirs_after over the window. The bottom half of the spectrum is the 50-100% bin.

| bin | 0.8B @300 | 9B @300 | 35B-A3B @300 | 0.8B @490 | 9B @490 | 35B-A3B @490 |
|---|---:|---:|---:|---:|---:|---:|
| rank 1 | 0.985 | 0.970 | 0.968 | 0.993 | 0.989 | 0.937 |
| to 1% | 0.997 | 0.985 | 0.861 | 0.998 | 0.999 | 0.794 |
| 1-2% | 0.997 | 0.976 | 0.783 | 0.999 | 0.998 | 0.718 |
| 2-5% | 0.989 | 0.958 | 0.707 | 0.999 | 0.993 | 0.659 |
| 5-10% | 0.964 | 0.931 | 0.627 | 0.998 | 0.977 | 0.602 |
| 10-25% | 0.925 | 0.875 | 0.550 | 0.989 | 0.925 | 0.551 |
| 25-50% | 0.850 | 0.770 | 0.502 | 0.952 | 0.828 | 0.518 |
| 50-100% | 0.697 | 0.649 | 0.484 | 0.838 | 0.688 | 0.501 |

