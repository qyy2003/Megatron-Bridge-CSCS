## In-loop runs against the control (mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log; validation at 1000 = 2.431111)

| run | bits/value 502–end (901–1000) | gap 901–1000 ± NW s.e. | slope 801–1000 / 100 steps ± NW s.e. | val@1000 (Δ vs 2.4311) | shadow e_O | f (T) | e_O²·f | gap@501 | mom_mismatch rows (steps) | coded steps / log steps | send share (bits send / non-send) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| S | 1.002 (1.001) | +0.0073 ± 0.0003 | +0.0010 ± 0.0002 | 2.4393 (+0.0082) | 0.782 | 4.47 (499) | 2.734 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 1.000 (1.002 / n/a) | complete |
| K0.05 | 0.385 (0.383) | +0.0381 ± 0.0001 | +0.0015 ± 0.0002 | 2.4692 (+0.0381) | 0.925 | 4.19 (499) | 3.584 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 1.000 (0.385 / n/a) | complete |
| K0.15 | 0.948 (0.947) | +0.0094 ± 0.0001 | +0.0017 ± 0.0002 | 2.4412 (+0.0101) | 0.785 | 3.99 (499) | 2.458 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 1.000 (0.948 / n/a) | complete |

bits: all coded steps (in parentheses 901–1000). gap, slope: paired per-step train-loss gap against the control, Newey-West s.e. lag 10. e_O, f: first codec segment, f at its last step T.

### Verdict

- K0.15 / S: gap 901–1000 0.009447 / 0.007342 = **1.29**; e_O²·f 2.458 / 2.734 = **0.90**; shadow e_O 0.7852 / 0.7818 = **1.00**
- K0.15: gap 901–1000 +0.00945 ≤ +0.005: NO; slope 801–1000 / 100 steps +0.00169 ≤ +0.001: NO; bits (all coded steps) 0.9480 ≤ 0.8: NO → **FAIL**
