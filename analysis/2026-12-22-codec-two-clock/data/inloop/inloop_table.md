## In-loop runs against the control (mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log; validation at 1000 = 2.431111)

| run | bits/value 502–end (901–1000) | gap 901–1000 ± NW s.e. | slope 801–1000 / 100 steps ± NW s.e. | val@1000 (Δ vs 2.4311) | shadow e_O | f (T) | e_O²·f | gap@501 | mom_mismatch rows (steps) | coded steps / log steps | send share (bits send / non-send) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1.4ef_ref | 1.417 (1.412) | +0.0023 ± 0.0002 | +0.0011 ± 0.0002 | 2.4350 (+0.0039) | 0.571 | 2.51 (499) | 0.817 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | – | complete |
| I1 | 1.422 (1.424) | +0.0199 ± 0.0002 | +0.0033 ± 0.0002 | 2.4515 (+0.0203) | 0.870 | 8.54 (499) | 6.459 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | – | complete |
| I3 | 0.772 (0.770) | +0.0040 ± 0.0001 | +0.0005 ± 0.0002 | 2.4357 (+0.0046) | 0.687 | 0.50 (499) | 0.235 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 0.499 (1.458 / 0.089) | complete |

bits: all coded steps (in parentheses 901–1000). gap, slope: paired per-step train-loss gap against the control, Newey-West s.e. lag 10. e_O, f: first codec segment, f at its last step T.

### Verdict

- I1 / B1.4ef_ref: gap 901–1000 0.01986 / 0.002285 = **8.69**; e_O²·f 6.459 / 0.8171 = **7.91**; shadow e_O 0.8699 / 0.5709 = **1.52**
- I3: gap 901–1000 +0.00400 ≤ +0.005: yes; slope 801–1000 / 100 steps +0.00053 ≤ +0.001: yes; bits (all coded steps) 0.7719 ≤ 0.8: yes → **PASS**
