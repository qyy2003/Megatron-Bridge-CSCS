## In-loop runs against the control (mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log; validation at 1000 = 2.431111)

| run | bits/value 502–end (901–1000) | gap 901–1000 ± NW s.e. | slope 801–1000 / 100 steps ± NW s.e. | val@1000 (Δ vs 2.4311) | shadow e_O | f (T) | e_O²·f | gap@501 | mom_mismatch rows (steps) | coded steps / log steps | send share (bits send / non-send) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B1.4ef_ref | 1.417 (1.412) | +0.0023 ± 0.0002 | +0.0011 ± 0.0002 | 2.4350 (+0.0039) | 0.571 | 2.51 (499) | 0.817 | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | – | complete |

bits: all coded steps (in parentheses 901–1000). gap, slope: paired per-step train-loss gap against the control, Newey-West s.e. lag 10. e_O, f: first codec segment, f at its last step T.

### Verdict

- I1: not given
- I3: not given
