## In-loop runs against the control (mbcscs-train-q35-9b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-ev4-gdp2-max1000-ppmon-fix-from500-5594477.log; validation at 1000 = n/a)

| run | bits/value 502–end (901–1000) | gap 901–1000 ± NW s.e. | slope 801–1000 / 100 steps ± NW s.e. | val@1000 (Δ vs n/a) | shadow e_O | f (T) | e_O²·f | gap@501 | mom_mismatch rows (steps) | coded steps / log steps | send share (bits send / non-send) | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B | 1.398 (1.396) | -0.0011 ± 0.0002 | +0.0013 ± 0.0002 | n/a | n/a | n/a (499) | n/a | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 1.000 (1.398 / n/a) | INCOMPLETE: no val@1000; gap 951–1000 mean -0.0008 |
| E | 1.406 (1.406) | +0.0097 ± 0.0002 | +0.0024 ± 0.0001 | n/a | n/a | n/a (499) | n/a | 0 (exact) | 0 (0) | 502–1000 (499) / 501–1000 (500) | 1.000 (1.406 / n/a) | INCOMPLETE: no val@1000; gap 951–1000 mean +0.0104 |

bits: all coded steps (in parentheses 901–1000). gap, slope: paired per-step train-loss gap against the control, Newey-West s.e. lag 10. e_O, f: first codec segment, f at its last step T.

### Verdict

- I1: not given
- I3: not given
