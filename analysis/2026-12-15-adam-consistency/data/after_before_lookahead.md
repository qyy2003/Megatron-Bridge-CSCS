| S | AdamW, matrices, held-out B' | AdamW, matrices, batch A' | AdamW, all params, B' | Muon, matrices, B' | Muon, matrices, A' | Muon, all params, B' |
|---|---|---|---|---|---|---|
| 10 | +0.76 | +0.76 | +0.76 | +0.90 | +0.87 | +0.90 |
| 25 | +0.63 | +0.67 | +0.78 | +1.00 | +0.94 | +1.03 |
| 60 | +0.06 | -0.03 | +0.51 | +0.20 | +0.29 | +0.54 |
| 100 | -1.20 | -0.89 | -0.13 | -0.81 | -0.50 | -0.38 |

differences to the lead's table (after rounding to 2 decimals): none

unrounded:
S=10: adam/mat/B' +0.7632, adam/mat/A' +0.7634, adam/allp/B' +0.7597, muon/mat/B' +0.9044, muon/mat/A' +0.8685, muon/allp/B' +0.8958
S=25: adam/mat/B' +0.6311, adam/mat/A' +0.6737, adam/allp/B' +0.7784, muon/mat/B' +1.0007, muon/mat/A' +0.9433, muon/allp/B' +1.0279
S=60: adam/mat/B' +0.0649, adam/mat/A' -0.0347, adam/allp/B' +0.5123, muon/mat/B' +0.1996, muon/mat/A' +0.2922, muon/allp/B' +0.5427
S=100: adam/mat/B' -1.1994, adam/mat/A' -0.8931, adam/allp/B' -0.1271, muon/mat/B' -0.8064, muon/mat/A' -0.4995, muon/allp/B' -0.3823
