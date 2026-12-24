# Brief S3: paired lm-loss gap of the `nesthead` runs against the control

Control: `mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-adapt0x1-gdp2-max1000-ppmon-5566130.log`

- `nesthead0.05`: `mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-nesthead0.05-gdp2-max1000-120steps-from500-5709224.log`, steps 501–620 (120 steps), gap at step 501: +0.000000
- `nesthead0`: `mbcscs-train-q35-0.8b-gbs512to2560-sl4096-muon-zero1-spec-nesthead0-gdp2-max1000-120steps-from500-5709274.log`, steps 501–620 (120 steps), gap at step 501: +0.000000

## Mean gap per window (run − control; ± standard error with the lag-1 correction)

| window | control slope per step | nesthead0.05: gap | steps with gap > 0 | steps behind | nesthead0: gap | steps with gap > 0 | steps behind |
|---|---:|---:|---:|---:|---:|---:|---:|
| 502–515 | -0.00206 | -0.0007 ± 0.0017 | 7 / 14 | -0.3 | +0.0020 ± 0.0013 | 13 / 14 | 1.0 |
| 506–515 | -0.00201 | +0.0006 ± 0.0013 | 5 / 10 | 0.3 | +0.0033 ± 0.0010 | 10 / 10 | 1.6 |
| 516–560 | -0.00200 | +0.0042 ± 0.0005 | 43 / 45 | 2.1 | +0.0078 ± 0.0004 | 45 / 45 | 3.9 |
| 561–620 | -0.00155 | +0.0043 ± 0.0003 | 60 / 60 | 2.8 | +0.0064 ± 0.0004 | 60 / 60 | 4.1 |
| 561–590 | -0.00164 | +0.0047 ± 0.0004 | 30 / 30 | 2.9 | +0.0067 ± 0.0003 | 30 / 30 | 4.1 |
| 591–620 | -0.00140 | +0.0040 ± 0.0003 | 30 / 30 | 2.8 | +0.0060 ± 0.0006 | 30 / 30 | 4.3 |

## Difference between the runs (second − first)

| window | difference | steps > 0 |
|---|---:|---:|
| 502–515 | +0.0027 ± 0.0008 | 13 / 14 |
| 506–515 | +0.0027 ± 0.0007 | 10 / 10 |
| 516–560 | +0.0036 ± 0.0003 | 44 / 45 |
| 561–620 | +0.0020 ± 0.0003 | 54 / 60 |
| 561–590 | +0.0020 ± 0.0003 | 28 / 30 |
| 591–620 | +0.0020 ± 0.0005 | 26 / 30 |

## Gradient norm (mean over the window, as printed in the job log)

| window | control | nesthead0.05 | nesthead0 |
|---|---:|---:|---:|
| 502–515 | 0.250 | 0.205 | 0.143 |
| 506–515 | 0.258 | 0.211 | 0.140 |
| 516–560 | 0.224 | 0.184 | 0.134 |
| 561–620 | 0.196 | 0.171 | 0.120 |
| 561–590 | 0.205 | 0.176 | 0.122 |
| 591–620 | 0.188 | 0.167 | 0.119 |

## Run-to-run level (the 15-step smoke against the 120-step run, same command and batches)

| run | common steps | max abs loss difference | mean abs |
|---|---:|---:|---:|
| nesthead0.05 | 501–515 | 0.000077 | 0.000030 |
| nesthead0 | 501–515 | 0.000039 | 0.000015 |

## Every 10th step

| step | control | nesthead0.05 | nesthead0 |
|---:|---:|---:|---:|
| 501 | 2.941169 | +0.0000 | +0.0000 |
| 502 | 2.911199 | -0.0099 | -0.0128 |
| 510 | 2.892562 | +0.0035 | +0.0052 |
| 520 | 2.859584 | +0.0029 | +0.0084 |
| 530 | 2.815507 | +0.0069 | +0.0111 |
| 540 | 2.798821 | +0.0047 | +0.0084 |
| 550 | 2.805371 | +0.0013 | +0.0053 |
| 560 | 2.749157 | +0.0053 | +0.0080 |
| 570 | 2.788961 | +0.0065 | +0.0082 |
| 580 | 2.729930 | +0.0034 | +0.0056 |
| 590 | 2.724130 | +0.0071 | +0.0068 |
| 600 | 2.685984 | +0.0037 | +0.0059 |
| 610 | 2.718825 | +0.0058 | +0.0064 |
| 620 | 2.692578 | +0.0047 | +0.0046 |
