# G5b plain Transformer: checks, control, runs from step 500 (g5b_table.py, 2026-12-31)

## Checks

| job | what | steps | skipped / nan | tracebacks | srun exit | training complete | W&B key count (log + scripts) | first-step gap vs control | lr equal to control | mismatch rows | coded steps; max bits; max e_A; mean lambda | 'applied 1 coded step(s) late' lines | median step time ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5736051 | plain control | 1-1000 (1000) | 0 / 0 | 0 | 0 | True | 0 (2 scripts) | - | lr equal to 5566130 at every step: True | - | - | - | 4490 |
| 5743869 | NT | 501-1000 (500) | 0 / 0 | 0 | 0 | True | 0 (2 scripts) | +0.000000 (exact) | True | 0 of 8000 | 499; 0.000; 0.2253; 0.0500 | 0 | 5600 |
| 5743870 | NL | 501-1000 (500) | 0 / 0 | 0 | 0 | True | 0 (2 scripts) | +0.000000 (exact) | True | 0 of 8000 | 499; 0.000; 0.2242; 0.0500 | 0 | 5643 |
| 5743871 | head | 501-1000 (500) | 0 / 0 | 0 | 0 | True | 0 (2 scripts) | +0.000000 (exact) | True | 0 of 8000 | 499; 0.000; 0.0000; - | 9 | 5665 |
| 5743872 | bulk | 501-1000 (500) | 0 / 0 | 0 | 0 | True | 0 (2 scripts) | +0.000000 (exact) | True | 0 of 8000 | 499; 0.000; 0.0000; - | 9 | 5654 |
| 5745189 | share | 501-600 (100) | 0 / 0 | 0 | 0 | False | 0 (2 scripts) | +0.000000 (exact) | True | 0 of 1600 | 99; 0.000; 0.0000; - | 0 | 5531 |

(share run 5745189 saves no checkpoint: 'training complete' is not expected; it stops at 600 by exit_interval.)

## Control: train loss per 100 steps and validation (plain 5736051 against hybrid 5566130)

| steps | plain | hybrid | plain - hybrid |
|---|---|---|---|
| 1-100 | 9.2909 | 9.8955 | -0.6046 |
| 101-200 | 5.8097 | 5.6518 | +0.1579 |
| 201-300 | 4.7122 | 4.2021 | +0.5101 |
| 301-400 | 3.8307 | 3.4132 | +0.4175 |
| 401-500 | 3.2527 | 3.0266 | +0.2262 |
| 501-600 | 2.9529 | 2.8006 | +0.1523 |
| 601-700 | 2.7737 | 2.6518 | +0.1218 |
| 701-800 | 2.6613 | 2.5546 | +0.1067 |
| 801-900 | 2.5849 | 2.4864 | +0.0985 |
| 901-1000 | 2.5237 | 2.4305 | +0.0932 |
| validation at 500 | 3.0887 | 2.9114 | +0.1773 |
| validation at 1000 | 2.5224 | 2.4311 | +0.0912 |

(hybrid lm loss is the LM loss without the MTP term; the plain model has no MTP. Different models: the difference is not a paired gap.)

- plain at flip step 38: lr 2.280e-05, cumulative lr (sum 1..38) 4.4460e-04, lm loss 9.4778 (5-step mean 9.5632), grad norm 2.96
- hybrid at flip step 57: lr 3.420e-05, cumulative lr (sum 1..57) 9.9180e-04, lm loss 9.1130 (5-step mean 9.1772), grad norm 1.772

## Paired gaps per 100 steps (each run against its own control)

| steps | plain N:T | plain N:L | plain L/T | plain head late | plain bulk late | plain head/bulk | hybrid N:T | hybrid N:L | hybrid L/T | hybrid head late | hybrid bulk late | hybrid head/bulk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 501-600 | -0.0018 | +0.0088 | - | +0.0845 | +0.0003 | 263.3 | -0.0019 | +0.0044 | - | +0.0750 | +0.0043 | 17.6 |
| 601-700 | +0.0065 | +0.0368 | 5.7 | +0.0861 | -0.0032 | - | +0.0034 | +0.0215 | 6.4 | +0.0681 | +0.0025 | 27.7 |
| 701-800 | +0.0103 | +0.0510 | 4.9 | +0.0792 | -0.0028 | - | +0.0063 | +0.0288 | 4.6 | +0.0592 | +0.0026 | 22.7 |
| 801-900 | +0.0121 | +0.0621 | 5.1 | +0.0735 | -0.0031 | - | +0.0070 | +0.0325 | 4.7 | +0.0541 | +0.0023 | 23.1 |
| 901-1000 | +0.0135 | +0.0697 | 5.2 | +0.0686 | -0.0032 | - | +0.0077 | +0.0351 | 4.6 | +0.0502 | +0.0024 | 21.1 |

## Paired gaps per 20 steps, 501-700 (each run against its own control)

| steps | plain N:T | plain N:L | plain L/T | plain head late | plain bulk late | plain head/bulk | hybrid N:T | hybrid N:L | hybrid L/T | hybrid head late | hybrid bulk late | hybrid head/bulk |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 501-520 | -0.0034 | -0.0022 | - | +0.0640 | +0.0035 | 18.5 | -0.0028 | -0.0022 | - | +0.0520 | +0.0045 | 11.6 |
| 521-540 | -0.0040 | +0.0013 | - | +0.0883 | +0.0050 | 17.6 | -0.0043 | -0.0015 | - | +0.0809 | +0.0073 | 11.1 |
| 541-560 | -0.0036 | +0.0080 | - | +0.0870 | -0.0017 | - | -0.0026 | +0.0035 | - | +0.0827 | +0.0040 | 20.9 |
| 561-580 | -0.0008 | +0.0142 | - | +0.0907 | -0.0025 | - | -0.0008 | +0.0087 | - | +0.0801 | +0.0026 | 30.9 |
| 581-600 | +0.0028 | +0.0228 | 8.1 | +0.0925 | -0.0026 | - | +0.0010 | +0.0137 | 13.2 | +0.0793 | +0.0030 | 26.2 |
| 601-620 | +0.0039 | +0.0299 | 7.6 | +0.0891 | -0.0038 | - | +0.0022 | +0.0168 | 7.5 | +0.0753 | +0.0028 | 26.7 |
| 621-640 | +0.0055 | +0.0342 | 6.2 | +0.0878 | -0.0035 | - | +0.0032 | +0.0189 | 5.8 | +0.0686 | +0.0021 | 32.8 |
| 641-660 | +0.0067 | +0.0374 | 5.6 | +0.0873 | -0.0040 | - | +0.0034 | +0.0227 | 6.8 | +0.0668 | +0.0024 | 28.2 |
| 661-680 | +0.0088 | +0.0408 | 4.6 | +0.0852 | -0.0020 | - | +0.0040 | +0.0234 | 5.9 | +0.0644 | +0.0024 | 27.1 |
| 681-700 | +0.0075 | +0.0417 | 5.5 | +0.0811 | -0.0026 | - | +0.0040 | +0.0258 | 6.5 | +0.0654 | +0.0026 | 25.0 |

## Validation gaps at 1,000

| run | plain | hybrid |
|---|---|---|
| NT | +0.0159 | +0.0077 |
| NL | +0.0733 | +0.0360 |
| head | +0.0677 | +0.0496 |
| bulk | -0.0027 | +0.0021 |

'-' in L/T or head/bulk: a gap is <= 0, the ratio is not defined.
