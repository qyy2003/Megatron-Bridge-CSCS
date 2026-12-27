# link_toy.py: loss relative to the undisturbed run (m = 256, n = 128, eta = 0.01, mu = 0.95, polar exact, impairment from step 901)

### sigma = 1e-06, drift = 0 of the step per step (base loss 3.908e-05 at +41..100, 3.908e-05 at +301..400)

| variant | loss / base, steps +41..100 | loss / base, last 100 | trend (last 100 / +41..100) |
|---|---|---|---|
| base | 1.000 | 1.000 | 1.00 |
| lag:1 | 2.258 | 2.410 | 1.07 |
| lag:2 | 7.144 | 8.429 | 1.18 |
| lag:3 | 14.092 | 17.132 | 1.22 |
| headlag:1 | 8.691 | 8.438 | 0.97 |
| headlag:2 | 38.516 | 38.975 | 1.01 |
| alllag:1 | 9.284 | 9.252 | 1.00 |
| alllag:2 | 31.806 | 43.183 | 1.36 |
| per:2 full step | 1.460 | 1.434 | 0.98 |
| per:4 full step | 5.841 | 7.037 | 1.20 |
| per:2 head-only | 0.739 | 0.738 | 1.00 |
| per:4 head-only | 0.763 | 0.774 | 1.01 |
| per:2+lag:1 head-only | 1.072 | 1.169 | 1.09 |
| per:2+lag:2 head-only | 3.056 | 2.903 | 0.95 |
| per:4+lag:1 head-only | 1.392 | 1.590 | 1.14 |
| per:2+lag:1 full step | 4.347 | 5.568 | 1.28 |
| per:2+lag:1 head-only c1.5 | 1.618 | 1.620 | 1.00 |
| per:2+lag:1 head-only c2 | 2.326 | 2.528 | 1.09 |
| per:4+lag:1 head-only c2 | 2.536 | 2.502 | 0.99 |
| per:4+lag:1 head-only c4 | 5.707 | 5.681 | 1.00 |
| lag:2 bulk x0.75 | 4.595 | 5.836 | 1.27 |
| lag:2 bulk x0.5 | 3.122 | 3.866 | 1.24 |
| lag:2 bulk x0.25 | 1.824 | 1.929 | 1.06 |
| lag:1 bulk x0.5 | 1.301 | 1.361 | 1.05 |
| no lag bulk x0.5 | 0.754 | 0.752 | 1.00 |
| no lag bulk x2 | 1.559 | 1.641 | 1.05 |

### sigma = 1e-06, drift = 0.3 of the step per step (base loss 3.838e-05 at +41..100, 3.837e-05 at +301..400)

| variant | loss / base, steps +41..100 | loss / base, last 100 | trend (last 100 / +41..100) |
|---|---|---|---|
| base | 1.000 | 1.000 | 1.00 |
| lag:1 | 2.237 | 2.339 | 1.05 |
| lag:2 | 6.895 | 8.125 | 1.18 |
| lag:3 | 13.068 | 20.137 | 1.54 |
| headlag:1 | 8.402 | 8.093 | 0.96 |
| headlag:2 | 36.085 | 39.133 | 1.08 |
| alllag:1 | 9.542 | 9.189 | 0.96 |
| alllag:2 | 35.709 | 44.802 | 1.25 |
| per:2 full step | 1.349 | 1.378 | 1.02 |
| per:4 full step | 5.040 | 6.492 | 1.29 |
| per:2 head-only | 0.690 | 0.703 | 1.02 |
| per:4 head-only | 0.980 | 1.439 | 1.47 |
| per:2+lag:1 head-only | 1.137 | 1.132 | 1.00 |
| per:2+lag:2 head-only | 2.728 | 3.049 | 1.12 |
| per:4+lag:1 head-only | 1.680 | 2.438 | 1.45 |
| per:2+lag:1 full step | 4.221 | 5.279 | 1.25 |
| per:2+lag:1 head-only c1.5 | 1.653 | 1.685 | 1.02 |
| per:2+lag:1 head-only c2 | 2.339 | 2.389 | 1.02 |
| per:4+lag:1 head-only c2 | 2.270 | 2.378 | 1.05 |
| per:4+lag:1 head-only c4 | 5.408 | 5.136 | 0.95 |
| lag:2 bulk x0.75 | 4.629 | 5.599 | 1.21 |
| lag:2 bulk x0.5 | 3.214 | 3.430 | 1.07 |
| lag:2 bulk x0.25 | 2.049 | 2.565 | 1.25 |
| lag:1 bulk x0.5 | 1.058 | 1.195 | 1.13 |
| no lag bulk x0.5 | 0.680 | 0.686 | 1.01 |
| no lag bulk x2 | 1.705 | 1.761 | 1.03 |

### sigma = 1e-05, drift = 0 of the step per step (base loss 2.767e-04 at +41..100, 2.759e-04 at +301..400)

| variant | loss / base, steps +41..100 | loss / base, last 100 | trend (last 100 / +41..100) |
|---|---|---|---|
| base | 1.000 | 1.000 | 1.00 |
| lag:1 | 1.137 | 1.154 | 1.02 |
| lag:2 | 1.638 | 1.867 | 1.14 |
| lag:3 | 2.279 | 2.985 | 1.31 |
| headlag:1 | 2.040 | 2.046 | 1.00 |
| headlag:2 | 6.078 | 6.371 | 1.05 |
| alllag:1 | 2.170 | 2.127 | 0.98 |
| alllag:2 | 5.424 | 6.752 | 1.24 |
| per:2 full step | 1.068 | 1.068 | 1.00 |
| per:4 full step | 1.372 | 1.689 | 1.23 |
| per:2 head-only | 0.584 | 0.518 | 0.89 |
| per:4 head-only | 0.533 | 0.326 | 0.61 |
| per:2+lag:1 head-only | 0.651 | 0.616 | 0.95 |
| per:2+lag:2 head-only | 0.851 | 0.843 | 0.99 |
| per:4+lag:1 head-only | 0.601 | 0.424 | 0.71 |
| per:2+lag:1 full step | 1.345 | 1.510 | 1.12 |
| per:2+lag:1 head-only c1.5 | 0.860 | 0.849 | 0.99 |
| per:2+lag:1 head-only c2 | 1.110 | 1.115 | 1.00 |
| per:4+lag:1 head-only c2 | 0.735 | 0.708 | 0.96 |
| per:4+lag:1 head-only c4 | 1.485 | 1.434 | 0.97 |
| lag:2 bulk x0.75 | 1.157 | 1.315 | 1.14 |
| lag:2 bulk x0.5 | 0.835 | 0.935 | 1.12 |
| lag:2 bulk x0.25 | 0.658 | 0.531 | 0.81 |
| lag:1 bulk x0.5 | 0.695 | 0.633 | 0.91 |
| no lag bulk x0.5 | 0.611 | 0.553 | 0.91 |
| no lag bulk x2 | 1.860 | 1.867 | 1.00 |

### sigma = 1e-05, drift = 0.3 of the step per step (base loss 2.876e-04 at +41..100, 2.863e-04 at +301..400)

| variant | loss / base, steps +41..100 | loss / base, last 100 | trend (last 100 / +41..100) |
|---|---|---|---|
| base | 1.000 | 1.000 | 1.00 |
| lag:1 | 1.133 | 1.149 | 1.01 |
| lag:2 | 1.595 | 1.792 | 1.12 |
| lag:3 | 2.252 | 3.330 | 1.48 |
| headlag:1 | 2.113 | 1.916 | 0.91 |
| headlag:2 | 5.604 | 6.179 | 1.10 |
| alllag:1 | 2.100 | 2.061 | 0.98 |
| alllag:2 | 5.649 | 6.707 | 1.19 |
| per:2 full step | 1.063 | 1.063 | 1.00 |
| per:4 full step | 1.383 | 1.537 | 1.11 |
| per:2 head-only | 0.714 | 0.715 | 1.00 |
| per:4 head-only | 0.905 | 1.427 | 1.58 |
| per:2+lag:1 head-only | 0.795 | 0.809 | 1.02 |
| per:2+lag:2 head-only | 0.994 | 1.003 | 1.01 |
| per:4+lag:1 head-only | 1.055 | 1.742 | 1.65 |
| per:2+lag:1 full step | 1.323 | 1.490 | 1.13 |
| per:2+lag:1 head-only c1.5 | 0.912 | 0.908 | 1.00 |
| per:2+lag:1 head-only c2 | 1.113 | 1.125 | 1.01 |
| per:4+lag:1 head-only c2 | 0.875 | 0.954 | 1.09 |
| per:4+lag:1 head-only c4 | 1.485 | 1.449 | 0.98 |
| lag:2 bulk x0.75 | 1.219 | 1.360 | 1.12 |
| lag:2 bulk x0.5 | 1.031 | 1.097 | 1.06 |
| lag:2 bulk x0.25 | 1.058 | 1.666 | 1.57 |
| lag:1 bulk x0.5 | 0.807 | 0.818 | 1.01 |
| no lag bulk x0.5 | 0.723 | 0.707 | 0.98 |
| no lag bulk x2 | 1.804 | 1.815 | 1.01 |
