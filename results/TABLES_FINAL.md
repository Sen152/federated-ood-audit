# Camera-ready tables — federated OOD reproducibility audit

All values are loaded from existing JSONs; no training and no re-inference. The machine-readable version is `results/tables_final.json`; every row there carries a `source` field. SD is the sample standard deviation (ddof=1) over three seeds unless stated otherwise.

**ID accuracy context.** 20r WRN, α=0.5: 0.8455 ± 0.0011; α=0.2: 0.6919 ± 0.0375; α=0.1: 0.5088 ± 0.1122 (3 seeds). 60r checkpoint block (s0/s3/s4): 0.8615 / 0.8767 / 0.8852. ResNet18 20r, α=0.5: 0.7780 / 0.7716 / 0.7775.

## Table 1 — Master AUROC variance table

**How to read.** Rows are the 20r WRN-40-2 result; columns are the three independently drawn client partitions (seeds 0/1/2, dataset_seed 21/22/23). `mean ± SD` is across those three values. The 60r block is deliberately separate: it uses seeds 0/3/4 at round 60 (seed0 is the 100r run at r60), so it is not a fourth/fifth draw of the 20r table. The ResNet18 block is a separate backbone at α=0.5. AUROC is the raw metric (direction not flipped); higher is better.

### 1A. WRN-40-2, 20r, 3 seeds (54 rows)

| α | OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | SVHN | norm | 0.879 / 0.782 / 0.560 | 0.740 ± 0.164 |
| 0.5 | SVHN | trJ | 0.177 / 0.327 / 0.469 | 0.324 ± 0.146 |
| 0.5 | SVHN | raw sum | 0.200 / 0.346 / 0.473 | 0.340 ± 0.137 |
| 0.5 | SVHN | z-sum raw | 0.605 / 0.589 / 0.613 | 0.602 ± 0.012 |
| 0.5 | SVHN | z-sum kappa | 0.876 / 0.743 / 0.540 | 0.720 ± 0.169 |
| 0.5 | SVHN | T | 0.793 / 0.731 / 0.596 | 0.707 ± 0.100 |
| 0.5 | SVHN | T+KDE | 0.734 / 0.672 / 0.479 | 0.628 ± 0.133 |
| 0.5 | SVHN | Energy | 0.921 / 0.920 / 0.945 | 0.929 ± 0.014 |
| 0.5 | SVHN | MSP | 0.919 / 0.911 / 0.932 | 0.921 ± 0.010 |
| 0.5 | C100 | norm | 0.701 / 0.680 / 0.658 | 0.680 ± 0.021 |
| 0.5 | C100 | trJ | 0.285 / 0.311 / 0.305 | 0.300 ± 0.013 |
| 0.5 | C100 | raw sum | 0.310 / 0.330 / 0.318 | 0.319 ± 0.010 |
| 0.5 | C100 | z-sum raw | 0.463 / 0.462 / 0.464 | 0.463 ± 0.001 |
| 0.5 | C100 | z-sum kappa | 0.743 / 0.717 / 0.707 | 0.722 ± 0.019 |
| 0.5 | C100 | T | 0.605 / 0.587 / 0.553 | 0.582 ± 0.026 |
| 0.5 | C100 | T+KDE | 0.528 / 0.533 / 0.508 | 0.523 ± 0.013 |
| 0.5 | C100 | Energy | 0.823 / 0.819 / 0.839 | 0.827 ± 0.010 |
| 0.5 | C100 | MSP | 0.822 / 0.815 / 0.828 | 0.821 ± 0.006 |
| 0.2 | SVHN | norm | 0.531 / 0.773 / 0.556 | 0.620 ± 0.133 |
| 0.2 | SVHN | trJ | 0.641 / 0.275 / 0.434 | 0.450 ± 0.183 |
| 0.2 | SVHN | raw sum | 0.645 / 0.289 / 0.425 | 0.453 ± 0.179 |
| 0.2 | SVHN | z-sum raw | 0.694 / 0.640 / 0.457 | 0.597 ± 0.124 |
| 0.2 | SVHN | z-sum kappa | 0.404 / 0.757 / 0.511 | 0.557 ± 0.181 |
| 0.2 | SVHN | T | 0.626 / 0.745 / 0.567 | 0.646 ± 0.091 |
| 0.2 | SVHN | T+KDE | 0.584 / 0.715 / 0.516 | 0.605 ± 0.101 |
| 0.2 | SVHN | Energy | 0.901 / 0.882 / 0.923 | 0.902 ± 0.020 |
| 0.2 | SVHN | MSP | 0.873 / 0.871 / 0.916 | 0.887 ± 0.025 |
| 0.2 | C100 | norm | 0.665 / 0.627 / 0.613 | 0.635 ± 0.027 |
| 0.2 | C100 | trJ | 0.384 / 0.384 / 0.406 | 0.391 ± 0.013 |
| 0.2 | C100 | raw sum | 0.402 / 0.397 / 0.426 | 0.408 ± 0.015 |
| 0.2 | C100 | z-sum raw | 0.494 / 0.469 / 0.481 | 0.481 ± 0.013 |
| 0.2 | C100 | z-sum kappa | 0.682 / 0.646 / 0.646 | 0.658 ± 0.021 |
| 0.2 | C100 | T | 0.620 / 0.568 / 0.574 | 0.587 ± 0.029 |
| 0.2 | C100 | T+KDE | 0.593 / 0.550 / 0.550 | 0.564 ± 0.025 |
| 0.2 | C100 | Energy | 0.798 / 0.776 / 0.773 | 0.782 ± 0.014 |
| 0.2 | C100 | MSP | 0.782 / 0.753 / 0.735 | 0.757 ± 0.024 |
| 0.1 | SVHN | norm | 0.873 / 0.640 / 0.717 | 0.743 ± 0.118 |
| 0.1 | SVHN | trJ | 0.143 / 0.314 / 0.326 | 0.261 ± 0.102 |
| 0.1 | SVHN | raw sum | 0.148 / 0.314 / 0.328 | 0.264 ± 0.100 |
| 0.1 | SVHN | z-sum raw | 0.716 / 0.386 / 0.629 | 0.577 ± 0.171 |
| 0.1 | SVHN | z-sum kappa | 0.880 / 0.663 / 0.684 | 0.742 ± 0.120 |
| 0.1 | SVHN | T | 0.744 / 0.516 / 0.764 | 0.674 ± 0.138 |
| 0.1 | SVHN | T+KDE | 0.603 / 0.438 / 0.707 | 0.583 ± 0.136 |
| 0.1 | SVHN | Energy | 0.302 / 0.785 / 0.917 | 0.668 ± 0.324 |
| 0.1 | SVHN | MSP | 0.362 / 0.758 / 0.931 | 0.684 ± 0.292 |
| 0.1 | C100 | norm | 0.525 / 0.495 / 0.545 | 0.522 ± 0.025 |
| 0.1 | C100 | trJ | 0.564 / 0.539 / 0.536 | 0.546 ± 0.015 |
| 0.1 | C100 | raw sum | 0.568 / 0.538 / 0.546 | 0.551 ± 0.015 |
| 0.1 | C100 | z-sum raw | 0.609 / 0.506 / 0.564 | 0.560 ± 0.052 |
| 0.1 | C100 | z-sum kappa | 0.480 / 0.482 / 0.531 | 0.498 ± 0.029 |
| 0.1 | C100 | T | 0.584 / 0.501 / 0.556 | 0.547 ± 0.043 |
| 0.1 | C100 | T+KDE | 0.521 / 0.520 / 0.529 | 0.523 ± 0.005 |
| 0.1 | C100 | Energy | 0.629 / 0.684 / 0.711 | 0.675 ± 0.042 |
| 0.1 | C100 | MSP | 0.636 / 0.689 / 0.690 | 0.672 ± 0.031 |

### 1B. 60r checkpoint block, α=0.5, seeds 0/3/4 (10 rows)

**How to read.** Separate from 1A. seed0 is from the 100r run at round 60; seeds 3/4 are from the 60r runs. The trajectory evaluated only norm, T, z-sum-κ, Energy and MSP; the other four scores are not available at 60r and are listed under missing cells, not filled.

| OOD | score | r60 s0 | r60 s3 | r60 s4 | mean ± SD |
|---|---|---:|---:|---:|---:|
| SVHN | norm | 0.760 / 0.909 / 0.958 | 0.876 ± 0.103 |
| SVHN | T | 0.750 / 0.910 / 0.937 | 0.866 ± 0.101 |
| SVHN | z-sum kappa | 0.694 / 0.866 / 0.955 | 0.838 ± 0.133 |
| SVHN | Energy | 0.917 / 0.960 / 0.962 | 0.946 ± 0.026 |
| SVHN | MSP | 0.909 / 0.955 / 0.955 | 0.940 ± 0.026 |
| C100 | norm | 0.711 / 0.688 / 0.729 | 0.709 ± 0.021 |
| C100 | T | 0.633 / 0.644 / 0.667 | 0.648 ± 0.017 |
| C100 | z-sum kappa | 0.736 / 0.704 / 0.738 | 0.726 ± 0.019 |
| C100 | Energy | 0.847 / 0.851 / 0.848 | 0.849 ± 0.002 |
| C100 | MSP | 0.830 / 0.852 / 0.843 | 0.842 ± 0.011 |

### 1C. ResNet18, 20r, α=0.5, 3 seeds (18 rows)

**How to read.** Separate backbone; do not compare AUROC levels with WRN (ResNet is not accuracy-matched). The variance structure is the object of comparison.

| OOD | score | r0 | r1 | r2 | mean ± SD |
|---|---|---:|---:|---:|---:|
| SVHN | norm | 0.637 / 0.536 / 0.492 | 0.555 ± 0.075 |
| SVHN | trJ | 0.194 / 0.173 / 0.342 | 0.237 ± 0.092 |
| SVHN | raw sum | 0.196 / 0.167 / 0.340 | 0.234 ± 0.092 |
| SVHN | z-sum raw | 0.332 / 0.221 / 0.362 | 0.305 ± 0.075 |
| SVHN | z-sum kappa | 0.763 / 0.718 / 0.598 | 0.693 ± 0.085 |
| SVHN | T | 0.385 / 0.229 / 0.371 | 0.328 ± 0.086 |
| SVHN | T+KDE | 0.363 / 0.467 / 0.432 | 0.420 ± 0.053 |
| SVHN | Energy | 0.828 / 0.833 / 0.829 | 0.830 ± 0.003 |
| SVHN | MSP | 0.813 / 0.807 / 0.798 | 0.806 ± 0.008 |
| C100 | norm | 0.650 / 0.597 / 0.651 | 0.633 ± 0.031 |
| C100 | trJ | 0.317 / 0.334 / 0.300 | 0.317 ± 0.017 |
| C100 | raw sum | 0.330 / 0.339 / 0.310 | 0.326 ± 0.015 |
| C100 | z-sum raw | 0.480 / 0.449 / 0.463 | 0.464 ± 0.016 |
| C100 | z-sum kappa | 0.713 / 0.664 / 0.722 | 0.700 ± 0.031 |
| C100 | T | 0.507 / 0.444 / 0.477 | 0.476 ± 0.032 |
| C100 | T+KDE | 0.495 / 0.495 / 0.503 | 0.498 ± 0.005 |
| C100 | Energy | 0.788 / 0.768 / 0.792 | 0.783 ± 0.013 |
| C100 | MSP | 0.776 / 0.764 / 0.772 | 0.771 ± 0.006 |

## Table 2 — FPR95 appendix

**How to read.** Same structure as Table 1, but FPR at 95% TPR (lower is better). A value near 0 means the detector almost never alarms at the 95% TPR threshold; a value near 1 means it almost always alarms. Per-seed values are kept so these degenerate regimes are visible, not hidden by a mean. 60r FPR95 is read from `results/traj_e1/E1_*_r60.json` because `convergence_trajectory.json` stores AUROC only.

### 2A. WRN-40-2, 20r, 3 seeds (54 rows)

| α | OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | SVHN | norm | 0.361 / 0.088 / 0.200 | 0.216 ± 0.137 |
| 0.5 | SVHN | trJ | 0.000 / 0.004 / 0.187 | 0.064 ± 0.107 |
| 0.5 | SVHN | raw sum | 0.001 / 0.007 / 0.170 | 0.059 ± 0.096 |
| 0.5 | SVHN | z-sum raw | 0.089 / 0.030 / 0.023 | 0.047 ± 0.036 |
| 0.5 | SVHN | z-sum kappa | 0.390 / 0.114 / 0.188 | 0.231 ± 0.143 |
| 0.5 | SVHN | T | 0.103 / 0.036 / 0.023 | 0.054 ± 0.043 |
| 0.5 | SVHN | T+KDE | 0.102 / 0.034 / 0.020 | 0.052 ± 0.044 |
| 0.5 | SVHN | Energy | 0.593 / 0.596 / 0.654 | 0.614 ± 0.034 |
| 0.5 | SVHN | MSP | 0.560 / 0.491 / 0.560 | 0.537 ± 0.040 |
| 0.5 | C100 | norm | 0.189 / 0.156 / 0.178 | 0.174 ± 0.017 |
| 0.5 | C100 | trJ | 0.006 / 0.007 / 0.009 | 0.007 ± 0.001 |
| 0.5 | C100 | raw sum | 0.022 / 0.015 / 0.013 | 0.017 ± 0.005 |
| 0.5 | C100 | z-sum raw | 0.129 / 0.122 / 0.096 | 0.116 ± 0.018 |
| 0.5 | C100 | z-sum kappa | 0.216 / 0.185 / 0.198 | 0.200 ± 0.015 |
| 0.5 | C100 | T | 0.134 / 0.128 / 0.096 | 0.119 ± 0.020 |
| 0.5 | C100 | T+KDE | 0.134 / 0.126 / 0.094 | 0.118 ± 0.021 |
| 0.5 | C100 | Energy | 0.290 / 0.287 / 0.309 | 0.295 ± 0.012 |
| 0.5 | C100 | MSP | 0.278 / 0.248 / 0.260 | 0.262 ± 0.015 |
| 0.2 | SVHN | norm | 0.002 / 0.140 / 0.000 | 0.048 ± 0.080 |
| 0.2 | SVHN | trJ | 0.014 / 0.003 / 0.003 | 0.007 ± 0.006 |
| 0.2 | SVHN | raw sum | 0.006 / 0.002 / 0.001 | 0.003 ± 0.002 |
| 0.2 | SVHN | z-sum raw | 0.002 / 0.000 / 0.000 | 0.001 ± 0.001 |
| 0.2 | SVHN | z-sum kappa | 0.000 / 0.126 / 0.009 | 0.045 ± 0.070 |
| 0.2 | SVHN | T | 0.002 / 0.000 / 0.000 | 0.001 ± 0.001 |
| 0.2 | SVHN | T+KDE | 0.002 / 0.000 / 0.000 | 0.001 ± 0.001 |
| 0.2 | SVHN | Energy | 0.416 / 0.398 / 0.604 | 0.473 ± 0.114 |
| 0.2 | SVHN | MSP | 0.369 / 0.254 / 0.621 | 0.414 ± 0.188 |
| 0.2 | C100 | norm | 0.138 / 0.122 / 0.131 | 0.130 ± 0.008 |
| 0.2 | C100 | trJ | 0.033 / 0.032 / 0.031 | 0.032 ± 0.001 |
| 0.2 | C100 | raw sum | 0.059 / 0.046 / 0.064 | 0.056 ± 0.009 |
| 0.2 | C100 | z-sum raw | 0.120 / 0.103 / 0.117 | 0.113 ± 0.009 |
| 0.2 | C100 | z-sum kappa | 0.148 / 0.143 / 0.125 | 0.139 ± 0.012 |
| 0.2 | C100 | T | 0.120 / 0.103 / 0.117 | 0.113 ± 0.009 |
| 0.2 | C100 | T+KDE | 0.120 / 0.103 / 0.114 | 0.112 ± 0.008 |
| 0.2 | C100 | Energy | 0.263 / 0.237 / 0.218 | 0.239 ± 0.023 |
| 0.2 | C100 | MSP | 0.244 / 0.187 / 0.184 | 0.205 ± 0.034 |
| 0.1 | SVHN | norm | 0.599 / 0.001 / 0.164 | 0.255 ± 0.309 |
| 0.1 | SVHN | trJ | 0.000 / 0.010 / 0.017 | 0.009 ± 0.008 |
| 0.1 | SVHN | raw sum | 0.000 / 0.009 / 0.008 | 0.006 ± 0.005 |
| 0.1 | SVHN | z-sum raw | 0.021 / 0.001 / 0.001 | 0.008 ± 0.012 |
| 0.1 | SVHN | z-sum kappa | 0.564 / 0.068 / 0.329 | 0.320 ± 0.248 |
| 0.1 | SVHN | T | 0.000 / 0.001 / 0.001 | 0.001 ± 0.001 |
| 0.1 | SVHN | T+KDE | 0.000 / 0.001 / 0.001 | 0.001 ± 0.001 |
| 0.1 | SVHN | Energy | 0.001 / 0.074 / 0.600 | 0.225 ± 0.327 |
| 0.1 | SVHN | MSP | 0.000 / 0.055 / 0.742 | 0.266 ± 0.413 |
| 0.1 | C100 | norm | 0.062 / 0.059 / 0.121 | 0.081 ± 0.035 |
| 0.1 | C100 | trJ | 0.049 / 0.063 / 0.080 | 0.064 ± 0.016 |
| 0.1 | C100 | raw sum | 0.046 / 0.073 / 0.098 | 0.072 ± 0.026 |
| 0.1 | C100 | z-sum raw | 0.072 / 0.084 / 0.118 | 0.091 ± 0.024 |
| 0.1 | C100 | z-sum kappa | 0.060 / 0.042 / 0.066 | 0.056 ± 0.012 |
| 0.1 | C100 | T | 0.064 / 0.091 / 0.118 | 0.091 ± 0.027 |
| 0.1 | C100 | T+KDE | 0.052 / 0.091 / 0.118 | 0.087 ± 0.033 |
| 0.1 | C100 | Energy | 0.080 / 0.177 / 0.155 | 0.137 ± 0.050 |
| 0.1 | C100 | MSP | 0.097 / 0.164 / 0.118 | 0.126 ± 0.034 |

### 2B. 60r checkpoint block, α=0.5, seeds 0/3/4 (10 rows)

| OOD | score | r60 s0 | r60 s3 | r60 s4 | mean ± SD |
|---|---|---:|---:|---:|---:|
| SVHN | norm | 0.019 / 0.500 / 0.849 | 0.456 ± 0.417 |
| SVHN | T | 0.022 / 0.501 / 0.776 | 0.433 ± 0.381 |
| SVHN | z-sum kappa | 0.014 / 0.323 / 0.848 | 0.395 ± 0.422 |
| SVHN | Energy | 0.563 / 0.821 / 0.827 | 0.737 ± 0.151 |
| SVHN | MSP | 0.487 / 0.749 / 0.792 | 0.676 ± 0.165 |
| C100 | norm | 0.162 / 0.156 / 0.200 | 0.173 ± 0.024 |
| C100 | T | 0.135 / 0.141 / 0.151 | 0.143 ± 0.008 |
| C100 | z-sum kappa | 0.173 / 0.170 / 0.227 | 0.190 ± 0.032 |
| C100 | Energy | 0.337 / 0.357 / 0.346 | 0.347 ± 0.010 |
| C100 | MSP | 0.290 / 0.316 / 0.312 | 0.306 ± 0.014 |

### 2C. ResNet18, 20r, α=0.5, 3 seeds (18 rows)

| OOD | score | r0 | r1 | r2 | mean ± SD |
|---|---|---:|---:|---:|---:|
| SVHN | norm | 0.101 / 0.072 / 0.012 | 0.062 ± 0.046 |
| SVHN | trJ | 0.000 / 0.000 / 0.000 | 0.000 ± 0.000 |
| SVHN | raw sum | 0.000 / 0.000 / 0.000 | 0.000 ± 0.000 |
| SVHN | z-sum raw | 0.005 / 0.001 / 0.005 | 0.004 ± 0.002 |
| SVHN | z-sum kappa | 0.223 / 0.262 / 0.018 | 0.168 ± 0.131 |
| SVHN | T | 0.003 / 0.000 / 0.004 | 0.002 ± 0.002 |
| SVHN | T+KDE | 0.003 / 0.009 / 0.004 | 0.006 ± 0.003 |
| SVHN | Energy | 0.278 / 0.309 / 0.162 | 0.249 ± 0.078 |
| SVHN | MSP | 0.184 / 0.224 / 0.159 | 0.189 ± 0.033 |
| C100 | norm | 0.155 / 0.135 / 0.152 | 0.147 ± 0.011 |
| C100 | trJ | 0.009 / 0.006 / 0.005 | 0.007 ± 0.002 |
| C100 | raw sum | 0.013 / 0.008 / 0.007 | 0.009 ± 0.003 |
| C100 | z-sum raw | 0.074 / 0.051 / 0.072 | 0.066 ± 0.013 |
| C100 | z-sum kappa | 0.163 / 0.162 / 0.192 | 0.172 ± 0.017 |
| C100 | T | 0.060 / 0.034 / 0.055 | 0.050 ± 0.014 |
| C100 | T+KDE | 0.060 / 0.041 / 0.057 | 0.053 ± 0.010 |
| C100 | Energy | 0.210 / 0.188 / 0.205 | 0.201 ± 0.012 |
| C100 | MSP | 0.198 / 0.187 / 0.192 | 0.192 ± 0.006 |

## Table 3 — Sigma with χ² uncertainty

**How to read.** σ is the sample SD over n=3 seeds. The 95% CI uses `[σ·sqrt((n−1)/χ²_0.975,2), σ·sqrt((n−1)/χ²_0.025,2)]` with χ²_0.975,2=7.3778, χ²_0.025,2=0.0506. For n=3 this is exactly **0.521·σ to 6.285·σ**. The interval is enormous: n=3 cannot pin σ down. Range is max−min of the three values; CV is σ/mean. Treat σ as an order-of-magnitude estimate, not a precise variance. Because AUROC is bounded, these σ intervals are approximations; the upper bound can exceed 1.

| α | OOD | score | mean | σ | 95% CI for σ | range | CV |
|---:|---|---|---:|---:|---|---:|---:|
| 0.5 | SVHN | norm | 0.740 | 0.1637 | [0.0853, 1.0291] | 0.3195 | 0.221 |
| 0.5 | SVHN | trJ | 0.324 | 0.1462 | [0.0761, 0.9189] | 0.2924 | 0.451 |
| 0.5 | SVHN | raw sum | 0.340 | 0.1366 | [0.0711, 0.8583] | 0.2729 | 0.402 |
| 0.5 | SVHN | z-sum raw | 0.602 | 0.0124 | [0.0065, 0.0779] | 0.0242 | 0.021 |
| 0.5 | SVHN | z-sum kappa | 0.720 | 0.1689 | [0.0879, 1.0616] | 0.3354 | 0.235 |
| 0.5 | SVHN | T | 0.707 | 0.1005 | [0.0523, 0.6314] | 0.1964 | 0.142 |
| 0.5 | SVHN | T+KDE | 0.628 | 0.1333 | [0.0694, 0.8375] | 0.2554 | 0.212 |
| 0.5 | SVHN | Energy | 0.929 | 0.0144 | [0.0075, 0.0904] | 0.0258 | 0.015 |
| 0.5 | SVHN | MSP | 0.921 | 0.0104 | [0.0054, 0.0654] | 0.0206 | 0.011 |
| 0.5 | C100 | norm | 0.680 | 0.0211 | [0.0110, 0.1327] | 0.0422 | 0.031 |
| 0.5 | C100 | trJ | 0.300 | 0.0133 | [0.0069, 0.0833] | 0.0253 | 0.044 |
| 0.5 | C100 | raw sum | 0.319 | 0.0100 | [0.0052, 0.0630] | 0.0199 | 0.031 |
| 0.5 | C100 | z-sum raw | 0.463 | 0.0010 | [0.0005, 0.0063] | 0.0020 | 0.002 |
| 0.5 | C100 | z-sum kappa | 0.722 | 0.0188 | [0.0098, 0.1181] | 0.0364 | 0.026 |
| 0.5 | C100 | T | 0.582 | 0.0264 | [0.0137, 0.1659] | 0.0520 | 0.045 |
| 0.5 | C100 | T+KDE | 0.523 | 0.0134 | [0.0070, 0.0840] | 0.0253 | 0.026 |
| 0.5 | C100 | Energy | 0.827 | 0.0105 | [0.0055, 0.0658] | 0.0197 | 0.013 |
| 0.5 | C100 | MSP | 0.821 | 0.0064 | [0.0033, 0.0400] | 0.0127 | 0.008 |
| 0.2 | SVHN | norm | 0.620 | 0.1327 | [0.0691, 0.8340] | 0.2412 | 0.214 |
| 0.2 | SVHN | trJ | 0.450 | 0.1832 | [0.0954, 1.1514] | 0.3653 | 0.407 |
| 0.2 | SVHN | raw sum | 0.453 | 0.1794 | [0.0934, 1.1274] | 0.3554 | 0.396 |
| 0.2 | SVHN | z-sum raw | 0.597 | 0.1241 | [0.0646, 0.7801] | 0.2366 | 0.208 |
| 0.2 | SVHN | z-sum kappa | 0.557 | 0.1809 | [0.0942, 1.1368] | 0.3527 | 0.325 |
| 0.2 | SVHN | T | 0.646 | 0.0907 | [0.0472, 0.5699] | 0.1780 | 0.140 |
| 0.2 | SVHN | T+KDE | 0.605 | 0.1015 | [0.0528, 0.6377] | 0.1995 | 0.168 |
| 0.2 | SVHN | Energy | 0.902 | 0.0205 | [0.0107, 0.1286] | 0.0409 | 0.023 |
| 0.2 | SVHN | MSP | 0.887 | 0.0249 | [0.0130, 0.1568] | 0.0442 | 0.028 |
| 0.2 | C100 | norm | 0.635 | 0.0268 | [0.0139, 0.1683] | 0.0519 | 0.042 |
| 0.2 | C100 | trJ | 0.391 | 0.0126 | [0.0066, 0.0795] | 0.0221 | 0.032 |
| 0.2 | C100 | raw sum | 0.408 | 0.0154 | [0.0080, 0.0970] | 0.0291 | 0.038 |
| 0.2 | C100 | z-sum raw | 0.481 | 0.0126 | [0.0066, 0.0793] | 0.0252 | 0.026 |
| 0.2 | C100 | z-sum kappa | 0.658 | 0.0210 | [0.0109, 0.1318] | 0.0365 | 0.032 |
| 0.2 | C100 | T | 0.587 | 0.0287 | [0.0149, 0.1801] | 0.0526 | 0.049 |
| 0.2 | C100 | T+KDE | 0.564 | 0.0246 | [0.0128, 0.1549] | 0.0429 | 0.044 |
| 0.2 | C100 | Energy | 0.782 | 0.0136 | [0.0071, 0.0857] | 0.0251 | 0.017 |
| 0.2 | C100 | MSP | 0.757 | 0.0235 | [0.0122, 0.1477] | 0.0466 | 0.031 |
| 0.1 | SVHN | norm | 0.743 | 0.1185 | [0.0617, 0.7447] | 0.2326 | 0.159 |
| 0.1 | SVHN | trJ | 0.261 | 0.1023 | [0.0533, 0.6432] | 0.1826 | 0.392 |
| 0.1 | SVHN | raw sum | 0.264 | 0.1000 | [0.0521, 0.6287] | 0.1800 | 0.380 |
| 0.1 | SVHN | z-sum raw | 0.577 | 0.1711 | [0.0891, 1.0750] | 0.3300 | 0.297 |
| 0.1 | SVHN | z-sum kappa | 0.742 | 0.1198 | [0.0624, 0.7527] | 0.2170 | 0.161 |
| 0.1 | SVHN | T | 0.674 | 0.1380 | [0.0719, 0.8676] | 0.2488 | 0.205 |
| 0.1 | SVHN | T+KDE | 0.583 | 0.1356 | [0.0706, 0.8522] | 0.2689 | 0.233 |
| 0.1 | SVHN | Energy | 0.668 | 0.3236 | [0.1685, 2.0337] | 0.6148 | 0.484 |
| 0.1 | SVHN | MSP | 0.684 | 0.2919 | [0.1520, 1.8346] | 0.5694 | 0.427 |
| 0.1 | C100 | norm | 0.522 | 0.0250 | [0.0130, 0.1574] | 0.0497 | 0.048 |
| 0.1 | C100 | trJ | 0.546 | 0.0154 | [0.0080, 0.0967] | 0.0278 | 0.028 |
| 0.1 | C100 | raw sum | 0.551 | 0.0154 | [0.0080, 0.0966] | 0.0296 | 0.028 |
| 0.1 | C100 | z-sum raw | 0.560 | 0.0517 | [0.0269, 0.3250] | 0.1032 | 0.092 |
| 0.1 | C100 | z-sum kappa | 0.498 | 0.0290 | [0.0151, 0.1820] | 0.0512 | 0.058 |
| 0.1 | C100 | T | 0.547 | 0.0426 | [0.0222, 0.2680] | 0.0838 | 0.078 |
| 0.1 | C100 | T+KDE | 0.523 | 0.0050 | [0.0026, 0.0315] | 0.0090 | 0.010 |
| 0.1 | C100 | Energy | 0.675 | 0.0421 | [0.0219, 0.2646] | 0.0826 | 0.062 |
| 0.1 | C100 | MSP | 0.672 | 0.0307 | [0.0160, 0.1930] | 0.0538 | 0.046 |

## Table 4 — MDD and seeds needed for Δ=0.02

**How to read.** Minimum detectable difference at 80% power and two-sided α=0.05: `MDD = (z₀.₉₇₅+z₀.₈)·σ·sqrt(2/n)`. `seeds for 0.02` is the number of runs needed to detect a 0.02 AUROC difference at that power. Values are from `measurement_rigor.json`; σ is the 3-seed sample SD. The table is the price of a small-AUROC claim, not a recommendation to run thousands of seeds.

| α | OOD | score | σ | MDD n=3 | MDD n=5 | MDD n=10 | seeds for 0.02 |
|---:|---|---|---:|---:|---:|---:|---:|
| 0.5 | SVHN | norm | 0.1637 | 0.375 | 0.290 | 0.205 | 1053 |
| 0.5 | SVHN | trJ | 0.1462 | 0.334 | 0.259 | 0.183 | 839 |
| 0.5 | SVHN | raw sum | 0.1366 | 0.312 | 0.242 | 0.171 | 732 |
| 0.5 | SVHN | z-sum raw | 0.0124 | 0.028 | 0.022 | 0.016 | 7 |
| 0.5 | SVHN | z-sum kappa | 0.1689 | 0.386 | 0.299 | 0.212 | 1120 |
| 0.5 | SVHN | T | 0.1005 | 0.230 | 0.178 | 0.126 | 397 |
| 0.5 | SVHN | T+KDE | 0.1333 | 0.305 | 0.236 | 0.167 | 697 |
| 0.5 | SVHN | Energy | 0.0144 | 0.033 | 0.025 | 0.018 | 9 |
| 0.5 | SVHN | MSP | 0.0104 | 0.024 | 0.018 | 0.013 | 5 |
| 0.5 | C100 | norm | 0.0211 | 0.048 | 0.037 | 0.026 | 18 |
| 0.5 | C100 | trJ | 0.0133 | 0.030 | 0.023 | 0.017 | 7 |
| 0.5 | C100 | raw sum | 0.0100 | 0.023 | 0.018 | 0.013 | 4 |
| 0.5 | C100 | z-sum raw | 0.0010 | 0.002 | 0.002 | 0.001 | 1 |
| 0.5 | C100 | z-sum kappa | 0.0188 | 0.043 | 0.033 | 0.024 | 14 |
| 0.5 | C100 | T | 0.0264 | 0.060 | 0.047 | 0.033 | 28 |
| 0.5 | C100 | T+KDE | 0.0134 | 0.031 | 0.024 | 0.017 | 8 |
| 0.5 | C100 | Energy | 0.0105 | 0.024 | 0.019 | 0.013 | 5 |
| 0.5 | C100 | MSP | 0.0064 | 0.015 | 0.011 | 0.008 | 2 |
| 0.2 | SVHN | norm | 0.1327 | 0.304 | 0.235 | 0.166 | 692 |
| 0.2 | SVHN | trJ | 0.1832 | 0.419 | 0.325 | 0.230 | 1318 |
| 0.2 | SVHN | raw sum | 0.1794 | 0.410 | 0.318 | 0.225 | 1263 |
| 0.2 | SVHN | z-sum raw | 0.1241 | 0.284 | 0.220 | 0.156 | 605 |
| 0.2 | SVHN | z-sum kappa | 0.1809 | 0.414 | 0.320 | 0.227 | 1284 |
| 0.2 | SVHN | T | 0.0907 | 0.207 | 0.161 | 0.114 | 323 |
| 0.2 | SVHN | T+KDE | 0.1015 | 0.232 | 0.180 | 0.127 | 405 |
| 0.2 | SVHN | Energy | 0.0205 | 0.047 | 0.036 | 0.026 | 17 |
| 0.2 | SVHN | MSP | 0.0249 | 0.057 | 0.044 | 0.031 | 25 |
| 0.2 | C100 | norm | 0.0268 | 0.061 | 0.047 | 0.034 | 29 |
| 0.2 | C100 | trJ | 0.0126 | 0.029 | 0.022 | 0.016 | 7 |
| 0.2 | C100 | raw sum | 0.0154 | 0.035 | 0.027 | 0.019 | 10 |
| 0.2 | C100 | z-sum raw | 0.0126 | 0.029 | 0.022 | 0.016 | 7 |
| 0.2 | C100 | z-sum kappa | 0.0210 | 0.048 | 0.037 | 0.026 | 18 |
| 0.2 | C100 | T | 0.0287 | 0.066 | 0.051 | 0.036 | 33 |
| 0.2 | C100 | T+KDE | 0.0246 | 0.056 | 0.044 | 0.031 | 24 |
| 0.2 | C100 | Energy | 0.0136 | 0.031 | 0.024 | 0.017 | 8 |
| 0.2 | C100 | MSP | 0.0235 | 0.054 | 0.042 | 0.029 | 22 |
| 0.1 | SVHN | norm | 0.1185 | 0.271 | 0.210 | 0.148 | 552 |
| 0.1 | SVHN | trJ | 0.1023 | 0.234 | 0.181 | 0.128 | 411 |
| 0.1 | SVHN | raw sum | 0.1000 | 0.229 | 0.177 | 0.125 | 393 |
| 0.1 | SVHN | z-sum raw | 0.1711 | 0.391 | 0.303 | 0.214 | 1149 |
| 0.1 | SVHN | z-sum kappa | 0.1198 | 0.274 | 0.212 | 0.150 | 563 |
| 0.1 | SVHN | T | 0.1380 | 0.316 | 0.245 | 0.173 | 748 |
| 0.1 | SVHN | T+KDE | 0.1356 | 0.310 | 0.240 | 0.170 | 722 |
| 0.1 | SVHN | Energy | 0.3236 | 0.740 | 0.573 | 0.405 | 4110 |
| 0.1 | SVHN | MSP | 0.2919 | 0.668 | 0.517 | 0.366 | 3345 |
| 0.1 | C100 | norm | 0.0250 | 0.057 | 0.044 | 0.031 | 25 |
| 0.1 | C100 | trJ | 0.0154 | 0.035 | 0.027 | 0.019 | 10 |
| 0.1 | C100 | raw sum | 0.0154 | 0.035 | 0.027 | 0.019 | 10 |
| 0.1 | C100 | z-sum raw | 0.0517 | 0.118 | 0.092 | 0.065 | 105 |
| 0.1 | C100 | z-sum kappa | 0.0290 | 0.066 | 0.051 | 0.036 | 33 |
| 0.1 | C100 | T | 0.0426 | 0.098 | 0.076 | 0.053 | 72 |
| 0.1 | C100 | T+KDE | 0.0050 | 0.011 | 0.009 | 0.006 | 1 |
| 0.1 | C100 | Energy | 0.0421 | 0.096 | 0.075 | 0.053 | 70 |
| 0.1 | C100 | MSP | 0.0307 | 0.070 | 0.054 | 0.038 | 38 |

## Table 5 — Literature audit (10 FL-OOD/open-set papers)

**How to read.** The core 10-paper audit from `results/literature_reproducibility.md`. `[V]` = full text read; cells marked `unverified` were not established by the audit. `main table single-number?` refers to whether the headline comparison table gives a point estimate without dispersion. `partition varied?` is the question this paper adds; most papers do not state it. The source file also lists three metadata-only papers (FedGSV, FOOD, OE-in-FL) that are excluded from this 10-row core because full text was not obtained.

| # | paper | venue/year | OOD task | seeds reported? | ± reported and over what | main table single-number? | partition varied? | notes / verification |
|---:|---|---|---|---|---|---|---|---|
| 1 | FOSTER / FedOoD | ICLR 2023 | FL OOD detection; synthetic external-class outliers | not stated [V, body] | no ± found [V, body] | yes | unverified (not in §10 audit) | Full text body via NSF-PAR; tables not machine-readable; treat dispersion as unstated. |
| 2 | FOOGD | NeurIPS 2024 | FL OOD detection + generalization; score model | 3 (different random seeds) [V] | yes, appendix Table 15; unit undefined; likely run-level std [V] | yes (main); appendix mean±std | no (probably fixed at ds21; paper silent) [V/code] | Main Table 1 has no ±; the ± is never defined. |
| 3 | FedSDWC | AAAI 2026 | Unified FL OOD detection + generalization; causal | not stated [V] | no [V] | yes | unstated [V] | No 'seed' string in PDF; no ± anywhere. |
| 4 | FOCoOp | ICML 2025 | FL prompt learning; OOD robustness; MCM score | 3 [V] | no [V] | yes | unstated; likely fixed [V] | Table 7; no ±. |
| 5 | BTFL | KDD 2025 | Test-time generalization with IND/EXD samples | not stated [V] | yes, over 5 IND/EXD test sets (not seeds) [V] | yes | unverified (not in §10 audit) | ± unit is test sets; metric is accuracy, not AUROC. |
| 6 | Gains | NeurIPS 2025 | Federated open-set domain adaptation | 3 [V] | no (mean only) [V] | yes | unstated; likely fixed [V] | Open-set adaptation, not detection; T-Acc/S-Acc/G-Acc. |
| 7 | FedCIGAR | IJCAI 2026 | Federated graph-level anomaly detection | 10 trials [V] | yes, mean±std; AUC σ 0.12–4.56 [V] | no (mean±std) | unstated; likely fixed [V] | Graph anomaly detection; 10 trials; no partition statement. |
| 8 | DIsoN / CC-DIsoN | NeurIPS 2025 | Decentralized OOD detection; medical imaging | 3 [V] | yes, mean±std; AUROC σ 0.4–6.5 [V] | no (mean±std) | N/A (decentralized sites) [V] | Medical imaging; decentralized, not a Dirichlet partition. |
| 9 | FedOpenMatch | ICLR 2026 | Open-set semi-supervised FL | 3 (0/10/100) [V] | yes, mean±SE over 3 runs [V] | no (mean±SE) | unstated [V] | ± is standard error; cannot tell whether partitions vary. |
| 10 | FedPD++ | IJCV 2026 | Federated open-set recognition (FedOSR) | no seed statement [V] | yes, ± present; unit unclear (likely clients) [V] | no | unstated [V] | Open-set AUC 82.01%; Springer PDF partial. |

## Table 6 — 2×2 measurability summary

**How to read.** Each cell is the maximum 3-seed σ over the seven geometry scores or the two logit scores at α=0.5, 20r. `ratio` is geometry/logit for that OOD distance and backbone; logit rows are the reference (ratio 1.0). `reproducible?` is a qualitative verdict, not a formal test: far geometry fails, far logit passes, near geometry is borderline, near logit passes.

| cell | WRN σ | ResNet σ | WRN ratio | ResNet ratio | reproducible? |
|---|---:|---:|---:|---:|---|
| far x geometry | 0.169 | 0.092 | 11.7× | 12.2× | not reproducible |
| far x logit | 0.014 | 0.008 | 1.0× | 1.0× | reproducible |
| near x geometry | 0.026 | 0.032 | 2.5× | 2.5× | borderline / partially reproducible |
| near x logit | 0.010 | 0.013 | 1.0× | 1.0× | reproducible |

## Source audit, missing cells, and row counts

**Numeric audit (max absolute difference).** All checks below are zero at JSON precision: `seed_variance.json` vs `E1_seed1_all.json`/`E1_seed2_all.json`/`E1_a*_20r.json`; `measurement_rigor.json` σ vs `seed_variance.json` σ; `convergence_trajectory.json` r60 AUROC vs `traj_e1/E1_*_r60.json`; ResNet mean/SD vs its own raw values. No numeric inconsistency was found.

**Missing cells (not filled):**

- Table 1/2 60r: no evaluated value for trJ / SVHN (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for trJ / C100 (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for raw sum / SVHN (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for raw sum / C100 (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for z-sum raw / SVHN (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for z-sum raw / C100 (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for T+KDE / SVHN (trajectory evaluated only 5 scores).
- Table 1/2 60r: no evaluated value for T+KDE / C100 (trajectory evaluated only 5 scores).
- Table 1/2 60r is alpha=0.5 only; no 60r trajectory exists for alpha=0.2/0.1.

**Unverified cells:**

- Table 5: partition-varied status for FOSTER and BTFL is unverified (no statement in the audited text).
- Table 5: FOOGD partition status is inferred from code (paper silent); FOCoOp/Gains/FedCIGAR are unstated/likely fixed; only DIsoN is explicitly N/A.
- Table 5: all cells marked [V] are from the audited PDF; no [A]/[?] rows are included in the 10-paper core table.

**Row counts:** Table 1 = 82 data rows (54 + 10 + 18); Table 2 = 82 (54 + 10 + 18); Table 3 = 54; Table 4 = 54; Table 5 = 10; Table 6 = 4. Total = 286 data rows.

## Table index

| table | content | data rows | source |
|---|---|---:|---|
| 1 | AUROC master variance | 82 | `seed_variance.json`, `convergence_trajectory.json`, `resnet_generality.json` |
| 2 | FPR95 appendix | 82 | same + `traj_e1/*_r60.json` |
| 3 | σ with χ² CI | 54 | `seed_variance.json` |
| 4 | MDD / seeds for 0.02 | 54 | `measurement_rigor.json` |
| 5 | literature audit | 10 | `literature_reproducibility.md` |
| 6 | 2×2 measurability | 4 | `resnet_generality.json` |