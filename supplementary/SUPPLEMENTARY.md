---
title: "Electronic Supplementary Material"
subtitle: "What Can a Federated OOD Result Tell You? A Reproducibility Audit of Out-of-Distribution Detection under Label Heterogeneity"
author: "Zhong Yusen"
date: "2026-11-30"
---

**Affiliation.** Institute of Digital Technology and Applications, Guangzhou Huashang College, Guangzhou, China. **Email.** 1035427530@qq.com

This supplement contains the full numeric tables behind the main text. It adds no experiments: every value is read from the JSON files listed under each table and is rendered by `build/make_supplementary.py`. Per-seed JSONs and the derived client matrices are shipped in `data/`; the manifest records SHA-256 checksums and the table each file serves. Model checkpoints are not included (see S8.5).

**Contents.** S1 full AUROC variance table · S2 seed SD with chi-square interval · S3 minimum detectable difference and seeds needed · S4 full FPR95 table with per-seed values · S5 client partition statistics · S6 training-budget trajectory · S7 ResNet-18 secondary statistics · S8 reproduction notes. Table tags match the section number (S5.1 is the first table of S5).

**Conventions that apply throughout.** AUROC and FPR95 are raw values with the direction used by the detector (higher score = more ID); they are not flipped. `mean ± SD` is the sample standard deviation with `ddof = 1` over three seeds. `C100` is CIFAR-100 (near-OOD); `SVHN` is far-OOD. `n/a` marks a value that does not exist in the source files; the reason is stated where it occurs and no value is interpolated.

# S1. Full AUROC variance table (20-round WideResNet-40-2, 54 cells)

The 54 cells are three Dirichlet concentrations (α = 0.5, 0.2, 0.1) × two OOD sets × nine scores. Seed *k* pairs training seed *k* with partition seed 21 + *k* (21/22/23), so initialisation, data order and the client draw change together. The seed columns are the three raw AUROC values in seed order 0/1/2. `Range` is max − min and `CV` is SD / mean, both computed from the same three values. This is the full version of main Table 5(a); the main text prints the same values rounded to three decimals without range and CV.

**Table S1.** AUROC for every 20-round WRN-40-2 cell, with per-seed values, range and coefficient of variation. *(54 rows.)*

*Source: `results/tables_final.json` → `table1_auroc.20r` (mean, SD, raw values) joined to `table3_sigma_ci` (range, CV); both are reductions of `results/seed_variance.json`.*

| α | OOD | score | mean ± SD | seed 0 | seed 1 | seed 2 | range | CV |
|:---:|:---:|:---|---:|---:|---:|---:|---:|---:|
| 0.5 | SVHN | norm | 0.740 ± 0.164 | 0.8790 | 0.7816 | 0.5595 | 0.319 | 0.221 |
| 0.5 | SVHN | trJ | 0.324 ± 0.146 | 0.1769 | 0.3268 | 0.4693 | 0.292 | 0.451 |
| 0.5 | SVHN | raw sum | 0.340 ± 0.137 | 0.2001 | 0.3457 | 0.4731 | 0.273 | 0.402 |
| 0.5 | SVHN | z-sum raw | 0.602 ± 0.012 | 0.6053 | 0.5885 | 0.6127 | 0.024 | 0.021 |
| 0.5 | SVHN | z-sum kappa | 0.720 ± 0.169 | 0.8757 | 0.7432 | 0.5403 | 0.335 | 0.235 |
| 0.5 | SVHN | T | 0.707 ± 0.100 | 0.7927 | 0.7314 | 0.5964 | 0.196 | 0.142 |
| 0.5 | SVHN | T+KDE | 0.628 ± 0.133 | 0.7342 | 0.6725 | 0.4788 | 0.255 | 0.212 |
| 0.5 | SVHN | Energy | 0.929 ± 0.014 | 0.9215 | 0.9195 | 0.9453 | 0.026 | 0.015 |
| 0.5 | SVHN | MSP | 0.921 ± 0.010 | 0.9189 | 0.9110 | 0.9316 | 0.021 | 0.011 |
| 0.5 | C100 | norm | 0.680 ± 0.021 | 0.7006 | 0.6797 | 0.6584 | 0.042 | 0.031 |
| 0.5 | C100 | trJ | 0.300 ± 0.013 | 0.2853 | 0.3106 | 0.3047 | 0.025 | 0.044 |
| 0.5 | C100 | raw sum | 0.319 ± 0.010 | 0.3101 | 0.3300 | 0.3182 | 0.020 | 0.031 |
| 0.5 | C100 | z-sum raw | 0.463 ± 0.001 | 0.4626 | 0.4618 | 0.4638 | 0.002 | 0.002 |
| 0.5 | C100 | z-sum kappa | 0.722 ± 0.019 | 0.7432 | 0.7168 | 0.7069 | 0.036 | 0.026 |
| 0.5 | C100 | T | 0.582 ± 0.026 | 0.6049 | 0.5868 | 0.5529 | 0.052 | 0.045 |
| 0.5 | C100 | T+KDE | 0.523 ± 0.013 | 0.5277 | 0.5330 | 0.5077 | 0.025 | 0.026 |
| 0.5 | C100 | Energy | 0.827 ± 0.010 | 0.8228 | 0.8191 | 0.8389 | 0.020 | 0.013 |
| 0.5 | C100 | MSP | 0.821 ± 0.006 | 0.8215 | 0.8150 | 0.8278 | 0.013 | 0.008 |
| 0.2 | SVHN | norm | 0.620 ± 0.133 | 0.5313 | 0.7726 | 0.5561 | 0.241 | 0.214 |
| 0.2 | SVHN | trJ | 0.450 ± 0.183 | 0.6407 | 0.2754 | 0.4338 | 0.365 | 0.407 |
| 0.2 | SVHN | raw sum | 0.453 ± 0.179 | 0.6449 | 0.2895 | 0.4245 | 0.355 | 0.396 |
| 0.2 | SVHN | z-sum raw | 0.597 ± 0.124 | 0.6937 | 0.6404 | 0.4571 | 0.237 | 0.208 |
| 0.2 | SVHN | z-sum kappa | 0.557 ± 0.181 | 0.4040 | 0.7567 | 0.5107 | 0.353 | 0.325 |
| 0.2 | SVHN | T | 0.646 ± 0.091 | 0.6260 | 0.7451 | 0.5671 | 0.178 | 0.140 |
| 0.2 | SVHN | T+KDE | 0.605 ± 0.101 | 0.5837 | 0.7155 | 0.5160 | 0.200 | 0.168 |
| 0.2 | SVHN | Energy | 0.902 ± 0.020 | 0.9014 | 0.8822 | 0.9231 | 0.041 | 0.023 |
| 0.2 | SVHN | MSP | 0.887 ± 0.025 | 0.8734 | 0.8713 | 0.9156 | 0.044 | 0.028 |
| 0.2 | C100 | norm | 0.635 ± 0.027 | 0.6646 | 0.6271 | 0.6128 | 0.052 | 0.042 |
| 0.2 | C100 | trJ | 0.391 ± 0.013 | 0.3840 | 0.3837 | 0.4058 | 0.022 | 0.032 |
| 0.2 | C100 | raw sum | 0.408 ± 0.015 | 0.4024 | 0.3969 | 0.4259 | 0.029 | 0.038 |
| 0.2 | C100 | z-sum raw | 0.481 ± 0.013 | 0.4939 | 0.4686 | 0.4811 | 0.025 | 0.026 |
| 0.2 | C100 | z-sum kappa | 0.658 ± 0.021 | 0.6822 | 0.6457 | 0.6461 | 0.037 | 0.032 |
| 0.2 | C100 | T | 0.587 ± 0.029 | 0.6201 | 0.5675 | 0.5741 | 0.053 | 0.049 |
| 0.2 | C100 | T+KDE | 0.564 ± 0.025 | 0.5927 | 0.5502 | 0.5498 | 0.043 | 0.044 |
| 0.2 | C100 | Energy | 0.782 ± 0.014 | 0.7976 | 0.7758 | 0.7725 | 0.025 | 0.017 |
| 0.2 | C100 | MSP | 0.757 ± 0.024 | 0.7821 | 0.7535 | 0.7355 | 0.047 | 0.031 |
| 0.1 | SVHN | norm | 0.743 ± 0.118 | 0.8727 | 0.6400 | 0.7172 | 0.233 | 0.159 |
| 0.1 | SVHN | trJ | 0.261 ± 0.102 | 0.1431 | 0.3144 | 0.3257 | 0.183 | 0.392 |
| 0.1 | SVHN | raw sum | 0.264 ± 0.100 | 0.1483 | 0.3139 | 0.3284 | 0.180 | 0.380 |
| 0.1 | SVHN | z-sum raw | 0.577 ± 0.171 | 0.7157 | 0.3857 | 0.6290 | 0.330 | 0.297 |
| 0.1 | SVHN | z-sum kappa | 0.742 ± 0.120 | 0.8801 | 0.6630 | 0.6838 | 0.217 | 0.161 |
| 0.1 | SVHN | T | 0.674 ± 0.138 | 0.7435 | 0.5155 | 0.7643 | 0.249 | 0.205 |
| 0.1 | SVHN | T+KDE | 0.583 ± 0.136 | 0.6031 | 0.4380 | 0.7069 | 0.269 | 0.233 |
| 0.1 | SVHN | Energy | 0.668 ± 0.324 | 0.3025 | 0.7850 | 0.9173 | 0.615 | 0.484 |
| 0.1 | SVHN | MSP | 0.684 ± 0.292 | 0.3616 | 0.7580 | 0.9309 | 0.569 | 0.427 |
| 0.1 | C100 | norm | 0.522 ± 0.025 | 0.5252 | 0.4950 | 0.5447 | 0.050 | 0.048 |
| 0.1 | C100 | trJ | 0.546 ± 0.015 | 0.5640 | 0.5387 | 0.5362 | 0.028 | 0.028 |
| 0.1 | C100 | raw sum | 0.551 ± 0.015 | 0.5678 | 0.5382 | 0.5457 | 0.030 | 0.028 |
| 0.1 | C100 | z-sum raw | 0.560 ± 0.052 | 0.6095 | 0.5063 | 0.5637 | 0.103 | 0.092 |
| 0.1 | C100 | z-sum kappa | 0.498 ± 0.029 | 0.4802 | 0.4824 | 0.5314 | 0.051 | 0.058 |
| 0.1 | C100 | T | 0.547 ± 0.043 | 0.5844 | 0.5006 | 0.5565 | 0.084 | 0.078 |
| 0.1 | C100 | T+KDE | 0.523 ± 0.005 | 0.5205 | 0.5199 | 0.5289 | 0.009 | 0.010 |
| 0.1 | C100 | Energy | 0.675 ± 0.042 | 0.6288 | 0.6842 | 0.7114 | 0.083 | 0.062 |
| 0.1 | C100 | MSP | 0.672 ± 0.031 | 0.6362 | 0.6888 | 0.6900 | 0.054 | 0.046 |

# S2. Seed standard deviation with its chi-square interval (54 cells)

The interval is for the standard deviation σ, not for the mean AUROC. With n = 3 (df = 2), the exact 95% chi-square interval is [σ√(2/χ²₀.₉₇₅,₂), σ√(2/χ²₀.₀₂₅,₂)] = [0.521σ, 6.285σ]. The interval is wide because two degrees of freedom carry little information about a variance, and its upper bound can exceed 1 even though AUROC is bounded; it is a usable warning, not a calibrated confidence interval for AUROC. `CV` is σ / mean. This is the full version of main Table 7 (which prints the nine α = 0.5, SVHN cells).

**Table S2.** Three-seed SD σ with its 95% chi-square interval, range and CV for every 20-round WRN-40-2 cell. *(54 rows.)*

*Source: `results/tables_final.json` → `table3_sigma_ci`, reduced from `results/seed_variance.json`; χ² quantiles are recorded in `tables_final.json.meta.chi2`.*

| α | OOD | score | n | mean | σ | 95% interval for σ | range | CV |
|:---:|:---:|:---|---:|---:|---:|:---:|---:|---:|
| 0.5 | SVHN | norm | 3 | 0.740 | 0.164 | [0.085, 1.029] | 0.319 | 0.221 |
| 0.5 | SVHN | trJ | 3 | 0.324 | 0.146 | [0.076, 0.919] | 0.292 | 0.451 |
| 0.5 | SVHN | raw sum | 3 | 0.340 | 0.137 | [0.071, 0.858] | 0.273 | 0.402 |
| 0.5 | SVHN | z-sum raw | 3 | 0.602 | 0.012 | [0.006, 0.078] | 0.024 | 0.021 |
| 0.5 | SVHN | z-sum kappa | 3 | 0.720 | 0.169 | [0.088, 1.062] | 0.335 | 0.235 |
| 0.5 | SVHN | T | 3 | 0.707 | 0.100 | [0.052, 0.631] | 0.196 | 0.142 |
| 0.5 | SVHN | T+KDE | 3 | 0.628 | 0.133 | [0.069, 0.838] | 0.255 | 0.212 |
| 0.5 | SVHN | Energy | 3 | 0.929 | 0.014 | [0.007, 0.090] | 0.026 | 0.015 |
| 0.5 | SVHN | MSP | 3 | 0.921 | 0.010 | [0.005, 0.065] | 0.021 | 0.011 |
| 0.5 | C100 | norm | 3 | 0.680 | 0.021 | [0.011, 0.133] | 0.042 | 0.031 |
| 0.5 | C100 | trJ | 3 | 0.300 | 0.013 | [0.007, 0.083] | 0.025 | 0.044 |
| 0.5 | C100 | raw sum | 3 | 0.319 | 0.010 | [0.005, 0.063] | 0.020 | 0.031 |
| 0.5 | C100 | z-sum raw | 3 | 0.463 | 0.001 | [0.001, 0.006] | 0.002 | 0.002 |
| 0.5 | C100 | z-sum kappa | 3 | 0.722 | 0.019 | [0.010, 0.118] | 0.036 | 0.026 |
| 0.5 | C100 | T | 3 | 0.582 | 0.026 | [0.014, 0.166] | 0.052 | 0.045 |
| 0.5 | C100 | T+KDE | 3 | 0.523 | 0.013 | [0.007, 0.084] | 0.025 | 0.026 |
| 0.5 | C100 | Energy | 3 | 0.827 | 0.010 | [0.005, 0.066] | 0.020 | 0.013 |
| 0.5 | C100 | MSP | 3 | 0.821 | 0.006 | [0.003, 0.040] | 0.013 | 0.008 |
| 0.2 | SVHN | norm | 3 | 0.620 | 0.133 | [0.069, 0.834] | 0.241 | 0.214 |
| 0.2 | SVHN | trJ | 3 | 0.450 | 0.183 | [0.095, 1.151] | 0.365 | 0.407 |
| 0.2 | SVHN | raw sum | 3 | 0.453 | 0.179 | [0.093, 1.127] | 0.355 | 0.396 |
| 0.2 | SVHN | z-sum raw | 3 | 0.597 | 0.124 | [0.065, 0.780] | 0.237 | 0.208 |
| 0.2 | SVHN | z-sum kappa | 3 | 0.557 | 0.181 | [0.094, 1.137] | 0.353 | 0.325 |
| 0.2 | SVHN | T | 3 | 0.646 | 0.091 | [0.047, 0.570] | 0.178 | 0.140 |
| 0.2 | SVHN | T+KDE | 3 | 0.605 | 0.101 | [0.053, 0.638] | 0.200 | 0.168 |
| 0.2 | SVHN | Energy | 3 | 0.902 | 0.020 | [0.011, 0.129] | 0.041 | 0.023 |
| 0.2 | SVHN | MSP | 3 | 0.887 | 0.025 | [0.013, 0.157] | 0.044 | 0.028 |
| 0.2 | C100 | norm | 3 | 0.635 | 0.027 | [0.014, 0.168] | 0.052 | 0.042 |
| 0.2 | C100 | trJ | 3 | 0.391 | 0.013 | [0.007, 0.079] | 0.022 | 0.032 |
| 0.2 | C100 | raw sum | 3 | 0.408 | 0.015 | [0.008, 0.097] | 0.029 | 0.038 |
| 0.2 | C100 | z-sum raw | 3 | 0.481 | 0.013 | [0.007, 0.079] | 0.025 | 0.026 |
| 0.2 | C100 | z-sum kappa | 3 | 0.658 | 0.021 | [0.011, 0.132] | 0.037 | 0.032 |
| 0.2 | C100 | T | 3 | 0.587 | 0.029 | [0.015, 0.180] | 0.053 | 0.049 |
| 0.2 | C100 | T+KDE | 3 | 0.564 | 0.025 | [0.013, 0.155] | 0.043 | 0.044 |
| 0.2 | C100 | Energy | 3 | 0.782 | 0.014 | [0.007, 0.086] | 0.025 | 0.017 |
| 0.2 | C100 | MSP | 3 | 0.757 | 0.024 | [0.012, 0.148] | 0.047 | 0.031 |
| 0.1 | SVHN | norm | 3 | 0.743 | 0.118 | [0.062, 0.745] | 0.233 | 0.159 |
| 0.1 | SVHN | trJ | 3 | 0.261 | 0.102 | [0.053, 0.643] | 0.183 | 0.392 |
| 0.1 | SVHN | raw sum | 3 | 0.264 | 0.100 | [0.052, 0.629] | 0.180 | 0.380 |
| 0.1 | SVHN | z-sum raw | 3 | 0.577 | 0.171 | [0.089, 1.075] | 0.330 | 0.297 |
| 0.1 | SVHN | z-sum kappa | 3 | 0.742 | 0.120 | [0.062, 0.753] | 0.217 | 0.161 |
| 0.1 | SVHN | T | 3 | 0.674 | 0.138 | [0.072, 0.868] | 0.249 | 0.205 |
| 0.1 | SVHN | T+KDE | 3 | 0.583 | 0.136 | [0.071, 0.852] | 0.269 | 0.233 |
| 0.1 | SVHN | Energy | 3 | 0.668 | 0.324 | [0.168, 2.034] | 0.615 | 0.484 |
| 0.1 | SVHN | MSP | 3 | 0.684 | 0.292 | [0.152, 1.835] | 0.569 | 0.427 |
| 0.1 | C100 | norm | 3 | 0.522 | 0.025 | [0.013, 0.157] | 0.050 | 0.048 |
| 0.1 | C100 | trJ | 3 | 0.546 | 0.015 | [0.008, 0.097] | 0.028 | 0.028 |
| 0.1 | C100 | raw sum | 3 | 0.551 | 0.015 | [0.008, 0.097] | 0.030 | 0.028 |
| 0.1 | C100 | z-sum raw | 3 | 0.560 | 0.052 | [0.027, 0.325] | 0.103 | 0.092 |
| 0.1 | C100 | z-sum kappa | 3 | 0.498 | 0.029 | [0.015, 0.182] | 0.051 | 0.058 |
| 0.1 | C100 | T | 3 | 0.547 | 0.043 | [0.022, 0.268] | 0.084 | 0.078 |
| 0.1 | C100 | T+KDE | 3 | 0.523 | 0.005 | [0.003, 0.031] | 0.009 | 0.010 |
| 0.1 | C100 | Energy | 3 | 0.675 | 0.042 | [0.022, 0.265] | 0.083 | 0.062 |
| 0.1 | C100 | MSP | 3 | 0.672 | 0.031 | [0.016, 0.193] | 0.054 | 0.046 |

8 of the 54 upper bounds exceed 1 (largest: α = 0.1, SVHN, Energy, 2.034). This is expected for a variance interval with df = 2 and is not a data error. No cell is `n/a`: all three seeds exist for every cell.

# S3. Minimum detectable difference and seeds needed (54 cells)

MDD is the two-sample minimum detectable difference at two-sided α = 0.05 and 80% power, treating σ as known: MDD(n) = (z₀.₉₇₅ + z₀.₈) · σ · √(2/n) = 2.802 · σ · √(2/n), where n is the number of seeds **per group**. `Seeds for 0.02` is n = ⌈2 · (2.802σ / 0.02)²⌉ per group. Because n scales with σ², a far-OOD geometry score with σ ≈ 0.17 needs three orders of magnitude more seeds than a logit score with σ ≈ 0.01. A value of 1 means the arithmetic threshold is already met with one seed per group; it is a lower bound, not a recommended design. This is the full version of main Table 8 (which prints nine α = 0.5, SVHN cells).

**Table S3.** MDD at n = 3, 5 and 10 seeds per group, and the seeds needed to detect Δ = 0.02 AUROC, for every 20-round WRN-40-2 cell. *(54 rows.)*

*Source: `results/tables_final.json` → `table4_mdd`, reduced from `results/measurement_rigor.json`; σ is the three-seed sample SD from `results/seed_variance.json`.*

| α | OOD | score | σ | MDD n = 3 | MDD n = 5 | MDD n = 10 | seeds for 0.02 (per group) |
|:---:|:---:|:---|---:|---:|---:|---:|---:|
| 0.5 | SVHN | norm | 0.164 | 0.375 | 0.290 | 0.205 | 1053 |
| 0.5 | SVHN | trJ | 0.146 | 0.334 | 0.259 | 0.183 | 839 |
| 0.5 | SVHN | raw sum | 0.137 | 0.312 | 0.242 | 0.171 | 732 |
| 0.5 | SVHN | z-sum raw | 0.012 | 0.028 | 0.022 | 0.016 | 7 |
| 0.5 | SVHN | z-sum kappa | 0.169 | 0.386 | 0.299 | 0.212 | 1120 |
| 0.5 | SVHN | T | 0.100 | 0.230 | 0.178 | 0.126 | 397 |
| 0.5 | SVHN | T+KDE | 0.133 | 0.305 | 0.236 | 0.167 | 697 |
| 0.5 | SVHN | Energy | 0.014 | 0.033 | 0.025 | 0.018 | 9 |
| 0.5 | SVHN | MSP | 0.010 | 0.024 | 0.018 | 0.013 | 5 |
| 0.5 | C100 | norm | 0.021 | 0.048 | 0.037 | 0.026 | 18 |
| 0.5 | C100 | trJ | 0.013 | 0.030 | 0.023 | 0.017 | 7 |
| 0.5 | C100 | raw sum | 0.010 | 0.023 | 0.018 | 0.013 | 4 |
| 0.5 | C100 | z-sum raw | 0.001 | 0.002 | 0.002 | 0.001 | 1 |
| 0.5 | C100 | z-sum kappa | 0.019 | 0.043 | 0.033 | 0.024 | 14 |
| 0.5 | C100 | T | 0.026 | 0.060 | 0.047 | 0.033 | 28 |
| 0.5 | C100 | T+KDE | 0.013 | 0.031 | 0.024 | 0.017 | 8 |
| 0.5 | C100 | Energy | 0.010 | 0.024 | 0.019 | 0.013 | 5 |
| 0.5 | C100 | MSP | 0.006 | 0.015 | 0.011 | 0.008 | 2 |
| 0.2 | SVHN | norm | 0.133 | 0.304 | 0.235 | 0.166 | 692 |
| 0.2 | SVHN | trJ | 0.183 | 0.419 | 0.325 | 0.230 | 1318 |
| 0.2 | SVHN | raw sum | 0.179 | 0.410 | 0.318 | 0.225 | 1263 |
| 0.2 | SVHN | z-sum raw | 0.124 | 0.284 | 0.220 | 0.156 | 605 |
| 0.2 | SVHN | z-sum kappa | 0.181 | 0.414 | 0.320 | 0.227 | 1284 |
| 0.2 | SVHN | T | 0.091 | 0.207 | 0.161 | 0.114 | 323 |
| 0.2 | SVHN | T+KDE | 0.101 | 0.232 | 0.180 | 0.127 | 405 |
| 0.2 | SVHN | Energy | 0.020 | 0.047 | 0.036 | 0.026 | 17 |
| 0.2 | SVHN | MSP | 0.025 | 0.057 | 0.044 | 0.031 | 25 |
| 0.2 | C100 | norm | 0.027 | 0.061 | 0.047 | 0.034 | 29 |
| 0.2 | C100 | trJ | 0.013 | 0.029 | 0.022 | 0.016 | 7 |
| 0.2 | C100 | raw sum | 0.015 | 0.035 | 0.027 | 0.019 | 10 |
| 0.2 | C100 | z-sum raw | 0.013 | 0.029 | 0.022 | 0.016 | 7 |
| 0.2 | C100 | z-sum kappa | 0.021 | 0.048 | 0.037 | 0.026 | 18 |
| 0.2 | C100 | T | 0.029 | 0.066 | 0.051 | 0.036 | 33 |
| 0.2 | C100 | T+KDE | 0.025 | 0.056 | 0.044 | 0.031 | 24 |
| 0.2 | C100 | Energy | 0.014 | 0.031 | 0.024 | 0.017 | 8 |
| 0.2 | C100 | MSP | 0.024 | 0.054 | 0.042 | 0.029 | 22 |
| 0.1 | SVHN | norm | 0.118 | 0.271 | 0.210 | 0.148 | 552 |
| 0.1 | SVHN | trJ | 0.102 | 0.234 | 0.181 | 0.128 | 411 |
| 0.1 | SVHN | raw sum | 0.100 | 0.229 | 0.177 | 0.125 | 393 |
| 0.1 | SVHN | z-sum raw | 0.171 | 0.391 | 0.303 | 0.214 | 1149 |
| 0.1 | SVHN | z-sum kappa | 0.120 | 0.274 | 0.212 | 0.150 | 563 |
| 0.1 | SVHN | T | 0.138 | 0.316 | 0.245 | 0.173 | 748 |
| 0.1 | SVHN | T+KDE | 0.136 | 0.310 | 0.240 | 0.170 | 722 |
| 0.1 | SVHN | Energy | 0.324 | 0.740 | 0.573 | 0.405 | 4110 |
| 0.1 | SVHN | MSP | 0.292 | 0.668 | 0.517 | 0.366 | 3345 |
| 0.1 | C100 | norm | 0.025 | 0.057 | 0.044 | 0.031 | 25 |
| 0.1 | C100 | trJ | 0.015 | 0.035 | 0.027 | 0.019 | 10 |
| 0.1 | C100 | raw sum | 0.015 | 0.035 | 0.027 | 0.019 | 10 |
| 0.1 | C100 | z-sum raw | 0.052 | 0.118 | 0.092 | 0.065 | 105 |
| 0.1 | C100 | z-sum kappa | 0.029 | 0.066 | 0.051 | 0.036 | 33 |
| 0.1 | C100 | T | 0.043 | 0.098 | 0.076 | 0.053 | 72 |
| 0.1 | C100 | T+KDE | 0.005 | 0.011 | 0.009 | 0.006 | 1 |
| 0.1 | C100 | Energy | 0.042 | 0.096 | 0.075 | 0.053 | 70 |
| 0.1 | C100 | MSP | 0.031 | 0.070 | 0.054 | 0.038 | 38 |

Example: α = 0.5, SVHN, norm has σ = 0.164, MDD = 0.375 at n = 3 and needs 1053 seeds per group for 0.02; α = 0.5, SVHN, Energy has σ = 0.014, MDD = 0.033 and needs 9. These are the two ends of the main-text argument.

# S4. Full FPR95 table with per-seed values (82 cells)

FPR95 is the fraction of OOD images that fall above the 95th percentile of the ID score; lower is better. The per-seed columns are essential because the mean hides bimodality: a value near 0 means the detector almost never alarms on OOD (it ranks OOD as ID), a value near 1 means it almost always alarms, and both look like a middling mean. The clearest case is α = 0.1, SVHN, Energy, whose three seeds are 0.0014, 0.0736 and 0.6004. The 82 cells are 54 (20-round WRN, seeds 0/1/2) + 10 (round-60 WRN, seed 0 at r60, seeds 3 and 4) + 18 (ResNet-18, seeds 0/1/2). The 60-round block evaluates five scores only; the four missing scores (eight score-by-OOD cells) were never evaluated and therefore have no row here — they are not shown as `n/a` (see S8.6 and the main text note after Section 4.5).

**Table S4.** FPR95 at 95% TPR for all 82 evaluated cells, with per-seed values, so that never-alarm and always-alarm modes are visible. *(82 rows.)*

*Source: `results/tables_final.json` → `table2_fpr95` (`20r`, `60r`, `resnet`), reduced from `results/seed_variance.json`, `results/traj_e1/E1_{s0_100r,s3,s4}_r60.json` and `results/resnet_generality.json`.*

| block | α | OOD | score | seeds | s₁ | s₂ | s₃ | mean ± SD |
|:---|:---:|:---:|:---|:---:|---:|---:|---:|---:|
| 20r | 0.5 | SVHN | norm | 0/1/2 | 0.3609 | 0.0882 | 0.1996 | 0.216 ± 0.137 |
| 20r | 0.5 | SVHN | trJ | 0/1/2 | 0.0002 | 0.0040 | 0.1868 | 0.064 ± 0.107 |
| 20r | 0.5 | SVHN | raw sum | 0/1/2 | 0.0005 | 0.0069 | 0.1704 | 0.059 ± 0.096 |
| 20r | 0.5 | SVHN | z-sum raw | 0/1/2 | 0.0890 | 0.0303 | 0.0227 | 0.047 ± 0.036 |
| 20r | 0.5 | SVHN | z-sum kappa | 0/1/2 | 0.3903 | 0.1143 | 0.1885 | 0.231 ± 0.143 |
| 20r | 0.5 | SVHN | T | 0/1/2 | 0.1028 | 0.0360 | 0.0232 | 0.054 ± 0.043 |
| 20r | 0.5 | SVHN | T+KDE | 0/1/2 | 0.1023 | 0.0343 | 0.0203 | 0.052 ± 0.044 |
| 20r | 0.5 | SVHN | Energy | 0/1/2 | 0.5929 | 0.5962 | 0.6536 | 0.614 ± 0.034 |
| 20r | 0.5 | SVHN | MSP | 0/1/2 | 0.5603 | 0.4906 | 0.5604 | 0.537 ± 0.040 |
| 20r | 0.5 | C100 | norm | 0/1/2 | 0.1888 | 0.1557 | 0.1779 | 0.174 ± 0.017 |
| 20r | 0.5 | C100 | trJ | 0/1/2 | 0.0061 | 0.0072 | 0.0089 | 0.007 ± 0.001 |
| 20r | 0.5 | C100 | raw sum | 0/1/2 | 0.0225 | 0.0154 | 0.0125 | 0.017 ± 0.005 |
| 20r | 0.5 | C100 | z-sum raw | 0/1/2 | 0.1292 | 0.1225 | 0.0959 | 0.116 ± 0.018 |
| 20r | 0.5 | C100 | z-sum kappa | 0/1/2 | 0.2156 | 0.1848 | 0.1981 | 0.200 ± 0.015 |
| 20r | 0.5 | C100 | T | 0/1/2 | 0.1339 | 0.1275 | 0.0963 | 0.119 ± 0.020 |
| 20r | 0.5 | C100 | T+KDE | 0/1/2 | 0.1336 | 0.1256 | 0.0939 | 0.118 ± 0.021 |
| 20r | 0.5 | C100 | Energy | 0/1/2 | 0.2897 | 0.2874 | 0.3094 | 0.295 ± 0.012 |
| 20r | 0.5 | C100 | MSP | 0/1/2 | 0.2779 | 0.2481 | 0.2601 | 0.262 ± 0.015 |
| 20r | 0.2 | SVHN | norm | 0/1/2 | 0.0017 | 0.1404 | 0.0005 | 0.048 ± 0.080 |
| 20r | 0.2 | SVHN | trJ | 0/1/2 | 0.0143 | 0.0030 | 0.0033 | 0.007 ± 0.006 |
| 20r | 0.2 | SVHN | raw sum | 0/1/2 | 0.0056 | 0.0024 | 0.0013 | 0.003 ± 0.002 |
| 20r | 0.2 | SVHN | z-sum raw | 0/1/2 | 0.0018 | 0.0000 | 0.0003 | 0.001 ± 0.001 |
| 20r | 0.2 | SVHN | z-sum kappa | 0/1/2 | 0.0005 | 0.1265 | 0.0091 | 0.045 ± 0.070 |
| 20r | 0.2 | SVHN | T | 0/1/2 | 0.0018 | 0.0000 | 0.0003 | 0.001 ± 0.001 |
| 20r | 0.2 | SVHN | T+KDE | 0/1/2 | 0.0017 | 0.0000 | 0.0004 | 0.001 ± 0.001 |
| 20r | 0.2 | SVHN | Energy | 0/1/2 | 0.4161 | 0.3982 | 0.6041 | 0.473 ± 0.114 |
| 20r | 0.2 | SVHN | MSP | 0/1/2 | 0.3686 | 0.2537 | 0.6209 | 0.414 ± 0.188 |
| 20r | 0.2 | C100 | norm | 0/1/2 | 0.1378 | 0.1223 | 0.1308 | 0.130 ± 0.008 |
| 20r | 0.2 | C100 | trJ | 0/1/2 | 0.0329 | 0.0322 | 0.0310 | 0.032 ± 0.001 |
| 20r | 0.2 | C100 | raw sum | 0/1/2 | 0.0587 | 0.0464 | 0.0644 | 0.056 ± 0.009 |
| 20r | 0.2 | C100 | z-sum raw | 0/1/2 | 0.1205 | 0.1027 | 0.1169 | 0.113 ± 0.009 |
| 20r | 0.2 | C100 | z-sum kappa | 0/1/2 | 0.1484 | 0.1432 | 0.1248 | 0.139 ± 0.012 |
| 20r | 0.2 | C100 | T | 0/1/2 | 0.1199 | 0.1035 | 0.1166 | 0.113 ± 0.009 |
| 20r | 0.2 | C100 | T+KDE | 0/1/2 | 0.1200 | 0.1035 | 0.1136 | 0.112 ± 0.008 |
| 20r | 0.2 | C100 | Energy | 0/1/2 | 0.2632 | 0.2372 | 0.2181 | 0.239 ± 0.023 |
| 20r | 0.2 | C100 | MSP | 0/1/2 | 0.2441 | 0.1872 | 0.1837 | 0.205 ± 0.034 |
| 20r | 0.1 | SVHN | norm | 0/1/2 | 0.5993 | 0.0010 | 0.1643 | 0.255 ± 0.309 |
| 20r | 0.1 | SVHN | trJ | 0/1/2 | 0.0002 | 0.0098 | 0.0171 | 0.009 ± 0.008 |
| 20r | 0.1 | SVHN | raw sum | 0/1/2 | 0.0001 | 0.0088 | 0.0081 | 0.006 ± 0.005 |
| 20r | 0.1 | SVHN | z-sum raw | 0/1/2 | 0.0212 | 0.0010 | 0.0013 | 0.008 ± 0.012 |
| 20r | 0.1 | SVHN | z-sum kappa | 0/1/2 | 0.5640 | 0.0677 | 0.3291 | 0.320 ± 0.248 |
| 20r | 0.1 | SVHN | T | 0/1/2 | 0.0002 | 0.0010 | 0.0014 | 0.001 ± 0.001 |
| 20r | 0.1 | SVHN | T+KDE | 0/1/2 | 0.0002 | 0.0011 | 0.0014 | 0.001 ± 0.001 |
| 20r | 0.1 | SVHN | Energy | 0/1/2 | 0.0014 | 0.0736 | 0.6004 | 0.225 ± 0.327 |
| 20r | 0.1 | SVHN | MSP | 0/1/2 | 0.0002 | 0.0552 | 0.7419 | 0.266 ± 0.413 |
| 20r | 0.1 | C100 | norm | 0/1/2 | 0.0620 | 0.0588 | 0.1212 | 0.081 ± 0.035 |
| 20r | 0.1 | C100 | trJ | 0/1/2 | 0.0487 | 0.0630 | 0.0804 | 0.064 ± 0.016 |
| 20r | 0.1 | C100 | raw sum | 0/1/2 | 0.0458 | 0.0727 | 0.0977 | 0.072 ± 0.026 |
| 20r | 0.1 | C100 | z-sum raw | 0/1/2 | 0.0716 | 0.0836 | 0.1182 | 0.091 ± 0.024 |
| 20r | 0.1 | C100 | z-sum kappa | 0/1/2 | 0.0598 | 0.0420 | 0.0656 | 0.056 ± 0.012 |
| 20r | 0.1 | C100 | T | 0/1/2 | 0.0644 | 0.0915 | 0.1176 | 0.091 ± 0.027 |
| 20r | 0.1 | C100 | T+KDE | 0/1/2 | 0.0524 | 0.0914 | 0.1182 | 0.087 ± 0.033 |
| 20r | 0.1 | C100 | Energy | 0/1/2 | 0.0804 | 0.1766 | 0.1548 | 0.137 ± 0.050 |
| 20r | 0.1 | C100 | MSP | 0/1/2 | 0.0970 | 0.1637 | 0.1180 | 0.126 ± 0.034 |
| 60r | 0.5 | SVHN | norm | 0@r60/3/4 | 0.0192 | 0.5003 | 0.8495 | 0.456 ± 0.417 |
| 60r | 0.5 | SVHN | T | 0@r60/3/4 | 0.0220 | 0.5013 | 0.7757 | 0.433 ± 0.381 |
| 60r | 0.5 | SVHN | z-sum kappa | 0@r60/3/4 | 0.0140 | 0.3230 | 0.8479 | 0.395 ± 0.422 |
| 60r | 0.5 | SVHN | Energy | 0@r60/3/4 | 0.5628 | 0.8214 | 0.8269 | 0.737 ± 0.151 |
| 60r | 0.5 | SVHN | MSP | 0@r60/3/4 | 0.4869 | 0.7492 | 0.7919 | 0.676 ± 0.165 |
| 60r | 0.5 | C100 | norm | 0@r60/3/4 | 0.1622 | 0.1557 | 0.2003 | 0.173 ± 0.024 |
| 60r | 0.5 | C100 | T | 0@r60/3/4 | 0.1350 | 0.1415 | 0.1515 | 0.143 ± 0.008 |
| 60r | 0.5 | C100 | z-sum kappa | 0@r60/3/4 | 0.1733 | 0.1704 | 0.2267 | 0.190 ± 0.032 |
| 60r | 0.5 | C100 | Energy | 0@r60/3/4 | 0.3368 | 0.3575 | 0.3458 | 0.347 ± 0.010 |
| 60r | 0.5 | C100 | MSP | 0@r60/3/4 | 0.2905 | 0.3164 | 0.3117 | 0.306 ± 0.014 |
| ResNet-18 | 0.5 | SVHN | norm | 0/1/2 | 0.1013 | 0.0718 | 0.0116 | 0.062 ± 0.046 |
| ResNet-18 | 0.5 | SVHN | trJ | 0/1/2 | 0.0004 | 0.0001 | 0.0005 | 0.000 ± 0.000 |
| ResNet-18 | 0.5 | SVHN | raw sum | 0/1/2 | 0.0004 | 0.0001 | 0.0005 | 0.000 ± 0.000 |
| ResNet-18 | 0.5 | SVHN | z-sum raw | 0/1/2 | 0.0053 | 0.0009 | 0.0051 | 0.004 ± 0.002 |
| ResNet-18 | 0.5 | SVHN | z-sum kappa | 0/1/2 | 0.2230 | 0.2621 | 0.0178 | 0.168 ± 0.131 |
| ResNet-18 | 0.5 | SVHN | T | 0/1/2 | 0.0027 | 0.0004 | 0.0035 | 0.002 ± 0.002 |
| ResNet-18 | 0.5 | SVHN | T+KDE | 0/1/2 | 0.0030 | 0.0093 | 0.0043 | 0.006 ± 0.003 |
| ResNet-18 | 0.5 | SVHN | Energy | 0/1/2 | 0.2779 | 0.3087 | 0.1616 | 0.249 ± 0.078 |
| ResNet-18 | 0.5 | SVHN | MSP | 0/1/2 | 0.1843 | 0.2238 | 0.1592 | 0.189 ± 0.033 |
| ResNet-18 | 0.5 | C100 | norm | 0/1/2 | 0.1550 | 0.1348 | 0.1525 | 0.147 ± 0.011 |
| ResNet-18 | 0.5 | C100 | trJ | 0/1/2 | 0.0085 | 0.0064 | 0.0051 | 0.007 ± 0.002 |
| ResNet-18 | 0.5 | C100 | raw sum | 0/1/2 | 0.0128 | 0.0076 | 0.0068 | 0.009 ± 0.003 |
| ResNet-18 | 0.5 | C100 | z-sum raw | 0/1/2 | 0.0740 | 0.0507 | 0.0722 | 0.066 ± 0.013 |
| ResNet-18 | 0.5 | C100 | z-sum kappa | 0/1/2 | 0.1627 | 0.1623 | 0.1916 | 0.172 ± 0.017 |
| ResNet-18 | 0.5 | C100 | T | 0/1/2 | 0.0598 | 0.0339 | 0.0551 | 0.050 ± 0.014 |
| ResNet-18 | 0.5 | C100 | T+KDE | 0/1/2 | 0.0601 | 0.0410 | 0.0571 | 0.053 ± 0.010 |
| ResNet-18 | 0.5 | C100 | Energy | 0/1/2 | 0.2103 | 0.1875 | 0.2053 | 0.201 ± 0.012 |
| ResNet-18 | 0.5 | C100 | MSP | 0/1/2 | 0.1978 | 0.1867 | 0.1916 | 0.192 ± 0.006 |

The seed columns follow the `seeds` column: `0/1/2` means training seeds 0, 1, 2; `0@r60/3/4` means the 100-round run read at round 60, then the two 60-round runs. The block column is part of the row, not a separate table, so the 82-row count is exact.

# S5. Client partition statistics

The partition is drawn once per concentration with `numpy.random.default_rng(21)` and `dirichlet(alpha * ones(10), size=10)` over the ten classes, transposed to clients and normalised; assignment uses floor(proportion × 50,000) per class, so 38–50 of the 50,000 training images are left unassigned (the exact remainder is in the CSV). Entropy and both KL terms are in nats. TV is ½ Σ|c p_ic − p_jc| and JSD is the Jensen–Shannon divergence in nats. CIFAR-10 is exactly balanced (5,000 per class), so the global class distribution is uniform and **KL-to-global equals KL-to-uniform** numerically; both are printed to make the equality checkable rather than implicit.

Tables S5.1–S5.6 give the 10 × 10 class-proportion matrix for each α, with client size. Table S5.7 gives the per-client entropy and KL values (60 rows). Table S5.8 transposes the partition summary so each statistic is a row and each α a column. The pairwise TV and JSD matrices are 10 × 10 per α and do not fit legibly at 9 pt, so they are shipped as `data/pairwise_tv.csv` and `data/pairwise_jsd.csv`; the full-precision proportions and per-client metrics are in `data/client_class_proportions.csv` and `data/client_metrics.csv`.

*Source: `results/client_distribution_by_alpha.json` → `alphas.<α>`; the `per_client` list supplies proportions and metrics, `summary` the aggregate rows, and `tv_matrix` / `jsd_matrix` the CSVs. Partition seed 21 only; redrawn partitions 22/23 are used for seeds 1/2 of the model runs and are not re-tabulated here.*

The six α values 5.0, 1.0, 0.5, 0.3, 0.2 and 0.1 correspond to the six keys in the JSON.

**Table S5.1.** Client class proportions at α = 5.0 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.5.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4942 | 0.111 | 0.133 | 0.108 | 0.071 | 0.102 | 0.037 | 0.109 | 0.109 | 0.123 | 0.095 |
| 1 | 4406 | 0.040 | 0.075 | 0.095 | 0.081 | 0.179 | 0.110 | 0.081 | 0.084 | 0.104 | 0.150 |
| 2 | 5447 | 0.084 | 0.085 | 0.054 | 0.124 | 0.114 | 0.055 | 0.180 | 0.095 | 0.129 | 0.081 |
| 3 | 4621 | 0.068 | 0.114 | 0.052 | 0.106 | 0.137 | 0.054 | 0.163 | 0.074 | 0.074 | 0.157 |
| 4 | 4218 | 0.100 | 0.081 | 0.121 | 0.118 | 0.136 | 0.174 | 0.044 | 0.066 | 0.096 | 0.064 |
| 5 | 4726 | 0.128 | 0.132 | 0.092 | 0.083 | 0.039 | 0.131 | 0.083 | 0.125 | 0.106 | 0.081 |
| 6 | 5135 | 0.037 | 0.053 | 0.174 | 0.131 | 0.076 | 0.148 | 0.066 | 0.075 | 0.114 | 0.127 |
| 7 | 6006 | 0.148 | 0.105 | 0.135 | 0.079 | 0.113 | 0.078 | 0.048 | 0.124 | 0.098 | 0.073 |
| 8 | 5890 | 0.189 | 0.101 | 0.058 | 0.108 | 0.037 | 0.150 | 0.030 | 0.149 | 0.072 | 0.104 |
| 9 | 4559 | 0.061 | 0.122 | 0.114 | 0.097 | 0.089 | 0.068 | 0.215 | 0.077 | 0.084 | 0.075 |

**Table S5.2.** Client class proportions at α = 1.0 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.1.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4656 | 0.016 | 0.040 | 0.114 | 0.032 | 0.073 | 0.352 | 0.094 | 0.142 | 0.107 | 0.029 |
| 1 | 6149 | 0.051 | 0.113 | 0.151 | 0.172 | 0.088 | 0.123 | 0.179 | 0.049 | 0.008 | 0.064 |
| 2 | 6045 | 0.205 | 0.073 | 0.000 | 0.019 | 0.112 | 0.035 | 0.130 | 0.128 | 0.078 | 0.220 |
| 3 | 3997 | 0.012 | 0.053 | 0.075 | 0.146 | 0.103 | 0.245 | 0.010 | 0.180 | 0.017 | 0.159 |
| 4 | 5529 | 0.120 | 0.213 | 0.042 | 0.061 | 0.048 | 0.050 | 0.008 | 0.303 | 0.078 | 0.076 |
| 5 | 5042 | 0.200 | 0.050 | 0.078 | 0.004 | 0.238 | 0.153 | 0.145 | 0.029 | 0.102 | 0.002 |
| 6 | 5056 | 0.057 | 0.041 | 0.182 | 0.083 | 0.180 | 0.008 | 0.159 | 0.005 | 0.197 | 0.088 |
| 7 | 4851 | 0.014 | 0.159 | 0.102 | 0.422 | 0.034 | 0.000 | 0.057 | 0.066 | 0.090 | 0.057 |
| 8 | 3568 | 0.261 | 0.100 | 0.004 | 0.072 | 0.005 | 0.020 | 0.161 | 0.020 | 0.002 | 0.355 |
| 9 | 5057 | 0.072 | 0.137 | 0.234 | 0.001 | 0.091 | 0.049 | 0.041 | 0.058 | 0.301 | 0.017 |

**Table S5.3.** Client class proportions at α = 0.5 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.0.5.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3850 | 0.114 | 0.016 | 0.352 | 0.021 | 0.022 | 0.001 | 0.113 | 0.000 | 0.332 | 0.030 |
| 1 | 4588 | 0.068 | 0.150 | 0.132 | 0.039 | 0.415 | 0.094 | 0.000 | 0.000 | 0.093 | 0.008 |
| 2 | 7084 | 0.032 | 0.109 | 0.112 | 0.107 | 0.010 | 0.005 | 0.022 | 0.063 | 0.093 | 0.447 |
| 3 | 5148 | 0.018 | 0.112 | 0.094 | 0.184 | 0.140 | 0.260 | 0.023 | 0.115 | 0.045 | 0.007 |
| 4 | 6014 | 0.266 | 0.047 | 0.000 | 0.145 | 0.113 | 0.089 | 0.000 | 0.059 | 0.129 | 0.152 |
| 5 | 1815 | 0.011 | 0.020 | 0.085 | 0.010 | 0.003 | 0.386 | 0.184 | 0.167 | 0.105 | 0.030 |
| 6 | 6075 | 0.108 | 0.067 | 0.072 | 0.017 | 0.052 | 0.047 | 0.551 | 0.065 | 0.013 | 0.009 |
| 7 | 2108 | 0.012 | 0.000 | 0.001 | 0.260 | 0.245 | 0.272 | 0.019 | 0.183 | 0.007 | 0.000 |
| 8 | 7661 | 0.198 | 0.242 | 0.025 | 0.049 | 0.046 | 0.018 | 0.064 | 0.198 | 0.155 | 0.005 |
| 9 | 5609 | 0.018 | 0.056 | 0.173 | 0.197 | 0.061 | 0.169 | 0.014 | 0.178 | 0.029 | 0.105 |

**Table S5.4.** Client class proportions at α = 0.3 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.0.3.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 6606 | 0.058 | 0.087 | 0.097 | 0.016 | 0.000 | 0.061 | 0.651 | 0.021 | 0.001 | 0.008 |
| 1 | 3556 | 0.049 | 0.184 | 0.099 | 0.213 | 0.097 | 0.280 | 0.002 | 0.061 | 0.001 | 0.014 |
| 2 | 4177 | 0.011 | 0.046 | 0.656 | 0.000 | 0.097 | 0.029 | 0.096 | 0.064 | 0.000 | 0.000 |
| 3 | 4531 | 0.425 | 0.001 | 0.000 | 0.009 | 0.086 | 0.386 | 0.005 | 0.046 | 0.036 | 0.006 |
| 4 | 4838 | 0.001 | 0.065 | 0.011 | 0.109 | 0.000 | 0.172 | 0.005 | 0.322 | 0.001 | 0.313 |
| 5 | 2745 | 0.223 | 0.000 | 0.110 | 0.122 | 0.182 | 0.000 | 0.000 | 0.345 | 0.019 | 0.000 |
| 6 | 2407 | 0.002 | 0.791 | 0.000 | 0.013 | 0.003 | 0.074 | 0.000 | 0.113 | 0.003 | 0.000 |
| 7 | 13740 | 0.130 | 0.016 | 0.006 | 0.179 | 0.134 | 0.008 | 0.005 | 0.041 | 0.292 | 0.188 |
| 8 | 2548 | 0.021 | 0.315 | 0.313 | 0.010 | 0.253 | 0.000 | 0.046 | 0.038 | 0.003 | 0.000 |
| 9 | 4809 | 0.002 | 0.067 | 0.006 | 0.147 | 0.179 | 0.124 | 0.010 | 0.151 | 0.154 | 0.160 |

**Table S5.5.** Client class proportions at α = 0.2 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.0.2.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2903 | 0.115 | 0.001 | 0.122 | 0.002 | 0.330 | 0.120 | 0.006 | 0.000 | 0.306 | 0.000 |
| 1 | 3632 | 0.057 | 0.195 | 0.154 | 0.013 | 0.000 | 0.144 | 0.002 | 0.000 | 0.429 | 0.005 |
| 2 | 1992 | 0.057 | 0.020 | 0.114 | 0.449 | 0.121 | 0.050 | 0.000 | 0.119 | 0.069 | 0.001 |
| 3 | 12912 | 0.001 | 0.011 | 0.223 | 0.000 | 0.049 | 0.187 | 0.121 | 0.038 | 0.031 | 0.338 |
| 4 | 2935 | 0.668 | 0.000 | 0.000 | 0.004 | 0.105 | 0.131 | 0.034 | 0.047 | 0.010 | 0.000 |
| 5 | 5553 | 0.000 | 0.054 | 0.003 | 0.098 | 0.052 | 0.003 | 0.558 | 0.017 | 0.107 | 0.109 |
| 6 | 1337 | 0.409 | 0.000 | 0.135 | 0.206 | 0.000 | 0.102 | 0.000 | 0.133 | 0.013 | 0.001 |
| 7 | 4249 | 0.000 | 0.610 | 0.000 | 0.002 | 0.099 | 0.183 | 0.048 | 0.058 | 0.000 | 0.000 |
| 8 | 5678 | 0.317 | 0.032 | 0.004 | 0.564 | 0.000 | 0.052 | 0.000 | 0.030 | 0.000 | 0.000 |
| 9 | 8760 | 0.002 | 0.117 | 0.086 | 0.001 | 0.245 | 0.000 | 0.000 | 0.393 | 0.156 | 0.000 |

**Table S5.6.** Client class proportions at α = 0.1 (10 clients × 10 classes; values are row-normalised proportions). *(10 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.0.1.per_client` (class_proportions, size).*

| client | size | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3768 | 0.055 | 0.002 | 0.918 | 0.000 | 0.003 | 0.021 | 0.000 | 0.000 | 0.002 | 0.000 |
| 1 | 9018 | 0.009 | 0.000 | 0.004 | 0.000 | 0.442 | 0.008 | 0.001 | 0.535 | 0.001 | 0.000 |
| 2 | 4228 | 0.006 | 0.371 | 0.242 | 0.286 | 0.000 | 0.000 | 0.094 | 0.000 | 0.001 | 0.000 |
| 3 | 3465 | 0.000 | 0.001 | 0.023 | 0.000 | 0.217 | 0.042 | 0.016 | 0.000 | 0.694 | 0.006 |
| 4 | 4947 | 0.442 | 0.429 | 0.019 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 | 0.109 | 0.000 |
| 5 | 7569 | 0.000 | 0.125 | 0.032 | 0.179 | 0.015 | 0.430 | 0.000 | 0.000 | 0.220 | 0.000 |
| 6 | 2990 | 0.171 | 0.021 | 0.013 | 0.644 | 0.031 | 0.106 | 0.000 | 0.010 | 0.004 | 0.000 |
| 7 | 5465 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.132 | 0.000 | 0.023 | 0.020 | 0.825 |
| 8 | 2330 | 0.852 | 0.121 | 0.000 | 0.000 | 0.002 | 0.011 | 0.009 | 0.004 | 0.000 | 0.000 |
| 9 | 6182 | 0.000 | 0.000 | 0.004 | 0.081 | 0.006 | 0.063 | 0.730 | 0.001 | 0.039 | 0.076 |

**Table S5.7.** Per-client entropy, KL-to-uniform and KL-to-global for all six concentrations (60 client rows). *(60 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.<α>.per_client` (entropy, kl_uniform, kl_global, min_class_prop, max_class_prop).*

| α | client | size | entropy | KL to uniform | KL to global | min prop. | max prop. |
|:---:|:---:|---:|---:|---:|---:|---:|---:|
| 5.0 | 0 | 4942 | 2.262 | 0.040 | 0.040 | 0.037 | 0.133 |
| 5.0 | 1 | 4406 | 2.234 | 0.068 | 0.068 | 0.040 | 0.179 |
| 5.0 | 2 | 5447 | 2.240 | 0.063 | 0.063 | 0.054 | 0.180 |
| 5.0 | 3 | 4621 | 2.225 | 0.077 | 0.077 | 0.052 | 0.163 |
| 5.0 | 4 | 4218 | 2.234 | 0.068 | 0.068 | 0.044 | 0.174 |
| 5.0 | 5 | 4726 | 2.258 | 0.045 | 0.045 | 0.039 | 0.132 |
| 5.0 | 6 | 5135 | 2.209 | 0.094 | 0.094 | 0.037 | 0.174 |
| 5.0 | 7 | 6006 | 2.257 | 0.045 | 0.045 | 0.048 | 0.148 |
| 5.0 | 8 | 5890 | 2.175 | 0.128 | 0.128 | 0.030 | 0.189 |
| 5.0 | 9 | 4559 | 2.226 | 0.076 | 0.076 | 0.061 | 0.215 |
| 1.0 | 0 | 4656 | 1.954 | 0.348 | 0.348 | 0.016 | 0.352 |
| 1.0 | 1 | 6149 | 2.132 | 0.171 | 0.171 | 0.008 | 0.179 |
| 1.0 | 2 | 6045 | 2.015 | 0.288 | 0.288 | 0.000 | 0.220 |
| 1.0 | 3 | 3997 | 1.979 | 0.324 | 0.324 | 0.010 | 0.245 |
| 1.0 | 4 | 5529 | 1.979 | 0.324 | 0.324 | 0.008 | 0.303 |
| 1.0 | 5 | 5042 | 1.948 | 0.354 | 0.354 | 0.002 | 0.238 |
| 1.0 | 6 | 5056 | 2.010 | 0.292 | 0.292 | 0.005 | 0.197 |
| 1.0 | 7 | 4851 | 1.788 | 0.515 | 0.515 | 0.000 | 0.422 |
| 1.0 | 8 | 3568 | 1.648 | 0.654 | 0.654 | 0.002 | 0.355 |
| 1.0 | 9 | 5057 | 1.900 | 0.403 | 0.403 | 0.001 | 0.301 |
| 0.5 | 0 | 3850 | 1.569 | 0.734 | 0.734 | 0.000 | 0.352 |
| 0.5 | 1 | 4588 | 1.708 | 0.595 | 0.595 | 0.000 | 0.415 |
| 0.5 | 2 | 7084 | 1.747 | 0.556 | 0.556 | 0.005 | 0.447 |
| 0.5 | 3 | 5148 | 1.989 | 0.313 | 0.313 | 0.007 | 0.260 |
| 0.5 | 4 | 6014 | 1.955 | 0.348 | 0.348 | 0.000 | 0.266 |
| 0.5 | 5 | 1815 | 1.719 | 0.584 | 0.584 | 0.003 | 0.386 |
| 0.5 | 6 | 6075 | 1.581 | 0.721 | 0.721 | 0.009 | 0.551 |
| 0.5 | 7 | 2108 | 1.531 | 0.772 | 0.772 | 0.000 | 0.272 |
| 0.5 | 8 | 7661 | 1.930 | 0.372 | 0.372 | 0.005 | 0.242 |
| 0.5 | 9 | 5609 | 2.034 | 0.268 | 0.268 | 0.014 | 0.197 |
| 0.3 | 0 | 6606 | 1.247 | 1.055 | 1.055 | 0.000 | 0.651 |
| 0.3 | 1 | 3556 | 1.850 | 0.453 | 0.453 | 0.001 | 0.280 |
| 0.3 | 2 | 4177 | 1.202 | 1.101 | 1.101 | 0.000 | 0.656 |
| 0.3 | 3 | 4531 | 1.310 | 0.992 | 0.992 | 0.000 | 0.425 |
| 0.3 | 4 | 4838 | 1.541 | 0.762 | 0.762 | 0.000 | 0.322 |
| 0.3 | 5 | 2745 | 1.586 | 0.717 | 0.717 | 0.000 | 0.345 |
| 0.3 | 6 | 2407 | 0.729 | 1.573 | 1.573 | 0.000 | 0.791 |
| 0.3 | 7 | 13740 | 1.812 | 0.490 | 0.490 | 0.005 | 0.292 |
| 0.3 | 8 | 2548 | 1.490 | 0.813 | 0.813 | 0.000 | 0.315 |
| 0.3 | 9 | 4809 | 1.985 | 0.317 | 0.317 | 0.002 | 0.179 |
| 0.2 | 0 | 2903 | 1.535 | 0.767 | 0.767 | 0.000 | 0.330 |
| 0.2 | 1 | 3632 | 1.508 | 0.794 | 0.794 | 0.000 | 0.429 |
| 0.2 | 2 | 1992 | 1.697 | 0.606 | 0.606 | 0.000 | 0.449 |
| 0.2 | 3 | 12912 | 1.709 | 0.594 | 0.594 | 0.000 | 0.338 |
| 0.2 | 4 | 2935 | 1.103 | 1.200 | 1.200 | 0.000 | 0.668 |
| 0.2 | 5 | 5553 | 1.446 | 0.857 | 0.857 | 0.000 | 0.558 |
| 0.2 | 6 | 1337 | 1.531 | 0.772 | 0.772 | 0.000 | 0.409 |
| 0.2 | 7 | 4249 | 1.169 | 1.134 | 1.134 | 0.000 | 0.610 |
| 0.2 | 8 | 5678 | 1.082 | 1.220 | 1.220 | 0.000 | 0.564 |
| 0.2 | 9 | 8760 | 1.483 | 0.820 | 0.820 | 0.000 | 0.393 |
| 0.1 | 0 | 3768 | 0.355 | 1.947 | 1.947 | 0.000 | 0.918 |
| 0.1 | 1 | 9018 | 0.814 | 1.489 | 1.489 | 0.000 | 0.535 |
| 0.1 | 2 | 4228 | 1.329 | 0.974 | 0.974 | 0.000 | 0.371 |
| 0.1 | 3 | 3465 | 0.912 | 1.391 | 1.391 | 0.000 | 0.694 |
| 0.1 | 4 | 4947 | 1.046 | 1.256 | 1.256 | 0.000 | 0.442 |
| 0.1 | 5 | 7569 | 1.436 | 0.866 | 0.866 | 0.000 | 0.430 |
| 0.1 | 6 | 2990 | 1.137 | 1.166 | 1.166 | 0.000 | 0.644 |
| 0.1 | 7 | 5465 | 0.592 | 1.711 | 1.711 | 0.000 | 0.825 |
| 0.1 | 8 | 2330 | 0.519 | 1.783 | 1.783 | 0.000 | 0.852 |
| 0.1 | 9 | 6182 | 0.990 | 1.312 | 1.312 | 0.000 | 0.730 |

**Table S5.8.** Partition summary statistics by concentration (statistics as rows, α as columns). *(15 rows.)*

*Source: `results/client_distribution_by_alpha.json` → `alphas.<α>.summary`.*

| statistic | α = 5.0 | α = 1.0 | α = 0.5 | α = 0.3 | α = 0.2 | α = 0.1 |
|:---|---:|---:|---:|---:|---:|---:|
| mean client entropy (nats) | 2.232 | 1.935 | 1.776 | 1.475 | 1.426 | 0.913 |
| min client entropy (nats) | 2.175 | 1.648 | 1.531 | 0.729 | 1.082 | 0.355 |
| mean KL to uniform (nats) | 0.070 | 0.367 | 0.526 | 0.827 | 0.876 | 1.390 |
| mean KL to global (nats) | 0.070 | 0.367 | 0.526 | 0.827 | 0.876 | 1.390 |
| max KL to global (nats) | 0.128 | 0.654 | 0.772 | 1.573 | 1.220 | 1.947 |
| mean pairwise TV | 0.219 | 0.498 | 0.579 | 0.690 | 0.704 | 0.870 |
| max pairwise TV | 0.324 | 0.737 | 0.918 | 0.913 | 0.931 | 0.999 |
| mean pairwise JSD (nats) | 0.039 | 0.196 | 0.260 | 0.361 | 0.387 | 0.533 |
| max pairwise JSD (nats) | 0.083 | 0.369 | 0.547 | 0.550 | 0.583 | 0.691 |
| min class proportion (all clients) | 0.030 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| mean per-client min class proportion | 0.044 | 0.005 | 0.004 | 0.001 | 0.000 | 0.000 |
| max class proportion (all clients) | 0.215 | 0.422 | 0.551 | 0.791 | 0.668 | 0.918 |
| mean client size | 4995.0 | 4995.0 | 4995.2 | 4995.7 | 4995.1 | 4996.2 |
| min client size | 4218 | 3568 | 1815 | 2407 | 1337 | 2330 |
| max client size | 6006 | 6149 | 7661 | 13740 | 12912 | 9018 |

Mean client size is not 5,000 because the floor allocation drops 38–50 samples of 50,000 (at most 0.10%) and the remainder is not redistributed.

# S6. Training-budget trajectory (rounds 10–100)

Three WRN-40-2 runs are followed at every tenth checkpoint: seed 0 on the 100-round run (partition 21), and seeds 3 and 4 on 60-round runs (partitions 24 and 25). The trajectory evaluates five of the nine scores only (norm, T, z-sum κ, Energy, MSP). Seed 0 is a 100-round run and is shown through round 100; seeds 3/4 stop at 60. The matched 20-round reference σ (SVHN norm 0.164, SVHN Energy 0.014) comes from the original three-seed group and is not a formal test on these trajectories.

**Table S6.1.** Per-round AUROC for seeds 0/3/4, five scores and two OOD sets (22 checkpoint rows). *(22 rows.)*

*Source: `results/convergence_trajectory.json` → `trajectories.<run>.<round>` (AUROC and ID accuracy), itself built from `results/traj_e1/E1_*.json`.*

| run | round | ID acc | SVHN norm | SVHN T | SVHN z-sum kappa | SVHN Energy | SVHN MSP | C100 norm | C100 T | C100 z-sum kappa | C100 Energy | C100 MSP |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0 (100r) | 10 | 0.7874 | 0.9288 | 0.9095 | 0.8968 | 0.8963 | 0.8942 | 0.7235 | 0.6278 | 0.7408 | 0.7924 | 0.7812 |
| s0 (100r) | 20 | 0.8450 | 0.8968 | 0.8612 | 0.8670 | 0.8944 | 0.9026 | 0.7401 | 0.6639 | 0.7489 | 0.8193 | 0.8202 |
| s0 (100r) | 30 | 0.8552 | 0.8973 | 0.8582 | 0.8548 | 0.9226 | 0.9245 | 0.7169 | 0.6517 | 0.7231 | 0.8325 | 0.8268 |
| s0 (100r) | 40 | 0.8573 | 0.7601 | 0.7987 | 0.6460 | 0.9245 | 0.9258 | 0.7257 | 0.6642 | 0.7345 | 0.8388 | 0.8280 |
| s0 (100r) | 50 | 0.8695 | 0.7927 | 0.7806 | 0.7498 | 0.9241 | 0.9309 | 0.7305 | 0.6518 | 0.7486 | 0.8512 | 0.8403 |
| s0 (100r) | 60 | 0.8615 | 0.7598 | 0.7501 | 0.6939 | 0.9168 | 0.9092 | 0.7108 | 0.6326 | 0.7365 | 0.8466 | 0.8304 |
| s0 (100r) | 70 | 0.8708 | 0.8384 | 0.8081 | 0.8145 | 0.9354 | 0.9287 | 0.7118 | 0.6356 | 0.7464 | 0.8520 | 0.8373 |
| s0 (100r) | 80 | 0.8778 | 0.9393 | 0.9222 | 0.9150 | 0.9448 | 0.9410 | 0.7697 | 0.6814 | 0.7989 | 0.8605 | 0.8487 |
| s0 (100r) | 90 | 0.8700 | 0.9215 | 0.9083 | 0.9098 | 0.9398 | 0.9334 | 0.7561 | 0.7049 | 0.7762 | 0.8499 | 0.8400 |
| s0 (100r) | 100 | 0.8676 | 0.8856 | 0.8714 | 0.8572 | 0.9191 | 0.9133 | 0.7357 | 0.6653 | 0.7796 | 0.8495 | 0.8445 |
| s3 (60r) | 10 | 0.7970 | 0.8118 | 0.6937 | 0.7933 | 0.9024 | 0.8949 | 0.6759 | 0.5537 | 0.7182 | 0.8097 | 0.7983 |
| s3 (60r) | 20 | 0.8413 | 0.8663 | 0.8111 | 0.8409 | 0.9357 | 0.9155 | 0.6834 | 0.6093 | 0.7035 | 0.8246 | 0.8215 |
| s3 (60r) | 30 | 0.8557 | 0.8796 | 0.8643 | 0.8380 | 0.9400 | 0.9361 | 0.6778 | 0.6190 | 0.6920 | 0.8384 | 0.8324 |
| s3 (60r) | 40 | 0.8685 | 0.9330 | 0.9271 | 0.8973 | 0.9599 | 0.9479 | 0.6963 | 0.6268 | 0.7111 | 0.8498 | 0.8393 |
| s3 (60r) | 50 | 0.8745 | 0.8692 | 0.8874 | 0.7924 | 0.9760 | 0.9667 | 0.6735 | 0.6324 | 0.6783 | 0.8506 | 0.8416 |
| s3 (60r) | 60 | 0.8767 | 0.9088 | 0.9103 | 0.8658 | 0.9605 | 0.9549 | 0.6880 | 0.6436 | 0.7045 | 0.8511 | 0.8516 |
| s4 (60r) | 10 | 0.8176 | 0.7320 | 0.6854 | 0.7001 | 0.8722 | 0.8652 | 0.7145 | 0.6117 | 0.7396 | 0.8019 | 0.7969 |
| s4 (60r) | 20 | 0.8446 | 0.7499 | 0.7363 | 0.6750 | 0.9260 | 0.9194 | 0.7168 | 0.6349 | 0.7400 | 0.8176 | 0.8112 |
| s4 (60r) | 30 | 0.8716 | 0.6371 | 0.6794 | 0.5672 | 0.9397 | 0.9419 | 0.7244 | 0.6437 | 0.7463 | 0.8414 | 0.8328 |
| s4 (60r) | 40 | 0.8738 | 0.7588 | 0.7505 | 0.7044 | 0.9269 | 0.9269 | 0.7410 | 0.6746 | 0.7529 | 0.8423 | 0.8319 |
| s4 (60r) | 50 | 0.8840 | 0.8917 | 0.8589 | 0.8751 | 0.9408 | 0.9397 | 0.7244 | 0.6634 | 0.7293 | 0.8508 | 0.8440 |
| s4 (60r) | 60 | 0.8852 | 0.9579 | 0.9369 | 0.9550 | 0.9620 | 0.9548 | 0.7293 | 0.6666 | 0.7385 | 0.8484 | 0.8429 |

**Table S6.2.** Per-round FPR95 for the same 22 checkpoints and five scores. *(22 rows.)*

*Source: `results/traj_e1/E1_s0_100r_r*.json`, `E1_s3_r*.json`, `E1_s4_r*.json` → `models.<tag>.scores.<ood>.<score>.fpr95`.*

| run | round | ID acc | SVHN norm | SVHN T | SVHN z-sum kappa | SVHN Energy | SVHN MSP | C100 norm | C100 T | C100 z-sum kappa | C100 Energy | C100 MSP |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| s0 (100r) | 10 | 0.7874 | 0.6504 | 0.5456 | 0.5024 | 0.5358 | 0.4502 | 0.2036 | 0.1693 | 0.1900 | 0.2590 | 0.2357 |
| s0 (100r) | 20 | 0.8450 | 0.2644 | 0.1320 | 0.2502 | 0.4397 | 0.4197 | 0.1896 | 0.1570 | 0.2087 | 0.2938 | 0.2643 |
| s0 (100r) | 30 | 0.8552 | 0.3006 | 0.1144 | 0.2882 | 0.5965 | 0.5468 | 0.1603 | 0.1081 | 0.1907 | 0.3091 | 0.2783 |
| s0 (100r) | 40 | 0.8573 | 0.0407 | 0.0130 | 0.0489 | 0.5959 | 0.5576 | 0.1638 | 0.1151 | 0.1909 | 0.3266 | 0.2842 |
| s0 (100r) | 50 | 0.8695 | 0.0481 | 0.0544 | 0.0322 | 0.6231 | 0.6081 | 0.1642 | 0.1239 | 0.1675 | 0.3528 | 0.3047 |
| s0 (100r) | 60 | 0.8615 | 0.0192 | 0.0220 | 0.0140 | 0.5628 | 0.4869 | 0.1622 | 0.1350 | 0.1733 | 0.3368 | 0.2905 |
| s0 (100r) | 70 | 0.8708 | 0.2755 | 0.1654 | 0.1602 | 0.6727 | 0.5566 | 0.1889 | 0.1485 | 0.1910 | 0.3533 | 0.2788 |
| s0 (100r) | 80 | 0.8778 | 0.6578 | 0.6068 | 0.4957 | 0.6873 | 0.6044 | 0.2155 | 0.1676 | 0.2072 | 0.3434 | 0.2863 |
| s0 (100r) | 90 | 0.8700 | 0.5861 | 0.4533 | 0.5148 | 0.6970 | 0.6019 | 0.1494 | 0.1226 | 0.1909 | 0.3513 | 0.3050 |
| s0 (100r) | 100 | 0.8676 | 0.0033 | 0.0024 | 0.0093 | 0.6011 | 0.4693 | 0.1140 | 0.1007 | 0.1665 | 0.3361 | 0.3000 |
| s3 (60r) | 10 | 0.7970 | 0.0761 | 0.0119 | 0.1498 | 0.3970 | 0.2983 | 0.1652 | 0.1083 | 0.1772 | 0.2661 | 0.2325 |
| s3 (60r) | 20 | 0.8413 | 0.1711 | 0.0361 | 0.2044 | 0.6619 | 0.5535 | 0.1673 | 0.1291 | 0.1919 | 0.2791 | 0.2720 |
| s3 (60r) | 30 | 0.8557 | 0.2434 | 0.0320 | 0.2024 | 0.7209 | 0.6257 | 0.1498 | 0.0970 | 0.1757 | 0.3178 | 0.2780 |
| s3 (60r) | 40 | 0.8685 | 0.6510 | 0.6695 | 0.3863 | 0.8256 | 0.7244 | 0.1579 | 0.1062 | 0.1786 | 0.3582 | 0.2929 |
| s3 (60r) | 50 | 0.8745 | 0.3044 | 0.4977 | 0.1624 | 0.9049 | 0.8583 | 0.1704 | 0.1434 | 0.1728 | 0.3651 | 0.3191 |
| s3 (60r) | 60 | 0.8767 | 0.5003 | 0.5013 | 0.3230 | 0.8214 | 0.7492 | 0.1557 | 0.1415 | 0.1704 | 0.3575 | 0.3164 |
| s4 (60r) | 10 | 0.8176 | 0.0555 | 0.0249 | 0.0772 | 0.2417 | 0.2145 | 0.1540 | 0.1193 | 0.1946 | 0.2675 | 0.2432 |
| s4 (60r) | 20 | 0.8446 | 0.0437 | 0.0111 | 0.0753 | 0.6686 | 0.6785 | 0.1702 | 0.1257 | 0.2099 | 0.3028 | 0.2752 |
| s4 (60r) | 30 | 0.8716 | 0.0167 | 0.0030 | 0.0236 | 0.7433 | 0.6993 | 0.1956 | 0.1215 | 0.2403 | 0.3450 | 0.2939 |
| s4 (60r) | 40 | 0.8738 | 0.0448 | 0.0149 | 0.0538 | 0.7084 | 0.6738 | 0.1641 | 0.1208 | 0.2028 | 0.3530 | 0.3002 |
| s4 (60r) | 50 | 0.8840 | 0.5435 | 0.3580 | 0.4537 | 0.7349 | 0.6709 | 0.2054 | 0.1542 | 0.2133 | 0.3606 | 0.2915 |
| s4 (60r) | 60 | 0.8852 | 0.8495 | 0.7757 | 0.8479 | 0.8269 | 0.7919 | 0.2003 | 0.1515 | 0.2267 | 0.3458 | 0.3117 |

The per-round FPR95 is included because the aggregate AUROC in S6.1 can hide a change of alarm mode: on SVHN, norm at round 60 is AUROC 0.876 ± 0.103 but FPR95 0.019 / 0.500 / 0.849 for seeds 0/3/4. The same bimodality is visible at α = 0.1 in S4.

# S7. ResNet-18 secondary statistics

ResNet-18, 20 rounds, α = 0.5, seeds 0/1/2 on partitions 21/22/23; the classifier is weaker than WRN-40-2 (clean ID accuracy 0.7780 / 0.7716 / 0.7775). The score head was adapted from 128-d to 512-d input/output (S8.4); the hidden width remains 1024. Table S7.1 repeats the per-seed AUROC for all nine scores and both OOD sets (the same values as main Table 5(c), with SD added). Tables S7.2–S7.5 use the representation analysis on a fixed sample of 1,000 ID (100/class) and 1,000 SVHN images, identical across seeds. A representation AUROC below 0.5 means higher feature norm or distance is the ID direction; the raw orientation is retained.

**Table S7.1.** ResNet-18 per-seed AUROC for all nine scores against SVHN and CIFAR-100 (18 rows). *(18 rows.)*

*Source: `results/resnet_generality.json` → `e1.resnet.<ood>.<score>.auroc_values` and `auroc_mean` / `auroc_std`.*

| score | family | OOD | seed 0 | seed 1 | seed 2 | mean ± SD |
|:---|:---|:---:|---:|---:|---:|---:|
| norm(s) | geometry | SVHN | 0.6375 | 0.5358 | 0.4915 | 0.555 ± 0.075 |
| tr(J) raw | geometry | SVHN | 0.1943 | 0.1735 | 0.3425 | 0.237 ± 0.092 |
| raw sum | geometry | SVHN | 0.1956 | 0.1675 | 0.3399 | 0.234 ± 0.092 |
| z-sum raw | geometry | SVHN | 0.3319 | 0.2207 | 0.3622 | 0.305 ± 0.075 |
| z-sum kappa | geometry | SVHN | 0.7631 | 0.7185 | 0.5985 | 0.693 ± 0.085 |
| T | geometry | SVHN | 0.3847 | 0.2287 | 0.3712 | 0.328 ± 0.086 |
| T+ID-KDE | geometry | SVHN | 0.3626 | 0.4668 | 0.4317 | 0.420 ± 0.053 |
| Energy | logit | SVHN | 0.8283 | 0.8332 | 0.8285 | 0.830 ± 0.003 |
| -MSP | logit | SVHN | 0.8134 | 0.8072 | 0.7984 | 0.806 ± 0.008 |
| norm(s) | geometry | C100 | 0.6500 | 0.5974 | 0.6511 | 0.633 ± 0.031 |
| tr(J) raw | geometry | C100 | 0.3172 | 0.3338 | 0.3002 | 0.317 ± 0.017 |
| raw sum | geometry | C100 | 0.3295 | 0.3393 | 0.3105 | 0.326 ± 0.015 |
| z-sum raw | geometry | C100 | 0.4799 | 0.4488 | 0.4635 | 0.464 ± 0.016 |
| z-sum kappa | geometry | C100 | 0.7128 | 0.6643 | 0.7216 | 0.700 ± 0.031 |
| T | geometry | C100 | 0.5066 | 0.4436 | 0.4765 | 0.476 ± 0.032 |
| T+ID-KDE | geometry | C100 | 0.4946 | 0.4950 | 0.5029 | 0.498 ± 0.005 |
| Energy | logit | C100 | 0.7884 | 0.7684 | 0.7920 | 0.783 ± 0.013 |
| -MSP | logit | C100 | 0.7762 | 0.7643 | 0.7723 | 0.771 ± 0.006 |

**Table S7.2.** Representation-only OOD scores that never touch the learned score head: per-seed AUROC on the fixed 1,000 ID + 1,000 SVHN sample (4 rows). *(4 rows.)*

*Source: `results/resnet_generality.json` → `representation.resnet.sigma`; per-seed values from `results/resnet_representation.json` → `models.<r>.scores`.*

| score | seed 0 | seed 1 | seed 2 | mean ± SD |
|:---|---:|---:|---:|---:|
| feature norm | 0.7994 | 0.7941 | 0.6700 | 0.754 ± 0.073 |
| Mahalanobis, global | 0.8092 | 0.5384 | 0.7737 | 0.707 ± 0.147 |
| Mahalanobis, class-min | 0.8237 | 0.5602 | 0.7887 | 0.724 ± 0.143 |
| Mahalanobis, class-pred | 0.8254 | 0.5598 | 0.7905 | 0.725 ± 0.144 |

The three feature-norm values are all above 0.5 (0.799 / 0.794 / 0.670); the Mahalanobis scores are also above 0.5. With the raw orientation used here, no representation score changes direction across seeds, but the spread changes a lot: the Mahalanobis SD (0.143–0.147) is about twice the feature-norm SD (0.073), and both are far above the ResNet logit SD (Energy 0.003, MSP 0.008 on SVHN from S7.1).

**Table S7.3.** Linear CKA between the three ResNet-18 penultimate representations on the pooled, ID-only and OOD-only samples (3 × 3 matrices). *(3 rows.)*

*Source: `results/resnet_representation.json` → `cka.matrices` (`pooled`, `id`, `ood`); pair values also in `cka.pairs`.*

| seed | pool r0 | pool r1 | pool r2 | ID r0 | ID r1 | ID r2 | OOD r0 | OOD r1 | OOD r2 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r0 | 1.000 | 0.761 | 0.772 | 1.000 | 0.784 | 0.794 | 1.000 | 0.799 | 0.819 |
| r1 | 0.761 | 1.000 | 0.721 | 0.784 | 1.000 | 0.775 | 0.799 | 1.000 | 0.775 |
| r2 | 0.772 | 0.721 | 1.000 | 0.794 | 0.775 | 1.000 | 0.819 | 0.775 | 1.000 |

Off-diagonal summary: pooled mean 0.751 (min 0.721, max 0.772); ID mean 0.784 (min 0.775, max 0.794); OOD mean 0.798 (min 0.775, max 0.819). The ResNet ID and OOD CKA are nearly equal (0.784 vs 0.798); the WRN pattern (ID 0.889 vs OOD 0.636) does not replicate.

**Table S7.4.** Top-1 prediction agreement between ResNet-18 seed pairs on the full 10,000 test images and on the fixed 1,000-image sample (3 × 3). *(3 rows.)*

*Source: `results/resnet_representation.json` → `prediction_agreement.full10k.matrix` and `.fixed1k.matrix`.*

| seed | full r0 | full r1 | full r2 | fixed r0 | fixed r1 | fixed r2 |
|:---|---:|---:|---:|---:|---:|---:|
| r0 | 1.0000 | 0.8092 | 0.8201 | 1.0000 | 0.8150 | 0.8240 |
| r1 | 0.8092 | 1.0000 | 0.8256 | 0.8150 | 1.0000 | 0.8350 |
| r2 | 0.8201 | 0.8256 | 1.0000 | 0.8240 | 0.8350 | 1.0000 |

Off-diagonal means: full 10k 0.8183 (0.8092–0.8256), fixed 1k 0.8247 (0.8150–0.8350).

**Table S7.5.** ResNet-18 feature statistics on the fixed sample: mean feature norm, within-class scatter, between-class scatter and Fisher ratio. *(3 rows.)*

*Source: `results/resnet_generality.json` → `representation.resnet.feature_stats`.*

| seed | mean feature norm | within-class scatter | between-class scatter | Fisher ratio |
|:---|---:|---:|---:|---:|
| r0 | 12.73 | 92.3 | 42.0 | 0.454 |
| r1 | 9.59 | 55.0 | 21.0 | 0.381 |
| r2 | 12.69 | 91.3 | 39.7 | 0.435 |

The feature scale itself moves across seeds (mean norm 9.59–12.73; within-class scatter 55.0–92.3), which is the representation-level counterpart of the score variance. These are descriptive statistics on 2,000 images, not population estimates.

# S8. Reproduction notes

## S8.1 Environment, data and code

All table values were produced by inference only, on the checkpoints listed in S8.3, with no retraining for this supplement.

- **Hardware.** NVIDIA RTX 5090 D, 32 GB; all inference on `cuda`, evaluation batch 256, peak allocation below 1 GB for E1.
- **Software.** Python 3.13.9; PyTorch 2.7.0+cu128; torchvision; scikit-learn 1.8.0; NumPy 2.4.4; SciPy 1.17.1; Matplotlib 3.10.9. Tables and this document: Python 3 + pandoc (docx only).
- **Data.** CIFAR-10, CIFAR-100 and SVHN from `C:/tmp/data`; no downloads during the runs. CIFAR-10 training split (50,000) for partitions; test split (10,000) for ID; SVHN test (26,032) and CIFAR-100 test (10,000) for OOD.
- **Preprocessing.** ImageNet mean/std, matching the Fourier-augmented training pipeline; the repository's CIFAR mean/std test path was not used. The 2k-image check on seed 0 round 10 gave 0.7865 (ImageNet) vs 0.7850 (CIFAR), so the choice is not driving the results.
- **Score protocol.** Hutchinson trace with Rademacher probes, P = 64 (E1/E3), P = 32 (E2); ID calibration/evaluation split 5,000/5,000; KDE bandwidth by 5-fold CV; 300 bootstrap resamples for E1 AUROC intervals; 500 for the sampling-error study.

## S8.2 Commands

Training used the FOOGD code with the paper recipe (`local_epochs = 5`, `learning_rate = 0.1`, `lambda1 = 0.05`, `lambda2 = 0.5`, momentum 0.9, weight decay 5e-4). Seeds and partitions are separate arguments:

```text
python main.py --debug True --seed <SEED> --dataset_seed <PARTITION_SEED> \
  --method FOOGD --id_dataset cifar10_fourier_aug --dataset_path C:/tmp/data \
  --num_client 10 --alpha <ALPHA> --backbone <wideresnet|resnet> --device cuda:0 \
  --communication_rounds <20|60|100> --local_epochs 5 --batch_size 128 \
  --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 \
  --momentum 0.9 --weight_decay 5e-4
```

Evaluation and table build (from the project root):

```text
python eval_fisher.py e1 --ckpt <tag>=<...>/model_20.pt --out results\E1_<tag>.json \
  --probe 64 --boot 300 --seed 0
python measurement_rigor.py --out results\measurement_rigor.json --probe 64 \
  --batch 256 --n-boot 500 --seed 0
python client_distribution.py
python resnet_analysis.py
python resnet_generality.py
python convergence_trajectory.py
python tables_final.py
python tables_final_report.py
python supplementary/build/make_supplementary.py
```

`convergence_trajectory.py` reads the 22 per-checkpoint E1 JSONs in `results/traj_e1/`; those were produced one checkpoint at a time with the same E1 call, e.g. `python eval_fisher.py e1 --ckpt s3_r30=<...>/model_30.pt --out results\traj_e1\E1_s3_r30.json --probe 64 --boot 300 --seed 0`. `resnet_analysis.py` writes `results/resnet_representation.json`, and `resnet_generality.py` combines it with the E1 and `cka_normalization.json` files. `tables_final.py` is deterministic and reads only existing JSONs. The last command rebuilds this supplement (add `--skip-docx --skip-zip` to omit the Word/zip steps).

Runtimes on the hardware above (inference unless marked training):

- E1 per checkpoint: 0.9–1.13 min (64 probes, 300 bootstrap, full test sets).
- E2: ~2.5 min for the 11-σ sweep at one checkpoint; E3: ~0.3 min; E4: ~0.06 min (E2–E4 are not tabulated here).
- `measurement_rigor.py`: 2 min 45 s for nine checkpoints and 500 bootstrap resamples.
- Trajectory: 22 checkpoints in ~9 min.
- `client_distribution.py`: < 1 s. `tables_final.py` and this script: seconds.
- Training, WRN 20r α sweep: 110.9–114.2 min per run for α = 5.0/1.0/0.5/0.1; the α = 0.3/0.2 runs were not separately timed.
- Training, WRN 20r seed waves: seed 1 (three α in parallel) ~2 h 24 min; seed 2 ~2 h 23 min.
- Training, ResNet-18 20r: three parallel runs, ~1 h 31 min.
- Training, WRN 60r: two parallel runs, ~5 h 33 min (seeds 3/4).
- Training, WRN 100r seed 0: started 2026-11-26 15:31:31; the completion time is not recorded in the run log, so the wall-clock runtime is `n/a`.

## S8.3 Seeds, partitions and checkpoints

**Table S8.1.** Run groups: training seed, partition seed, concentration, rounds, E1 ID accuracy and checkpoint folder. *(14 rows.)*

*Source: Seeds/partitions from `results/seed_variance.json.meta`, `results/resnet_generality.json.models` and `results/convergence_trajectory.json.meta`; ID accuracy from the same files; folders from the `ckpt` field of the corresponding `results/E1_*.json`.*

| backbone | train seed | partition seed | α | rounds | E1 ID acc | checkpoint folder (as recorded) |
|:---|---:|---:|:---:|---:|---:|:---|
| WRN-40-2 | 0 | 21 | 0.5 | 20 | 0.8464 | cifar10_fourier_aug_0.5alpha_10clients/FOOGD_wideresnet_20r_paperrecipe |
| WRN-40-2 | 1 | 22 | 0.5 | 20 | 0.8458 | cifar10_fourier_aug_0.5alpha_10clients/FOOGD_wideresnet_seed1 |
| WRN-40-2 | 2 | 23 | 0.5 | 20 | 0.8443 | cifar10_fourier_aug_0.5alpha_10clients/FOOGD_wideresnet_seed2 |
| WRN-40-2 | 0 | 21 | 0.2 | 20 | 0.7104 | cifar10_fourier_aug_0.2alpha_10clients/FOOGD_wideresnet |
| WRN-40-2 | 1 | 22 | 0.2 | 20 | 0.7166 | cifar10_fourier_aug_0.2alpha_10clients/FOOGD_wideresnet_seed1 |
| WRN-40-2 | 2 | 23 | 0.2 | 20 | 0.6488 | cifar10_fourier_aug_0.2alpha_10clients/FOOGD_wideresnet_seed2 |
| WRN-40-2 | 0 | 21 | 0.1 | 20 | 0.3844 | cifar10_fourier_aug_0.1alpha_10clients/FOOGD_wideresnet |
| WRN-40-2 | 1 | 22 | 0.1 | 20 | 0.5395 | cifar10_fourier_aug_0.1alpha_10clients/FOOGD_wideresnet_seed1 |
| WRN-40-2 | 2 | 23 | 0.1 | 20 | 0.6025 | cifar10_fourier_aug_0.1alpha_10clients/FOOGD_wideresnet_seed2 |
| ResNet-18 | 0 | 21 | 0.5 | 20 | 0.7780 | FOOGD_resnet |
| ResNet-18 | 1 | 22 | 0.5 | 20 | 0.7716 | FOOGD_resnet_seed1_ds22 |
| ResNet-18 | 2 | 23 | 0.5 | 20 | 0.7775 | FOOGD_resnet_seed2_ds23 |
| WRN-40-2 | 3 | 24 | 0.5 | 60 | 0.8767 | FOOGD_wideresnet_seed3_ds24 |
| WRN-40-2 | 4 | 25 | 0.5 | 60 | 0.8852 | FOOGD_wideresnet_seed4_ds25 |

Seed 0 at 100 rounds is a separate training run from seed 0 at 20 rounds, with the same training seed and partition but a longer budget; its round-60 checkpoint is the seed-0 row of the 60-round block in S6, not an extra draw of the 20-round table. The 60-round rows use partitions 24/25 and are not a fourth/fifth draw of the 20-round table. Checkpoint folders live under `C:/tmp/FOOGD-main/src/results/cifar10_fourier_aug_<α>alpha_10clients/`; the parent directory encodes α. For seeds 1/2 the project also contains duplicate copies named `FOOGD_wideresnet_seed1_ds22` / `_seed2_ds23`; the E1 JSONs and this table use the names above.

## S8.4 The MLPScore(in_dim) adaptation for ResNet-18

FOOGD's score head hard-coded a 128-d input and a 128-d output. ResNet-18 supplies 512-d penultimate features, so the head cannot be used unchanged. The minimal adaptation was:

- `src/models/score.py`: `MLPScore(in_dim=128)` → `MLPScore(in_dim)`; the first and last `Linear` layers use `in_dim`.
- `main.py`: `feat_dim = backbone.fc.in_features`; every `MLPScore()` → `MLPScore(in_dim=feat_dim)`.
- `eval_fisher.py` and `diag_acc.py`: infer ResNet-18 from checkpoint keys starting with `layer1.` and load `MLPScore(in_dim=bb.fc.in_features)`.
- No change to KSD, the training loss, the backbone, or the data pipeline. Hidden width remains 1024, so the ResNet head is 512→1024→512 and the WRN head remains 128→1024→128; this is not a byte-identical head comparison.

The first launch after adapting only the input dimension still failed at the first KSD step, verbatim:

```text
RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2
```

The output layer was then changed to `in_dim`, which a score field ℝᵈ → ℝᵈ requires. The failed launch produced no `model_20.pt`; the reported ResNet runs are the three successful reruns.

## S8.5 Checkpoints (not included)

Model checkpoints are ~100 MB each (`model_10.pt` … `model_100.pt`) and are excluded from this package; `SUPPLEMENTARY.zip` contains no `.pt` file. Every table can be rebuilt from `data/` without them. To obtain the checkpoints, either (i) rerun `main.py` with the seed/partition/α in Table S8.1 and the command in S8.2, or (ii) request the archived run directories from the corresponding author. The checkpoint folders used are listed in Table S8.1 and in each `results/E1_*.json` `ckpt` field.

## S8.6 Result files → tables

**Table S8.2.** Mapping from result files to main-text and ESM tables. ‘Reduction’ names the script that reads the file (not a new experiment). *(10 rows.)*

*Source: Each row is a file shipped in `data/` (or its full-precision twin under `results/`); the manifest repeats this mapping per file.*

| result file | produced by | main-text table | ESM table |
|:---|:---|:---:|:---:|
| `seed_variance.json` | aggregation of nine `E1_*.json` runs | 5(a), 7, 8 | S1, S2, S3 |
| `measurement_rigor.json` | `measurement_rigor.py` | 8 | S3 |
| `resnet_generality.json` | `resnet_generality.py` | 5(c), 6, 10, 11 | S4, S7.1–S7.5 |
| `resnet_representation.json` | `resnet_analysis.py` | 10, 11 | S7.2–S7.5 |
| `convergence_trajectory.json` | `convergence_trajectory.py` | 5(b) | S6.1 |
| `traj_e1/E1_*.json` (22 files) | `eval_fisher.py e1` per checkpoint | 5(b) | S4 (60r), S6.1, S6.2 |
| `client_distribution_by_alpha.json` | `client_distribution.py` | 1 | S5.1–S5.8 |
| `cka_normalization.json` | `cka_normalization.py` | 10, 12 | S7.3 (WRN reference) |
| `tables_final.json` | `tables_final.py` (reads the files above) | 5–8 | S1–S4 |
| `E1_a{0.5,0.2,0.1}_20r.json`, `E1_seed{1,2}_*.json` | `eval_fisher.py e1` | 5(a), 7, 8 | S1–S3 (per-seed inputs), S8.1 |

Files used by the main text but outside the scope of this supplement (`fixed_vs_redrawn.json` for Table 9, `score_ordering_mechanism.json` for Tables 11 and 13, and `literature_reproducibility.md` for Table 4) are not tabulated here; they remain in `results/`. The main-text Table 6 (2 × 2 category map) is `tables_final.json → table6_2x2` and is not duplicated in the ESM. Main-text table numbers refer to the submitted manuscript.

## S8.7 What is generated and what is not

Every tabulated number in S1–S7 and in Tables S8.1–S8.2 is read from JSON at build time by `build/make_supplementary.py`; the script contains no tabulated result literals. Section prose is static except where an inline result is interpolated from the same JSON (the examples in S2, S3, S4, S5, S6 and S7). Hardware, software versions and runtimes in S8 are quoted from `RUN_LOG.md` and `RETROSPECTIVE_E1.md` and are not result values. The Word file is a conversion of the Markdown, with A4 page size, 2 cm margins and 9 pt table text throughout (8 pt only if a table exceeds 13 columns; none does) in a post-processing pass. Small rounding differences between this document and the main text are possible because the main text prints three decimals and this supplement prints four for per-seed values; both come from the same JSON.

