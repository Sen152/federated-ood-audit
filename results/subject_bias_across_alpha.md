# Subject-bias (per-class dispersion) across alpha

Source: `results/subject_bias_across_alpha.json`. Inference only; existing checkpoints; clean CIFAR-10 test, ImageNet mean/std, probe=64. Definitions: `r=||s||^2+tr(J)`, `kappa=-tr(J)`, `T=||s||^2/max(kappa,eps)`, `norm=||s||`; `between_var` = population variance of the 10 class means; `within_var` = mean per-class variance; `F=between/within`; `CV` = std of class means / |mean|; entropy in nats.

Models: 20r alpha=5.0/1.0/0.5/0.3/0.2/0.1 and 100r alpha=0.5.

## Q1. Is r.between_var monotone in alpha?

| alpha | round | r.between_var | r.F | T.f_ratio | ID acc |
|---:|---:|---:|---:|---:|---:|
| 5 | 20 | 336.23 | 0.0456 | 0.0669 | 0.8641 |
| 1 | 20 | 373.03 | 0.0629 | 0.0706 | 0.8582 |
| 0.5 | 20 | 331.25 | 0.0535 | 0.1928 | 0.8464 |
| 0.3 | 20 | 692.19 | 0.1116 | 0.1404 | 0.8217 |
| 0.2 | 20 | 693.54 | 0.0976 | 0.1947 | 0.7104 |
| 0.1 | 20 | 2908.44 | 0.3585 | 0.5221 | 0.3844 |
| 0.5 | 100 | 340.68 | 0.0672 | 0.0297 | 0.8676 |

- Spearman(alpha, r.between_var) across six 20r models: **rho=-0.829** (p=0.042).
- Spearman(ID acc, r.between_var): **rho=-0.829** (p=0.042).
- Spearman(alpha, r.F): **rho=-0.886** (p=0.019).
- Critical alpha=0.2: r.between_var = **693.54**, i.e. 2.09x the alpha=0.5 level (331.25); alpha=0.1 is 2908.44 (4.19x alpha=0.2).
- Strictly monotone: **False**. The sequence is 336/373/331/692/694/2908: not strictly monotone (alpha=1.0 is above 5.0, and 0.5 drops), but it has a clear two-step rise: ~330 at 5.0/0.5, ~692 at 0.3/0.2, then 2908 at 0.1.
- **Answer:** neither a smooth linear ramp nor a single-point step. It is an accelerating / threshold-like pattern: alpha=0.3/0.2 are already ~2x healthy, and alpha=0.1 jumps another 4.2x. The alpha=0.2 point is intermediate (694), not ~350 and not 1000-1500.

## Distribution and subject-bias summary

| model | stat | mean | std | IQR | skew | q05 | q50 | q95 | between_var | within_var | F | CV | entropy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | r | -284.645 | 87.788 | 106.603 | -1.171 | -450.601 | -267.935 | -173.411 | 336.2316 | 7370.5374 | 0.0456 | 0.0679 | 2.3005 |
| a5.0_20r | T | 0.049 | 0.027 | 0.025 | 2.688 | 0.022 | 0.044 | 0.097 | 0.0000 | 0.0007 | 0.0669 | 0.1421 | 2.2934 |
| a5.0_20r | norm | 3.709 | 1.074 | 1.378 | 0.968 | 2.309 | 3.527 | 5.750 | 0.0585 | 1.0951 | 0.0534 | 0.0687 | 2.3004 |
| a5.0_20r | kappa | 299.555 | 92.688 | 112.948 | 1.198 | 183.178 | 281.247 | 475.592 | 352.8957 | 8238.1294 | 0.0428 | 0.0661 | 2.3006 |
| a1.0_20r | r | -278.314 | 79.389 | 99.240 | -1.041 | -425.598 | -264.358 | -174.820 | 373.0299 | 5929.5178 | 0.0629 | 0.0732 | 2.3002 |
| a1.0_20r | T | 0.050 | 0.025 | 0.023 | 2.547 | 0.025 | 0.045 | 0.096 | 0.0000 | 0.0006 | 0.0706 | 0.1338 | 2.2946 |
| a1.0_20r | norm | 3.715 | 0.959 | 1.175 | 1.086 | 2.465 | 3.541 | 5.544 | 0.0536 | 0.8657 | 0.0620 | 0.0657 | 2.3007 |
| a1.0_20r | kappa | 293.034 | 83.293 | 104.893 | 1.075 | 185.550 | 277.671 | 448.550 | 398.6171 | 6539.1589 | 0.0610 | 0.0718 | 2.3003 |
| a0.5_20r | r | -284.086 | 80.759 | 99.518 | -1.107 | -435.643 | -269.177 | -180.779 | 331.2506 | 6190.8367 | 0.0535 | 0.0675 | 2.3005 |
| a0.5_20r | T | 0.056 | 0.033 | 0.030 | 3.222 | 0.023 | 0.049 | 0.111 | 0.0002 | 0.0009 | 0.1928 | 0.2460 | 2.2759 |
| a0.5_20r | norm | 3.937 | 1.097 | 1.247 | 1.263 | 2.435 | 3.810 | 5.874 | 0.1678 | 1.0362 | 0.1619 | 0.1097 | 2.2971 |
| a0.5_20r | kappa | 300.788 | 84.356 | 103.546 | 1.144 | 194.486 | 284.628 | 460.822 | 309.5864 | 6806.4154 | 0.0455 | 0.0617 | 2.3009 |
| a0.3_20r | r | -306.462 | 83.025 | 105.567 | -0.903 | -459.061 | -294.280 | -192.109 | 692.1872 | 6200.9528 | 0.1116 | 0.0905 | 2.2989 |
| a0.3_20r | T | 0.039 | 0.019 | 0.016 | 4.590 | 0.021 | 0.035 | 0.068 | 0.0000 | 0.0003 | 0.1404 | 0.1814 | 2.2881 |
| a0.3_20r | norm | 3.445 | 0.901 | 1.044 | 1.591 | 2.298 | 3.308 | 5.001 | 0.1349 | 0.6764 | 0.1994 | 0.1124 | 2.2969 |
| a0.3_20r | kappa | 319.139 | 87.029 | 109.533 | 0.925 | 199.814 | 306.200 | 479.085 | 795.4574 | 6778.6051 | 0.1173 | 0.0932 | 2.2987 |
| a0.2_20r | r | -339.779 | 88.327 | 110.011 | -0.869 | -505.817 | -327.716 | -218.274 | 693.5445 | 7108.1261 | 0.0976 | 0.0817 | 2.2996 |
| a0.2_20r | T | 0.046 | 0.037 | 0.020 | 3.518 | 0.020 | 0.035 | 0.118 | 0.0002 | 0.0011 | 0.1947 | 0.3419 | 2.2551 |
| a0.2_20r | norm | 3.799 | 1.148 | 1.381 | 1.207 | 2.407 | 3.540 | 6.114 | 0.2149 | 1.1031 | 0.1948 | 0.1286 | 2.2954 |
| a0.2_20r | kappa | 355.531 | 89.703 | 112.309 | 0.970 | 234.493 | 341.745 | 526.314 | 673.8569 | 7372.8313 | 0.0914 | 0.0770 | 2.2999 |
| a0.1_20r | r | -382.424 | 104.981 | 149.597 | -0.689 | -578.866 | -359.983 | -243.364 | 2908.4367 | 8112.4876 | 0.3585 | 0.1486 | 2.2928 |
| a0.1_20r | T | 0.036 | 0.012 | 0.018 | 0.300 | 0.018 | 0.035 | 0.057 | 0.0000 | 0.0001 | 0.5221 | 0.2036 | 2.2843 |
| a0.1_20r | norm | 3.702 | 0.773 | 1.026 | -0.126 | 2.345 | 3.792 | 4.945 | 0.1311 | 0.4663 | 0.2810 | 0.1031 | 2.2977 |
| a0.1_20r | kappa | 396.728 | 108.823 | 153.360 | 0.718 | 254.015 | 372.698 | 601.908 | 3054.3198 | 8788.1438 | 0.3476 | 0.1468 | 2.2930 |
| a0.5_100r | r | -416.028 | 73.531 | 102.913 | 0.039 | -535.481 | -415.924 | -293.387 | 340.6762 | 5066.0850 | 0.0672 | 0.0468 | 2.3016 |
| a0.5_100r | T | 0.036 | 0.040 | 0.013 | 5.266 | 0.016 | 0.027 | 0.090 | 0.0000 | 0.0015 | 0.0297 | 0.1964 | 2.2858 |
| a0.5_100r | norm | 3.752 | 1.668 | 1.011 | 3.619 | 2.418 | 3.370 | 6.652 | 0.1038 | 2.6787 | 0.0388 | 0.0905 | 2.2990 |
| a0.5_100r | kappa | 432.890 | 81.276 | 109.783 | 0.204 | 301.946 | 430.690 | 567.144 | 398.4761 | 6207.3187 | 0.0642 | 0.0486 | 2.3015 |

## Per-class mean (std) by model and statistic

### r

| model | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | -296.63 (82.88) | -303.23 (75.09) | -294.83 (93.90) | -311.42 (100.03) | -249.96 (83.20) | -286.85 (94.94) | -256.59 (75.36) | -284.81 (87.13) | -277.08 (75.85) | -285.04 (86.11) |
| a1.0_20r | -286.81 (75.27) | -300.41 (72.93) | -271.24 (78.48) | -307.69 (85.59) | -249.63 (75.45) | -291.08 (82.95) | -244.96 (70.71) | -283.29 (76.26) | -267.04 (70.45) | -280.99 (80.47) |
| a0.5_20r | -291.63 (82.81) | -290.65 (71.02) | -284.03 (81.27) | -292.75 (89.26) | -258.17 (75.25) | -304.21 (87.90) | -261.12 (66.62) | -317.88 (82.40) | -272.04 (71.03) | -268.39 (75.98) |
| a0.3_20r | -314.28 (73.76) | -341.39 (73.89) | -350.67 (88.45) | -313.82 (87.43) | -270.36 (73.98) | -316.69 (85.80) | -304.98 (79.52) | -271.30 (82.04) | -275.07 (70.21) | -306.06 (69.47) |
| a0.2_20r | -384.97 (95.20) | -335.20 (76.36) | -327.64 (90.28) | -383.59 (93.63) | -297.70 (73.45) | -331.97 (74.41) | -327.87 (95.26) | -346.00 (88.72) | -349.50 (70.97) | -313.35 (79.72) |
| a0.1_20r | -474.31 (102.82) | -390.62 (100.10) | -415.56 (98.38) | -334.71 (70.74) | -370.23 (88.18) | -379.89 (105.03) | -298.40 (74.45) | -348.51 (83.63) | -468.14 (93.48) | -343.87 (75.96) |
| a0.5_100r | -422.92 (66.91) | -416.45 (59.32) | -437.08 (67.53) | -409.05 (86.07) | -397.43 (78.73) | -404.44 (77.87) | -447.53 (60.99) | -384.64 (75.17) | -434.01 (62.11) | -406.74 (72.14) |

### T

| model | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | 0.04 (0.02) | 0.04 (0.02) | 0.05 (0.02) | 0.05 (0.02) | 0.05 (0.02) | 0.05 (0.02) | 0.06 (0.04) | 0.05 (0.03) | 0.04 (0.03) | 0.05 (0.04) |
| a1.0_20r | 0.04 (0.02) | 0.05 (0.03) | 0.05 (0.02) | 0.06 (0.02) | 0.05 (0.02) | 0.05 (0.02) | 0.06 (0.03) | 0.04 (0.02) | 0.05 (0.03) | 0.05 (0.02) |
| a0.5_20r | 0.04 (0.02) | 0.06 (0.04) | 0.05 (0.03) | 0.06 (0.03) | 0.06 (0.03) | 0.05 (0.02) | 0.07 (0.04) | 0.05 (0.02) | 0.04 (0.03) | 0.08 (0.05) |
| a0.3_20r | 0.03 (0.01) | 0.03 (0.01) | 0.05 (0.02) | 0.04 (0.02) | 0.04 (0.01) | 0.04 (0.01) | 0.05 (0.03) | 0.03 (0.01) | 0.04 (0.02) | 0.05 (0.03) |
| a0.2_20r | 0.04 (0.02) | 0.03 (0.03) | 0.04 (0.02) | 0.04 (0.03) | 0.05 (0.03) | 0.04 (0.02) | 0.08 (0.05) | 0.03 (0.02) | 0.04 (0.02) | 0.07 (0.07) |
| a0.1_20r | 0.03 (0.01) | 0.03 (0.01) | 0.04 (0.01) | 0.04 (0.01) | 0.04 (0.01) | 0.04 (0.01) | 0.05 (0.01) | 0.03 (0.01) | 0.03 (0.01) | 0.03 (0.01) |
| a0.5_100r | 0.03 (0.03) | 0.03 (0.03) | 0.04 (0.05) | 0.03 (0.03) | 0.05 (0.06) | 0.04 (0.03) | 0.05 (0.06) | 0.03 (0.02) | 0.03 (0.02) | 0.04 (0.04) |

### norm

| model | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | 3.41 (1.01) | 3.65 (0.95) | 3.95 (1.00) | 4.11 (1.01) | 3.67 (0.87) | 3.64 (0.97) | 3.89 (1.10) | 3.63 (1.14) | 3.26 (1.06) | 3.88 (1.30) |
| a1.0_20r | 3.42 (0.82) | 3.78 (1.01) | 3.76 (0.93) | 4.24 (0.91) | 3.64 (0.87) | 3.80 (0.86) | 3.88 (0.91) | 3.54 (0.87) | 3.42 (1.07) | 3.67 (1.02) |
| a0.5_20r | 3.24 (1.06) | 4.03 (1.11) | 3.81 (1.08) | 4.00 (1.09) | 3.97 (0.83) | 4.08 (0.84) | 4.35 (0.90) | 3.86 (0.98) | 3.33 (1.08) | 4.70 (1.15) |
| a0.3_20r | 3.29 (0.71) | 3.38 (0.77) | 4.05 (0.96) | 3.50 (0.86) | 3.07 (0.73) | 3.45 (0.80) | 3.95 (0.92) | 2.87 (0.71) | 3.10 (0.74) | 3.78 (0.97) |
| a0.2_20r | 3.70 (0.94) | 3.33 (1.03) | 3.32 (0.95) | 3.94 (1.02) | 3.66 (0.99) | 3.52 (0.88) | 4.75 (1.20) | 3.39 (0.93) | 3.87 (0.84) | 4.51 (1.54) |
| a0.1_20r | 4.10 (0.83) | 3.36 (0.82) | 4.05 (0.59) | 3.69 (0.60) | 4.09 (0.49) | 3.70 (0.80) | 3.87 (0.35) | 3.14 (0.74) | 3.92 (0.69) | 3.09 (0.75) |
| a0.5_100r | 3.45 (1.23) | 3.52 (1.39) | 3.92 (1.94) | 3.66 (1.53) | 4.23 (2.24) | 3.68 (1.42) | 4.40 (2.18) | 3.42 (1.19) | 3.46 (1.20) | 3.78 (1.61) |

### kappa

| model | airplane | automobile | bird | cat | deer | dog | frog | horse | ship | truck |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | 309.26 (88.76) | 317.44 (79.24) | 311.41 (99.42) | 329.37 (105.58) | 264.16 (87.41) | 301.06 (100.68) | 272.89 (78.39) | 299.32 (91.83) | 288.87 (80.06) | 301.78 (91.81) |
| a1.0_20r | 299.15 (79.52) | 315.73 (75.48) | 286.23 (82.92) | 326.54 (89.82) | 263.65 (78.75) | 306.26 (87.71) | 260.85 (72.84) | 296.53 (80.60) | 279.91 (74.01) | 295.49 (85.15) |
| a0.5_20r | 303.21 (88.64) | 308.14 (72.58) | 299.70 (86.36) | 309.97 (94.34) | 274.64 (78.67) | 321.53 (92.05) | 280.87 (67.73) | 333.74 (87.56) | 284.27 (74.96) | 291.81 (77.75) |
| a0.3_20r | 325.62 (77.12) | 353.37 (77.84) | 368.00 (92.63) | 326.82 (91.23) | 280.35 (77.40) | 329.27 (90.09) | 321.42 (82.37) | 280.04 (85.93) | 285.25 (73.05) | 321.28 (72.55) |
| a0.2_20r | 399.53 (99.72) | 347.36 (79.44) | 339.59 (93.52) | 400.17 (95.93) | 312.08 (75.61) | 345.14 (76.14) | 351.87 (92.40) | 358.35 (92.72) | 365.18 (73.43) | 336.05 (74.06) |
| a0.1_20r | 491.83 (108.07) | 402.60 (105.26) | 432.32 (101.86) | 348.66 (72.68) | 387.21 (90.64) | 394.24 (110.43) | 313.52 (75.70) | 358.91 (87.53) | 483.98 (97.24) | 354.01 (78.79) |
| a0.5_100r | 436.31 (73.61) | 430.81 (63.72) | 456.22 (77.25) | 424.80 (94.13) | 420.33 (91.92) | 420.00 (83.65) | 471.64 (69.53) | 397.73 (82.16) | 447.43 (67.42) | 423.62 (78.68) |

## Q2. Class-level accuracy vs class-level mean r

| model | rho(class mean r, class acc) | p | rho(class mean T, class acc) | p |
|---|---:|---:|---:|---:|
| a5.0_20r | +0.419 | 0.228 | -0.207 | 0.567 |
| a1.0_20r | +0.467 | 0.174 | -0.176 | 0.627 |
| a0.5_20r | +0.207 | 0.567 | -0.170 | 0.638 |
| a0.3_20r | +0.224 | 0.533 | -0.782 | 0.008 |
| a0.2_20r | +0.091 | 0.803 | -0.321 | 0.365 |
| a0.1_20r | -0.480 | 0.160 | +0.134 | 0.713 |
| a0.5_100r | +0.297 | 0.405 | -0.697 | 0.025 |

- The healthy models have weak **positive** rank correlations for r (higher/less negative r -> slightly better accuracy), but all p>0.15. The failed alpha=0.1 model has a weak **negative** correlation (-0.480, p=0.160). The mechanism 'classes with extreme r are the failing classes' is **not supported**: no model shows a significant class-level r-accuracy relationship. For T, alpha=0.3 (-0.782, p=0.008) and 100r alpha=0.5 (-0.697, p=0.025) do show significant negative correlations (higher T -> lower class accuracy), but this is not consistent across the other healthy models (5.0/1.0/0.5/0.2 are non-significant).

## Q3. Which classes drive alpha=0.1 between-class variance?

| class | mean r alpha=0.1 | mean r alpha=0.5 | contribution to between_var | accuracy alpha=0.1 |
|---|---:|---:|---:|---:|
| airplane | -474.31 | -291.63 | 29.03% | 0.3940 |
| automobile | -390.62 | -290.65 | 0.23% | 0.7900 |
| bird | -415.56 | -284.03 | 3.77% | 0.8890 |
| cat | -334.71 | -292.75 | 7.83% | 0.3630 |
| deer | -370.23 | -258.17 | 0.51% | 0.0000 |
| dog | -379.89 | -304.21 | 0.02% | 0.0810 |
| frog | -298.40 | -261.12 | 24.27% | 0.4790 |
| horse | -348.51 | -317.88 | 3.96% | 0.0090 |
| ship | -468.14 | -272.04 | 25.26% | 0.8390 |
| truck | -343.87 | -268.39 | 5.11% | 0.0000 |

- Top-3 contributing classes: **airplane, ship, frog** (29.0%, 25.3%, 24.3%).
- Their mean r at alpha=0.1: -474.31, -468.14, -298.40; their accuracy: 0.394, 0.839, 0.479.
- Worst accuracy classes at alpha=0.1: **deer, truck, horse** (acc 0.000, 0.000, 0.009; r -370.23, -343.87, -348.51).
- **No alignment:** the most extreme r classes (airplane, ship, frog) are not the worst-accuracy classes (deer, truck, horse). Ship has an extreme r (-468) but 0.839 accuracy; deer/truck have 0.000 accuracy but r -370/-344, far from the top contributors. The between-class variance is not a class-accuracy bias.

## Q4. Does T.f_ratio still give a perfect rank ordering?

| model | alpha | T.f_ratio | ID acc |
|---|---:|---:|---:|
| a5.0_20r | 5 | 0.066946 | 0.8641 |
| a1.0_20r | 1 | 0.070558 | 0.8582 |
| a0.5_20r | 0.5 | 0.192764 | 0.8464 |
| a0.3_20r | 0.3 | 0.140363 | 0.8217 |
| a0.2_20r | 0.2 | 0.194663 | 0.7104 |
| a0.1_20r | 0.1 | 0.522147 | 0.3844 |
| a0.5_100r | 0.5 | 0.029742 | 0.8676 |

- Six 20r models: Spearman(alpha, T.f_ratio) = **-0.943** (p=0.0048); Spearman(ID acc, T.f_ratio) = **-0.943** (p=0.0048).
- Perfect rank across six 20r: **False**. The intermediate alphas break strict monotonicity: alpha=0.3 (0.1404) is below alpha=0.5 (0.1928), and alpha=0.2 (0.1947) is nearly equal to alpha=0.5.
- Including 100r alpha=0.5 (7 points): Spearman(ID acc, T.f_ratio) = **-0.964** (p=0.00045). The 100r point fits the accuracy ordering (lowest T.f_ratio, highest acc), but alpha=0.5 has two different T.f_ratio values at 20r/100r.
- **Answer:** not perfect across six 20r models (-0.943, not -1.00); the intermediate alpha=0.3/0.2 break strict monotonicity. It remains a very strong rank diagnostic, and the 7-point accuracy correlation is -0.964.

## Verdict

The subject-bias diagnostic is **threshold-like/accelerating, not a smooth continuous diagnostic**. `r.between_var` is flat/low at alpha=5.0/1.0/0.5 (~331-373), doubles at alpha=0.3/0.2 (~692-694), and jumps 4.2x to 2908 at alpha=0.1. The alpha=0.2 model is already elevated (~2x healthy), so the transition starts before the final cliff, but the dominant break is at alpha=0.1. It separates the failed model from all healthy models, but it does **not** track class-level accuracy (Q2 non-significant; Q3 top extreme classes are not the worst classes). It is a class-conditional score-field/sharpness signature, not a direct explanation of which classes fail. `T.f_ratio` is a strong but not perfect rank diagnostic (-0.943 across six 20r; -0.964 with 100r).

## Caveats

- One seed per model; six 20r points + one 100r reference; CIFAR-10 only.
- Alpha and ID accuracy are perfectly rank-correlated across the six 20r points (the grid was chosen to span the cliff), so Spearman(alpha, statistic) and Spearman(acc, statistic) coincide; this design cannot separate 'heterogeneity diagnostic' from 'accuracy diagnostic'.
- Per-class means use 1000 test images per class; class difficulty/intrinsic visual properties can contribute, not only federation heterogeneity.
- The 100r alpha=0.5 point has a different round count and is shown as a reference, not in the six-point alpha Spearman.
- No training; all numbers from `results/subject_bias_across_alpha.json`.
