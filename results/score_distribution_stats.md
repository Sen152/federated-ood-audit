# Score-field distribution statistics (5 paper-recipe Fourier models)

Source: `results/score_distribution_stats.json`. Inference only; existing checkpoints; clean CIFAR-10 test, ImageNet mean/std, probe=64.

Definitions: `r = ||s||^2 + tr(J)`, `T = ||s||^2 / max(-tr(J), eps)`, `norm = ||s||`, `kappa = -tr(J)`. `skew` and `kurtosis` are sample skewness and **excess** kurtosis. `class_mean_std` = std of the 10 per-class means; `within_class_std_mean` = mean of the 10 within-class stds.

Models: a5.0_20r / a1.0_20r / a0.5_20r / a0.1_20r / a0.5_100r. The failed model is 20r alpha=0.1 (ID acc 0.3844); all others are healthy (0.846-0.868).

## 1. Distribution summary (ID CIFAR-10 test)

| model | acc | stat | mean | std | IQR | skew | excess kurt | q05 | q50 | q95 | CV |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | 0.8641 | r | -284.6446 | 87.7882 | 106.6033 | -1.171 | 2.116 | -450.6013 | -267.9348 | -173.4108 | 0.308 |
| a5.0_20r | 0.8641 | T | 0.0494 | 0.0266 | 0.0246 | 2.688 | 12.161 | 0.0223 | 0.0435 | 0.0966 | 0.538 |
| a5.0_20r | 0.8641 | norm | 3.7090 | 1.0741 | 1.3779 | 0.968 | 1.175 | 2.3086 | 3.5273 | 5.7500 | 0.290 |
| a5.0_20r | 0.8641 | kappa | 299.5546 | 92.6878 | 112.9476 | 1.198 | 2.168 | 183.1777 | 281.2465 | 475.5917 | 0.309 |
| a1.0_20r | 0.8582 | r | -278.3171 | 79.4103 | 99.3633 | -1.041 | 1.703 | -425.8924 | -264.2229 | -174.8649 | 0.285 |
| a1.0_20r | 0.8582 | T | 0.0504 | 0.0249 | 0.0235 | 2.549 | 11.583 | 0.0246 | 0.0446 | 0.0965 | 0.495 |
| a1.0_20r | 0.8582 | norm | 3.7150 | 0.9588 | 1.1754 | 1.086 | 1.687 | 2.4650 | 3.5413 | 5.5444 | 0.258 |
| a1.0_20r | 0.8582 | kappa | 293.0374 | 83.3148 | 104.9447 | 1.075 | 1.756 | 185.7472 | 277.7116 | 448.8263 | 0.284 |
| a0.5_20r | 0.8464 | r | -284.0639 | 80.7375 | 98.9090 | -1.108 | 1.832 | -436.1814 | -268.9497 | -180.9648 | 0.284 |
| a0.5_20r | 0.8464 | T | 0.0561 | 0.0326 | 0.0297 | 3.222 | 19.982 | 0.0232 | 0.0490 | 0.1113 | 0.580 |
| a0.5_20r | 0.8464 | norm | 3.9367 | 1.0972 | 1.2470 | 1.263 | 3.491 | 2.4347 | 3.8103 | 5.8735 | 0.279 |
| a0.5_20r | 0.8464 | kappa | 300.7656 | 84.3363 | 103.5922 | 1.145 | 1.898 | 194.4063 | 284.4649 | 460.5419 | 0.280 |
| a0.1_20r | 0.3844 | r | -382.4945 | 105.0087 | 149.6649 | -0.690 | -0.138 | -579.6695 | -360.0016 | -243.0242 | 0.275 |
| a0.1_20r | 0.3844 | T | 0.0362 | 0.0119 | 0.0175 | 0.301 | -0.522 | 0.0179 | 0.0353 | 0.0573 | 0.330 |
| a0.1_20r | 0.3844 | norm | 3.7022 | 0.7729 | 1.0256 | -0.126 | -0.184 | 2.3451 | 3.7918 | 4.9445 | 0.209 |
| a0.1_20r | 0.3844 | kappa | 396.7981 | 108.8503 | 153.2189 | 0.719 | -0.080 | 253.7420 | 372.9216 | 602.6488 | 0.274 |
| a0.5_100r | 0.8676 | r | -416.0439 | 73.5547 | 103.1793 | 0.037 | -0.271 | -535.4661 | -416.5212 | -293.5961 | 0.177 |
| a0.5_100r | 0.8676 | T | 0.0363 | 0.0398 | 0.0129 | 5.261 | 32.930 | 0.0159 | 0.0267 | 0.0904 | 1.096 |
| a0.5_100r | 0.8676 | norm | 3.7522 | 1.6681 | 1.0112 | 3.619 | 16.577 | 2.4178 | 3.3697 | 6.6523 | 0.445 |
| a0.5_100r | 0.8676 | kappa | 432.9056 | 81.3115 | 109.9211 | 0.206 | 0.191 | 301.7319 | 430.6399 | 567.3641 | 0.188 |

## 2. E1 AUROC / FPR95 (higher=OOD convention)

`best dir` notes when the opposite direction would rank better; `r` is usually lower=OOD, `T`/`norm` are higher=OOD.

| model | stat | SVHN AUROC | SVHN FPR95 | C100 AUROC | C100 FPR95 | best dir (SVHN/C100) |
|---|---|---:|---:|---:|---:|---|
| a5.0_20r | r | 0.0719 | 0.0007 | 0.2660 | 0.0081 | lower=OOD / lower=OOD |
| a5.0_20r | T | 0.8596 | 0.1664 | 0.6749 | 0.1230 | higher=OOD / higher=OOD |
| a5.0_20r | norm | 0.9345 | 0.7235 | 0.7653 | 0.2101 | higher=OOD / higher=OOD |
| a5.0_20r | kappa | 0.9330 | 0.7019 | 0.7513 | 0.2095 | higher=OOD / higher=OOD |
| a1.0_20r | r | 0.4011 | 0.0440 | 0.2870 | 0.0093 | lower=OOD / lower=OOD |
| a1.0_20r | T | 0.8080 | 0.0444 | 0.6174 | 0.1178 | higher=OOD / higher=OOD |
| a1.0_20r | norm | 0.7709 | 0.2346 | 0.7198 | 0.1889 | higher=OOD / higher=OOD |
| a1.0_20r | kappa | 0.6140 | 0.1888 | 0.7275 | 0.1827 | higher=OOD / higher=OOD |
| a0.5_20r | r | 0.2042 | 0.0005 | 0.3148 | 0.0220 | lower=OOD / lower=OOD |
| a0.5_20r | T | 0.7962 | 0.1136 | 0.6057 | 0.1376 | higher=OOD / higher=OOD |
| a0.5_20r | norm | 0.8801 | 0.3723 | 0.7009 | 0.1925 | higher=OOD / higher=OOD |
| a0.5_20r | kappa | 0.8195 | 0.3207 | 0.7104 | 0.1603 | higher=OOD / higher=OOD |
| a0.1_20r | r | 0.1470 | 0.0001 | 0.5663 | 0.0472 | lower=OOD / higher=OOD |
| a0.1_20r | T | 0.7427 | 0.0002 | 0.5827 | 0.0705 | higher=OOD / higher=OOD |
| a0.1_20r | norm | 0.8736 | 0.6035 | 0.5248 | 0.0634 | higher=OOD / higher=OOD |
| a0.1_20r | kappa | 0.8581 | 0.3634 | 0.4374 | 0.0503 | higher=OOD / lower=OOD |
| a0.5_100r | r | 0.2096 | 0.0000 | 0.2336 | 0.0024 | lower=OOD / lower=OOD |
| a0.5_100r | T | 0.8704 | 0.0023 | 0.6611 | 0.0995 | higher=OOD / higher=OOD |
| a0.5_100r | norm | 0.8837 | 0.0033 | 0.7319 | 0.1139 | higher=OOD / higher=OOD |
| a0.5_100r | kappa | 0.8082 | 0.0200 | 0.7783 | 0.2216 | higher=OOD / higher=OOD |

## 3. Per-class dispersion

| model | stat | class_mean_std | within_class_std_mean |
|---|---|---:|---:|
| a5.0_20r | r | 19.3285 | 85.4489 |
| a5.0_20r | T | 0.0070 | 0.0249 |
| a5.0_20r | norm | 0.2549 | 1.0404 |
| a5.0_20r | kappa | 19.8017 | 90.3175 |
| a1.0_20r | r | 20.3556 | 76.8772 |
| a1.0_20r | T | 0.0067 | 0.0235 |
| a1.0_20r | norm | 0.2441 | 0.9272 |
| a1.0_20r | kappa | 21.0438 | 80.7037 |
| a0.5_20r | r | 19.1849 | 78.3294 |
| a0.5_20r | T | 0.0138 | 0.0287 |
| a0.5_20r | norm | 0.4318 | 1.0119 |
| a0.5_20r | kappa | 18.5540 | 82.0405 |
| a0.1_20r | r | 56.8541 | 89.3034 |
| a0.1_20r | T | 0.0074 | 0.0096 |
| a0.1_20r | norm | 0.3816 | 0.6665 |
| a0.1_20r | kappa | 58.2613 | 92.8463 |
| a0.5_100r | r | 19.4104 | 70.7165 |
| a0.5_100r | T | 0.0071 | 0.0373 |
| a0.5_100r | norm | 0.3396 | 1.5936 |
| a0.5_100r | kappa | 20.9957 | 78.2496 |

## 3.5 Per-class dispersion / subject-bias statistics

ANOVA-like decomposition of the 10 CIFAR-10 class means, using the per-class means/stds already computed above (no new inference). Definitions: `between_var` = population variance of the 10 class means; `within_var` = mean of the 10 class variances (per-class std^2); `F_ratio = between_var / within_var`; `CV_class = sample std of class means / |mean of class means|`; `entropy` = Shannon entropy (nats) of |class means| normalized to sum 1; `entropy_norm = entropy/log(10)`. The analogy: `r` is the total score, each class mean is a subject score, between-class variance is the subject bias, within-class variance is the noise.

| model | stat | between_var | within_var | F_ratio | CV_class | entropy (nats) | entropy_norm | ID acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| a5.0_20r | r | 336.2316 | 7370.5374 | 0.0456 | 0.0679 | 2.3005 | 0.9991 | 0.8641 |
| a5.0_20r | T | 4.43e-05 | 6.61e-04 | 0.0669 | 0.1421 | 2.2934 | 0.9960 | 0.8641 |
| a5.0_20r | norm | 0.0585 | 1.0951 | 0.0534 | 0.0687 | 2.3004 | 0.9991 | 0.8641 |
| a5.0_20r | kappa | 352.8957 | 8238.1294 | 0.0428 | 0.0661 | 2.3006 | 0.9991 | 0.8641 |
| a1.0_20r | r | 372.9159 | 5933.0766 | 0.0629 | 0.0731 | 2.3002 | 0.9989 | 0.8582 |
| a1.0_20r | T | 4.09e-05 | 5.81e-04 | 0.0705 | 0.1338 | 2.2946 | 0.9966 | 0.8582 |
| a1.0_20r | norm | 0.0536 | 0.8657 | 0.0620 | 0.0657 | 2.3007 | 0.9992 | 0.8582 |
| a1.0_20r | kappa | 398.5566 | 6542.7953 | 0.0609 | 0.0718 | 2.3003 | 0.9990 | 0.8582 |
| a0.5_20r | r | 331.2551 | 6187.2854 | 0.0535 | 0.0675 | 2.3005 | 0.9991 | 0.8464 |
| a0.5_20r | T | 1.71e-04 | 8.89e-04 | 0.1926 | 0.2458 | 2.2759 | 0.9884 | 0.8464 |
| a0.5_20r | norm | 0.1678 | 1.0362 | 0.1619 | 0.1097 | 2.2971 | 0.9976 | 0.8464 |
| a0.5_20r | kappa | 309.8268 | 6802.7779 | 0.0455 | 0.0617 | 2.3009 | 0.9993 | 0.8464 |
| a0.1_20r | r | 2909.1465 | 8117.6763 | 0.3584 | 0.1486 | 2.2928 | 0.9957 | 0.3844 |
| a0.1_20r | T | 4.89e-05 | 9.37e-05 | 0.5223 | 0.2037 | 2.2843 | 0.9921 | 0.3844 |
| a0.1_20r | norm | 0.1311 | 0.4663 | 0.2810 | 0.1031 | 2.2977 | 0.9979 | 0.3844 |
| a0.1_20r | kappa | 3054.9457 | 8793.4500 | 0.3474 | 0.1468 | 2.2930 | 0.9958 | 0.3844 |
| a0.5_100r | r | 339.0858 | 5071.2016 | 0.0669 | 0.0467 | 2.3016 | 0.9996 | 0.8676 |
| a0.5_100r | T | 4.58e-05 | 0.0015 | 0.0298 | 0.1964 | 2.2858 | 0.9927 | 0.8676 |
| a0.5_100r | norm | 0.1038 | 2.6787 | 0.0388 | 0.0905 | 2.2990 | 0.9984 | 0.8676 |
| a0.5_100r | kappa | 396.7363 | 6214.8249 | 0.0638 | 0.0485 | 2.3015 | 0.9995 | 0.8676 |

### Subject-bias separation (failed 20r alpha=0.1 vs all healthy incl 100r)

| statistic | healthy mean +/- std | failed | z | outside healthy range | rho vs acc |
|---|---:|---:|---:|---|---:|
| r.between_var | 344.8721 +/- 18.9738 | 2909.1465 | +135.15 | True | -0.30 |
| kappa.between_var | 364.5038 +/- 42.1222 | 3054.9457 | +63.87 | True | -0.30 |
| r.f_ratio | 0.0572 +/- 0.0095 | 0.3584 | +31.57 | True | -0.30 |
| kappa.f_ratio | 0.0533 +/- 0.0106 | 0.3474 | +27.68 | True | -0.30 |
| kappa.entropy_norm | 0.9992 +/- 2.35e-04 | 0.9958 | -14.41 | True | +0.70 |
| kappa.entropy_nats | 2.3008 +/- 5.41e-04 | 2.2930 | -14.41 | True | +0.70 |
| r.entropy_norm | 0.9992 +/- 2.74e-04 | 0.9957 | -12.58 | True | +0.70 |
| r.entropy_nats | 2.3007 +/- 6.30e-04 | 2.2928 | -12.58 | True | +0.70 |
| kappa.cv_class_means | 0.0620 +/- 0.0099 | 0.1468 | +8.54 | True | -0.70 |
| r.cv_class_means | 0.0638 +/- 0.0117 | 0.1486 | +7.24 | True | -0.70 |
| T.f_ratio | 0.0900 +/- 0.0709 | 0.5223 | +6.10 | True | -1.00 |
| norm.f_ratio | 0.0790 +/- 0.0561 | 0.2810 | +3.60 | True | -1.00 |
| r.within_var | 6140.5252 +/- 948.9652 | 8117.6763 | +2.08 | True | -0.70 |
| kappa.within_var | 6949.6319 +/- 892.0481 | 8793.4500 | +2.07 | True | -0.70 |
| T.within_var | 9.17e-04 +/- 4.34e-04 | 9.37e-05 | -1.90 | True | +0.70 |
| norm.within_var | 1.4189 +/- 0.8455 | 0.4663 | -1.13 | True | +0.90 |
| norm.entropy_nats | 2.2993 +/- 0.0016 | 2.2977 | -0.98 | False | +0.50 |
| norm.entropy_norm | 0.9986 +/- 7.09e-04 | 0.9979 | -0.98 | False | +0.50 |
| norm.cv_class_means | 0.0837 +/- 0.0206 | 0.1031 | +0.94 | False | -0.50 |
| norm.between_var | 0.0959 +/- 0.0530 | 0.1311 | +0.66 | False | -0.50 |
| T.cv_class_means | 0.1795 +/- 0.0522 | 0.2037 | +0.46 | False | -0.50 |
| T.between_var | 7.56e-05 +/- 6.38e-05 | 4.89e-05 | -0.42 | False | -0.50 |
| T.entropy_nats | 2.2875 +/- 0.0086 | 2.2843 | -0.37 | False | +0.50 |
| T.entropy_norm | 0.9934 +/- 0.0037 | 0.9921 | -0.37 | False | +0.50 |

### Subject-bias answer

- **Best raw separator: `r.between_var`.** Healthy 344.87 +/- 18.97, failed 2909.15, z=+135.15 (about 8.4x). `kappa.between_var` is next (z=+63.87).
- **Best normalized separator: `r.f_ratio`.** Healthy 0.0572 +/- 0.0095, failed 0.3584, z=+31.57 (about 6.3x); `kappa.f_ratio` z=+27.68. The failed model's between-class variance rises much more than its within-class variance (r.within_var z=+2.08), so this is a class-level bias signal, not a noise increase.
- **`T.f_ratio` is the best T-based statistic by rank:** healthy 0.0900 +/- 0.0709, failed 0.5223, z=+6.10, Spearman(alpha-model, ID acc) = -1.00 (p=0.000). It orders all 5 models by accuracy, but its absolute separation is far smaller than `r.between_var`.
- **Within-class variance is not the separator:** failed `r.within_var`=8117.68 vs healthy 6140.53 +/- 948.97 (z=+2.08). The between-class term carries the signal.
- **Entropy is not practically useful.** `r.entropy_nats` healthy 2.3007 vs failed 2.2928 (z=-12.58), but the absolute difference is only 0.0079 nats; the z is inflated by the tiny healthy variance. `T.entropy_nats` z=-0.37, also not useful.
- **Better than global mean/variance?** Yes. With all healthy models, global mean(r) z=-1.00 (fails) and global std(r) z=+4.21; `r.between_var`/`r.f_ratio` are far stronger and have a direct subject-bias interpretation.
- **Caveats:** one failed model, one seed; per-class means can also reflect intrinsic class difficulty; the 100r model is a different round count. A 100r alpha=0.1 matched control would test whether the subject-bias signature is a stable alpha=0.1 failure marker or a 20r-budget artifact.
## 4. Separation: failed 20r alpha=0.1 vs healthy

### 4.1 Healthy group includes 100r alpha=0.5 (4 models)

| statistic | healthy mean +/- std | failed value | z | outside healthy range | Spearman vs acc (rho, p) |
|---|---:|---:|---:|---|---|
| r.class_mean_std | 19.5698 +/- 0.5321 | 56.8541 | +70.07 | True | -0.300 (p=0.624) |
| kappa.class_mean_std | 20.0988 +/- 1.1793 | 58.2613 | +32.36 | True | -0.300 (p=0.624) |
| r.iqr | 102.0137 +/- 3.6096 | 149.6649 | +13.20 | True | -0.100 (p=0.873) |
| kappa.iqr | 107.8514 +/- 4.3530 | 153.2189 | +10.42 | True | -0.100 (p=0.873) |
| kappa.std | 85.4126 +/- 5.0102 | 108.8503 | +4.68 | True | -0.700 (p=0.188) |
| T.q95 | 0.0987 +/- 0.0089 | 0.0573 | -4.66 | True | +0.100 (p=0.873) |
| r.std | 80.3727 +/- 5.8462 | 105.0087 | +4.21 | True | -0.700 (p=0.188) |
| T.within_class_std_mean | 0.0286 +/- 0.0062 | 0.0096 | -3.06 | True | +0.700 (p=0.188) |
| T.std | 0.0310 +/- 0.0067 | 0.0119 | -2.82 | True | +0.700 (p=0.188) |
| T.skew | 3.4301 +/- 1.2548 | 0.3008 | -2.49 | True | +0.700 (p=0.188) |
| r.q05 | -462.0353 +/- 49.9919 | -579.6695 | -2.35 | True | +0.100 (p=0.873) |
| kappa.q95 | 488.0810 +/- 53.9788 | 602.6488 | +2.12 | True | -0.100 (p=0.873) |
| norm.q95 | 5.9550 +/- 0.4843 | 4.9445 | -2.09 | True | +0.700 (p=0.188) |
| T.kurtosis | 19.1641 +/- 9.9446 | -0.5222 | -1.98 | True | +0.700 (p=0.188) |
| kappa.within_class_std_mean | 82.8278 +/- 5.2341 | 92.8463 | +1.91 | True | -0.700 (p=0.188) |

### 4.2 Healthy group is 20r only (3 models)

| statistic | healthy mean +/- std | failed value | z | outside healthy range | Spearman vs acc (rho, p) |
|---|---:|---:|---:|---|---|
| r.class_mean_std | 19.6230 +/- 0.6385 | 56.8541 | +58.31 | True | -0.300 (p=0.624) |
| r.q50 | -267.0358 +/- 2.4883 | -360.0016 | -37.36 | True | -0.100 (p=0.873) |
| kappa.class_mean_std | 19.7998 +/- 1.2449 | 58.2613 | +30.90 | True | -0.300 (p=0.624) |
| r.mean | -282.3419 +/- 3.4976 | -382.4945 | -28.63 | True | -0.300 (p=0.624) |
| kappa.q50 | 281.1410 +/- 3.3779 | 372.9216 | +27.17 | True | +0.100 (p=0.873) |
| kappa.mean | 297.7859 +/- 4.1566 | 396.7981 | +23.82 | True | +0.100 (p=0.873) |
| r.q95 | -176.4135 +/- 4.0080 | -243.0242 | -16.62 | True | +0.000 (p=1.000) |
| r.q05 | -437.5584 +/- 12.4119 | -579.6695 | -11.45 | True | +0.100 (p=0.873) |
| kappa.q05 | 187.7771 +/- 5.8831 | 253.7420 | +11.21 | True | +0.000 (p=1.000) |
| r.iqr | 101.6252 +/- 4.3171 | 149.6649 | +11.13 | True | -0.100 (p=0.873) |
| kappa.q95 | 461.6533 +/- 13.4173 | 602.6488 | +10.51 | True | -0.100 (p=0.873) |
| kappa.kurtosis | 1.9407 +/- 0.2094 | -0.0805 | -9.65 | True | +0.300 (p=0.624) |

## 5. Mean vs distribution shape (direct test)

`z` is (failed - healthy mean)/healthy std. `rho` is the Spearman correlation of the statistic with ID accuracy across the 5 models (n=5).

| statistic | z (all healthy) | z (20r-only healthy) | rho vs acc | outside healthy range (all) |
|---|---:|---:|---:|---|
| r.mean | -1.00 | -28.63 | -0.300 | False |
| r.std | +4.21 | +4.97 | -0.700 | True |
| r.iqr | +13.20 | +11.13 | -0.100 | True |
| r.skew | +0.23 | +6.42 | +0.100 | False |
| T.mean | -1.42 | -4.35 | +0.000 | True |
| T.std | -2.82 | -4.00 | +0.700 | True |
| T.iqr | -0.73 | -2.54 | -0.300 | False |
| T.skew | -2.49 | -7.08 | +0.700 | True |
| r.class_mean_std | +70.07 | +58.31 | -0.300 | True |
| T.class_mean_std | -0.38 | -0.45 | -0.500 | False |
| r.within_class_std_mean | +1.89 | +1.98 | -0.700 | True |
| T.within_class_std_mean | -3.06 | -5.95 | +0.700 | True |

## 6. Ratio T and sharp/smooth information

| model | mean_sq/mean_kappa | corr(sq, kappa) | Spearman(r, T) | T std | T skew | r class_mean_std |
|---|---:|---:|---:|---:|---:|---:|
| a5.0_20r | 0.0498 | 0.566 | -0.046 | 0.0266 | 2.688 | 19.3285 |
| a1.0_20r | 0.0502 | 0.512 | +0.076 | 0.0249 | 2.549 | 20.3556 |
| a0.5_20r | 0.0555 | 0.399 | +0.179 | 0.0326 | 3.222 | 19.1849 |
| a0.1_20r | 0.0360 | 0.688 | +0.072 | 0.0119 | 0.301 | 56.8541 |
| a0.5_100r | 0.0389 | 0.459 | -0.188 | 0.0398 | 5.261 | 19.4104 |

## 7. Answers

### 7.1 Three most discriminative statistics (all healthy incl 100r)

1. **`r.class_mean_std`**: healthy 19.5698 +/- 0.5321, failed 56.8541, z=+70.07, outside healthy range=True.
2. **`kappa.class_mean_std`**: healthy 20.0988 +/- 1.1793, failed 58.2613, z=+32.36, outside healthy range=True.
3. **`r.iqr`**: healthy 102.0137 +/- 3.6096, failed 149.6649, z=+13.20, outside healthy range=True.

Secondary separators: `kappa.iqr` (z=+10.4), `kappa.std` (z=+4.7), `T.q95` (z=-4.7), `r.std` (z=+4.2), `T.within_class_std_mean` (z=-3.1), `T.std` (z=-2.8), `T.skew` (z=-2.5).

### 7.2 Does variance/std/IQR/skew of r or T beat mean(r)?

- With all healthy models: mean(r) z=-1.00 (does **not** separate; 100r healthy has an even more negative mean r); mean(T) z=-1.42 (also weak; failed and 100r means are nearly equal).
- `std(r)` z=+4.21, `IQR(r)` z=+13.20, `skew(r)` z=+0.23; `std(T)` z=-2.82, `IQR(T)` z=-0.73, `skew(T)` z=-2.49.
- So **std/IQR of r** and **std/skew of T** separate better than their means; `skew(r)` and `IQR(T)` do not. At 20r-only, mean(r) is strong (z=-28.63) and mean(T) is moderate (z=-4.35), but both collapse when the healthy 100r model is included. The distributional/class-dispersion statistics are robust to that inclusion.

### 7.3 Does T or per-class dispersion preserve the sharp/smooth information?

- **Per-class dispersion of r is the standout:** `r.class_mean_std` healthy 19.5698 +/- 0.5321, failed 56.8541, z=+70.07.
- `T.class_mean_std` does **not** separate (z=-0.38); T normalizes away the class-dependent sharpness that makes r's per-class dispersion diagnostic. T's **global shape** does preserve some information: T.std z=-2.82, T.skew z=-2.49, T.q95 z=-4.66.
- Per-sample r and T are nearly uncorrelated (Spearman -0.19 to +0.18 across models), so T is not a monotone transform of r; it captures a different projection of the score field.
- The failed model has the highest `corr(sq, kappa)` (0.688) and the lowest T std (0.0119); healthy models have corr 0.40-0.57 and T std 0.025-0.040. Sharpness and smoothness co-vary more strongly in the failed model, compressing the ratio T while inflating the per-class dispersion of the sum r.

### 7.4 Does any statistic separate healthy vs failed?

- **Yes, several.** `r.class_mean_std` (z=+70.1), `kappa.class_mean_std` (z=+32.4), `r.iqr` (z=+13.2), `kappa.iqr` (z=+10.4), `kappa.std` (z=+4.7), `T.q95` (z=-4.7), `r.std` (z=+4.2), `T.within_class_std_mean` (z=-3.1), `T.std` (z=-2.8), `T.skew` (z=-2.5). The failed model is outside the healthy range for all of these (all-healthy group).
- But this is **one failed model**; the separation is descriptive, not a validated classifier. `r.class_mean_std` is the most promising because the healthy group is tightly clustered (19.2-20.4) and the failed value is 56.9.
- Caveat: the failed 20r alpha=0.1 still has strong SVHN OOD detection (norm 0.874, kappa 0.858, T 0.743) despite 0.384 classification accuracy. The distributional signature diagnoses **class-conditional score-field structure / classification failure**, not necessarily OOD detection failure. Do not overclaim that it predicts OOD performance.

### 7.5 Rank correlation across the 5 models vs raw separation

- The strongest rank correlations with ID accuracy across the 5 models are `norm.q50` (rho=-0.90, p=0.037), `norm.cv` (rho=+0.90), and `norm.within_class_std_mean` (rho=+0.90). However, their failed-vs-healthy z is only ~1.0-1.6, so they are driven by the 100r healthy model's norm distribution, not by the alpha=0.1 failure. They are not failure diagnostics.
- The statistics with the largest raw separation (`r.class_mean_std`, `kappa.class_mean_std`, `r.iqr`) have weaker rank correlation (rho -0.30 to -0.10) because the 100r healthy point is extreme on mean scale. For the healthy-vs-failed question, **raw separation is the safer criterion**; rank correlation across 5 points is dominated by the round-count difference.

### 7.6 Is a 100r alpha=0.1 matched control worth running?

- **Yes, if the team wants to pursue the distributional/class-dispersion line.** The current separation rests on a single failed model (20r alpha=0.1). A 100r alpha=0.1 run would test whether `r.class_mean_std` ~57 is a stable signature of the alpha=0.1 heterogeneity failure or a 20r-budget artifact. If 100r alpha=0.1 recovers accuracy and `r.class_mean_std` drops to ~20, the signature is budget-dependent; if it stays high, the signature is robust.
- **Extra seeds at 100r alpha=0.5 are less informative** for this question; the matched alpha=0.1 control is the cleaner test. Do not train without approval.

## 8. Caveats

- Five models, one failed, one seed per model; CIFAR-10 only; two OOD sets (SVHN/C100).
- Per-class dispersion uses 1000 test images per class; class difficulty and calibration can contribute, not only federation heterogeneity.
- `r` and `kappa` AUROC directions are model-dependent (often lower=OOD); the E1 table's higher=OOD convention is kept for comparability and the best direction is noted.
- The 100r alpha=0.5 is a different round count; including it in the healthy group is deliberate but makes mean(r)/mean(T) non-separating. The distributional statistics are the point of this analysis.
- No training; all numbers from `results/score_distribution_stats.json`.
