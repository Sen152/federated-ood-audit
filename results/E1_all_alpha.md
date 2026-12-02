# E1 across all alphas: score x alpha x OOD

Source: `results/E1_all_alpha.json`. Same E1 protocol as `E1_a0.5_20r.json` / `E1_a0.1_20r.json`; inference only, existing checkpoints; probe=64, seed 0. Scores are higher=OOD; `trace_raw`/`raw_sum` directions can flip with alpha.

## Master table

| alpha | score | SVHN AUROC | SVHN FPR95 | C100 AUROC | C100 FPR95 |
|---:|---|---:|---:|---:|---:|
| 5 | norm(s) | 0.9343 | 0.7230 | 0.7662 | 0.2097 |
| 5 | tr(J) raw | 0.0667 | 0.0009 | 0.2484 | 0.0028 |
| 5 | raw sum | 0.0715 | 0.0007 | 0.2659 | 0.0081 |
| 5 | z-sum raw | 0.6788 | 0.1245 | 0.4893 | 0.1168 |
| 5 | z-sum kappa | 0.9419 | 0.7549 | 0.7845 | 0.2426 |
| 5 | T | 0.8579 | 0.1245 | 0.6761 | 0.1168 |
| 5 | T+KDE | 0.8331 | 0.1197 | 0.5949 | 0.1161 |
| 5 | Energy | 0.9422 | 0.7606 | 0.8367 | 0.3249 |
| 5 | -MSP | 0.9280 | 0.6466 | 0.8334 | 0.2816 |
| 1 | norm(s) | 0.7691 | 0.2338 | 0.7180 | 0.1884 |
| 1 | tr(J) raw | 0.3862 | 0.0424 | 0.2729 | 0.0052 |
| 1 | raw sum | 0.4012 | 0.0439 | 0.2874 | 0.0094 |
| 1 | z-sum raw | 0.7322 | 0.0393 | 0.4657 | 0.1127 |
| 1 | z-sum kappa | 0.6891 | 0.2436 | 0.7498 | 0.2211 |
| 1 | T | 0.8072 | 0.0407 | 0.6156 | 0.1139 |
| 1 | T+KDE | 0.7654 | 0.0407 | 0.5622 | 0.1139 |
| 1 | Energy | 0.9392 | 0.7319 | 0.8364 | 0.3194 |
| 1 | -MSP | 0.9457 | 0.7177 | 0.8281 | 0.2958 |
| 0.5 | norm(s) | 0.8790 | 0.3609 | 0.7006 | 0.1888 |
| 0.5 | tr(J) raw | 0.1769 | 0.0002 | 0.2853 | 0.0061 |
| 0.5 | raw sum | 0.2001 | 0.0005 | 0.3101 | 0.0225 |
| 0.5 | z-sum raw | 0.6053 | 0.0890 | 0.4626 | 0.1292 |
| 0.5 | z-sum kappa | 0.8757 | 0.3903 | 0.7432 | 0.2156 |
| 0.5 | T | 0.7927 | 0.1028 | 0.6049 | 0.1339 |
| 0.5 | T+KDE | 0.7342 | 0.1023 | 0.5277 | 0.1336 |
| 0.5 | Energy | 0.9215 | 0.5929 | 0.8228 | 0.2897 |
| 0.5 | -MSP | 0.9189 | 0.5603 | 0.8215 | 0.2779 |
| 0.3 | norm(s) | 0.7661 | 0.0577 | 0.6715 | 0.1616 |
| 0.3 | tr(J) raw | 0.2957 | 0.0001 | 0.3124 | 0.0158 |
| 0.3 | raw sum | 0.3027 | 0.0000 | 0.3232 | 0.0209 |
| 0.3 | z-sum raw | 0.5314 | 0.0078 | 0.4367 | 0.0987 |
| 0.3 | z-sum kappa | 0.7416 | 0.0663 | 0.6971 | 0.1888 |
| 0.3 | T | 0.7267 | 0.0116 | 0.5922 | 0.1063 |
| 0.3 | T+KDE | 0.6553 | 0.0116 | 0.5375 | 0.1063 |
| 0.3 | Energy | 0.8984 | 0.4902 | 0.8053 | 0.2848 |
| 0.3 | -MSP | 0.8937 | 0.4433 | 0.8110 | 0.2623 |
| 0.2 | norm(s) | 0.5313 | 0.0017 | 0.6646 | 0.1378 |
| 0.2 | tr(J) raw | 0.6407 | 0.0143 | 0.3840 | 0.0329 |
| 0.2 | raw sum | 0.6449 | 0.0056 | 0.4024 | 0.0587 |
| 0.2 | z-sum raw | 0.6937 | 0.0018 | 0.4939 | 0.1205 |
| 0.2 | z-sum kappa | 0.4040 | 0.0005 | 0.6822 | 0.1484 |
| 0.2 | T | 0.6260 | 0.0018 | 0.6201 | 0.1199 |
| 0.2 | T+KDE | 0.5837 | 0.0017 | 0.5927 | 0.1200 |
| 0.2 | Energy | 0.9014 | 0.4161 | 0.7976 | 0.2632 |
| 0.2 | -MSP | 0.8734 | 0.3686 | 0.7821 | 0.2441 |
| 0.1 | norm(s) | 0.8727 | 0.5993 | 0.5252 | 0.0620 |
| 0.1 | tr(J) raw | 0.1431 | 0.0002 | 0.5640 | 0.0487 |
| 0.1 | raw sum | 0.1483 | 0.0001 | 0.5678 | 0.0458 |
| 0.1 | z-sum raw | 0.7157 | 0.0212 | 0.6095 | 0.0716 |
| 0.1 | z-sum kappa | 0.8801 | 0.5640 | 0.4802 | 0.0598 |
| 0.1 | T | 0.7435 | 0.0002 | 0.5844 | 0.0644 |
| 0.1 | T+KDE | 0.6031 | 0.0002 | 0.5205 | 0.0524 |
| 0.1 | Energy | 0.3025 | 0.0014 | 0.6288 | 0.0804 |
| 0.1 | -MSP | 0.3616 | 0.0002 | 0.6362 | 0.0970 |

## Energy vs alpha

| alpha | SVHN AUROC | SVHN FPR95 | C100 AUROC | C100 FPR95 |
|---:|---:|---:|---:|---:|
| 5 | 0.9422 | 0.7606 | 0.8367 | 0.3249 |
| 1 | 0.9392 | 0.7319 | 0.8364 | 0.3194 |
| 0.5 | 0.9215 | 0.5929 | 0.8228 | 0.2897 |
| 0.3 | 0.8984 | 0.4902 | 0.8053 | 0.2848 |
| 0.2 | 0.9014 | 0.4161 | 0.7976 | 0.2632 |
| 0.1 | 0.3025 | 0.0014 | 0.6288 | 0.0804 |

- SVHN Energy: 0.942, 0.939, 0.921, 0.898, **0.901**, **0.302**. It declines gently to alpha=0.2 then **cliffs at alpha=0.1**; it crosses 0.5 only between 0.2 and 0.1. alpha=0.3/0.2 are already ~0.04-0.05 below 5.0 but still strong.
- C100 Energy: 0.837, 0.836, 0.823, 0.805, 0.798, **0.629**. No collapse below 0.5; a gentle decline, still 0.629 at alpha=0.1.
- **Is the collapse monotone? No: it is a one-point SVHN cliff at alpha=0.1.**

## Geometry vs alpha

| alpha | norm(s) SVHN | T SVHN | z-sum kappa SVHN | norm(s) C100 | T C100 | z-sum kappa C100 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.9343 | 0.8579 | 0.9419 | 0.7662 | 0.6761 | 0.7845 |
| 1 | 0.7691 | 0.8072 | 0.6891 | 0.7180 | 0.6156 | 0.7498 |
| 0.5 | 0.8790 | 0.7927 | 0.8757 | 0.7006 | 0.6049 | 0.7432 |
| 0.3 | 0.7661 | 0.7267 | 0.7416 | 0.6715 | 0.5922 | 0.6971 |
| 0.2 | 0.5313 | 0.6260 | 0.4040 | 0.6646 | 0.6201 | 0.6822 |
| 0.1 | 0.8727 | 0.7435 | 0.8801 | 0.5252 | 0.5844 | 0.4802 |

- `norm(s)`: worst-case SVHN AUROC **0.5313** at alpha=0.2; 5/6 alphas >=0.7.
- `T`: worst-case SVHN AUROC **0.6260** at alpha=0.2; 5/6 alphas >=0.7.
- `z-sum kappa`: worst-case SVHN AUROC **0.4040** at alpha=0.2; 4/6 alphas >=0.7.
- **No, norm and z-sum-kappa do not stay usable at every alpha.** At alpha=0.2, norm=0.531 and z-sum-kappa=0.404 (near/below chance); they recover at alpha=0.1 (0.873/0.880). T is the only one that stays >0.6 at every alpha, but its worst case is 0.626 at alpha=0.2 and it is never the best score.

## Ranks (1=best AUROC per alpha)

| score | SVHN a=5.0 | SVHN a=1.0 | SVHN a=0.5 | SVHN a=0.3 | SVHN a=0.2 | SVHN a=0.1 | C100 a=5.0 | C100 a=1.0 | C100 a=0.5 | C100 a=0.3 | C100 a=0.2 | C100 a=0.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| norm(s) | 3 | 4 | 3 | 3 | 8 | 2 | 4 | 4 | 4 | 4 | 4 | 7 |
| tr(J) raw | 9 | 9 | 9 | 9 | 5 | 9 | 9 | 9 | 9 | 9 | 9 | 6 |
| raw sum | 8 | 8 | 8 | 8 | 4 | 8 | 8 | 8 | 8 | 8 | 8 | 5 |
| z-sum raw | 7 | 6 | 7 | 7 | 3 | 4 | 7 | 7 | 7 | 7 | 7 | 3 |
| z-sum kappa | 2 | 7 | 4 | 4 | 9 | 1 | 3 | 3 | 3 | 3 | 3 | 9 |
| T | 5 | 3 | 5 | 5 | 6 | 3 | 5 | 5 | 5 | 5 | 5 | 4 |
| T+KDE | 6 | 5 | 6 | 6 | 7 | 5 | 6 | 6 | 6 | 6 | 6 | 8 |
| Energy | 1 | 2 | 1 | 1 | 1 | 7 | 1 | 1 | 1 | 2 | 1 | 2 |
| -MSP | 4 | 1 | 2 | 2 | 2 | 6 | 2 | 2 | 2 | 1 | 2 | 1 |

- Energy SVHN rank: 1, 2, 1, 1, 1, **7**. It is best/tied at 5.0-0.2; at alpha=0.1 it falls below norm/T/z-sum-kappa/MSP (only trace_raw/raw_sum are lower, and those are direction-flipped). C100 Energy rank: 1,1,1,1,1,2 (still second at 0.1). The crossover is at **alpha=0.1 on SVHN only**.
- The geometry scores are not the consistent winners: at alpha=0.2 norm and z-sum-kappa are near/below chance, while Energy is still 0.901. At alpha=0.1 the order flips. This is a double crossover, not a monotone trend.

## FPR95 direction at alpha=0.1

- Energy alpha=0.1 SVHN: AUROC **0.3025**, FPR95 **0.0014**. The failure is **never alarm** (almost no OOD above the ID 95th percentile), not always alarm.
- C100: AUROC 0.6288, FPR95 0.0804; no such failure.
- At alpha=0.2 SVHN FPR95=0.416; at alpha=0.5 0.593. The 0.001 at 0.1 is a regime flip.

## Within-alpha score spread

| alpha | SVHN spread (max-min) | SVHN max/min | C100 spread | C100 max/min |
|---:|---:|---|---:|---|
| 5 | 0.8755 | Energy / tr(J) raw | 0.5883 | Energy / tr(J) raw |
| 1 | 0.5595 | -MSP / tr(J) raw | 0.5635 | Energy / tr(J) raw |
| 0.5 | 0.7445 | Energy / tr(J) raw | 0.5376 | Energy / tr(J) raw |
| 0.3 | 0.6028 | Energy / tr(J) raw | 0.4986 | -MSP / tr(J) raw |
| 0.2 | 0.4973 | Energy / z-sum kappa | 0.4136 | Energy / tr(J) raw |
| 0.1 | 0.7370 | z-sum kappa / tr(J) raw | 0.1560 | -MSP / z-sum kappa |

- SVHN spread: 0.875, 0.560, 0.744, 0.602, 0.497, 0.737; C100: 0.589, 0.563, 0.538, 0.499, 0.414, 0.156. **Not monotonically increasing**; on C100 it decreases with heterogeneity. Score choice matters at every alpha, but heterogeneity does not monotonically increase the spread.

## 100r alpha=0.5 consistency

| score | 20r SVHN | 100r SVHN | 20r C100 | 100r C100 |
|---|---:|---:|---:|---:|
| norm(s) | 0.8790 | 0.8856 | 0.7006 | 0.7357 |
| T | 0.7927 | 0.8714 | 0.6049 | 0.6653 |
| z-sum kappa | 0.8757 | 0.8572 | 0.7432 | 0.7796 |
| Energy | 0.9215 | 0.9191 | 0.8228 | 0.8495 |
| -MSP | 0.9189 | 0.9133 | 0.8215 | 0.8445 |

- 100r alpha=0.5 is consistent with 20r alpha=0.5: Energy 0.919 vs 0.921 SVHN, 0.850 vs 0.823 C100; norm 0.886 vs 0.879; T 0.871 vs 0.793; z-sum-kappa 0.857 vs 0.876. No anomaly.

## Blunt verdict

**The hypothesis is not supported as a monotone/threshold phenomenon; it is a one-point artifact at alpha=0.1 on SVHN.** Energy and MSP are the best scores from alpha=5.0 through 0.2 and only invert at alpha=0.1 (SVHN AUROC 0.302, FPR95 0.001 = never alarm); C100 shows no inversion (Energy 0.629 at 0.1, above chance and near MSP 0.636). Feature geometry does **not** uniformly survive: norm and z-sum-kappa collapse at alpha=0.2 (0.531/0.404) and recover at 0.1; T is the only geometry score >0.6 at every alpha, but its worst case is 0.626 and it is never best. The alpha=0.1 SVHN inversion is real and dramatic (Energy 0.302 vs z-sum-kappa 0.880, norm 0.873, T 0.744), but it is isolated: not monotone in alpha, not present on C100, and accompanied by a geometry failure at 0.2. Do not build the pivot on 'logit scores invert while geometry survives' as stated.

## Caveats

- Six 20r alphas + one 100r reference; one seed; two OOD sets (SVHN far-OOD, C100 near-OOD).
- `trace_raw`/`raw_sum` AUROC directions flip with alpha; the table uses higher=OOD as in E1, so their low values are partly direction artifacts. The Energy/geometry conclusions do not depend on them.
- CIFAR-100 may be semantically close to CIFAR-10; the SVHN collapse may not generalize to other far-OOD sets.
- No training; all numbers from `results/E1_all_alpha.json`.
