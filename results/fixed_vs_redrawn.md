# Fixed partition vs redrawn partition at alpha=0.5 (20r)

Source: `results/fixed_vs_redrawn.json`. FIXED = dataset_seed 21, training seeds 0/1/2; REDRAWN = dataset_seeds 21/22/23, seeds 0/1/2. Seed0 shared. n=3 per group, std df=2; ranges are reported because n is small.

## ID accuracy

| group | seeds | ID acc mean +/- std | range |
|---|---|---:|---:|
| FIXED | 0.8464, 0.8410, 0.8450 | 0.8441 +/- 0.0028 | 0.0054 |
| REDRAWN | 0.8464, 0.8458, 0.8443 | 0.8455 +/- 0.0011 | 0.0021 |

## FIXED vs REDRAWN, every score x OOD

| OOD | score | FIXED mean | FIXED std | FIXED range | REDRAWN mean | REDRAWN std | REDRAWN range | ratio | partition var | partition frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| svhn | norm(s) | 0.7777 | 0.0905 | 0.1742 | 0.7400 | 0.1637 | 0.3195 | 1.81 | 0.01863 | 0.695 |
| svhn | tr(J) raw | 0.3370 | 0.1398 | 0.2583 | 0.3244 | 0.1462 | 0.2924 | 1.05 | 0.00183 | 0.086 |
| svhn | raw sum | 0.3553 | 0.1359 | 0.2526 | 0.3396 | 0.1366 | 0.2729 | 1.01 | 0.00019 | 0.010 |
| svhn | z-sum raw | 0.6267 | 0.0212 | 0.0424 | 0.6022 | 0.0124 | 0.0242 | 0.59 | 0.00000 | 0.000 |
| svhn | z-sum kappa | 0.7296 | 0.1280 | 0.2386 | 0.7198 | 0.1689 | 0.3354 | 1.32 | 0.01214 | 0.426 |
| svhn | T | 0.7540 | 0.0424 | 0.0841 | 0.7068 | 0.1005 | 0.1964 | 2.37 | 0.00830 | 0.822 |
| svhn | T+KDE | 0.6695 | 0.0608 | 0.1207 | 0.6285 | 0.1333 | 0.2554 | 2.19 | 0.01406 | 0.792 |
| svhn | Energy | 0.9045 | 0.0314 | 0.0555 | 0.9288 | 0.0144 | 0.0258 | 0.46 | 0.00000 | 0.000 |
| svhn | -MSP | 0.9129 | 0.0189 | 0.0362 | 0.9205 | 0.0104 | 0.0206 | 0.55 | 0.00000 | 0.000 |
| cifar100 | norm(s) | 0.7048 | 0.0217 | 0.0427 | 0.6795 | 0.0211 | 0.0422 | 0.97 | 0.00000 | 0.000 |
| cifar100 | tr(J) raw | 0.2895 | 0.0191 | 0.0376 | 0.3002 | 0.0133 | 0.0253 | 0.69 | 0.00000 | 0.000 |
| cifar100 | raw sum | 0.3116 | 0.0213 | 0.0424 | 0.3195 | 0.0100 | 0.0199 | 0.47 | 0.00000 | 0.000 |
| cifar100 | z-sum raw | 0.4661 | 0.0033 | 0.0064 | 0.4627 | 0.0010 | 0.0020 | 0.31 | 0.00000 | 0.000 |
| cifar100 | z-sum kappa | 0.7407 | 0.0222 | 0.0441 | 0.7223 | 0.0188 | 0.0364 | 0.85 | 0.00000 | 0.000 |
| cifar100 | T | 0.6103 | 0.0085 | 0.0151 | 0.5815 | 0.0264 | 0.0520 | 3.12 | 0.00063 | 0.897 |
| cifar100 | T+KDE | 0.5276 | 0.0037 | 0.0075 | 0.5228 | 0.0134 | 0.0253 | 3.58 | 0.00016 | 0.922 |
| cifar100 | Energy | 0.8241 | 0.0073 | 0.0145 | 0.8269 | 0.0105 | 0.0197 | 1.43 | 0.00006 | 0.509 |
| cifar100 | -MSP | 0.8193 | 0.0027 | 0.0051 | 0.8214 | 0.0064 | 0.0127 | 2.39 | 0.00003 | 0.825 |

## Decision numbers

- Max std across all scores/OOD: **FIXED 0.1398** (trace_raw/svhn), **REDRAWN 0.1689** (zsum_kappa/svhn).
- Max std across key scores (Energy/norm/T/z-sum-kappa): FIXED **0.1280**, REDRAWN **0.1689**.
- **FIXED is not ~0.01; the max is ~0.14 (14 AUROC points), the same order as REDRAWN ~0.17.** Training seed alone is sufficient to produce large OOD-metric variance.
- Partition contribution is score-dependent. On SVHN, norm/T/T+KDE show ratios 1.8-2.4 and partition fractions ~0.69-0.82; z-sum-kappa ratio 1.32, fraction ~0.43; Energy/MSP ratios <1 (partition fraction 0; fixed variance is already larger). On C100 the absolute std is small (0.001-0.026), but T/T+KDE/MSP show ratios 2.4-3.6 and partition fractions 0.83-0.92; Energy/norm/z-sum-kappa are ~0.85-1.43 with partition fraction 0-0.51.
- **Verdict: the partition-dominance story is dead as the main/universal explanation.** Seed alone produces ~14-17 AUROC points of variance; the partition adds a secondary, score-specific component for feature norm/T (and C100 T/T+KDE/MSP), not for Energy/MSP on SVHN. The FOOGD lower-end +/-0.18 is consistent with seed-alone variance; the extreme 0.78 is not reproduced here.

## One-line recommendation

**Do not spend the remaining 4 fixed-partition runs for the main claim.** The probe already shows fixed-partition max std ~0.14; the partition story is not dominant. If a precise partition fraction for norm/T is needed, 4 more fixed seeds would tighten the estimate, but it is not necessary for the decision.

## Caveats

- n=3 per group, std df=2; ranges are reported; do not over-precisify ratios.
- alpha=0.5, 20r, one architecture, two OOD sets; E1 eval seed 0.
- Partition variance = max(0, sigma_redrawn^2 - sigma_fixed^2); partition fraction = partition_var / sigma_redrawn^2. Negative differences are clamped to 0.
- No training beyond the 2 approved fixed-partition runs; preserved JSONs untouched.
