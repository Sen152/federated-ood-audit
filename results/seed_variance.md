# 3-seed variance experiment

Source: `results/seed_variance.json`. 20r paper recipe; seeds 0/1/2 with dataset_seed 21/22/23; E1 protocol probe=64, eval seed 0. All 6 new runs passed the sanity gate (clean acc 0.54-0.85, no NaN).

## Per-alpha, per-seed key values

| alpha | seed | ID acc | Energy SVHN | norm SVHN | T SVHN | z-sum-kappa SVHN | Energy C100 | norm C100 | T C100 | z-sum-kappa C100 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0 | 0.8464 | 0.9215 | 0.8790 | 0.7927 | 0.8757 | 0.8228 | 0.7006 | 0.6049 | 0.7432 |
| 0.5 | 1 | 0.8458 | 0.9195 | 0.7816 | 0.7314 | 0.7432 | 0.8191 | 0.6797 | 0.5868 | 0.7168 |
| 0.5 | 2 | 0.8443 | 0.9453 | 0.5595 | 0.5964 | 0.5403 | 0.8389 | 0.6584 | 0.5529 | 0.7069 |
| 0.2 | 0 | 0.7104 | 0.9014 | 0.5313 | 0.6260 | 0.4040 | 0.7976 | 0.6646 | 0.6201 | 0.6822 |
| 0.2 | 1 | 0.7166 | 0.8822 | 0.7726 | 0.7451 | 0.7567 | 0.7758 | 0.6271 | 0.5675 | 0.6457 |
| 0.2 | 2 | 0.6488 | 0.9231 | 0.5561 | 0.5671 | 0.5107 | 0.7725 | 0.6128 | 0.5741 | 0.6461 |
| 0.1 | 0 | 0.3844 | 0.3025 | 0.8727 | 0.7435 | 0.8801 | 0.6288 | 0.5252 | 0.5844 | 0.4802 |
| 0.1 | 1 | 0.5395 | 0.7850 | 0.6400 | 0.5155 | 0.6630 | 0.6842 | 0.4950 | 0.5006 | 0.4824 |
| 0.1 | 2 | 0.6025 | 0.9173 | 0.7172 | 0.7643 | 0.6838 | 0.7114 | 0.5447 | 0.5565 | 0.5314 |

## Mean +/- std (3 seeds), key scores

| alpha | ID acc | Energy SVHN | norm SVHN | T SVHN | z-sum-kappa SVHN | Energy C100 | norm C100 | T C100 | z-sum-kappa C100 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.8455 +/- 0.0011 | 0.929 +/- 0.014 | 0.740 +/- 0.164 | 0.707 +/- 0.100 | 0.720 +/- 0.169 | 0.827 +/- 0.010 | 0.680 +/- 0.021 | 0.582 +/- 0.026 | 0.722 +/- 0.019 |
| 0.2 | 0.6919 +/- 0.0375 | 0.902 +/- 0.020 | 0.620 +/- 0.133 | 0.646 +/- 0.091 | 0.557 +/- 0.181 | 0.782 +/- 0.014 | 0.635 +/- 0.027 | 0.587 +/- 0.029 | 0.658 +/- 0.021 |
| 0.1 | 0.5088 +/- 0.1122 | 0.668 +/- 0.324 | 0.743 +/- 0.118 | 0.674 +/- 0.138 | 0.742 +/- 0.120 | 0.675 +/- 0.042 | 0.522 +/- 0.025 | 0.547 +/- 0.043 | 0.498 +/- 0.029 |

## Mean +/- std (3 seeds), key FPR95

| alpha | Energy SVHN | norm SVHN | T SVHN | z-sum-kappa SVHN | Energy C100 | norm C100 | T C100 | z-sum-kappa C100 |
|---:|---|---:|---|---:|---|---:|---|---:|
| 0.5 | 0.614 +/- 0.034 | 0.216 +/- 0.137 | 0.054 +/- 0.043 | 0.231 +/- 0.143 | 0.295 +/- 0.012 | 0.174 +/- 0.017 | 0.119 +/- 0.020 | 0.200 +/- 0.015 |
| 0.2 | 0.473 +/- 0.114 | 0.048 +/- 0.080 | 0.001 +/- 0.001 | 0.045 +/- 0.070 | 0.239 +/- 0.023 | 0.130 +/- 0.008 | 0.113 +/- 0.009 | 0.139 +/- 0.012 |
| 0.1 | 0.225 +/- 0.327 | 0.255 +/- 0.309 | 0.001 +/- 0.001 | 0.320 +/- 0.248 | 0.137 +/- 0.050 | 0.081 +/- 0.035 | 0.091 +/- 0.027 | 0.056 +/- 0.012 |

FPR95 is also highly unstable. At alpha=0.1 Energy is 0.001 / 0.074 / 0.600 across the three seeds (mean 0.225 +/- 0.327), i.e. from never-alarm to normal-alarm. The full 9-score FPR95 mean/std is in `seed_variance.json`.

## Within-alpha AUROC std (3 seeds)

| alpha | max std key (score/OOD) | max std all (score/OOD) | Energy SVHN | norm SVHN | T SVHN | z-sum-kappa SVHN |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | 0.1689 (zsum_kappa/svhn) | 0.1689 (zsum_kappa/svhn) | 0.0144 | 0.1637 | 0.1005 | 0.1689 |
| 0.2 | 0.1809 (zsum_kappa/svhn) | 0.1832 (trace_raw/svhn) | 0.0205 | 0.1327 | 0.0907 | 0.1809 |
| 0.1 | 0.3236 (energy/svhn) | 0.3236 (energy/svhn) | 0.3236 | 0.1185 | 0.1380 | 0.1198 |

**Case: B.** Max within-alpha key-score AUROC std: alpha=0.5: 0.169, alpha=0.2: 0.181, alpha=0.1: 0.324.
Case B (>=0.10) means FL-OOD evaluation is not reproducible at the seed level, not that OOD quality is a stable decoupled property.

## alpha=0.2 SVHN geometry: is the seed-0 collapse reproducible?

| score | seed 0 | seed 1 | seed 2 | mean +/- std |
|---|---:|---:|---:|---|
| norm(s) | 0.5313 | 0.7726 | 0.5561 | 0.620 +/- 0.133 |
| T | 0.6260 | 0.7451 | 0.5671 | 0.646 +/- 0.091 |
| z-sum kappa | 0.4040 | 0.7567 | 0.5107 | 0.557 +/- 0.181 |

- Seed 0 was 0.531/0.626/0.404; seed 1 recovers to 0.773/0.745/0.757; seed 2 is 0.556/0.567/0.511. The 3-seed means are 0.620/0.646/0.557 with std 0.133/0.091/0.181. **Not a stable collapse, but not ~0.85 either**: geometry at alpha=0.2 is weak and highly variable.

## alpha=0.1 Energy inversion: reproducible?

| seed | Energy SVHN AUROC | Energy SVHN FPR95 | direction |
|---:|---:|---:|---|
| 0 | 0.3025 | 0.0014 | never alarm |
| 1 | 0.7850 | 0.0736 | weak/low alarm |
| 2 | 0.9173 | 0.6004 | normal/high alarm |

- 3-seed Energy: **0.668 +/- 0.324**. Seed 0 (0.302, FPR95 0.001) is an outlier; seed 1 is 0.785/0.074, seed 2 is 0.917/0.600. The inversion is **not reproducible**; the never-alarm mode appears in only 1/3 seeds.

## Score-ranking consistency

| alpha | OOD | Energy ranks (s0,s1,s2) | best scores (s0,s1,s2) | Energy best all 3? | same best all 3? |
|---:|---|---|---|---|---|
| 0.5 | svhn | [1, 1, 1] | ['energy', 'energy', 'energy'] | True | True |
| 0.5 | cifar100 | [1, 1, 1] | ['energy', 'energy', 'energy'] | True | True |
| 0.2 | svhn | [1, 1, 1] | ['energy', 'energy', 'energy'] | True | True |
| 0.2 | cifar100 | [1, 1, 1] | ['energy', 'energy', 'energy'] | True | True |
| 0.1 | svhn | [7, 1, 2] | ['zsum_kappa', 'energy', 'msp'] | False | False |
| 0.1 | cifar100 | [2, 2, 1] | ['msp', 'msp', 'energy'] | False | False |

- At alpha=0.5 and 0.2, Energy is best in all 3 seeds (SVHN); at alpha=0.1 it is best in seeds 1/2 but rank 7/9 in seed 0. The ranking is not stable at alpha=0.1.

## Verdict

**Case B: FL-OOD evaluation is not reproducible at the seed level.** Max within-alpha key-score AUROC std is 0.169 (alpha=0.5), 0.181 (alpha=0.2), 0.324 (alpha=0.1), all >>0.10. ID accuracy is stable at alpha=0.5 (0.846 +/- 0.001) while OOD AUROC varies by ~0.16-0.18 for norm/z-sum-kappa, so the OOD metrics are not a stable decoupled property. The alpha=0.2 geometry collapse and alpha=0.1 Energy inversion are single-seed low draws, not reproducible phenomena. The paper framing should be 'FL-OOD evaluation is not reproducible across seeds', not 'OOD quality decouples from accuracy'.

## Caveats

- 3 seeds, 20r, one architecture, two OOD sets (SVHN/C100); seed0 is the earlier single run, seeds 1/2 use dataset_seed 22/23.
- The E1 probe is 64 with eval seed 0; MC error is small relative to the seed spread.
- All 6 new runs passed the sanity gate (clean acc 0.54-0.85, no NaN); no run was excluded.
- No training beyond the 6 approved runs; no preserved JSONs modified.
