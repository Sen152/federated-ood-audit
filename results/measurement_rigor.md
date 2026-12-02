# Measurement rigor: sampling error, ICC, sign flips, MDD

Source: `results/measurement_rigor.json` (+ `seed_variance.json`). Inference only; 9 20r checkpoints (alpha 0.5/0.2/0.1 x seeds 0/1/2). AUROC bootstrap: 500 resamples of the test set; sampling std = std of bootstrap AUROCs. Seed std = sample std across 3 seeds.

## 1. Sampling error vs seed variance

| alpha | OOD | score | sampling std (bootstrap) | seed std (3 seeds) | seed/sampling ratio |
|---:|---|---|---:|---:|---:|
| 0.5 | svhn | Energy | 0.0023 | 0.0144 | 6.2x |
| 0.5 | svhn | norm | 0.0036 | 0.1637 | 45.5x |
| 0.5 | svhn | T | 0.0045 | 0.1005 | 22.3x |
| 0.5 | svhn | z-sum-kappa | 0.0035 | 0.1689 | 47.9x |
| 0.5 | cifar100 | Energy | 0.0038 | 0.0105 | 2.7x |
| 0.5 | cifar100 | norm | 0.0045 | 0.0211 | 4.6x |
| 0.5 | cifar100 | T | 0.0049 | 0.0264 | 5.4x |
| 0.5 | cifar100 | z-sum-kappa | 0.0044 | 0.0188 | 4.3x |
| 0.2 | svhn | Energy | 0.0027 | 0.0205 | 7.7x |
| 0.2 | svhn | norm | 0.0048 | 0.1327 | 27.5x |
| 0.2 | svhn | T | 0.0048 | 0.0907 | 19.0x |
| 0.2 | svhn | z-sum-kappa | 0.0049 | 0.1809 | 36.9x |
| 0.2 | cifar100 | Energy | 0.0040 | 0.0136 | 3.4x |
| 0.2 | cifar100 | norm | 0.0048 | 0.0268 | 5.6x |
| 0.2 | cifar100 | T | 0.0049 | 0.0287 | 5.8x |
| 0.2 | cifar100 | z-sum-kappa | 0.0047 | 0.0210 | 4.4x |
| 0.1 | svhn | Energy | 0.0038 | 0.3236 | 86.2x |
| 0.1 | svhn | norm | 0.0039 | 0.1185 | 30.1x |
| 0.1 | svhn | T | 0.0050 | 0.1380 | 27.5x |
| 0.1 | svhn | z-sum-kappa | 0.0034 | 0.1198 | 35.7x |
| 0.1 | cifar100 | Energy | 0.0046 | 0.0421 | 9.1x |
| 0.1 | cifar100 | norm | 0.0050 | 0.0250 | 5.0x |
| 0.1 | cifar100 | T | 0.0049 | 0.0426 | 8.7x |
| 0.1 | cifar100 | z-sum-kappa | 0.0050 | 0.0290 | 5.8x |

- Sampling std range: **0.0023 to 0.0050** (mean across seeds; individual models 0.0022-0.0059). Seed std range: **0.0105 to 0.3236**.
- Seed/sampling ratio range: **2.7x to 86.2x**. The '10-50x' rule is typical but not universal: stable cases (Energy at alpha=0.5, C100 metrics) can be only ~3-10x, while unstable geometry scores on SVHN are 30-86x. Sampling error is never comparable to seed variance.

## 2. Variance decomposition / ICC

`between_var` = variance of the 3 alpha means; `within_var` = mean of the 3 seed variances; `ICC = between/(between+within)`. ICC<0.5 means alpha explains less variance than seed noise.

| score | OOD | alpha means | between_var | within_var | ICC |
|---|---|---|---:|---:|---:|
| sm_norm | svhn | [0.740, 0.620, 0.743] | 0.0049 | 0.0195 | **0.202** |
| sm_norm | cifar100 | [0.680, 0.635, 0.522] | 0.0066 | 0.0006 | **0.917** |
| trace_raw | svhn | [0.324, 0.450, 0.261] | 0.0092 | 0.0218 | **0.298** |
| trace_raw | cifar100 | [0.300, 0.391, 0.546] | 0.0155 | 0.0002 | **0.988** |
| raw_sum | svhn | [0.340, 0.453, 0.264] | 0.0091 | 0.0203 | **0.309** |
| raw_sum | cifar100 | [0.319, 0.408, 0.551] | 0.0136 | 0.0002 | **0.986** |
| zsum | svhn | [0.602, 0.597, 0.577] | 0.0002 | 0.0149 | **0.012** |
| zsum | cifar100 | [0.463, 0.481, 0.560] | 0.0027 | 0.0009 | **0.738** |
| zsum_kappa | svhn | [0.720, 0.557, 0.742] | 0.0102 | 0.0252 | **0.288** |
| zsum_kappa | cifar100 | [0.722, 0.658, 0.498] | 0.0133 | 0.0005 | **0.961** |
| ratio_T | svhn | [0.707, 0.646, 0.674] | 0.0009 | 0.0125 | **0.069** |
| ratio_T | cifar100 | [0.582, 0.587, 0.547] | 0.0005 | 0.0011 | **0.297** |
| ratio_T_kde | svhn | [0.628, 0.605, 0.583] | 0.0005 | 0.0155 | **0.033** |
| ratio_T_kde | cifar100 | [0.523, 0.564, 0.523] | 0.0006 | 0.0003 | **0.677** |
| energy | svhn | [0.929, 0.902, 0.668] | 0.0206 | 0.0351 | **0.369** |
| energy | cifar100 | [0.827, 0.782, 0.675] | 0.0061 | 0.0007 | **0.899** |
| msp | svhn | [0.921, 0.887, 0.684] | 0.0164 | 0.0286 | **0.365** |
| msp | cifar100 | [0.821, 0.757, 0.672] | 0.0056 | 0.0005 | **0.917** |

- **SVHN key scores all have ICC<0.5:** Energy 0.369, norm 0.202, T 0.069, z-sum-kappa 0.288. The alpha effect is not separable from seed noise at n=3 on far-OOD SVHN.
- **C100 key scores mostly have ICC>0.9:** Energy 0.899, norm 0.917, z-sum-kappa 0.961; T is the exception (0.297). Seed variance on C100 is tiny (0.0005-0.0011), so near-OOD alpha effects are reproducible.
- The non-reproducibility is therefore **OOD-specific**: far-OOD SVHN is unstable; near-OOD C100 is stable. Do not claim global FL-OOD non-reproducibility.

### alpha=0.5 noise floor

| OOD | Energy | norm | T | z-sum-kappa |
|---|---:|---:|---:|---:|
| svhn | 0.0144 | 0.1637 | 0.1005 | 0.1689 |
| cifar100 | 0.0105 | 0.0211 | 0.0264 | 0.0188 |

At alpha=0.5, the within-alpha std is the noise floor for any claimed effect: Energy 0.014 (SVHN), but norm 0.164, T 0.100, z-sum-kappa 0.169. A claimed 0.02 gain is below this floor for the geometry scores.

## 3. Pairwise sign-flip rates (9 scores, 36 pairs)

| alpha | OOD | pairs with sign flip across seeds | seed-0 ranking reversed by 3-seed mean |
|---:|---|---:|---:|
| 0.5 | svhn | 0.167 | 0.000 |
| 0.5 | cifar100 | 0.000 | 0.000 |
| 0.2 | svhn | 0.472 | 0.333 |
| 0.2 | cifar100 | 0.000 | 0.000 |
| 0.1 | svhn | 0.472 | 0.194 |
| 0.1 | cifar100 | 0.306 | 0.083 |

- SVHN: 16.7% of pairs flip at alpha=0.5, **47.2% at alpha=0.2 and 47.2% at alpha=0.1**. C100: 0% at 0.5/0.2, 30.6% at 0.1. Single-seed score comparisons are unsafe at alpha=0.2/0.1 on SVHN.

## 4. Minimum detectable difference (MDD)

MDD = (z0.975 + z0.8) * sigma * sqrt(2/n), two-sided alpha=0.05, power=0.8. `n(0.02)` = seeds needed to detect a 0.02 AUROC difference.

| alpha | OOD | score | sigma | MDD n=3 | MDD n=5 | MDD n=10 | n(0.02) |
|---:|---|---|---:|---:|---:|---:|---:|
| 0.5 | svhn | Energy | 0.0144 | 0.033 | 0.025 | 0.018 | 9 |
| 0.5 | svhn | norm | 0.1637 | 0.375 | 0.290 | 0.205 | 1053 |
| 0.5 | svhn | T | 0.1005 | 0.230 | 0.178 | 0.126 | 397 |
| 0.5 | svhn | z-sum-kappa | 0.1689 | 0.386 | 0.299 | 0.212 | 1120 |
| 0.5 | cifar100 | Energy | 0.0105 | 0.024 | 0.019 | 0.013 | 5 |
| 0.5 | cifar100 | norm | 0.0211 | 0.048 | 0.037 | 0.026 | 18 |
| 0.5 | cifar100 | T | 0.0264 | 0.060 | 0.047 | 0.033 | 28 |
| 0.5 | cifar100 | z-sum-kappa | 0.0188 | 0.043 | 0.033 | 0.024 | 14 |
| 0.2 | svhn | Energy | 0.0205 | 0.047 | 0.036 | 0.026 | 17 |
| 0.2 | svhn | norm | 0.1327 | 0.304 | 0.235 | 0.166 | 692 |
| 0.2 | svhn | T | 0.0907 | 0.207 | 0.161 | 0.114 | 323 |
| 0.2 | svhn | z-sum-kappa | 0.1809 | 0.414 | 0.320 | 0.227 | 1284 |
| 0.2 | cifar100 | Energy | 0.0136 | 0.031 | 0.024 | 0.017 | 8 |
| 0.2 | cifar100 | norm | 0.0268 | 0.061 | 0.047 | 0.034 | 29 |
| 0.2 | cifar100 | T | 0.0287 | 0.066 | 0.051 | 0.036 | 33 |
| 0.2 | cifar100 | z-sum-kappa | 0.0210 | 0.048 | 0.037 | 0.026 | 18 |
| 0.1 | svhn | Energy | 0.3236 | 0.740 | 0.573 | 0.405 | 4110 |
| 0.1 | svhn | norm | 0.1185 | 0.271 | 0.210 | 0.148 | 552 |
| 0.1 | svhn | T | 0.1380 | 0.316 | 0.245 | 0.173 | 748 |
| 0.1 | svhn | z-sum-kappa | 0.1198 | 0.274 | 0.212 | 0.150 | 563 |
| 0.1 | cifar100 | Energy | 0.0421 | 0.096 | 0.075 | 0.053 | 70 |
| 0.1 | cifar100 | norm | 0.0250 | 0.057 | 0.044 | 0.031 | 25 |
| 0.1 | cifar100 | T | 0.0426 | 0.098 | 0.076 | 0.053 | 72 |
| 0.1 | cifar100 | z-sum-kappa | 0.0290 | 0.066 | 0.051 | 0.036 | 33 |

- SVHN alpha=0.5: Energy MDD3 0.033 (n=9 for 0.02), norm 0.375 (n=1053), T 0.230 (n=397), z-sum-kappa 0.386 (n=1120).
- SVHN alpha=0.1: Energy MDD3 0.740 (n=4110), norm 0.271 (n=552), T 0.316 (n=748), z-sum-kappa 0.274 (n=563).
- C100 is much cheaper: n(0.02) = 5-33 at alpha=0.5/0.2, 25-72 at alpha=0.1.
- **A typical claimed 0.02 AUROC gain is undetectable with 3 seeds on SVHN; geometry scores need ~400-1100 seeds at alpha=0.5 and ~550-750 at alpha=0.1. Only Energy at alpha=0.5 (9 seeds) is cheap.**

## 5. Figures

- `results/fig_seed_variance.png`: 2x4 panels (SVHN/C100 x Energy/norm/T/z-sum-kappa), x=alpha, one point per seed, black line = 3-seed mean, 300 dpi.
- `results/fig_seed_variance_bars.png`: AUROC mean +/- seed std at alpha=0.5 and 0.1, per OOD and score, 300 dpi.

## Verdict

The seed-variance claim is rigorous but **OOD-specific**. Sampling error (0.002-0.005) is 2.7-86x smaller than seed variance, so the instability is training-driven, not test-set noise. On far-OOD SVHN, ICC<0.5 for all key scores and 47% of score-pair rankings flip at alpha=0.2/0.1; single-seed score comparisons are unsafe, and 0.02 AUROC claims need hundreds to thousands of seeds. On near-OOD C100, ICC>0.9 for Energy/norm/z-sum-kappa and sign flips are 0% at alpha=0.5/0.2, so those alpha effects are reproducible; T is the exception (ICC 0.297), and C100 sign flips rise to 30.6% at alpha=0.1. The reviewer-proof framing is: **far-OOD FL evaluation is not reproducible at n=3; near-OOD Energy/norm/z-sum-kappa are stable, but T and alpha=0.1 C100 need multi-seed reporting.**

## Caveats

- 3 seeds, 20r, one architecture, two OOD sets; seed0 uses dataset_seed 21, seeds1/2 22/23.
- Bootstrap 500 resamples; AUROC point estimates match E1 within ~0.001.
- ICC with 3 alphas/3 seeds is a crude variance decomposition; report it as descriptive, not a formal random-effects estimate.
- C100 is semantically close to CIFAR-10; other near-OOD sets may differ.
- No training; no preserved JSONs modified.
