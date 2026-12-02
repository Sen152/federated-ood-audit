# CKA, prediction agreement, and post-hoc feature normalization (alpha=0.5, 20r)

Source: `results/cka_normalization.json` (includes the `shrink_check` block). Inference only; five alpha=0.5 20r models: redrawn seeds 0/1/2 (dataset seeds 21/22/23) and fixed-partition seeds 1/2 (dataset seed 21). Seed0 is shared. Fixed sample: 1000 CIFAR-10 test images (100/class) + 1000 SVHN, same indices for every model, ImageNet normalization. **The penultimate layer is 128-d, not 512-d.**

## A. Representation drift

### A1. Linear CKA on pooled 2000 images (1000 ID + 1000 SVHN)

| | s0 | s1 ds22 | s2 ds23 | s1 fix21 | s2 fix21 |
|---|---:|---:|---:|---:|---:|
| s0 | 1.000 | 0.800 | 0.587 | 0.805 | 0.821 |
| s1 ds22 | 0.800 | 1.000 | 0.707 | 0.785 | 0.730 |
| s2 ds23 | 0.587 | 0.707 | 1.000 | 0.823 | 0.540 |
| s1 fix21 | 0.805 | 0.785 | 0.823 | 1.000 | 0.722 |
| s2 fix21 | 0.821 | 0.730 | 0.540 | 0.722 | 1.000 |

| view | mean | min | max |
|---|---:|---:|---:|
| pooled | 0.732 | 0.540 | 0.823 |
| ID only | 0.889 | 0.863 | 0.921 |
| OOD only | 0.636 | 0.428 | 0.849 |

- Pooled CKA is moderate: mean 0.732, range 0.540-0.823 over the 10 pairs. ID-only CKA is high (0.889, 0.863-0.921); OOD-only CKA is lower and much more variable (0.636, 0.428-0.849). The representation differs most on the OOD features, not on ID features.

### A2. Top-1 prediction agreement on the full 10k CIFAR-10 test set

| | s0 | s1 ds22 | s2 ds23 | s1 fix21 | s2 fix21 |
|---|---:|---:|---:|---:|---:|
| s0 | 1.000 | 0.892 | 0.875 | 0.910 | 0.917 |
| s1 ds22 | 0.892 | 1.000 | 0.894 | 0.884 | 0.884 |
| s2 ds23 | 0.875 | 0.894 | 1.000 | 0.881 | 0.870 |
| s1 fix21 | 0.910 | 0.884 | 0.881 | 1.000 | 0.906 |
| s2 fix21 | 0.917 | 0.884 | 0.870 | 0.906 | 1.000 |

Full 10k: mean **0.891**, range 0.870-0.917. Fixed 1000 ID: mean 0.895, range 0.869-0.918. All models are 84.1-84.6% accurate on the full test set, so ~89% agreement means the classifier decisions are largely shared.

### A3. Feature statistics and class-centroid Fisher ratio (fixed 1000 ID)

| model | full ID acc | mean feature norm | within-class scatter | between-class scatter | Fisher ratio |
|---|---:|---:|---:|---:|---:|
| s0 | 0.8464 | 7.985 | 24.40 | 25.07 | 1.027 |
| s1 ds22 | 0.8458 | 8.483 | 28.49 | 28.01 | 0.983 |
| s2 ds23 | 0.8443 | 8.184 | 26.72 | 24.57 | 0.920 |
| s1 fix21 | 0.8410 | 8.376 | 26.62 | 27.03 | 1.015 |
| s2 fix21 | 0.8450 | 7.937 | 24.46 | 24.39 | 0.997 |

- Absolute geometry drifts: mean feature norm 7.94-8.48, within-class scatter 24.4-28.5. But the class-centroid Fisher ratio stays 0.920-1.027, so class separability is roughly preserved while the metric geometry moves. Fisher = trace(S_b)/trace(S_w), with S_b = (1/n) sum_c n_c ||mu_c - mu||^2 and S_w = (1/n) sum_i ||z_i - mu_yi||^2.

### A4. The key contrast

**CKA varies far more than the predictions.** Pooled CKA spans 0.540-0.823 (range 0.283), while full-test top-1 agreement spans 0.870-0.917 (range 0.047). The lowest-CKA pair (s2 ds23 | s2 fix21, CKA 0.540; same training seed 2, different partition) still agrees on 87.0% of images. CKA is not uniformly low: on ID-only features it is high (0.889 mean), so the representation is similar where the classifier operates, but the OOD feature geometry differs substantially. This is representation drift without a corresponding collapse of ID decisions.

## B. Does post-hoc normalization remove the AUROC variance?

Variants are fit on ID features only: V0 raw; V1 per-sample L2; V2 per-dim ID z-score; V3 L2 then z-score; V4 z-score then L2. AUROC is oriented by max(auc, 1-auc) for the sigma table; raw values and directions are in the JSON.

### B1. 3-seed AUROC sigma by variant (SVHN)

**REDRAWN partition (s0/s1 ds22/s2 ds23)**

| score | V0 raw | V1 L2 | V2 z-score | V3 L2+z | V4 z+L2 |
|---|---:|---:|---:|---:|---:|
| feat_norm | 0.145 | 0.000* | 0.192 | 0.116 | 0.000* |
| Mahalanobis global | 0.126 | 0.024 | 0.106 | 0.046 | 0.058 |
| Mahalanobis class-min | 0.107 | 0.023 | 0.091 | 0.039 | 0.028 |

**FIXED partition (s0/s1 fix21/s2 fix21)**

| score | V0 raw | V1 L2 | V2 z-score | V3 L2+z | V4 z+L2 |
|---|---:|---:|---:|---:|---:|
| feat_norm | 0.125 | 0.000* | 0.107 | 0.162 | 0.000* |
| Mahalanobis global | 0.125 | 0.125 | 0.162 | 0.155 | 0.053 |
| Mahalanobis class-min | 0.103 | 0.065 | 0.137 | 0.132 | 0.031 |

*V1 and V4 make every feature vector unit norm, so `feat_norm` is identically 1 and AUROC is exactly 0.5; the zero sigma is degenerate, not a useful detector.

**Mean oriented AUROC, V0 vs V4 (best Mahalanobis variant):**

| score | redrawn V0 | redrawn V4 | fixed V0 | fixed V4 |
|---|---:|---:|---:|---:|
| feat_norm | 0.734 | 0.500 | 0.729 | 0.500 |
| Mahalanobis global | 0.679 | 0.849 | 0.645 | 0.908 |
| Mahalanobis class-min | 0.742 | 0.897 | 0.716 | 0.931 |

V4 class-min per-seed AUROC: redrawn 0.922 / 0.867 / 0.901; fixed 0.922 / 0.966 / 0.906. V4 global: redrawn 0.910 / 0.795 / 0.842; fixed 0.910 / 0.960 / 0.853.

### B2. Shrinkage robustness (absolute 1e-3 vs relative 1e-3 * trace/d)

| variant | score | redrawn abs | redrawn rel | fixed abs | fixed rel |
|---|---|---:|---:|---:|---:|
| V0 raw | global | 0.126 | 0.116 | 0.125 | 0.136 |
| V0 raw | class_min | 0.107 | 0.099 | 0.103 | 0.115 |
| V1 L2 | global | 0.024 | 0.045 | 0.125 | 0.151 |
| V1 L2 | class_min | 0.023 | 0.038 | 0.065 | 0.127 |
| V4 z+L2 | global | 0.058 | 0.069 | 0.053 | 0.038 |
| V4 z+L2 | class_min | 0.028 | 0.057 | 0.031 | 0.032 |

- V4 class-min reaches sigma 0.028/0.031 under the specified absolute shrinkage, but 0.057/0.032 under relative shrinkage. The redrawn improvement is therefore partly shrinkage-dependent. V1 is not robust at all: redrawn 0.024/0.023 but fixed 0.125/0.065 under absolute shrinkage, and worse under relative shrinkage.

### B3. Does any variant fix it?

**No variant gives a uniform, non-degenerate sigma <= 0.03 across both groups and both shrinkage settings.** V4 (z-score then per-sample L2) is the best practical partial fix for **class-conditional Mahalanobis**: sigma 0.028 (redrawn) / 0.031 (fixed) under absolute shrinkage, with mean AUROC rising from 0.742/0.716 to 0.897/0.931. V4 global Mahalanobis is 0.058/0.053, about half the raw 0.126/0.125. But V4 destroys `feat_norm` (constant norm), and its redrawn class-min sigma rises to 0.057 under relative shrinkage. V1 helps only the redrawn group; V2 and V3 do not fix the variance (V2 raises global Mahalanobis sigma from 0.126/0.125 to 0.106/0.162; the 0.192 in the table is V2 *feat_norm*, not global Mahalanobis).

This is consistent with Mahalanobis being affine-invariant: per-dimension z-scoring (V2) cannot add information. V0 vs V2 global AUROC changes by only 0.002-0.085 (mean 0.035), the residual coming from the fixed absolute ridge. Per-sample L2 is nonlinear and can change the metric, which is why V4 helps Mahalanobis, but it erases the magnitude information that `feat_norm` relies on. The underlying representation drift is not removed; the metric is changed.

## C. Feat_norm direction flips

Convention: AUROC = P(score_OOD > score_ID). Raw < 0.5 means OOD scores are lower, i.e. higher = ID / lower = OOD (the usual feature-norm direction). Raw > 0.5 means higher = OOD (the direction is flipped).

| variant | redrawn raw<0.5 / >0.5 / degen | fixed raw<0.5 / >0.5 / degen | redrawn raw values | fixed raw values |
|---|---:|---:|---|---|
| V0 raw | 3 / 0 / 0 | 3 / 0 / 0 | 0.138 / 0.238 / 0.423 | 0.138 / 0.290 / 0.386 |
| V1 L2 | 0 / 0 / 3 | 0 / 0 / 3 | 0.500 / 0.500 / 0.500 | 0.500 / 0.500 / 0.500 |
| V2 z-score | 3 / 0 / 0 | 3 / 0 / 0 | 0.113 / 0.296 / 0.497 | 0.113 / 0.315 / 0.151 |
| V3 L2+z | 2 / 1 / 0 | 3 / 0 / 0 | 0.257 / 0.413 / 0.517 | 0.257 / 0.426 / 0.101 |
| V4 z+L2 | 0 / 0 / 3 | 0 / 0 / 3 | 0.500 / 0.500 / 0.500 | 0.500 / 0.500 / 0.500 |

- V0: all 6 seeds have raw AUROC < 0.5, so the usual lower-norm = OOD direction is stable; the instability is magnitude, not sign. V2 is also 6/6 below 0.5. V3 flips one seed (s2 ds23, 0.517). V1/V4 are degenerate (constant norm, AUROC 0.5). The requested count of raw<0.5 is 3/3 for V0 and V2 in both groups; note that under this convention raw<0.5 is the *usual* lower=OOD direction, not a flip. All Mahalanobis variants kept raw AUROC > 0.5 (0.550-0.966), so there are no Mahalanobis direction flips.

## D. Does CKA predict AUROC stability across seed pairs?

For each of the 10 seed pairs, correlate pooled CKA with |Delta AUROC|. Negative rho means higher CKA -> smaller AUROC gap. n=10 pairs, and the pairs share models, so the effective information is even smaller; treat as descriptive. Score-network AUROCs are read from `results/score_ordering_mechanism.json` (same fixed sample, probe=64); representation scores are recomputed here.

| metric | Spearman rho | p | n |
|---|---:|---:|---:|
| feat_norm (V0) | 0.139 | 0.701 | 10 |
| Mahalanobis global (V0) | -0.818 | 0.004 | 10 |
| Mahalanobis class-min (V0) | -0.818 | 0.004 | 10 |
| Mahalanobis class-pred (V0) | -0.830 | 0.003 | 10 |
| norm(s) | -0.115 | 0.751 | 10 |
| T | -0.212 | 0.556 | 10 |
| z-sum-kappa | 0.176 | 0.627 | 10 |
| Energy | -0.527 | 0.117 | 10 |
| MSP | -0.576 | 0.082 | 10 |

- Mahalanobis scores show a strong negative relation (rho -0.818 to -0.830, p 0.003-0.004): pairs with more similar representations have more similar Mahalanobis AUROCs. Energy/MSP are weaker (rho -0.527/-0.576, p 0.117/0.082), and score-network geometry is near zero. Feature norm is uncorrelated (rho 0.139), consistent with CKA being insensitive to the scalar norm. With n=10 and shared models this is suggestive, not a reliable estimate.

## Verdict

- **A: the representation itself differs across seeds.** Pooled CKA mean 0.732 (0.540-0.823); ID-only CKA 0.889 but OOD-only CKA 0.636. Prediction agreement stays high at 0.891 (0.870-0.917). Feature scale and within-class scatter drift, while the Fisher ratio stays 0.92-1.03. The drift is in the geometry, especially for OOD features, not in ID decisions.
- **B: no universal post-hoc fix.** V4 (z-score then L2) is a useful partial fix for class-conditional Mahalanobis (sigma 0.028/0.031 absolute; 0.057/0.032 relative; mean AUROC 0.897/0.931), but it makes `feat_norm` degenerate and is shrinkage-sensitive. V1 is not robust; V2/V3 do not fix the variance. The drift is not removable by per-dimension affine normalization, as expected for Mahalanobis; per-sample L2 changes the metric rather than restoring the original representation.
- **C: direction is mostly stable.** V0/V2 are 6/6 lower=OOD; only V3 flips one seed. The problem is magnitude, not sign.
- **D: CKA predicts Mahalanobis AUROC gaps (rho ~-0.82, n=10) but not feature-norm or score-network geometry.** The n=10 correlation is too small and non-independent to treat as a calibrated law.

**Actionable recommendation:** if a Mahalanobis-style post-hoc score is used, z-score each feature dimension on ID statistics, then L2-normalize each sample, then use a class-conditional Mahalanobis distance. Report multi-seed CIs; do not present this as removing FL-OOD non-reproducibility, and do not use it for norm-based scores.

## Figures

- `results/fig_cka_heatmap.png`: 5x5 linear CKA heatmaps for pooled 2k, ID-only 1k, OOD-only 1k; 300 dpi.
- `results/fig_normalization_sigma.png`: 3-seed AUROC sigma by variant, redrawn vs fixed, for feat_norm / Mahalanobis global / Mahalanobis class-min; 300 dpi.

## Caveats

- Fixed 1000 ID + 1000 SVHN; alpha=0.5, 20r, one architecture; 128-d penultimate layer. CKA/AUROC on the smaller sample differ from full E1, but all models use the same samples.
- n=3 per group (std df=2); seed0 shared; CKA pairs are not independent.
- Mahalanobis uses ID features, pooled covariance + 1e-3 I; the shrinkage check also reports 1e-3 * trace/d. Class-conditional distances use a shared covariance and class means.
- No training; no preserved JSONs or seed-0 folders modified.
