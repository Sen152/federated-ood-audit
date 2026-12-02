# Score ordering and representation mechanism (alpha=0.5, 20r)

Source: `results/score_ordering_mechanism.json`. Inference only; fixed 1000 CIFAR-10 test (100/class) and 1000 SVHN samples, ImageNet norm, probe=64. Models: redrawn seeds 0/1/2 (ds21/22/23) and fixed-partition seeds 1/2 (ds21); seed0 shared.

## Q1. Cross-seed score agreement (same images)

| score | median ID Spearman (all pairs) | median pooled Spearman (all) | pooled redrawn | pooled fixed | median ID-OOD flip (all) | flip redrawn | flip fixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| norm(s) | 0.615 | 0.558 | 0.439 | 0.554 | 0.260 | 0.345 | 0.231 |
| T | 0.570 | 0.554 | 0.441 | 0.620 | 0.268 | 0.306 | 0.217 |
| z-sum-kappa | 0.732 | 0.574 | 0.569 | 0.578 | 0.294 | 0.325 | 0.286 |
| Energy | 0.855 | 0.913 | 0.924 | 0.911 | 0.059 | 0.051 | 0.063 |
| MSP | 0.802 | 0.850 | 0.862 | 0.851 | 0.081 | 0.081 | 0.078 |

- **Energy/MSP orderings are stable:** pooled median Spearman 0.913 (Energy) and 0.850 (MSP); only 5.9%/8.1% of ID-OOD pairs flip. The same images remain mostly in the same order.
- **Geometry scores reorder:** pooled median norm 0.558, T 0.554, z-sum-kappa 0.574; 26-29% of ID-OOD pairs flip. ID-only Spearman (0.57-0.73) is invariant to any monotone per-model transform, so this is genuine reordering of the same images, not calibration/scale.
- Scale sanity: Energy mean -5.30 to -5.60 and MSP -0.636 to -0.672 across models (narrow); geometry means drift more (norm 4.01-4.85, T 0.057-0.070). The scale table is in the JSON; the ID-only Spearman is scale-invariant, so scale is not the driver.

## Q2. Representation-based scores vs score-network scores

| score | type | FIXED mean AUROC | FIXED std | REDRAWN mean AUROC | REDRAWN std | rep. sampling std |
|---|---|---:|---:|---:|---:|---:|
| feat_norm | representation | 0.2714 | 0.1247 | 0.2665 | 0.1446 | 0.0110 |
| Mahalanobis global | representation | 0.6445 | 0.1246 | 0.6788 | 0.1262 | 0.0114 |
| Mahal. predicted class | representation | 0.7182 | 0.1028 | 0.7466 | 0.1074 | 0.0106 |
| Mahal. min class | representation | 0.7164 | 0.1035 | 0.7422 | 0.1069 | 0.0107 |
| norm(s) | score-network/logit | 0.7704 | 0.0930 | 0.7294 | 0.1650 | - |
| T | score-network/logit | 0.7396 | 0.0434 | 0.6906 | 0.0989 | - |
| z-sum-kappa | score-network/logit | 0.7255 | 0.1318 | 0.7148 | 0.1701 | - |
| Energy | score-network/logit | 0.9043 | 0.0295 | 0.9288 | 0.0156 | - |
| MSP | score-network/logit | 0.9155 | 0.0156 | 0.9221 | 0.0089 | - |

- `feat_norm` raw AUROC is <0.5 (lower norm = OOD); best-direction AUROC is 1 - raw. The std is direction-invariant. Mahalanobis scores are higher=OOD.
- **Representation scores are not stable:** feat_norm sigma 0.125 (fixed) / 0.145 (redrawn), Mahalanobis global 0.125/0.126, Mahalanobis predicted-class 0.103/0.107. Their bootstrap sampling std is only ~0.008-0.013, so the spread is training-driven.
- **Score-network geometry is similarly unstable:** norm 0.093/0.165, T 0.043/0.099, zsum-kappa 0.132/0.170. **Energy/MSP are stable:** 0.030/0.016 (Energy) and 0.016/0.009 (MSP).

### ID feature statistics

| model | ID acc | mean feature norm | within-class scatter | mean-vector norm |
|---|---:|---:|---:|---:|
| s0 | 0.8500 | 7.985 | 24.40 | 4.299 |
| s1_ds22 | 0.8540 | 8.483 | 28.49 | 4.476 |
| s2_ds23 | 0.8360 | 8.184 | 26.72 | 4.405 |
| s1_fixed | 0.8470 | 8.376 | 26.62 | 4.592 |
| s2_fixed | 0.8490 | 7.937 | 24.46 | 4.245 |

- The penultimate feature geometry drifts across seeds: mean norm 7.94-8.48, within-class scatter 24.4-28.5, mean-vector norm 4.25-4.59. The classifier head still produces stable logits (Energy/MSP), but the representation used by the score model is not stable.

## Answer to Q2

**The instability is in the backbone's penultimate representation geometry, not in the DSM/score network alone and not in the classifier logits.** Representation-based scores that never touch the learned score model (feat_norm, global/class Mahalanobis) already vary by ~0.10-0.14 AUROC across seeds, while Energy/MSP (classifier logits) are stable at ~0.01-0.03. The score model is trained on the drifting penultimate features, so norm(s)/T/z-sum-kappa inherit that instability. The actionable target is feature-geometry stabilization (normalization/whitening, FedBN, feature alignment), or freezing/evaluating the score model on a fixed representation; retraining the score model alone will not fix it.

## Figures

- `results/fig_score_ordering_heatmap.png`: 5x5 cross-seed pooled Spearman heatmaps for Energy/MSP/norm/T/z-sum-kappa, 300 dpi.
- `results/fig_representation_vs_score_sigma.png`: 3-seed AUROC std for representation scores vs score-network/logit scores, fixed vs redrawn partition, 300 dpi.

## Caveats

- 1000 ID (100/class) + 1000 SVHN; alpha=0.5, 20r, one architecture. The smaller sample gives AUROCs that differ from full E1, but all models use the same fixed samples.
- The fixed group shares partition ds21; the redrawn group uses ds21/22/23. Seed0 is shared.
- Mahalanobis uses ID features, covariance + 1e-3 I; feat_norm is lower=OOD.
- Representation sampling std (~0.01) is measured on the same 1000/1000 and is much smaller than the seed spread.
- No training; no preserved JSONs modified.
