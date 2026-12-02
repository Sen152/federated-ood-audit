# ResNet18 generality check: classifier stable, feature geometry not (alpha=0.5, 20r)

Source: `results/resnet_generality.json` and `results/resnet_representation.json`. Three ResNet18 runs, alpha=0.5, 20r, paper recipe, redrawn partitions: seed 0/ds21, seed 1/ds22, seed 2/ds23. WRN reference is the existing three-seed redrawn group (seed 0/ds21, seed 1/ds22, seed 2/ds23). Inference for all evaluation; no preserved JSONs modified.

## 1. Runs and sanity gates

| model | folder | dataset seed | train avg client acc | clean test acc (ImageNet) | clean test acc (CIFAR norm) |
|---|---|---:|---:|---:|---:|
| r0 | FOOGD_resnet | 21 | 0.8532 | 0.7780 | 0.7758 |
| r1 | FOOGD_resnet_seed1_ds22 | 22 | 0.8442 | 0.7716 | 0.7646 |
| r2 | FOOGD_resnet_seed2_ds23 | 23 | 0.8608 | 0.7775 | 0.7767 |

- All three runs reached `done.` and saved `model_20.pt`; no NaN; clean test accuracy 0.7716-0.7780, inside the 0.35-0.90 gate.

### Shape-mismatch record and minimal adaptation

The initial `MLPScore` hardcoded both its input and output to 128-d. After adapting the input to `in_dim=512`, the first launch still failed at the first KSD step with, verbatim:

```text
RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2
```

Cause at that point: the output was still 128-d while KSD differentiates in 512-d. The final layer was then changed to `in_dim`, which is required for a score field R^d -> R^d. No change to KSD/training loss/backbone/data:

- `src/models/score.py`: `MLPScore(in_dim=128)` -> `MLPScore(in_dim)`; first and last `nn.Linear` use `in_dim` (first 512->1024, last 1024->512 on ResNet; WRN stays 128->1024->128).
- `main.py`: `feat_dim = backbone.fc.in_features`; every `MLPScore()` -> `MLPScore(in_dim=feat_dim)`.
- `eval_fisher.py` / `diag_acc.py`: infer ResNet18 from checkpoint keys starting with `layer1.`; load `MLPScore(in_dim=bb.fc.in_features)`. WRN loading was re-tested and is unchanged.
- The score model therefore has the same hidden width (1024) but 512-d input/output on ResNet and 128-d on WRN; this is a necessary architecture adaptation, not a like-for-like score-head comparison.

## 2. E1: AUROC and FPR95

### SVHN (far-OOD)

| score | cat | AUROC s0 / s1 / s2 | AUROC mean +/- std | FPR95 mean +/- std |
|---|---|---|---:|---:|
| norm(s) | geometry | 0.637 / 0.536 / 0.492 | 0.555 +/- 0.075 | 0.062 +/- 0.046 |
| tr(J) raw | geometry | 0.194 / 0.173 / 0.342 | 0.237 +/- 0.092 | 0.000 +/- 0.000 |
| raw sum | geometry | 0.196 / 0.167 / 0.340 | 0.234 +/- 0.092 | 0.000 +/- 0.000 |
| z-sum raw | geometry | 0.332 / 0.221 / 0.362 | 0.305 +/- 0.075 | 0.004 +/- 0.002 |
| z-sum kappa | geometry | 0.763 / 0.718 / 0.598 | 0.693 +/- 0.085 | 0.168 +/- 0.131 |
| T | geometry | 0.385 / 0.229 / 0.371 | 0.328 +/- 0.086 | 0.002 +/- 0.002 |
| T+ID-KDE | geometry | 0.363 / 0.467 / 0.432 | 0.420 +/- 0.053 | 0.006 +/- 0.003 |
| Energy | logit | 0.828 / 0.833 / 0.829 | 0.830 +/- 0.003 | 0.249 +/- 0.078 |
| -MSP | logit | 0.813 / 0.807 / 0.798 | 0.806 +/- 0.008 | 0.189 +/- 0.033 |

### CIFAR-100 (near-OOD)

| score | cat | AUROC s0 / s1 / s2 | AUROC mean +/- std | FPR95 mean +/- std |
|---|---|---|---:|---:|
| norm(s) | geometry | 0.650 / 0.597 / 0.651 | 0.633 +/- 0.031 | 0.147 +/- 0.011 |
| tr(J) raw | geometry | 0.317 / 0.334 / 0.300 | 0.317 +/- 0.017 | 0.007 +/- 0.002 |
| raw sum | geometry | 0.330 / 0.339 / 0.310 | 0.326 +/- 0.015 | 0.009 +/- 0.003 |
| z-sum raw | geometry | 0.480 / 0.449 / 0.463 | 0.464 +/- 0.016 | 0.066 +/- 0.013 |
| z-sum kappa | geometry | 0.713 / 0.664 / 0.722 | 0.700 +/- 0.031 | 0.172 +/- 0.017 |
| T | geometry | 0.507 / 0.444 / 0.477 | 0.476 +/- 0.032 | 0.050 +/- 0.014 |
| T+ID-KDE | geometry | 0.495 / 0.495 / 0.503 | 0.498 +/- 0.005 | 0.053 +/- 0.010 |
| Energy | logit | 0.788 / 0.768 / 0.792 | 0.783 +/- 0.013 | 0.201 +/- 0.012 |
| -MSP | logit | 0.776 / 0.764 / 0.772 | 0.771 +/- 0.006 | 0.192 +/- 0.006 |

## 3. Sigma table (3 seeds) and the 2x2 mechanism test

| score | cat | SVHN AUROC mean | SVHN sigma | C100 AUROC mean | C100 sigma |
|---|---|---:|---:|---:|---:|
| norm(s) | geometry | 0.555 | 0.075 | 0.633 | 0.031 |
| tr(J) raw | geometry | 0.237 | 0.092 | 0.317 | 0.017 |
| raw sum | geometry | 0.234 | 0.092 | 0.326 | 0.015 |
| z-sum raw | geometry | 0.305 | 0.075 | 0.464 | 0.016 |
| z-sum kappa | geometry | 0.693 | 0.085 | 0.700 | 0.031 |
| T | geometry | 0.328 | 0.086 | 0.476 | 0.032 |
| T+ID-KDE | geometry | 0.420 | 0.053 | 0.498 | 0.005 |
| Energy | logit | 0.830 | 0.003 | 0.783 | 0.013 |
| -MSP | logit | 0.806 | 0.008 | 0.771 | 0.006 |

**2x2 category maxima, ResNet next to WRN:**

| backbone | far SVHN geometry max sigma | far SVHN logit max sigma | far ratio | near C100 geometry max sigma | near C100 logit max sigma | near ratio |
|---|---:|---:|---:|---:|---:|---:|
| WRN-40-2 | 0.169 | 0.014 | 11.7x | 0.026 | 0.010 | 2.5x |
| ResNet18 | 0.092 | 0.008 | 12.2x | 0.032 | 0.013 | 2.5x |

- ResNet geometry max sigma is **0.093 on SVHN** and **0.032 on C100**; logit max sigma is **0.008** and **0.013**. Geometry is 12.2x logit on far-OOD and 2.5x on near-OOD.
- The same ratios on WRN are 11.7x and 2.5x. The absolute ResNet geometry sigma is lower (0.093 vs 0.169 on SVHN), but the geometry/logit separation replicates almost exactly.
- Geometry is also far-OOD specific on ResNet: 0.093 (SVHN) vs 0.032 (C100), a 2.9x gap.

## 4. Representation analysis (same 1000 ID + 1000 SVHN)

### 4.1 Representation scores and sigma

| score | ResNet per-seed oriented AUROC | ResNet mean +/- sigma | WRN mean +/- sigma |
|---|---|---:|---:|
| feat_norm | 0.799 / 0.794 / 0.670 | 0.754 +/- 0.073 | 0.734 +/- 0.145 |
| mahal_global | 0.809 / 0.538 / 0.774 | 0.707 +/- 0.147 | 0.679 +/- 0.126 |
| mahal_class_min | 0.824 / 0.560 / 0.789 | 0.724 +/- 0.143 | 0.742 +/- 0.107 |
| mahal_class_pred | 0.825 / 0.560 / 0.790 | 0.725 +/- 0.144 | 0.747 +/- 0.107 |

- ResNet `feat_norm` sigma 0.073; Mahalanobis global/class-min/class-pred 0.147/0.143/0.144. WRN `feat_norm` 0.145; Mahalanobis 0.126/0.103/0.107. The geometry instability persists on ResNet, with Mahalanobis at least as unstable as WRN. Representation-only Mahalanobis never touches the adapted 512-d score head, so the instability is not an artifact of that adaptation.
- All ResNet `feat_norm` values are below 0.5 (higher norm = ID); Mahalanobis is higher = OOD. No direction flips.

### 4.2 Linear CKA and prediction agreement

CKA matrix (pooled 2k):

| | r0 | r1 | r2 |
|---|---:|---:|---:|
| r0 | 1.000 | 0.761 | 0.772 |
| r1 | 0.761 | 1.000 | 0.721 |
| r2 | 0.772 | 0.721 | 1.000 |

| view | ResNet | WRN |
|---|---:|---:|
| CKA pooled 2k | 0.751 | 0.732 |
| CKA ID only | 0.784 | 0.889 |
| CKA OOD only | 0.798 | 0.636 |
| Top-1 agreement (10k) | 0.818 | 0.891 |

- ResNet CKA: pooled 0.751, ID 0.784, OOD 0.798. WRN: pooled 0.732, ID 0.889, OOD 0.636.
- **The WRN signature CKA(ID) >> CKA(OOD) does not replicate.** ResNet CKA(ID) is slightly below CKA(OOD) (0.784 vs 0.798); WRN has a +0.253 ID-OOD gap, ResNet -0.014.
- Prediction agreement is lower on ResNet (0.818, range 0.809-0.826) than WRN (0.891, 0.870-0.917). ResNet seeds differ more broadly, not only on OOD features.

### 4.3 Feature statistics

| seed | mean feature norm | within-class scatter | between-class scatter | Fisher ratio |
|---|---:|---:|---:|---:|
| r0 | 12.730 | 92.33 | 41.96 | 0.454 |
| r1 | 9.589 | 54.98 | 20.96 | 0.381 |
| r2 | 12.687 | 91.33 | 39.75 | 0.435 |

- ResNet mean norm 9.59-12.73, within-class scatter 55.0-92.3, Fisher ratio 0.381-0.454. WRN: mean norm 7.94-8.48, within 24.4-28.5, Fisher 0.920-1.027. ResNet features have a much larger scale and within-class spread and lower Fisher ratio, yet still classify at 0.772-0.778. The absolute geometry is backbone-dependent; the seed instability is not.

## 5. Decisive comparison and verdict

| test | WRN | ResNet18 | replicates? |
|---|---:|---:|---|
| SVHN geometry sigma (max) | 0.169 | 0.093 | yes (direction and ~12x ratio) |
| SVHN logit sigma (max) | 0.014 | 0.008 | yes (stable) |
| C100 geometry sigma (max) | 0.026 | 0.032 | yes (small, geometry > logit) |
| C100 logit sigma (max) | 0.011 | 0.013 | yes (stable) |
| CKA ID | 0.889 | 0.784 | direction not replicated |
| CKA OOD | 0.636 | 0.798 | direction not replicated |
| CKA ID - OOD | +0.253 | -0.014 | **no** |
| Top-1 agreement | 0.891 | 0.818 | lower on ResNet |

**Verdict: the core mechanism replicates, but the specific CKA signature is WRN-specific.** On ResNet18, geometry-score sigma is 12.2x logit sigma on far-OOD SVHN and 2.5x on near-OOD C100; logit scores (Energy/MSP) are stable to 0.003-0.013. That is the same qualitative geometry-vs-logit separation as WRN, with almost identical ratios. The far-OOD > near-OOD instability pattern also replicates (0.093 vs 0.032).

However, the claim that representation drift is specifically OOD-like, measured by CKA(ID) >> CKA(OOD), does **not** replicate: ResNet CKA is 0.784 ID and 0.798 OOD, while WRN is 0.889 ID and 0.636 OOD. ResNet seeds differ more broadly (agreement 0.818 vs 0.891, clean acc 0.777 vs 0.846), so the drift is not localized to OOD features in the same way. The backbone-general statement is: **classifier/logit OOD scores are reproducible; feature-geometry OOD scores are not; the ID-vs-OOD CKA localization is architecture-dependent.**

## Caveats

- n=3 per backbone; seed 0 shared with the WRN reference. Std df=2; descriptive.
- ResNet18 is weaker than WRN-40-2 (clean 0.772-0.778 vs 0.844-0.846); the comparison is not accuracy-matched.
- The ResNet score model required 512-d input/output adaptation; hidden width is unchanged, but the score head is not byte-identical to WRN.
- Fixed 1000 ID (100/class) + 1000 SVHN for representation analysis; E1 uses the full test sets.
- alpha=0.5, 20r, one dataset pair; generalization to other alpha/rounds is unknown.
- No training beyond the three approved ResNet runs; no preserved JSONs modified.

## Files

- `results/resnet_generality.md`
- `results/resnet_generality.json`
- `results/resnet_representation.json`
- `results/E1_resnet_s{0,1,2}_a0.5_20r.json`
- `results/diag_resnet_seed{0,1,2}.json`
- `resnet_analysis.py`, `resnet_generality.py`, `resnet_report.py`
- Logs: `paper2_resnet_seed{0,1,2}.log|err`
- `RETROSPECTIVE_E1.md` Section 29; `RUN_LOG.md` updated.