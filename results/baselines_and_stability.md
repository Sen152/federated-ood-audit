# Bootstrap stability and naive-monitor baselines for r.between_var

Source: `results/baselines_and_stability.json`. Inference only; existing checkpoints and logs. Per-sample `r=||s||^2+tr(J)` on clean CIFAR-10 test, ImageNet mean/std, probe=64. `between_var` = population variance of the 10 class means.

**Headline:** r.between_var is stable and separates alpha=0.1, but it does **not** beat the naive baselines. Local-acc mean and clean test CE give |rho|=1.00; the label-free 10-round weight-update norm gives rho=-0.829, exactly the same as r.between_var.

## 1. Bootstrap CI and subsample stability

Bootstrap: 1000 resamples of 1000 test images/class. Subsample: 500/1000 without replacement, 2000 with replacement (test has only 1000/class); min/max over 20 draws.

| model | alpha | r.between_var | 95% bootstrap CI | 500/class min-max | 1000/class | 2000/class min-max | F | between/mean(abs r)^2 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| a5.0_20r | 5 | 336.23 | [282.82, 403.85] | 289.7-395.6 | 336.2 | 290.4-367.8 | 0.0456 | 0.004150 |
| a1.0_20r | 1 | 373.03 | [325.93, 444.55] | 303.6-424.5 | 373.0 | 328.0-406.9 | 0.0629 | 0.004816 |
| a0.5_20r | 0.5 | 331.25 | [281.04, 392.78] | 280.2-372.9 | 331.3 | 297.5-351.1 | 0.0535 | 0.004104 |
| a0.3_20r | 0.3 | 692.19 | [616.84, 781.42] | 657.8-758.3 | 692.2 | 646.9-732.7 | 0.1116 | 0.007370 |
| a0.2_20r | 0.2 | 693.54 | [616.16, 797.86] | 635.2-833.3 | 693.5 | 654.9-781.6 | 0.0976 | 0.006007 |
| a0.1_20r | 0.1 | 2908.44 | [2730.69, 3105.71] | 2709.8-3069.1 | 2908.4 | 2764.5-3016.9 | 0.3585 | 0.019887 |
| a0.5_100r | 0.5 | 340.68 | [296.35, 401.40] | 287.5-378.7 | 340.7 | 318.9-371.6 | 0.0672 | 0.001968 |

- Healthy low-alpha cluster (5.0/1.0/0.5/100r) CIs overlap each other; alpha=0.3 and 0.2 overlap each other (616-798) but not the low cluster; alpha=0.1 CI [2730.69, 3105.71] is far outside all healthy CIs (alpha01_outside_all_healthy_cis=True).
- At 500/class the clusters still separate: alpha=0.1 min 2709.8 > alpha=0.2 max 833.3 > low cluster max 424.5. The statistic is cheap and stable at small n.
- The 0.3/0.2 cluster is a distinct intermediate plateau, consistent with the two-step threshold pattern.

## 2. Naive baseline table

| alpha | ID acc | r.between_var | local acc final | local acc mean +/- std (rounds) | local acc max | weight-update 10r (all params) | clean test CE (proxy) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.8641 | 336.2 | 0.8203 | 0.7057 +/- 0.1441 | 0.8203 | 12165.6 | 0.4090 |
| 1 | 0.8582 | 373.0 | 0.8435 | 0.7469 +/- 0.1209 | 0.8435 | 12287.2 | 0.4205 |
| 0.5 | 0.8464 | 331.3 | 0.8488 | 0.7640 +/- 0.1103 | 0.8503 | 13564.6 | 0.4556 |
| 0.3 | 0.8217 | 692.2 | 0.8766 | 0.8132 +/- 0.0847 | 0.8766 | 16727.6 | 0.5371 |
| 0.2 | 0.7104 | 693.5 | 0.8884 | 0.8314 +/- 0.0763 | 0.8892 | 17153.4 | 0.7703 |
| 0.1 | 0.3844 | 2908.4 | 0.8802 | 0.8357 +/- 0.0528 | 0.8818 | 13929.6 | 1.8983 |

The 100r alpha=0.5 reference: ID acc 0.8676, between_var 340.68, local acc final 0.8919, clean test CE 0.4082.

**Log limitations:** training loss is not logged (0 loss lines in every run); client loss variance is not logged; per-client accuracies are not logged (only the per-round weighted average); only model_10 and model_20 exist for 20r, so the weight norm is a coarse 10-round update, not per-round. Clean test CE is a label-using proxy, not a training-loss trajectory.

## 3. Spearman vs ID accuracy (n=6, six 20r alphas)

| baseline | rho | p | |rho| | label-free? |
|---|---:|---:|---:|---|
| r_between_var | -0.8286 | 0.0416 | 0.8286 | yes (ID features only) |
| r_F | -0.8857 | 0.0188 | 0.8857 | yes |
| r_between_over_meanabs2 | -0.7714 | 0.0724 | 0.7714 | yes |
| local_acc_final | -0.9429 | 0.0048 | 0.9429 | no (client labels) |
| local_acc_mean | -1.0000 | 0.0000 | 1.0000 | no (client labels) |
| local_acc_max | -0.9429 | 0.0048 | 0.9429 | no (client labels) |
| weight_update_10r_total | -0.8286 | 0.0416 | 0.8286 | yes (weights only) |
| weight_update_10r_backbone | -0.8286 | 0.0416 | 0.8286 | yes (weights only) |
| clean_test_CE | -1.0000 | 0.0000 | 1.0000 | no (test labels) |

- **local_acc_mean: rho=-1.000** (p~0). This is the 'wrong sign' monitor: higher local accuracy means lower ID accuracy. Inverted, it is a perfect rank monitor. local_acc_final and max: -0.943 (p=0.0048).
- **clean_test_CE: rho=-1.000** (p~0): higher CE means lower ID acc. This is a label-using oracle proxy, not a deployment monitor.
- **weight_update_10r_total / backbone: rho=-0.8286** (p=0.0416), exactly the same as r.between_var (-0.8286). This is a **label-free** naive monitor and it matches the subject-bias statistic's rank correlation.
- r_F: rho=-0.8857 (p=0.0188), slightly better than r.between_var; it is in the same score-field family. between/mean(abs r)^2: rho=-0.7714 (p=0.0724), weaker.
- **Answer: no, r.between_var does not rank better than all naive baselines. There are naive baselines with |rho| >= 0.83, including a label-free one (weight-update norm). The contribution is therefore substantially weaker than the current framing claims.**

## 4. Scaling: is between_var just amplitude?

- F = between/within (scale-free) has rho=-0.8857 (p=0.0188); it is slightly better than raw between_var.
- between/mean(|r|)^2 has rho=-0.7714 (p=0.0724); the alpha=0.1 value is 0.0199 vs healthy 0.0041-0.0048 (4-5x), so the failure signal survives normalization, but the pre-threshold ordering (0.3/0.2/1.0) is noisier. Normalization does not kill the alpha=0.1 separation, but it weakens the rank correlation.
- So between_var is not purely an amplitude artifact; F is a reasonable scale-free version. But this does not rescue the baseline problem.

## 5. Blunt verdict

The subject-bias statistic is **statistically stable and separates alpha=0.1**, but it is **not a better monitor than naive baselines**. Local-acc mean and clean test CE give perfect rank correlations (wrong sign for local acc), and the label-free 10-round weight-update norm gives exactly the same rho as r.between_var (-0.829). The only defensible niche is 'label-free and feature-based', but the weight norm is also label-free and equally good. Before building the paper around r.between_var, either (a) find a setting where the weight norm fails and r.between_var works (e.g. cross-architecture/compression or per-round checkpoints), or (b) pivot. The current evidence does not support 'better than a naive monitor'.

## 6. Caveats

- n=6 alphas, one seed; alpha and ID acc are perfectly rank-correlated by design, so a statistic that tracks either gets the same rho.
- The weight norm is a 10-round coarse proxy (model_10->20), not a per-round norm; only model_10/20 exist for 20r. Per-round checkpoints would be needed for a definitive weight-norm baseline.
- Local acc is the per-round weighted average, not per-client; per-client values are not logged. Clean test CE uses labels and test data.
- Bootstrap uses 1000/class resamples; 2000/class subsampling is with replacement because the test set has exactly 1000/class. Small-n between_var has a positive within-class bias.
- No training; all numbers from `results/baselines_and_stability.json`.
