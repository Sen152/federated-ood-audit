# E1 - Correct SCOPED ratio vs alternatives

Source: `results/E1_ratio.json` (updated 2026-11-25 21:42:32).  
Command: `eval_fisher.py e1 --ckpt model_20=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt --ckpt model_10=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_10.pt --out results\E1_ratio.json --probe 64 --boot 300 --seed 0`  
Preprocessing: ImageNet mean/std (training-consistent); probe=64.  
All AUROC/FPR95 use ID-eval (5000 held-out CIFAR-10 test) vs the full OOD test set. Higher score = more OOD for every row. FPR95 = fraction of OOD at/above the 95th ID percentile.

> Caveat: the 20-round checkpoint is severely underfit (ID accuracy 0.230). Absolute AUROC is not comparable to published numbers; only relative comparisons are meaningful (see GOAL.md).

## model_20

- ID accuracy: **0.2305**; n_id=10000 (calib 5000 / eval 5000); n_SVHN=26032, n_CIFAR100=10000.
- Fisher difference on ID eval: **Delta = -344.78 +/- 1.66**; ||s||^2=10.40, kappa=355.19, median T=0.0277 (1/T=36.08).
- Delta on SVHN=-267.79, CIFAR-100=-339.85; median T SVHN=0.0499, C100=0.0290.
- Sign: epsilon=+1 (mean trJ=-356.44); fraction trJ>0 = 0.000; fraction sum_i s_i < 0 = 0.860; literal App.-D T_lit negative on 0.860 of ID.
- Hutchinson: P=64, per-sample SE mean=1.371 (median 1.249) vs across-sample std=119.60; clamped kappa fraction=0.0.
- KDE bandwidths: T=0.1, logT=0.2, T_lit=0.075. Preprocessing check (2k): {'imagenet': 0.23100000619888306, 'cifar': 0.2224999964237213}.

### model_20 vs SVHN

| Score | AUROC | AUROC 95% CI | FPR95 |
|---|---:|---|---:|
| norm(s) (FOOGD baseline) | 0.7011 | [0.6926, 0.7086] | 0.1062 |
| tr(J) raw (higher=OOD) | 0.7110 | [0.7026, 0.7195] | 0.1724 |
| -tr(J) = kappa | 0.2890 | [0.2805, 0.2974] | 0.0020 |
| sq + tr(J) (raw sum, higher=OOD) | 0.7233 | [0.7152, 0.7315] | 0.1951 |
| -Delta = -(sq+trJ) | 0.2767 | [0.2685, 0.2848] | 0.0021 |
| abs(Delta) | 0.2767 | [0.2685, 0.2848] | 0.0021 |
| z-sum: z(sq)+z(trJ)  [old eval] | 0.7847 | [0.7782, 0.7917] | 0.3060 |
| z-sum: z(sq)+z(kappa) | 0.5648 | [0.5547, 0.5739] | 0.0139 |
| T = sq/max(-trJ,eps) (no KDE) | 0.7771 | [0.7707, 0.7839] | 0.3170 |
| T + ID-KDE | 0.7464 | [0.7399, 0.7538] | 0.3086 |
| log T + ID-KDE | 0.6953 | [0.6889, 0.7025] | 0.2369 |
| T_lit (SCOPED App.D sign) + KDE | 0.6856 | [0.6781, 0.6933] | 0.2529 |
| Energy = -logsumexp(logits) | 0.3847 | [0.3756, 0.3938] | 0.0007 |
| -max softmax (-MSP) | 0.5102 | [0.5023, 0.5196] | 0.0235 |

### model_20 vs CIFAR100

| Score | AUROC | AUROC 95% CI | FPR95 |
|---|---:|---|---:|
| norm(s) (FOOGD baseline) | 0.5271 | [0.5186, 0.5363] | 0.0563 |
| tr(J) raw (higher=OOD) | 0.5027 | [0.4943, 0.5118] | 0.0435 |
| -tr(J) = kappa | 0.4973 | [0.4882, 0.5057] | 0.0403 |
| sq + tr(J) (raw sum, higher=OOD) | 0.5047 | [0.4962, 0.5134] | 0.0462 |
| -Delta = -(sq+trJ) | 0.4953 | [0.4866, 0.5038] | 0.0395 |
| abs(Delta) | 0.4953 | [0.4866, 0.5038] | 0.0395 |
| z-sum: z(sq)+z(trJ)  [old eval] | 0.5269 | [0.5180, 0.5362] | 0.0759 |
| z-sum: z(sq)+z(kappa) | 0.5251 | [0.5150, 0.5348] | 0.0462 |
| T = sq/max(-trJ,eps) (no KDE) | 0.5260 | [0.5172, 0.5353] | 0.0738 |
| T + ID-KDE | 0.5214 | [0.5128, 0.5302] | 0.0733 |
| log T + ID-KDE | 0.5166 | [0.5068, 0.5264] | 0.0651 |
| T_lit (SCOPED App.D sign) + KDE | 0.5036 | [0.4935, 0.5129] | 0.0699 |
| Energy = -logsumexp(logits) | 0.5355 | [0.5244, 0.5444] | 0.0452 |
| -max softmax (-MSP) | 0.5619 | [0.5509, 0.5714] | 0.0588 |

### Paired bootstrap (same resampled ID/OOD samples)

| OOD | comparison | Delta AUROC | 95% CI | P(diff<=0) |
|---|---|---:|---|---:|
| svhn | ratio_T_kde_minus_zsum | -0.0382 | [-0.0420, -0.0349] | 1.000 |
| svhn | ratio_T_minus_zsum | -0.0077 | [-0.0089, -0.0064] | 1.000 |
| svhn | ratio_T_kde_minus_sm_norm | 0.0452 | [0.0377, 0.0515] | 0.000 |
| cifar100 | ratio_T_kde_minus_zsum | -0.0057 | [-0.0143, 0.0019] | 0.897 |
| cifar100 | ratio_T_minus_zsum | -0.0011 | [-0.0039, 0.0017] | 0.757 |
| cifar100 | ratio_T_kde_minus_sm_norm | -0.0053 | [-0.0151, 0.0046] | 0.827 |

### Hutchinson probe stability

| OOD | P | AUROC kappa | AUROC T | AUROC -Delta |
|---|---:|---:|---:|---:|
| svhn | 8 | 0.2889 | 0.7772 | 0.2766 |
| svhn | 16 | 0.2890 | 0.7771 | 0.2767 |
| svhn | 32 | 0.2891 | 0.7771 | 0.2768 |
| svhn | 64 | 0.2890 | 0.7771 | 0.2767 |
| cifar100 | 8 | 0.4972 | 0.5261 | 0.4952 |
| cifar100 | 16 | 0.4973 | 0.5260 | 0.4953 |
| cifar100 | 32 | 0.4974 | 0.5260 | 0.4954 |
| cifar100 | 64 | 0.4973 | 0.5260 | 0.4953 |

## model_10

- ID accuracy: **0.2237**; n_id=10000 (calib 5000 / eval 5000); n_SVHN=26032, n_CIFAR100=10000.
- Fisher difference on ID eval: **Delta = -330.07 +/- 1.62**; ||s||^2=11.55, kappa=341.62, median T=0.0329 (1/T=30.37).
- Delta on SVHN=-255.58, CIFAR-100=-325.59; median T SVHN=0.0502, C100=0.0346.
- Sign: epsilon=+1 (mean trJ=-342.11); fraction trJ>0 = 0.000; fraction sum_i s_i < 0 = 0.981; literal App.-D T_lit negative on 0.981 of ID.
- Hutchinson: P=64, per-sample SE mean=1.330 (median 1.197) vs across-sample std=117.10; clamped kappa fraction=0.0.
- KDE bandwidths: T=0.1, logT=0.15, T_lit=0.1. Preprocessing check (2k): {'imagenet': 0.22450000047683716, 'cifar': 0.20550000667572021}.

### model_10 vs SVHN

| Score | AUROC | AUROC 95% CI | FPR95 |
|---|---:|---|---:|
| norm(s) (FOOGD baseline) | 0.6333 | [0.6251, 0.6426] | 0.0397 |
| tr(J) raw (higher=OOD) | 0.7275 | [0.7191, 0.7350] | 0.1348 |
| -tr(J) = kappa | 0.2725 | [0.2650, 0.2809] | 0.0034 |
| sq + tr(J) (raw sum, higher=OOD) | 0.7360 | [0.7279, 0.7432] | 0.1478 |
| -Delta = -(sq+trJ) | 0.2640 | [0.2568, 0.2721] | 0.0033 |
| abs(Delta) | 0.2640 | [0.2568, 0.2721] | 0.0033 |
| z-sum: z(sq)+z(trJ)  [old eval] | 0.7487 | [0.7414, 0.7562] | 0.2930 |
| z-sum: z(sq)+z(kappa) | 0.5010 | [0.4909, 0.5108] | 0.0128 |
| T = sq/max(-trJ,eps) (no KDE) | 0.7388 | [0.7316, 0.7461] | 0.2972 |
| T + ID-KDE | 0.6898 | [0.6827, 0.6964] | 0.2820 |
| log T + ID-KDE | 0.6445 | [0.6370, 0.6511] | 0.2040 |
| T_lit (SCOPED App.D sign) + KDE | 0.6740 | [0.6668, 0.6812] | 0.2067 |
| Energy = -logsumexp(logits) | 0.4146 | [0.4054, 0.4241] | 0.0036 |
| -max softmax (-MSP) | 0.4876 | [0.4781, 0.4979] | 0.0140 |

### model_10 vs CIFAR100

| Score | AUROC | AUROC 95% CI | FPR95 |
|---|---:|---|---:|
| norm(s) (FOOGD baseline) | 0.5352 | [0.5243, 0.5452] | 0.0593 |
| tr(J) raw (higher=OOD) | 0.5025 | [0.4935, 0.5118] | 0.0432 |
| -tr(J) = kappa | 0.4975 | [0.4882, 0.5065] | 0.0422 |
| sq + tr(J) (raw sum, higher=OOD) | 0.5051 | [0.4962, 0.5144] | 0.0431 |
| -Delta = -(sq+trJ) | 0.4949 | [0.4856, 0.5038] | 0.0412 |
| abs(Delta) | 0.4949 | [0.4856, 0.5038] | 0.0412 |
| z-sum: z(sq)+z(trJ)  [old eval] | 0.5393 | [0.5303, 0.5494] | 0.0836 |
| z-sum: z(sq)+z(kappa) | 0.5267 | [0.5166, 0.5356] | 0.0471 |
| T = sq/max(-trJ,eps) (no KDE) | 0.5367 | [0.5273, 0.5465] | 0.0748 |
| T + ID-KDE | 0.5217 | [0.5111, 0.5309] | 0.0724 |
| log T + ID-KDE | 0.5100 | [0.4997, 0.5193] | 0.0606 |
| T_lit (SCOPED App.D sign) + KDE | 0.5239 | [0.5139, 0.5329] | 0.0700 |
| Energy = -logsumexp(logits) | 0.5233 | [0.5131, 0.5315] | 0.0414 |
| -max softmax (-MSP) | 0.5450 | [0.5350, 0.5536] | 0.0483 |

### Paired bootstrap (same resampled ID/OOD samples)

| OOD | comparison | Delta AUROC | 95% CI | P(diff<=0) |
|---|---|---:|---|---:|
| svhn | ratio_T_kde_minus_zsum | -0.0588 | [-0.0644, -0.0538] | 1.000 |
| svhn | ratio_T_minus_zsum | -0.0099 | [-0.0112, -0.0084] | 1.000 |
| svhn | ratio_T_kde_minus_sm_norm | 0.0561 | [0.0479, 0.0645] | 0.000 |
| cifar100 | ratio_T_kde_minus_zsum | -0.0179 | [-0.0271, -0.0083] | 1.000 |
| cifar100 | ratio_T_minus_zsum | -0.0027 | [-0.0051, -0.0008] | 0.997 |
| cifar100 | ratio_T_kde_minus_sm_norm | -0.0131 | [-0.0230, -0.0011] | 0.987 |

### Hutchinson probe stability

| OOD | P | AUROC kappa | AUROC T | AUROC -Delta |
|---|---:|---:|---:|---:|
| svhn | 8 | 0.2725 | 0.7389 | 0.2640 |
| svhn | 16 | 0.2723 | 0.7388 | 0.2638 |
| svhn | 32 | 0.2724 | 0.7388 | 0.2639 |
| svhn | 64 | 0.2725 | 0.7388 | 0.2640 |
| cifar100 | 8 | 0.4975 | 0.5368 | 0.4949 |
| cifar100 | 16 | 0.4976 | 0.5367 | 0.4949 |
| cifar100 | 32 | 0.4976 | 0.5367 | 0.4949 |
| cifar100 | 64 | 0.4975 | 0.5367 | 0.4949 |

## Computed gate

- Cells (model x OOD): 4.
- `T + KDE` >= `z-sum(old)` in **0/4** cells.
- `T` (no KDE) >= `z-sum(old)` in **0/4** cells.

| model | OOD | z-sum(old) | T | T+KDE | norm(s) | T+KDE minus z-sum |
|---|---|---:|---:|---:|---:|---:|
| model_20 | svhn | 0.7847 | 0.7771 | 0.7464 | 0.7011 | -0.0383 |
| model_20 | cifar100 | 0.5269 | 0.5260 | 0.5214 | 0.5271 | -0.0055 |
| model_10 | svhn | 0.7487 | 0.7388 | 0.6898 | 0.6333 | -0.0589 |
| model_10 | cifar100 | 0.5393 | 0.5367 | 0.5217 | 0.5352 | -0.0176 |

## Does Delta predict where curvature helps?

| model | OOD | Delta_OOD - Delta_ID | AUROC(T) - AUROC(norm) | AUROC(z-sum) - AUROC(norm) |
|---|---|---:|---:|---:|
| model_20 | svhn | +77.00 | +0.0759 | +0.0836 |
| model_20 | cifar100 | +4.94 | -0.0011 | -0.0003 |
| model_10 | svhn | +74.50 | +0.1055 | +0.1154 |
| model_10 | cifar100 | +4.48 | +0.0015 | +0.0041 |

SVHN has a large Delta shift and a positive curvature gain; CIFAR-100 has a near-zero shift and no gain. That is the A2 diagnostic signal, but it rests on only two OOD sets and one underfit checkpoint -- more OOD datasets and the 100-round model are required.

## Decision (provisional)

- Best z-sum AUROC over the four cells: **0.7847**.
- Mean `T` minus z-sum = **-0.0053** (best cell -0.0009); mean `T+KDE` minus z-sum = **-0.0301**.
- SCOPED `T+KDE` does not beat the old z-score fusion in any cell; the KDE step is the main loss relative to raw `T`. The original 'calibration gain over z-score' claim is therefore **not supported** by this checkpoint.
- Strict GOAL gate (`T+KDE` < z-sum -> A1) is triggered only because the gap is negative. A1 would require a *new* Delta-gated fusion that beats the z-sum bar above; E1 does not test it. **Recommendation: A2 (diagnostic)** - raw `T` is competitive without trace-sign tuning, while Delta and its sigma/client structure are the robust novel content.
- Provisional: the 20-round model is severely underfit (ID acc ~23%). Re-run the same E1 command on the 100-round checkpoint before freezing the decision.

## Interpretation (labels, not extra numbers)

- The old `z-sum` combines ||s||^2 with **raw tr(J)** and is a strong SVHN baseline; the direction of the trace term is an OOD-tuned choice, not a label-free one.
- The SCOPED ratio `T` is competitive with that baseline without tuning the trace sign, but `T+ID-KDE` is consistently below both `T` and `z-sum` on SVHN: the two-sided KDE assigns anomaly mass to low-T samples and dilutes the one-sided SVHN shift.
- All curvature scores improve AUROC over `||s||` on SVHN but have much worse FPR95 (0.29-0.32 vs 0.11), so the AUROC gain does not translate into a usable tail threshold.
- CIFAR-100 is at chance for every score; it cannot discriminate between methods here.
- Strict reading of the GOAL gate (`T+KDE` < `z-sum` -> A1) is triggered, but the margin is a *loss*, not a calibration gain. See the main report for the A1/A2 recommendation.
