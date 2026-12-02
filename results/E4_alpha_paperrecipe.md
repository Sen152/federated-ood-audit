# E4 - |Delta_g| vs alpha

Source: `results/E4_alpha_paperrecipe.json`. Status: **complete**. Command: `eval_fisher.py e4 --ckpt 5.0=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_5.0alpha_10clients\FOOGD_wideresnet\model_20.pt --ckpt 1.0=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt --ckpt 0.5=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt --ckpt 0.1=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt --expect-alphas 0.1 0.5 1.0 5.0 --scan-root results\_empty_scan --out results\E4_alpha_paperrecipe.json --probe 32 --seed 0`

Found checkpoints: {'0.1': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_0.1alpha_10clients\\FOOGD_wideresnet\\model_20.pt', '0.5': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_0.5alpha_10clients\\FOOGD_wideresnet_20r_paperrecipe\\model_20.pt', '1': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_1.0alpha_10clients\\FOOGD_wideresnet\\model_20.pt', '5': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_5.0alpha_10clients\\FOOGD_wideresnet\\model_20.pt'}

Missing alphas: []

| alpha | round | Delta_g | SE | abs(Delta_g) | T median | ID acc | n_id |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 20 | -382.47 | 1.05 | 382.47 | 0.0353 | 0.3844 | 10000 |
| 0.5 | 20 | -284.10 | 0.81 | 284.10 | 0.0490 | 0.8464 | 10000 |
| 1 | 20 | -278.35 | 0.79 | 278.35 | 0.0446 | 0.8582 | 10000 |
| 5 | 20 | -284.65 | 0.88 | 284.65 | 0.0435 | 0.8641 | 10000 |

## Monotonicity test (|Delta_g| increases as alpha decreases)

- Sorted alphas desc: [5.0, 1.0, 0.5, 0.1]
- |Delta_g| at those alphas: [284.65, 278.35, 284.1, 382.47]
- Monotone: **False**; Spearman(alpha, |Delta|) = rho=-0.400, p=0.600

## Interpretation

- All points are **20-round** models; there is no round-length confound in this table.
- Prediction: |Delta| increases as alpha decreases (negative Spearman). Observed rho=-0.400 (p=0.600); this matches the predicted direction, but with n=4 it is not statistically significant.
- Largest |Delta_g| at alpha=0.1 (382.47); lowest ID acc at alpha=0.1 (0.3844). This is the cliff diagnostic: if the two coincide, the Fisher difference flags the heterogeneity regime where FedAvg fails.
- ID-acc gate (>=0.70): 3/4 pass; passed=['0.5', '1', '5'], failed=['0.1'] (min 0.3844, max 0.8641).

Plot: `results\E4_alpha_paperrecipe.png`
