# E4 - |Delta_g| vs alpha

Source: `results/E4_alpha.json`. Status: **complete**. Command: `eval_fisher.py e4 --ckpt 0.1=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_100.pt --ckpt 0.3=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.3alpha_10clients\FOOGD_wideresnet\model_20.pt --ckpt 0.5=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet\model_20.pt --ckpt 1.0=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt --out results\E4_alpha.json --probe 32 --seed 0`

Found checkpoints: {'0.1': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_0.1alpha_10clients\\FOOGD_wideresnet\\model_100.pt', '0.3': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_0.3alpha_10clients\\FOOGD_wideresnet\\model_20.pt', '0.5': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_0.5alpha_10clients\\FOOGD_wideresnet\\model_20.pt', '1': 'C:\\tmp\\FOOGD-main\\src\\results\\cifar10_fourier_aug_1.0alpha_10clients\\FOOGD_wideresnet\\model_20.pt'}

Missing alphas: []

| alpha | round | Delta_g | SE | abs(Delta_g) | T median | ID acc | n_id |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 100 | -336.86 | 0.66 | 336.86 | 0.0272 | 0.2567 | 10000 |
| 0.3 | 20 | -386.37 | 1.30 | 386.37 | 0.0279 | 0.2763 | 10000 |
| 0.5 | 20 | -361.91 | 1.27 | 361.91 | 0.0267 | 0.2563 | 10000 |
| 1 | 20 | -396.66 | 1.58 | 396.66 | 0.0256 | 0.2513 | 10000 |

## Monotonicity test (|Delta_g| increases as alpha decreases)

- Sorted alphas desc: [1.0, 0.5, 0.3, 0.1]
- |Delta_g| at those alphas: [396.66, 361.91, 386.37, 336.86]
- Monotone: **False**; Spearman(alpha, |Delta|) = rho=0.800, p=0.200
- 20-round alpha=0.1 reference (`E4_alpha_20r_reference.json`): Delta_g=-345.40, abs(Delta_g)=345.40, T median=0.0277, ID acc=0.2305. Including it as a like-for-like 20-round point still does not make |Delta| monotone in alpha.

## Interpretation

- alpha=0.1 is a 100-round model; alpha=0.3/0.5/1.0 are 20-round models. The alpha trend is therefore **confounded with training length**; a like-for-like comparison needs alpha=0.1 at 20 rounds (available in `E4_alpha_20r_reference.json`) and/or a 100-round run for every alpha.
- The prediction was |Delta| increasing as alpha decreases (negative Spearman). Observed rho=0.800 (p=0.200), i.e. the opposite direction; with n=4 this is not statistically significant, but it does not support the prediction.
- The ID-acc gate matters: if the models are not converged (ID acc <0.70), the absolute |Delta_g| values and any monotonicity claim are not paper-ready.
- Do not compare absolute Delta across checkpoints trained for different numbers of rounds.

Plot: `results\E4_alpha.png`
