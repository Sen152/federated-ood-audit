# E2 - Noise-level protocol: Delta(sigma) and T(sigma)

Source: `results/E2_sigma.json`. Command: `eval_fisher.py e2 --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt --out results\E2_sigma.json --probe-e2 32 --seed 0`

## What the training code actually does

- Loss type in the run log: `anneal_dsm`; noise type `gaussian`; sigma in [0.01, 1.0] with 100 log-spaced levels; anneal_power=2.0.
- Sigma RMS of the schedule: **0.335**; median 0.100. The score model has **no sigma input**.
- Code caveat: anneal_dsm_loss uses x_=x+sigma*v but the loss is ||s+v||^2 * sigma^2, whose minimizer is s=-v. The true conditional score is -v/sigma, so the implemented target is sigma x the true score (1/sigma scaling error). This is reported, not fixed (repo is read-only).
- Noise injection: z~ = z + sigma_eval * eps, eps~N(0,I), same eps across sigma (common random numbers); score & trace evaluated at z~.
- Sizes: n_id=10000 (calib 4000 / eval 6000), n_SVHN=26032, n_C100=10000; probe=32.

## Delta and T vs sigma_eval

`Delta if s/sigma` is a diagnostic for the code's missing 1/sigma target, not a proposed correction: it diverges as sigma->0 and is shown only to test the scaling hypothesis.

| sigma | Delta_ID | SE | sq | kappa | T med | T q05-q95 | T in [0.9,1.1] | T/sigma med | Delta if s/sigma | AUROC T SVHN | AUROC T C100 | AUROC T+KDE SVHN | AUROC T+KDE C100 |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.0000 | -344.66 | 1.51 | 10.40 | 355.06 | 0.0277 | 0.014-0.058 | 0.000 | - | - | 0.7780 | 0.5260 | 0.7490 | 0.5233 |
| 0.0025 | -344.64 | 1.51 | 10.41 | 355.05 | 0.0277 | 0.014-0.058 | 0.000 | 11.0877 | 1.52e+06 | 0.7780 | 0.5261 | 0.7493 | 0.5236 |
| 0.0050 | -344.64 | 1.51 | 10.43 | 355.07 | 0.0278 | 0.014-0.058 | 0.000 | 5.5571 | 3.46e+05 | 0.7780 | 0.5261 | 0.7490 | 0.5233 |
| 0.0100 | -344.34 | 1.50 | 10.51 | 354.85 | 0.0281 | 0.014-0.058 | 0.000 | 2.8075 | 6.96e+04 | 0.7775 | 0.5259 | 0.7488 | 0.5233 |
| 0.0250 | -342.85 | 1.48 | 11.07 | 353.92 | 0.0297 | 0.016-0.059 | 0.000 | 1.1864 | 3556.09 | 0.7752 | 0.5259 | 0.7472 | 0.5234 |
| 0.0500 | -337.57 | 1.41 | 13.02 | 350.59 | 0.0352 | 0.021-0.064 | 0.000 | 0.7037 | -1804.47 | 0.7658 | 0.5254 | 0.7402 | 0.5226 |
| 0.1000 | -318.73 | 1.19 | 20.04 | 338.77 | 0.0558 | 0.040-0.085 | 0.000 | 0.5582 | -1383.41 | 0.7210 | 0.5245 | 0.6929 | 0.5160 |
| 0.2150 | -254.38 | 0.66 | 43.90 | 298.28 | 0.1398 | 0.108-0.193 | 0.000 | 0.6503 | -437.66 | 0.5381 | 0.5146 | 0.4756 | 0.4843 |
| 0.3590 | -173.73 | 0.29 | 72.81 | 246.54 | 0.2884 | 0.226-0.369 | 0.000 | 0.8034 | -121.77 | 0.4330 | 0.5058 | 0.4497 | 0.4803 |
| 0.5990 | -78.37 | 0.17 | 104.07 | 182.45 | 0.5683 | 0.466-0.675 | 0.000 | 0.9488 | -14.52 | 0.4170 | 0.5035 | 0.4993 | 0.4921 |
| 1.0000 | 4.38 | 0.14 | 126.65 | 122.27 | 1.0361 | 0.892-1.192 | 0.692 | 1.0361 | 4.38 | 0.4454 | 0.5037 | 0.5101 | 0.4964 |

## Derived values (from JSON)

- sigma_rms = **0.335**; Delta at sigma_rms = **-186.89**; T median there = 0.2642.
- At sigma=0.1: Delta = **-318.73**, T median = 0.0558.
- Log-log slope of median T vs sigma (sigma>=0.05): **1.171**.
- At sigma=1.0: Delta = 4.38, T median = 1.0361, ||s||^2/d = 0.989, kappa/d = 0.955, fraction T in [0.9,1.1] = 0.692.
- Delta crosses ~0 only near sigma=1, where sq/dim~=kappa/dim~=1 and T~=1: this is the isotropic-Gaussian fixed point that any DSM model reaches at maximum noise, so it is not evidence that the score field is calibrated on the data manifold. At the sigma^2-weighted effective training noise (sigma_rms=0.335) Delta is ~-186.9, and at sigma=0.1 it is ~-318.7. The monotone T(sigma)~sigma^1.17 is consistent with the 1/sigma scaling error in anneal_dsm_loss.

## Interpretation

- Delta decreases monotonically in magnitude with sigma and crosses zero only near sigma=1.0. At that point ||s||^2/d and kappa/d are both ~1, i.e. the features are essentially isotropic Gaussian and the score is ~ -z. **Any** DSM model reaches this fixed point, so it is not evidence that the score field is calibrated on the CIFAR-10 feature manifold.
- At sigma=0.1 (a training level) Delta is still ~-319; at the sigma^2-weighted effective noise (0.335) it is ~-187. The identity does not hold at the training noise.
- The 1/sigma rescaling motivated by the code's missing 1/sigma target does **not** fix Delta (it diverges at small sigma and only approaches 0 near sigma=1). T/sigma is 0.56 at sigma=0.1, 0.65 at 0.215, 0.80 at 0.359, 0.95 at 0.599, 1.04 at 1.0.
- Conclusion: this checkpoint cannot support 'the identity holds at sigma_train'. It supports a weaker, still useful protocol claim: evaluating at sigma=0 is invalid, and the apparent 36x violation is strongly sigma-dependent. A clean test needs a sigma-conditioned score model trained with the correct DSM target (see report).

## Proposed E2b (not run; requires training, which is out of scope here)

1. Make the score model sigma-conditioned (concatenate sigma or FiLM); the current `MLPScore` sees only z, so it cannot represent `grad log p_sigma` at more than one sigma.
2. Use the standard DSM objective `||sigma * s(x+sigma*eps) + eps||^2` (equivalently `||s + eps/sigma||^2`), fixing the missing 1/sigma factor in `anneal_dsm_loss`.
3. Evaluate Delta(sigma) on ID at the training sigmas with P>=64; the prediction for a correct field is Delta(sigma)=0 for every sigma>0, so the informative quantity becomes the ID-vs-OOD gap in Delta at matched sigma, not a single absolute Delta.
4. Keep sigma=0 out of the protocol: features lie on a low-dimensional manifold and the identity is not defined there.
