# RUN_LOG - Paper 2 Fisher-difference / SCOPED-ratio experiments

All runs are inference-only on the 20-round seed-0 backup checkpoint. `C:\tmp\FOOGD-main`
was imported read-only and not modified. No training was launched.

## Environment

- Interpreter: `C:\Users\Windows\miniconda3\python.exe` (Python 3.13.9)
- torch 2.7.0+cu128, torchvision, sklearn 1.8.0, numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.9
- GPU: NVIDIA RTX 5090 D (32 GB). `nvidia-smi` at 21:01 showed ~13.1 GB used by the
  concurrent training processes; `torch.cuda.mem_get_info()` during the runs showed
  ~32.5 GB free (training jobs were between GPU allocations), so all inference ran on
  `cuda` with batch 256. Peak allocated by `eval_fisher.py` was < 1 GB
  (`gpu_peak_gb` is recorded in `results/E1_ratio.json.meta`).
- Data: `C:/tmp/data` (CIFAR-10, CIFAR-100, SVHN; no downloads).
- Checkpoints used: `...\FOOGD_wideresnet_20r_seed0_backup\model_20.pt` and `model_10.pt`.
  The original `FOOGD_wideresnet` folder was not touched (100-round run owns it).

## New files

- `eval_fisher.py` - E1/E2/E3/E4 implementation (inference only).
- `make_reports.py` - reads `results/*.json`, writes `results/*.md` and the E4 plot.
- `results/E1_ratio.json`, `E1_ratio.md`
- `results/E2_sigma.json`, `E2_sigma.md`
- `results/E3_clients.json`, `E3_clients.md`
- `results/E4_alpha.json`, `E4_alpha.md` (pending; no E4 plot with one alpha)
- `RUN_LOG.md` (this file)

## Implementation decisions (must be read with the results)

1. **Preprocessing.** Training used `FourierDGDataset` -> `get_post_transform()` with
   **ImageNet** mean/std. The repo's `test.py` and the old `eval_foogd.py` used CIFAR
   mean/std, a train/test mismatch. E1 uses ImageNet stats and reports a 2k-image check:
   ImageNet 0.2310 vs CIFAR 0.2225 ID accuracy (model_20). The difference is small here,
   but the training-consistent choice is the defensible one.
2. **Score convention.** FOOGD's `Energy.score` and `dsm_loss*` define
   `s(z) ~= grad_z log p(z)`. Hence `J = ds/dz ~= grad^2 log p`, `tr(J) < 0` on ID, and
   `kappa = -tr(J) > 0`. Measured ID mean `tr(J)` is -356 (model_20), so the global sign
   `epsilon=+1` is selected by `epsilon=+1 iff mean_ID(trJ)<0`. `T = sq / max(-epsilon*trJ, eps)`,
   `eps=1e-6`; zero samples were clamped.
3. **SCOPED Appendix D literal sign.** Appendix D says to multiply T by
   `sign(sum_i s_i)`. That is a *per-sample* sign. In this score field `sum_i s_i < 0`
   on 86% of ID samples (model_20) and 98% (model_10), so the literal rule makes T
   negative on 86-98% of ID. We therefore use the global Fisher sign as primary and
   report the literal variant as `ratio_T_lit_kde` (sensitivity only). This is documented
   in `E1_ratio.json.models.*.sign`.
4. **KDE.** 1-D Gaussian KDE on standardized T (mean/std from the ID calibration half),
   bandwidth selected by 5-fold CV over `{0.01,0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.3,0.5}`
   maximizing mean held-out log-likelihood. Score = `-log h(T)`. `log T` KDE is reported
   as a sensitivity. ID calibration/eval split: 5000/5000 CIFAR-10 test (seed 0); KDE,
   z-score stats, and the sign are fit on the calibration half only.
5. **z-score sum.** `zsum` is the old `eval_foogd.py` convention:
   `z(||s||^2) + z(trJ)` with **raw trJ** (higher trJ = OOD here). This is a strong SVHN
   baseline because OOD has *less negative* curvature. `zsum_kappa = z(||s||^2)+z(kappa)`
   is the alternative with both terms oriented higher=OOD and is much weaker.
6. **Hutchinson.** Rademacher probes, `P=64` for E1/E3, `P=32` for E2. Per-sample SE is
   `std_over_probes/sqrt(P)`. Measured ID SE mean 1.37 vs across-sample std 119.6
   (model_20), i.e. ~1.1% of the signal; split-half correlation was 0.9997 on a probe test.
   AUROC at P=8/16/32/64 is in `E1_ratio.json.probe_stability` and changes only in the
   fourth decimal.
7. **Energy / MSP.** Energy OOD score = `-logsumexp(logits)` (higher = OOD); MSP OOD score
   = `-max softmax` (higher = OOD). Both use `bb.fc(intermediate_forward(x))`, i.e. exactly
   the same backbone logits as `bb(x)`.
8. **E2 noise injection.** `z~ = z + sigma_eval * eps`, `eps ~ N(0,I)` drawn once per
   sample and reused for every sigma (common random numbers). Score and trace are taken
   at `z~`. The model has no sigma input. Grid: `{0, 0.0025, 0.005, 0.01, 0.025, 0.05,
   0.1, 0.215, 0.359, 0.599, 1.0}`; this covers sigma/4, sigma/2 of the 0.01 endpoint and
   the full training schedule. `sigma_eval` is in feature space (128-d), not image space.
9. **E2 training-noise facts.** The run log says `ODG_loss_types=anneal_dsm`, 100
   log-spaced sigmas in [0.01, 1.0], `anneal_power=2`, Gaussian noise. The score model
   takes only `z` (no sigma). The implemented `anneal_dsm_loss` is
   `||s + v||^2 * sigma^2` for `x_=x+sigma*v`; its minimizer is `s=-v`, while the true
   conditional score is `-v/sigma`, i.e. a missing `1/sigma` factor. This is reported,
   not fixed.
10. **E3 local states.** `ODGServer.fit()` overwrites every client with the global state
    before `make_checkpoint()`; all 10 backbone and score-model hashes are identical.
    True local Delta_k is not measurable. The reported per-client table is a clearly
    labelled *surrogate*: the global model evaluated on each client's own held-out
    Dirichlet(alpha=0.1, seed=21) CIFAR-10 test partition. The partition code was copied
    from `src/data/data_partition/data_partition.py` (same numpy Generator/seed) and the
    reproduced client sizes match the training log exactly (751, 1800, 843, 691, 987,
    1511, 595, 1091, 464, 1234).

## Runs

### 1. Environment / checkpoint probe (21:01-21:05)

```powershell
nvidia-smi
C:\Users\Windows\miniconda3\python.exe -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Checkpoint probe confirmed: 10 clients, keys `backbone`/`score_model`, all 10 hashes identical
(`11573079eb7a9cbd` backbone, `a15951dfd1de9e31` score model). Score model is
`MLPScore`: 128 -> 1024 -> LayerNorm -> ELU -> 128. Feature dim 128.

### 2. Smoke tests (21:10-21:12)

```powershell
python eval_fisher.py e1 --ckpt smoke=<backup>\model_20.pt --out results\_smoke_e1.json --limit-id 2000 --limit-ood 1000 --probe 32 --boot 20
python eval_fisher.py e2 --ckpt <backup>\model_20.pt --out results\_smoke_e2.json --limit-id 2000 --limit-ood 1000 --probe-e2 16 --sigmas 0 0.01 0.1
python eval_fisher.py e3 --ckpt <backup>\model_20.pt --out results\_smoke_e3.json --limit-ood 1000 --probe 16
python eval_fisher.py e4 --out results\_smoke_e4.json --probe 16 --limit-id 1000
```

Smoke files were deleted after the full runs. Two bugs fixed here: (i) autograd tensors
needed `.detach()` before numpy; (ii) the paired bootstrap must use each score's own ID
array (it previously used one score's ID scores for both AUROCs). The final JSONs were
regenerated after the fix.

### 3. E1 final (21:42)

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\鑱旈偊瀛︿範璁烘枃\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe eval_fisher.py e1 `
  --ckpt model_20=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt `
  --ckpt model_10=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_10.pt `
  --out results\E1_ratio.json --probe 64 --boot 300 --seed 0
```

Headline (from `E1_ratio.json`; all four model x OOD cells):

| model | OOD | z-sum(old) | T | T+KDE | norm(s) | KDE - z-sum |
|---|---|---|---:|---:|---:|---:|
| model_20 | SVHN | 0.7847 | 0.7771 | 0.7464 | 0.7011 | -0.0383 |
| model_20 | CIFAR-100 | 0.5269 | 0.5260 | 0.5214 | 0.5271 | -0.0055 |
| model_10 | SVHN | 0.7487 | 0.7388 | 0.6898 | 0.6333 | -0.0589 |
| model_10 | CIFAR-100 | 0.5393 | 0.5367 | 0.5217 | 0.5352 | -0.0176 |

`T+KDE` never beats `z-sum`; raw `T` is 0.0009-0.0099 below it. KDE consistently hurts
relative to raw T (0.030-0.049 AUROC on SVHN, 0.005-0.015 on CIFAR-100). FPR95 of
T/T+KDE is ~0.29-0.32 on SVHN vs 0.106 for norm(s), so the AUROC gain does not translate
to the tail. Full tables/CIs/bootstrap in `E1_ratio.md`.

### 4. E2 final (21:44)

```powershell
C:\Users\Windows\miniconda3\python.exe eval_fisher.py e2 `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt `
  --out results\E2_sigma.json --probe-e2 32 --seed 0
```

Delta_ID: -344.7 (sigma=0), -318.8 (0.1), -186.9 (sigma_rms=0.335), +4.4 (sigma=1.0).
T median: 0.0277 (0), 0.0559 (0.1), 0.2640 (0.335), 1.0357 (1.0). At sigma=1,
`||s||^2/d=0.989`, `kappa/d=0.955`, 69% of T in [0.9,1.1] -- the isotropic-Gaussian
fixed point. The identity does **not** hold at the effective training noise; the sweep
supports "sigma=0 is an invalid evaluation point", not "Delta=0 at sigma_train".
Full table in `E2_sigma.md`.

### 5. E3 final (21:45)

```powershell
C:\Users\Windows\miniconda3\python.exe eval_fisher.py e3 `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_20r_seed0_backup\model_20.pt `
  --out results\E3_clients.json --probe 64 --seed 0
```

All client states identical -> **E3 not measurable**. Surrogate (global model, per-client
held-out data): Delta ranges -396.6 to -290.7 (std 32.8); FPR at the global 95% threshold
ranges 0.022-0.131 across clients. Threshold-transfer matrix and per-class Delta in
`E3_clients.md`. Minimal repo change needed is documented there and in the JSON.

### 6. E4 partial (21:45)

```powershell
C:\Users\Windows\miniconda3\python.exe eval_fisher.py e4 --out results\E4_alpha.json --probe 32 --seed 0
```

Only alpha=0.1 available (backup): Delta_g = -345.40 +/- 1.17, abs(Delta_g) = 345.40,
T median 0.0277, ID acc 0.2305. alpha=0.3/0.5/1.0 have no `model_20.pt` yet (their
`output.log`s were still in early rounds at 21:29). Status `partial`. Rerun the same
command when they appear; `E4_alpha.md` will fill automatically.

### 7. Reports (21:46)

```powershell
C:\Users\Windows\miniconda3\python.exe make_reports.py
```

Reads the four JSONs and writes the four markdown files. No numbers are hand-filled;
E4 plot is generated only when >=2 alphas exist.

## Findings that change the paper plan

1. **SCOPED ratio+KDE does not beat the old z-score fusion.** 0/4 cells. The raw ratio is
   competitive (within 0.010 AUROC on SVHN) but KDE removes 0.030-0.049 AUROC relative to
   raw T on SVHN (0.005-0.015 on CIFAR-100). The original "calibration gain over z-score"
   claim is not supported by this checkpoint.
2. **The Fisher difference is strongly sigma-dependent.** The apparent 36x violation at
   sigma=0 shrinks monotonically and is ~0 only at sigma=1.0, which is the Gaussian limit
   (`sq/d ~= kappa/d ~= 1`). At the sigma^2-weighted training noise (0.335) it is still
   ~-187. The clean "identity at sigma_train" claim requires a sigma-conditioned score
   model and the correct DSM target; this checkpoint cannot settle it.
3. **The DSM target has a 1/sigma scaling error in the code** (`||s+v||^2 * sigma^2`
   instead of `||sigma*s+v||^2` / `||s+v/sigma||^2`). This is a code-level observation,
   not a modification. It plausibly explains part of the monotone T(sigma) ~ sigma^1.17.
4. **Local client states are not saved.** E3 as designed is not measurable. A one-line
   change in `ODGServer.fit()` (store states before the overwrite loop) is enough for the
   next training run. The surrogate already shows large per-client data heterogeneity
   (Delta std ~33, FPR 2%-13% at a global threshold), so A3 is worth testing once local
   states exist.
5. **FPR95 vs AUROC trade-off.** Curvature scores improve AUROC on SVHN but have much
   worse FPR95 than norm(s). Any claim of practical gain must report both.

## Pending

- E4: alpha=0.3/0.5/1.0 20-round checkpoints. Do not launch training; rerun `e4`.
- E1/E2/E3 should be rerun on the 100-round alpha=0.1 checkpoint once `model_100.pt`
  exists (the 20-round model is underfit: ID acc 23%).
- A1 (if pursued) needs a new Delta-gated fusion experiment; the bar is z-sum 0.7847
  on SVHN. E1 does not test it.
- E2's clean version needs a sigma-conditioned retrain with the corrected DSM loss
  (`||sigma*s(x+sigma*eps)+eps||^2`); recipe in `E2_sigma.md` "Proposed E2b".

---

# 2026-11-26 - 100-round and alpha final eval (inference only)

## Checkpoints and gate

- alpha=0.1: `...\FOOGD_wideresnet\model_100.pt` (100 rounds).
- alpha=0.3/0.5/1.0: `...\FOOGD_{alpha}alpha_10clients\FOOGD_wideresnet\model_20.pt` (20 rounds each).
- GPU idle at start: 2.4 GB used / 32.6 GB, 6% util. All runs on `cuda`, batch 256, peak <1 GB.
- **ID-acc gate (clean CIFAR-10 test): FAIL.** model_100 = **0.2567** (< 0.70).
  The training stdout's `average client accuracy: 0.7792` is on the **Fourier-augmented
  training batches** (50% x_ori + 50% x_s2o), not on clean held-out data. Clean train-subset
  accuracy is 0.2542 and clean test accuracy is 0.2567 under ImageNet norm (0.2524 under
  CIFAR norm). The run is not converged on clean ID data despite 100 rounds.
- **Do not freeze A1/A2 on this checkpoint.**

## Commands (exact)

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature

C:\Users\Windows\miniconda3\python.exe eval_fisher.py e1 `
  --ckpt model_100=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_100.pt `
  --out results\E1_100r.json --probe 64 --boot 300 --seed 0

C:\Users\Windows\miniconda3\python.exe eval_fisher.py e2 `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_100.pt `
  --out results\E2_100r.json --probe-e2 32 --seed 0

C:\Users\Windows\miniconda3\python.exe eval_fisher.py e3 `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_100.pt `
  --out results\E3_100r.json --probe 64 --seed 0

C:\Users\Windows\miniconda3\python.exe eval_fisher.py e4 `
  --ckpt 0.1=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_100.pt `
  --ckpt 0.3=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.3alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --ckpt 0.5=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --ckpt 1.0=C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\E4_alpha.json --probe 32 --seed 0

C:\Users\Windows\miniconda3\python.exe make_reports.py --e1 E1_100r.json --e2 E2_100r.json --e3 E3_100r.json --e4 E4_alpha.json
```

## Script changes (no scoring logic changed)

- `eval_fisher.py e4`: added repeatable `--ckpt ALPHA=PATH` overrides; scan entries now use
  `setdefault` so explicit paths win; results carry `round` parsed from `model_N.pt`;
  added `monotonicity` + Spearman to the JSON.
- `make_reports.py`: added `--e1/--e2/--e3/--e4` input paths (output `.md` next to input);
  E1 report prints the ID-acc gate; E1/E2 interpretation numbers are now interpolated from
  JSON; E4 table includes round and monotonicity; E4 plot path follows the input.
- Old 20-round `E4_alpha.json` preserved as `results/E4_alpha_20r_reference.json` before
  the overwrite.

## E1_100r summary (model_100, ID acc 0.2567)

ID Delta = -336.60 +/- 0.95; sq=10.44; kappa=347.04; median T=0.0275 (1/T=36.4);
mean trJ=-347.43 -> epsilon=+1; `sum_i s_i < 0` on 36.3% of ID (literal App.-D sign
would make T negative on 36.3%).

| score | SVHN AUROC | SVHN FPR95 | C100 AUROC | C100 FPR95 |
|---|---:|---:|---:|---:|
| norm(s) | 0.7546 | 0.3225 | 0.5027 | 0.0629 |
| tr(J) raw | 0.5840 | 0.0344 | 0.4608 | 0.0180 |
| raw sum | 0.6216 | 0.0636 | 0.4625 | 0.0203 |
| z-sum old | 0.7605 | 0.3355 | 0.4775 | 0.0547 |
| z-sum kappa | 0.6786 | 0.1017 | 0.5338 | 0.0473 |
| T | 0.7688 | 0.3455 | 0.4865 | 0.0605 |
| T+KDE | 0.7317 | 0.3389 | 0.4922 | 0.0587 |
| logT+KDE | 0.6886 | 0.3064 | 0.4998 | 0.0617 |
| T_lit+KDE | 0.7036 | 0.3241 | 0.5067 | 0.0607 |
| Energy | 0.3685 | 0.0139 | 0.5976 | 0.0568 |
| MSP | 0.5152 | 0.0153 | 0.6017 | 0.0573 |

Paired bootstrap (model_100): T - zsum = +0.0083 [0.0053,0.0109] SVHN, +0.0089 [0.0040,0.0140]
C100; T+KDE - zsum = -0.0288 [-0.0331,-0.0242] SVHN, +0.0143 [0.0048,0.0230] C100.
So raw T now slightly beats z-sum, but KDE still loses on SVHN and the mean KDE-zsum gap is
-0.0071. The ID-acc gate makes all of this provisional.

Delta_OOD - Delta_ID: SVHN +23.39 (T gain +0.0142 over norm); C100 -6.33 (T gain -0.0163).
The A2 direction is still present but much weaker than at 20 rounds (+76.97 / +0.0759).

## E2_100r summary

Same feature-space Gaussian injection: `z~=z+sigma_eval*eps`, same eps across sigma, probe=32,
n_id=10000 (calib 4000/eval 6000), SVHN 26032, C100 10000. Training remains `anneal_dsm`,
100 log-spaced sigmas [0.01,1], anneal_power=2, no sigma input.

| sigma | Delta_ID | T median | AUROC T SVHN | AUROC T+KDE SVHN |
|---:|---:|---:|---:|---:|
| 0 | -336.59 | 0.0274 | 0.770 | 0.734 |
| 0.01 | -336.30 | 0.0276 | 0.769 | 0.733 |
| 0.05 | -330.60 | 0.0342 | 0.765 | 0.727 |
| 0.1 | -314.10 | 0.0541 | 0.744 | 0.700 |
| 0.215 | -254.59 | 0.1371 | 0.668 | 0.626 |
| 0.359 | -175.80 | 0.2843 | 0.600 | 0.542 |
| 0.599 | -79.90 | 0.5635 | 0.553 | 0.504 |
| 1.0 | **+3.75** | **1.0333** | 0.528 | 0.502 |

sigma_rms=0.335: Delta=-188.67, T=0.2602. At sigma=1: sq/d=0.986, kappa/d=0.957, 73.0% of T
in [0.9,1.1]. The sigma=0 vs Gaussian-limit story **holds**: Delta crosses zero only at the
isotropic-Gaussian fixed point, not at the effective training noise. Log-log slope of T vs
sigma (sigma>=0.05) = 1.181.

## E3_100r summary

All 10 client backbone and score-model hashes are identical (1 unique each) -> true local
Delta_k remains **not measurable**. Surrogate (global model on each client's held-out
Dirichlet partition) is in `E3_100r.md`; Delta mean=-333.74, std=15.65, range
[-372.16,-312.16] (less heterogeneous than the 20-round surrogate std=32.78).

## E4 summary

| alpha | round | Delta_g | abs(Delta_g) | T median | ID acc |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 100 | -336.86 | 336.86 | 0.0272 | 0.2567 |
| 0.3 | 20 | -386.37 | 386.37 | 0.0279 | 0.2763 |
| 0.5 | 20 | -361.91 | 361.91 | 0.0267 | 0.2563 |
| 1.0 | 20 | -396.66 | 396.66 | 0.0256 | 0.2513 |

**Not monotone** in the predicted direction: sorted alpha desc [1.0,0.5,0.3,0.1] gives
|Delta| [396.66,361.91,386.37,336.86]; `monotone=False`, Spearman(alpha,|Delta|)=+0.800
(p=0.200). The prediction was |Delta| increasing as alpha decreases (negative rho); the
observed direction is the opposite, though n=4 and the 0.1 point is 100 rounds while the
others are 20 rounds. The 20-round alpha=0.1 reference (`E4_alpha_20r_reference.json`) is
-345.40 / T=0.0277 / acc=0.2305; including it still does not make the 20-round series
monotone (0.5 < 0.3). Treat the prediction as **not supported** on these checkpoints.

## New files

- `results/E1_100r.json`, `E1_100r.md`
- `results/E2_100r.json`, `E2_100r.md`
- `results/E3_100r.json`, `E3_100r.md`
- `results/E4_alpha.json`, `E4_alpha.md`, `E4_alpha.png`
- `results/E4_alpha_20r_reference.json` (preserved old 20r E4)
- 20-round `E1_ratio.json`, `E2_sigma.json`, `E3_clients.json`, and their MDs were not modified.

## Updated caveats

- The 100-round run did **not** reach the 70% clean ID gate (25.67%). The 77.92% in the
  training stdout is on the augmented training distribution and is not a held-out metric.
- The alpha trend is confounded: alpha=0.1 is 100 rounds, the rest are 20 rounds; all are
  underfit. The non-monotonicity is therefore not a clean test of the Proposition.
- E2's sigma=1 zero is the Gaussian fixed point (sq/d~kappa/d~1), not evidence of a calibrated
  score field on the data manifold.
- E3 remains a surrogate only.

## Diagnostic A (2026-11-26 10:01, inference only)

```powershell
C:\Users\Windows\miniconda3\python.exe diag_acc.py `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\diag_A_nosag.json --device cuda --batch 256 --train-limit 5000
```

- A (Fourier + lambda1=0, 20r): clean CIFAR-10 test acc **0.1642** (ImageNet norm);
  CIFAR-norm 0.1640; no-norm 0.1000; clean train-5k 0.1730. Training log 0.7078 is
  augmented-train only.
- Control (same helper, 20r backup Fourier+SAG): **0.2305**, exactly reproducing the
  earlier number; pipeline validated.
- 100r Fourier+SAG: 0.2567. Paper target ~0.75.
- **Verdict:** A < 0.25 -> Fourier augmentation is the likely culprit; removing SAG made
  clean acc worse, so SAG/score-model is not the primary culprit. One seed / 20 rounds.
- B (clean CIFAR-10 + lambda1=0) crashed at `client_foogd.py:201` on an odd last batch;
  **not a result, not evidence.** Proposed patch only (drop_last=True or pad); not run.
- Files: `diag_acc.py`, `results/diag_A_nosag.json`, `results/diag_A_nosag.md`,
  `results/diag_20r_control.json`, `RETROSPECTIVE_E1.md` §12.

## Diagnostic B (2026-11-26 10:03-10:16, authorized 20-round training)

- Patch: backup `src/algorithms/FOOGD/client_foogd.py.bak_before_odd_fix`; added 4 lines
  after data/targets concatenation:
  `if data.shape[0] % 2 != 0: continue` (odd last batch; `torch.split` would return 3 chunks).
  No loss/model/scoring change.
- Command (from `C:\tmp\FOOGD-main`):
  `python main.py --debug True --seed 0 --method FOOGD --id_dataset cifar10 --dataset_path C:/tmp/data --num_client 10 --alpha 0.1 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 3 --batch_size 128 --num_workers 0 --lambda1 0.0 --lambda2 0.5`
- Runtime 12 min 13 s; clean CIFAR-10, alpha=0.1, 10 clients, lambda1=0, lambda2=0.5.
- Clean test acc (CIFAR-norm, training-consistent) **0.1897** (ImageNet 0.1899, no-norm
  0.1047); clean train-5k 0.1946; training log avg client acc 0.7501 is train-mode local.
- BN probe (inference only): eval 0.1897, BN batch-stats 0.2519, BN recalibrated on 5k
  clean train 0.2509. BN is secondary (+~6 pts), not the root cause.
- **Verdict: B < 0.40 -> FOOGD training path broken more deeply.** This revises the
  Diagnostic A Fourier verdict: Fourier is a contributor, not the root cause, because clean
  CIFAR-10 also fails. Stop this line; next diagnostic (not run) is a centralized/IID-FedAvg
  sanity check with the same backbone/optimizer/loss.
- Files: `results/diag_B_clean_nosag.md`, `results/diag_B_clean_nosag.json`,
  `results/diag_B_bn_probe.json`, `paper2_diagB_clean_nosag_fixed.log/.err`,
  `paper2_diagB_crashed_output_before_fix.log`; `RETROSPECTIVE_E1.md` Section 13.

## Centralized sanity check (2026-11-26 10:27-10:36, authorized training)

- Script `sanity_central.py`: same WideResNet(40,10,2,dropRate=0.3), clean CIFAR-10
  (CIFAR mean/std, no augmentation), batch 128, 20 epochs, CE only, SGD.
- Commands:
  `python sanity_central.py --epochs 20 --batch 128 --lr 0.01 --momentum 0.0 --seed 0 --device cuda --tag lr0.01_m0.0 --out results/sanity_central.json --append`
  and the same with `--lr 0.01 --momentum 0.9` and `--lr 0.1 --momentum 0.9`.
- Results (from `results/sanity_central.json`): final test acc 0.3290 (lr0.01/m0.0),
  0.8324 (lr0.01/m0.9), 0.8717 (lr0.1/m0.9); ~3.0 min each, ~9 min total, no OOM.
- **Verdict:** centralized >=0.60 -> backbone/optimizer/loss/data pipeline is fine;
  FOOGD's FedAvg/non-IID/client hyperparameters are the problem. Specific gap:
  `ODGClient.__init__` uses plain SGD with no momentum/weight decay; centralized
  no-momentum 0.329 vs momentum 0.9 0.832 at the same lr/epochs.
- Next (not run): add momentum=0.9 to the FOOGD client backbone optimizer and rerun the
  clean B diagnostic; do not run more FOOGD training without approval.
- Files: `sanity_central.py`, `results/sanity_central.json`, `results/sanity_central.md`,
  `RETROSPECTIVE_E1.md` Section 14.

## Momentum diagnostics A2/B2 (2026-11-26 10:34-11:34, authorized 20-round training)

- Patch: backup `client_foogd.py.bak_before_momentum`; backbone optimizer only gets
  `momentum=0.9` (one line). Score-model optimizer unchanged. Odd-batch guard remains.
- Folders renamed to preserve old diagnostics:
  `FOOGD_wideresnet_diagB_nomom`, `FOOGD_wideresnet_diagA_nosag`; 100r folder untouched.
- Two 20-round runs in parallel, same common config (seed 0, alpha=0.1, 10 clients,
  local_epochs 3, batch 128, lr 0.01, momentum 0.9):
  - A2: `--id_dataset cifar10 --lambda1 0.0 --lambda2 0.5` -> 10:34:38-10:51:15 (16m37s)
  - B2: `--id_dataset cifar10_fourier_aug --lambda1 0.05 --lambda2 0.5` -> 10:34:38-11:34:43 (60m05s)
- Clean test acc: A2 **0.3530** (CIFAR-norm; ImageNet 0.3503); B2 **0.3991**
  (ImageNet, training-consistent; CIFAR-norm 0.3863). Clean train-5k: 0.3590 / 0.4004.
  Training avg (train-mode local): 0.8394 / 0.8083.
- **Verdict: both < 0.60 -> stop FOOGD; no 100r, no more training.** Momentum improves
  A/B by ~0.17-0.19 but is not sufficient; centralized 0.83-0.87 shows the pipeline is
  fine, so the remaining gap is FedAvg alpha=0.1 / local training / 20-round budget.
- Files: `results/diag_A2_momentum.md|json`, `results/diag_B2_momentum.md|json`,
  `paper2_diagA2_momentum.log|err`, `paper2_diagB2_momentum.log|err`;
  `RETROSPECTIVE_E1.md` Section 15.

## Paper-recipe alpha sweep (2026-11-26 11:42-15:29, authorized 20-round training)

- Patch: backup `client_foogd.py.bak_before_paper_recipe`; backbone optimizer gets
  `weight_decay=self.weight_decay` on top of the existing `momentum=0.9`. Score-model
  optimizer unchanged. CLI `--momentum 0.9 --weight_decay 5e-4`.
- Paper local recipe: 5 local epochs, lr=0.1, momentum=0.9, wd=5e-4, Fourier+SAG
  (lambda1=0.05, lambda2=0.5), 10 clients, 20 rounds, seed 0. (Full paper: 100 rounds,
  3 seeds; not run.)
- Existing folders preserved: `FOOGD_wideresnet_B2_momentum`,
  `FOOGD_wideresnet_old20r_nomom`; 100r folder untouched.
- Runs in two parallel pairs: (alpha=5.0, 0.1) then (1.0, 0.5). Runtimes ~110-114 min each;
  no OOM.
- Clean test acc (ImageNet / CIFAR-norm): alpha=5.0 **0.8641 / 0.8594**; 1.0 **0.8582 /
  0.8537**; 0.5 **0.8464 / 0.8416**; 0.1 **0.3844 / 0.3749**. Clean train-5k:
  0.9018 / 0.8962 / 0.8808 / 0.3936. Training avg (train-mode local): 0.8203 / 0.8435 /
  0.8488 / 0.8802.
- **Verdict:** alpha>=0.5 passes (>=0.60), alpha=0.1 fails (<0.60). Heterogeneity is the
  main factor; sharp boundary between 0.5 and 0.1. alpha=0.1 has the highest local train
  acc but lowest test acc (memorization). Recommendation: use alpha=0.5 or 1.0 for the
  Fisher paper, or report the boundary; 100r not run (needs approval).
- Files: `results/alpha_sweep_paper_recipe.json|md`, `results/alpha_sweep_a*.json`,
  `paper2_paperrecipe_a*.log|err`; `RETROSPECTIVE_E1.md` Section 16.

## alpha=0.5 20r analyses + 100r launch (2026-11-26 15:31-15:39)

- Renamed the 20r paper-recipe folder to `FOOGD_wideresnet_20r_paperrecipe`; launched 100r
  alpha=0.5 with the paper recipe, **PID 1475488** (start 15:31:31), logs
  `paper2_100r_a0.5.log|err`, result folder `cifar10_fourier_aug_0.5alpha_10clients/FOOGD_wideresnet`.
  At 15:36 it was at round 1; **pending, hours-long**.
- E1 20r alpha=0.5: ID acc **0.8464**; Delta_ID -282.75, T median 0.0490. SVHN: norm 0.8790,
  z-sum(raw) 0.6053, z-sum(kappa) 0.8757, T 0.7927, T+KDE 0.7342, Energy 0.9215, MSP 0.9189.
  C100: norm 0.7006, z-sum(kappa) 0.7432, T 0.6049, T+KDE 0.5277, Energy 0.8228. T+KDE beats
  old z-sum 2/2 but is below the best simple (Energy) 0/2 -> A2 diagnostic, not calibration.
  Delta_OOD-Delta_ID: SVHN -95.06, C100 -57.34; curvature magnitude higher for OOD.
- E2 20r alpha=0.5: Delta -283.23 (sigma=0), -267.63 (0.1), -168.64 (sigma_rms=0.335),
  +12.44 (1.0); T median 0.0488/0.0746/0.2797/1.1015. Gaussian-limit story holds; identity
  not at training noise.
- E3 20r alpha=0.5: hashes identical (not measurable); surrogate Delta std 8.30, range
  [-297.72,-273.16], FPR 2.63-9.90% (more homogeneous than alpha=0.1).
- E4 paper-recipe 20r alpha sweep: Delta_g -284.65 (5.0), -278.35 (1.0), -284.10 (0.5),
  -382.47 (0.1); |Delta| 284.65/278.35/284.10/382.47; ID acc 0.8641/0.8582/0.8464/0.3844.
  Monotone=False, Spearman=-0.400 (p=0.600); largest |Delta| and lowest acc both at alpha=0.1.
  The alpha=0.1 cliff is explained, but strict monotone |Delta| is not supported in the
  healthy regime.
- **Decision:** A2 viable with alpha=0.5/1.0 as main and alpha=0.1 as boundary; weaken the
  Proposition to "|Delta| is flat in the healthy regime and jumps at the failure boundary".
  Do not freeze until 100r alpha=0.5 finishes (and ideally 3 seeds).
- Files: `results/E1_a0.5_20r.md|json`, `E2_a0.5_20r.md|json`, `E3_a0.5_20r.md|json`,
  `E4_alpha_paperrecipe.md|json|png`; `RETROSPECTIVE_E1.md` Section 17.

## 100r alpha=0.5 final evaluation (2026-11-27 10:26-10:31, inference only)

- model_100 available (mtime 2026-11-26 23:05:36; training avg 0.8919). Clean CIFAR-10:
  **0.8676 ImageNet / 0.8637 CIFAR-norm**; clean train-5k 0.9148.
- E1 100r: Delta_ID **-415.07**, T median **0.0266**, sq 16.83, kappa 431.90; shifts
  SVHN -66.94, C100 -71.31. SVHN: norm 0.8856, z-sum(kappa) 0.8572, T 0.8714, T+KDE 0.8556,
  Energy 0.9191; C100: norm 0.7357, z-sum(kappa) 0.7796, T 0.6653, T+KDE 0.6204,
  Energy 0.8495. T+KDE below best simple (Energy) 0/2.
- E2 100r: Delta -415.84 (0), -376.87 (0.1), -198.71 (sigma_rms=0.335), +7.08 (1.0);
  T median 0.0266/0.0606/0.2942/1.0609. Gaussian-limit story holds.
- E3 100r: hashes identical (not measurable); surrogate Delta std 8.21, range
  [-431.21,-407.85], FPR 3.93-7.43%.
- **Key comparison:** 20r alpha=0.1 (acc 0.3844, Delta -383.14, T 0.0353) vs 20r alpha=0.5
  (0.8464, -282.75, 0.0490) vs 100r alpha=0.5 (**0.8676, -415.07, 0.0266**). The healthy
  100r model has the **largest |Delta| and lowest T**, yet the best accuracy and strong
  curvature detectors. **A2 does not hold at 100r as framed.** The 20r alpha=0.1 cliff was
  a one-point coincidence; Delta is not a reliable predictor of curvature usability.
- **Recommendation:** pivot or major reframing (survey of curvature-direction instability,
  or plan D). 2 extra seeds at 100r alpha=0.5 are not worth it for A2 as framed; they would
  confirm the healthy number but not fix the diagnostic invalidity. A matched-round 100r
  alpha=0.1 and a scale-normalized Delta would be needed only if the Fisher line is kept;
  not run.
- Files: `results/E1_a0.5_100r.md|json`, `E2_a0.5_100r.md|json`, `E3_a0.5_100r.md|json`,
  `results/diag_a0.5_100r.json`, `results/E1_a0.1_20r.json` (supporting);
  `RETROSPECTIVE_E1.md` Section 18.

## Score distribution + subject-bias analysis (2026-11-27 11:20-11:24, inference only)

- Scripts: `score_distribution.py` (per-sample r/T/norm/kappa, distribution stats, per-class
  means/stds, AUROC/FPR95) and `add_subject_bias.py` (ANOVA-like between/within variance,
  F-ratio, CV, entropy). No training; five existing checkpoints.
- Command:
  `python score_distribution.py --out results/score_distribution_stats.json --probe 64 --batch 256 --seed 0`
  then `python add_subject_bias.py`. Runtime ~39 s + <1 s.
- Global mean is lossy: with all healthy models (incl 100r alpha=0.5), mean(r) z=-1.00,
  mean(T) z=-1.42; healthy 100r has mean T 0.0363 vs failed 20r alpha=0.1 0.0362.
- Distribution shape: r.class_mean_std healthy 19.57+/-0.53 vs failed 56.85 (z=+70.1);
  kappa.class_mean_std z=+32.4; r.iqr z=+13.2; T.q95/std/skew z=-4.7/-2.8/-2.5.
- Subject-bias: r.between_var healthy 344.9+/-19.0 vs failed 2909.1 (z=+135.2);
  kappa.between_var z=+63.9; r.f_ratio z=+31.6; kappa.f_ratio z=+27.7; T.f_ratio z=+6.1
  but Spearman with ID acc = -1.00 across 5. Within-class variance is not the separator
  (r.within_var z=+2.1). Entropy z is inflated by tiny healthy variance; effect ~0.008 nats.
- **Recommendation:** subject-bias/per-class dispersion separates healthy vs failed far
  better than global mean; the failed 20r alpha=0.1 is a clean outlier on r.between_var /
  F-ratio. A 100r alpha=0.1 matched control is worth running only if the team pursues this
  line; extra 100r alpha=0.5 seeds are less informative. Do not train without approval.
- Files: `results/score_distribution_stats.json|md`; `RETROSPECTIVE_E1.md` Section 19.

## Round curve + client partitions + alpha=0.3/0.2 (2026-11-27 11:29-13:23)

- 100r alpha=0.5 round curve (`round_curve.py`, 24 s): ImageNet acc 0.7874 (10), 0.8450 (20),
  0.8552 (30), 0.8573 (40), 0.8695 (50), 0.8615 (60), 0.8708 (70), 0.8778 (80), 0.8700 (90),
  0.8676 (100). Plateau starts round 50 (three consecutive <1-point gains 50->60/60->70/70->80);
  100r - 20r = +2.26 points, 100r - 50r = -0.19. 100r is only modestly better than 20r.
- Client distribution (`client_distribution.py`, <1 s) for alpha=5.0/1.0/0.5/0.3/0.2/0.1:
  mean entropy 2.232/1.935/1.776/1.475/1.426/0.913; mean TV 0.219/0.498/0.579/0.690/0.704/0.870;
  mean JSD 0.039/0.196/0.260/0.361/0.387/0.533. The 0.2->0.1 step is a sharp threshold
  (entropy -0.513, KL-uniform +0.514, TV +0.166, JSD +0.146, max TV 0.999).
- New 20r paper-recipe alpha=0.3/0.2 (parallel, PIDs 1515632/1511976, 112.4/112.6 min):
  clean acc 0.8217/0.7104 ImageNet, 0.8185/0.7063 CIFAR, train-5k 0.8482/0.7410; training avg
  0.8766/0.8884.
- Alpha grid 20r: 5.0/1.0/0.5/0.3/0.2/0.1 = 0.8641/0.8582/0.8464/0.8217/0.7104/0.3844.
  Cliff between 0.2 and 0.1; 0.2 is already degraded but healthy.
- **Recommendation:** do not spend 9h on 100r alpha=0.1 for the main line; alpha=0.5/1.0 are
  main, alpha=0.2/0.1 boundary. Optional only for a matched-round "alpha=0.1 inherently
  broken" claim; the 100r alpha=0.5 curve saturates by ~50 and the 20r alpha=0.1 failure
  looks like generalization/FedAvg, not under-training.
- Files: `results/round_curve_a0.5_100r.md|json`,
  `results/client_distribution_by_alpha.md|json`,
  `results/alpha_grid_20r_with_0.3_0.2.md|json`,
  `results/diag_a0.3_20r.json`, `results/diag_a0.2_20r.json`;
  `RETROSPECTIVE_E1.md` Section 20.

## Subject-bias across all alpha models (2026-11-27 13:26, inference only)

- Script `subject_bias_all_alpha.py` (13 s): seven checkpoints (20r alpha=5.0/1.0/0.5/0.3/0.2/0.1
  + 100r alpha=0.5); per-class r/kappa/T/norm means/stds, per-class accuracy, between/within
  variance, F, CV, entropy.
- Q1: r.between_var = 336.23/373.03/331.25/692.19/693.54/2908.44; r.F =
  0.0456/0.0629/0.0535/0.1116/0.0976/0.3585. Spearman(alpha, between_var) = -0.829
  (p=0.042); Spearman(acc, between_var) = -0.829. Not strictly monotone (1.0 > 5.0; 0.5
  drops), but a two-step rise: ~330 at 5.0/0.5, ~692 at 0.3/0.2, 2908 at 0.1. alpha=0.2 is
  intermediate (2.09x alpha=0.5, 1/4.2 of alpha=0.1). Threshold-like/accelerating.
- Q2: class mean r vs class accuracy rho = +0.419/+0.467/+0.207/+0.224/+0.091/-0.480/+0.297
  for 5.0/1.0/0.5/0.3/0.2/0.1/100r; all p>0.15 for r. No class-level r-accuracy mechanism.
  T shows significant negative rho at alpha=0.3 (-0.782, p=0.008) and 100r (-0.697, p=0.025),
  not consistent.
- Q3: alpha=0.1 top-3 between_var contributors are airplane 29.0% (r -474.3, acc .394),
  ship 25.3% (r -468.1, acc .839), frog 24.3% (r -298.4, acc .479); worst accuracy classes
  are deer (.000, r -370.2), truck (.000, r -343.9), horse (.009, r -348.5). Extreme r is
  not aligned with accuracy.
- Q4: T.f_ratio = 0.06695/0.07056/0.19276/0.14036/0.19466/0.52215; Spearman(alpha, Tf) =
  -0.943 (p=0.0048), Spearman(acc, Tf) = -0.943; with 100r (7 points) acc correlation
  -0.964. Strong but not perfect (alpha=0.3/0.2 break strict monotonicity).
- **Verdict:** subject-bias is threshold-like/accelerating, not a smooth continuous
  diagnostic and not a class-accuracy mechanism; T.f_ratio is a strong but imperfect rank
  diagnostic.
- Files: `results/subject_bias_across_alpha.md|json`; `RETROSPECTIVE_E1.md` Section 21.

## Bootstrap + naive-monitor baselines (2026-11-27 13:29-13:30, inference only)

- Script `baselines_stability.py` (14 s): 1000-bootstrap CIs for r.between_var, 500/1000/2000
  per-class subsamples, local-acc logs, 10-round weight-update norms, clean test CE proxy.
- CIs: low-alpha cluster 5.0/1.0/0.5/100r overlap; 0.3/0.2 overlap each other and separate
  from the low cluster; alpha=0.1 CI [2730.7,3105.7] far outside all healthy CIs
  (healthy upper 797.9). At 500/class the clusters still separate (0.1 min 2709.8 > 0.2 max
  833.3 > low max 424.5).
- Baselines vs ID acc (n=6): r.between_var -0.829 (p=.042); r.F -0.886; normalized
  between/mean|r|^2 -0.771; local acc final -0.943; **local acc mean -1.000**;
  clean test CE -1.000; **weight-update 10r total/backbone -0.829** (same as between_var).
- Local acc mean is the wrong-sign monitor: alpha=0.1 has highest local acc (0.8357 mean /
  0.8802 final) but lowest ID acc (0.3844). Clean test CE is a label-using perfect proxy.
- **Blunt finding: r.between_var is stable but not better than naive baselines; the label-free
  10-round weight-update norm matches its rho exactly (-0.829). The "better than a naive
  monitor" claim is not supported.**
- Training loss/client loss variance are not logged; per-client acc not logged; only
  model_10/20 exist for 20r, so weight norm is a 10-round coarse proxy.
- Files: `results/baselines_and_stability.md|json`; `RETROSPECTIVE_E1.md` Section 22.

## E1 across all alphas (2026-11-27 13:33-13:37, inference only)

- Ran the same E1 protocol (probe=64, seed 0) on the four missing 20r models alpha=5.0/1.0/0.3/0.2;
  existing values used for alpha=0.5/0.1 and 100r alpha=0.5. Runtime ~3.8 min total.
- Energy SVHN AUROC: 0.942/0.939/0.921/0.898/0.901/**0.302**; C100:
  0.837/0.836/0.823/0.805/0.798/**0.629**. Not monotone; SVHN cliffs only at alpha=0.1;
  C100 does not collapse below 0.5. At alpha=0.1 SVHN FPR95=0.0014 -> **never alarm**.
- Geometry SVHN: norm 0.934/0.769/0.879/0.766/**0.531**/0.873; T
  0.858/0.807/0.793/0.727/**0.626**/0.744; z-sum-kappa
  0.942/0.689/0.876/0.742/**0.404**/0.880. Norm and z-sum-kappa collapse at alpha=0.2
  and recover at 0.1; T is the only score >0.6 at every alpha (worst 0.626).
- Energy rank SVHN: 1,2,1,1,1,**7**; C100: 1,1,1,1,1,2. Crossover at alpha=0.1 SVHN only;
  Energy is still best at alpha=0.2 while geometry fails.
- Within-alpha spread (SVHN): 0.875/0.560/0.744/0.602/0.497/0.737; C100:
  0.589/0.563/0.538/0.499/0.414/0.156. Not monotonically increasing; C100 decreases.
- 100r alpha=0.5 consistent with 20r alpha=0.5.
- **Verdict: "logit scores invert while geometry survives" is a one-point artifact at
  alpha=0.1 on SVHN, not a monotone/threshold phenomenon. Do not build the pivot on it as
  stated.**
- Files: `results/E1_all_alpha.md|json`, `E1_a5.0_20r.json`, `E1_a1.0_20r.json`,
  `E1_a0.3_20r.json`, `E1_a0.2_20r.json`; `RETROSPECTIVE_E1.md` Section 23.

## Three-seed variance experiment (2026-11-28 08:19-13:16, authorized training)

- Wave 1: seed 1 / dataset_seed 22, alpha 0.5/0.2/0.1 in parallel (PIDs 1518096/1558156/1559472),
  08:19-10:43 (~2h24m). Clean acc gates: 0.8458/0.7166/0.5395.
- Wave 2: seed 2 / dataset_seed 23, alpha 0.5/0.2/0.1 in parallel (PIDs 1557080/1562668/1499472),
  10:44-13:07 (~2h23m). Clean acc gates: 0.8443/0.6488/0.6025.
- All 6 runs produced model_20, logs `done.`, no NaN; none below 0.20. No run excluded.
- E1 on the six checkpoints (~5.6 min total), same protocol; seed-0 E1 values reused.
- Key results: ID acc mean±std = 0.8455±0.0011 (alpha 0.5), 0.6919±0.0375 (0.2),
  0.5088±0.1122 (0.1). Max within-alpha key AUROC std = **0.169/0.181/0.324** for
  0.5/0.2/0.1 -> **Case B** (>=0.10): FL-OOD evaluation is not reproducible.
  At alpha=0.5 ID acc is stable but norm/z-sum-kappa AUROC varies by 0.16-0.17; at
  alpha=0.2 geometry is 0.62/0.65/0.56 mean±0.13/0.09/0.18 (seed0 collapse not stable);
  at alpha=0.1 Energy is 0.302/0.785/0.917 (mean 0.668±0.324; FPR95 0.001/0.074/0.600),
  so the inversion is not reproducible. Score ranking at alpha=0.1 is unstable
  (Energy rank 7/1/2).
- **Verdict: Case B. The "OOD quality decouples from accuracy" framing is not supported;
  the defensible framing is "FL-OOD evaluation is not reproducible across seeds".**
- Files: `results/seed_variance.md|json`, `E1_seed1_all.md|json`, `E1_seed2_all.md|json`,
  individual `E1_seed{1,2}_a*_20r.json`, `diag_seed{1,2}_a*.json`;
  `RETROSPECTIVE_E1.md` Section 24.

## Measurement rigor: sampling error, ICC, sign flips, MDD (2026-11-28 13:22-13:26, inference only)

- Script `measurement_rigor.py` (2m45s): 500 bootstrap resamples of the test set for AUROC CIs
  on 9 20r checkpoints (alpha 0.5/0.2/0.1 x seeds 0/1/2); ICC/sign-flip/MDD from 3-seed E1.
- Sampling std **0.0023-0.0050** mean (individual 0.0022-0.0059); seed std **0.0105-0.3236**; ratio **2.7x-86.2x**
  (typically 10-50x). Sampling error is never comparable to seed variance.
- ICC (3 alphas x 3 seeds): SVHN key scores all <0.5 (Energy 0.369, norm 0.202, T 0.069,
  z-sum-kappa 0.288); C100 key scores >0.9 (Energy 0.899, norm 0.917, z-sum-kappa 0.961;
  T 0.297 exception). Non-reproducibility is **OOD-specific**: far-OOD SVHN unstable,
  near-OOD C100 Energy/norm/z-sum-kappa stable.
- Sign flips (36 score pairs): SVHN 16.7% (alpha 0.5), **47.2%** (0.2), **47.2%** (0.1);
  C100 0%/0%/**30.6%**. Single-seed score comparisons unsafe at alpha=0.2/0.1 SVHN.
- MDD (n=3/5/10) and n for 0.02: SVHN alpha=0.5 Energy 0.033 (9 seeds), norm 0.375 (1053),
  T 0.230 (397), z-sum-kappa 0.386 (1120); alpha=0.1 Energy 0.740 (4110), geometry 0.27-0.32
  (552-748). C100 n(0.02)=5-33 (0.5/0.2), 25-72 (0.1).
- Figures: `results/fig_seed_variance.png`, `results/fig_seed_variance_bars.png` (300 dpi).
- **Verdict: rigorous but OOD-specific.** Far-OOD FL evaluation is not reproducible at n=3;
  near-OOD Energy/norm/z-sum-kappa are stable; T and alpha=0.1 C100 need multi-seed reporting.
- Files: `results/measurement_rigor.md|json`, figures; `RETROSPECTIVE_E1.md` Section 25.

## Fixed partition vs redrawn partition (2026-11-28 16:15-18:12, 2 approved runs)

- Two 20r alpha=0.5 paper-recipe runs with **dataset_seed fixed at 21**, training seeds 1/2:
  PIDs 1574968/1576500, 16:15-18:08 (~1h53m, parallel).
- Gates: clean acc 0.8410/0.8450 (seed0 0.8464); all pass.
- E1 on both (~2 min). ID acc: FIXED 0.8441 +/- 0.0028; REDRAWN 0.8455 +/- 0.0011.
- Max AUROC std across scores/OOD: **FIXED 0.1398** (trace_raw/SVHN), **REDRAWN 0.1689**
  (z-sum-kappa/SVHN); key-score max 0.1280 vs 0.1689. Fixed is ~14 points, not ~1 point.
- Partition contribution is score-specific: norm/T/T+KDE ratios 1.8-2.4 and partition
  fractions 0.69-0.82; z-sum-kappa 1.32/0.43; Energy/MSP ratios <1 (partition 0). C100
  absolute std is small but T/T+KDE/MSP have high partition fractions.
- **Verdict: seed alone produces ~14-17 AUROC points; the partition-dominance story is dead
  as the main/universal explanation. Partition is a secondary, score-specific contributor
  for feature norm/T. Do not spend the remaining 4 fixed-partition runs for the main claim.**
- Files: `results/fixed_vs_redrawn.md|json`, `E1_fixed_s{1,2}_a0.5_20r.json`,
  `diag_fixedpart_seed{1,2}.json`; `RETROSPECTIVE_E1.md` Section 26.

## Score ordering and representation mechanism (2026-11-28 18:14, inference only)

- `mechanism_analysis.py` (~4 s) on five alpha=0.5 20r models (redrawn seeds 0/1/2 with
  ds21/22/23; fixed-partition seeds 1/2 with ds21). Fixed 1000 CIFAR-10 test (100/class)
  + 1000 SVHN samples, same indices for every model, ImageNet norm, probe=64.
- Q1 cross-seed Spearman (same images): Energy pooled median **0.913**, MSP **0.850**;
  geometry norm **0.558**, T **0.554**, z-sum-kappa **0.574**. ID-only is similar
  (Energy 0.855, norm 0.615), so this is genuine reordering, not calibration/scale.
- ID-OOD pair flips (300x300): Energy **5.9%**, MSP **8.1%**; norm **26.0%**, T **26.8%**,
  z-sum-kappa **29.4%**. Geometry rankings flip for ~1 in 4 ID-OOD pairs.
- Q2 representation scores are also unstable: feat_norm sigma 0.125 (fixed) / 0.145
  (redrawn), Mahalanobis global 0.125/0.126, predicted-class 0.103/0.107; bootstrap
  sampling std only ~0.008-0.013. Score-network geometry similarly unstable (norm
  0.093/0.165, T 0.043/0.099, z-sum-kappa 0.132/0.170). Energy/MSP stable (0.030/0.016,
  0.016/0.009).
- ID feature stats drift across seeds: mean norm 7.94-8.48, within-class scatter 24.4-28.5,
  mean-vector norm 4.25-4.59, while classifier logits (Energy/MSP) stay stable.
- **Verdict: instability is in the penultimate representation geometry / backbone, not in
  the score head alone, and not in the classifier logits.** Score-network geometry inherits
  the drift. Do not attribute it to the DSM alone.**
- Figures: `results/fig_score_ordering_heatmap.png`,
  `results/fig_representation_vs_score_sigma.png` (both 300 dpi).
- Files: `results/score_ordering_mechanism.md|json`; `RETROSPECTIVE_E1.md` Section 27.

## CKA and post-hoc normalization (2026-11-28 18:20-18:23, inference only)

- `cka_normalization.py` on five alpha=0.5 20r models (redrawn seeds 0/1/2 ds21/22/23;
  fixed-partition seeds 1/2 ds21). Fixed 1000 CIFAR-10 test (100/class) + 1000 SVHN;
  full 10k ID predictions. Penultimate layer is **128-d**, not 512-d.
- Linear CKA (same 2000 images): pooled mean **0.732** (0.540-0.823); ID-only **0.889**
  (0.863-0.921); OOD-only **0.636** (0.428-0.849). Full-10k top-1 agreement mean
  **0.891** (0.870-0.917). CKA varies far more than predictions.
- Feature stats: mean norm 7.94-8.48, within-class scatter 24.4-28.5, Fisher ratio
  0.920-1.027. Scale drifts; class-separability ratio is roughly stable.
- Normalization variants (ID stats only): V1 L2 and V4 z+L2 make feat_norm constant
  (AUROC 0.5, degenerate). V2 z-score is affine and does not help (global Mahalanobis
  sigma 0.192/0.162). V4 is the best Mahalanobis variant: global 0.058/0.053,
  class-min **0.028/0.031** under absolute shrinkage, mean AUROC 0.897/0.931.
  Relative-shrinkage check: V4 class-min 0.057/0.032; the redrawn improvement is partly
  shrinkage-dependent.
- **Verdict: representation differs across seeds (CKA 0.732 pooled; OOD 0.636) while
  ID predictions agree (0.891). No post-hoc normalization universally removes the
  variance; V4 is a partial, non-degenerate fix for class-conditional Mahalanobis only.**
- Direction: V0/V2 6/6 lower=OOD; V3 flips one seed; V1/V4 degenerate.
- CKA vs |Delta AUROC| (n=10): Mahalanobis rho -0.818 to -0.830 (p 0.003-0.004);
  Energy/MSP -0.527/-0.576; score-network geometry near zero. n=10 too small and
  non-independent to overinterpret.
- Figures: `results/fig_cka_heatmap.png`, `results/fig_normalization_sigma.png`
  (both 300 dpi).
- Files: `results/cka_normalization.md|json`, `results/maha_shrink_check.json`;
  `RETROSPECTIVE_E1.md` Section 28.

## ResNet18 generality check (2026-11-28 18:59-20:38, authorized training)

- Three ResNet18 20r alpha=0.5 paper-recipe runs, redrawn ds 21/22/23, parallel
  (PIDs 1577576/1576872/1575892), 18:59:40-20:30:43 (~1h31m).
- Gates: clean test acc **0.7780 / 0.7716 / 0.7775** (ImageNet); CIFAR norm
  0.7758 / 0.7646 / 0.7767; all pass 0.35-0.90; `done.`, stderr empty, no NaN.
- Shape mismatch: `MLPScore` hardcoded 128-d input and output; ResNet18 is 512-d.
  First launch (after input adaptation) failed at KSD with verbatim
  `RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2`.
  Minimal fix: `MLPScore(in_dim)` with first and last Linear using `in_dim`; `main.py`
  passes `backbone.fc.in_features`; `eval_fisher.py`/`diag_acc.py` infer ResNet18 from
  checkpoint keys and load `MLPScore(in_dim=bb.fc.in_features)`. No KSD/loss/backbone/data change.
- E1: logit scores stable (Energy sigma 0.003 SVHN / 0.013 C100; MSP 0.008/0.006);
  geometry sigma up to 0.092 SVHN / 0.032 C100. 2x2 max ratios: 12.2x far, 2.5x near.
- Representation: feat_norm sigma 0.073; Mahalanobis global/class-min/class-pred
  0.147/0.143/0.144. CKA pooled 0.751, ID 0.784, OOD 0.798; agreement 0.818.
- **Verdict: core geometry-unstable / logit-stable mechanism replicates; the WRN
  CKA(ID)>>CKA(OOD) signature does not (ResNet gap -0.014 vs WRN +0.253). Backbone-general
  statement: logit OOD scores reproducible, geometry OOD scores not; CKA localization
  is architecture-dependent.**
- Files: `results/resnet_generality.md|json`, `results/resnet_representation.json`,
  `E1_resnet_s{0,1,2}_a0.5_20r.json`, `diag_resnet_seed{0,1,2}.json`;
  `RETROSPECTIVE_E1.md` Section 29.

## Training-budget trajectory 20r->60r plus 100r seed0 (2026-11-29 11:22-17:12, authorized training)

- Two WRN-40-2 60r alpha=0.5 paper-recipe runs, redrawn ds 24/25, parallel
  (PIDs 1612768/1584336), 11:22:40-16:55:46 (~5h33m). Logs `paper2_traj_seed3|4`.
- Gates: final clean test acc **0.8767 / 0.8852**; training avg 0.8843/0.8899;
  `done.`, stderr empty, no NaN. All `model_10..60` checkpoints present.
- E1 at every 10-round checkpoint: 12 new + 10 existing seed0 100r checkpoints
  (`results/traj_e1/`), full test sets, probe=64, ~9 min.
- Clean acc plateaus by 30-40r: 10->20 gains +4.4/+2.7 points (s3/s4);
  after 40r <=1.2 points over 20 rounds. 100r seed0 gains ~0.6 points from 60->100.
- SVHN norm new2 gap (s3-s4): **+0.116 at 20r -> +0.242 at 30r -> +0.174 at 40r
  -> -0.049 at 60r** (sign flip); all3 spread 0.147 at 20r -> **0.198 at 60r**
  (20r sigma 0.164). Seed0 at 60r is 0.760 vs 0.909/0.958 for s3/s4; seed0 at
  100r is 0.886.
- Energy stable throughout: 0.89-0.98; new2 gap <=0.035; C100 geometry gaps smaller
  than SVHN but persist.
- **Verdict: more rounds improve accuracy but do not robustly remove the feature-norm
  OOD instability; Energy was already stable. Not an under-training artifact.**
- Figure: `results/fig_training_budget.png` (2x2, 300 dpi); report
  `results/convergence_trajectory.md|json`; `RETROSPECTIVE_E1.md` Section 30.

## Camera-ready tables (2026-11-29 17:16, analysis only)

- Built `results/TABLES_FINAL.md` and `results/tables_final.json` from existing JSONs;
  no training, no re-inference.
- Table 1 AUROC and Table 2 FPR95: 82 rows each = 54 (20r WRN: 3 alpha x 2 OOD x 9 scores)
  + 10 (60r block: alpha=0.5, 5 scores x 2 OOD, seeds 0/3/4) + 18 (ResNet18: alpha=0.5,
  9 scores x 2 OOD).
- Table 3 sigma + chi-square CI: 54 rows; n=3 factors 0.5207-6.2847, warning included.
  Table 4 MDD/seeds for 0.02: 54 rows. Table 5 literature audit: 10 rows. Table 6 2x2: 4 rows.
- Numeric audit: zero differences at JSON precision across `seed_variance.json`,
  `E1_seed1_all.json`, `E1_seed2_all.json`, `E1_a*_20r.json`, `measurement_rigor.json`,
  `convergence_trajectory.json`, `traj_e1/*_r60.json`, and ResNet raw values.
- Missing cells flagged: 60r has no trJ/raw sum/z-sum raw/T+KDE (8), and 60r is alpha=0.5
  only. Unverified literature cells: FOSTER/BTFL partition status; FOOGD partition inferred
  from code; FOCoOp/Gains/FedCIGAR unstated/likely fixed.
- Updated `PAPER2_PLAN.md`: replaced the 20-round convergence threat with the 60r trajectory
  evidence; marked the 100r decision DONE/no longer needed.
- Files: `results/TABLES_FINAL.md|json`, `tables_final.py`, `tables_final_report.py`,
  `update_plan.py`; `RETROSPECTIVE_E1.md` Section 31.

## Ledger

- `C:\tmp\FOOGD-main` was read-only for E1-E4 and diagnostic A. For diagnostic B, the
  user explicitly authorized one minimal patch: `client_foogd.py` now skips odd last
  batches; backup is `client_foogd.py.bak_before_odd_fix`. No other repo file was changed.
- The Fourier result folders and the 100r/20r result JSONs were not modified.
- All result numbers in the markdown reports come from the JSON files in `results/`.


