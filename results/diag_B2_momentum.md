# Diagnostic B2 - Fourier + SAG + momentum 0.9 (20 rounds)

**Result: clean CIFAR-10 test accuracy = 0.3991** (ImageNet mean/std, training-consistent
for FourierDGDataset; 10k test). CIFAR-norm check 0.3863; clean train-5k
0.4004. Training log `average client accuracy: 0.8083`
is **train-mode, per-client local**, not clean held-out.

**Verdict: B2 < 0.60 -> stop FOOGD; no more training.** Momentum improved the no-momentum
20r Fourier+SAG reference (0.2305 ImageNet) to 0.3991, but it is still far below 0.60.
The centralized check (0.83-0.87) shows the pipeline is fine; the remaining gap is
FedAvg under alpha=0.1 / local training / 20-round budget, not SAG or Fourier alone.

## Command

```powershell
cd C:\tmp\FOOGD-main
C:\Users\Windows\miniconda3\python.exe main.py --debug True --seed 0 --method FOOGD --dataset_path C:/tmp/data --num_client 10 --alpha 0.1 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 3 --batch_size 128 --num_workers 0 --momentum 0.9 --id_dataset cifar10_fourier_aug --lambda1 0.05 --lambda2 0.5
```

Evaluation:

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe diag_acc.py `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\diag_B2_momentum.json --device cuda --batch 256 --train-limit 5000
```

- Runtime: 10:34:38 -> 11:34:43 = **60 min 05 s** (parallel with A2; A2 finished earlier).
- Checkpoint: `src/results/cifar10_fourier_aug_0.1alpha_10clients/FOOGD_wideresnet/model_20.pt`
  (mtime 2026-11-26 11:34:43).
- The 100r Fourier checkpoint in `FOOGD_wideresnet_100r_seed0` was not touched.

## Patch

Same one-line momentum patch as A2 (backbone optimizer only):

```diff
+            momentum=0.9,
```

Backup: `client_foogd.py.bak_before_momentum`. Score-model optimizer unchanged.

## Comparison

| Run | Clean test acc |
|---|---:|
| 20r Fourier+SAG, no momentum (reference) | 0.2305 |
| **B2: Fourier+SAG, momentum 0.9, 20r** | **0.3991** (ImageNet), 0.3863 (CIFAR-norm) |
| Centralized lr0.01/m0.9 (reference) | 0.8324 |
| Paper FOOGD target | ~0.75 |

## Caveats

- 20 rounds, one seed, alpha=0.1; the 100r budget was not run (not approved).
- Training avg acc 0.8083 is train-mode local; the global model's clean train-5k eval is
  0.4004.
- No further FOOGD training should be launched without approval.
