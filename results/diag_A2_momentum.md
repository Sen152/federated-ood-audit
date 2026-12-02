# Diagnostic A2 - clean CIFAR-10 + lambda1=0 + momentum 0.9 (20 rounds)

**Result: clean CIFAR-10 test accuracy = 0.3530** (CIFAR mean/std, training-consistent
for clean CIFAR-10; 10k test). ImageNet-norm check 0.3503; clean train-5k
0.3590. Training log
`average client accuracy: 0.8394` is **train-mode, per-client local**, not clean held-out.

**Verdict: A2 < 0.60 -> stop FOOGD; no more training.** Momentum improved A
(0.1640 CIFAR-norm / 0.1642 ImageNet) to 0.3530, but the remaining gap to 0.60 is
large. The centralized check (0.83-0.87) shows the backbone/loss/data are fine; the
remaining gap is FedAvg under alpha=0.1 / local training / 20-round budget.

## Command

```powershell
cd C:\tmp\FOOGD-main
C:\Users\Windows\miniconda3\python.exe main.py --debug True --seed 0 --method FOOGD --dataset_path C:/tmp/data --num_client 10 --alpha 0.1 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 3 --batch_size 128 --num_workers 0 --momentum 0.9 --id_dataset cifar10 --lambda1 0.0 --lambda2 0.5
```

Evaluation:

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe diag_acc.py `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\diag_A2_momentum.json --device cuda --batch 256 --train-limit 5000
```

- Runtime: 10:34:38 -> 10:51:15 = **16 min 37 s** (parallel with B2).
- Checkpoint: `src/results/cifar10_0.1alpha_10clients/FOOGD_wideresnet/model_20.pt`
  (mtime 2026-11-26 10:51:15).
- No Fourier folder touched.

## Patch

Backup: `client_foogd.py.bak_before_momentum`. Backbone optimizer only:

```diff
@@ class ODGClient.__init__
         base_optimizer = torch.optim.SGD(
             params=self.backbone.parameters(),
             lr=self.learning_rate,
+            momentum=0.9,
 
         )
```

Score-model optimizer unchanged. The CLI also passes `--momentum 0.9`; the diagnostic
patch hardcodes 0.9. The odd-batch guard from diagnostic B remains in the file.

## Comparison

| Run | Clean test acc (CIFAR-norm / ImageNet) |
|---|---:|
| A: clean + lambda1=0, no momentum | 0.1640 / 0.1642 |
| **A2: clean + lambda1=0, momentum 0.9** | **0.3530 / 0.3503** |
| Centralized lr0.01/m0.9 (reference) | 0.8324 |
| Paper FOOGD target | ~0.75 |

## Caveats

- 20 rounds, one seed, alpha=0.1; the 100r budget was not run (not approved).
- Training avg acc 0.8394 is train-mode local; the global model's clean train-5k eval is
  0.3590.
- No further FOOGD training should be launched without approval.
