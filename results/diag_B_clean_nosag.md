# Diagnostic B - clean CIFAR-10 + lambda1=0 (20 rounds)

**Result: clean CIFAR-10 test accuracy = 0.1897** (CIFAR mean/std, the training-consistent
normalization for this clean run; 10000 test images). With ImageNet mean/std it is
0.1899; no-norm 0.1047. Clean train-5k accuracy is
0.1946. Training log's `average client accuracy:
0.7501` is **train-mode, per-client local accuracy**, not a global held-out metric.

**Verdict: B < 0.40 -> the FOOGD training path is broken more deeply.** This also revises
the Section 12 Fourier verdict: Fourier is a contributor, but not the root cause, because clean
CIFAR-10 without Fourier (B) also fails (0.1897). The common factor is the FOOGD clean
training path (FedAvg under alpha=0.1 / local training / hyperparameters), not the
augmentation alone.

## Commands

Training (from `C:\tmp\FOOGD-main`, with the odd-batch guard applied):

```powershell
cd C:\tmp\FOOGD-main
C:\Users\Windows\miniconda3\python.exe main.py --debug True --seed 0 --method FOOGD `
  --id_dataset cifar10 --dataset_path C:/tmp/data --num_client 10 --alpha 0.1 `
  --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 3 `
  --batch_size 128 --num_workers 0 --lambda1 0.0 --lambda2 0.5
```

Evaluation (same clean eval as A; this run uses CIFAR-norm because clean CIFAR-10 training
uses CIFAR mean/std):

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe diag_acc.py `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\diag_B_clean_nosag.json --device cuda --batch 256 --train-limit 5000
```

- Runtime: 10:03:53 -> 10:16:06 = **12 min 13 s** for 20 rounds (clean CIFAR-10 is much
  faster than the Fourier runs).
- GPU: idle at start; batch 128; no OOM.
- Checkpoint: `src/results/cifar10_0.1alpha_10clients/FOOGD_wideresnet/model_20.pt`
  (mtime 2026-11-26 10:16:06). The Fourier folders were not touched.

## Patch (minimal, only batching; no scoring logic)

Backup: `src/algorithms/FOOGD/client_foogd.py.bak_before_odd_fix`.

```diff
@@ -193,6 +193,10 @@ class ODGClient(BaseClient, ABC):
                     data = classifier_set[0].to(self.device)
                     targets = classifier_set[1].to(self.device)
 
+                # [PATCH diagB] torch.split(x, n//2) returns 3 chunks for odd n; skip odd batch.
+                if data.shape[0] % 2 != 0:
+                    continue
+
                 latents = self.backbone.intermediate_forward(data)
```

This skips the odd last batch before forward/backward. It loses at most one batch per
client/epoch; no loss or model logic changed. The B crash at `client_foogd.py:201` was
exactly this odd-batch case; it is not a result and is not evidence.

## BN diagnostic (inference only, `results/diag_B_bn_probe.json`)

| Condition | Clean test acc |
|---|---:|
| Eval mode (running stats) | 0.1897 |
| BN using batch statistics (dropout off) | 0.2519 |
| BN running stats reset + recalibrated on 5k clean train | 0.2509 |

BN statistics explain ~+6 points (0.1897 -> 0.2519), but even with batch stats the global
model is only ~25% on test. **BN/FedAvg running statistics are a secondary factor, not the
root cause.** The global model does not fit the clean training union either (5k train eval
0.1946), while the per-client local train accuracy is
0.7501. This is a global-model / FedAvg generalization failure, not a data or BN-only issue.

## Comparison (clean CIFAR-10 test; both norms shown where measured)

| Model | CIFAR-norm | ImageNet-norm |
|---|---:|---:|
| A: Fourier + lambda1=0, 20r | 0.1640 | 0.1642 |
| B: clean CIFAR-10 + lambda1=0, 20r | **0.1897** | 0.1899 |
| 20r backup: Fourier + SAG, 20r | 0.2222 | 0.2305 |
| 100r: Fourier + SAG, 100r | n/a (2k check 0.2515) | 0.2567 |
| Paper FOOGD target | ~0.75 | ~0.75 |

The primary B number is CIFAR-norm 0.1897 because clean CIFAR-10 training uses CIFAR
mean/std. The verdict is unchanged under ImageNet norm (0.1899).

## Recommendation

- **Stop this diagnostic line** (Fourier/SAG variants): the clean-data control also fails
  far below the 0.75 target.
- **Specific next diagnostic (requires approval; do NOT launch automatically):** a
  centralized or IID-FedAvg sanity check with the same backbone, optimizer, loss
  (lambda1=0, lambda2=0.5) and 20 rounds.
  - If centralized/IID reaches >=0.60, the FOOGD code is fine and the problem is the
    alpha=0.1 non-IID partition / FedAvg / hyperparameters.
  - If centralized/IID also stays <0.40, the training loop, backbone, or hyperparameters
    are broken; debug the classifier path before any Fisher/OOD claim.
- The Fisher/E1/E2/E3 results on the existing checkpoints remain diagnostic only; do not
  freeze A1/A2 or write paper numbers from them.

## Caveats

- 20 rounds, one seed, alpha=0.1, 10 clients; no full 100r clean run was launched.
- Training avg acc 0.7501 is train-mode per-client local accuracy; the global model's
  clean train-5k eval accuracy is 0.1946.
- The B run is clean CIFAR-10, so its training-consistent norm is CIFAR mean/std; A used
  ImageNet mean/std because of FourierDGDataset. Both are reported.
- The BN probe is inference-only and does not modify the checkpoint; it is a diagnostic,
  not a new result.
