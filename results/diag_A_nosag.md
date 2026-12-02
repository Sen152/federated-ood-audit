# Diagnostic A - Fourier + lambda1=0 (20 rounds), clean CIFAR-10 accuracy

**Result: clean CIFAR-10 test accuracy = 0.1642** (ImageNet mean/std, 10000 test images).
The same helper on the 20-round backup (Fourier + SAG) gives **0.2305**, reproducing the
E1_100r-vintage 0.2305 exactly; the measurement pipeline is therefore validated.

## Command

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe diag_acc.py `
  --ckpt C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt `
  --out results\diag_A_nosag.json --device cuda --batch 256 --train-limit 5000
```

Checkpoint mtime: `2026-11-26 09:52:20` (matches the diag A run log; the file was
overwritten by A, so it is not the old 100r model_20). GPU idle; inference only; runtime
0.077 min; batch 256.

## Numbers (all from `results/diag_A_nosag.json` unless labelled)

| Model | Training | Clean test acc | Clean train 5k acc | Training avg acc |
|---|---|---:|---:|---:|
| **A (Fourier, lambda1=0, 20r)** | Fourier + no SAG | **0.1642** | 0.1730 | 0.7078 (augmented-train log) |
| 20r backup (Fourier, SAG, 20r) | Fourier + SAG | 0.2305 | 0.2428 | n/a |
| 100r (Fourier, SAG, 100r) | Fourier + SAG | 0.2567 | 0.2542 | 0.7792 (augmented-train log) |
| Paper FOOGD target | - | ~0.75 | - | - |

Other A preprocessing checks: CIFAR-norm test 0.1640,
no-norm test 0.1000. The low accuracy is not a normalization
artifact.

## Verdict

A is ~0.16, i.e. at/below the 0.25 reference: **the Fourier augmentation is the likely culprit**. Removing SAG did not recover clean accuracy; it made it worse.

- A is **below** the 20-round backup (0.1642 vs 0.2305) and below the 100r model
  (0.1642 vs 0.2567). Removing SAG did **not** recover clean accuracy; it lowered it.
  SAG/score-model is therefore **not** the primary culprit.
- The huge gap between A's augmented-train log accuracy (0.7078) and its clean held-out
  accuracy (0.1642) points at the Fourier augmentation (or its interaction with BatchNorm
  running statistics / the train-eval distribution shift) as the dominant problem.
  This is a hypothesis, not a proof: A is one seed and 20 rounds.
- The control run with the same helper reproduces 0.2305 on the 20r backup, so the 0.1642
  is not a measurement bug.

## Caveats

- **20 rounds, one seed.** The 100r Fourier+SAG model is only 0.2567; even 100 rounds does
  not approach the ~0.75 target.
- **Training avg acc 0.7078 is augmented-train only** (50% x_ori + 50% x_s2o, train-mode
  BatchNorm). It is not a held-out clean metric. A's clean train-subset accuracy is
  0.1730.
- The diagnostic B run (clean CIFAR-10 + lambda1=0) crashed at
  `client_foogd.py:201` (`torch.split(latents, split_idx, dim=0)` on an odd last batch,
  three chunks). **B is not a result and is not evidence.**
- No training was run for this note.

## Proposed B patch (do not run without approval)

Minimal options, in order of preference:
1. `drop_last=True` on the client training DataLoader (simplest; loses <1 batch/epoch).
2. In `client.train`, if `latents.shape[0]` is odd, drop the last sample before the
   `torch.split` (and the matching target), or pad the batch to even.
3. Pad the last batch with a repeated sample and mask its loss.

The cleanest is (1); it changes only the diagnostic run's batching, not the model.
