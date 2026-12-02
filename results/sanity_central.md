# Centralized CIFAR-10 sanity check

**Purpose:** isolate the backbone / optimizer / loss / data pipeline from FOOGD's
FedAvg + non-IID partition. Same model (`WideResNet(40,10,2,dropRate=0.3)`), same clean
CIFAR-10 (CIFAR mean/std, no augmentation), same batch 128, 20 epochs, cross-entropy only
(no score model, no SAG/MMD), SGD.

## Results (all from `results/sanity_central.json`)

| variant | lr | momentum | final test acc | best test acc | final train acc (train-mode) | train-5k eval acc | minutes |
|---|---:|---:|---:|---|---:|---:|---:|
| lr0.01_m0.0 | 0.01 | 0.0 | 0.3290 | 0.3332 (ep 19) | 0.5602 | 0.3202 | 3.01 |
| lr0.01_m0.9 | 0.01 | 0.9 | 0.8324 | 0.8324 (ep 20) | 0.8501 | 0.8934 | 3.03 |
| lr0.1_m0.9 | 0.1 | 0.9 | 0.8717 | 0.8717 (ep 20) | 0.9443 | 0.9756 | 3.02 |

**Best centralized clean test accuracy: 0.8717.** With momentum 0.9, the same
backbone/optimizer-family/loss/data reaches **0.8324** at lr=0.01 and **0.8717** at
lr=0.1. The no-momentum control (the exact FOOGD client optimizer setting) reaches only
**0.3290** after 20 epochs and is still underfit (train acc 0.5602).

## Commands

```powershell
cd C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\paper2_scale_curvature
C:\Users\Windows\miniconda3\python.exe sanity_central.py --epochs 20 --batch 128 --lr 0.01 --momentum 0.0 --seed 0 --device cuda --tag lr0.01_m0.0 --out results\sanity_central.json --append
C:\Users\Windows\miniconda3\python.exe sanity_central.py --epochs 20 --batch 128 --lr 0.01 --momentum 0.9 --seed 0 --device cuda --tag lr0.01_m0.9 --out results\sanity_central.json --append
C:\Users\Windows\miniconda3\python.exe sanity_central.py --epochs 20 --batch 128 --lr 0.1 --momentum 0.9 --seed 0 --device cuda --tag lr0.1_m0.9 --out results\sanity_central.json --append
```

Runtime: ~3.0 min per variant, ~9 min total; GPU idle at start; batch 128; no OOM.

## Verdict (per the pre-registered thresholds)

- **Centralized >= 0.60 -> the backbone / optimizer / loss / data pipeline is fine.**
  The problem is in FOOGD's federated training: FedAvg, the alpha=0.1 non-IID partition,
  and/or the client optimizer hyperparameters.
- **The specific optimizer gap:** `ODGClient.__init__` creates
  `torch.optim.SGD(params=self.backbone.parameters(), lr=self.learning_rate)` with
  **no momentum and no weight decay**. The centralized no-momentum control at the same
  lr reaches only 0.3290; adding momentum 0.9 lifts it to 0.8324 (same lr, same
  data, same model, same 20 epochs). This is a strong, specific candidate for the FOOGD
  failure, in addition to FedAvg/non-IID.
- The FOOGD B clean run (0.1897) is below the centralized no-momentum control (0.3290),
  so FedAvg/non-IID adds a further gap on top of the missing momentum.

## Proposed next step (do not run without approval)

1. Add `momentum=0.9` to the FOOGD client backbone optimizer (and consider `lr=0.1`).
   This is a one-line change in `ODGClient.__init__`; keep the score-model optimizer
   unchanged.
2. Rerun the clean CIFAR-10 + lambda1=0 20-round diagnostic (B) with momentum, and
   evaluate clean test acc exactly as in `diag_B_clean_nosag.md`.
3. Only if that recovers >=0.60 should the Fisher/? experiments be rerun on a healthy
   backbone. The existing 20r/100r checkpoints remain diagnostic only.

Do **not** run more FOOGD training without approval.

## Caveats

- Centralized, not federated; no data augmentation; one seed; 20 epochs. The comparison is
  diagnostic, not a paper result.
- The no-momentum centralized run is underfit (train 0.5602), so it is a lower bound for
  what the FOOGD optimizer can do in 20 epochs, not a direct estimate of FedAvg.
- The centralized lr=0.1/m0.9 run reaches 0.8717, above the ~0.75 FOOGD target; this
  shows the data/model/loss pipeline is capable, and the gap is in the federated setup.
