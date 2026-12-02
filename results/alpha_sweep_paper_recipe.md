# Alpha sweep with the paper recipe (20 rounds, 1 seed)

Source: `results/alpha_sweep_paper_recipe.json`. 
Training: clean CIFAR-10 + Fourier aug, 10 clients, 20 rounds, 5 local epochs, SGD lr=0.1, momentum=0.9, weight_decay=5e-4, lambda1=0.05, lambda2=0.5, seed 0.

**This is the paper's local optimizer/epoch recipe, but still only 20 rounds and 1 seed.**

| alpha | clean test acc (ImageNet) | clean test acc (CIFAR-norm) | clean train-5k | training avg (train-mode) | runtime |
|---:|---:|---:|---:|---:|---:|
| 5 | 0.8641 | 0.8594 | 0.9018 | 0.8203 | 113.8 min |
| 1 | 0.8582 | 0.8537 | 0.8962 | 0.8435 | 111.7 min |
| 0.5 | 0.8464 | 0.8416 | 0.8808 | 0.8488 | 110.9 min |
| 0.1 | 0.3844 | 0.3749 | 0.3936 | 0.8802 | 114.2 min |

ImageNet norm is training-consistent for `FourierDGDataset`; CIFAR-norm is shown as a check. The gate conclusion is identical under either norm.

## Verdict

- **alpha=5.0, 1.0, 0.5 all >= 0.60; alpha=0.1 is 0.3844 (ImageNet) / 0.3749 (CIFAR-norm) < 0.60.**
- **Heterogeneity is the main factor.** There is a sharp boundary between alpha=0.5 (0.8464) and alpha=0.1 (0.3844). The paper recipe fixes the earlier failure for alpha>=0.5 but not at alpha=0.1.
- alpha=0.1 has the *highest* local training accuracy (0.8802) but the lowest clean test accuracy: the clients memorize their skewed partitions; FedAvg does not generalize.
- Recommendation for the Fisher paper: use alpha=0.5 or 1.0 as the main heterogeneity setting (or report the alpha=0.5 -> 0.1 boundary); do not use alpha=0.1 as the main setting without a different FL algorithm. The 100-round run was not launched; it needs approval.

## Commands

```powershell
cd C:\tmp\FOOGD-main
python main.py --debug True --seed 0 --method FOOGD --id_dataset cifar10_fourier_aug --dataset_path C:/tmp/data --num_client 10 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 5 --batch_size 128 --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 --momentum 0.9 --weight_decay 5e-4 --alpha 5.0
python main.py --debug True --seed 0 --method FOOGD --id_dataset cifar10_fourier_aug --dataset_path C:/tmp/data --num_client 10 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 5 --batch_size 128 --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 --momentum 0.9 --weight_decay 5e-4 --alpha 1.0
python main.py --debug True --seed 0 --method FOOGD --id_dataset cifar10_fourier_aug --dataset_path C:/tmp/data --num_client 10 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 5 --batch_size 128 --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 --momentum 0.9 --weight_decay 5e-4 --alpha 0.5
python main.py --debug True --seed 0 --method FOOGD --id_dataset cifar10_fourier_aug --dataset_path C:/tmp/data --num_client 10 --backbone wideresnet --device cuda:0 --communication_rounds 20 --local_epochs 5 --batch_size 128 --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 --momentum 0.9 --weight_decay 5e-4 --alpha 0.1
```

## Patch

Backup: `client_foogd.py.bak_before_paper_recipe`. Backbone optimizer only:

```diff
         base_optimizer = torch.optim.SGD(
             params=self.backbone.parameters(),
             lr=self.learning_rate,
             momentum=0.9,
+            weight_decay=self.weight_decay,
         )
```

Score-model optimizer unchanged; odd-batch guard remains. The CLI passes `--momentum 0.9 --weight_decay 5e-4`; the patch reads `self.weight_decay`.

## Caveats

- 20 rounds, 1 seed; the full paper recipe is 100 rounds x 3 seeds. Do not treat these as final paper numbers.
- Training avg is train-mode, per-client local accuracy, not clean held-out.
- alpha=0.1's local train acc is highest but clean test is lowest; this is a heterogeneity/generalization failure, not an optimization failure.
- The 100r/20r/A/B result JSONs were not modified.