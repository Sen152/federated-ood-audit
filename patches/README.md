# Patches applied to the FOOGD codebase

The training runs in the paper use the public FOOGD implementation
(Liao et al., *NeurIPS* 2024). Four files were modified. Copy them over the
corresponding paths in the original tree; no other file was changed.

| File here | Destination in the FOOGD tree | Change |
|---|---|---|
| `client_foogd.py` | `src/algorithms/FOOGD/client_foogd.py` | Adds SGD `momentum` and `weight_decay` to the local optimiser (the paper recipe), and guards against an odd final batch. |
| `main_utils.py` | `src/utils/main_utils.py` | Makes the result folder seed-aware: `_seedN` for a non-zero training seed on the default partition, `_seedN_dsM` when the partition seed is also changed. Prevents same-α runs from overwriting each other. |
| `main.py` | `main.py` | Derives the score-field dimension from the backbone (`feat_dim = backbone.fc.in_features`) and passes it to `MLPScore(in_dim=feat_dim)`. |
| `score.py` | `src/models/score.py` | `MLPScore` takes `in_dim` (default 128) instead of a hard-coded 128. |

## Why `main.py` / `score.py` changed

WideResNet-40-2 exposes a 128-d penultimate feature, while ResNet-18 exposes 512-d.
The original `MLPScore` hard-coded 128 in and 512 hidden / 128 out, so the ResNet runs
failed at the KSD step with:

```text
RuntimeError: The size of tensor a (128) must match the size of tensor b (512)
at non-singleton dimension 2
```

Making the input/output width follow the backbone fixes this. A score field must map
R^d to R^d, so both ends are set to `in_dim`. The hidden width (1024) is unchanged.
The change is inert for WideResNet (d = 128), and WideResNet loading was regression-tested
after the change.

**Caveat stated in the paper:** the ResNet-18 score head is therefore 512-d in and out,
whereas the WideResNet head is 128-d. The comparison between backbones is not a
like-for-like comparison of the score head; the representation-only results
(feature norm, Mahalanobis) are the ones that do not depend on this head.

## Behavioural changes to be aware of

- `main_utils.make_save_path` now appends a suffix for non-default seeds. Results from
  runs with `--seed 0 --dataset_seed 21` keep the original paths.
- No change to the loss, the model architecture, the data pipeline, the Dirichlet
  partitioning, or the KSD estimator.
