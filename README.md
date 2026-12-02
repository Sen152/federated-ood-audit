# Federated OOD reproducibility audit

Code, per-seed results, and reproduction scripts for the manuscript

> **What Can a Federated OOD Result Tell You? A Reproducibility Audit of Out-of-Distribution Detection under Label Heterogeneity**
> Zhong Yusen, Institute of Digital Technology and Applications, Guangzhou Huashang College
> ORCID 0009-0000-6402-7534

## What the study finds, in three lines

1. The **classifier** is reproducible across client partitions and training seeds
   (CIFAR-10 identification accuracy 0.8455 ± 0.0011 at α = 0.5).
2. The **OOD detectors built on it are not**: feature-geometry scores move by
   0.10–0.17 AUROC across three seeds on far-OOD SVHN, while logit scores move by
   0.01–0.03 — a 12× separation that is nearly identical on WideResNet-40-2 and ResNet-18.
3. The variance lives in the **penultimate representation**, not in the learned score head:
   detectors that never touch the score network already inherit it. Near-OOD CIFAR-100
   compresses the effect.

The practical consequence is a reporting protocol: for a federated OOD claim, state the
seed count, report the raw per-seed values and the sign-flip rate, and price the claim
against the minimum detectable difference.

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | The manuscript (`MANUSCRIPT.md`, `MANUSCRIPT.docx`) |
| `code/` | Evaluation, statistics, table and figure generation scripts |
| `results/` | Every per-seed result JSON, the markdown reports, and the CSVs behind the tables |
| `figures/` | The seven paper figures (PNG for the Word file) and `submission/` (vector PDF + 600 dpi TIFF) |
| `supplementary/` | Electronic supplementary material: 21 tables, data files with checksums, and the generator |
| `patches/` | The two files we changed in the FOOGD codebase, to be copied over the original tree |
| `docs/` | Run log, final numeric audit, and the restructure log |

## Reproducing the results

### 1. Environment

Verified on a single NVIDIA RTX 5090 D (32 GB), Windows, Python 3.11.15,
PyTorch 2.8.0+cu128. A `requirements.txt` with the direct dependencies is included;
any recent PyTorch with CUDA support should work.

### 2. Base federated-learning code

Training uses the public FOOGD implementation (Liao et al., NeurIPS 2024).
Download that repository, then copy the two files from `patches/` over it:

- `patches/client_foogd.py` → `src/algorithms/FOOGD/client_foogd.py`
  - adds SGD momentum and weight decay to the local optimiser (the paper recipe),
  - guards against an odd final batch.
- `patches/main_utils.py` → `src/utils/main_utils.py`
  - makes result folders seed-aware (`_seedN`, `_seedN_dsM`) so runs at the same α
    with different seeds do not overwrite each other.

Neither patch changes the loss, the model, the data pipeline, or the KSD estimator.

### 3. Train

Paper recipe: 10 clients, 5 local epochs, batch size 128, SGD with lr 0.1,
momentum 0.9, weight decay 5e-4, λ₁ = 0.05, λ₂ = 0.5, Fourier augmentation, 20 rounds
(60 rounds for the training-budget trajectories).

```bash
python main.py --debug True --method FOOGD --id_dataset cifar10_fourier_aug \
  --dataset_path /path/to/data --num_client 10 --alpha 0.5 --backbone wideresnet \
  --device cuda:0 --communication_rounds 20 --local_epochs 5 --batch_size 128 \
  --num_workers 0 --learning_rate 0.1 --lambda1 0.05 --lambda2 0.5 \
  --momentum 0.9 --weight_decay 5e-4 --seed 0 --dataset_seed 21
```

Run groups used in the paper (see `docs/RUN_LOG.md` for every command actually issued):

| Purpose | α | training seeds | partition seeds (`--dataset_seed`) |
|---|---|---|---|
| Main three-seed group | 0.5, 0.2, 0.1 | 0, 1, 2 | 21, 22, 23 |
| Fixed-partition control | 0.5 | 1, 2 | 21, 21 |
| Training-budget trajectories | 0.5 | 0, 3, 4 | 21, 24, 25 |

### 4. Evaluate and rebuild the tables

Each script documents its own CLI in its header; the exact invocations are recorded in
`docs/RUN_LOG.md`. The usual order is:

```text
code/eval_fisher.py            # AUROC / FPR95 for the nine scores on SVHN and CIFAR-100
code/diag_acc.py               # clean identification accuracy
code/measurement_rigor.py      # bootstrap sampling error, ICC, sign-flip rate, MDD
code/cka_normalization.py      # CKA, representation-only scores, normalisation variants
code/convergence_trajectory.py # per-round evaluation of saved checkpoints
code/resnet_generality.py      # the ResNet-18 replication
code/tables_final.py           # regenerates every table from results/*.json
code/make_print_figures.py     # regenerates the seven figures
```

`results/tables_final.json` is the single source of truth for the numbers in the paper;
`code/tables_final.py` rebuilds the tables from it, and `supplementary/` contains a
package-only rebuild that reproduces the supplementary document byte for byte.

### 5. Data

CIFAR-10, CIFAR-100 and SVHN are public and are **not** redistributed here. The
Fourier-augmented CIFAR-10 variant and the Dirichlet partitions are produced by the
FOOGD data pipeline; the realised partition statistics for α ∈ {5.0, 1.0, 0.5, 0.3, 0.2, 0.1}
are in `supplementary/SUPPLEMENTARY.md` (Tables S5.1–S5.8).

## What is not included

- **Model checkpoints** (~100 MB each). They can be regenerated with the commands above,
  or requested from the author.
- **Datasets.** Download from their official sources.

## Result files

`results/*.json` are per-experiment records. The naming is:

- `E1_<setting>_a<alpha>_<rounds>r.json` — AUROC/FPR95 for one checkpoint
- `diag_*.json` — clean accuracy for one checkpoint
- `seed_variance.json`, `measurement_rigor.json`, `fixed_vs_redrawn.json`,
  `cka_normalization.json`, `convergence_trajectory.json`, `resnet_generality.json` — the
  analyses behind the corresponding sections
- `tables_final.json` — every number in the paper's tables, keyed by table

## Citation

If you use this artifact, please cite the manuscript:

```bibtex
@article{zhong2026federatedood,
  author  = {Zhong, Yusen},
  title   = {What Can a Federated {OOD} Result Tell You? A Reproducibility Audit of
             Out-of-Distribution Detection under Label Heterogeneity},
  year    = {2026},
  note    = {Manuscript; code and results at https://github.com/Sen152/federated-ood-audit}
}
```

## License

MIT — see `LICENSE`.

## Contact

Zhong Yusen — 1035427530@qq.com
