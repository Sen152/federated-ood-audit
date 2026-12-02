# ESM package: what is here and how to recompute it

**Paper.** *What Can a Federated OOD Result Tell You? A Reproducibility Audit of
Out-of-Distribution Detection under Label Heterogeneity.* This package adds no
experiments; it expands the main-text tables and ships the per-seed JSONs.

## Contents

| path | what it is |
|---|---|
| `SUPPLEMENTARY.md` | the ESM document (S1–S8) |
| `SUPPLEMENTARY.docx` | A4 version of the same, 2 cm margins, 9 pt tables |
| `data/` | byte-identical copies of every JSON used, plus CSVs and a manifest |
| `data/MANIFEST.json`, `.md` | SHA-256, size, source path and table served, per file |
| `build/make_supplementary.py` | the generator; contains no tabulated results |
| `SUPPLEMENTARY_README.md` | this page |

Table tags follow the section: `S1` is the full AUROC variance table; `S5.3` is the
third table of S5. The Markdown and DOCX are generated from the same source, so they
cannot drift apart.

## Recompute the ESM

```text
python supplementary/build/make_supplementary.py
```

It reads `../results/` when the full project is present; when only the package is
unpacked it reads `data/`. Requirements: Python 3 standard library only (`python-docx`
and `pandoc` are needed only to rebuild the Word file). Add `--skip-docx --skip-zip`
for the Markdown + data only.

## Recompute each main-text table

| main text | how |
|---|---|
| Table 1 (partition) | S5.1–S5.8, from `client_distribution_by_alpha.json` |
| Table 5(a) WRN 20r | S1 (full 54 rows); `tables_final.json → table1_auroc.20r` |
| Table 5(b) WRN 60r | S6.1; `convergence_trajectory.json` and `traj_e1/` |
| Table 5(c) ResNet-18 | S7.1; `resnet_generality.json → e1.resnet` |
| Table 6 (2 × 2 map) | `tables_final.json → table6_2x2` (not duplicated here) |
| Table 7 (σ + χ² CI, excerpt) | S2 (full 54 rows); `table3_sigma_ci` |
| Table 8 (MDD, excerpt) | S3 (full 54 rows); `table4_mdd` |
| Table 9 (fixed vs redrawn) | `results/fixed_vs_redrawn.json` (outside ESM scope) |
| Table 10 (CKA, agreement) | S7.3–S7.4; `resnet_representation.json` |
| Table 11 (representation scores) | S7.2, S7.5; `resnet_generality.json` |
| FPR95 statements | S4 (all 82 cells with per-seed values) |

The generator script is the authoritative reduction: it joins `table1_auroc` to
`table3_sigma_ci` on `(α, OOD, score)` and raises an error if a join key is missing.
It also asserts the row counts (54, 54, 54, 82, …) before writing anything.

## File naming

- `SUPPLEMENTARY.md` / `.docx` — the document; `SUPPLEMENTARY.zip` — the package.
- `data/<original>.json` — unchanged copy of a `results/` file; the name is preserved
  so a reader can diff against the project.
- `data/traj_e1/E1_*.json` — the 22 per-checkpoint E1 outputs (the only source for
  round-wise values).
- `data/client_*.csv`, `data/pairwise_*.csv`, `data/partition_summary.csv` — derived
  client tables. `pairwise_tv.csv` / `pairwise_jsd.csv` hold the full 10 × 10 matrices
  that are too wide to print legibly.
- `data/MANIFEST.*` — one row per file: bytes, SHA-256, source, table served.

## What is not included

Model checkpoints (`model_*.pt`, ~100 MB each) are deliberately absent from the zip.
S8.5 gives the two ways to obtain them (rerun with the seeds in Table S8.1, or request
the archive). Every table can be rebuilt without them from `data/`.

## Numbers

No numeric result in `SUPPLEMENTARY.md` is typed by hand. Each table is emitted by
`build/make_supplementary.py` from the JSON fields named in its source line; the script
contains no numeric result literals. Missing values are printed as `n/a` with a reason.
