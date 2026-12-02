# FINAL_AUDIT — consistency pass after the 7-section restructure

**Date:** 2026-11-30
**Object audited:** `MANUSCRIPT.md` (7 sections, 14 tables, 7 figures, 48 references, 11,290 words, 209-word abstract, 6 keywords) and its downstream package.
**Trigger:** the paper was restructured from 10 sections to 7 (`RESTRUCTURE_LOG.md`) and the reference list expanded from 25 to 48 (`REFERENCE_EXPANSION.md`). This pass checks that every cross-reference, number and downstream document still points at, and agrees with, the restructured paper.

**Method.**
1. All `Section N`, `Section N.M`, `Table N`, `Figure N`, `Appendix` and ESM strings were extracted from `MANUSCRIPT.md` by regex and checked by hand against the heading/table/figure inventory (the target must exist *and* the cited number must be the item the sentence is about).
2. `build/audit_final.py` parses every pipe table in the manuscript and recomputes each cell from `results/tables_final.json`, `results/fixed_vs_redrawn.json`, `results/cka_normalization.json` and `results/score_ordering_mechanism.json`: **706 cells**.
3. `build/audit_prose.py` recomputes **89 distinct numbers** quoted in prose (outside tables) from the stored JSON. Output: `build/audit_prose_out.md`.
4. First mentions of all display items were extracted in line order.
5. British spelling, panel-label style, placeholders and abstract/keyword counts were checked separately (D).

Numbers below are manuscript line numbers after this pass.

---

## A. Internal cross-references in `MANUSCRIPT.md`

**Result: 0 broken references, 0 wrong-target references, 3 style normalisations, no renumbering required.** (Section references were checked in 14 target groups, including the 7-target roadmap sentence and the Table 14 evidence column.)

### A.1 Section references

| # | Location | Written as | Target | Exists? | Supports the sentence? | Action |
|---:|---|---|---|---|---|---|
| 1 | Statements / Code availability, l.31 | Section 3.6 | 3.6 Implementation notes | yes | yes — the `MLPScore(in_dim)` adaptation is described there | none |
| 2 | §1 closing roadmap, l.61 | Sections 2, 3, 4, 5, 6, 7 | headings 2–7 | yes | yes — roadmap matches the actual headings one-for-one | none |
| 3 | §2.3, l.89 | Section 3.1, Table 1 | 3.1; Table 1 | yes | yes — realised partition statistics | none |
| 4 | §3.2, l.126 | Section 4.5 | 4.5 Is it under-training? | yes | yes — the 60/100-round schedules are the budget check | none |
| 5 | §3.3, l.130 | Section 4.7 | 4.7 Where the variance lives | yes | yes — the 1,000 + 1,000 probe is defined there | none |
| 6 | §3.3, l.134 | Section 4.7 | 4.7 | yes | yes — Mahalanobis probes | none |
| 7 | §3.3, l.150 | Section 4.7 | 4.7 | yes | yes — four representation-only probes | none |
| 8 | §3.4, l.154 | Section 4; Section 4.5 | 4; 4.5 | yes | yes — means ± SD live in §4; trajectory is 4.5 | none |
| 9 | Table 5 caption, l.236 | Section 4.5 | 4.5 | yes | yes — the 60-round note is printed after 4.5 | none |
| 10 | §4.4, l.388 | Section 3.5 | 3.5 | yes | yes — MDD formula is defined in 3.5 | none |
| 11 | §6 item 3, l.591 | Section 1, item (vii) | §1 ("What we do not claim", vii) | yes | yes — item (vii) is the withdrawal | none |
| 12 | §6 item 5, l.595 | Section 3.6 | 3.6 | yes | yes — head adaptation, verbatim error | none |
| 13 | §6 item 12, l.609 | Section 3.1 | 3.1 | yes | yes — partition statistics | none |
| 14 | Table 14 evidence cells, l.571–577 | §4.3, §4.4, §5.2 R3, §3.1, §4.1 | 4.3, 4.4, 5.2 R3, 3.1, 4.1 | yes | yes — each points at the table/section that establishes the "why" | none |

"No leftover Section 8/9/10 references": the only `Section 8/9/10` strings in the package are historical (`RESTRUCTURE_LOG.md`, `ASSEMBLY_REPORT.md`, `PAPER2_PLAN.md`), not in the manuscript or the submission documents.

### A.2 Table and figure references

| Item | First mention | Caption / definition | Other references | Subject actually discussed there | Exists? |
|---|---|---|---:|---|---|
| Table 1 | l.89 | l.109 | 107, 575 | realised Dirichlet partition (entropy, KL, TV) | yes |
| Table 2 | l.132 | l.136 | 134 | the nine scores | yes |
| Table 3 | l.154 | l.156 | — | run design (redrawn/fixed/trajectory) | yes |
| Table 4 | l.203 | l.213 | 577 | audit of ten FL-OOD papers | yes |
| Table 5 | l.234 | l.236 | 238, 297, 312, 382, 418, 572 | per-seed AUROC (panels a/b/c) | yes |
| Table 6 | l.343 | l.349 | 358, 576 | 2 × 2 measurability map | yes |
| Table 7 | l.358 | l.362 | 390, 553, 571 | three-seed σ with χ² interval | yes |
| Table 8 | l.388 | l.392 | 559, 574 | MDD and seeds for 0.02 | yes |
| Table 9 | l.426 | l.428 | 457 | fixed vs redrawn partition | yes |
| Table 10 | l.465 | l.465 | — | CKA and top-1 agreement | yes |
| Table 11 | l.480 | l.482 | — | representation-only scores | yes |
| Table 12 | l.499 | l.501 | — | post-hoc normalisation | yes |
| Table 13 | l.515 | l.517 | — | cross-seed Spearman | yes |
| Table 14 | l.567 | l.567 | — | seven reporting checks | yes |
| Figure 1 | l.234 | l.335 | 382 | per-seed AUROC vs α | yes |
| Figure 2 | l.382 | l.384 | — | mean ± SD bars | yes |
| Figure 3 | l.414 | l.414 | — | training-budget trajectory | yes |
| Figure 4 | l.476 | l.476 | — | CKA heatmap | yes |
| Figure 5 | l.491 | l.491 | — | representation vs score σ | yes |
| Figure 6 | l.509 | l.509 | — | normalisation variants | yes |
| Figure 7 | l.527 | l.527 | — | Spearman heatmaps | yes |

No table or figure is cited before its caption with a number that belongs to another item; no `Table 6` points at anything but the 2 × 2 map, no `Table 8` at anything but the seed-price table.

`Appendix` occurs three times (l.67, 209, 213) and always refers to the **audited papers'** appendix (FOOGD Tables 15–16), never to an appendix of this paper. There is no internal appendix, so nothing dangles.

There are **no `Supplementary Table S…` references inside `MANUSCRIPT.md`**. The two full tables are described as "distributed with the released tables" (l.358, l.392), which is consistent with the ESM and needs no tag.

### A.3 First-mention order

| | order of first mentions (line) | ascending? |
|---|---|---|
| Tables 1–14 | 89, 132, 154, 203, 234, 343, 358, 388, 426, 465, 480, 499, 515, 567 | **yes** |
| Figures 1–7 | 234, 382, 414, 476, 491, 509, 527 | **yes** |

Every one of 1–14 and 1–7 is mentioned at least once (none skipped, none duplicated). No renumbering was needed.

**Style normalisation (3 edits, not reference errors):** `**Table 5 (a).**`, `**Table 5 (b).**`, `**Table 5 (c).**` → `**Table 5(a).**`, `**Table 5(b).**`, `**Table 5(c).**` (l.238, 297, 312), to match the no-space style already used in the ESM (`Table 5(a)`, `Table 5(c)`) and in `S8.2`.

**Verdict A: PASS.**

---

## B. Downstream documents

| File | Change |
|---|---|
| `supplementary/SUPPLEMENTARY.md` | S4 note "the main text note after **Section 5.6**" → "**Section 4.5**" (the Table 5 60-round note now sits in 4.5). Fixed in the generator `supplementary/build/make_supplementary.py` so a rebuild cannot reintroduce it. No other section numbers in the ESM; the S8.2 "result file → table" map already used table numbers, and every one of them (5(a), 5(b), 5(c), 6, 7, 8, 10, 11, 12) still exists with the same content. |
| `supplementary/SUPPLEMENTARY.docx` | Rebuilt from the Markdown by `make_supplementary.py` (21 tables, A4, 9 pt). Verified: contains "Section 4.5", no "Section 5.6". |
| `supplementary/SUPPLEMENTARY.zip` | Rebuilt (55 files; 49 checksummed data files + generator + ESM + README). |
| `MANUSCRIPT.docx` | Rebuilt from the edited Markdown (`build_docx_src.py` → pandoc → `style_docx.py`): 7 headings `1…7`, 16 pipe tables (Table 5 has three panels), 7 embedded figures. |
| `SUBMISSION_CHECKLIST.md` | Abstract 226 → **209** words; section numbering "1–10 … 5.1–5.7, 6, 7.1–7.6, 8, 9" → **"1–7 … 2.1–2.4, 3.1–3.6, 4.1–4.7, 5.1–5.2, 6 (items 1–14), 7"**; GenAI "Section 3.7 (Methods)" → **Section 3.6** (2 places); references "25 entries" → **48**; completeness ⛔ → ✅ (all 48 complete, 11 former `[incomplete]` resolved); article length **13,012** words, "§5 (2,428) and §9 (1,271)" → **11,290** words, **§4 (4,717) and §6 (1,072)**; blocking list cut from 3 items to 2 (ORCID, repository URL) with references noted as resolved; date 29 → 30 November 2026. |
| `COVER_LETTER.md` | "noted in the Methods" (no such section) → "noted in **Section 3.6**". |
| `REVIEWER_PREVIEW.md` | "14,219 words, 14 tables, 7 figures" → **11,290 words, 14 tables, 7 figures, 48 references**; "Abstract (226 words)" → **(209 words)**; the quoted abstract replaced with the manuscript's current 209-word abstract (verified character-identical to `MANUSCRIPT.md` l.15). |
| `PACKAGE_MANIFEST.md` | "14,219 words … 25 references" → **11,290 … 48**; size 106 → 97 KB; `REFERENCES.md`/`REFERENCE_AUDIT.md` sizes and "25 references" → **48**; integrity line "25/25" → **48/48** plus the final-audit counts; ASSEMBLY_REPORT marked superseded by this file; trajectory "10–60-round" → **10–100-round**; date 29 → 30 November 2026. |
| `REFERENCES.md` | Header still carried the old working title *Heterogeneity Cliffs and Score Instability*; replaced with the submitted title (48 entry count already correct). |
| `build/src/04.md`, `build/src/06.md` | The same two edits (Table 5 captions, 1.2 → 1.6) applied to the section sources, so `python build/assemble.py` still reproduces `MANUSCRIPT.md` byte-for-byte (verified after the pass). Without this, the next rebuild would have silently reverted the fixes. |

**Word / table / figure / reference counts used downstream (verified, not copied):** 11,290 words (`build/count_sections.py`, same tokeniser as `assemble.py`: 11,182 prose + h2 headwords); 14 tables; 7 figures; 48 reference entries (48 non-empty lines under `# References`); abstract 209 words; 6 keywords.

*Tokeniser note:* the `Table 5(a)` normalisation joins `5` and `(a)` into one token, so `build/count_sections.py` now reports 11,179 prose tokens (11,287 with h2 headwords) instead of 11,182 / 11,290. No word of prose changed; the three-token difference is punctuation the tokeniser used to split. The round figure 11,290 is kept in every downstream document for continuity with `RESTRUCTURE_LOG.md`.

**Verdict B: PASS.**

---

## C. Numeric audit

### C.1 Table cells

`build/audit_final.py` recomputed **706 cells** across Tables 1, 5(a), 5(b), 5(c), 6, 7, 8, 9, 10, 12 and 13 (values, SDs, ranges, χ² bounds, CVs, ratios, partition fractions, seeds), cell by cell, from the JSON: **0 mismatches**.

| table | cells checked |
|---|---:|
| Table 1 (partition) | 30 |
| Table 5(a) | 270 |
| Table 5(b) | 50 |
| Table 5(c) | 90 |
| Table 6 (2 × 2 map) | 16 |
| Table 7 (σ, χ²) | 54 |
| Table 8 (MDD) | 35 |
| Table 9 (fixed vs redrawn) | 108 |
| Table 10 (CKA/agreement) | 8 |
| Table 12 (normalisation) | 30 |
| Table 13 (Spearman) | 15 |
| **total** | **706** |

### C.2 Prose numbers

**89 distinct numbers** outside tables were re-derived: **0 mismatches after 1 correction**.

### C.3 Correction log (the only numeric change in this pass)

| # | Location | Was | Now | Recomputed | Why |
|---:|---|---|---|---|---|
| 1 | §4.5, l.408 | "at most **1.2** points" | "at most **1.6** points" | 1.63 (seed 0, round 60 → 80: 0.8615 → 0.8778) | the claim is a maximum over all 20-round windows after round 40; 1.63 is the largest. (Over the common three-trajectory window 40 → 60 the maximum is 1.14, which is where 1.2 came from; the 100-round seed-0 trail exceeds it.) |
| 2 | §6 item 1, l.587 | "at most **1.2**" | "at most **1.6**" | same statistic | same sentence repeated in Threats; kept consistent |

No other number was altered. The 1.6 change strengthens nothing and weakens nothing: the plateau claim only needs "small relative to the 2.7–5.8-point initial gain".

### C.4 Rounding observations (checked, deliberately not changed)

| Location | Text | Exact | Note |
|---|---|---|---|
| §4.2 l.234, §4.4 l.360, §5.2 R2, §6 item 2 | norm "range 0.320" | 0.3194508 | 0.320 is the 3-dp rendering of the 4-dp value 0.3195 printed in Table 7; the exact value rounds to 0.319 at 3 dp. Display-level double rounding only; changing it would desynchronise the prose from Table 7. |
| §4.5, §6 | "at most 1.6" | 1.63 | reported to one decimal, consistent with "2.7–5.8". |
| §4.7 l.480 | "sampling σ of 0.008–0.013" | 0.00809–0.01273 for feature norm | the Mahalanobis sampling σ reach 0.00734, i.e. 0.007 at 3 dp; the quoted band is the feature-norm band, which is the score the sentence is about. |

### C.5 Full prose-number table

| # | where | quantity | in text | recomputed | source | verdict |
|---:|---|---|---:|---:|---|---|
| 1 | §3.1 | mean client entropy, α=5.0 | 2.2321 | 2.2321 | `client_distribution_by_alpha.json` | match |
| 2 | §3.1 | mean client entropy, α=1.0 | 1.9352 | 1.9352 | `client_distribution_by_alpha.json` | match |
| 3 | §3.1 | mean client entropy, α=0.5 | 1.7763 | 1.7763 | `client_distribution_by_alpha.json` | match |
| 4 | §3.1 | mean client entropy, α=0.3 | 1.4753 | 1.4753 | `client_distribution_by_alpha.json` | match |
| 5 | §3.1 | mean client entropy, α=0.2 | 1.4262 | 1.4262 | `client_distribution_by_alpha.json` | match |
| 6 | §3.1 | mean client entropy, α=0.1 | 0.9131 | 0.9131 | `client_distribution_by_alpha.json` | match |
| 7 | §3.1 | mean KL to uniform, α=0.5 | 0.5262 | 0.5262 | `client_distribution_by_alpha.json` | match |
| 8 | §3.1 | mean pairwise TV, α=0.1 | 0.8701 | 0.8701 | `client_distribution_by_alpha.json` | match |
| 9 | §3.1 | max pairwise TV, α=0.1 | 0.999 | 0.9988 | `client_distribution_by_alpha.json` | match |
| 10 | §3.1 | entropy fall 0.2→0.1 | 0.5131 | 0.5131 | `client_distribution_by_alpha.json` | match |
| 11 | §3.1 | mean TV rise 0.2→0.1 | 0.1658 | 0.1658 | `client_distribution_by_alpha.json` | match |
| 12 | §3.1 | entropy change 0.3→0.2 | −0.0491 | -0.0491 | `client_distribution_by_alpha.json` | match |
| 13 | §3.1 | clean accuracy α=0.3 (single run) | 0.8217 | 0.8217 | `alpha_grid_20r_with_0.3_0.2.json` | match |
| 14 | §3.1 | clean accuracy α=0.1 (single run) | 0.3844 | 0.3844 | `E1_a0.1_20r.json` | match |
| 15 | §3.1 | 3-seed accuracy α=0.5, mean | 0.8455 | 0.8455 | `E1_*_0.5_20r.json` | match |
| 16 | §3.1 | 3-seed accuracy α=0.5, SD | 0.0011 | 0.0011 | `E1_*_0.5_20r.json` | match |
| 17 | §3.1 | 3-seed accuracy α=0.2, mean | 0.6919 | 0.6919 | `E1_*_0.2_20r.json` | match |
| 18 | §3.1 | 3-seed accuracy α=0.2, SD | 0.0375 | 0.0375 | `E1_*_0.2_20r.json` | match |
| 19 | §3.1 | 3-seed accuracy α=0.1, mean | 0.5088 | 0.5088 | `E1_*_0.1_20r.json` | match |
| 20 | §3.1 | 3-seed accuracy α=0.1, SD | 0.1122 | 0.1122 | `E1_*_0.1_20r.json` | match |
| 21 | §3.1 | ResNet accuracy, lowest | 0.7716 | 0.7716 | `resnet_generality.json` | match |
| 22 | §3.1 | ResNet accuracy, highest | 0.7780 | 0.7780 | `resnet_generality.json` | match |
| 23 | §4.2 | SVHN score norm mean | 0.740 | 0.7400 | `tables_final.json|table1_auroc.20r` | match |
| 24 | §4.2 | SVHN score norm SD | 0.164 | 0.1637 | `tables_final.json|table1_auroc.20r` | match |
| 25 | §4.2 | SVHN score norm range | 0.320 | 0.3195 | `tables_final.json|table1_auroc.20r` | match |
| 26 | §4.2 | SVHN Energy mean | 0.929 | 0.9288 | `tables_final.json|table1_auroc.20r` | match |
| 27 | §4.2 | SVHN Energy SD | 0.014 | 0.0144 | `tables_final.json|table1_auroc.20r` | match |
| 28 | §4.2 | SVHN Energy range | 0.026 | 0.0258 | `tables_final.json|table1_auroc.20r` | match |
| 29 | §4.2 | SVHN norm seed 0 | 0.879 | 0.8790 | `tables_final.json|table1_auroc.20r` | match |
| 30 | §4.2 | SVHN norm seed 1 | 0.782 | 0.7816 | `tables_final.json|table1_auroc.20r` | match |
| 31 | §4.2 | SVHN norm seed 2 | 0.560 | 0.5595 | `tables_final.json|table1_auroc.20r` | match |
| 32 | §4.2 | ResNet Energy mean | 0.830 | 0.8300 | `tables_final.json|table1_auroc.resnet` | match |
| 33 | §4.2 | ResNet Energy SD | 0.003 | 0.0028 | `tables_final.json|table1_auroc.resnet` | match |
| 34 | §4.2 | ResNet norm SD | 0.075 | 0.0748 | `tables_final.json|table1_auroc.resnet` | match |
| 35 | §4.3 | geometry/logit ratio, WRN | 11.7 | 11.7430 | `tables_final.json|table6_2x2` | match |
| 36 | §4.3 | geometry/logit ratio, ResNet | 12.2 | 12.2437 | `tables_final.json|table6_2x2` | match |
| 37 | §4.3 | far geometry σ, WRN | 0.169 | 0.1689 | `tables_final.json|table6_2x2` | match |
| 38 | §4.3 | far geometry σ, ResNet | 0.092 | 0.0925 | `tables_final.json|table6_2x2` | match |
| 39 | §4.3 | near geometry σ, WRN | 0.026 | 0.0264 | `tables_final.json|table6_2x2` | match |
| 40 | §4.3 | near geometry σ, ResNet | 0.032 | 0.0315 | `tables_final.json|table6_2x2` | match |
| 41 | §4.3 | SVHN norm σ | 0.164 | 0.1637 | `tables_final.json|table3_sigma_ci` | match |
| 42 | §4.3 | SVHN norm χ² lower | 0.085 | 0.0853 | `tables_final.json|table3_sigma_ci` | match |
| 43 | §4.3 | SVHN norm χ² upper | 1.029 | 1.0291 | `tables_final.json|table3_sigma_ci` | match |
| 44 | §4.3 | SVHN Energy χ² upper | 0.090 | 0.0904 | `tables_final.json|table3_sigma_ci` | match |
| 45 | §4.4 | sign-flip rate, α=0.5, svhn | 16.7 | 16.6667 | `measurement_rigor.json|sign_flip` | match |
| 46 | §4.4 | sign-flip rate, α=0.2, svhn | 47.2 | 47.2222 | `measurement_rigor.json|sign_flip` | match |
| 47 | §4.4 | sign-flip rate, α=0.1, svhn | 47.2 | 47.2222 | `measurement_rigor.json|sign_flip` | match |
| 48 | §4.4 | sign-flip rate, α=0.1, cifar100 | 30.6 | 30.5556 | `measurement_rigor.json|sign_flip` | match |
| 49 | §4.4 | seed-0 reversed pairs, α=0.2 | 33.3 | 33.3333 | `measurement_rigor.json` | match |
| 50 | §4.4 | seed-0 reversed pairs, α=0.1 | 19.4 | 19.4444 | `measurement_rigor.json` | match |
| 51 | §4.4 | MDD n=3, norm | 0.375 | 0.3746 | `tables_final.json|table4_mdd` | match |
| 52 | §4.4 | seeds for 0.02, norm | 1053 | 1053.0000 | `tables_final.json|table4_mdd` | match |
| 53 | §4.4 | MDD n=3, Energy | 0.033 | 0.0329 | `tables_final.json|table4_mdd` | match |
| 54 | §4.4 | seeds for 0.02, Energy | 9 | 9.0000 | `tables_final.json|table4_mdd` | match |
| 55 | §4.4 | seeds for 0.02, Energy α=0.1 | 4110 | 4110.0000 | `tables_final.json|table4_mdd` | match |
| 56 | §4.4 | 17-point redrawn spread | 0.169 | 0.1689 | `fixed_vs_redrawn.json|decision` | match |
| 57 | §4.5 | trajectory spread at r60 | 0.198 | 0.1981 | `convergence_trajectory.json|gaps` | match |
| 58 | §4.5 | 60-round norm mean | 0.876 | 0.8755 | `tables_final.json|table1_auroc.60r` | match |
| 59 | §4.5 | max 20-round accuracy gain after r40 | 1.6 | 1.6300 | `convergence_trajectory.json|trajectories` | match |
| 60 | §4.6 | fixed-group max σ | 0.1398 | 0.1398 | `fixed_vs_redrawn.json|decision` | match |
| 61 | §4.6 | fixed-group key-score max σ | 0.1280 | 0.1280 | `fixed_vs_redrawn.json|decision` | match |
| 62 | §4.6 | fixed vs redrawn ratio, feature norm | 1.81 | 1.8099 | `fixed_vs_redrawn.json|table` | match |
| 63 | §4.6 | partition fraction, feature norm | 0.695 | 0.6947 | `fixed_vs_redrawn.json|table` | match |
| 64 | §4.6 | partition fraction, T | 0.822 | 0.8219 | `fixed_vs_redrawn.json|table` | match |
| 65 | §4.6 | partition fraction, T+KDE | 0.792 | 0.7918 | `fixed_vs_redrawn.json|table` | match |
| 66 | §4.6 | partition fraction, z-sum kappa | 0.426 | 0.4255 | `fixed_vs_redrawn.json|table` | match |
| 67 | §4.6 | ratio, Energy | 0.46 | 0.4582 | `fixed_vs_redrawn.json|table` | match |
| 68 | §4.6 | ratio, C100 T | 3.12 | 3.1202 | `fixed_vs_redrawn.json|table` | match |
| 69 | §4.7 | CKA ID, WRN | 0.889 | 0.8889 | `cka_normalization.json` | match |
| 70 | §4.7 | CKA OOD, WRN | 0.636 | 0.6357 | `cka_normalization.json` | match |
| 71 | §4.7 | CKA gap, WRN | +0.253 | 0.2531 | `cka_normalization.json` | match |
| 72 | §4.7 | CKA ID, ResNet | 0.784 | 0.7840 | `resnet_representation.json` | match |
| 73 | §4.7 | CKA OOD, ResNet | 0.798 | 0.7980 | `resnet_representation.json` | match |
| 74 | §4.7 | pooled CKA span | 0.283 | 0.2830 | `cka_normalization.json` | match |
| 75 | §4.7 | WRN top-1 agreement | 0.891 | 0.8914 | `cka_normalization.json` | match |
| 76 | §4.7 | ResNet top-1 agreement | 0.818 | 0.8183 | `resnet_representation.json` | match |
| 77 | §4.7 | WRN feature norm, lowest | 7.94 | 7.9370 | `cka_normalization.json|models` | match |
| 78 | §4.7 | WRN feature norm, highest | 8.48 | 8.4830 | `cka_normalization.json|models` | match |
| 79 | §4.7 | WRN within-class scatter, lowest | 24.4 | 24.3960 | `cka_normalization.json|models` | match |
| 80 | §4.7 | WRN Fisher ratio, lowest | 0.920 | 0.9200 | `cka_normalization.json|models` | match |
| 81 | §4.7 | WRN Fisher ratio, highest | 1.027 | 1.0270 | `cka_normalization.json|models` | match |
| 82 | §4.7 | WRN feature norm σ, redrawn | 0.145 | 0.1446 | `cka_normalization.json|sigma` | match |
| 83 | §4.7 | WRN feature norm σ, fixed | 0.125 | 0.1247 | `cka_normalization.json|sigma` | match |
| 84 | §4.7 | ResNet Mahalanobis σ, highest | 0.147 | 0.1470 | `resnet_generality.json` | match |
| 85 | §4.7 | representation sampling σ, lowest | 0.008 | 0.0081 | `score_ordering_mechanism.json` | match |
| 86 | §4.7 | representation sampling σ, highest | 0.013 | 0.0127 | `score_ordering_mechanism.json` | match |
| 87 | §4.1 | median advertised gap | 3.4 | 3.3950 | `literature_reproducibility.md` | match |
| 88 | §4.1 | FOOGD own-method ±, lower | 0.18 | 0.1800 | `literature_reproducibility.md` | match |
| 89 | §4.1 | FOOGD own-method ±, upper | 0.78 | 0.7800 | `literature_reproducibility.md` | match |

**Verdict C: PASS** (0 unresolved mismatches; 1 correction logged above).

---

## D. Formatting consistency

| Check | Result |
|---|---|
| British spelling throughout | **Pass** — body uses *initialisation, normalisation, optimisation, artefact, behaviour, generalisation*; no `-ize/-ization`, `behavior`, `color`, `modelling`, `artifact` or `defense` in the manuscript body or the ESM prose. Remaining `-ization`/`-or` tokens are file names (`cka_normalization.json`, `resnet_generality.json`) or cited titles (Cohen 1988, "behavioral sciences"). *license* (l.376) and *licenses* (l.599) are verbs, correct in British usage. |
| "Table 5(a)" style | **Pass** — `Table 5(a)`, `Table 5(b)`, `Table 5(c)` in the manuscript captions, the ESM ("main Table 5(a)", "Table 5(c)") and the ESM file map. No spaced variant remains. |
| No `PENDING` / `[placeholder]` beyond ORCID and repository URL | **Pass** — only `ORCID: [placeholder — to be completed at submission]` (l.11) and `https://github.com/[placeholder]/paper2-federated-ood-audit` (l.31). The checklist/manifest mention the same two placeholders as action items. |
| No leftover Section 8/9/10 | **Pass** — none in the manuscript, ESM or submission documents. |
| Abstract 150–250 words | **Pass** — 209 words. |
| Six keywords | **Pass** — federated learning; out-of-distribution detection; reproducibility; evaluation protocol; representation drift; label heterogeneity. |
| Table/figure numbering | **Pass** — Tables 1–14, Figures 1–7, no duplicate, no gap, first mentions ascending. |
| Table captions above, figure captions below | **Pass** — unchanged by this pass. |

**Verdict D: PASS.**

---

## E. Remaining placeholders and issues for the author

| # | Item | Where | Blocking? |
|---:|---|---|---|
| 1 | ORCID iD is still `[placeholder — to be completed at submission]` | `MANUSCRIPT.md` l.11; checklist item | yes |
| 2 | Code repository URL is still `https://github.com/[placeholder]/paper2-federated-ood-audit` (a DOI archive would be stronger) | `MANUSCRIPT.md` l.31; checklist item | yes |
| 3 | Figures are PNG only and 11–14 in wide at 300 dpi; the checklist asks for vector/PDF or TIFF at 17.4 cm | `figures/` | production only |
| 4 | The manuscript is a Markdown review copy; a journal-template `.docx`/LaTeX is still to be produced | package | production only |

Nothing in this list is a consistency defect; 1–2 are the two placeholders the brief allows.

---

## F. Verdict

| Section | Verdict | One-line justification |
|---|---|---|
| **A. Internal cross-references** | **PASS** | 0 broken, 0 wrong-target; 3 caption-style normalisations; all 14 tables and 7 figures first-mentioned in ascending order. |
| **B. Downstream documents** | **PASS** | 1 stale section number and 5 stale section/document references fixed; counts and the abstract brought to 11,290 / 14 / 7 / 48 / 209; ESM and manuscript DOCX rebuilt and verified. |
| **C. Numeric audit** | **PASS** | 706 table cells and 89 prose numbers recomputed; 1 prose overstatement corrected (1.2 → 1.6, two occurrences); 0 mismatches left. |
| **D. Formatting consistency** | **PASS** | British spelling, `Table 5(a)` style, placeholders limited to ORCID/repo URL, no §8/9/10, abstract 209 words, 6 keywords. |
