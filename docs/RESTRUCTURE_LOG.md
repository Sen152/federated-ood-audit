# RESTRUCTURE_LOG — Paper 2, Applied Intelligence shape

**Date:** 2026-11-30
**File rewritten in place:** `MANUSCRIPT.md`
**Counting rule:** same tokeniser as `build/assemble.py` (prose tokens; table rows, code blocks, inline math and figure paths excluded; headwords counted as body when they are h2). All "before" numbers are from `MANUSCRIPT.md.bak_before_restructure` unless stated otherwise.

---

## 0. First finding: the build was stale, and would have reverted the paper

`build/assemble.py` rebuilds `MANUSCRIPT.md` from `build/src/*.md` in this order:
`00_front, 01, 02, 03, 04, 05, 06, 07, 08, 09, 10, refs`.

Those parts were **not** the prose that was in `MANUSCRIPT.md`. They were an earlier draft: missing paragraphs (e.g. the Szyc reproduction paragraph, the "phenomenon is not specific to OOD detection" paragraph, the Hsu/McMahan paragraph), older values ("one or two AUROC points", "median of about 3.5", "nine OOD detectors"), and older citations (`(FedPD++, 2026)` instead of `(Yang et al., 2026)`).

Running `python build/assemble.py` therefore **overwrote** the manuscript with the older text. It was restored immediately from the backup taken in the same step (`MANUSCRIPT.md.bak_before_restructure`). Two consequences:

* The brief's "currently 13,012 words" is the **stale build/src** count. The authored `MANUSCRIPT.md` measured **13,456** words by the same tokeniser. The restructure is measured against the authored file.
* `build/src` has now been regenerated **from** the restructured manuscript (`build/split_src.py`), the stale parts `08.md`, `09.md`, `10.md` were deleted, and `ORDER` in `assemble.py` was changed to
  `00_front, 01, 02, 03, 04, 05, 06, 07, refs`.
  `python build/assemble.py` now reproduces `MANUSCRIPT.md` byte-for-byte (verified: round-trip identical), so a rebuild cannot revert the restructure. `build/tables/*.md` is retained for provenance but is no longer substituted, because the tables are now inline in the section sources.

---

## 1. Old section → new section

| old | words | new | words | action |
|---|---:|---|---:|---|
| 1. Introduction | 1,249 | 1. Introduction | 1,195 | compressed; roadmap cut; C1–C5 kept; "what we do not claim" kept; "first study" sentence added |
| 2. Related work (2.1–2.4) | 1,490 | 2. Related work (2.1–2.4) | 1,175 | per-paper gain restatements removed (they live in 4.1); argument and citations kept |
| 3. Setup and protocol (3.1–3.7) | 1,237 | 3. Experimental Setup (3.1–3.6) | 1,223 | 3.7 merged into 3.6 "Implementation notes"; subsection names aligned to the venue list |
| 4. What the literature reports | 1,078 | 4.1 What the audited papers report | 690 | table kept; walking commentary compressed to counts, FOOGD code detail, gap scale |
| 5. The measurability map (5.1–5.7) | 2,428 | 4.2–4.5 | 2,143 | map split into four subsections; 5.7 moved to 5.1 (Discussion); 5.3 folded into 4.3 |
| 6. Is the client partition the culprit? | 1,036 | 4.6 The client partition is not the culprit | 746 | same result, tighter; Table 9 kept |
| 7. Where the variance lives (7.1–7.6) | 2,046 | 4.7 Where the variance lives | 1,338 | 7.4+7.6 merged (one argument); 7.5 before the rescaling argument so Tables/Figures run in order |
| 8. A minimal reporting protocol | 1,169 | 5.2 A minimal reporting protocol | 1,021 | R1–R7 compressed; Table 14 kept |
| (5.7) What the map implies for reading a paper | 186 | 5.1 Reading a federated OOD table | 405 | expanded into the Discussion's reading rule (it had to carry the section) |
| 9. Threats to validity | 1,277 | 6. Threats to validity | 1,072 | all 14 objections kept; duplicated caveats removed |
| 10. Conclusion | 446 | 7. Conclusion | 423 | three paragraphs kept, trimmed |
| **main text** | **13,456** | | **11,290** | **−2,166 (−16.1%)** |

New-section subtotals (headwords excluded; same tokeniser):

| new section | words |
|---|---:|
| 1. Introduction | 1,195 |
| 2. Related work | 1,153 (2.1 300, 2.2 438, 2.3 260, 2.4 155) |
| 3. Experimental Setup | 1,196 (3.1 216, 3.2 117, 3.3 258, 3.4 148, 3.5 153, 3.6 280) |
| 4. Experiments and Results | 4,717 (4.1 690, 4.2 409, 4.3 570, 4.4 548, 4.5 416, 4.6 746, 4.7 1,338) |
| 5. Discussion | 1,426 (5.1 405, 5.2 1,021) |
| 6. Threats to validity | 1,072 |
| 7. Conclusion | 423 |
| **total** | **11,182** (11,290 with h2 headwords) |

---

## 2. Budget compliance

| section | target | actual | delta |
|---|---|---:|---:|
| 1 | 1,000–1,200 | 1,195 | ✓ |
| 2 | 900–1,100 | 1,175 | +75 |
| 3 | 1,100–1,300 | 1,223 | ✓ |
| 4 | 3,900–4,400 | 4,765 | **+365** |
| 5 | 1,200–1,400 | 1,437 | +37 |
| 6 | 800–1,000 | 1,072 | +72 |
| 7 | 300–400 | 423 | +23 |
| **total** | **10,500–11,500** | **11,290** | ✓ |

**Where the budget could not be met without losing evidence.** Section 4 is 365 words over. It carries ten of the fourteen display items (Tables 4–13) and four of the seven figures, and the section's prose is already at 31% below its pre-restructure length (6,588 → 4,765 across old §§4–7). Every further cut I attempted removed either a number that appears nowhere else (e.g. the per-score partition fractions, the FPR95 triple, the probe σ range), a caption, or one of the caveats the brief lists as protected. Sections 2, 5, 6 and 7 are 23–75 words over for the same reason: what remains is evidence plus the qualifiers that keep the claims honest. The **total** is inside the requested band with 210 words of headroom, so no section had to be padded or starved to reach it.

---

## 3. What was cut, and why (largest cuts first)

1. **The ten-section roadmap** (old §1, 137 words) → two sentences (58 words). Pure duplication of the heading list.
2. **Per-paper walking commentary in Related Work §2.1** (−315 in §2 overall). The individual AUROC gains for FOSTER, FedSDWC and FOCoOp were restated in §2.1 and again in the audit; kept once, in 4.1, where the 1.4–5.0 claim scale is built. §2.1 keeps every paper, the run-count facts, and the FOOGD `--seed`/`--dataset_seed` detail that the partition argument depends on.
3. **Repeated σ restatements across old §5** (old §5 was 2,428; its four successor subsections total 2,143). The same spreads were quoted in 5.1, 5.2 and 5.7; each is now stated once, in the subsection whose argument needs it.
4. **Old §4's row-by-row audit narrative** (1,078 → 690). The counts (6/10, 3/10, 6/10, 0/10), the generosity caveat (FedCIGAR graph AUC, FedOpenMatch SE), the ± unit analysis, the FOOGD definition problem, the 1.4–5.0 median-3.4 gaps and the sample limits are all kept; the sentence-by-sentence retelling of Table 4 is not.
5. **Duplicated caveats in Threats** (1,277 → 1,072). Several items restated a number already given in §4 (e.g. the χ² interval and the trajectory numbers); each is now stated once in the section, once in Threats, and Threats no longer re-derives it. All fourteen objections survive.
6. **Old §7.4 and §7.6 merged** (they argue one point: the ordering, not the calibration, changed). The CKA-ratio sentence and the ρ correlation are stated once; the correlation's numbers now sit only in Threats item 9, with "descriptive, not causal".

Nothing in the protected list was removed: the "what we do not claim" paragraph (all seven items), the withdrawal statement (now in §1 item vii and §4.7), the 2 × 2 table (Table 6), the training-budget trajectory (Figure 3 and 4.5), the negative partition result (4.6, Table 9), the n = 3 chi-square caveat (4.3, Table 7) and the seed-price table (Table 8).

---

## 4. Claims that had to be rephrased to stand alone

| where | before | after | why |
|---|---|---|---|
| 4.7 opening | "Section 6 removes the partition as the dominant explanation." | "The partition is not the culprit, so the variance has to lie elsewhere in the pipeline." | old §6 no longer exists |
| 4.2 closing | "The heading is shorthand…" (relied on §5.1 context) | states that Energy is a detector, gives the α = 0.2/0.1 accuracies, and names α = 0.5 as the cell | the heading moved |
| 4.3 | "Section 5.3 defines it…" / χ² paragraph opened with "Every σ in Table 6…" | the χ² interval is introduced as part of the map, with its own justification | old §5.3 merged into 4.3 |
| 4.4 | "Section 3.5 defines it; Table 8 applies it…" | "the two-sample MDD … is defined in Section 3.5" | section pointer updated |
| Table 14 evidence cells | §5.2, §5.3, §5.4, §5.5, §4 | §4.3, §4.3; §5.2 R3, §4.4, §3.1, §4.1 | renumbering |
| 4.7 | CKA–AUROC correlation stated in both §7.3 and Threats 9 | stated once, in Threats 9, with its p-values | duplication |
| 1 (P2) | — | added: "To our knowledge, this is the first study to separate client-partition from training-seed variance in federated OOD detection, and the first to map which cells of the far/near × geometry/logit space remain measurable at three seeds." | venue requires one checkable novelty sentence; scoped to the two claims the evidence supports, not to seed sensitivity |
| Abstract | 229 words, ~8 numeric values | 209 words, two quantities ("one to five AUROC points", "three independent draws") | venue register |

No claim was weakened. Where a sentence was shortened, the number, the hedge and the scope it carried were kept.

---

## 5. Display items

| check | result |
|---|---|
| Table captions | **14/14** (`Table 1`–`Table 14`), in order |
| Markdown tables | 16 pipe tables: Table 5 is three panels (5a, 5b, 5c), all under the Table 5 caption block |
| Figure captions | **7/7** (`Figure 1`–`Figure 7`), in order |
| Figure path lines | 7/7, unchanged (`figures/fig_*.png`) |
| Table/Figure first-mention order | consecutive (T1…T14, F1…F7); Table 12/Figure 6 now precede Table 13/Figure 7 |
| Values altered | **none** — every decimal in the new file exists in the backup; the only decimals that disappear are the old section numbers (3.7, 5.3–5.7, 7.1–7.6) |
| Values lost | **none** — no multi-digit integer from the backup is missing; 2.49, 8.11, 0.070 and the p = 0.003–0.004 interval were restored after an automated diff flagged them |

---

## 6. Build artefacts

* `build/src/00_front.md`, `01.md` … `07.md`, `refs.md` regenerated from the restructured manuscript; `08.md`, `09.md`, `10.md` deleted; `assemble.py` ORDER updated.
* `python build/assemble.py` → `MANUSCRIPT.md` (round-trip identical).
* `python build/build_docx_src.py` → `build/_docx_src.md`, 7 image substitutions, 0 bare figure lines.
* `pandoc build/_docx_src.md -o MANUSCRIPT.docx --toc --toc-depth=2 --resource-path=.`
* `python build/style_docx.py` → A4, Times New Roman 10.5 pt, tables 8 pt, images 6.5 in.
* `MANUSCRIPT.docx`: **7 media files**, 7 inline images, 16 tables, headings `1. Introduction` … `7. Conclusion` with `4. Experiments and Results` and `5. Discussion` present.

## 7. Files touched

`MANUSCRIPT.md`, `MANUSCRIPT.docx`, `build/_docx_src.md`, `build/assemble.py`, `build/src/*.md`, and new helper scripts (`build/split_src.py`, `build/count_sections.py`, `build/h1count.py`, `build/validate.py`, `build/number_diff.py`, `build/parawc.py`, plus the `patch_*.py` edit scripts used to apply the rewrite). The pre-edit manuscript is preserved as `MANUSCRIPT.md.bak_before_restructure`.
