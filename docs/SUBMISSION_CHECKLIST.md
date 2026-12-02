# Submission checklist — Applied Intelligence (Springer)

**Manuscript:** "What Can a Federated OOD Result Tell You? A Reproducibility Audit of Out-of-Distribution Detection under Label Heterogeneity"
**Author:** Zhong Yusen (sole author) — ORCID 0009-0000-6402-7534
**Submission system:** https://www.editorialmanager.com/apin
**Article type:** Original Paper
**Status key:** ✅ ready · ⚠️ action before submission · ⛔ blocking

Requirements below are taken from the journal's submission guidelines
(link.springer.com/journal/10489/submission-guidelines), checked on 2 December 2026.

## 1. Front matter

| Item | Journal requirement | Status | Evidence / action |
|---|---|---|---|
| Title page | Title, author names, affiliation (department, city, country), corresponding e-mail, ORCID | ✅ | All present on page 1 |
| Abstract | 150–250 words, no undefined abbreviations or unspecified references | ✅ | 209 words; FL, OOD, AUROC, SVHN, CIFAR defined at first use |
| Keywords | 4–6 | ✅ | 6: federated learning; out-of-distribution detection; reproducibility; evaluation protocol; representation drift; label heterogeneity |
| Headings | Decimal system, **no more than three levels** | ✅ | `5.1` is the deepest level used |
| Statements and Declarations | Required block; submissions without it are returned as incomplete | ✅ | Funding, competing interests, ethics, consent, data availability, code availability, author contributions, GenAI |
| Acknowledgements | Separate section on the title page | ✅ | None (no funding, no non-author contributors) |

## 2. Declarations

| Declaration | Status | Text |
|---|---|---|
| Competing interests | ✅ | "The author declares no competing interests." |
| Funding | ✅ | "This research did not receive any specific grant…" |
| Ethics approval | ✅ | Not applicable — public benchmarks, no human participants |
| Consent to participate / for publication | ✅ | Not applicable |
| Data availability | ✅ | Public datasets; realised partitions, per-seed JSONs and scripts released |
| Code availability | ✅ | https://github.com/Sen152/federated-ood-audit |
| Author contributions | ✅ | Sole author; CRediT roles listed |
| Generative AI | ✅ | Declared in Statements and documented in Section 3.6 — required by the journal's LLM policy |

## 3. References

| Item | Requirement | Status | Action |
|---|---|---|---|
| Citation style | **Numbers in square brackets** `[3]`, `[1-3, 7]` | ✅ | 52 citation instances converted; 0 author-year patterns remain |
| Reference list | Numbered consecutively **in order of first citation** | ✅ | 48 entries, order verified; first cited work is [1] |
| Entry format | `Surname Initials (Year) Title. Journal vol:pages. https://doi.org/…` | ✅ | Reformatted; `et al` after three authors |
| DOIs | Full links where available | ✅ | 17 entries carry a DOI link; 31 are PMLR/arXiv/ICLR versions that mint no DOI (none invented, none dropped) |
| Only cited works | No uncited entries, no citations without an entry | ✅ | 48/48 cited, 0 orphan |

## 4. Figures

| Item | Requirement | Status | Action |
|---|---|---|---|
| Width | 174 mm for single-column text, height ≤ 234 mm | ✅ | All exactly 174 mm |
| Vector format | EPS preferred | ⚠️ | PDF provided (vector, fonts embedded); EPS can be added. TIFF 600 dpi also supplied |
| Halftone / combination resolution | 300 dpi halftone; **600 dpi combination art** | ✅ | TIFF at 600 dpi, RGB, LZW |
| Lettering | Sans-serif, 8–12 pt at final size | ✅ | 8–10 pt at 174 mm |
| Captions | In the text file, not in the image; begin "Fig. N" bold, no punctuation at end | ✅ | Captions are in the text; the figure-level titles were removed from all seven figures and the PDF/TIFF re-exported |
| Numbering / citation order | Arabic numerals, cited in consecutive order | ✅ | First mentions are monotone 1–7 |
| Colour | RGB; legible if printed in greyscale | ✅ | Colour-blind-safe palette; check greyscale proof |
| File naming | `Fig1.eps`, `Fig1.tif`, … | ✅ | `Fig1`–`Fig7` as `.pdf` and `.tiff` in `figures/submission/` |

## 5. Tables

| Item | Requirement | Status |
|---|---|---|
| Numbering and citation order | Arabic, cited consecutively | ✅ 1–14 |
| Captions | Above the table, explain components | ✅ |
| Editable source | Tables in the manuscript file, not images | ✅ |

## 6. Supplementary material

| Item | Requirement | Status | Action |
|---|---|---|---|
| Citation in text | Must be cited as "Online Resource", e.g. "… additional data are given in Online Resource 1" | ✅ | Cited twice in Section 3.6 and listed in the Statements |
| File naming | `ESM_1.pdf`, `ESM_2.xlsx`, … | ✅ | `ESM_1.pdf` (21 pages), `ESM_2.zip` (53 files) |
| File header | Include article title, journal, author, affiliation and e-mail inside each file | ✅ | First page of `ESM_1.pdf`; `README.md` inside `ESM_2.zip` |
| Caption | One concise caption per file | ✅ | "Supplementary material" block in the Statements |

## 7. Source files and upload

| Item | Requirement | Status | Action |
|---|---|---|---|
| Manuscript source | `.docx` or LaTeX (LaTeX recommended; Springer Nature template) | ✅ docx / ⚠️ LaTeX | `MANUSCRIPT.docx` is acceptable; a LaTeX version can be added for production |
| Figures | Upload separately as well as embedded | ✅ | `figures/submission/` |
| Cover letter | Required at upload | ✅ | `COVER_LETTER.md` |
| Suggested reviewers | Names with institutional e-mail addresses | ⚠️ | Prepare 3–5 if the journal asks; not mandatory |
| Editable source at revision | All source files, every round | ✅ | Repository + local tree |

## 8. Before pressing Submit

1. ✅ Numbered references — converted and verified (52 instances, 48 entries).
2. ✅ "Online Resource 1/2" — cited in Section 3.6 and listed in the Statements.
3. ✅ Figure titles removed; PDF/TIFF re-exported at 174 mm, 600 dpi.
4. ⚠️ Read the PDF that Editorial Manager compiles from the upload, end to end, before approving it.
5. ⚠️ Optional: add EPS versions of Figs 1–7 (PDF/TIFF are accepted; EPS is only "preferred" for vector art).
