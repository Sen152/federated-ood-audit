# Reference renumbering — author–year → Applied Intelligence (Springer) numeric

**Date:** 2026-12-02
**Scope:** citation mechanics only. No sentence, number, table, figure or claim was edited. The manuscript body is byte-identical to `MANUSCRIPT.md.bak_before_renumber` once the citation strings are masked (verified).
**Files touched:** `MANUSCRIPT.md`, `REFERENCES.md`, `REFERENCE_AUDIT.md`, `build/src/refs.md`, `build/_docx_src.md`, `MANUSCRIPT.docx`, plus this report and `RETRO_RENUMBERING.md`.

---

## 1. What was converted

| | Before | After |
|---|---:|---:|
| Distinct works in the reference list | 48 | 48 |
| Citation **instances** in the body | **52** | **52** |
| — parenthetical (`(X et al., 2023)`) | 33 | 0 |
| — narrative (`X et al. (2023)`) | 19 | 19, name kept with `[n]` appended |
| In-text citation style | author–year | `[n]` |
| Reference-list order | alphabetical | order of first citation |

The 52 instances resolve to 48 works: four works are cited twice or three times (Szyc et al. 3×, FOOGD 2×, Zhou & Liu 2×). Every one of the 48 entries is cited at least once; there are no uncited entries and no citation without an entry, so the list stayed at exactly 48.

Numbering was assigned mechanically by first appearance in the body (script `build/renumber_detect.py`, dump in `build/renumber_map.json`). The first citation in the manuscript is `Szyc et al. (2023)` in the Introduction's contribution list, so **Szyc et al. is reference 1**.

## 2. Mapping — old key → new number

Old key is first author + year, i.e. the key the alphabetical list sorted on. "Times" is the number of in-text occurrences; "old in-text form" is the exact string that was replaced.

| New | Old key | Old in-text form | Times |
|---:|---|---|---:|
| 1 | Szyc 2023 | `Szyc et al. (2023)` | 3 |
| 2 | Yu 2023 | `(Yu et al., 2023)` | 1 |
| 3 | Liao 2024 | `(Liao et al., 2024)` | 2 |
| 4 | Huang 2026 | `(Huang et al., 2026)` | 1 |
| 5 | Liao 2025 | `(Liao et al., 2025)` | 1 |
| 6 | Wagner 2025 | `(Wagner et al., 2025)` | 1 |
| 7 | Liu 2026 | `(Liu et al., 2026)` | 1 |
| 8 | Yang 2026 | `(Yang et al., 2026)` | 1 |
| 9 | Zhou 2025 | `(Zhou and Liu, 2025)` | 2 |
| 10 | Zhao 2026 | `(Zhao et al., 2026)` | 1 |
| 11 | Zhong 2025 | `(Zhong et al., 2025)` | 1 |
| 12 | Qi 2025 | `(Qi et al., 2025)` | 1 |
| 13 | Sun 2022 | `(Sun et al., 2022)` | 1 |
| 14 | Reimers 2017 | `Reimers and Gurevych (2017)` | 1 |
| 15 | Melis 2018 | `Melis et al. (2018)` | 1 |
| 16 | Lucic 2018 | `Lucic et al. (2018)` | 1 |
| 17 | Henderson 2018 | `Henderson et al. (2018)` | 1 |
| 18 | Bouthillier 2021 | `Bouthillier et al. (2021)` | 1 |
| 19 | Picard 2021 | `Picard (2021)` | 1 |
| 20 | Knopov 2026 | `Knopov and Shvai (2026)` | 1 |
| 21 | Yang 2024 | `(Yang et al., 2024)` | 1 |
| 22 | Yang 2022 | `(Yang et al., 2022)` | 1 |
| 23 | Zhang 2024 | `(Zhang et al., 2024)` | 1 |
| 24 | Kirchheim 2021 | `Kirchheim et al. (2021)` | 1 |
| 25 | Claros Olivares 2026 | `Claros Olivares and Brockmeier (2026)` | 1 |
| 26 | Klamt 2026 | `Klamt et al. (2026)` | 1 |
| 27 | McMahan 2017 | `(McMahan et al., 2017)` | 1 |
| 28 | Li 2020 | `(Li et al., 2020)` | 1 |
| 29 | Hsu 2019 | `Hsu et al. (2019)` | 1 |
| 30 | Jimenez-Gutierrez 2025 | `Jimenez-Gutierrez et al. (2025)` | 1 |
| 31 | Siomos 2026 | `(Siomos et al., 2026)` | 1 |
| 32 | Turazza 2026 | `(Turazza et al., 2026)` | 1 |
| 33 | Chai 2020 | `(Chai et al., 2020)` | 1 |
| 34 | Zhang 2025 | `(Zhang et al., 2025)` | 1 |
| 35 | Dadras 2026 | `(Dadras and Yurtsever, 2026)` | 1 |
| 36 | Pattnaik 2026 | `(Pattnaik and Sidhi, 2026)` | 1 |
| 37 | Song 2019 | `(Song and Ermon, 2019)` | 1 |
| 38 | Hyvärinen 2005 | `Hyvärinen (2005)` | 1 |
| 39 | Hendrycks 2017 | `Hendrycks and Gimpel (2017)` | 1 |
| 40 | Liu 2020 | `Liu et al. (2020)` | 1 |
| 41 | Lee 2018 | `Lee et al. (2018)` | 1 |
| 42 | Sun 2021 | `(Sun et al., 2021)` | 1 |
| 43 | Efron 1993 | `(Efron and Tibshirani, 1993)` | 1 |
| 44 | Shrout 1979 | `(Shrout and Fleiss, 1979)` | 1 |
| 45 | Cohen 1988 | `(Cohen, 1988)` | 1 |
| 46 | Kornblith 2019 | `(Kornblith et al., 2019)` | 1 |
| 47 | Liang 2018 | `(Liang et al., 2018)` | 1 |
| 48 | Hutchinson 1990 | `(Hutchinson, 1990)` | 1 |

The inverse map (new number → old key) is the same table read by column.

## 3. Replacement rules applied

* Parenthetical → bare bracket: `… (Yu et al., 2023).` → `… [2].`
* Narrative → name kept, year dropped: `that is Szyc et al. (2023)` → `that is Szyc et al. [1]`; `Reimers and Gurevych (2017) show` → `Reimers and Gurevych [14] show`. No `(2023)` is left dangling after a name.
* No number in the body, the tables or the captions was touched. The only other year-shaped parenthetical in the body is `(2023–2026)` in the caption of Table 4 — a date range for the ten audited papers, not a citation — and it was deliberately left alone.

## 4. Verification

Run with `python build/verify_renumber.py` against `MANUSCRIPT.md.bak_before_renumber`.

| # | Requirement | Result |
|---|---|---|
| 1 | Bracket-citation count = pre-conversion citation count | **PASS** — 52 before (33 parenthetical + 19 narrative), 52 `[n]` after |
| 2 | Every number 1..48 appears at least once | **PASS** — 48 distinct numbers used, none missing |
| 3 | No number > 48 | **PASS** — maximum is 48 |
| 4 | No surviving author–year pattern | **PASS** — `\(\w+ et al\., \d{4}\)` 0, `\(\w+, \d{4}\)` 0, `\(\w+ and \w+, \d{4}\)` 0, `et al\. \(\d{4}\)` 0 |
| 5 | Exactly 48 entries, numbered 1..48, ascending | **PASS** — 48 lines, first `1.`, last `48.`, monotone |
| 6 | First-cited work is number 1 | **PASS** — `1. Szyc K, Walkowiak T, Maciejewski H (2023)`, and `[1]` precedes `[2]` in the body |
| 7 | Spot-check of author-name formatting (10+ entries) | **PASS** — 11/11: Szyc, Yang C, Bouthillier, Hsu (`T-MH`), Jimenez-Gutierrez, Chai, Pattnaik, Hyvärinen, Lee (triple `Lee K`), Cohen, Hutchinson |
| 8 | Body unchanged apart from citations | **PASS** — with every citation masked, old and new bodies are string-identical; the 2,408 numeric tokens of the body are identical and in the same order |
| 9 | Style nits across all 48 entries | **PASS** — no `, X.` initial groups, no entry ends with a full stop, no `(YYYY).` |
| 10 | No entry added or dropped | **PASS** — 48 keys in, 48 keys out, key sets equal |

Spot-checks quoted verbatim from the new list:

```
 1. Szyc K, Walkowiak T, Maciejewski H (2023) …
 8. Yang C, Zhu M, Liu Y et al (2026) …
18. Bouthillier X, Delaunay P, Bronzi M et al (2021) …
29. Hsu T-MH, Qi H, Brown M (2019) …
30. Jimenez-Gutierrez DM, Hassanzadeh M, Anagnostopoulos A et al (2025) …
33. Chai D, Wang L, Yang L et al (2020) …
36. Pattnaik S, Sidhi R (2026) …
38. Hyvärinen A (2005) …
41. Lee K, Lee K, Lee H et al (2018) …
45. Cohen J (1988) …
48. Hutchinson MF (1990) …
```

## 5. Entries without a DOI

17 of the 48 carry a `https://doi.org/…` link. **31 do not**; each keeps the identifier the audit had already verified (arXiv ID, PMLR/OpenReview/ICLR URL, or the JMLR landing page). No DOI was invented.

| # | Entry | Identifier used instead |
|---:|---|---|
| 1 | Szyc K, Walkowiak T, Maciejewski H (2023) | `https://proceedings.mlr.press/v216/szyc23a.html` |
| 2 | Yu S, Hong J, Wang H et al (2023) | `https://openreview.net/forum?id=mMNimwRb7Gr` |
| 3 | Liao X, Liu W, Zhou P et al (2024) | `arXiv:2410.11397` |
| 5 | Liao X, Liu W, Qian J et al (2025) | `arXiv:2506.16218` (PMLR 267 pages given) |
| 7 | Liu H, Guo C, Ren Y et al (2026) | ICLR 2026 proceedings PDF URL |
| 13 | Sun Y, Ming Y, Zhu X et al (2022) | `arXiv:2204.06507` (PMLR 162 pages given) |
| 15 | Melis G, Dyer C, Blunsom P (2018) | `arXiv:1707.05589` |
| 16 | Lucic M, Kurach K, Michalski M et al (2018) | `arXiv:1711.10337` |
| 18 | Bouthillier X, Delaunay P, Bronzi M et al (2021) | `arXiv:2103.03098` |
| 19 | Picard D (2021) | `arXiv:2109.08203` |
| 20 | Knopov D, Shvai N (2026) | `arXiv:2610.23700` |
| 22 | Yang J, Wang P, Zou D et al (2022) | `arXiv:2210.07242` |
| 23 | Zhang J, Yang J, Wang P et al (2024) | `arXiv:2306.09301` |
| 24 | Kirchheim K, Gonschorek T, Ortmeier F (2021) | `arXiv:2203.00382` |
| 25 | Claros Olivares CC, Brockmeier AJ (2026) | `arXiv:2511.11934` |
| 26 | Klamt T, Nejdl W, Tang M (2026) | `arXiv:2605.11764` |
| 27 | McMahan HB, Moore E, Ramage D et al (2017) | `arXiv:1602.05629` (PMLR 54 pages given) |
| 28 | Li T, Sahu AK, Zaheer M et al (2020) | `arXiv:1812.06127` |
| 29 | Hsu T-MH, Qi H, Brown M (2019) | `arXiv:1909.06335` |
| 31 | Siomos V, Ngo L, Passerat-Palmbach J et al (2026) | `arXiv:2611.19975` |
| 32 | Turazza F, Picone M, Mamei M (2026) | `arXiv:2602.01186` |
| 33 | Chai D, Wang L, Yang L et al (2020) | `arXiv:2011.09655` |
| 35 | Dadras A, Yurtsever A (2026) | `arXiv:2611.17129` |
| 37 | Song Y, Ermon S (2019) | `arXiv:1907.05600` |
| 38 | Hyvärinen A (2005) | `https://www.jmlr.org/papers/v6/hyvarinen05a.html` |
| 39 | Hendrycks D, Gimpel K (2017) | `arXiv:1610.02136` |
| 40 | Liu W, Wang X, Owens JD et al (2020) | `arXiv:2010.03759` |
| 41 | Lee K, Lee K, Lee H et al (2018) | `arXiv:1807.03888` |
| 42 | Sun Y, Guo C, Li Y (2021) | `arXiv:2111.12797` |
| 46 | Kornblith S, Norouzi M, Lee H et al (2019) | `arXiv:1905.00414` (PMLR 97 pages given) |
| 47 | Liang S, Li Y, Srikant R (2018) | `arXiv:1706.02690` |

Why they have no DOI: NeurIPS, ICML/PMLR, ICLR and the MLSys proceedings do not mint DOIs for the versions cited, and JMLR does not either. If the journal insists on a DOI in every entry, arXiv's DataCite DOI (`https://doi.org/10.48550/arXiv.<id>`) can be substituted for entries 3, 5, 13, 15, 16, 18–20, 22–29, 31–33, 35, 37, 39–42, 46, 47 — it was **not** added here because the audit had not verified it entry by entry, and Springer accepts the arXiv ID.

## 6. Ambiguities and how they were resolved

* **No same-author/same-year collision exists.** The authors with several works in the list are separated by year: Yang J. 2022 / 2024 / 2026 (OpenOOD; survey; FedPD++), Zhang J. 2024 / 2025 (OpenOOD v1.5; HtFLlib), Liao X. 2024 / 2025 (FOOGD; FOCoOp), Sun Y. 2021 / 2022 (ReAct; deep KNN), Liu 2020 / 2026 (Energy; FedOpenMatch). Each in-text year maps to exactly one entry, so no `2023a/2023b` suffix or manual tie-break was needed.
* **Two-word surnames** were matched as a unit: `Claros Olivares and Brockmeier (2026)` → `Claros Olivares and Brockmeier [25]`; `Jimenez-Gutierrez et al. (2025)` → `[30]`. The regex pass that assigns numbers initially keyed these as `Brockmeier|2026` and `Gurevych|2017`-style fragments; that was corrected in `build/renumber_detect.py` before any file was written (see `RETRO_RENUMBERING.md §2`).
* **`(2023–2026)`** in the Table 4 caption is a date range, not a citation. Left as is; it is the only year-shaped parenthetical left in the body.
* **`Sun et al., 2022` next to `Sun et al., 2021`** are different papers (KNN vs ReAct) and got different numbers (13, 42) in different sections, as intended.
* No citation was ambiguous enough to require a decision from the reference list; the year always disambiguated.

## 7. Style decisions (and the one judgement call)

* Author strings: `Surname Initials`, no comma before the initials, no periods after them, hyphenated initials kept as a unit (`Hsu T-MH`, `McMahan HB`, `Jimenez-Gutierrez DM`).
* `et al` (no period) after the first three authors whenever the list has more than three, exactly as in the journal example (`Gamelin FX, Baquet G, Berthoin S et al`). Lists of one to three authors are given in full.
* No full stop after `(Year)`, none at the end of a title; entries end on the DOI/URL/arXiv ID.
* Journal names abbreviated (`Int J Comput Vis`, `J Mach Learn Res`, `Psychol Bull`, `Commun Stat Simul Comput`, `J Ind Inf Integr`, `Int J Sci Eng Technol`, `Data-Centric Mach Learn Res`); proceedings given as `In: Proceedings of … , pp a-b`.
* **Judgement call — page separator.** Page ranges use a plain hyphen (`105:731-738`) to match the journal example given in the brief verbatim. The previous list used en dashes; the en dash inside the Szyc title is part of the title and was kept.
* **Judgement call — book imprint.** The two books now carry the imprint city (`Chapman & Hall, New York`; `Lawrence Erlbaum Associates, Hillsdale, NJ`) because the journal's book format is `Publisher, Place`. Both are the standard imprints of those editions; no other unverified field was added.
* The trailing `[publisher page] / [Crossref] / [arXiv] / [PDF p.1]` provenance tags were **moved out of the entries** and into a table at the end of `REFERENCES.md`, so the list in `REFERENCES.md` is character-identical to the one in `MANUSCRIPT.md`.

## 8. Rebuild trail

1. `python build/renumber_detect.py` — 52 instances, 48 keys, numbering by first appearance; writes `build/renumber_map.json`.
2. `python build/renumber_apply.py` — rewrites the body and the list, regenerates `REFERENCES.md` and `build/src/refs.md`; writes `MANUSCRIPT.md.bak_before_renumber` first.
3. `python build/verify_renumber.py` — the ten checks above.
4. `python build/build_docx_src.py` — `build/_docx_src.md`, 7 image substitutions.
5. `pandoc build/_docx_src.md -o MANUSCRIPT.docx --toc --toc-depth=2 --resource-path=.` then `python build/style_docx.py`; 7 media files in the archive.

`build/assemble.py` was deliberately **not** run: its `build/src` body fragments are stale (see `REFERENCE_AUDIT.md §6`), and running it would revert body edits. Only `build/src/refs.md`, the fragment in scope, was regenerated — it is byte-identical to the `# References` tail of `MANUSCRIPT.md`.
