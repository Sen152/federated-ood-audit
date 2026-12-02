# Academic-humanizer report

**Target:** `MANUSCRIPT.md` (paper2_scale_curvature)
**Skill:** `academic-humanizer` v0.3.3
**Backup:** `MANUSCRIPT.md.bak_before_humanizer`
**Mode:** paper (not a funding proposal), so Layers 1–5 apply, not Layer 6.
**Date:** 2026-12-02

Scope: prose pass only. No number, table cell, figure reference, citation, equation or
symbol is altered; the argument and the seven-section structure are unchanged. The
References section, the 16 table blocks, the seven figure captions, the "what we do not
claim" paragraph and the withdrawal clauses are byte-identical (checked).

Scripts: `build/audit_humanizer.py`, `build/apply_humanizer*.py`,
`build/verify_humanizer.py`.

---

## 1. Audit (before editing)

Produced by `build/audit_humanizer.py MANUSCRIPT.md.bak_before_humanizer`, with manual
triage. The manuscript is already close to the target register, so most rows are
low-count and the pass is deliberately narrow.

| # | Pattern (skill ref) | Count | Lines | Example | Action |
|---|---|---|---:|---:|---|
| 1 | Em dashes, U+2014 (L1) | 33 | 17 lines | L80 `Their recommendation — multiple runs and confidence intervals — is …` | recast 32 in prose; 1 frozen in a reference title |
| 2 | Overlong clause-stacked sentences, ≥30 words with ≥3 subordinate markers (2.11) | 7 | 104, 212, 216, 427, 550, 558, 568 | L104 (69 w): `This paper fills those holes …: it separates …, maps …, locates …, and converts …` | split the flagged sites (12 boundaries in total, §2.1); keep L550 |
| 3 | AI vocabulary (L1) | 0 | — | — | none; `FOSTER` (4×) is a paper name, `harness` (2×) and `robustness` (1×) are technical |
| 4 | Empty intensifiers (2.3) | 1 | 536 | `a genuinely different nonlinear embedding` | drop `genuinely` |
| 5 | Filler / boilerplate (2.10) | 0 | — | no `it is worth noting`, `in order to`, `a wide range of` | none |
| 6 | Formulaic openers (2.5) | 0 | — | — | none |
| 7 | Connective overuse at sentence start (2.6) | 0 | — | no sentence opens with Moreover / Furthermore / Additionally | none |
| 8 | Novelty padding (2.4) | 1 sentence, 2 `first` claims | 46 | `To our knowledge, this is the first study to separate … and the first to map …` | recast as a claim about prior work, which §2.4 supports |
| 9 | Negative parallelism `not just X, but Y` (L1) | 0 | — | — | none. 43 `X, not Y` contrasts exist; they are technical distinctions, kept |
| 10 | Rule-of-three padding (L1) | 0 | — | — | lists at L108 and L466 are real inventories |
| 11 | Claim–evidence gaps (Layer 4) | 6 | 15, 46, 86, 98, 460, 500 | L460 `The FL explanation … is therefore wrong.` (tested at one α, one backbone) | pointer or scope; soften L460 |
| 12 | Clipped fragment openers (voice) | 2 | 196, 594 | `Consequence: the head is 128-d …`, `True. At n = 3 …` | close into full clauses |
| 13 | `establish` as an over-claiming verb (2.1) | 1 | 80 | `… is established, in the centralised setting, by Szyc et al.` | `documented` |

Note on count 1: the whole file contains 33 em dashes. Thirty are in body prose
(lines 46–624). Two are in the CRediT statement (L33, `writing — original draft`).
One is inside the verbatim title of reference [1] (L630). The References section must
stay byte-identical, so that single dash is out of scope; the body count after editing
is 0.

---

## 2. Rewrite log

### 2.1 Patterns removed, by type and count

| Pattern | Removed | Where |
|---|---:|---|
| Em dashes recast (U+2014) | 32 | 30 in body prose + 2 in the CRediT statement (now en dashes) |
| Em dashes remaining | 1 | verbatim title of reference [1] (frozen section) |
| Overlong sentences split | 12 sites → +14 sentences | L104 (1→4), 159, 212, 216, 411, 427, 456, 500, 558, 568, 592, 598 |
| Novelty padding | 1 sentence, 2 `first` claims | L46 |
| Empty intensifier | 1 | `genuinely` (L536) |
| Over-claiming verb | 1 | `established` → `documented` (L80) |
| Clipped fragment openers | 2 | `Consequence:` (L196), `True.` (L594) |
| Vague "one reports …" in a count list | 3 | L212 (papers now named: FedOpenMatch, BTFL, FedPD++) |

Recast devices for the dashes: colon (L46, 456, 500, 592, 624), commas or apposition
(L48, 80, 564, 606, 622, 33), parentheses (L198, 350, 423), and separate sentences
(L411, 456, 500, 592, 598, 604).

Em-dash line inventory: L33 (2), 46, 48, 80 (2), 159 (2), 198 (2), 350 (2), 411 (2),
423 (2), 456 (2), 500 (2), 564 (2), 592 (2), 598, 604 (2), 606 (2), 622 (2), 624.

### 2.2 Claims softened, scoped or given a pointer

| Line | Before | After | Why |
|---|---|---|---|
| 460 | `The FL explanation, in its strong form, is therefore wrong.` | `… is therefore not supported by the fixed-partition comparison.` | the test is one α, one backbone (Table 9); "wrong" is stronger than the design |
| 86 | `It is sufficient for logit scores, not for …` | `On our measurements it is sufficient for logit scores, not for …` | the sufficiency is our inference, not a property of OpenOOD v1.5 |
| 500 | `… so the score field adds no variance of its own.` | `… so the score field adds no variance of its own on this probe.` | scope to the 2,000-image probe |
| 98 | `… the ± then contains only weight initialisation and data order.` | `… and data order, as the fixed-partition comparison below shows.` | evidence pointer (Table 9), no new numeral |
| 46 | `… and the field has no measurement of how far that point generalises.` | `… and the audit below finds no measurement …` | attributes the claim to the audit (§2.4) |
| 76 | `each proposes a detector and evaluates it once per cell.` | `each proposes a detector and reports one comparison table.` | the old wording is contradicted by Table 4; see content flag 1 |
| 60, 596 | `σ 0.073–0.147 on both backbones` | `σ 0.073–0.147 across the two` | 0.073–0.147 is the union range; WideResNet alone is 0.103–0.145 |

Hedged evidence language ("suggests", "is consistent with", "we do not claim") was left
untouched. No claim was strengthened. The "what we do not claim" paragraph is
byte-identical.

### 2.3 Sentence split detail

Twelve sites were split, adding 14 sentence boundaries (511 → 525):

- L104: one 69-word contribution sentence → four (`This paper fills…` / `It separates…` /
  `It then locates…` / `It converts…`).
- L159, 212, 216, 411, 427, 456, 500, 558, 568, 592, 598: one boundary each.
  L456, 500 and 592 were em-dash recasts that also split the sentence; L598 similarly.

Two flagged long sentences were deliberately kept: L216 (41 w) and L550 (33 w). Both
now carry a single main clause plus a parenthetical or one explanatory clause, and
splitting again would produce fragments ("The individual gaps are…" already follows).

---

## 3. Ten representative before/after pairs

**1. L46 — novelty padding replaced by a claim the audit supports**
> Before: `…and the field has no measurement of how far that point generalises. To our knowledge, this is the first study to separate client-partition from training-seed variance in federated OOD detection, and the first to map which cells of the far/near × geometry/logit space remain measurable at three seeds.`
> After: `…and the audit below finds no measurement of how far that point generalises. No FL-OOD paper we located separates client-partition from training-seed variance, and none reports how the seed spread varies across OOD distance and score family; this study does both.`

**2. L80 — em-dash pair → apposition**
> Before: `Their recommendation — multiple runs and confidence intervals — is the starting point of this paper`
> After: `Their recommendation of multiple runs and confidence intervals is the starting point of this paper`

**3. L104 — four-item contribution sentence split**
> Before: `This paper fills those holes for one dataset pair and two backbones: it separates …, maps …, locates …, and converts …`
> After: `This paper fills those holes for one dataset pair and two backbones. It separates the partition from the seed and finds the partition secondary, and it maps which far/near × geometry/logit cells are measurable at three seeds. It then locates the variance upstream of the detector in the feature representation, while reporting that the identification/OOD split is architecture-dependent. It converts the measurement into a reporting protocol with an explicit seed price.`

**4. L212 — semicolon chain with vague "one" → named papers**
> Before: `…(FOOGD, FedCIGAR, DIsoN); one reports a standard error over runs with the partition unstated (FedOpenMatch); one ties it to five IND/EXD test sets rather than seeds [9]; and one uses a unit that is most plausibly clients (FedPD++).`
> After: `…(FOOGD, FedCIGAR, DIsoN). FedOpenMatch reports a standard error over runs with the partition unstated, BTFL ties its ± to five IND/EXD test sets rather than seeds [9], and FedPD++ uses a unit that is most plausibly clients.`

**5. L216 — colon list → two sentences**
> Before: `…with a median of 3.4 (midpoint of each reported range): FOSTER 1.42–2.88, FOOGD 2.5–5.0, …`
> After: `…with a median of 3.4 (midpoint of each reported range). The individual gaps are FOSTER 1.42–2.88, FOOGD 2.5–5.0, …`

**6. L411 — em-dash aside holding a three-item list**
> Before: `The trajectory check trains three WideResNet trajectories — seed 0 for 100 rounds on partition 21, seeds 3 and 4 for 60 rounds on partitions 24 and 25 — evaluates every 10 rounds on SVHN, and asks whether the spread shrinks …`
> After: `The trajectory check trains three WideResNet trajectories: seed 0 for 100 rounds on partition 21, seeds 3 and 4 for 60 rounds on partitions 24 and 25. It evaluates every 10 rounds on SVHN and asks whether the spread shrinks …`

**7. L456 — dash pair → colon plus a second sentence (and a clearer pronoun)**
> Before: `We use them only as an ordering statement — the redrawn spread is roughly twice the fixed spread … — not as a variance-components estimate.`
> After: `We use these fractions only as an ordering statement: the redrawn spread is roughly twice the fixed spread …, and not larger for the logits. We do not read them as a variance-components estimate.`

**8. L500 — dash pair → colon ending the first sentence**
> Before: `The absolute geometry is backbone-dependent by a large factor — mean feature norm 7.94–8.48 … on ResNet — but the class-centroid Fisher ratio stays near unity …`
> After: `The absolute geometry is backbone-dependent by a large factor: mean feature norm 7.94–8.48 … on ResNet. The class-centroid Fisher ratio stays near unity …`

**9. L592 — dash pair → colon, then "Yet"**
> Before: `Accuracy plateaus by 30–40 rounds — the 10→20 step gains 2.7–5.8 points, and after round 40 the gain over 20 rounds is at most 1.6 — yet the three-trajectory SVHN norm spread is 0.198 …`
> After: `Accuracy plateaus by 30–40 rounds: the 10→20 step gains 2.7–5.8 points, and after round 40 the gain over 20 rounds is at most 1.6. Yet the three-trajectory SVHN norm spread is 0.198 …`

**10. L604 — dash pair reordered behind the contrast**
> Before: `What the boundary licenses is a statement about evaluation validity — the far-logit cell that passes at α = 0.5 fails at α = 0.1 (0.668 ± 0.324) — not about Energy under label skew.`
> After: `What the boundary licenses is a statement about evaluation validity, not about Energy under label skew: the far-logit cell that passes at α = 0.5 fails at α = 0.1 (0.668 ± 0.324).`

---

## 4. Verification

`python build/verify_humanizer.py` → **ALL CHECKS PASS**.

| Check | Result | Detail |
|---|---|---|
| Em dashes, whole file | PASS (documented exception) | 33 → 1; the one left is inside reference [1]'s verbatim title |
| Em dashes, body prose | PASS | 30 → 0 |
| Numeric-token multiset (body) | PASS | 2,356 tokens before and after; no additions, losses or edits |
| Citation multiset (body) | PASS | 52 occurrences of 48 distinct keys, identical |
| Citation set | PASS | before = after = {1…48} |
| Table blocks | PASS | 16 blocks before and after; 16/16 SHA-256 identical |
| References section | PASS | SHA-256 `f602512855fa641d…` identical; 48 entries |
| "What we do not claim" paragraph | PASS | byte-identical |
| Figure captions | PASS | 7 of 7 lines byte-identical |
| Withdrawal clauses | PASS | 5 of 5 clauses byte-identical |
| Abstract length | PASS | 209 words (limit 150–250) |
| British spelling (body) | PASS | no American forms; reference titles keep their original spelling |
| Body word count | — | 11,307 → 11,338 (+31, +0.27%) |
| Total word count | — | 15,134 → 15,165 (+31) |
| Sentence count (body) | — | 511 → 525 (+14) |

Table-block hashes (first 16 hex digits, identical in every row):

| # | before | after | first row |
|---|---|---|---|
| 1 | `05d2ef57fb1d2817` | `05d2ef57fb1d2817` | Table 1 |
| 2 | `9ac07e6af9660a17` | `9ac07e6af9660a17` | Table 2 |
| 3 | `87c2c3d7b9cc6952` | `87c2c3d7b9cc6952` | Table 3 |
| 4 | `02cce196246beb93` | `02cce196246beb93` | Table 4 |
| 5 | `abfa71e2b3067255` | `abfa71e2b3067255` | Table 5(a) |
| 6 | `00e7b81e641b89b9` | `00e7b81e641b89b9` | Table 5(b) |
| 7 | `7d45c75e7ee0040e` | `7d45c75e7ee0040e` | Table 5(c) |
| 8 | `7b9c9d52abe83816` | `7b9c9d52abe83816` | Table 6 |
| 9 | `a75e355bbaf25589` | `a75e355bbaf25589` | Table 7 |
| 10 | `f4780978939f8d90` | `f4780978939f8d90` | Table 8 |
| 11 | `777936d5e7d28412` | `777936d5e7d28412` | Table 9 |
| 12 | `6d2a4b521ecf13d5` | `6d2a4b521ecf13d5` | Table 10 |
| 13 | `44029def7ce58795` | `44029def7ce58795` | Table 11 |
| 14 | `7cef2976ebfb190c` | `7cef2976ebfb190c` | Table 12 |
| 15 | `5b737b9db4a13edd` | `5b737b9db4a13edd` | Table 13 |
| 16 | `e8f060de29d79bc9` | `e8f060de29d79bc9` | Table 14 |

---

## 5. Content flags for the author

These are not style issues. None was fixed silently; items 1–2 were adjusted in wording
only, with no number changed. Please confirm.

1. **L76 overstatement, corrected.** "each proposes a detector and evaluates it once per
   cell" is contradicted by Table 4: FedCIGAR reports 10 trials, DIsoN mean ± SD,
   FedOpenMatch mean ± SE, and their main tables are not single-number. Changed to
   "reports one comparison table", which is true of all ten. If the intended point was
   "one headline comparison per paper", that wording is now accurate; if it was "a
   single run per cell", the sentence was wrong for three of ten papers.

2. **Abstract magnitude claim has no in-sentence pointer (L15).** "Geometry-based scores
   … move across seeds by an order of magnitude more than logit scores" is supported two
   sentences later in the same paragraph (0.740 ± 0.164 vs 0.929 ± 0.014). No
   "(Section 4.3)" was added because any section/table number would introduce a new
   numeric token and break the frozen numeric multiset. The author may add the pointer
   if that invariant is relaxed.

3. **C4 and Threat 3 report a union range as if it were a per-backbone range.** The
   feature-norm/Mahalanobis spread is 0.103–0.145 on WideResNet and 0.073–0.147 on
   ResNet-18 (Table 11), so "σ 0.073–0.147 on both backbones" is only true as a union.
   Wording now says "across the two". Giving both ranges would require adding four
   numeric tokens, so it was not done here.

4. **One em dash necessarily remains.** It is inside the title of reference [1]
   ("… experiments are not reliable — subtle experimental details …"). The References
   section is frozen by the brief and by the byte-identical check; changing it would
   also alter a bibliographic entry.

5. **Pre-existing, left alone.** The Conclusion says the geometry scores "move by up to
   σ 0.169 and 0.092 against 0.014 and 0.008". This reads as two paired comparisons but
   the pairs are (0.169 vs 0.014) on WideResNet and (0.092 vs 0.008) on ResNet; the
   sentence is correct but easy to misread. A rewrite would add no numbers, but it is
   outside the prose tells this pass targets, so it is flagged rather than changed.
