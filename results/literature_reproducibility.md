# Literature check — reproducibility / seed variance of OOD detection in federated learning

**Date:** 2026-11-28
**Task:** focused literature check for the paper currently titled *"Heterogeneity Cliffs and Score Instability: A Controlled Study of Score-Based OOD Detection in Federated Learning"* (3-zone SCI target).
**Scope:** no experiments, no GPU. Local 100-PDF FL library first, then web/arXiv/OpenReview/PMLR.
**Our numbers used here** come from `results/seed_variance.json` and `results/seed_variance.md` (3 seeds × 3 α, 20-round paper recipe; partitions drawn with `dataset_seed` 21/22/23). They are not re-derived by hand except where a paired statistic is explicitly labelled.

**Verification legend**

| Tag | Meaning |
|---|---|
| **[V]** | Full text read (local PDF or downloaded PDF); numbers taken from the paper. |
| **[A]** | Abstract / metadata / proceedings page verified; full text not obtained. |
| **[?]** | Only a search snippet or third-party page; treat as unverified. |

---

## 0. Bottom line (read this first)

1. **The library exists and is bigger than the brief says.** `C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\` holds **100 PDFs** in 10 dated folders, indexed by `索引.md` (100 rows: 60×2026, 36×2025, 4×2024). The old "70 papers" figure in `LIT_REVIEW.md` is stale. Only **5 titles** explicitly mention OOD / open-set / anomaly; by content, ~13 papers are in the OOD/open-set cluster, but **only FOOGD is a dedicated FL-OOD detection method** (FOCoOp evaluates detection as a secondary metric) and **FedCIGAR does federated graph-level anomaly detection**. The important FL-OOD baselines (FOSTER, FedSDWC, DIsoN, FedOpenMatch, FOOD) are **not** in the local library.

2. **Reporting practice is weak but not absent.** Of 10 FL-OOD/open-set papers checked, 6 state a seed/run count; 3 report AUROC/AUC ± with a clearly labelled run unit (FOOGD, FedCIGAR, DIsoN); 6/10 main comparison tables are single numbers. Where ± exists it is small (AUROC σ ≈ 0.2–2.7 points typical, max 6.5), and is sometimes **not** seed variance (BTFL: 5 test sets; FedPD++: clients). **No FL-OOD paper separates client-partition variance from training-seed variance, and none justifies its seed count with a power/MDE argument.**

3. **Typical claimed AUROC improvement is 1.4–5.0 points vs the strongest baseline** (median ≈ 3.5), or 8–33 points when headlined against vanilla FedAvg. Our α=0.5 norm/curvature seed σ is **16.4–16.9 points** — a 3-point claim is **0.18σ**, and with n=3 its 95% CI is roughly **±41 points**. For Energy at α=0.5 (σ=1.4) a 3-point claim is ~2.1σ, so the instability is **score-family dependent**, not uniform. The literature's typical claims are inside the noise band for feature/curvature scores, and borderline for logit scores.

4. **The phenomenon is not novel, but the FL instantiation is.** Szyc et al. (UAI 2023) already showed, in centralized OOD, that 10 seeds move feature-based AUROC by σ=14.89 (KNN, CIFAR-10 vs SVHN; range 50 points) while closed-set accuracy stays at σ≈0.3. Knopov & Shvai (arXiv 2026) already give the two-level seed×item variance model, TOST equivalence test, and run-count formula for AUROC. **Our defensible novelty is narrower:** (i) the FL client-partition is an extra, dominant variance source; (ii) the score-family ordering itself flips across seeds at small α; (iii) an audit of FL-OOD reporting practice; (iv) a protocol for FL-OOD that separates partition from optimisation seed. That is a benchmark/evaluation paper, not a "we discovered seed variance" paper.

5. **Venue correction.** In the 2025 CAS table, **DMKD, Applied Intelligence, Neural Computing & Applications, and JIIS are 3-zone**, but **Machine Learning dropped to 4-zone**, and **KAIS and Pattern Analysis & Applications are 4-zone**. Do not submit to those three as "3-zone". Realistic 2-zone stretch: **Neural Networks** (2-zone Top, IF 7.2) and **Pattern Recognition** (2-zone Top).

---

## 1. The local library

### 1.1 Location and size

| Item | Value |
|---|---|
| Root | `C:\Users\Windows\WorkBuddy\2026-11-18-16-04-04\联邦学习论文\` |
| PDFs | **100** (verified by recursive count) |
| Layout | 10 dated folders, `2026-11-19` … `2026-11-28`, 10 PDFs each |
| Index | `...\联邦学习论文\索引.md`, 35,570 bytes, **100 rows** |
| Year mix | 2026: 60 · 2025: 36 · 2024: 4 |
| Top venues | ICML 2026 (16), AAAI 2026 (14), ICLR 2026 (12), NeurIPS 2026 (10), NeurIPS 2025 (10), ICML 2025 (8) |
| Filename convention | `<Venue><Year>_<ShortName>.pdf` (e.g. `NeurIPS2024_FOOGD.pdf`) |
| Other PDF collections on the machine | `...\WorkBuddy\2026-07-16-09-07-26\` has 80+43+36 PDFs (Chinese journal bundles, not FL); `C:\baidunetdiskdownload` 45; `Desktop` 14; `Documents` 1 |

**Note for the supervisor:** `LIT_REVIEW.md` says "索引.md 共 70 篇". That was true when written; the library has since grown to 100. Any count in the paper should say "100 papers (as of 2026-11-28)".

### 1.2 OOD / open-set / anomaly content in the local library

Titles containing the keywords (5):

| Local file | Title | Venue | What it actually is | Detection? |
|---|---|---|---|---|
| `NeurIPS2024_FOOGD.pdf` | FOOGD: Federated Collaboration for Both Out-of-distribution Generalization and Detection | NeurIPS 2024 | Feature-space denoising score matching + SAG; norm-of-score detector | **Yes** (the local base paper) |
| `IJCAI2026_FedCIGAR.pdf` | FedCIGAR: Personalized Reconstruction for Federated Graph-level Anomaly Detection | IJCAI 2026 | Graph-level anomaly detection, reconstruction + clustering | **Yes, but graph anomaly**, not semantic OOD |
| `NeurIPS2025_GainsOpenSetFDG.pdf` | Gains: Fine-grained Federated Domain Adaptation in Open Set | NeurIPS 2025 | Open-set *adaptation* to new classes/domains; accuracy metrics | No (open-set adaptation) |
| `ICML2025_FOCoOp.pdf` | FOCoOp: Enhancing OOD Robustness in Federated Prompt Learning for VLMs | ICML 2025 | OOD *robustness* of federated prompt learning; MCM score | Partly (robustness + AUROC) |
| `IJCAI2025_FedDeconfounding.pdf` | Federated Deconfounding and Debiasing Learning for OOD Generalization | IJCAI 2025 | OOD generalization (accuracy), not detection | No |

Additional OOD-cluster papers without the keyword in the title: `KDD2025_BTFL` (test-time generalization with internal/external distributions), `AAAI2026_FaST-PT_FDG`, `ICLR2025_FedOMG`, `IJCAI2025_MultiSourceStyleFDG`, `ICLR2026_BridgeGenGap`, `ICML2026_GALA_UMDA`, `NeurIPS2024_DapperFL`, `ICLR2026_RobustDSSL_NonIID`, `AAAI2026_HierStyleProtoAlign`, `ICLR2025_PARDON`. These are OOD **generalization**, not detection; they are useful for framing but not for the seed-reporting audit.

### 1.3 What is missing locally

Not in the library, must be cited from the web: **FOSTER / FedOoD** (ICLR 2023), **FedSDWC** (AAAI 2026), **DIsoN** (NeurIPS 2025), **FOOD** (ICMR 2025), **FedOpenMatch** (ICLR 2026), **FedGSV** (ISPA 2025), the Neural Networks 2025 outlier-exposure paper, **FedPD++** (IJCV 2026), **FedOSS**. If the paper's related-work section is to be complete, download these seven PDFs into the library and add index rows.

---

## 2. Reporting practice in federated OOD / open-set papers

### 2.1 The table

"Gap" = AUROC points unless marked. "vs best" = against the strongest non-augmented baseline in the same table; "headline" = the number the abstract advertises.

| # | Paper (venue, year) | Task | Seeds / runs stated | Dispersion reported? | Main table single-number? | Claimed gap | Source |
|---|---|---|---|---|---|---|---|
| 1 | **FOSTER** / FedOoD — *Turning the Curse of Heterogeneity … into a Blessing for OOD Detection* (ICLR 2023) | FL OOD detection, synthetic external-class outliers | **Not stated** in extracted body text; table cells not captured | **No ± found** in extracted body (tables not machine-readable — treat as unstated) | Yes | **+2.49 / +2.88 / +1.42** vs SOTA (CIFAR-10/100/STL10) | **[V, body]** TEI full text via NSF-PAR; ICLR page |
| 2 | **FOOGD** (NeurIPS 2024) | FL OOD detection + generalization, score model | **3** repetitions, "different random seeds" | **Yes**, but only in appendix Table 15; main Table 1 has no ±. **The ± is never defined** (see §9) | **Yes** (main); appendix mean±std | **+2.5 to +5.0** vs best baseline (FedATOL, α=5/0.5/0.1); **+12.4 to +33.2** vs vanilla FedAvg | **[V]** local PDF, Tables 1, 15; code `main.py` |
| 3 | **FedSDWC** (AAAI 2026) | Unified FL OOD detection + generalization, causal | **Not stated**; no "seed" string in PDF | **No** (no ± anywhere) | Yes | **+3.04** (CIFAR-10) / **+8.11** (CIFAR-100) avg "performance" over FedICON (metric not specified in abstract) | **[V]** arXiv 2511.09036 PDF |
| 4 | **FOCoOp** (ICML 2025) | FL prompt learning, OOD robustness, MCM score | **3** seeds, averaged | **No** (no ±) | Yes | **+4.32** vs FedGalLoP at α=0.1; +3.7/+4.1 at α=0.5/5; +14.8 vs PromptFL | **[V]** local PDF, Table 7 |
| 5 | **BTFL** (KDD 2025) | Test-time generalization with IND/EXD (OOD) samples | **Not stated**; ± over **5 IND/EXD test sets** | **Yes**, but the unit is test sets, not seeds | Yes | +1.88–3.15 **accuracy** (not AUROC) | **[V]** local PDF |
| 6 | **Gains** (NeurIPS 2025) | Federated open-set domain adaptation | **3** seeds (NeurIPS checklist) | **No** — "report the mean" only | Yes | Not AUROC (T-Acc/S-Acc/G-Acc) | **[V]** local PDF + checklist |
| 7 | **FedCIGAR** (IJCAI 2026) | Federated graph-level anomaly detection | **10 trials** | **Yes**, mean±std; AUC σ 0.12–4.56 (mostly 1–2) | No (mean±std) | **+4.22** AUC on BIOCHEM over LG-FGAD | **[V]** local PDF, Tables 1–2 |
| 8 | **DIsoN / CC-DIsoN** (NeurIPS 2025) | Decentralized OOD detection, medical imaging | **3** seeds | **Yes**, mean±std; AUROC σ 0.4–6.5 (avg 0.7–3.4) | No (mean±std) | **+1.7** from class conditioning; +9.8 vs CIDER; +15.8 vs fDBD | **[V]** arXiv 2506.09024 PDF |
| 9 | **FedOpenMatch** (ICLR 2026) | Open-set semi-supervised FL | **3** seeds (0, 10, 100) | **Yes**, mean ± **standard error** | No | **+14.33 open-set accuracy** (not AUROC) | **[V]** ICLR 2026 proceedings PDF |
| 10 | **FedPD++** (IJCV 2026) | Federated open-set recognition (FedOSR) | **No seed statement** | **Yes**, ± present but the unit is unclear (likely clients) | No | +? open-set AUC; "82.01% avg open-set AUC" | **[V]** Springer PDF (partial), no "seed" string |
| 11 | **FedGSV** (ISPA 2025) | Unified FL OOD detection + generalization, global singular vectors | **Unknown** | **Unknown** | Unknown | No number in abstract; only "consistently improves" | **[A]** IEEE/computer.org metadata; full text not obtained |
| 12 | **FOOD** (ICMR 2025) | OT-driven FL OOD detection | **Unknown** | **Unknown** | Unknown | Abstract: "outperforms FOSTER"; no number in abstract | **[A]** ACM DL / DBLP metadata; PDF not obtained |
| 13 | **Outlier Exposure in FL** (Neural Networks 2025, Jeong et al.) | Server-side outlier exposure in FL | **Unknown** | **Unknown** | Unknown | Not retrieved | **[A]** DOI 10.1016/j.neunet.2025.107141; paywalled |

Not found as named by the brief:

| Name | Finding |
|---|---|
| **PMF / FedPMF** | **No FL-OOD paper with this name was located.** "PMF" in FL is probabilistic matrix factorization (mobility prediction / recommendation, e.g. PMF-FL) and has nothing to do with OOD. The nearest real names are **FedPM** (AAAI 2026, second-order preconditioned mixing; not OOD) and **FedMF** (secure federated matrix factorization). Treat "FedPMF" as a **misremembered name** unless the user has a PDF. **[?]** |
| **FedOOD** | Appears in a 2024 survey table as "FedOoD (Yu et al., 2023)" — i.e. **an alias of FOSTER**, same authors/year. Not a separate method. **[A]** |
| **Fed-MOOD** | No such OOD paper. "FedMood" is federated mood/depression detection from mobile sensing (Xu et al., arXiv 2102.09342). **Not OOD.** **[A]** |
| **FedOpen** | The real paper is **FedOpenMatch** (ICLR 2026), open-set semi-supervised FL. **[V]** |

### 2.2 What the table means

1. **Stating a seed count is normal; reporting its consequence is not.** 6/10 state 3 or 10 runs, but only 3/10 put a clearly seed-based AUROC/AUC ± in the paper, and 6/10 main tables are single-number.
2. **Variance is usually exiled to an appendix.** FOOGD's main Table 1 is single-number; the mean±std version is Table 15 in the appendix. A reader of the main table cannot tell whether a 2-point gap is real.
3. **Where ± exists, it is small and often mis-attributed.** BTFL's ± is across 5 test sets; FedPD++'s ± is plausibly across clients; FedDeconfounding (IJCAI 2025, local) reports ±4.6 for local accuracy, which is explicitly "variation across different client models", not seeds. Reporting a ± without naming its source is common.
4. **No one decomposes the variance.** The FL-specific source — redrawing the Dirichlet client partition — is never separated from weight initialisation / data order. FOOGD does not say whether its 3 repetitions redraw the partition. This is the single biggest hole in the literature and the paper's opening.
5. **No one justifies n.** Not one FL-OOD paper reports a minimum detectable effect, a power calculation, or a confidence interval for the claimed gap. The claims are point estimates compared by eye.

---

## 3. Quantifying the "so what"

### 3.1 Our measured dispersion (from `seed_variance.json`)

| Setting | Score | Seed 0 | Seed 1 | Seed 2 | Mean ± SD | Range |
|---|---|---:|---:|---:|---|---:|
| α=0.5, SVHN | Energy | 0.9215 | 0.9195 | 0.9453 | **0.929 ± 0.014** | 0.026 |
| α=0.5, SVHN | norm(s) | 0.8790 | 0.7816 | 0.5595 | **0.740 ± 0.164** | **0.320** |
| α=0.5, SVHN | z-sum(κ) | 0.8757 | 0.7432 | 0.5403 | **0.720 ± 0.169** | **0.335** |
| α=0.5, SVHN | ratio T | 0.7927 | 0.7314 | 0.5964 | 0.707 ± 0.101 | 0.196 |
| α=0.5, C100 | Energy | 0.8228 | 0.8191 | 0.8389 | 0.827 ± 0.011 | 0.020 |
| α=0.5, C100 | norm(s) | 0.7006 | 0.6797 | 0.6584 | 0.680 ± 0.021 | 0.042 |
| α=0.5, C100 | z-sum(κ) | 0.7432 | 0.7168 | 0.7069 | 0.722 ± 0.019 | 0.036 |
| α=0.1, SVHN | Energy | **0.3025** | 0.7850 | **0.9173** | 0.668 ± 0.324 | **0.615** |
| α=0.1, SVHN | norm(s) | 0.8727 | 0.6400 | 0.7172 | 0.743 ± 0.119 | 0.233 |
| α=0.1, SVHN | z-sum(κ) | 0.8801 | 0.6630 | 0.6838 | 0.742 ± 0.120 | 0.217 |
| α=0.5, all | ID accuracy | 0.8464 | 0.8458 | 0.8443 | **0.8455 ± 0.0011** | 0.002 |

Two facts stand out:

- **Accuracy is nailed down; AUROC is not.** At α=0.5 the classifier's ID accuracy moves by at most 0.2 point across partitions (σ=0.11 point), while the feature-norm AUROC moves by **32 points**. This is not "the model didn't converge" — it is that the detection statistic depends on the feature/score geometry, which the partition changes.
- **The α=0.1 Energy case is a sign flip, not a spread.** 0.302 (worse than chance) / 0.785 / 0.917. A single-seed paper would report "Energy fails at high heterogeneity" or "Energy is excellent at high heterogeneity" depending on the seed. That sentence needs no σ estimate to be damning.

### 3.2 The comparison is paired, and still unstable

Because all scores are evaluated on the same checkpoint, the right noise scale for "score A beats score B" is the SD of the **per-seed difference**, not the SD of either score.

| Setting | Difference | Per-seed values | Mean ± SD |
|---|---|---|---:|
| α=0.5, SVHN | Energy − norm | +0.043, +0.138, +0.386 | **+0.189 ± 0.177** |
| α=0.5, SVHN | Energy − z-sum(κ) | +0.046, +0.176, +0.405 | **+0.209 ± 0.182** |
| α=0.5, C100 | Energy − norm | +0.122, +0.140, +0.181 | +0.147 ± 0.030 |
| α=0.5, C100 | Energy − z-sum(κ) | +0.080, +0.102, +0.132 | +0.105 ± 0.026 |
| α=0.1, SVHN | Energy − norm | **−0.570**, +0.145, +0.200 | **−0.075 ± 0.430** |

At α=0.5/SVHN, the mean advantage of Energy over norm (18.9 points) is only **1.07× its own seed SD**. A single seed gives anything from "they tie" (seed 0: 4 points) to "Energy wins by 39 points" (seed 2). At α=0.1 the paired difference itself has SD 43 points and changes sign.

### 3.3 What the literature claims, in the same units

| Claim type | Typical size | Source |
|---|---:|---|
| Method vs strongest baseline, AUROC | **1.4–5.0 points** (median ≈ 3.5) | FOSTER 2.49/2.88/1.42; FOOGD 2.5–5.0; FOCoOp 4.32; FedSDWC 3.04 (metric unspecified); DIsoN 1.7 (class conditioning); FedCIGAR 4.22 |
| Headline in abstract, vs vanilla FedAvg | **8–33 points** | FOOGD +12.4 (α=0.5), +33.2 (α=0.1); FedSDWC +8.11 (C100) |
| Reported AUROC σ where reported | **0.2–3.4 points** (max 6.5) | FOOGD Table 15: ±0.18–2.74, own method ±0.18–0.78; DIsoN: ±0.4–6.5 |
| Our feature/curvature σ at α=0.5 | **16.4–16.9 points** | this work |
| Our logit (Energy) σ at α=0.5 | **1.4 points** | this work |
| Our Energy σ at α=0.1 | **32.4 points** | this work |

Ratios:

- A 3-point claim is **0.18σ** of our norm AUROC, **0.09σ** of our α=0.1 Energy.
- It is **2.1σ** of our α=0.5 Energy — i.e. a 3-point Energy improvement at α=0.5 *could* be real. The instability is not uniform.
- A 3-point claim is **~4–17× the FOOGD own-method AUROC σ** (0.18–0.78) and **0.5–7× the DIsoN per-cell σ** (0.4–6.5); by those papers' own error bars, 3 points would be publishable as real. Under our protocol the same claim is **0.18σ**. The disagreement is therefore about **what the error bar contains** (fixed vs redrawn partition, score-model maturity), not about arithmetic.

### 3.4 What n=3 can and cannot resolve

For a paired design, two-sided α=0.05, 80% power, the minimum detectable difference is `2.80·σ/√n`:

| n | Factor | MDE at σ=0.164 | MDE at σ=0.0144 |
|---:|---:|---:|---:|
| 3 | 1.62σ | **26.5 pts** | 2.3 pts |
| 5 | 1.25σ | 20.5 pts | 1.8 pts |
| 10 | 0.89σ | 14.5 pts | 1.3 pts |

To detect a 3-point difference at 80% power: **n ≈ 235** seeds for σ=0.164, **n ≈ 2** for σ=0.0144 (formula `n = (2.80σ/δ)²`). For the paired difference at α=0.5/SVHN (σ=0.177), n ≈ 273. These numbers are deliberately absurd — that is the point: **with feature/curvature scores, a 3-point claim is not testable at any realistic FL budget.** For Energy at α=0.5, 3–5 seeds suffice for a 2–3 point claim.

Equivalently: a reported 3-point gain with σ=16.4 and n=3 has a 95% CI of roughly **3 ± 41 points** (t₂=4.303). With σ=1.4 the same claim has a CI of **3 ± 3.5 points** — still not significant at n=3.

**Caveat that must be in the paper:** with n=3 the SD itself is estimated with ~50% relative uncertainty, and the 16.4-point value is driven by seed 2 (0.5595). Do not present "σ=16.4" as a precise population parameter. Present (a) the min–max range, (b) the paired sign flips, (c) a bootstrap CI on σ with the n=3 caveat, and (d) a 5–10-seed replication for the headline cell.

### 3.5 The FOOGD contradiction (must be answered)

FOOGD reports, for its own score-norm detector, AUROC **96.53 ± 0.18** at α=0.5 and **91.21 ± 0.78** at α=0.1 (Table 15). We measure **0.740 ± 0.164** for norm at α=0.5. The means differ because the setups differ; the reported same-α dispersions differ by **~15× at α=0.1 and ~91× at α=0.5**. **But see §9: FOOGD's ± is a run-level dispersion, not a dispersion over OOD datasets; the paper never defines it and never states whether the partition was fixed.** Three candidate explanations, in order of plausibility:

1. **Partition fixed vs redrawn.** FOOGD says "three repetitions with different random seeds" but never says the Dirichlet partition was redrawn. The official repo separates `--seed` (training) from `--dataset_seed` (Dirichlet draw, default 21), so a repetition that changes only `--seed` leaves the partition fixed; unless the authors also changed `--dataset_seed` (not reported), their ± measures only weight-init/data-order noise. Our seeds 0/1/2 use `dataset_seed` 21/22/23, i.e. three different partitions. **This is testable and is the paper's key experiment:** at α=0.5, 20r, run (A) 3 seeds with a fixed partition and (B) 3 seeds with redrawn partitions, same score suite. If σ_A ≈ 1 point and σ_B ≈ 16 points, the contradiction dissolves and the paper has a mechanism, not just a complaint.
2. **Ceiling compression.** Their AUROC is 91–97; ours is 56–88. Near the ceiling, AUROC variance shrinks mechanically. This explains part of the gap but not 20×.
3. **Score-model training / regime.** Their models are 100r with per-method "best" hyperparameters; ours are 20r. But our clean ID accuracy at α=0.5 is 0.8455 ± 0.0011, which is close to their 88.36, so "underfit classifier" is not a sufficient explanation. The score model may still be under-trained at 20r; this must be checked with the score-matching loss, not guessed.

Until experiment (1) is run, reviewer objection #2 (§6) is unanswered. It is cheap (6 runs, ~1 h each at 20r) and should be done before submission.

### 3.6 External corroboration

- **Szyc et al. (UAI 2023)** trained CIFAR-10 ResNet 10 times with different seeds: closed-set accuracy σ ≈ 0.3 points, but **KNN AUROC σ = 14.89 with a 50.02-point range** (CIFAR-10 vs SVHN); Mahalanobis σ = 6.84, range 21.53; BERT text: MSP σ = 11.79, range 35.68. Our 16.4 is the same order. **The mechanism is known: feature-based detectors inherit representation variance; logit-based detectors are more stable.** Our α=0.5 Energy σ=1.4 vs norm σ=16.4 reproduces that split inside FL.
- **Klamt et al. (arXiv 2605.11764, 2026)** report that a rank-1 single-seed configuration regressed by **0.161 AUROC** under multi-seed validation — numerically almost identical to our 0.164, in a completely different domain (PROTAC activity prediction). This is a useful "this is not an FL artefact" data point, though it is selection bias rather than pure seed variance.

**Verdict on "inside the noise band":**
- For feature-space / curvature / ratio scores at α=0.5 and for Energy at α=0.1: **yes, typical 1–5 point claims are far inside the seed noise band.**
- For logit scores (Energy/MSP) at α=0.5: **not automatically**; σ≈1.4 makes 3 points ~2σ. The honest claim is "score-dependent", and that dependence is itself a result.

---

## 4. Prior work on reproducibility / variance in OOD (and in FL)

### 4.1 The direct prior work

| Work | Setting | What it established | What it leaves open for us |
|---|---|---|---|
| **Szyc, Walkowiak, Maciejewski. "Why Out-of-Distribution detection experiments are not reliable." UAI 2023, PMLR 216:2078–2088** **[V]** | Centralized image + text OOD; 10 seeds; 7 detectors | Seeds, architecture details, epochs, OOD subset, and train/test split all change AUROC and **rankings**; closed-set accuracy stays stable; feature-based detectors worst (KNN σ=14.89, Δ=50.02; Mah σ=6.84; BERT MSP σ=11.79). Recommends multiple runs and CIs instead of point estimates. | **No FL.** No client partition, no aggregation, no α, no score/curvature statistics, no protocol for FL, no audit of FL papers. This is the paper we must cite in the first paragraph and differentiate from. |
| **Knopov & Shvai. "Equivalence testing and run-count design for stochastic machine-learning experiments." arXiv 2610.23700, Oct 2026** **[V]** | General ML; AUROC; two-level seed×item model | Formalizes seed-level vs item-level variance, gives TOST equivalence tests and a closed-form run-count formula; shows 2–3 runs cannot certify equivalence, and that certifying 0.01 AUROC at 80% power needs ~12 runs even under exact equality (JEM case study). | **No FL**, no partition variance, no OOD-specific score families, no empirical audit. **We should use their formula, not reinvent it.** This paper kills any claim that "we are the first to notice AUROC needs more runs". |
| **OpenOOD (NeurIPS 2022 D&B) / OpenOOD v1.5 (DMLR 2024)** **[V]** | Centralized OOD benchmark, 30+ methods | Standardized codebase; v1.5 performs **3 independent training runs** and reports mean±std. On CIFAR-10/100 ResNet-18, AUROC σ is typically **0.03–0.41** (e.g. ±0.06, ±0.03, ±0.41); ImageNet-1K is single-run. | Shows centralized OOD variance is small **for the standard logit scores**; does not cover FL, feature-norm/curvature, partition shifts, or small-α regimes. |
| **Kirchheim, Gonschorek, Ortmeier. "Addressing Randomness in Evaluation Protocols for OOD Detection." arXiv 2203.00382 (IJCAI 2021 AI4AN workshop)** **[V]** | Open-set simulation protocols | Current protocols average over ≤5 random ID/OOD splits and can give unreliable estimates; proposes Monte Carlo estimation of expected performance. | Randomness is in the **split**, not the training seed; no FL; no partition. |
| **Olivares & Brockmeier. "A Systematic Analysis of OOD Detection Under Representation and Training Paradigm Shifts." arXiv 2511.11934 (v4 2026)** **[V]** | Centralized CNN/ViT, multiple training paradigms | Ranks confidence scores with Friedman/Conover tests; detector families depend on representation geometry (Neural Collapse). | Statistical rank testing, not seed variance; no FL; no run-count guidance. |
| **Klamt, Nejdl, Tang. "Decomposing the Generalization Gap in PROTAC Activity Prediction." arXiv 2605.11764, 2026** **[V]** | Biochemical activity prediction | Variance attribution; rank-1 single-seed selection regresses **0.161 AUROC** under multi-seed validation. | Domain-specific; selection bias, not FL partition variance; useful as external magnitude benchmark only. |

### 4.2 FL reproducibility / evaluation work (not OOD)

| Work | What it does | Relevance |
|---|---|---|
| **FedEval** (Chai et al., arXiv 2011.09655, 2020) **[A]** | Holistic FL evaluation framework (Accuracy, Communication, Time, Privacy, Robustness); benchmark of 7 FL methods. | Establishes that FL evaluation needs multi-axis protocols; does not touch OOD or seed variance. |
| **HtFLlib** (KDD 2025, arXiv 2506.03954) **[V, local]** | Heterogeneous FL library + benchmark. | The natural home for a protocol extension; no OOD task, no variance decomposition. |
| **FedBrew** (Dadras & Yurtsever, arXiv 2611.17129, Nov 2026) **[V]** | "Paper-faithful" FL: config checks, partition disjointness/exhaustiveness, aggregation-rule checks, run records. | Closest FL **reproducibility** work; it checks protocol correctness, not statistical power or OOD metrics. Good related work and a possible code base. |
| **Flower Hub** (arXiv 2608.25114, 2026) **[?]** | Reproducible FL benchmarking platform; "three runs with different seeds". | Infrastructure, not OOD; confirms 3-seed convention. |
| **Jimenez-Gutierrez et al. "A thorough assessment of the non-IID data impact in FL." J. Industrial Information Integration, Dec 2025 (arXiv 2503.17070)** **[A]** | Runs 5 and 10 distinct data partitions for statistical validity; maps non-IID skew to performance drops. | **The closest FL work on partition-level variance**, but for accuracy, not OOD/AUROC. Must cite: it establishes that redrawing partitions is a variance source. |
| **"Evaluating FL under data heterogeneity with analysis of failure modes…"** *Discover Artificial Intelligence* (2026), DOI 10.1007/s44163-026-02339-0 **[?]** | Reports accuracy std at α=0.5: FedAvg 0.030, q-FedAvg 0.028. | Gives a reference for FL accuracy variance (~3 points), two orders of magnitude below our AUROC variance. Useful contrast. |
| **pFL-Bench / NIID-Bench / FedML** (not re-verified here) **[?]** | FL benchmarks with standardized partitions. | Could supply the partition-generation code; no OOD. |

### 4.3 Gap matrix — what is actually still open

| Question | Centralized OOD | FL (accuracy) | FL + OOD |
|---|---|---|---|
| Does seed change AUROC? | **Yes** (Szyc 2023; OpenOOD reports σ) | n/a | **This paper** (no prior FL-OOD study located) |
| Does the client partition change AUROC? | n/a | Partition changes accuracy (Jimenez-Gutierrez 2025) | **Open — nobody measures it** |
| Which score families are unstable? | **Feature-based ≫ logit** (Szyc) | n/a | **Open — our α=0.5 data reproduces the split, but n=3** |
| Does the score *ranking* flip? | **Yes** (Szyc) | n/a | **Open — α=0.1 SVHN Energy rank 7→1→2 of 9; best score z-sum→Energy→MSP** |
| How many runs are needed? | **Formula exists** (Knopov & Shvai 2026) | No | **Open — no FL-OOD paper justifies n** |
| Do FL-OOD papers report variance? | Mixed | n/a | **Open — this audit: 3/10 report AUROC/AUC ±** |
| Is there an FL-OOD benchmark? | OpenOOD exists | HtFLlib/FedBrew exist | **None** (consistent with `LIT_REVIEW.md` §3.10) |

### 4.4 Novelty verdict

**Not novel:** "OOD detection is seed-sensitive"; "closed-set accuracy is stable while AUROC is not"; "feature-based detectors are the unstable ones"; "report CIs and more runs"; "AUROC needs a run-count calculation". All of these are established by Szyc et al. (2023) and/or Knopov & Shvai (2026).

**Novel, if executed:**
1. **The FL partition is a first-class variance source, and it dominates the optimisation seed.** A 2×2 decomposition (fixed/redrawn partition × fixed/varying training seed) at α=0.5 and 0.1. Nobody has this.
2. **Heterogeneity-dependent instability**: at α=0.1 the *ranking* of 9 scores is not stable across partitions (Energy rank 7/9/1/2; best score z-sum→Energy→MSP), while at α=0.5 the ranking is stable. This connects the "heterogeneity cliff" to evaluation validity, which is a new claim.
3. **An audit of FL-OOD reporting practice** (the table in §2) plus a minimal reporting protocol: ≥5 seeds for feature/curvature scores, ≥3 for logit scores, report partition-variance separately, report min–max and a CI, never compare single-seed gaps < 5 points.
4. **A reproducible artefact**: the 3-seed × 3-α JSON/checkpoints already exist; adding fixed-partition runs makes the decomposition possible.

**Positioning sentence for the abstract:** "We do not claim that OOD detection is seed-sensitive — that is known (Szyc et al., 2023). We show that in FL the *client partition* adds a variance component that can dominate the optimisation seed (to be quantified by the fixed-vs-redrawn experiment), that it can invert both the score ranking and the sign of the best-score conclusion at small α, and that current FL-OOD papers report neither."

If the paper cannot run the partition decomposition, it should not be submitted as a novelty paper; it would be a replication of Szyc in an FL setting, which is a weaker but still publishable 3-zone contribution **only if** it covers ≥5 seeds, 2 backbones, 5 OOD sets.

---

## 5. Venue fit (2025 CAS)

**Reality check first.** Third-party aggregators of the 2025 CAS table (March 2025 release) agree on the following, and they correct several entries in the brief's list. Verify against the official `2025年中国科学院文献情报中心期刊分区表` before submission; the zones below are from sci365/iikx/ablesci/LetPub mirrors, not the official PDF.

### 5.1 3-zone options (realistic)

| Journal | 2025 CAS | IF (JCR 2025) | One-line reason | Risk |
|---|---|---|---|---|
| **Data Mining and Knowledge Discovery** (Springer) | **3区** (down from 2区) | 5.5 | Best topical fit for a data-centric evaluation/protocol paper; empirical/data-centric studies are a reasonable fit; the lab already targeted it. | Editor may see "no new method"; needs the protocol + decomposition, not just numbers. ~6-month cycle. |
| **Applied Intelligence** (Springer) | **3区** | 3.5 | Highest acceptance probability for an empirical FL paper; broad AI/ML scope; tolerant of evaluation studies with a clear practical message. | Lower prestige; reviewers may still ask for a method. Fast-ish. |
| **Neural Computing and Applications** (Springer) | **3区** | ≈5 (check) | Fast, high-volume, tolerant of "mechanism + evaluation"; good fallback if DMKD/APIN reject. | Reputation below DMKD; huge volume; some schools discount it. |
| **Journal of Intelligent Information Systems** (Springer) | **3区** | 3.5 | Explicitly 3-zone in 2025; CCF-C; short cycle; information-systems framing ("evaluation of learning systems") fits. | Lower visibility; may want an information-system angle. |

### 5.2 2-zone stretch (only with more experiments)

| Journal | 2025 CAS | IF | One-line reason | What it would take |
|---|---|---|---|---|
| **Neural Networks** (Elsevier) | **2区 Top** | 7.2 | Published the FL outlier-exposure OOD paper (2025), so the editor pool knows FL-OOD; a rigorous evaluation study is plausible. | 2 backbones × 5 OOD × 5–10 seeds × 3 α; a formal variance decomposition; code release. |
| **Pattern Recognition** (Elsevier) | **2区 Top** | ~7.5 | If the paper is reframed as "evaluation methodology for OOD detectors", PR has a strong benchmark tradition. | CV breadth (CIFAR-10/100, TinyImageNet, ImageNet-200), 3+ architectures; likely a method component. |

### 5.3 Do **not** call these 3-zone in 2025

| Journal | 2025 CAS | Note |
|---|---|---|
| **Machine Learning** (Springer) | **4区** (down from 3区) | Still CCF-B and a great cultural fit for reproducibility, but it is not 3-zone in 2025. If the user's institution counts CCF-B over CAS, it remains a credible option. |
| **Knowledge and Information Systems** | **4区** | Was 3区 historically; 2025 table says 4区. |
| **Pattern Analysis and Applications** | **4区** | IF 2.6; not a 3-zone fallback. |

**Recommended order:** DMKD (fit) → Applied Intelligence (probability) → NCA (speed) → JIIS (safety). Submit to Neural Networks only after the partition decomposition and a 5–10-seed replication exist; otherwise it is a desk-reject risk.

---

## 6. Five strongest reviewer objections (and one-line answers)

| # | Objection | Why it bites | One-line answer / preparation |
|---|---|---|---|
| 1 | **"n=3 cannot estimate a variance; your 16-point σ is one unlucky seed."** | True: the 16.4-point SD is driven by seed 2 (0.5595), and the SD of an SD with n=3 is ~50%. | Reframe the claim as **"single-seed conclusions are unsafe"**, not "σ=16.4". Lead with the **sign flips** (α=0.1 Energy 0.302/0.785/0.917; best-score changes across seeds) which need no σ estimate. Report min–max, a bootstrap CI on σ with the n=3 caveat, and add a 5–10-seed run for the α=0.5 headline cell before submission. |
| 2 | **"FOOGD's 3-run ± is 0.18–0.78 on the same score; your 16 points must be a bug or an under-trained model."** | This is the most dangerous objection because it is concrete and checkable. Note the ± is undefined and the partition is probably fixed (§9), so it is not the same variance component. | Run the **fixed-partition vs redrawn-partition** experiment (3+3 seeds, α=0.5, 20r). If σ_fixed ≈ 1 and σ_redrawn ≈ 16, the difference is protocol, not a bug. Also report clean ID accuracy (0.8455 ± 0.0011) to show the classifier is healthy, and the score-matching loss to show whether the score model is the under-trained part. |
| 3 | **"This is Szyc et al. (UAI 2023) repeated in FL."** | Szyc already showed seed instability, stable accuracy, and feature-vs-logit asymmetry. A reviewer who knows it will say the phenomenon is not new. | Cite Szyc in the **first paragraph** and state the delta explicitly: FL adds a **client-partition** variance component, aggregation couples clients, and the **score ranking flips with α**. Add the FL-OOD reporting audit (§2) and the partition decomposition; those are absent from Szyc. Do not claim discovery of seed sensitivity. |
| 4 | **"No new method; an evaluation paper needs breadth and a protocol, not three seeds on one dataset."** | 3-zone journals still expect either a method or a comprehensive benchmark. | Commit to **2 backbones (WRN-40-2, ResNet-18) × 3 α (0.1/0.5/1.0) × 5 OOD sets (SVHN, C100, LSUN-C, iSUN, Texture) × 3–5 seeds**, release JSON/checkpoints, and pre-register the protocol (seed count, partition seeds, CI method). The protocol *is* the contribution. If breadth is impossible, target Applied Intelligence/NCA, not DMKD. |
| 5 | **"Your 20-round models are not converged; 100 rounds will stabilise AUROC."** | Partly true for the score model: the classifier saturates by round 30–50, but the DSM score field may not. A single 100r seed cannot answer it. | Report the round curve (accuracy plateau at ~50; AUROC not measured across rounds yet) and run **100r × 3 seeds at α=0.5**. If 100r stabilises the variance, narrow the claim to "at practical 20-round budgets" — still useful for edge FL, but weaker. If it does not, the claim is stronger. Do this before submission; do not assert either outcome now. |

**Bonus objection (prepare, not top-5):** "Your α=0.1 model is broken (ID acc 0.38–0.60), so the Energy inversion is meaningless." Answer: α=0.1 is explicitly a **boundary/failure case**, not the main setting; the main instability result is at α=0.5 where ID acc is 0.8455 ± 0.0011. The α=0.1 case is there to show that the failure boundary also destroys evaluation validity.

---

## 7. References

Verification tags as above. DOIs/URLs given where available. Items marked **[?]** must not be cited in the paper without a manual check.

1. **[V]** Yu, S., Hong, J., Wang, H., Wang, Z., Zhou, J. *Turning the Curse of Heterogeneity in Federated Learning into a Blessing for Out-of-Distribution Detection (FOSTER / FedOoD).* ICLR 2023. https://openreview.net/forum?id=mMNimwRb7Gr · https://iclr.cc/virtual/2023/poster/11554
2. **[V]** Liao, X., Liu, W., Zhou, P., Yu, F., Xu, J., Wang, J., Wang, W., Chen, C., Zheng, X. *FOOGD: Federated Collaboration for Both Out-of-distribution Generalization and Detection.* NeurIPS 2024. arXiv:2410.11397. https://arxiv.org/abs/2410.11397
3. **[V]** Huang, Z., Zhang, H., Tang, W., Yang, H. *FedSDWC: Federated Synergistic Dual-Representation Weak Causal Learning for OOD.* AAAI 2026, 40(26):22092–22100. DOI:10.1609/aaai.v40i26.39364 · arXiv:2511.09036
4. **[V]** Liao, X. et al. *FOCoOp: Enhancing Out-of-Distribution Robustness in Federated Prompt Learning for Vision-Language Models.* ICML 2025. arXiv:2506.16218
5. **[V]** Zhou, Y. et al. *BTFL: A Bayesian-based Test-Time Generalization Method for Internal and External Data Distributions in Federated Learning.* KDD 2025. arXiv:2503.06633
6. **[V]** Zhong, Z. et al. *Gains: Fine-grained Federated Domain Adaptation in Open Set.* NeurIPS 2025. arXiv:2510.15967
7. **[V]** Zhao, Y. et al. *FedCIGAR: A Personalized Reconstruction Approach for Federated Graph-level Anomaly Detection.* IJCAI 2026. arXiv:2605.09428
8. **[V]** Wagner, F. et al. *DIsoN: Decentralized Isolation Networks for Out-of-Distribution Detection in Medical Imaging.* NeurIPS 2025. arXiv:2506.09024 · DOI:10.52202/085713-5433
9. **[V]** Liu, H., Guo, C., Ren, Y., Guan, J., Zhou, S. *FedOpenMatch: Towards Semi-Supervised Federated Learning in Open-Set Environments.* ICLR 2026. https://proceedings.iclr.cc/paper_files/paper/2026/file/7c10e259c7e56fa218ee03d9ae7d728e-Paper-Conference.pdf
10. **[V, authors TBD]** *FedPD++: Enhanced Federated Open-Set Recognition with Parameter Disentanglement.* International Journal of Computer Vision 134:265, 2026. DOI:10.1007/s11263-026-02861-9. (Author list not extracted; check before citing.)
11. **[A]** Liang, L., Fu, X., Jia, L. *Unified OOD Detection and Generalization for Federated Learning with Data Heterogeneity (FedGSV).* ISPA 2025, pp. 1081–1088. DOI:10.1109/ISPA67752.2025.00148
12. **[A]** He, Y. et al. *Optimal Transport-Driven Federated Out-of-Distribution Detection in Heterogeneous Data (FOOD).* ICMR 2025, pp. 424–432. DOI:10.1145/3731715.3733410
13. **[A]** Jeong, G.-B. et al. *Out-of-Distribution Detection via Outlier Exposure in Federated Learning.* Neural Networks, 2025. DOI:10.1016/j.neunet.2025.107141
14. **[V]** Szyc, K., Walkowiak, T., Maciejewski, H. *Why Out-of-Distribution Detection Experiments Are Not Reliable — Subtle Experimental Details Muddle the OOD Detector Rankings.* UAI 2023, PMLR 216:2078–2088. https://proceedings.mlr.press/v216/szyc23a.html
15. **[V]** Knopov, D., Shvai, N. *Equivalence Testing and Run-Count Design for Stochastic Machine-Learning Experiments.* arXiv:2610.23700, Oct 2026. https://arxiv.org/abs/2610.23700
16. **[V]** Yang, J., Wang, P., Zou, D., Zhou, Z., Ding, K., Peng, W., Wang, H., Chen, G., Li, B., Sun, Y., Du, X., Zhou, K., Zhang, W., Hendrycks, D., Li, Y., Liu, Z. *OpenOOD: Benchmarking Generalized Out-of-Distribution Detection.* NeurIPS 2022 Datasets & Benchmarks. arXiv:2210.07242
17. **[V]** Zhang, J., Yang, J., Wang, P., Wang, H., Lin, Y., Zhang, H., Sun, Y., Du, X., Zhou, K., Zhang, W., Li, Y., Liu, Z., Chen, Y., Li, H. *OpenOOD v1.5: Enhanced Benchmark for Out-of-Distribution Detection.* Data-centric Machine Learning Research (DMLR), 2024. arXiv:2306.09301 · https://data.mlr.press/assets/pdf/v02-3.pdf
18. **[V]** Kirchheim, K., Gonschorek, T., Ortmeier, F. *Addressing Randomness in Evaluation Protocols for Out-of-Distribution Detection.* arXiv:2203.00382 (IJCAI 2021 AI4AN workshop). https://arxiv.org/abs/2203.00382
19. **[V]** Claros Olivares, C. C., Brockmeier, A. J. *A Systematic Analysis of Out-of-Distribution Detection Under Representation and Training Paradigm Shifts.* arXiv:2511.11934 (v4, Nov 2026). https://arxiv.org/abs/2511.11934
20. **[V]** Klamt, T., Nejdl, W., Tang, M. *Decomposing the Generalization Gap in PROTAC Activity Prediction: Variance Attribution and the Inter-Laboratory Ceiling.* arXiv:2605.11764, May 2026. https://arxiv.org/abs/2605.11764
21. **[A]** Chai, D., Wang, L., Chen, K., Yang, Q. *FedEval: A Holistic Evaluation Framework for Federated Learning.* arXiv:2011.09655, 2020. https://arxiv.org/abs/2011.09655
22. **[V]** Zhang, J. et al. *HtFLlib: A Comprehensive Heterogeneous Federated Learning Library and Benchmark.* KDD 2025. arXiv:2506.03954 (local: `KDD2025_HtFLlib.pdf`)
23. **[V]** Dadras, A., Yurtsever, A. *Paper-Faithful Federated Learning: Scientific Checks for Practitioner and Agent Development (FedBrew).* arXiv:2611.17129, Nov 2026. https://arxiv.org/abs/2611.17129
24. **[?]** *Flower Hub: A Reproducible Benchmarking Platform for Federated Learning in Simulation and Deployment.* arXiv:2608.25114, 2026. (Metadata from search snippet; not read.)
25. **[A]** Jimenez-Gutierrez, D. M., Hassanzadeh, M., Anagnostopoulos, A., Chatzigiannakis, I., Vitaletti, A. *A Thorough Assessment of the Non-IID Data Impact in Federated Learning.* Journal of Industrial Information Integration, Dec 2025. arXiv:2503.17070
26. **[?]** *Evaluating Federated Learning under Data Heterogeneity with Analysis of Failure Modes and Practical Mitigations.* Discover Artificial Intelligence, 2026. DOI:10.1007/s44163-026-02339-0. (Zone/venue from aggregator; std numbers from search snippet.)
27. **[?]** *FedOSS: Federated Open Set Recognition via Inter-Client Discrepancy and Collaboration.* Venue/year not verified. (Do not cite without checking.)
28. **[?]** Niwa, K., Sawada, H., Harada, N. *FedPM: Federated Learning Using Second-Order Optimization with Preconditioned Mixing of Local Parameters.* AAAI 2026. arXiv:2511.09100. (Only relevant to disambiguate "PMF"; not an OOD paper.)

**Internal sources (not references, but cite in the paper's data-availability statement):**
- `paper2_scale_curvature/results/seed_variance.json` — per-seed AUROC/FPR95/ID-acc for 3 seeds × 3 α × 9 scores.
- `paper2_scale_curvature/results/seed_variance.md` — human-readable summary and verdict.
- `paper2_scale_curvature/results/round_curve_a0.5_100r.md` — accuracy saturation by round 30–50.
- `paper2_scale_curvature/LIT_REVIEW.md` — earlier 70-paper taxonomy (now stale at 100).

---

## 8. Three sentences that can go into the paper now

1. *"Seed sensitivity of OOD detection is not a new observation: Szyc et al. (2023) showed that ten training seeds move feature-based AUROC by up to 50 points while closed-set accuracy stays within 0.3 points, and OpenOOD v1.5 (2024) reports three-run standard deviations for centralized detectors."*
2. *"What is missing is the federated case: the Dirichlet client partition is redrawn by the practitioner, not just the weight initialisation, and no FL-OOD paper separates the two; among the ten FL-OOD/open-set papers we audited, three report AUROC/AUC standard deviations and none justifies its seed count."*
3. *"At α=0.5 our ID accuracy is stable (0.8455 ± 0.0011) while feature-norm AUROC is 0.740 ± 0.164 across three partitions; at α=0.1 Energy AUROC takes values 0.302, 0.785 and 0.917, so a single-seed comparison of methods that differ by the 1–5 AUROC points typical of this literature is not evidence."*

---

## 9. Verification of FOOGD std semantics (2026-11-28, follow-up)

**Method.** Re-opened the local PDF `NeurIPS2024_FOOGD.pdf` (PyMuPDF text extraction), printed all 16 table captions, §5.1, Appendix D.1/D.2, and cross-checked the official code in `C:\tmp\FOOGD-main` (`main.py`, `config.py`, `src/data/data_partition/data_partition.py`). The PDF parses cleanly; no OCR was needed.

### 9.1 What the ± is over — the paper does not say

The captions of the two mean±std tables are **verbatim copies** of the captions of the no-± main tables:

> **Table 1:** "Main results of federated OOD detection and generalization on Cifar10. We report the ACC of brightness as IN-C ACC, the FPR95 and AUROC of LSUN-C as OUT performance."

> **Table 15:** "Main results of federated OOD detection and generalization on Cifar10. We report the ACC of brightness as IN-C ACC, the FPR95 and AUROC of LSUN-C as OUT performance."

Table 16 (CIFAR-100) repeats the same pattern. **Neither caption defines ±.** The only protocol sentence in the paper is in §5.1 and again verbatim in D.2:

> "We conduct all methods at their best and report the average results of three repetitions with different random seeds."

Mechanical checks on the extracted text:

| String | Hits in FOOGD PDF |
|---|---:|
| "standard deviation" | **0** |
| "std" | **0** |
| "deviation" | **0** |
| "random seed(s)" | 1 sentence (§5.1/D.2) |
| "repetition" | same sentence |

So the paper reports a mean with ± but **never labels the ± as a standard deviation**, and never gives an error-bar definition. This is itself a reporting defect worth one sentence in the paper.

### 9.2 Which variance component it cannot be

| Candidate | Ruled in/out | Evidence |
|---|---|---|
| **Over OOD datasets** | **Ruled out** | Tables 1/15 have exactly **one** OUT dataset (LSUN-C) per α. A ± over datasets needs ≥2 OOD sets per cell; the multi-OOD table (Table 5/12: iSUN, SVHN, LSUN-R, Texture) has **no ± at all**. |
| **Over clients** | **Not supported; almost certainly ruled out** | The text says the reported number is a client-size-weighted average, but it never says the ± is across clients. If it were, the same ± should appear in Tables 5/7 (multi-OOD, same client-weighted protocol) and Table 6 (PACS); it does not. The ± appears only in Tables 15/16, the two duplicates of the main tables. |
| **Over 5 test splits** | **Ruled out** | No split variation is mentioned; the text says "all clients use the same OOD test set for fair evaluation". The split experiment is a separate section (Table 4) with no ±. |
| **Over runs/seeds** | **The only supported reading** | The only run-level protocol stated is "three repetitions with different random seeds"; the ± appears only in the two tables that duplicate the main results. |

**Conclusion:** the ± is a **run-level dispersion over 3 repetitions with different random seeds**, almost certainly their std (conventional reading), but the paper never says "std". It is **not** over OOD datasets, clients, or test splits. The user's hypothetical "if it is over OOD datasets, it is a category error" does **not** apply.

### 9.3 Exact values (verbatim from Table 15/16)

CIFAR-10, **FedAvg+FOOGD** (the feature-norm / score-norm detector, Eq. 9; OUT = LSUN-C):

| α | ACC-IN | ACC-IN-C | FPR95 | **AUROC** |
|---|---:|---:|---:|---:|
| 0.1 | 75.09 ± 0.79 | 73.71 ± 0.93 | 35.32 ± 1.02 | **91.21 ± 0.78** |
| 0.5 | 88.36 ± 0.43 | 87.26 ± 0.86 | 17.78 ± 0.62 | **96.53 ± 0.18** |
| 5.0 | 88.90 ± 0.29 | 88.25 ± 0.12 | 12.02 ± 0.34 | **97.77 ± 0.41** |

CIFAR-10, **FedRoD+FOOGD**:

| α | ACC-IN | ACC-IN-C | FPR95 | AUROC |
|---|---:|---:|---:|---:|
| 0.1 | 93.51 ± 0.65 | 92.74 ± 0.46 | 32.99 ± 1.30 | 91.76 ± 0.26 |
| 0.5 | 90.46 ± 0.78 | 90.16 ± 0.51 | 25.51 ± 1.46 | 94.19 ± 0.78 |
| 5.0 | 89.44 ± 0.88 | 88.62 ± 0.37 | 18.91 ± 0.96 | 96.25 ± 0.22 |

CIFAR-100, **FedAvg+FOOGD** (Table 16):

| α | ACC-IN | ACC-IN-C | FPR95 | AUROC |
|---|---:|---:|---:|---:|
| 0.1 | 53.84 ± 0.83 | 51.69 ± 0.12 | 36.40 ± 1.11 | 91.41 ± 0.36 |
| 0.5 | 61.82 ± 0.20 | 59.91 ± 0.31 | 55.70 ± 0.78 | 86.42 ± 0.24 |
| 5.0 | 64.96 ± 0.51 | 64.18 ± 0.31 | 57.70 ± 0.87 | 84.03 ± 0.15 |

**Energy / MSP:** FOOGD's main tables do **not** report Energy or MSP. Table 10 ("Metric comparison FedRoD+FOOGD on Cifar10") does, but **without ±**: Energy AUROC 85.55 / 90.93 / 91.12 at α=0.1/0.5/5; MSP 80.95 / 86.49 / 86.64. Therefore there is **no FOOGD Energy/MSP variance** to compare with our Energy σ=1.4. Any claim that "FOOGD's Energy is stable" is unsupported by their paper.

**Coverage gap — no SVHN/CIFAR-100 ± either.** The AUROC± columns above are **LSUN-C only**. SVHN, iSUN, LSUN-R and Texture appear only in Table 5/12 at α=0.1, as **single numbers without ±** (FedAvg+FOOGD: SVHN 87.63, iSUN 91.22, LSUN-R 90.16, Texture 91.75). CIFAR-100 is used as an **ID** dataset in Table 2, not as an OOD set for CIFAR-10. So FOOGD provides **no SVHN or CIFAR-100 AUROC±** that could be compared with our 0.740 ± 0.164 (SVHN) or 0.680 ± 0.021 (C100).

### 9.4 Is the partition fixed across the 3 runs?

**The paper is silent.** The only partition sentence is:

> "To simulate the non-IID scenarios, we sample data by label in a Dirichlet distribution parameterized by non-IID degree [23], i.e., α, for K clients."

No seed, no "fixed", no "redrawn".

**The official code separates the two seeds** (verified):
- `config.py`: `--seed` (training) and `--dataset_seed` (default **21**, "seed to split dataset").
- `main.py` line 41: `set_seed(args.seed)`.
- `main.py` lines 69–71: `dirichlet_load_train(..., args.alpha, args.dataset_seed)`.
- `data_partition.py`: `create_dirichlet_distribution(..., seed)` → `np.random.default_rng(seed)`.

So changing `--seed` alone **does not** redraw the partition; one must also change `--dataset_seed`. Since the paper reports "different random seeds" and does not mention a partition seed sweep, the most probable protocol is **partition fixed at 21, training seed varied**. This is an inference from code, not a statement in the paper.

### 9.5 Is the "20–90× gap" real or a category error?

**Not a category error over OOD datasets** — the ± is run-level. But it is **not a like-for-like estimate either**. The two numbers differ in at least four ways:

| Dimension | FOOGD ± | Our 16.4 |
|---|---|---|
| Variance component | 3 runs, partition probably **fixed** | 3 **different partitions** (dataset_seed 21/22/23) + training seed |
| Training budget | converged (100r in the paper; "at their best") | 20r |
| AUROC regime | 91–98 (near ceiling) | 56–88 |
| Definition of ± | **undefined** (could be std or SE; if SE, their std is √3 larger) | sample std (ddof=1), defined |

Same-α dispersion ratios, if ± is a std: **α=0.1: 0.119/0.0078 ≈ 15×; α=0.5: 0.164/0.0018 ≈ 91×.** So "15–91×" is arithmetically right, but it compares **(partition + seed, 20r, low-AUROC)** against **(seed only, fixed partition, converged, high-AUROC)**. It is a **protocol/regime contrast**, not a measurement of "FOOGD's seed variance is 90× smaller".

**What to write instead (exact wording):**

> "FOOGD reports a run-to-run dispersion of ±0.18–0.78 AUROC for its score-norm detector, but does not define the ± and does not state whether the client partition was redrawn. Our 0.164 is measured across three different Dirichlet partitions. These are different variance components under different training budgets and AUROC regimes; they are not directly comparable. The fixed-partition vs redrawn-partition experiment is needed to attribute the difference."

**A caution that cuts against our own hypothesis:** Szyc et al.'s **seed-only** (fixed split) KNN σ is **14.89** — the same order as our 16.4. So the data do **not** yet show that "the partition dominates the seed"; the dominant factor could be the feature-space detector and the training regime. The fixed-vs-redrawn experiment is the only way to decide. This should be stated explicitly in the paper, not hidden.

### 9.6 What changes in the earlier sections

- §3.5: "~20–90×" → "~15–91×, but not a like-for-like variance ratio"; added the code evidence for a fixed partition.
- §2 table row 2: added "the ± is never defined (see §9)".
- §6 objection #2: reworded to say the ± is undefined and probably fixed-partition, so it is not the same variance component.
- The core conclusion (typical 1–5 point claims are inside the noise band for feature/curvature scores) is **unchanged**; it rests on our own 3-partition measurements, not on FOOGD's ±.

---

## 10. Does any FL-OOD paper redraw the client partition across runs?

**Short answer: none found.** The convention in the FL-OOD papers I checked is either to **fix** the partition (explicitly or by only varying the training seed) or to **leave it unstated**. No FL-OOD paper reports detector variance *over partitions*.

### 10.1 FL-OOD / open-set papers

| Paper | Runs stated | Partition protocol stated? | Redraws across runs? | Variance over partitions? |
|---|---|---|---|---|
| **FOOGD** (NeurIPS 2024) | 3 | **No** | **Probably no** — code has separate `--dataset_seed` (default 21); paper silent | No |
| **FOCoOp** (ICML 2025) | 3 | **No** | Unstated; likely fixed | No (no ± at all) |
| **Gains** (NeurIPS 2025) | 3 | **No** | Unstated; likely fixed | No (mean only) |
| **FedCIGAR** (IJCAI 2026) | 10 trials | **No** | Unstated; likely fixed | No (10 trials, but no partition statement) |
| **FedSDWC** (AAAI 2026) | none | **No** | Unstated | No |
| **DIsoN** (NeurIPS 2025) | 3 | **N/A** — decentralized sites, not a Dirichlet partition | N/A | No |
| **FedOpenMatch** (ICLR 2026) | 3 (seeds 0/10/100) | Only "data distribution is consistent across all methods" | **Unstated**; could be per-seed, but no code available ("待确认") | Reports mean±**SE** over 3 runs; cannot tell whether partitions vary |
| **FedPD++** (IJCV 2026) | none | **No** | Unstated | No |
| **FedGSV** (ISPA 2025) | unknown | unknown | unknown | unknown (full text not obtained) |
| **FOOD** (ICMR 2025) | unknown | unknown | unknown | unknown (full text not obtained) |
| **OE in FL** (Neural Networks 2025) | unknown | unknown | unknown | unknown (paywalled) |

### 10.2 FL papers outside OOD that make the convention explicit

These are useful because they show what the field actually does:

| Paper | Quote / protocol | Direction | Source |
|---|---|---|---|
| **FedDataset Simulation** (NeurIPS 2026 D&B, local `NeurIPS2026_FedDatasetSim.pdf`) | "Each configuration is run with three seeds on the **same partitions**." | **Fixed** | **[V]** local PDF |
| **Gaussian-Head OFL Family** (ICLR 2026, local `ICLR2026_GaussianHeadOFL.pdf`) | "All experiments use **fixed seeds, identical client splits**, the same pretrained initialization… fully deterministic." | **Fixed** | **[V]** local PDF |
| **Dual asymmetric momentum** (Scientific Reports 2026) | "For each seed, we **fix and reuse the Dirichlet client partition**, local validation split…" | **Fixed** | **[A]** article page |
| **Different Corruptions, Different Signals** (FLTA 2026, arXiv 2609.31454) | "the seed **fixes the client-partition draw**, model initialisation, and corruption assignment" | **Redraws** (not OOD detection) | **[A]** arXiv abstract/HTML |
| **Projection-Based FL** (arXiv 2610.33712) | "10 seeds that each **redraw the split and the initialization**" | **Redraws** (not OOD detection) | **[A]** arXiv HTML |
| **DROD** (arXiv 2610.25220) | Dirichlet(0.5) "**redrawn fresh for every task**" | Redraws per task (federated continual learning) | **[A]** arXiv PDF snippet |
| **Federated IDS evaluation protocol** (IJSET 2026, Pattnaik & Sidhi) | 30 seeds for the **partition statistics** (±1 std in Fig. 3); "contains **no detection results**"; 5 seeds for detection with Wilcoxon | Partition variance reported, **but not for AUROC** | **[V]** downloaded PDF |

### 10.3 Conclusion

- **No FL-OOD paper explicitly redraws the Dirichlet partition across runs.** The modal practice is to fix it (often by varying only the training seed), and most papers do not say.
- **No FL-OOD paper reports AUROC variance over partitions.** The closest is the IJSET federated-IDS protocol, which reports ±1 std over 30 partitions for *heterogeneity metrics only*, explicitly without detection results.
- **Why redrawing should matter at small α (our own partition audit).** In `results/client_distribution_by_alpha.md`, the seed-21 α=0.1 partition is already extreme: client 0 is 91.8% class 2, client 7 is 82.5% class 9, max pairwise TV = 0.999, mean client entropy = 0.91 nats — versus 1.78 nats and max TV 0.918 at α=0.5. Redrawing the partition at α=0.1 changes *which classes dominate which clients*, not just sample counts. This is a plausible mechanism for the score-ranking instability, but it is a hypothesis; the fixed-vs-redrawn experiment is the test.
- Therefore our fixed-vs-redrawn experiment would be, to our knowledge, the **first** FL-OOD partition-variance decomposition. That is a genuine, defensible novelty — but it must be run, not asserted.

---

## 11. Exact Szyc et al. setting

**Citation.** Kamil Szyc, Tomasz Walkowiak, Henryk Maciejewski. "Why Out-of-Distribution detection experiments are not reliable — subtle experimental details muddle the OOD detector rankings." *Proceedings of the 39th Conference on Uncertainty in Artificial Intelligence (UAI 2023)*, PMLR 216:2078–2088. https://proceedings.mlr.press/v216/szyc23a.html

**What varies.** Table 3 varies **only the training seed**, not the data split: "We trained models with ten different initial seeds. There are no other differences between the models." The caption says "ten times on the same close set tasks … but with different seeds of random number generators." So it is 10 training runs, fixed train/test split, fixed OOD set, same architecture — seed-only variance (weight init, data order, augmentation randomness).

**Setup.** Two architectures: ResNet on CIFAR-10 (closed-set ACC **92.73 ± 0.27**) and MobileNet on CIFAR-100 (closed-set ACC **74.75 ± 0.31**). Four ID/OOD tasks: CIFAR-10 vs SVHN, CIFAR-10 vs CIFAR-100, CIFAR-100 vs SVHN, CIFAR-100 vs CIFAR-10. Seven detectors: KNN, Mahalanobis (Mah), MaxLogit (ML), MSP, LOF-cosine (LOFC), LOF-euclidean (LOFE), FreeEnergy (FE). A separate BERT/AG-News experiment uses 8 seeds.

**The headline numbers (Table 3, AUC in %):**

| Task | Detector | Mean ± SD | Δ (max−min) | Rank range (0=best) |
|---|---|---:|---:|---|
| ResNet, CIFAR-10 vs SVHN | **KNN** | **76.84 ± 14.89** | **50.02** | 3.50 ± 2.01, range 0–6 |
| ResNet, CIFAR-10 vs SVHN | Mah | 78.30 ± 6.29 | 23.01 | 4.60 ± 0.80, range 3–6 |
| ResNet, CIFAR-10 vs SVHN | MSP | 85.77 ± 1.09 | 3.28 | 0.70 ± 0.90, range 0–2 |
| ResNet, CIFAR-10 vs CIFAR-100 | Mah | 63.94 ± **6.84** | **21.53** | 4.00 ± 0.77, range 3–5 |
| MobileNet, CIFAR-100 vs SVHN | KNN | 65.20 ± 7.63 | 23.03 | 5.60 ± 0.92, range 3–6 |
| BERT/AG-News (8 seeds) | MSP | 71.06 ± **11.79** | **35.68** | 3.75 ± 2.11, range 0–6 |

**Precision notes.**

- 14.89 is the **KNN** row for **ResNet / CIFAR-10 vs SVHN**, and 50.02 is its max−min range. It is **not** a generic "OOD std"; it is the worst cell in the table.
- 6.84 is the **Mahalanobis** row for **ResNet / CIFAR-10 vs CIFAR-100**, range 21.53. In the CIFAR-10 vs SVHN task, Mah is 78.30 ± 6.29.
- Closed-set accuracy std is **0.27** (ResNet/CIFAR-10) and **0.31** (MobileNet/CIFAR-100) — hence "≈0.3 p.p.".
- The paper separately varies the **train/test split** (§3.7) and the **OOD subset** (§3.6, Table 4); those are **different experiments**. Do not attribute the 14.89 to split variation.
- The correct comparison to our 16.4 is therefore: **Szyc's fixed-split, seed-only feature-space σ (14.89) is the same order as our 3-partition feature-norm σ (16.4).** This is evidence that feature-space detectors are intrinsically unstable, and a caution against claiming that the FL partition is the dominant cause before the fixed-vs-redrawn experiment is run.

---

*End of report. All unverified items are tagged; do not promote a **[?]** or **[A]** item to a factual claim without reading the source. §9–11 were added on 2026-11-28 after a follow-up verification of the FOOGD PDF and code.*
