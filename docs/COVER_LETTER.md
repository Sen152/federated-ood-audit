# Cover letter

2 December 2026

The Editor-in-Chief
*Applied Intelligence*
Springer

**Re: submission of "What Can a Federated OOD Result Tell You? A Reproducibility Audit of Out-of-Distribution Detection under Label Heterogeneity"**

Dear Editor,

I submit the above manuscript for consideration as an Original Paper in *Applied Intelligence*. It is an empirical evaluation study, not a new detector: it asks which of the numbers that a federated out-of-distribution (OOD) comparison table reports would survive a rerun, and it converts the answer into a reporting protocol.

**What the paper is.** Federated learning (FL) papers on OOD detection compare detectors by one to five AUROC points, usually from a single run. I train federated CIFAR-10 classifiers under Dirichlet label skew on WideResNet-40-2 and ResNet-18, score nine detectors on far-OOD SVHN and near-OOD CIFAR-100, and repeat everything across three independently drawn client partitions. The classifier is reproducible (identification accuracy 0.8455 ± 0.0011 at α = 0.5); the detection metrics are not, and the failure is organised: far-OOD geometry σ reaches 0.169 and 0.092 against 0.014 and 0.008 for logit scores, while near-OOD compresses both families. The paper then tests the obvious federated explanation and rejects it — fixing the partition still leaves σ = 0.1398 — locates the variance upstream in the feature representation using detectors that never touch the learned score head, and turns the measurement into a seven-item reporting protocol with a seed price: 397–1120 seeds for a 0.02 AUROC difference in the far-geometry cell, against 9 for Energy. An audit of ten FL-OOD and open-set papers shows that three attach a run-level dispersion to an AUROC or AUC, six main tables are single numbers, and none justifies its run count.

**Why it fits this journal.** *Applied Intelligence* publishes empirical and evaluation work alongside method papers, including rigorous evaluations whose contribution is a systematic measurement rather than a new model. This paper is of that kind, and its result is directly usable: it tells a reader which cell of a federated OOD table is measurable, which unit the dispersion is over, and how many runs a claim would need. That should interest both readers who build federated systems and readers who review comparisons of intelligent methods.

**What the paper does not claim.** It does not claim to discover seed sensitivity of OOD evaluation (Szyc et al., 2023, centralised setting). It does not claim that federated training makes OOD detection worse, only that its far-OOD measurement is not reproducible at practical seed counts, nor a global result, since the near-OOD cell is reproducible. It does not claim a fix: the post-hoc normalisation tested is a partial, shrinkage-sensitive reduction for one score family. It does not claim that representation drift is OOD-localised, and it records the withdrawal of an earlier sentence to that effect rather than leaving it for a reviewer to find. The partition decomposition is a one-backbone result, and the remaining ResNet-18 gaps are stated explicitly in Section 6.

**Authorship and declarations.** I am the sole author. The manuscript is not under consideration elsewhere and has not been published previously. No specific grant from any funding agency supported the work. I declare no competing interests. The study uses public image benchmarks only and involves no human participants, so ethics approval and consent are not applicable. ORCID: 0009-0000-6402-7534.

**Data and code.** CIFAR-10, CIFAR-100 and SVHN are public. The realised Dirichlet partitions, every per-seed result JSON, the analysis scripts and the table/figure generators are released at https://github.com/Sen152/federated-ood-audit, so that every number in the paper can be recomputed from the archive. The supplementary tables are supplied as Online Resource 1.

**Generative AI.** Assistance from OpenCode with the DeepSeek V4.1 Flash model (code implementation, experiment scripting, statistical computation, and language editing) is declared in the Statements and Declarations and documented in Section 3.6, as the journal's policy requires. I verified every reported number against the stored result artefacts and take full responsibility for the content.

**Suggested reviewers.** Reviewers with expertise in (i) evaluation methodology and reproducibility, including variance components and statistical power; (ii) federated learning under label heterogeneity; (iii) OOD detection benchmarks and score families; and (iv) empirical auditing of reporting practice. One OOD-benchmark reviewer, one FL reviewer and one statistician familiar with minimum-detectable-effect design would cover the paper's span. I can supply names with institutional addresses in the submission system if the journal wishes.

Thank you for considering the manuscript.

Yours sincerely,

Zhong Yusen
Institute of Digital Technology and Applications
Guangzhou Huashang College, Guangzhou, China
1035427530@qq.com
ORCID 0009-0000-6402-7534
