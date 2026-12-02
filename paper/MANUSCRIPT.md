# What Can a Federated OOD Result Tell You? A Reproducibility Audit of Out-of-Distribution Detection under Label Heterogeneity

**Running title:** Federated OOD reproducibility audit

**Author:** Zhong Yusen

**Affiliation:** Institute of Digital Technology and Applications, Guangzhou Huashang College, Guangzhou, China

**Email:** 1035427530@qq.com

**ORCID:** 0009-0000-6402-7534

## Abstract

Federated learning (FL) papers on out-of-distribution (OOD) detection routinely rank detectors by one to five AUROC points, usually from a single run. We ask which federated OOD numbers survive a rerun. Holding the pipeline fixed, we train federated CIFAR-10 classifiers under Dirichlet label skew on WideResNet-40-2 and ResNet-18, redraw the client partition across three independent draws, and evaluate a panel of geometry and logit scores on far-OOD SVHN and near-OOD CIFAR-100. The classifier is reproducible; the detectors built on it are not. Geometry-based scores, which read the score field or the feature geometry, move across seeds by an order of magnitude more than logit scores, and the separation is nearly identical on both backbones; near-OOD compresses both families. The spread is not test-set noise, not an artefact of the training budget, and not primarily the client partition: fixing the partition on the backbone we could decompose leaves a spread of the same order, and detectors that never touch the learned score head already inherit it. What does not replicate is how the drift divides between identification and OOD features, and we withdraw the claim that rested on that division. We close with a reporting protocol that lets a reader price a federated OOD claim against the seeds behind it.

**Keywords:** federated learning; out-of-distribution detection; reproducibility; evaluation protocol; representation drift; label heterogeneity

## Statements and Declarations

**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Competing interests.** The author declares no competing interests.

**Ethics approval.** Not applicable. The study uses public image benchmarks and involves no human participants or human data.

**Consent to participate / for publication.** Not applicable.

**Data availability.** CIFAR-10, CIFAR-100 and SVHN are public datasets. The realised Dirichlet client partitions for α ∈ {5.0, 1.0, 0.5, 0.3, 0.2, 0.1} (dataset seeds 21–25), the per-seed result JSONs, and the analysis scripts are released with the code so that every number in the tables can be recomputed.

**Code availability.** The evaluation harness, the per-seed scoring scripts, the table-generation scripts, and the `MLPScore(in_dim)` adaptation described in Section 3.6 are released at `https://github.com/Sen152/federated-ood-audit`, together with every per-seed result JSON and the code that regenerates each table and figure. The earlier FOOGD pipeline is hosted at `https://github.com/Sen152/fl_combined_skew_code`.

**Author contributions.** The author is the sole contributor and performed all of the following: conceptualisation; methodology; software; validation; formal analysis; investigation; data curation; writing – original draft; writing – review and editing; visualisation; project administration.

**Use of generative AI.** During the preparation of this work, the author used OpenCode with the DeepSeek V4.1 Flash model to assist with code implementation, experiment scripting, statistical computation, and language editing. The author reviewed and verified all reported numbers against the stored result artefacts, and takes full responsibility for the content of the publication.

**Supplementary material.** Two electronic supplementary files accompany the paper.

- **Online Resource 1** (`ESM_1.pdf`). Full per-seed tables: AUROC and FPR95 for every score, OOD set and heterogeneity level; three-seed σ with χ² intervals; minimum detectable differences and the seeds needed for a 0.02 AUROC difference; realised client-partition statistics for α ∈ {5.0, 1.0, 0.5, 0.3, 0.2, 0.1}; training-budget trajectories; and the ResNet-18 secondary statistics. 21 tables.
- **Online Resource 2** (`ESM_2.zip`). The data files behind those tables, with checksums and the generator script that rebuilds them.

# 1. Introduction

Federated learning (FL) papers on out-of-distribution (OOD) detection usually close with a comparison table in which a proposed detector beats three or four baselines by one to a few AUROC points. Each cell of that table is normally produced by a single training run. We audited ten FL-OOD and open-set papers published between 2023 and 2026: three attach a run-level dispersion to an AUROC or AUC, one of them with a statistic the paper never defines; six present their main comparison table as single numbers; none states why its number of runs is adequate for the gap it claims. The gaps those tables advertise, measured against the strongest baseline in the same table, range from 1.4 to 5.0 AUROC points, with a median of 3.4. A reader of such a table therefore cannot tell whether a three-point gap is a property of the detector or a property of the run.

The question this paper asks is deliberately narrow: which federated OOD numbers survive a rerun? In a centralised OOD experiment the random draw behind a reported number is the training run: weight initialisation, data order, augmentation noise. Federated training adds a second draw that the practitioner controls and usually does not report: the client partition. Redrawing a Dirichlet partition changes which classes each client holds, how many samples it holds, and therefore what the server aggregates. A federated OOD table is a statement about one point in the product of these two draws, and the audit below finds no measurement of how far that point generalises. No FL-OOD paper we located separates client-partition from training-seed variance, and none reports how the seed spread varies across OOD distance and score family; this study does both.

We answer with a controlled rerun study rather than a new detector. We train federated CIFAR-10 classifiers under Dirichlet label skew on two backbones, WideResNet-40-2 and ResNet-18, for 20 communication rounds, and we evaluate nine OOD scores on far-OOD SVHN and near-OOD CIFAR-100 across three independently drawn client partitions. The classifier is reproducible. At α = 0.5 on WideResNet-40-2, identification accuracy is 0.8455 ± 0.0011 across the three partitions, and on ResNet-18 it lies between 0.7716 and 0.7780. The detection metrics are not. On SVHN, the feature-norm score has AUROC 0.740 ± 0.164 and Energy has 0.929 ± 0.014; on ResNet-18 the corresponding values are 0.555 ± 0.075 and 0.830 ± 0.003. The ratio of the largest geometry standard deviation to the largest logit standard deviation is 11.7× on WideResNet and 12.2× on ResNet-18, nearly the same separation on two different architectures. Near-OOD CIFAR-100 compresses both families (σ ≤ 0.026 and σ ≤ 0.032 respectively). The instability is not a ranking curiosity: at α = 0.2 on SVHN, 47.2% of the 36 score pairs change order across the three seeds on WideResNet-40-2. Nor is it test-set noise: bootstrap sampling error over the test set is 2.7–86× smaller than the seed spread on WideResNet-40-2 (sampling σ 0.0023–0.0050 against seed σ 0.0105–0.3236).

The variance is not manufactured by the detector head. Feature-norm and Mahalanobis scores, computed from identification features alone and never touching the learned score network, already vary by σ 0.073–0.147 on ResNet-18 and 0.103–0.145 on WideResNet-40-2, against a representation-sampling σ of 0.008–0.013 measured on WideResNet-40-2. The score head inherits a drift that is already present in the penultimate representation. How that drift divides between identification and OOD representations, however, depends on the backbone: linear CKA between seeds is 0.889 on identification features and 0.636 on OOD features for WideResNet-40-2 (a gap of +0.253), but 0.784 and 0.798 for ResNet-18 (a gap of −0.014). We therefore claim the location of the drift, not its localisation.

The paper makes five contributions.

**C1. A 2 × 2 measurability map that replicates across two backbones.** Whether a federated OOD number is measurable at three seeds depends jointly on OOD distance and score family, not on the method name. Far-OOD geometry reaches σ = 0.169 (WideResNet) and 0.092 (ResNet); far-OOD logit scores stay at 0.014 and 0.008; near-OOD compresses both families to σ ≤ 0.032. The geometry-to-logit ratio is 11.7× and 12.2×.

**C2. The spread is training-driven and far-OOD-specific.** On WideResNet, bootstrap sampling error is 2.7–86× below the three-seed spread. A variance decomposition over three α values gives ICC 0.069–0.369 for the key scores on SVHN, so α explains less variance than the seed, against 0.899–0.961 on CIFAR-100 for Energy, feature norm and z-sum κ. The non-reproducibility is a property of the far-OOD cell, not of federated OOD detection as a whole.

**C3. A negative result about the obvious FL explanation.** The client partition is not the dominant variance source. On WideResNet-40-2, fixing the partition and varying only the training seed leaves a maximum σ of 0.1398, against 0.1689 when the partition is redrawn; identification accuracy is 0.8441 ± 0.0028 and 0.8455 ± 0.0011 in the two groups. Partition variance accounts for 69–82% of the redrawn variance for feature norm and the ratio score, but 0% for Energy and MSP. The federated factor is real but secondary, and score-specific.

**C4. The instability is representational, not in the score head.** Representation-only detectors that never see the learned score network are unstable on both backbones (σ 0.073–0.147 across the two), well above their own sampling error. The score head inherits this instability rather than creating it. The distribution of the drift between identification and OOD features is architecture-dependent, so we claim location, not localisation.

**C5. A reporting audit and a priced protocol.** The current literature cannot expose this variance: 3/10 audited papers report a run-level ± for AUROC or AUC, 6/10 main tables are single-number, and 0/10 justify their run count. The protocol we propose has a measurable price: detecting a 0.02 AUROC difference needs 397–1120 seeds for far-OOD geometry at α = 0.5, but 9 seeds for Energy.

**What we do not claim.** (i) We do not claim to discover seed sensitivity of OOD evaluation; that is Szyc et al. [1] in the centralised setting. (ii) We do not claim that federated training makes OOD detection worse; we claim that its measurement is not reproducible at practical seed counts on far-OOD. (iii) We do not claim a global result: near-OOD CIFAR-100 is reproducible, and every claim is conditional on its cell of the map. (iv) We do not claim a fix; post-hoc normalisation gives a partial, shrinkage-sensitive reduction for class-conditional Mahalanobis only. (v) We do not claim causality from representation similarity to AUROC; the pair-level correlation we observe is descriptive, with ten pairs from five shared models. (vi) We do not claim that representation drift is OOD-localised: the WideResNet pattern (CKA 0.889 identification vs. 0.636 OOD) does not appear on ResNet-18 (0.784 vs. 0.798). (vii) We do not claim that detection is "decided where the models disagree"; that sentence followed from the WideResNet CKA gap and is withdrawn after the ResNet-18 check. We report the withdrawal rather than let a reviewer find it.

Section 2 reviews federated OOD methods and prior evidence on evaluation variance; Section 3 fixes the data, models, scores, seed protocol and statistics. Section 4 reports the audit, the map, the partition result and the representation analysis; Section 5 draws out how to read a federated OOD table, Section 6 states the threats, and Section 7 concludes.

# 2. Related work

## 2.1 Federated OOD and open-set detection

FOSTER (FedOoD) turns client heterogeneity into synthetic external-class outliers and advertises gains of 2.49, 2.88 and 1.42 AUROC points, with no run count and no dispersion in its main table [2]. FOOGD trains a feature-space denoising score model alongside the classifier and detects OOD inputs by the norm of the score; it is the base of our pipeline [3]. It reports three repetitions with "different random seeds" and an undefined ± that appears only in an appendix duplicate. The official code separates `--seed` from `--dataset_seed` (default 21), so a repetition that changes only the training seed does not redraw the partition. FedSDWC advertises +3.04 and +8.11 "performance" points without naming the metric or reporting a ± [4]. FOCoOp evaluates the MCM score in federated prompt learning, averages three seeds, and reports no dispersion [5].

Three papers share this culture. DIsoN detects OOD in decentralised medical imaging with three seeds and reports mean ± standard deviation, with AUROC standard deviations of 0.4–6.5 points [6]. FedOpenMatch addresses open-set semi-supervised FL with three seeds, reports mean ± standard error, and measures open-set accuracy, not AUROC [7]. FedPD++ reports an open-set AUC with an unidentified ± unit and states no seed count [8]. BTFL reports its ± over five IND/EXD test sets rather than seeds [9]. In our library, FedCIGAR reports ten trials and AUC standard deviations of 0.12–4.56 points but studies graph-level anomaly detection [10]; Gains evaluates open-set adaptation with accuracy only [11]; and FedDeconfounding's ±4.6 refers to client models, not seeds [12].

These papers are our object of study, not competitors: each proposes a detector and reports one comparison table.

## 2.2 Reproducibility of OOD evaluation

That OOD metrics are seed-sensitive is documented, in the centralised setting, by Szyc et al. [1]. They train CIFAR-10 ResNets with ten seeds on a fixed split and report closed-set accuracy of 92.73 ± 0.27 but KNN AUROC [13] of 76.84 ± 14.89 with a 50.02-point range on CIFAR-10 versus SVHN; rankings move too. Their recommendation of multiple runs and confidence intervals is the starting point of this paper, and their seed-only feature-space spread (14.89) is the same order as our three-partition feature-norm spread (16.4), one reason we do not attribute our magnitude to federation alone.

The phenomenon is not specific to OOD detection. Reimers and Gurevych [14] show that reporting score distributions changes sequence-tagging rankings; Melis et al. [15] find that tuning and evaluation choices, rather than architecture, account for most reported language-modelling gains; Lucic et al. [16] find most GAN variants statistically indistinguishable; Henderson et al. [17] show deep-RL results moving across seeds; Bouthillier et al. [18] show that data sampling, initialisation and hyperparameters each contribute variance; and Picard [19] scans up to $10^4$ seeds on CIFAR-10 and finds outliers easy to draw.

Knopov and Shvai [20] supply the statistical machinery: a two-level seed-by-item variance model for AUROC, TOST equivalence tests and a closed-form run-count formula, showing that two or three runs cannot certify equivalence and that a 0.01 AUROC difference at 80% power needs about twelve runs even under exact equality. We apply their formula per cell.

Generalised OOD detection now has a standard taxonomy and survey [21], and two benchmarks set convention. OpenOOD standardised the codebase [22], and OpenOOD v1.5 runs three independent training runs and reports mean ± standard deviation; on CIFAR-10/100 with ResNet-18 the reported AUROC standard deviations are typically 0.03–0.41 on the benchmark's reported scale, while ImageNet-1K remains single-run [23]. On our measurements it is sufficient for logit scores, not for federated partitions, feature-norm or curvature scores, or the small-α regime.

Three strands matter for interpretation. Kirchheim et al. [24] show that open-set simulation protocols average over at most five random ID/OOD splits; the randomness there is in the split, not the training seed. Claros Olivares and Brockmeier [25] rank confidence scores with Friedman and Conover tests and tie detector families to representation geometry, the closest prior to our representation account, but not a variance study. Klamt et al. [26] report that a rank-1 configuration selected on one seed regressed by 0.161 AUROC under multi-seed validation in a biochemical task; it is close to our 0.164 by coincidence, in another domain, and we use it only as an external magnitude check.

## 2.3 Heterogeneity and evaluation practice in federated learning

Federated averaging [27] is the reference aggregation rule here, and FedProx [28] the standard heterogeneity-aware variant; neither changes the evaluation unit. The Dirichlet partition below follows the protocol of Hsu et al. [29].

Dirichlet sampling is the default way to simulate label skew: client $k$ receives $p_k \sim \mathrm{Dir}(\alpha \mathbf{1})$ over the ten CIFAR-10 classes, and α is reported as if it described the difficulty of the partition, which it does not. We measure it instead (Section 3.1, Table 1): α alone hides both the level of heterogeneity and the size of the step between neighbouring values.

Partition-level variance has been argued for accuracy. Jimenez-Gutierrez et al. [30] run five and ten distinct partitions for statistically valid comparisons, with accuracy rather than AUROC as the unit. In practice the field removes the draw rather than measuring it: FedDataset Simulation runs each configuration with three seeds on the same partitions [31], and the Gaussian-head family uses fixed seeds and identical client splits [32]. Fixing the partition is a reasonable control, but the ± then contains only weight initialisation and data order, as the fixed-partition comparison below shows.

Evaluation frameworks do not reach this question. FedEval organises FL evaluation along accuracy, communication, time, privacy and robustness, with no OOD task and no variance decomposition [33]; HtFLlib is a heterogeneous-FL library with no detection task [34]; and FedBrew, the closest reproducibility work, checks configuration, partition disjointness, aggregation rules and run records, but not statistical power or the unit of a reported ± [35].

## 2.4 The gap

Three statements summarise what is missing. First, no FL-OOD paper we located separates client-partition from training-seed variance; the closest found reports ±1 SD over thirty Dirichlet draws, but for heterogeneity statistics and IoT intrusion-detection scores rather than OOD AUROC [36]. Second, no FL-OOD paper reports AUROC variance over partitions; where a ± exists it is over runs with an unstated partition protocol, over test sets, or over clients. Third, no paper audits its own reporting practice or prices the number of runs its claim requires.

This paper fills those holes for one dataset pair and two backbones. It separates the partition from the seed and finds the partition secondary, and it maps which far/near × geometry/logit cells are measurable at three seeds. It then locates the variance upstream of the detector in the feature representation, while reporting that the identification/OOD split is architecture-dependent. It converts the measurement into a reporting protocol with an explicit seed price.

# 3. Experimental Setup

The protocol is small: one identification dataset, two OOD sets, two backbones, a few partitions; everything that could differ between two numbers is named.

## 3.1 Data, augmentation and client partitions

CIFAR-10 (50,000 training and 10,000 test images) is preprocessed with Fourier augmentation following FOOGD's protocol (`cifar10_fourier_aug`). Ten clients receive $p_k \sim \mathrm{Dir}(\alpha \mathbf{1}_{10})$ over the ten classes, with $\alpha \in \{5.0, 1.0, 0.5, 0.3, 0.2, 0.1\}$; the reference draw uses partition seed 21 and the redrawn groups use 22 and 23. Table 1 reports the partition instead of assuming α describes it: entropy in nats, KL to uniform, and total variation between clients.

**Table 1. What α actually produces** (CIFAR-10 training split, 10 clients, partition seed 21).

| α | mean client entropy (nats) | mean KL to uniform | mean pairwise TV | max pairwise TV | client size range |
|---:|---:|---:|---:|---:|---|
| 5.0 | 2.2321 | 0.0705 | 0.2188 | 0.3241 | 4218–6006 |
| 1.0 | 1.9352 | 0.3673 | 0.4983 | 0.7372 | 3568–6149 |
| 0.5 | 1.7763 | 0.5262 | 0.5789 | 0.9175 | 1815–7661 |
| 0.3 | 1.4753 | 0.8273 | 0.6900 | 0.9134 | 2407–13740 |
| 0.2 | 1.4262 | 0.8764 | 0.7042 | 0.9308 | 1337–12912 |
| 0.1 | 0.9131 | 1.3895 | 0.8701 | 0.9988 | 2330–9018 |

The 0.2→0.1 step is a threshold: entropy falls 0.5131 nats, mean TV rises 0.1658, max TV reaches 0.999, and one client holds 91.8% class 2 while another holds 82.5% class 9. Coarse statistics do not explain every step: 0.3→0.2 changes entropy by −0.0491, yet accuracy falls 0.8217→0.7104. We treat α = 0.1 as a boundary case.

Clean accuracy on WideResNet-40-2 with the reference partition and training seed 0 is 0.8641, 0.8582, 0.8464, 0.8217, 0.7104 and 0.3844 at the six α values; the three-seed means at α = 0.5, 0.2 and 0.1 are 0.8455 ± 0.0011, 0.6919 ± 0.0375 and 0.5088 ± 0.1122 respectively, so the single-run values at the two smallest α understate the seed spread. ResNet-18 runs at α = 0.5 only, at 0.7780, 0.7716 and 0.7775. The backbones are not accuracy-matched (0.772–0.778 against 0.844–0.846), so we compare variance structure, never AUROC level.

## 3.2 Models and optimisation

The main backbone is WideResNet-40-2 (128-d penultimate layer); the generality check uses ResNet-18 (512-d). Training follows FOOGD: cross-entropy plus a feature-space denoising score model with $\lambda_1=0.05$ and $\lambda_2=0.5$. The score model is trained by denoising score matching [37], an instance of the score-matching objective introduced by Hyvärinen [38]. SGD uses learning rate 0.1, momentum 0.9 and weight decay $5\times10^{-4}$; 5 local epochs per round at batch size 128, for 20 communication rounds, with the same recipe throughout. Two longer schedules serve only the budget check: WideResNet seeds 3/4 at 60 rounds (partitions 24/25) and seed 0 at 100 rounds (partition 21); they are not part of the three-seed estimate (Section 4.5).

## 3.3 OOD sets and the nine scores

SVHN is far-OOD (26,032 test images) and CIFAR-100 near-OOD (10,000). AUROC and FPR95 use 5,000 held-out CIFAR-10 images against the full OOD set; the other 5,000 fit calibration only (z-scores, KDE bandwidth, curvature sign). Section 4.7 uses 1,000 fixed identification images (100 per class) and 1,000 SVHN images, with identical indices.

Table 2 defines the nine scores: seven from the score field $s(z)$ and its Jacobian $J=\partial s/\partial z$ at the penultimate feature, two from logits $f(x)$. Since $s(z)\approx\nabla_z\log p(z)$, $\mathrm{tr}(J)<0$ on identification data and $\kappa=-\mathrm{tr}(J)$.

The score definitions are standard. MSP is the negative maximum softmax probability of Hendrycks and Gimpel [39]; Energy is the free-energy score of Liu et al. [40]; the Mahalanobis probes of Section 4.7 follow Lee et al. [41]; and ReAct-style clipping [42] is the rectified variant we do not adopt. The norm, trace and ratio scores in Table 2 are FOOGD's [3].

**Table 2. The nine OOD scores.**

| score | family | definition | orientation |
|---|---|---|---|
| $\lVert s(z)\rVert$ | geometry | L2 norm of the score field; FOOGD’s detector | higher = OOD |
| $\mathrm{tr}(J)$ | geometry | trace of the score Jacobian | raw; higher = ID here |
| $\sum_i s_i(z)$ | geometry | sum of the score components | raw |
| z-sum (raw) | geometry | $z(\lVert s\rVert^2)+z(\mathrm{tr}\,J)$, z-scores from the ID calibration half | higher = OOD |
| z-sum κ | geometry | $z(\lVert s\rVert^2)+z(\kappa)$ | higher = OOD |
| $T$ | geometry | $\lVert s\rVert^2/\max(-\mathrm{tr}\,J,\varepsilon)$, $\varepsilon=10^{-6}$ | higher = OOD |
| $T$+KDE | geometry | $-\log\hat h(T)$, one-dimensional Gaussian KDE on ID $T$, bandwidth by 5-fold CV | higher = OOD |
| Energy | logit | $-\log\sum_c\exp(f_c(x))$ | higher = OOD |
| MSP | logit | $-\max_c\mathrm{softmax}(f(x))_c$ | higher = OOD |

$\mathrm{tr}(J)$ and the raw sum keep their natural sign, which can change with α, and may fall below 0.5. We apply $\max(\mathrm{AUROC},1-\mathrm{AUROC})$ only where σ is the object (the 2 × 2 map and the representation probes), not elsewhere, since the maximum would hide an inversion such as α = 0.1. Four Section 4.7 probes are excluded from the ranking: feature norm $\lVert z\rVert$ (lower on OOD, oriented by $1-\mathrm{AUROC}$) and global, class-minimum and class-predicted Mahalanobis distances on identification features with pooled covariance plus $10^{-3}I$; none touches the score network, so they are evidence about the representation, not the detector.

## 3.4 Seed protocol

Table 3 lists the run groups. **Redrawn** pairs training seed $s$ with partition seed $21+s$, so initialisation and the Dirichlet draw change together. That is what a lab does when it reruns "with a different seed"; it carries every mean ± SD in Section 4. **Fixed** holds partition 21 while the training seed varies, so only initialisation, data order and mini-batch sampling change; it prices the partition at α = 0.5. **Trajectory** is a budget control, not a variance estimate (Section 4.5).

**Table 3. Run design.**

| group | backbone | α | training seeds | partition seeds | rounds | what varies |
|---|---|---|---:|---|---:|---|
| redrawn | WRN-40-2 | 0.5, 0.2, 0.1 | 0, 1, 2 | 21, 22, 23 | 20 | initialisation + partition |
| redrawn | ResNet-18 | 0.5 | 0, 1, 2 | 21, 22, 23 | 20 | initialisation + partition |
| fixed | WRN-40-2 | 0.5 | 0, 1, 2 | 21 | 20 | initialisation only |
| trajectory | WRN-40-2 | 0.5 | 0 / 3, 4 | 21 / 24, 25 | 100 / 60 | training budget |

Outside α = 0.5, 0.2 and 0.1 the sweep has one run per α, so α comparisons are seed-controlled only there. Seed 0 is shared between redrawn and fixed, so the groups are not independent; both have $n=3$ and two degrees of freedom. ICC therefore exists for WideResNet-40-2 only, the backbone with three α values. We report ranges beside every σ; ICC and seed counts are exploratory.

## 3.5 Metrics and statistics

Let $s$ be a score with larger values meaning more OOD, $D_{\mathrm{in}}$ the identification set and $D_{\mathrm{out}}$ the OOD set.

- **AUROC:** $\Pr(s(x_{\mathrm{out}})>s(x_{\mathrm{in}}))+\tfrac12\Pr(s(x_{\mathrm{out}})=s(x_{\mathrm{in}}))$.
- **FPR95:** with $q_{95}$ the 95th percentile of $s(D_{\mathrm{in}})$, $|D_{\mathrm{out}}|^{-1}\sum_{x\in D_{\mathrm{out}}}\mathbf{1}[s(x)\ge q_{95}]$.
- **Sampling error:** standard deviation of AUROC over 500 bootstrap resamples of the pooled evaluation set [43].
- **ICC:** $\sigma^2_b/(\sigma^2_b+\sigma^2_w)$, with $\sigma^2_b$ the variance of the three α means and $\sigma^2_w$ the mean of the three within-α seed variances; descriptive, not a random-effects estimate [44].
- **MDD:** $(z_{0.975}+z_{0.8})\sigma\sqrt{2/n}=2.80\,\sigma\sqrt{2/n}$ for two-sided 0.05 and 80% power [45]; the seeds needed for a difference $\delta$ are $(2.80\,\sigma/\delta)^2$.
- **Sign-flip rate:** over the $\binom{9}{2}=36$ score pairs, the fraction for which $\mathrm{sign}(\mathrm{AUROC}_i-\mathrm{AUROC}_j)$ is not identical across the three seeds.
- **Partition fraction:** $\max(0,\sigma^2_{\mathrm{redrawn}}-\sigma^2_{\mathrm{fixed}})/\sigma^2_{\mathrm{redrawn}}$, with negative differences clamped to zero.

All standard deviations are sample SDs (ddof = 1) over three seeds unless stated otherwise.

## 3.6 Implementation notes

The score model was hardcoded to 128 dimensions. ResNet-18's penultimate layer is 512, so input and output had to follow the backbone; the first launch after adapting only the input failed at the first score-matching step with, verbatim:

```text
RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2
```

The final layer was then set to `in_dim`, which a score field $\mathbb{R}^d\to\mathbb{R}^d$ requires. Only the first and last linear layers change (512→1024→512 on ResNet-18, 128→1024→128 on WideResNet-40-2); hidden width stays 1024 and the loss, backbone and data are unchanged. WideResNet loading was regression-tested.

The consequence is that the head is 128-d on WideResNet and 512-d on ResNet, so the backbones are not byte-identical detector comparisons and σ compares variance structure, not heads. C4 is unaffected: the representation probes never touch the adapted head.

All numbers come from stored per-run JSONs read by scripts. The release at `https://github.com/Sen152/federated-ood-audit` contains the per-seed JSONs, the partition seeds, the evaluation harness, the run commands and the `in_dim` patch; CIFAR-10, CIFAR-100 and SVHN are public. The full per-seed tables (every score, OOD set and heterogeneity level), together with the complete FPR95 table, the client-partition statistics and the training-budget trajectories, are provided as **Online Resource 1**; the data files and the generator that rebuilds them are **Online Resource 2**.

All training and inference ran on one NVIDIA RTX 5090 D (32 GB). A 20-round WideResNet-40-2 run takes 110.9–114.2 min under concurrent load, an upper bound; three ResNet-18 20-round runs in parallel take about 1 h 31 min, and two 60-round WideResNet runs about 5 h 33 min. Scoring a checkpoint on all nine scores takes a minute.

Generative-AI assistance in the preparation of this work is declared in the Statements and Declarations. All numbers reported here were re-derived from the stored per-run artefacts after that assistance, and the scripts that read them are part of the release.

# 4. Experiments and Results

## 4.1 What the audited papers report

We audited ten federated OOD and open-set papers published between 2023 and 2026. The sample is the FL-OOD/open-set cluster we could read in full, not a random draw from the field; three further papers for which only metadata were available are excluded. For each paper we recorded whether a run count is stated, whether a dispersion appears and over what unit, whether the headline table is a single number, whether the partition is redrawn, and the gap advertised against the strongest baseline in its own table (Table 4).

Three counts organise the table. Six of the ten state a run count, usually three, once ten trials; three attach a run-level dispersion whose statistic is a standard deviation or left undefined (FOOGD, FedCIGAR, DIsoN); six main comparison tables give a point estimate with no dispersion. None justifies its run count: no audited text contains a power, minimum-detectable-effect or equivalence argument, and none reports AUROC variance over client partitions. The 3/10 figure is generous, since FedCIGAR reports a graph-level anomaly-detection AUC rather than image OOD and FedOpenMatch a standard error rather than a standard deviation; strictly the count is one (DIsoN) plus FOOGD's undefined dispersion. The audit reads tables, not code, for nine of the ten papers.

A ± in this literature is often not a rerun spread. Of the six papers that show a ± anywhere, three report a run-level standard deviation or an undefined run-level dispersion (FOOGD, FedCIGAR, DIsoN). FedOpenMatch reports a standard error over runs with the partition unstated, BTFL ties its ± to five IND/EXD test sets rather than seeds [9], and FedPD++ uses a unit that is most plausibly clients. Only FedCIGAR and DIsoN label the statistic, so a reader who sees a ± cannot infer that a second run would reproduce the number.

FOOGD deserves separate treatment because it is the base of our pipeline. It reports three repetitions with "different random seeds" and a mean with ± in appendix Tables 15 and 16; the ± is never defined, and the appendix captions are copies of the main-table captions. The partition is probably fixed: the code separates `--seed` from `--dataset_seed`, default 21, so a repetition that changes only `--seed` does not redraw the partition, although the paper never says whether `--dataset_seed` was varied. If fixed, the dispersion measures initialisation and data order, a different variance component from ours; if redrawn, the paper does not say so. In neither case can its ±0.18–0.78 be set against our 0.164 as if the two estimated the same quantity.

The gaps the tables advertise are small. Against the strongest baseline in the same table, the six papers that report a detection metric claim between 1.4 and 5.0 points on that metric (AUROC unless noted), with a median of 3.4 (midpoint of each reported range). The individual gaps are FOSTER 1.42–2.88, FOOGD 2.5–5.0, FOCoOp 4.32, FedSDWC 3.04 with the metric unnamed, DIsoN 1.7 and FedCIGAR 4.22. The abstract headlines are larger, 8–33 points against vanilla FedAvg, but that is not the comparison a reader uses to choose a detector; we take 1.4–5.0 as the claim scale, and no paper attaches an interval to its gap or states the smallest difference its run count could detect.

**Table 4. Audit of ten FL-OOD and open-set papers (2023–2026).** All ten papers were read in full text; cells marked "unverified" were not established by the audit. "Runs stated" is the count given in the paper, not the count we infer. "Dispersion (unit)" records what the ± is over; "undefined" means the paper does not name the statistic. "Main table single-number" refers to the headline comparison table, not to an appendix duplicate. "Partition varied" is the question this paper adds; most papers do not state it.

| # | paper | venue | task | runs stated | dispersion (unit) | main table single-number | partition varied |
|---:|---|---|---|---|---|---|---|
| 1 | FOSTER / FedOoD | ICLR 2023 | FL OOD detection, synthetic outliers | not stated | none found | yes | unverified |
| 2 | FOOGD | NeurIPS 2024 | FL OOD detection + score model | 3 | yes, appendix; unit undefined | yes | probably no (code; paper silent) |
| 3 | FedSDWC | AAAI 2026 | FL OOD detection + generalisation | not stated | none | yes | unstated |
| 4 | FOCoOp | ICML 2025 | FL prompt learning, MCM score | 3 | none | yes | unstated; likely fixed |
| 5 | BTFL | KDD 2025 | Test-time generalisation, IND/EXD | not stated | yes, over 5 test sets | yes | unverified |
| 6 | Gains | NeurIPS 2025 | Federated open-set adaptation | 3 | none (mean only) | yes | unstated; likely fixed |
| 7 | FedCIGAR | IJCAI 2026 | Federated graph anomaly detection | 10 trials | yes, mean ± SD (AUC σ 0.12–4.56) | no | unstated; likely fixed |
| 8 | DIsoN | NeurIPS 2025 | Decentralised OOD, medical imaging | 3 | yes, mean ± SD (AUROC σ 0.4–6.5) | no | N/A (decentralised) |
| 9 | FedOpenMatch | ICLR 2026 | Open-set semi-supervised FL | 3 | yes, mean ± SE | no | unstated |
| 10 | FedPD++ | IJCV 2026 | Federated open-set recognition | no seed statement | yes; unit unclear, likely clients | no | unstated |

*Notes.* Three papers for which only abstract or metadata were available are excluded from the ten and from all counts. Partition status for FOSTER and BTFL is unverified because the audited text does not state it. FOOGD's partition status is inferred from its code, not from the paper. FedCIGAR's AUC is graph-level anomaly detection, not image OOD. FedOpenMatch reports a standard error, so its dispersion is not directly comparable with a sample SD.

## 4.2 The classifier is reproducible; the detector is not

The classifier is reproducible at α = 0.5. Identification accuracy on WideResNet-40-2 is 0.8455 ± 0.0011 across the three partitions, range 0.0021; on ResNet-18 the values are 0.7780, 0.7716 and 0.7775. Nothing below can be attributed to a classifier that failed to converge: at the reference skew it is the same classifier three times.

The score-norm detector that FOOGD proposes does not share that stability. On SVHN at α = 0.5 its AUROC is 0.740 ± 0.164 on WideResNet, per-seed 0.879, 0.782 and 0.560, range 0.320. Energy on the same checkpoints is 0.929 ± 0.014, per-seed 0.921, 0.920 and 0.945, range 0.026. On ResNet-18 the contrast is 0.555 ± 0.075 against 0.830 ± 0.003. The classifier moves by a tenth of an AUROC point, the norm detector by 32 points, Energy by 2.6. Table 5 has the per-seed values, and Figure 1 plots them against α.

**Table 5. AUROC by seed for every score, OOD set and setting.** Panels (a)–(c). (a) WideResNet-40-2, 20 rounds, α = 0.5, 0.2 and 0.1, seeds 0/1/2 on partitions 21/22/23. (b) WideResNet-40-2 at round 60: seed 0 is the 100-round run read at round 60, seeds 3 and 4 are 60-round runs on partitions 24 and 25; this block is not a fourth and fifth draw of the 20-round table. (c) ResNet-18, 20 rounds, α = 0.5. AUROC is the raw metric, direction not flipped; higher is better; "C100" is CIFAR-100. Missing cells are noted after Section 4.5 and are not imputed.

**Table 5(a).** WideResNet-40-2, 20 rounds; seeds 0/1/2 on partitions 21/22/23.

| α | OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | SVHN | score norm | 0.879 | 0.782 | 0.560 | 0.740 ± 0.164 |
| 0.5 | SVHN | tr(J) | 0.177 | 0.327 | 0.469 | 0.324 ± 0.146 |
| 0.5 | SVHN | raw sum | 0.200 | 0.346 | 0.473 | 0.340 ± 0.137 |
| 0.5 | SVHN | z-sum raw | 0.605 | 0.589 | 0.613 | 0.602 ± 0.012 |
| 0.5 | SVHN | z-sum κ | 0.876 | 0.743 | 0.540 | 0.720 ± 0.169 |
| 0.5 | SVHN | T | 0.793 | 0.731 | 0.596 | 0.707 ± 0.100 |
| 0.5 | SVHN | T+KDE | 0.734 | 0.672 | 0.479 | 0.628 ± 0.133 |
| 0.5 | SVHN | Energy | 0.921 | 0.920 | 0.945 | 0.929 ± 0.014 |
| 0.5 | SVHN | MSP | 0.919 | 0.911 | 0.932 | 0.921 ± 0.010 |
| 0.5 | C100 | score norm | 0.701 | 0.680 | 0.658 | 0.680 ± 0.021 |
| 0.5 | C100 | tr(J) | 0.285 | 0.311 | 0.305 | 0.300 ± 0.013 |
| 0.5 | C100 | raw sum | 0.310 | 0.330 | 0.318 | 0.319 ± 0.010 |
| 0.5 | C100 | z-sum raw | 0.463 | 0.462 | 0.464 | 0.463 ± 0.001 |
| 0.5 | C100 | z-sum κ | 0.743 | 0.717 | 0.707 | 0.722 ± 0.019 |
| 0.5 | C100 | T | 0.605 | 0.587 | 0.553 | 0.582 ± 0.026 |
| 0.5 | C100 | T+KDE | 0.528 | 0.533 | 0.508 | 0.523 ± 0.013 |
| 0.5 | C100 | Energy | 0.823 | 0.819 | 0.839 | 0.827 ± 0.010 |
| 0.5 | C100 | MSP | 0.822 | 0.815 | 0.828 | 0.821 ± 0.006 |
| 0.2 | SVHN | score norm | 0.531 | 0.773 | 0.556 | 0.620 ± 0.133 |
| 0.2 | SVHN | tr(J) | 0.641 | 0.275 | 0.434 | 0.450 ± 0.183 |
| 0.2 | SVHN | raw sum | 0.645 | 0.289 | 0.425 | 0.453 ± 0.179 |
| 0.2 | SVHN | z-sum raw | 0.694 | 0.640 | 0.457 | 0.597 ± 0.124 |
| 0.2 | SVHN | z-sum κ | 0.404 | 0.757 | 0.511 | 0.557 ± 0.181 |
| 0.2 | SVHN | T | 0.626 | 0.745 | 0.567 | 0.646 ± 0.091 |
| 0.2 | SVHN | T+KDE | 0.584 | 0.715 | 0.516 | 0.605 ± 0.101 |
| 0.2 | SVHN | Energy | 0.901 | 0.882 | 0.923 | 0.902 ± 0.020 |
| 0.2 | SVHN | MSP | 0.873 | 0.871 | 0.916 | 0.887 ± 0.025 |
| 0.2 | C100 | score norm | 0.665 | 0.627 | 0.613 | 0.635 ± 0.027 |
| 0.2 | C100 | tr(J) | 0.384 | 0.384 | 0.406 | 0.391 ± 0.013 |
| 0.2 | C100 | raw sum | 0.402 | 0.397 | 0.426 | 0.408 ± 0.015 |
| 0.2 | C100 | z-sum raw | 0.494 | 0.469 | 0.481 | 0.481 ± 0.013 |
| 0.2 | C100 | z-sum κ | 0.682 | 0.646 | 0.646 | 0.658 ± 0.021 |
| 0.2 | C100 | T | 0.620 | 0.568 | 0.574 | 0.587 ± 0.029 |
| 0.2 | C100 | T+KDE | 0.593 | 0.550 | 0.550 | 0.564 ± 0.025 |
| 0.2 | C100 | Energy | 0.798 | 0.776 | 0.773 | 0.782 ± 0.014 |
| 0.2 | C100 | MSP | 0.782 | 0.753 | 0.735 | 0.757 ± 0.024 |
| 0.1 | SVHN | score norm | 0.873 | 0.640 | 0.717 | 0.743 ± 0.118 |
| 0.1 | SVHN | tr(J) | 0.143 | 0.314 | 0.326 | 0.261 ± 0.102 |
| 0.1 | SVHN | raw sum | 0.148 | 0.314 | 0.328 | 0.264 ± 0.100 |
| 0.1 | SVHN | z-sum raw | 0.716 | 0.386 | 0.629 | 0.577 ± 0.171 |
| 0.1 | SVHN | z-sum κ | 0.880 | 0.663 | 0.684 | 0.742 ± 0.120 |
| 0.1 | SVHN | T | 0.744 | 0.516 | 0.764 | 0.674 ± 0.138 |
| 0.1 | SVHN | T+KDE | 0.603 | 0.438 | 0.707 | 0.583 ± 0.136 |
| 0.1 | SVHN | Energy | 0.302 | 0.785 | 0.917 | 0.668 ± 0.324 |
| 0.1 | SVHN | MSP | 0.362 | 0.758 | 0.931 | 0.684 ± 0.292 |
| 0.1 | C100 | score norm | 0.525 | 0.495 | 0.545 | 0.522 ± 0.025 |
| 0.1 | C100 | tr(J) | 0.564 | 0.539 | 0.536 | 0.546 ± 0.015 |
| 0.1 | C100 | raw sum | 0.568 | 0.538 | 0.546 | 0.551 ± 0.015 |
| 0.1 | C100 | z-sum raw | 0.609 | 0.506 | 0.564 | 0.560 ± 0.052 |
| 0.1 | C100 | z-sum κ | 0.480 | 0.482 | 0.531 | 0.498 ± 0.029 |
| 0.1 | C100 | T | 0.584 | 0.501 | 0.556 | 0.547 ± 0.043 |
| 0.1 | C100 | T+KDE | 0.521 | 0.520 | 0.529 | 0.523 ± 0.005 |
| 0.1 | C100 | Energy | 0.629 | 0.684 | 0.711 | 0.675 ± 0.042 |
| 0.1 | C100 | MSP | 0.636 | 0.689 | 0.690 | 0.672 ± 0.031 |

**Table 5(b).** WideResNet-40-2 at round 60; seed 0 is the 100-round run read at round 60; seeds 3 and 4 are 60-round runs on partitions 24 and 25.

| α | OOD | score | r60 s0 | r60 s3 | r60 s4 | mean ± SD |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | SVHN | score norm | 0.760 | 0.909 | 0.958 | 0.876 ± 0.103 |
| 0.5 | SVHN | T | 0.750 | 0.910 | 0.937 | 0.866 ± 0.101 |
| 0.5 | SVHN | z-sum κ | 0.694 | 0.866 | 0.955 | 0.838 ± 0.133 |
| 0.5 | SVHN | Energy | 0.917 | 0.960 | 0.962 | 0.946 ± 0.026 |
| 0.5 | SVHN | MSP | 0.909 | 0.955 | 0.955 | 0.940 ± 0.026 |
| 0.5 | C100 | score norm | 0.711 | 0.688 | 0.729 | 0.709 ± 0.021 |
| 0.5 | C100 | T | 0.633 | 0.644 | 0.667 | 0.648 ± 0.017 |
| 0.5 | C100 | z-sum κ | 0.736 | 0.704 | 0.738 | 0.726 ± 0.019 |
| 0.5 | C100 | Energy | 0.847 | 0.851 | 0.848 | 0.849 ± 0.002 |
| 0.5 | C100 | MSP | 0.830 | 0.852 | 0.843 | 0.842 ± 0.011 |

**Table 5(c).** ResNet-18, 20 rounds; seeds 0/1/2 on partitions 21/22/23.

| OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |
|---|---|---:|---:|---:|---:|
| SVHN | score norm | 0.637 | 0.536 | 0.492 | 0.555 ± 0.075 |
| SVHN | tr(J) | 0.194 | 0.173 | 0.342 | 0.237 ± 0.092 |
| SVHN | raw sum | 0.196 | 0.167 | 0.340 | 0.234 ± 0.092 |
| SVHN | z-sum raw | 0.332 | 0.221 | 0.362 | 0.305 ± 0.075 |
| SVHN | z-sum κ | 0.763 | 0.718 | 0.598 | 0.693 ± 0.085 |
| SVHN | T | 0.385 | 0.229 | 0.371 | 0.328 ± 0.086 |
| SVHN | T+KDE | 0.363 | 0.467 | 0.432 | 0.420 ± 0.053 |
| SVHN | Energy | 0.828 | 0.833 | 0.829 | 0.830 ± 0.003 |
| SVHN | MSP | 0.813 | 0.807 | 0.798 | 0.806 ± 0.008 |
| C100 | score norm | 0.650 | 0.597 | 0.651 | 0.633 ± 0.031 |
| C100 | tr(J) | 0.317 | 0.334 | 0.300 | 0.317 ± 0.017 |
| C100 | raw sum | 0.330 | 0.339 | 0.310 | 0.326 ± 0.015 |
| C100 | z-sum raw | 0.480 | 0.449 | 0.463 | 0.464 ± 0.016 |
| C100 | z-sum κ | 0.713 | 0.664 | 0.722 | 0.700 ± 0.031 |
| C100 | T | 0.507 | 0.444 | 0.477 | 0.476 ± 0.032 |
| C100 | T+KDE | 0.495 | 0.495 | 0.503 | 0.498 ± 0.005 |
| C100 | Energy | 0.788 | 0.768 | 0.792 | 0.783 ± 0.013 |
| C100 | MSP | 0.776 | 0.764 | 0.772 | 0.771 ± 0.006 |

**Figure 1.** Per-seed AUROC against α, in eight panels: Energy, score norm, T and z-sum κ, each on SVHN (top row) and CIFAR-100 (bottom row). One marker per partition; the black line is the three-seed mean. The geometry panels fan out at α = 0.2 and 0.1, the four SVHN Energy markers stay together until the α = 0.1 boundary, and the CIFAR-100 row is tight throughout.

`figures/fig_seed_variance.png`

The heading is shorthand: Energy is a detector too, and here it is reproducible. The contrast is between the classifier and the geometry family; identification accuracy at α = 0.2 and 0.1 is 0.6919 ± 0.0375 and 0.5088 ± 0.1122, so at extreme skew the classifier is no longer the stable reference, and α = 0.1 is a boundary case.

## 4.3 The 2 × 2 measurability map

Table 6 collapses the nine scores into four cells, each the maximum three-seed σ over the geometry or logit family at α = 0.5: a category summary, not a per-score ranking.

Far-OOD separates the families by an order of magnitude on both backbones. On WideResNet the largest geometry σ is 0.169 and the largest logit σ 0.014, a ratio of 11.7×; on ResNet they are 0.092 and 0.008, a ratio of 12.2×. ResNet is also less accurate (0.772–0.778 against 0.844–0.846), so we compare variance structure, not levels. The near-identical ratios are the replication C1 claims. The worst score differs (z-sum κ on WideResNet, tr(J) and raw sum on ResNet), so the category result is what carries.

Near-OOD compresses both families: the largest geometry σ is 0.026 on WideResNet and 0.032 on ResNet, the largest logit σ 0.010 and 0.013, a ratio of 2.5× on both. We call this cell borderline, not stable. A 0.026 spread is 2.6 AUROC points and 0.032 is 3.2, both inside the literature's 1.4–5.0-point range: quieter than far-OOD, but not quiet enough to call a 1.4-point gap reproducible at three seeds. The verdict is driven by the worst score: on WideResNet at α = 0.5, SVHN z-sum raw has σ 0.012, as stable as Energy, while norm has 0.164 and z-sum κ 0.169.

**Table 6. The 2 × 2 measurability map (α = 0.5, 20 rounds).** Each cell is the maximum three-seed σ over the seven geometry scores or the two logit scores; maxima are computed from unrounded values. Ratios are geometry/logit for that OOD distance and backbone; logit rows are the reference (1.0×). The verdict is qualitative: far geometry fails, far logit passes, near geometry is borderline, near logit passes. Values are in AUROC units; multiply by 100 for points.

| cell | WRN σ | ResNet σ | WRN ratio | ResNet ratio | verdict |
|---|---:|---:|---:|---:|---|
| far × geometry | 0.169 | 0.092 | 11.7× | 12.2× | not reproducible |
| far × logit | 0.014 | 0.008 | 1.0× | 1.0× | reproducible |
| near × geometry | 0.026 | 0.032 | 2.5× | 2.5× | borderline |
| near × logit | 0.010 | 0.013 | 1.0× | 1.0× | reproducible |

The map is a slice at α = 0.5. At α = 0.1 on SVHN, Energy is 0.668 ± 0.324, per-seed 0.302, 0.785 and 0.917, so the far-logit cell that passes at α = 0.5 fails at the boundary. Every σ in Table 6 is a sample SD with two degrees of freedom; the 95% chi-square interval at n = 3 is 0.52σ to 6.3σ (χ²0.975,2 = 7.378, χ²0.025,2 = 0.0506). For SVHN norm on WideResNet, σ = 0.164 becomes [0.085, 1.029]; for Energy, σ = 0.014 becomes [0.007, 0.090]. Table 7 gives the interval, range and coefficient of variation for the nine α = 0.5 SVHN scores; the full 54-row version is distributed with the released tables.

Two consequences follow. The point ratio 11.7× is not a lower bound on the separation: the two intervals overlap in a narrow band, and a ratio of two such estimates is itself uncertain by more than an order of magnitude. And the primary evidence is not σ but the three raw values, their range and the sign-flip rate: 0.879, 0.782 and 0.560 are three different detectors by any reading, while 0.921, 0.920 and 0.945 are the same detector, and the range says the same without a distributional assumption, 0.320 against 0.026.

**Table 7. Three-seed σ with its χ² interval (α = 0.5, SVHN, WideResNet-40-2).** σ is the sample SD over n = 3; the 95% interval is [σ√(2/χ²0.975,2), σ√(2/χ²0.025,2)] = [0.521σ, 6.285σ]. Range is max − min of the three values; CV is σ/mean. Because AUROC is bounded, the interval is an approximation and its upper bound can exceed 1.

| score | mean AUROC | σ | 95% interval for σ | range | CV |
|---|---:|---:|---|---:|---:|
| score norm | 0.740 | 0.1637 | [0.0853, 1.0291] | 0.3195 | 0.221 |
| tr(J) | 0.324 | 0.1462 | [0.0761, 0.9189] | 0.2924 | 0.451 |
| raw sum | 0.340 | 0.1366 | [0.0711, 0.8583] | 0.2729 | 0.402 |
| z-sum raw | 0.602 | 0.0124 | [0.0065, 0.0779] | 0.0242 | 0.021 |
| z-sum κ | 0.720 | 0.1689 | [0.0879, 1.0616] | 0.3354 | 0.235 |
| T | 0.707 | 0.1005 | [0.0523, 0.6314] | 0.1964 | 0.142 |
| T+KDE | 0.628 | 0.1333 | [0.0694, 0.8375] | 0.2554 | 0.212 |
| Energy | 0.929 | 0.0144 | [0.0075, 0.0904] | 0.0258 | 0.015 |
| MSP | 0.921 | 0.0104 | [0.0054, 0.0654] | 0.0206 | 0.011 |

The chi-square interval is an approximation: AUROC is bounded, the upper bound can exceed 1, and three values are not a Gaussian sample. We use it to discipline the language, not to license a test.

## 4.4 Ranking instability and the price of a claim

A spread in AUROC is not a change in ranking, and the ranking is what a comparison table reports. At α = 0.5 on SVHN, 16.7% of the 36 score pairs change order across seeds; at α = 0.2 and 0.1 the fraction is 47.2% at both. On CIFAR-100 it is 0% at α = 0.5 and 0.2 and 30.6% at α = 0.1. Energy at α = 0.1 on SVHN is the clearest case: rank 7, 1 and 2 in seeds 0, 1 and 2, with the best score being z-sum κ, Energy and MSP respectively; at α = 0.5 and 0.2 it is rank 1 in all three. A paper that ran seed 0 would report that Energy fails at high heterogeneity, one that ran seed 1 or 2 that it is the best detector. Against the three-seed mean, 33.3% of pairs at α = 0.2 and 19.4% at α = 0.1 have a seed-0 ordering that the mean reverses.

Table 5 holds the per-seed values, and Figure 1 plots one marker per partition so the spread and the order changes are visible; Figure 2 shows the same spread as mean ± SD bars at the two extreme skews. The ranking result needs no σ: it holds for the observed triples, and it most directly undermines the audit's tables, because a method comparison is a ranking claim even when written as a gap.

**Figure 2.** AUROC mean ± seed SD at α = 0.5 and α = 0.1, by OOD set and score. The bars make the two regimes explicit: geometry scores carry an error bar of tens of AUROC points on far-OOD at α = 0.5, and the logit bars stay within a few points until the α = 0.1 boundary.

`figures/fig_seed_variance_bars.png`

The audit's gaps are 1.4–5.0 AUROC points. Table 8 prices a smaller difference, 0.02, because it is where a small claim would live and it makes the arithmetic visible; the two-sample MDD at two-sided 0.05 and 80% power is defined in Section 3.5. At α = 0.5 on SVHN and n = 3, the MDD is 0.375 for norm, 0.230 for T, 0.386 for z-sum κ and 0.033 for Energy. To detect 0.02, norm needs 1053 seeds, T 397, z-sum κ 1120 and Energy 9. The far-geometry range is 397–1120 against 9 for the logit score; at α = 0.1 Energy itself needs 4110. On CIFAR-100 the same difference needs 5–33 seeds for the four key scores at α = 0.5 and 0.2, and 25–72 at α = 0.1.

A three-seed experiment on far geometry cannot detect a difference smaller than 23–39 AUROC points, while the largest gap in the audit is 5.0: the test is underpowered by a factor of five to eight. For Energy at α = 0.5 the MDD is 0.033, so a 3.3-point gap is at the edge and a 5-point gap above it; logit scores are measurable for a few points at moderate skew, not for 0.02. Three caveats bound the arithmetic: the formula assumes independent runs and a two-sample comparison, whereas a paired design would be cheaper; it treats σ as known, whereas Table 7 shows it is not; and 0.02 is not the literature's claim size.

**Table 8. Minimum detectable difference and the seeds needed for 0.02 (excerpt, α = 0.5, WideResNet-40-2).** MDD is the minimum detectable difference at two-sided 0.05 and 80% power; "seeds for 0.02" is n = (2.80σ/0.02)². σ is the three-seed sample SD. The full 54-row table is distributed with the released tables.

| score | OOD | σ | MDD n=3 | MDD n=5 | MDD n=10 | seeds for 0.02 |
|---|---|---:|---:|---:|---:|---:|
| score norm | SVHN | 0.1637 | 0.375 | 0.290 | 0.205 | 1053 |
| T | SVHN | 0.1005 | 0.230 | 0.178 | 0.126 | 397 |
| z-sum κ | SVHN | 0.1689 | 0.386 | 0.299 | 0.212 | 1120 |
| Energy | SVHN | 0.0144 | 0.033 | 0.025 | 0.018 | 9 |
| score norm | C100 | 0.0211 | 0.048 | 0.037 | 0.026 | 18 |
| T | C100 | 0.0264 | 0.060 | 0.047 | 0.033 | 28 |
| Energy | C100 | 0.0105 | 0.024 | 0.019 | 0.013 | 5 |

## 4.5 Is it under-training?

The obvious escape is that 20 rounds is too few. The trajectory check trains three WideResNet trajectories: seed 0 for 100 rounds on partition 21, seeds 3 and 4 for 60 rounds on partitions 24 and 25. It evaluates every 10 rounds on SVHN and asks whether the spread shrinks as the classifier converges. It does not.

Clean accuracy plateaus by 30–40 rounds: the 10→20 step gains 2.7–5.8 points, and after 40 the gain over the next 20 is at most 1.6 points and non-monotonic. The matched seed-3/seed-4 norm gap is 0.116 at 20 rounds, 0.242 at 30, 0.174 at 40 and 0.049 at 60, with a sign flip: seed 3 is higher at 20–40, seed 4 at 50–60. The three-trajectory spread is 0.198 at 60 against a three-seed σ of 0.164 at 20; the two are different statistics (range against SD), so this is a scale reference, not a test, but the 60-round spread is not smaller.

Energy is stable throughout: the matched gap never exceeds 0.035 and is 0.002 at 60, while the three-trajectory spread reaches 0.052 at 50 and 0.045 at 60. Geometry does not improve in the same way: the 60-round mean norm is 0.876 ± 0.103, higher than the 20-round 0.740 ± 0.164, so training helps the level without removing the spread. Seed 0 at 60 is 0.760 against 0.909 and 0.958; at 100 it is 0.886, still below both.

The check is limited: two new seeds and one 100-round trajectory, α = 0.5 only, one backbone, and a 20-round σ reference from a different seed set. It is a budget control, not a variance estimate: it answers whether the far-geometry spread is an unconverged-classifier artefact, and the answer is no at 60–100 rounds, but it does not show the spread would survive to 300 rounds.

**Figure 3.** Training-budget trajectory. (a) Clean accuracy against round; (b) SVHN score-norm AUROC; (c) SVHN Energy AUROC; (d) seed spread, with the matched seed-3/seed-4 gap as a solid line and the three-trajectory spread dashed, against the 20-round σ reference band. The 20-round region is shaded.

`figures/fig_training_budget.png`

*Table 5 note (60-round block).* The block evaluates five of the nine scores (norm, T, z-sum κ, Energy and MSP), so eight score-by-OOD cells are unfilled (tr(J), raw sum, z-sum raw and T+KDE on both OOD sets), and there is no 60-round trajectory at α = 0.2 or 0.1. No cell is imputed. The block uses seeds 0/3/4, not the 20-round 0/1/2, and seed 0 is the 100-round run read at round 60.

## 4.6 The client partition is not the culprit

The redrawn group confounds two draws. A lab that reruns "with a different seed" usually changes the training seed and the Dirichlet draw together, which is what our redrawn group does. There, training seed $s$ is paired with partition seed $21+s$. If the client partition were the dominant source of the AUROC spread, holding it fixed should collapse that spread. The fixed group keeps `dataset_seed = 21` and varies only the training seed, so initialisation, data order and mini-batch sampling change while every client's class mixture stays the same. Both groups contain seeds 0, 1 and 2 at $\alpha = 0.5$ on WideResNet-40-2 for 20 rounds; seed 0 is shared, so they are not independent.

The classifier is reproducible under either protocol: identification accuracy is $0.8441 \pm 0.0028$ fixed (range 0.0054) and $0.8455 \pm 0.0011$ redrawn (range 0.0021). The difference between the group means is 0.0014, well inside the seed spread of either group, and the redrawn group reproduces the 0.8443–0.8464 band reported above. Whatever moves the detectors is not visible in clean accuracy.

Table 9 gives the answer. Fixing the partition does not produce a stable detector. The largest standard deviation in the fixed group is 0.1398, for the raw trace score on SVHN; the largest in the redrawn group is 0.1689, for z-sum $\kappa$ on the same OOD set, and restricted to the four tracked scores the fixed maximum is 0.1280. Three training seeds on one partition therefore move a geometry score by about fourteen AUROC points, the same order as the seventeen points produced when the partition is redrawn as well.

**Table 9. Fixed partition versus redrawn partition, $\alpha = 0.5$, 20 rounds, WideResNet-40-2.** Fixed: `dataset_seed = 21`, training seeds 0/1/2. Redrawn: `dataset_seeds 21/22/23`, training seeds 0/1/2. Seed 0 is shared. $n = 3$ per group, SD with df = 2; ratio is $\sigma_{\text{redrawn}}/\sigma_{\text{fixed}}$, partition fraction is $\max(0,\sigma^2_{\text{redrawn}}-\sigma^2_{\text{fixed}})/\sigma^2_{\text{redrawn}}$.

| OOD | score | fixed mean | redrawn mean | σ fixed | σ redrawn | ratio | partition fraction |
|---|---|---:|---:|---:|---:|---:|---:|
| SVHN | feature norm | 0.778 | 0.740 | 0.0905 | 0.1637 | 1.81 | 0.695 |
| SVHN | tr(J) | 0.337 | 0.324 | 0.1398 | 0.1462 | 1.05 | 0.086 |
| SVHN | raw sum | 0.355 | 0.340 | 0.1359 | 0.1366 | 1.01 | 0.010 |
| SVHN | z-sum raw | 0.627 | 0.602 | 0.0212 | 0.0124 | 0.59 | 0.000 |
| SVHN | z-sum κ | 0.730 | 0.720 | 0.1280 | 0.1689 | 1.32 | 0.426 |
| SVHN | T | 0.754 | 0.707 | 0.0424 | 0.1005 | 2.37 | 0.822 |
| SVHN | T+KDE | 0.670 | 0.628 | 0.0608 | 0.1333 | 2.19 | 0.792 |
| SVHN | Energy | 0.904 | 0.929 | 0.0314 | 0.0144 | 0.46 | 0.000 |
| SVHN | MSP | 0.913 | 0.921 | 0.0189 | 0.0104 | 0.55 | 0.000 |
| CIFAR-100 | feature norm | 0.705 | 0.680 | 0.0217 | 0.0211 | 0.97 | 0.000 |
| CIFAR-100 | tr(J) | 0.290 | 0.300 | 0.0191 | 0.0133 | 0.69 | 0.000 |
| CIFAR-100 | raw sum | 0.312 | 0.319 | 0.0213 | 0.0100 | 0.47 | 0.000 |
| CIFAR-100 | z-sum raw | 0.466 | 0.463 | 0.0033 | 0.0010 | 0.31 | 0.000 |
| CIFAR-100 | z-sum κ | 0.741 | 0.722 | 0.0222 | 0.0188 | 0.85 | 0.000 |
| CIFAR-100 | T | 0.610 | 0.582 | 0.0085 | 0.0264 | 3.12 | 0.897 |
| CIFAR-100 | T+KDE | 0.528 | 0.523 | 0.0037 | 0.0134 | 3.58 | 0.922 |
| CIFAR-100 | Energy | 0.824 | 0.827 | 0.0073 | 0.0105 | 1.43 | 0.509 |
| CIFAR-100 | MSP | 0.819 | 0.821 | 0.0027 | 0.0064 | 2.39 | 0.825 |

The partition term is real for some scores and absent for others. On SVHN, feature norm goes from $\sigma$ 0.0905 fixed to 0.1637 redrawn (ratio 1.81), $T$ from 0.0424 to 0.1005 (2.37), $T$+KDE from 0.0608 to 0.1333 (2.19), and z-sum $\kappa$ from 0.1280 to 0.1689 (1.32); Energy falls from 0.0314 to 0.0144 (0.46) and MSP from 0.0189 to 0.0104 (0.55). A ratio below one means the fixed group varied more, which no additive partition effect can produce and which we read as noise at $n = 3$. The partition fraction gives 0.695 for feature norm, 0.822 for $T$, 0.792 for $T$+KDE and 0.426 for z-sum $\kappa$, and is clamped to zero for both logit scores. These are a difference of two sample variances of three runs each, so each $\sigma$ carries a 95% interval of $0.52\times$ to $6.29\times$ its point value, and the clamp makes the estimator one-sided: a zero means "no evidence of a positive partition term", not "the partition contributes nothing". We use these fractions only as an ordering statement: the redrawn spread is roughly twice the fixed spread for feature norm and the ratio scores, and not larger for the logits. We do not read them as a variance-components estimate.

Near-OOD CIFAR-100 does not rescue the story. Absolute standard deviations there span 0.001–0.026 across both groups, at or below the 0.02 difference that motivates most detector comparisons. Ratios are larger ($T$ 3.12, $T$+KDE 3.58, MSP 2.39, with fractions 0.897, 0.922 and 0.825), but they are ratios of small numbers: $T$ moves from 0.0085 to 0.0264 and $T$+KDE from 0.0037 to 0.0134. Energy moves from 0.0073 to 0.0105 (ratio 1.43, fraction 0.509), the wrong direction for a partition effect and again consistent with noise.

The FL explanation, in its strong form, is therefore not supported by the fixed-partition comparison. Redrawing a Dirichlet partition is not the dominant random effect: training seed alone already produces about fourteen AUROC points of spread on far-OOD geometry, the same order as the centralised seed spread that Szyc et al. [1] report (14.89). The federated factor is real but secondary, and score-specific: visible for feature norm and the ratio score, invisible for Energy and MSP, whose fixed-partition spread is already small enough that a partition term cannot be detected here.

Two limits bound the claim. The decomposition exists for WideResNet-40-2 only: the ResNet-18 group was run on three redrawn partitions, so the ResNet analogue of Table 9 has not been run and we do not claim the result is backbone-general; it also exists at one $\alpha$ (0.5), one budget and one pair of OOD sets. The decision the comparison was built to support is already settled by the fixed maximum of 0.1398.

## 4.7 Where the variance lives

The partition is not the culprit, so the variance has to lie elsewhere in the pipeline. What remains is the backbone that produces the penultimate feature, the score field trained on it, and the classifier head. A detector built only from features bypasses the score field, so if it is already unstable the score head is not the origin.

The classifiers agree with each other. Identification accuracy is 0.8443–0.8464 on WideResNet-40-2 and 0.7716–0.7780 on ResNet-18, and two runs assign the same top-1 label to 89.1% of the 10,000 test images on WideResNet (0.870–0.917) and 81.8% on ResNet (0.809–0.826). The representations agree less: linear CKA [46] on penultimate features, over a fixed probe of 1,000 identification and 1,000 SVHN images, averages 0.732 on WideResNet (ten pairs, 0.540–0.823) and 0.751 on ResNet (three pairs, 0.721–0.772). On WideResNet, pooled CKA spans 0.283 while top-1 agreement spans 0.047: the lowest-CKA pair sits at 0.540 yet still agrees on 87.0% of the test set.

**Table 10. Prediction agreement and representation similarity, two backbones ($\alpha = 0.5$, 20 rounds).** CKA is linear CKA on penultimate features over 1,000 identification + 1,000 SVHN images; top-1 agreement is over the full 10,000-image CIFAR-10 test set. ResNet CKA is the mean of three pairs, WideResNet of ten.

| quantity | WideResNet-40-2 | ResNet-18 |
|---|---:|---:|
| CKA, pooled 2k | 0.732 (0.540–0.823) | 0.751 (0.721–0.772) |
| CKA, identification only | 0.889 (0.863–0.921) | 0.784 |
| CKA, OOD only | 0.636 (0.428–0.849) | 0.798 |
| CKA(ID) − CKA(OOD) | +0.253 | −0.014 |
| top-1 agreement, 10k | 0.891 (0.870–0.917) | 0.818 (0.809–0.826) |
| clean accuracy | 0.8443–0.8464 | 0.7716–0.7780 |

**Figure 4.** Linear CKA between the five WideResNet models (redrawn seeds 0/1/2 and fixed-partition seeds 1/2) on three views of the same 2,000 images: pooled, identification-only, and OOD-only. The identification block stays high and the OOD block spreads, which is the within-backbone contrast the section reports; the fixed-partition pairs are included in the same matrices.

`figures/fig_cka_heatmap.png`

The score model is trained on the penultimate feature and never sees the input, so the clean test is a detector that never touches it: the feature norm $\lVert z\rVert$ and global, class-minimum and class-predicted Mahalanobis distances from identification features, with a pooled covariance and a $10^{-3}I$ ridge. On ResNet-18 none involves the adapted 512-d head either. All four are unstable on both backbones (Table 11): on WideResNet the feature norm has $\sigma$ 0.145 redrawn and 0.125 fixed, and the Mahalanobis variants lie between 0.103 and 0.126; on ResNet the feature norm is less variable at 0.073, but the Mahalanobis distances are more variable, at 0.143–0.147. Against a representation-sampling $\sigma$ of 0.008–0.013 on the same probe, the seed spread is larger by roughly eight to eighteen times.

**Table 11. Representation-only scores that never touch the learned score network.** $\sigma$ is the sample SD over three seeds; AUROC is oriented by $\max(\mathrm{AUROC},1-\mathrm{AUROC})$. The sampling column is the bootstrap SD on the fixed probe, measured on WideResNet; the ResNet equivalent has not been measured.

| score | WRN fixed σ | WRN redrawn σ | ResNet σ | sampling σ (WRN) |
|---|---:|---:|---:|---:|
| feature norm $\lVert z\rVert$ | 0.125 | 0.145 | 0.073 | 0.008–0.013 |
| Mahalanobis, global | 0.125 | 0.126 | 0.147 | 0.012 |
| Mahalanobis, class-min | 0.103 | 0.107 | 0.143 | 0.012 |
| Mahalanobis, class-pred | 0.103 | 0.107 | 0.144 | 0.013 |

**Figure 5.** Three-seed AUROC SD for the representation-only scores against the score-network and logit scores, fixed versus redrawn partition. The representation scores sit at the same order of magnitude as the geometry scores they feed, and both are separated from the logit scores by an order of magnitude.

`figures/fig_representation_vs_score_sigma.png`

The absolute geometry is backbone-dependent by a large factor: mean feature norm 7.94–8.48 and within-class scatter 24.4–28.5 on WideResNet, against 9.59–12.73 and 55.0–92.3 on ResNet. The class-centroid Fisher ratio stays near unity in both (0.920–1.027 and 0.381–0.454): separability is preserved, the scale and spread of the cloud are not. On the probe the score-network geometry scores vary by $\sigma$ 0.043–0.170 and the logit scores by 0.009–0.030, so the score field adds no variance of its own on this probe.

Two statements were candidates for a backbone-general mechanism. The first, that the instability is representational rather than in the score head, replicates: the geometry-to-logit ratio is 12.2× on ResNet against 11.7× on WideResNet, and the feature-only scores are unstable on both. The second does not. On WideResNet, CKA is 0.889 on identification features and 0.636 on OOD features, a gap of +0.253; on ResNet it is 0.784 and 0.798, a gap of −0.014. The sign changes, and ResNet also agrees less on predictions (0.818 against 0.891), so its seeds differ more broadly rather than more narrowly on the OOD tail. We therefore withdraw the sentence that detection is "decided where the models disagree"; it followed from the WideResNet gap, and the ResNet check is why it is withdrawn. What we claim instead is weaker and better supported: the drift is in the feature representation, and how it divides between identification and OOD features depends on the backbone.

We then asked whether the drift can be removed post hoc. We tested five normalisations fitted on identification features only: V0 raw, V1 per-sample L2, V2 per-dimension identification z-score, V3 L2 then z-score, V4 z-score then per-sample L2 (Table 12). One variant is useful in one place: V4 followed by a class-conditional Mahalanobis distance reaches $\sigma$ 0.028 redrawn and 0.031 fixed, against 0.107 and 0.103 for the raw distance, and raises mean AUROC from 0.742 to 0.897 and from 0.716 to 0.931; the global variant improves less, from 0.126/0.125 to 0.058/0.053, with AUROC 0.679/0.645 to 0.849/0.908.

**Table 12. Three-seed AUROC $\sigma$ by post-hoc normalisation (SVHN, WideResNet-40-2).** Variants are fitted on identification features only. V1 and V4 make every feature vector unit norm, so the feature norm is constant and its AUROC exactly 0.500; the zero $\sigma$ marked * is degenerate, not a stable detector.

| score | redrawn V0 | V1 | V2 | V3 | V4 | fixed V0 | V1 | V2 | V3 | V4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| feature norm | 0.145 | 0.000* | 0.192 | 0.116 | 0.000* | 0.125 | 0.000* | 0.107 | 0.162 | 0.000* |
| Mahalanobis, global | 0.126 | 0.024 | 0.106 | 0.046 | 0.058 | 0.125 | 0.125 | 0.162 | 0.155 | 0.053 |
| Mahalanobis, class-min | 0.107 | 0.023 | 0.091 | 0.039 | 0.028 | 0.103 | 0.065 | 0.137 | 0.132 | 0.031 |

**Figure 6.** Three-seed AUROC σ by post-hoc normalisation variant (V0–V4), redrawn versus fixed partition, for the feature norm and the global and class-minimum Mahalanobis distances. V1 and V4 collapse the feature norm to a constant, which is marked degenerate (deg) rather than plotted as a stable detector.

`figures/fig_normalization_sigma.png`

It is not a fix. It is shrinkage-sensitive: under a relative ridge of $10^{-3}\cdot\mathrm{tr}(\Sigma)/d$ rather than the absolute $10^{-3}$, class-min $\sigma$ becomes 0.057/0.032 instead of 0.028/0.031. It destroys the feature norm, which becomes constant and carries no information, and it does not touch the score-network scores. It changes the metric rather than removing the drift: the representation still differs between seeds, so a detector built on another functional of it would inherit that difference. Our recommendation is narrow: for a Mahalanobis-style post-hoc score, z-score each feature dimension on identification statistics, L2-normalise each sample, use a class-conditional distance, and report multi-seed intervals; do not apply the recipe to a norm-based score.

A natural repair hypothesis is that the models are differently calibrated, and a per-run rescaling would align them. AUROC rules this out: it depends only on the ordering within a run, so any strictly increasing transform leaves it unchanged, and temperature scaling [47] is exactly such a monotone transform. A run whose mean feature norm is 8.48 instead of 7.94 can differ in scale without differing in AUROC. The ordering itself changes (Table 13). Mahalanobis is affine-invariant and per-dimension z-scoring moves its AUROC by only 0.002–0.085 (mean 0.035), a residual of the fixed ridge, yet its $\sigma$ is 0.103–0.147: the two feature spaces are not related by an affine map. The direct evidence is the cross-seed rank correlation: median pooled Spearman is 0.913 for Energy and 0.850 for MSP, with 5.9% and 8.1% of pairs flipping, against 0.558 (score norm), 0.554 ($T$) and 0.574 (z-sum $\kappa$) with 26.0%, 26.8% and 29.4% flipping. Score scale does not track instability: Energy means are $-5.30$ to $-5.60$ against 4.01–4.85 for the score norm and 0.057–0.070 for $T$.

**Table 13. Cross-seed score agreement on the same images (WRN-40-2, $\alpha = 0.5$, 20 rounds).** Spearman correlations are medians over seed pairs on 1,000 identification and 1,000 SVHN images. "ID–OOD flip" is the fraction of identification–OOD pairs whose order reverses between seeds. ID-only Spearman is invariant to any per-model monotone transform. The ResNet analogue is not available.

| score | ID-only Spearman | pooled, redrawn | pooled, fixed | pooled, all | ID–OOD flip |
|---|---:|---:|---:|---:|---:|
| Energy | 0.855 | 0.924 | 0.911 | 0.913 | 5.9% |
| MSP | 0.802 | 0.862 | 0.851 | 0.850 | 8.1% |
| z-sum κ | 0.732 | 0.569 | 0.578 | 0.574 | 29.4% |
| score norm $\lVert s\rVert$ | 0.615 | 0.439 | 0.554 | 0.558 | 26.0% |
| $T$ | 0.570 | 0.441 | 0.620 | 0.554 | 26.8% |

**Figure 7.** Cross-seed pooled Spearman heatmaps on the same 2,000 images for Energy, MSP, score norm, T and z-sum κ. The logit panels are uniformly high while the geometry panels contain much lower off-diagonal cells, which is the ordering result in visual form.

`figures/fig_score_ordering_heatmap.png`

The drift is therefore a different nonlinear embedding of the same inputs: it preserves class decisions but rearranges the distances geometry detectors read, and no rescaling of a single score restores the lost agreement.

# 5. Discussion

## 5.1 Reading a federated OOD table

A reader who accepts the measurements above can date a federated OOD claim with three questions.

Which cell is the claim in? A far-geometry gap of 1.4–5.0 points is inside the three-seed spread on both backbones (σ 0.169 and 0.092). A far-logit gap of the same size is at or above the spread at α = 0.5 (σ 0.014) but not at α = 0.1 (σ 0.324). A near-geometry gap is borderline: σ 0.026–0.032 and the n = 3 MDD is 0.048–0.060, so 1.4 points is not resolvable and 5 points is at the edge. A near-logit gap is the one cell where a three-seed claim of a few points is safe.

What is the ± over? If it is over test sets, clients or an undefined unit, it is not a rerun spread. Of the six audited papers that show a ±, three are run-level or undefined, one is a standard error over runs, one is over test sets and one is most plausibly over clients, and only two label the statistic.

Was the partition redrawn? If the paper does not say, its dispersion is at best a lower bound on what a practitioner would see. Fixing the partition is the field's default control, and it measures a different variance component: the fixed maximum of 0.1398 shows that a pipeline can still move by about fourteen AUROC points across training seeds alone.

The three questions turn the map into a reading rule. A paper that reports its cell, the unit of its ± and its partition protocol can be read at the strength of its own numbers. A paper that does not cannot be read at any strength, because the reader cannot tell which draw the number is. That is a statement about reporting, not method quality: a single-run table may describe a perfectly good detector, and the map only says that the table does not establish that it is reproducible.

The consequence for the audited literature is direct. If the advertised gaps are 1.4–5.0 points, and far-OOD geometry needs 397–1120 seeds to resolve 0.02 at α = 0.5, then a three-seed far-geometry claim is claiming a difference five to eight times below its own resolution. The claim may still be true; it is not established by the table that makes it. Near-OOD and logit cells are where a three-seed claim of a few points can stand, and the far-logit cell fails at the α = 0.1 boundary, so even that permission is conditional.

## 5.2 A minimal reporting protocol

A reader who accepts these measurements faces a practical problem: the papers under review do not contain the measurements that would settle the question. Seven requirements convert our measurements into checks that a federated OOD paper can be held against in a few minutes. They are a floor rather than a standard, each the smallest thing that would have let us detect, from the outside, the variance we measured from the inside. The numbers are ours, so the protocol is calibrated to one pipeline; where a requirement reaches beyond our evidence we say so.

**R1. Report at least three seeds, with the raw values beside the mean ± SD.** Three is the minimum at which a spread can be computed, but not enough to estimate one. The 95% χ² interval for a sample SD with two degrees of freedom is 0.52σ to 6.3σ, so our feature-norm spread of 0.164 on SVHN at α = 0.5 is compatible with a true σ anywhere from 0.085 to 1.029 (Table 7). The three raw values remove the dependence on that interval: 0.879, 0.782 and 0.560 are three different detectors by inspection. State also what the seed changes, because a training seed that leaves the partition fixed measures a different variance component from one that redraws it.

**R2. For any ranking claim, report the sign-flip rate across seeds and the range.** A comparison table is a ranking claim even when written as a gap. At α = 0.2 on SVHN, 47.2% of the 36 score pairs change order across our three seeds; at α = 0.1 the fraction is the same, at α = 0.5 it is 16.7%, and on CIFAR-100 it is 0% at α = 0.5 and 0.2. At α = 0.1 Energy is ranked 7th, 1st and 2nd in the three seeds, so a single run reports either that Energy fails at high heterogeneity or that it is the best detector. The range is the companion statistic and needs no distributional assumption: 0.320 for feature norm against 0.026 for Energy at α = 0.5.

**R3. Report AUROC with FPR95, and name the failure direction.** At α = 0.1 on SVHN the three Energy models have AUROC 0.302, 0.785 and 0.917 and FPR95 0.0014, 0.0736 and 0.6004: the first almost never alarms at the 95% TPR threshold, the last alarms on 60% of OOD inputs, and the mean AUROC of 0.668 describes neither. At α = 0.2 the raw-sum score has AUROC 0.453 with FPR95 0.003, an inverted detector that looks quiet. An FPR95 near 0 or 1 should be labelled a degenerate operating point, not read as a good result.

**R4. Declare the cell of the map and size the claim to the minimum detectable difference.** The cell fixes the price. At α = 0.5, detecting a 0.02 AUROC difference at 80% power needs 397 seeds for T, 1053 for feature norm and 1120 for z-sum κ on SVHN, against 9 for Energy (Table 8). At n = 3 the MDD is 0.375, 0.230 and 0.386 for those geometry scores: a three-seed experiment cannot resolve a difference smaller than 23–39 AUROC points, while the largest gap in our audit is 5.0, so the claim sits five to eight times below its own resolution. The near-geometry cell is cheaper, at 5–33 seeds for 0.02, but still not free at n = 3, where the MDD is 0.048–0.060.

**R5. Report the partition protocol and the partition it actually produced.** "Dirichlet α = 0.5" is not a description of a partition. State whether the partition is fixed across runs or redrawn, and report the realised statistics: at partition seed 21, mean client entropy is 2.2321 nats at α = 5 and 0.9131 at α = 0.1, mean pairwise total variation rises from 0.2188 to 0.8701, and the α = 0.1 draw gives one client 91.8% class 2 and another 82.5% class 9. A reader who can see the partition can judge whether two papers' α values describe comparable difficulty; a reader who sees only α cannot.

**R6. At small n, put the claim on a score that does not need a variance estimate, or pay for one.** The far-logit cell is measurable at three seeds (σ 0.014 and 0.008) and the far-geometry cell is not (0.169 and 0.092). Where a reproducible far-OOD claim is required at small n, a logit score is the defensible choice, subject to the boundary exception: Energy reaches σ 0.324 at α = 0.1. The alternative is a detector computed on a representation that is not retrained between runs, which removes the training-seed draw by construction. We did not test that design, and a representation that does move carries its instability into every score computed from it.

**R7. Release checkpoints, per-seed JSON, and the evaluation script.** This is the requirement that makes the other six checkable. None of the ten audited papers lets a reader recompute its ±, and none justifies its run count. We release per-seed results for the same reason we ask for raw values: three numbers let a reader compute any statistic; a mean does not.

**Table 14. Seven checks for a federated OOD table.** "Why" is the measurement that motivates the check; "evidence" points to the section or table where it is established.

| # | check | why | evidence |
|---:|---|---|---|
| 1 | ≥ 3 seeds; raw values + mean ± SD; state what the seed changes | n = 3 gives a 0.52×–6.3× interval on σ; 0.879/0.782/0.560 needs no σ | §4.3, Table 7 |
| 2 | sign-flip rate over score pairs + range for any ranking claim | 47.2% of 36 pairs flip at α = 0.2; Energy ranks 7/1/2 at α = 0.1 | §4.4, Table 5 |
| 3 | AUROC with FPR95; name never-alarm vs always-alarm | FPR95 0.0014 vs 0.6004 at the same mean AUROC 0.668 | §4.3; §5.2 R3 |
| 4 | declare the 2 × 2 cell; report MDD at the seeds used | 0.02 AUROC costs 397–1120 seeds, not 3; 9 for Energy | §4.4, Table 8 |
| 5 | partition protocol (fixed/redrawn) + realised entropy, KL, TV | α = 0.3→0.2 moves entropy 0.049 but accuracy 0.11 | §3.1, Table 1 |
| 6 | small n: logit score or frozen representation; else multi-seed interval | far geometry σ 0.169/0.092 vs logit 0.014/0.008 | §4.3, Table 6 |
| 7 | release checkpoints, per-seed JSON, evaluation script | 0/10 audited papers let a reader recompute the ± | §4.1, Table 4 |

Applied to a paper under review, the checklist yields three outcomes rather than a verdict. A paper that reports the cell, the partition protocol and the MDD can be read at the strength of its own numbers. A paper that reports a mean ± with an unnamed unit cannot be read at any strength, because the reader does not know which draw the ± covers. A paper that reports a single number in the far-geometry cell is reporting one draw, and the checklist says so without impugning the method.

The protocol is deliberately modest. It does not ask for the 397–1120 seeds that a 0.02 claim would need; it asks the paper to state the claim its run count can support, which is a cheaper and more useful act. Nor does it require a variance decomposition. A paper that supplies the three raw numbers, the second metric, the partition protocol and the arithmetic that connects the seeds run to the difference claimed will not necessarily be reproducible. It will be auditable, which is the condition for finding out.

# 6. Threats to validity

The fourteen objections below are ordered by how much they would change the paper if they were right. The first three can remove a contribution; the rest bound its scope.

**1. "Twenty rounds is under-training; a converged classifier would not move by seventeen AUROC points."** Accuracy plateaus by 30–40 rounds: the 10→20 step gains 2.7–5.8 points, and after round 40 the gain over 20 rounds is at most 1.6. Yet the three-trajectory SVHN norm spread is 0.198 at 60 rounds against a 20-round σ of 0.164. The matched new-seed gap is 0.116 at 20 rounds, 0.242 at 30 and 0.049 at 60, with a sign flip; Energy's matched gap never exceeds 0.035. A budget control, not a test, and silent about 300 rounds.

**2. "Three runs cannot estimate a variance; your 0.164 could be 0.085 or 1.0."** This is correct. At n = 3 the χ² interval is 0.52σ–6.3σ, so σ is an order of magnitude, not an estimate, and Table 7 prints the interval. The primary evidence is the raw triples, their range and the flip rate, none of which needs a variance estimate: 0.879/0.782/0.560 against 0.921/0.920/0.945, ranges 0.320 against 0.026. σ enters only to price claims; the auxiliary fractions inherit the same weakness and are labelled exploratory.

**3. "The mechanism was WideResNet-specific, and you only found out afterwards."** The most damaging scientific objection, because our own results document it. C4 does not rest on CKA: feature-norm and Mahalanobis detectors, which never touch the score head, move by σ 0.073–0.147 across the two backbones against a representation-sampling σ of 0.008–0.013. CKA was one probe of where the drift sits, and it disagrees across backbones (+0.253 for WideResNet, −0.014 for ResNet). We claim the location of the drift, not its localisation; the withdrawal is stated in Section 1, item (vii).

**4. "One identification dataset, two OOD sets, and the backbones are not accuracy-matched."** The choice is deliberate: SVHN and CIFAR-100 are the canonical far/near pair, and we compare variance structure, never AUROC level. ResNet's T score is 0.328 ± 0.086, below chance, against 0.707 ± 0.100 on WideResNet. An accuracy-matched ResNet, and LSUN-C, iSUN and Texture, were not run.

**5. "The ResNet score head is 512-dimensional and the WideResNet head 128-dimensional; this is not like-for-like."** Correct and disclosed in Section 3.6, including the verbatim tensor-size error that forced the change. Only the first and last linear layers follow the backbone; hidden width, loss, data and objective are unchanged. The comparison is of variance structure, not head capacity, and C4 is unaffected because the representation-only detectors bypass the adapted head.

**6. "One score-network family; DSM could simply be badly trained."** We cannot exclude that, and it is the strongest technical attack on the geometry results. What we can say is that the unstable statistics do not require the score network: feature norm and Mahalanobis distances move by 0.073–0.147 without touching it, so the instability is upstream of DSM even if DSM amplifies it. A different curvature estimator is untested.

**7. "The α = 0.1 models are broken, so the Energy inversion is meaningless."** Partly fair, and worse than the single figure suggests: three-seed identification accuracy at α = 0.1 is 0.5088 ± 0.1122, so the classifier is unstable there too. We treat α = 0.1 as a boundary case; the main claims rest on α = 0.5 (0.8455 ± 0.0011). What the boundary licenses is a statement about evaluation validity, not about Energy under label skew: the far-logit cell that passes at α = 0.5 fails at α = 0.1 (0.668 ± 0.324).

**8. "If the partition is not the dominant cause, why is this a federated paper at all?"** Because the partition effect is real but score-specific: redrawing it raises the spread for feature norm (ratio 1.81), T (2.37), T+KDE (2.19) and z-sum κ (1.32), while Energy gives 0.46. And because fixing the partition, the field's default control, does not rescue far geometry (fixed maximum 0.1398). The federated contribution is the protocol: state the partition protocol and report the partition actually drawn.

**9. "The CKA–AUROC correlation is ten pairs from five shared models."** Agreed on both counts. It is descriptive, WideResNet-only and not in the contribution list: −0.818 to −0.830 for Mahalanobis ($p = 0.003$–$0.004$), −0.527 and −0.576 for Energy and MSP, 0.139 for feature norm. No claim depends on it.

**10. "The mechanism section uses 1,000/1,000 images and a 64-probe trace estimator; the noise could be the variance you report."** Both are fixed across models, so the subsample shifts levels but not cross-seed contrasts. Representation sampling σ is 0.008–0.013 on the same probe, an order of magnitude below the seed spread. The per-sample standard error of the Hutchinson trace estimator [48] is 1.371 (median 1.249) against an across-sample SD of 119.60, about 1.1%, and no κ was clamped. Probe noise correlated with the seed is not excluded.

**11. "Energy is stable only because AUROC 0.929 is near the ceiling."** A real confound in degree, bounded in direction: ResNet Energy is 0.830 ± 0.003, ten points lower and still stable, and at α = 0.1 Energy is 0.668 ± 0.324, the least stable score in the table. Stability is therefore not monotone in level. Part of the 11.7× ratio could still be compression; the ResNet result answers the direction, not the magnitude.

**12. "α is a weak descriptor of heterogeneity."** Agreed, which is why Section 3.1 reports the partition: mean client entropy falls from 2.2321 to 0.9131 nats, mean pairwise TV rises from 0.2188 to 0.8701, and one client at α = 0.1 holds 91.8% class 2. The 0.3→0.2 step changes entropy by only 0.0491 nats while accuracy falls from 0.8217 to 0.7104. Our α labels are labels; the statistics are the measurement.

**13. "CIFAR-100 is semantically close to CIFAR-10; that is why it is stable."** Named as a near-OOD proxy throughout, not as a benchmark. The claim is the far/near contrast, and the near cell's σ of 0.026 and 0.032 sits inside the 1.4–5.0 point range the audited papers claim, so "reproducible" is relative to claim size. A second near-OOD set was not run, so semantic similarity and OOD distance are not separated.

**14. "One skew type, one augmentation, no personalisation, one GPU."** All true, and the claim is bounded accordingly. Clients differ only in label proportions; Fourier augmentation follows the FOOGD recipe and was not ablated; no client-drift correction or personalisation layer was run; and all training and inference used one RTX 5090 D. Personalisation is the most plausible way the variance structure could change, in either direction.

# 7. Conclusion

We asked which federated OOD numbers survive a rerun, and answered by rerunning one pipeline rather than by proposing a detector. Across three client partitions and two backbones the classifier is stable, with identification accuracy 0.8455 ± 0.0011 on WideResNet-40-2 at α = 0.5, while the detectors built on it are not. On far-OOD SVHN the geometry scores move by up to σ 0.169 and 0.092 against 0.014 and 0.008 for the logit scores, a ratio of 11.7× and 12.2× nearly identical on the two architectures; near-OOD CIFAR-100 compresses both families. The spread is not test-set noise, not an artefact of the 20-round budget, and not primarily the client partition on the one backbone where we could decompose it: fixing the partition leaves a maximum σ of 0.1398, and the variance is already present in detectors that never touch the learned score head. What does not replicate is the division of the drift between identification and OOD features, and we withdraw the claim that rested on it rather than defend it.

For a reader of a federated OOD table the consequence is that each cell is a draw, not a measurement, unless the paper says otherwise. The ± must name its unit and the partition protocol must be stated, because a fixed partition and a redrawn one estimate different quantities. The cell of the far/near × geometry/logit map then decides whether the advertised gap is testable at all: a few AUROC points is a plausible claim for a logit score at moderate skew and an implausible one for a far-OOD geometry score at three seeds. The audit shows that current tables do not supply what is needed for that judgement: three of ten report a run-level dispersion, six of ten main tables are single numbers, and none justifies its run count.

The next steps are the ones this design leaves open. A multi-dataset check would show whether the far/near contrast belongs to SVHN and CIFAR-100 or to OOD distance; an accuracy-matched backbone would separate training budget from architecture; and personalisation methods would show whether the variance structure survives the training changes the field deploys. Two extensions follow from what failed here: the partition decomposition on ResNet-18, and detectors built on a representation that is not retrained between runs. Until then the result is bounded but useful: in this pipeline, at this budget, on these two backbones, the far-OOD geometry column of a federated detection table is not reproducible at three seeds, and a paper that reports it as a point estimate is reporting one draw.

# References

1. Szyc K, Walkowiak T, Maciejewski H (2023) Why out-of-distribution detection experiments are not reliable — subtle experimental details muddle the OOD detector rankings. In: Proceedings of the Conference on Uncertainty in Artificial Intelligence (UAI 2023), PMLR 216, pp 2078-2088. https://proceedings.mlr.press/v216/szyc23a.html
2. Yu S, Hong J, Wang H et al (2023) Turning the curse of heterogeneity in federated learning into a blessing for out-of-distribution detection (FOSTER/FedOoD). In: Proceedings of the International Conference on Learning Representations (ICLR 2023). https://openreview.net/forum?id=mMNimwRb7Gr
3. Liao X, Liu W, Zhou P et al (2024) FOOGD: federated collaboration for both out-of-distribution generalization and detection. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2024). arXiv:2410.11397
4. Huang Z, Zhang H, Tang W et al (2026) FedSDWC: federated synergistic dual-representation weak causal learning for OOD. In: Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2026) 40(26):22092-22100. https://doi.org/10.1609/aaai.v40i26.39364
5. Liao X, Liu W, Qian J et al (2025) FOCoOp: enhancing out-of-distribution robustness in federated prompt learning for vision-language models. In: Proceedings of the International Conference on Machine Learning (ICML 2025), PMLR 267, pp 37528-37554. arXiv:2506.16218
6. Wagner F, Saha P, Anthony H et al (2025) DIsoN: decentralized isolation networks for out-of-distribution detection in medical imaging. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2025), pp 180623-180652. https://doi.org/10.52202/085713-5433
7. Liu H, Guo C, Ren Y et al (2026) FedOpenMatch: towards semi-supervised federated learning in open-set environments. In: Proceedings of the International Conference on Learning Representations (ICLR 2026). https://proceedings.iclr.cc/paper_files/paper/2026/file/7c10e259c7e56fa218ee03d9ae7d728e-Paper-Conference.pdf
8. Yang C, Zhu M, Liu Y et al (2026) FedPD++: enhanced federated open-set recognition with parameter disentanglement. Int J Comput Vis 134(6):265. https://doi.org/10.1007/s11263-026-02861-9
9. Zhou Y, Liu B (2025) BTFL: a Bayesian-based test-time generalization method for internal and external data distributions in federated learning. In: Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2025), pp 2147-2158. https://doi.org/10.1145/3690624.3709309
10. Zhao Y, Liu Y, Chen Q et al (2026) FedCIGAR: a personalized reconstruction approach for federated graph-level anomaly detection. In: Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI 2026), pp 3294-3302. https://doi.org/10.24963/ijcai.2026/366
11. Zhong Z, Jiang W, Bao W et al (2025) Gains: fine-grained federated domain adaptation in open set. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2025), pp 56047-56071. https://doi.org/10.52202/085713-1678
12. Qi Z, Zhou S, Meng L et al (2025) Federated deconfounding and debiasing learning for out-of-distribution generalization. In: Proceedings of the International Joint Conference on Artificial Intelligence (IJCAI 2025), pp 6084-6092. https://doi.org/10.24963/ijcai.2025/677
13. Sun Y, Ming Y, Zhu X et al (2022) Out-of-distribution detection with deep nearest neighbors. In: Proceedings of the International Conference on Machine Learning (ICML 2022), PMLR 162, pp 20827-20840. arXiv:2204.06507
14. Reimers N, Gurevych I (2017) Reporting score distributions makes a difference: performance study of LSTM-networks for sequence tagging. In: Proceedings of the Conference on Empirical Methods in Natural Language Processing (EMNLP 2017), pp 338-348. https://doi.org/10.18653/v1/D17-1035
15. Melis G, Dyer C, Blunsom P (2018) On the state of the art of evaluation in neural language models. In: Proceedings of the International Conference on Learning Representations (ICLR 2018). arXiv:1707.05589
16. Lucic M, Kurach K, Michalski M et al (2018) Are GANs created equal? A large-scale study. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2018). arXiv:1711.10337
17. Henderson P, Islam R, Bachman P et al (2018) Deep reinforcement learning that matters. In: Proceedings of the AAAI Conference on Artificial Intelligence (AAAI 2018) 32(1). https://doi.org/10.1609/aaai.v32i1.11694
18. Bouthillier X, Delaunay P, Bronzi M et al (2021) Accounting for variance in machine learning benchmarks. In: Proceedings of Machine Learning and Systems (MLSys 2021) 3. arXiv:2103.03098
19. Picard D (2021) torch.manual_seed(3407) is all you need: on the influence of random seeds in deep learning architectures for computer vision. arXiv:2109.08203
20. Knopov D, Shvai N (2026) Equivalence testing and run-count design for stochastic machine-learning experiments. arXiv:2610.23700
21. Yang J, Zhou K, Li Y et al (2024) Generalized out-of-distribution detection: a survey. Int J Comput Vis 132(12):5635-5662. https://doi.org/10.1007/s11263-024-02117-4
22. Yang J, Wang P, Zou D et al (2022) OpenOOD: benchmarking generalized out-of-distribution detection. In: Proceedings of the NeurIPS 2022 Datasets and Benchmarks Track. arXiv:2210.07242
23. Zhang J, Yang J, Wang P et al (2024) OpenOOD v1.5: enhanced benchmark for out-of-distribution detection. Data-Centric Mach Learn Res. arXiv:2306.09301
24. Kirchheim K, Gonschorek T, Ortmeier F (2021) Addressing randomness in evaluation protocols for out-of-distribution detection. In: Proceedings of the IJCAI 2021 AI4AN Workshop. arXiv:2203.00382
25. Claros Olivares CC, Brockmeier AJ (2026) A systematic analysis of out-of-distribution detection under representation and training paradigm shifts. arXiv:2511.11934
26. Klamt T, Nejdl W, Tang M (2026) Decomposing the generalization gap in PROTAC activity prediction: variance attribution and the inter-laboratory ceiling. arXiv:2605.11764
27. McMahan HB, Moore E, Ramage D et al (2017) Communication-efficient learning of deep networks from decentralized data. In: Proceedings of the International Conference on Artificial Intelligence and Statistics (AISTATS 2017), PMLR 54, pp 1273-1282. arXiv:1602.05629
28. Li T, Sahu AK, Zaheer M et al (2020) Federated optimization in heterogeneous networks. In: Proceedings of Machine Learning and Systems (MLSys 2020) 2. arXiv:1812.06127
29. Hsu T-MH, Qi H, Brown M (2019) Measuring the effects of non-identical data distribution for federated visual classification. arXiv:1909.06335
30. Jimenez-Gutierrez DM, Hassanzadeh M, Anagnostopoulos A et al (2025) A thorough assessment of the non-IID data impact in federated learning. J Ind Inf Integr 50:101052. https://doi.org/10.1016/j.jii.2025.101052
31. Siomos V, Ngo L, Passerat-Palmbach J et al (2026) Federated dataset simulation: inducing label-free heterogeneity across tasks. In: Proceedings of the NeurIPS 2026 Evaluations and Datasets Track. arXiv:2611.19975
32. Turazza F, Picone M, Mamei M (2026) The Gaussian-head OFL family: one-shot federated learning from client global statistics. In: Proceedings of the International Conference on Learning Representations (ICLR 2026). arXiv:2602.01186
33. Chai D, Wang L, Yang L et al (2020) FedEval: a holistic evaluation framework for federated learning. arXiv:2011.09655
34. Zhang J, Wu X, Zhou Y et al (2025) HtFLlib: a comprehensive heterogeneous federated learning library and benchmark. In: Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD 2025), pp 5900-5911. https://doi.org/10.1145/3711896.3737379
35. Dadras A, Yurtsever A (2026) Paper-faithful federated learning: scientific checks for practitioner and agent development (FedBrew). arXiv:2611.17129
36. Pattnaik S, Sidhi R (2026) Modelling client heterogeneity for federated intrusion detection in IoT: a Dirichlet-based non-IID evaluation protocol. Int J Sci Eng Technol 14(4):1-6. https://doi.org/10.5281/zenodo.24219210
37. Song Y, Ermon S (2019) Generative modeling by estimating gradients of the data distribution. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2019). arXiv:1907.05600
38. Hyvärinen A (2005) Estimation of non-normalized statistical models by score matching. J Mach Learn Res 6:695-709. https://www.jmlr.org/papers/v6/hyvarinen05a.html
39. Hendrycks D, Gimpel K (2017) A baseline for detecting misclassified and out-of-distribution examples in neural networks. In: Proceedings of the International Conference on Learning Representations (ICLR 2017). arXiv:1610.02136
40. Liu W, Wang X, Owens JD et al (2020) Energy-based out-of-distribution detection. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2020). arXiv:2010.03759
41. Lee K, Lee K, Lee H et al (2018) A simple unified framework for detecting out-of-distribution samples and adversarial attacks. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2018). arXiv:1807.03888
42. Sun Y, Guo C, Li Y (2021) ReAct: out-of-distribution detection with rectified activations. In: Proceedings of the Conference on Neural Information Processing Systems (NeurIPS 2021). arXiv:2111.12797
43. Efron B, Tibshirani RJ (1993) An introduction to the bootstrap. Chapman & Hall, New York. https://doi.org/10.1201/9780429246593
44. Shrout PE, Fleiss JL (1979) Intraclass correlations: uses in assessing rater reliability. Psychol Bull 86(2):420-428. https://doi.org/10.1037/0033-2909.86.2.420
45. Cohen J (1988) Statistical power analysis for the behavioral sciences, 2nd edn. Lawrence Erlbaum Associates, Hillsdale, NJ. https://doi.org/10.4324/9780203771587
46. Kornblith S, Norouzi M, Lee H et al (2019) Similarity of neural network representations revisited. In: Proceedings of the International Conference on Machine Learning (ICML 2019), PMLR 97, pp 3519-3529. arXiv:1905.00414
47. Liang S, Li Y, Srikant R (2018) Enhancing the reliability of out-of-distribution image detection in neural networks. In: Proceedings of the International Conference on Learning Representations (ICLR 2018). arXiv:1706.02690
48. Hutchinson MF (1990) A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines. Commun Stat Simul Comput 19(2):433-450. https://doi.org/10.1080/03610919008812866
