# Figure captions (Paper 2) - journal submission set

Caption text below is copied **verbatim** from `MANUSCRIPT.md`; no wording, punctuation, symbols or emphasis was changed. The `**Figure N.**` label is kept as it appears in the Markdown source (bold markers are Markdown, not part of the caption).

The `Panels` notes are added for the production editor and are **not** part of the caption; panel letters refer to the letters printed inside the figure.

All figures are 17.4 cm (6.85 in) wide. `FigN.pdf` is the vector version (TrueType/Type 42 fonts embedded, plots as vector paths, heatmap panels embedded as raster); `FigN.tiff` is the 600 dpi RGB raster. `figures/*.png` (400 dpi) is the version used in the Word manuscript.

| Figure | PDF | TIFF | Source PNG | Caption line in MANUSCRIPT.md |
|---|---|---|---|---|
| 1 | `Fig1.pdf` | `Fig1.tiff` | `fig_seed_variance.png` | 335 |
| 2 | `Fig2.pdf` | `Fig2.tiff` | `fig_seed_variance_bars.png` | 384 |
| 3 | `Fig3.pdf` | `Fig3.tiff` | `fig_training_budget.png` | 414 |
| 4 | `Fig4.pdf` | `Fig4.tiff` | `fig_cka_heatmap.png` | 476 |
| 5 | `Fig5.pdf` | `Fig5.tiff` | `fig_representation_vs_score_sigma.png` | 491 |
| 6 | `Fig6.pdf` | `Fig6.tiff` | `fig_normalization_sigma.png` | 509 |
| 7 | `Fig7.pdf` | `Fig7.tiff` | `fig_score_ordering_heatmap.png` | 527 |

## Figure 1

Files: `Fig1.pdf`, `Fig1.tiff`  (source: `fig_seed_variance.png`, caption at MANUSCRIPT.md line 335)

Caption (verbatim):

**Figure 1.** Per-seed AUROC against α, in eight panels: Energy, score norm, T and z-sum κ, each on SVHN (top row) and CIFAR-100 (bottom row). One marker per partition; the black line is the three-seed mean. The geometry panels fan out at α = 0.2 and 0.1, the four SVHN Energy markers stay together until the α = 0.1 boundary, and the CIFAR-100 row is tight throughout.

Panels (editorial note, not part of the caption):

Eight panels, 2 rows x 4 columns, one shared y axis (AUROC, 0.25-1.02) and one
shared seed legend. Columns left to right: **Energy**, **score norm**, **T**,
**z-sum kappa**. Top row: **SVHN**; bottom row: **CIFAR-100**. x axis is alpha
(0.5, 0.2, 0.1). Markers are one per partition (seed 0 circle, seed 1 square,
seed 2 triangle); the black line is the three-seed mean.

## Figure 2

Files: `Fig2.pdf`, `Fig2.tiff`  (source: `fig_seed_variance_bars.png`, caption at MANUSCRIPT.md line 384)

Caption (verbatim):

**Figure 2.** AUROC mean ± seed SD at α = 0.5 and α = 0.1, by OOD set and score. The bars make the two regimes explicit: geometry scores carry an error bar of tens of AUROC points on far-OOD at α = 0.5, and the logit bars stay within a few points until the α = 0.1 boundary.

Panels (editorial note, not part of the caption):

Two panels side by side, shared y axis (AUROC). Left: **SVHN**; right:
**CIFAR-100**. x axis: Energy, norm, T, z-sum-kappa. Blue bars = alpha=0.5,
orange bars = alpha=0.1; error bars are +/- one seed SD.

## Figure 3

Files: `Fig3.pdf`, `Fig3.tiff`  (source: `fig_training_budget.png`, caption at MANUSCRIPT.md line 414)

Caption (verbatim):

**Figure 3.** Training-budget trajectory. (a) Clean accuracy against round; (b) SVHN score-norm AUROC; (c) SVHN Energy AUROC; (d) seed spread, with the matched seed-3/seed-4 gap as a solid line and the three-trajectory spread dashed, against the 20-round σ reference band. The 20-round region is shaded.

Panels (editorial note, not part of the caption):

Four panels, 2 x 2. (a) top left: ID clean accuracy vs communication rounds.
(b) top right: SVHN AUROC for the feature norm. (c) bottom left: SVHN AUROC for
Energy. (d) bottom right: seed spread (max - min) on a log scale, solid line =
matched seed-3/seed-4 gap, dashed = three-trajectory spread, dotted horizontal
lines = the 20-round sigma references (0.164 norm, 0.014 Energy). The grey band
at 18-22 marks the 20-round region; the light band after 60 marks the seed0-only
stretch.

## Figure 4

Files: `Fig4.pdf`, `Fig4.tiff`  (source: `fig_cka_heatmap.png`, caption at MANUSCRIPT.md line 476)

Caption (verbatim):

**Figure 4.** Linear CKA between the five WideResNet models (redrawn seeds 0/1/2 and fixed-partition seeds 1/2) on three views of the same 2,000 images: pooled, identification-only, and OOD-only. The identification block stays high and the OOD block spreads, which is the within-backbone contrast the section reports; the fixed-partition pairs are included in the same matrices.

Panels (editorial note, not part of the caption):

Three panels with one shared colorbar (linear CKA, 0.4-1.0). Left: pooled 2k
(1k ID + 1k OOD); middle: ID only (1k); right: OOD only (1k). Rows and columns in
each 5x5 matrix are the five models s0, s1 ds22, s2 ds23, s1 fix21, s2 fix21;
cells are annotated with the CKA value.

## Figure 5

Files: `Fig5.pdf`, `Fig5.tiff`  (source: `fig_representation_vs_score_sigma.png`, caption at MANUSCRIPT.md line 491)

Caption (verbatim):

**Figure 5.** Three-seed AUROC SD for the representation-only scores against the score-network and logit scores, fixed versus redrawn partition. The representation scores sit at the same order of magnitude as the geometry scores they feed, and both are separated from the logit scores by an order of magnitude.

Panels (editorial note, not part of the caption):

Single panel. Nine x categories, left to right: feat_norm, Mahalanobis global,
Mahalanobis predicted class, Mahal. min class (representation-based), then
norm(s), T, z-sum-kappa, Energy, MSP (score-network / logits). The dashed
vertical line separates the two groups (labels above the axes). Blue bars =
fixed partition, orange bars = redrawn partition.

## Figure 6

Files: `Fig6.pdf`, `Fig6.tiff`  (source: `fig_normalization_sigma.png`, caption at MANUSCRIPT.md line 509)

Caption (verbatim):

**Figure 6.** Three-seed AUROC σ by post-hoc normalisation variant (V0–V4), redrawn versus fixed partition, for the feature norm and the global and class-minimum Mahalanobis distances. V1 and V4 collapse the feature norm to a constant, which is marked degenerate (deg) rather than plotted as a stable detector.

Panels (editorial note, not part of the caption):

Two panels, shared y axis (3-seed AUROC std, 0-0.22). Left: redrawn partition
(seeds 0/1/2, ds 21/22/23); right: fixed partition (seeds 0/1/2, ds 21). x axis:
V0 raw, V1 L2, V2 z-score, V3 L2+z, V4 z+L2. Bars: feature norm, Mahalanobis
global, Mahalanobis class-min. The red dashed line is 0.03; "deg" marks the zero
variance (degenerate) feature-norm entries at V1 and V4.

## Figure 7

Files: `Fig7.pdf`, `Fig7.tiff`  (source: `fig_score_ordering_heatmap.png`, caption at MANUSCRIPT.md line 527)

Caption (verbatim):

**Figure 7.** Cross-seed pooled Spearman heatmaps on the same 2,000 images for Energy, MSP, score norm, T and z-sum κ. The logit panels are uniformly high while the geometry panels contain much lower off-diagonal cells, which is the ordering result in visual form.

Panels (editorial note, not part of the caption):

Five panels in two rows with one shared colorbar (pooled ID+OOD Spearman, 0-1).
Top row: **Energy**, **MSP**, **norm(s)**; bottom row: **T**, **z-sum kappa**.
Rows and columns in each 5x5 matrix are s0, s1 ds22, s2 ds23, s1 fix21,
s2 fix21, as in Figure 4; cells are annotated with the Spearman value.
