"""Build figures/submission/FIGURE_CAPTIONS.md.

Caption text is read VERBATIM from MANUSCRIPT.md (the "**Figure N.**" paragraph).
Only the panel notes below are added; the captions themselves are not edited.
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MD = os.path.join(ROOT, "MANUSCRIPT.md")
OUT = os.path.join(HERE, "submission", "FIGURE_CAPTIONS.md")

FILES = {
    1: "fig_seed_variance.png",
    2: "fig_seed_variance_bars.png",
    3: "fig_training_budget.png",
    4: "fig_cka_heatmap.png",
    5: "fig_representation_vs_score_sigma.png",
    6: "fig_normalization_sigma.png",
    7: "fig_score_ordering_heatmap.png",
}

PANELS = {
    1: """\
Eight panels, 2 rows x 4 columns, one shared y axis (AUROC, 0.25-1.02) and one
shared seed legend. Columns left to right: **Energy**, **score norm**, **T**,
**z-sum kappa**. Top row: **SVHN**; bottom row: **CIFAR-100**. x axis is alpha
(0.5, 0.2, 0.1). Markers are one per partition (seed 0 circle, seed 1 square,
seed 2 triangle); the black line is the three-seed mean.""",
    2: """\
Two panels side by side, shared y axis (AUROC). Left: **SVHN**; right:
**CIFAR-100**. x axis: Energy, norm, T, z-sum-kappa. Blue bars = alpha=0.5,
orange bars = alpha=0.1; error bars are +/- one seed SD.""",
    3: """\
Four panels, 2 x 2. (a) top left: ID clean accuracy vs communication rounds.
(b) top right: SVHN AUROC for the feature norm. (c) bottom left: SVHN AUROC for
Energy. (d) bottom right: seed spread (max - min) on a log scale, solid line =
matched seed-3/seed-4 gap, dashed = three-trajectory spread, dotted horizontal
lines = the 20-round sigma references (0.164 norm, 0.014 Energy). The grey band
at 18-22 marks the 20-round region; the light band after 60 marks the seed0-only
stretch.""",
    4: """\
Three panels with one shared colorbar (linear CKA, 0.4-1.0). Left: pooled 2k
(1k ID + 1k OOD); middle: ID only (1k); right: OOD only (1k). Rows and columns in
each 5x5 matrix are the five models s0, s1 ds22, s2 ds23, s1 fix21, s2 fix21;
cells are annotated with the CKA value.""",
    5: """\
Single panel. Nine x categories, left to right: feat_norm, Mahalanobis global,
Mahalanobis predicted class, Mahal. min class (representation-based), then
norm(s), T, z-sum-kappa, Energy, MSP (score-network / logits). The dashed
vertical line separates the two groups (labels above the axes). Blue bars =
fixed partition, orange bars = redrawn partition.""",
    6: """\
Two panels, shared y axis (3-seed AUROC std, 0-0.22). Left: redrawn partition
(seeds 0/1/2, ds 21/22/23); right: fixed partition (seeds 0/1/2, ds 21). x axis:
V0 raw, V1 L2, V2 z-score, V3 L2+z, V4 z+L2. Bars: feature norm, Mahalanobis
global, Mahalanobis class-min. The red dashed line is 0.03; "deg" marks the zero
variance (degenerate) feature-norm entries at V1 and V4.""",
    7: """\
Five panels in two rows with one shared colorbar (pooled ID+OOD Spearman, 0-1).
Top row: **Energy**, **MSP**, **norm(s)**; bottom row: **T**, **z-sum kappa**.
Rows and columns in each 5x5 matrix are s0, s1 ds22, s2 ds23, s1 fix21,
s2 fix21, as in Figure 4; cells are annotated with the Spearman value.""",
}


def captions():
    with io.open(MD, encoding="utf-8") as f:
        lines = f.read().splitlines()
    found = {}
    n = len(lines)
    i = 0
    while i < n:
        m = re.match(r"^\*\*Figure\s+([1-7])\.\*\*", lines[i].strip())
        if m and int(m.group(1)) not in found:
            num = int(m.group(1))
            start = i
            parts = [lines[i].strip()]
            j = i + 1
            # captions are single paragraphs; join continuation lines if any
            while j < n and lines[j].strip() and not lines[j].lstrip().startswith(("#", "**")):
                parts.append(lines[j].strip())
                j += 1
            found[num] = (" ".join(parts).strip(), start + 1)
            i = j
        else:
            i += 1
    return found


def main():
    caps = captions()
    missing = [k for k in range(1, 8) if k not in caps]
    if missing:
        raise SystemExit("missing captions for figures: %r" % missing)

    out = []
    out.append("# Figure captions (Paper 2) - journal submission set\n")
    out.append("Caption text below is copied **verbatim** from `MANUSCRIPT.md`; "
               "no wording, punctuation, symbols or emphasis was changed. The "
               "`**Figure N.**` label is kept as it appears in the Markdown "
               "source (bold markers are Markdown, not part of the caption).\n")
    out.append("The `Panels` notes are added for the production editor and are "
               "**not** part of the caption; panel letters refer to the letters "
               "printed inside the figure.\n")
    out.append("All figures are 17.4 cm (6.85 in) wide. `FigN.pdf` is the vector "
               "version (TrueType/Type 42 fonts embedded, plots as vector paths, "
               "heatmap panels embedded as raster); `FigN.tiff` is the 600 dpi "
               "RGB raster. `figures/*.png` (400 dpi) is the version used in the "
               "Word manuscript.\n")
    out.append("| Figure | PDF | TIFF | Source PNG | Caption line in MANUSCRIPT.md |")
    out.append("|---|---|---|---|---|")
    for k in range(1, 8):
        out.append("| %d | `Fig%d.pdf` | `Fig%d.tiff` | `%s` | %d |"
                   % (k, k, k, FILES[k], caps[k][1]))
    out.append("")

    for k in range(1, 8):
        text, line = caps[k]
        out.append("## Figure %d\n" % k)
        out.append("Files: `Fig%d.pdf`, `Fig%d.tiff`  (source: `%s`, caption at "
                   "MANUSCRIPT.md line %d)\n" % (k, k, FILES[k], line))
        out.append("Caption (verbatim):\n")
        out.append(text + "\n")
        out.append("Panels (editorial note, not part of the caption):\n")
        out.append(PANELS[k] + "\n")

    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print("wrote", OUT)
    for k in range(1, 8):
        print(k, "line", caps[k][1], "|", caps[k][0][:60], "...")


if __name__ == "__main__":
    main()
