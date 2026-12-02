"""Build results/cka_normalization.md and the two figures from the JSON."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
d = json.load(open(os.path.join(R, "cka_normalization.json"), encoding="utf-8"))
sh = json.load(open(os.path.join(R, "maha_shrink_check.json"), encoding="utf-8"))
d["shrink_check"] = sh
json.dump(d, open(os.path.join(R, "cka_normalization.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)

tags = d["cka"]["tags"]
labels = {"s0": "s0", "s1_ds22": "s1 ds22", "s2_ds23": "s2 ds23",
          "s1_fixed": "s1 fix21", "s2_fixed": "s2 fix21"}
score_labels = {"feat_norm": "feat_norm", "mahal_global": "Mahalanobis global",
                "mahal_class_min": "Mahalanobis class-min", "mahal_class_pred": "Mahalanobis class-pred"}
variants = d["meta"]["variants"]
vlabels = {"V0_raw": "V0 raw", "V1_l2": "V1 L2", "V2_z": "V2 z-score",
           "V3_l2_z": "V3 L2+z", "V4_z_l2": "V4 z+L2"}


def f3(x):
    return f"{x:.3f}"


def table_matrix(M, row_labels, col_labels):
    lines = ["| | " + " | ".join(col_labels) + " |",
             "|---|" + "---:|" * len(col_labels)]
    for name, row in zip(row_labels, M):
        lines.append(f"| {name} | " + " | ".join(f3(x) for x in row) + " |")
    return lines


L = []
L.append("# CKA, prediction agreement, and post-hoc feature normalization (alpha=0.5, 20r)\n")
L.append("Source: `results/cka_normalization.json` (includes the `shrink_check` block). Inference only; "
         "five alpha=0.5 20r models: redrawn seeds 0/1/2 (dataset seeds 21/22/23) and fixed-partition "
         "seeds 1/2 (dataset seed 21). Seed0 is shared. Fixed sample: 1000 CIFAR-10 test images "
         "(100/class) + 1000 SVHN, same indices for every model, ImageNet normalization. "
         "**The penultimate layer is 128-d, not 512-d.**\n")

L.append("## A. Representation drift\n")
L.append("### A1. Linear CKA on pooled 2000 images (1000 ID + 1000 SVHN)\n")
L.append("| | " + " | ".join(labels[t] for t in tags) + " |")
L.append("|---|" + "---:|" * len(tags))
for name, row in zip(tags, d["cka"]["matrices"]["pooled"]):
    L.append(f"| {labels[name]} | " + " | ".join(f3(x) for x in row) + " |")
L.append("")
L.append("| view | mean | min | max |")
L.append("|---|---:|---:|---:|")
for view, name in [("pooled", "pooled"), ("ID only", "id"), ("OOD only", "ood")]:
    x = d["cka"]["offdiag"][name]
    L.append(f"| {view} | {f3(x['mean'])} | {f3(x['min'])} | {f3(x['max'])} |")
L.append("")
L.append("- Pooled CKA is moderate: mean 0.732, range 0.540-0.823 over the 10 pairs. "
         "ID-only CKA is high (0.889, 0.863-0.921); OOD-only CKA is lower and much more variable "
         "(0.636, 0.428-0.849). The representation differs most on the OOD features, not on ID features.\n")

L.append("### A2. Top-1 prediction agreement on the full 10k CIFAR-10 test set\n")
L.append("| | " + " | ".join(labels[t] for t in tags) + " |")
L.append("|---|" + "---:|" * len(tags))
for name, row in zip(tags, d["prediction_agreement"]["full10k"]["matrix"]):
    L.append(f"| {labels[name]} | " + " | ".join(f3(x) for x in row) + " |")
L.append("")
ag = d["prediction_agreement"]
L.append(f"Full 10k: mean **{f3(ag['full10k']['mean'])}**, range {f3(ag['full10k']['min'])}-{f3(ag['full10k']['max'])}. "
         f"Fixed 1000 ID: mean {f3(ag['fixed1k']['mean'])}, range {f3(ag['fixed1k']['min'])}-{f3(ag['fixed1k']['max'])}. "
         "All models are 84.1-84.6% accurate on the full test set, so ~89% agreement means the "
         "classifier decisions are largely shared.\n")

L.append("### A3. Feature statistics and class-centroid Fisher ratio (fixed 1000 ID)\n")
L.append("| model | full ID acc | mean feature norm | within-class scatter | between-class scatter | Fisher ratio |")
L.append("|---|---:|---:|---:|---:|---:|")
for t in tags:
    m = d["models"][t]
    fs = m["feature_stats"]
    L.append(f"| {labels[t]} | {m['id_acc_full']:.4f} | {fs['mean_norm']:.3f} | "
             f"{fs['within_scatter']:.2f} | {fs['between_scatter']:.2f} | {fs['fisher_ratio']:.3f} |")
L.append("")
L.append("- Absolute geometry drifts: mean feature norm 7.94-8.48, within-class scatter 24.4-28.5. "
         "But the class-centroid Fisher ratio stays 0.920-1.027, so class separability is roughly "
         "preserved while the metric geometry moves.\n")

L.append("### A4. The key contrast\n")
L.append("**CKA varies far more than the predictions.** Pooled CKA spans 0.540-0.823 (range 0.283), "
         "while full-test top-1 agreement spans 0.870-0.917 (range 0.047). The lowest-CKA pair "
         "(s2 ds23 | s2 fix21, CKA 0.540) still agrees on 87.0% of images. CKA is not uniformly low: "
         "on ID-only features it is high (0.889 mean), so the representation is similar where the "
         "classifier operates, but the OOD feature geometry differs substantially. This is "
         "representation drift without a corresponding collapse of ID decisions.\n")

L.append("## B. Does post-hoc normalization remove the AUROC variance?\n")
L.append("Variants are fit on ID features only: V0 raw; V1 per-sample L2; V2 per-dim ID z-score; "
         "V3 L2 then z-score; V4 z-score then L2. AUROC is oriented by max(auc, 1-auc) for the "
         "sigma table; raw values and directions are in the JSON.\n")

L.append("### B1. 3-seed AUROC sigma by variant (SVHN)\n")
for g, gname in [("redrawn", "REDRAWN partition (s0/s1 ds22/s2 ds23)"),
                 ("fixed", "FIXED partition (s0/s1 fix21/s2 fix21)")]:
    L.append(f"**{gname}**\n")
    L.append("| score | " + " | ".join(vlabels[v] for v in variants) + " |")
    L.append("|---|" + "---:|" * len(variants))
    for s in ["feat_norm", "mahal_global", "mahal_class_min"]:
        cells = []
        for v in variants:
            x = d["sigma"][g][v][s]
            cell = f3(x["std"])
            if s == "feat_norm" and v in ("V1_l2", "V4_z_l2"):
                cell += "*"
            cells.append(cell)
        L.append(f"| {score_labels[s]} | " + " | ".join(cells) + " |")
    L.append("")
L.append("*V1 and V4 make every feature vector unit norm, so `feat_norm` is identically 1 and AUROC "
         "is exactly 0.5; the zero sigma is degenerate, not a useful detector.\n")

L.append("**Mean oriented AUROC, V0 vs V4 (best Mahalanobis variant):**\n")
L.append("| score | redrawn V0 | redrawn V4 | fixed V0 | fixed V4 |")
L.append("|---|---:|---:|---:|---:|")
for s in ["feat_norm", "mahal_global", "mahal_class_min"]:
    L.append(f"| {score_labels[s]} | {f3(d['sigma']['redrawn']['V0_raw'][s]['mean'])} | "
             f"{f3(d['sigma']['redrawn']['V4_z_l2'][s]['mean'])} | "
             f"{f3(d['sigma']['fixed']['V0_raw'][s]['mean'])} | "
             f"{f3(d['sigma']['fixed']['V4_z_l2'][s]['mean'])} |")
L.append("")
L.append("V4 class-min per-seed AUROC: redrawn 0.922 / 0.867 / 0.901; fixed 0.922 / 0.966 / 0.906. "
         "V4 global: redrawn 0.910 / 0.795 / 0.842; fixed 0.910 / 0.960 / 0.853.\n")

L.append("### B2. Shrinkage robustness (absolute 1e-3 vs relative 1e-3 * trace/d)\n")
L.append("| variant | score | redrawn abs | redrawn rel | fixed abs | fixed rel |")
L.append("|---|---|---:|---:|---:|---:|")
for v in ["V0_raw", "V1_l2", "V4_z_l2"]:
    for s in ["global", "class_min"]:
        sv = sh["sigma"]
        L.append(f"| {vlabels[v]} | {s} | {f3(sv['redrawn'][v]['abs'][s]['std'])} | "
                 f"{f3(sv['redrawn'][v]['rel'][s]['std'])} | "
                 f"{f3(sv['fixed'][v]['abs'][s]['std'])} | "
                 f"{f3(sv['fixed'][v]['rel'][s]['std'])} |")
L.append("")
L.append("- V4 class-min reaches sigma 0.028/0.031 under the specified absolute shrinkage, but "
         "0.057/0.032 under relative shrinkage. The redrawn improvement is therefore partly "
         "shrinkage-dependent. V1 is not robust at all: redrawn 0.024/0.023 but fixed 0.125/0.065 "
         "under absolute shrinkage, and worse under relative shrinkage.\n")

L.append("### B3. Does any variant fix it?\n")
L.append("**No variant gives a uniform, non-degenerate sigma <= 0.03 across both groups and both "
         "shrinkage settings.** V4 (z-score then per-sample L2) is the best practical partial fix for "
         "**class-conditional Mahalanobis**: sigma 0.028 (redrawn) / 0.031 (fixed) under absolute "
         "shrinkage, with mean AUROC rising from 0.742/0.716 to 0.897/0.931. V4 global Mahalanobis is "
         "0.058/0.053, about half the raw 0.126/0.125. But V4 destroys `feat_norm` (constant norm), and "
         "its redrawn class-min sigma rises to 0.057 under relative shrinkage. V1 helps only the redrawn "
         "group; V2 and V3 do not fix the variance (V2 even worsens global Mahalanobis to 0.192/0.162).\n")
L.append("This is consistent with Mahalanobis being affine-invariant: per-dimension z-scoring (V2) "
         "cannot add information. V0 vs V2 global AUROC changes by only 0.002-0.085 (mean 0.035), the "
         "residual coming from the fixed absolute ridge. Per-sample L2 is nonlinear and can change the "
         "metric, which is why V4 helps Mahalanobis, but it erases the magnitude information that "
         "`feat_norm` relies on. The underlying representation drift is not removed; the metric is changed.\n")

L.append("## C. Feat_norm direction flips\n")
L.append("Convention: AUROC = P(score_OOD > score_ID). Raw < 0.5 means OOD scores are lower, i.e. "
         "higher = ID / lower = OOD (the usual feature-norm direction). Raw > 0.5 means higher = OOD "
         "(the direction is flipped).\n")
L.append("| variant | redrawn raw<0.5 / >0.5 / degen | fixed raw<0.5 / >0.5 / degen | redrawn raw values | fixed raw values |")
L.append("|---|---:|---:|---|---|")
for v in variants:
    rr = d["feat_norm_direction_flips"]["redrawn"][v]
    ff = d["feat_norm_direction_flips"]["fixed"][v]
    rv = " / ".join(f3(x) for x in rr["raw_values"])
    fv = " / ".join(f3(x) for x in ff["raw_values"])
    L.append(f"| {vlabels[v]} | {rr['n_below_0.5']} / {rr['n_above_0.5']} / {rr['n_degenerate']} | "
             f"{ff['n_below_0.5']} / {ff['n_above_0.5']} / {ff['n_degenerate']} | {rv} | {fv} |")
L.append("")
L.append("- V0: all 6 seeds have raw AUROC < 0.5, so the usual lower-norm = OOD direction is stable; "
         "the instability is magnitude, not sign. V2 is also 6/6 below 0.5. V3 flips one seed "
         "(s2 ds23, 0.517). V1/V4 are degenerate (constant norm, AUROC 0.5). "
         "The requested count of raw<0.5 is 3/3 for V0 and V2 in both groups; note that under this "
         "convention raw<0.5 is the *usual* lower=OOD direction, not a flip.\n")

L.append("## D. Does CKA predict AUROC stability across seed pairs?\n")
L.append("For each of the 10 seed pairs, correlate pooled CKA with |Delta AUROC|. Negative rho means "
         "higher CKA -> smaller AUROC gap. n=10 pairs, and the pairs share models, so the effective "
         "information is even smaller; treat as descriptive.\n")
L.append("| metric | Spearman rho | p | n |")
L.append("|---|---:|---:|---:|")
name_map = {"feat_norm": "feat_norm (V0)", "mahal_global": "Mahalanobis global (V0)",
            "mahal_class_min": "Mahalanobis class-min (V0)", "mahal_class_pred": "Mahalanobis class-pred (V0)",
            "net_norm": "norm(s)", "net_T": "T", "net_zsum_kappa": "z-sum-kappa",
            "net_energy": "Energy", "net_msp": "MSP"}
for key in ["feat_norm", "mahal_global", "mahal_class_min", "mahal_class_pred",
            "net_norm", "net_T", "net_zsum_kappa", "net_energy", "net_msp"]:
    x = d["cka_vs_abs_delta_auc"][key]
    L.append(f"| {name_map[key]} | {x['spearman_rho']:.3f} | {x['spearman_p']:.3f} | {x['n_pairs']} |")
L.append("")
L.append("- Mahalanobis scores show a strong negative relation (rho -0.818 to -0.830, p 0.003-0.004): "
         "pairs with more similar representations have more similar Mahalanobis AUROCs. Energy/MSP are "
         "weaker (rho -0.527/-0.576, p 0.117/0.082), and score-network geometry is near zero. Feature "
         "norm is uncorrelated (rho 0.139), consistent with CKA being insensitive to the scalar norm. "
         "With n=10 and shared models this is suggestive, not a reliable estimate.\n")

L.append("## Verdict\n")
L.append("- **A: the representation itself differs across seeds.** Pooled CKA mean 0.732 (0.540-0.823); "
         "ID-only CKA 0.889 but OOD-only CKA 0.636. Prediction agreement stays high at 0.891 (0.870-0.917). "
         "Feature scale and within-class scatter drift, while the Fisher ratio stays 0.92-1.03. The drift "
         "is in the geometry, especially for OOD features, not in ID decisions.")
L.append("- **B: no universal post-hoc fix.** V4 (z-score then L2) is a useful partial fix for "
         "class-conditional Mahalanobis (sigma 0.028/0.031 absolute; 0.057/0.032 relative; mean AUROC "
         "0.897/0.931), but it makes `feat_norm` degenerate and is shrinkage-sensitive. V1 is not robust; "
         "V2/V3 do not fix the variance. The drift is not removable by per-dimension affine normalization, "
         "as expected for Mahalanobis; per-sample L2 changes the metric rather than restoring the original "
         "representation.")
L.append("- **C: direction is mostly stable.** V0/V2 are 6/6 lower=OOD; only V3 flips one seed. "
         "The problem is magnitude, not sign.")
L.append("- **D: CKA predicts Mahalanobis AUROC gaps (rho ~-0.82, n=10) but not feature-norm or "
         "score-network geometry.** The n=10 correlation is too small and non-independent to treat as "
         "a calibrated law.")
L.append("")
L.append("**Actionable recommendation:** if a Mahalanobis-style post-hoc score is used, "
         "z-score each feature dimension on ID statistics, then L2-normalize each sample, then use a "
         "class-conditional Mahalanobis distance. Report multi-seed CIs; do not present this as removing "
         "FL-OOD non-reproducibility, and do not use it for norm-based scores.\n")

L.append("## Figures\n")
L.append("- `results/fig_cka_heatmap.png`: 5x5 linear CKA heatmaps for pooled 2k, ID-only 1k, OOD-only 1k; 300 dpi.")
L.append("- `results/fig_normalization_sigma.png`: 3-seed AUROC sigma by variant, redrawn vs fixed, for "
         "feat_norm / Mahalanobis global / Mahalanobis class-min; 300 dpi.")
L.append("")
L.append("## Caveats\n")
L.append("- Fixed 1000 ID + 1000 SVHN; alpha=0.5, 20r, one architecture; 128-d penultimate layer. "
         "CKA/AUROC on the smaller sample differ from full E1, but all models use the same samples.")
L.append("- n=3 per group (std df=2); seed0 shared; CKA pairs are not independent.")
L.append("- Mahalanobis uses ID features, pooled covariance + 1e-3 I; the shrinkage check also reports "
         "1e-3 * trace/d. Class-conditional distances use a shared covariance and class means.")
L.append("- No training; no preserved JSONs or seed-0 folders modified.")
L.append("")

open(os.path.join(R, "cka_normalization.md"), "w", encoding="utf-8").write("\n".join(L))

# ---------------- figures ----------------
# CKA heatmaps
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
for ax, (name, title) in zip(axes, [("pooled", "Pooled 2k (1k ID + 1k OOD)"),
                                    ("id", "ID only (1k)"),
                                    ("ood", "OOD only (1k)")]):
    M = np.array(d["cka"]["matrices"][name])
    im = ax.imshow(M, vmin=0.4, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(tags)))
    ax.set_yticks(range(len(tags)))
    ax.set_xticklabels([labels[t] for t in tags], fontsize=8, rotation=30, ha="right")
    ax.set_yticklabels([labels[t] for t in tags], fontsize=8)
    for i in range(len(tags)):
        for j in range(len(tags)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < 0.7 else "black", fontsize=8)
    ax.set_title(title, fontsize=11)
fig.colorbar(im, ax=axes, shrink=0.8, label="linear CKA")
fig.suptitle("Cross-seed linear CKA of 128-d penultimate features (same images)", fontsize=12)
fig.savefig(os.path.join(R, "fig_cka_heatmap.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# sigma bars
scores = ["feat_norm", "mahal_global", "mahal_class_min"]
colors = ["#4C72B0", "#DD8452", "#55A868"]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)
for ax, (g, title) in zip(axes, [("redrawn", "Redrawn partition (seeds 0/1/2, ds 21/22/23)"),
                                 ("fixed", "Fixed partition (seeds 0/1/2, ds 21)")]):
    x = np.arange(len(variants))
    w = 0.26
    for j, s in enumerate(scores):
        vals = [d["sigma"][g][v][s]["std"] for v in variants]
        ax.bar(x + (j - 1) * w, vals, w, label=score_labels[s], color=colors[j])
    ax.axhline(0.03, color="red", ls="--", lw=1)
    ax.text(4.35, 0.033, "0.03", color="red", fontsize=8, ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([vlabels[v] for v in variants], fontsize=9)
    ax.set_ylabel("3-seed AUROC std")
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, 0.22)
    for xi, v in zip(x, variants):
        if v in ("V1_l2", "V4_z_l2"):
            ax.text(xi - w, 0.004, "deg", rotation=90, fontsize=7, ha="center", va="bottom")
axes[0].legend(fontsize=8, loc="upper right")
fig.suptitle("Post-hoc normalization: does any variant reduce seed variance? (SVHN)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(R, "fig_normalization_sigma.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

print("wrote cka_normalization.md and figures")
print("sizes", os.path.getsize(os.path.join(R, "cka_normalization.md")),
      os.path.getsize(os.path.join(R, "fig_cka_heatmap.png")),
      os.path.getsize(os.path.join(R, "fig_normalization_sigma.png")))
