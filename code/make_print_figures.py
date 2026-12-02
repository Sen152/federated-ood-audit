"""Re-render the 7 paper figures at final DMKD/Springer print width.

Width 6.85 in (17.4 cm), 400 dpi PNG, all fonts >= 8 pt.
Reads the SAME JSONs in ../results as the original scripts; no values change.
Writes into this folder, never into results/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
R = os.path.join(ROOT, "results")
W = 6.85
DPI = 400

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 10,
    "axes.linewidth": 1.0,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "savefig.dpi": DPI,
})


def load(name):
    with open(os.path.join(R, name), encoding="utf-8") as f:
        return json.load(f)


def save(fig, name):
    p = os.path.join(HERE, name)
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("wrote", name, os.path.getsize(p))


# ---------------------------------------------------------------- 1. seed variance
def fig_seed_variance():
    d = load("seed_variance.json")
    alphas = ["0.5", "0.2", "0.1"]
    scores = [("energy", "Energy"), ("sm_norm", "norm"),
              ("ratio_T", "T"), ("zsum_kappa", "z-sum-kappa")]
    oods = [("svhn", "SVHN"), ("cifar100", "CIFAR100")]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    markers = ["o", "s", "^"]
    dx = [-0.03, 0.0, 0.03]

    fig, axes = plt.subplots(2, 4, figsize=(W, 4.8), sharey=True,
                             constrained_layout=True)
    for r, (ood, oname) in enumerate(oods):
        for c, (score, sname) in enumerate(scores):
            ax = axes[r, c]
            means = []
            for ai, a in enumerate(alphas):
                vals = d["alphas"][a]["summary"][ood][score]["auroc_values"]
                for si, v in enumerate(vals):
                    ax.plot(ai + dx[si], v, marker=markers[si], ms=4.5,
                            color=colors[si], ls="none", zorder=3)
                means.append(float(np.mean(vals)))
            ax.plot(range(len(alphas)), means, color="black", lw=1.4,
                    marker="none", zorder=2)
            ax.set_xticks(range(len(alphas)))
            ax.set_xticklabels(alphas)
            ax.set_xlim(-0.35, len(alphas) - 0.65)
            ax.set_ylim(0.25, 1.02)
            ax.set_yticks([0.4, 0.6, 0.8, 1.0])
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_title(f"{sname}\n{oname}")
            ax.set_xlabel("alpha")
            if c == 0:
                ax.set_ylabel("AUROC")

    handles = [Line2D([], [], marker=markers[i], color=colors[i], ls="none",
                      ms=5, label=f"seed {i}") for i in range(3)]
    fig.legend(handles=handles, ncol=3, loc="outside lower center",
               frameon=False, handletextpad=0.3, columnspacing=2.0)
    fig.suptitle("Seed variance of OOD AUROC "
                 "(points = seeds; black line = 3-seed mean)")
    save(fig, "fig_seed_variance.png")


# ---------------------------------------------------------------- 2. seed variance bars
def fig_seed_variance_bars():
    d = load("seed_variance.json")
    scores = [("energy", "Energy"), ("sm_norm", "norm"),
              ("ratio_T", "T"), ("zsum_kappa", "z-sum-kappa")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), sharey=True,
                             constrained_layout=True)
    colors = ["#1f77b4", "#ff7f0e"]
    for ax, (ood, oname) in zip(axes, [("svhn", "SVHN"), ("cifar100", "CIFAR100")]):
        x = np.arange(len(scores))
        w = 0.36
        for j, (a, alab) in enumerate([("0.5", "alpha=0.5"), ("0.1", "alpha=0.1")]):
            means = [d["alphas"][a]["summary"][ood][s]["auroc_mean"] for s, _ in scores]
            stds = [d["alphas"][a]["summary"][ood][s]["auroc_std"] for s, _ in scores]
            ax.bar(x + (j - 0.5) * w, means, w, yerr=stds, capsize=2.5,
                   label=alab, color=colors[j], ecolor="black",
                   error_kw={"elinewidth": 1.0, "capthick": 1.0})
        ax.set_xticks(x)
        ax.set_xticklabels([n for _, n in scores])
        ax.set_ylim(0.2, 1.0)
        ax.set_yticks(np.arange(0.2, 1.01, 0.1))
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_title(oname)
        ax.set_ylabel("AUROC")
        ax.legend(loc="upper right", framealpha=0.9)
    fig.suptitle("AUROC mean +/- seed std at alpha=0.5 and 0.1")
    save(fig, "fig_seed_variance_bars.png")


# ---------------------------------------------------------------- 3. training budget
def fig_training_budget():
    d = load("convergence_trajectory.json")
    traj = d["trajectories"]
    gaps = d["gaps"]
    colors = {"seed0_100r": "#1f77b4", "seed3_60r": "#d62728",
              "seed4_60r": "#2ca02c"}
    markers = {"seed0_100r": "o", "seed3_60r": "s", "seed4_60r": "^"}
    labels = {"seed0_100r": "seed0 100r", "seed3_60r": "seed3 60r",
              "seed4_60r": "seed4 60r"}
    rounds60 = [10, 20, 30, 40, 50, 60]

    def style(ax, title):
        ax.set_title(title, loc="left", fontweight="bold")
        ax.axvspan(18, 22, color="0.85", alpha=0.55, zorder=0)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_xlim(5, 105)
        ax.set_xticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        ax.set_xlabel("communication rounds")

    fig, axes = plt.subplots(2, 2, figsize=(W, 5.8), constrained_layout=True)

    ax = axes[0, 0]
    for k in labels:
        t = traj[k]
        rs = sorted(t, key=int)
        ax.plot([int(r) for r in rs], [t[r]["id_acc"] for r in rs],
                marker=markers[k], ms=4, lw=1.4, color=colors[k], label=labels[k])
    style(ax, "(a) ID clean accuracy")
    ax.set_ylabel("CIFAR-10 test accuracy")
    ax.set_ylim(0.74, 0.90)
    ax.legend(loc="lower right", frameon=False)
    ax.text(20.8, 0.752, "20r", fontsize=8, color="0.35")

    ax = axes[0, 1]
    for k in labels:
        t = traj[k]
        rs = sorted(t, key=int)
        ax.plot([int(r) for r in rs], [t[r]["svhn"]["sm_norm"] for r in rs],
                marker=markers[k], ms=4, lw=1.4, color=colors[k], label=labels[k])
    style(ax, "(b) SVHN AUROC - feature norm")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.60, 1.00)
    ax.legend(loc="lower right", frameon=False)
    ax.text(20.8, 0.61, "20r", fontsize=8, color="0.35")

    ax = axes[1, 0]
    for k in labels:
        t = traj[k]
        rs = sorted(t, key=int)
        ax.plot([int(r) for r in rs], [t[r]["svhn"]["energy"] for r in rs],
                marker=markers[k], ms=4, lw=1.4, color=colors[k], label=labels[k])
    style(ax, "(c) SVHN AUROC - Energy")
    ax.set_ylabel("AUROC")
    ax.set_ylim(0.85, 1.00)
    ax.legend(loc="lower right", frameon=False)
    ax.text(20.8, 0.855, "20r", fontsize=8, color="0.35")

    ax = axes[1, 1]
    rs = rounds60
    new_norm = [abs(gaps[str(r)]["new2"]["svhn_norm"]) for r in rs]
    new_energy = [abs(gaps[str(r)]["new2"]["svhn_energy"]) for r in rs]
    all_norm = [gaps[str(r)]["all3_spread"]["svhn_norm"] for r in rs]
    all_energy = [gaps[str(r)]["all3_spread"]["svhn_energy"] for r in rs]
    ax.plot(rs, new_norm, marker="o", ms=4, lw=1.6, color="#1f77b4",
            label="norm, seeds 3/4")
    ax.plot(rs, new_energy, marker="o", ms=4, lw=1.6, color="#ff7f0e",
            label="Energy, seeds 3/4")
    ax.plot(rs, all_norm, marker="o", ms=4, lw=1.1, ls="--", color="#1f77b4",
            alpha=0.75, label="norm, all 3")
    ax.plot(rs, all_energy, marker="o", ms=4, lw=1.1, ls="--", color="#ff7f0e",
            alpha=0.75, label="Energy, all 3")
    ax.axhspan(0.164 * 0.9, 0.164 * 1.1, color="#1f77b4", alpha=0.08, lw=0)
    ax.axhspan(0.014 * 0.85, 0.014 * 1.15, color="#ff7f0e", alpha=0.10, lw=0)
    ax.axhline(0.164, color="#1f77b4", ls=":", lw=1.2)
    ax.axhline(0.014, color="#ff7f0e", ls=":", lw=1.2)
    ax.text(8, 0.25, "20r sigma norm 0.164", color="#1f77b4", fontsize=8)
    ax.text(8, 0.0052, "20r sigma Energy 0.014", color="#ff7f0e", fontsize=8)
    style(ax, "(d) seed spread (max - min)")
    ax.set_ylabel("AUROC spread (log scale)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 0.35)
    ax.set_xlim(5, 105)
    ax.axvspan(60, 105, color="0.93", alpha=0.7, zorder=0)
    ax.text(82, 0.00015, "seed0 only\nafter 60r", ha="center", fontsize=8,
            color="0.35")
    handles, hlabels = ax.get_legend_handles_labels()
    ax.text(20.8, 0.00018, "20r", fontsize=8, color="0.35")
    fig.legend(handles, hlabels, ncol=4, loc="outside lower center",
               frameon=False, handletextpad=0.4, columnspacing=1.4)

    fig.suptitle("Training budget vs OOD stability "
                 "(WRN-40-2, alpha=0.5, redrawn partitions)")
    save(fig, "fig_training_budget.png")


# ---------------------------------------------------------------- 4. CKA heatmap
def fig_cka_heatmap():
    d = load("cka_normalization.json")
    tags = d["cka"]["tags"]
    labels = {"s0": "s0", "s1_ds22": "s1 ds22", "s2_ds23": "s2 ds23",
              "s1_fixed": "s1 fix21", "s2_fixed": "s2 fix21"}
    panels = [("pooled", "Pooled 2k\n(1k ID + 1k OOD)"),
              ("id", "ID only\n(1k)"),
              ("ood", "OOD only\n(1k)")]

    fig, axes = plt.subplots(1, 3, figsize=(W, 2.85), constrained_layout=True)
    for ax, (name, title) in zip(axes, panels):
        M = np.array(d["cka"]["matrices"][name])
        im = ax.imshow(M, vmin=0.4, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(tags)))
        ax.set_yticks(range(len(tags)))
        ax.set_xticklabels([labels[t] for t in tags], fontsize=8, rotation=35,
                           ha="right")
        ax.set_yticklabels([labels[t] for t in tags], fontsize=8)
        for i in range(len(tags)):
            for j in range(len(tags)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="white" if M[i, j] < 0.7 else "black", fontsize=8)
        ax.set_title(title)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("linear CKA", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle("Cross-seed linear CKA of 128-d penultimate features "
                 "(same images)")
    save(fig, "fig_cka_heatmap.png")


# ---------------------------------------------------------------- 5. normalization sigma
def fig_normalization_sigma():
    d = load("cka_normalization.json")
    scores = ["feat_norm", "mahal_global", "mahal_class_min"]
    score_labels = {"feat_norm": "feat_norm",
                    "mahal_global": "Mahalanobis global",
                    "mahal_class_min": "Mahalanobis class-min"}
    colors = ["#4C72B0", "#DD8452", "#55A868"]
    variants = d["meta"]["variants"]
    vlabels = {"V0_raw": "V0 raw", "V1_l2": "V1 L2", "V2_z": "V2 z-score",
               "V3_l2_z": "V3 L2+z", "V4_z_l2": "V4 z+L2"}

    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5), sharey=True,
                             constrained_layout=True)
    for ax, (g, title) in zip(axes, [
            ("redrawn", "Redrawn partition\n(seeds 0/1/2, ds 21/22/23)"),
            ("fixed", "Fixed partition\n(seeds 0/1/2, ds 21)")]):
        x = np.arange(len(variants))
        w = 0.26
        for j, s in enumerate(scores):
            vals = [d["sigma"][g][v][s]["std"] for v in variants]
            ax.bar(x + (j - 1) * w, vals, w, label=score_labels[s],
                   color=colors[j])
        ax.axhline(0.03, color="red", ls="--", lw=1.0)
        ax.text(4.35, 0.033, "0.03", color="red", fontsize=8, ha="right")
        ax.set_xticks(x)
        ax.set_xticklabels([vlabels[v] for v in variants], fontsize=8,
                           rotation=20, ha="right")
        ax.set_ylabel("3-seed AUROC std")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_ylim(0, 0.22)
        for xi, v in zip(x, variants):
            if v in ("V1_l2", "V4_z_l2"):
                ax.text(xi - w, 0.004, "deg", rotation=90, fontsize=8,
                        ha="center", va="bottom")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[j]) for j in range(3)]
    fig.legend(handles, [score_labels[s] for s in scores], ncol=3,
               loc="outside lower center", frameon=False,
               handletextpad=0.4, columnspacing=1.6)
    fig.suptitle("Post-hoc normalization: does any variant reduce seed "
                 "variance? (SVHN)")
    save(fig, "fig_normalization_sigma.png")


# ---------------------------------------------------------------- 6. score ordering heatmap
def fig_score_ordering_heatmap():
    d = load("score_ordering_mechanism.json")
    cs = d["cross_seed_spearman"]
    order = [("energy", "Energy"), ("msp", "MSP"), ("norm", "norm(s)"),
             ("T", "T"), ("zsum_kappa", "z-sum-kappa")]
    tags = ["s0", "s1_ds22", "s2_ds23", "s1_fixed", "s2_fixed"]
    labels = {"s0": "s0", "s1_ds22": "s1 ds22", "s2_ds23": "s2 ds23",
              "s1_fixed": "s1 fix21", "s2_fixed": "s2 fix21"}
    idx = {t: i for i, t in enumerate(tags)}

    fig = plt.figure(figsize=(W, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.055])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[1, 0]),
            fig.add_subplot(gs[1, 1])]
    cax = fig.add_subplot(gs[:, 3])
    im = None
    for i, (ax, (key, title)) in enumerate(zip(axes, order)):
        M = np.eye(len(tags))
        for pair, rec in cs[key].items():
            a, b = pair.split("|")
            M[idx[a], idx[b]] = rec["pooled"]
            M[idx[b], idx[a]] = rec["pooled"]
        im = ax.imshow(M, vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_xticks(range(len(tags)))
        ax.set_yticks(range(len(tags)))
        ax.set_xticklabels([labels[t] for t in tags], fontsize=8, rotation=35,
                           ha="right")
        if i in (0, 3):
            ax.set_yticklabels([labels[t] for t in tags], fontsize=8)
        else:
            ax.set_yticklabels([])
        for r in range(len(tags)):
            for c in range(len(tags)):
                ax.text(c, r, f"{M[r, c]:.2f}", ha="center", va="center",
                        color="white" if M[r, c] < 0.55 else "black",
                        fontsize=8)
        ax.set_title(title)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("pooled ID+OOD Spearman", fontsize=8)
    cb.ax.tick_params(labelsize=8)
    fig.suptitle("Cross-seed Spearman of score vectors "
                 "(same 1000 ID + 1000 SVHN samples)")
    save(fig, "fig_score_ordering_heatmap.png")


# ---------------------------------------------------------------- 7. representation vs score sigma
def fig_representation_vs_score_sigma():
    cka = load("cka_normalization.json")["sigma"]
    so = load("score_ordering_mechanism.json")["sigma"]
    cats = ["feat_norm", "Mahalanobis global", "Mahalanobis predicted class",
            "Mahal. min class", "norm(s)", "T", "z-sum-kappa", "Energy", "MSP"]
    fixed, redrawn = [], []
    for c in ["feat_norm", "mahal_global", "mahal_class_pred", "mahal_class_min"]:
        fixed.append(cka["fixed"]["V0_raw"][c]["std"])
        redrawn.append(cka["redrawn"]["V0_raw"][c]["std"])
    for key in ["norm", "T", "zsum_kappa", "energy", "msp"]:
        fixed.append(so["fixed"][key]["std"])
        redrawn.append(so["redrawn"][key]["std"])

    fig, ax = plt.subplots(figsize=(W, 3.85), constrained_layout=True)
    x = np.arange(len(cats))
    w = 0.4
    ax.bar(x - w / 2, fixed, w, label="fixed partition", color="#1f77b4")
    ax.bar(x + w / 2, redrawn, w, label="redrawn partition", color="#ff7f0e")
    ax.axvline(3.5, color="black", ls="--", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=32, ha="right", fontsize=8)
    ax.set_ylabel("3-seed AUROC std")
    ax.set_ylim(0, 0.19)
    ax.set_yticks(np.arange(0.0, 0.181, 0.02))
    ax.grid(axis="y", alpha=0.25, lw=0.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#1f77b4", "#ff7f0e")]
    fig.legend(handles, ["fixed partition", "redrawn partition"], ncol=2,
               loc="outside lower center", frameon=False,
               handletextpad=0.4, columnspacing=1.6)
    ax.set_title("Seed variance: representation scores vs score-network/logit "
                 "scores (alpha=0.5, 20r)")
    ax.text(0.18, 0.955, "representation-based", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8)
    ax.text(0.78, 0.955, "score-network / logits", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=8)
    save(fig, "fig_representation_vs_score_sigma.png")


if __name__ == "__main__":
    fig_seed_variance()
    fig_seed_variance_bars()
    fig_training_budget()
    fig_cka_heatmap()
    fig_normalization_sigma()
    fig_score_ordering_heatmap()
    fig_representation_vs_score_sigma()
    print("all figures at", W, "in,", DPI, "dpi")
