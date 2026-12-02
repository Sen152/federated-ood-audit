"""Build the 20r->60r/100r training-budget trajectory and the 2x2 figure."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
E1 = os.path.join(R, "traj_e1")

ROUNDS_100 = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
ROUNDS_60 = [10, 20, 30, 40, 50, 60]
SCORES = ["sm_norm", "ratio_T", "zsum_kappa", "energy", "msp"]
LABELS = {"sm_norm": "norm", "ratio_T": "T", "zsum_kappa": "z-sum-kappa",
          "energy": "Energy", "msp": "MSP"}


def load(tag):
    p = os.path.join(E1, f"E1_{tag}.json")
    d = json.load(open(p, encoding="utf-8"))
    return list(d["models"].values())[0]


def build(seed_prefix, rounds):
    out = {}
    for r in rounds:
        m = load(f"{seed_prefix}_r{r}")
        rec = {"round": r, "id_acc": float(m["id_acc"]), "svhn": {}, "cifar100": {}}
        for ood in ["svhn", "cifar100"]:
            for s in SCORES:
                rec[ood][s] = float(m["scores"][ood][s]["auroc"])
        out[r] = rec
    return out


traj = {
    "seed0_100r": build("s0_100r", ROUNDS_100),
    "seed3_60r": build("s3", ROUNDS_60),
    "seed4_60r": build("s4", ROUNDS_60),
}

gaps = {}
for r in ROUNDS_60:
    a = traj["seed3_60r"][r]
    b = traj["seed4_60r"][r]
    c = traj["seed0_100r"][r]
    gaps[r] = {
        "new2": {
            "svhn_norm": float(a["svhn"]["sm_norm"] - b["svhn"]["sm_norm"]),
            "svhn_energy": float(a["svhn"]["energy"] - b["svhn"]["energy"]),
            "c100_norm": float(a["cifar100"]["sm_norm"] - b["cifar100"]["sm_norm"]),
            "c100_energy": float(a["cifar100"]["energy"] - b["cifar100"]["energy"]),
        },
        "all3_spread": {
            "svhn_norm": float(max(x["svhn"]["sm_norm"] for x in (a, b, c)) -
                               min(x["svhn"]["sm_norm"] for x in (a, b, c))),
            "svhn_energy": float(max(x["svhn"]["energy"] for x in (a, b, c)) -
                                 min(x["svhn"]["energy"] for x in (a, b, c))),
            "c100_norm": float(max(x["cifar100"]["sm_norm"] for x in (a, b, c)) -
                               min(x["cifar100"]["sm_norm"] for x in (a, b, c))),
            "c100_energy": float(max(x["cifar100"]["energy"] for x in (a, b, c)) -
                                 min(x["cifar100"]["energy"] for x in (a, b, c))),
        },
    }

# clean-accuracy gains
acc_gains = {}
for key in ["seed0_100r", "seed3_60r", "seed4_60r"]:
    t = traj[key]
    rs = sorted(t)
    acc_gains[key] = {str(r): float(t[r]["id_acc"] - t[rs[i - 1]]["id_acc"])
                      for i, r in enumerate(rs) if i > 0}

doc = {
    "experiment": "convergence_trajectory",
    "meta": {
        "created": "2026-11-29",
        "note": "Training-budget trajectories: seed0 100r, seed3 60r, seed4 60r; "
                "E1 at every 10-round checkpoint. 20r sigma reference from the original 3-seed WRN group.",
        "runs": {
            "seed0_100r": {"folder": "FOOGD_wideresnet", "dataset_seed": 21},
            "seed3_60r": {"folder": "FOOGD_wideresnet_seed3_ds24", "dataset_seed": 24},
            "seed4_60r": {"folder": "FOOGD_wideresnet_seed4_ds25", "dataset_seed": 25},
        },
        "scores": SCORES,
        "sigma_20r_reference": {"svhn_norm": 0.164, "svhn_energy": 0.014},
        "e1_dir": "results/traj_e1",
    },
    "trajectories": traj,
    "gaps": gaps,
    "acc_gains": acc_gains,
}
json.dump(doc, open(os.path.join(R, "convergence_trajectory.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)

# ---------------- figure ----------------
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8})
fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
colors = {"seed0_100r": "#1f77b4", "seed3_60r": "#d62728", "seed4_60r": "#2ca02c"}
markers = {"seed0_100r": "o", "seed3_60r": "s", "seed4_60r": "^"}
labels = {"seed0_100r": "seed0 100r", "seed3_60r": "seed3 60r", "seed4_60r": "seed4 60r"}


def style(ax, title):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.axvspan(18, 22, color="0.85", alpha=0.55, zorder=0)
    ax.grid(alpha=0.25)
    ax.set_xlim(5, 105)
    ax.set_xticks([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("communication rounds")


# (a) clean accuracy
ax = axes[0, 0]
for k in ["seed0_100r", "seed3_60r", "seed4_60r"]:
    t = traj[k]
    rs = sorted(t)
    ax.plot(rs, [t[r]["id_acc"] for r in rs], marker=markers[k], ms=4, lw=1.6,
            color=colors[k], label=labels[k])
style(ax, "(a) ID clean accuracy")
ax.set_ylabel("CIFAR-10 test accuracy")
ax.set_ylim(0.74, 0.90)
ax.legend(loc="lower right", frameon=False)
ax.text(20.8, 0.752, "20r", fontsize=7, color="0.35")

# (b) SVHN norm
ax = axes[0, 1]
for k in ["seed0_100r", "seed3_60r", "seed4_60r"]:
    t = traj[k]
    rs = sorted(t)
    ax.plot(rs, [t[r]["svhn"]["sm_norm"] for r in rs], marker=markers[k], ms=4, lw=1.6,
            color=colors[k], label=labels[k])
style(ax, "(b) SVHN AUROC - feature norm")
ax.set_ylabel("AUROC")
ax.set_ylim(0.60, 1.00)
ax.legend(loc="lower right", frameon=False)
ax.text(20.8, 0.61, "20r", fontsize=7, color="0.35")

# (c) SVHN Energy
ax = axes[1, 0]
for k in ["seed0_100r", "seed3_60r", "seed4_60r"]:
    t = traj[k]
    rs = sorted(t)
    ax.plot(rs, [t[r]["svhn"]["energy"] for r in rs], marker=markers[k], ms=4, lw=1.6,
            color=colors[k], label=labels[k])
style(ax, "(c) SVHN AUROC - Energy")
ax.set_ylabel("AUROC")
ax.set_ylim(0.85, 1.00)
ax.legend(loc="lower right", frameon=False)
ax.text(20.8, 0.855, "20r", fontsize=7, color="0.35")

# (d) seed spread, log scale
ax = axes[1, 1]
rs = ROUNDS_60
new_norm = [abs(gaps[r]["new2"]["svhn_norm"]) for r in rs]
new_energy = [abs(gaps[r]["new2"]["svhn_energy"]) for r in rs]
all_norm = [gaps[r]["all3_spread"]["svhn_norm"] for r in rs]
all_energy = [gaps[r]["all3_spread"]["svhn_energy"] for r in rs]
ax.plot(rs, new_norm, marker="o", ms=4, lw=1.8, color="#1f77b4", label="norm, seeds 3/4")
ax.plot(rs, new_energy, marker="o", ms=4, lw=1.8, color="#ff7f0e", label="Energy, seeds 3/4")
ax.plot(rs, all_norm, marker="o", ms=3, lw=1.2, ls="--", color="#1f77b4", alpha=0.75,
        label="norm, all 3")
ax.plot(rs, all_energy, marker="o", ms=3, lw=1.2, ls="--", color="#ff7f0e", alpha=0.75,
        label="Energy, all 3")
ax.axhspan(0.164 * 0.9, 0.164 * 1.1, color="#1f77b4", alpha=0.08, lw=0)
ax.axhspan(0.014 * 0.85, 0.014 * 1.15, color="#ff7f0e", alpha=0.10, lw=0)
ax.axhline(0.164, color="#1f77b4", ls=":", lw=1.4)
ax.axhline(0.014, color="#ff7f0e", ls=":", lw=1.4)
ax.text(8, 0.25, "20r sigma norm 0.164", color="#1f77b4", fontsize=7)
ax.text(8, 0.0165, "20r sigma Energy 0.014", color="#ff7f0e", fontsize=7)
style(ax, "(d) seed spread (max - min)")
ax.set_ylabel("AUROC spread (log scale)")
ax.set_yscale("log")
ax.set_ylim(2e-4, 0.35)
ax.set_xlim(5, 105)
ax.axvspan(60, 105, color="0.93", alpha=0.7, zorder=0)
ax.text(82, 0.0006, "seed0 only\nafter 60r", ha="center", fontsize=7, color="0.35")
ax.legend(loc="lower left", frameon=False, ncol=2, columnspacing=1.0)
ax.text(20.8, 0.00055, "20r", fontsize=7, color="0.35")

fig.suptitle("Training budget vs OOD stability (WRN-40-2, alpha=0.5, redrawn partitions)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.97])
outfig = os.path.join(R, "fig_training_budget.png")
fig.savefig(outfig, dpi=300, bbox_inches="tight")
plt.close(fig)

print("wrote convergence_trajectory.json and", outfig)
print("gaps r20", gaps[20])
print("gaps r60", gaps[60])
print("gaps r30", gaps[30])
print("gaps r40", gaps[40])
