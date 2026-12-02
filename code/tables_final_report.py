"""Render results/TABLES_FINAL.md from tables_final.json."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
d = json.load(open(os.path.join(R, "tables_final.json"), encoding="utf-8"))


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


def pm(mean, sd):
    return f"{mean:.3f} ± {sd:.3f}"


def raw3(vals):
    return " / ".join(f3(v) for v in vals)


L = []
L.append("# Camera-ready tables — federated OOD reproducibility audit\n")
L.append("All values are loaded from existing JSONs; no training and no re-inference. "
         "The machine-readable version is `results/tables_final.json`; every row there carries a `source` field. "
         "SD is the sample standard deviation (ddof=1) over three seeds unless stated otherwise.\n")
L.append("**ID accuracy context.** 20r WRN, α=0.5: 0.8455 ± 0.0011; α=0.2: 0.6919 ± 0.0375; "
         "α=0.1: 0.5088 ± 0.1122 (3 seeds). 60r checkpoint block (s0/s3/s4): 0.8615 / 0.8767 / 0.8852. "
         "ResNet18 20r, α=0.5: 0.7780 / 0.7716 / 0.7775.\n")

L.append("## Table 1 — Master AUROC variance table\n")
L.append("**How to read.** Rows are the 20r WRN-40-2 result; columns are the three independently drawn "
         "client partitions (seeds 0/1/2, dataset_seed 21/22/23). `mean ± SD` is across those three values. "
         "The 60r block is deliberately separate: it uses seeds 0/3/4 at round 60 (seed0 is the 100r run at r60), "
         "so it is not a fourth/fifth draw of the 20r table. The ResNet18 block is a separate backbone at α=0.5. "
         "AUROC is the raw metric (direction not flipped); higher is better.\n")

L.append("### 1A. WRN-40-2, 20r, 3 seeds (54 rows)\n")
L.append("| α | OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |")
L.append("|---:|---|---|---:|---:|---:|---:|")
for r in d["table1_auroc"]["20r"]:
    L.append(f"| {r['alpha']} | {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

L.append("### 1B. 60r checkpoint block, α=0.5, seeds 0/3/4 (10 rows)\n")
L.append("**How to read.** Separate from 1A. seed0 is from the 100r run at round 60; seeds 3/4 are from the "
         "60r runs. The trajectory evaluated only norm, T, z-sum-κ, Energy and MSP; the other four scores are "
         "not available at 60r and are listed under missing cells, not filled.\n")
L.append("| OOD | score | r60 s0 | r60 s3 | r60 s4 | mean ± SD |")
L.append("|---|---|---:|---:|---:|---:|")
for r in d["table1_auroc"]["60r"]:
    L.append(f"| {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

L.append("### 1C. ResNet18, 20r, α=0.5, 3 seeds (18 rows)\n")
L.append("**How to read.** Separate backbone; do not compare AUROC levels with WRN (ResNet is not accuracy-matched). "
         "The variance structure is the object of comparison.\n")
L.append("| OOD | score | r0 | r1 | r2 | mean ± SD |")
L.append("|---|---|---:|---:|---:|---:|")
for r in d["table1_auroc"]["resnet"]:
    L.append(f"| {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

L.append("## Table 2 — FPR95 appendix\n")
L.append("**How to read.** Same structure as Table 1, but FPR at 95% TPR (lower is better). "
         "A value near 0 means the detector almost never alarms at the 95% TPR threshold; a value near 1 means "
         "it almost always alarms. Per-seed values are kept so these degenerate regimes are visible, "
         "not hidden by a mean. 60r FPR95 is read from `results/traj_e1/E1_*_r60.json` because "
         "`convergence_trajectory.json` stores AUROC only.\n")

L.append("### 2A. WRN-40-2, 20r, 3 seeds (54 rows)\n")
L.append("| α | OOD | score | seed 0 | seed 1 | seed 2 | mean ± SD |")
L.append("|---:|---|---|---:|---:|---:|---:|")
for r in d["table2_fpr95"]["20r"]:
    L.append(f"| {r['alpha']} | {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

L.append("### 2B. 60r checkpoint block, α=0.5, seeds 0/3/4 (10 rows)\n")
L.append("| OOD | score | r60 s0 | r60 s3 | r60 s4 | mean ± SD |")
L.append("|---|---|---:|---:|---:|---:|")
for r in d["table2_fpr95"]["60r"]:
    L.append(f"| {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

L.append("### 2C. ResNet18, 20r, α=0.5, 3 seeds (18 rows)\n")
L.append("| OOD | score | r0 | r1 | r2 | mean ± SD |")
L.append("|---|---|---:|---:|---:|---:|")
for r in d["table2_fpr95"]["resnet"]:
    L.append(f"| {r['ood']} | {r['score']} | " + raw3(r["raw"]) + f" | {pm(r['mean'], r['sd'])} |")
L.append("")

chi = d["meta"]["chi2"]
L.append("## Table 3 — Sigma with χ² uncertainty\n")
L.append(f"**How to read.** σ is the sample SD over n=3 seeds. The 95% CI uses "
         f"`[σ·sqrt((n−1)/χ²_0.975,2), σ·sqrt((n−1)/χ²_0.025,2)]` with "
         f"χ²_0.975,2={chi['q975']:.4f}, χ²_0.025,2={chi['q025']:.4f}. "
         f"For n=3 this is exactly **0.521·σ to 6.285·σ**. "
         "The interval is enormous: n=3 cannot pin σ down. Range is max−min of the three values; "
         "CV is σ/mean. Treat σ as an order-of-magnitude estimate, not a precise variance.\n")
L.append("| α | OOD | score | mean | σ | 95% CI for σ | range | CV |")
L.append("|---:|---|---|---:|---:|---|---:|---:|")
for r in d["table3_sigma_ci"]:
    L.append(f"| {r['alpha']} | {r['ood']} | {r['score']} | {f3(r['mean'])} | {f4(r['sigma'])} | "
             f"[{f4(r['ci_low'])}, {f4(r['ci_high'])}] | {f4(r['range'])} | {f3(r['cv'])} |")
L.append("")

L.append("## Table 4 — MDD and seeds needed for Δ=0.02\n")
L.append("**How to read.** Minimum detectable difference at 80% power and two-sided α=0.05: "
         "`MDD = (z₀.₉₇₅+z₀.₈)·σ·sqrt(2/n)`. `seeds for 0.02` is the number of runs needed to detect a "
         "0.02 AUROC difference at that power. Values are from `measurement_rigor.json`; σ is the 3-seed "
         "sample SD. The table is the price of a small-AUROC claim, not a recommendation to run thousands of seeds.\n")
L.append("| α | OOD | score | σ | MDD n=3 | MDD n=5 | MDD n=10 | seeds for 0.02 |")
L.append("|---:|---|---|---:|---:|---:|---:|---:|")
for r in d["table4_mdd"]:
    L.append(f"| {r['alpha']} | {r['ood']} | {r['score']} | {f4(r['sigma'])} | {f3(r['mdd_n3'])} | "
             f"{f3(r['mdd_n5'])} | {f3(r['mdd_n10'])} | {r['n_for_delta_0.02']} |")
L.append("")

L.append("## Table 5 — Literature audit (10 FL-OOD/open-set papers)\n")
L.append("**How to read.** The core 10-paper audit from `results/literature_reproducibility.md`. "
         "`[V]` = full text read; cells marked `unverified` were not established by the audit. "
         "`main table single-number?` refers to whether the headline comparison table gives a point estimate "
         "without dispersion. `partition varied?` is the question this paper adds; most papers do not state it. "
         "The source file also lists three metadata-only papers (FedGSV, FOOD, OE-in-FL) that are excluded from "
         "this 10-row core because full text was not obtained.\n")
L.append("| # | paper | venue/year | OOD task | seeds reported? | ± reported and over what | main table single-number? | partition varied? | notes / verification |")
L.append("|---:|---|---|---|---|---|---|---|---|")
for r in d["table5_literature"]:
    L.append(f"| {r['n']} | {r['paper']} | {r['venue']} | {r['task']} | {r['seeds']} | {r['dispersion']} | "
             f"{r['single']} | {r['partition']} | {r['notes']} |")
L.append("")

L.append("## Table 6 — 2×2 measurability summary\n")
L.append("**How to read.** Each cell is the maximum 3-seed σ over the seven geometry scores or the two logit "
         "scores at α=0.5, 20r. `ratio` is geometry/logit for that OOD distance and backbone; logit rows are the "
         "reference (ratio 1.0). `reproducible?` is a qualitative verdict, not a formal test: far geometry fails, "
         "far logit passes, near geometry is borderline, near logit passes.\n")
L.append("| cell | WRN σ | ResNet σ | WRN ratio | ResNet ratio | reproducible? |")
L.append("|---|---:|---:|---:|---:|---|")
for r in d["table6_2x2"]:
    L.append(f"| {r['cell']} | {f3(r['wrn_sigma'])} | {f3(r['resnet_sigma'])} | "
             f"{r['wrn_ratio']:.1f}× | {r['resnet_ratio']:.1f}× | {r['verdict']} |")
L.append("")

L.append("## Source audit, missing cells, and row counts\n")
L.append("**Numeric audit (max absolute difference).** All checks below are zero at JSON precision: "
         "`seed_variance.json` vs `E1_seed1_all.json`/`E1_seed2_all.json`/`E1_a*_20r.json`; "
         "`measurement_rigor.json` σ vs `seed_variance.json` σ; "
         "`convergence_trajectory.json` r60 AUROC vs `traj_e1/E1_*_r60.json`; "
         "ResNet mean/SD vs its own raw values. No numeric inconsistency was found.\n")
L.append("**Missing cells (not filled):**\n")
for m in d["meta"]["missing_cells"]:
    L.append(f"- {m}")
L.append("")
L.append("**Unverified cells:**\n")
for m in d["meta"]["unverified_cells"]:
    L.append(f"- {m}")
L.append("")
L.append("**Row counts:** Table 1 = 82 data rows (54 + 10 + 18); Table 2 = 82 (54 + 10 + 18); "
         "Table 3 = 54; Table 4 = 54; Table 5 = 10; Table 6 = 4. Total = 286 data rows.\n")

L.append("## Table index\n")
L.append("| table | content | data rows | source |")
L.append("|---|---|---:|---|")
L.append("| 1 | AUROC master variance | 82 | `seed_variance.json`, `convergence_trajectory.json`, `resnet_generality.json` |")
L.append("| 2 | FPR95 appendix | 82 | same + `traj_e1/*_r60.json` |")
L.append("| 3 | σ with χ² CI | 54 | `seed_variance.json` |")
L.append("| 4 | MDD / seeds for 0.02 | 54 | `measurement_rigor.json` |")
L.append("| 5 | literature audit | 10 | `literature_reproducibility.md` |")
L.append("| 6 | 2×2 measurability | 4 | `resnet_generality.json` |")

open(os.path.join(R, "TABLES_FINAL.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote TABLES_FINAL.md", len("\n".join(L)), "chars")
