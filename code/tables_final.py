"""Build camera-ready tables from existing JSONs (no training, no inference)."""
import json
import math
import os

import numpy as np
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

ALPHAS = ["0.5", "0.2", "0.1"]
SCORES = ["sm_norm", "trace_raw", "raw_sum", "zsum", "zsum_kappa",
          "ratio_T", "ratio_T_kde", "energy", "msp"]
LABELS = {"sm_norm": "norm", "trace_raw": "trJ", "raw_sum": "raw sum",
          "zsum": "z-sum raw", "zsum_kappa": "z-sum kappa",
          "ratio_T": "T", "ratio_T_kde": "T+KDE", "energy": "Energy", "msp": "MSP"}
TRAJ_SCORES = ["sm_norm", "ratio_T", "zsum_kappa", "energy", "msp"]
OODS = ["svhn", "cifar100"]
OOD_LABEL = {"svhn": "SVHN", "cifar100": "C100"}

seed = json.load(open(os.path.join(R, "seed_variance.json"), encoding="utf-8"))
res = json.load(open(os.path.join(R, "resnet_generality.json"), encoding="utf-8"))
traj = json.load(open(os.path.join(R, "convergence_trajectory.json"), encoding="utf-8"))
meas = json.load(open(os.path.join(R, "measurement_rigor.json"), encoding="utf-8"))

n = 3
chi_lo = math.sqrt((n - 1) / chi2.ppf(0.975, n - 1))
chi_hi = math.sqrt((n - 1) / chi2.ppf(0.025, n - 1))

doc = {
    "experiment": "tables_final",
    "meta": {
        "created": "2026-11-29",
        "note": "Camera-ready tables; all values loaded from existing JSONs. No training or re-inference.",
        "sources": [
            "results/seed_variance.json",
            "results/E1_seed1_all.json",
            "results/E1_seed2_all.json",
            "results/resnet_generality.json",
            "results/convergence_trajectory.json",
            "results/measurement_rigor.json",
            "results/traj_e1/E1_s0_100r_r60.json",
            "results/traj_e1/E1_s3_r60.json",
            "results/traj_e1/E1_s4_r60.json",
            "results/literature_reproducibility.md",
        ],
        "conventions": {
            "alpha_20r": "20r paper-recipe WRN-40-2; seeds 0/1/2 with dataset_seed 21/22/23; mean and sample SD across 3 seeds.",
            "alpha_60r": "round-60 checkpoint block; seed0 from the 100r run at r60, seeds3/4 from 60r runs; NOT the 20r seed set.",
            "resnet": "ResNet18 20r, alpha=0.5, seeds 0/1/2 with dataset_seed 21/22/23.",
            "fpr95": "FPR at 95% TPR; lower is better. Values near 0 mean 'never alarm'; values near 1 mean 'always alarm'.",
            "sigma_ci": "chi-square interval with df=n-1=2; factors computed below.",
            "mdd": "minimum detectable difference at 80% power, alpha=0.05, two-sided; n_for_delta_0.02 is seeds needed to detect 0.02.",
        },
        "chi2": {
            "df": 2,
            "q975": float(chi2.ppf(0.975, 2)),
            "q025": float(chi2.ppf(0.025, 2)),
            "sigma_to_ci_low": float(chi_lo),
            "sigma_to_ci_high": float(chi_hi),
        },
        "row_counts": {},
        "missing_cells": [],
        "unverified_cells": [],
        "inconsistencies": {},
    },
}

# ---------------- Table 1: AUROC ----------------
t1_20 = []
for a in ALPHAS:
    for ood in OODS:
        for s in SCORES:
            x = seed["alphas"][a]["summary"][ood][s]
            t1_20.append({
                "alpha": float(a), "ood": OOD_LABEL[ood], "score": LABELS[s],
                "raw": [float(v) for v in x["auroc_values"]],
                "mean": float(x["auroc_mean"]), "sd": float(x["auroc_std"]),
                "source": "results/seed_variance.json",
            })

t1_60 = []
for ood in OODS:
    for s in TRAJ_SCORES:
        vals = [float(traj["trajectories"][k]["60"][ood][s])
                for k in ["seed0_100r", "seed3_60r", "seed4_60r"]]
        t1_60.append({
            "alpha": 0.5, "ood": OOD_LABEL[ood], "score": LABELS[s],
            "raw": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "source": "results/convergence_trajectory.json",
        })

t1_res = []
for ood in OODS:
    for s in SCORES:
        x = res["e1"]["resnet"][ood][s]
        t1_res.append({
            "alpha": 0.5, "ood": OOD_LABEL[ood], "score": LABELS[s],
            "raw": [float(v) for v in x["auroc_values"]],
            "mean": float(x["auroc_mean"]), "sd": float(x["auroc_std"]),
            "source": "results/resnet_generality.json",
        })

doc["table1_auroc"] = {"20r": t1_20, "60r": t1_60, "resnet": t1_res}

# ---------------- Table 2: FPR95 ----------------
t2_20 = []
for a in ALPHAS:
    for ood in OODS:
        for s in SCORES:
            x = seed["alphas"][a]["summary"][ood][s]
            t2_20.append({
                "alpha": float(a), "ood": OOD_LABEL[ood], "score": LABELS[s],
                "raw": [float(v) for v in x["fpr95_values"]],
                "mean": float(x["fpr95_mean"]), "sd": float(x["fpr95_std"]),
                "source": "results/seed_variance.json",
            })

t2_60 = []
for ood in OODS:
    for s in TRAJ_SCORES:
        vals = []
        for tag in ["s0_100r", "s3", "s4"]:
            d = json.load(open(os.path.join(R, "traj_e1", f"E1_{tag}_r60.json"), encoding="utf-8"))
            m = list(d["models"].values())[0]
            vals.append(float(m["scores"][ood][s]["fpr95"]))
        t2_60.append({
            "alpha": 0.5, "ood": OOD_LABEL[ood], "score": LABELS[s],
            "raw": vals, "mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)),
            "source": "results/traj_e1/E1_{s0_100r,s3,s4}_r60.json",
        })

t2_res = []
for ood in OODS:
    for s in SCORES:
        x = res["e1"]["resnet"][ood][s]
        t2_res.append({
            "alpha": 0.5, "ood": OOD_LABEL[ood], "score": LABELS[s],
            "raw": [float(v) for v in x["fpr95_values"]],
            "mean": float(x["fpr95_mean"]), "sd": float(x["fpr95_std"]),
            "source": "results/resnet_generality.json",
        })

doc["table2_fpr95"] = {"20r": t2_20, "60r": t2_60, "resnet": t2_res}

# ---------------- Table 3: sigma with chi-square CI ----------------
t3 = []
for row in t1_20:
    raw = np.array(row["raw"], dtype=float)
    mu = float(raw.mean())
    sd = float(raw.std(ddof=1))
    t3.append({
        "alpha": row["alpha"], "ood": row["ood"], "score": row["score"],
        "n": n, "mean": mu, "sigma": sd,
        "ci_low": sd * chi_lo, "ci_high": sd * chi_hi,
        "range": float(raw.max() - raw.min()),
        "cv": sd / mu if mu != 0 else None,
        "source": "results/seed_variance.json",
    })
doc["table3_sigma_ci"] = t3

# ---------------- Table 4: MDD / seeds needed ----------------
t4 = []
for a in ALPHAS:
    for ood in OODS:
        for s in SCORES:
            x = meas["mdd"][a][ood][s]
            t4.append({
                "alpha": float(a), "ood": OOD_LABEL[ood], "score": LABELS[s],
                "sigma": float(x["sigma"]),
                "mdd_n3": float(x["mdd_n3"]),
                "mdd_n5": float(x["mdd_n5"]),
                "mdd_n10": float(x["mdd_n10"]),
                "n_for_delta_0.02": int(x["n_for_delta_0.02"]),
                "source": "results/measurement_rigor.json",
            })
doc["table4_mdd"] = t4

# ---------------- Table 5: literature audit ----------------
lit = [
    {"n": 1, "paper": "FOSTER / FedOoD", "venue": "ICLR 2023",
     "task": "FL OOD detection; synthetic external-class outliers",
     "seeds": "not stated [V, body]", "dispersion": "no +/- found [V, body]",
     "single": "yes", "partition": "unverified (not in §10 audit)",
     "notes": "Full text body via NSF-PAR; tables not machine-readable; treat dispersion as unstated."},
    {"n": 2, "paper": "FOOGD", "venue": "NeurIPS 2024",
     "task": "FL OOD detection + generalization; score model",
     "seeds": "3 (different random seeds) [V]", "dispersion": "yes, appendix Table 15; unit undefined; likely run-level std [V]",
     "single": "yes (main); appendix mean+/-std", "partition": "no (probably fixed at ds21; paper silent) [V/code]",
     "notes": "Main Table 1 has no +/-; the +/- is never defined."},
    {"n": 3, "paper": "FedSDWC", "venue": "AAAI 2026",
     "task": "Unified FL OOD detection + generalization; causal",
     "seeds": "not stated [V]", "dispersion": "no [V]", "single": "yes",
     "partition": "unstated [V]", "notes": "No 'seed' string in PDF; no +/- anywhere."},
    {"n": 4, "paper": "FOCoOp", "venue": "ICML 2025",
     "task": "FL prompt learning; OOD robustness; MCM score",
     "seeds": "3 [V]", "dispersion": "no [V]", "single": "yes",
     "partition": "unstated; likely fixed [V]", "notes": "Table 7; no +/-."},
    {"n": 5, "paper": "BTFL", "venue": "KDD 2025",
     "task": "Test-time generalization with IND/EXD samples",
     "seeds": "not stated [V]", "dispersion": "yes, over 5 IND/EXD test sets (not seeds) [V]",
     "single": "yes", "partition": "unverified (not in §10 audit)",
     "notes": "+/- unit is test sets; metric is accuracy, not AUROC."},
    {"n": 6, "paper": "Gains", "venue": "NeurIPS 2025",
     "task": "Federated open-set domain adaptation",
     "seeds": "3 [V]", "dispersion": "no (mean only) [V]", "single": "yes",
     "partition": "unstated; likely fixed [V]", "notes": "Open-set adaptation, not detection; T-Acc/S-Acc/G-Acc."},
    {"n": 7, "paper": "FedCIGAR", "venue": "IJCAI 2026",
     "task": "Federated graph-level anomaly detection",
     "seeds": "10 trials [V]", "dispersion": "yes, mean+/-std; AUC sigma 0.12-4.56 [V]",
     "single": "no (mean+/-std)", "partition": "unstated; likely fixed [V]",
     "notes": "Graph anomaly detection; 10 trials; no partition statement."},
    {"n": 8, "paper": "DIsoN / CC-DIsoN", "venue": "NeurIPS 2025",
     "task": "Decentralized OOD detection; medical imaging",
     "seeds": "3 [V]", "dispersion": "yes, mean+/-std; AUROC sigma 0.4-6.5 [V]",
     "single": "no (mean+/-std)", "partition": "N/A (decentralized sites) [V]",
     "notes": "Medical imaging; decentralized, not a Dirichlet partition."},
    {"n": 9, "paper": "FedOpenMatch", "venue": "ICLR 2026",
     "task": "Open-set semi-supervised FL",
     "seeds": "3 (0/10/100) [V]", "dispersion": "yes, mean+/-SE over 3 runs [V]",
     "single": "no (mean+/-SE)", "partition": "unstated [V]",
     "notes": "+/- is standard error; cannot tell whether partitions vary."},
    {"n": 10, "paper": "FedPD++", "venue": "IJCV 2026",
     "task": "Federated open-set recognition (FedOSR)",
     "seeds": "no seed statement [V]", "dispersion": "yes, +/- present; unit unclear (likely clients) [V]",
     "single": "no", "partition": "unstated [V]",
     "notes": "Open-set AUC 82.01%; Springer PDF partial."},
]
doc["table5_literature"] = lit

# ---------------- Table 6: 2x2 measurability ----------------
t6 = []
for ood, dist in [("svhn", "far"), ("cifar100", "near")]:
    for fam in ["geometry", "logit"]:
        wrn = res["category_2x2"]["wrn"][ood][fam]["max"]
        rn = res["category_2x2"]["resnet"][ood][fam]["max"]
        wrn_ratio = res["category_2x2"]["wrn"][ood]["ratio_geom_logit"] if fam == "geometry" else 1.0
        rn_ratio = res["category_2x2"]["resnet"][ood]["ratio_geom_logit"] if fam == "geometry" else 1.0
        verdict = {
            ("far", "geometry"): "not reproducible",
            ("far", "logit"): "reproducible",
            ("near", "geometry"): "borderline / partially reproducible",
            ("near", "logit"): "reproducible",
        }[(dist, fam)]
        t6.append({
            "cell": f"{dist} x {fam}", "ood": OOD_LABEL[ood], "family": fam,
            "wrn_sigma": float(wrn), "resnet_sigma": float(rn),
            "wrn_ratio": float(wrn_ratio), "resnet_ratio": float(rn_ratio),
            "verdict": verdict,
            "source": "results/resnet_generality.json category_2x2",
        })
doc["table6_2x2"] = t6

# ---------------- row counts / missing ----------------
doc["meta"]["row_counts"] = {
    "table1_20r": len(t1_20), "table1_60r": len(t1_60), "table1_resnet": len(t1_res),
    "table1_total": len(t1_20) + len(t1_60) + len(t1_res),
    "table2_20r": len(t2_20), "table2_60r": len(t2_60), "table2_resnet": len(t2_res),
    "table2_total": len(t2_20) + len(t2_60) + len(t2_res),
    "table3": len(t3), "table4": len(t4), "table5": len(lit), "table6": len(t6),
}
for s in SCORES:
    if s not in TRAJ_SCORES:
        for ood in OODS:
            doc["meta"]["missing_cells"].append(
                f"Table 1/2 60r: no evaluated value for {LABELS[s]} / {OOD_LABEL[ood]} (trajectory evaluated only 5 scores).")
doc["meta"]["missing_cells"].append(
    "Table 1/2 60r is alpha=0.5 only; no 60r trajectory exists for alpha=0.2/0.1.")
doc["meta"]["unverified_cells"] = [
    "Table 5: partition-varied status for FOSTER and BTFL is unverified (no statement in the audited text).",
    "Table 5: all cells marked [V] are from the audited PDF; no [A]/[?] rows are included in the 10-paper core table.",
]

# ---------------- audits ----------------
def max_abs(a, b):
    return float(np.max(np.abs(np.array(a, float) - np.array(b, float))))

aud = {}
# seed_variance vs E1 seed1/2
for a in ALPHAS:
    for seedn, f in [(1, "E1_seed1_all.json"), (2, "E1_seed2_all.json")]:
        e = json.load(open(os.path.join(R, f), encoding="utf-8"))["models"][a]
        d_au, d_fp = [], []
        for ood in OODS:
            for s in SCORES:
                d_au.append(abs(seed["alphas"][a]["seeds"][str(seedn)]["scores"][ood][s]["auroc"] - e["scores"][ood][s]["auroc"]))
                d_fp.append(abs(seed["alphas"][a]["seeds"][str(seedn)]["scores"][ood][s]["fpr95"] - e["scores"][ood][s]["fpr95"]))
        aud[f"seed_variance_vs_seed{seedn}_alpha{a}"] = {"max_abs_auroc": float(max(d_au)), "max_abs_fpr95": float(max(d_fp))}
# seed_variance vs seed0 E1
for a in ALPHAS:
    f = f"E1_a{a}_20r.json"
    e = list(json.load(open(os.path.join(R, f), encoding="utf-8"))["models"].values())[0]
    d_au, d_fp = [], []
    for ood in OODS:
        for s in SCORES:
            d_au.append(abs(seed["alphas"][a]["seeds"]["0"]["scores"][ood][s]["auroc"] - e["scores"][ood][s]["auroc"]))
            d_fp.append(abs(seed["alphas"][a]["seeds"]["0"]["scores"][ood][s]["fpr95"] - e["scores"][ood][s]["fpr95"]))
    aud[f"seed_variance_vs_seed0_alpha{a}"] = {"max_abs_auroc": float(max(d_au)), "max_abs_fpr95": float(max(d_fp))}
# measurement sigma vs seed summary sigma
d = []
for a in ALPHAS:
    for ood in OODS:
        for s in SCORES:
            d.append(abs(meas["mdd"][a][ood][s]["sigma"] - seed["alphas"][a]["summary"][ood][s]["auroc_std"]))
aud["measurement_sigma_vs_seed_summary"] = {"max_abs": float(max(d))}
# convergence AUROC vs traj_e1 r60
d = []
for k, tag in [("seed0_100r", "s0_100r"), ("seed3_60r", "s3"), ("seed4_60r", "s4")]:
    e = json.load(open(os.path.join(R, "traj_e1", f"E1_{tag}_r60.json"), encoding="utf-8"))
    m = list(e["models"].values())[0]
    for ood in OODS:
        for s in TRAJ_SCORES:
            d.append(abs(traj["trajectories"][k]["60"][ood][s] - m["scores"][ood][s]["auroc"]))
aud["convergence_auroc_vs_traj_e1_r60"] = {"max_abs": float(max(d))}
# resnet mean/std vs raw
d_mean, d_std = [], []
for ood in OODS:
    for s in SCORES:
        x = res["e1"]["resnet"][ood][s]
        d_mean.append(abs(x["auroc_mean"] - np.mean(x["auroc_values"])))
        d_std.append(abs(x["auroc_std"] - np.std(x["auroc_values"], ddof=1)))
aud["resnet_mean_std_vs_raw"] = {"max_abs_mean": float(max(d_mean)), "max_abs_std": float(max(d_std))}
doc["meta"]["inconsistencies"] = aud

json.dump(doc, open(os.path.join(R, "tables_final.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("wrote tables_final.json")
print(json.dumps(doc["meta"]["row_counts"], indent=1))
print("missing", len(doc["meta"]["missing_cells"]))
print("audit", json.dumps(aud, indent=1))
