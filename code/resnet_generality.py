"""Assemble ResNet generality results (E1 + representation) and WRN comparison."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

RESNET = [
    ("r0", "FOOGD_resnet", 0, 21, "E1_resnet_s0_a0.5_20r.json", "diag_resnet_seed0.json"),
    ("r1", "FOOGD_resnet_seed1_ds22", 1, 22, "E1_resnet_s1_a0.5_20r.json", "diag_resnet_seed1.json"),
    ("r2", "FOOGD_resnet_seed2_ds23", 2, 23, "E1_resnet_s2_a0.5_20r.json", "diag_resnet_seed2.json"),
]
WRN = [
    ("w0", "FOOGD_wideresnet_20r_paperrecipe", 0, 21, "E1_a0.5_20r.json"),
    ("w1", "FOOGD_wideresnet_seed1_ds22", 1, 22, "E1_seed1_a0.5_20r.json"),
    ("w2", "FOOGD_wideresnet_seed2_ds23", 2, 23, "E1_seed2_a0.5_20r.json"),
]
SCORES = ["sm_norm", "trace_raw", "raw_sum", "zsum", "zsum_kappa",
          "ratio_T", "ratio_T_kde", "energy", "msp"]
LABELS = {"sm_norm": "norm(s)", "trace_raw": "tr(J) raw", "raw_sum": "raw sum",
          "zsum": "z-sum raw", "zsum_kappa": "z-sum kappa", "ratio_T": "T",
          "ratio_T_kde": "T+ID-KDE", "energy": "Energy", "msp": "-MSP"}
GEOM = ["sm_norm", "trace_raw", "raw_sum", "zsum", "zsum_kappa", "ratio_T", "ratio_T_kde"]
LOGIT = ["energy", "msp"]


def load_e1(fname):
    d = json.load(open(os.path.join(R, fname), encoding="utf-8"))
    return list(d["models"].values())[0]


def ms(vals):
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), float(min(vals)), float(max(vals))


res_models = {}
for tag, folder, seed, ds, e1f, diagf in RESNET:
    e1 = load_e1(e1f)
    diag = json.load(open(os.path.join(R, diagf), encoding="utf-8"))
    res_models[tag] = {
        "folder": folder, "seed": seed, "dataset_seed": ds,
        "e1_file": e1f, "diag_file": diagf,
        "id_acc": float(e1["id_acc"]),
        "clean_acc_imagenet": float(diag["clean_test_acc_imagenet"]),
        "clean_acc_cifar_norm": float(diag["clean_test_acc_cifar_norm"]),
        "e1": e1,
    }

wrn_models = {}
for tag, folder, seed, ds, e1f in WRN:
    e1 = load_e1(e1f)
    wrn_models[tag] = {"folder": folder, "seed": seed, "dataset_seed": ds,
                       "e1_file": e1f, "id_acc": float(e1["id_acc"]), "e1": e1}

# per-score summary and sigma
def score_summary(models, tags, ood):
    out = {}
    for s in SCORES:
        au = [models[t]["e1"]["scores"][ood][s]["auroc"] for t in tags]
        fp = [models[t]["e1"]["scores"][ood][s]["fpr95"] for t in tags]
        mu, sd, lo, hi = ms(au)
        fmu, fsd, flo, fhi = ms(fp)
        out[s] = {
            "label": LABELS[s], "category": "geometry" if s in GEOM else "logit",
            "auroc_values": au, "auroc_mean": mu, "auroc_std": sd,
            "auroc_min": lo, "auroc_max": hi,
            "fpr95_values": fp, "fpr95_mean": fmu, "fpr95_std": fsd,
            "fpr95_min": flo, "fpr95_max": fhi,
        }
    return out


res_tags = [m[0] for m in RESNET]
wrn_tags = [m[0] for m in WRN]
res_summary = {ood: score_summary(res_models, res_tags, ood) for ood in ["svhn", "cifar100"]}
wrn_summary = {ood: score_summary(wrn_models, wrn_tags, ood) for ood in ["svhn", "cifar100"]}

def category(summary, ood, cat):
    vals = [summary[ood][s]["auroc_std"] for s in summary[ood] if summary[ood][s]["category"] == cat]
    return {"max": float(max(vals)), "median": float(np.median(vals)), "values": vals}

cat_2x2 = {}
for name, summary in [("resnet", res_summary), ("wrn", wrn_summary)]:
    cat_2x2[name] = {}
    for ood in ["svhn", "cifar100"]:
        cat_2x2[name][ood] = {
            "geometry": category(summary, ood, "geometry"),
            "logit": category(summary, ood, "logit"),
            "ratio_geom_logit": category(summary, ood, "geometry")["max"] / category(summary, ood, "logit")["max"],
        }

# representation
rep = json.load(open(os.path.join(R, "resnet_representation.json"), encoding="utf-8"))
wrn_cka = json.load(open(os.path.join(R, "cka_normalization.json"), encoding="utf-8"))
rep_compare = {
    "resnet": {
        "cka": rep["cka"]["offdiag"],
        "agreement": {k: {kk: vv for kk, vv in v.items() if kk != "matrix"}
                      for k, v in rep["prediction_agreement"].items()},
        "sigma": rep["sigma"],
        "feature_stats": {t: m["feature_stats"] for t, m in rep["models"].items()},
    },
    "wrn": {
        "cka": wrn_cka["cka"]["offdiag"],
        "agreement": {k: {kk: vv for kk, vv in v.items() if kk != "matrix"}
                      for k, v in wrn_cka["prediction_agreement"].items()},
        "sigma": {
            s: wrn_cka["sigma"]["redrawn"]["V0_raw"][s]
            for s in ["feat_norm", "mahal_global", "mahal_class_min", "mahal_class_pred"]
        },
        "feature_stats": {t: m["feature_stats"] for t, m in wrn_cka["models"].items()},
    },
}

doc = {
    "experiment": "resnet_generality",
    "meta": {
        "note": "ResNet18 20r alpha=0.5 redrawn partitions (ds 21/22/23); WRN reference is the existing 3-seed redrawn group.",
        "feature_dim_resnet": 512,
        "feature_dim_wrn": 128,
        "scores": SCORES,
        "geometry_scores": GEOM,
        "logit_scores": LOGIT,
        "shape_error_verbatim": "RuntimeError: The size of tensor a (128) must match the size of tensor b (512) at non-singleton dimension 2",
        "adaptations": [
            "src/models/score.py: MLPScore(in_dim=128) -> MLPScore(in_dim); first and last Linear use in_dim.",
            "main.py: feat_dim = backbone.fc.in_features; all MLPScore() -> MLPScore(in_dim=feat_dim).",
            "eval_fisher.py / diag_acc.py: infer ResNet18 from checkpoint keys starting with layer1.; load MLPScore(in_dim=bb.fc.in_features).",
            "No change to KSD, training loss, backbone, or data pipeline.",
        ],
    },
    "models": {
        "resnet": {t: {
            "folder": m["folder"], "seed": m["seed"], "dataset_seed": m["dataset_seed"],
            "id_acc": m["id_acc"], "clean_acc_imagenet": m["clean_acc_imagenet"],
            "clean_acc_cifar_norm": m["clean_acc_cifar_norm"],
        } for t, m in res_models.items()},
        "wrn": {t: {
            "folder": m["folder"], "seed": m["seed"], "dataset_seed": m["dataset_seed"],
            "id_acc": m["id_acc"],
        } for t, m in wrn_models.items()},
    },
    "e1": {"resnet": res_summary, "wrn": wrn_summary},
    "category_2x2": cat_2x2,
    "representation": rep_compare,
}
json.dump(doc, open(os.path.join(R, "resnet_generality.json"), "w", encoding="utf-8"),
          indent=1, ensure_ascii=False)
print("wrote resnet_generality.json")
print("resnet 2x2", {ood: {k: round(v, 4) for k, v in cat_2x2["resnet"][ood].items() if k != "geometry" and k != "logit"} for ood in ["svhn", "cifar100"]})
print("resnet geom/logit", {ood: (round(cat_2x2["resnet"][ood]["geometry"]["max"], 4), round(cat_2x2["resnet"][ood]["logit"]["max"], 4)) for ood in ["svhn", "cifar100"]})
print("wrn geom/logit", {ood: (round(cat_2x2["wrn"][ood]["geometry"]["max"], 4), round(cat_2x2["wrn"][ood]["logit"]["max"], 4)) for ood in ["svhn", "cifar100"]})
print("cka", {b: {k: round(rep_compare[b]["cka"][k]["mean"], 4) for k in ["pooled", "id", "ood"]} for b in ["resnet", "wrn"]})
print("agreement", {b: round(rep_compare[b]["agreement"]["full10k"]["mean"], 4) for b in ["resnet", "wrn"]})
