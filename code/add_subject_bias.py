"""Add ANOVA-like per-class 'subject-bias' statistics to score_distribution_stats.json.

Uses the per-class means/stds already stored by score_distribution.py; no new inference.
Definitions (documented in the output):
  between_var = population variance of the 10 class means
  within_var  = mean of the 10 class variances (per-class std^2, population)
  f_ratio     = between_var / within_var
  cv_class    = sample std of the 10 class means / |mean of the 10 class means|
  entropy     = Shannon entropy (nats) of |class means| normalized to sum 1
  entropy_norm= entropy / log(10)
"""
import json
import os

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "results", "score_distribution_stats.json")
KEYS = ["between_var", "within_var", "f_ratio", "cv_class_means", "entropy_nats", "entropy_norm"]
STATS = ["r", "T", "norm", "kappa"]


def subject_bias(per_class_mean, per_class_std):
    cm = np.asarray(per_class_mean, np.float64)
    cs = np.asarray(per_class_std, np.float64)
    between = float(np.var(cm, ddof=0))
    within = float(np.mean(cs ** 2))
    f = between / within if within > 0 else None
    cv = float(np.std(cm, ddof=1) / abs(np.mean(cm))) if abs(np.mean(cm)) > 1e-12 else None
    p = np.abs(cm)
    p = p / p.sum()
    ent = float(-np.sum(p * np.log(p)))
    return {
        "between_var": between,
        "within_var": within,
        "f_ratio": f,
        "cv_class_means": cv,
        "entropy_nats": ent,
        "entropy_norm": ent / np.log(10.0),
    }


def separation(doc, healthy_tags):
    out = {}
    accs = {t: doc["models"][t]["id_acc"] for t in doc["models"]}
    for s in STATS:
        for key in KEYS:
            vals = {t: doc["models"][t]["subject_bias"][s][key] for t in doc["models"]}
            h = np.array([vals[t] for t in healthy_tags], np.float64)
            f = vals["a0.1_20r"]
            hm, hs = float(np.mean(h)), float(np.std(h, ddof=1))
            z = (f - hm) / hs if hs > 1e-12 else None
            xs = np.array([vals[t] for t in doc["models"]], np.float64)
            ys = np.array([accs[t] for t in doc["models"]], np.float64)
            rho = sps.spearmanr(xs, ys)
            out[f"{s}.{key}"] = {
                "healthy_tags": healthy_tags,
                "healthy_mean": hm,
                "healthy_std": hs,
                "healthy_min": float(np.min(h)),
                "healthy_max": float(np.max(h)),
                "failed_value": float(f),
                "z_failed_vs_healthy": float(z) if z is not None else None,
                "abs_z": float(abs(z)) if z is not None else None,
                "failed_outside_healthy_range": bool(f < np.min(h) or f > np.max(h)),
                "spearman_value_vs_id_acc": float(rho.statistic),
                "spearman_p": float(rho.pvalue),
            }
    return out


def main():
    doc = json.load(open(PATH, encoding="utf-8"))
    for tag, m in doc["models"].items():
        m["subject_bias"] = {}
        for s in STATS:
            st = m["stats"][s]
            m["subject_bias"][s] = subject_bias(st["per_class_mean"], st["per_class_std"])
    doc["subject_bias_separation"] = {
        "all_healthy_incl_100r": separation(doc, ["a5.0_20r", "a1.0_20r", "a0.5_20r", "a0.5_100r"]),
        "healthy_20r_only": separation(doc, ["a5.0_20r", "a1.0_20r", "a0.5_20r"]),
    }
    doc["meta"]["updated_subject_bias"] = "2026-11-27"
    json.dump(doc, open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"[saved] {PATH}")
    for grp in ["all_healthy_incl_100r", "healthy_20r_only"]:
        print("==", grp)
        items = sorted(doc["subject_bias_separation"][grp].items(),
                       key=lambda kv: kv[1]["abs_z"], reverse=True)[:10]
        for k, v in items:
            print(f"{k:28s} healthy {v['healthy_mean']:10.4f} +/- {v['healthy_std']:8.4f} "
                  f"failed {v['failed_value']:10.4f} z {v['z_failed_vs_healthy']:+8.2f} "
                  f"outside {v['failed_outside_healthy_range']} rho {v['spearman_value_vs_id_acc']:+.2f}")


if __name__ == "__main__":
    main()
