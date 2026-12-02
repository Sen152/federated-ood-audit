"""Distributional statistics for FOOGD score fields (inference only).

For five paper-recipe Fourier checkpoints, compute per-sample
    r     = ||s||^2 + tr(J)
    T     = ||s||^2 / max(-tr(J), eps)
    norm  = ||s||
    kappa = -tr(J)
on clean CIFAR-10 test, and summarize mean/std/IQR/skew/kurtosis/quantiles/CV,
per-class means/stds, and SVHN/CIFAR-100 AUROC/FPR95. No training.

Imports the model/score code read-only from C:/tmp/FOOGD-main.
"""
import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import (  # noqa: E402
    load_models, make_dataset, extract, id_accuracy, score_stats,
    auroc, fpr95, EPS_KAPPA,
)

REPO = "C:/tmp/FOOGD-main"
MODELS = [
    ("a5.0_20r", 5.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_5.0alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a1.0_20r", 1.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.5_20r", 0.5, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt"),
    ("a0.1_20r", 0.1, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.5_100r", 0.5, 100,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet\model_100.pt"),
]
STATS = ["r", "T", "norm", "kappa"]
SUMMARY_KEYS = ["mean", "std", "iqr", "skew", "kurtosis", "q05", "q50", "q95", "cv",
                "class_mean_std", "within_class_std_mean"]


def summarize(x):
    x = np.asarray(x, np.float64)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    mean, std = float(np.mean(x)), float(np.std(x))
    return {
        "mean": mean,
        "std": std,
        "iqr": float(q[3] - q[1]),
        "skew": float(sps.skew(x, bias=False)),
        "kurtosis": float(sps.kurtosis(x, fisher=True, bias=False)),  # excess
        "q05": float(q[0]),
        "q25": float(q[1]),
        "q50": float(q[2]),
        "q75": float(q[3]),
        "q95": float(q[4]),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "cv": float(std / abs(mean)) if abs(mean) > 1e-12 else None,
        "n": int(len(x)),
    }


def stat_arrays(id_stats, sign):
    sq = id_stats["sq"]
    tr = id_stats["tr"]
    kappa = -tr
    r = sq + tr
    T = sq / np.maximum(-sign * tr, EPS_KAPPA)
    norm = np.sqrt(np.maximum(sq, 0.0))
    return {"r": r, "T": T, "norm": norm, "kappa": kappa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "score_distribution_stats.json"))
    ap.add_argument("--probe", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    id_ds = make_dataset("cifar10")
    svhn_ds = make_dataset("svhn")
    c100_ds = make_dataset("cifar100")

    doc = {
        "experiment": "score_distribution_stats",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "repo": REPO,
            "preprocessing": "ImageNet mean/std (training-consistent for FourierDGDataset)",
            "probe": args.probe,
            "eps_kappa": EPS_KAPPA,
            "definitions": {
                "r": "||s||^2 + tr(J)",
                "T": "||s||^2 / max(-tr(J), eps), global Fisher sign",
                "norm": "||s||",
                "kappa": "-tr(J)",
            },
            "healthy_group_all": ["a5.0_20r", "a1.0_20r", "a0.5_20r", "a0.5_100r"],
            "healthy_group_20r": ["a5.0_20r", "a1.0_20r", "a0.5_20r"],
            "failed_model": "a0.1_20r",
        },
        "models": {},
    }

    for tag, alpha, rounds, ckpt in MODELS:
        print(f"\n=== {tag} ({rounds}r, alpha={alpha}): {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch)
        f_sv, lg_sv, _ = extract(bb, svhn_ds, device, args.batch)
        f_100, lg_100, _ = extract(bb, c100_ds, device, args.batch)
        acc = id_accuracy(lg_id, y_id)
        st_id = score_stats(sm, f_id, device, args.probe, args.batch)
        st_sv = score_stats(sm, f_sv, device, args.probe, args.batch)
        st_100 = score_stats(sm, f_100, device, args.probe, args.batch)
        sign = 1 if st_id["tr"].mean() < 0 else -1
        arr_id = stat_arrays(st_id, sign)
        arr_sv = stat_arrays(st_sv, sign)
        arr_100 = stat_arrays(st_100, sign)
        labels = y_id.numpy()

        rec = {
            "alpha": alpha,
            "round": rounds,
            "ckpt": ckpt,
            "id_acc": float(acc),
            "sign_epsilon": int(sign),
            "stats": {},
            "auroc_fpr95": {},
            "correlations": {},
        }

        for sname in STATS:
            x = arr_id[sname]
            rec["stats"][sname] = summarize(x)
            # per-class mean/std
            cm, cs = [], []
            for c in range(10):
                xc = x[labels == c]
                cm.append(float(np.mean(xc)))
                cs.append(float(np.std(xc)))
            rec["stats"][sname]["per_class_mean"] = cm
            rec["stats"][sname]["per_class_std"] = cs
            rec["stats"][sname]["class_mean_std"] = float(np.std(cm, ddof=1))
            rec["stats"][sname]["within_class_std_mean"] = float(np.mean(cs))

            # AUROC/FPR95: higher=OOD and best direction
            au, af = auroc(x, arr_sv[sname]), fpr95(x, arr_sv[sname])
            cu, cf = auroc(x, arr_100[sname]), fpr95(x, arr_100[sname])
            best_sv = "higher=OOD" if au >= 0.5 else "lower=OOD"
            best_c = "higher=OOD" if cu >= 0.5 else "lower=OOD"
            rec["auroc_fpr95"][sname] = {
                "svhn_auroc_higher_ood": float(au),
                "svhn_fpr95_higher_ood": float(af),
                "svhn_auroc_best": float(max(au, 1.0 - au)),
                "svhn_fpr95_best": float(af if au >= 0.5 else fpr95(-x, -arr_sv[sname])),
                "svhn_best_direction": best_sv,
                "c100_auroc_higher_ood": float(cu),
                "c100_fpr95_higher_ood": float(cf),
                "c100_auroc_best": float(max(cu, 1.0 - cu)),
                "c100_fpr95_best": float(cf if cu >= 0.5 else fpr95(-x, -arr_100[sname])),
                "c100_best_direction": best_c,
            }

        r_id, T_id = arr_id["r"], arr_id["T"]
        sq_id, kap_id = st_id["sq"], -st_id["tr"]
        rec["correlations"] = {
            "pearson_r_T": float(np.corrcoef(r_id, T_id)[0, 1]),
            "spearman_r_T": float(sps.spearmanr(r_id, T_id).statistic),
            "pearson_sq_kappa": float(np.corrcoef(sq_id, kap_id)[0, 1]),
            "mean_sq_over_mean_kappa": float(np.mean(sq_id) / np.mean(kap_id)),
            "mean_r": float(np.mean(r_id)),
            "mean_T": float(np.mean(T_id)),
        }
        doc["models"][tag] = rec
        print(f"  acc={acc:.4f} mean_r={np.mean(r_id):.2f} mean_T={np.mean(T_id):.4f} "
              f"std_r={np.std(r_id):.2f} std_T={np.std(T_id):.4f}", flush=True)

    # ------------------------------------------------------------------ #
    # separation: failed a0.1_20r vs healthy groups
    # ------------------------------------------------------------------ #
    def separation(keys, healthy_tags):
        out = {}
        accs = {t: doc["models"][t]["id_acc"] for t in doc["models"]}
        for sname in STATS:
            for key in keys:
                vals = {t: doc["models"][t]["stats"][sname].get(key) for t in doc["models"]}
                if any(v is None for v in vals.values()):
                    continue
                h = np.array([vals[t] for t in healthy_tags], np.float64)
                f = vals["a0.1_20r"]
                hmean, hstd = float(np.mean(h)), float(np.std(h, ddof=1))
                z = (f - hmean) / hstd if hstd > 1e-12 else None
                # Spearman of the summary vs ID accuracy across the 5 models
                xs = np.array([vals[t] for t in doc["models"]], np.float64)
                ys = np.array([accs[t] for t in doc["models"]], np.float64)
                rho = sps.spearmanr(xs, ys)
                out[f"{sname}.{key}"] = {
                    "healthy_tags": healthy_tags,
                    "healthy_mean": hmean,
                    "healthy_std": hstd,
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

    doc["separation"] = {
        "all_healthy_incl_100r": separation(SUMMARY_KEYS, ["a5.0_20r", "a1.0_20r", "a0.5_20r", "a0.5_100r"]),
        "healthy_20r_only": separation(SUMMARY_KEYS, ["a5.0_20r", "a1.0_20r", "a0.5_20r"]),
    }
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print(f"[saved] {args.out}", flush=True)


if __name__ == "__main__":
    main()
