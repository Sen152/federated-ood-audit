"""Subject-bias (per-class dispersion) across all alpha models, with per-class accuracy.

Inference only. Computes per-sample r/T/norm/kappa on clean CIFAR-10 test, per-class
means/stds and per-class accuracy, between/within variance, F-ratio, CV, entropy.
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
    load_models, make_dataset, extract, id_accuracy, score_stats, EPS_KAPPA,
)

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
MODELS = [
    ("a5.0_20r", 5.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_5.0alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a1.0_20r", 1.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.5_20r", 0.5, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt"),
    ("a0.3_20r", 0.3, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.3alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.2_20r", 0.2, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.1_20r", 0.1, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt"),
    ("a0.5_100r", 0.5, 100,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet\model_100.pt"),
]
STATS = ["r", "T", "norm", "kappa"]


def summarize(x):
    x = np.asarray(x, np.float64)
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)),
        "iqr": float(q[3] - q[1]),
        "skew": float(sps.skew(x, bias=False)),
        "kurtosis": float(sps.kurtosis(x, fisher=True, bias=False)),
        "q05": float(q[0]), "q25": float(q[1]), "q50": float(q[2]),
        "q75": float(q[3]), "q95": float(q[4]),
        "min": float(np.min(x)), "max": float(np.max(x)),
        "cv": float(np.std(x) / abs(np.mean(x))) if abs(np.mean(x)) > 1e-12 else None,
        "n": int(len(x)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "subject_bias_across_alpha.json"))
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
    doc = {
        "experiment": "subject_bias_across_alpha",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "preprocessing": "ImageNet mean/std (training-consistent for FourierDGDataset)",
            "probe": args.probe,
            "definitions": {
                "r": "||s||^2 + tr(J)", "T": "||s||^2 / max(-tr(J), eps)",
                "norm": "||s||", "kappa": "-tr(J)",
                "between_var": "population variance of 10 class means",
                "within_var": "mean of 10 class variances (per-class std^2)",
                "f_ratio": "between_var / within_var",
                "cv_class_means": "sample std of class means / |mean of class means|",
                "entropy": "Shannon entropy (nats) of |class means| normalized to 1",
            },
            "class_names": CLASS_NAMES,
        },
        "models": {},
    }

    for tag, alpha, rounds, ckpt in MODELS:
        print(f"\n=== {tag}: {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch)
        labels = y_id.numpy()
        pred = lg_id.argmax(1).numpy()
        acc = id_accuracy(lg_id, y_id)
        st = score_stats(sm, f_id, device, args.probe, args.batch)
        sign = 1 if st["tr"].mean() < 0 else -1
        sq, tr = st["sq"], st["tr"]
        kappa = -tr
        r = sq + tr
        T = sq / np.maximum(-sign * tr, EPS_KAPPA)
        norm = np.sqrt(np.maximum(sq, 0.0))
        arr = {"r": r, "T": T, "norm": norm, "kappa": kappa}

        rec = {
            "alpha": alpha, "round": rounds, "ckpt": ckpt,
            "id_acc": float(acc), "sign_epsilon": int(sign),
            "class_names": CLASS_NAMES,
            "per_class_accuracy": [],
            "stats": {},
        }
        for c in range(10):
            mask = labels == c
            rec["per_class_accuracy"].append(float(np.mean(pred[mask] == c)))

        for s in STATS:
            x = arr[s]
            rec["stats"][s] = summarize(x)
            cm, cs = [], []
            for c in range(10):
                xc = x[labels == c]
                cm.append(float(np.mean(xc)))
                cs.append(float(np.std(xc)))
            rec["stats"][s]["per_class_mean"] = cm
            rec["stats"][s]["per_class_std"] = cs
            bv = float(np.var(cm, ddof=0))
            wv = float(np.mean(np.square(cs)))
            rec["stats"][s]["between_var"] = bv
            rec["stats"][s]["within_var"] = wv
            rec["stats"][s]["f_ratio"] = bv / wv if wv > 0 else None
            rec["stats"][s]["class_mean_std"] = float(np.std(cm, ddof=1))
            rec["stats"][s]["cv_class_means"] = (
                float(np.std(cm, ddof=1) / abs(np.mean(cm))) if abs(np.mean(cm)) > 1e-12 else None)
            p = np.abs(np.asarray(cm))
            p = p / p.sum()
            rec["stats"][s]["entropy_nats"] = float(-np.sum(p * np.log(p)))
            rec["stats"][s]["entropy_norm"] = float(-np.sum(p * np.log(p)) / np.log(10))

        # class-level mechanism: per-class mean r vs per-class accuracy
        cm_r = np.array(rec["stats"]["r"]["per_class_mean"])
        cm_T = np.array(rec["stats"]["T"]["per_class_mean"])
        ca = np.array(rec["per_class_accuracy"])
        rho_r = sps.spearmanr(cm_r, ca)
        rho_T = sps.spearmanr(cm_T, ca)
        rec["class_correlations"] = {
            "spearman_class_mean_r_vs_class_acc": {
                "rho": float(rho_r.statistic), "p": float(rho_r.pvalue)},
            "spearman_class_mean_T_vs_class_acc": {
                "rho": float(rho_T.statistic), "p": float(rho_T.pvalue)},
        }
        doc["models"][tag] = rec
        print(f"  acc={acc:.4f} r.between={rec['stats']['r']['between_var']:.2f} "
              f"r.F={rec['stats']['r']['f_ratio']:.4f} "
              f"rho(class r, class acc)={rho_r.statistic:+.3f} (p={rho_r.pvalue:.3f})", flush=True)

    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(doc, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
