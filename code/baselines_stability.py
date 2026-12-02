"""Bootstrap stability + naive-monitor baselines for r.between_var (inference only)."""
import argparse
import json
import os
import re
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import (  # noqa: E402
    load_models, make_dataset, extract, id_accuracy, score_stats, EPS_KAPPA,
)

REPO = r"C:\tmp\FOOGD-main"
MODELS = [
    # tag, alpha, round, checkpoint, log, ckpt folder for weight norm
    ("a5.0_20r", 5.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_5.0alpha_10clients\FOOGD_wideresnet\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a5.0.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_5.0alpha_10clients\FOOGD_wideresnet"),
    ("a1.0_20r", 1.0, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a1.0.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_1.0alpha_10clients\FOOGD_wideresnet"),
    ("a0.5_20r", 0.5, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a0.5.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe"),
    ("a0.3_20r", 0.3, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.3alpha_10clients\FOOGD_wideresnet\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a0.3.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.3alpha_10clients\FOOGD_wideresnet"),
    ("a0.2_20r", 0.2, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a0.2.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet"),
    ("a0.1_20r", 0.1, 20,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt",
     r"C:\tmp\FOOGD-main\paper2_paperrecipe_a0.1.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet"),
    ("a0.5_100r", 0.5, 100,
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet\model_100.pt",
     r"C:\tmp\FOOGD-main\paper2_100r_a0.5.log",
     r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet"),
]
TAGS6 = [m[0] for m in MODELS if m[2] == 20]


def state_norm(sd1, sd2):
    total = 0.0
    for k in sd1:
        total += float(((sd1[k].float() - sd2[k].float()) ** 2).sum())
    return float(np.sqrt(total))


def weight_norm(ckdir, r_prev, r_now):
    p1 = os.path.join(ckdir, f"model_{r_prev}.pt")
    p2 = os.path.join(ckdir, f"model_{r_now}.pt")
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return None, None, False
    c1 = torch.load(p1, map_location="cpu", weights_only=False)["clients"][0]
    c2 = torch.load(p2, map_location="cpu", weights_only=False)["clients"][0]
    total = state_norm({**c1["backbone"], **{"sm." + k: v for k, v in c1["score_model"].items()}},
                       {**c2["backbone"], **{"sm." + k: v for k, v in c2["score_model"].items()}})
    backbone = state_norm(c1["backbone"], c2["backbone"])
    return total, backbone, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "baselines_and_stability.json"))
    ap.add_argument("--probe", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-sub-draws", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    id_ds = make_dataset("cifar10")

    doc = {
        "experiment": "baselines_and_stability",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "preprocessing": "ImageNet mean/std (training-consistent for FourierDGDataset)",
            "probe": args.probe,
            "n_boot": args.n_boot,
            "n_sub_draws": args.n_sub_draws,
            "definitions": {
                "r": "||s||^2 + tr(J)",
                "between_var": "population variance of the 10 class means of r",
                "F": "between_var / within_var",
                "between_over_meanabs2": "between_var / mean(|r|)^2",
                "local_acc": "per-round average client accuracy parsed from the training stdout log",
                "weight_update_10r": "L2 over all backbone+score params between model_10 and model_20 (coarse; per-round checkpoints unavailable)",
                "clean_test_CE": "cross-entropy of the final model on clean CIFAR-10 test (label-using proxy; training loss was not logged)",
            },
        },
        "models": {},
        "missing": {
            "per_client_local_acc": "only the per-round weighted average is logged; per-client values are not in the logs",
            "training_loss": "zero 'loss' lines in all training logs; final loss/slope unavailable",
            "client_loss_variance": "not logged",
            "per_round_weight_norm": "only model_10 and model_20 exist for 20r runs; the 10-round update is a coarse proxy",
        },
    }

    for tag, alpha, rounds, ckpt, log, ckdir in MODELS:
        print(f"\n=== {tag} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch)
        labels = y_id.numpy()
        acc = id_accuracy(lg_id, y_id)
        st = score_stats(sm, f_id, device, args.probe, args.batch)
        sign = 1 if st["tr"].mean() < 0 else -1
        sq, tr = st["sq"], st["tr"]
        r = sq + tr
        # per-class r arrays (test has 1000/class)
        by_class = [r[labels == c] for c in range(10)]
        n_min = min(len(x) for x in by_class)
        by_class = [x[:n_min] for x in by_class]
        class_means = np.array([x.mean() for x in by_class])
        between = float(np.var(class_means, ddof=0))
        class_vars = np.array([x.var(ddof=0) for x in by_class])
        within = float(class_vars.mean())
        f_ratio = between / within if within > 0 else None
        mean_abs = float(np.mean(np.abs(r)))
        norm_between = between / (mean_abs ** 2) if mean_abs > 0 else None

        # bootstrap 1000 resamples of 1000/class
        boot = np.empty(args.n_boot)
        for b in range(args.n_boot):
            idx = rng.integers(0, n_min, size=(10, n_min))
            cm = np.array([by_class[c][idx[c]].mean() for c in range(10)])
            boot[b] = np.var(cm, ddof=0)
        ci = np.percentile(boot, [2.5, 97.5])

        # subsamples: 500 and 1000 without replacement; 2000 with replacement
        sub = {}
        for n, replace in [(500, False), (1000, False), (2000, True)]:
            vals = []
            for _ in range(args.n_sub_draws):
                if replace:
                    idx = rng.integers(0, n_min, size=(10, n))
                else:
                    idx = np.array([rng.choice(n_min, size=n, replace=False) for _ in range(10)])
                cm = np.array([by_class[c][idx[c]].mean() for c in range(10)])
                vals.append(float(np.var(cm, ddof=0)))
            sub[str(n)] = {"min": float(np.min(vals)), "max": float(np.max(vals)),
                           "mean": float(np.mean(vals)), "replace": replace}

        # local accuracy from log
        txt = open(log, encoding="utf-8", errors="ignore").read()
        vals = [float(x) for x in re.findall(r"average client accuracy:\s*([0-9.]+)", txt)]
        local = {
            "per_round": vals,
            "n_rounds": len(vals),
            "final": vals[-1] if vals else None,
            "max": max(vals) if vals else None,
            "mean": float(np.mean(vals)) if vals else None,
            "std": float(np.std(vals)) if vals else None,
        }
        # clean test CE
        ce = float(F.cross_entropy(lg_id, y_id).item())
        # coarse weight update
        if rounds == 20:
            wn_total, wn_backbone, ok = weight_norm(ckdir, 10, 20)
            wn_label = "model_10->model_20 (10-round coarse)"
        else:
            wn_total, wn_backbone, ok = weight_norm(ckdir, 90, 100)
            wn_label = "model_90->model_100 (10-round coarse)"
        rec = {
            "alpha": alpha, "round": rounds, "ckpt": ckpt, "id_acc": float(acc),
            "between_var": between, "between_var_ci95": [float(ci[0]), float(ci[1])],
            "between_var_boot_mean": float(boot.mean()), "between_var_boot_std": float(boot.std()),
            "subsample": sub,
            "within_var": within, "f_ratio": f_ratio,
            "mean_abs_r": mean_abs, "between_over_meanabs2": norm_between,
            "clean_test_CE": ce,
            "local_acc": local,
            "weight_update": {"value_total": wn_total, "value_backbone": wn_backbone,
                              "available": ok, "label": wn_label},
        }
        doc["models"][tag] = rec
        print(f"  acc={acc:.4f} between={between:.2f} CI=[{ci[0]:.2f},{ci[1]:.2f}] "
              f"F={f_ratio:.4f} norm={norm_between:.5f} local_final={local['final']:.4f} "
              f"CE={ce:.4f} wnorm={wn_total}", flush=True)

    # CIs overlap among healthy and gap to alpha=0.1
    healthy = [t for t in TAGS6 if t != "a0.1_20r"]
    ci_overlap = {}
    for i, t1 in enumerate(healthy):
        for t2 in healthy[i+1:]:
            a = doc["models"][t1]["between_var_ci95"]
            b = doc["models"][t2]["between_var_ci95"]
            ci_overlap[f"{t1}_vs_{t2}"] = bool(max(a[0], b[0]) <= min(a[1], b[1]))
    a01 = doc["models"]["a0.1_20r"]["between_var_ci95"]
    healthy_upper = max(doc["models"][t]["between_var_ci95"][1] for t in healthy)
    doc["ci_summary"] = {
        "healthy_pairwise_overlap": ci_overlap,
        "healthy_upper_max": float(healthy_upper),
        "alpha01_ci_low": float(a01[0]),
        "alpha01_outside_healthy_cis": bool(a01[0] > healthy_upper),
    }

    # Spearman baselines across six 20r models
    def get(t, *keys):
        x = doc["models"][t]
        for k in keys:
            x = x[k]
        return x
    ids = [doc["models"][t]["id_acc"] for t in TAGS6]
    baselines = {
        "r_between_var": [doc["models"][t]["between_var"] for t in TAGS6],
        "r_F": [doc["models"][t]["f_ratio"] for t in TAGS6],
        "r_between_over_meanabs2": [doc["models"][t]["between_over_meanabs2"] for t in TAGS6],
        "local_acc_final": [doc["models"][t]["local_acc"]["final"] for t in TAGS6],
        "local_acc_mean": [doc["models"][t]["local_acc"]["mean"] for t in TAGS6],
        "local_acc_max": [doc["models"][t]["local_acc"]["max"] for t in TAGS6],
        "weight_update_10r_total": [doc["models"][t]["weight_update"]["value_total"] for t in TAGS6],
        "weight_update_10r_backbone": [doc["models"][t]["weight_update"]["value_backbone"] for t in TAGS6],
        "clean_test_CE": [doc["models"][t]["clean_test_CE"] for t in TAGS6],
    }
    sp = {}
    for k, v in baselines.items():
        rho = sps.spearmanr(v, ids)
        sp[k] = {"rho": float(rho.statistic), "p": float(rho.pvalue),
                 "abs_rho": float(abs(rho.statistic)), "values": v}
    doc["spearman_vs_id_acc"] = sp
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(doc, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)
    for k, v in sp.items():
        print(f"{k:32s} rho={v['rho']:+.4f} p={v['p']:.4f}")


if __name__ == "__main__":
    main()
