"""Measurement rigor: sampling error, ICC, sign-flip rates, MDD, figures.

Inference only; 9 existing 20r checkpoints (alpha 0.5/0.2/0.1 x seeds 0/1/2).
"""
import argparse
import json
import math
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import (  # noqa: E402
    load_models, make_dataset, extract, score_stats, id_split, EPS_KAPPA,
)

REPO = r"C:\tmp\FOOGD-main"
R = r"C:\tmp\FOOGD-main\src\results"
MODELS = [
    ("a0.5_s0", 0.5, 0, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt")),
    ("a0.5_s1", 0.5, 1, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed1\model_20.pt")),
    ("a0.5_s2", 0.5, 2, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed2\model_20.pt")),
    ("a0.2_s0", 0.2, 0, os.path.join(R, r"cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet\model_20.pt")),
    ("a0.2_s1", 0.2, 1, os.path.join(R, r"cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet_seed1\model_20.pt")),
    ("a0.2_s2", 0.2, 2, os.path.join(R, r"cifar10_fourier_aug_0.2alpha_10clients\FOOGD_wideresnet_seed2\model_20.pt")),
    ("a0.1_s0", 0.1, 0, os.path.join(R, r"cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet\model_20.pt")),
    ("a0.1_s1", 0.1, 1, os.path.join(R, r"cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_seed1\model_20.pt")),
    ("a0.1_s2", 0.1, 2, os.path.join(R, r"cifar10_fourier_aug_0.1alpha_10clients\FOOGD_wideresnet_seed2\model_20.pt")),
]
KEY = ["energy", "sm_norm", "ratio_T", "zsum_kappa"]
ALL_SCORES = ["sm_norm", "trace_raw", "raw_sum", "zsum", "zsum_kappa", "ratio_T",
              "ratio_T_kde", "energy", "msp"]


def auc(id_s, ood_s):
    y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    return roc_auc_score(y, np.r_[id_s, ood_s])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "measurement_rigor.json"))
    ap.add_argument("--probe", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n-boot", type=int, default=500)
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
    rng = np.random.default_rng(1234)

    doc = {
        "experiment": "measurement_rigor",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "preprocessing": "ImageNet mean/std",
            "probe": args.probe, "n_boot": args.n_boot,
            "models": [m[0] for m in MODELS],
            "key_scores": KEY,
        },
        "sampling": {},
    }

    for tag, alpha, seed, ckpt in MODELS:
        print(f"\n=== {tag}: {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = extract(bb, id_ds, device, args.batch)
        f_sv, lg_sv, _ = extract(bb, svhn_ds, device, args.batch)
        f_100, lg_100, _ = extract(bb, c100_ds, device, args.batch)
        st_id = score_stats(sm, f_id, device, args.probe, args.batch)
        st_sv = score_stats(sm, f_sv, device, args.probe, args.batch)
        st_100 = score_stats(sm, f_100, device, args.probe, args.batch)
        sign = 1 if st_id["tr"].mean() < 0 else -1
        calib, ev = id_split(len(f_id), calib=5000, seed=0)
        ref_sq = st_id["sq"][calib]
        ref_k = (-st_id["tr"])[calib]
        ref_sq_mu, ref_sq_sd = ref_sq.mean(), ref_sq.std() + 1e-12
        ref_k_mu, ref_k_sd = ref_k.mean(), ref_k.std() + 1e-12

        def scores(st, lg):
            sq, tr = st["sq"], st["tr"]
            kap = -tr
            rec = {
                "energy": -np.log(np.exp(lg.numpy() - lg.numpy().max(1, keepdims=True)).sum(1))
                          - lg.numpy().max(1),
                "sm_norm": np.sqrt(np.maximum(sq, 0)),
                "ratio_T": sq / np.maximum(-sign * tr, EPS_KAPPA),
                "zsum_kappa": (sq - ref_sq_mu) / ref_sq_sd + (kap - ref_k_mu) / ref_k_sd,
            }
            return rec
        sc_id = scores(st_id, lg_id)
        sc_sv = scores(st_sv, lg_sv)
        sc_100 = scores(st_100, lg_100)
        rec = {"alpha": alpha, "seed": seed, "ckpt": ckpt, "id_acc": None,
               "svhn": {}, "cifar100": {}}
        rec["id_acc"] = float((lg_id.argmax(1) == y_id).float().mean())
        for ood, sc in [("svhn", sc_sv), ("cifar100", sc_100)]:
            id_eval = ev
            for key in KEY:
                a_id = sc_id[key][id_eval]
                a_ood = sc[key]
                point = auc(a_id, a_ood)
                vals = np.empty(args.n_boot)
                ni, no = len(a_id), len(a_ood)
                y = np.r_[np.zeros(ni), np.ones(no)]
                for b in range(args.n_boot):
                    ii = rng.integers(0, ni, ni)
                    oo = rng.integers(0, no, no)
                    vals[b] = roc_auc_score(y, np.r_[a_id[ii], a_ood[oo]])
                rec[ood][key] = {
                    "point_auroc": float(point),
                    "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                    "sampling_std": float(np.std(vals, ddof=1)),
                    "n_id": int(ni), "n_ood": int(no),
                }
                print(f"  {ood} {key}: {point:.4f} sampling_std={np.std(vals, ddof=1):.4f}", flush=True)
        doc["sampling"][tag] = rec

    # ---------------- seed variance table (existing) ----------------
    sv = json.load(open(os.path.join(HERE, "results", "seed_variance.json"), encoding="utf-8"))
    alphas = ["0.5", "0.2", "0.1"]

    # sampling vs seed std: average sampling std over 3 seeds
    comp = {}
    for a in alphas:
        comp[a] = {}
        for ood in ["svhn", "cifar100"]:
            comp[a][ood] = {}
            for key in KEY:
                samp = [doc["sampling"][f"a{a}_s{s}"][ood][key]["sampling_std"] for s in [0, 1, 2]]
                seed_std = sv["alphas"][a]["summary"][ood][key]["auroc_std"]
                comp[a][ood][key] = {
                    "sampling_std_mean": float(np.mean(samp)),
                    "sampling_std_values": samp,
                    "seed_std": float(seed_std),
                    "ratio_seed_over_sampling": float(seed_std / np.mean(samp)) if np.mean(samp) > 0 else None,
                }
    doc["sampling_vs_seed"] = comp

    # ---------------- ICC ----------------
    icc = {}
    for ood in ["svhn", "cifar100"]:
        for key in ALL_SCORES:
            means = []
            within = []
            for a in alphas:
                vals = sv["alphas"][a]["summary"][ood][key]["auroc_values"]
                means.append(float(np.mean(vals)))
                within.append(float(np.var(vals, ddof=1)))
            between = float(np.var(means, ddof=1))
            w = float(np.mean(within))
            icc[f"{key}.{ood}"] = {
                "alpha_means": means, "between_var": between, "within_var": w,
                "icc": float(between / (between + w)) if (between + w) > 0 else None,
                "within_std_mean": float(np.sqrt(w)),
            }
    doc["icc"] = icc

    # alpha=0.5 noise floor
    doc["alpha05_noise_floor"] = {
        ood: {key: {"std": sv["alphas"]["0.5"]["summary"][ood][key]["auroc_std"],
                    "values": sv["alphas"]["0.5"]["summary"][ood][key]["auroc_values"]}
              for key in KEY} for ood in ["svhn", "cifar100"]}

    # ---------------- sign-flip rates ----------------
    def sign(x):
        return 1 if x > 0 else (-1 if x < 0 else 0)
    flips = {}
    for a in alphas:
        flips[a] = {}
        for ood in ["svhn", "cifar100"]:
            vals = {key: sv["alphas"][a]["summary"][ood][key]["auroc_values"] for key in ALL_SCORES}
            means = {key: float(np.mean(vals[key])) for key in ALL_SCORES}
            pairs = [(ALL_SCORES[i], ALL_SCORES[j]) for i in range(len(ALL_SCORES))
                     for j in range(i + 1, len(ALL_SCORES))]
            flip = 0
            rev0 = 0
            for i, j in pairs:
                s = [sign(vals[i][k] - vals[j][k]) for k in range(3)]
                if len(set(s)) > 1:
                    flip += 1
                if sign(vals[i][0] - vals[j][0]) * sign(means[i] - means[j]) < 0:
                    rev0 += 1
            flips[a][ood] = {
                "n_pairs": len(pairs),
                "flip_fraction": flip / len(pairs),
                "seed0_reversed_fraction": rev0 / len(pairs),
            }
    doc["sign_flip"] = flips

    # ---------------- MDD ----------------
    z = 1.959963984540054 + 0.8416212335729143
    delta = 0.02
    mdd = {}
    for a in alphas:
        mdd[a] = {}
        for ood in ["svhn", "cifar100"]:
            mdd[a][ood] = {}
            for key in ALL_SCORES:
                sigma = sv["alphas"][a]["summary"][ood][key]["auroc_std"]
                rec = {"sigma": sigma}
                for n in [3, 5, 10]:
                    rec[f"mdd_n{n}"] = z * sigma * math.sqrt(2.0 / n)
                rec["n_for_delta_0.02"] = int(math.ceil(2.0 * (z * sigma / delta) ** 2)) if sigma > 0 else 1
                mdd[a][ood][key] = rec
    doc["mdd"] = mdd
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    json.dump(doc, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
