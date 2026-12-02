"""Mechanism analysis: cross-seed score ordering and representation vs score network.

Inference only; alpha=0.5 20r models (redrawn seeds 0/1/2 and fixed-partition seeds 1/2).
Fixed 1000 CIFAR-10 test (100/class) and 1000 SVHN samples, ImageNet normalization.
"""
import argparse
import json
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
    load_models, make_dataset, extract, score_stats, EPS_KAPPA,
)

R = r"C:\tmp\FOOGD-main\src\results"
MODELS = [
    ("s0", "redrawn", 0, 21, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt")),
    ("s1_ds22", "redrawn", 1, 22, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed1_ds22\model_20.pt")),
    ("s2_ds23", "redrawn", 2, 23, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed2_ds23\model_20.pt")),
    ("s1_fixed", "fixed", 1, 21, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed1\model_20.pt")),
    ("s2_fixed", "fixed", 2, 21, os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed2\model_20.pt")),
]
SCORES = ["norm", "T", "zsum_kappa", "energy", "msp"]
REP = ["feat_norm", "mahal_global", "mahal_class_pred", "mahal_min"]


def auc(id_s, ood_s):
    y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    return float(roc_auc_score(y, np.r_[id_s, ood_s]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "score_ordering_mechanism.json"))
    ap.add_argument("--probe", type=int, default=64)
    ap.add_argument("--n-id", type=int, default=1000)
    ap.add_argument("--n-ood", type=int, default=1000)
    ap.add_argument("--n-flip", type=int, default=300)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    torch.manual_seed(0)

    id_ds = make_dataset("cifar10")
    ood_ds = make_dataset("svhn")
    # fixed stratified ID indices: 100/class
    targets = np.array(id_ds.targets)
    id_idx = np.concatenate([np.where(targets == c)[0][:args.n_id // 10] for c in range(10)])
    rng = np.random.default_rng(123)
    ood_idx = np.sort(rng.choice(len(ood_ds), args.n_ood, replace=False))
    id_idx = np.sort(id_idx)
    print(f"fixed samples: id={len(id_idx)} ood={len(ood_idx)}", flush=True)

    doc = {
        "experiment": "score_ordering_mechanism",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "models": [m[0] for m in MODELS],
            "groups": {"redrawn": ["s0", "s1_ds22", "s2_ds23"],
                       "fixed": ["s0", "s1_fixed", "s2_fixed"]},
            "scores": SCORES, "representation_scores": REP,
            "n_id": int(len(id_idx)), "n_ood": int(len(ood_idx)),
            "n_flip": args.n_flip,
            "note": "ID is 100/class CIFAR-10 test; OOD is random SVHN test; same indices every model.",
        },
        "models": {},
    }

    # data loaders with fixed subsets
    from torch.utils.data import DataLoader, Subset

    def load_subset(ds, idx):
        dl = DataLoader(Subset(ds, idx), batch_size=256, shuffle=False, num_workers=0)
        feats, logits, labels = [], [], []
        with torch.no_grad():
            for x, y in dl:
                x = x.to(device)
                f = bb.intermediate_forward(x)
                feats.append(f.float().cpu())
                logits.append(bb.fc(f).float().cpu())
                labels.append(y.cpu())
        return torch.cat(feats), torch.cat(logits), torch.cat(labels)

    for tag, group, seed, ds_seed, ckpt in MODELS:
        print(f"\n=== {tag}: {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_id, lg_id, y_id = load_subset(id_ds, id_idx)
        f_ood, lg_ood, _ = load_subset(ood_ds, ood_idx)
        st_id = score_stats(sm, f_id, device, args.probe, args.batch if hasattr(args, "batch") else 256)
        st_ood = score_stats(sm, f_ood, device, args.probe, 256)
        sign = 1 if st_id["tr"].mean() < 0 else -1
        sq_id, tr_id = st_id["sq"], st_id["tr"]
        sq_o, tr_o = st_ood["sq"], st_ood["tr"]
        kap_id, kap_o = -tr_id, -tr_o
        T_id = sq_id / np.maximum(-sign * tr_id, EPS_KAPPA)
        T_o = sq_o / np.maximum(-sign * tr_o, EPS_KAPPA)
        norm_id, norm_o = np.sqrt(np.maximum(sq_id, 0)), np.sqrt(np.maximum(sq_o, 0))
        # calibration from the fixed ID sample
        zk_id = (sq_id - sq_id.mean()) / (sq_id.std() + 1e-12) + (kap_id - kap_id.mean()) / (kap_id.std() + 1e-12)
        zk_o = (sq_o - sq_id.mean()) / (sq_id.std() + 1e-12) + (kap_o - kap_id.mean()) / (kap_id.std() + 1e-12)
        lg_i, lg_o = lg_id.numpy(), lg_ood.numpy()
        energy_id = -np.log(np.exp(lg_i - lg_i.max(1, keepdims=True)).sum(1)) - lg_i.max(1)
        energy_o = -np.log(np.exp(lg_o - lg_o.max(1, keepdims=True)).sum(1)) - lg_o.max(1)
        sm_i = np.exp(lg_i - lg_i.max(1, keepdims=True)); sm_i /= sm_i.sum(1, keepdims=True)
        sm_o = np.exp(lg_o - lg_o.max(1, keepdims=True)); sm_o /= sm_o.sum(1, keepdims=True)
        scores = {
            "norm": (norm_id, norm_o),
            "T": (T_id, T_o),
            "zsum_kappa": (zk_id, zk_o),
            "energy": (energy_id, energy_o),
            "msp": (-sm_i.max(1), -sm_o.max(1)),
        }
        # representation scores
        fid = f_id.numpy().astype(np.float64); fod = f_ood.numpy().astype(np.float64)
        mu = fid.mean(0)
        cov = np.cov(fid, rowvar=False) + 1e-3 * np.eye(fid.shape[1])
        inv = np.linalg.inv(cov)
        def maha(x):
            d = x - mu
            return np.einsum("ij,jk,ik->i", d, inv, d)
        class_means = np.array([fid[y_id.numpy() == c].mean(0) for c in range(10)])
        def maha_min(x):
            out = np.empty(len(x))
            for i, z in enumerate(x):
                d = z - class_means
                out[i] = np.min(np.einsum("ij,jk,ik->i", d, inv, d))
            return out
        pred_id = lg_i.argmax(1); pred_o = lg_o.argmax(1)
        def maha_pred(x, pred):
            d = x - class_means[pred]
            return np.einsum("ij,jk,ik->i", d, inv, d)
        rep = {
            "feat_norm": (np.linalg.norm(fid, axis=1), np.linalg.norm(fod, axis=1)),
            "mahal_global": (maha(fid), maha(fod)),
            "mahal_class_pred": (maha_pred(fid, pred_id), maha_pred(fod, pred_o)),
            "mahal_min": (maha_min(fid), maha_min(fod)),
        }
        # feature stats
        within = []
        for c in range(10):
            zc = fid[y_id.numpy() == c]
            within.append(float(np.mean(np.sum((zc - zc.mean(0)) ** 2, axis=1))))
        rec = {
            "group": group, "seed": seed, "dataset_seed": ds_seed, "ckpt": ckpt,
            "id_acc": float((lg_i.argmax(1) == y_id.numpy()).mean()),
            "feature_stats": {"mean_norm": float(np.mean(np.linalg.norm(fid, axis=1))),
                              "within_class_scatter": float(np.mean(within)),
                              "feature_mean_norm": float(np.linalg.norm(mu))},
            "scores": {}, "representation": {},
        }
        for s, (a, b) in scores.items():
            rec["scores"][s] = {"id": a.tolist(), "ood": b.tolist(),
                                 "mean": float(np.mean(np.r_[a, b])),
                                 "median": float(np.median(np.r_[a, b])),
                                 "auroc": auc(a, b)}
        for s, (a, b) in rep.items():
            rec["representation"][s] = {"id": a.tolist(), "ood": b.tolist(),
                                        "auroc": auc(a, b),
                                        "mean": float(np.mean(np.r_[a, b])),
                                        "median": float(np.median(np.r_[a, b]))}
        doc["models"][tag] = rec
        print(f"  acc={rec['id_acc']:.4f} feat_norm={rec['feature_stats']['mean_norm']:.3f} "
              f"featAUROC={rec['representation']['feat_norm']['auroc']:.3f} "
              f"mahal={rec['representation']['mahal_global']['auroc']:.3f}", flush=True)

    # ---------------- cross-seed Spearman ----------------
    tags = [m[0] for m in MODELS]
    pairs = [(tags[i], tags[j]) for i in range(len(tags)) for j in range(i + 1, len(tags))]
    spear = {}
    for s in SCORES:
        spear[s] = {}
        for a, b in pairs:
            ida = np.array(doc["models"][a]["scores"][s]["id"])
            idb = np.array(doc["models"][b]["scores"][s]["id"])
            oa = np.array(doc["models"][a]["scores"][s]["ood"])
            ob = np.array(doc["models"][b]["scores"][s]["ood"])
            rho_id = sps.spearmanr(ida, idb).statistic
            rho_pool = sps.spearmanr(np.r_[ida, oa], np.r_[idb, ob]).statistic
            spear[s][f"{a}|{b}"] = {"id_only": float(rho_id), "pooled": float(rho_pool)}
    doc["cross_seed_spearman"] = spear

    # ID-OOD pair flip fractions on 300x300
    nf = args.n_flip
    id_sel = np.arange(min(nf, len(id_idx)))
    ood_sel = np.arange(min(nf, len(ood_idx)))
    flip = {}
    for s in SCORES:
        flip[s] = {}
        signs = {}
        for t in tags:
            a = np.array(doc["models"][t]["scores"][s]["id"])[id_sel]
            b = np.array(doc["models"][t]["scores"][s]["ood"])[ood_sel]
            signs[t] = np.sign(a[:, None] - b[None, :])
        for a, b in pairs:
            flip[s][f"{a}|{b}"] = float(np.mean(signs[a] != signs[b]))
    doc["id_ood_flip_fraction"] = flip

    # ---------------- representation vs score-network sigma ----------------
    def std(vals):
        return float(np.std(vals, ddof=1))
    groups = {"fixed": ["s0", "s1_fixed", "s2_fixed"],
              "redrawn": ["s0", "s1_ds22", "s2_ds23"]}
    sigma = {}
    for g, ts in groups.items():
        sigma[g] = {}
        for s in SCORES:
            vals = [doc["models"][t]["scores"][s]["auroc"] for t in ts]
            sigma[g][s] = {"values": vals, "mean": float(np.mean(vals)), "std": std(vals)}
        for s in REP:
            vals = [doc["models"][t]["representation"][s]["auroc"] for t in ts]
            sigma[g][s] = {"values": vals, "mean": float(np.mean(vals)), "std": std(vals)}
    doc["sigma"] = sigma

    # feature stats table
    doc["feature_stats"] = {t: doc["models"][t]["feature_stats"] for t in tags}
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(doc, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)


if __name__ == "__main__":
    main()
