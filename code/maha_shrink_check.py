"""Robustness check: Mahalanobis sigma under absolute vs relative ridge shrinkage.

Inference only. Reuses the fixed ID/OOD sample and V0/V1/V4 variants.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cka_normalization import MODELS, make_variants, extract_subset  # noqa: E402
from eval_fisher import make_dataset  # noqa: E402
import torch  # noqa: E402


def auc_pair(id_s, ood_s):
    y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    x = np.r_[id_s, ood_s]
    if np.allclose(x, x[0]):
        return 0.5
    return float(roc_auc_score(y, x))


def maha(vid, vod, y_id, shrink):
    d = vid.shape[1]
    mu = vid.mean(0)
    cov = np.cov(vid, rowvar=False) + shrink * np.eye(d)
    inv = np.linalg.inv(cov)

    def dg(x):
        z = x - mu
        return np.einsum("ij,jk,ik->i", z, inv, z)

    classes = np.unique(y_id)
    means = {c: vid[y_id == c].mean(0) for c in classes}

    def dm(x):
        best = np.full(len(x), np.inf)
        for c in classes:
            z = x - means[c]
            d2 = np.einsum("ij,jk,ik->i", z, inv, z)
            best = np.minimum(best, d2)
        return best

    return {"global": auc_pair(dg(vid), dg(vod)),
            "class_min": auc_pair(dm(vid), dm(vod))}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id_ds = make_dataset("cifar10")
    ood_ds = make_dataset("svhn")
    targets = np.array(id_ds.targets)
    id_idx = np.sort(np.concatenate([np.where(targets == c)[0][:100] for c in range(10)]))
    rng = np.random.default_rng(123)
    ood_idx = np.sort(rng.choice(len(ood_ds), 1000, replace=False))

    out = {"experiment": "maha_shrink_check", "models": {}}
    for tag, group, seed, ds_seed, ckpt in MODELS:
        print("===", tag, flush=True)
        from eval_fisher import load_models
        bb, sm, ck, hashes = load_models(ckpt, device)
        fid_t, _, y_t = extract_subset(bb, id_ds, id_idx, device)
        fod_t, _, _ = extract_subset(bb, ood_ds, ood_idx, device)
        fid = fid_t.numpy().astype(np.float64)
        fod = fod_t.numpy().astype(np.float64)
        y_id = y_t.numpy()
        variants = make_variants(fid, fod)
        rec = {}
        for v in ["V0_raw", "V1_l2", "V4_z_l2"]:
            vid, vod = variants[v]
            cov = np.cov(vid, rowvar=False)
            d = vid.shape[1]
            trace = float(np.trace(cov))
            rec[v] = {
                "abs": maha(vid, vod, y_id, 1e-3),
                "rel": maha(vid, vod, y_id, 1e-3 * trace / d),
                "trace_over_d": trace / d,
            }
        out["models"][tag] = {"group": group, "scores": rec}
        print({v: {mode: {s: round(x, 3) for s, x in rec[v][mode].items()}
                   for mode in ["abs", "rel"]} for v in rec}, flush=True)

    groups = {"redrawn": ["s0", "s1_ds22", "s2_ds23"],
              "fixed": ["s0", "s1_fixed", "s2_fixed"]}
    sigma = {}
    for g, ts in groups.items():
        sigma[g] = {}
        for v in ["V0_raw", "V1_l2", "V4_z_l2"]:
            sigma[g][v] = {}
            for mode in ["abs", "rel"]:
                sigma[g][v][mode] = {}
                for s in ["global", "class_min"]:
                    vals = [out["models"][t]["scores"][v][mode][s] for t in ts]
                    sigma[g][v][mode][s] = {
                        "values": vals, "mean": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                    }
    out["sigma"] = sigma
    json.dump(out, open(os.path.join(HERE, "results", "maha_shrink_check.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\nsigma")
    for g in groups:
        for v in ["V0_raw", "V1_l2", "V4_z_l2"]:
            for mode in ["abs", "rel"]:
                print(g, v, mode, {s: round(sigma[g][v][mode][s]["std"], 4) for s in ["global", "class_min"]})


if __name__ == "__main__":
    main()
