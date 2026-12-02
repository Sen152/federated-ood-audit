"""CKA, prediction agreement, and post-hoc feature-normalization analysis.

Inference only; alpha=0.5 20r models (redrawn seeds 0/1/2, fixed-partition seeds 1/2).
Fixed sample: 1000 CIFAR-10 test (100/class) + 1000 SVHN, ImageNet normalization.
"""
import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
from scipy import stats as sps
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import load_models, make_dataset, extract  # noqa: E402

R = r"C:\tmp\FOOGD-main\src\results"
MODELS = [
    ("s0", "redrawn", 0, 21,
     os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_20r_paperrecipe\model_20.pt")),
    ("s1_ds22", "redrawn", 1, 22,
     os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed1_ds22\model_20.pt")),
    ("s2_ds23", "redrawn", 2, 23,
     os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed2_ds23\model_20.pt")),
    ("s1_fixed", "fixed", 1, 21,
     os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed1\model_20.pt")),
    ("s2_fixed", "fixed", 2, 21,
     os.path.join(R, r"cifar10_fourier_aug_0.5alpha_10clients\FOOGD_wideresnet_seed2\model_20.pt")),
]
VARIANTS = ["V0_raw", "V1_l2", "V2_z", "V3_l2_z", "V4_z_l2"]
SCORE_NET = ["norm", "T", "zsum_kappa", "energy", "msp"]
REP_SCORES = ["feat_norm", "mahal_global", "mahal_class_min", "mahal_class_pred"]


def auc_pair(id_s, ood_s):
    y = np.r_[np.zeros(len(id_s)), np.ones(len(ood_s))]
    x = np.r_[id_s, ood_s]
    if np.allclose(x, x[0]):
        return 0.5
    return float(roc_auc_score(y, x))


def cka(X, Y):
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(X.T @ Y, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return float(num / den) if den > 0 else 0.0


def extract_subset(bb, ds, idx, device):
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


def fisher_stats(fid, y):
    mu = fid.mean(0)
    sb = 0.0
    sw = 0.0
    for c in np.unique(y):
        zc = fid[y == c]
        muc = zc.mean(0)
        sb += len(zc) * float(np.sum((muc - mu) ** 2))
        sw += float(np.sum((zc - muc) ** 2))
    n = len(fid)
    sb /= n
    sw /= n
    return {
        "mean_norm": float(np.mean(np.linalg.norm(fid, axis=1))),
        "within_scatter": float(sw),
        "between_scatter": float(sb),
        "fisher_ratio": float(sb / sw) if sw > 0 else None,
    }


def make_variants(fid, fod):
    """Fit ID-only normalization; return transformed ID/OOD for each variant."""
    mu = fid.mean(0)
    sd = fid.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = {"V0_raw": (fid, fod)}

    def l2(x):
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(n, 1e-12)

    fid1, fod1 = l2(fid), l2(fod)
    out["V1_l2"] = (fid1, fod1)

    fid2 = (fid - mu) / sd
    fod2 = (fod - mu) / sd
    out["V2_z"] = (fid2, fod2)

    mu1 = fid1.mean(0)
    sd1 = fid1.std(0)
    sd1 = np.where(sd1 < 1e-8, 1.0, sd1)
    out["V3_l2_z"] = ((fid1 - mu1) / sd1, (fod1 - mu1) / sd1)

    fid4 = l2(fid2)
    fod4 = l2(fod2)
    out["V4_z_l2"] = (fid4, fod4)
    return out


def maha_scores(fid, fod, y_id, pred_id, pred_ood, shrink=1e-3):
    d = fid.shape[1]
    mu = fid.mean(0)
    cov = np.cov(fid, rowvar=False) + shrink * np.eye(d)
    inv = np.linalg.inv(cov)

    def dist_global(x):
        z = x - mu
        return np.einsum("ij,jk,ik->i", z, inv, z)

    classes = np.unique(y_id)
    means = {c: fid[y_id == c].mean(0) for c in classes}

    def dist_min(x):
        best = np.full(len(x), np.inf)
        for c in classes:
            z = x - means[c]
            d2 = np.einsum("ij,jk,ik->i", z, inv, z)
            best = np.minimum(best, d2)
        return best

    def dist_pred(x, pred):
        z = x - np.stack([means[c] for c in pred], 0)
        return np.einsum("ij,jk,ik->i", z, inv, z)

    return {
        "mahal_global": (dist_global(fid), dist_global(fod)),
        "mahal_class_min": (dist_min(fid), dist_min(fod)),
        "mahal_class_pred": (dist_pred(fid, pred_id), dist_pred(fod, pred_ood)),
    }


def score_record(id_s, ood_s):
    raw = auc_pair(id_s, ood_s)
    oriented = max(raw, 1.0 - raw)
    degenerate = bool(np.allclose(np.r_[id_s, ood_s], np.r_[id_s, ood_s][0]))
    if degenerate:
        direction = "degenerate"
    elif raw > 0.5:
        direction = "higher_is_ood"
    else:
        direction = "higher_is_id"
    return {
        "raw_auc": float(raw),
        "oriented_auc": float(oriented),
        "direction": direction,
        "degenerate_constant": degenerate,
        "id_mean": float(np.mean(id_s)),
        "ood_mean": float(np.mean(ood_s)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results", "cka_normalization.json"))
    ap.add_argument("--n-id", type=int, default=1000)
    ap.add_argument("--n-ood", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)

    id_ds = make_dataset("cifar10")
    ood_ds = make_dataset("svhn")
    targets = np.array(id_ds.targets)
    id_idx = np.concatenate([np.where(targets == c)[0][:args.n_id // 10] for c in range(10)])
    id_idx = np.sort(id_idx)
    rng = np.random.default_rng(123)
    ood_idx = np.sort(rng.choice(len(ood_ds), args.n_ood, replace=False))
    print(f"fixed samples: id={len(id_idx)} ood={len(ood_idx)}", flush=True)

    doc = {
        "experiment": "cka_normalization",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "command": " ".join(sys.argv),
            "models": [m[0] for m in MODELS],
            "groups": {"redrawn": ["s0", "s1_ds22", "s2_ds23"],
                       "fixed": ["s0", "s1_fixed", "s2_fixed"]},
            "variants": VARIANTS,
            "note": "CKA on 1000 fixed CIFAR-10 test (100/class) + 1000 fixed SVHN; "
                    "prediction agreement on full 10k CIFAR-10 test; normalization stats fit on ID only.",
        },
        "models": {},
    }

    for tag, group, seed, ds_seed, ckpt in MODELS:
        print(f"\n=== {tag}: {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)

        # full CIFAR-10 test for prediction agreement, and fixed subset features
        f_full, lg_full, y_full = extract(bb, id_ds, device, batch=256)
        f_full = f_full.numpy().astype(np.float64)
        lg_full = lg_full.numpy()
        pred_full = lg_full.argmax(1)
        y_full = y_full.numpy()

        fid = f_full[id_idx]
        y_id = y_full[id_idx]
        pred_id = pred_full[id_idx]

        f_ood_t, lg_ood_t, _ = extract_subset(bb, ood_ds, ood_idx, device)
        fod = f_ood_t.numpy().astype(np.float64)
        lg_ood = lg_ood_t.numpy()
        pred_ood = lg_ood.argmax(1)

        acc_full = float((pred_full == y_full).mean())
        acc_fixed = float((pred_id == y_id).mean())
        print(f"  full acc={acc_full:.4f} fixed acc={acc_fixed:.4f} dim={fid.shape[1]}", flush=True)

        rec = {
            "group": group, "seed": seed, "dataset_seed": ds_seed, "ckpt": ckpt,
            "id_acc_full": acc_full, "id_acc_fixed": acc_fixed,
            "feature_stats": fisher_stats(fid, y_id),
            "variants": {},
        }

        variants = make_variants(fid, fod)
        for vname, (vid, vod) in variants.items():
            vrec = {}
            vrec["feat_norm"] = score_record(
                np.linalg.norm(vid, axis=1), np.linalg.norm(vod, axis=1))
            mrec = maha_scores(vid, vod, y_id, pred_id, pred_ood)
            for s, (a, b) in mrec.items():
                vrec[s] = score_record(a, b)
            rec["variants"][vname] = vrec

        # store compact data for CKA / agreement
        rec["_pooled_features"] = np.concatenate([fid, fod], 0)
        rec["_id_features"] = fid
        rec["_ood_features"] = fod
        rec["_pred_full"] = pred_full
        rec["_pred_fixed"] = pred_id
        doc["models"][tag] = rec

    tags = [m[0] for m in MODELS]
    pairs = [(tags[i], tags[j]) for i in range(len(tags)) for j in range(i + 1, len(tags))]

    # CKA matrices
    cka_mats = {}
    for name, key in [("pooled", "_pooled_features"), ("id", "_id_features"), ("ood", "_ood_features")]:
        M = np.eye(len(tags))
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                if i < j:
                    v = cka(doc["models"][a][key], doc["models"][b][key])
                    M[i, j] = M[j, i] = v
        cka_mats[name] = M.tolist()
    doc["cka"] = {
        "tags": tags,
        "matrices": cka_mats,
        "offdiag": {
            name: {
                "mean": float(np.mean(M[~np.eye(len(tags), dtype=bool)])),
                "min": float(np.min(M[~np.eye(len(tags), dtype=bool)])),
                "max": float(np.max(M[~np.eye(len(tags), dtype=bool)])),
            } for name, M in [(k, np.array(v)) for k, v in cka_mats.items()]
        },
        "pairs": {},
    }
    for a, b in pairs:
        doc["cka"]["pairs"][f"{a}|{b}"] = {
            "pooled": cka(doc["models"][a]["_pooled_features"], doc["models"][b]["_pooled_features"]),
            "id": cka(doc["models"][a]["_id_features"], doc["models"][b]["_id_features"]),
            "ood": cka(doc["models"][a]["_ood_features"], doc["models"][b]["_ood_features"]),
        }

    # prediction agreement matrices (full 10k and fixed 1000)
    agree = {}
    for name, key in [("full10k", "_pred_full"), ("fixed1k", "_pred_fixed")]:
        M = np.eye(len(tags))
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                if i < j:
                    v = float(np.mean(doc["models"][a][key] == doc["models"][b][key]))
                    M[i, j] = M[j, i] = v
        agree[name] = {
            "matrix": M.tolist(),
            "mean": float(np.mean(M[~np.eye(len(tags), dtype=bool)])),
            "min": float(np.min(M[~np.eye(len(tags), dtype=bool)])),
            "max": float(np.max(M[~np.eye(len(tags), dtype=bool)])),
        }
    doc["prediction_agreement"] = agree

    # sigma by variant x score
    groups = {"redrawn": ["s0", "s1_ds22", "s2_ds23"],
              "fixed": ["s0", "s1_fixed", "s2_fixed"]}
    sigma = {}
    for g, ts in groups.items():
        sigma[g] = {}
        for v in VARIANTS:
            sigma[g][v] = {}
            for s in REP_SCORES:
                vals = [doc["models"][t]["variants"][v][s]["oriented_auc"] for t in ts]
                raw = [doc["models"][t]["variants"][v][s]["raw_auc"] for t in ts]
                sigma[g][v][s] = {
                    "values": vals, "raw_values": raw,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                    "range": float(max(vals) - min(vals)),
                }
    doc["sigma"] = sigma

    # direction flips for feat_norm (raw AUROC < 0.5)
    flips = {}
    for g, ts in groups.items():
        flips[g] = {}
        for v in VARIANTS:
            flips[g][v] = {
                "n_below_0.5": int(sum(doc["models"][t]["variants"][v]["feat_norm"]["raw_auc"] < 0.5 for t in ts)),
                "n_above_0.5": int(sum(doc["models"][t]["variants"][v]["feat_norm"]["raw_auc"] > 0.5 for t in ts)),
                "n_degenerate": int(sum(doc["models"][t]["variants"][v]["feat_norm"]["degenerate_constant"] for t in ts)),
                "raw_values": [doc["models"][t]["variants"][v]["feat_norm"]["raw_auc"] for t in ts],
                "directions": [doc["models"][t]["variants"][v]["feat_norm"]["direction"] for t in ts],
            }
    doc["feat_norm_direction_flips"] = flips

    # CKA vs |Delta AUROC| across the 10 seed pairs
    prior_path = os.path.join(HERE, "results", "score_ordering_mechanism.json")
    prior = json.load(open(prior_path, encoding="utf-8")) if os.path.exists(prior_path) else None
    metric_values = {}
    for s in REP_SCORES:
        metric_values[s] = [doc["models"][t]["variants"]["V0_raw"][s]["oriented_auc"] for t in tags]
    if prior:
        for s in SCORE_NET:
            metric_values[f"net_{s}"] = [prior["models"][t]["scores"][s]["auroc"] for t in tags]
    corr = {}
    for metric, vals in metric_values.items():
        dl = []
        ck = []
        for a, b in pairs:
            i, j = tags.index(a), tags.index(b)
            ck.append(doc["cka"]["pairs"][f"{a}|{b}"]["pooled"])
            dl.append(abs(vals[i] - vals[j]))
        rho, p = sps.spearmanr(ck, dl)
        r, pr = sps.pearsonr(ck, dl)
        corr[metric] = {
            "spearman_rho": float(rho), "spearman_p": float(p),
            "pearson_r": float(r), "pearson_p": float(pr),
            "n_pairs": len(pairs), "cka": ck, "abs_delta_auc": dl,
        }
    doc["cka_vs_abs_delta_auc"] = corr

    # clean private arrays before saving
    for t in tags:
        for k in ["_pooled_features", "_id_features", "_ood_features", "_pred_full", "_pred_fixed"]:
            doc["models"][t].pop(k, None)
    doc["meta"]["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(doc, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", args.out)

    print("\nCKA pooled mean/min/max", doc["cka"]["offdiag"]["pooled"])
    print("CKA id mean/min/max", doc["cka"]["offdiag"]["id"])
    print("CKA ood mean/min/max", doc["cka"]["offdiag"]["ood"])
    print("agreement full10k", {k: round(v, 4) for k, v in agree["full10k"].items() if k != "matrix"})
    print("agreement fixed1k", {k: round(v, 4) for k, v in agree["fixed1k"].items() if k != "matrix"})
    print("\nsigma V0 raw")
    for g in groups:
        print(g, {s: (round(sigma[g]["V0_raw"][s]["mean"], 4), round(sigma[g]["V0_raw"][s]["std"], 4))
                  for s in REP_SCORES})
    print("\nmax sigma by variant")
    for g in groups:
        for v in VARIANTS:
            print(g, v, round(max(sigma[g][v][s]["std"] for s in REP_SCORES), 4))
    print("\nfeat_norm flips")
    for g in groups:
        for v in VARIANTS:
            x = flips[g][v]
            print(g, v, x["n_below_0.5"], x["n_degenerate"], [round(a, 3) for a in x["raw_values"]])
    print("\nCKA vs abs delta AUROC")
    for k, v in corr.items():
        print(k, "rho %.3f p %.3f n %d" % (v["spearman_rho"], v["spearman_p"], v["n_pairs"]))


if __name__ == "__main__":
    main()
