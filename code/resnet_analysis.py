"""ResNet18 representation analysis: CKA, agreement, feature stats, Mahalanobis.

Inference only. Fixed 1000 CIFAR-10 test (100/class) + 1000 SVHN, same indices.
"""
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_fisher import load_models, make_dataset, extract  # noqa: E402
from cka_normalization import (  # noqa: E402
    cka, extract_subset, fisher_stats, maha_scores, score_record,
)

R = r"C:\tmp\FOOGD-main\src\results\cifar10_fourier_aug_0.5alpha_10clients"
MODELS = [
    ("r0", "FOOGD_resnet"),
    ("r1", "FOOGD_resnet_seed1_ds22"),
    ("r2", "FOOGD_resnet_seed2_ds23"),
]
REP = ["feat_norm", "mahal_global", "mahal_class_min", "mahal_class_pred"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    id_ds = make_dataset("cifar10")
    ood_ds = make_dataset("svhn")
    targets = np.array(id_ds.targets)
    id_idx = np.sort(np.concatenate([np.where(targets == c)[0][:100] for c in range(10)]))
    rng = np.random.default_rng(123)
    ood_idx = np.sort(rng.choice(len(ood_ds), 1000, replace=False))
    print(f"fixed samples: id={len(id_idx)} ood={len(ood_idx)}", flush=True)

    doc = {
        "experiment": "resnet_representation",
        "meta": {
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "models": [m[0] for m in MODELS],
            "folders": {m[0]: m[1] for m in MODELS},
            "note": "ResNet18 20r alpha=0.5; same fixed 1000 ID + 1000 SVHN as WRN analysis.",
        },
        "models": {},
    }

    for tag, folder in MODELS:
        ckpt = os.path.join(R, folder, "model_20.pt")
        print(f"\n=== {tag}: {ckpt} ===", flush=True)
        bb, sm, ck, hashes = load_models(ckpt, device)
        f_full, lg_full, y_full = extract(bb, id_ds, device, batch=256)
        f_full = f_full.numpy().astype(np.float64)
        pred_full = lg_full.numpy().argmax(1)
        y_full = y_full.numpy()
        fid = f_full[id_idx]
        y_id = y_full[id_idx]
        pred_id = pred_full[id_idx]
        f_ood_t, lg_ood_t, _ = extract_subset(bb, ood_ds, ood_idx, device)
        fod = f_ood_t.numpy().astype(np.float64)
        pred_ood = lg_ood_t.numpy().argmax(1)

        rec = {
            "group": "redrawn", "seed": int(tag[1]), "folder": folder, "ckpt": ckpt,
            "id_acc_full": float((pred_full == y_full).mean()),
            "id_acc_fixed": float((pred_id == y_id).mean()),
            "feature_stats": fisher_stats(fid, y_id),
            "scores": {},
        }
        rec["scores"]["feat_norm"] = score_record(
            np.linalg.norm(fid, axis=1), np.linalg.norm(fod, axis=1))
        for s, (a, b) in maha_scores(fid, fod, y_id, pred_id, pred_ood).items():
            rec["scores"][s] = score_record(a, b)

        rec["_pooled"] = np.concatenate([fid, fod], 0)
        rec["_id"] = fid
        rec["_ood"] = fod
        rec["_pred_full"] = pred_full
        rec["_pred_fixed"] = pred_id
        doc["models"][tag] = rec
        print(f"  acc={rec['id_acc_full']:.4f} dim={fid.shape[1]} "
              f"feat_norm={rec['scores']['feat_norm']['oriented_auc']:.3f} "
              f"mahal={rec['scores']['mahal_global']['oriented_auc']:.3f}", flush=True)

    tags = [m[0] for m in MODELS]
    pairs = [(tags[i], tags[j]) for i in range(len(tags)) for j in range(i + 1, len(tags))]

    cka_mats = {}
    for name, key in [("pooled", "_pooled"), ("id", "_id"), ("ood", "_ood")]:
        M = np.eye(len(tags))
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                if i < j:
                    M[i, j] = M[j, i] = cka(doc["models"][a][key], doc["models"][b][key])
        cka_mats[name] = M.tolist()
    doc["cka"] = {
        "tags": tags, "matrices": cka_mats,
        "offdiag": {k: {"mean": float(np.mean(np.array(v)[~np.eye(len(tags), dtype=bool)])),
                        "min": float(np.min(np.array(v)[~np.eye(len(tags), dtype=bool)])),
                        "max": float(np.max(np.array(v)[~np.eye(len(tags), dtype=bool)]))}
                    for k, v in cka_mats.items()},
        "pairs": {f"{a}|{b}": {name: cka(doc["models"][a]["_" + key], doc["models"][b]["_" + key])
                               for name, key in [("pooled", "pooled"), ("id", "id"), ("ood", "ood")]}
                  for a, b in pairs},
    }

    agree = {}
    for name, key in [("full10k", "_pred_full"), ("fixed1k", "_pred_fixed")]:
        M = np.eye(len(tags))
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                if i < j:
                    M[i, j] = M[j, i] = float(np.mean(doc["models"][a][key] == doc["models"][b][key]))
        agree[name] = {
            "matrix": M.tolist(),
            "mean": float(np.mean(M[~np.eye(len(tags), dtype=bool)])),
            "min": float(np.min(M[~np.eye(len(tags), dtype=bool)])),
            "max": float(np.max(M[~np.eye(len(tags), dtype=bool)])),
        }
    doc["prediction_agreement"] = agree

    sigma = {}
    for s in REP:
        vals = [doc["models"][t]["scores"][s]["oriented_auc"] for t in tags]
        sigma[s] = {
            "values": vals, "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)), "range": float(max(vals) - min(vals)),
        }
    doc["sigma"] = sigma

    for t in tags:
        for k in ["_pooled", "_id", "_ood", "_pred_full", "_pred_fixed"]:
            doc["models"][t].pop(k, None)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", "resnet_representation.json")
    json.dump(doc, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("[saved]", out)
    print("CKA", {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in doc["cka"]["offdiag"].items()})
    print("agreement", {k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "matrix"} for k, v in agree.items()})
    print("sigma", {s: (round(v["mean"], 4), round(v["std"], 4), [round(x, 4) for x in v["values"]])
                    for s, v in sigma.items()})


if __name__ == "__main__":
    main()
